/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "common_utils.hpp"

#include <cudf/aggregation.hpp>
#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/filling.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/join/join.hpp>
#include <cudf/reduction.hpp>
#include <cudf/sorting.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/strings/attributes.hpp>
#include <cudf/strings/slice.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/table/equality.hpp>
#include <cudf/transform.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <rmm/cuda_device.hpp>
#include <rmm/mr/cuda_async_memory_resource.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/pool_memory_resource.hpp>

#include <smith_waterman_fragments.hpp>

#include <algorithm>
#include <format>
#include <iostream>
#include <iterator>
#include <optional>
#include <ranges>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace {

/// Read k-mers start every `read_seed_step` bases; window k-mers start at every base
constexpr int read_seed_step = 4;
/// Windows start every `window_stride` bases, so every read up to `max_read_length` lies within one
constexpr int window_stride = window_length / 2;
static_assert(window_stride >= max_read_length);

/**
 * @brief Returns a one-row column, the form scalar UDF inputs take
 *
 * @tparam T Value type
 * @param value Value of the row
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resources used to allocate the returned column
 * @return One-row column of `value`
 */
template <typename T>
std::unique_ptr<cudf::column> scalar_column(T value,
                                            cuda::stream_ref stream,
                                            cudf::memory_resources mr)
{
  return cudf::make_column_from_scalar(
    cudf::numeric_scalar<T>{value, true, stream, mr.as_temporary()}, 1, stream, mr.get_output_mr());
}

/**
 * @brief Returns the contents of an embedded text file
 *
 * @param bytes Embedded bytes
 * @return The text
 */
std::string embedded_text(std::span<uint8_t const> bytes)
{
  return {reinterpret_cast<char const*>(bytes.data()), bytes.size()};
}

/**
 * @brief Builds the substitution matrix: `match` for equal bases, `-mismatch` for different ones,
 * -1 for any base other than A, C, G, T
 *
 * @throws std::invalid_argument if a score plus `gap_open` does not fit in INT8
 *
 * @param params Scoring parameters
 * @return Substitution scores, indexed [ref base code][read base code]
 */
std::vector<int8_t> substitution_matrix(scoring_params const& params)
{
  constexpr int unknown_base_score = -1;
  std::vector<int8_t> matrix(alphabet_size * alphabet_size);
  for (int ref_code = 0; ref_code < alphabet_size; ++ref_code) {
    for (int read_code = 0; read_code < alphabet_size; ++read_code) {
      auto const known = ref_code < num_nucleotides and read_code < num_nucleotides;
      auto const score = not known               ? unknown_base_score
                         : ref_code == read_code ? params.match
                                                 : -params.mismatch;
      // The score pass adds `gap_open` to every substitution score and keeps them in INT8
      CUDF_EXPECTS(std::in_range<int8_t>(score) and std::in_range<int8_t>(score + params.gap_open),
                   "Substitution scores plus the gap open penalty must fit in INT8",
                   std::invalid_argument);
      matrix[ref_code * alphabet_size + read_code] = static_cast<int8_t>(score);
    }
  }
  return matrix;
}

/**
 * @brief Compiles the embedded `scoring.cu` with a generated header that holds the gap penalties
 * and the early-exit flag as constants
 *
 * @param params Scoring parameters
 * @return The `scoring` fragment
 */
cudf::compiled_fragment compile_scoring_fragment(scoring_params const& params)
{
  CUDF_FUNC_RANGE();
  auto const generated = std::format(
    "#pragma once\n"
    "inline constexpr int gap_open = {};\n"
    "inline constexpr int gap_extend = {};\n"
    "inline constexpr bool early_exit = {};\n",
    params.gap_open,
    params.gap_extend,
    params.early_exit);
  auto const source =
    embedded_text(smith_waterman_fragments::get(smith_waterman_fragments::scoring_source));
  auto const scoring_header =
    embedded_text(smith_waterman_fragments::get(smith_waterman_fragments::scoring_header));
  auto const constants_header =
    embedded_text(smith_waterman_fragments::get(smith_waterman_fragments::constants_header));
  std::array<char const*, 3> const names{"scoring.cuh", "constants.hpp", "scoring_params.cuh"};
  std::array<char const*, 3> const headers{
    scoring_header.c_str(), constants_header.c_str(), generated.c_str()};
  return cudf::compile_cuda_to_lto_ir(source.c_str(), names, headers);
}

/**
 * @brief Encodes every k-mer of every sequence, and returns the codes with the row of their
 * sequence.
 *
 * The k-mers start every `step` bases. A single indexed transform of the `sw_kmer` UDF produces one
 * row per possible k-mer start. It reads the sequences through their offsets and bases, which it
 * receives as user data. The k-mers that run past the end of their sequence, or that hold a base
 * other than A, C, G or T, are null and get dropped.
 *
 * @param sequences Bases of the sequences
 * @param step Distance between two k-mer starts, in bases
 * @param longest Length of the longest sequence
 * @param scorer Scoring UDFs
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resources used to allocate the returned table
 * @return Table with the k-mer codes and the row of their sequence
 */
std::unique_ptr<cudf::table> explode_kmers(cudf::column_view sequences,
                                           int32_t step,
                                           int32_t longest,
                                           scoring const& scorer,
                                           cuda::stream_ref stream,
                                           cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  auto const temp_mr    = mr.as_temporary();
  auto const num_starts = longest < kmer_length ? 0 : (longest - kmer_length) / step + 1;

  // The offsets of a sliced strings column start at the column's offset
  auto const strings = cudf::strings_column_view{sequences};
  auto const offsets = strings.offsets();
  auto const offsets_begin =
    offsets.head<char>() + (offsets.offset() + strings.offset()) * cudf::size_of(offsets.type());
  auto const wide_offsets =
    scalar_column(offsets.type().id() == cudf::type_id::INT64, stream, temp_mr);
  auto const starts     = scalar_column(num_starts, stream, temp_mr);
  auto const start_step = scalar_column(step, stream, temp_mr);

  std::array<cudf::transform_input, 5> const inputs{
    cudf::user_data{const_cast<char*>(offsets_begin)},
    cudf::user_data{const_cast<char*>(strings.chars_begin(stream))},
    cudf::scalar_column_view{wide_offsets->view()},
    cudf::scalar_column_view{starts->view()},
    cudf::scalar_column_view{start_step->view()}};
  std::array const outputs{cudf::transform_output{cudf::data_type{cudf::type_id::INT32},
                                                  cudf::output_nullability::PRESERVE},
                           cudf::transform_output{cudf::data_type{cudf::type_id::INT32},
                                                  cudf::output_nullability::ALL_VALID}};
  auto const kmers = cudf::transform(scorer.udf("sw_kmer", cudf::null_aware::YES, true),
                                     inputs,
                                     outputs,
                                     {},
                                     sequences.size() * num_starts,
                                     stream,
                                     temp_mr);
  return cudf::drop_nulls(kmers->view(), {0}, stream, mr.get_output_mr());
}

}  // namespace

scoring::scoring(scoring_params const& params, cuda::stream_ref stream, cudf::memory_resources mr)
  : params_{params},
    host_substitution_{substitution_matrix(params)},
    substitution_{stream, mr.get_output_mr(), host_substitution_.size(), cuda::no_init},
    min_score_{scalar_column(params.min_score, stream, mr)},
    scoring_fragment_{compile_scoring_fragment(params)},
    fragments_{cudf::lto_fragment{cudf::lto_binary_type::FATBIN,
                                  smith_waterman_fragments::get(smith_waterman_fragments::udfs)},
               scoring_fragment_.view()}
{
  CUDF_CUDA_TRY(cudaMemcpyAsync(substitution_.data(),
                                host_substitution_.data(),
                                host_substitution_.size(),
                                cudaMemcpyDefault,
                                stream.get()));
}

cudf::transform_udf scoring::udf(std::string_view symbol,
                                 cudf::null_aware null_aware,
                                 bool indexed) const
{
  return {symbol, fragments_, null_aware, indexed};
}

cudf::user_data scoring::substitution() const
{
  return cudf::user_data{const_cast<int8_t*>(substitution_.data())};
}

std::span<int8_t const> scoring::host_substitution() const { return host_substitution_; }

cudf::scalar_column_view scoring::min_score_input() const
{
  return cudf::scalar_column_view{min_score_->view()};
}

scoring_params const& scoring::params() const { return params_; }

bool get_boolean(std::string input)
{
  std::ranges::transform(input, input.begin(), ::toupper);
  // Check if the input string matches to any of the following
  return input == "ON" or input == "TRUE" or input == "YES" or input == "Y" or input == "T";
}

cuda::mr::any_resource<cuda::mr::device_accessible> create_memory_resource(bool is_pool_used)
{
  if (is_pool_used) {
    return rmm::mr::pool_memory_resource{rmm::mr::cuda_memory_resource{},
                                         rmm::percent_of_free_device_memory(80)};
  }
  return rmm::mr::cuda_async_memory_resource{};
}

std::unique_ptr<cudf::table> load_table(std::string const& input,
                                        cuda::stream_ref stream,
                                        cudf::memory_resources mr)
{
  auto options = cudf::io::parquet_reader_options::builder(cudf::io::source_info{input}).build();
  return cudf::io::read_parquet(options, stream, mr.get_output_mr()).tbl;
}

int32_t max_length(cudf::column_view strings, cuda::stream_ref stream, cudf::memory_resources mr)
{
  auto const temp_mr = mr.as_temporary();
  auto const lengths = cudf::strings::count_bytes(strings, stream, temp_mr);
  auto const longest = cudf::reduce(lengths->view(),
                                    *cudf::make_max_aggregation<cudf::reduce_aggregation>(),
                                    cudf::data_type{cudf::type_id::INT32},
                                    stream,
                                    temp_mr);
  return static_cast<cudf::numeric_scalar<int32_t> const&>(*longest).value(stream);
}

std::unique_ptr<cudf::table> make_windows(cudf::column_view contigs,
                                          cuda::stream_ref stream,
                                          cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  auto const temp_mr = mr.as_temporary();
  auto const lengths = cudf::strings::count_bytes(contigs, stream, temp_mr);
  auto const rows    = cudf::sequence(
    contigs.size(), cudf::numeric_scalar<int32_t>{0, true, stream, temp_mr}, stream, temp_mr);
  auto const longest = max_length(contigs, stream, temp_mr);

  std::vector<std::unique_ptr<cudf::table>> parts;
  for (int32_t start = 0; start < longest; start += window_stride) {
    auto const bases = cudf::strings::slice_strings(
      contigs, start, start + window_length, std::nullopt, stream, temp_mr);
    auto const starts = cudf::make_column_from_scalar(
      cudf::numeric_scalar<int32_t>{start, true, stream, temp_mr}, contigs.size(), stream, temp_mr);
    // Keep the window if the contig reaches past the end of the previous window
    auto const keep = cudf::binary_operation(
      lengths->view(),
      cudf::numeric_scalar<int32_t>{start == 0 ? 0 : start + window_stride, true, stream, temp_mr},
      cudf::binary_operator::GREATER,
      cudf::data_type{cudf::type_id::BOOL8},
      stream,
      temp_mr);
    parts.push_back(
      cudf::apply_retention_mask(cudf::table_view{{bases->view(), rows->view(), starts->view()}},
                                 keep->view(),
                                 stream,
                                 temp_mr));
  }
  std::vector<cudf::table_view> views;
  std::ranges::transform(
    parts, std::back_inserter(views), [](auto const& part) { return part->view(); });
  return cudf::concatenate(views, stream, mr.get_output_mr());
}

pair_rows seed_candidates(cudf::column_view reads,
                          cudf::column_view windows,
                          scoring const& scorer,
                          cuda::stream_ref stream,
                          cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  auto const temp_mr    = mr.as_temporary();
  auto const read_kmers = explode_kmers(
    reads, read_seed_step, max_length(reads, stream, temp_mr), scorer, stream, temp_mr);
  auto const window_kmers = explode_kmers(windows, 1, window_length, scorer, stream, temp_mr);

  // Join on the k-mer code, then map each match to its (read, window) pair
  auto const [read_matches, window_matches] =
    cudf::inner_join(cudf::table_view{{read_kmers->get_column(0).view()}},
                     cudf::table_view{{window_kmers->get_column(0).view()}},
                     cudf::null_equality::EQUAL,
                     stream,
                     temp_mr);
  auto const read_rows =
    cudf::gather(cudf::table_view{{read_kmers->get_column(1).view()}},
                 cudf::column_view{cudf::device_span<cudf::size_type const>{*read_matches}},
                 cudf::out_of_bounds_policy::DONT_CHECK,
                 stream,
                 temp_mr);
  auto const window_rows =
    cudf::gather(cudf::table_view{{window_kmers->get_column(1).view()}},
                 cudf::column_view{cudf::device_span<cudf::size_type const>{*window_matches}},
                 cudf::out_of_bounds_policy::DONT_CHECK,
                 stream,
                 temp_mr);

  // A pair that shares several k-mers is a candidate once
  auto const unique = cudf::distinct(
    cudf::table_view{{read_rows->get_column(0).view(), window_rows->get_column(0).view()}},
    {0, 1},
    cudf::duplicate_keep_option::KEEP_ANY,
    cudf::null_equality::EQUAL,
    cudf::nan_equality::ALL_EQUAL,
    stream,
    temp_mr);
  auto columns = cudf::sort(unique->view(), {}, {}, stream, mr.get_output_mr())->release();
  return {std::move(columns[0]), std::move(columns[1])};
}

std::unique_ptr<cudf::column> score_pairs(cudf::column_view reads,
                                          cudf::column_view windows,
                                          pair_rows const& pairs,
                                          scoring const& scorer,
                                          cuda::stream_ref stream,
                                          cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  auto const temp_mr      = mr.as_temporary();
  auto const read_bases   = cudf::gather(cudf::table_view{{reads}},
                                       pairs.read->view(),
                                       cudf::out_of_bounds_policy::DONT_CHECK,
                                       stream,
                                       temp_mr);
  auto const window_bases = cudf::gather(cudf::table_view{{windows}},
                                         pairs.window->view(),
                                         cudf::out_of_bounds_policy::DONT_CHECK,
                                         stream,
                                         temp_mr);
  std::array<cudf::transform_input, 3> const inputs{
    read_bases->get_column(0).view(), window_bases->get_column(0).view(), scorer.substitution()};
  std::array const outputs{cudf::transform_output{cudf::data_type{cudf::type_id::INT32},
                                                  cudf::output_nullability::PRESERVE}};
  return std::move(cudf::transform(scorer.udf("sw_score_pair", cudf::null_aware::NO, false),
                                   inputs,
                                   outputs,
                                   {},
                                   std::nullopt,
                                   stream,
                                   mr.get_output_mr())
                     ->release()
                     .front());
}

double dp_cells(cudf::column_view reads,
                cudf::column_view windows,
                pair_rows const& pairs,
                cuda::stream_ref stream,
                cudf::memory_resources mr)
{
  auto const temp_mr      = mr.as_temporary();
  auto const pair_lengths = [&](cudf::column_view sequences,
                                cudf::column_view rows) -> std::unique_ptr<cudf::column> {
    auto const lengths = cudf::strings::count_bytes(sequences, stream, temp_mr);
    return std::move(cudf::gather(cudf::table_view{{lengths->view()}},
                                  rows,
                                  cudf::out_of_bounds_policy::DONT_CHECK,
                                  stream,
                                  temp_mr)
                       ->release()
                       .front());
  };
  auto const read_lengths   = pair_lengths(reads, pairs.read->view());
  auto const window_lengths = pair_lengths(windows, pairs.window->view());
  auto const cells          = cudf::binary_operation(read_lengths->view(),
                                            window_lengths->view(),
                                            cudf::binary_operator::MUL,
                                            cudf::data_type{cudf::type_id::INT64},
                                            stream,
                                            temp_mr);
  auto const total          = cudf::reduce(cells->view(),
                                  *cudf::make_sum_aggregation<cudf::reduce_aggregation>(),
                                  cudf::data_type{cudf::type_id::INT64},
                                  stream,
                                  temp_mr);
  return static_cast<double>(
    static_cast<cudf::numeric_scalar<int64_t> const&>(*total).value(stream));
}

std::unique_ptr<cudf::table> align(cudf::column_view reads,
                                   cudf::table_view windows,
                                   pair_rows const& pairs,
                                   scoring const& scorer,
                                   cuda::stream_ref stream,
                                   cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  // Rows per chunk: enough to fill the GPU, few enough to bound the scratch
  constexpr cudf::size_type chunk_rows = 1 << 15;

  auto const temp_mr      = mr.as_temporary();
  auto const read_bases   = cudf::gather(cudf::table_view{{reads}},
                                       pairs.read->view(),
                                       cudf::out_of_bounds_policy::DONT_CHECK,
                                       stream,
                                       temp_mr);
  auto const pair_windows = cudf::gather(windows.select({bases_column, start_column}),
                                         pairs.window->view(),
                                         cudf::out_of_bounds_policy::DONT_CHECK,
                                         stream,
                                         temp_mr);
  auto const num_rows     = pairs.read->size();
  auto const scratch_rows = std::clamp(num_rows, 1, chunk_rows);
  auto scratch =
    cuda::device_buffer<uint8_t>(stream,
                                 mr.get_temporary_mr(),
                                 static_cast<std::size_t>(scratch_rows) * scratch_stride,
                                 cuda::no_init);

  auto const int32_output = cudf::transform_output{cudf::data_type{cudf::type_id::INT32},
                                                   cudf::output_nullability::PRESERVE};
  std::array const outputs{cudf::transform_output{cudf::data_type{cudf::type_id::STRING},
                                                  cudf::output_nullability::PRESERVE},
                           int32_output,
                           int32_output,
                           int32_output};
  auto const chunk_inputs = [&](cudf::size_type begin, cudf::size_type end) {
    std::array<cudf::size_type, 2> const bounds{begin, end};
    return std::array<cudf::transform_input, 5>{
      cudf::slice(read_bases->get_column(0).view(), bounds, stream).front(),
      cudf::slice(pair_windows->get_column(0).view(), bounds, stream).front(),
      cudf::slice(pair_windows->get_column(1).view(), bounds, stream).front(),
      scorer.substitution(),
      cudf::user_data{scratch.data()}};
  };
  cudf::transform_program program{
    scorer.udf("sw_align", cudf::null_aware::NO, true), chunk_inputs(0, 0), outputs, {}};

  std::vector<std::unique_ptr<cudf::table>> parts;
  for (cudf::size_type begin = 0; begin == 0 or begin < num_rows; begin += chunk_rows) {
    auto const end = std::min(begin + chunk_rows, num_rows);
    parts.push_back(
      program.run(chunk_inputs(begin, end), outputs, {}, end - begin, stream, temp_mr));
  }
  std::vector<cudf::table_view> views;
  std::ranges::transform(
    parts, std::back_inserter(views), [](auto const& part) { return part->view(); });
  return cudf::concatenate(views, stream, mr.get_output_mr());
}

void check_results_equal(std::string_view name,
                         pair_rows const& expected,
                         pair_rows const& pairs,
                         cuda::stream_ref stream,
                         cudf::memory_resources mr)
{
  // Compare the pairs in (read, window) order, independent of an implementation's output order
  auto const temp_mr = mr.as_temporary();
  auto const sorted  = [&](pair_rows const& rows) {
    return cudf::sort(
      cudf::table_view{{rows.read->view(), rows.window->view()}}, {}, {}, stream, temp_mr);
  };
  CUDF_EXPECTS(
    cudf::tables_equal(
      sorted(expected)->view(), sorted(pairs)->view(), cudf::null_equality::EQUAL, stream),
    std::format(
      "{} disagrees: {} pairs vs {} expected", name, pairs.read->size(), expected.read->size()),
    std::logic_error);
}

void check_alignment_scores(cudf::column_view reads,
                            cudf::column_view windows,
                            pair_rows const& pairs,
                            cudf::column_view alignment_scores,
                            scoring const& scorer,
                            cuda::stream_ref stream,
                            cudf::memory_resources mr)
{
  auto const scores = score_pairs(reads, windows, pairs, scorer, stream, mr.as_temporary());
  CUDF_EXPECTS(cudf::tables_equal(cudf::table_view{{scores->view()}},
                                  cudf::table_view{{alignment_scores}},
                                  cudf::null_equality::EQUAL,
                                  stream),
               "Alignment scores differ from the pair scores",
               std::logic_error);
}

void check_read_too_long(cudf::column_view windows,
                         scoring const& scorer,
                         cuda::stream_ref stream,
                         cudf::memory_resources mr)
{
  auto const temp_mr   = mr.as_temporary();
  auto const long_read = cudf::make_column_from_scalar(
    cudf::string_scalar{std::string(max_read_length + 1, 'A'), true, stream, temp_mr},
    1,
    stream,
    temp_mr);
  auto const pair = pair_rows{scalar_column(int32_t{0}, stream, temp_mr),
                              scalar_column(int32_t{0}, stream, temp_mr)};
  try {
    std::ignore = score_pairs(long_read->view(), windows, pair, scorer, stream, temp_mr);
  } catch (cudf::evaluation_error const& error) {
    auto const expected = error.error_code() == read_too_long_error;
    std::cout << std::format("Caught evaluation_error, code {}, expected read_too_long_error: {}\n",
                             static_cast<cudf::error_int>(error.error_code()),
                             expected);
    if (not expected) { throw std::logic_error("Unexpected error code"); }
    return;
  }
  throw std::logic_error(std::format("No error for a read of {} bases", max_read_length + 1));
}
