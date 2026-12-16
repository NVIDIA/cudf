/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "hybrid_scan_impl.hpp"

#include "cudf/io/text/byte_range_info.hpp"
#include "hybrid_scan_helpers.hpp"
#include "io/parquet/column_path_helpers.hpp"
#include "io/parquet/reader_impl_chunking_utils.cuh"
#include "io/parquet/synthetic_column_helpers.hpp"
#include "page_index_filter_utils.hpp"

#include <cudf/detail/copy.hpp>
#include <cudf/detail/null_mask.hpp>
#include <cudf/detail/stream_compaction.hpp>
#include <cudf/detail/structs/utilities.hpp>
#include <cudf/detail/utilities/stream_pool.hpp>
#include <cudf/filling.hpp>
#include <cudf/io/parquet_schema.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/strings/detail/utilities.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cuda/iterator>
#include <thrust/host_vector.h>

#include <algorithm>
#include <format>
#include <iterator>
#include <numeric>
#include <ranges>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace cudf::io::parquet::hybrid_scan::detail {

using io::detail::inline_column_buffer;
using parquet::detail::ColumnChunkDesc;
using parquet::detail::decode_kernel_mask;
using parquet::detail::file_intermediate_data;
using parquet::detail::PageInfo;
using parquet::detail::PageNestingDecodeInfo;
using text::byte_range_info;

namespace {

/**
 * @brief Tests the logical type for a fixed length byte array column to see if it should be
 * treated as a string.
 *
 * Currently the only logical type that has special handling is DECIMAL. Other valid types in the
 * future would be UUID (still treated as string) and FLOAT16 (which for now would also be treated
 * as a string).
 *
 * @param logical_type The logical type to test
 * @return Boolean indicating if the logical type should be treated as a string
 */
[[maybe_unused]] inline bool is_treat_fixed_length_as_string(
  cuda::std::optional<LogicalType> const& logical_type)
{
  if (!logical_type.has_value()) { return true; }
  return logical_type->type != LogicalType::DECIMAL;
}

/**
 * @brief Get the output types from the output buffer template
 *
 * @param output_buffer_template Output buffer template
 * @return Output types
 */
[[nodiscard]] std::vector<cudf::data_type> get_output_types(
  std::span<inline_column_buffer const> output_buffer_template)
{
  std::vector<cudf::data_type> output_dtypes;
  output_dtypes.reserve(output_buffer_template.size());
  std::ranges::transform(
    output_buffer_template, std::back_inserter(output_dtypes), &inline_column_buffer::type);
  return output_dtypes;
}

/**
 * @brief Construct a vector of empty-like buffers from the input buffers
 *
 * @param buffers Input buffers
 * @return Vector of empty-like buffers
 */
[[nodiscard]] std::vector<inline_column_buffer> make_empty_like_column_buffers(
  std::span<inline_column_buffer const> buffers)
{
  std::vector<inline_column_buffer> empty_buffers;
  empty_buffers.reserve(buffers.size());
  std::ranges::transform(buffers, std::back_inserter(empty_buffers), [](auto const& buffer) {
    return inline_column_buffer::empty_like(buffer);
  });
  return empty_buffers;
}

/**
 * @brief Count the number of row groups in the input
 *
 * @param row_group_indices Row group indices
 * @return Number of row groups
 */
[[nodiscard]] inline size_type count_row_groups(
  std::span<std::vector<size_type> const> row_group_indices)
{
  return std::accumulate(
    row_group_indices.begin(),
    row_group_indices.end(),
    size_type{0},
    [](auto sum, auto const& rgs) { return sum + static_cast<size_type>(rgs.size()); });
}

/**
 * @brief Get the byte range of a column chunk's dictionary page, if present
 *
 * @param column Column chunk metadata with a valid offset index
 * @return Dictionary page offset and size, or `std::nullopt` when no dictionary page is present
 */
[[nodiscard]] std::optional<std::pair<int64_t, int64_t>> dictionary_page_range(
  ColumnChunk const& column)
{
  auto const& page_locations = column.offset_index->page_locations;
  if (column.meta_data.dictionary_page_offset > 0) {
    auto const offset = column.meta_data.dictionary_page_offset;
    return std::pair{offset, column.meta_data.data_page_offset - offset};
  }
  if (not page_locations.empty() and
      column.meta_data.data_page_offset < page_locations.front().offset) {
    auto const offset = column.meta_data.data_page_offset;
    return std::pair{offset, page_locations.front().offset - offset};
  }
  return std::nullopt;
}

/**
 * @brief Get the schema indices of the input columns
 *
 * @param input_columns Input columns
 * @return Schema indices of the input columns
 */
[[nodiscard]] std::vector<size_type> get_column_schemas(
  std::span<parquet::detail::input_column_info const> input_columns)
{
  auto column_schemas = std::vector<size_type>{};
  column_schemas.reserve(input_columns.size());
  std::ranges::transform(input_columns,
                         std::back_inserter(column_schemas),
                         &parquet::detail::input_column_info::schema_idx);
  return column_schemas;
}

}  // namespace

void hybrid_scan_reader_impl::mark_buffers_nullable_for_pruned_pages()
{
  auto const& pass               = *_pass_itm_data;
  auto buffers_with_pruned_pages = std::vector<bool>(_output_buffers.size(), false);
  auto pruned_page_indices =
    std::views::iota(std::size_t{0}, _pass_page_mask.size()) |
    std::views::filter([&](auto page_idx) { return not _pass_page_mask[page_idx]; });
  std::ranges::for_each(pruned_page_indices, [&](auto page_idx) {
    auto const& chunk        = pass.chunks[pass.pages[page_idx].chunk_idx];
    auto const& input_column = _input_columns[chunk.src_col_index];
    buffers_with_pruned_pages[input_column.nesting.front()] = true;
  });

  // Helper to mark a buffer and its children nullable
  auto const mark_buffers_nullable = [](auto const& self,
                                        std::span<inline_column_buffer> buffers) -> void {
    for (auto& buffer : buffers) {
      // Page pruning synthesizes null rows at every nesting level except list elements.
      if ((buffer.user_data & parquet::detail::PARQUET_COLUMN_BUFFER_FLAG_HAS_LIST_PARENT) == 0) {
        buffer.is_nullable = true;
      }
      self(self, buffer.children);
    }
  };

  // Mark buffers with pruned pages as nullable
  auto buffers_with_pruned_page_indices =
    std::views::iota(std::size_t{0}, _output_buffers.size()) |
    std::views::filter([&](auto buffer_idx) { return buffers_with_pruned_pages[buffer_idx]; });
  std::ranges::for_each(buffers_with_pruned_page_indices, [&](auto buffer_idx) {
    mark_buffers_nullable(mark_buffers_nullable,
                          std::span<inline_column_buffer>{&_output_buffers[buffer_idx], 1});
    mark_buffers_nullable(
      mark_buffers_nullable,
      std::span<inline_column_buffer>{&_output_buffers_template[buffer_idx], 1});
  });
}

hybrid_scan_reader_impl::hybrid_scan_reader_impl(
  std::span<std::span<uint8_t const> const> footer_bytes, parquet_reader_options const& options)
{
  _metadata =
    std::make_shared<aggregate_reader_metadata>(footer_bytes,
                                                options.is_enabled_use_arrow_schema(),
                                                options.is_enabled_allow_mismatched_pq_schemas());

  _extended_metadata = static_cast<aggregate_reader_metadata*>(_metadata.get());
}

hybrid_scan_reader_impl::hybrid_scan_reader_impl(std::span<FileMetaData const> parquet_metadatas,
                                                 parquet_reader_options const& options)
{
  _metadata =
    std::make_shared<aggregate_reader_metadata>(parquet_metadatas,
                                                options.is_enabled_use_arrow_schema(),
                                                options.is_enabled_allow_mismatched_pq_schemas());
  _extended_metadata = static_cast<aggregate_reader_metadata*>(_metadata.get());
}

hybrid_scan_reader_impl::hybrid_scan_reader_impl(std::vector<FileMetaData>&& parquet_metadatas,
                                                 parquet_reader_options const& options)
{
  _metadata =
    std::make_shared<aggregate_reader_metadata>(std::move(parquet_metadatas),
                                                options.is_enabled_use_arrow_schema(),
                                                options.is_enabled_allow_mismatched_pq_schemas());
  _extended_metadata = static_cast<aggregate_reader_metadata*>(_metadata.get());
}

hybrid_scan_reader_impl::hybrid_scan_reader_impl(
  std::shared_ptr<aggregate_reader_metadata> metadata)
{
  CUDF_EXPECTS(metadata != nullptr, "Shared parquet metadata must not be null");
  _metadata          = std::move(metadata);
  _extended_metadata = static_cast<aggregate_reader_metadata*>(_metadata.get());
}

std::vector<std::shared_ptr<FileMetaData const>> hybrid_scan_reader_impl::parquet_metadatas() const
{
  return _extended_metadata->get_parquet_metadatas();
}

std::vector<byte_range_info> hybrid_scan_reader_impl::page_index_byte_ranges() const
{
  return _extended_metadata->page_index_byte_ranges();
}

void hybrid_scan_reader_impl::setup_page_indexes(
  std::span<std::span<uint8_t const> const> page_index_bytes) const
{
  _extended_metadata->setup_page_indexes(page_index_bytes);
}

void hybrid_scan_reader_impl::select_columns(read_columns_mode columns_mode,
                                             parquet_reader_options const& options)
{
  CUDF_EXPECTS(columns_mode == read_columns_mode::FILTER_COLUMNS ||
                 columns_mode == read_columns_mode::PAYLOAD_COLUMNS ||
                 columns_mode == read_columns_mode::ALL_COLUMNS,
               "Invalid read columns mode",
               std::invalid_argument);

  // Initialize reader configuration.
  initialize_reader_config(options);

  if (_selected_columns_mode == columns_mode) { return; }

  // Build column selection options directly from the user options.
  auto selection_options = make_column_selection_options(options);

  if (columns_mode == read_columns_mode::ALL_COLUMNS) {
    // Select only columns required by the options and filter
    auto const select_column_names = get_column_projection(options);

    // Select only columns required by the options and filter.
    // Using as is from:
    // https://github.com/NVIDIA/cudf/blob/a8b25cd205dc5d04b9918dcb0b3abd6b8c4e4a74/cpp/src/io/parquet/reader_impl.cpp#L556-L569
    std::optional<std::vector<std::string>> filter_only_columns_names;
    if (options.get_filter().has_value() and select_column_names.has_value()) {
      filter_only_columns_names = parquet::detail::get_column_names_in_expression(
        options.get_filter(),
        *select_column_names,
        options,
        _extended_metadata->get_schema_tree(),
        get_column_path_resolver(options.is_enabled_case_sensitive_names()));
      _num_filter_only_columns = filter_only_columns_names->size();
    }
    std::tie(_input_columns, _output_buffers, _output_column_schemas) =
      _metadata->select_columns(select_column_names, filter_only_columns_names, selection_options);
  } else if (columns_mode == read_columns_mode::FILTER_COLUMNS) {
    // Must not ignore missing filter columns
    selection_options.ignore_missing_columns = false;

    _filter_columns_names = cudf::io::parquet::detail::get_column_names_in_expression(
      options.get_filter(),
      {},
      options,
      _extended_metadata->get_schema_tree(),
      get_column_path_resolver(options.is_enabled_case_sensitive_names()));
    // Select only filter columns using the base `select_columns` method
    std::tie(_input_columns, _output_buffers, _output_column_schemas) =
      _extended_metadata->select_columns(_filter_columns_names, {}, selection_options);
  } else {
    // Ensure filter columns are already selected to be excluded from payload columns
    if (not _filter_columns_names.has_value() and options.get_filter().has_value()) {
      _filter_columns_names = cudf::io::parquet::detail::get_column_names_in_expression(
        options.get_filter(),
        {},
        options,
        _extended_metadata->get_schema_tree(),
        get_column_path_resolver(options.is_enabled_case_sensitive_names()));
    }
    auto select_column_names = get_column_projection(options);
    std::tie(_input_columns, _output_buffers, _output_column_schemas) =
      _extended_metadata->select_payload_columns(
        select_column_names, _filter_columns_names, selection_options);
  }

  _selected_columns_mode = columns_mode;

  // Reset the materialization step flag
  _output_chunk_produced = false;

  // Reset the file preprocessed flag
  _file_preprocessed = false;

  CUDF_EXPECTS(_input_columns.size() > 0 and _output_buffers.size() > 0, "No columns selected");

  // Save original output-buffer schema for reuse across materialization passes.
  _original_output_buffers_template = make_empty_like_column_buffers(_output_buffers);

  // Initialize mutable output buffers for this materialization pass.
  reset_output_buffers();
}

void hybrid_scan_reader_impl::initialize_output_dict_column_indices(
  read_columns_mode columns_mode, parquet_reader_options const& options)
{
  if (columns_mode == read_columns_mode::ALL_COLUMNS) {
    reader_impl::initialize_output_dict_column_indices(options);
    return;
  }

  _output_dict_column_indices.clear();
  auto const& column_names = options.get_dict32_encoded_columns();
  if (not column_names.has_value()) { return; }

  // Each pass outputs either the filter or the payload columns, so validate against both
  if (not ignore_missing_columns_policy(options)) {
    auto output_names = get_column_projection(options).value_or(top_level_column_names());
    if (_filter_columns_names.has_value()) {
      output_names.insert(
        output_names.end(), _filter_columns_names->begin(), _filter_columns_names->end());
    }
    for (auto const& name : *column_names) {
      CUDF_EXPECTS(std::ranges::any_of(output_names,
                                       [&](auto const& other) {
                                         return parquet::detail::are_column_paths_equal(
                                           other, name, _options.case_sensitive_names);
                                       }),
                   std::format("Cannot encode output column '{}' as DICTIONARY32 because it is "
                               "not a part of the projection.",
                               name),
                   std::invalid_argument);
    }
  }

  // Names output by the other pass were validated above
  auto pass_names = *column_names;
  if (not column_names->empty() and not ignore_missing_columns_policy(options)) {
    std::erase_if(pass_names, [&](auto const& name) {
      return std::ranges::none_of(_output_buffers, [&](auto const& buffer) {
        return parquet::detail::are_column_paths_equal(
          buffer.name, name, _options.case_sensitive_names);
      });
    });
    // An empty request means all string columns, so return if no requested column is in this pass
    if (pass_names.empty()) { return; }
  }
  _output_dict_column_indices = resolve_output_dict_column_indices(
    pass_names, _output_buffers, ignore_missing_columns_policy(options));
}

std::vector<std::string> hybrid_scan_reader_impl::top_level_column_names() const
{
  auto const& top_level_schema_indices = _extended_metadata->get_schema(0).children_idx;
  std::vector<std::string> names;
  names.reserve(top_level_schema_indices.size());
  std::ranges::transform(top_level_schema_indices, std::back_inserter(names), [&](auto const idx) {
    return _extended_metadata->get_schema(idx).name;
  });
  return names;
}

void hybrid_scan_reader_impl::reset_output_buffers()
{
  _output_buffers          = make_empty_like_column_buffers(_original_output_buffers_template);
  _output_buffers_template = make_empty_like_column_buffers(_original_output_buffers_template);
}

std::vector<std::vector<size_type>> hybrid_scan_reader_impl::all_row_groups(
  parquet_reader_options const& options) const
{
  return _extended_metadata->all_row_groups(options);
}

std::size_t hybrid_scan_reader_impl::total_rows_in_row_groups(
  std::span<std::vector<size_type> const> row_group_indices) const
{
  return _extended_metadata->total_rows_in_row_groups(row_group_indices);
}

void hybrid_scan_reader_impl::reset_column_selection()
{
  _selected_columns_mode.reset();
  _filter_columns_names.reset();
}

std::pair<parquet_filter_normalizer, std::vector<cudf::data_type>>
hybrid_scan_reader_impl::prepare_filter_and_output_types(parquet_reader_options const& options)
{
  CUDF_EXPECTS(options.get_filter().has_value(), "Empty input filter expression encountered");

  select_columns(read_columns_mode::FILTER_COLUMNS, options);

  // Normalize the input expression (must be done after column selection)
  auto expr_conv     = build_normalized_expression(options);
  auto output_dtypes = get_output_types(_output_buffers_template);

  return {std::move(expr_conv), std::move(output_dtypes)};
}

std::vector<std::vector<cudf::size_type>>
hybrid_scan_reader_impl::filter_row_groups_with_byte_range(
  std::span<std::vector<size_type> const> row_group_indices,
  parquet_reader_options const& options) const
{
  CUDF_EXPECTS(not row_group_indices.empty(), "Empty input row group indices encountered");

  if (options.get_skip_bytes() == 0 and not options.get_num_bytes().has_value()) {
    return std::vector<std::vector<cudf::size_type>>{row_group_indices.begin(),
                                                     row_group_indices.end()};
  }

  return _extended_metadata->filter_row_groups_with_byte_range(
    row_group_indices, options.get_skip_bytes(), options.get_num_bytes());
}

std::vector<std::vector<size_type>> hybrid_scan_reader_impl::filter_row_groups_with_stats(
  std::span<std::vector<size_type> const> row_group_indices,
  parquet_reader_options const& options,
  cuda::stream_ref stream,
  cudf::memory_resources mr)
{
  CUDF_EXPECTS(not row_group_indices.empty(), "Empty input row group indices encountered");
  auto [expr_conv, output_dtypes] = prepare_filter_and_output_types(options);

  return _extended_metadata->filter_row_groups_with_stats(row_group_indices,
                                                          output_dtypes,
                                                          _output_column_schemas,
                                                          expr_conv.get_converted_expr().value(),
                                                          stream,
                                                          mr);
}

std::pair<std::vector<dictionary_byte_range>, std::vector<cudf::size_type>>
hybrid_scan_reader_impl::dictionary_pages_byte_ranges(
  std::span<std::vector<size_type> const> row_group_indices,
  parquet_reader_options const& options,
  bool include_unbounded)
{
  CUDF_EXPECTS(not row_group_indices.empty(), "Empty input row group indices encountered");
  auto [expr_conv, output_dtypes] = prepare_filter_and_output_types(options);

  return _extended_metadata->dictionary_pages_byte_ranges(row_group_indices,
                                                          output_dtypes,
                                                          _output_column_schemas,
                                                          expr_conv.get_converted_expr().value(),
                                                          include_unbounded);
}

std::pair<std::vector<byte_range_info>, std::vector<size_type>>
hybrid_scan_reader_impl::bloom_filters_byte_ranges(
  std::span<std::vector<size_type> const> row_group_indices, parquet_reader_options const& options)
{
  CUDF_EXPECTS(not row_group_indices.empty(), "Empty input row group indices encountered");
  auto [expr_conv, output_dtypes] = prepare_filter_and_output_types(options);

  return _extended_metadata->bloom_filters_byte_ranges(row_group_indices,
                                                       output_dtypes,
                                                       _output_column_schemas,
                                                       expr_conv.get_converted_expr().value());
}

std::vector<std::vector<size_type>>
hybrid_scan_reader_impl::filter_row_groups_with_dictionary_pages(
  std::span<cudf::device_span<uint8_t const> const> dictionary_page_data,
  std::span<std::vector<size_type> const> row_group_indices,
  parquet_reader_options const& options,
  cuda::stream_ref stream,
  cudf::memory_resources mr)
{
  CUDF_EXPECTS(not row_group_indices.empty(), "Empty input row group indices encountered");
  auto [expr_conv, output_dtypes] = prepare_filter_and_output_types(options);

  // Collect literal and operator pairs for each input column with an (in)equality predicate
  auto literals_collector =
    dictionary_literals_collector{expr_conv.get_converted_expr().value().get(), output_dtypes};

  // Return early if dictionary pages cannot prune any row groups with this filter
  if (not literals_collector.can_filter()) {
    return std::vector<std::vector<size_type>>(row_group_indices.begin(), row_group_indices.end());
  }

  auto const [literals, operators] = std::move(literals_collector).get_literals_and_operators();

  // Collect schema indices of input columns with a non-empty (in)equality literal/operator vector
  std::vector<cudf::size_type> dictionary_col_schemas;
  thrust::copy_if(thrust::host,
                  _output_column_schemas.begin(),
                  _output_column_schemas.end(),
                  literals.begin(),
                  std::back_inserter(dictionary_col_schemas),
                  [](auto& dict_literals) { return not dict_literals.empty(); });

  // Prepare dictionary column chunks and decode page headers
  auto [has_compressed_data, chunks, pages] = prepare_dictionaries(
    row_group_indices, dictionary_page_data, dictionary_col_schemas, options, stream, mr);

  // Decompress dictionary pages if needed and store uncompressed buffers here
  auto decompressed_dictionary_page_data = std::optional<cuda::device_buffer<std::uint8_t>>{};
  if (has_compressed_data) {
    // Use the `decompress_page_data` utility to decompress dictionary pages (passed as pass_pages)
    decompressed_dictionary_page_data = std::get<0>(
      parquet::detail::decompress_page_data(chunks, pages, {}, {}, stream, mr.as_temporary()));
    pages.host_to_device_async(stream);
  }

  // Filter row groups using dictionary pages
  return _extended_metadata->filter_row_groups_with_dictionary_pages(
    chunks,
    pages,
    row_group_indices,
    literals,
    operators,
    output_dtypes,
    dictionary_col_schemas,
    expr_conv.get_converted_expr().value(),
    stream,
    mr);
}

std::vector<std::vector<size_type>> hybrid_scan_reader_impl::filter_row_groups_with_bloom_filters(
  std::span<cudf::device_span<uint8_t const> const> bloom_filter_data,
  std::span<std::vector<size_type> const> row_group_indices,
  parquet_reader_options const& options,
  cuda::stream_ref stream,
  cudf::memory_resources mr)
{
  CUDF_EXPECTS(not row_group_indices.empty(), "Empty input row group indices encountered");
  auto [expr_conv, output_dtypes] = prepare_filter_and_output_types(options);

  return _extended_metadata->filter_row_groups_with_bloom_filters(
    bloom_filter_data,
    row_group_indices,
    output_dtypes,
    _output_column_schemas,
    expr_conv.get_converted_expr().value(),
    stream,
    mr);
}

std::unique_ptr<cudf::column> hybrid_scan_reader_impl::build_all_true_row_mask(
  std::span<std::vector<size_type> const> row_group_indices,
  cuda::stream_ref stream,
  cudf::memory_resources mr)
{
  CUDF_EXPECTS(not row_group_indices.empty(), "Empty input row group indices encountered");

  return _extended_metadata->build_all_true_row_mask(row_group_indices, stream, mr);
}

std::unique_ptr<cudf::column> hybrid_scan_reader_impl::build_row_mask_with_page_index_stats(
  std::span<std::vector<size_type> const> row_group_indices,
  parquet_reader_options const& options,
  cuda::stream_ref stream,
  cudf::memory_resources mr)
{
  CUDF_EXPECTS(not row_group_indices.empty(), "Empty input row group indices encountered");
  auto [expr_conv, output_dtypes] = prepare_filter_and_output_types(options);

  return _extended_metadata->build_row_mask_with_page_index_stats(
    row_group_indices,
    output_dtypes,
    _output_column_schemas,
    expr_conv.get_converted_expr().value(),
    stream,
    mr);
}

std::pair<std::vector<byte_range_info>, std::vector<cudf::size_type>>
hybrid_scan_reader_impl::get_input_column_chunk_byte_ranges(
  std::span<std::vector<size_type> const> row_group_indices) const
{
  // Descriptors for all the chunks that make up the selected columns
  auto const num_input_columns = _input_columns.size();
  auto const num_row_groups    = std::accumulate(
    row_group_indices.begin(),
    row_group_indices.end(),
    std::size_t{0},
    [](std::size_t sum, auto const& row_groups) { return sum + row_groups.size(); });
  auto const num_chunks = num_row_groups * num_input_columns;

  // Association between each column chunk and its source
  auto chunk_source_map = std::vector<size_type>{};
  chunk_source_map.reserve(num_chunks);

  // Keep track of column chunk byte ranges
  auto column_chunk_byte_ranges = std::vector<byte_range_info>{};
  column_chunk_byte_ranges.reserve(num_chunks);

  std::for_each(cuda::counting_iterator<std::size_t>{0},
                cuda::counting_iterator{row_group_indices.size()},
                [&](auto const source_idx) {
                  auto const& row_groups = row_group_indices[source_idx];
                  for (auto const row_group_index : row_groups) {
                    // generate ColumnChunkDesc objects for everything to be decoded (all input
                    // columns)
                    for (auto const& col : _input_columns) {
                      // look up metadata
                      auto const& col_meta = _extended_metadata->get_column_metadata(
                        row_group_index, source_idx, col.schema_idx);

                      auto const chunk_offset =
                        (col_meta.dictionary_page_offset != 0)
                          ? std::min(col_meta.data_page_offset, col_meta.dictionary_page_offset)
                          : col_meta.data_page_offset;

                      auto const chunk_size = col_meta.total_compressed_size;
                      column_chunk_byte_ranges.emplace_back(chunk_offset, chunk_size);

                      // Map each column chunk to its column index and its source index
                      chunk_source_map.emplace_back(static_cast<size_type>(source_idx));
                    }
                  }
                });

  return {std::move(column_chunk_byte_ranges), std::move(chunk_source_map)};
}

template <read_columns_mode mode>
std::pair<std::vector<byte_range_info>, std::vector<cudf::size_type>>
hybrid_scan_reader_impl::column_chunks_byte_ranges(
  std::span<std::vector<size_type> const> row_group_indices, parquet_reader_options const& options)
{
  CUDF_EXPECTS(not row_group_indices.empty(), "Empty input row group indices encountered");

  select_columns(mode, options);
  return get_input_column_chunk_byte_ranges(row_group_indices);
}

std::pair<std::vector<byte_range_info>, std::vector<cudf::size_type>>
hybrid_scan_reader_impl::sparse_payload_pages_byte_ranges(
  std::span<std::vector<size_type> const> row_group_indices,
  cudf::column_view const& row_mask,
  parquet_reader_options const& options,
  cuda::stream_ref stream,
  cudf::memory_resources mr)
{
  CUDF_EXPECTS(row_group_indices.size() == _extended_metadata->get_num_sources(),
               "Row group source count must match the number of input sources");
  CUDF_EXPECTS(std::cmp_equal(row_mask.size(), total_rows_in_row_groups(row_group_indices)),
               "Row mask must span across all input row groups");
  CUDF_EXPECTS(row_mask.null_count() == 0,
               "Row mask must not have any nulls when planning payload pages");

  select_columns(read_columns_mode::PAYLOAD_COLUMNS, options);

  auto const column_schemas = get_column_schemas(_input_columns);
  CUDF_EXPECTS(_extended_metadata->page_index_presence(row_group_indices, column_schemas).second,
               "Page-level I/O for payload columns requires offset indexes to be present");

  auto const num_columns = _input_columns.size();
  auto const num_chunks =
    static_cast<std::size_t>(count_row_groups(row_group_indices)) * num_columns;

  // The data page mask is ordered by column (all pages of a column, then the next column) so
  // accumulate page counts per column to locate each column's portion of the mask.
  auto mask_offsets = std::vector<std::size_t>(num_columns + 1, 0);

  // For each source
  for (std::size_t source_idx = 0; source_idx < row_group_indices.size(); ++source_idx) {
    // For each row group in the source
    auto colchunk_offsets = std::vector<std::optional<size_type>>(num_columns);
    for (auto const row_group_idx : row_group_indices[source_idx]) {
      // For each selected column chunk in the row group
      auto const& row_group = _extended_metadata->get_row_group(row_group_idx, source_idx);
      for (std::size_t col_idx = 0; col_idx < num_columns; ++col_idx) {
        auto const schema_idx =
          _extended_metadata->map_schema_index(column_schemas[col_idx], source_idx);
        auto& colchunk_offset = colchunk_offsets[col_idx];
        colchunk_offset =
          parquet::detail::find_colchunk_iter_offset(row_group, schema_idx, colchunk_offset);
        // Accumulate page counts per column
        mask_offsets[col_idx + 1] +=
          row_group.columns[colchunk_offset.value()].offset_index->page_locations.size();
      }
    }
  }

  // Accumulate page counts per column
  std::partial_sum(mask_offsets.begin(), mask_offsets.end(), mask_offsets.begin());

  // Compute the data page mask
  auto const mask_size = mask_offsets.back();
  auto data_page_mask  = _extended_metadata->compute_data_page_mask(
    row_mask, row_group_indices, _input_columns, stream, mr);
  CUDF_EXPECTS(data_page_mask.empty() or data_page_mask.size() == mask_size,
               "Computed data page mask does not match offset indexes");

  // Generate page ranges (row group wise) and the corresponding source map
  auto page_ranges = std::vector<byte_range_info>{};
  auto source_map  = std::vector<cudf::size_type>{};
  page_ranges.reserve(mask_size + num_chunks);
  source_map.reserve(mask_size + num_chunks);

  // For each source
  for (std::size_t source_idx = 0; source_idx < row_group_indices.size(); ++source_idx) {
    auto colchunk_offsets = std::vector<std::optional<size_type>>(num_columns);
    // For each row group in the source
    for (auto const row_group_idx : row_group_indices[source_idx]) {
      auto const& row_group = _extended_metadata->get_row_group(row_group_idx, source_idx);
      // For each selected column chunk in the row group
      for (std::size_t col_idx = 0; col_idx < num_columns; ++col_idx) {
        auto const schema_idx =
          _extended_metadata->map_schema_index(column_schemas[col_idx], source_idx);
        auto& colchunk_offset = colchunk_offsets[col_idx];
        colchunk_offset =
          parquet::detail::find_colchunk_iter_offset(row_group, schema_idx, colchunk_offset);
        auto const& column_chunk   = row_group.columns[colchunk_offset.value()];
        auto const& page_locations = column_chunk.offset_index->page_locations;
        auto const mask_offset     = mask_offsets[col_idx];
        auto const any_data_page_retained =
          data_page_mask.empty() or
          std::any_of(data_page_mask.begin() + mask_offset,
                      data_page_mask.begin() + mask_offset + page_locations.size(),
                      cuda::std::identity{});

        // Helper lambda to add a page's byte range and source index to the output vectors
        auto add_page_range = [&](bool is_page_retained, int64_t offset, int64_t size) {
          page_ranges.emplace_back(offset, is_page_retained ? size : 0);
          source_map.push_back(static_cast<size_type>(source_idx));
        };

        // Add dictionary page range if any of the data pages are also retained
        if (auto const dict_page_range = dictionary_page_range(column_chunk);
            dict_page_range.has_value()) {
          add_page_range(any_data_page_retained, dict_page_range->first, dict_page_range->second);
        }

        // Add data page ranges
        auto mask_iter = data_page_mask.cbegin() + mask_offset;
        for (auto const& location : page_locations) {
          add_page_range(data_page_mask.empty() or *mask_iter++,
                         location.offset,
                         static_cast<int64_t>(location.compressed_page_size));
        }
        // Update the mask offset for the next column
        mask_offsets[col_idx] += page_locations.size();
      }
    }
  }

  return {std::move(page_ranges), std::move(source_map)};
}

void hybrid_scan_reader_impl::prepare_materialization(
  read_mode mode,
  read_columns_mode columns_mode,
  std::size_t chunk_read_limit,
  std::size_t pass_read_limit,
  std::span<std::vector<size_type> const> row_group_indices,
  std::span<cudf::device_span<uint8_t const> const> column_chunk_data,
  cudf::column_view const& row_mask,
  use_data_page_mask mask_data_pages,
  bool sparse_page_io,
  parquet_reader_options const& options,
  cuda::stream_ref stream,
  cudf::memory_resources mr)
{
  auto const is_all_columns = columns_mode == read_columns_mode::ALL_COLUMNS;

  CUDF_EXPECTS(not is_all_columns or not row_group_indices.empty(),
               "Empty input row group indices encountered");
  CUDF_EXPECTS(
    is_all_columns or std::cmp_equal(row_mask.size(), total_rows_in_row_groups(row_group_indices)),
    "Row mask must span across all input row groups");
  CUDF_EXPECTS(
    columns_mode != read_columns_mode::FILTER_COLUMNS or options.get_filter().has_value(),
    "Empty input filter expression encountered");
  CUDF_EXPECTS(columns_mode != read_columns_mode::PAYLOAD_COLUMNS or row_mask.null_count() == 0,
               "Row mask must not have any nulls when materializing payload column");

  reset_internal_state();
  initialize_options(options, row_group_indices.size(), stream, mr);
  select_columns(columns_mode, options);
  reset_output_buffers();
  initialize_output_dict_column_indices(columns_mode, options);

  _input_pass_read_limit   = pass_read_limit;
  _output_chunk_read_limit = chunk_read_limit;

  // Normalize the input expression (must be done after column selection)
  if (columns_mode != read_columns_mode::PAYLOAD_COLUMNS) {
    _expr_conv = build_normalized_expression(options);
  }

  // Return early if all rows are pruned
  if (not is_all_columns and are_all_rows_pruned(row_mask, stream)) {
    auto const empty_row_groups =
      std::vector<std::vector<size_type>>(row_group_indices.size(), std::vector<size_type>{});
    prepare_data(mode, empty_row_groups, {}, {});
    // Set correct number of input row groups to the output metadata
    _file_itm_data.num_input_row_groups = count_row_groups(row_group_indices);
    return;
  }

  // Mark that we are using page-level I/O for payload columns
  _sparse_page_io = sparse_page_io;

  // Check offset indexes are present for sparse payload page I/O mode
  if (_sparse_page_io) {
    auto const column_schemas = get_column_schemas(_input_columns);
    CUDF_EXPECTS(_extended_metadata->page_index_presence(row_group_indices, column_schemas).second,
                 "Page-level I/O for payload columns requires offset indexes to be present");
  }

  // Sparse page I/O infers the data page mask from the page data
  auto const retention_mask =
    (mask_data_pages == use_data_page_mask::YES and not is_all_columns and not _sparse_page_io)
      ? std::optional{row_mask}
      : std::nullopt;
  prepare_data(mode, row_group_indices, column_chunk_data, retention_mask);
}

template <read_columns_mode mode>
table_with_metadata hybrid_scan_reader_impl::materialize_table(
  std::span<std::vector<size_type> const> row_group_indices,
  std::span<cudf::device_span<uint8_t const> const> column_chunk_data,
  row_mask_view_t<mode> const& row_mask,
  use_data_page_mask mask_data_pages,
  parquet_reader_options const& options,
  cuda::stream_ref stream,
  cudf::memory_resources mr)
{
  auto constexpr sparse_page_io = false;
  prepare_materialization(read_mode::READ_ALL,
                          mode,
                          0,
                          0,
                          row_group_indices,
                          column_chunk_data,
                          row_mask,
                          mask_data_pages,
                          sparse_page_io,
                          options,
                          stream,
                          mr);

  return read_chunk_internal(read_mode::READ_ALL, mode, row_mask);
}

template <read_columns_mode mode>
void hybrid_scan_reader_impl::setup_chunked_table_materialization(
  std::size_t chunk_read_limit,
  std::size_t pass_read_limit,
  std::span<std::vector<size_type> const> row_group_indices,
  std::span<cudf::device_span<uint8_t const> const> column_chunk_data,
  cudf::column_view const& row_mask,
  use_data_page_mask mask_data_pages,
  parquet_reader_options const& options,
  cuda::stream_ref stream,
  cudf::memory_resources mr)
{
  auto constexpr sparse_page_io = false;
  prepare_materialization(read_mode::CHUNKED_READ,
                          mode,
                          chunk_read_limit,
                          pass_read_limit,
                          row_group_indices,
                          column_chunk_data,
                          row_mask,
                          mask_data_pages,
                          sparse_page_io,
                          options,
                          stream,
                          mr);
}

void hybrid_scan_reader_impl::setup_chunked_sparse_payload_materialization(
  std::size_t chunk_read_limit,
  std::size_t pass_read_limit,
  std::span<std::vector<size_type> const> row_group_indices,
  std::span<cudf::device_span<uint8_t const> const> page_data,
  cudf::column_view const& row_mask,
  parquet_reader_options const& options,
  cuda::stream_ref stream,
  cudf::memory_resources mr)
{
  auto constexpr sparse_page_io = true;
  prepare_materialization(read_mode::CHUNKED_READ,
                          read_columns_mode::PAYLOAD_COLUMNS,
                          chunk_read_limit,
                          pass_read_limit,
                          row_group_indices,
                          page_data,
                          row_mask,
                          use_data_page_mask::NO,
                          sparse_page_io,
                          options,
                          stream,
                          mr);
}

template <read_columns_mode mode>
table_with_metadata hybrid_scan_reader_impl::materialize_table_chunk(
  row_mask_view_t<mode> const& row_mask)
{
  CUDF_EXPECTS(_file_preprocessed and _selected_columns_mode.has_value(),
               "Chunking for columns not yet setup");
  CUDF_EXPECTS(_selected_columns_mode == mode,
               "Columns mode must match the one used to set up chunking",
               std::invalid_argument);

  // Reset the output buffers to their original states (right after reader construction).
  // Don't need to do it if we read the file all at once.
  if (_file_itm_data._current_input_pass < _file_itm_data.num_passes() and
      not is_first_output_chunk()) {
    _output_buffers = make_empty_like_column_buffers(_output_buffers_template);
  }

  prepare_data(read_mode::CHUNKED_READ, {}, {}, {});
  return read_chunk_internal(read_mode::CHUNKED_READ, mode, row_mask);
}

void hybrid_scan_reader_impl::update_row_mask_null_count(cudf::mutable_column_view& row_mask) const
{
  if (row_mask.nullable()) {
    row_mask.set_null_count(cudf::detail::null_count(
      row_mask.null_mask(), row_mask.offset(), row_mask.offset() + row_mask.size(), _stream));
  }
}

std::pair<std::vector<std::vector<cudf::size_type>>, std::vector<cudf::size_type>>
hybrid_scan_reader_impl::construct_row_group_passes(
  read_columns_mode columns_mode,
  std::span<std::vector<size_type> const> row_group_indices,
  std::size_t total_row_groups,
  std::size_t pass_read_limit,
  parquet_reader_options const& options)
{
  CUDF_EXPECTS(
    total_row_groups > 0, "Empty input row group indices encountered", std::invalid_argument);

  CUDF_EXPECTS(row_group_indices.size() == _extended_metadata->get_num_sources(),
               "Mismatch in the number of row group indices vectors and the number of input "
               "datasources",
               std::invalid_argument);

  if (pass_read_limit == 0) {
    return {
      std::vector<std::vector<cudf::size_type>>{row_group_indices.begin(), row_group_indices.end()},
      std::vector<cudf::size_type>{}};
  }

  CUDF_EXPECTS(
    pass_read_limit > 0, "Pass read limit must be greater than 0", std::invalid_argument);

  select_columns(columns_mode, options);

  auto row_group_ids   = std::vector<std::pair<size_type, size_type>>{};
  auto row_group_sizes = std::vector<cudf::io::parquet::detail::row_group_size_info>{};
  row_group_ids.reserve(total_row_groups);
  row_group_sizes.reserve(total_row_groups);

  std::for_each(cuda::counting_iterator<cudf::size_type>(0),
                cuda::counting_iterator<cudf::size_type>(row_group_indices.size()),
                [&](auto const source_index) {
                  for (auto const rg_index : row_group_indices[source_index]) {
                    row_group_ids.emplace_back(rg_index, source_index);
                    row_group_sizes.push_back(_extended_metadata->get_row_group_size_info(
                      rg_index, source_index, _input_columns));
                  }
                });

  auto const comp_read_limit = static_cast<std::size_t>(
    pass_read_limit * cudf::io::parquet::detail::input_limit_compression_reserve);

  auto const pass_data =
    cudf::io::parquet::detail::compute_row_group_passes(row_group_sizes, comp_read_limit, 0);

  // Convert offset-based pass boundaries back to vectors of row group indices
  auto const& offsets = pass_data.pass_row_group_offsets;
  auto passes         = std::vector<std::vector<cudf::size_type>>{};
  passes.reserve(offsets.size() - 1);
  auto row_group_source_map       = std::vector<cudf::size_type>{};
  auto const has_multiple_sources = row_group_indices.size() > 1;
  if (has_multiple_sources) { row_group_source_map.reserve(row_group_ids.size()); }
  std::transform(offsets.begin(),
                 offsets.end() - 1,
                 offsets.begin() + 1,
                 std::back_inserter(passes),
                 [&](auto const start, auto const end) {
                   auto pass = std::vector<cudf::size_type>{};
                   pass.reserve(end - start);
                   std::for_each(row_group_ids.begin() + start,
                                 row_group_ids.begin() + end,
                                 [&](auto const& row_group_id) {
                                   pass.emplace_back(row_group_id.first);
                                   if (has_multiple_sources) {
                                     row_group_source_map.emplace_back(row_group_id.second);
                                   }
                                 });
                   return pass;
                 });
  return {std::move(passes), std::move(row_group_source_map)};
}

bool hybrid_scan_reader_impl::has_next_table_chunk()
{
  CUDF_EXPECTS(_file_preprocessed, "Chunking not yet setup");
  prepare_data(read_mode::CHUNKED_READ, {}, {}, {});

  // current_input_pass will only be incremented to be == num_passes after
  // the last chunk in the last subpass in the last pass has been returned
  // if not has_more_work then check if this is the first pass in an empty
  // table and return true so it could be read once.
  return has_more_work() or is_first_output_chunk();
}

void hybrid_scan_reader_impl::reset_internal_state()
{
  _file_itm_data     = file_intermediate_data{};
  _file_preprocessed = false;
  _has_offset_index  = false;
  _pass_itm_data.reset();
  _pass_page_mask.clear();
  _subpass_page_mask.reset();
  _output_metadata.reset();
  _sparse_page_io = false;

  _options.timestamp_type     = cudf::data_type{};
  _options.ts_overflow_policy = cudf::io::overflow_policy::WRAP;
  _options.decimal_width      = type_id::EMPTY;
  _options.num_rows           = std::nullopt;
  _options.row_group_indices.clear();
  _options.use_jit_filter              = false;
  _options.case_sensitive_names        = true;
  _options.prepend_source_index_column = false;
  _options.prepend_row_index_column    = false;
  _output_dict_column_indices.clear();

  _num_sources             = 0;
  _input_pass_read_limit   = 0;
  _output_chunk_read_limit = 0;
  _strings_to_categorical  = false;
  _reader_column_schema.reset();

  _row_mask_offset = 0;

  _expr_conv = parquet_filter_normalizer{};
  _mr        = cudf::get_current_device_resource_ref();
}

void hybrid_scan_reader_impl::initialize_reader_config(parquet_reader_options const& options)
{
  // Strings may be returned as either string or categorical columns
  _strings_to_categorical = options.is_enabled_convert_strings_to_categories();

  _options.timestamp_type              = cudf::data_type{options.get_timestamp_type().id()};
  _options.ts_overflow_policy          = options.get_timestamp_overflow_policy();
  _options.decimal_width               = options.get_decimal_width();
  _options.use_jit_filter              = options.is_enabled_use_jit_filter();
  _options.case_sensitive_names        = options.is_enabled_case_sensitive_names();
  _options.prepend_source_index_column = options.is_enabled_prepend_source_index_column();
  _options.prepend_row_index_column    = options.is_enabled_prepend_row_index_column();
}

void hybrid_scan_reader_impl::initialize_options(parquet_reader_options const& options,
                                                 std::size_t num_sources,
                                                 cuda::stream_ref stream,
                                                 cudf::memory_resources mr)
{
  // Binary columns can be read as binary or strings
  _reader_column_schema = options.get_column_schema();

  _num_sources = num_sources;

  // CUDA stream to use for internal operations
  _stream = stream;

  // Device memory resource to use for allocations
  _mr = mr;
}

parquet_filter_normalizer hybrid_scan_reader_impl::build_normalized_expression(
  parquet_reader_options const& options)
{
  if (not options.get_filter().has_value()) { return parquet_filter_normalizer{}; }

  table_metadata metadata;
  populate_metadata(metadata);
  auto expr_conv =
    parquet_filter_normalizer(options.get_filter(),
                              metadata,
                              _extended_metadata->get_schema_tree(),
                              options,
                              get_column_path_resolver(options.is_enabled_case_sensitive_names()));
  CUDF_EXPECTS(expr_conv.get_converted_expr().has_value(),
               "Columns names in filter expression must be convertible to index references");
  return expr_conv;
}

void hybrid_scan_reader_impl::prepare_data(
  read_mode mode,
  std::span<std::vector<size_type> const> row_group_indices,
  std::span<cudf::device_span<uint8_t const> const> column_chunk_data,
  std::optional<cudf::column_view> row_mask)
{
  // if we have not preprocessed at the whole-file level, do that now
  if (not _file_preprocessed) {
    // setup file level information
    // - read row group information
    // - setup information on (parquet) chunks
    // - compute schedule of input passes
    prepare_row_groups(read_mode::READ_ALL, row_group_indices);
  }

  // Compute data page mask from the row (retention) mask
  auto data_page_mask = thrust::host_vector<bool>{};
  if (_has_offset_index and row_mask.has_value() and not _sparse_page_io) {
    data_page_mask = _extended_metadata->compute_data_page_mask(
      row_mask.value(), row_group_indices, _input_columns, _stream, _mr);
  }

  // handle any chunking work (ratcheting through the subpasses and chunks within
  // our current pass) if in bounds
  if (_file_itm_data._current_input_pass < _file_itm_data.num_passes()) {
    handle_chunking(mode, column_chunk_data, data_page_mask, row_mask);
  }
}

template <typename RowMaskView>
table_with_metadata hybrid_scan_reader_impl::read_chunk_internal(read_mode mode,
                                                                 read_columns_mode columns_mode,
                                                                 RowMaskView row_mask)
{
  // Use the main reader's function for reading all columns
  if (columns_mode == read_columns_mode::ALL_COLUMNS) {
    auto result = reader_impl::read_chunk_internal(mode);
    // Main reader does not update the output chunk produced flag so do it here
    _output_chunk_produced = true;
    return result;
  }

  // A non-empty row mask copies the surviving rows to the output, so columns are temporary until
  // then
  auto const intermediate_mr = row_mask.is_empty() ? _mr : _mr.as_temporary();

  // If `_output_metadata` has been constructed, just copy it over.
  auto out_metadata = _output_metadata ? table_metadata{*_output_metadata} : table_metadata{};
  out_metadata.schema_info.resize(_output_buffers.size());

  // output cudf columns as determined by the top level schema
  auto out_columns = std::vector<std::unique_ptr<column>>{};
  out_columns.reserve(_output_buffers.size());

  // Copy number of total input row groups and number of surviving row groups from predicate
  // pushdown.
  out_metadata.num_input_row_groups = _file_itm_data.num_input_row_groups;
  // Copy the number surviving row groups from each predicate pushdown only if the filter has value
  if (_expr_conv.get_converted_expr().has_value()) {
    out_metadata.num_row_groups_after_stats_filter =
      _file_itm_data.surviving_row_groups.after_stats_filter;
    out_metadata.num_row_groups_after_bloom_filter =
      _file_itm_data.surviving_row_groups.after_bloom_filter;
  }

  // no work to do (this can happen on the first pass if we have no rows to read)
  if (!has_more_work()) {
    // Empty dataframe case: Simply initialize to a list of zeros
    out_metadata.num_rows_per_source =
      std::vector<std::size_t>(_file_itm_data.num_rows_per_source.size(), 0);

    // Finalize output
    return finalize_output(columns_mode, out_metadata, out_columns, row_mask, _mr);
  }

  auto& pass            = *_pass_itm_data;
  auto& subpass         = *pass.subpass;
  auto const& read_info = subpass.output_chunk_read_info[subpass.current_output_chunk];

  // computes:
  // PageNestingInfo::batch_size for each level of nesting, for each page, taking row bounds into
  // account. PageInfo::skipped_values, which tells us where to start decoding in the input to
  // respect the user bounds. It is only necessary to do this second pass if uses_custom_row_bounds
  // is set (if the user has specified artificial bounds).
  if (uses_custom_row_bounds(mode)) {
    compute_page_sizes(subpass.pages,
                       pass.chunks,
                       subpass_page_mask_span(),
                       read_info.skip_rows,
                       read_info.num_rows,
                       false,  // num_rows is already computed
                       pass.level_type_size,
                       _stream);
  }

  // preprocess strings
  preprocess_chunk_strings(mode, read_info);

  // Allocate memory buffers for the output columns.
  allocate_columns(mode, read_info.skip_rows, read_info.num_rows, intermediate_mr);

  // Parse data into the output buffers.
  decode_page_data(mode, read_info.skip_rows, read_info.num_rows);

  // Create the final output cudf columns.
  for (std::size_t i = 0; i < _output_buffers.size(); ++i) {
    auto const metadata = output_column_schema(i);
    // Only construct `out_metadata` if `_output_metadata` has not been cached.
    if (!_output_metadata) {
      column_name_info& col_name = out_metadata.schema_info[i];
      out_columns.emplace_back(make_column(_output_buffers[i], &col_name, metadata, _stream));
    } else {
      out_columns.emplace_back(make_column(_output_buffers[i], nullptr, metadata, _stream));
    }
  }

  out_columns = cudf::structs::detail::enforce_null_consistency(
    std::move(out_columns), _stream, intermediate_mr.get_output_mr());

  // Compute the output number of rows per source
  if (mode == read_mode::CHUNKED_READ) {
    out_metadata.num_rows_per_source =
      calculate_output_num_rows_per_source(read_info.skip_rows, read_info.num_rows);
  } else {
    // Move is okay here as we are reading in one go.
    out_metadata.num_rows_per_source = std::move(_file_itm_data.num_rows_per_source);
  }

  // Add empty columns if needed. Filter output columns based on filter.
  return finalize_output(columns_mode, out_metadata, out_columns, row_mask, _mr);
}

template <typename RowMaskView>
table_with_metadata hybrid_scan_reader_impl::finalize_output(
  read_columns_mode columns_mode,
  table_metadata& out_metadata,
  std::vector<std::unique_ptr<column>>& out_columns,
  RowMaskView row_mask,
  cudf::memory_resources mr)
{
  // Columns are intermediate until a filter copies the surviving rows to the output
  auto const intermediate_mr = row_mask.is_empty() ? mr : mr.as_temporary();

  // Create empty columns as needed (this can happen if we've ended up with no actual data to
  // read)
  for (std::size_t i = out_columns.size(); i < _output_buffers.size(); ++i) {
    auto const buffer_mr = is_intermediate_column(_output_buffers[i], i)
                             ? intermediate_mr.get_temporary_mr()
                             : intermediate_mr.get_output_mr();
    if (!_output_metadata) {
      column_name_info& col_name = out_metadata.schema_info[i];
      out_columns.emplace_back(
        io::detail::empty_like(_output_buffers[i], &col_name, _stream, buffer_mr));
    } else {
      out_columns.emplace_back(
        io::detail::empty_like(_output_buffers[i], nullptr, _stream, buffer_mr));
    }
  }

  if (!_output_metadata) {
    populate_metadata(out_metadata);
    // Finally, save the output table metadata into `_output_metadata` for reuse next time.
    _output_metadata = std::make_unique<table_metadata>(out_metadata);
  }

  // Row-range of the current output chunk relative to the current row group selection.
  auto const read_info =
    (_file_itm_data._current_input_pass < _file_itm_data.num_passes())
      ? _pass_itm_data->subpass
          ->output_chunk_read_info[_pass_itm_data->subpass->current_output_chunk]
      : cudf::io::parquet::detail::row_range{0, 0};

  // advance output chunk/subpass/pass info for non-empty tables if and only if we are in bounds
  if (_file_itm_data._current_input_pass < _file_itm_data.num_passes()) {
    auto& pass    = *_pass_itm_data;
    auto& subpass = *pass.subpass;
    subpass.current_output_chunk++;
  }

  // increment the output chunk count
  _file_itm_data._output_chunk_count++;

  // Prepend the source and row index columns to filter columns only
  if (columns_mode == read_columns_mode::FILTER_COLUMNS) {
    if (_options.prepend_row_index_column) {
      out_columns.emplace(out_columns.begin(),
                          parquet::detail::synthesize_row_index_column(
                            _file_itm_data.row_groups, read_info, _stream, intermediate_mr));
      out_metadata.schema_info.emplace(out_metadata.schema_info.begin(),
                                       column_name_info{.name = "row_index", .is_nullable = false});
    }
    if (_options.prepend_source_index_column) {
      out_columns.emplace(out_columns.begin(),
                          parquet::detail::synthesize_source_index_column(
                            out_metadata.num_rows_per_source, _stream, intermediate_mr));
      out_metadata.schema_info.emplace(
        out_metadata.schema_info.begin(),
        column_name_info{.name = "source_index", .is_nullable = false});
    }
  }

  auto const num_prepended_columns =
    columns_mode == read_columns_mode::FILTER_COLUMNS
      ? static_cast<std::size_t>(_options.prepend_source_index_column) +
          static_cast<std::size_t>(_options.prepend_row_index_column)
      : std::size_t{0};

  // Create a table from the output columns.
  auto read_table = std::make_unique<table>(std::move(out_columns));

  // If the input row mask is empty, all rows are pruned anyway.
  if (row_mask.is_empty()) {
    _output_chunk_produced = true;
    return {encode_output_dict_columns(std::move(read_table), num_prepended_columns, _stream, mr),
            std::move(out_metadata)};
  }

  CUDF_EXPECTS(row_mask.type().id() == type_id::BOOL8, "Input row mask must be a boolean column");

  // Get the current row mask offset
  auto const mask_offset = _row_mask_offset;
  // Update the row mask offset and the output chunk produced flag
  _row_mask_offset += read_table->num_rows();
  _output_chunk_produced = true;

  // Clear the number of rows per source as it is not valid after filtering
  out_metadata.num_rows_per_source.clear();

  // For filter columns, apply the filter expression and update the input row mask
  if constexpr (std::is_same_v<RowMaskView, cudf::mutable_column_view>) {
    CUDF_EXPECTS(columns_mode == read_columns_mode::FILTER_COLUMNS, "Invalid read mode");

    // Evaluate the filter with column references adjusted for any prepended columns.
    auto final_row_mask = compute_row_filter(read_table->view());
    CUDF_EXPECTS(final_row_mask->view().type().id() == type_id::BOOL8,
                 "Predicate filter should return a boolean");

    // Update the input row mask to reflect the final row mask.
    update_row_mask(final_row_mask->view(), row_mask, mask_offset, _stream);
  } else {
    CUDF_EXPECTS(columns_mode == read_columns_mode::PAYLOAD_COLUMNS, "Invalid read mode");
  }

  CUDF_EXPECTS(mask_offset + read_table->num_rows() <= row_mask.size(),
               "Encountered invalid sized row mask to apply");

  // Apply the corresponding range of the row mask to the table
  auto const effective_row_mask = cudf::detail::slice(
    cudf::column_view{row_mask}, mask_offset, mask_offset + read_table->num_rows(), _stream);
  auto filtered_columns = filter_output_columns(
    read_table->view(), effective_row_mask, num_prepended_columns, _stream, mr);
  // Release the decoded input before encoding
  read_table.reset();
  return {
    encode_output_dict_columns(
      std::make_unique<table>(std::move(filtered_columns)), num_prepended_columns, _stream, mr),
    std::move(out_metadata)};
}

void hybrid_scan_reader_impl::set_pass_page_mask(std::span<bool const> data_page_mask)
{
  auto const& pass   = _pass_itm_data;
  auto const& chunks = pass->chunks;

  _pass_page_mask        = cudf::detail::make_empty_host_vector<bool>(pass->pages.size(), _stream);
  auto const num_columns = _input_columns.size();

  // Handle the empty page mask case
  if (data_page_mask.empty()) {
    std::ranges::fill(_pass_page_mask, true);
    return;
  }

  std::size_t num_inserted_data_pages = 0;
  std::for_each(
    cuda::counting_iterator<std::size_t>{0},
    cuda::counting_iterator{_input_columns.size()},
    [&](auto col_idx) {
      for (std::size_t chunk_idx = col_idx; chunk_idx < chunks.size(); chunk_idx += num_columns) {
        // Number of data pages in this column chunk
        auto const num_data_pages_this_col_chunk = chunks[chunk_idx].num_data_pages;

        // Make sure we have enough page mask for this column chunk
        CUDF_EXPECTS(
          data_page_mask.size() >= num_inserted_data_pages + num_data_pages_this_col_chunk,
          "Encountered invalid data page mask size");

        // Insert a true value for each dictionary page
        _pass_page_mask.insert(_pass_page_mask.end(), chunks[chunk_idx].num_dict_pages, true);

        // Insert page mask for this column chunk
        _pass_page_mask.insert(
          _pass_page_mask.end(),
          data_page_mask.begin() + num_inserted_data_pages,
          data_page_mask.begin() + num_inserted_data_pages + num_data_pages_this_col_chunk);
        // Update the number of inserted data pages
        num_inserted_data_pages += num_data_pages_this_col_chunk;
      }
    });

  // Make sure we inserted exactly the number of pages for this pass
  CUDF_EXPECTS(_pass_page_mask.size() == pass->pages.size(),
               "Encountered mismatch in number of pass pages and page mask size");

  // Mark output buffers nullable when page pruning produces nulls
  mark_buffers_nullable_for_pruned_pages();
}

thrust::host_vector<bool> hybrid_scan_reader_impl::compute_data_page_mask_with_page_headers(
  cudf::column_view const& row_mask)
{
  auto const& pass = *_pass_itm_data;

  // Return an empty vector if all rows are required
  if (are_all_rows_retained(row_mask, _stream, _mr)) { return thrust::host_vector<bool>{}; }

  std::vector<cudf::size_type> page_row_offsets;
  page_row_offsets.reserve(pass.pages.size() * 2);

  // Maps each data page to its flat-page range; -1 keeps nested pages enabled.
  std::vector<cudf::size_type> row_range_map;
  row_range_map.reserve(pass.pages.size());

  cudf::size_type previous_chunk_idx = -1;
  auto max_page_size                 = cudf::size_type{0};

  for (auto const& page : pass.pages) {
    // Ignore dictionary pages altogether
    if (page.flags & parquet::detail::PAGEINFO_FLAGS_DICTIONARY) { continue; }

    auto const& chunk = pass.chunks[page.chunk_idx];

    // Don't prune list column pages as rows may span page boundaries when offset index isn't
    // present.
    if (chunk.max_level[parquet::detail::level_type::REPETITION] > 0) {
      row_range_map.push_back(-1);
      continue;
    }

    auto const page_start = chunk.start_row + page.chunk_row;
    auto const page_end   = page_start + page.num_rows;
    max_page_size         = std::max<cudf::size_type>(max_page_size, page_end - page_start);

    // Starting a new column chunk. Push page start row
    if (page.chunk_idx != previous_chunk_idx) {
      page_row_offsets.push_back(page_start);
      previous_chunk_idx = page.chunk_idx;
    }

    // Push row range index and page end row
    row_range_map.push_back(page_row_offsets.size() - 1);
    page_row_offsets.push_back(page_end);
  }

  auto data_page_mask = thrust::host_vector<bool>{};

  // Compute the row range mask
  CUDF_EXPECTS(std::cmp_equal(row_mask.size(), pass.num_rows),
               "Row mask must span across all rows in the pass");
  auto const row_range_mask =
    compute_row_range_selection_mask(row_mask, page_row_offsets, max_page_size, _stream, _mr);

  if (row_range_mask.empty()) { return data_page_mask; }

  CUDF_EXPECTS(row_range_mask.size() == page_row_offsets.size() - 1,
               "Encountered invalid row range mask size");

  data_page_mask.reserve(row_range_map.size());

  // Scatter row range results while retaining list column pages.
  for (auto const range_idx : row_range_map) {
    data_page_mask.push_back(range_idx < 0 ? true : row_range_mask[range_idx]);
  }
  return data_page_mask;
}

void hybrid_scan_reader_impl::set_sparse_pass_page_mask(
  std::span<cudf::device_span<uint8_t const> const> page_data)
{
  auto const& pass   = _pass_itm_data;
  auto const& chunks = pass->chunks;

  _pass_page_mask = cudf::detail::make_empty_host_vector<bool>(pass->pages.size(), _stream);

  // Find the first logical page-data span for every column chunk.
  auto page_offsets = std::vector<std::size_t>{};
  page_offsets.reserve(chunks.size());
  auto const num_logical_pages = std::accumulate(
    chunks.begin(), chunks.end(), std::size_t{0}, [&](auto offset, auto const& chunk) {
      page_offsets.push_back(offset);
      return offset + chunk.num_dict_pages + chunk.num_data_pages;
    });
  CUDF_EXPECTS(page_data.size() == num_logical_pages,
               "Sparse page span count does not match the number of logical pages");

  auto const num_columns = _input_columns.size();
  // Build the internal mask in column/chunk order.
  std::for_each(
    cuda::counting_iterator<std::size_t>{0},
    cuda::counting_iterator{num_columns},
    [&](auto col_idx) {
      for (std::size_t chunk_idx = col_idx; chunk_idx < chunks.size(); chunk_idx += num_columns) {
        auto const& chunk        = chunks[chunk_idx];
        auto const data_page_idx = page_offsets[chunk_idx] + chunk.num_dict_pages;
        auto const data_page_end = data_page_idx + chunk.num_data_pages;

        // Retain a dictionary whenever the column chunk has a retained data page.
        if (chunk.num_dict_pages > 0) {
          _pass_page_mask.push_back(std::any_of(page_data.begin() + data_page_idx,
                                                page_data.begin() + data_page_end,
                                                [](auto const& page) { return not page.empty(); }));
        }
        // Insert page-mask values directly from the corresponding data-page spans.
        std::transform(page_data.begin() + data_page_idx,
                       page_data.begin() + data_page_end,
                       std::back_inserter(_pass_page_mask),
                       [](auto const& page) { return not page.empty(); });
      }
    });
  // Make sure we inserted exactly the number of pages for this pass.
  CUDF_EXPECTS(_pass_page_mask.size() == pass->pages.size(),
               "Encountered mismatch in number of pass pages and page mask size");

  // Mark output buffers nullable when page pruning produces nulls
  mark_buffers_nullable_for_pruned_pages();
}

// Explicit template instantiations for the read columns modes
#define INSTANTIATE_HYBRID_SCAN_COLUMNS_APIS(mode)                                     \
  template std::pair<std::vector<byte_range_info>, std::vector<cudf::size_type>>       \
  hybrid_scan_reader_impl::column_chunks_byte_ranges<mode>(                            \
    std::span<std::vector<size_type> const>, parquet_reader_options const&);           \
  template table_with_metadata hybrid_scan_reader_impl::materialize_table<mode>(       \
    std::span<std::vector<size_type> const>,                                           \
    std::span<cudf::device_span<uint8_t const> const>,                                 \
    row_mask_view_t<mode> const&,                                                      \
    use_data_page_mask,                                                                \
    parquet_reader_options const&,                                                     \
    cuda::stream_ref,                                                                  \
    cudf::memory_resources);                                                           \
  template void hybrid_scan_reader_impl::setup_chunked_table_materialization<mode>(    \
    std::size_t,                                                                       \
    std::size_t,                                                                       \
    std::span<std::vector<size_type> const>,                                           \
    std::span<cudf::device_span<uint8_t const> const>,                                 \
    cudf::column_view const&,                                                          \
    use_data_page_mask,                                                                \
    parquet_reader_options const&,                                                     \
    cuda::stream_ref,                                                                  \
    cudf::memory_resources);                                                           \
  template table_with_metadata hybrid_scan_reader_impl::materialize_table_chunk<mode>( \
    row_mask_view_t<mode> const&);

INSTANTIATE_HYBRID_SCAN_COLUMNS_APIS(read_columns_mode::FILTER_COLUMNS)
INSTANTIATE_HYBRID_SCAN_COLUMNS_APIS(read_columns_mode::PAYLOAD_COLUMNS)
INSTANTIATE_HYBRID_SCAN_COLUMNS_APIS(read_columns_mode::ALL_COLUMNS)

#undef INSTANTIATE_HYBRID_SCAN_COLUMNS_APIS

}  // namespace cudf::io::parquet::hybrid_scan::detail
