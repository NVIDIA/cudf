/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "compression_common.hpp"
#include "io/utilities/time_utils.hpp"
#include "io_test_utils.hpp"
#include "parquet_common.hpp"
#include "parquet_delta_test_utils.hpp"

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/io_metadata_utilities.hpp>
#include <cudf_test/iterator_utilities.hpp>
#include <cudf_test/memory_resource_utilities.hpp>
#include <cudf_test/table_utilities.hpp>
#include <cudf_test/type_list_utilities.hpp>
#include <cudf_test/type_lists.hpp>

#include <cudf/ast/expressions.hpp>
#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/io/experimental/parquet_footer.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/io/parquet_metadata.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/reshape.hpp>
#include <cudf/scalar/scalar_factories.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/table/equality.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/transform.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/concepts.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <cuda/iterator>
#include <cuda/std/type_traits>

#include <src/io/parquet/parquet_gpu.hpp>
#include <src/io/parquet/stats_filter_helpers.hpp>
#include <src/io/utilities/base64_utilities.hpp>

#include <algorithm>
#include <array>
#include <cstring>
#include <format>
#include <functional>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <locale>
#include <memory>
#include <numeric>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>

using ParquetDecompressionTest = DecompressionTest<ParquetReaderTest>;

namespace {

// Turns the nz map decode path off ("0") or on ("1").
constexpr char const* nz_map_env_var = "LIBCUDF_PARQUET_NZ_MAP";

// Strings per batch in `decode_delta_byte_array_kernel_with_nz_map`; keep the two equal.
constexpr int nz_map_dba_batch_size = 576;

void expect_column_encoding(cudf::io::parquet::FileMetaData const& metadata,
                            size_t column_index,
                            cudf::io::parquet::Encoding encoding)
{
  SCOPED_TRACE(column_index);
  for (auto const& row_group : metadata.row_groups) {
    auto const& encodings = row_group.columns.at(column_index).meta_data.encodings;
    EXPECT_NE(std::ranges::find(encodings, encoding), encodings.end());
  }
}

auto page_boundary_slices(cudf::size_type const num_rows)
{
  return std::array<std::pair<cudf::size_type, cudf::size_type>, 5>{
    {{0, num_rows}, {31, 3}, {32, 3}, {33, 3}, {255, 2}}};
}

/**
 * @brief Returns options that read `num_rows` rows, or every row if empty, from row `skip_rows` of
 * the Parquet file in `buffer`.
 */
cudf::io::parquet_reader_options buffer_reader_options(std::vector<char> const& buffer,
                                                       cudf::size_type skip_rows,
                                                       std::optional<cudf::size_type> num_rows)
{
  auto opts = cudf::io::parquet_reader_options::builder(
                cudf::io::source_info{cudf::host_span{
                  reinterpret_cast<std::byte const*>(buffer.data()), buffer.size()}})
                .skip_rows(skip_rows)
                .build();
  if (num_rows) { opts.set_num_rows(*num_rows); }
  return opts;
}

/**
 * @brief Reads `options` with a chunked reader and concatenates the output chunks.
 *
 * Fails the test if the read returns fewer than two chunks.
 */
std::unique_ptr<cudf::table> read_chunked(cudf::io::parquet_reader_options const& options,
                                          std::size_t chunk_read_limit,
                                          std::size_t pass_read_limit)
{
  auto reader = cudf::io::chunked_parquet_reader(chunk_read_limit, pass_read_limit, options);
  std::vector<std::unique_ptr<cudf::table>> chunks;
  while (reader.has_next()) {
    chunks.push_back(reader.read_chunk().tbl);
  }
  EXPECT_GT(chunks.size(), 1);
  std::vector<cudf::table_view> views;
  views.reserve(chunks.size());
  for (auto const& c : chunks) {
    views.push_back(c->view());
  }
  return cudf::concatenate(views);
}

}  // namespace

TEST_F(ParquetReaderTest, ReadUsesMemoryResources)
{
  auto constexpr num_rows = 10'000;
  auto const sequence     = cuda::counting_iterator<int32_t>{0};
  auto const valids       = cuda::transform_iterator(sequence, [](auto i) { return i % 7 != 0; });
  auto const strings =
    cuda::transform_iterator(sequence, [](auto i) { return "value_" + std::to_string(i % 100); });
  auto const offsets = cuda::transform_iterator(sequence, [](auto i) { return 2 * i; });

  // Nullable INT32, STRING, DECIMAL32 and LIST<DECIMAL32> columns
  cudf::test::fixed_width_column_wrapper<int32_t> ints(sequence, sequence + num_rows, valids);
  cudf::test::strings_column_wrapper strs(strings, strings + num_rows, valids);
  cudf::test::fixed_point_column_wrapper<int32_t> decimals(
    sequence, sequence + num_rows, valids, numeric::scale_type{-2});
  cudf::test::fixed_width_column_wrapper<int32_t> list_offsets(offsets, offsets + num_rows + 1);
  cudf::test::fixed_point_column_wrapper<int32_t> list_decimals(
    sequence, sequence + 2 * num_rows, numeric::scale_type{-2});
  auto const lists =
    cudf::make_lists_column(num_rows,
                            list_offsets.release(),
                            list_decimals.release(),
                            0,
                            cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

  auto const input    = cudf::table_view{{ints, strs, decimals, *lists}};
  auto input_metadata = cudf::io::table_input_metadata{input};
  input_metadata.column_metadata[1].set_encoding(cudf::io::column_encoding::DELTA_BYTE_ARRAY);
  auto const filepath = temp_env->get_temp_filepath("ReadUsesMemoryResources.parquet");
  cudf::io::write_parquet(
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, input)
      .metadata(std::move(input_metadata))
      .compression(cudf::io::compression_type::SNAPPY)
      .dictionary_policy(cudf::io::dictionary_policy::NEVER)
      .row_group_size_rows(num_rows / 4)
      .max_page_size_rows(num_rows / 16)
      .build());

  // Reads with distinct output and temporary resources. The output resource must allocate the
  // returned table and nothing else.
  auto const expect_read_uses_memory_resources = [](cudf::io::parquet_reader_options const& options,
                                                    bool guard_current_resource = true) {
    auto const stream   = cudf::test::get_default_stream();
    auto const expected = cudf::io::read_parquet(options, stream);

    cudf::test::memory_resource_test_harness harness;
    {
      auto const result = [&] {
        if (not guard_current_resource) {
          return cudf::io::read_parquet(options, stream, harness.resources());
        }
        auto const scope = harness.fail_on_current_device_resource_use();
        auto result      = cudf::io::read_parquet(options, stream, harness.resources());
        harness.synchronize(stream);
        return result;
      }();
      harness.expect_resource_usage(result.tbl->alloc_size(),
                                    {cudf::test::output_allocation_expectation::EXACT,
                                     cudf::test::temporary_allocation_expectation::SOME},
                                    stream);
      CUDF_TEST_EXPECT_TABLES_EQUAL(expected.tbl->view(), result.tbl->view());
    }
    harness.expect_no_live_allocations(stream);
  };

  auto literal_value = cudf::numeric_scalar<int32_t>(num_rows / 3);
  auto literal       = cudf::ast::literal(literal_value);
  auto col_ref       = cudf::ast::column_reference(0);
  auto filter        = cudf::ast::operation(cudf::ast::ast_operator::LESS, col_ref, literal);

  auto const builder = [&] {
    return cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath});
  };
  {
    SCOPED_TRACE("plain");
    expect_read_uses_memory_resources(builder().build());
  }
  {
    SCOPED_TRACE("delta byte array with skipped rows");
    expect_read_uses_memory_resources(builder().skip_rows(7).build());
  }
  {
    // The shared dictionary encoder still allocates row-comparison scratch from the current
    // resource.
    SCOPED_TRACE("decimal cast, dictionary output and synthetic columns");
    expect_read_uses_memory_resources(builder()
                                        .decimal_width(cudf::type_id::DECIMAL128)
                                        .dict32_encoded_columns({})
                                        .prepend_row_index_column(true)
                                        .prepend_source_index_column(true)
                                        .build(),
                                      false);
  }
  {
    // The STRING column is read as binary, which is not dictionary encoded
    SCOPED_TRACE("dictionary output with binary");
    std::vector<cudf::io::reader_column_schema> schema(4);
    schema[1].set_convert_binary_to_strings(false);
    schema[3] = cudf::io::reader_column_schema(1);
    expect_read_uses_memory_resources(
      builder().dict32_encoded_columns({}).set_column_schema(schema).build());
  }
  {
    // The shared AST evaluator still allocates its table device view from the current resource.
    SCOPED_TRACE("filter");
    expect_read_uses_memory_resources(builder().filter(filter).build(), false);
  }
  {
    // Both AST evaluation and dictionary encoding still use the current resource.
    SCOPED_TRACE("filter with decimal cast, dictionary output and synthetic columns");
    expect_read_uses_memory_resources(builder()
                                        .filter(filter)
                                        .decimal_width(cudf::type_id::DECIMAL128)
                                        .dict32_encoded_columns({})
                                        .prepend_row_index_column(true)
                                        .prepend_source_index_column(true)
                                        .build(),
                                      false);
  }
}

TEST_F(ParquetReaderTest, ManyTinyStringPages)
{
  // This is a regression test for a ptxas codegen bug (not a race) and for the page-header
  // overflow path that is mostly host logic. It takes hours when racecheck is used.
  if (getenv("LIBCUDF_RACECHECK_ENABLED")) { GTEST_SKIP() << "Takes hours under racecheck"; }

  // This creates enough pages to cross the scan-by-key tile boundary implicated in
  // https://github.com/NVIDIA/cccl/issues/11167, and more pages than the reader records while
  // counting page headers without an offset index (1M).
  // More column chunks parallelize page setup and header discovery without reducing page coverage.
  constexpr cudf::size_type source_rows       = 300'000;
  constexpr cudf::size_type num_columns       = 64;
  constexpr cudf::size_type slices_per_source = num_columns / 4;
  constexpr cudf::size_type num_rows          = source_rows / slices_per_source;
  static_assert(source_rows % slices_per_source == 0);

  std::vector<std::string> values;
  values.reserve(source_rows);
  for (cudf::size_type i = 0; i < source_rows; ++i) {
    values.push_back(std::to_string(i) + std::string(static_cast<std::size_t>(i % 12), 'a'));
  }
  cudf::test::strings_column_wrapper strings(values.begin(), values.end());
  // Reuse every original string four times, as before, while shortening each column chunk.
  std::vector<cudf::size_type> boundaries;
  for (cudf::size_type i = 0; i < slices_per_source; ++i) {
    boundaries.push_back(i * num_rows);
    boundaries.push_back((i + 1) * num_rows);
  }
  auto const slices = cudf::slice(strings, boundaries);
  std::vector<cudf::column_view> columns;
  for (cudf::size_type i = 0; i < num_columns; ++i) {
    columns.push_back(slices[i % slices_per_source]);
  }
  cudf::table_view const input{columns};

  auto const filepath = temp_env->get_temp_filepath("ManyTinyStringPages.parquet");
  auto const write_options =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, input)
      .compression(cudf::io::compression_type::NONE)
      .dictionary_policy(cudf::io::dictionary_policy::NEVER)
      .row_group_size_rows(num_rows)
      .max_page_size_rows(1)
      .max_page_fragment_size(1)
      .build();
  cudf::io::write_parquet(write_options);

  auto const read_options =
    cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath}).build();
  auto const result = cudf::io::read_parquet(read_options);

  CUDF_TEST_EXPECT_TABLES_EQUAL(input, result.tbl->view());
}

TEST_F(ParquetReaderTest, PlainStringOffsetsAcrossPageGroups)
{
  constexpr cudf::size_type num_rows  = 1027;
  constexpr cudf::size_type page_rows = 37;
  std::vector<std::string> short_values;
  std::vector<std::string> long_values;
  std::vector<bool> validity;
  for (cudf::size_type i = 0; i < num_rows; ++i) {
    // Keep the page's average length below the buffering cutoff, but put a prefix
    // near the 1 KiB refill boundary. Other lengths vary the prefix alignment.
    auto const length = i % page_rows == 0 ? 1019 + (i / page_rows) % 3 : (i * 17) % 49;
    short_values.emplace_back(length, static_cast<char>('a' + i % 26));
    long_values.emplace_back(256 + i % 64, static_cast<char>('A' + i % 26));
    validity.push_back((i / page_rows) % 7 != 2 && i % 11 != 0);
  }
  cudf::test::strings_column_wrapper short_strings(short_values.begin(), short_values.end());
  cudf::test::strings_column_wrapper nullable_strings(
    short_values.begin(), short_values.end(), validity.begin());
  cudf::test::strings_column_wrapper long_strings(long_values.begin(), long_values.end());
  cudf::table_view const input{{short_strings, nullable_strings, long_strings}};

  auto const filepath = temp_env->get_temp_filepath("PlainStringOffsetsAcrossPageGroups.parquet");
  auto const write_options =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, input)
      .compression(cudf::io::compression_type::NONE)
      .dictionary_policy(cudf::io::dictionary_policy::NEVER)
      .row_group_size_rows(num_rows)
      .max_page_size_rows(page_rows)
      .max_page_fragment_size(page_rows)
      .build();
  cudf::io::write_parquet(write_options);

  // Exercise a partial final page group, and crops spanning page boundaries.
  for (auto const& [first, count] : std::array<std::pair<cudf::size_type, cudf::size_type>, 4>{
         {{0, num_rows}, {36, 5}, {38, 77}, {996, 31}}}) {
    SCOPED_TRACE(first);
    auto const read_options =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
        .skip_rows(first)
        .num_rows(count)
        .build();
    auto const result   = cudf::io::read_parquet(read_options);
    auto const expected = cudf::slice(input, {first, first + count});
    CUDF_TEST_EXPECT_TABLES_EQUAL(expected.front(), result.tbl->view());
  }
}

// TODO: delete this test once `LIBCUDF_PARQUET_NZ_MAP` is removed.
//
// This test reads one file twice, with the nz map off and then on, and requires the two to agree.
TEST_F(ParquetReaderTest, NzMapMatchesLevelDecoder)
{
  // The nz map is a second decode path selected by an env var: the same file must read
  // identically with it on and off.
  //
  // One column per encoding that has a consumer at this point in the series, both nullable so
  // that the map itself is exercised. A required column gets one too, but takes the consumer's
  // identity-map path, where no map is allocated.
  constexpr int num_rows = 50000;
  auto const values      = cudf::detail::make_counting_transform_iterator(
    0, [](auto i) { return static_cast<int32_t>(i * 3 - 7); });
  auto const valids =
    cudf::detail::make_counting_transform_iterator(0, [](auto i) { return (i % 7) != 0; });
  cudf::test::fixed_width_column_wrapper<int32_t> const nullable_col{
    values, values + num_rows, valids};
  // A required column takes the consumer's identity-map path: the producer writes no `nz_idx` and
  // the consumer derives the position from the rank alone.
  cudf::test::fixed_width_column_wrapper<int32_t> const required_col(values, values + num_rows);
  // Optional but with no null in it. `maybe_has_nulls` short-circuits, so the producer returns
  // early with `nz_idx` allocated and the null mask left to the all-valid fill.
  auto const all_valid =
    cudf::detail::make_counting_transform_iterator(0, [](auto) { return true; });
  cudf::test::fixed_width_column_wrapper<int32_t> const no_nulls_col{
    values, values + num_rows, all_valid};
  // Varying lengths so the length stream is not a single repeated delta, and a different null
  // pattern from the columns above so the two maps are not identical.
  auto const strings = cudf::detail::make_counting_transform_iterator(
    0, [](auto i) { return std::string(1 + (i % 37), static_cast<char>('a' + (i % 26))); });
  auto const str_valids =
    cudf::detail::make_counting_transform_iterator(0, [](auto i) { return (i % 5) != 0; });
  cudf::test::strings_column_wrapper const str_col{strings, strings + num_rows, str_valids};
  // DELTA_BYTE_ARRAY, with neighboring strings sharing prefixes and one row in 9 null.
  auto const prefixed_strings = cudf::detail::make_counting_transform_iterator(
    0, [](auto i) { return "prefix_" + std::to_string(i / 3) + std::string(1 + (i % 4), 'x'); });
  auto const prefixed_valids =
    cudf::detail::make_counting_transform_iterator(0, [](auto i) { return (i % 9) != 0; });
  cudf::test::strings_column_wrapper const prefixed_str_col{
    prefixed_strings, prefixed_strings + num_rows, prefixed_valids};
  // A list column, so one subpass has both flat and list maps.
  auto const list_offsets = cudf::detail::make_counting_transform_iterator(
    cudf::size_type{0}, [](auto row) { return static_cast<cudf::size_type>(2 * row); });
  auto const nested_col = cudf::make_lists_column(
    num_rows,
    cudf::test::fixed_width_column_wrapper<cudf::size_type>(list_offsets,
                                                            list_offsets + num_rows + 1)
      .release(),
    cudf::test::fixed_width_column_wrapper<int32_t>(values, values + (2 * num_rows)).release(),
    0,
    cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
  // A list of DELTA_BYTE_ARRAY strings, so the subpass decodes DELTA_BYTE_ARRAY pages with both
  // flat and list maps.
  auto const prefixed_list_col = cudf::make_lists_column(
    num_rows,
    cudf::test::fixed_width_column_wrapper<cudf::size_type>(list_offsets,
                                                            list_offsets + num_rows + 1)
      .release(),
    cudf::test::strings_column_wrapper(prefixed_strings, prefixed_strings + (2 * num_rows))
      .release(),
    0,
    cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

  auto const expected = table_view({nullable_col,
                                    required_col,
                                    no_nulls_col,
                                    str_col,
                                    nested_col->view(),
                                    prefixed_str_col,
                                    prefixed_list_col->view()});

  auto input_metadata = cudf::io::table_input_metadata{expected};
  for (auto& col_meta : input_metadata.column_metadata) {
    col_meta.set_encoding(cudf::io::column_encoding::DELTA_BINARY_PACKED);
  }
  // The string column and the list's leaf carry their own encodings.
  input_metadata.column_metadata[3].set_encoding(
    cudf::io::column_encoding::DELTA_LENGTH_BYTE_ARRAY);
  input_metadata.column_metadata[4].child(1).set_encoding(
    cudf::io::column_encoding::DELTA_BINARY_PACKED);
  input_metadata.column_metadata[5].set_encoding(cudf::io::column_encoding::DELTA_BYTE_ARRAY);
  input_metadata.column_metadata[6].child(1).set_encoding(
    cudf::io::column_encoding::DELTA_BYTE_ARRAY);

  std::vector<char> buffer;
  cudf::io::write_parquet(
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{&buffer}, expected)
      .write_v2_headers(true)
      .metadata(input_metadata)
      .dictionary_policy(cudf::io::dictionary_policy::NEVER)
      .max_page_fragment_size(1000)
      .max_page_size_rows(1000)
      .build());

  auto const read_back = [&] {
    return cudf::io::read_parquet(
      cudf::io::parquet_reader_options::builder(
        cudf::io::source_info{
          cudf::host_span{reinterpret_cast<std::byte const*>(buffer.data()), buffer.size()}})
        .build());
  };

  {
    tmp_env_var const env{nz_map_env_var, "0"};
    auto const level_decoded = read_back();
    CUDF_TEST_EXPECT_TABLES_EQUAL(expected, level_decoded.tbl->view());
  }
  {
    tmp_env_var const env{nz_map_env_var, "1"};
    auto const with_nz_map = read_back();
    CUDF_TEST_EXPECT_TABLES_EQUAL(expected, with_nz_map.tbl->view());
  }
  // A bounded read puts the same pages on the bounds-page path, where the two routes diverge most.
  {
    auto const trimmed = [&] {
      return cudf::io::read_parquet(
        cudf::io::parquet_reader_options::builder(
          cudf::io::source_info{
            cudf::host_span{reinterpret_cast<std::byte const*>(buffer.data()), buffer.size()}})
          .skip_rows(1500)
          .num_rows(4321)
          .build());
    };
    // 1500 lands mid-page against 1000-row pages, so the consumer's prefix search has 500 values
    // below `first_row` to skip rather than one.
    auto const sliced = cudf::slice(expected, {1500, 1500 + 4321});
    {
      tmp_env_var const env{nz_map_env_var, "0"};
      CUDF_TEST_EXPECT_TABLES_EQUAL(sliced, trimmed().tbl->view());
    }
    {
      tmp_env_var const env{nz_map_env_var, "1"};
      CUDF_TEST_EXPECT_TABLES_EQUAL(sliced, trimmed().tbl->view());
    }
  }

  // A chunked read runs the producer once per output chunk over the same scratch, each time with
  // that chunk's row range rather than the pass's. Chunks end only at page boundaries, so the
  // bounded read is the one where the first chunk starts mid-page and the last ends mid-page.
  // With the map off, the list of strings is left out: a chunked read of a list of
  // DELTA_BYTE_ARRAY strings on the level-decoding kernel pads the last string of a chunk with
  // trailing bytes.
  // TODO: Compare every column once that is fixed (https://github.com/NVIDIA/cudf/issues/25707).
  {
    for (auto const* const nz_map : {"0", "1"}) {
      SCOPED_TRACE(std::string{"nz map "} + nz_map);
      tmp_env_var const env{nz_map_env_var, nz_map};
      auto const chunked_cols = std::string_view{nz_map} == "1"
                                  ? std::vector<cudf::size_type>{0, 1, 2, 3, 4, 5, 6}
                                  : std::vector<cudf::size_type>{0, 1, 2, 3, 4, 5};
      {
        auto const joined =
          read_chunked(buffer_reader_options(buffer, 0, std::nullopt), 1'024, 8'192);
        CUDF_TEST_EXPECT_TABLES_EQUIVALENT(expected.select(chunked_cols),
                                           joined->view().select(chunked_cols));
      }
      {
        auto const joined = read_chunked(buffer_reader_options(buffer, 1500, 4321), 1'024, 8'192);
        CUDF_TEST_EXPECT_TABLES_EQUIVALENT(
          cudf::slice(expected, {1500, 1500 + 4321})[0].select(chunked_cols),
          joined->view().select(chunked_cols));
      }
    }
  }

  // A small large-strings threshold sends the string column down the consumer's other epilogue:
  // lengths stay as lengths and the page records its initial offset instead of running the offsets
  // scan. Read in full and sliced mid-page.
  {
    tmp_env_var const threshold{"LIBCUDF_LARGE_STRINGS_THRESHOLD", "1000"};
    auto const read_rows = [&](cudf::size_type skip, std::optional<cudf::size_type> rows) {
      auto opts = cudf::io::parquet_reader_options::builder(
                    cudf::io::source_info{cudf::host_span{
                      reinterpret_cast<std::byte const*>(buffer.data()), buffer.size()}})
                    .skip_rows(skip)
                    .build();
      if (rows) { opts.set_num_rows(*rows); }
      return cudf::io::read_parquet(opts);
    };
    for (auto const* const nz_map : {"0", "1"}) {
      tmp_env_var const env{nz_map_env_var, nz_map};
      auto const full = read_rows(0, std::nullopt);
      EXPECT_EQ(cudf::strings_column_view(full.tbl->view().column(3)).offsets().type(),
                cudf::data_type{cudf::type_id::INT64});
      CUDF_TEST_EXPECT_TABLES_EQUAL(expected, full.tbl->view());
      CUDF_TEST_EXPECT_TABLES_EQUAL(cudf::slice(expected, {1500, 1500 + 4321}),
                                    read_rows(1500, 4321).tbl->view());
    }
  }
}

TEST_F(ParquetReaderTest, NzMapStructMatchesLevelDecoder)
{
  // Reads struct columns of DELTA leaves with the nz map off and on, in full, sliced mid-page,
  // chunked and with large strings, and requires both to match the input.
  constexpr int num_rows = 50000;
  auto const ints        = cudf::detail::make_counting_transform_iterator(
    0, [](auto i) { return static_cast<int32_t>(i * 3 - 7); });
  auto const int64s = cudf::detail::make_counting_transform_iterator(
    0, [](auto i) { return static_cast<int64_t>(i) * 5 + 1; });
  auto const strings = cudf::detail::make_counting_transform_iterator(
    0, [](auto i) { return std::string(1 + (i % 37), static_cast<char>('a' + (i % 26))); });
  auto const prefixed = cudf::detail::make_counting_transform_iterator(
    0, [](auto i) { return "prefix_" + std::to_string(i / 3) + std::string(1 + (i % 4), 'x'); });
  // Row i is null where `i % m == r`.
  auto const nulls_at = [](int m, int r) {
    return cudf::detail::make_counting_transform_iterator(0,
                                                          [m, r](auto i) { return (i % m) != r; });
  };
  auto const all_valid =
    cudf::detail::make_counting_transform_iterator(0, [](auto) { return true; });

  using int32_col  = cudf::test::fixed_width_column_wrapper<int32_t>;
  using int64_col  = cudf::test::fixed_width_column_wrapper<int64_t>;
  using str_col    = cudf::test::strings_column_wrapper;
  using struct_col = cudf::test::structs_column_wrapper;

  // 0: a nullable struct of nullable leaves, a PLAIN leaf plus one per delta encoding. The PLAIN
  // leaf comes first, so the level-decoding kernel writes the struct's null mask and the mapped
  // leaves write only their own masks. Struct nulls and leaf nulls fall on different rows. The
  // struct is null on every row of the second page, so that page's leaves hold no values.
  int64_col s0_plain{int64s, int64s + num_rows, nulls_at(13, 3)};
  int32_col s0_ints{ints, ints + num_rows, nulls_at(7, 0)};
  str_col s0_dlba{strings, strings + num_rows, nulls_at(5, 1)};
  str_col s0_dba{prefixed, prefixed + num_rows, nulls_at(9, 2)};
  auto const s0_valid = cudf::detail::make_counting_transform_iterator(
    0, [](auto i) { return (i % 11) != 4 and (i < 1000 or i >= 2000); });
  struct_col s0{{s0_plain, s0_ints, s0_dlba, s0_dba}, s0_valid};

  // 1: a required struct of nullable and required leaves.
  int32_col s1_ints{ints, ints + num_rows, nulls_at(7, 5)};
  str_col s1_dba{prefixed, prefixed + num_rows, nulls_at(4, 0)};
  int32_col s1_req(ints, ints + num_rows);
  struct_col s1{{s1_ints, s1_dba, s1_req}};

  // 2: struct<struct<int, string>, string>, with nulls at both struct depths and at the leaves.
  int32_col s2_inner_ints{ints, ints + num_rows, nulls_at(5, 0)};
  str_col s2_inner_dlba{strings, strings + num_rows, nulls_at(3, 1)};
  struct_col s2_inner{{s2_inner_ints, s2_inner_dlba}, nulls_at(6, 2)};
  str_col s2_dba{prefixed, prefixed + num_rows, nulls_at(8, 3)};
  struct_col s2{{s2_inner, s2_dba}, nulls_at(17, 4)};

  // 3: a nullable struct with no nulls anywhere, so `maybe_has_nulls` short-circuits.
  int32_col s3_ints{ints, ints + num_rows, all_valid};
  str_col s3_dba{prefixed, prefixed + num_rows, all_valid};
  struct_col s3{{s3_ints, s3_dba}, all_valid};

  // 4: a flat column, so one subpass has both flat and struct maps.
  int32_col flat{ints, ints + num_rows, nulls_at(7, 3)};

  // 5: list<struct<int>>, whose leaf takes a list map.
  auto const list_offsets = cudf::detail::make_counting_transform_iterator(
    cudf::size_type{0}, [](auto row) { return static_cast<cudf::size_type>(2 * row); });
  int32_col ls_ints{ints, ints + 2 * num_rows, nulls_at(7, 1)};
  struct_col ls_struct{{ls_ints}};
  auto const list_of_structs =
    cudf::make_lists_column(num_rows,
                            int32_col(list_offsets, list_offsets + num_rows + 1).release(),
                            ls_struct.release(),
                            0,
                            cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

  // 6: a struct nested deeper than `max_cacheable_nesting_decode_info`, so the per-depth state
  // stays in the page's global `nesting_decode`. Depth d is null where `i % (23 + d) == d`.
  constexpr int deep_depth = 12;
  std::unique_ptr<cudf::column> deep;
  for (int d = 0; d < deep_depth; ++d) {
    std::vector<std::unique_ptr<cudf::column>> children;
    if (d == 0) {
      children.push_back(int32_col(ints, ints + num_rows, nulls_at(7, 0)).release());
      children.push_back(str_col(prefixed, prefixed + num_rows, nulls_at(9, 1)).release());
    } else {
      children.push_back(std::move(deep));
    }
    deep = struct_col(std::move(children),
                      std::vector<bool>(nulls_at(23 + d, d), nulls_at(23 + d, d) + num_rows))
             .release();
  }

  auto const expected = table_view({s0, s1, s2, s3, flat, list_of_structs->view(), deep->view()});

  auto input_metadata = cudf::io::table_input_metadata{expected};
  auto& md            = input_metadata.column_metadata;
  md[0].child(0).set_encoding(cudf::io::column_encoding::PLAIN);
  md[0].child(1).set_encoding(cudf::io::column_encoding::DELTA_BINARY_PACKED);
  md[0].child(2).set_encoding(cudf::io::column_encoding::DELTA_LENGTH_BYTE_ARRAY);
  md[0].child(3).set_encoding(cudf::io::column_encoding::DELTA_BYTE_ARRAY);
  md[1].set_nullability(false);
  md[1].child(0).set_encoding(cudf::io::column_encoding::DELTA_BINARY_PACKED);
  md[1].child(1).set_encoding(cudf::io::column_encoding::DELTA_BYTE_ARRAY);
  md[1].child(2).set_encoding(cudf::io::column_encoding::DELTA_BINARY_PACKED);
  md[2].child(0).child(0).set_encoding(cudf::io::column_encoding::DELTA_BINARY_PACKED);
  md[2].child(0).child(1).set_encoding(cudf::io::column_encoding::DELTA_LENGTH_BYTE_ARRAY);
  md[2].child(1).set_encoding(cudf::io::column_encoding::DELTA_BYTE_ARRAY);
  md[3].child(0).set_encoding(cudf::io::column_encoding::DELTA_BINARY_PACKED);
  md[3].child(1).set_encoding(cudf::io::column_encoding::DELTA_BYTE_ARRAY);
  md[4].set_encoding(cudf::io::column_encoding::DELTA_BINARY_PACKED);
  md[5].child(1).child(0).set_encoding(cudf::io::column_encoding::DELTA_BINARY_PACKED);
  auto* deep_md = &md[6];
  for (int d = 1; d < deep_depth; ++d) {
    deep_md = &deep_md->child(0);
  }
  deep_md->child(0).set_encoding(cudf::io::column_encoding::DELTA_BINARY_PACKED);
  deep_md->child(1).set_encoding(cudf::io::column_encoding::DELTA_BYTE_ARRAY);

  // V1 and V2 pages lay out their levels differently, so write both.
  for (bool const v2 : {true, false}) {
    SCOPED_TRACE(v2 ? "V2 pages" : "V1 pages");
    std::vector<char> buffer;
    cudf::io::write_parquet(
      cudf::io::parquet_writer_options::builder(cudf::io::sink_info{&buffer}, expected)
        .write_v2_headers(v2)
        .metadata(input_metadata)
        .dictionary_policy(cudf::io::dictionary_policy::NEVER)
        .max_page_fragment_size(1000)
        .max_page_size_rows(1000)
        .build());
    {
      // The writer must keep the requested encoding with either header version.
      auto const footer_source = cudf::io::datasource::create(cudf::host_span<std::byte const>{
        reinterpret_cast<std::byte const*>(buffer.data()), buffer.size()});
      cudf::io::parquet::FileMetaData fmd;
      read_footer(footer_source, &fmd);
      auto const& encodings = fmd.row_groups[0].columns[1].meta_data.encodings;
      EXPECT_NE(std::ranges::find(encodings, cudf::io::parquet::Encoding::DELTA_BINARY_PACKED),
                encodings.end());
    }
    auto const read_rows = [&](cudf::size_type skip, std::optional<cudf::size_type> rows) {
      return cudf::io::read_parquet(buffer_reader_options(buffer, skip, rows));
    };
    // 1500 lands mid-page against 1000-row pages.
    constexpr cudf::size_type skip = 1500;
    constexpr cudf::size_type rows = 4321;
    auto const sliced              = cudf::slice(expected, {skip, skip + rows})[0];
    // `cudf::tables_equal` compares every struct depth's null mask, which the `CUDF_TEST_EXPECT_*`
    // macros skip. The macros check each column's null count.
    auto const expect_equal = [](table_view const& lhs, table_view const& rhs) {
      CUDF_TEST_EXPECT_TABLES_EQUAL(lhs, rhs);
      EXPECT_TRUE(cudf::tables_equal(lhs, rhs));
    };
    auto const expect_chunked_equal = [](table_view const& lhs, table_view const& rhs) {
      CUDF_TEST_EXPECT_TABLES_EQUIVALENT(lhs, rhs);
      EXPECT_TRUE(cudf::tables_equal(lhs, rhs));
    };

    for (auto const* const nz_map : {"0", "1"}) {
      SCOPED_TRACE(std::string{"nz map "} + nz_map);
      tmp_env_var const env{nz_map_env_var, nz_map};
      expect_equal(expected, read_rows(0, std::nullopt).tbl->view());
      expect_equal(sliced, read_rows(skip, rows).tbl->view());
      // Read past the end of the file from mid-page, so the last page is cut short too.
      expect_equal(cudf::slice(expected, {num_rows - 2345, num_rows})[0],
                   read_rows(num_rows - 2345, std::nullopt).tbl->view());
      expect_chunked_equal(
        expected,
        read_chunked(buffer_reader_options(buffer, 0, std::nullopt), 1'024, 8'192)->view());
      expect_chunked_equal(
        sliced, read_chunked(buffer_reader_options(buffer, skip, rows), 1'024, 8'192)->view());
      {
        tmp_env_var const threshold{"LIBCUDF_LARGE_STRINGS_THRESHOLD", "1000"};
        auto const full = read_rows(0, std::nullopt);
        EXPECT_EQ(cudf::strings_column_view(full.tbl->view().column(0).child(2)).offsets().type(),
                  cudf::data_type{cudf::type_id::INT64});
        expect_equal(expected, full.tbl->view());
        expect_equal(sliced, read_rows(skip, rows).tbl->view());
      }
    }
  }
}

TEST_F(ParquetReaderTest, NzMapListMatchesLevelDecoder)
{
  // Reads list columns of DELTA leaves with the nz map off and on, in full, sliced mid-page,
  // chunked and with large strings, and requires both to match the input.
  constexpr int num_rows = 50000;
  using int32_col        = cudf::test::fixed_width_column_wrapper<int32_t>;
  using int64_col        = cudf::test::fixed_width_column_wrapper<int64_t>;
  using str_col          = cudf::test::strings_column_wrapper;
  using struct_col       = cudf::test::structs_column_wrapper;

  auto const ints = cudf::detail::make_counting_transform_iterator(
    0, [](auto i) { return static_cast<int32_t>(i * 3 - 7); });
  auto const int64s = cudf::detail::make_counting_transform_iterator(
    0, [](auto i) { return static_cast<int64_t>(i) * 5 + 1; });
  auto const strings = cudf::detail::make_counting_transform_iterator(
    0, [](auto i) { return std::string(1 + (i % 37), static_cast<char>('a' + (i % 26))); });
  auto const prefixed = cudf::detail::make_counting_transform_iterator(
    0, [](auto i) { return "prefix_" + std::to_string(i / 3) + std::string(1 + (i % 4), 'x'); });
  // Row i is null where `i % m == r`.
  auto const nulls_at = [](int m, int r) {
    return cudf::detail::make_counting_transform_iterator(0,
                                                          [m, r](auto i) { return (i % m) != r; });
  };

  // Row i of a list column holds `min_len + i % len_mod` values. It is null where
  // `i % null_mod == null_rem` and on rows [null_begin, empty_begin), and empty on rows
  // [empty_begin, empty_end).
  struct list_shape {
    int len_mod;
    int null_mod;
    int null_rem;
    int min_len     = 0;
    int null_begin  = 0;
    int empty_begin = 0;
    int empty_end   = 0;
    [[nodiscard]] bool is_valid(int i) const
    {
      return i % null_mod != null_rem and (i < null_begin or i >= empty_begin);
    }
    [[nodiscard]] int size(int i) const
    {
      return is_valid(i) and (i < empty_begin or i >= empty_end) ? min_len + i % len_mod : 0;
    }
  };
  auto const list_offsets = [](int n, list_shape shape) {
    std::vector<cudf::size_type> offsets(n + 1, 0);
    for (int i = 0; i < n; ++i) {
      offsets[i + 1] = offsets[i] + shape.size(i);
    }
    return offsets;
  };
  auto const make_list = [&](std::vector<cudf::size_type> const& offsets,
                             list_shape shape,
                             std::unique_ptr<cudf::column> child) {
    auto const n     = static_cast<cudf::size_type>(offsets.size() - 1);
    auto const valid = cudf::detail::make_counting_transform_iterator(
      0, [shape](int i) { return shape.is_valid(i); });
    auto [mask, null_count] = cudf::test::detail::make_null_mask(valid, valid + n);
    // A list with no nulls is read back without a mask.
    if (null_count == 0) { mask = cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED); }
    return cudf::make_lists_column(n,
                                   int32_col(offsets.begin(), offsets.end()).release(),
                                   std::move(child),
                                   null_count,
                                   std::move(mask));
  };

  // 0-2: a list of each DELTA encoding, with null and empty lists and null values. Column 0 is null
  // on rows [1000, 1500) and empty on rows [1500, 2000), so its second page holds no values and the
  // sliced reads start on that page.
  list_shape const l0_shape{5, 13, 6, 0, 1000, 1500, 2000};
  auto const l0_offsets = list_offsets(num_rows, l0_shape);
  auto const l0         = make_list(
    l0_offsets, l0_shape, int32_col(ints, ints + l0_offsets.back(), nulls_at(7, 0)).release());
  list_shape const l1_shape{4, 11, 3};
  auto const l1_offsets = list_offsets(num_rows, l1_shape);
  auto const l1         = make_list(
    l1_offsets, l1_shape, str_col(strings, strings + l1_offsets.back(), nulls_at(5, 1)).release());
  list_shape const l2_shape{6, 17, 2};
  auto const l2_offsets = list_offsets(num_rows, l2_shape);
  auto const l2 =
    make_list(l2_offsets,
              l2_shape,
              str_col(prefixed, prefixed + l2_offsets.back(), nulls_at(9, 2)).release());

  // 3: list<list<int64>>, with null and empty lists at both depths.
  list_shape const l3_shape{4, 19, 5};
  auto const l3_offsets = list_offsets(num_rows, l3_shape);
  list_shape const l3_inner_shape{3, 11, 4};
  auto const l3_inner_offsets = list_offsets(l3_offsets.back(), l3_inner_shape);
  auto const l3               = make_list(
    l3_offsets,
    l3_shape,
    make_list(l3_inner_offsets,
              l3_inner_shape,
              int64_col(int64s, int64s + l3_inner_offsets.back(), nulls_at(6, 1)).release()));

  // 4: list<struct<int64, int, string>>, with nulls at the list, the struct and the leaves. The
  // PLAIN leaf comes first, so the level-decoding kernel writes the list's offsets and null masks
  // alongside the mapped leaves.
  list_shape const l4_shape{5, 23, 7};
  auto const l4_offsets = list_offsets(num_rows, l4_shape);
  auto const l4_values  = l4_offsets.back();
  int64_col l4_plain{int64s, int64s + l4_values, nulls_at(11, 4)};
  int32_col l4_ints{ints, ints + l4_values, nulls_at(7, 2)};
  str_col l4_dba{prefixed, prefixed + l4_values, nulls_at(8, 3)};
  auto const l4 = make_list(
    l4_offsets, l4_shape, struct_col{{l4_plain, l4_ints, l4_dba}, nulls_at(10, 3)}.release());

  // 5: struct<list<int>>. The list is null on the struct's null rows, so those rows hold no list
  // values.
  list_shape const s5_list_shape{5, 29, 5};
  auto const s5_list_offsets = list_offsets(num_rows, s5_list_shape);
  std::vector<std::unique_ptr<cudf::column>> s5_children;
  s5_children.push_back(
    make_list(s5_list_offsets,
              s5_list_shape,
              int32_col(ints, ints + s5_list_offsets.back(), nulls_at(3, 2)).release()));
  auto const s5_valid = nulls_at(29, 5);
  struct_col s5{std::move(s5_children), std::vector<bool>(s5_valid, s5_valid + num_rows)};

  // 6: a required list of required values, with no empty lists, so `maybe_has_nulls`
  // short-circuits and the map is the identity. `null_rem` is `num_rows`, past the last row, so the
  // list is never null.
  list_shape const l6_shape{4, num_rows + 1, num_rows, 1};
  auto const l6_offsets = list_offsets(num_rows, l6_shape);
  auto const l6 =
    make_list(l6_offsets, l6_shape, int32_col(ints, ints + l6_offsets.back()).release());

  // 7: a flat column, so one subpass has both flat and list maps.
  int32_col flat{ints, ints + num_rows, nulls_at(7, 3)};

  // 8: a list of PLAIN values, whose pages stay on the level-decoding kernel.
  auto const l8 = make_list(
    l0_offsets, l0_shape, int32_col(ints, ints + l0_offsets.back(), nulls_at(5, 4)).release());

  // 9: a list nested `deep_depth` deep, which is more depths than
  // `max_cacheable_nesting_decode_info` holds, so the producer keeps the per-depth state in the
  // page's global `nesting_decode`. Each depth holds 0, 1 or 2 values per row, so the leaf count
  // stays near `num_rows`. Depth d is null where `i % (29 + d) == d`.
  constexpr int deep_depth = 10;
  std::vector<list_shape> deep_shapes;
  std::vector<std::vector<cudf::size_type>> deep_offsets;
  for (int d = 0; d < deep_depth; ++d) {
    deep_shapes.push_back({3, 29 + d, d});
    deep_offsets.push_back(
      list_offsets(d == 0 ? num_rows : deep_offsets.back().back(), deep_shapes.back()));
  }
  auto deep = int32_col(ints, ints + deep_offsets.back().back(), nulls_at(6, 5)).release();
  for (int d = deep_depth - 1; d >= 0; --d) {
    deep = make_list(deep_offsets[d], deep_shapes[d], std::move(deep));
  }

  auto const expected = table_view({l0->view(),
                                    l1->view(),
                                    l2->view(),
                                    l3->view(),
                                    l4->view(),
                                    s5,
                                    l6->view(),
                                    flat,
                                    l8->view(),
                                    deep->view()});

  auto input_metadata = cudf::io::table_input_metadata{expected};
  auto& md            = input_metadata.column_metadata;
  md[0].child(1).set_encoding(cudf::io::column_encoding::DELTA_BINARY_PACKED);
  md[1].child(1).set_encoding(cudf::io::column_encoding::DELTA_LENGTH_BYTE_ARRAY);
  md[2].child(1).set_encoding(cudf::io::column_encoding::DELTA_BYTE_ARRAY);
  md[3].child(1).child(1).set_encoding(cudf::io::column_encoding::DELTA_BINARY_PACKED);
  md[4].child(1).child(0).set_encoding(cudf::io::column_encoding::PLAIN);
  md[4].child(1).child(1).set_encoding(cudf::io::column_encoding::DELTA_BINARY_PACKED);
  md[4].child(1).child(2).set_encoding(cudf::io::column_encoding::DELTA_BYTE_ARRAY);
  md[5].child(0).child(1).set_encoding(cudf::io::column_encoding::DELTA_BINARY_PACKED);
  md[6].set_nullability(false);
  md[6].child(1).set_nullability(false);
  md[6].child(1).set_encoding(cudf::io::column_encoding::DELTA_BINARY_PACKED);
  md[7].set_encoding(cudf::io::column_encoding::DELTA_BINARY_PACKED);
  md[8].child(1).set_encoding(cudf::io::column_encoding::PLAIN);
  auto* deep_md = &md[9];
  for (int d = 0; d < deep_depth; ++d) {
    deep_md = &deep_md->child(1);
  }
  deep_md->set_encoding(cudf::io::column_encoding::DELTA_BINARY_PACKED);

  // With the map off, the chunked reads leave out columns 2 and 4. The level-decoding kernel pads
  // the last DELTA_BYTE_ARRAY string of a chunk in a list with trailing bytes.
  // TODO: Compare every column once that is fixed (https://github.com/NVIDIA/cudf/issues/25707).
  std::vector<cudf::size_type> const level_decoder_chunked_cols{0, 1, 3, 5, 6, 7, 8, 9};

  // V1 and V2 pages lay out their levels differently, so write both.
  for (bool const v2 : {true, false}) {
    SCOPED_TRACE(v2 ? "V2 pages" : "V1 pages");
    std::vector<char> buffer;
    cudf::io::write_parquet(
      cudf::io::parquet_writer_options::builder(cudf::io::sink_info{&buffer}, expected)
        .write_v2_headers(v2)
        .metadata(input_metadata)
        .dictionary_policy(cudf::io::dictionary_policy::NEVER)
        .max_page_fragment_size(1000)
        .max_page_size_rows(1000)
        .stats_level(cudf::io::statistics_freq::STATISTICS_COLUMN)
        .build());
    {
      // The writer must keep the requested encodings with either header version, and start column
      // 0's pages every 1000 rows, so its second page is rows [1000, 2000).
      auto const footer_source = cudf::io::datasource::create(cudf::host_span<std::byte const>{
        reinterpret_cast<std::byte const*>(buffer.data()), buffer.size()});
      cudf::io::parquet::FileMetaData fmd;
      read_footer(footer_source, &fmd);
      auto const& chunks = fmd.row_groups[0].columns;
      for (auto const& [leaf, encoding] :
           {std::pair{0, cudf::io::parquet::Encoding::DELTA_BINARY_PACKED},
            std::pair{1, cudf::io::parquet::Encoding::DELTA_LENGTH_BYTE_ARRAY},
            std::pair{2, cudf::io::parquet::Encoding::DELTA_BYTE_ARRAY}}) {
        auto const& encodings = chunks[leaf].meta_data.encodings;
        EXPECT_NE(std::ranges::find(encodings, encoding), encodings.end());
      }
      auto const pages = read_offset_index(footer_source, chunks[0]).page_locations;
      ASSERT_GE(pages.size(), 3);
      EXPECT_EQ(pages[1].first_row_index, 1000);
      EXPECT_EQ(pages[2].first_row_index, 2000);
    }
    auto const read_rows = [&](cudf::size_type skip, std::optional<cudf::size_type> rows) {
      return cudf::io::read_parquet(buffer_reader_options(buffer, skip, rows));
    };
    // 1500 lands mid-page against 1000-row pages.
    constexpr cudf::size_type skip = 1500;
    constexpr cudf::size_type rows = 4321;
    auto const sliced              = cudf::slice(expected, {skip, skip + rows})[0];
    // `cudf::tables_equal` compares every struct depth's null mask, which the `CUDF_TEST_EXPECT_*`
    // macros skip. The macros check each column's null count.
    auto const expect_equal = [](table_view const& lhs, table_view const& rhs) {
      CUDF_TEST_EXPECT_TABLES_EQUAL(lhs, rhs);
      EXPECT_TRUE(cudf::tables_equal(lhs, rhs));
    };

    for (auto const* const nz_map : {"0", "1"}) {
      SCOPED_TRACE(std::string{"nz map "} + nz_map);
      tmp_env_var const env{nz_map_env_var, nz_map};
      expect_equal(expected, read_rows(0, std::nullopt).tbl->view());
      expect_equal(sliced, read_rows(skip, rows).tbl->view());
      // Read past the end of the file from mid-page, so the last page is cut short too.
      expect_equal(cudf::slice(expected, {num_rows - 2345, num_rows})[0],
                   read_rows(num_rows - 2345, std::nullopt).tbl->view());

      auto const expect_chunked_equal = [&](table_view const& lhs, table_view const& rhs) {
        if (std::string_view{nz_map} == "1") {
          CUDF_TEST_EXPECT_TABLES_EQUIVALENT(lhs, rhs);
          EXPECT_TRUE(cudf::tables_equal(lhs, rhs));
        } else {
          CUDF_TEST_EXPECT_TABLES_EQUIVALENT(lhs.select(level_decoder_chunked_cols),
                                             rhs.select(level_decoder_chunked_cols));
          EXPECT_TRUE(cudf::tables_equal(lhs.select(level_decoder_chunked_cols),
                                         rhs.select(level_decoder_chunked_cols)));
        }
      };
      expect_chunked_equal(
        expected,
        read_chunked(buffer_reader_options(buffer, 0, std::nullopt), 1'024, 8'192)->view());
      expect_chunked_equal(
        sliced, read_chunked(buffer_reader_options(buffer, skip, rows), 1'024, 8'192)->view());
      {
        tmp_env_var const threshold{"LIBCUDF_LARGE_STRINGS_THRESHOLD", "1000"};
        auto const full = read_rows(0, std::nullopt);
        EXPECT_EQ(
          cudf::strings_column_view(cudf::lists_column_view(full.tbl->view().column(1)).child())
            .offsets()
            .type(),
          cudf::data_type{cudf::type_id::INT64});
        expect_equal(expected, full.tbl->view());
        expect_equal(sliced, read_rows(skip, rows).tbl->view());
        expect_chunked_equal(
          expected,
          read_chunked(buffer_reader_options(buffer, 0, std::nullopt), 1'024, 8'192)->view());
      }
    }
  }
}

TEST_F(ParquetReaderTest, NzMapListRowSpansPages)
{
  // Reads list rows that span V1 pages, with the nz map off and on. Each file has three pages of
  // 11, 24 and 23 levels. Row 1 starts in the first page and ends in the third. The second page
  // holds only row 1's values. The libcudf writer starts every page at a row, so the files are
  // built by hand, one list column per DELTA encoding.
  namespace pq = cudf::io::parquet;
  // Rows hold 3, 48, 3, null, 2 and 0 values. Leaf k is null where k % 5 == 0.
  std::vector<std::optional<int>> const list_sizes{3, 48, 3, std::nullopt, 2, 0};
  std::array<int, 3> const page_levels{11, 24, 23};
  auto const num_rows = static_cast<cudf::size_type>(list_sizes.size());

  // The levels of an optional list of optional leaves. Definition level 0 is a null list, 1 an
  // empty list, 2 a null leaf and 3 a valid leaf. `leaf` holds each level's leaf index, or -1.
  std::vector<int> rep;
  std::vector<int> def;
  std::vector<int> leaf;
  std::vector<cudf::size_type> offsets{0};
  for (auto const size : list_sizes) {
    if (size.value_or(0) == 0) {
      rep.push_back(0);
      def.push_back(size.has_value() ? 1 : 0);
      leaf.push_back(-1);
    }
    for (int j = 0; j < size.value_or(0); ++j) {
      int const k = offsets.back() + j;
      rep.push_back(j == 0 ? 0 : 1);
      def.push_back(k % 5 == 0 ? 2 : 3);
      leaf.push_back(k);
    }
    offsets.push_back(offsets.back() + size.value_or(0));
  }
  ASSERT_EQ(std::accumulate(page_levels.begin(), page_levels.end(), 0),
            static_cast<int>(rep.size()));

  auto const ints = cudf::detail::make_counting_transform_iterator(
    0, [](auto k) { return static_cast<int64_t>(k) * 3 - 7; });
  auto const strs = cudf::detail::make_counting_transform_iterator(
    0, [](auto k) { return std::string(1 + k % 7, static_cast<char>('a' + k % 26)); });
  auto const prefixed = cudf::detail::make_counting_transform_iterator(
    0, [](auto k) { return "prefix_" + std::to_string(k / 3) + std::string(1 + k % 4, 'x'); });

  // Builds a file of one list column "col" in V1 pages of `page_levels` levels. `encode` takes the
  // leaf indices of a page's valid values and returns the page's encoded values.
  auto const build_file =
    [&](pq::Type leaf_type, pq::Encoding encoding, bool utf8, auto const& encode) {
      std::vector<uint8_t> chunk;
      int first = 0;
      for (auto const n : page_levels) {
        std::vector<uint8_t> body;
        // V1 pages prefix each level run with its 4-byte length.
        auto const append_levels = [&](std::vector<int> const& levels, int width) {
          auto const run =
            encode_levels_bit_packed({levels.begin() + first, levels.begin() + first + n}, width);
          auto const size = static_cast<uint32_t>(run.size());
          for (int b = 0; b < 4; ++b) {
            body.push_back((size >> (8 * b)) & 0xff);
          }
          body.insert(body.end(), run.begin(), run.end());
        };
        append_levels(rep, 1);
        append_levels(def, 2);
        std::vector<int> valid_leaves;
        for (int i = first; i < first + n; ++i) {
          if (def[i] == 3) { valid_leaves.push_back(leaf[i]); }
        }
        auto const values = encode(valid_leaves);
        body.insert(body.end(), values.begin(), values.end());
        auto const header =
          parquet_delta_test::serialize_data_page_header(n, encoding, body.size());
        chunk.insert(chunk.end(), header.begin(), header.end());
        chunk.insert(chunk.end(), body.begin(), body.end());
        first += n;
      }

      auto const file = wrap_list_chunk_parquet(
        chunk, num_rows, static_cast<int>(rep.size()), leaf_type, encoding, utf8);
      return std::vector<char>(file.begin(), file.end());
    };
  auto const leaf_strings = [](auto const& source, std::vector<int> const& leaves) {
    std::vector<std::string> out;
    for (auto const k : leaves) {
      out.push_back(source[k]);
    }
    return out;
  };

  auto const int_file =
    build_file(pq::Type::INT64, pq::Encoding::DELTA_BINARY_PACKED, false, [&](auto const& leaves) {
      std::vector<int64_t> values;
      for (auto const k : leaves) {
        values.push_back(ints[k]);
      }
      return encode_delta_binary_packed(values, 128, 4);
    });
  auto const dlba_file = build_file(
    pq::Type::BYTE_ARRAY, pq::Encoding::DELTA_LENGTH_BYTE_ARRAY, true, [&](auto const& leaves) {
      return encode_delta_length_byte_array(leaf_strings(strs, leaves), 128, 4);
    });
  auto const dba_file =
    build_file(pq::Type::BYTE_ARRAY, pq::Encoding::DELTA_BYTE_ARRAY, true, [&](auto const& leaves) {
      return encode_delta_byte_array(leaf_strings(prefixed, leaves), 128, 4);
    });

  auto const make_list = [&](std::unique_ptr<cudf::column> child) {
    auto const row_valid = cudf::detail::make_counting_transform_iterator(
      0, [&](auto i) { return list_sizes[i].has_value(); });
    auto [mask, null_count] = cudf::test::detail::make_null_mask(row_valid, row_valid + num_rows);
    return cudf::make_lists_column(
      num_rows,
      cudf::test::fixed_width_column_wrapper<cudf::size_type>(offsets.begin(), offsets.end())
        .release(),
      std::move(child),
      null_count,
      std::move(mask));
  };
  auto const num_leaves = offsets.back();
  auto const leaf_valid =
    cudf::detail::make_counting_transform_iterator(0, [](auto k) { return k % 5 != 0; });
  auto const int_list = make_list(
    cudf::test::fixed_width_column_wrapper<int64_t>(ints, ints + num_leaves, leaf_valid).release());
  auto const dlba_list =
    make_list(cudf::test::strings_column_wrapper(strs, strs + num_leaves, leaf_valid).release());
  auto const dba_list = make_list(
    cudf::test::strings_column_wrapper(prefixed, prefixed + num_leaves, leaf_valid).release());

  for (auto const* const nz_map : {"0", "1"}) {
    SCOPED_TRACE(std::string{"nz map "} + nz_map);
    tmp_env_var const env{nz_map_env_var, nz_map};
    for (auto const& [name, file, expected] :
         {std::tuple{"DELTA_BINARY_PACKED", &int_file, int_list->view()},
          std::tuple{"DELTA_LENGTH_BYTE_ARRAY", &dlba_file, dlba_list->view()},
          std::tuple{"DELTA_BYTE_ARRAY", &dba_file, dba_list->view()}}) {
      SCOPED_TRACE(name);
      // Every row range, including row 1 alone, row 2 alone and both together.
      for (cudf::size_type skip = 0; skip < num_rows; ++skip) {
        for (cudf::size_type rows = 1; skip + rows <= num_rows; ++rows) {
          SCOPED_TRACE("rows " + std::to_string(skip) + " to " + std::to_string(skip + rows));
          auto const got = cudf::io::read_parquet(buffer_reader_options(*file, skip, rows));
          CUDF_TEST_EXPECT_COLUMNS_EQUAL(cudf::slice(expected, {skip, skip + rows})[0],
                                         got.tbl->view().column(0));
        }
      }
      CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
        expected,
        read_chunked(buffer_reader_options(*file, 0, std::nullopt), 1, 0)->view().column(0));
    }
  }
}

TEST_F(ParquetReaderTest, NzMapStructRequiredLeaves)
{
  // Reads required DELTA leaves under an optional struct with the nz map off and on. The file holds
  // no leaf value on rows where the struct is null. Each file is one hand-built page because the
  // cuDF writer cannot write a required child of a nullable struct.
  namespace pq           = cudf::io::parquet;
  constexpr int num_rows = 3000;
  std::vector<bool> struct_valid(num_rows);
  for (int i = 0; i < num_rows; ++i) {
    struct_valid[i] = (i % 11) != 4;
  }
  auto const ints    = delta_test_int64_values(num_rows);
  auto const strings = delta_test_strings(num_rows, true);
  std::vector<int64_t> valid_ints;
  std::vector<std::string> valid_strings;
  for (int i = 0; i < num_rows; ++i) {
    if (struct_valid[i]) {
      valid_ints.push_back(ints[i]);
      valid_strings.push_back(strings[i]);
    }
  }

  auto const int_file =
    wrap_single_page_struct_parquet(struct_valid,
                                    encode_delta_binary_packed(valid_ints, 128, 4),
                                    pq::Type::INT64,
                                    pq::Encoding::DELTA_BINARY_PACKED,
                                    false);
  auto const dlba_file =
    wrap_single_page_struct_parquet(struct_valid,
                                    encode_delta_length_byte_array(valid_strings, 128, 4),
                                    pq::Type::BYTE_ARRAY,
                                    pq::Encoding::DELTA_LENGTH_BYTE_ARRAY,
                                    true);
  auto const dba_file =
    wrap_single_page_struct_parquet(struct_valid,
                                    encode_delta_byte_array(valid_strings, 128, 4),
                                    pq::Type::BYTE_ARRAY,
                                    pq::Encoding::DELTA_BYTE_ARRAY,
                                    true);

  cudf::test::fixed_width_column_wrapper<int64_t> int_leaf(ints.begin(), ints.end());
  cudf::test::structs_column_wrapper int_struct{{int_leaf}, struct_valid};
  cudf::test::strings_column_wrapper str_leaf(strings.begin(), strings.end());
  cudf::test::structs_column_wrapper str_struct{{str_leaf}, struct_valid};

  auto const read = [](std::vector<uint8_t> const& file, int skip, std::optional<int> rows) {
    auto opts = cudf::io::parquet_reader_options::builder(
                  cudf::io::source_info{cudf::host_span<std::byte const>{
                    reinterpret_cast<std::byte const*>(file.data()), file.size()}})
                  .skip_rows(skip)
                  .build();
    if (rows) { opts.set_num_rows(*rows); }
    return cudf::io::read_parquet(opts).tbl;
  };
  constexpr int skip = 1000;
  constexpr int rows = 1234;

  for (auto const* const nz_map : {"0", "1"}) {
    tmp_env_var const env{nz_map_env_var, nz_map};
    for (auto const& [file, expected, name] :
         {std::tuple{&int_file, cudf::column_view{int_struct}, "DELTA_BINARY_PACKED"},
          std::tuple{&dlba_file, cudf::column_view{str_struct}, "DELTA_LENGTH_BYTE_ARRAY"},
          std::tuple{&dba_file, cudf::column_view{str_struct}, "DELTA_BYTE_ARRAY"}}) {
      SCOPED_TRACE(std::string{name} + ", nz map " + nz_map);
      for (auto const& [first, count] :
           {std::pair{0, num_rows}, std::pair{skip, rows}, std::pair{skip, num_rows - skip}}) {
        auto const want = cudf::slice(expected, {first, first + count})[0];
        auto const got  = read(*file, first, count);
        CUDF_TEST_EXPECT_COLUMNS_EQUAL(want, got->view().column(0));
        EXPECT_TRUE(
          cudf::tables_equal(cudf::table_view{{want}}, cudf::table_view{{got->view().column(0)}}));
      }
    }
  }
}

// TODO: delete the NzMapTypes tests and these helpers once `LIBCUDF_PARQUET_NZ_MAP` is removed.
namespace {

constexpr cudf::size_type nz_map_types_num_rows  = 20'000;
constexpr cudf::size_type nz_map_types_page_rows = 1'000;
// Values per DELTA_BINARY_PACKED block in the writer
constexpr cudf::size_type nz_map_types_delta_block_size = 128;
// Even pages hold the extrema in two of every `nz_map_types_extrema_stride` rows
constexpr cudf::size_type nz_map_types_extrema_stride = 11;
// Nullable columns are null in every `nz_map_types_null_stride`th row
constexpr cudf::size_type nz_map_types_null_stride = 7;

/**
 * @brief The type of `T`'s values: `T` itself, or `T::rep` for chrono types.
 */
template <typename T>
struct nz_map_rep {
  using type = T;
};
template <cudf::concepts::chrono T>
struct nz_map_rep<T> {
  using type = typename T::rep;
};

/**
 * @brief Returns row `i`'s value in `[lo, hi]` for the nz map type tests.
 *
 * Even pages hold `lo` and `hi` in two of every `nz_map_types_extrema_stride` rows (rows 1 and 2
 * of the file among them, which are never null) and values spread over the whole range in the
 * others, so their delta blocks use the widest bit widths. Odd pages hold values within 127 of the
 * middle of the range, with the spread changing every `nz_map_types_delta_block_size` rows, so
 * their delta blocks use bit widths from 0 to 8.
 */
template <typename R>
R nz_map_test_value(cudf::size_type i, R lo, R hi)
{
  auto h = static_cast<uint64_t>(i) * 0x9E37'79B9'7F4A'7C15ULL;
  h ^= h >> 29;
  if ((i / nz_map_types_page_rows) % 2 == 1) {
    // `% 8` keeps the noise within 7 bits, so the middle plus the noise fits int8 and uint8 for
    // any page size.
    auto const bits = (i % nz_map_types_page_rows) / nz_map_types_delta_block_size % 8;
    return static_cast<R>(lo / 2 + hi / 2 + static_cast<R>((h >> 32) % (uint64_t{1} << bits)));
  }
  if (i % nz_map_types_extrema_stride == 1) { return lo; }
  if (i % nz_map_types_extrema_stride == 2) { return hi; }
  // The span wraps modulo 2^64, which is the exact span for signed types too.
  auto const span   = static_cast<uint64_t>(hi) - static_cast<uint64_t>(lo);
  auto const offset = span == std::numeric_limits<uint64_t>::max() ? h : h % (span + 1);
  return static_cast<R>(static_cast<uint64_t>(lo) + offset);
}

/**
 * @brief Returns an iterator over `nz_map_test_value`s in `[lo, hi]`.
 */
template <typename R>
auto nz_map_test_values(R lo, R hi)
{
  return cudf::detail::make_counting_transform_iterator(
    0, [lo, hi](auto i) { return nz_map_test_value<R>(i, lo, hi); });
}

/**
 * @brief Returns a validity iterator that is null in every `nz_map_types_null_stride`th row.
 */
auto nz_map_test_valids()
{
  return cudf::detail::make_counting_transform_iterator(
    0, [](auto i) { return i % nz_map_types_null_stride != 0; });
}

/**
 * @brief Makes a column of `nz_map_test_value`s, with nulls from `nz_map_test_valids` if
 * `nullable`.
 */
template <typename T>
std::unique_ptr<cudf::column> make_nz_map_test_column(
  bool nullable,
  typename nz_map_rep<T>::type lo = std::numeric_limits<typename nz_map_rep<T>::type>::min(),
  typename nz_map_rep<T>::type hi = std::numeric_limits<typename nz_map_rep<T>::type>::max())
{
  using R           = typename nz_map_rep<T>::type;
  auto const values = nz_map_test_values(lo, hi);
  auto const end    = values + nz_map_types_num_rows;
  return nullable ? cudf::test::fixed_width_column_wrapper<T, R>(values, end, nz_map_test_valids())
                      .release()
                  : cudf::test::fixed_width_column_wrapper<T, R>(values, end).release();
}

/**
 * @brief Writes `input` with every column DELTA_BINARY_PACKED encoded, in 1000-row pages.
 *
 * Fails the test if the writer chose another encoding for any column.
 */
std::vector<char> write_nz_map_delta_binary(cudf::table_view const& input,
                                            bool write_arrow_schema = false)
{
  auto metadata = cudf::io::table_input_metadata{input};
  for (auto& col_meta : metadata.column_metadata) {
    col_meta.set_encoding(cudf::io::column_encoding::DELTA_BINARY_PACKED);
  }
  std::vector<char> buffer;
  cudf::io::write_parquet(
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{&buffer}, input)
      .write_v2_headers(true)
      .metadata(metadata)
      .write_arrow_schema(write_arrow_schema)
      .dictionary_policy(cudf::io::dictionary_policy::NEVER)
      .max_page_fragment_size(nz_map_types_page_rows)
      .max_page_size_rows(nz_map_types_page_rows)
      .build());

  auto const source = cudf::io::datasource::create(cudf::host_span<std::byte const>{
    reinterpret_cast<std::byte const*>(buffer.data()), buffer.size()});
  cudf::io::parquet::FileMetaData fmd;
  read_footer(source, &fmd);
  for (auto const& chunk : fmd.row_groups[0].columns) {
    auto const& encodings = chunk.meta_data.encodings;
    EXPECT_NE(std::ranges::find(encodings, cudf::io::parquet::Encoding::DELTA_BINARY_PACKED),
              encodings.end());
  }
  return buffer;
}

/**
 * @brief Reads `buffer` with the nz map off and on and compares each read to `expected`.
 *
 * Reads the whole file and three row ranges: one from mid-page across four page boundaries, one
 * across a single page boundary and one at the end of the file. Then reads the whole file in about
 * four output chunks, and the first range with an input pass read limit of a few pages, so that
 * its pages are decoded in several subpasses.
 */
void expect_nz_map_reads_match(std::vector<char> const& buffer,
                               cudf::table_view const& expected,
                               cudf::type_id decimal_width = cudf::type_id::EMPTY)
{
  auto constexpr mid_page_range = std::pair<cudf::size_type, cudf::size_type>{1500, 4321};
  // The file has 20 or 40 pages, so a sixteenth of its bytes is 1-3 pages.
  auto const pass_read_limit = buffer.size() / 16;
  std::size_t output_size    = 0;
  for (auto const& col : expected) {
    output_size += col.size() * cudf::size_of(col.type());
  }
  auto const chunk_read_limit = output_size / 4;
  auto const options          = [&](cudf::size_type skip, std::optional<cudf::size_type> rows) {
    auto opts = buffer_reader_options(buffer, skip, rows);
    opts.set_decimal_width(decimal_width);
    return opts;
  };

  for (auto const* const nz_map : {"0", "1"}) {
    SCOPED_TRACE(std::string{"nz map "} + nz_map);
    tmp_env_var const env{nz_map_env_var, nz_map};
    CUDF_TEST_EXPECT_TABLES_EQUAL(expected,
                                  cudf::io::read_parquet(options(0, std::nullopt)).tbl->view());
    for (auto const [skip, rows] : std::array<std::pair<cudf::size_type, cudf::size_type>, 3>{
           {mid_page_range, {999, 2}, {nz_map_types_num_rows - 10, 10}}}) {
      SCOPED_TRACE("rows " + std::to_string(skip) + " to " + std::to_string(skip + rows));
      CUDF_TEST_EXPECT_TABLES_EQUAL(cudf::slice(expected, {skip, skip + rows})[0],
                                    cudf::io::read_parquet(options(skip, rows)).tbl->view());
    }
    {
      SCOPED_TRACE("output chunks");
      CUDF_TEST_EXPECT_TABLES_EQUIVALENT(
        expected, read_chunked(options(0, std::nullopt), chunk_read_limit, 0)->view());
    }
    {
      SCOPED_TRACE("subpasses");
      auto const [skip, rows] = mid_page_range;
      CUDF_TEST_EXPECT_TABLES_EQUIVALENT(
        cudf::slice(expected, {skip, skip + rows})[0],
        read_chunked(options(skip, rows), 0, pass_read_limit)->view());
    }
  }
}

}  // namespace

template <typename T>
struct ParquetReaderNzMapTypesTest : public ParquetReaderTest {};

// Every type the writer stores in an INT32 or INT64 column and reads back as itself. The writer
// stores timestamp_s, duration_s and duration_D as milliseconds, so they read back as
// millisecond types.
using NzMapDeltaBinaryTypes = cudf::test::RemoveIf<
  cudf::test::ContainedIn<cudf::test::Types<cudf::timestamp_s, cudf::duration_s, cudf::duration_D>>,
  cudf::test::Concat<cudf::test::IntegralTypesNotBool, cudf::test::ChronoTypes>>;
TYPED_TEST_SUITE(ParquetReaderNzMapTypesTest, NzMapDeltaBinaryTypes);

TYPED_TEST(ParquetReaderNzMapTypesTest, NzMapTypes)
{
  // Reads one nullable and one required column of the type with the nz map off and on.
  //
  // Keep duration_ms within ±2^30 so no delta wraps at 32 bits: the writer stores it as INT32
  // TIME_MILLIS with deltas that wrap at 32 bits, and the DELTA_BINARY_PACKED decoder sums them in
  // 64 bits and stores the sum to the 8-byte output without narrowing it to 32 bits, so a wrapped
  // delta reads back wrong, with or without the nz map.
  // TODO: Test the whole INT32 range here once https://github.com/NVIDIA/cudf/issues/25797 is
  // fixed.
  using T                     = TypeParam;
  using R                     = typename nz_map_rep<T>::type;
  constexpr bool narrow_range = std::is_same_v<T, cudf::duration_ms>;
  auto const lo =
    narrow_range ? static_cast<R>(1 - (int64_t{1} << 30)) : std::numeric_limits<R>::min();
  auto const hi =
    narrow_range ? static_cast<R>((int64_t{1} << 30) - 1) : std::numeric_limits<R>::max();
  auto const nullable = make_nz_map_test_column<T>(true, lo, hi);
  auto const required = make_nz_map_test_column<T>(false, lo, hi);
  auto const expected = cudf::table_view{{nullable->view(), required->view()}};
  expect_nz_map_reads_match(write_nz_map_delta_binary(expected), expected);
}

TEST_F(ParquetReaderTest, NzMapArrowDurationTypes)
{
  // With the arrow schema the writer stores duration_s and duration_ms as INT64 and the reader
  // returns them as the original types.
  auto const seconds  = make_nz_map_test_column<cudf::duration_s>(true);
  auto const millis   = make_nz_map_test_column<cudf::duration_ms>(true);
  auto const expected = cudf::table_view{{seconds->view(), millis->view()}};
  expect_nz_map_reads_match(write_nz_map_delta_binary(expected, true), expected);
}

TEST_F(ParquetReaderTest, NzMapDecimalTypes)
{
  // decimal32 and decimal64 are stored as INT32 and INT64. Reads them at their own width and at
  // each other width the reader can cast to, which changes the store width without changing the
  // physical type. ParquetReaderDecimalWidthTest reads DELTA_BINARY_PACKED decimals at every width
  // from a single page with the nz map off; this adds the nz map, multiple pages and sliced reads.
  auto const make_decimal = [](auto lo, decltype(lo) hi, bool nullable, numeric::scale_type scale) {
    using R           = decltype(lo);
    auto const values = nz_map_test_values(lo, hi);
    auto const end    = values + nz_map_types_num_rows;
    return nullable
             ? cudf::test::fixed_point_column_wrapper<R>(values, end, nz_map_test_valids(), scale)
                 .release()
             : cudf::test::fixed_point_column_wrapper<R>(values, end, scale).release();
  };

  auto const cast_all = [](cudf::table_view const& t, cudf::type_id id) {
    std::vector<std::unique_ptr<cudf::column>> cols;
    for (auto const& col : t) {
      cols.push_back(cudf::cast(col, cudf::data_type{id, col.type().scale()}));
    }
    return std::make_unique<cudf::table>(std::move(cols));
  };

  auto const check = [&](cudf::column_view dec32,
                         cudf::column_view dec32_required,
                         cudf::column_view dec64,
                         cudf::column_view dec64_required) {
    {
      SCOPED_TRACE("decimal32");
      auto const input  = cudf::table_view{{dec32, dec32_required}};
      auto const buffer = write_nz_map_delta_binary(input);
      expect_nz_map_reads_match(buffer, input);
      for (auto const id : {cudf::type_id::DECIMAL64, cudf::type_id::DECIMAL128}) {
        SCOPED_TRACE("read as " + cudf::type_to_name(cudf::data_type{id}));
        expect_nz_map_reads_match(buffer, cast_all(input, id)->view(), id);
      }
    }
    {
      SCOPED_TRACE("decimal64");
      auto const input  = cudf::table_view{{dec64, dec64_required}};
      auto const buffer = write_nz_map_delta_binary(input);
      expect_nz_map_reads_match(buffer, input);
      SCOPED_TRACE("read as decimal128");
      expect_nz_map_reads_match(
        buffer, cast_all(input, cudf::type_id::DECIMAL128)->view(), cudf::type_id::DECIMAL128);
    }
    {
      // Writes decimal32 values as decimal64, so reading them back as decimal32 is lossless.
      SCOPED_TRACE("decimal64 read as decimal32");
      auto const input  = cast_all(cudf::table_view{{dec32}}, cudf::type_id::DECIMAL64);
      auto const buffer = write_nz_map_delta_binary(input->view());
      expect_nz_map_reads_match(buffer, cudf::table_view{{dec32}}, cudf::type_id::DECIMAL32);
    }
  };

  {
    // The writer declares precision 9 for decimal32 and 18 for decimal64. These coefficients fit
    // it and the scales are valid Parquet scales.
    SCOPED_TRACE("within precision");
    auto constexpr max32 = int32_t{999'999'999};
    auto constexpr max64 = int64_t{999'999'999'999'999'999};
    check(make_decimal(-max32, max32, true, numeric::scale_type{-2})->view(),
          make_decimal(-max32, max32, false, numeric::scale_type{-9})->view(),
          make_decimal(-max64, max64, true, numeric::scale_type{-5})->view(),
          make_decimal(-max64, max64, false, numeric::scale_type{0})->view());
  }
  {
    // Stresses the raw storage instead: coefficients over the whole INT32 and INT64 range, which
    // exceed the declared precision, and a positive scale, which Parquet does not allow.
    SCOPED_TRACE("whole range");
    using i32 = std::numeric_limits<int32_t>;
    using i64 = std::numeric_limits<int64_t>;
    check(make_decimal(i32::min(), i32::max(), true, numeric::scale_type{-2})->view(),
          make_decimal(i32::min(), i32::max(), false, numeric::scale_type{3})->view(),
          make_decimal(i64::min(), i64::max(), true, numeric::scale_type{-5})->view(),
          make_decimal(i64::min(), i64::max(), false, numeric::scale_type{0})->view());
  }
}

TEST_F(ParquetReaderTest, NzMapDeltaByteArrayNullRates)
{
  // DELTA_BYTE_ARRAY strings sharing prefixes, read in full and from thousands of rows into the
  // first page, which skips whole batches. Long strings are built by a whole warp each.
  constexpr int num_rows      = 40000;
  constexpr int num_read_rows = 5678;

  for (auto const long_strings : {false, true}) {
    std::vector<std::string> strings(num_rows);
    for (int i = 0; i < num_rows; ++i) {
      strings[i] = long_strings
                     ? std::string(80, 'x') + std::to_string(i) + std::string(i % 50, 'y')
                     : "string_value_" + std::to_string(i);
    }
    for (int null_percent : {0, 50, 100}) {
      auto const valids = cudf::detail::make_counting_transform_iterator(
        0, [null_percent](auto i) { return (i % 100) >= null_percent; });
      auto const col =
        null_percent == 0
          ? cudf::test::strings_column_wrapper{strings.begin(), strings.end()}
          : cudf::test::strings_column_wrapper{strings.begin(), strings.end(), valids};
      auto const expected = table_view({col});

      auto input_metadata = cudf::io::table_input_metadata{expected};
      input_metadata.column_metadata[0].set_encoding(cudf::io::column_encoding::DELTA_BYTE_ARRAY);
      std::vector<char> buffer;
      cudf::io::write_parquet(
        cudf::io::parquet_writer_options::builder(cudf::io::sink_info{&buffer}, expected)
          .write_v2_headers(true)
          .metadata(input_metadata)
          .dictionary_policy(cudf::io::dictionary_policy::NEVER)
          .build());
      auto const source = cudf::io::source_info{cudf::host_span<std::byte const>{
        reinterpret_cast<std::byte const*>(buffer.data()), buffer.size()}};

      SCOPED_TRACE(std::string{long_strings ? "long" : "short"} + " strings, null_percent " +
                   std::to_string(null_percent));
      tmp_env_var const env{nz_map_env_var, "1"};
      auto const full =
        cudf::io::read_parquet(cudf::io::parquet_reader_options::builder(source).build());
      CUDF_TEST_EXPECT_TABLES_EQUAL(expected, full.tbl->view());
      for (auto const skip : {1234, 4321}) {
        SCOPED_TRACE("skip_rows " + std::to_string(skip));
        auto const trimmed =
          cudf::io::read_parquet(cudf::io::parquet_reader_options::builder(source)
                                   .skip_rows(skip)
                                   .num_rows(num_read_rows)
                                   .build());
        CUDF_TEST_EXPECT_TABLES_EQUAL(cudf::slice(expected, {skip, skip + num_read_rows})[0],
                                      trimmed.tbl->view());
      }
    }
  }
}

TEST_F(ParquetReaderTest, NzMapDeltaByteArrayBatchBoundaries)
{
  // Pages whose valid strings end on either side of the nz map kernel's first two batch boundaries,
  // with prefixes that cross them. Read in full and from either side of the first boundary.
  constexpr int b = nz_map_dba_batch_size;
  for (auto const nullable : {false, true}) {
    for (auto const num_valid : {b - 1, b, b + 1, 2 * b - 1, 2 * b, 2 * b + 1}) {
      auto const num_rows = nullable ? 2 * num_valid - 1 : num_valid;
      std::vector<std::string> strings(num_rows);
      for (int i = 0; i < num_rows; ++i) {
        strings[i] = "prefix_" + std::to_string(100000 + i) + std::string(i % 5, 'z');
      }
      auto const valids =
        cudf::detail::make_counting_transform_iterator(0, [](auto i) { return i % 2 == 0; });
      auto const col =
        nullable ? cudf::test::strings_column_wrapper{strings.begin(), strings.end(), valids}
                 : cudf::test::strings_column_wrapper{strings.begin(), strings.end()};
      auto const expected = table_view({col});

      auto input_metadata = cudf::io::table_input_metadata{expected};
      input_metadata.column_metadata[0].set_encoding(cudf::io::column_encoding::DELTA_BYTE_ARRAY);
      std::vector<char> buffer;
      cudf::io::write_parquet(
        cudf::io::parquet_writer_options::builder(cudf::io::sink_info{&buffer}, expected)
          .write_v2_headers(true)
          .metadata(input_metadata)
          .dictionary_policy(cudf::io::dictionary_policy::NEVER)
          .build());
      auto const source = cudf::io::source_info{cudf::host_span<std::byte const>{
        reinterpret_cast<std::byte const*>(buffer.data()), buffer.size()}};

      for (auto const* const nz_map : {"0", "1"}) {
        SCOPED_TRACE(std::to_string(num_valid) + " valid strings, " +
                     (nullable ? "nullable" : "required") + ", nz map " + nz_map);
        tmp_env_var const env{nz_map_env_var, nz_map};
        auto const full =
          cudf::io::read_parquet(cudf::io::parquet_reader_options::builder(source).build());
        CUDF_TEST_EXPECT_TABLES_EQUAL(expected, full.tbl->view());
        // Skip up to the first boundary, or one string either side of it.
        for (auto const skip_valid : {b - 1, b, b + 1}) {
          auto const skip = nullable ? 2 * skip_valid : skip_valid;
          if (skip >= num_rows) { continue; }
          SCOPED_TRACE("skip_rows " + std::to_string(skip));
          auto const trimmed = cudf::io::read_parquet(
            cudf::io::parquet_reader_options::builder(source).skip_rows(skip).build());
          CUDF_TEST_EXPECT_TABLES_EQUAL(cudf::slice(expected, {skip, num_rows})[0],
                                        trimmed.tbl->view());
        }
      }
    }
  }
}

TEST_F(ParquetReaderTest, NzMapDeltaByteArrayLongPrefixChains)
{
  // Runs of "a", "aa", ..., 40 "a"s, each followed by "aZ", whose prefix chain is longer than the
  // nz map kernel's pointer-jumping rounds can shorten. Repeated across batch boundaries, with and
  // without nulls, read in full and from inside runs.
  constexpr int run_length = 40;
  constexpr int num_runs   = 30;
  std::vector<std::string> block;
  for (int k = 1; k <= run_length; ++k) {
    block.emplace_back(k, 'a');
  }
  block.emplace_back("aZ");
  std::vector<std::string> strings;
  for (int r = 0; r < num_runs; ++r) {
    strings.insert(strings.end(), block.begin(), block.end());
  }
  auto const num_rows = static_cast<cudf::size_type>(strings.size());

  for (auto const nullable : {false, true}) {
    auto const valids =
      cudf::detail::make_counting_transform_iterator(0, [](auto i) { return i % 7 != 3; });
    auto const col      = nullable
                            ? cudf::test::strings_column_wrapper{strings.begin(), strings.end(), valids}
                            : cudf::test::strings_column_wrapper{strings.begin(), strings.end()};
    auto const expected = table_view({col});

    auto input_metadata = cudf::io::table_input_metadata{expected};
    input_metadata.column_metadata[0].set_encoding(cudf::io::column_encoding::DELTA_BYTE_ARRAY);
    std::vector<char> buffer;
    cudf::io::write_parquet(
      cudf::io::parquet_writer_options::builder(cudf::io::sink_info{&buffer}, expected)
        .write_v2_headers(true)
        .metadata(input_metadata)
        .dictionary_policy(cudf::io::dictionary_policy::NEVER)
        .build());
    auto const source = cudf::io::source_info{cudf::host_span<std::byte const>{
      reinterpret_cast<std::byte const*>(buffer.data()), buffer.size()}};

    for (auto const* const nz_map : {"0", "1"}) {
      SCOPED_TRACE(std::string{nullable ? "nullable" : "required"} + ", nz map " + nz_map);
      tmp_env_var const env{nz_map_env_var, nz_map};
      auto const full =
        cudf::io::read_parquet(cudf::io::parquet_reader_options::builder(source).build());
      CUDF_TEST_EXPECT_TABLES_EQUAL(expected, full.tbl->view());
      for (auto const skip : {20, nz_map_dba_batch_size + 20}) {
        SCOPED_TRACE("skip_rows " + std::to_string(skip));
        auto const trimmed = cudf::io::read_parquet(
          cudf::io::parquet_reader_options::builder(source).skip_rows(skip).build());
        CUDF_TEST_EXPECT_TABLES_EQUAL(cudf::slice(expected, {skip, num_rows})[0],
                                      trimmed.tbl->view());
      }
    }
  }
}

TEST_F(ParquetReaderTest, DeltaByteArraySkipsOnlyEarlierString)
{
  // Reads only nulls, which follow the page's first string. With 50 rows the page holds that one
  // string; with 150 it also holds 50 short strings after the nulls.
  constexpr int first_null    = 1;
  constexpr int num_nulls     = 99;
  constexpr int num_read_rows = 40;
  for (auto const num_rows : {50, 150}) {
    std::vector<std::string> strings(num_rows, "a");
    strings[0]        = std::string(1000, 'x');
    auto const valids = cudf::detail::make_counting_transform_iterator(
      0, [](auto i) { return i < first_null or i >= first_null + num_nulls; });
    auto const col = cudf::test::strings_column_wrapper{strings.begin(), strings.end(), valids};
    auto const expected = table_view({col});

    auto input_metadata = cudf::io::table_input_metadata{expected};
    input_metadata.column_metadata[0].set_encoding(cudf::io::column_encoding::DELTA_BYTE_ARRAY);
    std::vector<char> buffer;
    cudf::io::write_parquet(
      cudf::io::parquet_writer_options::builder(cudf::io::sink_info{&buffer}, expected)
        .write_v2_headers(true)
        .metadata(input_metadata)
        .dictionary_policy(cudf::io::dictionary_policy::NEVER)
        .build());
    auto const source = cudf::io::source_info{cudf::host_span<std::byte const>{
      reinterpret_cast<std::byte const*>(buffer.data()), buffer.size()}};

    for (auto const* const nz_map : {"0", "1"}) {
      SCOPED_TRACE(std::to_string(num_rows) + " rows, nz map " + nz_map);
      tmp_env_var const env{nz_map_env_var, nz_map};
      auto const result = cudf::io::read_parquet(cudf::io::parquet_reader_options::builder(source)
                                                   .skip_rows(first_null)
                                                   .num_rows(num_read_rows)
                                                   .build());
      CUDF_TEST_EXPECT_TABLES_EQUAL(
        cudf::slice(expected, {first_null, first_null + num_read_rows})[0], result.tbl->view());
    }
  }
}

TEST_F(ParquetReaderTest, UserBounds)
{
  // trying to read more rows than there are should result in
  // receiving the properly capped # of rows
  {
    srand(31337);
    auto expected = create_random_fixed_table<int>(4, 4, false);

    auto filepath = temp_env->get_temp_filepath("TooManyRows.parquet");
    cudf::io::parquet_writer_options args =
      cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, *expected);
    cudf::io::write_parquet(args);

    // attempt to read more rows than there actually are
    cudf::io::parquet_reader_options read_opts =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath}).num_rows(16);
    auto result = cudf::io::read_parquet(read_opts);

    // we should only get back 4 rows
    EXPECT_EQ(result.tbl->view().column(0).size(), 4);
  }

  // trying to read past the end of the # of actual rows should result
  // in empty columns.
  {
    srand(31337);
    auto expected = create_random_fixed_table<int>(4, 4, false);

    auto filepath = temp_env->get_temp_filepath("PastBounds.parquet");
    cudf::io::parquet_writer_options args =
      cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, *expected);
    cudf::io::write_parquet(args);

    // attempt to read more rows than there actually are
    cudf::io::parquet_reader_options read_opts =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath}).skip_rows(4);
    auto result = cudf::io::read_parquet(read_opts);

    // we should get empty columns back
    EXPECT_EQ(result.tbl->view().num_columns(), 4);
    EXPECT_EQ(result.tbl->view().column(0).size(), 0);
  }

  // trying to read 0 rows should result in empty columns
  {
    srand(31337);
    auto expected = create_random_fixed_table<int>(4, 4, false);

    auto filepath = temp_env->get_temp_filepath("ZeroRows.parquet");
    cudf::io::parquet_writer_options args =
      cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, *expected);
    cudf::io::write_parquet(args);

    // attempt to read more rows than there actually are
    cudf::io::parquet_reader_options read_opts =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath}).num_rows(0);
    auto result = cudf::io::read_parquet(read_opts);

    EXPECT_EQ(result.tbl->view().num_columns(), 4);
    EXPECT_EQ(result.tbl->view().column(0).size(), 0);
  }

  // trying to read 0 rows past the end of the # of actual rows should result
  // in empty columns.
  {
    srand(31337);
    auto expected = create_random_fixed_table<int>(4, 4, false);

    auto filepath = temp_env->get_temp_filepath("ZeroRowsPastBounds.parquet");
    cudf::io::parquet_writer_options args =
      cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, *expected);
    cudf::io::write_parquet(args);

    // attempt to read more rows than there actually are
    cudf::io::parquet_reader_options read_opts =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
        .skip_rows(4)
        .num_rows(0);
    auto result = cudf::io::read_parquet(read_opts);

    // we should get empty columns back
    EXPECT_EQ(result.tbl->view().num_columns(), 4);
    EXPECT_EQ(result.tbl->view().column(0).size(), 0);
  }
}

TEST_F(ParquetReaderTest, ZeroColumnsPreservesRowCount)
{
  GTEST_SKIP() << "Zero-column / N-row parquet reads are not yet supported. See "
                  "https://github.com/NVIDIA/cudf/issues/22935).";

  srand(31337);
  auto const num_rows = 8;
  auto expected       = create_random_fixed_table<int>(4, num_rows, false);

  auto filepath = temp_env->get_temp_filepath("ZeroColumns.parquet");
  cudf::io::write_parquet(
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, *expected));

  // Project no columns: the result should be (num_rows, 0), not (0, 0).
  auto read_opts = cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
                     .column_names(std::vector<std::string>{})
                     .build();
  auto result = cudf::io::read_parquet(read_opts);

  EXPECT_EQ(result.tbl->view().num_columns(), 0);
  EXPECT_EQ(result.tbl->view().num_rows(), num_rows);
}

TEST_F(ParquetReaderTest, UserBoundsWithNulls)
{
  // clang-format off
  cudf::test::fixed_width_column_wrapper<float> col{{1,1,1,1,1,1,1,1, 2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3, 4,4,4,4,4,4,4,4,  5,5,5,5,5,5,5,5, 6,6,6,6,6,6,6,6, 7,7,7,7,7,7,7,7, 8,8,8,8,8,8,8,8}
                                                   ,{true,true,true,false,false,false,true,true, true,true,true,true,true,true,true,true, false,false,false,false,false,false,false,false, true,true,true,true,true,true,false,false,  true,false,true,true,true,true,true,true, true,true,true,true,true,true,true,true, true,true,true,true,true,true,true,true, true,true,true,true,true,true,true,false}};
  // clang-format on
  cudf::table_view tbl({col});
  auto filepath = temp_env->get_temp_filepath("UserBoundsWithNulls.parquet");
  cudf::io::parquet_writer_options out_args =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, tbl);
  cudf::io::write_parquet(out_args);

  // skip_rows / num_rows
  // clang-format off
  std::vector<std::pair<int, int>> params{ {-1, -1}, {1, 3}, {3, -1},
                                           {31, -1}, {32, -1}, {33, -1},
                                           {31, 5}, {32, 5}, {33, 5},
                                           {-1, 7}, {-1, 31}, {-1, 32}, {-1, 33},
                                           {62, -1}, {63, -1},
                                           {62, 2}, {63, 1}};
  // clang-format on
  for (auto p : params) {
    cudf::io::parquet_reader_options read_args =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath});
    if (p.first >= 0) { read_args.set_skip_rows(p.first); }
    if (p.second >= 0) { read_args.set_num_rows(p.second); }
    auto result = cudf::io::read_parquet(read_args);

    p.first  = p.first < 0 ? 0 : p.first;
    p.second = p.second < 0 ? static_cast<cudf::column_view>(col).size() - p.first : p.second;
    std::vector<cudf::size_type> slice_indices{p.first, p.first + p.second};
    auto expected = cudf::slice(col, slice_indices);

    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result.tbl->get_column(0), expected[0]);
  }
}

TEST_F(ParquetReaderTest, RequiredStructUserBoundsAcrossPages)
{
  // Required struct leaves have no definition stream. Exercise the reader's
  // nested state across page and read boundaries without relying on the
  // optional-level path used by the neighboring user-bounds tests.
  constexpr int num_rows = 257;
  auto values            = cuda::counting_iterator<int>{0};

  cudf::test::fixed_width_column_wrapper<int> child0(values, values + num_rows);
  cudf::test::fixed_width_column_wrapper<int64_t> child1(values, values + num_rows);
  auto struct_col = cudf::test::structs_column_wrapper{{child0, child1}};
  cudf::table_view const expected{{struct_col}};

  auto const filepath = temp_env->get_temp_filepath("RequiredStructUserBoundsAcrossPages.parquet");
  auto out_opts = cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, expected)
                    .max_page_size_rows(32)
                    .max_page_fragment_size(32);
  cudf::io::write_parquet(out_opts);

  for (auto const& [skip_rows, num_rows_to_read] : page_boundary_slices(num_rows)) {
    auto read_opts = cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
                       .skip_rows(skip_rows)
                       .num_rows(num_rows_to_read);
    auto const result = cudf::io::read_parquet(read_opts);
    auto const sliced = cudf::slice(expected, {skip_rows, skip_rows + num_rows_to_read});
    CUDF_TEST_EXPECT_TABLES_EQUAL(*result.tbl, sliced.front());
  }
}

TEST_F(ParquetReaderTest, RequiredFlatByteStreamSplit)
{
  // Exercise BYTE_STREAM_SPLIT for required flat fixed-width pages, including a read that crosses
  // page boundaries and confirmation that the file uses the requested encoding.
  constexpr int num_rows = 257;
  auto values            = cudf::detail::make_counting_transform_iterator(
    0, [](int const i) { return static_cast<float>(i) * 1.25f; });
  cudf::test::fixed_width_column_wrapper<float> col(values, values + num_rows);
  cudf::table_view const expected{{col}};
  auto const filepath = temp_env->get_temp_filepath("RequiredFlatByteStreamSplit.parquet");
  cudf::io::table_input_metadata metadata(expected);
  metadata.column_metadata[0].set_encoding(cudf::io::column_encoding::BYTE_STREAM_SPLIT);
  auto out_opts = cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, expected)
                    .metadata(metadata)
                    .max_page_size_rows(32)
                    .max_page_fragment_size(32);
  cudf::io::write_parquet(out_opts);
  auto const source = cudf::io::datasource::create(filepath);
  cudf::io::parquet::FileMetaData fmd;
  read_footer(source, &fmd);
  auto const& encodings = fmd.row_groups.front().columns.front().meta_data.encodings;
  EXPECT_NE(
    std::find(encodings.begin(), encodings.end(), cudf::io::parquet::Encoding::BYTE_STREAM_SPLIT),
    encodings.end());

  auto const result = cudf::io::read_parquet(
    cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
      .skip_rows(31)
      .num_rows(33));
  auto const sliced = cudf::slice(expected, {31, 64});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result.tbl->view().column(0), sliced.front().column(0));
}

TEST_F(ParquetReaderTest, NullableStructBoolAndStringUserBounds)
{
  // Exercise nullable nested state for mixed BOOL8 and STRING leaves while slicing across Parquet
  // page boundaries.
  constexpr int row_count = 257;
  std::vector<std::string> strings;
  strings.reserve(row_count);
  for (int row = 0; row < row_count; ++row) {
    strings.push_back("nested-" + std::to_string(row % 17));
  }
  auto bool_values =
    cudf::detail::make_counting_transform_iterator(0, [](int const row) { return row % 2 == 0; });
  auto parent_validity =
    cudf::detail::make_counting_transform_iterator(0, [](int const row) { return row % 11 != 0; });
  auto bool_validity =
    cudf::detail::make_counting_transform_iterator(0, [](int const row) { return row % 7 != 0; });
  auto string_validity =
    cudf::detail::make_counting_transform_iterator(0, [](int const row) { return row % 5 != 0; });
  cudf::test::fixed_width_column_wrapper<bool> bool_child(
    bool_values, bool_values + row_count, bool_validity);
  cudf::test::strings_column_wrapper string_child(strings.begin(), strings.end(), string_validity);
  auto struct_col = cudf::test::structs_column_wrapper{{bool_child, string_child}, parent_validity};
  cudf::table_view const expected{{struct_col}};

  auto const filepath =
    temp_env->get_temp_filepath("NullableStructBoolAndStringUserBounds.parquet");
  cudf::io::write_parquet(
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, expected)
      .dictionary_policy(cudf::io::dictionary_policy::NEVER)
      .max_page_size_rows(32)
      .max_page_fragment_size(32)
      .write_v2_headers(true));

  for (auto const& [skip_rows, num_rows_to_read] : page_boundary_slices(row_count)) {
    auto const result = cudf::io::read_parquet(
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
        .skip_rows(skip_rows)
        .num_rows(num_rows_to_read));
    auto const sliced = cudf::slice(expected, {skip_rows, skip_rows + num_rows_to_read});
    CUDF_TEST_EXPECT_TABLES_EQUAL(*result.tbl, sliced.front());
  }
}

TEST_F(ParquetReaderTest, NullableStructDictionaryAndByteStreamSplit)
{
  // Exercise nullable STRUCT reads for dictionary and BYTE_STREAM_SPLIT encoded leaves, including
  // encoding verification and page-boundary user bounds.
  constexpr int row_count = 257;
  std::vector<std::string> strings;
  strings.reserve(row_count);
  for (int row = 0; row < row_count; ++row) {
    strings.push_back("dictionary-" + std::to_string(row % 17));
  }
  auto int_values =
    cudf::detail::make_counting_transform_iterator(0, [](int const row) { return row % 13; });
  auto float_values = cudf::detail::make_counting_transform_iterator(
    0, [](int const row) { return static_cast<float>(row % 19) * 1.25f; });
  auto parent_validity =
    cudf::detail::make_counting_transform_iterator(0, [](int const row) { return row % 11 != 0; });
  auto int_validity =
    cudf::detail::make_counting_transform_iterator(0, [](int const row) { return row % 7 != 0; });
  auto float_validity =
    cudf::detail::make_counting_transform_iterator(0, [](int const row) { return row % 5 != 0; });
  auto string_validity =
    cudf::detail::make_counting_transform_iterator(0, [](int const row) { return row % 3 != 0; });
  cudf::test::fixed_width_column_wrapper<int> int_child(
    int_values, int_values + row_count, int_validity);
  cudf::test::fixed_width_column_wrapper<float> float_child(
    float_values, float_values + row_count, float_validity);
  cudf::test::strings_column_wrapper string_child(strings.begin(), strings.end(), string_validity);
  auto struct_col =
    cudf::test::structs_column_wrapper{{int_child, float_child, string_child}, parent_validity};
  cudf::table_view const expected{{struct_col}};

  auto const dictionary_filepath =
    temp_env->get_temp_filepath("NullableStructDictionaryUserBounds.parquet");
  cudf::io::write_parquet(
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{dictionary_filepath}, expected)
      .dictionary_policy(cudf::io::dictionary_policy::ALWAYS)
      .max_page_size_rows(32)
      .max_page_fragment_size(32)
      .write_v2_headers(true));
  auto const dictionary_source = cudf::io::datasource::create(dictionary_filepath);
  cudf::io::parquet::FileMetaData dictionary_fmd;
  read_footer(dictionary_source, &dictionary_fmd);
  for (auto const& column : dictionary_fmd.row_groups.front().columns) {
    auto const& encodings = column.meta_data.encodings;
    EXPECT_NE(
      std::find(encodings.begin(), encodings.end(), cudf::io::parquet::Encoding::RLE_DICTIONARY),
      encodings.end());
  }

  auto const bss_filepath = temp_env->get_temp_filepath("NullableStructBssUserBounds.parquet");
  cudf::io::table_input_metadata metadata(expected);
  metadata.column_metadata[0].set_name("s");
  metadata.column_metadata[0].child(0).set_name("i");
  metadata.column_metadata[0].child(1).set_name("f");
  metadata.column_metadata[0].child(2).set_name("str");
  metadata.column_metadata[0].child(1).set_encoding(cudf::io::column_encoding::BYTE_STREAM_SPLIT);
  cudf::io::write_parquet(
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{bss_filepath}, expected)
      .metadata(metadata)
      .dictionary_policy(cudf::io::dictionary_policy::NEVER)
      .max_page_size_rows(32)
      .max_page_fragment_size(32)
      .write_v2_headers(true));
  auto const bss_source = cudf::io::datasource::create(bss_filepath);
  cudf::io::parquet::FileMetaData bss_fmd;
  read_footer(bss_source, &bss_fmd);
  auto const& bss_encodings = bss_fmd.row_groups.front().columns[1].meta_data.encodings;
  EXPECT_NE(
    std::find(
      bss_encodings.begin(), bss_encodings.end(), cudf::io::parquet::Encoding::BYTE_STREAM_SPLIT),
    bss_encodings.end());

  for (auto const& filepath : {dictionary_filepath, bss_filepath}) {
    for (auto const& [skip_rows, num_rows_to_read] : page_boundary_slices(row_count)) {
      auto const result = cudf::io::read_parquet(
        cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
          .skip_rows(skip_rows)
          .num_rows(num_rows_to_read));
      auto const sliced = cudf::slice(expected, {skip_rows, skip_rows + num_rows_to_read});
      CUDF_TEST_EXPECT_TABLES_EQUAL(*result.tbl, sliced.front());
    }
  }
}

TEST_F(ParquetReaderTest, ByteStreamSplitNestedListFloat)
{
  // Exercise BYTE_STREAM_SPLIT under both nesting and repetition. The nullable STRUCT and LIST
  // levels add definition and repetition streams; the selected ranges cover the 32-value decode
  // boundary.
  constexpr cudf::size_type num_rows = 257;
  std::vector<cudf::size_type> offsets{0};
  std::vector<float> values;
  std::vector<bool> value_validity;
  for (cudf::size_type row = 0; row < num_rows; ++row) {
    auto const struct_is_valid = row % 11 != 0;
    auto const list_is_valid   = struct_is_valid && row % 7 != 0;
    auto const list_size       = list_is_valid ? row % 4 : 0;
    for (cudf::size_type element = 0; element < list_size; ++element) {
      values.push_back(static_cast<float>(row * 4 + element) * 1.25f);
      value_validity.push_back((row + element) % 5 != 0);
    }
    offsets.push_back(offsets.back() + list_size);
  }
  auto list_validity = cudf::detail::make_counting_transform_iterator(
    0, [](cudf::size_type const row) { return row % 11 != 0 && row % 7 != 0; });
  auto struct_validity = cudf::detail::make_counting_transform_iterator(
    0, [](cudf::size_type const row) { return row % 11 != 0; });

  auto [list_mask, list_null_count] =
    cudf::test::detail::make_null_mask(list_validity, list_validity + num_rows);
  auto list_col = cudf::make_lists_column(
    num_rows,
    cudf::test::fixed_width_column_wrapper<cudf::size_type>(offsets.begin(), offsets.end())
      .release(),
    cudf::test::fixed_width_column_wrapper<float>(
      values.begin(), values.end(), value_validity.begin())
      .release(),
    list_null_count,
    std::move(list_mask));

  auto [struct_mask, struct_null_count] =
    cudf::test::detail::make_null_mask(struct_validity, struct_validity + num_rows);
  std::vector<std::unique_ptr<cudf::column>> children;
  children.push_back(std::move(list_col));
  auto struct_col = cudf::make_structs_column(
    num_rows, std::move(children), struct_null_count, std::move(struct_mask));
  cudf::table_view const expected{{*struct_col}};

  auto const filepath = temp_env->get_temp_filepath("ByteStreamSplitNestedListFloat.parquet");
  cudf::io::table_input_metadata metadata(expected);
  metadata.column_metadata[0].set_name("s");
  metadata.column_metadata[0].child(0).set_name("floats");
  metadata.column_metadata[0].child(0).child(1).set_encoding(
    cudf::io::column_encoding::BYTE_STREAM_SPLIT);
  cudf::io::write_parquet(
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, expected)
      .metadata(std::move(metadata))
      .dictionary_policy(cudf::io::dictionary_policy::NEVER)
      .max_page_size_rows(32)
      .write_v2_headers(true));

  // Prove that the requested encoding made it into the file, rather than only testing a writer
  // fallback. A nullable list leaf has RLE level encodings in addition to the data encoding.
  auto const source = cudf::io::datasource::create(filepath);
  cudf::io::parquet::FileMetaData fmd;
  read_footer(source, &fmd);
  auto const& encodings = fmd.row_groups.front().columns.front().meta_data.encodings;
  EXPECT_NE(
    std::find(encodings.begin(), encodings.end(), cudf::io::parquet::Encoding::BYTE_STREAM_SPLIT),
    encodings.end());

  for (auto const& [skip_rows, num_rows_to_read] : page_boundary_slices(num_rows)) {
    auto const result = cudf::io::read_parquet(
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
        .skip_rows(skip_rows)
        .num_rows(num_rows_to_read));
    auto const sliced = cudf::slice(expected, {skip_rows, skip_rows + num_rows_to_read});
    CUDF_TEST_EXPECT_TABLES_EQUAL(*result.tbl, sliced.front());
  }
}

TEST_F(ParquetReaderTest, ByteStreamSplitAllNullPages)
{
  // Only the first page has non-null values, so the other pages have no BYTE_STREAM_SPLIT data
  constexpr cudf::size_type num_rows  = 100;
  constexpr cudf::size_type list_size = 2;
  auto const values = cudf::detail::make_counting_transform_iterator(0, [](auto i) { return i; });
  auto const valids =
    cudf::detail::make_counting_transform_iterator(0, [](auto i) { return i < 10; });
  cudf::test::fixed_width_column_wrapper<int32_t> col(values, values + num_rows, valids);

  auto const offsets = cudf::detail::make_counting_transform_iterator(
    0, [](auto i) { return static_cast<cudf::size_type>(i * list_size); });
  auto const leaf_valids =
    cudf::detail::make_counting_transform_iterator(0, [](auto i) { return i < 10 * list_size; });
  auto list_col = cudf::make_lists_column(
    num_rows,
    cudf::test::fixed_width_column_wrapper<cudf::size_type>(offsets, offsets + num_rows + 1)
      .release(),
    cudf::test::fixed_width_column_wrapper<int32_t>(
      values, values + num_rows * list_size, leaf_valids)
      .release(),
    0,
    cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
  cudf::table_view const expected{{col, list_col->view()}};

  cudf::io::table_input_metadata metadata(expected);
  metadata.column_metadata[0].set_encoding(cudf::io::column_encoding::BYTE_STREAM_SPLIT);
  metadata.column_metadata[1].child(1).set_encoding(cudf::io::column_encoding::BYTE_STREAM_SPLIT);
  auto const filepath = temp_env->get_temp_filepath("ByteStreamSplitAllNullPages.parquet");
  cudf::io::write_parquet(
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, expected)
      .metadata(std::move(metadata))
      .max_page_size_rows(10)
      .max_page_fragment_size(10));

  // Read the whole file, a range that starts in the non-null page, and one inside all-null pages
  for (auto const [skip_rows, num_rows_to_read] :
       std::vector<std::pair<cudf::size_type, cudf::size_type>>{{0, num_rows}, {5, 10}, {15, 10}}) {
    auto const result = cudf::io::read_parquet(
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
        .skip_rows(skip_rows)
        .num_rows(num_rows_to_read));
    auto const sliced = cudf::slice(expected, {skip_rows, skip_rows + num_rows_to_read});
    CUDF_TEST_EXPECT_TABLES_EQUAL(sliced.front(), result.tbl->view());
  }
}

TEST_F(ParquetReaderTest, UserBoundsWithNullsMixedTypes)
{
  constexpr int num_rows = 32 * 1024;

  std::mt19937 gen(6542);
  std::bernoulli_distribution bn(0.7f);
  auto valids =
    cudf::detail::make_counting_transform_iterator(0, [&](int index) { return bn(gen); });
  auto values = cuda::counting_iterator<int>{0};

  // int64
  cudf::test::fixed_width_column_wrapper<int64_t> c0(values, values + num_rows, valids);

  // list<float>
  constexpr int floats_per_row = 4;
  auto c1_offset_iter          = cudf::detail::make_counting_transform_iterator(
    0, [](cudf::size_type idx) { return idx * floats_per_row; });
  cudf::test::fixed_width_column_wrapper<cudf::size_type> c1_offsets(c1_offset_iter,
                                                                     c1_offset_iter + num_rows + 1);
  cudf::test::fixed_width_column_wrapper<float> c1_floats(
    values, values + (num_rows * floats_per_row), valids);
  auto [null_mask, null_count] = cudf::test::detail::make_null_mask(valids, valids + num_rows);

  auto _c1 = cudf::make_lists_column(
    num_rows, c1_offsets.release(), c1_floats.release(), null_count, std::move(null_mask));
  auto c1 = cudf::purge_nonempty_nulls(*_c1);

  // list<list<int>>
  auto c2 = make_parquet_list_list_col<int>(0, num_rows, 5, 8, true);

  // struct<list<string>, int, float>
  std::vector<std::string> strings{
    "abc", "x", "bananas", "gpu", "minty", "backspace", "", "cayenne", "turbine", "soft"};
  std::uniform_int_distribution<int> uni(0, strings.size() - 1);
  auto string_iter = cudf::detail::make_counting_transform_iterator(
    0, [&](cudf::size_type idx) { return strings[uni(gen)]; });
  constexpr int string_per_row  = 3;
  constexpr int num_string_rows = num_rows * string_per_row;
  cudf::test::strings_column_wrapper string_col{string_iter, string_iter + num_string_rows};
  auto offset_iter = cudf::detail::make_counting_transform_iterator(
    0, [](cudf::size_type idx) { return idx * string_per_row; });
  cudf::test::fixed_width_column_wrapper<cudf::size_type> offsets(offset_iter,
                                                                  offset_iter + num_rows + 1);

  auto _c3_valids =
    cudf::detail::make_counting_transform_iterator(0, [&](int index) { return index % 200; });
  std::vector<bool> c3_valids(num_rows);
  std::copy(_c3_valids, _c3_valids + num_rows, c3_valids.begin());
  std::tie(null_mask, null_count) = cudf::test::detail::make_null_mask(valids, valids + num_rows);
  auto _c3_list                   = cudf::make_lists_column(
    num_rows, offsets.release(), string_col.release(), null_count, std::move(null_mask));
  auto c3_list = cudf::purge_nonempty_nulls(*_c3_list);
  cudf::test::fixed_width_column_wrapper<int> c3_ints(values, values + num_rows, valids);
  cudf::test::fixed_width_column_wrapper<float> c3_floats(values, values + num_rows, valids);
  std::vector<std::unique_ptr<cudf::column>> c3_children;
  c3_children.push_back(std::move(c3_list));
  c3_children.push_back(c3_ints.release());
  c3_children.push_back(c3_floats.release());
  cudf::test::structs_column_wrapper _c3(std::move(c3_children), c3_valids);
  auto c3 = cudf::purge_nonempty_nulls(_c3);

  // write it out
  cudf::table_view tbl({c0, *c1, *c2, *c3});
  auto filepath = temp_env->get_temp_filepath("UserBoundsWithNullsMixedTypes.parquet");
  cudf::io::parquet_writer_options out_args =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, tbl);
  cudf::io::write_parquet(out_args);

  // read it back
  std::vector<std::pair<int, int>> params{
    {-1, -1}, {0, num_rows}, {1, num_rows - 1}, {num_rows - 1, 1}, {517, 22000}};
  for (auto p : params) {
    cudf::io::parquet_reader_options read_args =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath});
    if (p.first >= 0) { read_args.set_skip_rows(p.first); }
    if (p.second >= 0) { read_args.set_num_rows(p.second); }
    auto result = cudf::io::read_parquet(read_args);

    p.first  = p.first < 0 ? 0 : p.first;
    p.second = p.second < 0 ? num_rows - p.first : p.second;
    std::vector<cudf::size_type> slice_indices{p.first, p.first + p.second};
    auto expected = cudf::slice(tbl, slice_indices);

    CUDF_TEST_EXPECT_TABLES_EQUAL(*result.tbl, expected[0]);
  }
}

TEST_F(ParquetReaderTest, UserBoundsWithNullsLarge)
{
  constexpr int num_rows = 30 * 10000;

  std::mt19937 gen(6747);
  std::bernoulli_distribution bn(0.7f);
  auto valids =
    cudf::detail::make_counting_transform_iterator(0, [&](int index) { return bn(gen); });
  auto values = cuda::counting_iterator<int>{0};

  cudf::test::fixed_width_column_wrapper<int> col(values, values + num_rows, valids);

  // this file will have row groups of 10,000 each
  cudf::table_view tbl({col});
  auto filepath = temp_env->get_temp_filepath("UserBoundsWithNullsLarge.parquet");
  cudf::io::parquet_writer_options out_args =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, tbl)
      .row_group_size_rows(10000)
      .max_page_size_rows(1000);
  cudf::io::write_parquet(out_args);

  // skip_rows / num_rows
  // clang-format off
  std::vector<std::pair<int, int>> params{ {-1, -1}, {31, -1}, {32, -1}, {33, -1}, {16130, -1}, {19999, -1},
                                           {31, 1}, {32, 1}, {33, 1},
                                           // deliberately span some row group boundaries
                                           {9900, 1001}, {9900, 2000}, {29999, 2}, {139997, -1},
                                           {167878, 3}, {229976, 31},
                                           {240031, 17}, {290001, 9899}, {299999, 1} };
  // clang-format on
  for (auto p : params) {
    cudf::io::parquet_reader_options read_args =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath});
    if (p.first >= 0) { read_args.set_skip_rows(p.first); }
    if (p.second >= 0) { read_args.set_num_rows(p.second); }
    auto result = cudf::io::read_parquet(read_args);

    p.first  = p.first < 0 ? 0 : p.first;
    p.second = p.second < 0 ? static_cast<cudf::column_view>(col).size() - p.first : p.second;
    std::vector<cudf::size_type> slice_indices{p.first, p.first + p.second};
    auto expected = cudf::slice(col, slice_indices);

    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result.tbl->get_column(0), expected[0]);
  }
}

TEST_F(ParquetReaderTest, ListUserBoundsWithNullsLarge)
{
  constexpr int num_rows = 5 * 10000;
  auto colp              = make_parquet_list_list_col<int>(0, num_rows, 5, 8, true);
  cudf::column_view col  = *colp;

  // this file will have row groups of 10,000 each
  cudf::table_view tbl({col});
  auto filepath = temp_env->get_temp_filepath("ListUserBoundsWithNullsLarge.parquet");
  cudf::io::parquet_writer_options out_args =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, tbl)
      .row_group_size_rows(10000)
      .max_page_size_rows(1000);
  cudf::io::write_parquet(out_args);

  // skip_rows / num_rows
  // clang-format off
  std::vector<std::pair<int, int>> params{ {-1, -1}, {31, -1}, {32, -1}, {33, -1}, {1670, -1}, {44997, -1},
                                           {31, 1}, {32, 1}, {33, 1},
                                           // deliberately span some row group boundaries
                                           {9900, 1001}, {9900, 2000}, {29999, 2},
                                           {16567, 3}, {42976, 31},
                                           {40231, 17}, {19000, 9899}, {49999, 1} };
  // clang-format on
  for (auto p : params) {
    cudf::io::parquet_reader_options read_args =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath});
    if (p.first >= 0) { read_args.set_skip_rows(p.first); }
    if (p.second >= 0) { read_args.set_num_rows(p.second); }
    auto result = cudf::io::read_parquet(read_args);

    p.first  = p.first < 0 ? 0 : p.first;
    p.second = p.second < 0 ? static_cast<cudf::column_view>(col).size() - p.first : p.second;
    std::vector<cudf::size_type> slice_indices{p.first, p.first + p.second};
    auto expected = cudf::slice(col, slice_indices);

    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result.tbl->get_column(0), expected[0]);
  }
}

TEST_F(ParquetReaderTest, NullableListAllNullPages)
{
  // Exercise repeated-level handling for nullable LIST pages that contain no leaf values because
  // every list is null.
  constexpr int num_rows = 257;
  std::vector<cudf::size_type> offsets(num_rows + 1, 0);
  auto validity                = cuda::make_constant_iterator(false);
  auto [null_mask, null_count] = cudf::test::detail::make_null_mask(validity, validity + num_rows);

  auto input = cudf::make_lists_column(
    num_rows,
    cudf::test::fixed_width_column_wrapper<cudf::size_type>(offsets.begin(), offsets.end())
      .release(),
    cudf::test::strings_column_wrapper{}.release(),
    null_count,
    std::move(null_mask));
  cudf::table_view const expected_table{{*input}};
  auto const filepath = temp_env->get_temp_filepath("NullableListAllNullPages.parquet");
  cudf::io::write_parquet(
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, expected_table)
      .max_page_size_rows(32)
      .max_page_fragment_size(32));

  for (auto const& [skip_rows, num_rows_to_read] : page_boundary_slices(num_rows)) {
    auto const result = cudf::io::read_parquet(
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
        .skip_rows(skip_rows)
        .num_rows(num_rows_to_read));
    auto const sliced = cudf::slice(expected_table, {skip_rows, skip_rows + num_rows_to_read});
    CUDF_TEST_EXPECT_TABLES_EQUAL(*result.tbl, sliced.front());
  }
}

TEST_F(ParquetReaderTest, ReorderedColumns)
{
  {
    auto a = cudf::test::strings_column_wrapper{{"a", "", "c"}, {true, false, true}};
    auto b = cudf::test::fixed_width_column_wrapper<int>{1, 2, 3};

    cudf::table_view tbl{{a, b}};
    auto filepath = write_parquet_temp_file(tbl, "ReorderedColumns.parquet", {"a", "b"});

    // read them out of order
    cudf::io::parquet_reader_options read_opts =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
        .column_names({"b", "a"});
    auto result = cudf::io::read_parquet(read_opts);

    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result.tbl->view().column(0), b);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result.tbl->view().column(1), a);
  }

  {
    auto a = cudf::test::fixed_width_column_wrapper<int>{1, 2, 3};
    auto b = cudf::test::strings_column_wrapper{{"a", "", "c"}, {true, false, true}};

    cudf::table_view tbl{{a, b}};
    auto filepath = write_parquet_temp_file(tbl, "ReorderedColumns2.parquet", {"a", "b"});

    // read them out of order
    cudf::io::parquet_reader_options read_opts =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
        .column_names({"b", "a"});
    auto result = cudf::io::read_parquet(read_opts);

    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result.tbl->view().column(0), b);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result.tbl->view().column(1), a);
  }

  auto a = cudf::test::fixed_width_column_wrapper<int>{1, 2, 3, 10, 20, 30};
  auto b = cudf::test::strings_column_wrapper{{"a", "", "c", "cats", "dogs", "owls"},
                                              {true, false, true, true, false, true}};
  auto c = cudf::test::fixed_width_column_wrapper<int>{{15, 16, 17, 25, 26, 32},
                                                       {false, true, true, true, true, false}};
  auto d = cudf::test::strings_column_wrapper{"ducks", "sheep", "cows", "fish", "birds", "ants"};

  cudf::table_view tbl{{a, b, c, d}};
  auto filepath = temp_env->get_temp_filepath("ReorderedColumns3.parquet");
  cudf::io::table_input_metadata md(tbl);
  md.column_metadata[0].set_name("a");
  md.column_metadata[0].set_parquet_field_id(10);
  md.column_metadata[1].set_name("b");
  md.column_metadata[1].set_parquet_field_id(11);
  md.column_metadata[2].set_name("c");
  md.column_metadata[2].set_parquet_field_id(12);
  md.column_metadata[3].set_name("d");
  md.column_metadata[3].set_parquet_field_id(13);
  cudf::io::parquet_writer_options opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, tbl)
      .metadata(std::move(md));
  cudf::io::write_parquet(opts);

  {
    // read them out of order using indices
    cudf::io::parquet_reader_options read_opts =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
        .column_indices({3, 0, 1, 2});
    auto result = cudf::io::read_parquet(read_opts);

    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result.tbl->view().column(0), d);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result.tbl->view().column(1), a);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result.tbl->view().column(2), b);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result.tbl->view().column(3), c);
  }

  {
    // read them out of order using Parquet field IDs
    cudf::io::parquet_reader_options read_opts =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
        .column_field_ids({13, 10, 11, 12});
    auto result = cudf::io::read_parquet(read_opts);

    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result.tbl->view().column(0), d);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result.tbl->view().column(1), a);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result.tbl->view().column(2), b);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result.tbl->view().column(3), c);
  }

  {
    // missing Parquet field IDs are errors when ignore_missing_columns is disabled
    cudf::io::parquet_reader_options read_opts =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
        .column_field_ids({999})
        .ignore_missing_columns(false);

    EXPECT_THROW(cudf::io::read_parquet(read_opts), std::invalid_argument);
  }

  {
    // read them out of order
    cudf::io::parquet_reader_options read_opts =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
        .column_names({"c", "d", "a", "b"});
    auto result = cudf::io::read_parquet(read_opts);

    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result.tbl->view().column(0), c);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result.tbl->view().column(1), d);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result.tbl->view().column(2), a);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result.tbl->view().column(3), b);
  }

  {
    // read them out of order using names
    cudf::io::parquet_reader_options read_opts =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
        .column_names({"d", "c", "b", "a"});
    auto result = cudf::io::read_parquet(read_opts);

    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result.tbl->view().column(0), d);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result.tbl->view().column(1), c);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result.tbl->view().column(2), b);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result.tbl->view().column(3), a);
  }

  {
    // read them out of order using indices
    cudf::io::parquet_reader_options read_opts =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
        .column_indices({3, 2, 1, 0});
    auto result = cudf::io::read_parquet(read_opts);

    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result.tbl->view().column(0), d);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result.tbl->view().column(1), c);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result.tbl->view().column(2), b);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result.tbl->view().column(3), a);
  }
}

TEST_F(ParquetReaderTest, SelectColumnByMissingFieldIds)
{
  auto const a = cudf::test::fixed_width_column_wrapper<int>{1, 2, 3};
  auto const b = cudf::test::fixed_width_column_wrapper<int>{4, 5, 6};
  cudf::table_view const table{{a, b}};
  auto const filepath = write_parquet_temp_file(table, "SelectColumnByMissingFieldIds.parquet");

  {
    auto const options = cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
                           .column_field_ids({1})
                           .build();
    auto const result = cudf::io::read_parquet(options);
    EXPECT_EQ(result.tbl->num_columns(), 0);
  }

  {
    auto const options = cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
                           .column_field_ids({1})
                           .ignore_missing_columns(false)
                           .build();
    EXPECT_THROW(cudf::io::read_parquet(options), std::invalid_argument);
  }
}

TEST_F(ParquetReaderTest, TimestampTypeMustHaveSecondBasedUnit)
{
  // The reader rescales timestamps by a clock rate in ticks per second, which TIMESTAMP_DAYS
  // cannot express: a request for it used to decode seconds as 8-byte values into a column
  // allocated at 4 bytes per row.
  auto options = cudf::io::parquet_reader_options{};
  for (auto const id : {cudf::type_id::EMPTY,
                        cudf::type_id::TIMESTAMP_SECONDS,
                        cudf::type_id::TIMESTAMP_MILLISECONDS,
                        cudf::type_id::TIMESTAMP_MICROSECONDS,
                        cudf::type_id::TIMESTAMP_NANOSECONDS}) {
    EXPECT_NO_THROW(options.set_timestamp_type(cudf::data_type{id}));
    EXPECT_EQ(options.get_timestamp_type().id(), id);
  }
  for (auto const id :
       {cudf::type_id::TIMESTAMP_DAYS, cudf::type_id::DURATION_SECONDS, cudf::type_id::INT64}) {
    EXPECT_THROW(options.set_timestamp_type(cudf::data_type{id}), std::invalid_argument);
  }
  // A rejected type leaves the previous one in place.
  EXPECT_EQ(options.get_timestamp_type().id(), cudf::type_id::TIMESTAMP_NANOSECONDS);
  EXPECT_THROW(cudf::io::parquet_reader_options_builder{}.timestamp_type(
                 cudf::data_type{cudf::type_id::TIMESTAMP_DAYS}),
               std::invalid_argument);
}

TEST_F(ParquetReaderTest, ReadTimestampsAsSeconds)
{
  // SupportedTimestampTypes (parquet_common.hpp) has no seconds member, so this is the read
  // coverage for the TIMESTAMP_SECONDS target: each finer unit is floored to whole seconds,
  // negative values included.
  auto const check = [&]<typename Timestamp>() {
    constexpr int64_t per_second = Timestamp::period::den;
    std::vector<int64_t> const ticks{0,
                                     per_second - 1,
                                     per_second,
                                     1'767'314'700 * per_second + per_second / 2,
                                     -1,
                                     -per_second,
                                     -per_second - 1};
    auto const input = column_wrapper<Timestamp, int64_t>(ticks.begin(), ticks.end());
    auto const expected =
      column_wrapper<cudf::timestamp_s, cudf::timestamp_s::rep>{0, 0, 1, 1'767'314'700, -1, -1, -2};
    auto const filepath =
      write_parquet_temp_file(cudf::table_view{{input}},
                              "ReadTimestampsAsSeconds_" + std::to_string(per_second) + ".parquet");

    auto const result = cudf::io::read_parquet(
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
        .timestamp_type(cudf::data_type{cudf::type_id::TIMESTAMP_SECONDS})
        .build());
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result.tbl->view().column(0), expected);
  };
  check.template operator()<cudf::timestamp_ms>();
  check.template operator()<cudf::timestamp_us>();
  check.template operator()<cudf::timestamp_ns>();
}

TEST_F(ParquetReaderTest, ColumnSelectionModesAreExclusive)
{
  auto selected_by_name = cudf::io::parquet_reader_options{};
  selected_by_name.set_column_names({});
  EXPECT_THROW(selected_by_name.set_column_indices({}), cudf::logic_error);
  EXPECT_THROW(selected_by_name.set_column_field_ids({}), cudf::logic_error);

  auto selected_by_index = cudf::io::parquet_reader_options{};
  selected_by_index.set_column_indices({});
  EXPECT_THROW(selected_by_index.set_column_field_ids({}), cudf::logic_error);
  EXPECT_THROW(selected_by_index.enable_allow_mismatched_pq_schemas(true), cudf::logic_error);

  auto selected_by_field_id = cudf::io::parquet_reader_options{};
  selected_by_field_id.set_column_field_ids({});
  EXPECT_THROW(selected_by_field_id.set_column_names({}), cudf::logic_error);

  auto mismatched_schemas_allowed = cudf::io::parquet_reader_options{};
  mismatched_schemas_allowed.enable_allow_mismatched_pq_schemas(true);
  EXPECT_THROW(mismatched_schemas_allowed.set_column_indices({}), cudf::logic_error);
}

TEST_F(ParquetReaderTest, SelectNestedColumn)
{
  // Struct<is_human:bool,
  //        Struct<weight:float,
  //               ages:int,
  //               land_unit:List<int>>,
  //               flats:List<List<int>>
  //              >
  //       >

  auto weights_col = cudf::test::fixed_width_column_wrapper<float>{1.1, 2.4, 5.3, 8.0, 9.6, 6.9};

  auto ages_col = cudf::test::fixed_width_column_wrapper<int32_t>{
    {48, 27, 25, 31, 351, 351}, {true, true, true, true, true, false}};

  auto struct_1 = cudf::test::structs_column_wrapper{{weights_col, ages_col},
                                                     {true, true, true, true, false, true}};

  auto is_human_col = cudf::test::fixed_width_column_wrapper<bool>{
    {true, true, false, false, false, false}, {true, true, false, true, true, false}};

  auto struct_2 = cudf::test::structs_column_wrapper{{is_human_col, struct_1},
                                                     {false, true, true, true, true, true}}
                    .release();

  auto input = table_view({*struct_2});

  cudf::io::table_input_metadata input_metadata(input);
  input_metadata.column_metadata[0].set_name("being");
  input_metadata.column_metadata[0].set_parquet_field_id(1);
  input_metadata.column_metadata[0].child(0).set_name("human?");
  input_metadata.column_metadata[0].child(0).set_parquet_field_id(2);
  input_metadata.column_metadata[0].child(1).set_name("particulars");
  input_metadata.column_metadata[0].child(1).set_parquet_field_id(3);
  input_metadata.column_metadata[0].child(1).child(0).set_name("weight");
  input_metadata.column_metadata[0].child(1).child(0).set_parquet_field_id(4);
  input_metadata.column_metadata[0].child(1).child(1).set_name("age");
  input_metadata.column_metadata[0].child(1).child(1).set_parquet_field_id(5);

  auto filepath = temp_env->get_temp_filepath("SelectNestedColumn.parquet");
  cudf::io::parquet_writer_options args =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, input)
      .metadata(std::move(input_metadata));
  cudf::io::write_parquet(args);

  {  // Test selecting a single leaf from the table
    auto expect_s_1 =
      cudf::test::structs_column_wrapper{{ages_col}, {true, true, true, true, false, true}};
    auto expect_s_2 =
      cudf::test::structs_column_wrapper{{expect_s_1}, {false, true, true, true, true, true}}
        .release();
    auto expected = table_view({*expect_s_2});

    cudf::io::table_input_metadata expected_metadata(expected);
    expected_metadata.column_metadata[0].set_name("being");
    expected_metadata.column_metadata[0].child(0).set_name("particulars");
    expected_metadata.column_metadata[0].child(0).child(0).set_name("age");

    cudf::io::parquet_reader_options read_args =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info(filepath))
        .column_names({"being.particulars.age"});
    auto result = cudf::io::read_parquet(read_args);
    CUDF_TEST_EXPECT_TABLES_EQUAL(expected, result.tbl->view());
    cudf::test::expect_metadata_equal(expected_metadata, result.metadata);

    // Test selecting a single leaf by Parquet field ID
    read_args = cudf::io::parquet_reader_options::builder(cudf::io::source_info(filepath))
                  .column_field_ids({5});
    result = cudf::io::read_parquet(read_args);
    CUDF_TEST_EXPECT_TABLES_EQUAL(expected, result.tbl->view());
    cudf::test::expect_metadata_equal(expected_metadata, result.metadata);
  }

  {  // Test selecting a non-leaf and expecting all hierarchy from that node onwards
    auto expected_s_1 = cudf::test::structs_column_wrapper{{weights_col, ages_col},
                                                           {true, true, true, true, false, true}};

    auto expect_s_2 =
      cudf::test::structs_column_wrapper{{expected_s_1}, {false, true, true, true, true, true}}
        .release();
    auto expected = table_view({*expect_s_2});

    cudf::io::table_input_metadata expected_metadata(expected);
    expected_metadata.column_metadata[0].set_name("being");
    expected_metadata.column_metadata[0].child(0).set_name("particulars");
    expected_metadata.column_metadata[0].child(0).child(0).set_name("weight");
    expected_metadata.column_metadata[0].child(0).child(1).set_name("age");

    cudf::io::parquet_reader_options read_args =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info(filepath))
        .column_names({"being.particulars"});
    auto result = cudf::io::read_parquet(read_args);
    CUDF_TEST_EXPECT_TABLES_EQUAL(expected, result.tbl->view());
    cudf::test::expect_metadata_equal(expected_metadata, result.metadata);

    // Test selecting a non-leaf by Parquet field ID
    read_args = cudf::io::parquet_reader_options::builder(cudf::io::source_info(filepath))
                  .column_field_ids({3});
    result = cudf::io::read_parquet(read_args);
    CUDF_TEST_EXPECT_TABLES_EQUAL(expected, result.tbl->view());
    cudf::test::expect_metadata_equal(expected_metadata, result.metadata);
  }

  {  // Test selecting struct children out of order
    cudf::io::parquet_reader_options read_args =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info(filepath))
        .column_names({"being.particulars.age", "being.particulars.weight", "being.human?"});
    auto const result = cudf::io::read_parquet(read_args);

    auto expect_s_1 = cudf::test::structs_column_wrapper{{ages_col, weights_col},
                                                         {true, true, true, true, false, true}};

    auto expect_s_2 = cudf::test::structs_column_wrapper{{expect_s_1, is_human_col},
                                                         {false, true, true, true, true, true}}
                        .release();

    auto expected = table_view({*expect_s_2});

    cudf::io::table_input_metadata expected_metadata(expected);
    expected_metadata.column_metadata[0].set_name("being");
    expected_metadata.column_metadata[0].child(0).set_name("particulars");
    expected_metadata.column_metadata[0].child(0).child(0).set_name("age");
    expected_metadata.column_metadata[0].child(0).child(1).set_name("weight");
    expected_metadata.column_metadata[0].child(1).set_name("human?");

    CUDF_TEST_EXPECT_TABLES_EQUAL(expected, result.tbl->view());
    cudf::test::expect_metadata_equal(expected_metadata, result.metadata);
  }
}

TEST_F(ParquetReaderTest, SelectMismatchedStructChildByFieldId)
{
  auto x_a      = cudf::test::fixed_width_column_wrapper<int32_t>{1, 2, 3};
  auto y_a      = cudf::test::fixed_width_column_wrapper<int32_t>{10, 20, 30};
  auto struct_a = cudf::test::structs_column_wrapper{{x_a, y_a}, {true, true, true}}.release();
  cudf::table_view const table_a{{*struct_a}};

  auto path_a = temp_env->get_temp_filepath("SelectNestedFieldIdChildOrderA.parquet");
  cudf::io::table_input_metadata metadata_a(table_a);
  metadata_a.column_metadata[0].set_name("record").set_parquet_field_id(1);
  metadata_a.column_metadata[0].child(0).set_name("x").set_parquet_field_id(2);
  metadata_a.column_metadata[0].child(1).set_name("y").set_parquet_field_id(3);
  auto write_args_a =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{path_a}, table_a)
      .metadata(std::move(metadata_a));
  cudf::io::write_parquet(write_args_a);

  auto y_b      = cudf::test::fixed_width_column_wrapper<int32_t>{{40, 50}, {true, false}};
  auto x_b      = cudf::test::fixed_width_column_wrapper<int32_t>{4, 5};
  auto struct_b = cudf::test::structs_column_wrapper{{y_b, x_b}, {true, true}}.release();
  cudf::table_view const table_b{{*struct_b}};

  auto path_b = temp_env->get_temp_filepath("SelectNestedFieldIdChildOrderB.parquet");
  cudf::io::table_input_metadata metadata_b(table_b);
  metadata_b.column_metadata[0].set_name("renamed_record").set_parquet_field_id(1);
  metadata_b.column_metadata[0].child(0).set_name("renamed_y").set_parquet_field_id(3);
  metadata_b.column_metadata[0].child(1).set_name("renamed_x").set_parquet_field_id(2);
  auto write_args_b =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{path_b}, table_b)
      .metadata(std::move(metadata_b));
  cudf::io::write_parquet(write_args_b);

  auto expected_x = cudf::test::fixed_width_column_wrapper<int32_t>{1, 2, 3, 4, 5};
  auto expected_y = cudf::test::fixed_width_column_wrapper<int32_t>{
    {10, 20, 30, 40, 50}, {true, true, true, true, false}};
  auto expected_struct =
    cudf::test::structs_column_wrapper{{expected_x, expected_y}, {true, true, true, true, true}}
      .release();
  cudf::table_view const expected{{*expected_struct}};

  auto const read_args =
    cudf::io::parquet_reader_options::builder(cudf::io::source_info{{path_a, path_b}})
      .allow_mismatched_pq_schemas(true)
      .column_field_ids({1})
      .build();
  auto const result = cudf::io::read_parquet(read_args);
  CUDF_TEST_EXPECT_TABLES_EQUAL(expected, result.tbl->view());
}

TEST_F(ParquetReaderTest, DecimalRead)
{
  {
    /* We could add a dataset to include this file, but we don't want tests in cudf to have data.
       This test is a temporary test until python gains the ability to write decimal, so we're
       embedding
       a parquet file directly into the code here to prevent issues with finding the file */
    constexpr unsigned int decimals_parquet_len = 2366;
    std::array<unsigned char, decimals_parquet_len> const decimals_parquet{
      0x50, 0x41, 0x52, 0x31, 0x15, 0x00, 0x15, 0xb0, 0x03, 0x15, 0xb8, 0x03, 0x2c, 0x15, 0x6a,
      0x15, 0x00, 0x15, 0x06, 0x15, 0x08, 0x1c, 0x36, 0x02, 0x28, 0x04, 0x7f, 0x96, 0x98, 0x00,
      0x18, 0x04, 0x81, 0x69, 0x67, 0xff, 0x00, 0x00, 0x00, 0xd8, 0x01, 0xf0, 0xd7, 0x04, 0x00,
      0x00, 0x00, 0x64, 0x01, 0x03, 0x06, 0x68, 0x12, 0xdc, 0xff, 0xbd, 0x18, 0xfd, 0xff, 0x64,
      0x13, 0x80, 0x00, 0xb3, 0x5d, 0x62, 0x00, 0x90, 0x35, 0xa9, 0xff, 0xa2, 0xde, 0xe3, 0xff,
      0xe9, 0xbf, 0x96, 0xff, 0x1f, 0x8a, 0x98, 0xff, 0xb1, 0x50, 0x34, 0x00, 0x88, 0x24, 0x59,
      0x00, 0x2a, 0x33, 0xbe, 0xff, 0xd5, 0x16, 0xbc, 0xff, 0x13, 0x50, 0x8d, 0xff, 0xcb, 0x63,
      0x2d, 0x00, 0x80, 0x8f, 0xbe, 0xff, 0x82, 0x40, 0x10, 0x00, 0x84, 0x68, 0x70, 0xff, 0x9b,
      0x69, 0x78, 0x00, 0x14, 0x6c, 0x10, 0x00, 0x50, 0xd9, 0xe1, 0xff, 0xaa, 0xcd, 0x6a, 0x00,
      0xcf, 0xb1, 0x28, 0x00, 0x77, 0x57, 0x8d, 0x00, 0xee, 0x05, 0x79, 0x00, 0xf0, 0x15, 0xeb,
      0xff, 0x02, 0xe2, 0x06, 0x00, 0x87, 0x43, 0x86, 0x00, 0xf8, 0x2d, 0x2e, 0x00, 0xee, 0x2e,
      0x98, 0xff, 0x39, 0xcb, 0x4d, 0x00, 0x1e, 0x6b, 0xea, 0xff, 0x80, 0x8e, 0x6c, 0xff, 0x97,
      0x25, 0x26, 0x00, 0x4d, 0x0d, 0x0a, 0x00, 0xca, 0x64, 0x7f, 0x00, 0xf4, 0xbe, 0xa1, 0xff,
      0xe2, 0x12, 0x6c, 0xff, 0xbd, 0x77, 0xae, 0xff, 0xf9, 0x4b, 0x36, 0x00, 0xb0, 0xe3, 0x79,
      0xff, 0xa2, 0x2a, 0x29, 0x00, 0xcd, 0x06, 0xbc, 0xff, 0x2d, 0xa3, 0x7e, 0x00, 0xa9, 0x08,
      0xa1, 0xff, 0xbf, 0x81, 0xd0, 0xff, 0x4f, 0x03, 0x73, 0x00, 0xb0, 0x99, 0x0c, 0x00, 0xbd,
      0x6f, 0xf8, 0xff, 0x6b, 0x02, 0x05, 0x00, 0xc1, 0xe1, 0xba, 0xff, 0x81, 0x69, 0x67, 0xff,
      0x7f, 0x96, 0x98, 0x00, 0x15, 0x00, 0x15, 0xd0, 0x06, 0x15, 0xda, 0x06, 0x2c, 0x15, 0x6a,
      0x15, 0x00, 0x15, 0x06, 0x15, 0x08, 0x1c, 0x36, 0x02, 0x28, 0x08, 0xff, 0x3f, 0x7a, 0x10,
      0xf3, 0x5a, 0x00, 0x00, 0x18, 0x08, 0x01, 0xc0, 0x85, 0xef, 0x0c, 0xa5, 0xff, 0xff, 0x00,
      0x00, 0x00, 0xa8, 0x03, 0xf4, 0xa7, 0x01, 0x04, 0x00, 0x00, 0x00, 0x64, 0x01, 0x03, 0x06,
      0x55, 0x6f, 0xc5, 0xe4, 0x9f, 0x1a, 0x00, 0x00, 0x47, 0x89, 0x0a, 0xe8, 0x58, 0xf0, 0xff,
      0xff, 0x63, 0xee, 0x21, 0xdd, 0xdd, 0xca, 0xff, 0xff, 0xbe, 0x6f, 0x3b, 0xaa, 0xe9, 0x3d,
      0x00, 0x00, 0xd6, 0x91, 0x2a, 0xb7, 0x08, 0x02, 0x00, 0x00, 0x75, 0x45, 0x2c, 0xd7, 0x76,
      0x0c, 0x00, 0x00, 0x54, 0x49, 0x92, 0x44, 0x9c, 0xbf, 0xff, 0xff, 0x41, 0xa9, 0x6d, 0xec,
      0x7a, 0xd0, 0xff, 0xff, 0x27, 0xa0, 0x23, 0x41, 0x44, 0xc1, 0xff, 0xff, 0x18, 0xd4, 0xe1,
      0x30, 0xd3, 0xe0, 0xff, 0xff, 0x59, 0xac, 0x14, 0xf4, 0xec, 0x58, 0x00, 0x00, 0x2c, 0x17,
      0x29, 0x57, 0x44, 0x13, 0x00, 0x00, 0xa2, 0x0d, 0x4a, 0xcc, 0x63, 0xff, 0xff, 0xff, 0x81,
      0x33, 0xbc, 0xda, 0xd5, 0xda, 0xff, 0xff, 0x4c, 0x05, 0xf4, 0x78, 0x19, 0xea, 0xff, 0xff,
      0x06, 0x71, 0x25, 0xde, 0x5a, 0xaf, 0xff, 0xff, 0x95, 0x32, 0x5f, 0x76, 0x98, 0xb3, 0xff,
      0xff, 0xf1, 0x34, 0x3c, 0xbf, 0xa8, 0xbe, 0xff, 0xff, 0x27, 0x73, 0x40, 0x0c, 0x7d, 0xcd,
      0xff, 0xff, 0x68, 0xa9, 0xc2, 0xe9, 0x2c, 0x03, 0x00, 0x00, 0x3f, 0x79, 0xd9, 0x04, 0x8c,
      0xe5, 0xff, 0xff, 0x91, 0xb4, 0x9b, 0xe3, 0x8f, 0x21, 0x00, 0x00, 0xb8, 0x20, 0xc8, 0xc2,
      0x4d, 0xa6, 0xff, 0xff, 0x47, 0xfa, 0xde, 0x36, 0x4a, 0xf3, 0xff, 0xff, 0x72, 0x80, 0x94,
      0x59, 0xdd, 0x4e, 0x00, 0x00, 0x29, 0xe4, 0xd6, 0x43, 0xb0, 0xf0, 0xff, 0xff, 0x68, 0x36,
      0xbc, 0x2d, 0xd1, 0xa9, 0xff, 0xff, 0xbc, 0xe4, 0xbe, 0xd7, 0xed, 0x1b, 0x00, 0x00, 0x02,
      0x8b, 0xcb, 0xd7, 0xed, 0x47, 0x00, 0x00, 0x3c, 0x06, 0xe4, 0xda, 0xc7, 0x47, 0x00, 0x00,
      0xf3, 0x39, 0x55, 0x28, 0x97, 0xba, 0xff, 0xff, 0x07, 0x79, 0x38, 0x4e, 0xe0, 0x21, 0x00,
      0x00, 0xde, 0xed, 0x1c, 0x23, 0x09, 0x49, 0x00, 0x00, 0x49, 0x46, 0x49, 0x5d, 0x8f, 0x34,
      0x00, 0x00, 0x38, 0x18, 0x50, 0xf6, 0xa1, 0x11, 0x00, 0x00, 0xdf, 0xb8, 0x19, 0x14, 0xd1,
      0xe1, 0xff, 0xff, 0x2c, 0x56, 0x72, 0x93, 0x64, 0x3f, 0x00, 0x00, 0x1c, 0xe0, 0xbe, 0x87,
      0x7d, 0xf9, 0xff, 0xff, 0x73, 0x0e, 0x3c, 0x01, 0x91, 0xf9, 0xff, 0xff, 0xb2, 0x37, 0x85,
      0x81, 0x5f, 0x54, 0x00, 0x00, 0x58, 0x44, 0xb0, 0x1a, 0xac, 0xbb, 0xff, 0xff, 0x36, 0xbf,
      0xbe, 0x5e, 0x22, 0xff, 0xff, 0xff, 0x06, 0x20, 0xa0, 0x23, 0x0d, 0x3b, 0x00, 0x00, 0x19,
      0xc6, 0x49, 0x0a, 0x00, 0xcf, 0xff, 0xff, 0x4f, 0xcd, 0xc6, 0x95, 0x4b, 0xf1, 0xff, 0xff,
      0xa3, 0x59, 0xaf, 0x65, 0xec, 0xe9, 0xff, 0xff, 0x58, 0xef, 0x05, 0x50, 0x63, 0xe4, 0xff,
      0xff, 0xc7, 0x6a, 0x9e, 0xf1, 0x69, 0x20, 0x00, 0x00, 0xd1, 0xb3, 0xc9, 0x14, 0xb2, 0x29,
      0x00, 0x00, 0x1d, 0x48, 0x16, 0x70, 0xf0, 0x40, 0x00, 0x00, 0x01, 0xc0, 0x85, 0xef, 0x0c,
      0xa5, 0xff, 0xff, 0xff, 0x3f, 0x7a, 0x10, 0xf3, 0x5a, 0x00, 0x00, 0x15, 0x00, 0x15, 0x90,
      0x0d, 0x15, 0x9a, 0x0d, 0x2c, 0x15, 0x6a, 0x15, 0x00, 0x15, 0x06, 0x15, 0x08, 0x1c, 0x36,
      0x02, 0x28, 0x10, 0x4b, 0x3b, 0x4c, 0xa8, 0x5a, 0x86, 0xc4, 0x7a, 0x09, 0x8a, 0x22, 0x3f,
      0xff, 0xff, 0xff, 0xff, 0x18, 0x10, 0xb4, 0xc4, 0xb3, 0x57, 0xa5, 0x79, 0x3b, 0x85, 0xf6,
      0x75, 0xdd, 0xc0, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0xc8, 0x06, 0xf4, 0x47, 0x03,
      0x04, 0x00, 0x00, 0x00, 0x64, 0x01, 0x03, 0x06, 0x05, 0x49, 0xf7, 0xfc, 0x89, 0x3d, 0x3e,
      0x20, 0x07, 0x72, 0x3e, 0xa1, 0x66, 0x81, 0x67, 0x80, 0x23, 0x78, 0x06, 0x68, 0x0e, 0x78,
      0xf5, 0x08, 0xed, 0x20, 0xcd, 0x0e, 0x7f, 0x9c, 0x70, 0xa0, 0xb9, 0x16, 0x44, 0xb2, 0x41,
      0x62, 0xba, 0x82, 0xad, 0xe1, 0x12, 0x9b, 0xa6, 0x53, 0x8d, 0x20, 0x27, 0xd5, 0x84, 0x63,
      0xb8, 0x07, 0x4b, 0x5b, 0xa4, 0x1c, 0xa4, 0x1c, 0x17, 0xbf, 0x4b, 0x00, 0x24, 0x04, 0x56,
      0xa8, 0x52, 0xaf, 0x33, 0xf7, 0xad, 0x7c, 0xc8, 0x83, 0x25, 0x13, 0xaf, 0x80, 0x25, 0x6f,
      0xbd, 0xd1, 0x15, 0x69, 0x64, 0x20, 0x7b, 0xd7, 0x33, 0xba, 0x66, 0x29, 0x8a, 0x00, 0xda,
      0x42, 0x07, 0x2c, 0x6c, 0x39, 0x76, 0x9f, 0xdc, 0x17, 0xad, 0xb6, 0x58, 0xdf, 0x5f, 0x00,
      0x18, 0x3a, 0xae, 0x1c, 0xd6, 0x5f, 0x9d, 0x78, 0x8d, 0x73, 0xdd, 0x3e, 0xd6, 0x18, 0x33,
      0x40, 0xe4, 0x36, 0xde, 0xb0, 0xb7, 0x33, 0x2a, 0x6b, 0x08, 0x03, 0x6c, 0x6d, 0x8f, 0x13,
      0x93, 0xd0, 0xd7, 0x87, 0x62, 0x63, 0x53, 0xfb, 0xd8, 0xbb, 0xc9, 0x54, 0x90, 0xd6, 0xa9,
      0x8f, 0xc8, 0x60, 0xbd, 0xec, 0x75, 0x23, 0x9a, 0x21, 0xec, 0xe4, 0x86, 0x43, 0xd7, 0xc1,
      0x88, 0xdc, 0x82, 0x00, 0x32, 0x79, 0xc9, 0x2b, 0x70, 0x85, 0xb7, 0x25, 0xa1, 0xcc, 0x7d,
      0x0b, 0x29, 0x03, 0xea, 0x80, 0xff, 0x9b, 0xf3, 0x24, 0x7f, 0xd1, 0xff, 0xf0, 0x22, 0x65,
      0x85, 0x99, 0x17, 0x63, 0xc2, 0xc0, 0xb7, 0x62, 0x05, 0xda, 0x7a, 0xa0, 0xc3, 0x2a, 0x6f,
      0x1f, 0xee, 0x1f, 0x31, 0xa8, 0x42, 0x80, 0xe4, 0xb7, 0x6c, 0xf6, 0xac, 0x47, 0xb0, 0x17,
      0x69, 0xcb, 0xff, 0x66, 0x8a, 0xd6, 0x25, 0x00, 0xf3, 0xcf, 0x0a, 0xaf, 0xf8, 0x92, 0x8a,
      0xa0, 0xdf, 0x71, 0x13, 0x8d, 0x9d, 0xff, 0x7e, 0xe0, 0x0a, 0x52, 0xf1, 0x97, 0x01, 0xa9,
      0x73, 0x27, 0xfd, 0x63, 0x58, 0x00, 0x32, 0xa6, 0xf6, 0x78, 0xb8, 0xe4, 0xfd, 0x20, 0x7c,
      0x90, 0xee, 0xad, 0x8c, 0xc9, 0x71, 0x35, 0x66, 0x71, 0x3c, 0xe0, 0xe4, 0x0b, 0xbb, 0xa0,
      0x50, 0xe9, 0xf2, 0x81, 0x1d, 0x3a, 0x95, 0x94, 0x00, 0xd5, 0x49, 0x00, 0x07, 0xdf, 0x21,
      0x53, 0x36, 0x8d, 0x9e, 0xd9, 0xa5, 0x52, 0x4d, 0x0d, 0x29, 0x74, 0xf0, 0x40, 0xbd, 0xda,
      0x63, 0x4e, 0xdd, 0x91, 0x8e, 0xa6, 0xa7, 0xf6, 0x78, 0x58, 0x3b, 0x0a, 0x5c, 0x60, 0x3c,
      0x15, 0x34, 0xf8, 0x2c, 0x21, 0xe3, 0x56, 0x1b, 0x9e, 0xd9, 0x56, 0xd3, 0x13, 0x2e, 0x80,
      0x2c, 0x36, 0xda, 0x1d, 0xc8, 0xfb, 0x52, 0xee, 0x17, 0xb3, 0x2b, 0xf3, 0xd2, 0xeb, 0x29,
      0xa0, 0x37, 0xa0, 0x12, 0xce, 0x1c, 0x50, 0x6a, 0xf4, 0x11, 0xcd, 0x96, 0x88, 0x3f, 0x43,
      0x78, 0xc0, 0x2c, 0x53, 0x6c, 0xa6, 0xdf, 0xb9, 0x9e, 0x93, 0xd4, 0x1e, 0xa9, 0x7f, 0x67,
      0xa6, 0xc1, 0x80, 0x46, 0x0f, 0x63, 0x7d, 0x15, 0xf2, 0x4c, 0xc5, 0xda, 0x11, 0x9a, 0x20,
      0x67, 0x27, 0xe8, 0x00, 0xec, 0x03, 0x1d, 0x15, 0xa7, 0x92, 0xb3, 0x1f, 0xda, 0x20, 0x92,
      0xd8, 0x00, 0xfb, 0x06, 0x80, 0xeb, 0x4b, 0x0c, 0xc1, 0x1f, 0x49, 0x40, 0x06, 0x8d, 0x8a,
      0xf8, 0x34, 0xb1, 0x0c, 0x1d, 0x20, 0xd0, 0x47, 0xe5, 0xb1, 0x7e, 0xf7, 0xe4, 0xb4, 0x7e,
      0x9c, 0x84, 0x18, 0x61, 0x32, 0x4f, 0xc0, 0xc2, 0xb2, 0xcc, 0x63, 0xf6, 0xe1, 0x16, 0xd6,
      0xd9, 0x4b, 0x74, 0x13, 0x01, 0xa1, 0xe2, 0x00, 0xb7, 0x9e, 0xc1, 0x3a, 0xc5, 0xaf, 0xe8,
      0x54, 0x07, 0x2a, 0x20, 0xfd, 0x2c, 0x6f, 0xb9, 0x80, 0x18, 0x92, 0x87, 0xa0, 0x81, 0x24,
      0x60, 0x47, 0x17, 0x4f, 0xbc, 0xbe, 0xf5, 0x03, 0x69, 0x80, 0xe3, 0x10, 0x54, 0xd6, 0x68,
      0x7d, 0x75, 0xd3, 0x0a, 0x45, 0x38, 0x9e, 0xa9, 0xfd, 0x05, 0x40, 0xd2, 0x1e, 0x6f, 0x5c,
      0x30, 0x10, 0xfe, 0x9b, 0x9f, 0x6d, 0xc0, 0x9d, 0x6c, 0x17, 0x7d, 0x00, 0x09, 0xb6, 0x8a,
      0x31, 0x8e, 0x1b, 0x6b, 0x84, 0x1e, 0x79, 0xce, 0x10, 0x55, 0x59, 0x6a, 0x40, 0x16, 0xdc,
      0x9a, 0xcf, 0x4d, 0xb0, 0x8f, 0xac, 0xe3, 0x8d, 0xee, 0xd2, 0xef, 0x01, 0x8c, 0xe0, 0x2b,
      0x24, 0xe5, 0xb4, 0xe1, 0x86, 0x72, 0x00, 0x30, 0x07, 0xce, 0x02, 0x23, 0x41, 0x33, 0x40,
      0xf0, 0x9b, 0xc2, 0x2d, 0x30, 0xec, 0x3b, 0x17, 0xb2, 0x8f, 0x64, 0x7d, 0xcd, 0x70, 0x9e,
      0x80, 0x22, 0xb5, 0xdf, 0x6d, 0x2a, 0x43, 0xd4, 0x2b, 0x5a, 0xf6, 0x96, 0xa6, 0xea, 0x91,
      0x62, 0x80, 0x39, 0xf2, 0x5a, 0x8e, 0xc0, 0xb9, 0x29, 0x99, 0x17, 0xe7, 0x35, 0x2c, 0xf6,
      0x4d, 0x18, 0x00, 0x48, 0x10, 0x85, 0xb4, 0x3f, 0x89, 0x60, 0x49, 0x6e, 0xf0, 0xcd, 0x9d,
      0x92, 0xeb, 0x96, 0x80, 0xcf, 0xf9, 0xf1, 0x46, 0x1d, 0xc0, 0x49, 0xb3, 0x36, 0x2e, 0x24,
      0xc8, 0xdb, 0x41, 0x72, 0x20, 0xf5, 0xde, 0x5c, 0xf9, 0x4a, 0x6e, 0xa0, 0x0b, 0x13, 0xfc,
      0x2d, 0x17, 0x07, 0x16, 0x5e, 0x00, 0x3c, 0x54, 0x41, 0x0e, 0xa2, 0x0d, 0xf3, 0x48, 0x12,
      0x2e, 0x7c, 0xab, 0x3c, 0x59, 0x1c, 0x40, 0xca, 0xb0, 0x71, 0xc7, 0x29, 0xf0, 0xbb, 0x9f,
      0xf4, 0x3f, 0x25, 0x49, 0xad, 0xc2, 0x8f, 0x80, 0x04, 0x38, 0x6d, 0x35, 0x02, 0xca, 0xe6,
      0x02, 0x83, 0x89, 0x4e, 0x74, 0xdb, 0x08, 0x5a, 0x80, 0x13, 0x99, 0xd4, 0x26, 0xc1, 0x27,
      0xce, 0xb0, 0x98, 0x99, 0xca, 0xf6, 0x3e, 0x50, 0x49, 0xd0, 0xbf, 0xcb, 0x6f, 0xbe, 0x5b,
      0x92, 0x63, 0xde, 0x94, 0xd3, 0x8f, 0x07, 0x06, 0x0f, 0x2b, 0x80, 0x36, 0xf1, 0x77, 0xf6,
      0x29, 0x33, 0x13, 0xa9, 0x4a, 0x55, 0x3d, 0x6c, 0xca, 0xdb, 0x4e, 0x40, 0xc4, 0x95, 0x54,
      0xf4, 0xe2, 0x8c, 0x1b, 0xa0, 0xfe, 0x30, 0x50, 0x9d, 0x62, 0xbc, 0x5c, 0x00, 0xb4, 0xc4,
      0xb3, 0x57, 0xa5, 0x79, 0x3b, 0x85, 0xf6, 0x75, 0xdd, 0xc0, 0x00, 0x00, 0x00, 0x01, 0x4b,
      0x3b, 0x4c, 0xa8, 0x5a, 0x86, 0xc4, 0x7a, 0x09, 0x8a, 0x22, 0x3f, 0xff, 0xff, 0xff, 0xff,
      0x15, 0x02, 0x19, 0x4c, 0x48, 0x0c, 0x73, 0x70, 0x61, 0x72, 0x6b, 0x5f, 0x73, 0x63, 0x68,
      0x65, 0x6d, 0x61, 0x15, 0x06, 0x00, 0x15, 0x02, 0x25, 0x02, 0x18, 0x06, 0x64, 0x65, 0x63,
      0x37, 0x70, 0x34, 0x25, 0x0a, 0x15, 0x08, 0x15, 0x0e, 0x00, 0x15, 0x04, 0x25, 0x02, 0x18,
      0x07, 0x64, 0x65, 0x63, 0x31, 0x34, 0x70, 0x35, 0x25, 0x0a, 0x15, 0x0a, 0x15, 0x1c, 0x00,
      0x15, 0x0e, 0x15, 0x20, 0x15, 0x02, 0x18, 0x08, 0x64, 0x65, 0x63, 0x33, 0x38, 0x70, 0x31,
      0x38, 0x25, 0x0a, 0x15, 0x24, 0x15, 0x4c, 0x00, 0x16, 0x6a, 0x19, 0x1c, 0x19, 0x3c, 0x26,
      0x08, 0x1c, 0x15, 0x02, 0x19, 0x35, 0x06, 0x08, 0x00, 0x19, 0x18, 0x06, 0x64, 0x65, 0x63,
      0x37, 0x70, 0x34, 0x15, 0x02, 0x16, 0x6a, 0x16, 0xf6, 0x03, 0x16, 0xfe, 0x03, 0x26, 0x08,
      0x3c, 0x36, 0x02, 0x28, 0x04, 0x7f, 0x96, 0x98, 0x00, 0x18, 0x04, 0x81, 0x69, 0x67, 0xff,
      0x00, 0x19, 0x1c, 0x15, 0x00, 0x15, 0x00, 0x15, 0x02, 0x00, 0x00, 0x00, 0x26, 0x86, 0x04,
      0x1c, 0x15, 0x04, 0x19, 0x35, 0x06, 0x08, 0x00, 0x19, 0x18, 0x07, 0x64, 0x65, 0x63, 0x31,
      0x34, 0x70, 0x35, 0x15, 0x02, 0x16, 0x6a, 0x16, 0xa6, 0x07, 0x16, 0xb0, 0x07, 0x26, 0x86,
      0x04, 0x3c, 0x36, 0x02, 0x28, 0x08, 0xff, 0x3f, 0x7a, 0x10, 0xf3, 0x5a, 0x00, 0x00, 0x18,
      0x08, 0x01, 0xc0, 0x85, 0xef, 0x0c, 0xa5, 0xff, 0xff, 0x00, 0x19, 0x1c, 0x15, 0x00, 0x15,
      0x00, 0x15, 0x02, 0x00, 0x00, 0x00, 0x26, 0xb6, 0x0b, 0x1c, 0x15, 0x0e, 0x19, 0x35, 0x06,
      0x08, 0x00, 0x19, 0x18, 0x08, 0x64, 0x65, 0x63, 0x33, 0x38, 0x70, 0x31, 0x38, 0x15, 0x02,
      0x16, 0x6a, 0x16, 0x86, 0x0e, 0x16, 0x90, 0x0e, 0x26, 0xb6, 0x0b, 0x3c, 0x36, 0x02, 0x28,
      0x10, 0x4b, 0x3b, 0x4c, 0xa8, 0x5a, 0x86, 0xc4, 0x7a, 0x09, 0x8a, 0x22, 0x3f, 0xff, 0xff,
      0xff, 0xff, 0x18, 0x10, 0xb4, 0xc4, 0xb3, 0x57, 0xa5, 0x79, 0x3b, 0x85, 0xf6, 0x75, 0xdd,
      0xc0, 0x00, 0x00, 0x00, 0x01, 0x00, 0x19, 0x1c, 0x15, 0x00, 0x15, 0x00, 0x15, 0x02, 0x00,
      0x00, 0x00, 0x16, 0xa2, 0x19, 0x16, 0x6a, 0x00, 0x19, 0x2c, 0x18, 0x18, 0x6f, 0x72, 0x67,
      0x2e, 0x61, 0x70, 0x61, 0x63, 0x68, 0x65, 0x2e, 0x73, 0x70, 0x61, 0x72, 0x6b, 0x2e, 0x76,
      0x65, 0x72, 0x73, 0x69, 0x6f, 0x6e, 0x18, 0x05, 0x33, 0x2e, 0x30, 0x2e, 0x31, 0x00, 0x18,
      0x29, 0x6f, 0x72, 0x67, 0x2e, 0x61, 0x70, 0x61, 0x63, 0x68, 0x65, 0x2e, 0x73, 0x70, 0x61,
      0x72, 0x6b, 0x2e, 0x73, 0x71, 0x6c, 0x2e, 0x70, 0x61, 0x72, 0x71, 0x75, 0x65, 0x74, 0x2e,
      0x72, 0x6f, 0x77, 0x2e, 0x6d, 0x65, 0x74, 0x61, 0x64, 0x61, 0x74, 0x61, 0x18, 0xf4, 0x01,
      0x7b, 0x22, 0x74, 0x79, 0x70, 0x65, 0x22, 0x3a, 0x22, 0x73, 0x74, 0x72, 0x75, 0x63, 0x74,
      0x22, 0x2c, 0x22, 0x66, 0x69, 0x65, 0x6c, 0x64, 0x73, 0x22, 0x3a, 0x5b, 0x7b, 0x22, 0x6e,
      0x61, 0x6d, 0x65, 0x22, 0x3a, 0x22, 0x64, 0x65, 0x63, 0x37, 0x70, 0x34, 0x22, 0x2c, 0x22,
      0x74, 0x79, 0x70, 0x65, 0x22, 0x3a, 0x22, 0x64, 0x65, 0x63, 0x69, 0x6d, 0x61, 0x6c, 0x28,
      0x37, 0x2c, 0x34, 0x29, 0x22, 0x2c, 0x22, 0x6e, 0x75, 0x6c, 0x6c, 0x61, 0x62, 0x6c, 0x65,
      0x22, 0x3a, 0x74, 0x72, 0x75, 0x65, 0x2c, 0x22, 0x6d, 0x65, 0x74, 0x61, 0x64, 0x61, 0x74,
      0x61, 0x22, 0x3a, 0x7b, 0x7d, 0x7d, 0x2c, 0x7b, 0x22, 0x6e, 0x61, 0x6d, 0x65, 0x22, 0x3a,
      0x22, 0x64, 0x65, 0x63, 0x31, 0x34, 0x70, 0x35, 0x22, 0x2c, 0x22, 0x74, 0x79, 0x70, 0x65,
      0x22, 0x3a, 0x22, 0x64, 0x65, 0x63, 0x69, 0x6d, 0x61, 0x6c, 0x28, 0x31, 0x34, 0x2c, 0x35,
      0x29, 0x22, 0x2c, 0x22, 0x6e, 0x75, 0x6c, 0x6c, 0x61, 0x62, 0x6c, 0x65, 0x22, 0x3a, 0x74,
      0x72, 0x75, 0x65, 0x2c, 0x22, 0x6d, 0x65, 0x74, 0x61, 0x64, 0x61, 0x74, 0x61, 0x22, 0x3a,
      0x7b, 0x7d, 0x7d, 0x2c, 0x7b, 0x22, 0x6e, 0x61, 0x6d, 0x65, 0x22, 0x3a, 0x22, 0x64, 0x65,
      0x63, 0x33, 0x38, 0x70, 0x31, 0x38, 0x22, 0x2c, 0x22, 0x74, 0x79, 0x70, 0x65, 0x22, 0x3a,
      0x22, 0x64, 0x65, 0x63, 0x69, 0x6d, 0x61, 0x6c, 0x28, 0x33, 0x38, 0x2c, 0x31, 0x38, 0x29,
      0x22, 0x2c, 0x22, 0x6e, 0x75, 0x6c, 0x6c, 0x61, 0x62, 0x6c, 0x65, 0x22, 0x3a, 0x74, 0x72,
      0x75, 0x65, 0x2c, 0x22, 0x6d, 0x65, 0x74, 0x61, 0x64, 0x61, 0x74, 0x61, 0x22, 0x3a, 0x7b,
      0x7d, 0x7d, 0x5d, 0x7d, 0x00, 0x18, 0x4a, 0x70, 0x61, 0x72, 0x71, 0x75, 0x65, 0x74, 0x2d,
      0x6d, 0x72, 0x20, 0x76, 0x65, 0x72, 0x73, 0x69, 0x6f, 0x6e, 0x20, 0x31, 0x2e, 0x31, 0x30,
      0x2e, 0x31, 0x20, 0x28, 0x62, 0x75, 0x69, 0x6c, 0x64, 0x20, 0x61, 0x38, 0x39, 0x64, 0x66,
      0x38, 0x66, 0x39, 0x39, 0x33, 0x32, 0x62, 0x36, 0x65, 0x66, 0x36, 0x36, 0x33, 0x33, 0x64,
      0x30, 0x36, 0x30, 0x36, 0x39, 0x65, 0x35, 0x30, 0x63, 0x39, 0x62, 0x37, 0x39, 0x37, 0x30,
      0x62, 0x65, 0x62, 0x64, 0x31, 0x29, 0x19, 0x3c, 0x1c, 0x00, 0x00, 0x1c, 0x00, 0x00, 0x1c,
      0x00, 0x00, 0x00, 0xd3, 0x02, 0x00, 0x00, 0x50, 0x41, 0x52, 0x31};

    cudf::io::parquet_reader_options read_opts =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{cudf::host_span{
        reinterpret_cast<std::byte const*>(decimals_parquet.data()), decimals_parquet.size()}});
    auto result = cudf::io::read_parquet(read_opts);

    auto validity = cudf::test::iterators::null_at(50);

    EXPECT_EQ(result.tbl->view().num_columns(), 3);

    std::array<int32_t, 53> col0_data{
      -2354584, -190275,  8393572,  6446515,  -5687920, -1843550, -6897687, -6780385, 3428529,
      5842056,  -4312278, -4450603, -7516141, 2974667,  -4288640, 1065090,  -9410428, 7891355,
      1076244,  -1975984, 6999466,  2666959,  9262967,  7931374,  -1370640, 451074,   8799111,
      3026424,  -6803730, 5098297,  -1414370, -9662848, 2499991,  658765,   8348874,  -6177036,
      -9694494, -5343299, 3558393,  -8789072, 2697890,  -4454707, 8299309,  -6223703, -3112513,
      7537487,  825776,   -495683,  328299,   -4529727, 0,        -9999999, 9999999};

    EXPECT_EQ(static_cast<std::size_t>(result.tbl->view().column(0).size()),
              sizeof(col0_data) / sizeof(col0_data[0]));
    cudf::test::fixed_point_column_wrapper<int32_t> col0(
      std::begin(col0_data), std::end(col0_data), validity, numeric::scale_type{-4});
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result.tbl->view().column(0), col0);

    std::array<int64_t, 53> col1_data{29274040266581,  -17210335917753, -58420730139037,
                                      68073792696254,  2236456014294,   13704555677045,
                                      -70797090469548, -52248605513407, -68976081919961,
                                      -34277313883112, 97774730521689,  21184241014572,
                                      -670882460254,   -40862944054399, -24079852370612,
                                      -88670167797498, -84007574359403, -71843004533519,
                                      -55538016554201, 3491435293032,   -29085437167297,
                                      36901882672273,  -98622066122568, -13974902998457,
                                      86712597643378,  -16835133643735, -94759096142232,
                                      30708340810940,  79086853262082,  78923696440892,
                                      -76316597208589, 37247268714759,  80303592631774,
                                      57790350050889,  19387319851064,  -33186875066145,
                                      69701203023404,  -7157433049060,  -7073790423437,
                                      92769171617714,  -75127120182184, -951893180618,
                                      64927618310150,  -53875897154023, -16168039035569,
                                      -24273449166429, -30359781249192, 35639397345991,
                                      45844829680593,  71401416837149,  0,
                                      -99999999999999, 99999999999999};

    EXPECT_EQ(static_cast<std::size_t>(result.tbl->view().column(1).size()), col1_data.size());
    cudf::test::fixed_point_column_wrapper<int64_t> col1(
      col1_data.begin(), col1_data.end(), validity, numeric::scale_type{-5});
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result.tbl->view().column(1), col1);

    cudf::io::parquet_reader_options read_strict_opts = read_opts;
    read_strict_opts.set_column_names({"dec7p4", "dec14p5"});
    EXPECT_NO_THROW(cudf::io::read_parquet(read_strict_opts));
  }
  {
    // dec7p3: Decimal(precision=7, scale=3) backed by FIXED_LENGTH_BYTE_ARRAY(length = 4)
    // dec12p11: Decimal(precision=12, scale=11) backed by FIXED_LENGTH_BYTE_ARRAY(length = 6)
    // dec20p1: Decimal(precision=20, scale=1) backed by FIXED_LENGTH_BYTE_ARRAY(length = 9)
    std::array<unsigned char, 1226> const fixed_len_bytes_decimal_parquet{
      0x50, 0x41, 0x52, 0x31, 0x15, 0x00, 0x15, 0xA8, 0x01, 0x15, 0xAE, 0x01, 0x2C, 0x15, 0x28,
      0x15, 0x00, 0x15, 0x06, 0x15, 0x08, 0x1C, 0x36, 0x02, 0x28, 0x04, 0x00, 0x97, 0x45, 0x72,
      0x18, 0x04, 0x00, 0x01, 0x81, 0x3B, 0x00, 0x00, 0x00, 0x54, 0xF0, 0x53, 0x04, 0x00, 0x00,
      0x00, 0x26, 0x01, 0x03, 0x00, 0x00, 0x61, 0x10, 0xCF, 0x00, 0x0A, 0xA9, 0x08, 0x00, 0x77,
      0x58, 0x6F, 0x00, 0x6B, 0xEE, 0xA4, 0x00, 0x92, 0xF8, 0x94, 0x00, 0x2E, 0x18, 0xD4, 0x00,
      0x4F, 0x45, 0x33, 0x00, 0x97, 0x45, 0x72, 0x00, 0x0D, 0xC2, 0x75, 0x00, 0x76, 0xAA, 0xAA,
      0x00, 0x30, 0x9F, 0x86, 0x00, 0x4B, 0x9D, 0xB1, 0x00, 0x4E, 0x4B, 0x3B, 0x00, 0x01, 0x81,
      0x3B, 0x00, 0x22, 0xD4, 0x53, 0x00, 0x72, 0xC4, 0xAF, 0x00, 0x43, 0x9B, 0x72, 0x00, 0x1D,
      0x91, 0xC3, 0x00, 0x45, 0x27, 0x48, 0x15, 0x00, 0x15, 0xF4, 0x01, 0x15, 0xFA, 0x01, 0x2C,
      0x15, 0x28, 0x15, 0x00, 0x15, 0x06, 0x15, 0x08, 0x1C, 0x36, 0x02, 0x28, 0x06, 0x00, 0xD5,
      0xD7, 0x31, 0x99, 0xA6, 0x18, 0x06, 0xFF, 0x17, 0x2B, 0x5A, 0xF0, 0x01, 0x00, 0x00, 0x00,
      0x7A, 0xF0, 0x79, 0x04, 0x00, 0x00, 0x00, 0x24, 0x01, 0x03, 0x02, 0x00, 0x54, 0x23, 0xCF,
      0x13, 0x0A, 0x00, 0x07, 0x22, 0xB1, 0x21, 0x7E, 0x00, 0x64, 0x19, 0xD6, 0xD2, 0xA5, 0x00,
      0x61, 0x7F, 0xF6, 0xB9, 0xB0, 0x00, 0xD0, 0x7F, 0x9C, 0xA9, 0xE9, 0x00, 0x65, 0x58, 0xF0,
      0xAD, 0xFB, 0x00, 0xBC, 0x61, 0xE2, 0x03, 0xDA, 0xFF, 0x17, 0x2B, 0x5A, 0xF0, 0x01, 0x00,
      0x63, 0x4B, 0x4C, 0xFE, 0x45, 0x00, 0x7A, 0xA0, 0xD8, 0xD1, 0xC0, 0x00, 0xC0, 0x63, 0xF7,
      0x9D, 0x0A, 0x00, 0x88, 0x22, 0x0F, 0x1B, 0x25, 0x00, 0x1A, 0x80, 0x56, 0x34, 0xC7, 0x00,
      0x5F, 0x48, 0x61, 0x09, 0x7C, 0x00, 0x61, 0xEF, 0x92, 0x42, 0x2F, 0x00, 0xD5, 0xD7, 0x31,
      0x99, 0xA6, 0xFF, 0x17, 0x2B, 0x5A, 0xF0, 0x01, 0x00, 0x71, 0xDD, 0xE2, 0x22, 0x7B, 0x00,
      0x54, 0xBF, 0xAE, 0xE9, 0x3C, 0x15, 0x00, 0x15, 0xD4, 0x02, 0x15, 0xDC, 0x02, 0x2C, 0x15,
      0x28, 0x15, 0x00, 0x15, 0x06, 0x15, 0x08, 0x1C, 0x36, 0x04, 0x28, 0x09, 0x00, 0x7D, 0xFE,
      0x02, 0xDA, 0xB2, 0x62, 0xA3, 0xFB, 0x18, 0x09, 0x00, 0x03, 0x9C, 0xCD, 0x5A, 0xAC, 0xBB,
      0xF1, 0xE3, 0x00, 0x00, 0x00, 0xAA, 0x01, 0xF0, 0xA9, 0x04, 0x00, 0x00, 0x00, 0x07, 0xBF,
      0xBF, 0x0F, 0x00, 0x7D, 0xFE, 0x02, 0xDA, 0xB2, 0x62, 0xA3, 0xFB, 0x00, 0x7D, 0x9A, 0xCB,
      0xDA, 0x4B, 0x10, 0x8B, 0xAC, 0x00, 0x20, 0xBA, 0x97, 0x87, 0x2E, 0x3B, 0x4E, 0x04, 0x00,
      0x15, 0xBB, 0xC2, 0xDF, 0x2D, 0x25, 0x08, 0xB6, 0x00, 0x5C, 0x67, 0x0E, 0x36, 0x30, 0xF1,
      0xAC, 0xA4, 0x00, 0x44, 0xF1, 0x8E, 0xFB, 0x17, 0x5E, 0xE1, 0x96, 0x00, 0x64, 0x69, 0xF9,
      0x66, 0x3F, 0x11, 0xED, 0xB9, 0x00, 0x45, 0xB5, 0xDA, 0x14, 0x9C, 0xA3, 0xFA, 0x64, 0x00,
      0x26, 0x5F, 0xDE, 0xD7, 0x67, 0x95, 0xEF, 0xB1, 0x00, 0x35, 0xDB, 0x9B, 0x88, 0x46, 0xD0,
      0xA1, 0x0E, 0x00, 0x45, 0xA9, 0x92, 0x8E, 0x89, 0xD1, 0xAC, 0x4C, 0x00, 0x4C, 0xF1, 0xCB,
      0x27, 0x82, 0x3A, 0x7D, 0xB7, 0x00, 0x64, 0xD3, 0xD2, 0x2F, 0x9C, 0x83, 0x16, 0x75, 0x00,
      0x15, 0xDF, 0xC2, 0xA9, 0x63, 0xB8, 0x33, 0x65, 0x00, 0x27, 0x40, 0x28, 0x97, 0x05, 0x8E,
      0xE3, 0x46, 0x00, 0x03, 0x9C, 0xCD, 0x5A, 0xAC, 0xBB, 0xF1, 0xE3, 0x00, 0x22, 0x23, 0xF5,
      0xE8, 0x9D, 0x55, 0xD4, 0x9C, 0x00, 0x25, 0xB9, 0xD8, 0x87, 0x2D, 0xF1, 0xF2, 0x17, 0x15,
      0x02, 0x19, 0x4C, 0x48, 0x0C, 0x73, 0x70, 0x61, 0x72, 0x6B, 0x5F, 0x73, 0x63, 0x68, 0x65,
      0x6D, 0x61, 0x15, 0x06, 0x00, 0x15, 0x0E, 0x15, 0x08, 0x15, 0x02, 0x18, 0x06, 0x64, 0x65,
      0x63, 0x37, 0x70, 0x33, 0x25, 0x0A, 0x15, 0x06, 0x15, 0x0E, 0x00, 0x15, 0x0E, 0x15, 0x0C,
      0x15, 0x02, 0x18, 0x08, 0x64, 0x65, 0x63, 0x31, 0x32, 0x70, 0x31, 0x31, 0x25, 0x0A, 0x15,
      0x16, 0x15, 0x18, 0x00, 0x15, 0x0E, 0x15, 0x12, 0x15, 0x02, 0x18, 0x07, 0x64, 0x65, 0x63,
      0x32, 0x30, 0x70, 0x31, 0x25, 0x0A, 0x15, 0x02, 0x15, 0x28, 0x00, 0x16, 0x28, 0x19, 0x1C,
      0x19, 0x3C, 0x26, 0x08, 0x1C, 0x15, 0x0E, 0x19, 0x35, 0x06, 0x08, 0x00, 0x19, 0x18, 0x06,
      0x64, 0x65, 0x63, 0x37, 0x70, 0x33, 0x15, 0x02, 0x16, 0x28, 0x16, 0xEE, 0x01, 0x16, 0xF4,
      0x01, 0x26, 0x08, 0x3C, 0x36, 0x02, 0x28, 0x04, 0x00, 0x97, 0x45, 0x72, 0x18, 0x04, 0x00,
      0x01, 0x81, 0x3B, 0x00, 0x19, 0x1C, 0x15, 0x00, 0x15, 0x00, 0x15, 0x02, 0x00, 0x00, 0x00,
      0x26, 0xFC, 0x01, 0x1C, 0x15, 0x0E, 0x19, 0x35, 0x06, 0x08, 0x00, 0x19, 0x18, 0x08, 0x64,
      0x65, 0x63, 0x31, 0x32, 0x70, 0x31, 0x31, 0x15, 0x02, 0x16, 0x28, 0x16, 0xC2, 0x02, 0x16,
      0xC8, 0x02, 0x26, 0xFC, 0x01, 0x3C, 0x36, 0x02, 0x28, 0x06, 0x00, 0xD5, 0xD7, 0x31, 0x99,
      0xA6, 0x18, 0x06, 0xFF, 0x17, 0x2B, 0x5A, 0xF0, 0x01, 0x00, 0x19, 0x1C, 0x15, 0x00, 0x15,
      0x00, 0x15, 0x02, 0x00, 0x00, 0x00, 0x26, 0xC4, 0x04, 0x1C, 0x15, 0x0E, 0x19, 0x35, 0x06,
      0x08, 0x00, 0x19, 0x18, 0x07, 0x64, 0x65, 0x63, 0x32, 0x30, 0x70, 0x31, 0x15, 0x02, 0x16,
      0x28, 0x16, 0xAE, 0x03, 0x16, 0xB6, 0x03, 0x26, 0xC4, 0x04, 0x3C, 0x36, 0x04, 0x28, 0x09,
      0x00, 0x7D, 0xFE, 0x02, 0xDA, 0xB2, 0x62, 0xA3, 0xFB, 0x18, 0x09, 0x00, 0x03, 0x9C, 0xCD,
      0x5A, 0xAC, 0xBB, 0xF1, 0xE3, 0x00, 0x19, 0x1C, 0x15, 0x00, 0x15, 0x00, 0x15, 0x02, 0x00,
      0x00, 0x00, 0x16, 0xDE, 0x07, 0x16, 0x28, 0x00, 0x19, 0x2C, 0x18, 0x18, 0x6F, 0x72, 0x67,
      0x2E, 0x61, 0x70, 0x61, 0x63, 0x68, 0x65, 0x2E, 0x73, 0x70, 0x61, 0x72, 0x6B, 0x2E, 0x76,
      0x65, 0x72, 0x73, 0x69, 0x6F, 0x6E, 0x18, 0x05, 0x33, 0x2E, 0x30, 0x2E, 0x31, 0x00, 0x18,
      0x29, 0x6F, 0x72, 0x67, 0x2E, 0x61, 0x70, 0x61, 0x63, 0x68, 0x65, 0x2E, 0x73, 0x70, 0x61,
      0x72, 0x6B, 0x2E, 0x73, 0x71, 0x6C, 0x2E, 0x70, 0x61, 0x72, 0x71, 0x75, 0x65, 0x74, 0x2E,
      0x72, 0x6F, 0x77, 0x2E, 0x6D, 0x65, 0x74, 0x61, 0x64, 0x61, 0x74, 0x61, 0x18, 0xF4, 0x01,
      0x7B, 0x22, 0x74, 0x79, 0x70, 0x65, 0x22, 0x3A, 0x22, 0x73, 0x74, 0x72, 0x75, 0x63, 0x74,
      0x22, 0x2C, 0x22, 0x66, 0x69, 0x65, 0x6C, 0x64, 0x73, 0x22, 0x3A, 0x5B, 0x7B, 0x22, 0x6E,
      0x61, 0x6D, 0x65, 0x22, 0x3A, 0x22, 0x64, 0x65, 0x63, 0x37, 0x70, 0x33, 0x22, 0x2C, 0x22,
      0x74, 0x79, 0x70, 0x65, 0x22, 0x3A, 0x22, 0x64, 0x65, 0x63, 0x69, 0x6D, 0x61, 0x6C, 0x28,
      0x37, 0x2C, 0x33, 0x29, 0x22, 0x2C, 0x22, 0x6E, 0x75, 0x6C, 0x6C, 0x61, 0x62, 0x6C, 0x65,
      0x22, 0x3A, 0x74, 0x72, 0x75, 0x65, 0x2C, 0x22, 0x6D, 0x65, 0x74, 0x61, 0x64, 0x61, 0x74,
      0x61, 0x22, 0x3A, 0x7B, 0x7D, 0x7D, 0x2C, 0x7B, 0x22, 0x6E, 0x61, 0x6D, 0x65, 0x22, 0x3A,
      0x22, 0x64, 0x65, 0x63, 0x31, 0x32, 0x70, 0x31, 0x31, 0x22, 0x2C, 0x22, 0x74, 0x79, 0x70,
      0x65, 0x22, 0x3A, 0x22, 0x64, 0x65, 0x63, 0x69, 0x6D, 0x61, 0x6C, 0x28, 0x31, 0x32, 0x2C,
      0x31, 0x31, 0x29, 0x22, 0x2C, 0x22, 0x6E, 0x75, 0x6C, 0x6C, 0x61, 0x62, 0x6C, 0x65, 0x22,
      0x3A, 0x74, 0x72, 0x75, 0x65, 0x2C, 0x22, 0x6D, 0x65, 0x74, 0x61, 0x64, 0x61, 0x74, 0x61,
      0x22, 0x3A, 0x7B, 0x7D, 0x7D, 0x2C, 0x7B, 0x22, 0x6E, 0x61, 0x6D, 0x65, 0x22, 0x3A, 0x22,
      0x64, 0x65, 0x63, 0x32, 0x30, 0x70, 0x31, 0x22, 0x2C, 0x22, 0x74, 0x79, 0x70, 0x65, 0x22,
      0x3A, 0x22, 0x64, 0x65, 0x63, 0x69, 0x6D, 0x61, 0x6C, 0x28, 0x32, 0x30, 0x2C, 0x31, 0x29,
      0x22, 0x2C, 0x22, 0x6E, 0x75, 0x6C, 0x6C, 0x61, 0x62, 0x6C, 0x65, 0x22, 0x3A, 0x74, 0x72,
      0x75, 0x65, 0x2C, 0x22, 0x6D, 0x65, 0x74, 0x61, 0x64, 0x61, 0x74, 0x61, 0x22, 0x3A, 0x7B,
      0x7D, 0x7D, 0x5D, 0x7D, 0x00, 0x18, 0x4A, 0x70, 0x61, 0x72, 0x71, 0x75, 0x65, 0x74, 0x2D,
      0x6D, 0x72, 0x20, 0x76, 0x65, 0x72, 0x73, 0x69, 0x6F, 0x6E, 0x20, 0x31, 0x2E, 0x31, 0x30,
      0x2E, 0x31, 0x20, 0x28, 0x62, 0x75, 0x69, 0x6C, 0x64, 0x20, 0x61, 0x38, 0x39, 0x64, 0x66,
      0x38, 0x66, 0x39, 0x39, 0x33, 0x32, 0x62, 0x36, 0x65, 0x66, 0x36, 0x36, 0x33, 0x33, 0x64,
      0x30, 0x36, 0x30, 0x36, 0x39, 0x65, 0x35, 0x30, 0x63, 0x39, 0x62, 0x37, 0x39, 0x37, 0x30,
      0x62, 0x65, 0x62, 0x64, 0x31, 0x29, 0x19, 0x3C, 0x1C, 0x00, 0x00, 0x1C, 0x00, 0x00, 0x1C,
      0x00, 0x00, 0x00, 0xC5, 0x02, 0x00, 0x00, 0x50, 0x41, 0x52, 0x31,
    };

    unsigned int parquet_len = 1226;

    cudf::io::parquet_reader_options read_opts =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{cudf::host_span{
        reinterpret_cast<std::byte const*>(fixed_len_bytes_decimal_parquet.data()), parquet_len}});
    auto result = cudf::io::read_parquet(read_opts);
    EXPECT_EQ(result.tbl->view().num_columns(), 3);

    auto validity_c0 = cudf::test::iterators::nulls_at({19});
    std::array col0_data{6361295, 698632,  7821423, 7073444, 9631892, 3021012, 5195059,
                         9913714, 901749,  7776938, 3186566, 4955569, 5131067, 98619,
                         2282579, 7521455, 4430706, 1937859, 4532040, 0};

    EXPECT_EQ(static_cast<std::size_t>(result.tbl->view().column(0).size()), col0_data.size());
    cudf::test::fixed_point_column_wrapper<int32_t> col0(
      col0_data.begin(), col0_data.end(), validity_c0, numeric::scale_type{-3});
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result.tbl->view().column(0), col0);

    auto validity_c1 = cudf::test::iterators::nulls_at({18});
    std::array<int64_t, 20> col1_data{361378026250,
                                      30646804862,
                                      429930238629,
                                      418758703536,
                                      895494171113,
                                      435283865083,
                                      809096053722,
                                      -999999999999,
                                      426465099333,
                                      526684574144,
                                      826310892810,
                                      584686967589,
                                      113822282951,
                                      409236212092,
                                      420631167535,
                                      918438386086,
                                      -999999999999,
                                      489053889147,
                                      0,
                                      363993164092};

    EXPECT_EQ(static_cast<std::size_t>(result.tbl->view().column(1).size()), col1_data.size());
    cudf::test::fixed_point_column_wrapper<int64_t> col1(
      col1_data.begin(), col1_data.end(), validity_c1, numeric::scale_type{-11});
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result.tbl->view().column(1), col1);

    auto validity_c2 = cudf::test::iterators::nulls_at({6, 14});
    std::array<__int128_t, 20> col2_data{9078697037144433659,
                                         9050770539577117612,
                                         2358363961733893636,
                                         1566059559232276662,
                                         6658306200002735268,
                                         4967909073046397334,
                                         0,
                                         7235588493887532473,
                                         5023160741463849572,
                                         2765173712965988273,
                                         3880866513515749646,
                                         5019704400576359500,
                                         5544435986818825655,
                                         7265381725809874549,
                                         0,
                                         1576192427381240677,
                                         2828305195087094598,
                                         260308667809395171,
                                         2460080200895288476,
                                         2718441925197820439};

    EXPECT_EQ(static_cast<std::size_t>(result.tbl->view().column(2).size()), col2_data.size());
    cudf::test::fixed_point_column_wrapper<__int128_t> col2(
      col2_data.begin(), col2_data.end(), validity_c2, numeric::scale_type{-1});
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result.tbl->view().column(2), col2);
  }
}

template <typename T>
struct ParquetReaderByteArrayDecimalTest : public ParquetReaderTest {};

TYPED_TEST_SUITE(ParquetReaderByteArrayDecimalTest, cudf::test::FixedPointTypes);

TYPED_TEST(ParquetReaderByteArrayDecimalTest, DictionaryEncoded)
{
  using T                  = TypeParam;
  auto constexpr num_rows  = 1000;
  auto constexpr scale     = 2;
  auto constexpr precision = cuda::std::is_same_v<T, numeric::decimal32>   ? 9
                             : cuda::std::is_same_v<T, numeric::decimal64> ? 18
                                                                           : 38;

  // Few distinct values so the dictionary is used, each as 8 big-endian bytes
  auto const values = cudf::detail::make_counting_transform_iterator(
    0, [](int64_t i) { return (i % 10 - 5) * int64_t{70'001}; });
  auto const bytes = cudf::detail::make_counting_transform_iterator(0, [&](int i) {
    std::string out(8, '\0');
    for (auto b = 0; b < 8; ++b) {
      out[7 - b] = static_cast<char>(values[i] >> (8 * b));
    }
    return out;
  });
  auto const col   = cudf::test::strings_column_wrapper(bytes, bytes + num_rows);
  auto const table = cudf::table_view{{col}};

  // No writer produces BYTE_ARRAY decimals, so write a binary column and annotate it as decimal
  std::vector<char> buffer;
  auto metadata = cudf::io::table_input_metadata{table};
  metadata.column_metadata[0].set_output_as_binary(true);
  cudf::io::write_parquet(
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{&buffer}, table)
      .metadata(std::move(metadata))
      .dictionary_policy(cudf::io::dictionary_policy::ALWAYS)
      .build());

  auto const footer =
    cudf::io::read_parquet_footers(cudf::io::make_datasources(cudf::io::source_info{
                                     cudf::host_span<char const>{buffer.data(), buffer.size()}}))
      .front();
  auto const& encodings = footer.row_groups[0].columns[0].meta_data.encodings;
  ASSERT_TRUE(std::ranges::any_of(encodings, [](auto enc) {
    return enc == cudf::io::parquet::Encoding::PLAIN_DICTIONARY or
           enc == cudf::io::parquet::Encoding::RLE_DICTIONARY;
  }));

  edit_footer(buffer, [&](cudf::io::parquet::FileMetaData& fmd) {
    auto& schema             = fmd.schema[1];
    schema.converted_type    = cudf::io::parquet::ConvertedType::DECIMAL;
    schema.decimal_scale     = scale;
    schema.decimal_precision = precision;
    schema.logical_type      = cudf::io::parquet::LogicalType{
      cudf::io::parquet::DecimalType{.scale = scale, .precision = precision}};
  });

  auto const result = cudf::io::read_parquet(
    cudf::io::parquet_reader_options::builder(
      cudf::io::source_info{cudf::host_span<char const>{buffer.data(), buffer.size()}})
      .build());
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result.tbl->view().column(0),
                                 cudf::test::fixed_point_column_wrapper<typename T::rep>(
                                   values, values + num_rows, numeric::scale_type{-scale}));
}

// Reading Parquet DELTA-encoded pages whose mini-blocks hold more than 64 values. No stock
// writer emits over 64 values/mini-block (cudf and parquet-mr write 32, pyarrow and arrow-rs at
// most 64), so the files are built in-memory by the parquet_delta_test_utils.hpp helpers.
namespace {

cudf::io::parquet_reader_options delta_fixture_reader_options(
  std::vector<uint8_t> const& file_bytes,
  int64_t skip_rows,
  std::optional<cudf::size_type> num_rows)
{
  auto builder = cudf::io::parquet_reader_options::builder(cudf::io::source_info{
    cudf::host_span{reinterpret_cast<std::byte const*>(file_bytes.data()), file_bytes.size()}});
  if (skip_rows > 0) { builder.skip_rows(skip_rows); }
  if (num_rows.has_value()) { builder.num_rows(*num_rows); }
  return builder.build();
}

// read a DELTA_BINARY_PACKED file, optionally trimmed to [skip_rows, skip_rows + num_rows), and
// compare with the matching slice of `expected`
void delta_large_mini_block_read_test(std::vector<uint8_t> const& file_bytes,
                                      std::vector<int64_t> const& expected,
                                      int64_t skip_rows                       = 0,
                                      std::optional<cudf::size_type> num_rows = std::nullopt)
{
  auto const result =
    cudf::io::read_parquet(delta_fixture_reader_options(file_bytes, skip_rows, num_rows));
  auto const first        = expected.begin() + skip_rows;
  auto const last         = num_rows.has_value() ? first + *num_rows : expected.end();
  auto const expected_col = cudf::test::fixed_width_column_wrapper<int64_t>(first, last);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result.tbl->view().column(0), expected_col);
}

// same as above for the DELTA_BYTE_ARRAY / DELTA_LENGTH_BYTE_ARRAY string files
void delta_large_mini_block_string_read_test(std::vector<uint8_t> const& file_bytes,
                                             std::vector<std::string> const& expected,
                                             int64_t skip_rows                       = 0,
                                             std::optional<cudf::size_type> num_rows = std::nullopt)
{
  auto const result =
    cudf::io::read_parquet(delta_fixture_reader_options(file_bytes, skip_rows, num_rows));
  auto const first        = expected.begin() + skip_rows;
  auto const last         = num_rows.has_value() ? first + *num_rows : expected.end();
  auto const expected_col = cudf::test::strings_column_wrapper(first, last);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result.tbl->view().column(0), expected_col);
}

// same as above for the LIST<INT64> files; the expected column is built from the lists and
// sliced to the requested row range
void delta_large_mini_block_list_read_test(std::vector<uint8_t> const& file_bytes,
                                           std::vector<std::vector<int64_t>> const& expected,
                                           int64_t skip_rows                       = 0,
                                           std::optional<cudf::size_type> num_rows = std::nullopt)
{
  auto const result =
    cudf::io::read_parquet(delta_fixture_reader_options(file_bytes, skip_rows, num_rows));

  std::vector<int32_t> offsets{0};
  std::vector<int64_t> leaf_values;
  for (auto const& list : expected) {
    leaf_values.insert(leaf_values.end(), list.begin(), list.end());
    offsets.push_back(leaf_values.size());
  }
  auto offsets_col =
    cudf::test::fixed_width_column_wrapper<int32_t>(offsets.begin(), offsets.end());
  auto child =
    cudf::test::fixed_width_column_wrapper<int64_t>(leaf_values.begin(), leaf_values.end());
  auto const num_lists = static_cast<cudf::size_type>(expected.size());
  auto const expected_col =
    cudf::make_lists_column(num_lists,
                            offsets_col.release(),
                            child.release(),
                            0,
                            cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

  auto const start           = static_cast<cudf::size_type>(skip_rows);
  auto const end             = num_rows.has_value() ? start + *num_rows : num_lists;
  auto const expected_sliced = cudf::slice(expected_col->view(), {start, end}).front();
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result.tbl->view().column(0), expected_sliced);
}

// same as above for LIST<STRING> files
void delta_large_mini_block_string_list_read_test(
  std::vector<uint8_t> const& file_bytes,
  std::vector<std::vector<std::string>> const& expected,
  int64_t skip_rows                       = 0,
  std::optional<cudf::size_type> num_rows = std::nullopt)
{
  auto const result =
    cudf::io::read_parquet(delta_fixture_reader_options(file_bytes, skip_rows, num_rows));

  std::vector<int32_t> offsets{0};
  std::vector<std::string> leaf;
  for (auto const& list : expected) {
    leaf.insert(leaf.end(), list.begin(), list.end());
    offsets.push_back(leaf.size());
  }
  auto offsets_col =
    cudf::test::fixed_width_column_wrapper<int32_t>(offsets.begin(), offsets.end());
  auto child           = cudf::test::strings_column_wrapper(leaf.begin(), leaf.end());
  auto const num_lists = static_cast<cudf::size_type>(expected.size());
  auto const expected_col =
    cudf::make_lists_column(num_lists,
                            offsets_col.release(),
                            child.release(),
                            0,
                            cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

  auto const start           = static_cast<cudf::size_type>(skip_rows);
  auto const end             = num_rows.has_value() ? start + *num_rows : num_lists;
  auto const expected_sliced = cudf::slice(expected_col->view(), {start, end}).front();
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result.tbl->view().column(0), expected_sliced);
}

}  // namespace

TEST_F(ParquetReaderTest, DeltaBinaryLargeMiniBlock128)
{
  // block_size=128, mini_block_count=1 -> 128 values/mini-block: the reader previously rejected
  // mini-blocks over 64 values with DELTA_PARAMS_UNSUPPORTED (0x100).
  auto const values = delta_test_int64_values(173);
  delta_large_mini_block_read_test(build_delta_binary_parquet(values, 128, 1), values);
}

TEST_F(ParquetReaderTest, DeltaBinaryLargeMiniBlock256)
{
  // block_size=256, mini_block_count=1 -> 256 values/mini-block (8 passes), beyond what
  // simply raising the cap to 128 would cover.
  auto const values = delta_test_int64_values(301);
  delta_large_mini_block_read_test(build_delta_binary_parquet(values, 256, 1), values);
}

TEST_F(ParquetReaderTest, DeltaBinaryLargeMiniBlock96)
{
  // block_size=384, mini_block_count=4 -> 96 values/mini-block: exercises multiple
  // mini-blocks per block (both the within-block and next-block advance paths) and a
  // non-power-of-two pass count (3).
  auto const values = delta_test_int64_values(141);
  delta_large_mini_block_read_test(build_delta_binary_parquet(values, 384, 4), values);
}

TEST_F(ParquetReaderTest, DeltaBinaryMiniBlock64)
{
  // block_size=256, mini_block_count=4 -> 64 values/mini-block: the mini-block size pyarrow and
  // arrow-rs write for INT64, and the boundary the rolling buffer and the per-iteration batch cap
  // are sized for. The in-repo writer emits 32, so nothing else covers it.
  auto const values = delta_test_int64_values(157);
  delta_large_mini_block_read_test(build_delta_binary_parquet(values, 256, 4), values);
}

TEST_F(ParquetReaderTest, DeltaBinaryLargeMiniBlockSkipRows)
{
  // Row-range trims on flat columns are handled on the consumer side (first_row), so leading
  // skips decode correctly for any mini-block size.
  auto const v128 = delta_test_int64_values(173);
  auto const f128 = build_delta_binary_parquet(v128, 128, 1);
  delta_large_mini_block_read_test(f128, v128, 40);
  delta_large_mini_block_read_test(f128, v128, 40, 50);

  auto const v256 = delta_test_int64_values(301);
  delta_large_mini_block_read_test(build_delta_binary_parquet(v256, 256, 1), v256, 100, 100);

  auto const v96 = delta_test_int64_values(141);
  delta_large_mini_block_read_test(build_delta_binary_parquet(v96, 384, 4), v96, 0, 60);

  auto const v64 = delta_test_int64_values(157);
  delta_large_mini_block_read_test(build_delta_binary_parquet(v64, 256, 4), v64, 65, 64);
}

TEST_F(ParquetReaderTest, DeltaByteArrayLargeMiniBlock96)
{
  // DELTA_BYTE_ARRAY pages with mini-blocks larger than 64 values. The string-size pass
  // reads decoded lengths back per warp-size pass, so any mini-block size is supported.
  auto const strings = delta_test_strings(141, true);
  delta_large_mini_block_string_read_test(build_delta_byte_array_parquet(strings, 384, 4), strings);
}

TEST_F(ParquetReaderTest, DeltaByteArrayLargeMiniBlock128)
{
  auto const strings = delta_test_strings(173, true);
  delta_large_mini_block_string_read_test(build_delta_byte_array_parquet(strings, 128, 1), strings);
}

TEST_F(ParquetReaderTest, DeltaByteArrayLargeMiniBlock256)
{
  auto const strings = delta_test_strings(301, true);
  delta_large_mini_block_string_read_test(build_delta_byte_array_parquet(strings, 256, 1), strings);
}

TEST_F(ParquetReaderTest, DeltaByteArrayLargeMiniBlockExactFill)
{
  // n = 257 exactly fills the single 256-value mini-block (plus the header value), the shape
  // where a mis-sized string allocation causes out-of-bounds writes.
  auto const strings = delta_test_strings(257, true);
  delta_large_mini_block_string_read_test(build_delta_byte_array_parquet(strings, 256, 1), strings);
}

TEST_F(ParquetReaderTest, DeltaByteArrayLargeMiniBlockSkipRows)
{
  // Flat DELTA_BYTE_ARRAY bounds pages stage leading skipped strings through temp_string_buf
  // inside the decode loop, so row-range reads work at any mini-block size.
  auto const s256 = delta_test_strings(301, true);
  delta_large_mini_block_string_read_test(build_delta_byte_array_parquet(s256, 256, 1), s256, 100);
  delta_large_mini_block_string_read_test(build_delta_byte_array_parquet(s256, 256, 1), s256, 160);

  auto const s128 = delta_test_strings(173, true);
  delta_large_mini_block_string_read_test(
    build_delta_byte_array_parquet(s128, 128, 1), s128, 40, 60);

  auto const s96 = delta_test_strings(141, true);
  delta_large_mini_block_string_read_test(build_delta_byte_array_parquet(s96, 384, 4), s96, 0, 70);
}

TEST_F(ParquetReaderTest, DeltaLengthByteArrayLargeMiniBlock96)
{
  // DELTA_LENGTH_BYTE_ARRAY pages with mini-blocks larger than 64 values.
  auto const strings = delta_test_strings(141, false);
  delta_large_mini_block_string_read_test(build_delta_length_byte_array_parquet(strings, 384, 4),
                                          strings);
}

TEST_F(ParquetReaderTest, DeltaLengthByteArrayLargeMiniBlock128)
{
  auto const strings = delta_test_strings(173, false);
  delta_large_mini_block_string_read_test(build_delta_length_byte_array_parquet(strings, 128, 1),
                                          strings);
}

TEST_F(ParquetReaderTest, DeltaLengthByteArrayLargeMiniBlock256)
{
  auto const strings = delta_test_strings(301, false);
  delta_large_mini_block_string_read_test(build_delta_length_byte_array_parquet(strings, 256, 1),
                                          strings);
}

TEST_F(ParquetReaderTest, DeltaLengthByteArrayLargeMiniBlockTrimmed)
{
  // A num_rows-trimmed read makes the page a bounds page, which sizes the string output from
  // the delta-decoded lengths (the path that mis-summed lengths when a mini-block did not fit
  // the rolling buffer).
  auto const s256 = delta_test_strings(301, false);
  delta_large_mini_block_string_read_test(
    build_delta_length_byte_array_parquet(s256, 256, 1), s256, 0, 200);

  auto const s128 = delta_test_strings(173, false);
  delta_large_mini_block_string_read_test(
    build_delta_length_byte_array_parquet(s128, 128, 1), s128, 0, 100);
}

TEST_F(ParquetReaderTest, DeltaLengthByteArrayLargeMiniBlockSkipRows)
{
  // Leading row-range skips sum the skipped lengths one pass at a time (skip_values_and_sum),
  // so they work for any mini-block size.
  auto const s256 = delta_test_strings(301, false);
  delta_large_mini_block_string_read_test(
    build_delta_length_byte_array_parquet(s256, 256, 1), s256, 100);

  auto const s96 = delta_test_strings(141, false);
  delta_large_mini_block_string_read_test(
    build_delta_length_byte_array_parquet(s96, 384, 4), s96, 40, 60);
}

TEST_F(ParquetReaderTest, DeltaLengthByteArrayBlockBoundary)
{
  // This test validates that delta binary decoding properly finds the end of the block in the edge
  // cases where the end is located from either 1) a full block or 2) a block holding exactly one
  // delta. The stream holds n-1 deltas, so with a block size of 128 a stream of size 129 has
  // exactly one full block, a stream of size 130 has the one final delta with empty trailing mini
  // blocks, and a stream of size 257 has two full blocks.
  for (auto const n : {129, 130, 257}) {
    SCOPED_TRACE("n = " + std::to_string(n));
    auto const strings = delta_test_strings(n, false);
    auto const file    = build_delta_length_byte_array_parquet(strings, 128, 4);
    delta_large_mini_block_string_read_test(file, strings);
    // A trimmed read makes this a bounds page, where the string output is sized from the
    // delta-decoded lengths rather than read straight through.
    delta_large_mini_block_string_read_test(file, strings, 40, 50);
  }
}

TEST_F(ParquetReaderTest, DeltaLengthByteArrayTwoMiniBlocks)
{
  // Validates a mini_block_count of 2, which libcudf itself never produces and therefore goes
  // largely untested without this explicit construction in the test.
  auto const strings = delta_test_strings(333, false);
  auto const file    = build_delta_length_byte_array_parquet(strings, 256, 2);
  delta_large_mini_block_string_read_test(file, strings);
  delta_large_mini_block_string_read_test(file, strings, 100, 150);
}

TEST_F(ParquetReaderTest, DeltaLengthByteArrayLargeBlockSize)
{
  // Validate the behavior for a combination of large mini block sizes _and_ a filled block followed
  // by a subsequent partial subblock. This test should suss out if our miniblock to miniblock
  // transition handling is correct and plays nicely with our block to block transition handling.
  auto const strings = delta_test_strings(600, false);
  auto const file    = build_delta_length_byte_array_parquet(strings, 512, 4);
  delta_large_mini_block_string_read_test(file, strings);
  delta_large_mini_block_string_read_test(file, strings, 200, 300);
}

TEST_F(ParquetReaderTest, DeltaLengthByteArrayOddPassCountFullBlock)
{
  // A block whose mini-blocks each take an odd number of warp-size passes (96 values -> 3 passes),
  // filled exactly to capacity to test the sequence running to the end of the block, where the last
  // mini-block's final pass coincides with the end of the delta stream.
  auto const strings = delta_test_strings(385, false);
  auto const file    = build_delta_length_byte_array_parquet(strings, 384, 4);
  delta_large_mini_block_string_read_test(file, strings);
  delta_large_mini_block_string_read_test(file, strings, 130, 200);
}

TEST_F(ParquetReaderTest, NzMapNarrowDeltaBlock)
{
  // Reads DELTA_LENGTH_BYTE_ARRAY with the nz map off and on, using DELTA blocks of 32 and 64
  // values (narrower than the spec's minimum of 128, but accepted by init_binary_block) and a
  // 256-value mini-block, which takes more than one pass per batch.
  auto const strings = delta_test_strings(301, false);

  // Each setting is traced, so a failure says which decode path caused it.
  auto const read_both_arms = [&](std::vector<uint8_t> const& file,
                                  int64_t skip                            = 0,
                                  std::optional<cudf::size_type> num_rows = std::nullopt) {
    {
      SCOPED_TRACE("nz map off");
      tmp_env_var const env{nz_map_env_var, "0"};
      delta_large_mini_block_string_read_test(file, strings, skip, num_rows);
    }
    {
      SCOPED_TRACE("nz map on");
      tmp_env_var const env{nz_map_env_var, "1"};
      delta_large_mini_block_string_read_test(file, strings, skip, num_rows);
    }
  };

  for (auto const& [block_size, mini_block_count] : {std::pair{32, 1}, std::pair{64, 2}}) {
    auto const file = build_delta_length_byte_array_parquet(strings, block_size, mini_block_count);
    read_both_arms(file);
    read_both_arms(file, 70);
    read_both_arms(file, 70, 90);
  }

  // A 256-value mini-block is wider than a batch, so the consumer's producer warp decodes several
  // passes per batch. Read with a leading skip and a bounded tail.
  auto const wide = build_delta_length_byte_array_parquet(strings, 256, 1);
  read_both_arms(wide, 70);
  read_both_arms(wide, 70, 90);
}

TEST_F(ParquetReaderTest, NzMapRejectsShortDeltaStream)
{
  // Each page here, except the controls at the end, has more rows than its delta stream declares
  // values, and the read must fail. The nz map consumers would otherwise fill the missing rows with
  // values that were never decoded, without reporting an error.
  namespace pq = cudf::io::parquet;
  tmp_env_var const env{nz_map_env_var, "1"};

  auto const dlba_file =
    [](std::vector<int64_t> const& lengths, std::string const& chars, int rows) {
      auto body = encode_delta_binary_packed(lengths, 128, 4);
      body.insert(body.end(), chars.begin(), chars.end());
      return wrap_single_page_parquet(
        body, rows, pq::Type::BYTE_ARRAY, pq::Encoding::DELTA_LENGTH_BYTE_ARRAY, true);
    };
  auto const read = [](std::vector<uint8_t> const& file) {
    return cudf::io::read_parquet(delta_fixture_reader_options(file, 0, std::nullopt));
  };

  // Two lengths but three or four rows. The decoder's cursor jumps a whole mini-block, past 3 and
  // 4, after its first pass, so only the count check catches them.
  EXPECT_THROW(read(dlba_file({1, 2}, "abc", 3)), cudf::logic_error);
  EXPECT_THROW(read(dlba_file({1, 2}, "abc", 4)), cudf::logic_error);
  // More rows than the first mini-block covers.
  EXPECT_THROW(read(dlba_file({1, 2}, "abc", 200)), cudf::logic_error);
  // A stream holding only its first value, stored in the header, and one declaring no values.
  EXPECT_THROW(read(dlba_file({3}, "abc", 2)), cudf::logic_error);
  EXPECT_THROW(read(dlba_file({}, "", 1)), cudf::logic_error);

  // The same for the DELTA_BINARY_PACKED consumer, which would read buffer slots never written.
  auto const binary = wrap_single_page_parquet(encode_delta_binary_packed({10, 11}, 128, 4),
                                               4,
                                               pq::Type::INT64,
                                               pq::Encoding::DELTA_BINARY_PACKED,
                                               false);
  EXPECT_THROW(read(binary), cudf::logic_error);

  // These must still read: a stream with exactly as many values as rows, and a bounded read that
  // needs fewer values than the stream holds.
  {
    auto const result = read(dlba_file({3}, "abc", 1));
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result.tbl->view().column(0),
                                   cudf::test::strings_column_wrapper{"abc"});
  }
  {
    auto const strings = delta_test_strings(301, false);
    auto const file    = build_delta_length_byte_array_parquet(strings, 128, 4);
    delta_large_mini_block_string_read_test(file, strings, 0, 90);
  }
}

TEST_F(ParquetReaderTest, NzMapDeltaByteArrayRejectsMalformed)
{
  // Each DELTA_BYTE_ARRAY page here, except the control, is malformed, and the nz map consumer must
  // reject it instead of reading outside the page. Each case reaches the consumer: it fails with
  // the decode error the consumer's own check sets, not in header parsing or the string size pass.
  namespace pq = cudf::io::parquet;
  tmp_env_var const env{nz_map_env_var, "1"};
  auto const dba_file = [](std::vector<int64_t> const& prefixes,
                           std::vector<int64_t> const& suffixes,
                           std::string const& chars,
                           int rows) {
    auto body                = encode_delta_binary_packed(prefixes, 128, 4);
    auto const suffix_stream = encode_delta_binary_packed(suffixes, 128, 4);
    body.insert(body.end(), suffix_stream.begin(), suffix_stream.end());
    body.insert(body.end(), chars.begin(), chars.end());
    return wrap_single_page_parquet(
      body, rows, pq::Type::BYTE_ARRAY, pq::Encoding::DELTA_BYTE_ARRAY, true);
  };
  auto const read = [](std::vector<uint8_t> const& file) {
    return cudf::io::read_parquet(delta_fixture_reader_options(file, 0, std::nullopt));
  };

  // A 5-byte prefix of a 2-byte string.
  EXPECT_THROW(read(dba_file({0, 5}, {2, 1}, "abc", 2)), cudf::logic_error);
  // The third string's prefix fits in the second string, but the second's does not fit in the
  // first, so building the third would read 1000 bytes of the first.
  EXPECT_THROW(read(dba_file({0, 1000, 1000}, {2, 0, 0}, "ab", 3)), cudf::logic_error);
  // A suffix past the end of the page.
  EXPECT_THROW(read(dba_file({0, 0}, {2, 5}, "abc", 2)), cudf::logic_error);
  // A negative suffix length.
  EXPECT_THROW(read(dba_file({0, 0}, {2, -1}, "ab", 2)), cudf::logic_error);
  // Negative lengths whose strings' total size is still in range.
  EXPECT_THROW(read(dba_file({0, -1}, {2, 1}, "abc", 2)), cudf::logic_error);
  EXPECT_THROW(read(dba_file({0, 0, 0}, {1, -1, 2}, "abc", 3)), cudf::logic_error);
  // More suffixes than prefixes.
  EXPECT_THROW(read(dba_file({0, 0}, {1, 1, 1}, "abc", 2)), cudf::logic_error);
  // Fewer values than rows.
  EXPECT_THROW(read(dba_file({0, 0}, {1, 1}, "ab", 3)), cudf::logic_error);

  // The control: "ab" and "ac".
  auto const result = read(dba_file({0, 1}, {2, 1}, "abc", 2));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result.tbl->view().column(0),
                                 cudf::test::strings_column_wrapper{"ab", "ac"});

  // The same errors in the second batch, after a valid first batch: at the batch's first string and
  // the one after it. Every other string is "x".
  constexpr int b           = nz_map_dba_batch_size;
  constexpr int num_values  = b + 32;
  auto const batch_two_file = [&](int idx, int64_t prefix, int64_t suffix) {
    std::vector<int64_t> prefixes(num_values, 0);
    std::vector<int64_t> suffixes(num_values, 1);
    prefixes[idx] = prefix;
    suffixes[idx] = suffix;
    return dba_file(prefixes, suffixes, std::string(num_values, 'x'), num_values);
  };
  for (int idx : {b, b + 1}) {
    SCOPED_TRACE("string " + std::to_string(idx));
    EXPECT_THROW(read(batch_two_file(idx, 5, 1)), cudf::logic_error);
    EXPECT_THROW(read(batch_two_file(idx, 0, -1)), cudf::logic_error);
  }

  // A FIXED_LEN_BYTE_ARRAY(16) page whose string 575, the last of the first batch, is 20000 bytes.
  // The batch is skipped, so that string is built into a `temp_string_buf` slot, which holds 16.
  {
    constexpr int num_flba = 2 * b;
    std::vector<int64_t> suffixes(num_flba, 16);
    suffixes[b - 1] = 20000;
    auto body       = encode_delta_binary_packed(std::vector<int64_t>(num_flba, 0), 128, 4);
    auto const suffix_stream = encode_delta_binary_packed(suffixes, 128, 4);
    body.insert(body.end(), suffix_stream.begin(), suffix_stream.end());
    body.insert(body.end(), (num_flba - 1) * 16 + 20000, 'x');
    auto const file = wrap_single_page_parquet(body,
                                               num_flba,
                                               pq::Type::FIXED_LEN_BYTE_ARRAY,
                                               pq::Encoding::DELTA_BYTE_ARRAY,
                                               false,
                                               {},
                                               0,
                                               std::nullopt,
                                               16);
    EXPECT_THROW(cudf::io::read_parquet(delta_fixture_reader_options(file, b + 1, std::nullopt)),
                 cudf::logic_error);
  }

  // The control: the second batch's first string takes "x" from the string before it as its
  // prefix and adds "x".
  std::vector<std::string> expected(num_values, "x");
  expected[b]          = "xx";
  auto const batch_two = read(batch_two_file(b, 1, 1));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(
    batch_two.tbl->view().column(0),
    cudf::test::strings_column_wrapper(expected.begin(), expected.end()));
}

TEST_F(ParquetReaderTest, DeltaBinaryListMiniBlock64)
{
  // LIST<INT64> with 64 values/mini-block. The leading-skip read resumes the delta decoder
  // mid-page after skip_values(), the path that requires the single-pass-per-iteration batch.
  auto const lists = delta_test_lists(150);
  auto const file  = build_delta_binary_list_parquet(lists, 256, 4);
  delta_large_mini_block_list_read_test(file, lists);
  delta_large_mini_block_list_read_test(file, lists, 40);
  delta_large_mini_block_list_read_test(file, lists, 40, 60);
}

TEST_F(ParquetReaderTest, DeltaBinaryListLargeMiniBlock)
{
  // LIST<INT64> with mini-blocks larger than the decode batch: a leading skip fast-forwards the
  // decoder one pass at a time (skip_values) and resumes at a pass boundary, so any mini-block
  // size works.
  auto const lists = delta_test_lists(150);
  for (auto const& [block_size, mini_block_count] :
       {std::pair{384, 4}, std::pair{128, 1}, std::pair{256, 1}}) {
    auto const file = build_delta_binary_list_parquet(lists, block_size, mini_block_count);
    delta_large_mini_block_list_read_test(file, lists);
    delta_large_mini_block_list_read_test(file, lists, 40);
    delta_large_mini_block_list_read_test(file, lists, 40, 60);
  }
}

TEST_F(ParquetReaderTest, DeltaByteArrayListLargeMiniBlock)
{
  // LIST<STRING> with DELTA_BYTE_ARRAY leaves: a leading skip reconstructs the skipped strings
  // into temp_string_buf one pass at a time (delta_byte_array_decoder::skip), so any mini-block
  // size works. The long-string variant takes the character-parallel reconstruction path.
  auto const lists = delta_test_string_lists(150, true);
  for (auto const& [block_size, mini_block_count] :
       {std::pair{256, 4}, std::pair{384, 4}, std::pair{256, 1}}) {
    auto const file = build_delta_byte_array_list_parquet(lists, block_size, mini_block_count);
    delta_large_mini_block_string_list_read_test(file, lists);
    delta_large_mini_block_string_list_read_test(file, lists, 40);
    delta_large_mini_block_string_list_read_test(file, lists, 40, 60);
  }

  auto const long_lists = delta_test_string_lists(150, true, 502, 90);
  auto const file       = build_delta_byte_array_list_parquet(long_lists, 384, 4);
  delta_large_mini_block_string_list_read_test(file, long_lists, 40);
}

TEST_F(ParquetReaderTest, DeltaLengthByteArrayListLargeMiniBlock)
{
  // LIST<STRING> with DELTA_LENGTH_BYTE_ARRAY leaves: a leading skip resumes the length decoder
  // mid-page (skip_values_and_sum) at a pass boundary.
  auto const lists = delta_test_string_lists(150, false);
  for (auto const& [block_size, mini_block_count] :
       {std::pair{256, 4}, std::pair{384, 4}, std::pair{256, 1}}) {
    auto const file =
      build_delta_length_byte_array_list_parquet(lists, block_size, mini_block_count);
    delta_large_mini_block_string_list_read_test(file, lists);
    delta_large_mini_block_string_list_read_test(file, lists, 40);
    delta_large_mini_block_string_list_read_test(file, lists, 40, 60);
  }
}

TEST_F(ParquetReaderTest, DeltaBinaryUnsupportedMiniBlockGeometry)
{
  // block_size=96, mini_block_count=2 -> 48 values/mini-block, not a multiple of 32:
  // init_binary_block rejects the geometry and the reader fails with DELTA_PARAMS_UNSUPPORTED
  // (0x100) before decoding any deltas, rather than reading a malformed mini-block.
  auto const body = encode_delta_binary_header(96, 2, 100, 0);
  auto const file = wrap_single_page_parquet(body,
                                             100,
                                             cudf::io::parquet::Type::INT64,
                                             cudf::io::parquet::Encoding::DELTA_BINARY_PACKED,
                                             false);
  EXPECT_THROW(cudf::io::read_parquet(delta_fixture_reader_options(file, 0, std::nullopt)),
               cudf::logic_error);
}

TEST_F(ParquetReaderTest, DeltaHeaderCountsTooLarge)
{
  // DELTA headers whose block size or value count exceed INT32_MAX must be rejected. Each passes
  // the divisibility checks, but the decoder's 32-bit index would either step by zero (2^32
  // truncates `values_per_mb` to 0) or wrap around before reaching `value_count`, so the string
  // decoders would loop forever looking for the end of the stream.
  namespace pq             = cudf::io::parquet;
  constexpr uint64_t two31 = uint64_t{1} << 31;
  struct header {
    uint64_t block_size;
    int64_t value_count;
  };
  for (auto const& [block_size, value_count] :
       {header{2 * two31, 3},
        header{two31, static_cast<int64_t>(two31) + 2},
        header{two31 - 32, 2 * static_cast<int64_t>(two31) - 10}}) {
    SCOPED_TRACE("block_size " + std::to_string(block_size) + ", value_count " +
                 std::to_string(value_count));

    // The header, then a min delta of 0 and one bit width of 0 for the single mini-block, then the
    // characters.
    auto body = encode_delta_binary_header(block_size, 1, value_count, 1);
    body.insert(body.end(), {0, 0, 'a', 'b', 'c'});

    auto const strings = wrap_single_page_parquet(
      body, 3, pq::Type::BYTE_ARRAY, pq::Encoding::DELTA_LENGTH_BYTE_ARRAY, true);
    auto const ints =
      wrap_single_page_parquet(body, 3, pq::Type::INT64, pq::Encoding::DELTA_BINARY_PACKED, false);

    for (auto const* const nz_map : {"0", "1"}) {
      tmp_env_var const env{nz_map_env_var, nz_map};
      EXPECT_THROW(cudf::io::read_parquet(delta_fixture_reader_options(strings, 0, std::nullopt)),
                   cudf::logic_error);
      EXPECT_THROW(cudf::io::read_parquet(delta_fixture_reader_options(ints, 0, std::nullopt)),
                   cudf::logic_error);
    }
  }
}

TEST_F(ParquetReaderTest, DeltaMalformedMiniBlocks)
{
  // Reads must fail when a mini-block that holds values is wider than 64 bits, or when its packed
  // values or the block's bit-width array run past the end of the stream. Unused trailing
  // mini-blocks may carry any bit width, as the spec allows.
  namespace pq = cudf::io::parquet;

  // One block of four 32-value mini-blocks: the header, a min delta of 0, `widths`, then
  // `data_bytes` zero bytes. The first value is 1 and every delta is 0, so every value is 1.
  auto const body = [](int value_count, std::vector<uint8_t> const& widths, size_t data_bytes) {
    auto out = encode_delta_binary_header(128, 4, value_count, 1);
    out.push_back(0);
    out.insert(out.end(), widths.begin(), widths.end());
    out.insert(out.end(), data_bytes, 0);
    return out;
  };
  // DELTA_LENGTH_BYTE_ARRAY appends one character per row, since every length is 1.
  auto const strings = [](std::vector<uint8_t> out, int rows) {
    out.insert(out.end(), rows, 'a');
    return wrap_single_page_parquet(
      out, rows, pq::Type::BYTE_ARRAY, pq::Encoding::DELTA_LENGTH_BYTE_ARRAY, true);
  };
  auto const ints = [](std::vector<uint8_t> const& out, int rows) {
    return wrap_single_page_parquet(
      out, rows, pq::Type::INT64, pq::Encoding::DELTA_BINARY_PACKED, false);
  };
  auto const read = [](std::vector<uint8_t> const& file) {
    return cudf::io::read_parquet(delta_fixture_reader_options(file, 0, std::nullopt));
  };

  struct bad_page {
    std::string name;
    int rows;
    std::vector<uint8_t> body;
    bool test_strings;  // false where the characters would be read as the missing bytes
  };
  for (auto const& [name, rows, page, test_strings] :
       {bad_page{"first mini-block 65 bits wide", 3, body(3, {65, 0, 0, 0}, 260), true},
        bad_page{"second mini-block 65 bits wide", 40, body(40, {0, 65, 0, 0}, 260), true},
        bad_page{"mini-block values cut short", 40, body(40, {0, 64, 0, 0}, 2), true},
        bad_page{"bit-width array cut short", 3, body(3, {0, 0}, 0), false}}) {
    for (auto const* const nz_map : {"0", "1"}) {
      SCOPED_TRACE(name + ", nz map " + nz_map);
      tmp_env_var const env{nz_map_env_var, nz_map};
      EXPECT_THROW(read(ints(page, rows)), cudf::logic_error);
      if (test_strings) { EXPECT_THROW(read(strings(page, rows)), cudf::logic_error); }
    }
  }

  // Control: only the first mini-block holds values, so the out-of-range widths after it are
  // ignored.
  auto const unused = body(3, {0, 200, 200, 200}, 0);
  for (auto const* const nz_map : {"0", "1"}) {
    SCOPED_TRACE(std::string{"unused widths, nz map "} + nz_map);
    tmp_env_var const env{nz_map_env_var, nz_map};
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(read(ints(unused, 3)).tbl->view().column(0),
                                   cudf::test::fixed_width_column_wrapper<int64_t>{1, 1, 1});
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(read(strings(unused, 3)).tbl->view().column(0),
                                   cudf::test::strings_column_wrapper{"a", "a", "a"});
  }
}

TEST_F(ParquetReaderTest, DeltaBinaryListLargeMiniBlockLeafNulls)
{
  // LIST<INT64> whose leaves are ~1/5 null (definition level 2). Only the non-null leaves are
  // DELTA-encoded, so leaf-null handling and the value->output mapping are exercised at mini-block
  // sizes past 64 values.
  auto const base = delta_test_lists(150);  // list shapes and non-null leaf values
  std::vector<std::vector<std::optional<int64_t>>> lists;
  size_t leaf_idx = 0;
  for (auto const& list : base) {
    auto& out = lists.emplace_back();
    for (auto const v : list) {
      // interleave null and present leaves deterministically
      out.push_back((leaf_idx++ % 5 == 0) ? std::nullopt : std::optional<int64_t>{v});
    }
  }

  // expected LIST<INT64> with a nullable child, built from the same lists
  std::vector<int32_t> offsets{0};
  std::vector<int64_t> leaf_values;
  std::vector<bool> leaf_valid;
  for (auto const& list : lists) {
    for (auto const& e : list) {
      leaf_values.push_back(e.value_or(0));
      leaf_valid.push_back(e.has_value());
    }
    offsets.push_back(static_cast<int32_t>(leaf_values.size()));
  }
  auto const valid_it = cudf::detail::make_counting_transform_iterator(
    0, [&leaf_valid](auto i) { return leaf_valid[i]; });
  auto child = cudf::test::fixed_width_column_wrapper<int64_t>(
    leaf_values.begin(), leaf_values.end(), valid_it);
  auto offsets_col =
    cudf::test::fixed_width_column_wrapper<int32_t>(offsets.begin(), offsets.end());
  auto const expected =
    cudf::make_lists_column(static_cast<cudf::size_type>(lists.size()),
                            offsets_col.release(),
                            child.release(),
                            0,
                            cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

  for (auto const& [block_size, mini_block_count] :
       {std::pair{128, 1}, std::pair{384, 4}, std::pair{256, 1}}) {
    auto const file =
      build_delta_binary_list_with_leaf_nulls_parquet(lists, block_size, mini_block_count);
    auto const result = cudf::io::read_parquet(delta_fixture_reader_options(file, 0, std::nullopt));
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result.tbl->view().column(0), expected->view());
  }
}

TEST_F(ParquetReaderTest, ByteStreamSplitTruncatedPage)
{
  // A BYTE_STREAM_SPLIT stream holds `data_len / type_len` values. A page declaring more values
  // than that must fail rather than read past the end of the stream, while a bounded read that
  // stays within the stream still succeeds.
  namespace pq = cudf::io::parquet;

  auto const bss_body = [](std::vector<int32_t> const& values) {
    std::vector<uint8_t> body(values.size() * sizeof(int32_t));
    for (size_t i = 0; i < values.size(); ++i) {
      for (size_t b = 0; b < sizeof(int32_t); ++b) {
        body[b * values.size() + i] = static_cast<uint8_t>(values[i] >> (8 * b));
      }
    }
    return body;
  };
  auto const read = [](std::vector<uint8_t> const& file, std::optional<cudf::size_type> num_rows) {
    return cudf::io::read_parquet(delta_fixture_reader_options(file, 0, num_rows));
  };
  auto const bss_file = [&](std::vector<int32_t> const& values, int rows) {
    return wrap_single_page_parquet(
      bss_body(values), rows, pq::Type::INT32, pq::Encoding::BYTE_STREAM_SPLIT, false);
  };

  // Five rows with a 12-byte body, which holds only three values
  auto const truncated = bss_file({1, 2, 3}, 5);
  EXPECT_THROW(read(truncated, std::nullopt), cudf::logic_error);
  EXPECT_THROW(read(truncated, 4), cudf::logic_error);

  auto const prefix = read(truncated, 3);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(prefix.tbl->view().column(0),
                                 cudf::test::fixed_width_column_wrapper<int32_t>{1, 2, 3});

  auto const complete = read(bss_file({1, 2, 3, 4, 5}, 5), std::nullopt);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(complete.tbl->view().column(0),
                                 cudf::test::fixed_width_column_wrapper<int32_t>{1, 2, 3, 4, 5});
}

TEST_F(ParquetReaderTest, EmptyOutput)
{
  cudf::test::fixed_width_column_wrapper<int> c0;
  cudf::test::strings_column_wrapper c1;
  cudf::test::fixed_point_column_wrapper<int> c2({}, numeric::scale_type{2});
  cudf::test::lists_column_wrapper<float> _c3{{{1, 2}, {3, 4}}, {{5, 6}, {7, 8}}};
  auto c3 = cudf::empty_like(_c3);

  cudf::test::fixed_width_column_wrapper<int> sc0;
  cudf::test::strings_column_wrapper sc1;
  cudf::test::lists_column_wrapper<int> _sc2{{1, 2}};
  std::vector<std::unique_ptr<cudf::column>> struct_children;
  struct_children.push_back(sc0.release());
  struct_children.push_back(sc1.release());
  struct_children.push_back(cudf::empty_like(_sc2));
  cudf::test::structs_column_wrapper c4(std::move(struct_children));

  table_view expected({c0, c1, c2, *c3, c4});

  // set precision on the decimal column
  cudf::io::table_input_metadata expected_metadata(expected);
  expected_metadata.column_metadata[2].set_decimal_precision(1);

  auto filepath = temp_env->get_temp_filepath("EmptyOutput.parquet");
  cudf::io::parquet_writer_options out_args =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, expected);
  out_args.set_metadata(std::move(expected_metadata));
  cudf::io::write_parquet(out_args);

  cudf::io::parquet_reader_options read_args =
    cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath});
  auto result = cudf::io::read_parquet(read_args);

  CUDF_TEST_EXPECT_TABLES_EQUAL(expected, result.tbl->view());
}

TEST_F(ParquetReaderTest, EmptyColumnsParam)
{
  srand(31337);
  std::vector<char> out_buffer;
  {
    auto const table = create_random_fixed_table<int>(2, 4, false);
    cudf::io::parquet_writer_options args =
      cudf::io::parquet_writer_options::builder(cudf::io::sink_info{&out_buffer}, *table);
    cudf::io::write_parquet(args);
  }

  {
    cudf::io::parquet_reader_options read_opts =
      cudf::io::parquet_reader_options::builder(
        cudf::io::source_info{cudf::host_span{reinterpret_cast<std::byte const*>(out_buffer.data()),
                                              out_buffer.size()}})
        .column_names({});
    auto const result = cudf::io::read_parquet(read_opts);

    EXPECT_EQ(result.tbl->num_columns(), 0);
    EXPECT_EQ(result.tbl->num_rows(), 0);
  }

  {
    cudf::io::parquet_reader_options read_opts =
      cudf::io::parquet_reader_options::builder(
        cudf::io::source_info{cudf::host_span{reinterpret_cast<std::byte const*>(out_buffer.data()),
                                              out_buffer.size()}})
        .column_indices({});
    auto const result = cudf::io::read_parquet(read_opts);

    EXPECT_EQ(result.tbl->num_columns(), 0);
    EXPECT_EQ(result.tbl->num_rows(), 0);
  }
}

TEST_F(ParquetReaderTest, BinaryAsStrings)
{
  std::vector<char const*> strings{
    "Monday", "Wednesday", "Friday", "Monday", "Friday", "Friday", "Friday", "Funday"};
  auto const num_rows = strings.size();

  auto seq_col0 = random_values<int>(num_rows);
  auto seq_col2 = random_values<float>(num_rows);
  auto seq_col3 = random_values<uint8_t>(num_rows);
  auto validity = cudf::test::iterators::no_nulls();

  column_wrapper<int> int_col{seq_col0.begin(), seq_col0.end(), validity};
  column_wrapper<cudf::string_view> string_col{strings.begin(), strings.end()};
  column_wrapper<float> float_col{seq_col2.begin(), seq_col2.end(), validity};
  cudf::test::lists_column_wrapper<uint8_t> list_int_col{
    {'M', 'o', 'n', 'd', 'a', 'y'},
    {'W', 'e', 'd', 'n', 'e', 's', 'd', 'a', 'y'},
    {'F', 'r', 'i', 'd', 'a', 'y'},
    {'M', 'o', 'n', 'd', 'a', 'y'},
    {'F', 'r', 'i', 'd', 'a', 'y'},
    {'F', 'r', 'i', 'd', 'a', 'y'},
    {'F', 'r', 'i', 'd', 'a', 'y'},
    {'F', 'u', 'n', 'd', 'a', 'y'}};

  auto output = table_view{{int_col, string_col, float_col, string_col, list_int_col}};
  cudf::io::table_input_metadata output_metadata(output);
  output_metadata.column_metadata[0].set_name("col_other");
  output_metadata.column_metadata[1].set_name("col_string");
  output_metadata.column_metadata[2].set_name("col_float");
  output_metadata.column_metadata[3].set_name("col_string2").set_output_as_binary(true);
  output_metadata.column_metadata[4].set_name("col_binary").set_output_as_binary(true);

  auto filepath = temp_env->get_temp_filepath("BinaryReadStrings.parquet");
  cudf::io::parquet_writer_options out_opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, output)
      .metadata(std::move(output_metadata));
  cudf::io::write_parquet(out_opts);

  auto expected_string = table_view{{int_col, string_col, float_col, string_col, string_col}};
  auto expected_mixed  = table_view{{int_col, string_col, float_col, list_int_col, list_int_col}};

  cudf::io::parquet_reader_options in_opts =
    cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
      .set_column_schema({{}, {}, {}, {}, {}});
  auto result = cudf::io::read_parquet(in_opts);

  CUDF_TEST_EXPECT_TABLES_EQUAL(expected_string, result.tbl->view());

  cudf::io::parquet_reader_options default_in_opts =
    cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath});
  result = cudf::io::read_parquet(default_in_opts);

  CUDF_TEST_EXPECT_TABLES_EQUAL(expected_string, result.tbl->view());

  std::vector<cudf::io::reader_column_schema> md{
    {},
    {},
    {},
    cudf::io::reader_column_schema().set_convert_binary_to_strings(false),
    cudf::io::reader_column_schema().set_convert_binary_to_strings(false)};

  cudf::io::parquet_reader_options mixed_in_opts =
    cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
      .set_column_schema(md);
  result = cudf::io::read_parquet(mixed_in_opts);

  CUDF_TEST_EXPECT_TABLES_EQUAL(expected_mixed, result.tbl->view());
}

TEST_F(ParquetReaderTest, NestedByteArray)
{
  constexpr auto num_rows = 8;

  auto seq_col0       = random_values<int>(num_rows);
  auto seq_col2       = random_values<float>(num_rows);
  auto seq_col3       = random_values<uint8_t>(num_rows);
  auto const validity = cudf::test::iterators::no_nulls();

  column_wrapper<int> int_col{seq_col0.begin(), seq_col0.end(), validity};
  column_wrapper<float> float_col{seq_col2.begin(), seq_col2.end(), validity};
  cudf::test::lists_column_wrapper<uint8_t> list_list_int_col{
    {{'M', 'o', 'n', 'd', 'a', 'y'},
     {'W', 'e', 'd', 'n', 'e', 's', 'd', 'a', 'y'},
     {'F', 'r', 'i', 'd', 'a', 'y'}},
    {{'M', 'o', 'n', 'd', 'a', 'y'}, {'F', 'r', 'i', 'd', 'a', 'y'}},
    {{'M', 'o', 'n', 'd', 'a', 'y'},
     {'W', 'e', 'd', 'n', 'e', 's', 'd', 'a', 'y'},
     {'F', 'r', 'i', 'd', 'a', 'y'}},
    {{'F', 'r', 'i', 'd', 'a', 'y'},
     {'F', 'r', 'i', 'd', 'a', 'y'},
     {'F', 'u', 'n', 'd', 'a', 'y'}},
    {{'M', 'o', 'n', 'd', 'a', 'y'},
     {'W', 'e', 'd', 'n', 'e', 's', 'd', 'a', 'y'},
     {'F', 'r', 'i', 'd', 'a', 'y'}},
    {{'F', 'r', 'i', 'd', 'a', 'y'},
     {'F', 'r', 'i', 'd', 'a', 'y'},
     {'F', 'u', 'n', 'd', 'a', 'y'}},
    {{'M', 'o', 'n', 'd', 'a', 'y'},
     {'W', 'e', 'd', 'n', 'e', 's', 'd', 'a', 'y'},
     {'F', 'r', 'i', 'd', 'a', 'y'}},
    {{'M', 'o', 'n', 'd', 'a', 'y'}, {'F', 'r', 'i', 'd', 'a', 'y'}}};

  auto const expected = table_view{{int_col, float_col, list_list_int_col}};
  cudf::io::table_input_metadata output_metadata(expected);
  output_metadata.column_metadata[0].set_name("col_other");
  output_metadata.column_metadata[1].set_name("col_float");
  output_metadata.column_metadata[2].set_name("col_binary").child(1).set_output_as_binary(true);

  auto filepath = temp_env->get_temp_filepath("NestedByteArray.parquet");
  cudf::io::parquet_writer_options out_opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, expected)
      .metadata(std::move(output_metadata));
  cudf::io::write_parquet(out_opts);

  auto source = cudf::io::datasource::create(filepath);
  cudf::io::parquet::FileMetaData fmd;

  read_footer(source, &fmd);
  EXPECT_EQ(fmd.schema[5].type, cudf::io::parquet::Type::BYTE_ARRAY);

  std::vector<cudf::io::reader_column_schema> md{
    {},
    {},
    cudf::io::reader_column_schema().add_child(
      cudf::io::reader_column_schema().set_convert_binary_to_strings(false))};

  cudf::io::parquet_reader_options in_opts =
    cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
      .set_column_schema(md);
  auto result = cudf::io::read_parquet(in_opts);

  CUDF_TEST_EXPECT_TABLES_EQUAL(expected, result.tbl->view());
}

// A binary column is read back as a strings column and then converted to `list<uint8>`.
// A strings column may carry 64-bit offsets, but a LIST column's offsets child is always
// 32-bit, so that conversion must not hand an INT64 offsets column to `make_lists_column`.
TEST_F(ParquetReaderTest, BinaryAsListLargeStringsThreshold)
{
  // Force the intermediate strings column onto the 64-bit offsets path. The data below is far
  // under `INT32_MAX` bytes, so every offset value stays representable as an int32_t.
  tmp_env_var const large_strings_threshold{"LIBCUDF_LARGE_STRINGS_THRESHOLD", "8"};

  cudf::test::lists_column_wrapper<uint8_t> list_int_col{
    {'M', 'o', 'n', 'd', 'a', 'y'},
    {'W', 'e', 'd', 'n', 'e', 's', 'd', 'a', 'y'},
    {'F', 'r', 'i', 'd', 'a', 'y'},
    {'F', 'u', 'n', 'd', 'a', 'y'}};

  auto const expected = table_view{{list_int_col}};
  cudf::io::table_input_metadata output_metadata(expected);
  output_metadata.column_metadata[0].set_name("col_binary").set_output_as_binary(true);

  auto filepath = temp_env->get_temp_filepath("BinaryAsListLargeStringsThreshold.parquet");
  cudf::io::parquet_writer_options out_opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, expected)
      .metadata(std::move(output_metadata));
  cudf::io::write_parquet(out_opts);

  cudf::io::parquet_reader_options in_opts =
    cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
      .set_column_schema({cudf::io::reader_column_schema().set_convert_binary_to_strings(false)});
  auto result = cudf::io::read_parquet(in_opts);

  auto const col = result.tbl->view().column(0);
  ASSERT_EQ(col.type().id(), cudf::type_id::LIST);
  EXPECT_EQ(col.child(cudf::lists_column_view::offsets_column_index).type().id(),
            cudf::type_id::INT32);
  CUDF_TEST_EXPECT_TABLES_EQUAL(expected, result.tbl->view());
}

TEST_F(ParquetReaderTest, StructByteArray)
{
  constexpr auto num_rows = 100;

  auto seq_col0       = random_values<uint8_t>(num_rows);
  auto const validity = cudf::test::iterators::no_nulls();

  column_wrapper<uint8_t> int_col{seq_col0.begin(), seq_col0.end(), validity};
  cudf::test::lists_column_wrapper<uint8_t> list_of_int{{seq_col0.begin(), seq_col0.begin() + 50},
                                                        {seq_col0.begin() + 50, seq_col0.end()}};
  auto struct_col = cudf::test::structs_column_wrapper{{list_of_int}, validity};

  auto const expected = table_view{{struct_col}};
  EXPECT_EQ(1, expected.num_columns());
  cudf::io::table_input_metadata output_metadata(expected);
  output_metadata.column_metadata[0]
    .set_name("struct_binary")
    .child(0)
    .set_name("a")
    .set_output_as_binary(true);

  auto filepath = temp_env->get_temp_filepath("StructByteArray.parquet");
  cudf::io::parquet_writer_options out_opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, expected)
      .metadata(std::move(output_metadata));
  cudf::io::write_parquet(out_opts);

  std::vector<cudf::io::reader_column_schema> md{cudf::io::reader_column_schema().add_child(
    cudf::io::reader_column_schema().set_convert_binary_to_strings(false))};

  cudf::io::parquet_reader_options in_opts =
    cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
      .set_column_schema(md);
  auto result = cudf::io::read_parquet(in_opts);

  CUDF_TEST_EXPECT_TABLES_EQUAL(expected, result.tbl->view());
}

// cudf cannot write FILE groups yet, so retag a written struct group as FILE in the footer
TEST_F(ParquetReaderTest, FileLogicalType)
{
  using cudf::io::parquet::LogicalType;

  column_wrapper<int64_t> offset_col{0};
  cudf::test::strings_column_wrapper inline_col{"a"};
  auto file_col = cudf::test::structs_column_wrapper{{offset_col, inline_col}};

  auto const input = table_view{{file_col}};
  cudf::io::table_input_metadata input_metadata(input);
  auto& file_metadata = input_metadata.column_metadata[0].set_name("file");
  file_metadata.set_struct_column_as_file();
  file_metadata.child(0).set_name("offset");
  file_metadata.child(1).set_name("inline");

  std::vector<char> file_group;
  cudf::io::write_parquet(
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{&file_group}, input)
      .metadata(std::move(input_metadata))
      .build());
  edit_footer(file_group, [](cudf::io::parquet::FileMetaData& fmd) {
    EXPECT_EQ(fmd.schema[2].name, "offset");
    EXPECT_EQ(fmd.schema[3].name, "inline");
    // A signed 64-bit INTEGER annotation on `offset` is allowed and keeps the group FILE
    fmd.schema[2].logical_type = LogicalType{cudf::io::parquet::IntType{64, true}};
  });

  auto const read_metadata = [](std::span<std::vector<char> const> files,
                                bool allow_mismatched = true) {
    std::vector<cudf::host_span<std::byte const>> sources;
    for (auto const& file : files) {
      sources.emplace_back(reinterpret_cast<std::byte const*>(file.data()), file.size());
    }
    return cudf::io::read_parquet(
             cudf::io::parquet_reader_options::builder(
               cudf::io::source_info{cudf::host_span<cudf::host_span<std::byte const>>{sources}})
               .allow_mismatched_pq_schemas(allow_mismatched)
               .column_names({"file"})
               .num_rows(0))
      .metadata;
  };

  auto const metadata = read_metadata(std::array{file_group});
  EXPECT_EQ(metadata.schema_info[0].is_file, true);
  EXPECT_EQ(metadata.schema_info[0].children[1].is_binary, true);

  // The read metadata writes the group back as FILE
  std::vector<char> rewritten;
  cudf::io::write_parquet(
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{&rewritten}, input)
      .metadata(cudf::io::table_input_metadata{metadata})
      .build());
  EXPECT_EQ(read_metadata(std::array{rewritten}).schema_info[0].is_file, true);

  auto const write_as_file = [](table_view const& table,
                                std::vector<std::string> const& names,
                                bool nullable                                           = true,
                                std::function<void(cudf::io::column_in_metadata&)> edit = {}) {
    cudf::io::table_input_metadata metadata(table);
    auto& file = metadata.column_metadata[0].set_name("file").set_struct_column_as_file();
    for (std::size_t i = 0; i < names.size(); ++i) {
      file.child(i).set_name(names[i]).set_nullability(nullable);
    }
    if (edit) { edit(file); }
    std::vector<char> out;
    cudf::io::write_parquet(
      cudf::io::parquet_writer_options::builder(cudf::io::sink_info{&out}, table)
        .metadata(std::move(metadata))
        .build());
    return out;
  };

  // A list<uint8> `inline` is written as binary
  cudf::test::lists_column_wrapper<uint8_t> inline_bytes{{'a'}};
  auto const list_file_col = cudf::test::structs_column_wrapper{{offset_col, inline_bytes}};
  auto const list_inline =
    read_metadata(std::array{write_as_file(table_view{{list_file_col}}, {"offset", "inline"})});
  EXPECT_EQ(list_inline.schema_info[0].is_file, true);
  EXPECT_EQ(list_inline.schema_info[0].children[1].is_binary, true);

  // Writing a struct that breaks the FILE spec, or a non-struct, as FILE throws
  EXPECT_THROW(write_as_file(input, {"offset", "url"}), cudf::logic_error);
  EXPECT_THROW(write_as_file(input, {"offset", "offset"}), cudf::logic_error);
  EXPECT_THROW(write_as_file(input, {"uri", "inline"}), cudf::logic_error);
  EXPECT_THROW(write_as_file(input, {"offset", "inline"}, false), cudf::logic_error);
  EXPECT_THROW(write_as_file(table_view{{offset_col}}, {}), cudf::logic_error);
  EXPECT_THROW(
    write_as_file(
      input, {"offset", "inline"}, true, [](auto& file) { file.child(1).set_type_length(1); }),
    cudf::logic_error);
  EXPECT_THROW(
    write_as_file(
      input, {"offset", "uri"}, true, [](auto& file) { file.child(1).set_output_as_binary(true); }),
    cudf::logic_error);

  // A FILE group and a plain struct across sources throw, with or without mismatched schemas
  auto plain_struct = file_group;
  edit_footer(plain_struct, [](auto& fmd) { fmd.schema[1].logical_type.reset(); });
  for (auto const allow_mismatched : {true, false}) {
    EXPECT_THROW(read_metadata(std::array{file_group, plain_struct}, allow_mismatched),
                 std::logic_error);
    EXPECT_THROW(read_metadata(std::array{plain_struct, file_group}, allow_mismatched),
                 std::logic_error);
  }

  // An annotated `inline` breaks the FILE spec, so the group is read as a plain struct
  auto annotated_inline = file_group;
  edit_footer(annotated_inline,
              [](auto& fmd) { fmd.schema[3].logical_type = LogicalType{LogicalType::STRING}; });
  EXPECT_FALSE(read_metadata(std::array{annotated_inline}).schema_info[0].is_file.has_value());
}

TEST_F(ParquetReaderTest, VariantGroupsAcrossSources)
{
  // VARIANT binary leaves read from multiple sources keep their bytes when strings are converted
  // to categories. A VARIANT group and a plain struct with the same binary children across
  // sources throw, with or without mismatched schemas, as only the VARIANT binary leaves skip
  // category conversion

  cudf::test::strings_column_wrapper metadata_col{"m"};
  cudf::test::strings_column_wrapper value_col{"v"};
  auto variant_col = cudf::test::structs_column_wrapper{{metadata_col, value_col}};

  auto const input = table_view{{variant_col}};
  cudf::io::table_input_metadata input_metadata(input);
  auto& variant_metadata = input_metadata.column_metadata[0].set_name("variant");
  variant_metadata.child(0).set_name("metadata").set_output_as_binary(true);
  variant_metadata.child(1).set_name("value").set_output_as_binary(true);

  std::vector<char> plain_struct;
  cudf::io::write_parquet(
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{&plain_struct}, input)
      .metadata(std::move(input_metadata))
      .build());

  // cudf cannot write VARIANT groups yet, so retag the struct group as VARIANT in the footer
  auto variant_group = plain_struct;
  edit_footer(variant_group, [](cudf::io::parquet::FileMetaData& fmd) {
    EXPECT_EQ(fmd.schema[1].name, "variant");
    fmd.schema[1].logical_type =
      cudf::io::parquet::LogicalType{cudf::io::parquet::LogicalType::VARIANT};
  });

  auto const read = [](std::span<std::vector<char> const> files, bool allow_mismatched) {
    std::vector<cudf::host_span<std::byte const>> sources;
    for (auto const& file : files) {
      sources.emplace_back(reinterpret_cast<std::byte const*>(file.data()), file.size());
    }
    return cudf::io::read_parquet(
      cudf::io::parquet_reader_options::builder(
        cudf::io::source_info{cudf::host_span<cudf::host_span<std::byte const>>{sources}})
        .allow_mismatched_pq_schemas(allow_mismatched)
        .column_names({"variant"})
        .convert_strings_to_categories(true));
  };

  for (auto const allow_mismatched : {true, false}) {
    auto const result  = read(std::array{variant_group, variant_group}, allow_mismatched);
    auto const variant = result.tbl->view().column(0);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(variant.child(0),
                                        cudf::test::lists_column_wrapper<uint8_t>{{'m'}, {'m'}});
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(variant.child(1),
                                        cudf::test::lists_column_wrapper<uint8_t>{{'v'}, {'v'}});

    EXPECT_THROW(read(std::array{variant_group, plain_struct}, allow_mismatched), std::logic_error);
    EXPECT_THROW(read(std::array{plain_struct, variant_group}, allow_mismatched), std::logic_error);
  }
}

TEST_F(ParquetReaderTest, NestingOptimizationTest)
{
  // test nesting levels > cudf::io::parquet::detail::max_cacheable_nesting_decode_info deep.
  constexpr cudf::size_type num_nesting_levels = 16;
  static_assert(num_nesting_levels > cudf::io::parquet::detail::max_cacheable_nesting_decode_info);
  constexpr cudf::size_type rows_per_level = 2;

  constexpr cudf::size_type num_values = (1 << num_nesting_levels) * rows_per_level;
  auto value_iter                      = cuda::counting_iterator<int>{0};
  auto validity                        = cudf::test::iterators::nulls_at_multiples_of(2);
  cudf::test::fixed_width_column_wrapper<int> values(value_iter, value_iter + num_values, validity);

  // ~256k values with num_nesting_levels = 16
  auto prev_col = values.release();
  for (int idx = 0; idx < num_nesting_levels; idx++) {
    auto const num_rows = (1 << (num_nesting_levels - idx));

    auto offsets_iter = cudf::detail::make_counting_transform_iterator(
      0, [](cudf::size_type i) { return i * rows_per_level; });

    cudf::test::fixed_width_column_wrapper<cudf::size_type> offsets(offsets_iter,
                                                                    offsets_iter + num_rows + 1);
    auto c   = cudf::make_lists_column(num_rows,
                                     offsets.release(),
                                     std::move(prev_col),
                                     0,
                                     cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
    prev_col = std::move(c);
  }
  auto const& expect = prev_col;

  auto filepath = temp_env->get_temp_filepath("NestingDecodeCache.parquet");
  cudf::io::parquet_writer_options opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, table_view{{*expect}});
  cudf::io::write_parquet(opts);

  cudf::io::parquet_reader_options in_opts =
    cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath});
  auto result = cudf::io::read_parquet(in_opts);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*expect, result.tbl->get_column(0));
}

TEST_F(ParquetReaderTest, SingleLevelLists)
{
  std::array<unsigned char, 214> list_bytes{
    0x50, 0x41, 0x52, 0x31, 0x15, 0x00, 0x15, 0x28, 0x15, 0x28, 0x15, 0xa7, 0xce, 0x91, 0x8c, 0x06,
    0x1c, 0x15, 0x04, 0x15, 0x00, 0x15, 0x06, 0x15, 0x06, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x03,
    0x02, 0x02, 0x00, 0x00, 0x00, 0x03, 0x03, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x15,
    0x02, 0x19, 0x3c, 0x48, 0x0c, 0x73, 0x70, 0x61, 0x72, 0x6b, 0x5f, 0x73, 0x63, 0x68, 0x65, 0x6d,
    0x61, 0x15, 0x02, 0x00, 0x35, 0x00, 0x18, 0x01, 0x66, 0x15, 0x02, 0x15, 0x06, 0x4c, 0x3c, 0x00,
    0x00, 0x00, 0x15, 0x02, 0x25, 0x04, 0x18, 0x05, 0x61, 0x72, 0x72, 0x61, 0x79, 0x00, 0x16, 0x02,
    0x19, 0x1c, 0x19, 0x1c, 0x26, 0x08, 0x1c, 0x15, 0x02, 0x19, 0x25, 0x00, 0x06, 0x19, 0x28, 0x01,
    0x66, 0x05, 0x61, 0x72, 0x72, 0x61, 0x79, 0x15, 0x00, 0x16, 0x04, 0x16, 0x56, 0x16, 0x56, 0x26,
    0x08, 0x3c, 0x18, 0x04, 0x01, 0x00, 0x00, 0x00, 0x18, 0x04, 0x00, 0x00, 0x00, 0x00, 0x16, 0x00,
    0x28, 0x04, 0x01, 0x00, 0x00, 0x00, 0x18, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x19, 0x1c, 0x15,
    0x00, 0x15, 0x00, 0x15, 0x02, 0x00, 0x00, 0x00, 0x16, 0x56, 0x16, 0x02, 0x26, 0x08, 0x16, 0x56,
    0x14, 0x00, 0x00, 0x28, 0x13, 0x52, 0x41, 0x50, 0x49, 0x44, 0x53, 0x20, 0x53, 0x70, 0x61, 0x72,
    0x6b, 0x20, 0x50, 0x6c, 0x75, 0x67, 0x69, 0x6e, 0x19, 0x1c, 0x1c, 0x00, 0x00, 0x00, 0x9f, 0x00,
    0x00, 0x00, 0x50, 0x41, 0x52, 0x31};

  // read single level list reproducing parquet file
  cudf::io::parquet_reader_options read_opts =
    cudf::io::parquet_reader_options::builder(cudf::io::source_info{
      cudf::host_span{reinterpret_cast<std::byte const*>(list_bytes.data()), list_bytes.size()}});
  auto table = cudf::io::read_parquet(read_opts);

  auto const c0 = table.tbl->get_column(0);
  EXPECT_TRUE(c0.type().id() == cudf::type_id::LIST);

  auto const lc    = cudf::lists_column_view(c0);
  auto const child = lc.child();
  EXPECT_TRUE(child.type().id() == cudf::type_id::INT32);
}

TEST_F(ParquetReaderTest, ChunkedSingleLevelLists)
{
  std::array<unsigned char, 214> list_bytes{
    0x50, 0x41, 0x52, 0x31, 0x15, 0x00, 0x15, 0x28, 0x15, 0x28, 0x15, 0xa7, 0xce, 0x91, 0x8c, 0x06,
    0x1c, 0x15, 0x04, 0x15, 0x00, 0x15, 0x06, 0x15, 0x06, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x03,
    0x02, 0x02, 0x00, 0x00, 0x00, 0x03, 0x03, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x15,
    0x02, 0x19, 0x3c, 0x48, 0x0c, 0x73, 0x70, 0x61, 0x72, 0x6b, 0x5f, 0x73, 0x63, 0x68, 0x65, 0x6d,
    0x61, 0x15, 0x02, 0x00, 0x35, 0x00, 0x18, 0x01, 0x66, 0x15, 0x02, 0x15, 0x06, 0x4c, 0x3c, 0x00,
    0x00, 0x00, 0x15, 0x02, 0x25, 0x04, 0x18, 0x05, 0x61, 0x72, 0x72, 0x61, 0x79, 0x00, 0x16, 0x02,
    0x19, 0x1c, 0x19, 0x1c, 0x26, 0x08, 0x1c, 0x15, 0x02, 0x19, 0x25, 0x00, 0x06, 0x19, 0x28, 0x01,
    0x66, 0x05, 0x61, 0x72, 0x72, 0x61, 0x79, 0x15, 0x00, 0x16, 0x04, 0x16, 0x56, 0x16, 0x56, 0x26,
    0x08, 0x3c, 0x18, 0x04, 0x01, 0x00, 0x00, 0x00, 0x18, 0x04, 0x00, 0x00, 0x00, 0x00, 0x16, 0x00,
    0x28, 0x04, 0x01, 0x00, 0x00, 0x00, 0x18, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x19, 0x1c, 0x15,
    0x00, 0x15, 0x00, 0x15, 0x02, 0x00, 0x00, 0x00, 0x16, 0x56, 0x16, 0x02, 0x26, 0x08, 0x16, 0x56,
    0x14, 0x00, 0x00, 0x28, 0x13, 0x52, 0x41, 0x50, 0x49, 0x44, 0x53, 0x20, 0x53, 0x70, 0x61, 0x72,
    0x6b, 0x20, 0x50, 0x6c, 0x75, 0x67, 0x69, 0x6e, 0x19, 0x1c, 0x1c, 0x00, 0x00, 0x00, 0x9f, 0x00,
    0x00, 0x00, 0x50, 0x41, 0x52, 0x31};

  auto reader = cudf::io::chunked_parquet_reader(
    1L << 31,
    cudf::io::parquet_reader_options::builder(cudf::io::source_info{
      cudf::host_span{reinterpret_cast<std::byte const*>(list_bytes.data()), list_bytes.size()}}));
  int iterations = 0;
  while (reader.has_next() && iterations < 10) {
    auto chunk = reader.read_chunk();
  }
  EXPECT_TRUE(iterations < 10);
}

TEST_F(ParquetReaderTest, ReorderedReadMultipleFiles)
{
  constexpr auto num_rows    = 50'000;
  constexpr auto cardinality = 20'000;

  // table 1
  auto str1 = cudf::detail::make_counting_transform_iterator(
    0, [](auto i) { return "cat " + std::to_string(i % cardinality); });
  auto cols1 = cudf::test::strings_column_wrapper(str1, str1 + num_rows);

  auto int1 =
    cudf::detail::make_counting_transform_iterator(0, [](auto i) { return i % cardinality; });
  auto coli1 = cudf::test::fixed_width_column_wrapper<int>(int1, int1 + num_rows);

  auto const expected1 = table_view{{cols1, coli1}};
  auto const swapped1  = table_view{{coli1, cols1}};

  auto const filepath1 = temp_env->get_temp_filepath("LargeReorderedRead1.parquet");
  auto out_opts1 =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath1}, expected1)
      .compression(cudf::io::compression_type::NONE);
  cudf::io::write_parquet(out_opts1);

  // table 2
  auto str2 = cudf::detail::make_counting_transform_iterator(
    0, [](auto i) { return "dog " + std::to_string(i % cardinality); });
  auto cols2 = cudf::test::strings_column_wrapper(str2, str2 + num_rows);

  auto int2 = cudf::detail::make_counting_transform_iterator(
    0, [](auto i) { return (i % cardinality) + cardinality; });
  auto coli2 = cudf::test::fixed_width_column_wrapper<int>(int2, int2 + num_rows);

  auto const expected2 = table_view{{cols2, coli2}};
  auto const swapped2  = table_view{{coli2, cols2}};

  auto const filepath2 = temp_env->get_temp_filepath("LargeReorderedRead2.parquet");
  auto out_opts2 =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath2}, expected2)
      .compression(cudf::io::compression_type::NONE);
  cudf::io::write_parquet(out_opts2);

  // read in both files swapping the columns
  {
    auto read_opts =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{{filepath1, filepath2}})
        .column_names({"_col1", "_col0"});
    auto result = cudf::io::read_parquet(read_opts);
    auto sliced = cudf::slice(result.tbl->view(), {0, num_rows, num_rows, 2 * num_rows});
    CUDF_TEST_EXPECT_TABLES_EQUAL(sliced[0], swapped1);
    CUDF_TEST_EXPECT_TABLES_EQUAL(sliced[1], swapped2);
  }

  // read in both files swapping the columns using indices
  {
    auto read_opts =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{{filepath1, filepath2}})
        .column_indices({1, 0});
    auto result = cudf::io::read_parquet(read_opts);
    auto sliced = cudf::slice(result.tbl->view(), {0, num_rows, num_rows, 2 * num_rows});
    CUDF_TEST_EXPECT_TABLES_EQUAL(sliced[0], swapped1);
    CUDF_TEST_EXPECT_TABLES_EQUAL(sliced[1], swapped2);
  }
}

TEST_F(ParquetReaderTest, NoFilter)
{
  srand(31337);
  auto expected = create_random_fixed_table<int>(9, 9, false);

  auto filepath = temp_env->get_temp_filepath("FilterSimple.parquet");
  cudf::io::parquet_writer_options args =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, *expected);
  cudf::io::write_parquet(args);

  cudf::io::parquet_reader_options read_opts =
    cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath});
  auto result = cudf::io::read_parquet(read_opts);

  CUDF_TEST_EXPECT_TABLES_EQUAL(*result.tbl, *expected);
  EXPECT_EQ(result.metadata.num_input_row_groups, 1);
  EXPECT_FALSE(result.metadata.num_row_groups_after_stats_filter.has_value());
  EXPECT_FALSE(result.metadata.num_row_groups_after_bloom_filter.has_value());
}

TEST_F(ParquetReaderTest, FilterSimple)
{
  srand(31337);
  auto written_table = create_random_fixed_table<int>(9, 9, false);

  auto filepath = temp_env->get_temp_filepath("FilterSimple.parquet");
  cudf::io::parquet_writer_options args =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, *written_table);
  cudf::io::write_parquet(args);

  // Filtering AST -  RAND_MAX/2 > table[0]
  auto literal_value = cudf::numeric_scalar<decltype(RAND_MAX)>(RAND_MAX / 2);
  auto literal       = cudf::ast::literal(literal_value);
  auto col_ref_0     = cudf::ast::column_reference(0);
  auto filter_expression =
    cudf::ast::operation(cudf::ast::ast_operator::GREATER, literal, col_ref_0);

  auto predicate = cudf::compute_column(*written_table, filter_expression);
  EXPECT_EQ(predicate->view().type().id(), cudf::type_id::BOOL8)
    << "Predicate filter should return a boolean";
  auto expected = cudf::apply_retention_mask(*written_table, *predicate);
  // To make sure AST filters out some elements
  EXPECT_LT(expected->num_rows(), written_table->num_rows());

  cudf::io::parquet_reader_options read_opts =
    cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
      .filter(filter_expression);
  auto result = cudf::io::read_parquet(read_opts);

  CUDF_TEST_EXPECT_TABLES_EQUAL(*result.tbl, *expected);
}

auto create_parquet_with_stats(std::string const& filename)
{
  auto col0 = testdata::ascending<uint32_t>();
  auto col1 = testdata::descending<int64_t>();
  auto col2 = testdata::unordered<double>();

  auto const expected = table_view{{col0, col1, col2}};

  cudf::io::table_input_metadata expected_metadata(expected);
  expected_metadata.column_metadata[0].set_name("col_uint32");
  expected_metadata.column_metadata[0].set_parquet_field_id(10);
  expected_metadata.column_metadata[1].set_name("col_int64");
  expected_metadata.column_metadata[1].set_parquet_field_id(11);
  expected_metadata.column_metadata[2].set_name("col_double");
  expected_metadata.column_metadata[2].set_parquet_field_id(12);

  auto const filepath = temp_env->get_temp_filepath(filename);
  cudf::io::parquet_writer_options const out_opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, expected)
      .metadata(std::move(expected_metadata))
      .row_group_size_rows(8000)
      .stats_level(cudf::io::statistics_freq::STATISTICS_ROWGROUP);
  cudf::io::write_parquet(out_opts);

  std::vector<std::unique_ptr<column>> columns;
  columns.push_back(col0.release());
  columns.push_back(col1.release());
  columns.push_back(col2.release());

  return std::pair{cudf::table{std::move(columns)}, filepath};
}

TEST_F(ParquetReaderTest, FilterIdentity)
{
  auto [src, filepath] = create_parquet_with_stats("FilterIdentity.parquet");

  // Filtering AST - identity function, always true.
  auto literal_value     = cudf::numeric_scalar<bool>(true);
  auto literal           = cudf::ast::literal(literal_value);
  auto filter_expression = cudf::ast::operation(cudf::ast::ast_operator::IDENTITY, literal);

  cudf::io::parquet_reader_options read_opts =
    cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
      .filter(filter_expression);
  auto result = cudf::io::read_parquet(read_opts);

  cudf::io::parquet_reader_options read_opts2 =
    cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath});
  auto result2 = cudf::io::read_parquet(read_opts2);

  CUDF_TEST_EXPECT_TABLES_EQUAL(*result.tbl, *result2.tbl);
}

TEST_F(ParquetReaderTest, FilterWithColumnProjection)
{
  // col_uint32 (field_id: 10), col_int64 (field_id: 11), col_double (field_id: 12)
  auto [src, filepath] = create_parquet_with_stats("FilterWithColumnProjection.parquet");
  auto val             = cudf::numeric_scalar<uint32_t>{10};
  auto lit             = cudf::ast::literal{val};

  // Prepare the predicate
  auto col_index   = cudf::ast::column_reference{0};
  auto filter_expr = cudf::ast::operation(cudf::ast::ast_operator::GREATER, lit, col_index);
  auto predicate   = cudf::compute_column(src, filter_expr);

  {  // column_name_reference in parquet filter (not present in column projection)
    auto col_ref         = cudf::ast::column_name_reference{"cOL_uint32"};
    auto read_expr       = cudf::ast::operation(cudf::ast::ast_operator::LESS, col_ref, lit);
    auto projected_table = cudf::table_view{{src.get_column(2)}};
    auto expected        = cudf::apply_retention_mask(projected_table, *predicate);

    auto read_opts = cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
                       .column_names({"col_Double"})
                       .case_sensitive_names(false)
                       .prepend_source_index_column(true)
                       .filter(read_expr);
    auto result = cudf::io::read_parquet(read_opts);
    CUDF_TEST_EXPECT_TABLES_EQUAL(result.tbl->view().select({1}), *expected);

    // Repeat but select columns using indices instead of names
    read_opts = cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
                  .column_indices({2})
                  .case_sensitive_names(false)
                  .filter(read_expr);
    result = cudf::io::read_parquet(read_opts);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*result.tbl, *expected);

    // Repeat but select columns using field IDs instead of names
    read_opts = cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
                  .column_field_ids({12})
                  .case_sensitive_names(false)
                  .filter(read_expr);
    result = cudf::io::read_parquet(read_opts);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*result.tbl, *expected);
  }

  {  // column_reference in parquet filter (indices as per order of column projection)
    auto col_index2    = cudf::ast::column_reference{1};
    auto read_ref_expr = cudf::ast::operation(cudf::ast::ast_operator::LESS, col_index2, lit);

    auto projected_table = cudf::table_view{{src.get_column(2), src.get_column(0)}};
    auto expected        = cudf::apply_retention_mask(projected_table, *predicate);
    auto read_opts = cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
                       .column_names({"col_Double", "col_UInt32"})
                       .case_sensitive_names(false)
                       .filter(read_ref_expr);
    auto result = cudf::io::read_parquet(read_opts);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*(cudf::io::read_parquet(read_opts).tbl), *expected);

    // Repeat but select columns using indices instead of names
    read_opts = cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
                  .column_indices({2, 0})
                  .filter(read_ref_expr);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*(cudf::io::read_parquet(read_opts).tbl), *expected);

    // Repeat but select columns using field IDs instead of names
    read_opts = cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
                  .column_field_ids({12, 10})
                  .filter(read_ref_expr);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*(cudf::io::read_parquet(read_opts).tbl), *expected);
  }

  // Error cases
  {  // index == 0: column_reference is not same type as literal;
     // index == 2: column_reference index is out of bounds
    for (auto const index : {0, 2}) {
      auto col_index2    = cudf::ast::column_reference{index};
      auto read_ref_expr = cudf::ast::operation(cudf::ast::ast_operator::LESS, col_index2, lit);
      auto read_opts = cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
                         .column_names({"col_double", "col_uint32"})
                         .filter(read_ref_expr);
      EXPECT_ANY_THROW(cudf::io::read_parquet(read_opts));

      // Repeat but select columns using indices instead of names
      read_opts = cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
                    .column_indices({2, 0})
                    .filter(read_ref_expr);
      EXPECT_ANY_THROW(cudf::io::read_parquet(read_opts));

      // Repeat but select columns using field IDs instead of names
      read_opts = cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
                    .column_field_ids({12, 10})
                    .filter(read_ref_expr);
      EXPECT_ANY_THROW(cudf::io::read_parquet(read_opts));
    }
  }
}

TEST_F(ParquetReaderTest, FilterOnPandasIndexColumn)
{
  column_wrapper<int32_t> idx{0, 1, 2, 1};
  column_wrapper<int64_t> value{10, 11, 12, 13};
  auto const table = table_view{{idx, value}};

  cudf::io::table_input_metadata metadata(table);
  metadata.column_metadata[0].set_name("idx");
  metadata.column_metadata[1].set_name("value");

  auto const filepath = temp_env->get_temp_filepath("FilterOnPandasIndexColumn.parquet");
  cudf::io::write_parquet(
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, table)
      .metadata(metadata)
      .key_value_metadata({{{"pandas", R"("index_columns": ["idx"])"}}})
      .build());

  // The filter column is also the pandas index column, so it is read once as the index column
  auto one             = cudf::numeric_scalar<int32_t>{1};
  auto const lit       = cudf::ast::literal{one};
  auto const col_ref   = cudf::ast::column_name_reference{"idx"};
  auto const read_expr = cudf::ast::operation(cudf::ast::ast_operator::EQUAL, col_ref, lit);
  auto const read_opts = cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
                           .use_pandas_metadata(true)
                           .column_names({"value"})
                           .filter(read_expr)
                           .build();
  auto const result = cudf::io::read_parquet(read_opts);

  column_wrapper<int32_t> expected_idx{1, 1};
  column_wrapper<int64_t> expected_value{11, 13};
  CUDF_TEST_EXPECT_TABLES_EQUAL(result.tbl->view(), table_view({expected_idx, expected_value}));
  ASSERT_EQ(result.metadata.schema_info.size(), 2);
  EXPECT_EQ(result.metadata.schema_info[0].name, "idx");
  EXPECT_EQ(result.metadata.schema_info[1].name, "value");
}

TEST_F(ParquetReaderTest, FilterReferenceExpression)
{
  auto [src, filepath] = create_parquet_with_stats("FilterReferenceExpression.parquet");
  // Filtering AST - 150 > table[0]
  auto literal_value = cudf::numeric_scalar<uint32_t>(150);
  auto literal       = cudf::ast::literal(literal_value);
  auto col_ref_0     = cudf::ast::column_reference(0);
  auto filter_expression =
    cudf::ast::operation(cudf::ast::ast_operator::GREATER, literal, col_ref_0);

  // Expected result
  auto predicate = cudf::compute_column(src, filter_expression);
  auto expected  = cudf::apply_retention_mask(src, *predicate);

  cudf::io::parquet_reader_options read_opts =
    cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
      .filter(filter_expression);
  auto result = cudf::io::read_parquet(read_opts);
  CUDF_TEST_EXPECT_TABLES_EQUAL(*result.tbl, *expected);
}

TEST_F(ParquetReaderTest, ExtendedFilterExpressions)
{
  // Create a parquet file with 3 int32 columns for col-to-col comparison testing
  auto constexpr num_rows = 20'000;
  auto col_a = cudf::test::fixed_width_column_wrapper<int32_t>(cuda::counting_iterator<int>{0},
                                                               cuda::counting_iterator{num_rows});
  auto col_b = cudf::test::fixed_width_column_wrapper<int32_t>(
    cuda::counting_iterator{num_rows}, cuda::counting_iterator{2 * num_rows});
  auto col_c = cudf::test::fixed_width_column_wrapper<int32_t>(
    cuda::counting_iterator{2 * num_rows}, cuda::counting_iterator{3 * num_rows});

  auto const written_table = cudf::table_view{{col_a, col_b, col_c}};

  auto const filepath = temp_env->get_temp_filepath("ExtendedFilterExpressions.parquet");
  cudf::io::parquet_writer_options const out_opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, written_table)
      .row_group_size_rows(5'000)
      .stats_level(cudf::io::statistics_freq::STATISTICS_ROWGROUP);
  cudf::io::write_parquet(out_opts);

  auto col_ref_a = cudf::ast::column_reference(0);
  auto col_ref_b = cudf::ast::column_reference(1);

  // Filter: col_a < col_b
  {
    auto filter = cudf::ast::operation(cudf::ast::ast_operator::LESS, col_ref_a, col_ref_b);

    auto predicate = cudf::compute_column(written_table, filter);
    auto expected  = cudf::apply_retention_mask(written_table, *predicate);

    cudf::io::parquet_reader_options read_opts =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath}).filter(filter);
    auto result = cudf::io::read_parquet(read_opts);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*result.tbl, *expected);
    // Stats filter cannot prune row groups
    EXPECT_EQ(result.metadata.num_row_groups_after_stats_filter.value(),
              result.metadata.num_input_row_groups);
  }

  // Filter: (col_a < 150) and (col_a < col_b)
  {
    auto literal_150_value = cudf::numeric_scalar<int32_t>(150);
    auto literal_150       = cudf::ast::literal(literal_150_value);
    auto lhs    = cudf::ast::operation(cudf::ast::ast_operator::LESS, col_ref_a, literal_150);
    auto rhs    = cudf::ast::operation(cudf::ast::ast_operator::LESS, col_ref_a, col_ref_b);
    auto filter = cudf::ast::operation(cudf::ast::ast_operator::LOGICAL_AND, lhs, rhs);

    auto predicate = cudf::compute_column(written_table, filter);
    auto expected  = cudf::apply_retention_mask(written_table, *predicate);

    cudf::io::parquet_reader_options read_opts =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath}).filter(filter);
    auto result = cudf::io::read_parquet(read_opts);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*result.tbl, *expected);
    // Stats filter prunes 3 row groups
    EXPECT_EQ(result.metadata.num_row_groups_after_stats_filter.value(), 1);
  }

  // Filter: (col_a < 150) or (col_a < col_b)
  {
    auto literal_150_value = cudf::numeric_scalar<int32_t>(150);
    auto literal_150       = cudf::ast::literal(literal_150_value);
    auto lhs    = cudf::ast::operation(cudf::ast::ast_operator::LESS, col_ref_a, literal_150);
    auto rhs    = cudf::ast::operation(cudf::ast::ast_operator::LESS, col_ref_a, col_ref_b);
    auto filter = cudf::ast::operation(cudf::ast::ast_operator::LOGICAL_OR, lhs, rhs);

    auto predicate = cudf::compute_column(written_table, filter);
    auto expected  = cudf::apply_retention_mask(written_table, *predicate);

    cudf::io::parquet_reader_options read_opts =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath}).filter(filter);
    auto result = cudf::io::read_parquet(read_opts);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*result.tbl, *expected);
    // Stats filter cannot prune row groups
    EXPECT_EQ(result.metadata.num_row_groups_after_stats_filter.value(),
              result.metadata.num_input_row_groups);
  }

  // Filter: (col_a < 10) or ((col_a + col_b < col_c) and (col_b < 1))
  {
    auto literal_10_value = cudf::numeric_scalar<int32_t>(10);
    auto literal_10       = cudf::ast::literal(literal_10_value);
    auto literal_1_value  = cudf::numeric_scalar<int32_t>(1);
    auto literal_1        = cudf::ast::literal(literal_1_value);

    auto col_ref_c = cudf::ast::column_reference(2);

    auto a_lt_10       = cudf::ast::operation(cudf::ast::ast_operator::LESS, col_ref_a, literal_10);
    auto a_plus_b      = cudf::ast::operation(cudf::ast::ast_operator::ADD, col_ref_a, col_ref_b);
    auto a_plus_b_lt_c = cudf::ast::operation(cudf::ast::ast_operator::LESS, a_plus_b, col_ref_c);
    auto b_lt_1        = cudf::ast::operation(cudf::ast::ast_operator::LESS, col_ref_b, literal_1);
    auto and_expr =
      cudf::ast::operation(cudf::ast::ast_operator::LOGICAL_AND, a_plus_b_lt_c, b_lt_1);
    auto filter = cudf::ast::operation(cudf::ast::ast_operator::LOGICAL_OR, a_lt_10, and_expr);

    auto predicate = cudf::compute_column(written_table, filter);
    auto expected  = cudf::apply_retention_mask(written_table, *predicate);

    cudf::io::parquet_reader_options read_opts =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath}).filter(filter);
    auto result = cudf::io::read_parquet(read_opts);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*result.tbl, *expected);
    // Stats filter can prune row groups
    EXPECT_EQ(result.metadata.num_row_groups_after_stats_filter.value(), 1);
  }

  // Filter: false AND (50 > col_a)
  {
    auto literal_50_value = cudf::numeric_scalar<int32_t>(50);
    auto literal_50       = cudf::ast::literal(literal_50_value);
    auto literal_0_value  = cudf::numeric_scalar<bool>(false);
    auto literal_0        = cudf::ast::literal(literal_0_value);
    auto a_lt_50 = cudf::ast::operation(cudf::ast::ast_operator::GREATER, literal_50, col_ref_a);
    auto filter  = cudf::ast::operation(cudf::ast::ast_operator::LOGICAL_AND, literal_0, a_lt_50);

    auto predicate = cudf::compute_column(written_table, filter);
    auto expected  = cudf::apply_retention_mask(written_table, *predicate);

    cudf::io::parquet_reader_options read_opts =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath}).filter(filter);
    auto result = cudf::io::read_parquet(read_opts);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*result.tbl, *expected);
    // Stats filter cannot prune `false`, but still prunes on 50 > col_a
    EXPECT_EQ(result.metadata.num_row_groups_after_stats_filter.value(), 1);
  }

  // Filter: (col_a == 1) == (col_b == 2)
  {
    auto literal_1_value = cudf::numeric_scalar<int32_t>(1);
    auto literal_1       = cudf::ast::literal(literal_1_value);
    auto literal_2_value = cudf::numeric_scalar<int32_t>(2);
    auto literal_2       = cudf::ast::literal(literal_2_value);
    auto a_eq_1 = cudf::ast::operation(cudf::ast::ast_operator::EQUAL, col_ref_a, literal_1);
    auto b_eq_2 = cudf::ast::operation(cudf::ast::ast_operator::EQUAL, col_ref_b, literal_2);
    auto filter = cudf::ast::operation(cudf::ast::ast_operator::EQUAL, a_eq_1, b_eq_2);

    auto predicate = cudf::compute_column(written_table, filter);
    auto expected  = cudf::apply_retention_mask(written_table, *predicate);

    cudf::io::parquet_reader_options read_opts =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath}).filter(filter);
    auto result = cudf::io::read_parquet(read_opts);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*result.tbl, *expected);
    // Comparing two per-row expressions cannot be evaluated using their independent summaries
    EXPECT_EQ(result.metadata.num_row_groups_after_stats_filter.value(),
              result.metadata.num_input_row_groups);
  }

  // Filter: NOT(col_a NULL_EQUAL 10)
  {
    auto literal_10_value = cudf::numeric_scalar<int32_t>(10);
    auto literal_10       = cudf::ast::literal(literal_10_value);
    auto inner  = cudf::ast::operation(cudf::ast::ast_operator::NULL_EQUAL, col_ref_a, literal_10);
    auto filter = cudf::ast::operation(cudf::ast::ast_operator::NOT, inner);

    auto predicate = cudf::compute_column(written_table, filter);
    auto expected  = cudf::apply_retention_mask(written_table, *predicate);

    cudf::io::parquet_reader_options read_opts =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath}).filter(filter);
    auto result = cudf::io::read_parquet(read_opts);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*result.tbl, *expected);
    // Stats filter cannot prune row groups
    EXPECT_EQ(result.metadata.num_row_groups_after_stats_filter.value(),
              result.metadata.num_input_row_groups);
  }

  // Filter: col_a NULL_EQUAL 10
  {
    auto literal_10_value = cudf::numeric_scalar<int32_t>(10);
    auto literal_10       = cudf::ast::literal(literal_10_value);
    auto filter = cudf::ast::operation(cudf::ast::ast_operator::NULL_EQUAL, col_ref_a, literal_10);

    auto predicate = cudf::compute_column(written_table, filter);
    auto expected  = cudf::apply_retention_mask(written_table, *predicate);

    cudf::io::parquet_reader_options read_opts =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath}).filter(filter);
    auto result = cudf::io::read_parquet(read_opts);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*result.tbl, *expected);
    // Stats filter cannot prune row groups
    EXPECT_EQ(result.metadata.num_row_groups_after_stats_filter.value(),
              result.metadata.num_input_row_groups);
  }

  // Filter: NOT(col_a NULL_EQUAL 10) AND (col_a < 50)
  {
    auto literal_50_value = cudf::numeric_scalar<int32_t>(50);
    auto literal_50       = cudf::ast::literal(literal_50_value);
    auto literal_10_value = cudf::numeric_scalar<int32_t>(10);
    auto literal_10       = cudf::ast::literal(literal_10_value);
    auto null_eq = cudf::ast::operation(cudf::ast::ast_operator::NULL_EQUAL, col_ref_a, literal_10);
    auto lhs     = cudf::ast::operation(cudf::ast::ast_operator::NOT, null_eq);
    auto rhs     = cudf::ast::operation(cudf::ast::ast_operator::LESS, col_ref_a, literal_50);
    auto filter  = cudf::ast::operation(cudf::ast::ast_operator::LOGICAL_AND, lhs, rhs);

    auto predicate = cudf::compute_column(written_table, filter);
    auto expected  = cudf::apply_retention_mask(written_table, *predicate);

    cudf::io::parquet_reader_options read_opts =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath}).filter(filter);
    auto result = cudf::io::read_parquet(read_opts);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*result.tbl, *expected);
    // Stats filter can prune row groups
    EXPECT_EQ(result.metadata.num_row_groups_after_stats_filter.value(), 1);
  }

  // Filter: NOT(col_a < col_b)
  {
    auto inner  = cudf::ast::operation(cudf::ast::ast_operator::LESS, col_ref_a, col_ref_b);
    auto filter = cudf::ast::operation(cudf::ast::ast_operator::NOT, inner);

    auto predicate = cudf::compute_column(written_table, filter);
    auto expected  = cudf::apply_retention_mask(written_table, *predicate);

    cudf::io::parquet_reader_options read_opts =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath}).filter(filter);
    auto result = cudf::io::read_parquet(read_opts);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*result.tbl, *expected);
    // Stats filter cannot prune row groups
    EXPECT_EQ(result.metadata.num_row_groups_after_stats_filter.value(),
              result.metadata.num_input_row_groups);
  }
}

TEST_F(ParquetReaderTest, FilterNegationPushdown)
{
  // The reader rewrites the filter into an equivalent form with logical negations pushed down to
  // the leaves, and uses that single rewritten expression both to prune row groups and to filter
  // the decoded rows. Every rewrite must therefore be exact, including for nulls and NaNs, so each
  // case below compares the reader's output against the unrewritten filter evaluated over the
  // whole table.
  auto constexpr num_rows = 20'000;

  // Nulls every 7th row so that nulls straddle row group boundaries
  auto const valids =
    cudf::detail::make_counting_transform_iterator(0, [](auto i) { return i % 7 != 0; });
  auto col_a = cudf::test::fixed_width_column_wrapper<int32_t>(
    cuda::counting_iterator<int>{0}, cuda::counting_iterator{num_rows}, valids);
  auto col_b = cudf::test::fixed_width_column_wrapper<int32_t>(
    cuda::counting_iterator{num_rows}, cuda::counting_iterator{2 * num_rows}, valids);
  // Half the rows are NaN. Ordered comparisons against NaN are all false, so complementing them
  // would not be an equivalence
  auto const floats = cudf::detail::make_counting_transform_iterator(
    0, [](auto i) { return i % 2 == 0 ? NAN : static_cast<float>(i); });
  auto col_c = cudf::test::fixed_width_column_wrapper<float>(floats, floats + num_rows);
  // NaN-free float column so that stats are generated
  auto const clean_floats =
    cudf::detail::make_counting_transform_iterator(0, [](auto i) { return static_cast<float>(i); });
  auto col_d = cudf::test::fixed_width_column_wrapper<float>(clean_floats, clean_floats + num_rows);

  auto const written_table = cudf::table_view{{col_a, col_b, col_c, col_d}};
  auto const filepath      = temp_env->get_temp_filepath("FilterNegationPushdown.parquet");
  cudf::io::parquet_writer_options const out_opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, written_table)
      .row_group_size_rows(5'000)
      .stats_level(cudf::io::statistics_freq::STATISTICS_ROWGROUP);
  cudf::io::write_parquet(out_opts);

  auto const expect_matches_unrewritten = [&](cudf::ast::expression const& filter,
                                              std::optional<cudf::size_type> expected_row_groups =
                                                std::nullopt) {
    auto predicate = cudf::compute_column(written_table, filter);
    auto expected  = cudf::apply_retention_mask(written_table, *predicate);

    cudf::io::parquet_reader_options const read_opts =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath}).filter(filter);
    auto result = cudf::io::read_parquet(read_opts);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*result.tbl, *expected);
    if (expected_row_groups.has_value()) {
      EXPECT_EQ(result.metadata.num_row_groups_after_stats_filter, expected_row_groups);
    }
  };

  auto col_ref_a = cudf::ast::column_reference(0);
  auto col_ref_b = cudf::ast::column_reference(1);
  auto col_ref_c = cudf::ast::column_reference(2);
  auto col_ref_d = cudf::ast::column_reference(3);

  auto lit_10_value  = cudf::numeric_scalar<int32_t>(10);
  auto lit_10        = cudf::ast::literal(lit_10_value);
  auto lit_50_value  = cudf::numeric_scalar<int32_t>(50);
  auto lit_50        = cudf::ast::literal(lit_50_value);
  auto lit_150_value = cudf::numeric_scalar<int32_t>(150);
  auto lit_150       = cudf::ast::literal(lit_150_value);
  auto lit_nan_value = cudf::numeric_scalar<float>(NAN, true);
  auto lit_nan       = cudf::ast::literal(lit_nan_value);
  auto lit_f50_value = cudf::numeric_scalar<float>(50.0f, true);
  auto lit_f50       = cudf::ast::literal(lit_f50_value);

  auto a_eq_10  = cudf::ast::operation(cudf::ast::ast_operator::EQUAL, col_ref_a, lit_10);
  auto a_neq_10 = cudf::ast::operation(cudf::ast::ast_operator::NOT_EQUAL, col_ref_a, lit_10);
  auto a_lt_50  = cudf::ast::operation(cudf::ast::ast_operator::LESS, col_ref_a, lit_50);
  auto a_gt_50  = cudf::ast::operation(cudf::ast::ast_operator::GREATER, col_ref_a, lit_50);
  auto a_lt_150 = cudf::ast::operation(cudf::ast::ast_operator::LESS, col_ref_a, lit_150);
  auto b_eq_10  = cudf::ast::operation(cudf::ast::ast_operator::EQUAL, col_ref_b, lit_10);

  // NOT(NOT(col_a < 50)) - double negation elimination. Becomes col_a < 50
  {
    auto not_lt = cudf::ast::operation(cudf::ast::ast_operator::NOT, a_lt_50);
    expect_matches_unrewritten(cudf::ast::operation(cudf::ast::ast_operator::NOT, not_lt), 1);
  }

  // NOT(50 op col_a) - literal-left ordering comparisons preserve operand order when complemented.
  for (auto const op : {cudf::ast::ast_operator::LESS,
                        cudf::ast::ast_operator::LESS_EQUAL,
                        cudf::ast::ast_operator::GREATER,
                        cudf::ast::ast_operator::GREATER_EQUAL}) {
    auto literal_left = cudf::ast::operation(op, lit_50, col_ref_a);
    auto const expected_row_groups =
      op == cudf::ast::ast_operator::LESS or op == cudf::ast::ast_operator::LESS_EQUAL ? 1 : 4;
    expect_matches_unrewritten(cudf::ast::operation(cudf::ast::ast_operator::NOT, literal_left),
                               expected_row_groups);
  }

  // NOT(col_a + 10 > 50) - operand is not `col op lit`, so it must NOT be complemented. The
  // `col_a < 150` conjunct keeps the filter stats-usable.
  {
    auto sum       = cudf::ast::operation(cudf::ast::ast_operator::ADD, col_ref_a, lit_10);
    auto sum_gt_50 = cudf::ast::operation(cudf::ast::ast_operator::GREATER, sum, lit_50);
    auto not_sum   = cudf::ast::operation(cudf::ast::ast_operator::NOT, sum_gt_50);
    expect_matches_unrewritten(
      cudf::ast::operation(cudf::ast::ast_operator::LOGICAL_AND, a_lt_150, not_sum), 1);
  }

  // Double negation over a non-boolean operand must NOT be eliminated.
  {
    auto not_a     = cudf::ast::operation(cudf::ast::ast_operator::NOT, col_ref_a);
    auto not_not_a = cudf::ast::operation(cudf::ast::ast_operator::NOT, not_a);

    // Eliminating these would hand the reader an INT32 predicate instead of a BOOL8 one
    expect_matches_unrewritten(not_not_a);

    // Whereas the triple negation still folds, since NOT(col_a) is boolean
    expect_matches_unrewritten(cudf::ast::operation(cudf::ast::ast_operator::NOT, not_not_a));
  }

  // NOT(col_a == 10) and NOT(col_a != 10) - complemented equality. col_a != 10 prunes nothing and
  // col_a == 10 keeps only the first row group
  expect_matches_unrewritten(cudf::ast::operation(cudf::ast::ast_operator::NOT, a_eq_10), 4);
  expect_matches_unrewritten(cudf::ast::operation(cudf::ast::ast_operator::NOT, a_neq_10), 1);

  // De Morgan over the null-propagating operators
  {
    // Becomes col_a <= 50 OR col_a >= 150, all row groups kept
    auto conjunction =
      cudf::ast::operation(cudf::ast::ast_operator::LOGICAL_AND, a_gt_50, a_lt_150);
    expect_matches_unrewritten(cudf::ast::operation(cudf::ast::ast_operator::NOT, conjunction), 4);

    // Becomes col_a <= 50 AND col_a != 10, only first row group kept
    auto disjunction = cudf::ast::operation(cudf::ast::ast_operator::LOGICAL_OR, a_gt_50, a_eq_10);
    expect_matches_unrewritten(cudf::ast::operation(cudf::ast::ast_operator::NOT, disjunction), 1);
  }

  // De Morgan over the Kleene operators, where a null operand does not always produce a null result
  {
    auto conjunction =
      cudf::ast::operation(cudf::ast::ast_operator::NULL_LOGICAL_AND, a_eq_10, b_eq_10);
    expect_matches_unrewritten(cudf::ast::operation(cudf::ast::ast_operator::NOT, conjunction));

    auto disjunction =
      cudf::ast::operation(cudf::ast::ast_operator::NULL_LOGICAL_OR, a_eq_10, b_eq_10);
    expect_matches_unrewritten(cudf::ast::operation(cudf::ast::ast_operator::NOT, disjunction));
  }

  // NOT(col_c == NaN) - equality stays an exact complement under IEEE-754
  {
    auto c_eq_nan = cudf::ast::operation(cudf::ast::ast_operator::EQUAL, col_ref_c, lit_nan);
    expect_matches_unrewritten(cudf::ast::operation(cudf::ast::ast_operator::NOT, c_eq_nan));
  }

  // NOT(col_c < 50.0) - ordered comparisons against NaN are all false, so this must NOT become
  // col_c >= 50.0
  {
    auto c_lt_50 = cudf::ast::operation(cudf::ast::ast_operator::LESS, col_ref_c, lit_f50);
    expect_matches_unrewritten(cudf::ast::operation(cudf::ast::ast_operator::NOT, c_lt_50));

    // ... including underneath a De Morgan rewrite
    auto conjunction = cudf::ast::operation(cudf::ast::ast_operator::LOGICAL_AND, c_lt_50, a_eq_10);
    expect_matches_unrewritten(cudf::ast::operation(cudf::ast::ast_operator::NOT, conjunction));
  }

  // NOT(col_d < NaN), ordered comparisons against NaN are always false, even with valid stats.
  {
    auto d_lt_nan = cudf::ast::operation(cudf::ast::ast_operator::LESS, col_ref_d, lit_nan);
    expect_matches_unrewritten(cudf::ast::operation(cudf::ast::ast_operator::NOT, d_lt_nan), 4);
  }

  // Operators with no complement are left intact
  {
    auto a_is_null = cudf::ast::operation(cudf::ast::ast_operator::IS_NULL, col_ref_a);
    expect_matches_unrewritten(cudf::ast::operation(cudf::ast::ast_operator::NOT, a_is_null));

    auto a_null_eq_10 =
      cudf::ast::operation(cudf::ast::ast_operator::NULL_EQUAL, col_ref_a, lit_10);
    expect_matches_unrewritten(cudf::ast::operation(cudf::ast::ast_operator::NOT, a_null_eq_10));
  }

  // Nested negations mixing all of the above
  {
    auto inner_or  = cudf::ast::operation(cudf::ast::ast_operator::LOGICAL_OR, a_eq_10, a_gt_50);
    auto not_or    = cudf::ast::operation(cudf::ast::ast_operator::NOT, inner_or);
    auto outer_and = cudf::ast::operation(cudf::ast::ast_operator::LOGICAL_AND, not_or, a_lt_150);
    expect_matches_unrewritten(cudf::ast::operation(cudf::ast::ast_operator::NOT, outer_and));
  }
}

TEST_F(ParquetReaderTest, FilterNamedExpression)
{
  auto [src, filepath] = create_parquet_with_stats("NamedExpression.parquet");
  // Filtering AST - table["col_uint32"] < 150
  auto literal_value  = cudf::numeric_scalar<uint32_t>(150);
  auto literal        = cudf::ast::literal(literal_value);
  auto col_name_0     = cudf::ast::column_name_reference("col_uint32");
  auto parquet_filter = cudf::ast::operation(cudf::ast::ast_operator::LESS, col_name_0, literal);
  auto col_ref_0      = cudf::ast::column_reference(0);
  auto table_filter   = cudf::ast::operation(cudf::ast::ast_operator::LESS, col_ref_0, literal);

  // Expected result
  auto predicate = cudf::compute_column(src, table_filter);
  auto expected  = cudf::apply_retention_mask(src, *predicate);

  cudf::io::parquet_reader_options read_opts =
    cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
      .filter(parquet_filter);
  auto result = cudf::io::read_parquet(read_opts);

  // tests
  CUDF_TEST_EXPECT_TABLES_EQUAL(*result.tbl, *expected);
}

TEST_F(ParquetReaderTest, FilterMultiple1)
{
  using T = cudf::string_view;

  auto const [src, filepath] = create_parquet_typed_with_stats<T>("FilterMultiple1.parquet");
  auto const written_table   = src.view();

  // Filtering AST - 10000 < table[0] < 12000
  std::string const low  = "000010000";
  std::string const high = "000012000";
  auto lov               = cudf::string_scalar(low, true);
  auto hiv               = cudf::string_scalar(high, true);
  auto filter_col        = cudf::ast::column_reference(0);
  auto lo_lit            = cudf::ast::literal(lov);
  auto hi_lit            = cudf::ast::literal(hiv);
  auto expr_1 = cudf::ast::operation(cudf::ast::ast_operator::GREATER_EQUAL, filter_col, lo_lit);
  auto expr_2 = cudf::ast::operation(cudf::ast::ast_operator::GREATER, hi_lit, filter_col);
  auto expr_3 = cudf::ast::operation(cudf::ast::ast_operator::LOGICAL_AND, expr_1, expr_2);

  // Expected result
  auto predicate = cudf::compute_column(written_table, expr_3);
  auto expected  = cudf::apply_retention_mask(written_table, *predicate);

  auto si                  = cudf::io::source_info(filepath);
  auto builder             = cudf::io::parquet_reader_options::builder(si).filter(expr_3);
  auto table_with_metadata = cudf::io::read_parquet(builder);
  auto result              = table_with_metadata.tbl->view();

  // tests
  CUDF_TEST_EXPECT_TABLES_EQUAL(expected->view(), result);
}

TEST_F(ParquetReaderTest, FilterMultiple2)
{
  // multiple conditions on same column.
  using T = cudf::string_view;

  auto const [src, filepath] = create_parquet_typed_with_stats<T>("FilterMultiple2.parquet");
  auto const written_table   = src.view();
  // 0-8000, 8001-16000, 16001-20000

  // Filtering AST
  // (table[0] >= "000010000" AND table[0] < "000012000") OR
  // (table[0] >= "000017000" AND table[0] < "000019000")
  std::string const low1  = "000010000";
  std::string const high1 = "000012000";
  auto lov                = cudf::string_scalar(low1, true);
  auto hiv                = cudf::string_scalar(high1, true);
  auto filter_col         = cudf::ast::column_reference(0);
  auto lo_lit             = cudf::ast::literal(lov);
  auto hi_lit             = cudf::ast::literal(hiv);
  auto expr_1 = cudf::ast::operation(cudf::ast::ast_operator::GREATER_EQUAL, filter_col, lo_lit);
  auto expr_2 = cudf::ast::operation(cudf::ast::ast_operator::GREATER, hi_lit, filter_col);
  auto expr_3 = cudf::ast::operation(cudf::ast::ast_operator::LOGICAL_AND, expr_1, expr_2);
  std::string const low2  = "000017000";
  std::string const high2 = "000019000";
  auto lov2               = cudf::string_scalar(low2, true);
  auto hiv2               = cudf::string_scalar(high2, true);
  auto lo_lit2            = cudf::ast::literal(lov2);
  auto hi_lit2            = cudf::ast::literal(hiv2);
  auto expr_4 = cudf::ast::operation(cudf::ast::ast_operator::GREATER_EQUAL, filter_col, lo_lit2);
  auto expr_5 = cudf::ast::operation(cudf::ast::ast_operator::LESS, filter_col, hi_lit2);
  auto expr_6 = cudf::ast::operation(cudf::ast::ast_operator::LOGICAL_AND, expr_4, expr_5);
  auto expr_7 = cudf::ast::operation(cudf::ast::ast_operator::LOGICAL_OR, expr_3, expr_6);

  // Expected result
  auto predicate = cudf::compute_column(written_table, expr_7);
  auto expected  = cudf::apply_retention_mask(written_table, *predicate);

  auto si                  = cudf::io::source_info(filepath);
  auto builder             = cudf::io::parquet_reader_options::builder(si).filter(expr_7);
  auto table_with_metadata = cudf::io::read_parquet(builder);
  auto result              = table_with_metadata.tbl->view();

  // tests
  CUDF_TEST_EXPECT_TABLES_EQUAL(expected->view(), result);
}

TEST_F(ParquetReaderTest, FilterMultiple3)
{
  // multiple conditions with reference to multiple columns.
  // index and name references mixed.
  using T                    = uint32_t;
  auto const [src, filepath] = create_parquet_typed_with_stats<T>("FilterMultiple3.parquet");
  auto const written_table   = src.view();

  // Filtering AST - (table[0] >= 70 AND table[0] < 90) OR (table[1] >= 100 AND table[1] < 120)
  // row groups min, max:
  // table[0] 0-80, 81-160, 161-200.
  // table[1] 200-121, 120-41, 40-0.
  auto filter_col1  = cudf::ast::column_reference(0);
  auto filter_col2  = cudf::ast::column_name_reference("col1");
  T constexpr low1  = 70;
  T constexpr high1 = 90;
  T constexpr low2  = 100;
  T constexpr high2 = 120;
  auto lov          = cudf::numeric_scalar(low1, true);
  auto hiv          = cudf::numeric_scalar(high1, true);
  auto lo_lit1      = cudf::ast::literal(lov);
  auto hi_lit1      = cudf::ast::literal(hiv);
  auto expr_1  = cudf::ast::operation(cudf::ast::ast_operator::GREATER_EQUAL, filter_col1, lo_lit1);
  auto expr_2  = cudf::ast::operation(cudf::ast::ast_operator::LESS, filter_col1, hi_lit1);
  auto expr_3  = cudf::ast::operation(cudf::ast::ast_operator::LOGICAL_AND, expr_1, expr_2);
  auto lov2    = cudf::numeric_scalar(low2, true);
  auto hiv2    = cudf::numeric_scalar(high2, true);
  auto lo_lit2 = cudf::ast::literal(lov2);
  auto hi_lit2 = cudf::ast::literal(hiv2);
  auto expr_4  = cudf::ast::operation(cudf::ast::ast_operator::GREATER_EQUAL, filter_col2, lo_lit2);
  auto expr_5  = cudf::ast::operation(cudf::ast::ast_operator::LESS, filter_col2, hi_lit2);
  auto expr_6  = cudf::ast::operation(cudf::ast::ast_operator::LOGICAL_AND, expr_4, expr_5);
  // expression to test
  auto expr_7 = cudf::ast::operation(cudf::ast::ast_operator::LOGICAL_OR, expr_3, expr_6);

  // Expected result
  auto filter_col2_ref = cudf::ast::column_reference(1);
  auto expr_4_ref =
    cudf::ast::operation(cudf::ast::ast_operator::GREATER_EQUAL, filter_col2_ref, lo_lit2);
  auto expr_5_ref = cudf::ast::operation(cudf::ast::ast_operator::LESS, filter_col2_ref, hi_lit2);
  auto expr_6_ref =
    cudf::ast::operation(cudf::ast::ast_operator::LOGICAL_AND, expr_4_ref, expr_5_ref);
  auto expr_7_ref = cudf::ast::operation(cudf::ast::ast_operator::LOGICAL_OR, expr_3, expr_6_ref);
  auto predicate  = cudf::compute_column(written_table, expr_7_ref);
  auto expected   = cudf::apply_retention_mask(written_table, *predicate);

  auto si                  = cudf::io::source_info(filepath);
  auto builder             = cudf::io::parquet_reader_options::builder(si).filter(expr_7);
  auto table_with_metadata = cudf::io::read_parquet(builder);
  auto result              = table_with_metadata.tbl->view();

  // tests
  CUDF_TEST_EXPECT_TABLES_EQUAL(expected->view(), result);
}

TEST_F(ParquetReaderTest, FilterSupported)
{
  using T                    = uint32_t;
  auto const [src, filepath] = create_parquet_typed_with_stats<T>("FilterSupported.parquet");
  auto const written_table   = src.view();

  // Filtering AST - ((table[0] > 70 AND table[0] <= 90) OR (table[1] >= 100 AND table[1] < 120))
  //              AND (table[1] != 110)
  // row groups min, max:
  // table[0] 0-80, 81-160, 161-200.
  // table[1] 200-121, 120-41, 40-0.
  auto filter_col1       = cudf::ast::column_reference(0);
  auto filter_col2       = cudf::ast::column_reference(1);
  T constexpr low1       = 70;
  T constexpr high1      = 90;
  T constexpr low2       = 100;
  T constexpr high2      = 120;
  T constexpr skip_value = 110;
  auto lov               = cudf::numeric_scalar(low1, true);
  auto hiv               = cudf::numeric_scalar(high1, true);
  auto lo_lit1           = cudf::ast::literal(lov);
  auto hi_lit1           = cudf::ast::literal(hiv);
  auto expr_1  = cudf::ast::operation(cudf::ast::ast_operator::GREATER, filter_col1, lo_lit1);
  auto expr_2  = cudf::ast::operation(cudf::ast::ast_operator::LESS_EQUAL, filter_col1, hi_lit1);
  auto expr_3  = cudf::ast::operation(cudf::ast::ast_operator::LOGICAL_AND, expr_1, expr_2);
  auto lov2    = cudf::numeric_scalar(low2, true);
  auto hiv2    = cudf::numeric_scalar(high2, true);
  auto lo_lit2 = cudf::ast::literal(lov2);
  auto hi_lit2 = cudf::ast::literal(hiv2);
  auto expr_4  = cudf::ast::operation(cudf::ast::ast_operator::GREATER_EQUAL, filter_col2, lo_lit2);
  auto expr_5  = cudf::ast::operation(cudf::ast::ast_operator::LESS, filter_col2, hi_lit2);
  auto expr_6  = cudf::ast::operation(cudf::ast::ast_operator::LOGICAL_AND, expr_4, expr_5);
  auto expr_7  = cudf::ast::operation(cudf::ast::ast_operator::LOGICAL_OR, expr_3, expr_6);
  auto skip_ov = cudf::numeric_scalar(skip_value, true);
  auto skip_lit = cudf::ast::literal(skip_ov);
  auto expr_8   = cudf::ast::operation(cudf::ast::ast_operator::NOT_EQUAL, filter_col2, skip_lit);
  auto expr_9   = cudf::ast::operation(cudf::ast::ast_operator::LOGICAL_AND, expr_7, expr_8);

  // Expected result
  auto predicate = cudf::compute_column(written_table, expr_9);
  auto expected  = cudf::apply_retention_mask(written_table, *predicate);

  auto si                  = cudf::io::source_info(filepath);
  auto builder             = cudf::io::parquet_reader_options::builder(si).filter(expr_9);
  auto table_with_metadata = cudf::io::read_parquet(builder);
  auto result              = table_with_metadata.tbl->view();

  // tests
  CUDF_TEST_EXPECT_TABLES_EQUAL(expected->view(), result);
}

TEST_F(ParquetReaderTest, FilterSupported2)
{
  using T                 = uint32_t;
  constexpr auto num_rows = 4000;
  auto elements0 =
    cudf::detail::make_counting_transform_iterator(0, [](auto i) { return i / 2000; });
  auto elements1 =
    cudf::detail::make_counting_transform_iterator(0, [](auto i) { return i / 1000; });
  auto elements2 =
    cudf::detail::make_counting_transform_iterator(0, [](auto i) { return i / 500; });
  auto col0 = cudf::test::fixed_width_column_wrapper<T>(elements0, elements0 + num_rows);
  auto col1 = cudf::test::fixed_width_column_wrapper<T>(elements1, elements1 + num_rows);
  auto col2 = cudf::test::fixed_width_column_wrapper<T>(elements2, elements2 + num_rows);
  auto const written_table = table_view{{col0, col1, col2}};
  auto const filepath      = temp_env->get_temp_filepath("FilterSupported2.parquet");
  {
    cudf::io::parquet_writer_options const out_opts =
      cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, written_table)
        .row_group_size_rows(1000);
    cudf::io::write_parquet(out_opts);
  }
  auto si          = cudf::io::source_info(filepath);
  auto filter_col0 = cudf::ast::column_reference(0);
  auto filter_col1 = cudf::ast::column_reference(1);
  auto filter_col2 = cudf::ast::column_reference(2);
  auto s_value     = cudf::numeric_scalar<T>(1, true);
  auto lit_value   = cudf::ast::literal(s_value);

  auto test_expr = [&](auto& expr) {
    // Expected result
    auto predicate = cudf::compute_column(written_table, expr);
    auto expected  = cudf::apply_retention_mask(written_table, *predicate);

    // tests
    auto builder             = cudf::io::parquet_reader_options::builder(si).filter(expr);
    auto table_with_metadata = cudf::io::read_parquet(builder);
    auto result              = table_with_metadata.tbl->view();

    CUDF_TEST_EXPECT_TABLES_EQUAL(expected->view(), result);
  };

  // row groups min, max:
  // table[0] 0-0, 0-0, 1-1, 1-1
  // table[1] 0-0, 1-1, 2-2, 3-3
  // table[2] 0-1, 2-3, 4-5, 6-7

  // Filtering AST -   table[i] == 1
  {
    auto expr0 = cudf::ast::operation(cudf::ast::ast_operator::EQUAL, lit_value, filter_col0);
    test_expr(expr0);

    auto expr1 = cudf::ast::operation(cudf::ast::ast_operator::EQUAL, lit_value, filter_col1);
    test_expr(expr1);

    auto expr2 = cudf::ast::operation(cudf::ast::ast_operator::EQUAL, filter_col2, lit_value);
    test_expr(expr2);
  }
  // Filtering AST -   table[i] != 1
  {
    auto expr0 = cudf::ast::operation(cudf::ast::ast_operator::NOT_EQUAL, filter_col0, lit_value);
    test_expr(expr0);

    auto expr1 = cudf::ast::operation(cudf::ast::ast_operator::NOT_EQUAL, filter_col1, lit_value);
    test_expr(expr1);

    auto expr2 = cudf::ast::operation(cudf::ast::ast_operator::NOT_EQUAL, filter_col2, lit_value);
    test_expr(expr2);
  }
}

// Error types - type mismatch, invalid column name, invalid literal type, invalid operator,
// non-bool filter output type.
TEST_F(ParquetReaderTest, FilterErrors)
{
  using T                    = uint32_t;
  auto const [src, filepath] = create_parquet_typed_with_stats<T>("FilterErrors.parquet");
  auto const written_table   = src.view();
  auto si                    = cudf::io::source_info(filepath);

  // Filtering AST - invalid column index
  {
    auto filter_col1 = cudf::ast::column_reference(3);
    T constexpr low  = 100;
    auto lov         = cudf::numeric_scalar(low, true);
    auto low_lot     = cudf::ast::literal(lov);
    auto expr        = cudf::ast::operation(cudf::ast::ast_operator::LESS, filter_col1, low_lot);

    auto builder = cudf::io::parquet_reader_options::builder(si).filter(expr);
    EXPECT_THROW(cudf::io::read_parquet(builder), std::out_of_range);
  }

  // Filtering AST - invalid column name
  {
    auto filter_col1 = cudf::ast::column_name_reference("col3");
    T constexpr low  = 100;
    auto lov         = cudf::numeric_scalar(low, true);
    auto low_lot     = cudf::ast::literal(lov);
    auto expr        = cudf::ast::operation(cudf::ast::ast_operator::LESS, filter_col1, low_lot);
    auto builder     = cudf::io::parquet_reader_options::builder(si).filter(expr);
    EXPECT_THROW(cudf::io::read_parquet(builder), std::invalid_argument);
  }

  // Filtering AST - incompatible literal type
  {
    auto filter_col1      = cudf::ast::column_name_reference("col0");
    auto filter_col2      = cudf::ast::column_reference(1);
    int64_t constexpr low = 100;
    auto lov              = cudf::numeric_scalar(low, true);
    auto low_lot          = cudf::ast::literal(lov);
    auto expr1    = cudf::ast::operation(cudf::ast::ast_operator::LESS, filter_col1, low_lot);
    auto expr2    = cudf::ast::operation(cudf::ast::ast_operator::LESS, filter_col2, low_lot);
    auto builder1 = cudf::io::parquet_reader_options::builder(si).filter(expr1);
    EXPECT_THROW(cudf::io::read_parquet(builder1), cudf::logic_error);

    auto builder2 = cudf::io::parquet_reader_options::builder(si).filter(expr2);
    EXPECT_THROW(cudf::io::read_parquet(builder2), cudf::logic_error);
  }

  // Filtering AST - "table[0] + 110" is invalid filter expression
  {
    auto filter_col1      = cudf::ast::column_reference(0);
    T constexpr add_value = 110;
    auto add_v            = cudf::numeric_scalar(add_value, true);
    auto add_lit          = cudf::ast::literal(add_v);
    auto expr_8 = cudf::ast::operation(cudf::ast::ast_operator::ADD, filter_col1, add_lit);

    auto si      = cudf::io::source_info(filepath);
    auto builder = cudf::io::parquet_reader_options::builder(si).filter(expr_8);
    EXPECT_THROW(cudf::io::read_parquet(builder), cudf::logic_error);

    // Expected result throw to show that the filter expression is invalid,
    // not a limitation of the parquet predicate pushdown.
    auto predicate = cudf::compute_column(written_table, expr_8);
    EXPECT_THROW(cudf::apply_retention_mask(written_table, *predicate), cudf::logic_error);
  }

  // Filtering AST - INT64(table[0] < 100) non-bool expression
  {
    auto filter_col1 = cudf::ast::column_reference(0);
    T constexpr low  = 100;
    auto lov         = cudf::numeric_scalar(low, true);
    auto low_lot     = cudf::ast::literal(lov);
    auto bool_expr   = cudf::ast::operation(cudf::ast::ast_operator::LESS, filter_col1, low_lot);
    auto cast        = cudf::ast::operation(cudf::ast::ast_operator::CAST_TO_INT64, bool_expr);

    auto builder = cudf::io::parquet_reader_options::builder(si).filter(cast);
    EXPECT_THROW(cudf::io::read_parquet(builder), cudf::logic_error);
    EXPECT_NO_THROW(cudf::compute_column(written_table, cast));
    auto predicate = cudf::compute_column(written_table, cast);
    EXPECT_NE(predicate->view().type().id(), cudf::type_id::BOOL8);
  }
}

// Filter without stats information in file.
TEST_F(ParquetReaderTest, FilterNoStats)
{
  using T                 = uint32_t;
  constexpr auto num_rows = 16000;
  auto elements =
    cudf::detail::make_counting_transform_iterator(0, [](auto i) { return i / 1000; });
  auto col0 = cudf::test::fixed_width_column_wrapper<T>(elements, elements + num_rows);
  auto const written_table = table_view{{col0}};
  auto const filepath      = temp_env->get_temp_filepath("FilterNoStats.parquet");
  {
    cudf::io::parquet_writer_options const out_opts =
      cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, written_table)
        .row_group_size_rows(8000)
        .stats_level(cudf::io::statistics_freq::STATISTICS_NONE);
    cudf::io::write_parquet(out_opts);
  }
  auto si          = cudf::io::source_info(filepath);
  auto filter_col0 = cudf::ast::column_reference(0);
  auto s_value     = cudf::numeric_scalar<T>(1, true);
  auto lit_value   = cudf::ast::literal(s_value);

  // row groups min, max:
  // table[0] 0-0, 1-1, 2-2, 3-3
  // Filtering AST - table[0] > 1
  auto expr = cudf::ast::operation(cudf::ast::ast_operator::GREATER, filter_col0, lit_value);

  // Expected result
  auto predicate = cudf::compute_column(written_table, expr);
  auto expected  = cudf::apply_retention_mask(written_table, *predicate);

  // tests
  auto builder             = cudf::io::parquet_reader_options::builder(si).filter(expr);
  auto table_with_metadata = cudf::io::read_parquet(builder);
  auto result              = table_with_metadata.tbl->view();

  CUDF_TEST_EXPECT_TABLES_EQUAL(expected->view(), result);
}

TEST_F(ParquetReaderTest, FilterInexactStats)
{
  // Row groups: {"abcX", "abcY"}, {"abc", "abc"}, {"x", "y"}
  auto const col   = cudf::test::strings_column_wrapper{"abcX", "abcY", "abc", "abc", "x", "y"};
  auto const table = table_view{{col}};
  std::vector<char> buffer;
  cudf::io::write_parquet(
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{&buffer}, table)
      .row_group_size_rows(2)
      .max_page_size_rows(2)
      .max_page_fragment_size(2)
      .build());

  // Mimic a non-compliant writer that truncates both bounds of row group 0 to the same prefix,
  // and mark row group 2 inexact without changing its (still valid) bounds
  edit_footer(buffer, [](cudf::io::parquet::FileMetaData& fmd) {
    ASSERT_EQ(fmd.row_groups.size(), 3);
    auto& rg0_stats     = fmd.row_groups[0].columns[0].meta_data.statistics;
    rg0_stats.min_value = rg0_stats.max_value = std::vector<uint8_t>{'a', 'b', 'c'};
    for (auto const rg : {0, 2}) {
      auto& stats              = fmd.row_groups[rg].columns[0].meta_data.statistics;
      stats.is_min_value_exact = false;
      stats.is_max_value_exact = false;
    }
  });

  auto const test_filter =
    [&](cudf::ast::ast_operator op, std::string const& value, cudf::size_type expected_row_groups) {
      auto scalar       = cudf::string_scalar(value);
      auto const lit    = cudf::ast::literal(scalar);
      auto const ref    = cudf::ast::column_reference(0);
      auto const expr   = cudf::ast::operation(op, ref, lit);
      auto const result = cudf::io::read_parquet(
        cudf::io::parquet_reader_options::builder(
          cudf::io::source_info{cudf::host_span<char const>{buffer.data(), buffer.size()}})
          .filter(expr)
          .build());
      auto const expected = cudf::apply_retention_mask(table, *cudf::compute_column(table, expr));
      CUDF_TEST_EXPECT_TABLES_EQUAL(expected->view(), result.tbl->view());
      EXPECT_EQ(result.metadata.num_row_groups_after_stats_filter.value(), expected_row_groups);
    };

  // Inexact min == max is not a constant, so row group 0 is kept. Exact min == max of row group 1
  // still prunes for `!=`, and the valid inexact bounds of row group 2 still prune for `==`
  test_filter(cudf::ast::ast_operator::NOT_EQUAL, "abc", 2);
  test_filter(cudf::ast::ast_operator::EQUAL, "abcX", 1);
}

TEST_F(ParquetReaderTest, FilterUnsupportedLogicalType)
{
  // An unrecognized logical type, or one unsupported for its physical type, is ignored along with
  // the column's min/max: the column reads as plain INT64 and the bogus [0, 0] min/max don't prune
  // `col > 50`. They do prune without a logical type. The footers are also read first and reused,
  // so the dropped logical type must carry over through `FileMetaData`
  using cudf::io::parquet::LogicalType;
  auto const values =
    cudf::detail::make_counting_transform_iterator(0, [](auto i) { return int64_t{i}; });
  auto const col      = cudf::test::fixed_width_column_wrapper<int64_t>(values, values + 100);
  auto const table    = table_view{{col}};
  auto scalar         = cudf::numeric_scalar<int64_t>(50);
  auto const lit      = cudf::ast::literal(scalar);
  auto const ref      = cudf::ast::column_reference(0);
  auto const expr     = cudf::ast::operation(cudf::ast::ast_operator::GREATER, ref, lit);
  auto const expected = cudf::apply_retention_mask(table, *cudf::compute_column(table, expr));

  auto const test_filter = [&](std::optional<LogicalType> const& logical_type,
                               cudf::size_type expected_row_groups) {
    std::vector<char> buffer;
    cudf::io::write_parquet(
      cudf::io::parquet_writer_options::builder(cudf::io::sink_info{&buffer}, table).build());
    edit_footer(buffer, [&](cudf::io::parquet::FileMetaData& fmd) {
      auto& stats     = fmd.row_groups[0].columns[0].meta_data.statistics;
      stats.min_value = stats.max_value = std::vector<uint8_t>(sizeof(int64_t), 0);
      if (logical_type.has_value()) { fmd.schema[1].logical_type = logical_type.value(); }
    });

    auto const source =
      cudf::io::source_info{cudf::host_span<char const>{buffer.data(), buffer.size()}};
    auto const options = cudf::io::parquet_reader_options::builder(source).filter(expr).build();
    auto datasources   = cudf::io::make_datasources(source);
    auto metadatas     = cudf::io::read_parquet_footers(datasources);
    for (auto const& result :
         {cudf::io::read_parquet(options),
          cudf::io::read_parquet(std::move(datasources), std::move(metadatas), options)}) {
      EXPECT_EQ(result.metadata.num_row_groups_after_stats_filter.value(), expected_row_groups);
      if (expected_row_groups > 0) {
        CUDF_TEST_EXPECT_TABLES_EQUAL(expected->view(), result.tbl->view());
      }
    }
  };

  test_filter(std::nullopt, 0);
  test_filter(LogicalType{cudf::io::parquet::IntType{32, true}}, 1);
  test_filter(LogicalType{LogicalType::DATE}, 1);
  test_filter(LogicalType{LogicalType::FILE}, 1);

  // A dropped DECIMAL annotation also drops its scale and precision, so the column matches the
  // same unannotated column of another source
  auto const doubles       = cudf::test::fixed_width_column_wrapper<double>{1.5, 2.5, 3.5};
  auto const doubles_table = table_view{{doubles}};
  std::vector<char> annotated;
  std::vector<char> plain;
  for (auto* buffer : {&annotated, &plain}) {
    cudf::io::write_parquet(
      cudf::io::parquet_writer_options::builder(cudf::io::sink_info{buffer}, doubles_table)
        .build());
  }
  edit_footer(annotated, [](cudf::io::parquet::FileMetaData& fmd) {
    fmd.schema[1].converted_type    = cudf::io::parquet::ConvertedType::DECIMAL;
    fmd.schema[1].decimal_scale     = 2;
    fmd.schema[1].decimal_precision = 9;
  });
  auto sources      = std::vector<cudf::host_span<char const>>{{annotated.data(), annotated.size()},
                                                               {plain.data(), plain.size()}};
  auto const result = cudf::io::read_parquet(
    cudf::io::parquet_reader_options::builder(
      cudf::io::source_info{cudf::host_span<cudf::host_span<char const>>{sources}})
      .build());
  CUDF_TEST_EXPECT_TABLES_EQUAL(
    cudf::concatenate(std::vector<table_view>{doubles_table, doubles_table})->view(),
    result.tbl->view());
}

TEST_F(ParquetReaderTest, FilterNullableStats)
{
  // Filter on a column whose row groups differ in nullability, which is what makes a statistic
  // indecisive: a chunk of nothing but nulls has no min or max at all, and a chunk holding both
  // nulls and values has a null count that says neither of those things.
  auto constexpr num_input_row_groups = 3;

  auto const filepath = temp_env->get_temp_filepath("FilterNullableStats.parquet");

  // Three row groups of three rows. Column `a` holds some nulls in the first, nothing but nulls in
  // the second and none in the third, so its nullability statistic takes each of its three states.
  // Column `b` is never null and holds values far below the literal compared against it below.
  {
    auto const a0 =
      cudf::test::fixed_width_column_wrapper<int32_t>({10, 0, 20}, {true, false, true});
    auto const a1 =
      cudf::test::fixed_width_column_wrapper<int32_t>({0, 0, 0}, {false, false, false});
    auto const a2 = cudf::test::fixed_width_column_wrapper<int32_t>({100, 200, 300});
    auto const b0 = cudf::test::fixed_width_column_wrapper<int32_t>({1, 1, 1});
    auto const b1 = cudf::test::fixed_width_column_wrapper<int32_t>({2, 2, 2});
    auto const b2 = cudf::test::fixed_width_column_wrapper<int32_t>({3, 3, 3});
    auto const t0 = cudf::table_view{{a0, b0}};
    auto const t1 = cudf::table_view{{a1, b1}};
    auto const t2 = cudf::table_view{{a2, b2}};

    auto const options =
      cudf::io::chunked_parquet_writer_options::builder(cudf::io::sink_info{filepath})
        .metadata(cudf::io::table_input_metadata(t0))
        .build();

    cudf::io::chunked_parquet_writer writer(options);
    writer.write(t0);
    writer.write(t1);
    writer.write(t2);
    writer.close();
  }

  auto const test_predicate_pushdown = [&](cudf::ast::operation const& filter,
                                           cudf::size_type expected_filtered_row_groups,
                                           cudf::size_type expected_num_rows) {
    auto const options = cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
                           .filter(filter)
                           .build();

    auto const result = cudf::io::read_parquet(options);

    EXPECT_EQ(result.metadata.num_input_row_groups, num_input_row_groups);
    EXPECT_TRUE(result.metadata.num_row_groups_after_stats_filter.has_value());
    EXPECT_EQ(result.metadata.num_row_groups_after_stats_filter.value(),
              expected_filtered_row_groups);
    EXPECT_EQ(result.tbl->num_rows(), expected_num_rows);
  };

  auto const a_ref = cudf::ast::column_reference(0);
  auto const b_ref = cudf::ast::column_reference(1);

  auto scalar_10        = cudf::numeric_scalar<int32_t>(10, true);
  auto scalar_20        = cudf::numeric_scalar<int32_t>(20, true);
  auto scalar_50        = cudf::numeric_scalar<int32_t>(50, true);
  auto scalar_60        = cudf::numeric_scalar<int32_t>(60, true);
  auto scalar_5         = cudf::numeric_scalar<int32_t>(5, true);
  auto const literal_10 = cudf::ast::literal(scalar_10);
  auto const literal_20 = cudf::ast::literal(scalar_20);
  auto const literal_50 = cudf::ast::literal(scalar_50);
  auto const literal_60 = cudf::ast::literal(scalar_60);
  auto const literal_5  = cudf::ast::literal(scalar_5);

  auto const a_is_null = cudf::ast::operation(cudf::ast::ast_operator::IS_NULL, a_ref);
  auto const a_ge_10 =
    cudf::ast::operation(cudf::ast::ast_operator::GREATER_EQUAL, a_ref, literal_10);
  auto const a_le_20 = cudf::ast::operation(cudf::ast::ast_operator::LESS_EQUAL, a_ref, literal_20);
  auto const a_ge_50 =
    cudf::ast::operation(cudf::ast::ast_operator::GREATER_EQUAL, a_ref, literal_50);
  auto const a_le_60 = cudf::ast::operation(cudf::ast::ast_operator::LESS_EQUAL, a_ref, literal_60);
  auto const b_gt_5  = cudf::ast::operation(cudf::ast::ast_operator::GREATER, b_ref, literal_5);

  {
    // Filter: IS_NULL(a). The all-null row group answers this yes and the partly null one cannot
    // answer it at all, so both are kept and only the row group with no nulls is ruled out.
    test_predicate_pushdown(a_is_null, 2, 4);
  }

  {
    // Filter: a >= 10 AND a <= 20. RG 0 passes on its values, which the nulls it also holds must
    // not count against; RG 1 holds nothing a comparison can match; RG 2's min of 100 rules it out.
    auto const filter =
      cudf::ast::operation(cudf::ast::ast_operator::LOGICAL_AND, a_ge_10, a_le_20);
    test_predicate_pushdown(filter, 1, 2);
  }

  {
    // Filter: a == 50 — matches no row group. RG 0's max of 20 and RG 2's min of 100 rule those
    // out, the guard rules out the all-null RG 1.
    auto const filter = cudf::ast::operation(cudf::ast::ast_operator::EQUAL, a_ref, literal_50);
    test_predicate_pushdown(filter, 0, 0);
  }

  {
    // Filter: a != 50 — only the all-null RG 1 is ruled out, by the guard.
    auto const filter = cudf::ast::operation(cudf::ast::ast_operator::NOT_EQUAL, a_ref, literal_50);
    test_predicate_pushdown(filter, 2, 5);
  }

  {
    // Filter: a >= 50 AND a <= 60 — matches no row group. RG 0's max of 20 rules it out even though
    // its other conjunct is indecisive there, which is the case a conjunction that is not
    // null-aware gets wrong: it would carry the indecisive side up and keep the row group.
    auto const filter =
      cudf::ast::operation(cudf::ast::ast_operator::LOGICAL_AND, a_ge_50, a_le_60);
    test_predicate_pushdown(filter, 0, 0);
  }

  {
    // Filter: IS_NULL(a) AND b > 5 — matches no row group, since `b` reaches only 3. The `IS_NULL`
    // side is indecisive on RG 0 and decides nothing on its own anywhere, so this pins that one
    // decisive conjunct is enough to prune whatever the other side says.
    auto const filter =
      cudf::ast::operation(cudf::ast::ast_operator::LOGICAL_AND, a_is_null, b_gt_5);
    test_predicate_pushdown(filter, 0, 0);
  }
}

TEST_F(ParquetReaderTest, FilterProjectedNestedNulls)
{
  using cudf::ast::ast_operator;
  using cudf::ast::column_name_reference;
  using cudf::ast::operation;
  using cudf::test::fixed_width_column_wrapper;

  auto const id = fixed_width_column_wrapper<int32_t>{10, 20, 30, 40};
  auto child    = fixed_width_column_wrapper<int32_t>{{1, 2, 3, 4}, {true, false, true, true}};
  auto const parent_validity = std::array{false, true, false, true};
  auto const structure       = cudf::test::structs_column_wrapper{{child}, parent_validity.begin()};
  auto const list =
    cudf::test::lists_column_wrapper<int32_t>{{{}, {}, {}, {4}}, parent_validity.begin()};
  auto other_child          = fixed_width_column_wrapper<int32_t>{5, 6, 7, 8};
  auto const other_validity = std::array{true, true, true, false};
  auto const other    = cudf::test::structs_column_wrapper{{other_child}, other_validity.begin()};
  auto no_nulls_child = fixed_width_column_wrapper<int32_t>{9, 10, 11, 12};
  auto const no_nulls = cudf::test::structs_column_wrapper{{no_nulls_child}};
  auto const input    = cudf::table_view{{id, structure, list, other, no_nulls}};
  auto metadata       = cudf::io::table_input_metadata{input};
  metadata.column_metadata[0].set_name("id");
  metadata.column_metadata[1].set_name("structure");
  metadata.column_metadata[2].set_name("list");
  metadata.column_metadata[3].set_name("other");
  metadata.column_metadata[4].set_name("no_nulls");

  std::vector<char> buffer;
  auto const options =
    cudf::io::chunked_parquet_writer_options::builder(cudf::io::sink_info{&buffer})
      .metadata(metadata)
      .build();
  cudf::io::chunked_parquet_writer writer(options);
  for (auto const& row_group : cudf::slice(input, {0, 2, 2, 4})) {
    writer.write(row_group);
  }
  writer.close();

  auto const id_ref           = column_name_reference{"id"};
  auto cutoff                 = cudf::numeric_scalar<int32_t>{25};
  auto const cutoff_literal   = cudf::ast::literal{cutoff};
  auto const first_group      = operation{ast_operator::LESS, id_ref, cutoff_literal};
  auto const other_ref        = column_name_reference{"other"};
  auto const other_is_null    = operation{ast_operator::IS_NULL, other_ref};
  auto const other_is_valid   = operation{ast_operator::NOT, other_is_null};
  auto const no_nulls_ref     = column_name_reference{"no_nulls"};
  auto const no_nulls_is_null = operation{ast_operator::IS_NULL, no_nulls_ref};

  for (auto const* name : {"structure", "list"}) {
    SCOPED_TRACE(name);
    auto const ref      = column_name_reference{name};
    auto const is_null  = operation{ast_operator::IS_NULL, ref};
    auto const is_valid = operation{ast_operator::NOT, is_null};
    auto const check    = [&](operation const& filter,
                           std::initializer_list<std::size_t> rows,
                           std::initializer_list<int32_t> ids,
                           cudf::size_type surviving_groups,
                           bool use_jit = false) {
      auto const expected_rows = fixed_width_column_wrapper<std::size_t>(rows.begin(), rows.end());
      auto const expected_ids  = fixed_width_column_wrapper<int32_t>(ids.begin(), ids.end());
      auto const result =
        cudf::io::read_parquet(cudf::io::parquet_reader_options::builder(
                                 cudf::io::source_info{cudf::host_span<char const>{buffer}})
                                 .column_names({"id"})
                                 .prepend_row_index_column(true)
                                 .use_jit_filter(use_jit)
                                 .filter(filter));
      EXPECT_EQ(result.metadata.num_input_row_groups, 2);
      EXPECT_EQ(result.metadata.num_row_groups_after_stats_filter, surviving_groups);
      CUDF_TEST_EXPECT_TABLES_EQUIVALENT(cudf::table_view({expected_rows, expected_ids}),
                                         *result.tbl);
    };
    auto const valid_in_first_group = operation{ast_operator::LOGICAL_AND, is_valid, first_group};
    auto const repeated_null_check =
      operation{ast_operator::LOGICAL_OR, is_null, valid_in_first_group};
    for (auto const use_jit : {false, true}) {
      SCOPED_TRACE(use_jit);
      check(is_null, {0, 2}, {10, 30}, 2, use_jit);
      check(is_valid, {1, 3}, {20, 40}, 2, use_jit);
      check(repeated_null_check, {0, 1, 2}, {10, 20, 30}, 2, use_jit);
    }
    auto const null_in_first_group = operation{ast_operator::LOGICAL_AND, is_null, first_group};
    check(operation{ast_operator::LOGICAL_AND, null_in_first_group, other_is_valid}, {0}, {10}, 1);
    auto const valid_or_first_group = operation{ast_operator::LOGICAL_OR, is_valid, first_group};
    check(operation{ast_operator::LOGICAL_OR, valid_or_first_group, no_nulls_is_null},
          {0, 1, 3},
          {10, 20, 40},
          2);

    auto const comparison      = operation{ast_operator::EQUAL, ref, cutoff_literal};
    auto const null_comparison = operation{ast_operator::IS_NULL, comparison};
    auto const unmatched_id    = operation{ast_operator::EQUAL, id_ref, cutoff_literal};
    // Reject the nested comparison even when the scalar predicate matches no rows.
    auto const invalid_filter = operation{ast_operator::LOGICAL_AND, unmatched_id, null_comparison};
    auto const read_options   = cudf::io::parquet_reader_options::builder(
                                cudf::io::source_info{cudf::host_span<char const>{buffer}})
                                .column_names({"id"})
                                .filter(invalid_filter)
                                .build();
    EXPECT_THROW(cudf::io::read_parquet(read_options), std::invalid_argument);
  }
}

// Filter for float column with NaN values
TEST_F(ParquetReaderTest, FilterFloatNAN)
{
  constexpr auto num_rows = 24000;
  auto elements           = cudf::detail::make_counting_transform_iterator(
    0, [num_rows](auto i) { return i > num_rows / 2 ? NAN : i; });
  auto col0 = cudf::test::fixed_width_column_wrapper<float>(elements, elements + num_rows);
  auto col1 = cudf::test::fixed_width_column_wrapper<double>(elements, elements + num_rows);

  auto const written_table = table_view{{col0, col1}};
  auto const filepath      = temp_env->get_temp_filepath("FilterFloatNAN.parquet");
  {
    cudf::io::parquet_writer_options const out_opts =
      cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, written_table)
        .row_group_size_rows(8000);
    cudf::io::write_parquet(out_opts);
  }
  auto si          = cudf::io::source_info(filepath);
  auto filter_col0 = cudf::ast::column_reference(0);
  auto filter_col1 = cudf::ast::column_reference(1);
  auto s0_value    = cudf::numeric_scalar<float>(NAN, true);
  auto lit0_value  = cudf::ast::literal(s0_value);
  auto s1_value    = cudf::numeric_scalar<double>(NAN, true);
  auto lit1_value  = cudf::ast::literal(s1_value);

  // row groups min, max:
  // table[0] 0-0, 1-1, 2-2, 3-3
  // Filtering AST - table[0] == NAN, table[1] != NAN
  auto expr_eq  = cudf::ast::operation(cudf::ast::ast_operator::EQUAL, filter_col0, lit0_value);
  auto expr_neq = cudf::ast::operation(cudf::ast::ast_operator::NOT_EQUAL, filter_col1, lit1_value);

  // Expected result
  auto predicate0 = cudf::compute_column(written_table, expr_eq);
  auto expected0  = cudf::apply_retention_mask(written_table, *predicate0);
  auto predicate1 = cudf::compute_column(written_table, expr_neq);
  auto expected1  = cudf::apply_retention_mask(written_table, *predicate1);

  // tests
  auto builder0             = cudf::io::parquet_reader_options::builder(si).filter(expr_eq);
  auto table_with_metadata0 = cudf::io::read_parquet(builder0);
  auto result0              = table_with_metadata0.tbl->view();
  auto builder1             = cudf::io::parquet_reader_options::builder(si).filter(expr_neq);
  auto table_with_metadata1 = cudf::io::read_parquet(builder1);
  auto result1              = table_with_metadata1.tbl->view();

  CUDF_TEST_EXPECT_TABLES_EQUAL(expected0->view(), result0);
  CUDF_TEST_EXPECT_TABLES_EQUAL(expected1->view(), result1);
}

TEST_F(ParquetReaderTest, RepeatedNoAnnotations)
{
  constexpr std::array<unsigned char, 662> repeated_bytes{
    0x50, 0x41, 0x52, 0x31, 0x15, 0x04, 0x15, 0x30, 0x15, 0x30, 0x4c, 0x15, 0x0c, 0x15, 0x00, 0x12,
    0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x04, 0x00,
    0x00, 0x00, 0x05, 0x00, 0x00, 0x00, 0x06, 0x00, 0x00, 0x00, 0x15, 0x00, 0x15, 0x0a, 0x15, 0x0a,
    0x2c, 0x15, 0x0c, 0x15, 0x10, 0x15, 0x06, 0x15, 0x06, 0x00, 0x00, 0x03, 0x03, 0x88, 0xc6, 0x02,
    0x26, 0x80, 0x01, 0x1c, 0x15, 0x02, 0x19, 0x25, 0x00, 0x10, 0x19, 0x18, 0x02, 0x69, 0x64, 0x15,
    0x00, 0x16, 0x0c, 0x16, 0x78, 0x16, 0x78, 0x26, 0x54, 0x26, 0x08, 0x00, 0x00, 0x15, 0x04, 0x15,
    0x40, 0x15, 0x40, 0x4c, 0x15, 0x08, 0x15, 0x00, 0x12, 0x00, 0x00, 0xe3, 0x0c, 0x23, 0x4b, 0x01,
    0x00, 0x00, 0x00, 0xc7, 0x35, 0x3a, 0x42, 0x00, 0x00, 0x00, 0x00, 0x8e, 0x6b, 0x74, 0x84, 0x00,
    0x00, 0x00, 0x00, 0x55, 0xa1, 0xae, 0xc6, 0x00, 0x00, 0x00, 0x00, 0x15, 0x00, 0x15, 0x22, 0x15,
    0x22, 0x2c, 0x15, 0x10, 0x15, 0x10, 0x15, 0x06, 0x15, 0x06, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00,
    0x03, 0xc0, 0x03, 0x00, 0x00, 0x00, 0x03, 0x90, 0xaa, 0x02, 0x03, 0x94, 0x03, 0x26, 0xda, 0x02,
    0x1c, 0x15, 0x04, 0x19, 0x25, 0x00, 0x10, 0x19, 0x38, 0x0c, 0x70, 0x68, 0x6f, 0x6e, 0x65, 0x4e,
    0x75, 0x6d, 0x62, 0x65, 0x72, 0x73, 0x05, 0x70, 0x68, 0x6f, 0x6e, 0x65, 0x06, 0x6e, 0x75, 0x6d,
    0x62, 0x65, 0x72, 0x15, 0x00, 0x16, 0x10, 0x16, 0xa0, 0x01, 0x16, 0xa0, 0x01, 0x26, 0x96, 0x02,
    0x26, 0xba, 0x01, 0x00, 0x00, 0x15, 0x04, 0x15, 0x24, 0x15, 0x24, 0x4c, 0x15, 0x04, 0x15, 0x00,
    0x12, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x68, 0x6f, 0x6d, 0x65, 0x06, 0x00, 0x00, 0x00, 0x6d,
    0x6f, 0x62, 0x69, 0x6c, 0x65, 0x15, 0x00, 0x15, 0x20, 0x15, 0x20, 0x2c, 0x15, 0x10, 0x15, 0x10,
    0x15, 0x06, 0x15, 0x06, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x03, 0xc0, 0x03, 0x00, 0x00, 0x00,
    0x03, 0x90, 0xef, 0x01, 0x03, 0x04, 0x26, 0xcc, 0x04, 0x1c, 0x15, 0x0c, 0x19, 0x25, 0x00, 0x10,
    0x19, 0x38, 0x0c, 0x70, 0x68, 0x6f, 0x6e, 0x65, 0x4e, 0x75, 0x6d, 0x62, 0x65, 0x72, 0x73, 0x05,
    0x70, 0x68, 0x6f, 0x6e, 0x65, 0x04, 0x6b, 0x69, 0x6e, 0x64, 0x15, 0x00, 0x16, 0x10, 0x16, 0x82,
    0x01, 0x16, 0x82, 0x01, 0x26, 0x8a, 0x04, 0x26, 0xca, 0x03, 0x00, 0x00, 0x15, 0x02, 0x19, 0x6c,
    0x48, 0x04, 0x75, 0x73, 0x65, 0x72, 0x15, 0x04, 0x00, 0x15, 0x02, 0x25, 0x00, 0x18, 0x02, 0x69,
    0x64, 0x00, 0x35, 0x02, 0x18, 0x0c, 0x70, 0x68, 0x6f, 0x6e, 0x65, 0x4e, 0x75, 0x6d, 0x62, 0x65,
    0x72, 0x73, 0x15, 0x02, 0x00, 0x35, 0x04, 0x18, 0x05, 0x70, 0x68, 0x6f, 0x6e, 0x65, 0x15, 0x04,
    0x00, 0x15, 0x04, 0x25, 0x00, 0x18, 0x06, 0x6e, 0x75, 0x6d, 0x62, 0x65, 0x72, 0x00, 0x15, 0x0c,
    0x25, 0x02, 0x18, 0x04, 0x6b, 0x69, 0x6e, 0x64, 0x25, 0x00, 0x00, 0x16, 0x00, 0x19, 0x1c, 0x19,
    0x3c, 0x26, 0x80, 0x01, 0x1c, 0x15, 0x02, 0x19, 0x25, 0x00, 0x10, 0x19, 0x18, 0x02, 0x69, 0x64,
    0x15, 0x00, 0x16, 0x0c, 0x16, 0x78, 0x16, 0x78, 0x26, 0x54, 0x26, 0x08, 0x00, 0x00, 0x26, 0xda,
    0x02, 0x1c, 0x15, 0x04, 0x19, 0x25, 0x00, 0x10, 0x19, 0x38, 0x0c, 0x70, 0x68, 0x6f, 0x6e, 0x65,
    0x4e, 0x75, 0x6d, 0x62, 0x65, 0x72, 0x73, 0x05, 0x70, 0x68, 0x6f, 0x6e, 0x65, 0x06, 0x6e, 0x75,
    0x6d, 0x62, 0x65, 0x72, 0x15, 0x00, 0x16, 0x10, 0x16, 0xa0, 0x01, 0x16, 0xa0, 0x01, 0x26, 0x96,
    0x02, 0x26, 0xba, 0x01, 0x00, 0x00, 0x26, 0xcc, 0x04, 0x1c, 0x15, 0x0c, 0x19, 0x25, 0x00, 0x10,
    0x19, 0x38, 0x0c, 0x70, 0x68, 0x6f, 0x6e, 0x65, 0x4e, 0x75, 0x6d, 0x62, 0x65, 0x72, 0x73, 0x05,
    0x70, 0x68, 0x6f, 0x6e, 0x65, 0x04, 0x6b, 0x69, 0x6e, 0x64, 0x15, 0x00, 0x16, 0x10, 0x16, 0x82,
    0x01, 0x16, 0x82, 0x01, 0x26, 0x8a, 0x04, 0x26, 0xca, 0x03, 0x00, 0x00, 0x16, 0x9a, 0x03, 0x16,
    0x0c, 0x00, 0x28, 0x49, 0x70, 0x61, 0x72, 0x71, 0x75, 0x65, 0x74, 0x2d, 0x72, 0x73, 0x20, 0x76,
    0x65, 0x72, 0x73, 0x69, 0x6f, 0x6e, 0x20, 0x30, 0x2e, 0x33, 0x2e, 0x30, 0x20, 0x28, 0x62, 0x75,
    0x69, 0x6c, 0x64, 0x20, 0x62, 0x34, 0x35, 0x63, 0x65, 0x37, 0x63, 0x62, 0x61, 0x32, 0x31, 0x39,
    0x39, 0x66, 0x32, 0x32, 0x64, 0x39, 0x33, 0x32, 0x36, 0x39, 0x63, 0x31, 0x35, 0x30, 0x64, 0x38,
    0x61, 0x38, 0x33, 0x39, 0x31, 0x36, 0x63, 0x36, 0x39, 0x62, 0x35, 0x65, 0x29, 0x00, 0x32, 0x01,
    0x00, 0x00, 0x50, 0x41, 0x52, 0x31};

  auto read_opts = cudf::io::parquet_reader_options::builder(cudf::io::source_info{cudf::host_span{
    reinterpret_cast<std::byte const*>(repeated_bytes.data()), repeated_bytes.size()}});
  auto result    = cudf::io::read_parquet(read_opts);

  EXPECT_EQ(result.tbl->view().column(0).size(), 6);
  EXPECT_EQ(result.tbl->view().num_columns(), 2);

  column_wrapper<int32_t> col0{1, 2, 3, 4, 5, 6};
  column_wrapper<int64_t> child0{{5555555555l, 1111111111l, 1111111111l, 2222222222l, 3333333333l}};
  cudf::test::strings_column_wrapper child1{{"-", "home", "home", "-", "mobile"},
                                            {false, true, true, false, true}};
  auto struct_col = cudf::test::structs_column_wrapper{{child0, child1}};

  auto list_offsets_column =
    cudf::test::fixed_width_column_wrapper<int32_t>{0, 0, 0, 0, 1, 2, 5}.release();
  auto num_list_rows = list_offsets_column->size() - 1;

  auto mask = cudf::create_null_mask(6, cudf::mask_state::ALL_VALID);
  cudf::set_null_mask(mask.data(), 0, 2, false);

  auto list_col = cudf::make_lists_column(
    num_list_rows, std::move(list_offsets_column), struct_col.release(), 2, std::move(mask));

  std::vector<std::unique_ptr<cudf::column>> struct_children;
  struct_children.push_back(std::move(list_col));

  auto outer_struct = cudf::test::structs_column_wrapper{{std::move(struct_children)},
                                                         {false, false, true, true, true, true}};
  table_view expected{{col0, outer_struct}};

  CUDF_TEST_EXPECT_TABLES_EQUAL(result.tbl->view(), expected);
}

// Regression test for https://github.com/NVIDIA/cudf/issues/22541.
// Schema (single-field inner repeated group must decode as list<struct<someId>>):
//   required group root {
//     optional int32 primitive;
//     repeated group myComplex {
//       optional int32 id;
//       repeated group repeatedMessage {
//         optional int32 someId;
//       }
//     }
//   }
// Regenerate `nested_array_bytes` from the parquet-mr source file with:
//   xxd -i nested-array-struct.parquet > /tmp/blob.cpp
// (source: spark/sql/core/src/test/resources/test-data/nested-array-struct.parquet)
TEST_F(ParquetReaderTest, RepeatedNoAnnotationsSingleFieldNested)
{
  constexpr std::array<unsigned char, 775> nested_array_bytes{
    0x50, 0x41, 0x52, 0x31, 0x15, 0x00, 0x15, 0x24, 0x15, 0x24, 0x2c, 0x15, 0x06, 0x15, 0x00, 0x15,
    0x06, 0x15, 0x08, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x03, 0x07, 0x02, 0x00, 0x00, 0x00, 0x05,
    0x00, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00, 0x15, 0x00, 0x15, 0x32, 0x15, 0x32, 0x2c, 0x15, 0x06,
    0x15, 0x00, 0x15, 0x06, 0x15, 0x06, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x03, 0x00, 0x03, 0x00,
    0x00, 0x00, 0x03, 0x2a, 0x00, 0x01, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x07, 0x00, 0x00,
    0x00, 0x15, 0x00, 0x15, 0x34, 0x15, 0x34, 0x2c, 0x15, 0x06, 0x15, 0x00, 0x15, 0x06, 0x15, 0x06,
    0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x03, 0x3f, 0x00,
    0x03, 0x00, 0x00, 0x00, 0x06, 0x00, 0x00, 0x00, 0x09, 0x00, 0x00, 0x00, 0x15, 0x02, 0x19, 0x6c,
    0x48, 0x29, 0x54, 0x65, 0x73, 0x74, 0x50, 0x72, 0x6f, 0x74, 0x6f, 0x62, 0x75, 0x66, 0x2e, 0x41,
    0x72, 0x72, 0x61, 0x79, 0x57, 0x69, 0x74, 0x68, 0x4e, 0x65, 0x73, 0x74, 0x65, 0x64, 0x47, 0x72,
    0x6f, 0x75, 0x70, 0x41, 0x6e, 0x64, 0x41, 0x72, 0x72, 0x61, 0x79, 0x15, 0x04, 0x00, 0x15, 0x02,
    0x25, 0x02, 0x18, 0x09, 0x70, 0x72, 0x69, 0x6d, 0x69, 0x74, 0x69, 0x76, 0x65, 0x00, 0x35, 0x04,
    0x18, 0x09, 0x6d, 0x79, 0x43, 0x6f, 0x6d, 0x70, 0x6c, 0x65, 0x78, 0x15, 0x04, 0x00, 0x15, 0x02,
    0x25, 0x02, 0x18, 0x02, 0x69, 0x64, 0x00, 0x35, 0x04, 0x18, 0x0f, 0x72, 0x65, 0x70, 0x65, 0x61,
    0x74, 0x65, 0x64, 0x4d, 0x65, 0x73, 0x73, 0x61, 0x67, 0x65, 0x15, 0x02, 0x00, 0x15, 0x02, 0x25,
    0x02, 0x18, 0x06, 0x73, 0x6f, 0x6d, 0x65, 0x49, 0x64, 0x00, 0x16, 0x06, 0x19, 0x1c, 0x19, 0x3c,
    0x26, 0x08, 0x1c, 0x15, 0x02, 0x19, 0x35, 0x08, 0x06, 0x00, 0x19, 0x18, 0x09, 0x70, 0x72, 0x69,
    0x6d, 0x69, 0x74, 0x69, 0x76, 0x65, 0x15, 0x00, 0x16, 0x06, 0x16, 0x46, 0x16, 0x46, 0x26, 0x08,
    0x00, 0x00, 0x26, 0x4e, 0x1c, 0x15, 0x02, 0x19, 0x25, 0x06, 0x00, 0x19, 0x28, 0x09, 0x6d, 0x79,
    0x43, 0x6f, 0x6d, 0x70, 0x6c, 0x65, 0x78, 0x02, 0x69, 0x64, 0x15, 0x00, 0x16, 0x06, 0x16, 0x54,
    0x16, 0x54, 0x26, 0x4e, 0x00, 0x00, 0x26, 0xa2, 0x01, 0x1c, 0x15, 0x02, 0x19, 0x25, 0x06, 0x00,
    0x19, 0x38, 0x09, 0x6d, 0x79, 0x43, 0x6f, 0x6d, 0x70, 0x6c, 0x65, 0x78, 0x0f, 0x72, 0x65, 0x70,
    0x65, 0x61, 0x74, 0x65, 0x64, 0x4d, 0x65, 0x73, 0x73, 0x61, 0x67, 0x65, 0x06, 0x73, 0x6f, 0x6d,
    0x65, 0x49, 0x64, 0x15, 0x00, 0x16, 0x06, 0x16, 0x56, 0x16, 0x56, 0x26, 0xa2, 0x01, 0x00, 0x00,
    0x16, 0xf0, 0x01, 0x16, 0x06, 0x00, 0x19, 0x2c, 0x18, 0x18, 0x70, 0x61, 0x72, 0x71, 0x75, 0x65,
    0x74, 0x2e, 0x70, 0x72, 0x6f, 0x74, 0x6f, 0x2e, 0x64, 0x65, 0x73, 0x63, 0x72, 0x69, 0x70, 0x74,
    0x6f, 0x72, 0x18, 0xf8, 0x01, 0x6e, 0x61, 0x6d, 0x65, 0x3a, 0x20, 0x22, 0x41, 0x72, 0x72, 0x61,
    0x79, 0x57, 0x69, 0x74, 0x68, 0x4e, 0x65, 0x73, 0x74, 0x65, 0x64, 0x47, 0x72, 0x6f, 0x75, 0x70,
    0x41, 0x6e, 0x64, 0x41, 0x72, 0x72, 0x61, 0x79, 0x22, 0x0a, 0x66, 0x69, 0x65, 0x6c, 0x64, 0x20,
    0x7b, 0x0a, 0x20, 0x20, 0x6e, 0x61, 0x6d, 0x65, 0x3a, 0x20, 0x22, 0x70, 0x72, 0x69, 0x6d, 0x69,
    0x74, 0x69, 0x76, 0x65, 0x22, 0x0a, 0x20, 0x20, 0x6e, 0x75, 0x6d, 0x62, 0x65, 0x72, 0x3a, 0x20,
    0x31, 0x0a, 0x20, 0x20, 0x6c, 0x61, 0x62, 0x65, 0x6c, 0x3a, 0x20, 0x4c, 0x41, 0x42, 0x45, 0x4c,
    0x5f, 0x4f, 0x50, 0x54, 0x49, 0x4f, 0x4e, 0x41, 0x4c, 0x0a, 0x20, 0x20, 0x74, 0x79, 0x70, 0x65,
    0x3a, 0x20, 0x54, 0x59, 0x50, 0x45, 0x5f, 0x49, 0x4e, 0x54, 0x33, 0x32, 0x0a, 0x7d, 0x0a, 0x66,
    0x69, 0x65, 0x6c, 0x64, 0x20, 0x7b, 0x0a, 0x20, 0x20, 0x6e, 0x61, 0x6d, 0x65, 0x3a, 0x20, 0x22,
    0x6d, 0x79, 0x43, 0x6f, 0x6d, 0x70, 0x6c, 0x65, 0x78, 0x22, 0x0a, 0x20, 0x20, 0x6e, 0x75, 0x6d,
    0x62, 0x65, 0x72, 0x3a, 0x20, 0x32, 0x0a, 0x20, 0x20, 0x6c, 0x61, 0x62, 0x65, 0x6c, 0x3a, 0x20,
    0x4c, 0x41, 0x42, 0x45, 0x4c, 0x5f, 0x52, 0x45, 0x50, 0x45, 0x41, 0x54, 0x45, 0x44, 0x0a, 0x20,
    0x20, 0x74, 0x79, 0x70, 0x65, 0x3a, 0x20, 0x54, 0x59, 0x50, 0x45, 0x5f, 0x4d, 0x45, 0x53, 0x53,
    0x41, 0x47, 0x45, 0x0a, 0x20, 0x20, 0x74, 0x79, 0x70, 0x65, 0x5f, 0x6e, 0x61, 0x6d, 0x65, 0x3a,
    0x20, 0x22, 0x2e, 0x54, 0x65, 0x73, 0x74, 0x50, 0x72, 0x6f, 0x74, 0x6f, 0x62, 0x75, 0x66, 0x2e,
    0x4d, 0x79, 0x43, 0x6f, 0x6d, 0x70, 0x6c, 0x65, 0x78, 0x22, 0x0a, 0x7d, 0x0a, 0x00, 0x18, 0x13,
    0x70, 0x61, 0x72, 0x71, 0x75, 0x65, 0x74, 0x2e, 0x70, 0x72, 0x6f, 0x74, 0x6f, 0x2e, 0x63, 0x6c,
    0x61, 0x73, 0x73, 0x18, 0x3c, 0x70, 0x61, 0x72, 0x71, 0x75, 0x65, 0x74, 0x2e, 0x70, 0x72, 0x6f,
    0x74, 0x6f, 0x2e, 0x74, 0x65, 0x73, 0x74, 0x2e, 0x54, 0x65, 0x73, 0x74, 0x50, 0x72, 0x6f, 0x74,
    0x6f, 0x62, 0x75, 0x66, 0x24, 0x41, 0x72, 0x72, 0x61, 0x79, 0x57, 0x69, 0x74, 0x68, 0x4e, 0x65,
    0x73, 0x74, 0x65, 0x64, 0x47, 0x72, 0x6f, 0x75, 0x70, 0x41, 0x6e, 0x64, 0x41, 0x72, 0x72, 0x61,
    0x79, 0x00, 0x18, 0x0a, 0x70, 0x61, 0x72, 0x71, 0x75, 0x65, 0x74, 0x2d, 0x6d, 0x72, 0x00, 0x83,
    0x02, 0x00, 0x00, 0x50, 0x41, 0x52, 0x31};

  auto read_opts = cudf::io::parquet_reader_options::builder(cudf::io::source_info{cudf::host_span{
    reinterpret_cast<std::byte const*>(nested_array_bytes.data()), nested_array_bytes.size()}});
  auto result    = cudf::io::read_parquet(read_opts);

  // 3 rows: (2, [{1, [{3}]}]), (5, [{4, [{6}]}]), (8, [{7, [{9}]}])
  auto const tv = result.tbl->view();
  ASSERT_EQ(tv.num_columns(), 2);
  EXPECT_EQ(tv.column(0).size(), 3);

  // Column 0: primitive int32 = [2, 5, 8]
  column_wrapper<int32_t> col0{2, 5, 8};

  // Column 1: list<struct<id:int32, repeatedMessage:list<struct<someId:int32>>>>
  auto const& outer_list = tv.column(1);
  ASSERT_EQ(outer_list.type().id(), cudf::type_id::LIST);
  auto const outer_child = outer_list.child(cudf::lists_column_view::child_column_index);
  ASSERT_EQ(outer_child.type().id(), cudf::type_id::STRUCT);
  ASSERT_EQ(outer_child.num_children(), 2);
  EXPECT_EQ(outer_child.child(0).type().id(), cudf::type_id::INT32);
  ASSERT_EQ(outer_child.child(1).type().id(), cudf::type_id::LIST);
  auto const inner_child = outer_child.child(1).child(cudf::lists_column_view::child_column_index);
  // Inner single-field group must be a STRUCT, not collapsed to a primitive (issue #22541).
  ASSERT_EQ(inner_child.type().id(), cudf::type_id::STRUCT);
  ASSERT_EQ(inner_child.num_children(), 1);
  EXPECT_EQ(inner_child.child(0).type().id(), cudf::type_id::INT32);

  column_wrapper<int32_t> inner_someid{3, 6, 9};
  auto inner_struct       = cudf::test::structs_column_wrapper{{inner_someid}};
  auto inner_list_offsets = cudf::test::fixed_width_column_wrapper<int32_t>{0, 1, 2, 3}.release();
  auto inner_list =
    cudf::make_lists_column(3,
                            std::move(inner_list_offsets),
                            inner_struct.release(),
                            0,
                            cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

  column_wrapper<int32_t> outer_id{1, 4, 7};
  std::vector<std::unique_ptr<cudf::column>> outer_struct_children;
  outer_struct_children.push_back(outer_id.release());
  outer_struct_children.push_back(std::move(inner_list));
  auto outer_struct_col = cudf::test::structs_column_wrapper{{std::move(outer_struct_children)}};

  auto outer_list_offsets = cudf::test::fixed_width_column_wrapper<int32_t>{0, 1, 2, 3}.release();
  auto outer_list_col =
    cudf::make_lists_column(3,
                            std::move(outer_list_offsets),
                            outer_struct_col.release(),
                            0,
                            cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

  // Testing for equivalence here because we only care about the outermost validity buffers.
  table_view expected{{col0, *outer_list_col}};
  CUDF_TEST_EXPECT_TABLES_EQUIVALENT(result.tbl->view(), expected);
}

TEST_F(ParquetReaderTest, DeltaSkipRowsWithNulls)
{
  using cudf::io::column_encoding;
  constexpr int num_rows = 10'000;
  constexpr auto seed    = 21337;

  std::mt19937 engine{seed};
  auto int32_list_nulls = make_parquet_list_col<int32_t>(engine, num_rows, 5, true);
  auto int32_list       = make_parquet_list_col<int32_t>(engine, num_rows, 5, false);
  auto int64_list_nulls = make_parquet_list_col<int64_t>(engine, num_rows, 5, true);
  auto int64_list       = make_parquet_list_col<int64_t>(engine, num_rows, 5, false);
  auto int16_list_nulls = make_parquet_list_col<int16_t>(engine, num_rows, 5, true);
  auto int16_list       = make_parquet_list_col<int16_t>(engine, num_rows, 5, false);
  auto int8_list_nulls  = make_parquet_list_col<int8_t>(engine, num_rows, 5, true);
  auto int8_list        = make_parquet_list_col<int8_t>(engine, num_rows, 5, false);

  auto str_list_nulls     = make_parquet_string_list_col(engine, num_rows, 5, 32, true);
  auto str_list           = make_parquet_string_list_col(engine, num_rows, 5, 32, false);
  auto big_str_list_nulls = make_parquet_string_list_col(engine, num_rows, 5, 256, true);
  auto big_str_list       = make_parquet_string_list_col(engine, num_rows, 5, 256, false);

  auto int32_data   = random_values<int32_t>(num_rows);
  auto int64_data   = random_values<int64_t>(num_rows);
  auto int16_data   = random_values<int16_t>(num_rows);
  auto int8_data    = random_values<int8_t>(num_rows);
  auto str_data     = string_values(engine, num_rows, 32);
  auto big_str_data = string_values(engine, num_rows, 256);

  auto const validity = random_validity(engine);
  auto const no_nulls = cudf::test::iterators::no_nulls();
  column_wrapper<int32_t> int32_nulls_col{int32_data.begin(), int32_data.end(), validity};
  column_wrapper<int32_t> int32_col{int32_data.begin(), int32_data.end(), no_nulls};
  column_wrapper<int64_t> int64_nulls_col{int64_data.begin(), int64_data.end(), validity};
  column_wrapper<int64_t> int64_col{int64_data.begin(), int64_data.end(), no_nulls};

  auto str_col = cudf::test::strings_column_wrapper(str_data.begin(), str_data.end(), no_nulls);
  auto str_col_nulls = cudf::purge_nonempty_nulls(
    cudf::test::strings_column_wrapper(str_data.begin(), str_data.end(), validity));
  auto big_str_col =
    cudf::test::strings_column_wrapper(big_str_data.begin(), big_str_data.end(), no_nulls);
  auto big_str_col_nulls = cudf::purge_nonempty_nulls(
    cudf::test::strings_column_wrapper(big_str_data.begin(), big_str_data.end(), validity));

  cudf::table_view tbl({int32_col,   int32_nulls_col,    *int32_list,   *int32_list_nulls,
                        int64_col,   int64_nulls_col,    *int64_list,   *int64_list_nulls,
                        *int16_list, *int16_list_nulls,  *int8_list,    *int8_list_nulls,
                        str_col,     *str_col_nulls,     *str_list,     *str_list_nulls,
                        big_str_col, *big_str_col_nulls, *big_str_list, *big_str_list_nulls,
                        str_col,     *str_col_nulls,     *str_list,     *str_list_nulls,
                        big_str_col, *big_str_col_nulls, *big_str_list, *big_str_list_nulls});

  auto const filepath = temp_env->get_temp_filepath("DeltaSkipRowsWithNulls.parquet");
  auto input_metadata = cudf::io::table_input_metadata{tbl};
  for (int i = 12; i <= 27; ++i) {
    auto const encoding =
      i <= 19 ? column_encoding::DELTA_LENGTH_BYTE_ARRAY : column_encoding::DELTA_BYTE_ARRAY;
    // The writer reads the encoding of a list column from its leaf
    if (tbl.column(i).type().id() == cudf::type_id::LIST) {
      input_metadata.column_metadata[i].child(1).set_encoding(encoding);
    } else {
      input_metadata.column_metadata[i].set_encoding(encoding);
    }
  }

  auto const out_opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, tbl)
      .metadata(input_metadata)
      .stats_level(cudf::io::statistics_freq::STATISTICS_COLUMN)
      .compression(cudf::io::compression_type::NONE)
      .dictionary_policy(cudf::io::dictionary_policy::NEVER)
      .max_page_size_rows(5'000)
      .write_v2_headers(true)
      .build();
  cudf::io::write_parquet(out_opts);

  cudf::io::parquet::FileMetaData footer;
  read_footer(cudf::io::datasource::create(filepath), &footer);
  for (int i = 12; i <= 27; ++i) {
    expect_column_encoding(footer,
                           i,
                           i <= 19 ? cudf::io::parquet::Encoding::DELTA_LENGTH_BYTE_ARRAY
                                   : cudf::io::parquet::Encoding::DELTA_BYTE_ARRAY);
  }

  // skip_rows / num_rows
  // clang-format off
  std::vector<std::pair<int, int>> params{
    // skip and then read rest of file
    {-1, -1}, {1, -1}, {2, -1}, {32, -1}, {33, -1}, {128, -1}, {1000, -1},
    // no skip but read fewer rows
    {0, 1}, {0, 2}, {0, 31}, {0, 32}, {0, 33}, {0, 128}, {0, 129}, {0, 130},
    // skip and truncate
    {1, 32}, {1, 33}, {32, 32}, {33, 139},
    // cross page boundaries
    {3'000, 5'000}
  };

  // clang-format on
  for (auto p : params) {
    cudf::io::parquet_reader_options read_args =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath});
    if (p.first >= 0) { read_args.set_skip_rows(p.first); }
    if (p.second >= 0) { read_args.set_num_rows(p.second); }
    auto result = cudf::io::read_parquet(read_args);

    p.first  = p.first < 0 ? 0 : p.first;
    p.second = p.second < 0 ? num_rows - p.first : p.second;
    std::vector<cudf::size_type> slice_indices{p.first, p.first + p.second};
    std::vector<cudf::table_view> expected = cudf::slice(tbl, slice_indices);

    CUDF_TEST_EXPECT_TABLES_EQUAL(result.tbl->view(), expected[0]);

    // Keep round trips for the full table, a single row, a slice just past a validity word,
    // a full delta block, a second block with one delta, and a slice from multiple source pages.
    if (p != std::pair{0, num_rows} && p != std::pair{0, 1} && p != std::pair{1, 33} &&
        p != std::pair{0, 129} && p != std::pair{0, 130} && p != std::pair{3'000, 5'000}) {
      continue;
    }
    std::vector<char> out_buffer;
    cudf::io::parquet_writer_options out_opts2 =
      cudf::io::parquet_writer_options::builder(cudf::io::sink_info{&out_buffer},
                                                result.tbl->view())
        .metadata(input_metadata)
        .stats_level(cudf::io::statistics_freq::STATISTICS_COLUMN)
        .compression(cudf::io::compression_type::NONE)
        .dictionary_policy(cudf::io::dictionary_policy::NEVER)
        .max_page_size_rows(5'000)
        .write_v2_headers(true);
    cudf::io::write_parquet(out_opts2);

    cudf::io::parquet_reader_options default_in_opts =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{
        cudf::host_span{reinterpret_cast<std::byte const*>(out_buffer.data()), out_buffer.size()}});
    auto const result2 = cudf::io::read_parquet(default_in_opts);

    CUDF_TEST_EXPECT_TABLES_EQUAL(result.tbl->view(), result2.tbl->view());
  }
}

TEST_F(ParquetReaderTest, DeltaBinaryBoundaryWordMerge)
{
  // Write two 33-row nullable DELTA_BINARY_PACKED pages so each page ends just past a
  // 32-bit validity-mask word. Reading the file back verifies that page-local validity
  // masks are merged into the output mask without shifting bits at word boundaries.
  using cudf::io::column_encoding;
  constexpr cudf::size_type page_rows = 33;
  constexpr cudf::size_type num_rows  = 2 * page_rows;

  auto const values = cuda::counting_iterator<int64_t>{0};
  auto const valids =
    cudf::detail::make_counting_transform_iterator(0, [](auto i) { return (i % 2) == 0; });
  cudf::test::fixed_width_column_wrapper<int64_t> col(values, values + num_rows, valids);
  cudf::table_view tbl({col});

  auto input_metadata = cudf::io::table_input_metadata{tbl};
  input_metadata.column_metadata[0].set_encoding(column_encoding::DELTA_BINARY_PACKED);

  auto const filepath = temp_env->get_temp_filepath("DeltaBinaryBoundaryWordMerge.parquet");
  auto const out_opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, tbl)
      .metadata(input_metadata)
      .compression(cudf::io::compression_type::NONE)
      .dictionary_policy(cudf::io::dictionary_policy::NEVER)
      .row_group_size_rows(num_rows)
      .max_page_size_rows(page_rows)
      .write_v2_headers(true)
      .build();
  cudf::io::write_parquet(out_opts);

  auto const in_opts =
    cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath}).build();
  auto const result = cudf::io::read_parquet(in_opts);
  auto const column = result.tbl->view().column(0);

  EXPECT_EQ(column.null_count(), 33);

  auto const host_column = cudf::test::to_host<int64_t>(column);
  auto const& null_mask  = host_column.second;
  ASSERT_EQ(null_mask.size(), 3);
  EXPECT_EQ(null_mask[0], cudf::bitmask_type{0x55555555});
  EXPECT_EQ(null_mask[1], cudf::bitmask_type{0x55555555});
  EXPECT_EQ(null_mask[2] & cudf::bitmask_type{0x3}, cudf::bitmask_type{0x1});
}

TEST_F(ParquetReaderTest, DeltaByteArraySkipAllValid)
{
  // test that the DELTA_BYTE_ARRAY decoder can handle the case where skip rows skips all valid
  // values in a page. see #15075
  constexpr int num_rows  = 500;
  constexpr int num_valid = 150;

  auto const ones = cuda::make_constant_iterator("one");

  auto valids = cudf::detail::make_counting_transform_iterator(
    0, [num_valid](auto i) { return i < num_valid; });
  auto const col      = cudf::test::strings_column_wrapper{ones, ones + num_rows, valids};
  auto const expected = table_view({col});

  auto input_metadata = cudf::io::table_input_metadata{expected};
  input_metadata.column_metadata[0].set_encoding(cudf::io::column_encoding::DELTA_BYTE_ARRAY);

  auto const filepath = temp_env->get_temp_filepath("DeltaByteArraySkipAllValid.parquet");
  cudf::io::parquet_writer_options out_opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, expected)
      .write_v2_headers(true)
      .metadata(input_metadata)
      .dictionary_policy(cudf::io::dictionary_policy::NEVER);
  cudf::io::write_parquet(out_opts);

  cudf::io::parquet_reader_options in_opts =
    cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
      .skip_rows(num_valid + 1);
  auto result = cudf::io::read_parquet(in_opts);
  CUDF_TEST_EXPECT_TABLES_EQUAL(cudf::slice(expected, {num_valid + 1, num_rows}),
                                result.tbl->view());
}

TEST_F(ParquetReaderTest, DeltaByteArrayFirstValueOutsideRowBounds)
{
  // The read has no value of the page, whose first value comes right after it
  constexpr cudf::size_type num_rows = 3;
  auto const col      = cudf::test::strings_column_wrapper({"", "", "", "abc", "", "de"},
                                                           {false, false, false, true, false, true});
  auto const expected = table_view({col});
  cudf::io::table_input_metadata metadata(expected);
  metadata.column_metadata[0].set_encoding(cudf::io::column_encoding::DELTA_BYTE_ARRAY);

  for (auto const is_v2 : {false, true}) {
    for (auto const stats : {cudf::io::statistics_freq::STATISTICS_ROWGROUP,
                             cudf::io::statistics_freq::STATISTICS_COLUMN}) {
      std::vector<char> buffer;
      cudf::io::write_parquet(
        cudf::io::parquet_writer_options::builder(cudf::io::sink_info{&buffer}, expected)
          .metadata(metadata)
          .write_v2_headers(is_v2)
          .stats_level(stats)
          .build());
      auto const source = cudf::io::source_info{
        cudf::host_span{reinterpret_cast<std::byte const*>(buffer.data()), buffer.size()}};

      cudf::io::parquet::FileMetaData footer;
      read_footer(cudf::io::datasource::create(cudf::host_span{
                    reinterpret_cast<std::byte const*>(buffer.data()), buffer.size()}),
                  &footer);
      expect_column_encoding(footer, 0, cudf::io::parquet::Encoding::DELTA_BYTE_ARRAY);

      for (auto const* const nz_map : {"0", "1"}) {
        SCOPED_TRACE(std::string{is_v2 ? "V2" : "V1"} +
                     (stats == cudf::io::statistics_freq::STATISTICS_COLUMN ? ", page index" : "") +
                     ", nz map " + nz_map);
        tmp_env_var const env{nz_map_env_var, nz_map};
        auto const result = cudf::io::read_parquet(
          cudf::io::parquet_reader_options::builder(source).num_rows(num_rows).build());
        auto const result_col = result.tbl->view().column(0);
        EXPECT_FALSE(cudf::has_nonempty_nulls(result_col));
        CUDF_TEST_EXPECT_COLUMNS_EQUAL(cudf::slice(col, {0, num_rows})[0], result_col);
      }
    }
  }

  // A list leaf skips a long first string on another decode path
  auto const lists =
    cudf::test::lists_column_wrapper<cudf::string_view>{{std::string(300, 'a')}, {"b"}, {"c", "d"}};
  auto const expected_lists = table_view({lists});
  cudf::io::table_input_metadata lists_metadata(expected_lists);
  lists_metadata.column_metadata[0].child(1).set_encoding(
    cudf::io::column_encoding::DELTA_BYTE_ARRAY);
  std::vector<char> buffer;
  cudf::io::write_parquet(
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{&buffer}, expected_lists)
      .metadata(lists_metadata)
      .build());
  cudf::io::parquet::FileMetaData footer;
  read_footer(cudf::io::datasource::create(
                cudf::host_span{reinterpret_cast<std::byte const*>(buffer.data()), buffer.size()}),
              &footer);
  expect_column_encoding(footer, 0, cudf::io::parquet::Encoding::DELTA_BYTE_ARRAY);
  auto const result =
    cudf::io::read_parquet(cudf::io::parquet_reader_options::builder(
                             cudf::io::source_info{cudf::host_span{
                               reinterpret_cast<std::byte const*>(buffer.data()), buffer.size()}})
                             .skip_rows(1)
                             .build());
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(cudf::slice(lists, {1, 3})[0], result.tbl->view().column(0));
}

TEST_F(ParquetReaderTest, DeltaByteArrayAllNull)
{
  // An all-null DELTA_BYTE_ARRAY column: the delta stream is empty while the page still carries a
  // full run of definition levels, so every output position is a null the decoder has to fill
  // without consuming a value. Nothing else covers this -- DeltaSkipRowsWithNulls and
  // DeltaByteArraySkipAllValid both keep some values valid. 50% is included as an ordinary case to
  // check the all-null result is not an artefact of the fixture.
  //
  // Each is read twice: in full, and as a row range, the latter putting the pages on the
  // bounds-page path where skip_rows interacts with delta's prefix/suffix reconstruction (skipped
  // values still have to be decoded to carry the prefix seed forward).
  constexpr int num_rows = 40000;

  for (int null_percent : {50, 100}) {
    SCOPED_TRACE("null_percent = " + std::to_string(null_percent));
    auto const strings = cudf::detail::make_counting_transform_iterator(
      0, [](auto i) { return "string_value_" + std::to_string(i); });
    // Deterministic, and spread evenly so every page sees the same null density.
    auto const valids = cudf::detail::make_counting_transform_iterator(
      0, [null_percent](auto i) { return (i % 100) >= null_percent; });

    auto const col      = cudf::test::strings_column_wrapper{strings, strings + num_rows, valids};
    auto const expected = table_view({col});

    auto input_metadata = cudf::io::table_input_metadata{expected};
    input_metadata.column_metadata[0].set_encoding(cudf::io::column_encoding::DELTA_BYTE_ARRAY);

    std::vector<char> buffer;
    cudf::io::write_parquet(
      cudf::io::parquet_writer_options::builder(cudf::io::sink_info{&buffer}, expected)
        .write_v2_headers(true)
        .metadata(input_metadata)
        .dictionary_policy(cudf::io::dictionary_policy::NEVER)
        .build());

    auto const result =
      cudf::io::read_parquet(cudf::io::parquet_reader_options::builder(
                               cudf::io::source_info{cudf::host_span{
                                 reinterpret_cast<std::byte const*>(buffer.data()), buffer.size()}})
                               .build());
    CUDF_TEST_EXPECT_TABLES_EQUAL(expected, result.tbl->view());

    auto const trimmed =
      cudf::io::read_parquet(cudf::io::parquet_reader_options::builder(
                               cudf::io::source_info{cudf::host_span{
                                 reinterpret_cast<std::byte const*>(buffer.data()), buffer.size()}})
                               .skip_rows(1234)
                               .num_rows(5678)
                               .build());
    SCOPED_TRACE("row-range read");
    CUDF_TEST_EXPECT_TABLES_EQUAL(cudf::slice(expected, {1234, 1234 + 5678}), trimmed.tbl->view());
  }
}

namespace {
// read `buffer` trimmed to [skip, skip + n) and compare column 0 with the matching slice of
// `expected`
void delta_byte_array_nested_skip_check(std::vector<char> const& buffer,
                                        cudf::table_view const& expected,
                                        cudf::size_type skip,
                                        cudf::size_type n)
{
  auto const result =
    cudf::io::read_parquet(cudf::io::parquet_reader_options::builder(
                             cudf::io::source_info{cudf::host_span{
                               reinterpret_cast<std::byte const*>(buffer.data()), buffer.size()}})
                             .skip_rows(skip)
                             .num_rows(n)
                             .build());
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result.tbl->view().column(0),
                                      cudf::slice(expected, {skip, skip + n}).front().column(0));
}
}  // namespace

TEST_F(ParquetReaderTest, DeltaByteArrayStructSkipRows)
{
  // STRUCT<STRING> whose string field is DELTA_BYTE_ARRAY encoded. A struct adds a definition level
  // (the field is nullable here) but no repetition, so leading skips stage the skipped strings
  // through the in-loop temp_string_buf and carry the prefix seed across rounds -- the flat-column
  // path, but exercised under a nested schema with nulls.
  constexpr cudf::size_type num_rows = 400;
  auto const strings                 = delta_test_strings(num_rows, true);
  auto const str_valids =
    cudf::detail::make_counting_transform_iterator(0, [](auto i) { return i % 5 != 0; });

  std::vector<std::unique_ptr<cudf::column>> children;
  children.push_back(cudf::purge_nonempty_nulls(
    cudf::test::strings_column_wrapper(strings.begin(), strings.end(), str_valids)));
  auto const struct_col = cudf::make_structs_column(
    num_rows, std::move(children), 0, cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
  auto const expected = cudf::table_view({struct_col->view()});

  cudf::io::table_input_metadata md(expected);
  md.column_metadata[0].set_name("s");
  md.column_metadata[0].child(0).set_name("str").set_encoding(
    cudf::io::column_encoding::DELTA_BYTE_ARRAY);

  std::vector<char> buffer;
  cudf::io::write_parquet(
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{&buffer}, expected)
      .dictionary_policy(cudf::io::dictionary_policy::NEVER)
      .write_v2_headers(true)
      .metadata(std::move(md))
      .build());

  for (auto const& [skip, n] : std::vector<std::pair<cudf::size_type, cudf::size_type>>{
         {0, num_rows}, {40, num_rows - 40}, {100, 200}, {160, 33}}) {
    delta_byte_array_nested_skip_check(buffer, expected, skip, n);
  }
}

TEST_F(ParquetReaderTest, DeltaByteArrayMapSkipRows)
{
  // MAP<STRING, STRING> is physically LIST<STRUCT<key, value>>, so both string leaves decode under
  // repetition. A leading skip resumes each DELTA_BYTE_ARRAY leaf mid-page via
  // delta_byte_array_decoder::skip, which stages the skipped strings through temp_string_buf and
  // carries the prefix seed across rounds. Varying map sizes (including empties) exercise the
  // definition levels.
  constexpr cudf::size_type num_rows = 250;
  uint64_t seed                      = 601;
  std::vector<cudf::size_type> offsets{0};
  for (cudf::size_type i = 0; i < num_rows; i++) {
    auto const sz = (delta_test_rand(seed) % 6 == 0)
                      ? 0
                      : 1 + static_cast<cudf::size_type>(delta_test_rand(seed) % 6);
    offsets.push_back(offsets.back() + sz);
  }
  auto const n_leaf = static_cast<int>(offsets.back());
  auto const keys   = delta_test_strings(n_leaf, true, 602);
  auto const vals   = delta_test_strings(n_leaf, true, 603);

  auto keys_col   = cudf::test::strings_column_wrapper(keys.begin(), keys.end());
  auto vals_col   = cudf::test::strings_column_wrapper(vals.begin(), vals.end());
  auto struct_col = cudf::test::structs_column_wrapper({keys_col, vals_col}).release();
  auto offsets_col =
    cudf::test::fixed_width_column_wrapper<int32_t>(offsets.begin(), offsets.end());
  auto const map_col =
    cudf::make_lists_column(num_rows,
                            offsets_col.release(),
                            std::move(struct_col),
                            0,
                            cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
  auto const expected = cudf::table_view({map_col->view()});

  cudf::io::table_input_metadata md(expected);
  md.column_metadata[0].set_name("m");
  md.column_metadata[0].set_list_column_as_map();
  md.column_metadata[0].child(1).child(0).set_name("key").set_encoding(
    cudf::io::column_encoding::DELTA_BYTE_ARRAY);
  md.column_metadata[0].child(1).child(1).set_name("value").set_encoding(
    cudf::io::column_encoding::DELTA_BYTE_ARRAY);

  std::vector<char> buffer;
  cudf::io::write_parquet(
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{&buffer}, expected)
      .dictionary_policy(cudf::io::dictionary_policy::NEVER)
      .write_v2_headers(true)
      .metadata(std::move(md))
      .build());

  for (auto const& [skip, n] : std::vector<std::pair<cudf::size_type, cudf::size_type>>{
         {0, num_rows}, {40, num_rows - 40}, {70, 100}, {130, 40}}) {
    delta_byte_array_nested_skip_check(buffer, expected, skip, n);
  }
}

// test that using page stats is working for full reads and various skip rows
TEST_F(ParquetReaderTest, StringsWithPageStats)
{
  constexpr int num_rows = 10'000;
  constexpr auto seed    = 21337;

  std::mt19937 engine{seed};
  auto int32_list_nulls = make_parquet_list_col<int32_t>(engine, num_rows, 5, true);
  auto int32_list       = make_parquet_list_col<int32_t>(engine, num_rows, 5, false);
  auto int64_list_nulls = make_parquet_list_col<int64_t>(engine, num_rows, 5, true);
  auto int64_list       = make_parquet_list_col<int64_t>(engine, num_rows, 5, false);
  auto int16_list_nulls = make_parquet_list_col<int16_t>(engine, num_rows, 5, true);
  auto int16_list       = make_parquet_list_col<int16_t>(engine, num_rows, 5, false);
  auto int8_list_nulls  = make_parquet_list_col<int8_t>(engine, num_rows, 5, true);
  auto int8_list        = make_parquet_list_col<int8_t>(engine, num_rows, 5, false);

  auto str_list_nulls     = make_parquet_string_list_col(engine, num_rows, 5, 32, true);
  auto str_list           = make_parquet_string_list_col(engine, num_rows, 5, 32, false);
  auto big_str_list_nulls = make_parquet_string_list_col(engine, num_rows, 5, 256, true);
  auto big_str_list       = make_parquet_string_list_col(engine, num_rows, 5, 256, false);

  auto int32_data   = random_values<int32_t>(num_rows);
  auto int64_data   = random_values<int64_t>(num_rows);
  auto int16_data   = random_values<int16_t>(num_rows);
  auto int8_data    = random_values<int8_t>(num_rows);
  auto str_data     = string_values(engine, num_rows, 32);
  auto big_str_data = string_values(engine, num_rows, 256);

  auto const validity = random_validity(engine);
  auto const no_nulls = cudf::test::iterators::no_nulls();
  column_wrapper<int32_t> int32_nulls_col{int32_data.begin(), int32_data.end(), validity};
  column_wrapper<int32_t> int32_col{int32_data.begin(), int32_data.end(), no_nulls};
  column_wrapper<int64_t> int64_nulls_col{int64_data.begin(), int64_data.end(), validity};
  column_wrapper<int64_t> int64_col{int64_data.begin(), int64_data.end(), no_nulls};

  auto str_col = cudf::test::strings_column_wrapper(str_data.begin(), str_data.end(), no_nulls);
  auto str_col_nulls = cudf::purge_nonempty_nulls(
    cudf::test::strings_column_wrapper(str_data.begin(), str_data.end(), validity));
  auto big_str_col =
    cudf::test::strings_column_wrapper(big_str_data.begin(), big_str_data.end(), no_nulls);
  auto big_str_col_nulls = cudf::purge_nonempty_nulls(
    cudf::test::strings_column_wrapper(big_str_data.begin(), big_str_data.end(), validity));

  cudf::table_view tbl({int32_col,   int32_nulls_col,    *int32_list,   *int32_list_nulls,
                        int64_col,   int64_nulls_col,    *int64_list,   *int64_list_nulls,
                        *int16_list, *int16_list_nulls,  *int8_list,    *int8_list_nulls,
                        str_col,     *str_col_nulls,     *str_list,     *str_list_nulls,
                        big_str_col, *big_str_col_nulls, *big_str_list, *big_str_list_nulls});

  auto const filepath = temp_env->get_temp_filepath("StringsWithPageStats.parquet");
  auto const out_opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, tbl)
      .stats_level(cudf::io::statistics_freq::STATISTICS_COLUMN)
      .max_page_size_rows(5'000)
      .build();
  cudf::io::write_parquet(out_opts);

  // skip_rows / num_rows
  // clang-format off
  std::vector<std::pair<int, int>> params{
    // skip and then read rest of file
    {-1, -1}, {1, -1}, {2, -1}, {32, -1}, {33, -1}, {128, -1}, {1'000, -1},
    // no skip but truncate
    {0, 1'000}, {0, 6'000},
    // cross page boundaries
    {3'000, 5'000}
  };

  // clang-format on
  for (auto p : params) {
    cudf::io::parquet_reader_options read_args =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath});
    if (p.first >= 0) { read_args.set_skip_rows(p.first); }
    if (p.second >= 0) { read_args.set_num_rows(p.second); }
    auto result = cudf::io::read_parquet(read_args);

    p.first  = p.first < 0 ? 0 : p.first;
    p.second = p.second < 0 ? num_rows - p.first : p.second;
    std::vector<cudf::size_type> slice_indices{p.first, p.first + p.second};
    std::vector<cudf::table_view> expected = cudf::slice(tbl, slice_indices);

    CUDF_TEST_EXPECT_TABLES_EQUAL(result.tbl->view(), expected[0]);
  }
}

TEST_F(ParquetReaderTest, NumRowsPerSource)
{
  int constexpr num_rows          = 10'723;  // A prime number
  int constexpr rows_in_row_group = 500;

  // Table with single col of random int64 values
  auto const int64_data = random_values<int64_t>(num_rows);
  column_wrapper<int64_t> const int64_col{
    int64_data.begin(), int64_data.end(), cudf::test::iterators::no_nulls()};
  cudf::table_view const expected({int64_col});

  // Write to Parquet
  auto const filepath = temp_env->get_temp_filepath("NumRowsPerSource.parquet");
  auto const out_opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, expected)
      .row_group_size_rows(rows_in_row_group)
      .build();
  cudf::io::write_parquet(out_opts);

  // Read single data source entirely
  {
    auto const in_opts =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath}).build();
    auto const result = cudf::io::read_parquet(in_opts);

    CUDF_TEST_EXPECT_TABLES_EQUAL(expected, result.tbl->view());
    EXPECT_EQ(result.metadata.num_rows_per_source.size(), 1);
    EXPECT_EQ(result.metadata.num_rows_per_source[0], num_rows);
  }

  // Read rows_to_read rows skipping rows_to_skip from single data source
  {
    auto constexpr rows_to_skip = 557;  // a prime number != rows_in_row_group
    auto constexpr rows_to_read = 7'232;
    auto const in_opts = cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
                           .skip_rows(rows_to_skip)
                           .num_rows(rows_to_read)
                           .build();
    auto const result = cudf::io::read_parquet(in_opts);
    column_wrapper<int64_t> int64_col_selected{int64_data.begin() + rows_to_skip,
                                               int64_data.begin() + rows_to_skip + rows_to_read,
                                               cudf::test::iterators::no_nulls()};

    cudf::table_view const expected_selected({int64_col_selected});

    CUDF_TEST_EXPECT_TABLES_EQUAL(expected_selected, result.tbl->view());
    EXPECT_EQ(result.metadata.num_rows_per_source.size(), 1);
    EXPECT_EQ(result.metadata.num_rows_per_source[0], rows_to_read);
  }

  // Filtered read from single data source
  {
    auto constexpr max_value = 100;
    auto literal_value       = cudf::numeric_scalar<int64_t>{max_value};
    auto literal             = cudf::ast::literal{literal_value};
    auto col_ref             = cudf::ast::column_reference(0);
    auto filter_expression =
      cudf::ast::operation(cudf::ast::ast_operator::LESS_EQUAL, col_ref, literal);

    auto const in_opts = cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
                           .filter(filter_expression)
                           .build();

    std::vector<int64_t> int64_data_filtered;
    int64_data_filtered.reserve(num_rows);
    std::copy_if(
      int64_data.begin(), int64_data.end(), std::back_inserter(int64_data_filtered), [=](auto val) {
        return val <= max_value;
      });
    column_wrapper<int64_t> int64_col_filtered{
      int64_data_filtered.begin(), int64_data_filtered.end(), cudf::test::iterators::no_nulls()};

    cudf::table_view expected_filtered({int64_col_filtered});

    auto const result = cudf::io::read_parquet(in_opts);

    CUDF_TEST_EXPECT_TABLES_EQUAL(expected_filtered, result.tbl->view());
    EXPECT_EQ(result.metadata.num_rows_per_source.size(), 0);
  }

  // Read two data sources skipping the first entire file completely
  {
    auto constexpr rows_to_skip = 15'723;
    auto constexpr nsources     = 2;
    std::vector<std::string> const datasources(nsources, filepath);

    auto const in_opts =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{datasources})
        .skip_rows(rows_to_skip)
        .build();

    auto const result = cudf::io::read_parquet(in_opts);

    column_wrapper<int64_t> int64_col_selected{int64_data.begin() + rows_to_skip - num_rows,
                                               int64_data.end(),
                                               cudf::test::iterators::no_nulls()};

    cudf::table_view const expected_selected({int64_col_selected});

    CUDF_TEST_EXPECT_TABLES_EQUAL(expected_selected, result.tbl->view());
    EXPECT_EQ(result.metadata.num_rows_per_source.size(), 2);
    EXPECT_EQ(result.metadata.num_rows_per_source[0], 0);
    EXPECT_EQ(result.metadata.num_rows_per_source[1], nsources * num_rows - rows_to_skip);
  }

  // Read ten data sources entirely
  {
    auto constexpr nsources = 10;
    std::vector<std::string> const datasources(nsources, filepath);

    auto const in_opts =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{datasources}).build();
    auto const result = cudf::io::read_parquet(in_opts);

    // Initialize expected_counts
    std::vector<size_t> const expected_counts(nsources, num_rows);

    EXPECT_EQ(result.metadata.num_rows_per_source.size(), nsources);
    EXPECT_TRUE(std::equal(expected_counts.cbegin(),
                           expected_counts.cend(),
                           result.metadata.num_rows_per_source.cbegin()));
  }

  // Read rows_to_read rows skipping rows_to_skip (> two sources) from ten data sources
  {
    auto constexpr rows_to_skip = 25'999;
    auto constexpr rows_to_read = 10'900;

    auto constexpr nsources = 10;
    std::vector<std::string> const datasources(nsources, filepath);

    auto const in_opts =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{datasources})
        .skip_rows(rows_to_skip)
        .num_rows(rows_to_read)
        .build();

    auto const result = cudf::io::read_parquet(in_opts);

    // Initialize expected_counts
    std::vector<size_t> expected_counts(nsources, num_rows);

    // Adjust expected_counts for rows_to_skip
    int64_t counter = 0;
    for (auto& nrows : expected_counts) {
      if (counter < rows_to_skip) {
        counter += nrows;
        nrows = (counter >= rows_to_skip) ? counter - rows_to_skip : 0;
      } else {
        break;
      }
    }

    // Reset the counter
    counter = 0;

    // Adjust expected_counts for rows_to_read
    for (auto& nrows : expected_counts) {
      if (counter < rows_to_read) {
        counter += nrows;
        nrows = (counter >= rows_to_read) ? rows_to_read - counter + nrows : nrows;
      } else if (counter > rows_to_read) {
        nrows = 0;
      }
    }

    EXPECT_EQ(result.metadata.num_rows_per_source.size(), nsources);
    EXPECT_TRUE(std::equal(expected_counts.cbegin(),
                           expected_counts.cend(),
                           result.metadata.num_rows_per_source.cbegin()));
  }
}

TEST_F(ParquetReaderTest, NumRowsPerSourceEmptyTable)
{
  auto const nsources = 10;

  column_wrapper<int64_t> const int64_empty_col{};
  cudf::table_view const expected_empty({int64_empty_col});

  // Write to Parquet
  auto const filepath_empty = temp_env->get_temp_filepath("NumRowsPerSourceEmpty.parquet");
  auto const out_opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath_empty}, expected_empty)
      .build();
  cudf::io::write_parquet(out_opts);

  // Read from Parquet
  std::vector<std::string> const datasources(nsources, filepath_empty);

  auto const in_opts =
    cudf::io::parquet_reader_options::builder(cudf::io::source_info{datasources}).build();
  auto const result = cudf::io::read_parquet(in_opts);

  // Initialize expected_counts
  std::vector<size_t> const expected_counts(nsources, 0);

  EXPECT_EQ(result.metadata.num_rows_per_source.size(), nsources);
  EXPECT_TRUE(std::equal(expected_counts.cbegin(),
                         expected_counts.cend(),
                         result.metadata.num_rows_per_source.cbegin()));
}

///////////////////
// metadata tests

// Test fixture for metadata tests
struct ParquetMetadataReaderTest : public cudf::test::BaseFixture {
  std::string print(cudf::io::parquet_column_schema schema, int depth = 0)
  {
    std::string child_str;
    for (auto const& child : schema.children()) {
      child_str += print(child, depth + 1);
    }
    return std::string(depth, ' ') + schema.name() + "\n" + child_str;
  }
};

static constexpr char const* parquet_metadata_size_hint_env_var =
  "LIBCUDF_PARQUET_METADATA_SIZE_HINT";

struct ParquetMetadataSizeHintTest : public ParquetReaderTest {};

TEST_F(ParquetMetadataSizeHintTest, ReadParquet)
{
  srand(31337);
  auto const expected = create_random_fixed_table<int>(2, 8, false);

  auto const filepath = temp_env->get_temp_filepath("MetadataSizeHint.parquet");
  cudf::io::parquet_writer_options write_opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, *expected);
  cudf::io::write_parquet(write_opts);

  auto const source        = cudf::io::datasource::create(filepath);
  auto const file_size     = source->size();
  auto constexpr ender_len = sizeof(cudf::io::parquet::file_ender_s);
  auto const ender_buffer  = source->host_read(file_size - ender_len, ender_len);
  auto const ender = reinterpret_cast<cudf::io::parquet::file_ender_s const*>(ender_buffer->data());
  auto const footer_len = static_cast<size_t>(ender->footer_len);

  auto const source_info = cudf::io::source_info{filepath};

  // Test cases:
  // - 0: disable speculative reads
  // - 9: smaller than typical footer metadata
  // - footer_len + 1: larger than the footer
  // - file_size + 1: larger than the entire file
  std::vector<size_t> const hints{0, 9, footer_len + 1, file_size + 1};
  for (auto const hint : hints) {
    tmp_env_var const env(parquet_metadata_size_hint_env_var, std::to_string(hint));
    auto const read_opts = cudf::io::parquet_reader_options::builder(source_info).build();
    auto const result    = cudf::io::read_parquet(read_opts);
    CUDF_TEST_EXPECT_TABLES_EQUAL(result.tbl->view(), expected->view());
  }
}

TEST_F(ParquetMetadataReaderTest, Basics)
{
  auto const num_rows = 1200;

  auto ints   = random_values<int>(num_rows);
  auto floats = random_values<float>(num_rows);
  column_wrapper<int> int_col(ints.begin(), ints.end());
  column_wrapper<float> float_col(floats.begin(), floats.end());

  table_view expected({int_col, float_col});

  auto filepath =
    write_parquet_temp_file(expected, "MetadataTest.parquet", {"int_col", "float_col"});

  auto const test_parquet_metadata = [&](int num_sources) {
    auto meta =
      read_parquet_metadata(cudf::io::source_info{std::vector<std::string>(num_sources, filepath)});
    EXPECT_EQ(meta.num_rows(), num_sources * num_rows);

    auto const column_chunk_metadata = meta.columnchunk_metadata();
    // Two leaf columns
    EXPECT_EQ(column_chunk_metadata.size(), 2);
    // Check if all leaf columns have the expected number of row groups
    EXPECT_EQ(column_chunk_metadata.at("int_col").size(), meta.num_rowgroups());
    EXPECT_EQ(column_chunk_metadata.at("float_col").size(), meta.num_rowgroups());

    EXPECT_EQ(meta.num_rowgroups_per_file().size(), num_sources);
    for (auto const& num_row_groups : meta.num_rowgroups_per_file()) {
      // Each source file has only one row group
      EXPECT_EQ(num_row_groups, 1);
    }

    std::string expected_schema = R"(schema
 int_col
 float_col
)";
    EXPECT_EQ(expected_schema, print(meta.schema().root()));
    EXPECT_EQ(meta.schema().root().name(), "schema");
    EXPECT_EQ(meta.schema().root().type(), cudf::io::parquet::Type::UNDEFINED);
    ASSERT_EQ(meta.schema().root().num_children(), 2);

    EXPECT_EQ(meta.schema().root().child(0).name(), "int_col");
    EXPECT_EQ(meta.schema().root().child(1).name(), "float_col");
  };

  // Test with single file
  test_parquet_metadata(1);
  // Test with multiple files
  test_parquet_metadata(3);
}

TEST_F(ParquetMetadataReaderTest, PreMaterializedMetadata)
{
  auto const num_rows = 1200;

  auto ints   = random_values<int>(num_rows);
  auto floats = random_values<float>(num_rows);
  column_wrapper<int> int_col(ints.begin(), ints.end());
  column_wrapper<float> float_col(floats.begin(), floats.end());

  table_view input_table({int_col, float_col});
  auto filepath = temp_env->get_temp_filepath("PreMaterializedMetadata.parquet");
  cudf::io::parquet_writer_options out_opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, input_table).build();
  cudf::io::write_parquet(out_opts);

  auto const test_parquet_metadata = [&](int num_sources) {
    auto const source_info = cudf::io::source_info{std::vector<std::string>(num_sources, filepath)};
    auto datasources       = cudf::io::make_datasources(source_info);
    auto metadatas         = cudf::io::read_parquet_footers(datasources);
    EXPECT_EQ(metadatas.size(), num_sources);
    auto const rows_in_metadatas =
      std::accumulate(metadatas.begin(), metadatas.end(), 0, [](auto acc, auto const& metadata) {
        return acc + metadata.num_rows;
      });
    EXPECT_EQ(rows_in_metadatas, num_sources * num_rows);

    auto const options = cudf::io::parquet_reader_options::builder(source_info).build();
    auto const read = cudf::io::read_parquet(std::move(datasources), std::move(metadatas), options);
    auto const expected = cudf::io::read_parquet(options);

    CUDF_TEST_EXPECT_TABLES_EQUAL(expected.tbl->view(), read.tbl->view());
  };

  // Test with single file
  test_parquet_metadata(1);
  // Test with multiple files
  test_parquet_metadata(3);
}

TEST_F(ParquetMetadataReaderTest, ReadParquetColumnChunkBounds)
{
  auto values = column_wrapper<int64_t>{1, 2, 3, 4};
  auto input  = table_view{{values}};

  cudf::io::table_input_metadata metadata(input);
  metadata.column_metadata[0].set_name("value");

  auto filepath = temp_env->get_temp_filepath("ReadParquetColumnChunkBounds.parquet");
  cudf::io::parquet_writer_options const out_opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, input)
      .metadata(std::move(metadata))
      .row_group_size_rows(2)
      .max_page_size_rows(2)
      .max_page_fragment_size(2)
      .stats_level(cudf::io::statistics_freq::STATISTICS_ROWGROUP);
  cudf::io::write_parquet(out_opts);

  auto datasources  = cudf::io::make_datasources(cudf::io::source_info{filepath});
  auto metadatas    = cudf::io::read_parquet_footers(datasources);
  auto column_names = std::vector<std::string>{"value"};
  auto bounds       = cudf::io::read_parquet_column_chunk_bounds(
    metadatas, column_names, cudf::get_default_stream(), cudf::get_current_device_resource_ref());

  ASSERT_EQ(bounds->num_columns(), 4);

  auto expected_file_indices = column_wrapper<cudf::size_type>{0, 0};
  auto expected_rg_indices   = column_wrapper<cudf::size_type>{0, 1};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected_file_indices, bounds->view().column(0));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected_rg_indices, bounds->view().column(1));

  auto const all_valid = cudf::test::iterators::no_nulls();
  auto expected_min    = column_wrapper<int64_t>({1, 3}, all_valid);
  auto expected_max    = column_wrapper<int64_t>({2, 4}, all_valid);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected_min, bounds->view().column(2));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected_max, bounds->view().column(3));
}

TEST_F(ParquetMetadataReaderTest, ReadParquetColumnChunkBoundsEmptyMetadata)
{
  auto column_names = std::vector<std::string>{"value"};
  auto metadatas    = std::vector<cudf::io::parquet::FileMetaData>{};
  EXPECT_THROW(cudf::io::read_parquet_column_chunk_bounds(metadatas, column_names),
               std::invalid_argument);
}

TEST_F(ParquetMetadataReaderTest, Nested)
{
  auto const num_rows       = 1200;
  auto const lists_per_row  = 4;
  auto const num_child_rows = num_rows * lists_per_row;

  auto keys = random_values<int>(num_child_rows);
  auto vals = random_values<float>(num_child_rows);
  column_wrapper<int> keys_col(keys.begin(), keys.end());
  column_wrapper<float> vals_col(vals.begin(), vals.end());
  auto s_col = cudf::test::structs_column_wrapper({keys_col, vals_col}).release();

  std::vector<int> row_offsets(num_rows + 1);
  for (int idx = 0; idx < num_rows + 1; ++idx) {
    row_offsets[idx] = idx * lists_per_row;
  }
  column_wrapper<int> offsets(row_offsets.begin(), row_offsets.end());

  auto list_col = cudf::make_lists_column(num_rows,
                                          offsets.release(),
                                          std::move(s_col),
                                          0,
                                          cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

  table_view expected({*list_col, *list_col});

  cudf::io::table_input_metadata expected_metadata(expected);
  expected_metadata.column_metadata[0].set_name("maps");
  expected_metadata.column_metadata[0].set_list_column_as_map();
  expected_metadata.column_metadata[1].set_name("lists");
  expected_metadata.column_metadata[1].child(1).child(0).set_name("int_field");
  expected_metadata.column_metadata[1].child(1).child(1).set_name("float_field");

  auto filepath = temp_env->get_temp_filepath("MetadataTest.parquet");
  cudf::io::parquet_writer_options out_opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, expected)
      .metadata(std::move(expected_metadata));
  cudf::io::write_parquet(out_opts);

  auto meta = read_parquet_metadata(cudf::io::source_info{filepath});
  EXPECT_EQ(meta.num_rows(), num_rows);

  auto const column_chunk_metadata = meta.columnchunk_metadata();
  // Four leaf columns
  EXPECT_EQ(column_chunk_metadata.size(), 4);
  // Check if all leaf columns are present
  EXPECT_TRUE(column_chunk_metadata.find("maps.key_value.key") != column_chunk_metadata.end());
  EXPECT_TRUE(column_chunk_metadata.find("maps.key_value.value") != column_chunk_metadata.end());
  EXPECT_TRUE(column_chunk_metadata.find("lists.list.element.int_field") !=
              column_chunk_metadata.end());
  EXPECT_TRUE(column_chunk_metadata.find("lists.list.element.float_field") !=
              column_chunk_metadata.end());

  EXPECT_EQ(meta.num_rowgroups_per_file().size(), 1);
  EXPECT_EQ(meta.num_rowgroups_per_file()[0], meta.num_rowgroups());

  std::string expected_schema = R"(schema
 maps
  key_value
   key
   value
 lists
  list
   element
    int_field
    float_field
)";
  EXPECT_EQ(expected_schema, print(meta.schema().root()));

  EXPECT_EQ(meta.schema().root().name(), "schema");
  EXPECT_EQ(meta.schema().root().type(),
            cudf::io::parquet::Type::UNDEFINED);  // struct
  ASSERT_EQ(meta.schema().root().num_children(), 2);

  auto const& out_map_col = meta.schema().root().child(0);
  EXPECT_EQ(out_map_col.name(), "maps");
  EXPECT_EQ(out_map_col.type(), cudf::io::parquet::Type::UNDEFINED);  // map

  ASSERT_EQ(out_map_col.num_children(), 1);
  EXPECT_EQ(out_map_col.child(0).name(), "key_value");  // key_value (named in parquet writer)
  ASSERT_EQ(out_map_col.child(0).num_children(), 2);
  EXPECT_EQ(out_map_col.child(0).child(0).name(), "key");    // key (named in parquet writer)
  EXPECT_EQ(out_map_col.child(0).child(1).name(), "value");  // value (named in parquet writer)
  EXPECT_EQ(out_map_col.child(0).child(0).type(), cudf::io::parquet::Type::INT32);  // int
  EXPECT_EQ(out_map_col.child(0).child(1).type(),
            cudf::io::parquet::Type::FLOAT);  // float

  auto const& out_list_col = meta.schema().root().child(1);
  EXPECT_EQ(out_list_col.name(), "lists");
  EXPECT_EQ(out_list_col.type(), cudf::io::parquet::Type::UNDEFINED);  // list
  // TODO repetition type?
  ASSERT_EQ(out_list_col.num_children(), 1);
  EXPECT_EQ(out_list_col.child(0).name(), "list");  // list (named in parquet writer)
  ASSERT_EQ(out_list_col.child(0).num_children(), 1);

  auto const& out_list_struct_col = out_list_col.child(0).child(0);
  EXPECT_EQ(out_list_struct_col.name(), "element");  // elements (named in parquet writer)
  EXPECT_EQ(out_list_struct_col.type(),
            cudf::io::parquet::Type::UNDEFINED);  // struct
  ASSERT_EQ(out_list_struct_col.num_children(), 2);

  auto const& out_int_col = out_list_struct_col.child(0);
  EXPECT_EQ(out_int_col.name(), "int_field");
  EXPECT_EQ(out_int_col.type(), cudf::io::parquet::Type::INT32);

  auto const& out_float_col = out_list_struct_col.child(1);
  EXPECT_EQ(out_float_col.name(), "float_field");
  EXPECT_EQ(out_float_col.type(), cudf::io::parquet::Type::FLOAT);
}
TEST_F(ParquetMetadataReaderTest, CudfTypes)
{
  auto const num_rows = 4;

  auto ints    = random_values<int32_t>(num_rows);
  auto longs   = random_values<int64_t>(num_rows);
  auto floats  = random_values<float>(num_rows);
  auto doubles = random_values<double>(num_rows);
  column_wrapper<int32_t> int_col(ints.begin(), ints.end());
  column_wrapper<int64_t> long_col(longs.begin(), longs.end());
  column_wrapper<float> float_col(floats.begin(), floats.end());
  column_wrapper<double> double_col(doubles.begin(), doubles.end());

  auto list_ints = random_values<int32_t>(num_rows * 2);
  auto list_col =
    cudf::test::lists_column_wrapper<int32_t, int32_t>{{list_ints[0], list_ints[1]},
                                                       {list_ints[2], list_ints[3], list_ints[4]},
                                                       {list_ints[5]},
                                                       {list_ints[6], list_ints[7]}};

  auto struct_ints   = random_values<int32_t>(4);
  auto struct_floats = random_values<float>(4);
  column_wrapper<int32_t> struct_int_col(struct_ints.begin(), struct_ints.end());
  column_wrapper<float> struct_float_col(struct_floats.begin(), struct_floats.end());
  auto struct_col = cudf::test::structs_column_wrapper{{struct_int_col, struct_float_col}};

  table_view expected({int_col, long_col, float_col, double_col, list_col, struct_col});

  cudf::io::table_input_metadata expected_metadata(expected);
  expected_metadata.column_metadata[0].set_name("int_col");
  expected_metadata.column_metadata[1].set_name("long_col");
  expected_metadata.column_metadata[2].set_name("float_col");
  expected_metadata.column_metadata[3].set_name("double_col");
  expected_metadata.column_metadata[4].set_name("list_col");
  expected_metadata.column_metadata[5].set_name("struct_col");
  expected_metadata.column_metadata[5].child(0).set_name("struct_int");
  expected_metadata.column_metadata[5].child(1).set_name("struct_float");

  auto filepath = temp_env->get_temp_filepath("MetadataTestCudfTypes.parquet");
  cudf::io::parquet_writer_options out_opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, expected)
      .metadata(std::move(expected_metadata));
  cudf::io::write_parquet(out_opts);

  auto meta               = read_parquet_metadata(cudf::io::source_info{filepath});
  auto const& schema_root = meta.schema().root();

  ASSERT_EQ(schema_root.num_children(), 6);

  EXPECT_EQ(schema_root.child(0).name(), "int_col");
  EXPECT_EQ(schema_root.child(0).cudf_type().id(), cudf::type_id::INT32);

  EXPECT_EQ(schema_root.child(1).name(), "long_col");
  EXPECT_EQ(schema_root.child(1).cudf_type().id(), cudf::type_id::INT64);

  EXPECT_EQ(schema_root.child(2).name(), "float_col");
  EXPECT_EQ(schema_root.child(2).cudf_type().id(), cudf::type_id::FLOAT32);

  EXPECT_EQ(schema_root.child(3).name(), "double_col");
  EXPECT_EQ(schema_root.child(3).cudf_type().id(), cudf::type_id::FLOAT64);

  EXPECT_EQ(schema_root.child(4).name(), "list_col");
  EXPECT_EQ(schema_root.child(4).cudf_type().id(), cudf::type_id::LIST);
  ASSERT_EQ(schema_root.child(4).num_children(), 1);
  EXPECT_EQ(schema_root.child(4).child(0).name(), "list");
  EXPECT_EQ(schema_root.child(4).child(0).cudf_type().id(), cudf::type_id::EMPTY);
  ASSERT_EQ(schema_root.child(4).child(0).num_children(), 1);
  EXPECT_EQ(schema_root.child(4).child(0).child(0).cudf_type().id(), cudf::type_id::INT32);

  EXPECT_EQ(schema_root.child(5).name(), "struct_col");
  EXPECT_EQ(schema_root.child(5).cudf_type().id(), cudf::type_id::STRUCT);
  ASSERT_EQ(schema_root.child(5).num_children(), 2);
  EXPECT_EQ(schema_root.child(5).child(0).name(), "struct_int");
  EXPECT_EQ(schema_root.child(5).child(0).cudf_type().id(), cudf::type_id::INT32);
  EXPECT_EQ(schema_root.child(5).child(1).name(), "struct_float");
  EXPECT_EQ(schema_root.child(5).child(1).cudf_type().id(), cudf::type_id::FLOAT32);
}

///////////////////////
// reader source tests

template <typename T>
struct ParquetReaderSourceTest : public ParquetReaderTest {};

TYPED_TEST_SUITE(ParquetReaderSourceTest, ByteLikeTypes);

TYPED_TEST(ParquetReaderSourceTest, BufferSourceTypes)
{
  using T = TypeParam;

  srand(31337);
  auto table = create_random_fixed_table<int>(5, 5, true);

  std::vector<char> out_buffer;
  cudf::io::parquet_writer_options out_opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info(&out_buffer), *table);
  cudf::io::write_parquet(out_opts);

  {
    cudf::io::parquet_reader_options in_opts =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info(
        cudf::host_span<T>(reinterpret_cast<T*>(out_buffer.data()), out_buffer.size())));
    auto const result = cudf::io::read_parquet(in_opts);

    CUDF_TEST_EXPECT_TABLES_EQUAL(*table, result.tbl->view());
  }

  {
    cudf::io::parquet_reader_options in_opts =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info(cudf::host_span<T const>(
        reinterpret_cast<T const*>(out_buffer.data()), out_buffer.size())));
    auto const result = cudf::io::read_parquet(in_opts);

    CUDF_TEST_EXPECT_TABLES_EQUAL(*table, result.tbl->view());
  }
}

TYPED_TEST(ParquetReaderSourceTest, BufferSourceArrayTypes)
{
  using T = TypeParam;

  srand(31337);
  auto table = create_random_fixed_table<int>(5, 5, true);

  std::vector<char> out_buffer;
  cudf::io::parquet_writer_options out_opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info(&out_buffer), *table);
  cudf::io::write_parquet(out_opts);

  auto full_table = cudf::concatenate(std::vector<table_view>({*table, *table}));

  {
    auto spans = std::vector<cudf::host_span<T>>{
      cudf::host_span<T>(reinterpret_cast<T*>(out_buffer.data()), out_buffer.size()),
      cudf::host_span<T>(reinterpret_cast<T*>(out_buffer.data()), out_buffer.size())};
    cudf::io::parquet_reader_options in_opts = cudf::io::parquet_reader_options::builder(
      cudf::io::source_info(cudf::host_span<cudf::host_span<T>>(spans.data(), spans.size())));
    auto const result = cudf::io::read_parquet(in_opts);

    CUDF_TEST_EXPECT_TABLES_EQUAL(*full_table, result.tbl->view());
  }

  {
    auto spans = std::vector<cudf::host_span<T const>>{
      cudf::host_span<T const>(reinterpret_cast<T const*>(out_buffer.data()), out_buffer.size()),
      cudf::host_span<T const>(reinterpret_cast<T const*>(out_buffer.data()), out_buffer.size())};
    cudf::io::parquet_reader_options in_opts = cudf::io::parquet_reader_options::builder(
      cudf::io::source_info(cudf::host_span<cudf::host_span<T const>>(spans.data(), spans.size())));
    auto const result = cudf::io::read_parquet(in_opts);

    CUDF_TEST_EXPECT_TABLES_EQUAL(*full_table, result.tbl->view());
  }
}

//////////////////////////////
// predicate pushdown tests

template <typename T, bool use_jit>
void filter_typed_test()
{
  auto const [src, filepath] = create_parquet_typed_with_stats<T>("FilterTyped.parquet");
  auto const written_table   = src.view();
  auto const col_name_0      = cudf::ast::column_name_reference("col0");
  auto const col_ref_0       = cudf::ast::column_reference(0);

  auto const test_predicate_pushdown = [&](cudf::ast::operation const& filter_expression,
                                           cudf::ast::operation const& ref_filter,
                                           cudf::size_type expected_total_row_groups,
                                           cudf::size_type expected_stats_filtered_row_groups) {
    // Expected result
    auto const predicate = cudf::compute_column(written_table, ref_filter);
    EXPECT_EQ(predicate->view().type().id(), cudf::type_id::BOOL8)
      << "Predicate filter should return a boolean";
    auto const expected = cudf::apply_retention_mask(written_table, *predicate);

    // Reading with Predicate Pushdown
    cudf::io::parquet_reader_options read_opts =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
        .filter(filter_expression)
        .use_jit_filter(use_jit);
    auto const result       = cudf::io::read_parquet(read_opts);
    auto const result_table = result.tbl->view();

    // Tests
    EXPECT_EQ(static_cast<int>(written_table.column(0).type().id()),
              static_cast<int>(result_table.column(0).type().id()))
      << "col0 type mismatch";

    // To make sure AST filters out some elements if row groups must be filtered
    if (expected_stats_filtered_row_groups < expected_total_row_groups) {
      EXPECT_LT(expected->num_rows(), written_table.num_rows());
    } else {
      EXPECT_LE(expected->num_rows(), written_table.num_rows());
    }
    CUDF_TEST_EXPECT_TABLES_EQUAL(expected->view(), result_table);
    EXPECT_EQ(result.metadata.num_input_row_groups, expected_total_row_groups);
    EXPECT_TRUE(result.metadata.num_row_groups_after_stats_filter.has_value());
    EXPECT_EQ(result.metadata.num_row_groups_after_stats_filter.value(),
              expected_stats_filtered_row_groups);
    EXPECT_FALSE(result.metadata.num_row_groups_after_bloom_filter.has_value());
  };

  // The `literal_value` and stats should filter out 2 out of 4 row groups.
  {
    auto constexpr expected_total_row_groups          = 4;
    auto constexpr expected_stats_filtered_row_groups = 2;

    // Filtering AST
    auto literal_value = []() {
      if constexpr (cudf::is_timestamp<T>()) {
        return cudf::timestamp_scalar<T>(T(typename T::duration(10000)));  // i ∈ [0, 20,000)
      } else if constexpr (cudf::is_duration<T>()) {
        return cudf::duration_scalar<T>(T(10000));  // i ∈ [0, 20,000)
      } else if constexpr (std::is_same_v<T, cudf::string_view>) {
        return cudf::string_scalar("000010000");  // i ∈ [0-20,000)
      } else if constexpr (cudf::is_fixed_point<T>()) {
        return cudf::fixed_point_scalar<T>(typename T::rep{0},
                                           numeric::scale_type{0});  // i ∈ [-10,000, 10,000)
      } else {
        return cudf::numeric_scalar<T>(
          (100 - 100 * cuda::std::is_signed_v<T>));  // i/100 ∈ [-100, 100) or [0, 200)
      }
    }();

    auto const literal = cudf::ast::literal(literal_value);
    auto const filter_expression =
      cudf::ast::operation(cudf::ast::ast_operator::LESS, col_name_0, literal);
    auto const ref_filter = cudf::ast::operation(cudf::ast::ast_operator::LESS, col_ref_0, literal);
    test_predicate_pushdown(
      filter_expression, ref_filter, expected_total_row_groups, expected_stats_filtered_row_groups);
  }

  // The `literal_value` and stats should not filter any of the 4 row groups.
  {
    auto constexpr expected_total_row_groups          = 4;
    auto constexpr expected_stats_filtered_row_groups = 4;

    // Filtering AST
    auto literal_value = []() {
      if constexpr (cudf::is_timestamp<T>()) {
        return cudf::timestamp_scalar<T>(T(typename T::duration(20000)));
      } else if constexpr (cudf::is_duration<T>()) {
        return cudf::duration_scalar<T>(T(20000));
      } else if constexpr (std::is_same_v<T, cudf::string_view>) {
        return cudf::string_scalar("000020000");
      } else if constexpr (cudf::is_fixed_point<T>()) {
        return cudf::fixed_point_scalar<T>(typename T::rep{20000}, numeric::scale_type{0});
      } else {
        return cudf::numeric_scalar<T>(std::numeric_limits<T>::max());
      }
    }();

    auto const literal = cudf::ast::literal(literal_value);
    auto const filter_expression =
      cudf::ast::operation(cudf::ast::ast_operator::LESS_EQUAL, col_name_0, literal);
    auto const ref_filter =
      cudf::ast::operation(cudf::ast::ast_operator::LESS_EQUAL, col_ref_0, literal);
    test_predicate_pushdown(
      filter_expression, ref_filter, expected_total_row_groups, expected_stats_filtered_row_groups);
  }
}

template <typename T, bool use_jit>
void filter_unary_operation_typed_test()
{
  std::mt19937 gen(0xd00dL);
  auto [src, filepath, null_count] = [&]() {
    auto constexpr num_rows            = num_ordered_rows;
    auto constexpr row_group_size_rows = num_rows / 4;
    auto _col0                         = testdata::ascending<T>().release();
    // Add nulls to col0
    [[maybe_unused]] std::bernoulli_distribution bn(0.7f);
    auto valids = cudf::detail::make_counting_transform_iterator(0, [&](int index) {
      return (index >= 2 * row_group_size_rows and index < 3 * row_group_size_rows) ? false : true;
    });
    auto [null_mask, null_count] = cudf::test::detail::make_null_mask(valids, valids + num_rows);
    _col0->set_null_mask(std::move(null_mask), null_count);
    auto col0                = cudf::purge_nonempty_nulls(_col0->view());
    auto col1                = testdata::descending<T>();
    auto col2                = testdata::unordered<T>();
    auto const written_table = table_view{{col0->view(), col1, col2}};
    auto const filepath      = temp_env->get_temp_filepath("FilterUnaryOperationTyped.parquet");
    {
      cudf::io::table_input_metadata expected_metadata(written_table);
      expected_metadata.column_metadata[0].set_name("col0");
      expected_metadata.column_metadata[1].set_name("col1");
      expected_metadata.column_metadata[2].set_name("col2");

      cudf::io::parquet_writer_options const out_opts =
        cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, written_table)
          .metadata(std::move(expected_metadata))
          .stats_level(cudf::io::statistics_freq::STATISTICS_COLUMN)
          .row_group_size_rows(row_group_size_rows);
      cudf::io::write_parquet(out_opts);
    }

    std::vector<std::unique_ptr<column>> columns;
    columns.push_back(std::move(col0));
    columns.push_back(col1.release());
    columns.push_back(col2.release());

    return std::tuple{cudf::table{std::move(columns)}, filepath, null_count};
  }();

  auto const written_table           = src.view();
  auto const test_predicate_pushdown = [&](cudf::ast::operation const& filter_expression,
                                           cudf::ast::operation const& ref_filter,
                                           cudf::size_type expected_total_row_groups,
                                           cudf::size_type expected_stats_filtered_row_groups,
                                           std::optional<cudf::size_type> expected_num_rows =
                                             std::nullopt) {
    // Expected result
    auto const predicate = cudf::compute_column(written_table, ref_filter);
    EXPECT_EQ(predicate->view().type().id(), cudf::type_id::BOOL8)
      << "Predicate filter should return a boolean";
    auto const expected = cudf::apply_retention_mask(written_table, *predicate);

    // Reading with Predicate Pushdown
    cudf::io::parquet_reader_options read_opts =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
        .filter(filter_expression)
        .use_jit_filter(use_jit);
    auto const result       = cudf::io::read_parquet(read_opts);
    auto const result_table = result.tbl->view();

    // Tests
    if (expected_num_rows.has_value()) {
      EXPECT_EQ(expected->num_rows(), expected_num_rows.value());
      EXPECT_EQ(result_table.num_rows(), expected_num_rows.value());
    }
    EXPECT_EQ(static_cast<int>(written_table.column(0).type().id()),
              static_cast<int>(result_table.column(0).type().id()))
      << "col0 type mismatch";
    // To make sure AST filters out some elements if row groups must be filtered
    if (expected_stats_filtered_row_groups < expected_total_row_groups) {
      EXPECT_LT(expected->num_rows(), written_table.num_rows());
    } else {
      EXPECT_LE(expected->num_rows(), written_table.num_rows());
    }
    CUDF_TEST_EXPECT_TABLES_EQUAL(expected->view(), result_table);
    EXPECT_EQ(result.metadata.num_input_row_groups, expected_total_row_groups);
    EXPECT_TRUE(result.metadata.num_row_groups_after_stats_filter.has_value());
    EXPECT_EQ(result.metadata.num_row_groups_after_stats_filter.value(),
              expected_stats_filtered_row_groups);
    EXPECT_FALSE(result.metadata.num_row_groups_after_bloom_filter.has_value());
  };

  auto const col_name_0 = cudf::ast::column_name_reference("col0");
  auto const col_ref_0  = cudf::ast::column_reference(0);

  // Unary operation `IS_NULL` should filter all but one row group and yield exactly `null_count`
  // rows
  {
    auto constexpr expected_total_row_groups          = 4;
    auto constexpr expected_stats_filtered_row_groups = 1;

    auto const filter_expression =
      cudf::ast::operation(cudf::ast::ast_operator::IS_NULL, col_name_0);
    auto const ref_filter = cudf::ast::operation(cudf::ast::ast_operator::IS_NULL, col_ref_0);
    test_predicate_pushdown(filter_expression,
                            ref_filter,
                            expected_total_row_groups,
                            expected_stats_filtered_row_groups,
                            null_count);
  }

  // Unary operation `NOT(IS_NULL)` should filter all but one row group and yield exactly `num_rows
  // - null_count` rows
  {
    auto constexpr expected_total_row_groups          = 4;
    auto constexpr expected_stats_filtered_row_groups = 3;

    auto const is_null_expr = cudf::ast::operation(cudf::ast::ast_operator::IS_NULL, col_name_0);
    auto const filter_expression = cudf::ast::operation(cudf::ast::ast_operator::NOT, is_null_expr);
    auto const is_null_ref_expr = cudf::ast::operation(cudf::ast::ast_operator::IS_NULL, col_ref_0);
    auto const ref_filter = cudf::ast::operation(cudf::ast::ast_operator::NOT, is_null_ref_expr);

    test_predicate_pushdown(filter_expression,
                            ref_filter,
                            expected_total_row_groups,
                            expected_stats_filtered_row_groups,
                            num_ordered_rows - null_count);
  }

  {
    auto constexpr expected_total_row_groups = 4;

    // Filtering AST
    auto literal_value = []() {
      if constexpr (cudf::is_timestamp<T>()) {
        return cudf::timestamp_scalar<T>(T(typename T::duration(10000)));  // i ∈ [0, 20,000)
      } else if constexpr (cudf::is_duration<T>()) {
        return cudf::duration_scalar<T>(T(10000));  // i ∈ [0, 20,000)
      } else if constexpr (std::is_same_v<T, cudf::string_view>) {
        return cudf::string_scalar("000010000");  // i ∈ [0-20,000)
      } else if constexpr (cudf::is_fixed_point<T>()) {
        return cudf::fixed_point_scalar<T>(typename T::rep{0},
                                           numeric::scale_type{0});  // i ∈ [-10,000, 10,000)
      } else {
        return cudf::numeric_scalar<T>(
          (100 - 100 * cuda::std::is_signed_v<T>));  // i/100 ∈ [-100, 100) or [0, 200)
      }
    }();

    auto const literal   = cudf::ast::literal(literal_value);
    auto const expr1     = cudf::ast::operation(cudf::ast::ast_operator::LESS, col_name_0, literal);
    auto const not_expr1 = cudf::ast::operation(cudf::ast::ast_operator::NOT, expr1);
    auto const expr2     = cudf::ast::operation(cudf::ast::ast_operator::IS_NULL, col_name_0);

    auto const ref_expr1 = cudf::ast::operation(cudf::ast::ast_operator::LESS, col_ref_0, literal);
    auto const ref_not_expr1 = cudf::ast::operation(cudf::ast::ast_operator::NOT, ref_expr1);
    auto const ref_expr2     = cudf::ast::operation(cudf::ast::ast_operator::IS_NULL, col_ref_0);

    // col0 < 100 AND IS_NULL(col0). No row satisfies this, since a null is not less than anything,
    // so every row group is ruled out: the all-null one by the comparison, which needs a non-null
    // value to match, and the rest by `IS_NULL` against statistics that count no nulls.
    auto filter_expression =
      cudf::ast::operation(cudf::ast::ast_operator::LOGICAL_AND, expr1, expr2);
    auto ref_filter =
      cudf::ast::operation(cudf::ast::ast_operator::LOGICAL_AND, ref_expr1, ref_expr2);
    auto constexpr expected_filtered_row_groups_with_unary_and = 0;
    test_predicate_pushdown(filter_expression,
                            ref_filter,
                            expected_total_row_groups,
                            expected_filtered_row_groups_with_unary_and);

    // NOT(col0 < 100) OR IS_NULL(col0)
    filter_expression = cudf::ast::operation(cudf::ast::ast_operator::LOGICAL_OR, not_expr1, expr2);
    ref_filter =
      cudf::ast::operation(cudf::ast::ast_operator::LOGICAL_OR, ref_not_expr1, ref_expr2);
    // Signed types pass RGs 1,2,3, others pass RGs 2,3
    auto constexpr expected_filtered_row_groups_with_unary_or =
      (cudf::is_numeric<T>() and cudf::is_signed<T>()) ? 3 : 2;
    test_predicate_pushdown(filter_expression,
                            ref_filter,
                            expected_total_row_groups,
                            expected_filtered_row_groups_with_unary_or);
  }
}

template <typename DecimalType, bool use_jit>
void decimal_stats_filter_test()
{
  using RepType = typename DecimalType::rep;

  auto constexpr num_input_row_groups = 3;

  auto const filepath = temp_env->get_temp_filepath("DecimalStatsFilter.parquet");

  for (auto const scale :
       {numeric::scale_type{-5}, numeric::scale_type{0}, numeric::scale_type{3}}) {
    {
      auto const rg0 = cudf::test::fixed_point_column_wrapper<RepType>(
        {RepType{100}, RepType{0}, RepType{200}}, {true, false, true}, scale);
      auto const rg1 = cudf::test::fixed_point_column_wrapper<RepType>(
        {RepType{-50}, RepType{300}, RepType{0}}, {true, true, false}, scale);
      auto const rg2 =
        cudf::test::fixed_point_column_wrapper<RepType>({RepType{-600}, RepType{-400}}, scale);
      auto const t0 = cudf::table_view{{rg0}};
      auto const t1 = cudf::table_view{{rg1}};
      auto const t2 = cudf::table_view{{rg2}};

      auto const options =
        cudf::io::chunked_parquet_writer_options::builder(cudf::io::sink_info{filepath})
          .metadata(cudf::io::table_input_metadata(t0))
          .build();

      cudf::io::chunked_parquet_writer writer(options);
      writer.write(t0);
      writer.write(t1);
      writer.write(t2);
      writer.close();
    }

    // Verify Parquet physical type for the decimal column is as expected
    {
      auto const meta  = cudf::io::read_parquet_metadata(cudf::io::source_info{filepath});
      auto const& root = meta.schema().root();
      ASSERT_GE(root.num_children(), 1);
      auto const& col_schema = root.child(0);
      if constexpr (std::is_same_v<DecimalType, numeric::decimal32>) {
        EXPECT_EQ(col_schema.type(), cudf::io::parquet::Type::INT32);
      } else if constexpr (std::is_same_v<DecimalType, numeric::decimal64>) {
        EXPECT_EQ(col_schema.type(), cudf::io::parquet::Type::INT64);
      } else if constexpr (std::is_same_v<DecimalType, numeric::decimal128>) {
        EXPECT_EQ(col_schema.type(), cudf::io::parquet::Type::FIXED_LEN_BYTE_ARRAY);
      }
    }

    // Helper function to test predicate pushdown for decimal types
    auto const test_predicate_pushdown = [&](cudf::ast::operation const& filter,
                                             cudf::size_type expected_filtered_row_groups,
                                             cudf::size_type expected_num_rows) {
      auto const options =
        cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
          .filter(filter)
          .use_jit_filter(use_jit)
          .build();

      auto const result = cudf::io::read_parquet(options);

      EXPECT_EQ(result.metadata.num_input_row_groups, num_input_row_groups);
      EXPECT_TRUE(result.metadata.num_row_groups_after_stats_filter.has_value());
      EXPECT_EQ(result.metadata.num_row_groups_after_stats_filter.value(),
                expected_filtered_row_groups);
      EXPECT_EQ(result.tbl->num_rows(), expected_num_rows);
    };

    auto const col_ref = cudf::ast::column_reference(0);

    // Filter: col0 >= 100 AND col0 <= 200
    {
      auto scalar_100        = cudf::fixed_point_scalar<DecimalType>(RepType{100}, scale);
      auto scalar_200        = cudf::fixed_point_scalar<DecimalType>(RepType{200}, scale);
      auto const literal_100 = cudf::ast::literal(scalar_100);
      auto const literal_200 = cudf::ast::literal(scalar_200);
      auto const col_ge_100 =
        cudf::ast::operation(cudf::ast::ast_operator::GREATER_EQUAL, col_ref, literal_100);
      auto const col_le_200 =
        cudf::ast::operation(cudf::ast::ast_operator::LESS_EQUAL, col_ref, literal_200);
      auto const filter =
        cudf::ast::operation(cudf::ast::ast_operator::LOGICAL_AND, col_ge_100, col_le_200);

      // RGs 0, 1 pass
      test_predicate_pushdown(filter, 2, 2);
    }

    // Filter: col0 >= -550 AND col0 <= -450
    {
      auto scalar_neg_550        = cudf::fixed_point_scalar<DecimalType>(RepType{-550}, scale);
      auto scalar_neg_450        = cudf::fixed_point_scalar<DecimalType>(RepType{-450}, scale);
      auto const literal_neg_550 = cudf::ast::literal(scalar_neg_550);
      auto const literal_neg_450 = cudf::ast::literal(scalar_neg_450);
      auto const col_ge_neg_550 =
        cudf::ast::operation(cudf::ast::ast_operator::GREATER_EQUAL, col_ref, literal_neg_550);
      auto const col_le_neg_450 =
        cudf::ast::operation(cudf::ast::ast_operator::LESS_EQUAL, col_ref, literal_neg_450);
      auto const filter =
        cudf::ast::operation(cudf::ast::ast_operator::LOGICAL_AND, col_ge_neg_550, col_le_neg_450);

      // RG 2 passes
      test_predicate_pushdown(filter, 1, 0);
    }

    // Filter: col0 >= 700 AND col0 <= 900 — matches no row groups
    {
      auto scalar_700        = cudf::fixed_point_scalar<DecimalType>(RepType{700}, scale);
      auto scalar_900        = cudf::fixed_point_scalar<DecimalType>(RepType{900}, scale);
      auto const literal_700 = cudf::ast::literal(scalar_700);
      auto const literal_900 = cudf::ast::literal(scalar_900);
      auto const col_ge_700 =
        cudf::ast::operation(cudf::ast::ast_operator::GREATER_EQUAL, col_ref, literal_700);
      auto const col_le_900 =
        cudf::ast::operation(cudf::ast::ast_operator::LESS_EQUAL, col_ref, literal_900);
      auto const filter =
        cudf::ast::operation(cudf::ast::ast_operator::LOGICAL_AND, col_ge_700, col_le_900);

      test_predicate_pushdown(filter, 0, 0);
    }

    // Filter: col0 == -400
    {
      auto scalar_neg_400        = cudf::fixed_point_scalar<DecimalType>(RepType{-400}, scale);
      auto const literal_neg_400 = cudf::ast::literal(scalar_neg_400);
      auto const filter =
        cudf::ast::operation(cudf::ast::ast_operator::EQUAL, col_ref, literal_neg_400);

      // RG 2 passes
      test_predicate_pushdown(filter, 1, 1);
    }

    // Filter: col0 >= -100 AND col0 <= 250
    {
      auto scalar_neg_100        = cudf::fixed_point_scalar<DecimalType>(RepType{-100}, scale);
      auto scalar_250            = cudf::fixed_point_scalar<DecimalType>(RepType{250}, scale);
      auto const literal_neg_100 = cudf::ast::literal(scalar_neg_100);
      auto const literal_250     = cudf::ast::literal(scalar_250);
      auto const col_ge =
        cudf::ast::operation(cudf::ast::ast_operator::GREATER_EQUAL, col_ref, literal_neg_100);
      auto const col_le =
        cudf::ast::operation(cudf::ast::ast_operator::LESS_EQUAL, col_ref, literal_250);
      auto const filter =
        cudf::ast::operation(cudf::ast::ast_operator::LOGICAL_AND, col_ge, col_le);

      // RGs 0, 1 pass
      test_predicate_pushdown(filter, 2, 3);
    }

    // Filter: col0 == 100 OR col0 == -50
    {
      auto scalar_100           = cudf::fixed_point_scalar<DecimalType>(RepType{100}, scale);
      auto scalar_neg_50        = cudf::fixed_point_scalar<DecimalType>(RepType{-50}, scale);
      auto const literal_100    = cudf::ast::literal(scalar_100);
      auto const literal_neg_50 = cudf::ast::literal(scalar_neg_50);
      auto const eq_100 =
        cudf::ast::operation(cudf::ast::ast_operator::EQUAL, col_ref, literal_100);
      auto const eq_neg_50 =
        cudf::ast::operation(cudf::ast::ast_operator::EQUAL, col_ref, literal_neg_50);
      auto const filter =
        cudf::ast::operation(cudf::ast::ast_operator::LOGICAL_OR, eq_100, eq_neg_50);

      // RGs 0, 1 pass
      test_predicate_pushdown(filter, 2, 2);
    }

    // Large value filter only for decimal128 (overflows smaller rep types)
    if constexpr (std::is_same_v<DecimalType, numeric::decimal128>) {
      auto const big_val = (static_cast<__int128_t>(1) << 70) + 1234;
      auto scalar_val    = cudf::fixed_point_scalar<DecimalType>(big_val, scale);
      auto const lit     = cudf::ast::literal(scalar_val);
      auto const filter  = cudf::ast::operation(cudf::ast::ast_operator::GREATER, col_ref, lit);

      // No RGs pass
      test_predicate_pushdown(filter, 0, 0);
    }
  }
}

template <typename T>
struct ParquetPredicatePushdownTest : public ParquetReaderTest {};
TYPED_TEST_SUITE(ParquetPredicatePushdownTest, SupportedTestTypesAST);

TYPED_TEST(ParquetPredicatePushdownTest, FilterTypedAST)
{
  filter_typed_test<TypeParam, false>();
  filter_unary_operation_typed_test<TypeParam, false>();
  if constexpr (cudf::is_fixed_point<TypeParam>()) {
    decimal_stats_filter_test<TypeParam, false>();
  }
}

TYPED_TEST(ParquetPredicatePushdownTest, FilterTypedJIT)
{
  filter_typed_test<TypeParam, true>();

  // One type per family for the slower JIT tests, since each type and expression compiles a kernel
  using SupportedTestTypesJIT = cudf::test::Types<int32_t,
                                                  double,
                                                  cudf::string_view,
                                                  cudf::timestamp_ms,
                                                  cudf::duration_ms,
                                                  numeric::decimal32,
                                                  numeric::decimal64,
                                                  numeric::decimal128>;
  if constexpr (cudf::test::Exists<TypeParam, SupportedTestTypesJIT>) {
    filter_unary_operation_typed_test<TypeParam, true>();
    if constexpr (cudf::is_fixed_point<TypeParam>()) {
      decimal_stats_filter_test<TypeParam, true>();
    }
  }
}

TEST_P(ParquetDecompressionTest, RoundTripBasic)
{
  auto const compression_type = std::get<1>(GetParam());

  srand(31337);
  // Exercises multiple rowgroups
  auto expected = create_compressible_fixed_table<int>(4, 12345, 3, true);

  // Use a host buffer for faster I/O
  std::vector<char> buffer;
  cudf::io::parquet_writer_options args =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{&buffer}, *expected)
      .compression(compression_type);
  cudf::io::write_parquet(args);

  cudf::io::parquet_reader_options custom_args =
    cudf::io::parquet_reader_options::builder(cudf::io::source_info{
      cudf::host_span{reinterpret_cast<std::byte const*>(buffer.data()), buffer.size()}});
  auto custom_tbl = cudf::io::read_parquet(custom_args);
  CUDF_TEST_EXPECT_TABLES_EQUAL(custom_tbl.tbl->view(), expected->view());
}

INSTANTIATE_TEST_CASE_P(Nvcomp,
                        ParquetDecompressionTest,
                        ::testing::Combine(::testing::Values("NVCOMP"),
                                           ::testing::Values(cudf::io::compression_type::AUTO,
                                                             cudf::io::compression_type::SNAPPY,
                                                             cudf::io::compression_type::LZ4,
                                                             cudf::io::compression_type::ZSTD)));

INSTANTIATE_TEST_CASE_P(DeviceInternal,
                        ParquetDecompressionTest,
                        ::testing::Combine(::testing::Values("DEVICE_INTERNAL"),
                                           ::testing::Values(cudf::io::compression_type::AUTO,
                                                             cudf::io::compression_type::SNAPPY)));

INSTANTIATE_TEST_CASE_P(Host,
                        ParquetDecompressionTest,
                        ::testing::Combine(::testing::Values("HOST"),
                                           ::testing::Values(cudf::io::compression_type::AUTO,
                                                             cudf::io::compression_type::SNAPPY,
                                                             cudf::io::compression_type::ZSTD)));

//////////////////////
// wide tables tests

// The test below requires several minutes to complete with memcheck, thus it is disabled by
// default.
TEST_F(ParquetReaderTest, DISABLED_ListsWideTable)
{
  auto constexpr num_rows = 2;
  auto constexpr num_cols = 26'755;  // for slightly over 2B keys
  auto constexpr seed     = 0xceed;

  std::mt19937 engine{seed};

  auto list_list       = make_parquet_list_list_col<int32_t>(0, num_rows, 1, 1, false);
  auto list_list_nulls = make_parquet_list_list_col<int32_t>(0, num_rows, 1, 1, true);

  // switch between nullable and non-nullable
  std::vector<cudf::column_view> cols(num_cols);
  bool with_nulls = false;
  std::generate_n(cols.begin(), num_cols, [&]() {
    auto const view = with_nulls ? list_list_nulls->view() : list_list->view();
    with_nulls      = not with_nulls;
    return view;
  });

  cudf::table_view expected(cols);

  // Use a host buffer for faster I/O
  std::vector<char> buffer;
  auto const out_opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{&buffer}, expected).build();
  cudf::io::write_parquet(out_opts);

  cudf::io::parquet_reader_options default_in_opts =
    cudf::io::parquet_reader_options::builder(cudf::io::source_info{
      cudf::host_span{reinterpret_cast<std::byte const*>(buffer.data()), buffer.size()}});
  auto const [result, _] = cudf::io::read_parquet(default_in_opts);

  CUDF_TEST_EXPECT_TABLES_EQUAL(expected, result->view());
}

//////////////////////////////////////////
// row bounds and predicate pushdown tests

template <bool use_jit>
void row_bounds_and_filter_test()
{
  auto constexpr num_files                = 3;
  auto constexpr num_rows_per_file        = 100'000;
  auto constexpr num_row_groups_per_table = 5;
  auto constexpr total_num_rows           = num_rows_per_file * num_files;
  auto constexpr rows_per_row_group       = num_rows_per_file / num_row_groups_per_table;

  // Table with single col of ascending int64 values
  auto int64_data = std::vector<int64_t>(num_rows_per_file);
  std::iota(int64_data.begin(), int64_data.end(), 0);
  auto const int64_col = column_wrapper<int64_t>{
    int64_data.begin(), int64_data.end(), cudf::test::iterators::no_nulls()};
  cudf::table_view const written_table({int64_col});

  // Write to parquet
  auto const filepath = temp_env->get_temp_filepath("RowBoundsAndFilter.parquet");
  {
    cudf::io::parquet_writer_options out_opts =
      cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, written_table)
        .row_group_size_rows(rows_per_row_group)
        .stats_level(cudf::io::statistics_freq::STATISTICS_COLUMN)
        .build();
    cudf::io::write_parquet(out_opts);
  }

  // int64 data for expected table
  auto expected_int64_data = std::vector<int64_t>{};
  expected_int64_data.reserve(total_num_rows);
  for (auto i = 0; i < num_files; i++) {
    expected_int64_data.insert(expected_int64_data.end(), int64_data.cbegin(), int64_data.cend());
  }

  // Helper function to read parquet data
  auto const read_parquet_table =
    [&](auto const& filter_expression, auto rows_to_skip, auto rows_to_read) {
      auto const int64_col_row_bounded = column_wrapper<int64_t>{
        expected_int64_data.begin() + std::min(total_num_rows, rows_to_skip),
        expected_int64_data.begin() + std::min(total_num_rows, rows_to_skip + rows_to_read),
        cudf::test::iterators::no_nulls()};
      cudf::table_view const expected_row_bounded({int64_col_row_bounded});
      auto predicate = cudf::compute_column(expected_row_bounded, filter_expression);
      auto expected  = cudf::apply_retention_mask(expected_row_bounded, *predicate);

      auto const in_opts = cudf::io::parquet_reader_options::builder(
                             cudf::io::source_info{std::vector<std::string>{num_files, filepath}})
                             .filter(filter_expression)
                             .skip_rows(rows_to_skip)
                             .num_rows(rows_to_read)
                             .use_jit_filter(use_jit)
                             .build();
      return std::tuple{cudf::io::read_parquet(in_opts), std::move(expected)};
    };

  // Filtering AST - table[0] >= 40'000
  {
    auto constexpr rows_to_skip = 30'000;
    auto constexpr rows_to_read = 40'000;

    auto literal_value = cudf::numeric_scalar<int64_t>(40'000);
    auto literal       = cudf::ast::literal(literal_value);
    auto col_ref_0     = cudf::ast::column_reference(0);
    auto filter_expression =
      cudf::ast::operation(cudf::ast::ast_operator::GREATER_EQUAL, col_ref_0, literal);

    auto const [table_with_metadata, expected] =
      read_parquet_table(filter_expression, rows_to_skip, rows_to_read);

    EXPECT_EQ(expected->num_rows(), table_with_metadata.tbl->num_rows());
    EXPECT_EQ(expected->num_columns(), table_with_metadata.tbl->num_columns());
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(expected->view(), table_with_metadata.tbl->view());

    auto const& metadata = table_with_metadata.metadata;
    EXPECT_EQ(metadata.num_input_row_groups, 3);  // RGs: {1,2,3},{},{}
    EXPECT_TRUE(metadata.num_row_groups_after_stats_filter.has_value() and
                metadata.num_row_groups_after_stats_filter.value() == 2);  // RGs: {2,3},{},{}
  }

  // Filtering AST - table[0] < 20'000 but skipping 30'000 rows (empty table)
  {
    auto constexpr rows_to_skip = 30'000;
    auto constexpr rows_to_read = 40'000;

    auto literal_value = cudf::numeric_scalar<int64_t>(20'000);
    auto literal       = cudf::ast::literal(literal_value);
    auto col_ref_0     = cudf::ast::column_reference(0);
    auto filter_expression =
      cudf::ast::operation(cudf::ast::ast_operator::GREATER, literal, col_ref_0);

    auto const [table_with_metadata, expected] =
      read_parquet_table(filter_expression, rows_to_skip, rows_to_read);

    CUDF_TEST_EXPECT_TABLES_EQUAL(expected->view(), table_with_metadata.tbl->view());

    auto const& metadata = table_with_metadata.metadata;
    EXPECT_EQ(metadata.num_input_row_groups, 3);  // RGs: {1,2,3},{},{}
    EXPECT_TRUE(metadata.num_row_groups_after_stats_filter.has_value() and
                metadata.num_row_groups_after_stats_filter.value() == 0);  // RGs: {},{},{}
  }

  // Filtering AST - table[0] <= 100'000 but skipping 301'000 rows (empty table)
  {
    auto constexpr rows_to_skip = 301'000;
    auto constexpr rows_to_read = 1'000;

    auto literal_value = cudf::numeric_scalar<int64_t>(100'000);
    auto literal       = cudf::ast::literal(literal_value);
    auto col_ref_0     = cudf::ast::column_reference(0);
    auto filter_expression =
      cudf::ast::operation(cudf::ast::ast_operator::LESS_EQUAL, col_ref_0, literal);

    auto const [table_with_metadata, expected] =
      read_parquet_table(filter_expression, rows_to_skip, rows_to_read);

    CUDF_TEST_EXPECT_TABLES_EQUAL(expected->view(), table_with_metadata.tbl->view());

    auto const& metadata = table_with_metadata.metadata;
    EXPECT_EQ(metadata.num_input_row_groups, 0);  // RGs: {},{},{}
    EXPECT_TRUE(metadata.num_row_groups_after_stats_filter.has_value() and
                metadata.num_row_groups_after_stats_filter.value() == 0);  // RGs: {},{},{}
  }

  // Filtering AST - table[0] >= 70000 and table[0] < 120000
  {
    auto constexpr rows_to_skip = 130'000;
    auto constexpr rows_to_read = 100'000;

    // Filtering AST - table[0] < 4000
    auto literal_value  = cudf::numeric_scalar<int64_t>(70'000);
    auto literal        = cudf::ast::literal(literal_value);
    auto literal_value2 = cudf::numeric_scalar<int64_t>(100'000);
    auto literal2       = cudf::ast::literal(literal_value2);

    auto col_ref_0 = cudf::ast::column_reference(0);
    auto filter_expression1 =
      cudf::ast::operation(cudf::ast::ast_operator::GREATER_EQUAL, col_ref_0, literal);
    auto filter_expression2 =
      cudf::ast::operation(cudf::ast::ast_operator::LESS, col_ref_0, literal2);
    auto filter_expression = cudf::ast::operation(
      cudf::ast::ast_operator::LOGICAL_AND, filter_expression1, filter_expression2);

    auto const [table_with_metadata, expected] =
      read_parquet_table(filter_expression, rows_to_skip, rows_to_read);

    EXPECT_EQ(expected->num_rows(), table_with_metadata.tbl->num_rows());
    EXPECT_EQ(expected->num_columns(), table_with_metadata.tbl->num_columns());
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(expected->view(), table_with_metadata.tbl->view());

    auto const& metadata = table_with_metadata.metadata;
    EXPECT_EQ(metadata.num_input_row_groups, 6);  // RGs: {}, {1,2,3,4},{0,1}
    EXPECT_TRUE(metadata.num_row_groups_after_stats_filter.has_value() and
                metadata.num_row_groups_after_stats_filter.value() == 2);  // RGs: {},{4,5},{}
  }

  // Filtering AST - table[0] < 40000 or table[0] >= 80000
  {
    auto constexpr rows_to_skip = 120'000;
    auto constexpr rows_to_read = 190'000;  // Larger than the total number of rows in all files

    auto literal_value  = cudf::numeric_scalar<int64_t>(40'000);
    auto literal        = cudf::ast::literal(literal_value);
    auto literal_value2 = cudf::numeric_scalar<int64_t>(80'000);
    auto literal2       = cudf::ast::literal(literal_value2);

    auto col_ref_0 = cudf::ast::column_reference(0);
    auto filter_expression1 =
      cudf::ast::operation(cudf::ast::ast_operator::LESS, col_ref_0, literal);
    auto filter_expression2 =
      cudf::ast::operation(cudf::ast::ast_operator::GREATER_EQUAL, col_ref_0, literal2);
    auto filter_expression = cudf::ast::operation(
      cudf::ast::ast_operator::LOGICAL_OR, filter_expression1, filter_expression2);

    auto const [table_with_metadata, expected] =
      read_parquet_table(filter_expression, rows_to_skip, rows_to_read);

    EXPECT_EQ(expected->num_rows(), table_with_metadata.tbl->num_rows());
    EXPECT_EQ(expected->num_columns(), table_with_metadata.tbl->num_columns());
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(expected->view(), table_with_metadata.tbl->view());

    auto const& metadata = table_with_metadata.metadata;
    EXPECT_EQ(metadata.num_input_row_groups, 9);  // RGs: {},{1,2,3,4},{0,1,2,3,4}
    EXPECT_TRUE(metadata.num_row_groups_after_stats_filter.has_value() and
                metadata.num_row_groups_after_stats_filter.value() == 5);  // RGs: {},{1,4},{0,1,4}
  }

  // Filtering AST - table[0] >= 40000 and table[0] < 80000
  {
    auto constexpr rows_to_skip = 110'000;
    auto constexpr rows_to_read = 80'000;

    auto literal_value  = cudf::numeric_scalar<int64_t>(40'000);
    auto literal        = cudf::ast::literal(literal_value);
    auto literal_value2 = cudf::numeric_scalar<int64_t>(80'000);
    auto literal2       = cudf::ast::literal(literal_value2);

    auto col_ref_0 = cudf::ast::column_reference(0);
    auto filter_expression1 =
      cudf::ast::operation(cudf::ast::ast_operator::GREATER_EQUAL, col_ref_0, literal);
    auto filter_expression2 =
      cudf::ast::operation(cudf::ast::ast_operator::LESS, col_ref_0, literal2);
    auto filter_expression = cudf::ast::operation(
      cudf::ast::ast_operator::LOGICAL_AND, filter_expression1, filter_expression2);

    auto const [table_with_metadata, expected] =
      read_parquet_table(filter_expression, rows_to_skip, rows_to_read);

    EXPECT_EQ(expected->num_rows(), table_with_metadata.tbl->num_rows());
    EXPECT_EQ(expected->num_columns(), table_with_metadata.tbl->num_columns());
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(expected->view(), table_with_metadata.tbl->view());

    auto const& metadata = table_with_metadata.metadata;
    EXPECT_EQ(metadata.num_input_row_groups, 5);  // RGs: {},{0,1,2,3,4},{}
    EXPECT_TRUE(metadata.num_row_groups_after_stats_filter.has_value() and
                metadata.num_row_groups_after_stats_filter.value() == 2);  // RGs: {},{2,3},{}
  }

  // Filtering AST - table[0] < 40000 or table[0] >= 80000
  {
    auto constexpr rows_to_skip = 110'000;
    auto constexpr rows_to_read = 80'000;

    auto literal_value  = cudf::numeric_scalar<int64_t>(40'000);
    auto literal        = cudf::ast::literal(literal_value);
    auto literal_value2 = cudf::numeric_scalar<int64_t>(80'000);
    auto literal2       = cudf::ast::literal(literal_value2);

    auto col_ref_0 = cudf::ast::column_reference(0);
    auto filter_expression1 =
      cudf::ast::operation(cudf::ast::ast_operator::LESS, col_ref_0, literal);
    auto filter_expression2 =
      cudf::ast::operation(cudf::ast::ast_operator::GREATER_EQUAL, col_ref_0, literal2);
    auto filter_expression = cudf::ast::operation(
      cudf::ast::ast_operator::LOGICAL_OR, filter_expression1, filter_expression2);

    auto const [table_with_metadata, expected] =
      read_parquet_table(filter_expression, rows_to_skip, rows_to_read);

    EXPECT_EQ(expected->num_rows(), table_with_metadata.tbl->num_rows());
    EXPECT_EQ(expected->num_columns(), table_with_metadata.tbl->num_columns());
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(expected->view(), table_with_metadata.tbl->view());

    auto const& metadata = table_with_metadata.metadata;
    EXPECT_EQ(metadata.num_input_row_groups, 5);  // RGs: {}, {0,1,2,3,4}, {}
    EXPECT_TRUE(metadata.num_row_groups_after_stats_filter.has_value() and
                metadata.num_row_groups_after_stats_filter.value() == 3);  // RGs: {},{0,1,4},{}
  }
}

TEST_F(ParquetReaderTest, RowBoundsAndFilter) { row_bounds_and_filter_test<false>(); }

TEST_F(ParquetReaderTest, RowBoundsAndFilterJIT) { row_bounds_and_filter_test<true>(); }

//////////////////////////////////////////
// device read async tests

TEST_F(ParquetReaderTest, DeviceReadAsyncThrows)
{
  // Create a simple parquet file in memory
  auto col0           = cudf::test::fixed_width_column_wrapper<int>{{1, 2, 3, 4, 5}};
  auto table_to_write = table_view{{col0}};

  std::vector<char> out_buffer;
  cudf::io::parquet_writer_options write_args =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{&out_buffer}, table_to_write);
  cudf::io::write_parquet(write_args);

  // Create our throwing datasource
  auto throwing_source = std::make_unique<cudf::test::ThrowingDeviceReadDatasource>(out_buffer);
  cudf::io::source_info source_info(throwing_source.get());

  // Try to read the parquet file - this should either succeed or propagate AsyncException
  // from device_read_async.
  cudf::io::parquet_reader_options read_args =
    cudf::io::parquet_reader_options::builder(source_info);
  try {
    cudf::io::read_parquet(read_args);
    // Test passes if no exception is thrown
  } catch (cudf::test::AsyncException const&) {
    // Test passes if AsyncException is thrown (expected test exception)
  } catch (std::exception const& e) {
    // Test fails if any other exception is thrown
    FAIL() << "Unexpected exception thrown: " << e.what();
  }
}

TEST_F(ParquetReaderTest, DeviceWriteAsyncThrows)
{
  // Create a simple table to write
  auto col0           = cudf::test::fixed_width_column_wrapper<int>{{1, 2, 3, 4, 5}};
  auto table_to_write = table_view{{col0}};

  auto throwing_sink = std::make_unique<cudf::test::ThrowingDeviceWriteDataSink>();

  cudf::io::parquet_writer_options write_args = cudf::io::parquet_writer_options::builder(
    cudf::io::sink_info{throwing_sink.get()}, table_to_write);

  // The write_parquet call should either succeed or throw AsyncException.
  try {
    cudf::io::write_parquet(write_args);
    // Test passes if no exception is thrown
  } catch (cudf::test::AsyncException const&) {
    // Test passes if AsyncException is thrown (expected test exception)
  } catch (std::exception const& e) {
    // Test fails if any other exception is thrown
    FAIL() << "Unexpected exception thrown: " << e.what();
  }
}

//////////////////////////////////////////
// row group output ordering tests
//
// See the @note on read_parquet in
// cpp/include/cudf/io/parquet.hpp for the documented behavior.

TEST_F(ParquetReaderTest, RowGroupOrderAscending)
{
  auto const f0        = make_ordered_rg_source(0, 4);
  auto const selection = std::vector<std::vector<cudf::size_type>>{{0, 1, 3}};
  auto const expected  = create_expected_ordered_table(std::vector{&f0}, selection);

  auto const opts = cudf::io::parquet_reader_options::builder(cudf::io::source_info{f0.filepath})
                      .row_groups(selection)
                      .build();
  auto const got = cudf::io::read_parquet(opts).tbl;
  CUDF_TEST_EXPECT_TABLES_EQUAL(*expected, got->view());
}

TEST_F(ParquetReaderTest, RowGroupOrderNonAscending)
{
  auto const f0        = make_ordered_rg_source(0, 4);
  auto const selection = std::vector<std::vector<cudf::size_type>>{{3, 0, 2}};
  auto const expected  = create_expected_ordered_table(std::vector{&f0}, selection);

  auto const opts = cudf::io::parquet_reader_options::builder(cudf::io::source_info{f0.filepath})
                      .row_groups(selection)
                      .build();
  auto const got = cudf::io::read_parquet(opts).tbl;
  CUDF_TEST_EXPECT_TABLES_EQUAL(*expected, got->view());
}

TEST_F(ParquetReaderTest, RowGroupOrderRepeatedIndices)
{
  auto const f0        = make_ordered_rg_source(0, 3);
  auto const selection = std::vector<std::vector<cudf::size_type>>{{0, 2, 0, 1, 0}};
  auto const expected  = create_expected_ordered_table(std::vector{&f0}, selection);

  auto const opts = cudf::io::parquet_reader_options::builder(cudf::io::source_info{f0.filepath})
                      .row_groups(selection)
                      .build();
  auto const got = cudf::io::read_parquet(opts).tbl;
  CUDF_TEST_EXPECT_TABLES_EQUAL(*expected, got->view());
}

TEST_F(ParquetReaderTest, RowGroupOrderEmptySourceVector)
{
  auto const f0 = make_ordered_rg_source(0, 2);
  auto const f1 = make_ordered_rg_source(1, 2);
  auto const f2 = make_ordered_rg_source(2, 2);

  // Middle source contributes nothing; outer source order must be preserved.
  auto const selection = std::vector<std::vector<cudf::size_type>>{{0, 1}, {}, {0}};
  auto const expected  = create_expected_ordered_table(std::vector{&f0, &f1, &f2}, selection);

  auto const opts =
    cudf::io::parquet_reader_options::builder(
      cudf::io::source_info{std::vector<std::string>{f0.filepath, f1.filepath, f2.filepath}})
      .row_groups(selection)
      .build();
  auto const got = cudf::io::read_parquet(opts).tbl;
  CUDF_TEST_EXPECT_TABLES_EQUAL(*expected, got->view());
}

TEST_F(ParquetReaderTest, RowGroupOrderMultiSourceMix)
{
  auto const f0 = make_ordered_rg_source(0, 4);
  auto const f1 = make_ordered_rg_source(1, 4);

  // Within each source, user-given order is preserved (non-ascending for f0).
  auto const selection = std::vector<std::vector<cudf::size_type>>{{0, 3}, {0, 1}};
  auto const expected  = create_expected_ordered_table(std::vector{&f0, &f1}, selection);

  auto const opts = cudf::io::parquet_reader_options::builder(
                      cudf::io::source_info{std::vector<std::string>{f0.filepath, f1.filepath}})
                      .row_groups(selection)
                      .build();
  auto const got = cudf::io::read_parquet(opts).tbl;
  CUDF_TEST_EXPECT_TABLES_EQUAL(*expected, got->view());
}

TEST_F(ParquetReaderTest, RowGroupOrderUnsetMultiSource)
{
  auto const f0 = make_ordered_rg_source(0, 3);
  auto const f1 = make_ordered_rg_source(1, 2);

  // Without .row_groups(...): all RGs in source order, then on-disk order.
  auto const expected_order = std::vector<std::vector<cudf::size_type>>{{0, 1, 2}, {0, 1}};
  auto const expected       = create_expected_ordered_table(std::vector{&f0, &f1}, expected_order);

  auto const opts = cudf::io::parquet_reader_options::builder(
                      cudf::io::source_info{std::vector<std::string>{f0.filepath, f1.filepath}})
                      .build();
  auto const got = cudf::io::read_parquet(opts).tbl;
  CUDF_TEST_EXPECT_TABLES_EQUAL(*expected, got->view());
}

TEST_F(ParquetReaderTest, RowGroupOrderStatsPushdown)
{
  // Values in f0 RGs span [0,100), [100,200), [200,300), [300,400);
  // values in f1 RGs span [10000,10100), [10100,10200), [10200,10300).
  // Predicate `col < 300` keeps every row in f0 RG{0,1,2} and prunes f0 RG3
  // and all of f1 at the row-group statistics level. Because every surviving
  // row passes the predicate, the row-level result equals the whole-RG slices,
  // letting the test focus purely on ordering of survivors.
  auto const f0 = make_ordered_rg_source(0, 4);
  auto const f1 = make_ordered_rg_source(1, 3);

  auto literal_value     = cudf::numeric_scalar<int32_t>(300);
  auto literal           = cudf::ast::literal(literal_value);
  auto col_ref           = cudf::ast::column_reference(0);
  auto filter_expression = cudf::ast::operation(cudf::ast::ast_operator::LESS, col_ref, literal);

  // Survivors must keep relative order: f0 RG0, f0 RG1, f0 RG2.
  auto const survivors = std::vector<std::vector<cudf::size_type>>{{0, 1, 2}, {}};
  auto const expected  = create_expected_ordered_table(std::vector{&f0, &f1}, survivors);

  auto const opts = cudf::io::parquet_reader_options::builder(
                      cudf::io::source_info{std::vector<std::string>{f0.filepath, f1.filepath}})
                      .filter(filter_expression)
                      .build();
  auto const result = cudf::io::read_parquet(opts);
  CUDF_TEST_EXPECT_TABLES_EQUAL(*expected, result.tbl->view());

  // Sanity: stats-based pruning actually fired and shrank the surviving set.
  ASSERT_TRUE(result.metadata.num_row_groups_after_stats_filter.has_value());
  EXPECT_EQ(result.metadata.num_row_groups_after_stats_filter.value(), 3);
}

//////////////////////////////////////////
// byte bounds tests

TEST_F(ParquetReaderTest, ByteBoundsOptions)
{
  using T             = cudf::string_view;
  auto const filepath = create_parquet_typed_with_stats<T>("ByteBounds.parquet").second;

  // Test options combinations

  // If skip_bytes is zero, we can set other options normally.
  EXPECT_NO_THROW(cudf::io::parquet_reader_options::builder(
                    cudf::io::source_info{std::vector<std::string>{2, filepath}})
                    .skip_bytes(0)
                    .num_rows(10)
                    .skip_rows(10)
                    .build());

  // Cannot set skip_bytes/num_bytes and row_groups together
  EXPECT_ANY_THROW(cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
                     .skip_bytes(100)
                     .row_groups({{1}})
                     .build());
  EXPECT_ANY_THROW(cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
                     .num_bytes(100)
                     .row_groups({{1}})
                     .build());

  // Cannot set skip_bytes/num_bytes and skip_rows/num_rows together
  EXPECT_ANY_THROW(cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
                     .skip_bytes(100)
                     .num_rows(100)
                     .skip_rows(0)
                     .build());
  EXPECT_ANY_THROW(cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
                     .skip_rows(100)
                     .num_bytes(100)
                     .num_rows(100)
                     .build());

  // skip_bytes/num_bytes only supported for single source case
  EXPECT_ANY_THROW(cudf::io::parquet_reader_options::builder(
                     cudf::io::source_info{std::vector<std::string>{2, filepath}})
                     .skip_bytes(100)
                     .build());
  EXPECT_ANY_THROW(cudf::io::parquet_reader_options::builder(
                     cudf::io::source_info{std::vector<std::string>{2, filepath}})
                     .num_bytes(400)
                     .build());
}

TEST_F(ParquetReaderTest, ByteBoundsOnly)
{
  using T                      = cudf::string_view;
  auto const [table, filepath] = create_parquet_typed_with_stats<T>("ByteBounds.parquet");

  // Note: Currently the row groups start at the following byte offsets: 4, 75224, 150332, 225561
  // `skip_bytes` and `num_bytes` may need to be adjusted in the future if this test suddenly starts
  // failing.

  // Only read row group 0 as only it will start in [0, 1000) byte range
  {
    auto constexpr num_bytes = 1000;
    auto const in_opts = cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
                           .num_bytes(num_bytes)
                           .build();
    auto const read = cudf::io::read_parquet(in_opts).tbl;

    auto const expected_in_opts =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
        .row_groups({{0}})
        .build();
    auto const expected = cudf::io::read_parquet(expected_in_opts).tbl;

    CUDF_TEST_EXPECT_TABLES_EQUAL(read->view(), expected->view());
  }

  // Skip row group 0 as it won't start in [1000, inf) byte range
  {
    auto constexpr skip_bytes = 1000;
    auto const in_opts = cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
                           .skip_bytes(skip_bytes)
                           .build();
    auto const read = cudf::io::read_parquet(in_opts).tbl;

    auto const expected_in_opts =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
        .row_groups({{1, 2, 3}})
        .build();
    auto const expected = cudf::io::read_parquet(expected_in_opts).tbl;

    CUDF_TEST_EXPECT_TABLES_EQUAL(read->view(), expected->view());
  }

  // Only read row group 1 as only it starts in [50000, 100000) byte range
  {
    auto constexpr skip_bytes = 50000;
    auto constexpr num_bytes  = 50000;
    auto const in_opts = cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
                           .skip_bytes(skip_bytes)
                           .num_bytes(num_bytes)
                           .build();
    auto const read = cudf::io::read_parquet(in_opts).tbl;

    auto const expected_in_opts =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
        .row_groups({{1}})
        .build();
    auto const expected = cudf::io::read_parquet(expected_in_opts).tbl;

    CUDF_TEST_EXPECT_TABLES_EQUAL(read->view(), expected->view());
  }
}

TEST_F(ParquetReaderTest, ByteBoundsAndFilters)
{
  using T                      = uint64_t;
  auto const [table, filepath] = create_parquet_typed_with_stats<T>("ByteBounds.parquet");

  // Note: Currently the row groups start at the following byte offsets: 4, 2040, 4048, 6032
  // `skip_bytes` and `num_bytes` may need to be adjusted in the future if this test suddenly starts
  // failing.

  // Only read row group 0 as only it will start in [0, 1000) byte range
  {
    auto literal_value = cudf::numeric_scalar<T>(1000);
    auto literal       = cudf::ast::literal(literal_value);
    auto col_ref_0     = cudf::ast::column_reference(0);
    auto filter_expression =
      cudf::ast::operation(cudf::ast::ast_operator::LESS_EQUAL, col_ref_0, literal);

    auto constexpr num_bytes = 1000;
    auto const in_opts = cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
                           .num_bytes(num_bytes)
                           .filter(filter_expression)
                           .build();
    auto const read = cudf::io::read_parquet(in_opts).tbl;

    auto const expected_in_opts =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
        .row_groups({{0}})
        .filter(filter_expression)
        .build();
    auto const expected = cudf::io::read_parquet(expected_in_opts).tbl;

    CUDF_TEST_EXPECT_TABLES_EQUAL(read->view(), expected->view());
  }

  // Skip row group 0 using byte range and row group 1 using the filter expression
  {
    auto literal_value = cudf::numeric_scalar<T>(12000);
    auto literal       = cudf::ast::literal(literal_value);
    auto col_ref_0     = cudf::ast::column_reference(0);
    auto filter_expression =
      cudf::ast::operation(cudf::ast::ast_operator::GREATER, col_ref_0, literal);

    auto constexpr skip_bytes = 1000;
    auto const in_opts = cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
                           .skip_bytes(skip_bytes)
                           .filter(filter_expression)
                           .build();
    auto const read = cudf::io::read_parquet(in_opts).tbl;

    auto const expected_in_opts =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
        .row_groups({{2, 3}})
        .filter(filter_expression)
        .build();
    auto const expected = cudf::io::read_parquet(expected_in_opts).tbl;

    CUDF_TEST_EXPECT_TABLES_EQUAL(read->view(), expected->view());
  }

  // Only read row group 1 as only it starts in [1500, 3000) byte range
  {
    auto col_ref_0     = cudf::ast::column_reference(0);
    auto literal_value = cudf::numeric_scalar<T>(8000);
    auto literal       = cudf::ast::literal(literal_value);
    auto filter_expression =
      cudf::ast::operation(cudf::ast::ast_operator::LESS, col_ref_0, literal);

    auto constexpr skip_bytes = 1500;
    auto constexpr num_bytes  = 1500;
    auto const in_opts = cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
                           .skip_bytes(skip_bytes)
                           .num_bytes(num_bytes)
                           .filter(filter_expression)
                           .build();
    auto const read = cudf::io::read_parquet(in_opts).tbl;

    auto const expected_in_opts =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
        .row_groups({{1}})
        .filter(filter_expression)
        .build();
    auto const expected = cudf::io::read_parquet(expected_in_opts).tbl;

    CUDF_TEST_EXPECT_TABLES_EQUAL(read->view(), expected->view());
  }
}

TEST_F(ParquetReaderTest, LateBindSourceInfo)
{
  srand(31337);
  auto expected = create_random_fixed_table<int>(4, 4, false);

  auto filepath = temp_env->get_temp_filepath("LateBindSourceInfo.parquet");
  cudf::io::parquet_writer_options args =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, *expected);
  cudf::io::write_parquet(args);

  cudf::io::parquet_reader_options read_opts =
    cudf::io::parquet_reader_options::builder(cudf::io::source_info{});

  EXPECT_THROW(cudf::io::read_parquet(read_opts), cudf::logic_error);

  read_opts.set_source(cudf::io::source_info{filepath});

  auto result = cudf::io::read_parquet(read_opts);

  CUDF_TEST_EXPECT_TABLES_EQUAL(result.tbl->view(), expected->view());
}

TEST_F(ParquetReaderTest, EmptySourcesWithArrowSchema)
{
  auto sources        = std::vector<std::unique_ptr<cudf::io::datasource>>{};
  auto file_metadatas = std::vector<cudf::io::parquet::FileMetaData>{};
  auto const options  = cudf::io::parquet_reader_options::builder(cudf::io::source_info{})
                         .use_arrow_schema(true)
                         .build();
  EXPECT_THROW(cudf::io::read_parquet(std::move(sources), std::move(file_metadatas), options),
               std::invalid_argument);
}

TEST_F(ParquetReaderTest, InvalidFooterMagic)
{
  auto const expected = create_random_fixed_table<int>(4, 4, false);

  std::vector<char> buffer;
  cudf::io::write_parquet(
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{&buffer}, *expected));

  constexpr std::array<char, 4> bad_magic{'B', 'A', 'D', '!'};
  ASSERT_GE(buffer.size(), bad_magic.size());
  for (size_t i = 0; i < bad_magic.size(); ++i) {
    buffer[buffer.size() - bad_magic.size() + i] = bad_magic[i];
  }

  auto const read_opts = cudf::io::parquet_reader_options::builder(
                           cudf::io::source_info{cudf::host_span{
                             reinterpret_cast<std::byte const*>(buffer.data()), buffer.size()}})
                           .build();
  EXPECT_THROW(cudf::io::read_parquet(read_opts), cudf::logic_error);
}

TEST_F(ParquetReaderTest, TruncatedFixedLenByteArrayThrows)
{
  using cudf::io::column_encoding;
  using cudf::io::parquet::Encoding;

  auto const run_cases = [](cudf::test::lists_column_wrapper<uint8_t> const& col) {
    auto const expected = table_view{{col}};

    for (auto const& [encoding, parquet_encoding] :
         {std::pair{column_encoding::PLAIN, Encoding::PLAIN},
          std::pair{column_encoding::BYTE_STREAM_SPLIT, Encoding::BYTE_STREAM_SPLIT}}) {
      SCOPED_TRACE(std::format("encoding {}", static_cast<int>(encoding)));
      cudf::io::table_input_metadata metadata(expected);
      metadata.column_metadata[0].set_type_length(4).set_output_as_binary(true).set_encoding(
        encoding);

      // A single 4-row page, so skip_rows/num_rows clip inside the page and the whole-page
      // payload has to be validated even though the clipped read never reaches its tail.
      std::vector<char> buffer;
      cudf::io::write_parquet(
        cudf::io::parquet_writer_options::builder(cudf::io::sink_info{&buffer}, expected)
          .metadata(metadata)
          .compression(cudf::io::compression_type::NONE)
          .dictionary_policy(cudf::io::dictionary_policy::NEVER));

      auto const footer = cudf::io::read_parquet_footers(
                            cudf::io::make_datasources(cudf::io::source_info{
                              cudf::host_span<char const>{buffer.data(), buffer.size()}}))
                            .front();
      ASSERT_EQ(footer.row_groups.size(), 1);
      ASSERT_EQ(footer.row_groups[0].num_rows, 4);
      auto const& encodings = footer.row_groups[0].columns[0].meta_data.encodings;
      ASSERT_NE(std::ranges::find(encodings, parquet_encoding), encodings.end());

      auto const full_opts =
        cudf::io::parquet_reader_options::builder(
          cudf::io::source_info{cudf::host_span<char const>{buffer.data(), buffer.size()}})
          .build();
      CUDF_TEST_EXPECT_TABLES_EQUAL(expected, cudf::io::read_parquet(full_opts).tbl->view());

      // Clipped reads have str_bytes < dict_size; stream stride must still use the full page
      auto const clipped = cudf::io::read_parquet(
        cudf::io::parquet_reader_options::builder(
          cudf::io::source_info{cudf::host_span<char const>{buffer.data(), buffer.size()}})
          .skip_rows(2)
          .build());
      CUDF_TEST_EXPECT_TABLES_EQUAL(cudf::slice(expected, {2, 4}).front(), clipped.tbl->view());

      // A read clipped at the page tail only decodes the first values; the payload must still
      // be validated against the whole-page value count.
      auto const tail_clipped = cudf::io::read_parquet(
        cudf::io::parquet_reader_options::builder(
          cudf::io::source_info{cudf::host_span<char const>{buffer.data(), buffer.size()}})
          .num_rows(2)
          .build());
      CUDF_TEST_EXPECT_TABLES_EQUAL(cudf::slice(expected, {0, 2}).front(),
                                    tail_clipped.tbl->view());

      // Widen the declared width: 5 leaves a partial last value, 8 leaves whole values missing
      for (int const width : {5, 8}) {
        SCOPED_TRACE(std::format("type_length {}", width));
        auto malformed = buffer;
        edit_footer(malformed, [width](auto& fmd) { fmd.schema[1].type_length = width; });
        auto const read_opts =
          cudf::io::parquet_reader_options::builder(
            cudf::io::source_info{cudf::host_span<char const>{malformed.data(), malformed.size()}})
            .build();
        EXPECT_THROW(cudf::io::read_parquet(read_opts), cudf::logic_error);
        // the widened width must also be rejected when the read never reaches the corrupt tail
        auto const clipped_opts =
          cudf::io::parquet_reader_options::builder(
            cudf::io::source_info{cudf::host_span<char const>{malformed.data(), malformed.size()}})
            .num_rows(2)
            .build();
        EXPECT_THROW(cudf::io::read_parquet(clipped_opts), cudf::logic_error);
      }

      // Two 2-row pages let the chunked reader emit a chunk per clipped page; each chunk still
      // has to validate the whole-page payload.
      std::vector<char> chunked_buffer;
      cudf::io::write_parquet(
        cudf::io::parquet_writer_options::builder(cudf::io::sink_info{&chunked_buffer}, expected)
          .metadata(metadata)
          .compression(cudf::io::compression_type::NONE)
          .dictionary_policy(cudf::io::dictionary_policy::NEVER)
          .row_group_size_rows(2)
          .max_page_fragment_size(2));

      CUDF_TEST_EXPECT_TABLES_EQUAL(
        expected,
        read_chunked(buffer_reader_options(chunked_buffer, 0, std::nullopt),
                     /*chunk_read_limit=*/8,
                     /*pass_read_limit=*/0)
          ->view());
      CUDF_TEST_EXPECT_TABLES_EQUAL(cudf::slice(expected, {1, 3}).front(),
                                    read_chunked(buffer_reader_options(chunked_buffer, 1, 2),
                                                 /*chunk_read_limit=*/8,
                                                 /*pass_read_limit=*/0)
                                      ->view());
    }
  };

  run_cases(cudf::test::lists_column_wrapper<uint8_t>{
    {'a', 'b', 'c', 'd'}, {'e', 'f', 'g', 'h'}, {'i', 'j', 'k', 'l'}, {'m', 'n', 'o', 'p'}});

  // nullable column: only the two non-null rows occupy the fixed-width payload
  auto const validity = std::array{true, false, true, false};
  run_cases(cudf::test::lists_column_wrapper<uint8_t>{
    {{'a', 'b', 'c', 'd'}, {'e', 'f', 'g', 'h'}, {'i', 'j', 'k', 'l'}, {'m', 'n', 'o', 'p'}},
    validity.begin()});
}

TEST_F(ParquetReaderTest, FixedLenByteArrayListPageValueCount)
{
  using cudf::io::column_encoding;
  using cudf::io::parquet::Encoding;

  // One list per page puts the empty list on an interior page with a repetition level.
  auto const col = cudf::test::lists_column_wrapper<uint8_t>{
    {{'a', 'b', 'c', 'd'}}, {}, {{'e', 'f', 'g', 'h'}, {'i', 'j', 'k', 'l'}}};
  auto const expected = table_view{{col}};

  for (auto const& [encoding, parquet_encoding] :
       {std::pair{column_encoding::PLAIN, Encoding::PLAIN},
        std::pair{column_encoding::BYTE_STREAM_SPLIT, Encoding::BYTE_STREAM_SPLIT}}) {
    SCOPED_TRACE(std::format("encoding {}", static_cast<int>(encoding)));
    cudf::io::table_input_metadata metadata(expected);
    metadata.column_metadata[0].child(1).set_type_length(4).set_output_as_binary(true).set_encoding(
      encoding);

    std::vector<char> buffer;
    cudf::io::write_parquet(
      cudf::io::parquet_writer_options::builder(cudf::io::sink_info{&buffer}, expected)
        .metadata(metadata)
        .dictionary_policy(cudf::io::dictionary_policy::NEVER)
        .stats_level(cudf::io::statistics_freq::STATISTICS_COLUMN)
        .max_page_size_rows(1)
        .max_page_fragment_size(1));

    auto options = buffer_reader_options(buffer, 0, std::nullopt);
    options.set_column_schema({cudf::io::reader_column_schema{}.add_child(
      cudf::io::reader_column_schema{}.set_convert_binary_to_strings(false))});
    auto sources     = cudf::io::make_datasources(options.get_source());
    auto footers     = cudf::io::read_parquet_footers(sources);
    auto& footer     = footers.front();
    auto const& leaf = footer.schema.back();
    ASSERT_EQ(leaf.type, cudf::io::parquet::Type::FIXED_LEN_BYTE_ARRAY);
    ASSERT_EQ(leaf.max_repetition_level, 1);
    auto& chunk           = footer.row_groups.front().columns.front();
    auto const& encodings = chunk.meta_data.encodings;
    ASSERT_NE(std::ranges::find(encodings, parquet_encoding), encodings.end());
    chunk.offset_index = read_offset_index(sources.front(), chunk);
    chunk.column_index = read_column_index(sources.front(), chunk);
    ASSERT_EQ(chunk.offset_index->page_locations.size(), 3);

    // The empty list has a level entry but no leaf bytes. Make the index report one value
    // to verify the reader counts actual leaves before validating the fixed-width payload.
    ASSERT_TRUE(chunk.column_index->definition_level_histogram.has_value());
    auto& counts               = *chunk.column_index->definition_level_histogram;
    auto const levels_per_page = static_cast<size_t>(leaf.max_definition_level + 1);
    ASSERT_EQ(counts.size(), 3 * levels_per_page);
    auto& middle_page_valids = counts[2 * levels_per_page - 1];
    ASSERT_EQ(middle_page_valids, 0);
    ++middle_page_valids;

    auto const result = cudf::io::read_parquet(std::move(sources), std::move(footers), options);
    CUDF_TEST_EXPECT_TABLES_EQUAL(expected, result.tbl->view());
  }
}

TEST_F(ParquetReaderTest, IndexedFixedLenByteArraySizes)
{
  using cudf::io::column_encoding;
  using cudf::io::statistics_freq;

  // The string column makes the reader load page indexes when available. The middle
  // page contains two fixed-length values in a single list and an empty list.
  auto const lists =
    cudf::test::lists_column_wrapper<uint8_t>{{{'a', 'b', 'c', 'd'}},
                                              {},
                                              {{'e', 'f', 'g', 'h'}, {'i', 'j', 'k', 'l'}},
                                              {},
                                              {{'m', 'n', 'o', 'p'}},
                                              {{'q', 'r', 's', 't'}}};
  auto const validity = std::array{true, false, true, true, false, true};
  auto const flat     = cudf::test::lists_column_wrapper<uint8_t>{
    {{1, 2}, {3, 4}, {5, 6}, {7, 8}, {9, 10}, {11, 12}}, validity.begin()};
  auto const strings =
    cudf::test::strings_column_wrapper{"one", "two", "three", "four", "five", "six"};
  auto const expected = table_view{{lists, flat, strings}};

  for (auto const encoding : {column_encoding::PLAIN, column_encoding::BYTE_STREAM_SPLIT}) {
    SCOPED_TRACE(std::format("encoding {}", static_cast<int>(encoding)));
    cudf::io::table_input_metadata metadata(expected);
    metadata.column_metadata[0].child(1).set_type_length(4).set_output_as_binary(true).set_encoding(
      encoding);
    metadata.column_metadata[1].set_type_length(2).set_output_as_binary(true).set_encoding(
      encoding);

    for (auto const stats :
         {statistics_freq::STATISTICS_COLUMN, statistics_freq::STATISTICS_ROWGROUP}) {
      SCOPED_TRACE(std::format("stats {}", static_cast<int>(stats)));
      std::vector<char> buffer;
      cudf::io::write_parquet(
        cudf::io::parquet_writer_options::builder(cudf::io::sink_info{&buffer}, expected)
          .metadata(metadata)
          .dictionary_policy(cudf::io::dictionary_policy::NEVER)
          .stats_level(stats)
          .max_page_size_rows(2)
          .max_page_fragment_size(2));

      auto const read = [&](cudf::size_type skip, std::optional<cudf::size_type> count) {
        auto options = buffer_reader_options(buffer, skip, count);
        options.set_column_schema(
          {cudf::io::reader_column_schema{}.add_child(
             cudf::io::reader_column_schema{}.set_convert_binary_to_strings(false)),
           {},
           {}});
        return cudf::io::read_parquet(options);
      };
      CUDF_TEST_EXPECT_TABLES_EQUAL(expected, read(0, std::nullopt).tbl->view());
      CUDF_TEST_EXPECT_TABLES_EQUAL(cudf::slice(expected, {1, 5}).front(), read(1, 4).tbl->view());
      CUDF_TEST_EXPECT_TABLES_EQUAL(cudf::slice(expected, {2, 3}).front(), read(2, 1).tbl->view());
      CUDF_TEST_EXPECT_TABLES_EQUAL(cudf::slice(expected, {2, 4}).front(), read(2, 2).tbl->view());
    }
  }
}

namespace {

std::vector<char> write_fixed_len_byte_array_page(table_view input,
                                                  cudf::io::column_encoding encoding)
{
  cudf::io::table_input_metadata metadata(input);
  metadata.column_metadata[0].set_type_length(4).set_output_as_binary(true).set_encoding(encoding);

  std::vector<char> buffer;
  cudf::io::write_parquet(
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{&buffer}, input)
      .metadata(metadata)
      .compression(cudf::io::compression_type::NONE)
      .dictionary_policy(cudf::io::dictionary_policy::NEVER)
      .stats_level(cudf::io::statistics_freq::STATISTICS_COLUMN));
  return buffer;
}

}  // namespace

TEST_F(ParquetReaderTest, FixedLenByteArrayFlatPageValueCount)
{
  using cudf::io::column_encoding;
  using cudf::io::parquet::Encoding;
  auto const validity = std::array{true, false, true};
  auto const col      = cudf::test::lists_column_wrapper<uint8_t>{
    {{'a', 'b', 'c', 'd'}, {'e', 'f', 'g', 'h'}, {'i', 'j', 'k', 'l'}}, validity.begin()};
  auto const expected = table_view{{col}};

  for (auto const& [encoding, parquet_encoding] :
       {std::pair{column_encoding::PLAIN, Encoding::PLAIN},
        std::pair{column_encoding::BYTE_STREAM_SPLIT, Encoding::BYTE_STREAM_SPLIT}}) {
    SCOPED_TRACE(std::format("encoding {}", static_cast<int>(encoding)));
    auto const buffer  = write_fixed_len_byte_array_page(expected, encoding);
    auto const options = buffer_reader_options(buffer, 0, std::nullopt);
    auto sources       = cudf::io::make_datasources(options.get_source());
    auto footers       = cudf::io::read_parquet_footers(sources);
    auto& footer       = footers.front();
    auto const& leaf   = footer.schema.back();
    ASSERT_EQ(leaf.type, cudf::io::parquet::Type::FIXED_LEN_BYTE_ARRAY);
    ASSERT_EQ(leaf.max_repetition_level, 0);
    ASSERT_EQ(leaf.max_definition_level, 1);
    auto& chunk           = footer.row_groups.front().columns.front();
    auto const& encodings = chunk.meta_data.encodings;
    ASSERT_NE(std::ranges::find(encodings, parquet_encoding), encodings.end());
    chunk.offset_index = read_offset_index(sources.front(), chunk);
    chunk.column_index = read_column_index(sources.front(), chunk);
    ASSERT_EQ(chunk.offset_index->page_locations.size(), 1);

    // The index undercounts the two non-null values. Size the output from the actual
    // definition levels so both four-byte values fit.
    ASSERT_TRUE(chunk.column_index->definition_level_histogram.has_value());
    auto& counts = *chunk.column_index->definition_level_histogram;
    ASSERT_EQ(counts.size(), 2);
    ASSERT_EQ(counts.back(), 2);
    --counts.back();

    auto const result = cudf::io::read_parquet(std::move(sources), std::move(footers), options);
    CUDF_TEST_EXPECT_TABLES_EQUAL(expected, result.tbl->view());
  }
}

TEST_F(ParquetReaderTest, TruncatedFixedLenByteArrayLargePageThrows)
{
  using cudf::io::column_encoding;
  using cudf::io::parquet::Encoding;
  // Keep all values on one page spanning several decode batches.
  auto const row      = cudf::test::lists_column_wrapper<uint8_t>{{'a', 'b', 'c', 'd'}};
  auto const input    = cudf::tile(table_view{{row}}, 513);
  auto const expected = input->view();

  for (auto const& [encoding, parquet_encoding] :
       {std::pair{column_encoding::PLAIN, Encoding::PLAIN},
        std::pair{column_encoding::BYTE_STREAM_SPLIT, Encoding::BYTE_STREAM_SPLIT}}) {
    SCOPED_TRACE(std::format("encoding {}", static_cast<int>(encoding)));
    auto buffer           = write_fixed_len_byte_array_page(expected, encoding);
    auto const options    = buffer_reader_options(buffer, 0, std::nullopt);
    auto const sources    = cudf::io::make_datasources(options.get_source());
    auto const footer     = cudf::io::read_parquet_footers(sources).front();
    auto const& chunk     = footer.row_groups.front().columns.front();
    auto const& encodings = chunk.meta_data.encodings;
    ASSERT_NE(std::ranges::find(encodings, parquet_encoding), encodings.end());
    ASSERT_EQ(read_offset_index(sources.front(), chunk).page_locations.size(), 1);
    CUDF_TEST_EXPECT_TABLES_EQUAL(expected, cudf::io::read_parquet(options).tbl->view());

    // The payload divides evenly into six-byte records but holds only 342 of them.
    edit_footer(buffer, [](auto& fmd) { fmd.schema[1].type_length = 6; });
    auto const malformed = buffer_reader_options(buffer, 0, std::nullopt);
    EXPECT_THROW(cudf::io::read_parquet(malformed), cudf::logic_error);
    EXPECT_THROW(std::ignore = cudf::io::chunked_parquet_reader(1 << 20, 0, malformed).read_chunk(),
                 cudf::logic_error);
  }
}

TEST_F(ParquetReaderTest, CorruptPlainStringLengthThrows)
{
  // Cover a partial window, the sequential scan (>64-byte average), and a full-window refill.
  // In the last case, the corrupt prefix is beyond the first 1 KiB of a >2 KiB page.
  for (auto const& [num_rows, string_length, target_row] :
       std::array<std::array<cudf::size_type, 3>, 3>{{{4, 17, 2}, {4, 256, 2}, {128, 17, 64}}}) {
    SCOPED_TRACE(num_rows);
    SCOPED_TRACE(string_length);
    std::vector<std::string> values;
    for (cudf::size_type row = 0; row < num_rows; ++row) {
      auto value = "unique_string_" + std::to_string(row);
      value.resize(string_length, 'x');
      values.push_back(value);
    }
    cudf::test::strings_column_wrapper const col(values.begin(), values.end());
    auto const expected = table_view{{col}};

    std::vector<char> buffer;
    cudf::io::parquet_writer_options out_opts =
      cudf::io::parquet_writer_options::builder(cudf::io::sink_info{&buffer}, expected)
        .compression(cudf::io::compression_type::NONE)
        .dictionary_policy(cudf::io::dictionary_policy::NEVER)
        .row_group_size_rows(num_rows)
        .max_page_size_rows(num_rows)
        .max_page_fragment_size(num_rows);
    cudf::io::write_parquet(out_opts);

    // PLAIN BYTE_ARRAY layout is [4-byte little-endian length][string bytes]... So the 4 bytes
    // immediately preceding a known string value are that value's length prefix. Locate the target
    // string's bytes, then step back sizeof(int32_t) to land on its length prefix.
    auto const& target = values[target_row];
    auto const it      = std::search(buffer.begin(), buffer.end(), target.begin(), target.end());
    ASSERT_NE(it, buffer.end());
    auto const length_pos =
      static_cast<size_t>(std::distance(buffer.begin(), it) - sizeof(int32_t));

    // Sanity check that we found the length prefix: it should hold the real string length.
    int32_t orig_len{};
    std::memcpy(&orig_len, buffer.data() + length_pos, sizeof(orig_len));
    ASSERT_EQ(orig_len, static_cast<int32_t>(target.size()));

    auto const read_opts = cudf::io::parquet_reader_options::builder(
                             cudf::io::source_info{cudf::host_span{
                               reinterpret_cast<std::byte const*>(buffer.data()), buffer.size()}})
                             .build();
    CUDF_TEST_EXPECT_TABLES_EQUAL(expected, cudf::io::read_parquet(read_opts).tbl->view());

    // Overwrite the length prefix with a value that runs past the end of the page. This mimics the
    // real-world corruption where a stray byte shifts the length window, producing a bogus length.
    // The offset preprocessor detects `string_offset + len > dict_size` and must raise
    // decode_error::STRING_DATA_OVERRUN rather than truncating and back-filling empty strings.
    for (int32_t const bad_len : {1'000'000,
                                  -1,
                                  std::numeric_limits<int32_t>::min(),
                                  std::numeric_limits<int32_t>::max()}) {
      SCOPED_TRACE(bad_len);
      std::memcpy(buffer.data() + length_pos, &bad_len, sizeof(bad_len));
      EXPECT_THROW(cudf::io::read_parquet(read_opts), cudf::logic_error);
    }
  }
}

TEST_F(ParquetReaderTest, DictionaryPageStringSizeOverflowThrows)
{
  namespace pq = cudf::io::parquet;

  // Every row references the same 1 MiB dictionary entry, so the file is small but its single data
  // page decodes to 4 GiB of string data, more than a page's 32-bit string size can hold
  auto constexpr num_rows   = 4096;
  auto constexpr string_len = int32_t{1} << 20;

  // PLAIN dictionary page with one entry: [4-byte length][string bytes]
  std::vector<uint8_t> dict_body(sizeof(int32_t) + string_len, 'x');
  std::memcpy(dict_body.data(), &string_len, sizeof(string_len));

  // RLE_DICTIONARY data page: a 1-bit index width, then one RLE run of `num_rows` zero indices
  std::vector<uint8_t> data_body{1};
  append_uleb128(data_body, num_rows << 1);
  data_body.push_back(0);

  // With the size in the offset index, the reader takes it from there instead of computing it
  auto constexpr total_bytes = int64_t{num_rows} * string_len;
  for (auto const unencoded_bytes : {std::optional<int64_t>{}, std::optional{total_bytes}}) {
    auto const file      = wrap_single_page_parquet(data_body,
                                               num_rows,
                                               pq::Type::BYTE_ARRAY,
                                               pq::Encoding::RLE_DICTIONARY,
                                               true,
                                               dict_body,
                                               1,
                                               unencoded_bytes);
    auto const read_opts = delta_fixture_reader_options(file, 0, std::nullopt);
    EXPECT_THROW(cudf::io::read_parquet(read_opts), cudf::logic_error);

    // The chunked reader computes string sizes in a separate preprocessing step
    EXPECT_THROW(
      {
        auto reader =
          cudf::io::chunked_parquet_reader(std::size_t{1} << 30, std::size_t{1} << 30, read_opts);
        while (reader.has_next()) {
          std::ignore = reader.read_chunk();
        }
      },
      cudf::logic_error);
  }
}

TEST_F(ParquetReaderTest, DictionaryIndexWidthTooLargeThrows)
{
  namespace pq = cudf::io::parquet;

  auto constexpr num_rows   = 4;
  auto constexpr string_len = int32_t{3};

  // PLAIN dictionary page with one entry: [4-byte length][string bytes]
  std::vector<uint8_t> dict_body(sizeof(int32_t) + string_len, 'x');
  std::memcpy(dict_body.data(), &string_len, sizeof(string_len));

  // RLE_DICTIONARY data page whose index width byte exceeds the 32-bit maximum
  std::vector<uint8_t> data_body{33};
  append_uleb128(data_body, num_rows << 1);
  data_body.insert(data_body.end(), 5, 0);

  auto const file = wrap_single_page_parquet(
    data_body, num_rows, pq::Type::BYTE_ARRAY, pq::Encoding::RLE_DICTIONARY, true, dict_body, 1);
  auto const read_opts = delta_fixture_reader_options(file, 0, std::nullopt);
  EXPECT_THROW(cudf::io::read_parquet(read_opts), cudf::logic_error);

  // The chunked reader computes string sizes while preparing the first chunk, before decoding, so
  // the width must be rejected there rather than by the decode kernel
  auto reader =
    cudf::io::chunked_parquet_reader(std::size_t{1} << 30, std::size_t{1} << 30, read_opts);
  EXPECT_THROW(std::ignore = reader.has_next(), cudf::logic_error);
}

template <typename T>
struct ParquetReaderDecimalWidthTest : public ParquetReaderTest {
  static constexpr auto scale = numeric::scale_type{-2};

  /**
   * @brief Creates INT32, INT64 and FLBA decimal columns of the same values truncated to each type
   */
  static std::unique_ptr<cudf::table> create_fixed_width_decimals_table()
  {
    // -600 and -1 are sign extended when widened, and 2^40 + 5 and 2^100 + 5 read as 5 when
    // narrowed below their stored type
    auto const distinct = std::vector<__int128_t>{-(__int128_t{1} << 100) - 7,
                                                  -600,
                                                  -1,
                                                  0,
                                                  5,
                                                  7,
                                                  999'999'999,
                                                  (__int128_t{1} << 40) + 5,
                                                  (__int128_t{1} << 100) + 5};
    // Values repeat so that dictionaries pay off
    auto values = std::vector<__int128_t>{};
    for (auto i = 0; i < 100; ++i) {
      values.insert(values.end(), distinct.begin(), distinct.end());
    }
    auto const validity = cudf::detail::make_counting_transform_iterator(
      0, [&](auto i) { return i % distinct.size() != 3; });
    auto columns   = std::vector<std::unique_ptr<cudf::column>>{};
    auto const add = [&]<typename Rep>() {
      auto const reps = std::vector<Rep>(values.begin(), values.end());
      columns.push_back(
        cudf::test::fixed_point_column_wrapper<Rep>(reps.begin(), reps.end(), validity, scale)
          .release());
    };
    add.template operator()<int32_t>();
    add.template operator()<int64_t>();
    add.template operator()<__int128_t>();
    return std::make_unique<cudf::table>(std::move(columns));
  }

  /**
   * @brief Writes `table` with `encoding` where the physical type supports it and returns the file
   * path
   */
  static std::string write_decimals_table(
    cudf::table_view table,
    cudf::io::column_encoding encoding = cudf::io::column_encoding::USE_DEFAULT)
  {
    auto metadata = cudf::io::table_input_metadata{table};
    for (auto col = 0; col < table.num_columns(); ++col) {
      // FLBA does not support DELTA_BINARY_PACKED
      if (encoding != cudf::io::column_encoding::DELTA_BINARY_PACKED or
          table.column(col).type().id() != cudf::type_id::DECIMAL128) {
        metadata.column_metadata[col].set_encoding(encoding);
      }
    }
    auto const filepath = temp_env->get_temp_filepath("DecimalWidth.parquet");
    cudf::io::write_parquet(
      cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, table)
        .metadata(std::move(metadata))
        .build());
    return filepath;
  }

  /**
   * @brief Creates the columns of `table` cast to the `decimal_width` T
   */
  static std::unique_ptr<cudf::table> create_expected_table(cudf::table_view table)
  {
    auto columns = std::vector<std::unique_ptr<cudf::column>>{};
    for (auto const& col : table) {
      columns.push_back(cudf::cast(col, cudf::data_type{cudf::type_to_id<T>(), scale}));
    }
    return std::make_unique<cudf::table>(std::move(columns));
  }
};

TYPED_TEST_SUITE(ParquetReaderDecimalWidthTest, cudf::test::FixedPointTypes);

TYPED_TEST(ParquetReaderDecimalWidthTest, ReadValues)
{
  using cudf::io::column_encoding;
  using cudf::io::parquet::Encoding;
  auto const table    = TestFixture::create_fixed_width_decimals_table();
  auto const expected = TestFixture::create_expected_table(table->view());
  for (auto const [encoding, parquet_encoding] :
       {std::pair{column_encoding::PLAIN, Encoding::PLAIN},
        std::pair{column_encoding::DICTIONARY, Encoding::PLAIN_DICTIONARY},
        std::pair{column_encoding::DELTA_BINARY_PACKED, Encoding::DELTA_BINARY_PACKED},
        std::pair{column_encoding::BYTE_STREAM_SPLIT, Encoding::BYTE_STREAM_SPLIT}}) {
    SCOPED_TRACE(std::format("encoding {}", static_cast<int>(encoding)));
    auto const filepath = TestFixture::write_decimals_table(table->view(), encoding);

    // The writer falls back to other encodings rather than failing, so check it used this one
    auto const footer =
      cudf::io::read_parquet_footers(cudf::io::make_datasources(cudf::io::source_info{filepath}))
        .front();
    for (auto const& column : footer.row_groups[0].columns) {
      if (encoding == column_encoding::DELTA_BINARY_PACKED and
          column.meta_data.type == cudf::io::parquet::Type::FIXED_LEN_BYTE_ARRAY) {
        continue;
      }
      auto const& encodings = column.meta_data.encodings;
      EXPECT_NE(std::ranges::find(encodings, parquet_encoding), encodings.end());
    }

    auto const result = cudf::io::read_parquet(
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
        .decimal_width(cudf::type_to_id<TypeParam>())
        .build());
    CUDF_TEST_EXPECT_TABLES_EQUAL(expected->view(), result.tbl->view());
  }
}

TYPED_TEST(ParquetReaderDecimalWidthTest, FilterRows)
{
  auto const table    = TestFixture::create_fixed_width_decimals_table();
  auto const expected = TestFixture::create_expected_table(table->view());
  auto const filepath = TestFixture::write_decimals_table(table->view());

  // Rows that read as 5 match, including ones truncated to it
  auto literal_value = cudf::fixed_point_scalar<TypeParam>(5, TestFixture::scale);
  auto const literal = cudf::ast::literal(literal_value);
  for (auto col = 0; col < table->num_columns(); ++col) {
    SCOPED_TRACE(std::format("column {}", col));
    auto const col_ref = cudf::ast::column_reference(col);
    auto const filter  = cudf::ast::operation(cudf::ast::ast_operator::EQUAL, col_ref, literal);
    auto const options = cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
                           .decimal_width(cudf::type_to_id<TypeParam>())
                           .filter(filter)
                           .build();
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(
      cudf::apply_retention_mask(*expected, cudf::compute_column(*expected, filter)->view())
        ->view(),
      cudf::io::read_parquet(options).tbl->view());
  }
}

TYPED_TEST(ParquetReaderDecimalWidthTest, InvalidOptionsThrow)
{
  EXPECT_THROW(cudf::io::parquet_reader_options::builder().decimal_width(cudf::type_id::INT64),
               std::invalid_argument);

  auto const table    = TestFixture::create_fixed_width_decimals_table();
  auto const filepath = TestFixture::write_decimals_table(table->view());

  // Literals of a stored type other than T do not match the columns read as T
  auto const expect_throw = [&]<typename Stored>(cudf::size_type col) {
    if constexpr (not cuda::std::is_same_v<Stored, TypeParam>) {
      auto literal_value = cudf::fixed_point_scalar<Stored>(5, TestFixture::scale);
      auto const literal = cudf::ast::literal(literal_value);
      auto const col_ref = cudf::ast::column_reference(col);
      auto const filter  = cudf::ast::operation(cudf::ast::ast_operator::EQUAL, col_ref, literal);
      auto const options =
        cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
          .decimal_width(cudf::type_to_id<TypeParam>())
          .filter(filter)
          .build();
      EXPECT_THROW(std::ignore = cudf::io::read_parquet(options), cudf::logic_error);
    }
  };
  expect_throw.template operator()<numeric::decimal32>(0);
  expect_throw.template operator()<numeric::decimal64>(1);
  expect_throw.template operator()<numeric::decimal128>(2);
}

TEST_F(ParquetReaderTest, CaseInsensitiveColumnSelection)
{
  auto col0 = cudf::test::fixed_width_column_wrapper<int32_t>{1, 2, 3, 4, 5};
  auto col1 = cudf::test::fixed_width_column_wrapper<int32_t>{10, 20, 30, 40, 50};
  auto col2 = cudf::test::fixed_width_column_wrapper<int32_t>{100, 200, 300, 400, 500};
  cudf::table_view tbl{{col0, col1, col2}};

  auto filepath =
    write_parquet_temp_file(tbl, "CaseInsensitiveColumnSelection.parquet", {"col0", "äpfel", "k"});

  // Case-sensitive: "col0" and "äpfel" are ignored
  {
    auto read_opts =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath}).build();
    read_opts.set_column_names({"Col0", "ÄPFEL"});
    // ignore_missing_columns defaults to true, so result should be empty
    auto result = cudf::io::read_parquet(read_opts);
    EXPECT_EQ(result.tbl->view().num_columns(), 0);
  }

  // Case-insensitive: "Col0" -> "col0"
  {
    auto read_opts = cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
                       .case_sensitive_names(false)
                       .build();
    read_opts.set_column_names({"Col0"});
    auto result = cudf::io::read_parquet(read_opts);
    ASSERT_EQ(result.tbl->view().num_columns(), 1);
    // Output column name should be the file's original name "col0"
    EXPECT_EQ(result.metadata.schema_info[0].name, "col0");
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result.tbl->view().column(0), col0);
  }

  // Skip the remaining tests if the C.UTF-8 locale is unavailable
  try {
    std::ignore = std::locale("C.UTF-8");
  } catch (std::runtime_error const&) {
    GTEST_SKIP() << "C.UTF-8 locale unavailable";
  }

  // Case-insensitive: "COL0" -> "col0", "ÄPFEL" -> "äpfel", KELVIN SIGN (U+212A) -> "k"
  {
    auto read_opts = cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
                       .case_sensitive_names(false)
                       .build();
    read_opts.set_column_names({"COL0", "ÄPFEL", "\u212A"});
    auto result = cudf::io::read_parquet(read_opts);
    ASSERT_EQ(result.tbl->view().num_columns(), 3);
    EXPECT_EQ(result.metadata.schema_info[0].name, "col0");
    EXPECT_EQ(result.metadata.schema_info[1].name, "äpfel");
    EXPECT_EQ(result.metadata.schema_info[2].name, "k");
    CUDF_TEST_EXPECT_TABLES_EQUAL(result.tbl->view(), tbl);
  }

  // Case-insensitive filter referencing a non-ASCII column name
  {
    auto const col_ref = cudf::ast::column_name_reference("ÄpFeL");
    auto scalar        = cudf::numeric_scalar<int32_t>(30, true);
    auto literal       = cudf::ast::literal(scalar);
    auto filter_expr = cudf::ast::operation(cudf::ast::ast_operator::LESS_EQUAL, col_ref, literal);
    auto const predicate =
      cudf::test::fixed_width_column_wrapper<bool>{true, true, true, false, false}.release();
    auto const expected = cudf::apply_retention_mask(tbl, predicate->view());

    auto const read_opts =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
        .case_sensitive_names(false)
        .filter(filter_expr)
        .build();
    auto const read = cudf::io::read_parquet(read_opts).tbl;
    CUDF_TEST_EXPECT_TABLES_EQUAL(read->view(), expected->view());
  }
}

TEST_F(ParquetReaderTest, DuplicateColumnSelection)
{
  auto col0 = cudf::test::fixed_width_column_wrapper<int32_t>{1, 2, 3, 4, 5};
  auto col1 = cudf::test::fixed_width_column_wrapper<int32_t>{10, 20, 30, 40, 50};
  auto col2 = cudf::test::strings_column_wrapper{"a", "b", "c", "d", "e"};
  cudf::table_view tbl{{col0, col1, col2}};

  auto filepath = write_parquet_temp_file(tbl, "DuplicateColumnSelection.parquet", {"a", "b", "A"});

  {
    auto const col_ref = cudf::ast::column_name_reference("A");
    auto scalar        = cudf::numeric_scalar<int32_t>(3, true);
    auto literal       = cudf::ast::literal(scalar);
    auto filter_expr = cudf::ast::operation(cudf::ast::ast_operator::LESS_EQUAL, col_ref, literal);
    auto const predicate =
      cudf::test::fixed_width_column_wrapper<bool>{true, true, true, false, false}.release();
    auto const expected = cudf::apply_retention_mask(tbl.select({0, 1}), predicate->view());

    auto const read_opts =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
        .case_sensitive_names(false)
        .column_names({"A", "b"})
        .filter(filter_expr)
        .build();
    auto const read = cudf::io::read_parquet(read_opts).tbl;
    CUDF_TEST_EXPECT_TABLES_EQUAL(read->view(), expected->view());
  }

  {
    auto const col_ref = cudf::ast::column_name_reference("A");
    auto scalar        = cudf::string_scalar("c", true);
    auto literal       = cudf::ast::literal(scalar);
    auto filter_expr = cudf::ast::operation(cudf::ast::ast_operator::LESS_EQUAL, col_ref, literal);

    auto const read_opts =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
        .case_sensitive_names(false)
        .filter(filter_expr)
        .column_names({"A", "b"})
        .build();
    EXPECT_THROW(cudf::io::read_parquet(read_opts), cudf::logic_error);
  }
}

TEST_F(ParquetReaderTest, CaseInsensitiveIndices)
{
  auto col0 = cudf::test::fixed_width_column_wrapper<int32_t>{1, 2, 3, 4, 5};
  auto col1 = cudf::test::strings_column_wrapper{"a", "b", "c", "d", "e"};
  cudf::table_view tbl{{col0, col1}};

  auto filepath = write_parquet_temp_file(tbl, "CaseInsensitiveIndices.parquet", {"a", "A"});

  auto const read_indices = [&](std::vector<cudf::size_type> const& indices) {
    auto const read_opts =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
        .case_sensitive_names(false)
        .column_indices(indices)
        .build();
    return cudf::io::read_parquet(read_opts);
  };

  // Filter `a == 3` by name
  auto const col_ref   = cudf::ast::column_name_reference("a");
  auto scalar          = cudf::numeric_scalar<int32_t>(3);
  auto const literal   = cudf::ast::literal(scalar);
  auto const filter    = cudf::ast::operation(cudf::ast::ast_operator::EQUAL, col_ref, literal);
  auto const predicate = cudf::test::fixed_width_column_wrapper<bool>{0, 0, 1, 0, 0}.release();
  auto const expected  = cudf::apply_retention_mask(tbl, predicate->view());
  auto const read_indices_with_filter = [&](std::vector<cudf::size_type> const& indices) {
    auto const read_opts =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
        .case_sensitive_names(false)
        .column_indices(indices)
        .filter(filter)
        .build();
    return cudf::io::read_parquet(read_opts);
  };

  // Index 1 selects `A`, not its first case-insensitive match `a`
  {
    auto const result = read_indices({1});
    ASSERT_EQ(result.tbl->num_columns(), 1);
    EXPECT_EQ(result.metadata.schema_info[0].name, "A");
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result.tbl->get_column(0), col1);
  }

  // The filter column `a` is read although `A` is selected
  {
    auto const result = read_indices_with_filter({1});
    ASSERT_EQ(result.tbl->num_columns(), 1);
    EXPECT_EQ(result.metadata.schema_info[0].name, "A");
    CUDF_TEST_EXPECT_TABLES_EQUAL(result.tbl->view(), expected->select({1}));
  }
}

TEST_F(ParquetReaderTest, CaseInsensitiveMismatchedSchemas)
{
  auto const read_column = [](std::vector<std::string> const& filepaths, std::string const& name) {
    auto const options = cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepaths})
                           .allow_mismatched_pq_schemas(true)
                           .case_sensitive_names(false)
                           .column_names({name})
                           .build();
    return cudf::io::read_parquet(options);
  };

  auto const col0 = cudf::test::fixed_width_column_wrapper<int32_t>{1, 2};
  auto const col1 = cudf::test::fixed_width_column_wrapper<int32_t>{10, 20};
  auto const col2 = cudf::test::fixed_width_column_wrapper<int32_t>{30, 40};
  auto const col3 = cudf::test::fixed_width_column_wrapper<int32_t>{3, 4};

  auto const both_path0 = write_parquet_temp_file(
    cudf::table_view{{col0, col1}}, "CaseInsensitiveMismatchedBoth0.parquet", {"A", "a"});
  auto const both_path1 = write_parquet_temp_file(
    cudf::table_view{{col2, col3}}, "CaseInsensitiveMismatchedBoth1.parquet", {"a", "A"});
  auto const lower_path = write_parquet_temp_file(
    cudf::table_view{{col2}}, "CaseInsensitiveMismatchedLower.parquet", {"a"});
  auto const upper_path = write_parquet_temp_file(
    cudf::table_view{{col0}}, "CaseInsensitiveMismatchedUpper.parquet", {"A"});

  // `A` matches `a` in the other source ignoring case
  {
    auto const result   = read_column({upper_path, lower_path}, "A");
    auto const expected = cudf::test::fixed_width_column_wrapper<int32_t>{1, 2, 30, 40};
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result.tbl->view().column(0), expected);
  }

  // `A` is ambiguous in both or either source, in any source order
  EXPECT_THROW(std::ignore = read_column({upper_path, both_path1}, "A"), std::invalid_argument);
  EXPECT_THROW(std::ignore = read_column({both_path0, lower_path}, "A"), std::invalid_argument);

  // `AB` matches both `Ab` and `ab` in the other source ignoring case
  auto const ab_path0 = write_parquet_temp_file(
    cudf::table_view{{col0}}, "CaseInsensitiveMismatchedAB0.parquet", {"AB"});
  auto const ab_path1 = write_parquet_temp_file(
    cudf::table_view{{col2, col3}}, "CaseInsensitiveMismatchedAB1.parquet", {"Ab", "ab"});
  EXPECT_THROW(std::ignore = read_column({ab_path0, ab_path1}, "AB"), std::invalid_argument);
}

template <typename T>
struct ParquetFilterPushdownTimestampPrecisions : public ParquetReaderTest {};
using SupportedTimestampTypes =
  cudf::test::Types<cudf::timestamp_ms, cudf::timestamp_us, cudf::timestamp_ns>;
TYPED_TEST_SUITE(ParquetFilterPushdownTimestampPrecisions, SupportedTimestampTypes);

TYPED_TEST(ParquetFilterPushdownTimestampPrecisions, AllPrecisions)
{
  using NativeTimestamp = TypeParam;
  using NativeDuration  = typename NativeTimestamp::duration;

  constexpr auto native_type        = cudf::type_to_id<NativeTimestamp>();
  constexpr auto num_rows           = 20000;
  constexpr auto rows_per_row_group = 5000;
  static_assert(num_rows % rows_per_row_group == 0,
                "num_rows must be a multiple of rows_per_row_group");

  constexpr auto tick_offset = int64_t{num_rows / 2} * 100;
  auto iter                  = cudf::detail::make_counting_transform_iterator(
    0, [](auto i) { return NativeTimestamp{NativeDuration{i * 100 - tick_offset}}; });
  auto const ts_col =
    cudf::test::fixed_width_column_wrapper<NativeTimestamp>(iter, iter + num_rows).release();
  auto const written_table = cudf::table_view{{ts_col->view()}};

  // Write file at native precision
  auto const filepath = temp_env->get_temp_filepath("TimestampFilterAllPrec.parquet");
  {
    auto const out_opts =
      cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, written_table)
        .metadata(cudf::io::table_input_metadata(written_table))
        .row_group_size_rows(rows_per_row_group)
        .stats_level(cudf::io::statistics_freq::STATISTICS_ROWGROUP)
        .build();
    cudf::io::write_parquet(out_opts);
  }

  auto const dispatch_timestamp = [](cudf::type_id id, auto&& fn) {
    switch (id) {
      case cudf::type_id::TIMESTAMP_MILLISECONDS:
        return fn.template operator()<cudf::timestamp_ms>();
      case cudf::type_id::TIMESTAMP_MICROSECONDS:
        return fn.template operator()<cudf::timestamp_us>();
      case cudf::type_id::TIMESTAMP_NANOSECONDS:
        return fn.template operator()<cudf::timestamp_ns>();
      default: CUDF_FAIL("Unexpected timestamp type");
    }
  };

  // Test filter pushdown with all output timestamp precisions
  for (auto const target_type : {cudf::type_id::TIMESTAMP_MILLISECONDS,
                                 cudf::type_id::TIMESTAMP_MICROSECONDS,
                                 cudf::type_id::TIMESTAMP_NANOSECONDS}) {
    // Compute filter threshold: value at row (num_rows / 2) in native ticks, converted to output
    // ticks. With the negative tick offset applied to the iterator, this threshold is 0
    auto const threshold_native = int64_t{num_rows / 2} * 100 - tick_offset;
    auto const scale            = static_cast<double>(cudf::io::detail::to_clockrate(target_type)) /
                       static_cast<double>(cudf::io::detail::to_clockrate(native_type));
    auto const threshold_output = static_cast<int64_t>(threshold_native * scale);

    // Build filter: ts >= threshold_output (in output precision)
    auto result = dispatch_timestamp(target_type, [&]<typename OutputTimestamp>() {
      using OutputDuration = typename OutputTimestamp::duration;
      auto scalar_val =
        cudf::timestamp_scalar<OutputTimestamp>(OutputTimestamp{OutputDuration{threshold_output}});
      auto literal = cudf::ast::literal(scalar_val);
      auto col_ref = cudf::ast::column_reference(0);
      auto filter_gte =
        cudf::ast::operation(cudf::ast::ast_operator::GREATER_EQUAL, col_ref, literal);

      auto read_opts = cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
                         .timestamp_type(cudf::data_type{target_type})
                         .filter(filter_gte)
                         .build();
      return cudf::io::read_parquet(read_opts).tbl;
    });

    // Expect rows from written_table in range [num_rows / 2, num_rows) casted to the target
    // timestamp type
    EXPECT_EQ(result->view().column(0).type().id(), target_type);
    auto const written_table_chunk = cudf::split(written_table, {num_rows / 2}).back();
    auto const expected = cudf::cast(written_table_chunk.column(0), cudf::data_type{target_type});
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view().column(0), expected->view());
  }
}

struct ParquetStatsDecoder : cudf::io::parquet::detail::stats_caster_base {
  template <typename T>
  static T decode(std::initializer_list<uint8_t> bytes,
                  cudf::io::parquet::Type type = cudf::io::parquet::Type::FIXED_LEN_BYTE_ARRAY)
  {
    return convert<T>(bytes.begin(), bytes.size(), type);
  }

  template <typename T>
  static T decode_int96(int64_t nanos, int32_t julian_days)
  {
    auto const bytes = to_int96_bytes({nanos, julian_days});
    return convert<T>(bytes.data(), bytes.size(), cudf::io::parquet::Type::INT96);
  }
};

TEST_F(ParquetReaderTest, DecodeInt96Stats)
{
  // 1969-12-31T23:59:58.999999999, flooring to each output unit
  auto constexpr nanos       = int64_t{86'398'999'999'999};
  auto constexpr julian_days = int32_t{2'440'587};
  EXPECT_EQ(ParquetStatsDecoder::decode_int96<cudf::timestamp_ns>(nanos, julian_days),
            cudf::timestamp_ns{cudf::duration_ns{-1'000'000'001}});
  EXPECT_EQ(ParquetStatsDecoder::decode_int96<cudf::timestamp_us>(nanos, julian_days),
            cudf::timestamp_us{cudf::duration_us{-1'000'001}});
  EXPECT_EQ(ParquetStatsDecoder::decode_int96<cudf::timestamp_ms>(nanos, julian_days),
            cudf::timestamp_ms{cudf::duration_ms{-1'001}});
  EXPECT_EQ(ParquetStatsDecoder::decode_int96<cudf::timestamp_s>(nanos, julian_days),
            cudf::timestamp_s{cudf::duration_s{-2}});

  // The `timestamp_ns` limits, whose midnight overflows at the minimum, and their neighbors
  using cudf::io::parquet::detail::int96_fits_duration;
  auto constexpr min_nanos = int64_t{763'145'224'192};
  auto constexpr min_days  = int32_t{2'333'836};
  auto constexpr max_nanos = int64_t{85'636'854'775'807};
  auto constexpr max_days  = int32_t{2'547'339};
  EXPECT_EQ(ParquetStatsDecoder::decode_int96<cudf::timestamp_ns>(min_nanos, min_days),
            cudf::timestamp_ns::min());
  EXPECT_EQ(ParquetStatsDecoder::decode_int96<cudf::timestamp_ns>(max_nanos, max_days),
            cudf::timestamp_ns::max());
  EXPECT_TRUE(int96_fits_duration<cudf::duration_ns>(min_nanos, min_days));
  EXPECT_TRUE(int96_fits_duration<cudf::duration_ns>(max_nanos, max_days));
  EXPECT_FALSE(int96_fits_duration<cudf::duration_ns>(min_nanos - 1, min_days));
  EXPECT_FALSE(int96_fits_duration<cudf::duration_ns>(max_nanos + 1, max_days));
  // Coarser units have a wider range
  EXPECT_TRUE(int96_fits_duration<cudf::duration_us>(min_nanos - 1, min_days));

  EXPECT_THROW(
    ParquetStatsDecoder::decode<cudf::timestamp_ns>({0x00}, cudf::io::parquet::Type::INT96),
    cudf::logic_error);
}

TEST_F(ParquetReaderTest, DecodeVariableWidthDecimalStats)
{
  EXPECT_EQ(ParquetStatsDecoder::decode<int32_t>({0x64}), 100);
  EXPECT_EQ(ParquetStatsDecoder::decode<int32_t>({0x00, 0xc8}), 200);
  EXPECT_EQ(ParquetStatsDecoder::decode<int32_t>({0xfe, 0x0c}), -500);
  EXPECT_EQ(ParquetStatsDecoder::decode<int32_t>({0xff, 0xff, 0xfe, 0x0c}), -500);
  EXPECT_EQ(ParquetStatsDecoder::decode<int64_t>({0xfd, 0x44}), -700);

  using d128 = numeric::decimal128;
  EXPECT_EQ(ParquetStatsDecoder::decode<d128>({0xfd, 0x44}), d128{d128::rep{-700}});
  EXPECT_EQ(ParquetStatsDecoder::decode<d128::rep>({0xfe, 0x0c}), d128::rep{-500});
  EXPECT_EQ(ParquetStatsDecoder::decode<int32_t>({0xfe, 0x0c}, cudf::io::parquet::Type::BYTE_ARRAY),
            -500);
  // Wider values (e.g. a narrower `decimal_width`) keep their low bytes
  EXPECT_EQ(ParquetStatsDecoder::decode<int32_t>({0xff, 0xff, 0xff, 0xfe, 0x0c}), -500);
  EXPECT_EQ(ParquetStatsDecoder::decode<int32_t>({0x01, 0x00, 0x00, 0x00, 0x05}), 5);
}

TEST_F(ParquetReaderTest, SourceIndexColumn)
{
  auto constexpr num_rows = 3;
  auto col0               = cudf::test::fixed_width_column_wrapper<int32_t>(
    cuda::counting_iterator<int32_t>{0}, cuda::counting_iterator<int32_t>{num_rows});
  auto col1 = cudf::test::fixed_width_column_wrapper<int64_t>(
    cuda::counting_iterator<int64_t>{0}, cuda::counting_iterator<int64_t>{num_rows});
  auto table = cudf::table_view{{col0, col1}};

  auto filepath = temp_env->get_temp_filepath("SourceIndexNoFilter.parquet");
  cudf::io::write_parquet(
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, table).build());

  auto const test_source_index_column = [&](auto num_sources) {
    auto const sources = std::vector<std::string>(num_sources, filepath);
    auto read_opts     = cudf::io::parquet_reader_options::builder(cudf::io::source_info(sources))
                       .prepend_source_index_column(true)
                       .build();
    auto const read = cudf::io::read_parquet(read_opts);
    EXPECT_EQ(read.tbl->num_columns(), table.num_columns() + 1);
    EXPECT_EQ(read.metadata.schema_info.front().name, "source_index");

    auto const src_index = cudf::detail::make_counting_transform_iterator(
      0, [](cudf::size_type i) { return i / num_rows; });
    auto const expected = cudf::test::fixed_width_column_wrapper<cudf::size_type>(
      src_index, src_index + num_sources * num_rows);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(read.tbl->view().column(0), expected);
    // The data columns are the single source file tiled `num_sources` times
    auto const tiled = cudf::tile(table, num_sources);
    CUDF_TEST_EXPECT_TABLES_EQUAL(read.tbl->select({1, 2}), tiled->view());

    // Use filter `col0 < 2` so only rows {0, 1} from each source are read
    auto scalar  = cudf::numeric_scalar<cudf::size_type>(2);
    auto literal = cudf::ast::literal(scalar);
    auto col_ref = cudf::ast::column_reference(0);
    auto filter  = cudf::ast::operation(cudf::ast::ast_operator::LESS, col_ref, literal);

    read_opts.set_filter(filter);
    auto const read_filtered = cudf::io::read_parquet(read_opts);
    auto const filtered_src_index =
      cudf::detail::make_counting_transform_iterator(0, [](cudf::size_type i) { return i / 2; });
    auto const filtered_expected = cudf::test::fixed_width_column_wrapper<cudf::size_type>(
      filtered_src_index, filtered_src_index + num_sources * 2);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(read_filtered.tbl->view().column(0), filtered_expected);
  };

  test_source_index_column(1);
  test_source_index_column(5);
}

TEST_F(ParquetReaderTest, SourceIndexSelectedRead)
{
  auto write_parquet = [](auto const& filepath, auto const& col) {
    auto constexpr rows_per_row_group = 2;
    auto const write_opts = cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath},
                                                                      cudf::table_view{{col}})
                              .row_group_size_rows(rows_per_row_group)
                              .max_page_size_rows(rows_per_row_group)
                              .max_page_fragment_size(rows_per_row_group)
                              .build();
    cudf::io::write_parquet(write_opts);
  };

  auto col0      = cudf::test::fixed_width_column_wrapper<int32_t>{0, 1, 2, 3};
  auto filepath0 = temp_env->get_temp_filepath("SourceIndexSelectedRead0.parquet");
  write_parquet(filepath0, col0);

  auto col1      = cudf::test::fixed_width_column_wrapper<int32_t>{10, 11, 12, 13};
  auto filepath1 = temp_env->get_temp_filepath("SourceIndexSelectedRead1.parquet");
  write_parquet(filepath1, col1);

  auto source = cudf::io::source_info{std::vector<std::string>{filepath0, filepath1}};

  auto expected_values = cudf::test::fixed_width_column_wrapper<int32_t>{2, 3, 10, 11};
  auto expected_source = cudf::test::fixed_width_column_wrapper<cudf::size_type>{0, 0, 1, 1};
  auto expected        = cudf::table_view{{expected_source, expected_values}};

  // Test with row bounds
  {
    auto const read_opts = cudf::io::parquet_reader_options::builder(source)
                             .skip_rows(2)
                             .num_rows(4)
                             .prepend_source_index_column(true)
                             .build();
    CUDF_TEST_EXPECT_TABLES_EQUAL(cudf::io::read_parquet(read_opts).tbl->view(), expected);
  }

  // Test with row group selection
  {
    auto const read_opts = cudf::io::parquet_reader_options::builder(source)
                             .row_groups({{1}, {0}})
                             .prepend_source_index_column(true)
                             .build();
    CUDF_TEST_EXPECT_TABLES_EQUAL(cudf::io::read_parquet(read_opts).tbl->view(), expected);
  }
}

TEST_F(ParquetReaderTest, MismatchedSchemaFilterColumnCollision)
{
  // Different-type collision: source 0's double `price` lands on source 1's int64 `id`.
  auto const id_a    = column_wrapper<int64_t>{1, 2, 3};
  auto const price_a = column_wrapper<double>{50.0, 150.0, 75.0};
  cudf::table_view const table_a{{id_a, price_a}};
  auto const path_a =
    write_parquet_temp_file(table_a, "MismatchCollisionA.parquet", {"id", "price"}, {1, 2});

  auto const category_b = column_wrapper<cudf::string_view>{"x", "y", "z"};
  auto const id_b       = column_wrapper<int64_t>{1000, 1001, 1002};
  auto const price_b    = column_wrapper<double>{40.0, 200.0, 99.0};
  cudf::table_view const table_b{{category_b, id_b, price_b}};
  auto const path_b = write_parquet_temp_file(
    table_b, "MismatchCollisionB.parquet", {"category", "id", "price"}, {3, 1, 2});

  auto value  = cudf::numeric_scalar<double>(100.0);
  auto lit    = cudf::ast::literal(value);
  auto col    = cudf::ast::column_name_reference("price");
  auto filter = cudf::ast::operation(cudf::ast::ast_operator::LESS, col, lit);

  auto const exp_id    = column_wrapper<int64_t>{1, 3, 1000, 1002};
  auto const exp_price = column_wrapper<double>{50.0, 75.0, 40.0, 99.0};
  cudf::table_view const expected{{exp_id, exp_price}};

  {
    auto const opts =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{{path_a, path_b}})
        .allow_mismatched_pq_schemas(true)
        .column_names({"id", "price"})
        .filter(filter)
        .build();
    auto const result = cudf::io::read_parquet(opts);
    CUDF_TEST_EXPECT_TABLES_EQUAL(expected, result.tbl->view());
  }
  {
    auto const opts =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{{path_a, path_b}})
        .allow_mismatched_pq_schemas(true)
        .column_field_ids({1, 2})
        .filter(filter)
        .build();
    auto const result = cudf::io::read_parquet(opts);
    CUDF_TEST_EXPECT_TABLES_EQUAL(expected, result.tbl->view());
  }
}

TEST_F(ParquetReaderTest, MismatchedSchemaFilterSameTypeCollisionWrongResult)
{
  // Same-type collision: source 0's int64 `a` (field_id: 1) lands on source 1's int64 `b`
  // (field_id: 2).
  auto const a_a = column_wrapper<int64_t>{1, 2, 3};
  auto const b_a = column_wrapper<int64_t>{7, 8, 9};
  cudf::table_view const table_a{{a_a, b_a}};
  auto const path_a =
    write_parquet_temp_file(table_a, "MismatchSameTypeA.parquet", {"a", "b"}, {1, 2});

  auto const b_b = column_wrapper<int64_t>{1000, 2000, 3000};  // B's `b` lands at a's index
  auto const a_b = column_wrapper<int64_t>{10, 20, 30};        // B's `a` (all < 100)
  cudf::table_view const table_b{{b_b, a_b}};
  auto const path_b =
    write_parquet_temp_file(table_b, "MismatchSameTypeB.parquet", {"b", "a"}, {2, 1});

  auto value  = cudf::numeric_scalar<int64_t>(100);
  auto lit    = cudf::ast::literal(value);
  auto col    = cudf::ast::column_name_reference("a");
  auto filter = cudf::ast::operation(cudf::ast::ast_operator::LESS, col, lit);

  // All rows have a < 100, so none should be pruned.
  auto const exp_a = column_wrapper<int64_t>{1, 2, 3, 10, 20, 30};
  auto const exp_b = column_wrapper<int64_t>{7, 8, 9, 1000, 2000, 3000};
  cudf::table_view const expected{{exp_a, exp_b}};

  {
    auto const opts =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{{path_a, path_b}})
        .allow_mismatched_pq_schemas(true)
        .column_names({"a", "b"})
        .filter(filter)
        .build();
    auto const result = cudf::io::read_parquet(opts);
    CUDF_TEST_EXPECT_TABLES_EQUAL(expected, result.tbl->view());
  }
  {
    auto const opts =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{{path_a, path_b}})
        .allow_mismatched_pq_schemas(true)
        .column_field_ids({1, 2})
        .filter(filter)
        .build();
    auto const result = cudf::io::read_parquet(opts);
    CUDF_TEST_EXPECT_TABLES_EQUAL(expected, result.tbl->view());
  }
}

TEST_F(ParquetReaderTest, MismatchedSchemaFilterOnlyColumnCollision)
{
  // Filter-only column (referenced in the filter, not projected) with a different-type collision.
  auto const id_a    = column_wrapper<int64_t>{1, 2, 3};
  auto const price_a = column_wrapper<double>{10.0, 200.0, 30.0};
  cudf::table_view const table_a{{id_a, price_a}};
  auto const path_a =
    write_parquet_temp_file(table_a, "MismatchFilterOnlyA.parquet", {"id", "price"}, {10, 11});

  auto const category_b = column_wrapper<cudf::string_view>{"x", "y", "z"};
  auto const id_b       = column_wrapper<int64_t>{1000, 1001, 1002};
  auto const price_b    = column_wrapper<double>{40.0, 500.0, 60.0};
  cudf::table_view const table_b{{category_b, id_b, price_b}};
  auto const path_b = write_parquet_temp_file(
    table_b, "MismatchFilterOnlyB.parquet", {"category", "id", "price"}, {12, 10, 11});

  auto value  = cudf::numeric_scalar<double>(100.0);
  auto lit    = cudf::ast::literal(value);
  auto col    = cudf::ast::column_name_reference("price");
  auto filter = cudf::ast::operation(cudf::ast::ast_operator::LESS, col, lit);

  auto const exp_id = column_wrapper<int64_t>{1, 3, 1000, 1002};
  cudf::table_view const expected{{exp_id}};

  {
    auto const opts =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{{path_a, path_b}})
        .allow_mismatched_pq_schemas(true)
        .column_names({"id"})  // `price` is filter-only
        .filter(filter)
        .build();
    auto const result = cudf::io::read_parquet(opts);
    CUDF_TEST_EXPECT_TABLES_EQUAL(expected, result.tbl->view());
  }
  {
    auto const opts =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{{path_a, path_b}})
        .allow_mismatched_pq_schemas(true)
        .column_field_ids({10})  // `price` is filter-only
        .filter(filter)
        .build();
    auto const result = cudf::io::read_parquet(opts);
    CUDF_TEST_EXPECT_TABLES_EQUAL(expected, result.tbl->view());
  }
}

TEST_F(ParquetReaderTest, RowIndexColumn)
{
  auto constexpr num_rows = 3;
  auto col0               = cudf::test::fixed_width_column_wrapper<int32_t>(
    cuda::counting_iterator<int32_t>{0}, cuda::counting_iterator<int32_t>{num_rows});
  auto col1 = cudf::test::fixed_width_column_wrapper<int64_t>(
    cuda::counting_iterator<int64_t>{0}, cuda::counting_iterator<int64_t>{num_rows});
  auto table = cudf::table_view{{col0, col1}};

  auto filepath = temp_env->get_temp_filepath("RowIndexColumn.parquet");
  cudf::io::write_parquet(
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, table).build());

  auto const test_row_index_column = [&](auto num_sources) {
    auto const sources = std::vector<std::string>(num_sources, filepath);
    auto read_opts     = cudf::io::parquet_reader_options::builder(cudf::io::source_info(sources))
                       .prepend_row_index_column(true)
                       .build();
    auto const read = cudf::io::read_parquet(read_opts);
    EXPECT_EQ(read.tbl->num_columns(), table.num_columns() + 1);
    EXPECT_EQ(read.metadata.schema_info.front().name, "row_index");

    // The row index restarts at zero for each source
    auto const row_index = cudf::detail::make_counting_transform_iterator(
      0, [](cudf::size_type i) -> size_t { return i % num_rows; });
    auto const expected =
      cudf::test::fixed_width_column_wrapper<size_t>(row_index, row_index + num_sources * num_rows);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(read.tbl->view().column(0), expected);

    // The data columns are the single source file tiled `num_sources` times
    auto const tiled = cudf::tile(table, num_sources);
    CUDF_TEST_EXPECT_TABLES_EQUAL(read.tbl->select({1, 2}), tiled->view());

    // Use filter `col0 < 2` so only rows {0, 1} from each source are read
    auto scalar  = cudf::numeric_scalar<cudf::size_type>(2);
    auto literal = cudf::ast::literal(scalar);
    auto col_ref = cudf::ast::column_reference(0);
    auto filter  = cudf::ast::operation(cudf::ast::ast_operator::LESS, col_ref, literal);

    read_opts.set_filter(filter);
    auto const read_filtered      = cudf::io::read_parquet(read_opts);
    auto const filtered_row_index = cudf::detail::make_counting_transform_iterator(
      0, [](cudf::size_type i) -> size_t { return i % 2; });
    auto const filtered_expected = cudf::test::fixed_width_column_wrapper<size_t>(
      filtered_row_index, filtered_row_index + num_sources * 2);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(read_filtered.tbl->view().column(0), filtered_expected);
  };

  test_row_index_column(1);
  test_row_index_column(5);
}

TEST_F(ParquetReaderTest, SourceAndRowIndexColumns)
{
  auto constexpr num_rows    = 3;
  auto constexpr num_sources = 3;
  auto col0                  = cudf::test::fixed_width_column_wrapper<int32_t>(
    cuda::counting_iterator<int32_t>{0}, cuda::counting_iterator<int32_t>{num_rows});
  auto col1 = cudf::test::fixed_width_column_wrapper<int64_t>(
    cuda::counting_iterator<int64_t>{0}, cuda::counting_iterator<int64_t>{num_rows});
  auto table = cudf::table_view{{col0, col1}};

  auto filepath = temp_env->get_temp_filepath("RowIndexAndSourceIndexColumns.parquet");
  cudf::io::write_parquet(
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, table).build());

  auto const sources   = std::vector<std::string>(num_sources, filepath);
  auto const read_opts = cudf::io::parquet_reader_options::builder(cudf::io::source_info(sources))
                           .prepend_source_index_column(true)
                           .prepend_row_index_column(true)
                           .build();
  auto const read = cudf::io::read_parquet(read_opts);
  EXPECT_EQ(read.tbl->num_columns(), table.num_columns() + 2);
  EXPECT_EQ(read.metadata.schema_info[0].name, "source_index");
  EXPECT_EQ(read.metadata.schema_info[1].name, "row_index");

  auto const src_index = cudf::detail::make_counting_transform_iterator(
    0, [](cudf::size_type i) { return i / num_rows; });
  auto const expected_src_index = cudf::test::fixed_width_column_wrapper<cudf::size_type>(
    src_index, src_index + num_sources * num_rows);
  auto const row_index = cudf::detail::make_counting_transform_iterator(
    0, [](cudf::size_type i) -> size_t { return i % num_rows; });
  auto const expected_row_index =
    cudf::test::fixed_width_column_wrapper<size_t>(row_index, row_index + num_sources * num_rows);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(read.tbl->view().column(0), expected_src_index);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(read.tbl->view().column(1), expected_row_index);
}

TEST_F(ParquetReaderTest, RowIndexSelectedRead)
{
  auto write_parquet = [](auto const& filepath, auto const& col) {
    auto constexpr rows_per_row_group = 2;
    auto const write_opts = cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath},
                                                                      cudf::table_view{{col}})
                              .row_group_size_rows(rows_per_row_group)
                              .max_page_size_rows(rows_per_row_group)
                              .max_page_fragment_size(rows_per_row_group)
                              .build();
    cudf::io::write_parquet(write_opts);
  };

  auto col0      = cudf::test::fixed_width_column_wrapper<int32_t>{0, 1, 2, 3};
  auto filepath0 = temp_env->get_temp_filepath("RowIndexSelectedRead0.parquet");
  write_parquet(filepath0, col0);

  auto col1      = cudf::test::fixed_width_column_wrapper<int32_t>{10, 11, 12, 13};
  auto filepath1 = temp_env->get_temp_filepath("RowIndexSelectedRead1.parquet");
  write_parquet(filepath1, col1);

  auto source = cudf::io::source_info{std::vector<std::string>{filepath0, filepath1}};

  // The row index column contains file-local row indices
  auto expected_values    = cudf::test::fixed_width_column_wrapper<int32_t>{2, 3, 10, 11};
  auto expected_source    = cudf::test::fixed_width_column_wrapper<cudf::size_type>{0, 0, 1, 1};
  auto expected_row_index = cudf::test::fixed_width_column_wrapper<size_t>{2, 3, 0, 1};
  auto expected = cudf::table_view{{expected_source, expected_row_index, expected_values}};

  // Test with row bounds
  {
    auto const read_opts = cudf::io::parquet_reader_options::builder(source)
                             .skip_rows(2)
                             .num_rows(4)
                             .prepend_source_index_column(true)
                             .prepend_row_index_column(true)
                             .build();
    CUDF_TEST_EXPECT_TABLES_EQUAL(cudf::io::read_parquet(read_opts).tbl->view(), expected);
  }

  // Test with row group selection
  {
    auto const read_opts = cudf::io::parquet_reader_options::builder(source)
                             .row_groups({{1}, {0}})
                             .prepend_source_index_column(true)
                             .prepend_row_index_column(true)
                             .build();
    CUDF_TEST_EXPECT_TABLES_EQUAL(cudf::io::read_parquet(read_opts).tbl->view(), expected);
  }

  // Test with out-of-order row group selection within a single source
  {
    auto const read_opts = cudf::io::parquet_reader_options::builder(
                             cudf::io::source_info{std::vector<std::string>{filepath0}})
                             .row_groups({{1, 0}})
                             .prepend_row_index_column(true)
                             .build();
    auto const expected_values    = cudf::test::fixed_width_column_wrapper<int32_t>{2, 3, 0, 1};
    auto const expected_row_index = cudf::test::fixed_width_column_wrapper<size_t>{2, 3, 0, 1};
    auto const expected           = cudf::table_view{{expected_row_index, expected_values}};
    CUDF_TEST_EXPECT_TABLES_EQUAL(cudf::io::read_parquet(read_opts).tbl->view(), expected);
  }

  // Test with a filter: `col >= 2` prunes leading rows of source 0 (values {0, 1, 2, 3}) while
  // keeping all of source 1 (values {10, 11, 12, 13}).
  {
    auto scalar  = cudf::numeric_scalar<int32_t>(2);
    auto literal = cudf::ast::literal(scalar);
    auto col_ref = cudf::ast::column_reference(0);
    auto filter  = cudf::ast::operation(cudf::ast::ast_operator::GREATER_EQUAL, col_ref, literal);

    auto const read_opts = cudf::io::parquet_reader_options::builder(source)
                             .filter(filter)
                             .prepend_source_index_column(true)
                             .prepend_row_index_column(true)
                             .build();
    auto const expected_filtered_values =
      cudf::test::fixed_width_column_wrapper<int32_t>{2, 3, 10, 11, 12, 13};
    auto const expected_filtered_source =
      cudf::test::fixed_width_column_wrapper<cudf::size_type>{0, 0, 1, 1, 1, 1};
    auto const expected_filtered_row_index =
      cudf::test::fixed_width_column_wrapper<size_t>{2, 3, 0, 1, 2, 3};
    auto const expected_filtered = cudf::table_view{
      {expected_filtered_source, expected_filtered_row_index, expected_filtered_values}};
    CUDF_TEST_EXPECT_TABLES_EQUAL(cudf::io::read_parquet(read_opts).tbl->view(), expected_filtered);
  }
}

TEST_F(ParquetReaderTest, MismatchedSchemaColumnValidation)
{
  // Every required column (selected or filter-referenced) must exist and be compatible across all
  // sources if mismatched schemas are allowed.
  using i64 = column_wrapper<int64_t>;
  using f64 = column_wrapper<double>;

  // When mismatched schemas are allowed, a selected column (by name or field ID) absent from any
  // sources is rejected even if ignore_missing_columns is enabled.
  {
    auto const id0 = i64{1, 2, 3};
    auto const path0 =
      write_parquet_temp_file(cudf::table_view{{id0}}, "IdOnly.parquet", {"id"}, {1});
    auto const id1    = i64{4, 5, 6};
    auto const price1 = f64{10.0, 20.0, 30.0};
    auto const path1  = write_parquet_temp_file(
      cudf::table_view{{id1, price1}}, "IdAndPrice.parquet", {"id", "price"}, {1, 2});

    // Selected column `price` is missing from either source
    {
      auto opts = cudf::io::parquet_reader_options::builder(cudf::io::source_info{{path0, path1}})
                    .allow_mismatched_pq_schemas(true)
                    .ignore_missing_columns(true)
                    .column_names({"id", "price"})
                    .build();
      EXPECT_THROW(cudf::io::read_parquet(opts), std::invalid_argument);

      opts = cudf::io::parquet_reader_options::builder(cudf::io::source_info{{path1, path0}})
               .allow_mismatched_pq_schemas(true)
               .ignore_missing_columns(true)
               .column_names({"id", "price"})
               .build();
      EXPECT_THROW(cudf::io::read_parquet(opts), std::invalid_argument);
    }

    // Filter-only column `price` is missing from either source
    {
      // Filter: `price < 100.0`
      auto value  = cudf::numeric_scalar<double>(100.0);
      auto lit    = cudf::ast::literal(value);
      auto col    = cudf::ast::column_name_reference("price");
      auto filter = cudf::ast::operation(cudf::ast::ast_operator::LESS, col, lit);

      auto opts = cudf::io::parquet_reader_options::builder(cudf::io::source_info{{path0, path1}})
                    .allow_mismatched_pq_schemas(true)
                    .ignore_missing_columns(true)
                    .column_names({"id"})
                    .filter(filter)
                    .build();
      EXPECT_THROW(cudf::io::read_parquet(opts), std::invalid_argument);

      opts = cudf::io::parquet_reader_options::builder(cudf::io::source_info{{path1, path0}})
               .allow_mismatched_pq_schemas(true)
               .ignore_missing_columns(true)
               .column_names({"id"})
               .filter(filter)
               .build();
      EXPECT_THROW(cudf::io::read_parquet(opts), std::invalid_argument);
    }

    // Selected field ID 2 (`price`) is missing from either
    {
      auto opts = cudf::io::parquet_reader_options::builder(cudf::io::source_info{{path0, path1}})
                    .allow_mismatched_pq_schemas(true)
                    .ignore_missing_columns(true)
                    .column_field_ids({1, 2})
                    .build();
      EXPECT_THROW(cudf::io::read_parquet(opts), std::invalid_argument);

      opts = cudf::io::parquet_reader_options::builder(cudf::io::source_info{{path1, path0}})
               .allow_mismatched_pq_schemas(true)
               .ignore_missing_columns(true)
               .column_field_ids({1, 2})
               .build();
      EXPECT_THROW(cudf::io::read_parquet(opts), std::invalid_argument);
    }
  }

  // Selected column `price` is present in all sources but with mismatched type (double vs int64).
  {
    auto const id0    = i64{1, 2, 3};
    auto const price0 = f64{10.0, 20.0, 30.0};
    auto const path0  = write_parquet_temp_file(
      cudf::table_view{{id0, price0}}, "Float64Price.parquet", {"id", "price"});
    auto const id1    = i64{4, 5, 6};
    auto const price1 = i64{40, 50, 60};
    auto const path1  = write_parquet_temp_file(
      cudf::table_view{{id1, price1}}, "Int64Price.parquet", {"id", "price"});

    auto const opts =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{{path0, path1}})
        .allow_mismatched_pq_schemas(true)
        .column_names({"id", "price"})
        .build();
    EXPECT_THROW(cudf::io::read_parquet(opts), std::invalid_argument);
  }

  // Sources that disagree on field-ID presence but agree on names and types should succeed.
  {
    auto const id = i64{1, 2, 3};
    auto const with_ids =
      write_parquet_temp_file(cudf::table_view{{id}}, "FieldIdExists.parquet", {"id"}, {1});
    auto const without_ids =
      write_parquet_temp_file(cudf::table_view{{id}}, "FieldIdAbsent.parquet", {"id"});

    auto const expected_id = i64{1, 2, 3, 1, 2, 3};
    cudf::table_view const expected{{expected_id}};

    for (auto const& paths : {std::vector<std::string>{with_ids, with_ids},
                              std::vector<std::string>{with_ids, without_ids},
                              std::vector<std::string>{without_ids, with_ids},
                              std::vector<std::string>{without_ids, without_ids}}) {
      auto result = cudf::io::table_with_metadata{};
      ASSERT_NO_THROW(result = cudf::io::read_parquet(
                        cudf::io::parquet_reader_options::builder(cudf::io::source_info{paths})
                          .allow_mismatched_pq_schemas(true)
                          .column_names({"id"})
                          .build()));
      CUDF_TEST_EXPECT_TABLES_EQUAL(expected, result.tbl->view());
    }

    for (auto const& paths : {std::vector<std::string>{with_ids, without_ids},
                              std::vector<std::string>{without_ids, with_ids}}) {
      auto const opts = cudf::io::parquet_reader_options::builder(cudf::io::source_info{paths})
                          .allow_mismatched_pq_schemas(true)
                          .column_field_ids({1})
                          .build();
      EXPECT_THROW(cudf::io::read_parquet(opts), std::invalid_argument);
    }
  }
}

TEST_F(ParquetReaderTest, MismatchedLogicalTypeAcrossSources)
{
  // Same physical type (INT64), different timestamp unit: must still be rejected.
  column_wrapper<cudf::timestamp_ms> const ms{1790816523456L};
  column_wrapper<cudf::timestamp_us> const us{1790816523456789L};
  auto const ms_file = write_parquet_temp_file(cudf::table_view{{ms}}, "TsMillis.parquet", {"t"});
  auto const us_file = write_parquet_temp_file(cudf::table_view{{us}}, "TsMicros.parquet", {"t"});

  for (auto const& paths :
       {std::vector<std::string>{ms_file, us_file}, std::vector<std::string>{us_file, ms_file}}) {
    auto const opts = cudf::io::parquet_reader_options::builder(cudf::io::source_info{paths})
                        .allow_mismatched_pq_schemas(true)
                        .column_names({"t"})
                        .build();
    EXPECT_THROW(cudf::io::read_parquet(opts), std::invalid_argument);
  }
}

TEST_F(ParquetReaderTest, LogicalTypeAgainstUnannotatedAcrossSources)
{
  // Nanosecond timestamps only have a logical type, plain INT64 has no annotation at all
  column_wrapper<cudf::timestamp_ns> const ns{1790816523456789012L};
  column_wrapper<int64_t> const plain{1790816523456789012L};
  auto const ns_file = write_parquet_temp_file(cudf::table_view{{ns}}, "TsNanos.parquet", {"t"});
  auto const plain_file =
    write_parquet_temp_file(cudf::table_view{{plain}}, "PlainInt64.parquet", {"t"});

  for (auto const& paths : {std::vector<std::string>{ns_file, plain_file},
                            std::vector<std::string>{plain_file, ns_file}}) {
    auto const default_opts =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{paths}).build();
    EXPECT_THROW(cudf::io::read_parquet(default_opts), cudf::logic_error);

    auto const mismatched_opts =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{paths})
        .allow_mismatched_pq_schemas(true)
        .column_names({"t"})
        .build();
    EXPECT_THROW(cudf::io::read_parquet(mismatched_opts), std::invalid_argument);
  }
}

TEST_F(ParquetReaderTest, NestedMismatchedSchemaColumnValidation)
{
  auto const write_record = [](std::unique_ptr<cudf::column> record,
                               std::string const& filename,
                               std::vector<std::string> const& child_names) {
    cudf::table_view const table{{*record}};
    auto const path = temp_env->get_temp_filepath(filename);
    cudf::io::table_input_metadata metadata(table);
    metadata.column_metadata[0].set_name("record");
    for (size_t idx = 0; idx < child_names.size(); ++idx) {
      metadata.column_metadata[0].child(idx).set_name(child_names[idx]);
    }
    cudf::io::write_parquet(
      cudf::io::parquet_writer_options::builder(cudf::io::sink_info{path}, table)
        .metadata(std::move(metadata)));
    return path;
  };

  // Selected nested child must be present in every source
  {
    auto a0 = cudf::test::fixed_width_column_wrapper<int32_t>{1, 2, 3};
    auto b1 = cudf::test::fixed_width_column_wrapper<int32_t>{4, 5, 6};
    auto const path0 =
      write_record(cudf::test::structs_column_wrapper{{a0}}.release(), "RecordA.parquet", {"a"});
    auto const path1 =
      write_record(cudf::test::structs_column_wrapper{{b1}}.release(), "RecordB.parquet", {"b"});

    auto opts = cudf::io::parquet_reader_options::builder(cudf::io::source_info{{path0, path1}})
                  .allow_mismatched_pq_schemas(true)
                  .column_names({"record.a"})
                  .build();
    EXPECT_THROW(cudf::io::read_parquet(opts), std::invalid_argument);

    opts = cudf::io::parquet_reader_options::builder(cudf::io::source_info{{path1, path0}})
             .allow_mismatched_pq_schemas(true)
             .column_names({"record.a"})
             .build();
    EXPECT_THROW(cudf::io::read_parquet(opts), std::invalid_argument);
  }

  // Selected struct must have the same children in every source
  {
    auto a0 = cudf::test::fixed_width_column_wrapper<int32_t>{1, 2, 3};
    auto a1 = cudf::test::fixed_width_column_wrapper<int32_t>{4, 5, 6};
    auto b1 = cudf::test::fixed_width_column_wrapper<int32_t>{7, 8, 9};
    auto const path0 =
      write_record(cudf::test::structs_column_wrapper{{a0}}.release(), "RecordA.parquet", {"a"});
    auto const path1 = write_record(
      cudf::test::structs_column_wrapper{{a1, b1}}.release(), "RecordAB.parquet", {"a", "b"});

    auto opts = cudf::io::parquet_reader_options::builder(cudf::io::source_info{{path0, path1}})
                  .allow_mismatched_pq_schemas(true)
                  .column_names({"record"})
                  .build();
    EXPECT_THROW(cudf::io::read_parquet(opts), std::invalid_argument);

    opts = cudf::io::parquet_reader_options::builder(cudf::io::source_info{{path1, path0}})
             .allow_mismatched_pq_schemas(true)
             .column_names({"record"})
             .build();
    EXPECT_THROW(cudf::io::read_parquet(opts), std::invalid_argument);
  }
}

TEST_F(ParquetReaderTest, CaseInsensitiveMismatchedSchemasPropagateNullability)
{
  auto const required = cudf::test::fixed_width_column_wrapper<int32_t>{1, 2, 3};
  auto const optional = cudf::test::fixed_width_column_wrapper<int32_t>{{4, 5}, {true, false}};
  auto const required_path =
    write_parquet_temp_file(cudf::table_view{{required}}, "CaseRequired.parquet", {"column"});
  auto const optional_path =
    write_parquet_temp_file(cudf::table_view{{optional}}, "CaseOptional.parquet", {"COLUMN"});

  auto const options =
    cudf::io::parquet_reader_options::builder(cudf::io::source_info{{required_path, optional_path}})
      .allow_mismatched_pq_schemas(true)
      .case_sensitive_names(false)
      .column_names({"column"})
      .build();

  // A non-nullable column in the first source but nullable in another must be read as nullable.
  auto const expected = cudf::test::fixed_width_column_wrapper<int32_t>{
    {1, 2, 3, 4, 5}, {true, true, true, true, false}};
  auto const result = cudf::io::read_parquet(options);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result.tbl->view().column(0), expected);
}

namespace {

/**
 * @brief Create an optional struct with required children
 *
 * @param children Child columns without null masks
 * @param num_rows Number of rows
 * @param should_propagate_nulls Whether to push the struct's nulls down into its children
 * @return Optional struct column with every seventh row null
 */
std::unique_ptr<cudf::column> make_optional_struct(
  std::vector<std::unique_ptr<cudf::column>>&& children,
  cudf::size_type num_rows,
  bool should_propagate_nulls)
{
  auto const validity =
    cudf::detail::make_counting_transform_iterator(0, [](auto i) { return (i % 7) != 0; });
  auto [null_mask, null_count] = cudf::test::detail::make_null_mask(validity, validity + num_rows);
  return should_propagate_nulls
           ? cudf::make_structs_column(
               num_rows, std::move(children), null_count, std::move(null_mask))
           : cudf::create_structs_hierarchy(
               num_rows, std::move(children), null_count, std::move(null_mask));
}

}  // namespace

TEST_F(ParquetReaderTest, TwoRequiredStringLeavesWithNullableAncestor)
{
  // Build a table with an optional struct { required string, required string } column
  // to test the case with two required strings sharing an immediate nullable ancestor.

  constexpr cudf::size_type num_rows = 2000;
  constexpr auto const value         = std::string_view{"fixed_width_payload"};

  auto const values = cuda::make_constant_iterator(value);
  cudf::test::strings_column_wrapper a_col{values, values + num_rows};
  cudf::test::strings_column_wrapper b_col{values, values + num_rows};

  std::vector<std::unique_ptr<cudf::column>> children;
  children.push_back(a_col.release());
  children.push_back(b_col.release());
  auto struct_col = make_optional_struct(std::move(children), num_rows, false);

  auto const filepath =
    temp_env->get_temp_filepath("TwoRequiredStringLeavesWithNullableAncestor.parquet");

  // Write the table to Parquet
  {
    auto const written = table_view{{struct_col->view()}};
    cudf::io::table_input_metadata input_metadata(written);
    input_metadata.column_metadata[0].set_name("s");
    input_metadata.column_metadata[0].child(0).set_name("a").set_nullability(false);
    input_metadata.column_metadata[0].child(1).set_name("b").set_nullability(false);

    cudf::io::write_parquet(
      cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, written)
        .metadata(std::move(input_metadata))
        .dictionary_policy(cudf::io::dictionary_policy::NEVER)
        .compression(cudf::io::compression_type::NONE)
        .build());
  }

  // Build expected table from written struct's children
  auto const expected =
    make_optional_struct(std::move(struct_col->release().children), num_rows, true);

  // Read the table from Parquet
  auto const result = cudf::io::read_parquet(
    cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath}).build());

  // Compare
  CUDF_TEST_EXPECT_TABLES_EQUAL(table_view{{expected->view()}}, result.tbl->view());
}

TEST_F(ParquetReaderTest, RequiredStringLeafWithSeparatedNullableAncestor)
{
  // Build a table with an optional struct { required struct { required string } } column
  // to test the case with an nullable ancestor of a required string separated by a required
  // struct.

  constexpr cudf::size_type num_rows = 2000;
  constexpr auto const value         = std::string_view{"fixed_width_payload"};

  auto const values = cuda::make_constant_iterator(value);
  cudf::test::strings_column_wrapper child_col{values, values + num_rows};

  std::vector<std::unique_ptr<cudf::column>> inner_children;
  inner_children.push_back(child_col.release());
  auto inner_struct =
    cudf::create_structs_hierarchy(num_rows,
                                   std::move(inner_children),
                                   0,
                                   cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

  std::vector<std::unique_ptr<cudf::column>> outer_children;
  outer_children.push_back(std::move(inner_struct));
  auto outer_struct = make_optional_struct(std::move(outer_children), num_rows, false);

  auto const filepath =
    temp_env->get_temp_filepath("RequiredStringLeafWithSeparatedNullableAncestor.parquet");

  // Write the table to Parquet
  {
    auto const written = table_view{{outer_struct->view()}};
    cudf::io::table_input_metadata input_metadata(written);
    input_metadata.column_metadata[0]
      .set_name("outer")
      .child(0)
      .set_name("inner")
      .set_nullability(false)
      .child(0)
      .set_name("value")
      .set_nullability(false);

    cudf::io::write_parquet(
      cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, written)
        .metadata(std::move(input_metadata))
        .dictionary_policy(cudf::io::dictionary_policy::NEVER)
        .compression(cudf::io::compression_type::NONE)
        .build());
  }

  // Build expected table from written struct's children
  auto const expected =
    make_optional_struct(std::move(outer_struct->release().children), num_rows, true);
  // Read the table from Parquet
  auto const result = cudf::io::read_parquet(
    cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath}).build());

  // Compare
  CUDF_TEST_EXPECT_TABLES_EQUAL(table_view{{expected->view()}}, result.tbl->view());
}

TEST_F(ParquetReaderTest, RequiredStringLeafWithNullableAncestorUnderList)
{
  // Build a table with a required list <optional struct { required string }> column to test the
  // case with a nullable ancestor of a required string inside a list

  constexpr cudf::size_type num_lists    = 500;
  constexpr cudf::size_type list_size    = 4;
  constexpr cudf::size_type num_elements = num_lists * list_size;
  constexpr auto const value             = std::string_view{"fixed_width_payload"};

  auto const values = cuda::make_constant_iterator(value);
  cudf::test::strings_column_wrapper child_col{values, values + num_elements};

  std::vector<std::unique_ptr<cudf::column>> children;
  children.push_back(child_col.release());
  auto struct_col = make_optional_struct(std::move(children), num_elements, false);

  auto offsets = cudf::detail::make_counting_transform_iterator(
    0, [](auto i) { return static_cast<cudf::size_type>(i * list_size); });
  column_wrapper<cudf::size_type> offsets_col(offsets, offsets + num_lists + 1);

  auto list_col = cudf::make_lists_column(num_lists,
                                          offsets_col.release(),
                                          std::move(struct_col),
                                          0,
                                          cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

  auto const filepath =
    temp_env->get_temp_filepath("RequiredStringLeafWithNullableAncestorUnderList.parquet");

  // Write the table to Parquet
  {
    auto const written = table_view{{list_col->view()}};
    cudf::io::table_input_metadata input_metadata(written);
    input_metadata.column_metadata[0]
      .set_name("outer")
      .child(1)
      .set_name("inner")
      .child(0)
      .set_name("value")
      .set_nullability(false);

    cudf::io::write_parquet(
      cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, written)
        .metadata(std::move(input_metadata))
        .dictionary_policy(cudf::io::dictionary_policy::NEVER)
        .compression(cudf::io::compression_type::NONE)
        .build());
  }

  // Build expected table from written offsets and the leaf strings
  auto written_contents = list_col->release();
  auto exp_offsets =
    std::move(written_contents.children[cudf::lists_column_view::offsets_column_index]);
  auto const written_struct =
    written_contents.children[cudf::lists_column_view::child_column_index]->view();

  auto const struct_validity = cudf::is_valid(written_struct);
  auto exp_leaf =
    cudf::copy_if_else(written_struct.child(0), cudf::string_scalar{""}, struct_validity->view());

  std::vector<std::unique_ptr<cudf::column>> exp_children;
  exp_children.push_back(std::move(exp_leaf));
  auto exp_struct = make_optional_struct(std::move(exp_children), num_elements, false);

  auto const expected =
    cudf::make_lists_column(num_lists,
                            std::move(exp_offsets),
                            std::move(exp_struct),
                            0,
                            cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

  // Read the table from Parquet
  auto const result = cudf::io::read_parquet(
    cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath}).build());

  // Compare
  CUDF_TEST_EXPECT_TABLES_EQUAL(table_view{{expected->view()}}, result.tbl->view());
}

TEST_F(ParquetReaderTest, ArrowSchemaWithTrailingBytes)
{
  // Second-resolution durations are only read back as such when the arrow schema is applied
  auto const durations =
    cudf::test::fixed_width_column_wrapper<cudf::duration_s, int64_t>{{1, 2, 3}};
  auto const input = table_view{{durations}};

  std::vector<char> buffer;
  cudf::io::write_parquet(
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{&buffer}, input)
      .write_arrow_schema(true)
      .build());
  auto footer = cudf::io::read_parquet_footers(cudf::io::make_datasources(
    cudf::io::source_info{cudf::host_span<char const>{buffer.data(), buffer.size()}}))[0];
  auto const kv =
    std::ranges::find(footer.key_value_metadata, "ARROW:schema", &cudf::io::parquet::KeyValue::key);
  ASSERT_NE(kv, footer.key_value_metadata.end());

  // Arrow Go appends an IPC end-of-stream marker to the serialized schema
  kv->value = cudf::io::detail::base64_encode(cudf::io::detail::base64_decode(kv->value.value()) +
                                              std::string("\xFF\xFF\xFF\xFF\0\0\0\0", 8));
  auto const footer_bytes = cudf::io::parquet::experimental::write_parquet_footer_bytes(footer);

  // Parquet files end with the footer, a 4-byte footer length, and the 4-byte "PAR1" magic
  uint32_t footer_len = 0;
  std::memcpy(&footer_len, buffer.data() + buffer.size() - 8, sizeof(footer_len));
  buffer.resize(buffer.size() - 8 - footer_len);
  buffer.insert(buffer.end(), footer_bytes.begin(), footer_bytes.end());
  footer_len            = static_cast<uint32_t>(footer_bytes.size());
  auto const* len_bytes = reinterpret_cast<char const*>(&footer_len);
  buffer.insert(buffer.end(), len_bytes, len_bytes + sizeof(footer_len));
  buffer.insert(buffer.end(), {'P', 'A', 'R', '1'});

  auto const result = cudf::io::read_parquet(
    cudf::io::parquet_reader_options::builder(
      cudf::io::source_info{cudf::host_span<char const>{buffer.data(), buffer.size()}})
      .build());
  EXPECT_EQ(result.tbl->get_column(0).type().id(), cudf::type_id::DURATION_SECONDS);
}

TEST_F(ParquetReaderTest, TimestampOverflowPolicyFilter)
{
  using cudf::io::overflow_policy;
  // INT64 ms that overflows as us: the wrapped max statistic is negative and would prune the row
  // group. Overflowing statistics must never prune, whatever the policy. The row filter then
  // drops the overflowed row under WRAP (negative) and keeps it under SATURATE (int64 max)
  constexpr auto max_ms = std::numeric_limits<int64_t>::max() / 1000;
  auto const col =
    cudf::test::fixed_width_column_wrapper<cudf::timestamp_ms, int64_t>({int64_t{1}, max_ms + 1});
  auto const filepath =
    write_parquet_temp_file(cudf::table_view{{col}}, "TimestampOverflowPolicyFilter.parquet");

  auto literal_value =
    cudf::timestamp_scalar<cudf::timestamp_us>(cudf::timestamp_us{cudf::timestamp_us::duration{5}});
  auto literal       = cudf::ast::literal(literal_value);
  auto const col_ref = cudf::ast::column_reference(0);
  auto const filter  = cudf::ast::operation(cudf::ast::ast_operator::GREATER, col_ref, literal);
  for (auto const policy :
       {overflow_policy::WRAP, overflow_policy::SATURATE, overflow_policy::THROW}) {
    SCOPED_TRACE("policy = " + std::to_string(static_cast<int>(policy)));
    auto const opts = cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
                        .timestamp_type(cudf::data_type{cudf::type_id::TIMESTAMP_MICROSECONDS})
                        .timestamp_overflow_policy(policy)
                        .filter(filter)
                        .build();
    if (policy == overflow_policy::THROW) {
      EXPECT_THROW(cudf::io::read_parquet(opts), cudf::logic_error);
    } else {
      auto const expected_rows = policy == overflow_policy::SATURATE ? 2 : 1;
      EXPECT_EQ(cudf::io::read_parquet(opts).tbl->num_rows(), expected_rows);
    }
  }
}
