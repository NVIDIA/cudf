/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "compression_common.hpp"
#include "io_test_utils.hpp"
#include "parquet_common.hpp"

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/cudf_gtest.hpp>
#include <cudf_test/io_metadata_utilities.hpp>
#include <cudf_test/iterator_utilities.hpp>
#include <cudf_test/table_utilities.hpp>
#include <cudf_test/type_lists.hpp>

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/detail/iterator.cuh>
#include <cudf/detail/structs/utilities.hpp>
#include <cudf/fixed_point/fixed_point.hpp>
#include <cudf/io/data_sink.hpp>
#include <cudf/io/datasource.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/io/parquet_metadata.hpp>
#include <cudf/io/parquet_schema.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/span.hpp>

#include <rmm/exec_policy.hpp>

#include <cuda/iterator>
#include <cuda/stream>

#include <algorithm>
#include <array>
#include <fstream>
#include <numeric>
#include <optional>
#include <random>
#include <ranges>
#include <type_traits>

namespace {

using int32s_col       = cudf::test::fixed_width_column_wrapper<int32_t>;
using int64s_col       = cudf::test::fixed_width_column_wrapper<int64_t>;
using strings_col      = cudf::test::strings_column_wrapper;
using structs_col      = cudf::test::structs_column_wrapper;
using int32s_lists_col = cudf::test::lists_column_wrapper<int32_t>;
using bools_lists_col  = cudf::test::lists_column_wrapper<bool>;

auto write_file(std::vector<std::unique_ptr<cudf::column>>& input_columns,
                std::string const& filename,
                bool nullable,
                bool delta_encoding,
                std::size_t max_page_size_bytes = cudf::io::default_max_page_size_bytes,
                std::size_t max_page_size_rows  = cudf::io::default_max_page_size_rows)
{
  if (nullable) {
    // Generate deterministic bitmask instead of random bitmask for easy computation of data size.
    auto const valid_values = std::views::iota(cudf::size_type{0}) |
                              std::views::transform([](cudf::size_type i) { return i % 4 != 3; });
    auto const valid_iter = valid_values.begin();

    cudf::size_type offset{0};
    for (auto& col : input_columns) {
      auto const [null_mask, null_count] =
        cudf::test::detail::make_null_mask(valid_iter + offset, valid_iter + col->size() + offset);
      col = cudf::structs::detail::superimpose_and_sanitize_nulls(
        null_mask.data(),
        null_count,
        std::move(col),
        cudf::get_default_stream(),
        cudf::get_current_device_resource_ref());

      // Shift nulls of the next column by one position, to avoid having all nulls
      // in the same table rows.
      ++offset;
    }
  }

  auto input_table = std::make_unique<cudf::table>(std::move(input_columns));

  auto file_name = filename;
  if (nullable) { file_name = file_name + "_nullable"; }
  if (delta_encoding) { file_name = file_name + "_delta"; }
  auto const filepath = temp_env->get_temp_filepath(file_name + ".parquet");

  auto const dict_policy =
    delta_encoding ? cudf::io::dictionary_policy::NEVER : cudf::io::dictionary_policy::ALWAYS;
  auto const v2_headers = delta_encoding;
  auto const write_opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, *input_table)
      .max_page_size_bytes(max_page_size_bytes)
      .max_page_size_rows(max_page_size_rows)
      .max_page_fragment_size(cudf::io::default_max_page_fragment_size)
      .dictionary_policy(dict_policy)
      .write_v2_headers(v2_headers)
      .build();
  cudf::io::write_parquet(write_opts);

  return std::pair{std::move(input_table), std::move(filepath)};
}

auto chunked_read(cudf::io::chunked_parquet_reader const& reader)
{
  auto num_chunks = 0;
  auto out_tables = std::vector<std::unique_ptr<cudf::table>>{};

  do {
    auto chunk = reader.read_chunk();
    // If the input file is empty, the first call to `read_chunk` will return an empty table.
    // Thus, we only check for non-empty output table from the second call.
    if (num_chunks > 0) {
      CUDF_EXPECTS(chunk.tbl->num_rows() != 0, "Number of rows in the new chunk is zero.");
    }
    ++num_chunks;
    out_tables.emplace_back(std::move(chunk.tbl));
  } while (reader.has_next());

  auto out_tviews = std::vector<cudf::table_view>{};
  for (auto const& tbl : out_tables) {
    out_tviews.emplace_back(tbl->view());
  }

  return std::pair(cudf::concatenate(out_tviews), num_chunks);
}

auto chunked_read(cudf::io::parquet_reader_options const& read_opts,
                  std::size_t output_limit,
                  std::size_t input_limit = 0)
{
  auto reader = cudf::io::chunked_parquet_reader(output_limit, input_limit, read_opts);
  return chunked_read(reader);
}

auto chunked_read(std::vector<std::string> const& filepaths,
                  std::size_t output_limit,
                  std::size_t input_limit = 0)
{
  auto const read_opts =
    cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepaths}).build();
  return chunked_read(read_opts, output_limit, input_limit);
}

auto chunked_read(std::string const& filepath,
                  std::size_t output_limit,
                  std::size_t input_limit = 0)
{
  std::vector<std::string> vpath{filepath};
  return chunked_read(vpath, output_limit, input_limit);
}

auto chunked_read(std::vector<std::unique_ptr<cudf::io::datasource>>&& sources,
                  std::vector<cudf::io::parquet::FileMetaData>&& metadatas,
                  std::size_t output_limit,
                  std::size_t input_limit = 0)
{
  auto const read_opts = cudf::io::parquet_reader_options::builder().build();
  auto reader          = cudf::io::chunked_parquet_reader(
    output_limit, input_limit, std::move(sources), std::move(metadatas), read_opts);
  return chunked_read(reader);
}

/**
 * @brief Reads all chunks and compares each of them with the matching rows of the expected table
 *
 * Unlike comparing the concatenated chunks, this also checks the null count of every chunk.
 *
 * @return The number of chunks
 */
int expect_chunks_equivalent(cudf::io::chunked_parquet_reader const& reader,
                             cudf::table_view const& expected)
{
  auto num_chunks      = 0;
  auto chunk_start_row = cudf::size_type{0};
  do {
    auto const chunk         = reader.read_chunk();
    auto const chunk_end_row = chunk_start_row + chunk.tbl->num_rows();
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(cudf::slice(expected, {chunk_start_row, chunk_end_row})[0],
                                       chunk.tbl->view());
    chunk_start_row = chunk_end_row;
    ++num_chunks;
  } while (reader.has_next());
  EXPECT_EQ(chunk_start_row, expected.num_rows());
  return num_chunks;
}

auto const read_table_and_nrows_per_source(cudf::io::chunked_parquet_reader const& reader)
{
  auto out_tables       = std::vector<std::unique_ptr<cudf::table>>{};
  int num_chunks        = 0;
  auto nrows_per_source = std::vector<std::size_t>{};
  while (reader.has_next()) {
    auto chunk = reader.read_chunk();
    out_tables.emplace_back(std::move(chunk.tbl));
    num_chunks++;
    if (nrows_per_source.empty()) {
      nrows_per_source = std::move(chunk.metadata.num_rows_per_source);
    } else {
      std::transform(chunk.metadata.num_rows_per_source.cbegin(),
                     chunk.metadata.num_rows_per_source.cend(),
                     nrows_per_source.begin(),
                     nrows_per_source.begin(),
                     std::plus<std::size_t>());
    }
  }
  auto out_tviews = std::vector<cudf::table_view>{};
  for (auto const& tbl : out_tables) {
    out_tviews.emplace_back(tbl->view());
  }

  return std::tuple(cudf::concatenate(out_tviews), num_chunks, nrows_per_source);
}

}  // namespace

struct ParquetChunkedReaderTest : public cudf::test::BaseFixture {};

using ParquetChunkedDecompressionTest = DecompressionTest<ParquetChunkedReaderTest>;

TEST_F(ParquetChunkedReaderTest, TestChunkedReadNoData)
{
  std::vector<std::unique_ptr<cudf::column>> input_columns;
  input_columns.emplace_back(int32s_col{}.release());
  input_columns.emplace_back(int64s_col{}.release());

  auto const [expected, filepath] = write_file(input_columns, "chunked_read_empty", false, false);
  auto const [result, num_chunks] = chunked_read(filepath, 1'000);
  // EXPECT_EQ(num_chunks, 1);
  EXPECT_EQ(result->num_rows(), 0);
  EXPECT_EQ(result->num_columns(), 2);
  CUDF_TEST_EXPECT_TABLES_EQUAL(*expected, *result);
}

TEST_F(ParquetChunkedReaderTest, TestChunkedReadSimpleData)
{
  auto constexpr num_rows = 40'000;

  auto const generate_input = [num_rows](bool nullable, bool use_delta) {
    std::vector<std::unique_ptr<cudf::column>> input_columns;
    auto const value_iter = cuda::counting_iterator<int32_t>{0};
    input_columns.emplace_back(int32s_col(value_iter, value_iter + num_rows).release());
    input_columns.emplace_back(int64s_col(value_iter, value_iter + num_rows).release());

    return write_file(input_columns, "chunked_read_simple", nullable, false);
  };

  {
    auto const [expected, filepath] = generate_input(false, false);
    auto const [result, num_chunks] = chunked_read(filepath, 240'000);
    // EXPECT_EQ(num_chunks, 2);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected, *result);
  }

  {
    auto const [expected, filepath] = generate_input(false, true);
    auto const [result, num_chunks] = chunked_read(filepath, 240'000);
    // EXPECT_EQ(num_chunks, 2);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected, *result);
  }

  {
    auto const [expected, filepath] = generate_input(true, false);
    auto const [result, num_chunks] = chunked_read(filepath, 240'000);
    // EXPECT_EQ(num_chunks, 2);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected, *result);
  }

  {
    auto const [expected, filepath] = generate_input(true, true);
    auto const [result, num_chunks] = chunked_read(filepath, 240'000);
    // EXPECT_EQ(num_chunks, 2);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected, *result);
  }
}

TEST_F(ParquetChunkedReaderTest, TestChunkedReadBoundaryCases)
{
  // Tests some specific boundary conditions in the split calculations.

  auto constexpr num_rows = 40'000;

  auto const [expected, filepath] = [num_rows]() {
    std::vector<std::unique_ptr<cudf::column>> input_columns;
    auto const value_iter = cuda::counting_iterator<int32_t>{0};
    input_columns.emplace_back(int32s_col(value_iter, value_iter + num_rows).release());
    return write_file(
      input_columns, "chunked_read_simple_boundary", false /*nullable*/, false /*delta_encoding*/);
  }();

  // Test with zero limit: everything will be read in one chunk
  {
    auto const [result, num_chunks] = chunked_read(filepath, 0);
    EXPECT_EQ(num_chunks, 1);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected, *result);
  }

  // Test with a very small limit: 1 byte
  {
    auto const [result, num_chunks] = chunked_read(filepath, 1);
    // EXPECT_EQ(num_chunks, 2);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected, *result);
  }

  // Test with a very large limit
  {
    auto const [result, num_chunks] = chunked_read(filepath, 2L << 40);
    EXPECT_EQ(num_chunks, 1);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected, *result);
  }

  // Test with a limit slightly less than one page of data
  {
    auto const [result, num_chunks] = chunked_read(filepath, 79'000);
    // EXPECT_EQ(num_chunks, 2);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected, *result);
  }

  // Test with a limit exactly the size one page of data
  {
    auto const [result, num_chunks] = chunked_read(filepath, 80'000);
    // EXPECT_EQ(num_chunks, 2);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected, *result);
  }

  // Test with a limit slightly more the size one page of data
  {
    auto const [result, num_chunks] = chunked_read(filepath, 81'000);
    // EXPECT_EQ(num_chunks, 2);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected, *result);
  }

  // Test with a limit slightly less than two pages of data
  {
    auto const [result, num_chunks] = chunked_read(filepath, 159'000);
    // EXPECT_EQ(num_chunks, 2);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected, *result);
  }

  // Test with a limit exactly the size of two pages of data minus one byte
  {
    auto const [result, num_chunks] = chunked_read(filepath, 159'999);
    // EXPECT_EQ(num_chunks, 2);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected, *result);
  }

  // Test with a limit exactly the size of two pages of data
  {
    auto const [result, num_chunks] = chunked_read(filepath, 160'000);
    // EXPECT_EQ(num_chunks, 1);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected, *result);
  }

  // Test with a limit slightly more the size two pages of data
  {
    auto const [result, num_chunks] = chunked_read(filepath, 161'000);
    // EXPECT_EQ(num_chunks, 1);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected, *result);
  }
}

TEST_F(ParquetChunkedReaderTest, TestChunkedReadPagesOutsideChunk)
{
  // Each output chunk covers only some rows of a subpass, so most pages have no rows in a given
  // chunk. Those pages skip their per-chunk work, and the page sizes trim pass is skipped when no
  // column has lists. Cover nullable columns of every decode kernel, with and without dictionary
  // encoding (DELTA_BYTE_ARRAY, DELTA_LENGTH_BYTE_ARRAY, DELTA_BINARY_PACKED, BYTE_STREAM_SPLIT,
  // boolean, decimal, struct), a struct nested deeper than the nesting decode cache and a list.
  // Read them in chunks, with and without a pass limit, with row bounds and from two sources.
  auto constexpr num_rows = 40'000;

  auto const generate_input = [num_rows](bool with_list, cudf::io::dictionary_policy dict_policy) {
    auto const values = cuda::counting_iterator<int32_t>{0};
    auto const valids =
      std::views::iota(int32_t{0}) | std::views::transform([](int32_t i) { return i % 7 != 0; });
    auto const bool_values =
      std::views::iota(int32_t{0}) | std::views::transform([](int32_t i) { return i % 3 == 0; });
    auto const str_values   = std::views::iota(int32_t{0}) | std::views::transform([](int32_t i) {
                              return "value_" + std::to_string(i % 1000) + "_" + std::to_string(i);
                            });
    auto const make_strings = [&] {
      return strings_col(str_values.begin(), str_values.begin() + num_rows, valids.begin());
    };

    // Columns 2 to 5 get the encodings set in the metadata below
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.emplace_back(int32s_col(values, values + num_rows, valids.begin()).release());
    columns.emplace_back(make_strings().release());
    columns.emplace_back(make_strings().release());
    columns.emplace_back(make_strings().release());
    columns.emplace_back(int64s_col(values, values + num_rows, valids.begin()).release());
    columns.emplace_back(
      cudf::test::fixed_width_column_wrapper<double>(values, values + num_rows, valids.begin())
        .release());
    columns.emplace_back(cudf::test::fixed_width_column_wrapper<bool>(
                           bool_values.begin(), bool_values.begin() + num_rows, valids.begin())
                           .release());
    columns.emplace_back(cudf::test::fixed_point_column_wrapper<__int128_t>(
                           values, values + num_rows, valids.begin(), numeric::scale_type{-2})
                           .release());
    auto struct_ints    = int32s_col(values, values + num_rows);
    auto struct_strings = make_strings();
    columns.emplace_back(structs_col({struct_ints, struct_strings},
                                     std::vector<bool>(valids.begin(), valids.begin() + num_rows))
                           .release());
    // An int32 in 10 levels of structs, more nesting levels than the decode cache holds
    auto nested = int32s_col(values, values + num_rows, valids.begin()).release();
    for (int level = 0; level < 10; ++level) {
      std::vector<std::unique_ptr<cudf::column>> children;
      children.push_back(std::move(nested));
      nested = structs_col(std::move(children)).release();
    }
    columns.emplace_back(std::move(nested));
    if (with_list) {
      // two values per row
      auto const offsets =
        std::views::iota(int32_t{0}) | std::views::transform([](int32_t i) { return 2 * i; });
      columns.emplace_back(cudf::make_lists_column(
        num_rows,
        int32s_col(offsets.begin(), offsets.begin() + num_rows + 1).release(),
        int32s_col(values, values + 2 * num_rows).release(),
        0,
        cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED)));
    }

    auto const is_dict  = dict_policy == cudf::io::dictionary_policy::ALWAYS;
    auto expected       = std::make_unique<cudf::table>(std::move(columns));
    auto input_metadata = cudf::io::table_input_metadata{expected->view()};
    // DELTA_BYTE_ARRAY is not combined with the page index written below, see #24389
    if (is_dict) {
      input_metadata.column_metadata[2].set_encoding(cudf::io::column_encoding::DELTA_BYTE_ARRAY);
    }
    input_metadata.column_metadata[3].set_encoding(
      cudf::io::column_encoding::DELTA_LENGTH_BYTE_ARRAY);
    input_metadata.column_metadata[4].set_encoding(cudf::io::column_encoding::DELTA_BINARY_PACKED);
    input_metadata.column_metadata[5].set_encoding(cudf::io::column_encoding::BYTE_STREAM_SPLIT);

    auto const filepath = temp_env->get_temp_filepath(
      std::string{"chunked_read_pages_outside_chunk"} + (with_list ? "_list" : "") +
      (is_dict ? "_dict" : "") + ".parquet");
    // Several row groups, small pages, and a page index for the files without dictionaries
    auto const write_opts =
      cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, expected->view())
        .metadata(input_metadata)
        .row_group_size_rows(10'000)
        .max_page_size_bytes(32 * 1024)
        .dictionary_policy(dict_policy)
        .stats_level(is_dict ? cudf::io::statistics_freq::STATISTICS_ROWGROUP
                             : cudf::io::statistics_freq::STATISTICS_COLUMN)
        .write_v2_headers(true)
        .build();
    cudf::io::write_parquet(write_opts);
    return std::pair{std::move(expected), filepath};
  };

  for (auto const with_list : {false, true}) {
    for (auto const dict_policy :
         {cudf::io::dictionary_policy::NEVER, cudf::io::dictionary_policy::ALWAYS}) {
      auto const [expected, filepath] = generate_input(with_list, dict_policy);
      auto const read_opts =
        cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath}).build();
      for (auto const output_limit : {std::size_t{500'000}, std::size_t{2'000'000}}) {
        for (auto const input_limit : {std::size_t{0}, std::size_t{500'000}}) {
          auto const reader =
            cudf::io::chunked_parquet_reader(output_limit, input_limit, read_opts);
          EXPECT_GT(expect_chunks_equivalent(reader, expected->view()), 1);
        }
      }

      auto constexpr skip_rows      = 4'321;
      auto constexpr num_rows_bound = 23'456;
      auto const bounded_expected =
        cudf::slice(expected->view(), {skip_rows, skip_rows + num_rows_bound})[0];
      auto const bounded_read_opts =
        cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
          .skip_rows(skip_rows)
          .num_rows(num_rows_bound)
          .build();
      CUDF_TEST_EXPECT_TABLES_EQUIVALENT(bounded_expected,
                                         cudf::io::read_parquet(bounded_read_opts).tbl->view());
      auto const bounded_reader =
        cudf::io::chunked_parquet_reader(500'000, 500'000, bounded_read_opts);
      EXPECT_GT(expect_chunks_equivalent(bounded_reader, bounded_expected), 1);

      auto const two_sources_read_opts =
        cudf::io::parquet_reader_options::builder(cudf::io::source_info{{filepath, filepath}})
          .build();
      auto const two_sources_expected =
        cudf::concatenate(std::vector<cudf::table_view>{expected->view(), expected->view()});
      auto const two_sources_reader =
        cudf::io::chunked_parquet_reader(2'000'000, 0, two_sources_read_opts);
      EXPECT_GT(expect_chunks_equivalent(two_sources_reader, two_sources_expected->view()), 1);
    }
  }
}

TEST_F(ParquetChunkedReaderTest, TestChunkedReadListRowsSplitAcrossPages)
{
  // Pages without rows in a chunk skip their per-chunk work, except for list columns, whose rows
  // can be split across pages. cuDF's writer starts pages at row boundaries, so this file was
  // written by pyarrow with V1 data pages and no page index, which split rows across pages. Row 32
  // of the list column `a` holds 160 values over 5 pages, 4 of which start no row. Column `b` holds
  // the row index.
  //
  //   import pyarrow as pa, pyarrow.parquet as pq
  //   sizes = [160 if i == 32 else 2 for i in range(64)]
  //   starts = [sum(sizes[:i]) for i in range(64)]
  //   a = pa.array([list(range(s, s + n)) for s, n in zip(starts, sizes)], pa.list_(pa.int32()))
  //   pq.write_table(pa.table({"a": a, "b": pa.array(range(64), pa.int32())}), path,
  //                  data_page_size=128, write_batch_size=16, data_page_version="1.0",
  //                  write_page_index=False, use_dictionary=False, compression="NONE",
  //                  write_statistics=False, store_schema=False)
  auto constexpr num_rows   = 64;
  auto constexpr split_row  = 32;
  auto constexpr split_size = 160;
  auto constexpr row_size   = 2;

  constexpr std::array<unsigned char, 2015> file_bytes{
    0x50, 0x41, 0x52, 0x31, 0x15, 0x00, 0x15, 0x9e, 0x02, 0x15, 0x9e, 0x02, 0x2c, 0x15, 0x40, 0x15,
    0x00, 0x15, 0x06, 0x15, 0x06, 0x1c, 0x00, 0x00, 0x00, 0x05, 0x00, 0x00, 0x00, 0x09, 0xaa, 0xaa,
    0xaa, 0xaa, 0x02, 0x00, 0x00, 0x00, 0x40, 0x03, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
    0x02, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x05, 0x00, 0x00, 0x00,
    0x06, 0x00, 0x00, 0x00, 0x07, 0x00, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00, 0x09, 0x00, 0x00, 0x00,
    0x0a, 0x00, 0x00, 0x00, 0x0b, 0x00, 0x00, 0x00, 0x0c, 0x00, 0x00, 0x00, 0x0d, 0x00, 0x00, 0x00,
    0x0e, 0x00, 0x00, 0x00, 0x0f, 0x00, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00, 0x11, 0x00, 0x00, 0x00,
    0x12, 0x00, 0x00, 0x00, 0x13, 0x00, 0x00, 0x00, 0x14, 0x00, 0x00, 0x00, 0x15, 0x00, 0x00, 0x00,
    0x16, 0x00, 0x00, 0x00, 0x17, 0x00, 0x00, 0x00, 0x18, 0x00, 0x00, 0x00, 0x19, 0x00, 0x00, 0x00,
    0x1a, 0x00, 0x00, 0x00, 0x1b, 0x00, 0x00, 0x00, 0x1c, 0x00, 0x00, 0x00, 0x1d, 0x00, 0x00, 0x00,
    0x1e, 0x00, 0x00, 0x00, 0x1f, 0x00, 0x00, 0x00, 0x15, 0x00, 0x15, 0x9e, 0x02, 0x15, 0x9e, 0x02,
    0x2c, 0x15, 0x40, 0x15, 0x00, 0x15, 0x06, 0x15, 0x06, 0x1c, 0x00, 0x00, 0x00, 0x05, 0x00, 0x00,
    0x00, 0x09, 0xaa, 0xaa, 0xaa, 0xaa, 0x02, 0x00, 0x00, 0x00, 0x40, 0x03, 0x20, 0x00, 0x00, 0x00,
    0x21, 0x00, 0x00, 0x00, 0x22, 0x00, 0x00, 0x00, 0x23, 0x00, 0x00, 0x00, 0x24, 0x00, 0x00, 0x00,
    0x25, 0x00, 0x00, 0x00, 0x26, 0x00, 0x00, 0x00, 0x27, 0x00, 0x00, 0x00, 0x28, 0x00, 0x00, 0x00,
    0x29, 0x00, 0x00, 0x00, 0x2a, 0x00, 0x00, 0x00, 0x2b, 0x00, 0x00, 0x00, 0x2c, 0x00, 0x00, 0x00,
    0x2d, 0x00, 0x00, 0x00, 0x2e, 0x00, 0x00, 0x00, 0x2f, 0x00, 0x00, 0x00, 0x30, 0x00, 0x00, 0x00,
    0x31, 0x00, 0x00, 0x00, 0x32, 0x00, 0x00, 0x00, 0x33, 0x00, 0x00, 0x00, 0x34, 0x00, 0x00, 0x00,
    0x35, 0x00, 0x00, 0x00, 0x36, 0x00, 0x00, 0x00, 0x37, 0x00, 0x00, 0x00, 0x38, 0x00, 0x00, 0x00,
    0x39, 0x00, 0x00, 0x00, 0x3a, 0x00, 0x00, 0x00, 0x3b, 0x00, 0x00, 0x00, 0x3c, 0x00, 0x00, 0x00,
    0x3d, 0x00, 0x00, 0x00, 0x3e, 0x00, 0x00, 0x00, 0x3f, 0x00, 0x00, 0x00, 0x15, 0x00, 0x15, 0x9c,
    0x02, 0x15, 0x9c, 0x02, 0x2c, 0x15, 0x40, 0x15, 0x00, 0x15, 0x06, 0x15, 0x06, 0x1c, 0x00, 0x00,
    0x00, 0x04, 0x00, 0x00, 0x00, 0x03, 0xfe, 0x30, 0x01, 0x02, 0x00, 0x00, 0x00, 0x40, 0x03, 0x40,
    0x00, 0x00, 0x00, 0x41, 0x00, 0x00, 0x00, 0x42, 0x00, 0x00, 0x00, 0x43, 0x00, 0x00, 0x00, 0x44,
    0x00, 0x00, 0x00, 0x45, 0x00, 0x00, 0x00, 0x46, 0x00, 0x00, 0x00, 0x47, 0x00, 0x00, 0x00, 0x48,
    0x00, 0x00, 0x00, 0x49, 0x00, 0x00, 0x00, 0x4a, 0x00, 0x00, 0x00, 0x4b, 0x00, 0x00, 0x00, 0x4c,
    0x00, 0x00, 0x00, 0x4d, 0x00, 0x00, 0x00, 0x4e, 0x00, 0x00, 0x00, 0x4f, 0x00, 0x00, 0x00, 0x50,
    0x00, 0x00, 0x00, 0x51, 0x00, 0x00, 0x00, 0x52, 0x00, 0x00, 0x00, 0x53, 0x00, 0x00, 0x00, 0x54,
    0x00, 0x00, 0x00, 0x55, 0x00, 0x00, 0x00, 0x56, 0x00, 0x00, 0x00, 0x57, 0x00, 0x00, 0x00, 0x58,
    0x00, 0x00, 0x00, 0x59, 0x00, 0x00, 0x00, 0x5a, 0x00, 0x00, 0x00, 0x5b, 0x00, 0x00, 0x00, 0x5c,
    0x00, 0x00, 0x00, 0x5d, 0x00, 0x00, 0x00, 0x5e, 0x00, 0x00, 0x00, 0x5f, 0x00, 0x00, 0x00, 0x15,
    0x00, 0x15, 0x98, 0x02, 0x15, 0x98, 0x02, 0x2c, 0x15, 0x40, 0x15, 0x00, 0x15, 0x06, 0x15, 0x06,
    0x1c, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x40, 0x01, 0x02, 0x00, 0x00, 0x00, 0x40, 0x03,
    0x60, 0x00, 0x00, 0x00, 0x61, 0x00, 0x00, 0x00, 0x62, 0x00, 0x00, 0x00, 0x63, 0x00, 0x00, 0x00,
    0x64, 0x00, 0x00, 0x00, 0x65, 0x00, 0x00, 0x00, 0x66, 0x00, 0x00, 0x00, 0x67, 0x00, 0x00, 0x00,
    0x68, 0x00, 0x00, 0x00, 0x69, 0x00, 0x00, 0x00, 0x6a, 0x00, 0x00, 0x00, 0x6b, 0x00, 0x00, 0x00,
    0x6c, 0x00, 0x00, 0x00, 0x6d, 0x00, 0x00, 0x00, 0x6e, 0x00, 0x00, 0x00, 0x6f, 0x00, 0x00, 0x00,
    0x70, 0x00, 0x00, 0x00, 0x71, 0x00, 0x00, 0x00, 0x72, 0x00, 0x00, 0x00, 0x73, 0x00, 0x00, 0x00,
    0x74, 0x00, 0x00, 0x00, 0x75, 0x00, 0x00, 0x00, 0x76, 0x00, 0x00, 0x00, 0x77, 0x00, 0x00, 0x00,
    0x78, 0x00, 0x00, 0x00, 0x79, 0x00, 0x00, 0x00, 0x7a, 0x00, 0x00, 0x00, 0x7b, 0x00, 0x00, 0x00,
    0x7c, 0x00, 0x00, 0x00, 0x7d, 0x00, 0x00, 0x00, 0x7e, 0x00, 0x00, 0x00, 0x7f, 0x00, 0x00, 0x00,
    0x15, 0x00, 0x15, 0x98, 0x02, 0x15, 0x98, 0x02, 0x2c, 0x15, 0x40, 0x15, 0x00, 0x15, 0x06, 0x15,
    0x06, 0x1c, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x40, 0x01, 0x02, 0x00, 0x00, 0x00, 0x40,
    0x03, 0x80, 0x00, 0x00, 0x00, 0x81, 0x00, 0x00, 0x00, 0x82, 0x00, 0x00, 0x00, 0x83, 0x00, 0x00,
    0x00, 0x84, 0x00, 0x00, 0x00, 0x85, 0x00, 0x00, 0x00, 0x86, 0x00, 0x00, 0x00, 0x87, 0x00, 0x00,
    0x00, 0x88, 0x00, 0x00, 0x00, 0x89, 0x00, 0x00, 0x00, 0x8a, 0x00, 0x00, 0x00, 0x8b, 0x00, 0x00,
    0x00, 0x8c, 0x00, 0x00, 0x00, 0x8d, 0x00, 0x00, 0x00, 0x8e, 0x00, 0x00, 0x00, 0x8f, 0x00, 0x00,
    0x00, 0x90, 0x00, 0x00, 0x00, 0x91, 0x00, 0x00, 0x00, 0x92, 0x00, 0x00, 0x00, 0x93, 0x00, 0x00,
    0x00, 0x94, 0x00, 0x00, 0x00, 0x95, 0x00, 0x00, 0x00, 0x96, 0x00, 0x00, 0x00, 0x97, 0x00, 0x00,
    0x00, 0x98, 0x00, 0x00, 0x00, 0x99, 0x00, 0x00, 0x00, 0x9a, 0x00, 0x00, 0x00, 0x9b, 0x00, 0x00,
    0x00, 0x9c, 0x00, 0x00, 0x00, 0x9d, 0x00, 0x00, 0x00, 0x9e, 0x00, 0x00, 0x00, 0x9f, 0x00, 0x00,
    0x00, 0x15, 0x00, 0x15, 0x98, 0x02, 0x15, 0x98, 0x02, 0x2c, 0x15, 0x40, 0x15, 0x00, 0x15, 0x06,
    0x15, 0x06, 0x1c, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x40, 0x01, 0x02, 0x00, 0x00, 0x00,
    0x40, 0x03, 0xa0, 0x00, 0x00, 0x00, 0xa1, 0x00, 0x00, 0x00, 0xa2, 0x00, 0x00, 0x00, 0xa3, 0x00,
    0x00, 0x00, 0xa4, 0x00, 0x00, 0x00, 0xa5, 0x00, 0x00, 0x00, 0xa6, 0x00, 0x00, 0x00, 0xa7, 0x00,
    0x00, 0x00, 0xa8, 0x00, 0x00, 0x00, 0xa9, 0x00, 0x00, 0x00, 0xaa, 0x00, 0x00, 0x00, 0xab, 0x00,
    0x00, 0x00, 0xac, 0x00, 0x00, 0x00, 0xad, 0x00, 0x00, 0x00, 0xae, 0x00, 0x00, 0x00, 0xaf, 0x00,
    0x00, 0x00, 0xb0, 0x00, 0x00, 0x00, 0xb1, 0x00, 0x00, 0x00, 0xb2, 0x00, 0x00, 0x00, 0xb3, 0x00,
    0x00, 0x00, 0xb4, 0x00, 0x00, 0x00, 0xb5, 0x00, 0x00, 0x00, 0xb6, 0x00, 0x00, 0x00, 0xb7, 0x00,
    0x00, 0x00, 0xb8, 0x00, 0x00, 0x00, 0xb9, 0x00, 0x00, 0x00, 0xba, 0x00, 0x00, 0x00, 0xbb, 0x00,
    0x00, 0x00, 0xbc, 0x00, 0x00, 0x00, 0xbd, 0x00, 0x00, 0x00, 0xbe, 0x00, 0x00, 0x00, 0xbf, 0x00,
    0x00, 0x00, 0x15, 0x00, 0x15, 0x98, 0x02, 0x15, 0x98, 0x02, 0x2c, 0x15, 0x40, 0x15, 0x00, 0x15,
    0x06, 0x15, 0x06, 0x1c, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x40, 0x01, 0x02, 0x00, 0x00,
    0x00, 0x40, 0x03, 0xc0, 0x00, 0x00, 0x00, 0xc1, 0x00, 0x00, 0x00, 0xc2, 0x00, 0x00, 0x00, 0xc3,
    0x00, 0x00, 0x00, 0xc4, 0x00, 0x00, 0x00, 0xc5, 0x00, 0x00, 0x00, 0xc6, 0x00, 0x00, 0x00, 0xc7,
    0x00, 0x00, 0x00, 0xc8, 0x00, 0x00, 0x00, 0xc9, 0x00, 0x00, 0x00, 0xca, 0x00, 0x00, 0x00, 0xcb,
    0x00, 0x00, 0x00, 0xcc, 0x00, 0x00, 0x00, 0xcd, 0x00, 0x00, 0x00, 0xce, 0x00, 0x00, 0x00, 0xcf,
    0x00, 0x00, 0x00, 0xd0, 0x00, 0x00, 0x00, 0xd1, 0x00, 0x00, 0x00, 0xd2, 0x00, 0x00, 0x00, 0xd3,
    0x00, 0x00, 0x00, 0xd4, 0x00, 0x00, 0x00, 0xd5, 0x00, 0x00, 0x00, 0xd6, 0x00, 0x00, 0x00, 0xd7,
    0x00, 0x00, 0x00, 0xd8, 0x00, 0x00, 0x00, 0xd9, 0x00, 0x00, 0x00, 0xda, 0x00, 0x00, 0x00, 0xdb,
    0x00, 0x00, 0x00, 0xdc, 0x00, 0x00, 0x00, 0xdd, 0x00, 0x00, 0x00, 0xde, 0x00, 0x00, 0x00, 0xdf,
    0x00, 0x00, 0x00, 0x15, 0x00, 0x15, 0x9e, 0x02, 0x15, 0x9e, 0x02, 0x2c, 0x15, 0x40, 0x15, 0x00,
    0x15, 0x06, 0x15, 0x06, 0x1c, 0x00, 0x00, 0x00, 0x05, 0x00, 0x00, 0x00, 0x09, 0xaa, 0xaa, 0xaa,
    0xaa, 0x02, 0x00, 0x00, 0x00, 0x40, 0x03, 0xe0, 0x00, 0x00, 0x00, 0xe1, 0x00, 0x00, 0x00, 0xe2,
    0x00, 0x00, 0x00, 0xe3, 0x00, 0x00, 0x00, 0xe4, 0x00, 0x00, 0x00, 0xe5, 0x00, 0x00, 0x00, 0xe6,
    0x00, 0x00, 0x00, 0xe7, 0x00, 0x00, 0x00, 0xe8, 0x00, 0x00, 0x00, 0xe9, 0x00, 0x00, 0x00, 0xea,
    0x00, 0x00, 0x00, 0xeb, 0x00, 0x00, 0x00, 0xec, 0x00, 0x00, 0x00, 0xed, 0x00, 0x00, 0x00, 0xee,
    0x00, 0x00, 0x00, 0xef, 0x00, 0x00, 0x00, 0xf0, 0x00, 0x00, 0x00, 0xf1, 0x00, 0x00, 0x00, 0xf2,
    0x00, 0x00, 0x00, 0xf3, 0x00, 0x00, 0x00, 0xf4, 0x00, 0x00, 0x00, 0xf5, 0x00, 0x00, 0x00, 0xf6,
    0x00, 0x00, 0x00, 0xf7, 0x00, 0x00, 0x00, 0xf8, 0x00, 0x00, 0x00, 0xf9, 0x00, 0x00, 0x00, 0xfa,
    0x00, 0x00, 0x00, 0xfb, 0x00, 0x00, 0x00, 0xfc, 0x00, 0x00, 0x00, 0xfd, 0x00, 0x00, 0x00, 0xfe,
    0x00, 0x00, 0x00, 0xff, 0x00, 0x00, 0x00, 0x15, 0x00, 0x15, 0x8e, 0x02, 0x15, 0x8e, 0x02, 0x2c,
    0x15, 0x3c, 0x15, 0x00, 0x15, 0x06, 0x15, 0x06, 0x1c, 0x00, 0x00, 0x00, 0x05, 0x00, 0x00, 0x00,
    0x09, 0xaa, 0xaa, 0xaa, 0x2a, 0x02, 0x00, 0x00, 0x00, 0x3c, 0x03, 0x00, 0x01, 0x00, 0x00, 0x01,
    0x01, 0x00, 0x00, 0x02, 0x01, 0x00, 0x00, 0x03, 0x01, 0x00, 0x00, 0x04, 0x01, 0x00, 0x00, 0x05,
    0x01, 0x00, 0x00, 0x06, 0x01, 0x00, 0x00, 0x07, 0x01, 0x00, 0x00, 0x08, 0x01, 0x00, 0x00, 0x09,
    0x01, 0x00, 0x00, 0x0a, 0x01, 0x00, 0x00, 0x0b, 0x01, 0x00, 0x00, 0x0c, 0x01, 0x00, 0x00, 0x0d,
    0x01, 0x00, 0x00, 0x0e, 0x01, 0x00, 0x00, 0x0f, 0x01, 0x00, 0x00, 0x10, 0x01, 0x00, 0x00, 0x11,
    0x01, 0x00, 0x00, 0x12, 0x01, 0x00, 0x00, 0x13, 0x01, 0x00, 0x00, 0x14, 0x01, 0x00, 0x00, 0x15,
    0x01, 0x00, 0x00, 0x16, 0x01, 0x00, 0x00, 0x17, 0x01, 0x00, 0x00, 0x18, 0x01, 0x00, 0x00, 0x19,
    0x01, 0x00, 0x00, 0x1a, 0x01, 0x00, 0x00, 0x1b, 0x01, 0x00, 0x00, 0x1c, 0x01, 0x00, 0x00, 0x1d,
    0x01, 0x00, 0x00, 0x15, 0x00, 0x15, 0x8c, 0x02, 0x15, 0x8c, 0x02, 0x2c, 0x15, 0x40, 0x15, 0x00,
    0x15, 0x06, 0x15, 0x06, 0x1c, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x40, 0x01, 0x00, 0x00,
    0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x04, 0x00,
    0x00, 0x00, 0x05, 0x00, 0x00, 0x00, 0x06, 0x00, 0x00, 0x00, 0x07, 0x00, 0x00, 0x00, 0x08, 0x00,
    0x00, 0x00, 0x09, 0x00, 0x00, 0x00, 0x0a, 0x00, 0x00, 0x00, 0x0b, 0x00, 0x00, 0x00, 0x0c, 0x00,
    0x00, 0x00, 0x0d, 0x00, 0x00, 0x00, 0x0e, 0x00, 0x00, 0x00, 0x0f, 0x00, 0x00, 0x00, 0x10, 0x00,
    0x00, 0x00, 0x11, 0x00, 0x00, 0x00, 0x12, 0x00, 0x00, 0x00, 0x13, 0x00, 0x00, 0x00, 0x14, 0x00,
    0x00, 0x00, 0x15, 0x00, 0x00, 0x00, 0x16, 0x00, 0x00, 0x00, 0x17, 0x00, 0x00, 0x00, 0x18, 0x00,
    0x00, 0x00, 0x19, 0x00, 0x00, 0x00, 0x1a, 0x00, 0x00, 0x00, 0x1b, 0x00, 0x00, 0x00, 0x1c, 0x00,
    0x00, 0x00, 0x1d, 0x00, 0x00, 0x00, 0x1e, 0x00, 0x00, 0x00, 0x1f, 0x00, 0x00, 0x00, 0x15, 0x00,
    0x15, 0x8c, 0x02, 0x15, 0x8c, 0x02, 0x2c, 0x15, 0x40, 0x15, 0x00, 0x15, 0x06, 0x15, 0x06, 0x1c,
    0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x40, 0x01, 0x20, 0x00, 0x00, 0x00, 0x21, 0x00, 0x00,
    0x00, 0x22, 0x00, 0x00, 0x00, 0x23, 0x00, 0x00, 0x00, 0x24, 0x00, 0x00, 0x00, 0x25, 0x00, 0x00,
    0x00, 0x26, 0x00, 0x00, 0x00, 0x27, 0x00, 0x00, 0x00, 0x28, 0x00, 0x00, 0x00, 0x29, 0x00, 0x00,
    0x00, 0x2a, 0x00, 0x00, 0x00, 0x2b, 0x00, 0x00, 0x00, 0x2c, 0x00, 0x00, 0x00, 0x2d, 0x00, 0x00,
    0x00, 0x2e, 0x00, 0x00, 0x00, 0x2f, 0x00, 0x00, 0x00, 0x30, 0x00, 0x00, 0x00, 0x31, 0x00, 0x00,
    0x00, 0x32, 0x00, 0x00, 0x00, 0x33, 0x00, 0x00, 0x00, 0x34, 0x00, 0x00, 0x00, 0x35, 0x00, 0x00,
    0x00, 0x36, 0x00, 0x00, 0x00, 0x37, 0x00, 0x00, 0x00, 0x38, 0x00, 0x00, 0x00, 0x39, 0x00, 0x00,
    0x00, 0x3a, 0x00, 0x00, 0x00, 0x3b, 0x00, 0x00, 0x00, 0x3c, 0x00, 0x00, 0x00, 0x3d, 0x00, 0x00,
    0x00, 0x3e, 0x00, 0x00, 0x00, 0x3f, 0x00, 0x00, 0x00, 0x15, 0x04, 0x19, 0x5c, 0x35, 0x00, 0x18,
    0x06, 0x73, 0x63, 0x68, 0x65, 0x6d, 0x61, 0x15, 0x04, 0x00, 0x35, 0x02, 0x18, 0x01, 0x61, 0x15,
    0x02, 0x15, 0x06, 0x4c, 0x3c, 0x00, 0x00, 0x00, 0x35, 0x04, 0x18, 0x04, 0x6c, 0x69, 0x73, 0x74,
    0x15, 0x02, 0x00, 0x15, 0x02, 0x25, 0x02, 0x18, 0x07, 0x65, 0x6c, 0x65, 0x6d, 0x65, 0x6e, 0x74,
    0x00, 0x15, 0x02, 0x25, 0x02, 0x18, 0x01, 0x62, 0x00, 0x16, 0x80, 0x01, 0x19, 0x1c, 0x19, 0x2c,
    0x26, 0x00, 0x1c, 0x15, 0x02, 0x19, 0x25, 0x06, 0x00, 0x19, 0x38, 0x01, 0x61, 0x04, 0x6c, 0x69,
    0x73, 0x74, 0x07, 0x65, 0x6c, 0x65, 0x6d, 0x65, 0x6e, 0x74, 0x15, 0x00, 0x16, 0xbc, 0x04, 0x16,
    0xde, 0x16, 0x16, 0xde, 0x16, 0x26, 0x08, 0x49, 0x1c, 0x15, 0x00, 0x15, 0x00, 0x15, 0x12, 0x00,
    0x3c, 0x29, 0x26, 0x80, 0x01, 0xbc, 0x03, 0x19, 0x46, 0x00, 0x00, 0x00, 0xbc, 0x04, 0x00, 0x00,
    0x00, 0x26, 0x00, 0x1c, 0x15, 0x02, 0x19, 0x25, 0x06, 0x00, 0x19, 0x18, 0x01, 0x62, 0x15, 0x00,
    0x16, 0x80, 0x01, 0x16, 0xec, 0x04, 0x16, 0xec, 0x04, 0x26, 0xe6, 0x16, 0x49, 0x1c, 0x15, 0x00,
    0x15, 0x00, 0x15, 0x04, 0x00, 0x3c, 0x29, 0x06, 0x19, 0x26, 0x00, 0x80, 0x01, 0x00, 0x00, 0x00,
    0x16, 0xca, 0x1b, 0x16, 0x80, 0x01, 0x26, 0x08, 0x16, 0xca, 0x1b, 0x00, 0x28, 0x20, 0x70, 0x61,
    0x72, 0x71, 0x75, 0x65, 0x74, 0x2d, 0x63, 0x70, 0x70, 0x2d, 0x61, 0x72, 0x72, 0x6f, 0x77, 0x20,
    0x76, 0x65, 0x72, 0x73, 0x69, 0x6f, 0x6e, 0x20, 0x32, 0x32, 0x2e, 0x30, 0x2e, 0x30, 0x19, 0x2c,
    0x1c, 0x00, 0x00, 0x1c, 0x00, 0x00, 0x00, 0xee, 0x00, 0x00, 0x00, 0x50, 0x41, 0x52, 0x31};
  auto const source = cudf::io::source_info{cudf::host_span<std::byte const>{
    reinterpret_cast<std::byte const*>(file_bytes.data()), file_bytes.size()}};

  std::vector<cudf::size_type> offsets(num_rows + 1, row_size);
  offsets.front()        = 0;
  offsets[split_row + 1] = split_size;
  std::inclusive_scan(offsets.begin(), offsets.end(), offsets.begin());
  auto const values = cuda::counting_iterator<int32_t>{0};
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.emplace_back(
    cudf::make_lists_column(num_rows,
                            int32s_col(offsets.begin(), offsets.end()).release(),
                            int32s_col(values, values + offsets.back()).release(),
                            0,
                            cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED)));
  columns.emplace_back(int32s_col(values, values + num_rows).release());
  auto const expected = std::make_unique<cudf::table>(std::move(columns));

  auto const read_opts = cudf::io::parquet_reader_options::builder(source).build();
  CUDF_TEST_EXPECT_TABLES_EQUIVALENT(expected->view(),
                                     cudf::io::read_parquet(read_opts).tbl->view());

  for (auto const output_limit : {std::size_t{1}, std::size_t{1'000}}) {
    // No pass read limit, so that all output chunks are read from the same subpass
    auto const reader = cudf::io::chunked_parquet_reader(output_limit, 0, read_opts);
    EXPECT_GT(expect_chunks_equivalent(reader, expected->view()), 1);
  }

  // Row bounds that are, start with, end with or contain the split row
  for (auto const& [skip_rows, num_bounded_rows] :
       std::vector<std::pair<cudf::size_type, cudf::size_type>>{
         {split_row, 1}, {split_row - 2, 3}, {split_row, 5}, {split_row - 2, 5}}) {
    auto const bounded_read_opts = cudf::io::parquet_reader_options::builder(source)
                                     .skip_rows(skip_rows)
                                     .num_rows(num_bounded_rows)
                                     .build();
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(
      cudf::slice(expected->view(), {skip_rows, skip_rows + num_bounded_rows})[0],
      cudf::io::read_parquet(bounded_read_opts).tbl->view());
  }
}

TEST_F(ParquetChunkedReaderTest, TestChunkedReadWithString)
{
  auto constexpr num_rows = 60'000;

  auto const generate_input = [num_rows](bool nullable, bool use_delta) {
    std::vector<std::unique_ptr<cudf::column>> input_columns;
    auto const value_iter = cuda::counting_iterator<int32_t>{0};

    // ints                                            Page    total bytes   cumulative bytes
    // 20000 rows of 4 bytes each                    = A0      80000         80000
    // 20000 rows of 4 bytes each                    = A1      80000         160000
    // 20000 rows of 4 bytes each                    = A2      80000         240000
    input_columns.emplace_back(int32s_col(value_iter, value_iter + num_rows).release());

    // strings                                         Page    total bytes   cumulative bytes
    // 20000 rows of 1 char each    (20000  + 80004) = B0      100004        100004
    // 20000 rows of 4 chars each   (80000  + 80004) = B1      160004        260008
    // 20000 rows of 16 chars each  (320000 + 80004) = B2      400004        660012
    auto const strings    = std::vector<std::string>{"a", "bbbb", "cccccccccccccccc"};
    auto const str_values = std::views::iota(int32_t{0}) | std::views::transform([&](int32_t i) {
                              if (i < 20000) { return strings[0]; }
                              if (i < 40000) { return strings[1]; }
                              return strings[2];
                            });
    auto const str_iter   = str_values.begin();
    input_columns.emplace_back(strings_col(str_iter, str_iter + num_rows).release());

    // Cumulative sizes:
    // A0 + B0 :  180004
    // A1 + B1 :  420008
    // A2 + B2 :  900012
    //                                    skip_rows / num_rows
    // byte_limit==500000  should give 2 chunks: {0, 40000}, {40000, 20000}
    // byte_limit==1000000 should give 1 chunks: {0, 60000},
    return write_file(input_columns,
                      "chunked_read_with_strings",
                      nullable,
                      use_delta,
                      512 * 1024,  // 512KB per page
                      20000        // 20k rows per page
    );
  };

  auto const [expected_no_null, filepath_no_null]                   = generate_input(false, false);
  auto const [expected_with_nulls, filepath_with_nulls]             = generate_input(true, false);
  auto const [expected_no_null_delta, filepath_no_null_delta]       = generate_input(false, true);
  auto const [expected_with_nulls_delta, filepath_with_nulls_delta] = generate_input(true, true);

  // Test with zero limit: everything will be read in one chunk
  {
    // Separately materialize datasource and metadata and use them to construct the chunked reader
    auto sources   = cudf::io::make_datasources(cudf::io::source_info{filepath_no_null});
    auto metadatas = cudf::io::read_parquet_footers(sources);
    auto const [result, num_chunks] = chunked_read(std::move(sources), std::move(metadatas), 0);
    EXPECT_EQ(num_chunks, 1);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected_no_null, *result);
  }
  {
    // Separately materialize datasource and metadata and use them to construct the chunked reader
    auto sources   = cudf::io::make_datasources(cudf::io::source_info{filepath_with_nulls});
    auto metadatas = cudf::io::read_parquet_footers(sources);
    auto const [result, num_chunks] = chunked_read(std::move(sources), std::move(metadatas), 0);
    EXPECT_EQ(num_chunks, 1);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected_with_nulls, *result);
  }
  {
    auto const [result, num_chunks] = chunked_read(filepath_no_null_delta, 0);
    EXPECT_EQ(num_chunks, 1);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected_no_null_delta, *result);
  }
  {
    auto const [result, num_chunks] = chunked_read(filepath_with_nulls_delta, 0);
    EXPECT_EQ(num_chunks, 1);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected_with_nulls_delta, *result);
  }

  // Test with a very small limit: 1 byte
  {
    // Separately materialize datasource and metadata and use them to construct the chunked reader
    auto sources   = cudf::io::make_datasources(cudf::io::source_info{filepath_no_null});
    auto metadatas = cudf::io::read_parquet_footers(sources);

    auto const [result, num_chunks] = chunked_read(std::move(sources), std::move(metadatas), 1);
    EXPECT_EQ(num_chunks, 3);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected_no_null, *result);
  }
  {
    auto const [result, num_chunks] = chunked_read(filepath_with_nulls, 1);
    EXPECT_EQ(num_chunks, 3);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected_with_nulls, *result);
  }
  {
    auto const [result, num_chunks] = chunked_read(filepath_no_null_delta, 1);
    EXPECT_EQ(num_chunks, 3);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected_no_null_delta, *result);
  }
  {
    auto const [result, num_chunks] = chunked_read(filepath_with_nulls_delta, 1);
    EXPECT_EQ(num_chunks, 3);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected_with_nulls_delta, *result);
  }

  // Test with a very large limit
  {
    auto const [result, num_chunks] = chunked_read(filepath_no_null, 2L << 40);
    // EXPECT_EQ(num_chunks, 1);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected_no_null, *result);
  }
  {
    auto const [result, num_chunks] = chunked_read(filepath_with_nulls, 2L << 40);
    // EXPECT_EQ(num_chunks, 1);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected_with_nulls, *result);
  }
  {
    auto const [result, num_chunks] = chunked_read(filepath_no_null_delta, 2L << 40);
    // EXPECT_EQ(num_chunks, 1);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected_no_null_delta, *result);
  }
  {
    auto const [result, num_chunks] = chunked_read(filepath_with_nulls_delta, 2L << 40);
    // EXPECT_EQ(num_chunks, 1);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected_with_nulls_delta, *result);
  }

  // Other tests:

  {
    auto const [result, num_chunks] = chunked_read(filepath_no_null, 500'000);
    // EXPECT_EQ(num_chunks, 2);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected_no_null, *result);
  }
  {
    auto const [result, num_chunks] = chunked_read(filepath_with_nulls, 500'000);
    // EXPECT_EQ(num_chunks, 2);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected_with_nulls, *result);
  }
  {
    // Separately materialize datasource and metadata and use them to construct the chunked reader
    auto sources   = cudf::io::make_datasources(cudf::io::source_info{filepath_no_null_delta});
    auto metadatas = cudf::io::read_parquet_footers(sources);
    auto const [result, num_chunks] =
      chunked_read(std::move(sources), std::move(metadatas), 500'000);
    // EXPECT_EQ(num_chunks, 2);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected_no_null_delta, *result);
  }
  {
    auto const [result, num_chunks] = chunked_read(filepath_with_nulls_delta, 500'000);
    // EXPECT_EQ(num_chunks, 2);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected_with_nulls_delta, *result);
  }

  {
    auto const [result, num_chunks] = chunked_read(filepath_no_null, 1'000'000);
    // EXPECT_EQ(num_chunks, 1);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected_no_null, *result);
  }
  {
    auto const [result, num_chunks] = chunked_read(filepath_with_nulls, 1'000'000);
    // EXPECT_EQ(num_chunks, 1);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected_with_nulls, *result);
  }
  {
    auto const [result, num_chunks] = chunked_read(filepath_no_null_delta, 1'000'000);
    // EXPECT_EQ(num_chunks, 1);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected_no_null_delta, *result);
  }
  {
    auto const [result, num_chunks] = chunked_read(filepath_with_nulls_delta, 1'000'000);
    // EXPECT_EQ(num_chunks, 1);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected_with_nulls_delta, *result);
  }
}

TEST_F(ParquetChunkedReaderTest, TestChunkedReadDeltaByteArrayMidPage)
{
  auto constexpr num_rows = 100'000;

  // Short strings sharing a prefix, so that a DELTA_BYTE_ARRAY page holds thousands of rows
  auto const dba_values = std::views::iota(int32_t{0}) | std::views::transform([](int32_t i) {
                            return "shared_prefix_" + std::to_string(i);
                          });
  // Wide strings, so that a page holds a few hundred rows. Output chunks end at the page
  // boundaries of any column, so most of them start in the middle of a DELTA_BYTE_ARRAY page.
  auto const wide_values =
    std::views::iota(int32_t{0}) | std::views::transform([](int32_t i) {
      return std::string(100, static_cast<char>('a' + i % 26)) + std::to_string(i);
    });
  auto const dba_strings  = strings_col(dba_values.begin(), dba_values.begin() + num_rows);
  auto const wide_strings = strings_col(wide_values.begin(), wide_values.begin() + num_rows);
  auto const expected     = cudf::table_view{{dba_strings, wide_strings}};

  auto input_metadata = cudf::io::table_input_metadata{expected};
  input_metadata.column_metadata[0].set_encoding(cudf::io::column_encoding::DELTA_BYTE_ARRAY);
  auto const filepath = temp_env->get_temp_filepath("chunked_read_dba_mid_page.parquet");
  cudf::io::write_parquet(
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, expected)
      .metadata(input_metadata)
      .max_page_size_bytes(32 * 1024)
      .dictionary_policy(cudf::io::dictionary_policy::NEVER)
      .build());

  auto const [result, num_chunks] = chunked_read(filepath, 200'000);
  EXPECT_GT(num_chunks, 1);
  CUDF_TEST_EXPECT_TABLES_EQUAL(expected, result->view());
}

// Regression test for an out-of-bounds write in the Parquet string-offset preprocessing
// (preprocess_string_offsets_kernel / compute_page_offset_count). For plain-encoded (non-
// dictionary) list<string> columns, a single list row can span multiple data pages, producing
// data pages that contain 0 rows. When a subpass row-boundary fell exactly on such a 0-row page,
// the host-side offset-buffer sizing skipped the page while the decode-side kernels still wrote
// its offsets, writing one element past the end of the string offset buffer.
//
// This test induces page-spanning list rows (0-row pages) and reads across subpass boundaries
// that land on them, using both chunked reads and skip_rows/num_rows windows. It validates output
// correctness and is especially effective under compute-sanitizer (memcheck).
TEST_F(ParquetChunkedReaderTest, TestChunkedReadWithPlainListOfStringSpanningPages)
{
  auto constexpr num_rows   = 2'000;
  auto constexpr giant_row  = 1'000;
  auto constexpr giant_size = 40'000;  // list length of the page-spanning row
  auto constexpr small_size = 3;

  // Build a list<string> column where one row is large enough to span many small data pages.
  std::vector<cudf::size_type> list_sizes(num_rows, small_size);
  list_sizes[giant_row] = giant_size;

  std::vector<cudf::size_type> offsets(num_rows + 1, 0);
  for (int i = 0; i < num_rows; ++i) {
    offsets[i + 1] = offsets[i] + list_sizes[i];
  }
  auto const num_children = offsets.back();

  // Distinct strings so the writer uses PLAIN (not dictionary) encoding.
  std::vector<std::string> child_strings(num_children);
  for (int i = 0; i < num_children; ++i) {
    child_strings[i] = "str_" + std::to_string(i);
  }

  auto child_col   = strings_col(child_strings.begin(), child_strings.end()).release();
  auto offsets_col = int32s_col(offsets.begin(), offsets.end()).release();
  auto list_col    = cudf::make_lists_column(num_rows,
                                          std::move(offsets_col),
                                          std::move(child_col),
                                          0,
                                          cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

  std::vector<std::unique_ptr<cudf::column>> cols;
  cols.push_back(std::move(list_col));
  auto const expected = std::make_unique<cudf::table>(std::move(cols));

  // Write plain-encoded (no dictionary, no delta/v2) with small pages so the giant row spans
  // multiple pages, forcing 0-row continuation pages.
  auto const filepath = temp_env->get_temp_filepath("chunked_plain_list_string_spanning.parquet");
  auto const write_opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, expected->view())
      .dictionary_policy(cudf::io::dictionary_policy::NEVER)
      .write_v2_headers(false)
      .compression(cudf::io::compression_type::NONE)
      .max_page_size_bytes(4 * 1024)
      .max_page_size_rows(128)
      .build();
  cudf::io::write_parquet(write_opts);

  // Full read baseline.
  {
    auto const opts =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath}).build();
    auto const result = cudf::io::read_parquet(opts);
    CUDF_TEST_EXPECT_TABLES_EQUAL(expected->view(), result.tbl->view());
  }

  // Chunked reads with small byte limits create subpass boundaries that can fall on the giant
  // row's 0-row pages.
  for (auto const output_limit : std::vector<std::size_t>{1, 1'000, 50'000, 500'000}) {
    auto const [result, num_chunks] = chunked_read(filepath, output_limit);
    CUDF_TEST_EXPECT_TABLES_EQUAL(expected->view(), *result);
  }

  // Non-chunked reads whose skip_rows/num_rows window starts or ends inside the page-spanning
  // row, so the subpass boundary lands on a 0-row page (both the start- and end-boundary cases).
  auto const check_bounds = [&](cudf::size_type skip, cudf::size_type num) {
    auto const opts = cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
                        .skip_rows(skip)
                        .num_rows(num)
                        .build();
    auto const result = cudf::io::read_parquet(opts);
    auto const expected_slice =
      cudf::slice(expected->view(), std::vector<cudf::size_type>{skip, skip + num});
    CUDF_TEST_EXPECT_TABLES_EQUAL(expected_slice.front(), result.tbl->view());
  };

  for (cudf::size_type skip = giant_row - 2; skip <= giant_row + 2; ++skip) {
    for (cudf::size_type end = giant_row - 1; end <= giant_row + 3; ++end) {
      if (end > skip && end <= num_rows) { check_bounds(skip, end - skip); }
    }
  }
}

TEST_F(ParquetChunkedReaderTest, TestChunkedReadWithStringPrecise)
{
  auto constexpr num_rows = 60'000;

  auto const generate_input = [num_rows](bool nullable, bool use_delta) {
    std::vector<std::unique_ptr<cudf::column>> input_columns;

    // strings                                                 Page    total bytes   cumulative
    // 20000 rows alternating 1-4 chars each (50000 + 80004)   A0      130004        130004
    // 20000 rows alternating 1-4 chars each (50000 + 80004)   A1      130004        260008
    // ...
    auto const strings    = std::vector<std::string>{"a", "bbbb"};
    auto const str_values = std::views::iota(int32_t{0}) |
                            std::views::transform([&](int32_t i) { return strings[i % 2]; });
    auto const str_iter = str_values.begin();
    input_columns.emplace_back(strings_col(str_iter, str_iter + num_rows).release());

    // Cumulative sizes:
    // A0 :  130004
    // A1 :  260008
    // A2 :  390012
    return write_file(input_columns,
                      "chunked_read_with_strings_precise",
                      nullable,
                      use_delta,
                      512 * 1024,  // 512KB per page
                      20000        // 20k rows per page
    );
  };

  auto const [expected_no_null, filepath_no_null] = generate_input(false, false);

  // a chunk limit of 1 byte less than 2 pages should force it to produce 3 chunks:
  // each 1 page in size
  {
    auto const [result, num_chunks] = chunked_read(filepath_no_null, 260'007);
    // EXPECT_EQ(num_chunks, 3);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected_no_null, *result);
  }

  // a chunk limit of exactly equal to 2 pages should force it to produce 2 chunks
  // pages 0-1 and page 2
  {
    auto const [result, num_chunks] = chunked_read(filepath_no_null, 260'008);
    // EXPECT_EQ(num_chunks, 2);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected_no_null, *result);
  }
}

TEST_F(ParquetChunkedReaderTest, TestChunkedReadWithStructs)
{
  auto constexpr num_rows = 100'000;

  auto const generate_input = [num_rows](bool nullable) {
    std::vector<std::unique_ptr<cudf::column>> input_columns;
    auto const int_iter = cuda::counting_iterator<int32_t>{0};
    input_columns.emplace_back(int32s_col(int_iter, int_iter + num_rows).release());
    input_columns.emplace_back([=] {
      auto child1 = int32s_col(int_iter, int_iter + num_rows);
      auto child2 = int32s_col(int_iter + num_rows, int_iter + num_rows * 2);

      auto const str_values = std::views::iota(int32_t{0}) |
                              std::views::transform([&](int32_t i) { return std::to_string(i); });
      auto const str_iter = str_values.begin();
      auto child3         = strings_col{str_iter, str_iter + num_rows};

      return structs_col{{child1, child2, child3}}.release();
    }());

    return write_file(input_columns,
                      "chunked_read_with_structs",
                      nullable,
                      false /*delta_encoding*/,
                      512 * 1024,  // 512KB per page
                      20000        // 20k rows per page
    );
  };

  auto const [expected_no_null, filepath_no_null]       = generate_input(false);
  auto const [expected_with_nulls, filepath_with_nulls] = generate_input(true);

  // Test with zero limit: everything will be read in one chunk
  {
    auto const [result, num_chunks] = chunked_read(filepath_no_null, 0);
    EXPECT_EQ(num_chunks, 1);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected_no_null, *result);
  }
  {
    auto const [result, num_chunks] = chunked_read(filepath_with_nulls, 0);
    // EXPECT_EQ(num_chunks, 1);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected_with_nulls, *result);
  }

  // Test with a very small limit: 1 byte
  {
    auto const [result, num_chunks] = chunked_read(filepath_no_null, 1);
    // EXPECT_EQ(num_chunks, 5);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected_no_null, *result);
  }
  {
    auto const [result, num_chunks] = chunked_read(filepath_with_nulls, 1);
    // EXPECT_EQ(num_chunks, 5);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected_with_nulls, *result);
  }

  // Test with a very large limit
  {
    auto const [result, num_chunks] = chunked_read(filepath_no_null, 2L << 40);
    // EXPECT_EQ(num_chunks, 1);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected_no_null, *result);
  }
  {
    auto const [result, num_chunks] = chunked_read(filepath_with_nulls, 2L << 40);
    // EXPECT_EQ(num_chunks, 1);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected_with_nulls, *result);
  }

  // Other tests:

  {
    auto const [result, num_chunks] = chunked_read(filepath_no_null, 500'000);
    // EXPECT_EQ(num_chunks, 5);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected_no_null, *result);
  }
  {
    auto const [result, num_chunks] = chunked_read(filepath_with_nulls, 500'000);
    // EXPECT_EQ(num_chunks, 5);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected_with_nulls, *result);
  }
}

TEST_F(ParquetChunkedReaderTest, TestChunkedReadWithListsNoNulls)
{
  auto constexpr num_rows = 100'000;

  auto const [expected, filepath] = [num_rows]() {
    std::vector<std::unique_ptr<cudf::column>> input_columns;
    // 20000 rows in 1 page consist of:
    //
    // 20001 offsets :   80004  bytes
    // 30000 ints    :   120000 bytes
    // total         :   200004 bytes
    auto const template_lists = int32s_lists_col{{}, {0}, {1, 2}, {3, 4, 5}};

    auto const gather_values =
      std::views::iota(int32_t{0}) | std::views::transform([&](int32_t i) { return i % 4; });
    auto const gather_iter = gather_values.begin();
    auto const gather_map  = int32s_col(gather_iter, gather_iter + num_rows);
    input_columns.emplace_back(
      std::move(cudf::gather(cudf::table_view{{template_lists}}, gather_map)->release().front()));

    auto const bools_lists = bools_lists_col{{}, {false}, {false, true}, {true, true, false}};
    input_columns.emplace_back(
      std::move(cudf::gather(cudf::table_view{{bools_lists}}, gather_map)->release().front()));

    return write_file(input_columns,
                      "chunked_read_with_lists_no_null",
                      false /*nullable*/,
                      false /*delta_encoding*/,
                      512 * 1024,  // 512KB per page
                      20000        // 20k rows per page
    );
  }();

  // Test with zero limit: everything will be read in one chunk
  {
    auto const [result, num_chunks] = chunked_read(filepath, 0);
    EXPECT_EQ(num_chunks, 1);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected, *result);
  }

  // Test with a very small limit: 1 byte
  {
    auto const [result, num_chunks] = chunked_read(filepath, 1);
    // EXPECT_EQ(num_chunks, 5);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected, *result);
  }

  // Test with a very large limit
  {
    auto const [result, num_chunks] = chunked_read(filepath, 2L << 40);
    // EXPECT_EQ(num_chunks, 1);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected, *result);
  }

  // chunk size slightly less than 1 page (forcing it to be at least 1 page per read)
  {
    auto const [result, num_chunks] = chunked_read(filepath, 200'000);
    // EXPECT_EQ(num_chunks, 5);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected, *result);
  }

  // chunk size exactly 1 page
  {
    auto const [result, num_chunks] = chunked_read(filepath, 200'004);
    // EXPECT_EQ(num_chunks, 5);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected, *result);
  }

  // chunk size 2 pages. 3 chunks (2 pages + 2 pages + 1 page)
  {
    auto const [result, num_chunks] = chunked_read(filepath, 400'008);
    // EXPECT_EQ(num_chunks, 3);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected, *result);
  }

  // chunk size 2 pages minus one byte: each chunk will be just one page
  {
    auto const [result, num_chunks] = chunked_read(filepath, 400'007);
    // EXPECT_EQ(num_chunks, 5);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected, *result);
  }
}

TEST_F(ParquetChunkedReaderTest, TestChunkedReadWithListsHavingNulls)
{
  auto constexpr num_rows = 100'000;

  auto const [expected, filepath] = [num_rows]() {
    std::vector<std::unique_ptr<cudf::column>> input_columns;
    // 20000 rows in 1 page consist of:
    //
    // 625 validity words :   2500 bytes   (a null every 4 rows: null at indices [3, 7, 11, ...])
    // 20001 offsets      :   80004  bytes
    // 15000 ints         :   60000 bytes
    // total              :   142504 bytes
    auto const template_lists =
      int32s_lists_col{// these will all be null
                       {},
                       {0},
                       {1, 2},
                       {3, 4, 5, 6, 7, 8, 9} /* this list will be nullified out */};
    auto const gather_values =
      std::views::iota(int32_t{0}) | std::views::transform([&](int32_t i) { return i % 4; });
    auto const gather_iter = gather_values.begin();
    auto const gather_map  = int32s_col(gather_iter, gather_iter + num_rows);
    input_columns.emplace_back(
      std::move(cudf::gather(cudf::table_view{{template_lists}}, gather_map)->release().front()));

    auto const bools_lists = bools_lists_col{
      // these will all be null
      {},
      {false},
      {false, true},
      {true, true, false, true, true, false, false} /* this list will be nullified out */};
    input_columns.emplace_back(
      std::move(cudf::gather(cudf::table_view{{bools_lists}}, gather_map)->release().front()));

    return write_file(input_columns,
                      "chunked_read_with_lists_nulls",
                      true /*nullable*/,
                      false /*delta_encoding*/,
                      512 * 1024,  // 512KB per page
                      20000        // 20k rows per page
    );
  }();

  // Test with zero limit: everything will be read in one chunk
  {
    auto const [result, num_chunks] = chunked_read(filepath, 0);
    EXPECT_EQ(num_chunks, 1);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected, *result);
  }

  // Test with a very small limit: 1 byte
  {
    auto const [result, num_chunks] = chunked_read(filepath, 1);
    // EXPECT_EQ(num_chunks, 5);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected, *result);
  }

  // Test with a very large limit
  {
    auto const [result, num_chunks] = chunked_read(filepath, 2L << 40);
    // EXPECT_EQ(num_chunks, 1);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected, *result);
  }

  // chunk size slightly less than 1 page (forcing it to be at least 1 page per read)
  {
    auto const [result, num_chunks] = chunked_read(filepath, 142'500);
    // EXPECT_EQ(num_chunks, 5);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected, *result);
  }

  // chunk size exactly 1 page
  {
    auto const [result, num_chunks] = chunked_read(filepath, 142'504);
    // EXPECT_EQ(num_chunks, 5);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected, *result);
  }

  // chunk size 2 pages. 3 chunks (2 pages + 2 pages + 1 page)
  {
    auto const [result, num_chunks] = chunked_read(filepath, 285'008);
    // EXPECT_EQ(num_chunks, 3);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected, *result);
  }

  // chunk size 2 pages minus 1 byte: each chunk will be just one page
  {
    auto const [result, num_chunks] = chunked_read(filepath, 285'007);
    // EXPECT_EQ(num_chunks, 5);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected, *result);
  }
}

TEST_F(ParquetChunkedReaderTest, TestChunkedReadWithStructsOfLists)
{
  auto constexpr num_rows = 100'000;

  auto const generate_input = [num_rows](bool nullable) {
    std::vector<std::unique_ptr<cudf::column>> input_columns;
    auto const int_iter = cuda::counting_iterator<int32_t>{0};
    input_columns.emplace_back(int32s_col(int_iter, int_iter + num_rows).release());
    input_columns.emplace_back([=] {
      std::vector<std::unique_ptr<cudf::column>> child_columns;
      child_columns.emplace_back(int32s_col(int_iter, int_iter + num_rows).release());
      child_columns.emplace_back(
        int32s_col(int_iter + num_rows, int_iter + num_rows * 2).release());

      auto const str_values =
        std::views::iota(int32_t{0}) | std::views::transform([&](int32_t i) {
          return std::to_string(i) + "++++++++++++++++++++" + std::to_string(i);
        });
      auto const str_iter = str_values.begin();
      child_columns.emplace_back(strings_col{str_iter, str_iter + num_rows}.release());

      auto const template_lists = int32s_lists_col{{}, {0}, {0, 1}, {0, 1, 2}};
      auto const gather_values =
        std::views::iota(int32_t{0}) | std::views::transform([&](int32_t i) { return i % 4; });
      auto const gather_iter = gather_values.begin();
      auto const gather_map  = int32s_col(gather_iter, gather_iter + num_rows);
      child_columns.emplace_back(
        std::move(cudf::gather(cudf::table_view{{template_lists}}, gather_map)->release().front()));

      return structs_col(std::move(child_columns)).release();
    }());

    return write_file(input_columns,
                      "chunked_read_with_structs_of_lists",
                      nullable,
                      false /*delta_encoding*/,
                      512 * 1024,  // 512KB per page
                      20000        // 20k rows per page
    );
  };

  auto const [expected_no_null, filepath_no_null]       = generate_input(false);
  auto const [expected_with_nulls, filepath_with_nulls] = generate_input(true);

  // Test with zero limit: everything will be read in one chunk
  {
    auto const [result, num_chunks] = chunked_read(filepath_no_null, 0);
    EXPECT_EQ(num_chunks, 1);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected_no_null, *result);
  }
  {
    auto const [result, num_chunks] = chunked_read(filepath_with_nulls, 0);
    // EXPECT_EQ(num_chunks, 1);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected_with_nulls, *result);
  }

  // Test with a very small limit: 1 byte
  {
    auto const [result, num_chunks] = chunked_read(filepath_no_null, 1);
    // EXPECT_EQ(num_chunks, 10);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected_no_null, *result);
  }
  {
    auto const [result, num_chunks] = chunked_read(filepath_with_nulls, 1);
    // EXPECT_EQ(num_chunks, 5);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected_with_nulls, *result);
  }

  // Test with a very large limit
  {
    auto const [result, num_chunks] = chunked_read(filepath_no_null, 2L << 40);
    // EXPECT_EQ(num_chunks, 1);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected_no_null, *result);
  }
  {
    auto const [result, num_chunks] = chunked_read(filepath_with_nulls, 2L << 40);
    // EXPECT_EQ(num_chunks, 1);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected_with_nulls, *result);
  }

  // Other tests:

  // for these tests, different columns get written to different numbers of pages so it's a
  // little tricky to describe the expected results by page counts. To get an idea of how
  // these values are chosen, see the debug output from the call to print_cumulative_page_info() in
  // reader_impl_preprocess.cu -> find_splits()

  {
    auto const [result, num_chunks] = chunked_read(filepath_no_null, 1'000'000);
    // EXPECT_EQ(num_chunks, 7);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected_no_null, *result);
  }

  {
    auto const [result, num_chunks] = chunked_read(filepath_no_null, 1'500'000);
    // EXPECT_EQ(num_chunks, 4);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected_no_null, *result);
  }

  {
    auto const [result, num_chunks] = chunked_read(filepath_no_null, 2'000'000);
    // EXPECT_EQ(num_chunks, 4);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected_no_null, *result);
  }

  {
    auto const [result, num_chunks] = chunked_read(filepath_no_null, 5'000'000);
    // EXPECT_EQ(num_chunks, 2);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected_no_null, *result);
  }

  {
    auto const [result, num_chunks] = chunked_read(filepath_with_nulls, 1'000'000);
    // EXPECT_EQ(num_chunks, 5);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected_with_nulls, *result);
  }

  {
    auto const [result, num_chunks] = chunked_read(filepath_with_nulls, 1'500'000);
    // EXPECT_EQ(num_chunks, 5);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected_with_nulls, *result);
  }

  {
    auto const [result, num_chunks] = chunked_read(filepath_with_nulls, 2'000'000);
    // EXPECT_EQ(num_chunks, 3);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected_with_nulls, *result);
  }

  {
    auto const [result, num_chunks] = chunked_read(filepath_with_nulls, 5'000'000);
    // EXPECT_EQ(num_chunks, 1);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected_with_nulls, *result);
  }
}

TEST_F(ParquetChunkedReaderTest, TestChunkedReadWithListsOfStructs)
{
  auto constexpr num_rows = 100'000;

  auto const generate_input = [num_rows](bool nullable) {
    std::vector<std::unique_ptr<cudf::column>> input_columns;
    auto const int_iter = cuda::counting_iterator<int32_t>{0};
    input_columns.emplace_back(int32s_col(int_iter, int_iter + num_rows).release());

    auto offsets = std::vector<cudf::size_type>{};
    offsets.reserve(num_rows * 2);
    cudf::size_type num_structs = 0;
    for (int i = 0; i < num_rows; ++i) {
      offsets.push_back(num_structs);
      auto const new_list_size = i % 4;
      num_structs += new_list_size;
    }
    offsets.push_back(num_structs);

    auto const make_structs_col = [=] {
      auto child1 = int32s_col(int_iter, int_iter + num_structs);
      auto child2 = int32s_col(int_iter + num_structs, int_iter + num_structs * 2);

      auto const str_values = std::views::iota(int32_t{0}) | std::views::transform([&](int32_t i) {
                                return std::to_string(i) + std::to_string(i) + std::to_string(i);
                              });
      auto const str_iter   = str_values.begin();
      auto child3           = strings_col{str_iter, str_iter + num_structs};

      return structs_col{{child1, child2, child3}}.release();
    };

    input_columns.emplace_back(
      cudf::make_lists_column(static_cast<cudf::size_type>(offsets.size() - 1),
                              int32s_col(offsets.begin(), offsets.end()).release(),
                              make_structs_col(),
                              0,
                              cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED)));

    return write_file(input_columns,
                      "chunked_read_with_lists_of_structs",
                      nullable,
                      false /*delta_encoding*/,
                      512 * 1024,  // 512KB per page
                      20000        // 20k rows per page
    );
  };

  auto const [expected_no_null, filepath_no_null]       = generate_input(false);
  auto const [expected_with_nulls, filepath_with_nulls] = generate_input(true);

  // Test with zero limit: everything will be read in one chunk
  {
    auto const [result, num_chunks] = chunked_read(filepath_no_null, 0);
    EXPECT_EQ(num_chunks, 1);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected_no_null, *result);
  }
  {
    auto const [result, num_chunks] = chunked_read(filepath_with_nulls, 0);
    // EXPECT_EQ(num_chunks, 1);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected_with_nulls, *result);
  }

  // Test with a very small limit: 1 byte
  {
    auto const [result, num_chunks] = chunked_read(filepath_no_null, 1);
    // EXPECT_EQ(num_chunks, 10);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected_no_null, *result);
  }
  {
    auto const [result, num_chunks] = chunked_read(filepath_with_nulls, 1);
    // EXPECT_EQ(num_chunks, 5);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected_with_nulls, *result);
  }

  // Test with a very large limit
  {
    auto const [result, num_chunks] = chunked_read(filepath_no_null, 2L << 40);
    // EXPECT_EQ(num_chunks, 1);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected_no_null, *result);
  }
  {
    auto const [result, num_chunks] = chunked_read(filepath_with_nulls, 2L << 40);
    // EXPECT_EQ(num_chunks, 1);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected_with_nulls, *result);
  }

  // for these tests, different columns get written to different numbers of pages so it's a
  // little tricky to describe the expected results by page counts. To get an idea of how
  // these values are chosen, see the debug output from the call to print_cumulative_page_info() in
  // reader_impl_preprocess.cu -> find_splits()
  {
    auto const [result, num_chunks] = chunked_read(filepath_no_null, 1'000'000);
    // EXPECT_EQ(num_chunks, 7);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected_no_null, *result);
  }

  {
    auto const [result, num_chunks] = chunked_read(filepath_no_null, 1'500'000);
    // EXPECT_EQ(num_chunks, 4);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected_no_null, *result);
  }

  {
    auto const [result, num_chunks] = chunked_read(filepath_no_null, 2'000'000);
    // EXPECT_EQ(num_chunks, 4);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected_no_null, *result);
  }

  {
    auto const [result, num_chunks] = chunked_read(filepath_no_null, 5'000'000);
    // EXPECT_EQ(num_chunks, 2);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected_no_null, *result);
  }

  {
    auto const [result, num_chunks] = chunked_read(filepath_with_nulls, 1'000'000);
    // EXPECT_EQ(num_chunks, 5);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected_with_nulls, *result);
  }

  {
    auto const [result, num_chunks] = chunked_read(filepath_with_nulls, 1'500'000);
    // EXPECT_EQ(num_chunks, 5);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected_with_nulls, *result);
  }

  {
    auto const [result, num_chunks] = chunked_read(filepath_with_nulls, 2'000'000);
    // EXPECT_EQ(num_chunks, 3);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected_with_nulls, *result);
  }

  {
    auto const [result, num_chunks] = chunked_read(filepath_with_nulls, 5'000'000);
    // EXPECT_EQ(num_chunks, 1);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected_with_nulls, *result);
  }
}

TEST_F(ParquetChunkedReaderTest, TestChunkedReadNullCount)
{
  auto constexpr num_rows = 100'000;

  auto const sequence = cuda::constant_iterator{1};
  auto const validity_values =
    std::views::iota(cudf::size_type{0}) | std::views::transform([](auto i) { return i % 4 != 3; });
  auto const validity = validity_values.begin();
  cudf::test::fixed_width_column_wrapper<int32_t> col{sequence, sequence + num_rows, validity};
  std::vector<std::unique_ptr<cudf::column>> cols;
  cols.push_back(col.release());
  auto const expected = std::make_unique<cudf::table>(std::move(cols));

  auto const filepath        = temp_env->get_temp_filepath("chunked_reader_null_count.parquet");
  auto const page_limit_rows = num_rows / 5;
  auto const write_opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, *expected)
      .max_page_size_rows(page_limit_rows)  // 20k rows per page
      .build();
  cudf::io::write_parquet(write_opts);

  auto const byte_limit = page_limit_rows * sizeof(int);
  auto const read_opts =
    cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath}).build();
  auto reader = std::optional<cudf::io::chunked_parquet_reader>{};
  EXPECT_CUDF_LOG_WARN(reader.emplace(byte_limit, read_opts));

  do {
    // Every fourth row is null
    EXPECT_EQ(reader->read_chunk().tbl->get_column(0).null_count(), page_limit_rows / 4);
  } while (reader->has_next());
}

namespace {
constexpr std::size_t input_limit_expected_file_count = 4;

std::vector<std::string> input_limit_get_test_names(std::string const& base_filename)
{
  return {base_filename + "_a.parquet",
          base_filename + "_b.parquet",
          base_filename + "_c.parquet",
          base_filename + "_d.parquet"};
}

void input_limit_test_write_one(std::string const& filepath,
                                cudf::table_view const& t,
                                cudf::io::compression_type compression,
                                cudf::io::dictionary_policy dict_policy)
{
  cudf::io::parquet_writer_options out_opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, t)
      .compression(compression)
      .dictionary_policy(dict_policy);
  cudf::io::write_parquet(out_opts);
}

void input_limit_test_write(std::vector<std::string> const& test_filenames,
                            cudf::table_view const& t)
{
  CUDF_EXPECTS(test_filenames.size() == 4, "Unexpected count of test filenames");
  CUDF_EXPECTS(test_filenames.size() == input_limit_expected_file_count,
               "Unexpected count of test filenames");

  // no compression
  input_limit_test_write_one(
    test_filenames[0], t, cudf::io::compression_type::NONE, cudf::io::dictionary_policy::NEVER);
  // compression with a codec that uses a lot of scratch space at decode time (2.5x the total
  // decompressed buffer size)
  input_limit_test_write_one(
    test_filenames[1], t, cudf::io::compression_type::ZSTD, cudf::io::dictionary_policy::NEVER);
  // compression with a codec that uses no scratch space at decode time
  input_limit_test_write_one(
    test_filenames[2], t, cudf::io::compression_type::SNAPPY, cudf::io::dictionary_policy::NEVER);
  input_limit_test_write_one(
    test_filenames[3], t, cudf::io::compression_type::SNAPPY, cudf::io::dictionary_policy::ALWAYS);
}

void input_limit_test_read(
  std::vector<std::string> const& test_filenames,
  cudf::table_view const& t,
  std::size_t output_limit,
  std::size_t input_limit,
  [[maybe_unused]] int const expected_chunk_counts[input_limit_expected_file_count],
  bool require_multiple_chunks = true)
{
  CUDF_EXPECTS(test_filenames.size() == input_limit_expected_file_count,
               "Unexpected count of test filenames");

  for (std::size_t idx = 0; idx < test_filenames.size(); idx++) {
    auto result = chunked_read(test_filenames[idx], output_limit, input_limit);
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(*result.first, t);
    if (require_multiple_chunks) { EXPECT_GT(result.second, 1); }
  }
}
}  // namespace

struct ParquetChunkedReaderInputLimitConstrainedTest : public cudf::test::BaseFixture {};

TEST_F(ParquetChunkedReaderInputLimitConstrainedTest, SingleFixedWidthColumn)
{
  auto base_path      = temp_env->get_temp_filepath("single_col_fixed_width");
  auto test_filenames = input_limit_get_test_names(base_path);

  constexpr auto num_rows = 1'000'000;
  auto iter1              = cuda::make_constant_iterator(15);
  cudf::test::fixed_width_column_wrapper<double> col1(iter1, iter1 + num_rows);
  auto tbl = cudf::table_view{{col1}};

  input_limit_test_write(test_filenames, tbl);

  // semi-reasonable limit
  constexpr int expected_a[] = {1, 25, 5, 1};
  input_limit_test_read(test_filenames, tbl, 0, 2 * 1024 * 1024, expected_a, false);
  // an unreasonable limit
  constexpr int expected_b[] = {1, 50, 50, 1};
  input_limit_test_read(test_filenames, tbl, 0, 1, expected_b, false);
}

TEST_F(ParquetChunkedReaderInputLimitConstrainedTest, MixedColumns)
{
  auto base_path      = temp_env->get_temp_filepath("mixed_columns");
  auto test_filenames = input_limit_get_test_names(base_path);

  constexpr auto num_rows = 1'000'000;

  auto iter1 = cuda::counting_iterator<int>{0};
  cudf::test::fixed_width_column_wrapper<int> col1(iter1, iter1 + num_rows);

  auto const values2 =
    std::views::iota(0) | std::views::transform([](int i) { return static_cast<double>(i); });
  auto const iter2 = values2.begin();
  cudf::test::fixed_width_column_wrapper<double> col2(iter2, iter2 + num_rows);

  auto const strings    = std::vector<std::string>{"abc", "de", "fghi"};
  auto const str_values = std::views::iota(int32_t{0}) | std::views::transform([&](int32_t i) {
                            if (i < 250000) { return strings[0]; }
                            if (i < 750000) { return strings[1]; }
                            return strings[2];
                          });
  auto const str_iter   = str_values.begin();
  auto col3             = strings_col(str_iter, str_iter + num_rows);

  auto tbl = cudf::table_view{{col1, col2, col3}};

  input_limit_test_write(test_filenames, tbl);

  constexpr int expected_a[] = {1, 50, 13, 7};
  input_limit_test_read(test_filenames, tbl, 0, 2 * 1024 * 1024, expected_a, false);
  constexpr int expected_b[] = {1, 50, 50, 50};
  input_limit_test_read(test_filenames, tbl, 0, 1, expected_b, false);
}

struct ParquetChunkedReaderInputLimitTest : public cudf::test::BaseFixture {};

TEST_F(ParquetChunkedReaderInputLimitTest, V2PagesWithLevels)
{
  tmp_env_var const nvcomp{nvcomp_policy_env_var, "ALWAYS"};
  tmp_env_var const host_decomp{host_decomp_env_var, "OFF"};
  constexpr cudf::size_type num_rows    = 20'000;
  constexpr cudf::size_type page_rows   = 5'000;
  constexpr cudf::size_type rows_per_rg = 10'000;
  auto values = cudf::detail::make_counting_transform_iterator(0, [](auto i) { return i % 25; });
  auto valid =
    cudf::detail::make_counting_transform_iterator(0, [](auto i) { return i % 10 != 0; });
  auto const mixed_valid = cudf::detail::make_counting_transform_iterator(0, [](auto i) {
    auto const page = i / page_rows;
    return (page % 2 == 1) && (i % 10 != 0);
  });
  int64s_col mixed(values, values + num_rows, mixed_valid);
  int64s_col flat(values, values + num_rows, valid);
  int64s_col all_null(values, values + num_rows, cuda::make_constant_iterator(false));
  int32s_col child(values, values + 2 * num_rows, valid);
  auto offsets = cudf::detail::make_counting_transform_iterator(0, [](auto i) { return 2 * i; });
  int32s_col list_offsets(offsets, offsets + num_rows + 1);
  auto const lists =
    cudf::make_lists_column(num_rows,
                            list_offsets.release(),
                            child.release(),
                            0,
                            cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
  auto const expected = cudf::table_view{{flat, all_null, mixed, lists->view()}};
  auto const filepath = temp_env->get_temp_filepath("ScratchLevels.parquet");
  auto const options =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, expected)
      .compression(cudf::io::compression_type::ZSTD)
      .write_v2_headers(true)
      // Per-page compression decisions: lets an all-null page in a ZSTD chunk stay uncompressed.
      .page_level_compression(true)
      .dictionary_policy(cudf::io::dictionary_policy::NEVER)
      .max_page_size_rows(page_rows)
      .max_page_fragment_size(page_rows)
      .row_group_size_rows(rows_per_rg)
      .build();
  cudf::io::write_parquet(options);

  auto const [result, num_chunks] = chunked_read(filepath, 0, 32'768);
  CUDF_TEST_EXPECT_TABLES_EQUIVALENT(expected, result->view());
  // With a 32 KiB input pass limit and two row groups of mixed-compression V2 pages, the reader
  // must break the file into more than one limited pass; a single chunk would mean the pass
  // limit was ignored (previously masked by the scratch-cost bug).
  EXPECT_GT(num_chunks, 1);
}

TEST_F(ParquetChunkedReaderInputLimitTest, ScratchIncludedForEveryPage)
{
  // A subpass allocates level and string offset buffers for all of its pages, so the input limit
  // must include them for every page, not just the last one.
  constexpr cudf::size_type num_rows  = 100'000;
  constexpr cudf::size_type page_rows = 5'000;
  auto const values                   = cuda::counting_iterator<int32_t>{0};
  auto const valids =
    std::views::iota(int32_t{0}) | std::views::transform([](int32_t i) { return i % 7 != 0; });
  auto const strs = std::views::iota(int32_t{0}) | std::views::transform([](int32_t i) {
                      return std::string(1 + (i % 3), static_cast<char>('a' + (i % 26)));
                    });
  int32s_col const ints(values, values + num_rows, valids.begin());
  strings_col const strings(strs.begin(), strs.begin() + num_rows, valids.begin());
  // Two strings per row; the repetition levels add level scratch on top of the definition levels.
  strings_col list_child(strs.begin(), strs.begin() + 2 * num_rows);
  auto const list_offsets =
    std::views::iota(int32_t{0}) | std::views::transform([](int32_t i) { return 2 * i; });
  int32s_col list_offsets_col(list_offsets.begin(), list_offsets.begin() + num_rows + 1);
  auto const string_lists =
    cudf::make_lists_column(num_rows,
                            list_offsets_col.release(),
                            list_child.release(),
                            0,
                            cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
  auto const expected = cudf::table_view{{ints, strings, string_lists->view()}};
  auto const filepath = temp_env->get_temp_filepath("ScratchIncludedForEveryPage.parquet");
  cudf::io::write_parquet(
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, expected)
      .compression(cudf::io::compression_type::SNAPPY)
      .dictionary_policy(cudf::io::dictionary_policy::NEVER)
      .max_page_size_rows(page_rows)
      .build());

  // Reading the file allocates about 1.2 MB of string offsets (4 B per string) plus the level
  // buffers of all three columns. Summed per column, that scratch splits the read into three
  // chunks under a 2 MiB input limit; counted one page at a time, it splits into two.
  constexpr std::size_t input_limit = 2 * 1024 * 1024;
  auto const [result, num_chunks]   = chunked_read(filepath, 0, input_limit);
  CUDF_TEST_EXPECT_TABLES_EQUIVALENT(expected, result->view());
  EXPECT_GT(num_chunks, 2);
}

namespace {
constexpr char const* nz_map_env_var = "LIBCUDF_PARQUET_NZ_MAP";
}  // namespace

TEST_F(ParquetChunkedReaderInputLimitTest, NzMapScratchIncludedInReadLimit)
{
  // With the nz map on, the reader allocates a 4-byte rank map per value of each nullable flat
  // DELTA page. The input limit includes it, so the same read splits into more chunks.
  constexpr cudf::size_type num_rows = 100'000;
  auto const values                  = cuda::counting_iterator<int32_t>{0};
  auto const strs = std::views::iota(int32_t{0}) | std::views::transform([](int32_t i) {
                      return std::string(1 + (i % 3), static_cast<char>('a' + (i % 26)));
                    });
  std::vector<std::unique_ptr<cudf::column>> input_columns;
  input_columns.emplace_back(int32s_col(values, values + num_rows).release());
  input_columns.emplace_back(strings_col(strs.begin(), strs.begin() + num_rows).release());
  // Nullable, so every page gets a rank map. With `delta_encoding` the columns are written as
  // DELTA_BINARY_PACKED and DELTA_LENGTH_BYTE_ARRAY, in 5'000-row SNAPPY pages.
  auto const [expected, filepath] = write_file(input_columns,
                                               "nz_map_scratch_read_limit",
                                               true,
                                               true,
                                               cudf::io::default_max_page_size_bytes,
                                               5'000);

  // Each column's rank maps take 100'000 rows * 4 B = 400 KB, 20 KB per page.
  constexpr std::size_t input_limit = 512 * 1024;
  int num_chunks_map_off            = 0;
  int num_chunks_map_on             = 0;
  {
    tmp_env_var const env{nz_map_env_var, "0"};
    auto const [result, num_chunks] = chunked_read(filepath, 0, input_limit);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected, *result);
    num_chunks_map_off = num_chunks;
  }
  {
    tmp_env_var const env{nz_map_env_var, "1"};
    auto const [result, num_chunks] = chunked_read(filepath, 0, input_limit);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected, *result);
    num_chunks_map_on = num_chunks;
  }
  EXPECT_GT(num_chunks_map_on, num_chunks_map_off);
}

TEST_F(ParquetChunkedReaderInputLimitTest, NzMapOutputLimitedAndSkipRows)
{
  // Output-limited reads, where a page's rows span two output chunks, with and without an input
  // limit and from a row inside the first page, with the nz map off and on.
  constexpr cudf::size_type num_rows = 100'000;
  auto const values                  = cuda::counting_iterator<int32_t>{0};
  auto const strs = std::views::iota(int32_t{0}) | std::views::transform([](int32_t i) {
                      return std::string(1 + (i % 3), static_cast<char>('a' + (i % 26)));
                    });
  std::vector<std::unique_ptr<cudf::column>> input_columns;
  input_columns.emplace_back(int32s_col(values, values + num_rows).release());
  input_columns.emplace_back(strings_col(strs.begin(), strs.begin() + num_rows).release());
  auto const [expected, filepath] = write_file(input_columns,
                                               "nz_map_output_limited",
                                               true,
                                               true,
                                               cudf::io::default_max_page_size_bytes,
                                               5'000);

  constexpr std::size_t output_limit      = 64 * 1024;
  constexpr std::size_t input_limit       = 512 * 1024;
  constexpr cudf::size_type mid_page_skip = 1'234;  // inside the first 5'000-row page
  auto const skip_options =
    cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
      .skip_rows(mid_page_skip)
      .build();
  auto const expected_skipped = cudf::slice(expected->view(), {mid_page_skip, num_rows})[0];
  for (auto const* const nz_map : {"0", "1"}) {
    SCOPED_TRACE(std::string{"nz map "} + nz_map);
    tmp_env_var const env{nz_map_env_var, nz_map};
    {
      auto const [result, num_chunks] = chunked_read(filepath, output_limit);
      CUDF_TEST_EXPECT_TABLES_EQUAL(*expected, *result);
      EXPECT_GT(num_chunks, 1);
    }
    {
      auto const [result, num_chunks] = chunked_read(skip_options, output_limit, input_limit);
      CUDF_TEST_EXPECT_TABLES_EQUAL(expected_skipped, result->view());
      EXPECT_GT(num_chunks, 1);
    }
  }
}

TEST_F(ParquetChunkedReaderInputLimitTest, ProjectedColumnsReducePasses)
{
  constexpr int num_columns        = 16;
  constexpr int num_rows           = 2'000;
  constexpr int rows_per_row_group = num_rows / 2;
  auto const filepath              = temp_env->get_temp_filepath("ProjectedColumnPasses.parquet");

  // Input table
  auto columns = std::vector<std::unique_ptr<cudf::column>>{};
  std::transform(cuda::counting_iterator<int>{0},
                 cuda::counting_iterator<int>{num_columns},
                 std::back_inserter(columns),
                 [](int c) {
                   return cudf::test::fixed_width_column_wrapper<int32_t>(
                            cuda::counting_iterator{0}, cuda::counting_iterator{num_rows})
                     .release();
                 });
  auto const input_table = cudf::table(std::move(columns));

  // Write table to parquet
  cudf::io::write_parquet(
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, input_table.view())
      .metadata(cudf::io::table_input_metadata{input_table.view()})
      .compression(cudf::io::compression_type::NONE)
      .dictionary_policy(cudf::io::dictionary_policy::NEVER)
      .max_page_fragment_size(rows_per_row_group)
      .row_group_size_rows(rows_per_row_group)
      .build());

  // Each row group is roughly 64 KB = sizeof(int32) * 1000 * 16. Use 100KB as limit so we pick one
  // row group per pass when all columns are read but more than one for single column read.
  constexpr std::size_t pass_read_limit = 100'000;

  auto const all_columns =
    cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath}).build();
  auto const [all_cols, all_cols_chunks] = chunked_read(all_columns, 0, pass_read_limit);

  auto const one_column = cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
                            .column_indices({0})
                            .build();
  auto const [one_col, one_col_chunks] = chunked_read(one_column, 0, pass_read_limit);

  CUDF_TEST_EXPECT_TABLES_EQUAL(all_cols->view(), input_table.view());
  CUDF_TEST_EXPECT_TABLES_EQUAL(one_col->view(), cudf::table_view{{input_table.view().column(0)}});

  // Projected read must yield fewer chunks than full read
  EXPECT_LT(one_col_chunks, all_cols_chunks);
}

TEST_F(ParquetChunkedReaderInputLimitTest, ListSpanningPagesAtPassEnd)
{
  // Chunked read of a list and a map column whose rows vary wildly in length. Under an input limit,
  // and with no column index in the file, the reader estimates how many rows each page holds and
  // then picks the pages of every subpass by row range. Rows this uneven throw those estimates far
  // off, which is what page selection mishandled for the columns in the bug report.
  auto constexpr num_rows   = 1'000;
  auto constexpr small_size = 2;
  auto constexpr giant_size = 20'000;
  // A page holds one fragment and a row group two, so that group boundaries land on page ones.
  auto constexpr rows_per_page  = 128;
  auto constexpr rows_per_group = 2 * rows_per_page;

  // List size of each row, shifted by one so that a scan turns them into offsets. The giant rows
  // end the first row group, begin and end the second, and end the file, putting the worst of the
  // estimates on both sides of a chunk boundary and at the end of the pass.
  std::vector<cudf::size_type> offsets(num_rows + 1, small_size);
  offsets.front()             = 0;
  offsets[rows_per_group]     = giant_size;
  offsets[rows_per_group + 1] = giant_size;
  offsets[2 * rows_per_group] = giant_size;
  offsets.back()              = giant_size;
  std::inclusive_scan(offsets.begin(), offsets.end(), offsets.begin());
  auto const num_children = offsets.back();

  // Distinct strings so that the data does not compress away to nothing, which would stop the input
  // limit from splitting the read into multiple subpasses. Dictionary encoding is disabled in the
  // writer options below.
  std::vector<std::string> keys(num_children);
  std::vector<std::string> values(num_children);
  for (cudf::size_type i = 0; i < num_children; ++i) {
    keys[i]   = "key_" + std::to_string(i);
    values[i] = "value_" + std::to_string(i);
  }

  // Nulls in the values only, so that the two leaves of the map have different maximum definition
  // levels as they do in the file from the bug report.
  auto const value_valid = std::views::iota(cudf::size_type{0}) |
                           std::views::transform([](cudf::size_type i) { return i % 7 != 0; });

  auto const make_offsets = [&] { return int32s_col(offsets.begin(), offsets.end()).release(); };

  // array<string>
  auto list_of_string =
    cudf::make_lists_column(num_rows,
                            make_offsets(),
                            strings_col(keys.begin(), keys.end()).release(),
                            0,
                            cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

  // map<string, string>, modeled as list<struct<string, string>>
  std::vector<std::unique_ptr<cudf::column>> key_value;
  key_value.emplace_back(strings_col(keys.begin(), keys.end()).release());
  key_value.emplace_back(strings_col(values.begin(), values.end(), value_valid.begin()).release());
  auto list_of_struct =
    cudf::make_lists_column(num_rows,
                            make_offsets(),
                            structs_col{std::move(key_value)}.release(),
                            0,
                            cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

  std::vector<std::unique_ptr<cudf::column>> cols;
  cols.emplace_back(std::move(list_of_string));
  cols.emplace_back(std::move(list_of_struct));
  auto const expected = std::make_unique<cudf::table>(std::move(cols));

  // The input limit path is only taken for compressed data, and the pages have to be small for the
  // giant rows to span them.
  auto const write = [&](std::string const& filename,
                         cudf::io::compression_type compression,
                         cudf::size_type row_group_rows) {
    auto const filepath = temp_env->get_temp_filepath(filename);
    cudf::io::write_parquet(
      cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, expected->view())
        .compression(compression)
        .dictionary_policy(cudf::io::dictionary_policy::NEVER)
        .write_v2_headers(false)
        .max_page_size_bytes(4 * 1024)
        .max_page_size_rows(rows_per_page)
        // Row groups are built out of whole fragments, which default to 5000 rows. Without this the
        // table is one fragment and the row group size below has nothing to split on.
        .max_page_fragment_size(rows_per_page)
        .row_group_size_rows(row_group_rows)
        .build());
    return filepath;
  };

  // Several row groups as well as one, so that a column's pages span more than a single chunk and
  // the pages of one chunk are followed by those of the next.
  auto const filepaths = std::vector<std::string>{
    write("spanning_snappy.parquet", cudf::io::compression_type::SNAPPY, num_rows),
    write("spanning_zstd.parquet", cudf::io::compression_type::ZSTD, num_rows),
    write("spanning_snappy_groups.parquet", cudf::io::compression_type::SNAPPY, rows_per_group),
    write("spanning_zstd_groups.parquet", cudf::io::compression_type::ZSTD, rows_per_group)};

  for (auto const& filepath : filepaths) {
    for (auto const input_limit : {std::size_t{1},
                                   std::size_t{64 * 1024},
                                   std::size_t{1024 * 1024},
                                   std::size_t{8 * 1024 * 1024}}) {
      for (auto const output_limit : {std::size_t{0}, std::size_t{100'000}}) {
        SCOPED_TRACE("file: " + filepath + ", input limit: " + std::to_string(input_limit) +
                     ", output limit: " + std::to_string(output_limit));
        auto const [result, num_chunks] = chunked_read(filepath, output_limit, input_limit);
        CUDF_TEST_EXPECT_TABLES_EQUIVALENT(expected->view(), *result);
        // The small limits have to split the read, or no subpass ever selects pages by row range
        // and the test passes without exercising anything.
        if (input_limit <= 64 * 1024) { EXPECT_GT(num_chunks, 1); }
      }
    }
  }
}

namespace {
struct offset_gen {
  int const group_size;
  __device__ int operator()(int i) { return i * group_size; }
};

template <typename T>
struct value_gen {
  __device__ T operator()(int i) { return i % 1024; }
};

struct bool_gen {
  __device__ bool operator()(int i) { return i % 2 == 0; }
};

}  // namespace

TEST_F(ParquetChunkedReaderInputLimitTest, List)
{
  // this test runs over 1 hour when racecheck is used
  if (getenv("LIBCUDF_RACECHECK_ENABLED")) { GTEST_SKIP() << "Takes over 1 hour under racecheck"; }

  auto base_path      = temp_env->get_temp_filepath("list");
  auto test_filenames = input_limit_get_test_names(base_path);

  constexpr int num_rows  = 2'500'000;
  constexpr int list_size = 4;

  auto const stream = cudf::get_default_stream();

  auto offset_iter = cudf::detail::make_counting_transform_iterator(0, offset_gen{list_size});
  auto offset_col  = cudf::make_fixed_width_column(
    cudf::data_type{cudf::type_id::INT32}, num_rows + 1, cudf::mask_state::UNALLOCATED);
  thrust::copy(rmm::exec_policy_nosync(stream),
               offset_iter,
               offset_iter + num_rows + 1,
               offset_col->mutable_view().begin<int>());

  // list<int>
  constexpr int num_ints = num_rows * list_size;
  auto value_iter        = cudf::detail::make_counting_transform_iterator(0, value_gen<int>{});
  auto value_col         = cudf::make_fixed_width_column(
    cudf::data_type{cudf::type_id::INT32}, num_ints, cudf::mask_state::UNALLOCATED);
  thrust::copy(rmm::exec_policy_nosync(stream),
               value_iter,
               value_iter + num_ints,
               value_col->mutable_view().begin<int>());
  auto col1 =
    cudf::make_lists_column(num_rows,
                            std::move(offset_col),
                            std::move(value_col),
                            0,
                            cudf::create_null_mask(num_rows, cudf::mask_state::UNALLOCATED));

  auto tbl = cudf::table_view{{*col1}};

  input_limit_test_write(test_filenames, tbl);

  // even though we have a very large limit here, there are two cases where we actually produce
  // splits.
  // - uncompressed data (with no dict). This happens because the code has to make a guess at how
  // much
  //   space to reserve for compressed/uncompressed data prior to reading. It does not know that
  //   everything it will be reading in this case is uncompressed already, so this guess ends up
  //   causing it to generate two top level passes. in practice, this shouldn't matter because we
  //   never really see uncompressed data in the wild.
  //
  // - ZSTD (with no dict). In this case, ZSTD simple requires a huge amount of temporary
  // space: 2.5x the total
  //   size of the decompressed data. so 2 GB is actually not enough to hold the whole thing at
  //   once.
  //
  constexpr int expected_a[] = {3, 3, 1, 1};
  input_limit_test_read(test_filenames, tbl, 0, 64 * 1024 * 1024, expected_a, false);
  constexpr int expected_b[] = {5, 5, 2, 1};
  input_limit_test_read(test_filenames, tbl, 0, 32 * 1024 * 1024, expected_b, false);
  // Include output chunking as well, and verify each input format is split.
  constexpr int expected_c[] = {10, 9, 8, 7};
  input_limit_test_read(test_filenames, tbl, 8 * 1024 * 1024, 16 * 1024 * 1024, expected_c, true);
}

namespace {
void tiny_list_rowgroup_test(bool just_list_col)
{
  auto iter = cuda::counting_iterator<int>{0};

  // test a specific edge case:  a list column composed of multiple row groups, where each row
  // group contains a single, relatively small row.
  std::vector<int> row_sizes{12, 7, 16, 20, 10, 3, 15};
  std::vector<std::unique_ptr<cudf::table>> row_groups;
  for (std::size_t idx = 0; idx < row_sizes.size(); idx++) {
    std::vector<std::unique_ptr<cudf::column>> cols;

    // add a column before the list
    if (!just_list_col) {
      cudf::test::fixed_width_column_wrapper<int> int_col({idx});
      cols.push_back(int_col.release());
    }

    // write out the single-row list column as it's own file
    cudf::test::fixed_width_column_wrapper<int> values(iter, iter + row_sizes[idx]);
    cudf::test::fixed_width_column_wrapper<int> offsets({0, row_sizes[idx]});
    cols.push_back(
      cudf::make_lists_column(1,
                              offsets.release(),
                              values.release(),
                              0,
                              cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED)));

    // add a column after the list
    if (!just_list_col) {
      cudf::test::fixed_width_column_wrapper<float> float_col({idx});
      cols.push_back(float_col.release());
    }

    auto tbl = std::make_unique<cudf::table>(std::move(cols));

    auto filepath = temp_env->get_temp_filepath("Tlrg" + std::to_string(idx));
    auto const write_opts =
      cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, *tbl).build();
    cudf::io::write_parquet(write_opts);

    // store off the table
    row_groups.push_back(std::move(tbl));
  }

  // build expected
  std::vector<cudf::table_view> views;
  std::transform(row_groups.begin(),
                 row_groups.end(),
                 std::back_inserter(views),
                 [](std::unique_ptr<cudf::table> const& tbl) { return tbl->view(); });
  auto expected = cudf::concatenate(views);

  // load the individual files all at once
  std::vector<std::string> source_files;
  std::transform(iter, iter + row_groups.size(), std::back_inserter(source_files), [](int i) {
    return temp_env->get_temp_filepath("Tlrg" + std::to_string(i));
  });
  auto result = chunked_read(
    source_files, std::size_t{2} * 1024 * 1024 * 1024, std::size_t{2} * 1024 * 1024 * 1024);

  CUDF_TEST_EXPECT_TABLES_EQUAL(*expected, *(result.first));
}
}  // namespace

TEST_F(ParquetChunkedReaderInputLimitTest, TinyListRowGroupsSingle)
{
  // test with just a single list column
  tiny_list_rowgroup_test(true);
}

TEST_F(ParquetChunkedReaderInputLimitTest, TinyListRowGroupsMixed)
{
  // test with other columns mixed in
  tiny_list_rowgroup_test(false);
}

namespace {
struct char_values {
  __device__ int8_t operator()(int i)
  {
    int const index = (i / 2) % 3;
    // generate repeating 3-runs of 2 values each. aabbcc
    return index == 0 ? 'a' : (index == 1 ? 'b' : 'c');
  }
};
}  // namespace

TEST_F(ParquetChunkedReaderInputLimitTest, Mixed)
{
  // this test runs over 1 hour when racecheck is used
  if (getenv("LIBCUDF_RACECHECK_ENABLED")) { GTEST_SKIP() << "Takes over 1 hour under racecheck"; }

  auto base_path      = temp_env->get_temp_filepath("mixed_types");
  auto test_filenames = input_limit_get_test_names(base_path);

  constexpr int num_rows  = 2'500'000;
  constexpr int list_size = 4;
  constexpr int str_size  = 3;

  auto const stream = cudf::get_default_stream();

  auto offset_iter = cudf::detail::make_counting_transform_iterator(0, offset_gen{list_size});
  auto offset_col  = cudf::make_fixed_width_column(
    cudf::data_type{cudf::type_id::INT32}, num_rows + 1, cudf::mask_state::UNALLOCATED);
  thrust::copy(rmm::exec_policy_nosync(stream),
               offset_iter,
               offset_iter + num_rows + 1,
               offset_col->mutable_view().begin<int>());

  // list<int>
  constexpr int num_ints = num_rows * list_size;
  auto value_iter        = cudf::detail::make_counting_transform_iterator(0, value_gen<int>{});
  auto value_col         = cudf::make_fixed_width_column(
    cudf::data_type{cudf::type_id::INT32}, num_ints, cudf::mask_state::UNALLOCATED);
  thrust::copy(rmm::exec_policy_nosync(stream),
               value_iter,
               value_iter + num_ints,
               value_col->mutable_view().begin<int>());
  auto col1 =
    cudf::make_lists_column(num_rows,
                            std::move(offset_col),
                            std::move(value_col),
                            0,
                            cudf::create_null_mask(num_rows, cudf::mask_state::UNALLOCATED));

  // strings
  constexpr int num_chars = num_rows * str_size;
  auto str_offset_iter    = cudf::detail::make_counting_transform_iterator(0, offset_gen{str_size});
  auto str_offset_col     = cudf::make_fixed_width_column(
    cudf::data_type{cudf::type_id::INT32}, num_rows + 1, cudf::mask_state::UNALLOCATED);
  thrust::copy(rmm::exec_policy_nosync(stream),
               str_offset_iter,
               str_offset_iter + num_rows + 1,
               str_offset_col->mutable_view().begin<int>());
  auto str_iter = cudf::detail::make_counting_transform_iterator(0, char_values{});
  cuda::device_buffer<char> str_chars(
    stream, cudf::get_current_device_resource_ref(), num_chars, cuda::no_init);
  thrust::copy(rmm::exec_policy_nosync(stream),
               str_iter,
               str_iter + num_chars,
               reinterpret_cast<int8_t*>(str_chars.data()));
  auto col2 =
    cudf::make_strings_column(num_rows,
                              std::move(str_offset_col),
                              std::move(str_chars),
                              0,
                              cudf::create_null_mask(num_rows, cudf::mask_state::UNALLOCATED));

  // doubles
  auto double_iter = cudf::detail::make_counting_transform_iterator(0, value_gen<double>{});
  auto col3        = cudf::make_fixed_width_column(
    cudf::data_type{cudf::type_id::FLOAT64}, num_rows, cudf::mask_state::UNALLOCATED);
  thrust::copy(rmm::exec_policy_nosync(stream),
               double_iter,
               double_iter + num_rows,
               col3->mutable_view().begin<double>());

  auto tbl = cudf::table_view{{*col1, *col2, *col3}};

  input_limit_test_write(test_filenames, tbl);

  // even though we have a very large limit here, there are two cases where we actually produce
  // splits.
  // - uncompressed data (with no dict). This happens because the code has to make a guess at how
  // much
  //   space to reserve for compressed/uncompressed data prior to reading. It does not know that
  //   everything it will be reading in this case is uncompressed already, so this guess ends up
  //   causing it to generate two top level passes. in practice, this shouldn't matter because we
  //   never really see uncompressed data in the wild.
  //
  // - ZSTD (with no dict). In this case, ZSTD simple requires a huge amount of temporary
  // space: 2.5x the total
  //   size of the decompressed data. so 2 GB is actually not enough to hold the whole thing at
  //   once.
  //
  constexpr int expected_a[] = {5, 5, 2, 1};
  input_limit_test_read(test_filenames, tbl, 0, 64 * 1024 * 1024, expected_a, false);
  constexpr int expected_b[] = {10, 9, 3, 1};
  input_limit_test_read(test_filenames, tbl, 0, 32 * 1024 * 1024, expected_b, false);
  // Include output chunking as well, and verify each input format is split.
  constexpr int expected_c[] = {20, 18, 15, 12};
  input_limit_test_read(test_filenames, tbl, 8 * 1024 * 1024, 16 * 1024 * 1024, expected_c, true);
}

TEST_F(ParquetChunkedReaderTest, TestChunkedReadOutOfBoundChunks)
{
  auto const generate_input = [](int num_rows, bool nullable) {
    std::vector<std::unique_ptr<cudf::column>> input_columns;
    auto const value_iter = cuda::counting_iterator<int32_t>{0};
    input_columns.emplace_back(int32s_col(value_iter, value_iter + num_rows).release());
    input_columns.emplace_back(int64s_col(value_iter, value_iter + num_rows).release());

    auto filename = "chunked_out_of_bounds_" + std::to_string(num_rows);

    return write_file(input_columns, filename, nullable, false);
  };

  auto const read_chunks_with_while_loop = [](cudf::io::chunked_parquet_reader const& reader) {
    auto out_tables = std::vector<std::unique_ptr<cudf::table>>{};
    int num_chunks  = 0;
    // should always be true
    EXPECT_EQ(reader.has_next(), true);
    while (reader.has_next()) {
      out_tables.emplace_back(reader.read_chunk().tbl);
      num_chunks++;
    }
    auto out_tviews = std::vector<cudf::table_view>{};
    for (auto const& tbl : out_tables) {
      out_tviews.emplace_back(tbl->view());
    }

    return std::pair(cudf::concatenate(out_tviews), num_chunks);
  };

  // empty table to compare with the out of bound chunks
  auto const empty_table = generate_input(0, false).first;

  {
    auto constexpr num_rows          = 0;
    auto const [expected, filepath]  = generate_input(num_rows, false);
    auto constexpr output_read_limit = 1'000;

    auto const options              = cudf::io::parquet_reader_options_builder().build();
    auto sources                    = cudf::io::make_datasources(cudf::io::source_info{filepath});
    auto metadatas                  = cudf::io::read_parquet_footers(sources);
    auto const reader               = cudf::io::chunked_parquet_reader(output_read_limit,
                                                         0,
                                                         std::move(sources),
                                                         std::move(metadatas),
                                                         options,
                                                         cudf::get_default_stream());
    auto const [result, num_chunks] = read_chunks_with_while_loop(reader);
    auto const out_of_bound_table_chunk = reader.read_chunk().tbl;

    EXPECT_EQ(num_chunks, 1);
    EXPECT_EQ(reader.has_next(), false);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*out_of_bound_table_chunk, *empty_table);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected, *result);
  }

  {
    auto constexpr num_rows          = 40'000;
    auto constexpr output_read_limit = 240'000;
    auto const [expected, filepath]  = generate_input(num_rows, false);
    auto const options =
      cudf::io::parquet_reader_options_builder(cudf::io::source_info{filepath}).build();
    auto const reader =
      cudf::io::chunked_parquet_reader(output_read_limit, 0, options, cudf::get_default_stream());
    auto const [result, num_chunks]     = read_chunks_with_while_loop(reader);
    auto const out_of_bound_table_chunk = reader.read_chunk().tbl;

    // EXPECT_EQ(num_chunks, 2);
    EXPECT_EQ(reader.has_next(), false);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*out_of_bound_table_chunk, *empty_table);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected, *result);
  }
}

TEST_F(ParquetChunkedReaderTest, TestNumRowsPerSource)
{
  constexpr int num_rows          = 10'723;  // A prime number
  constexpr int rows_in_row_group = 500;

  // Table with single col of random int64 values
  auto const int64_data = random_values<int64_t>(num_rows);
  auto int64_col        = int64s_col(int64_data.begin(), int64_data.end()).release();

  std::vector<std::unique_ptr<cudf::column>> input_columns;
  input_columns.emplace_back(std::move(int64_col));

  // Write to Parquet
  auto const [expected, filepath] = write_file(input_columns,
                                               "num_rows_per_source",
                                               false,
                                               false,
                                               cudf::io::default_max_page_size_bytes,
                                               rows_in_row_group);

  // Chunked-read single data source skipping all rows
  {
    auto const rows_to_skip          = num_rows + 1;
    auto constexpr output_read_limit = 1'500;
    auto constexpr pass_read_limit   = 3'500;

    // Separately materialize datasource and metadata and use them to construct the chunked reader
    auto const options = cudf::io::parquet_reader_options_builder().skip_rows(rows_to_skip).build();
    auto sources       = cudf::io::make_datasources(cudf::io::source_info{filepath});
    auto metadatas     = cudf::io::read_parquet_footers(sources);
    auto const reader  = cudf::io::chunked_parquet_reader(output_read_limit,
                                                         pass_read_limit,
                                                         std::move(sources),
                                                         std::move(metadatas),
                                                         options,
                                                         cudf::get_default_stream());

    auto const [result, num_chunks, num_rows_per_source] = read_table_and_nrows_per_source(reader);

    auto int64_col_selected = int64s_col(int64_data.begin(), int64_data.begin()).release();
    cudf::table_view const expected_selected({int64_col_selected->view()});

    // Should read an empty table
    CUDF_TEST_EXPECT_TABLES_EQUAL(expected_selected, result->view());
    EXPECT_EQ(num_chunks, 1);
    EXPECT_EQ(num_rows_per_source.size(), 1);
    EXPECT_EQ(num_rows_per_source[0], 0);
  }

  // Chunked-read single data source entirely
  {
    auto constexpr output_read_limit = 1'500;
    auto constexpr pass_read_limit   = 3'500;

    auto const options =
      cudf::io::parquet_reader_options_builder(cudf::io::source_info{filepath}).build();
    auto const reader = cudf::io::chunked_parquet_reader(
      output_read_limit, pass_read_limit, options, cudf::get_default_stream());

    auto const [result, num_chunks, num_rows_per_source] = read_table_and_nrows_per_source(reader);

    CUDF_TEST_EXPECT_TABLES_EQUAL(expected->view(), result->view());
    EXPECT_EQ(num_rows_per_source.size(), 1);
    EXPECT_EQ(num_rows_per_source[0], num_rows);
  }

  // Chunked-read rows_to_read rows skipping rows_to_skip from single data source
  {
    auto const rows_to_skip          = 1'237;
    auto const rows_to_read          = 7'232;
    auto constexpr output_read_limit = 1'500;
    auto constexpr pass_read_limit   = 3'500;

    auto const options = cudf::io::parquet_reader_options_builder(cudf::io::source_info{filepath})
                           .skip_rows(rows_to_skip)
                           .num_rows(rows_to_read)
                           .build();
    auto const reader = cudf::io::chunked_parquet_reader(
      output_read_limit, pass_read_limit, options, cudf::get_default_stream());

    auto const [result, num_chunks, num_rows_per_source] = read_table_and_nrows_per_source(reader);

    auto int64_col_selected = int64s_col(int64_data.begin() + rows_to_skip,
                                         int64_data.begin() + rows_to_skip + rows_to_read)
                                .release();

    cudf::table_view const expected_selected({int64_col_selected->view()});

    CUDF_TEST_EXPECT_TABLES_EQUAL(expected_selected, result->view());
    EXPECT_EQ(num_rows_per_source.size(), 1);
    EXPECT_EQ(num_rows_per_source[0], rows_to_read);
  }

  // Chunked-read two data sources skipping the first entire file completely
  {
    auto constexpr rows_to_skip      = 15'723;
    auto constexpr output_read_limit = 1'024'000;
    auto constexpr pass_read_limit   = 1'024'000;

    auto constexpr nsources = 2;
    std::vector<std::string> const datasources(nsources, filepath);

    auto const options =
      cudf::io::parquet_reader_options_builder(cudf::io::source_info{datasources})
        .skip_rows(rows_to_skip)
        .build();

    auto const reader = cudf::io::chunked_parquet_reader(
      output_read_limit, pass_read_limit, options, cudf::get_default_stream());

    auto const [result, num_chunks, num_rows_per_source] = read_table_and_nrows_per_source(reader);

    auto int64_col_selected =
      int64s_col(int64_data.begin() + rows_to_skip - num_rows, int64_data.end()).release();

    cudf::table_view const expected_selected({int64_col_selected->view()});

    CUDF_TEST_EXPECT_TABLES_EQUAL(expected_selected, result->view());

    EXPECT_EQ(num_rows_per_source.size(), 2);
    EXPECT_EQ(num_rows_per_source[0], 0);
    EXPECT_EQ(num_rows_per_source[1], nsources * num_rows - rows_to_skip);
  }

  // Chunked-read from single data source skipping rows_to_skip
  {
    auto const rows_to_skip          = 1'237;
    auto constexpr output_read_limit = 1'500;
    auto constexpr pass_read_limit   = 1'800;

    auto const options = cudf::io::parquet_reader_options_builder(cudf::io::source_info{filepath})
                           .skip_rows(rows_to_skip)
                           .build();
    auto const reader = cudf::io::chunked_parquet_reader(
      output_read_limit, pass_read_limit, options, cudf::get_default_stream());

    auto const [result, num_chunks, num_rows_per_source] = read_table_and_nrows_per_source(reader);

    auto int64_col_selected =
      int64s_col(int64_data.begin() + rows_to_skip, int64_data.end()).release();

    cudf::table_view const expected_selected({int64_col_selected->view()});

    CUDF_TEST_EXPECT_TABLES_EQUAL(expected_selected, result->view());
    EXPECT_EQ(num_rows_per_source.size(), 1);
    EXPECT_EQ(num_rows_per_source[0], num_rows - rows_to_skip);
  }

  // Filtered chunked-read from single data source with prepended source index column
  {
    int64_t const max_value          = int64_data[int64_data.size() / 2];
    auto constexpr output_read_limit = 1'500;
    auto constexpr pass_read_limit   = 3'500;
    auto literal_value               = cudf::numeric_scalar<int64_t>{max_value};
    auto literal                     = cudf::ast::literal{literal_value};
    auto col_ref                     = cudf::ast::column_reference(0);
    auto filter_expression =
      cudf::ast::operation(cudf::ast::ast_operator::LESS_EQUAL, col_ref, literal);

    auto const options = cudf::io::parquet_reader_options_builder(cudf::io::source_info{filepath})
                           .filter(filter_expression)
                           .prepend_source_index_column(true)
                           .build();
    auto const reader = cudf::io::chunked_parquet_reader(
      output_read_limit, pass_read_limit, options, cudf::get_default_stream());

    auto const [result, num_chunks, num_rows_per_source] = read_table_and_nrows_per_source(reader);

    std::vector<int64_t> int64_data_filtered;
    int64_data_filtered.reserve(num_rows);
    std::copy_if(
      int64_data.begin(), int64_data.end(), std::back_inserter(int64_data_filtered), [=](auto val) {
        return val <= max_value;
      });

    auto int64_col_filtered =
      int64s_col(int64_data_filtered.begin(), int64_data_filtered.end()).release();

    cudf::table_view expected_filtered({int64_col_filtered->view()});

    CUDF_TEST_EXPECT_TABLES_EQUAL(expected_filtered, result->select({1}));
    // Expected source index column
    auto const zeros              = cuda::make_constant_iterator<cudf::size_type>(0);
    auto const expected_src_index = cudf::test::fixed_width_column_wrapper<cudf::size_type>(
      zeros, zeros + int64_data_filtered.size());
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view().column(0), expected_src_index);
    EXPECT_TRUE(num_rows_per_source.empty());
  }
}

TEST_F(ParquetChunkedReaderTest, TestNumRowsPerSourceMultipleSources)
{
  constexpr int num_rows          = 10'723;  // A prime number
  constexpr int rows_in_row_group = 500;

  // Table with single col of random int64 values
  auto const int64_data = random_values<int64_t>(num_rows);
  auto int64_col        = int64s_col(int64_data.begin(), int64_data.end()).release();

  std::vector<std::unique_ptr<cudf::column>> input_columns;
  input_columns.emplace_back(std::move(int64_col));

  // Write to Parquet
  auto const [expected, filepath] = write_file(input_columns,
                                               "num_rows_per_source",
                                               false,
                                               false,
                                               cudf::io::default_max_page_size_bytes,
                                               rows_in_row_group);

  // Function to initialize a vector of expected counts per source
  auto initialize_expected_counts =
    [](int const nsources, int const num_rows, int const rows_to_skip, int const rows_to_read) {
      // Initialize expected_counts
      std::vector<std::size_t> expected_counts(nsources, num_rows);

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

      return expected_counts;
    };

  // Chunked-read six data sources entirely with prepended source index column
  {
    auto const nsources              = 6;
    auto constexpr output_read_limit = 15'000;
    auto constexpr pass_read_limit   = 35'000;
    std::vector<std::string> const datasources(nsources, filepath);

    auto const options =
      cudf::io::parquet_reader_options_builder(cudf::io::source_info{datasources})
        .prepend_source_index_column(true)
        .build();
    auto const reader = cudf::io::chunked_parquet_reader(
      output_read_limit, pass_read_limit, options, cudf::get_default_stream());

    auto const [result, num_chunks, num_rows_per_source] = read_table_and_nrows_per_source(reader);

    // Initialize expected_counts
    std::vector<std::size_t> const expected_counts(nsources, num_rows);

    EXPECT_EQ(num_rows_per_source.size(), nsources);
    EXPECT_TRUE(
      std::equal(expected_counts.cbegin(), expected_counts.cend(), num_rows_per_source.cbegin()));

    // Expected source index column
    auto const src_indices = std::views::iota(cudf::size_type{0}) |
                             std::views::transform([](cudf::size_type i) { return i / num_rows; });
    auto const src_index          = src_indices.begin();
    auto const expected_src_index = cudf::test::fixed_width_column_wrapper<cudf::size_type>(
      src_index, src_index + nsources * num_rows);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view().column(0), expected_src_index);
  }

  // Filtered chunked-read from multiple data sources
  {
    auto const num_sources           = 6;
    auto constexpr output_read_limit = 15'000;
    auto constexpr pass_read_limit   = 35'000;
    auto const max_value             = int64_data[int64_data.size() / 2];
    auto literal_value               = cudf::numeric_scalar<int64_t>{max_value};
    auto literal                     = cudf::ast::literal{literal_value};
    auto col_ref                     = cudf::ast::column_reference(0);
    auto filter_expression =
      cudf::ast::operation(cudf::ast::ast_operator::LESS_EQUAL, col_ref, literal);
    auto source_info = cudf::io::source_info{std::vector<std::string>(num_sources, filepath)};
    auto const options =
      cudf::io::parquet_reader_options_builder(source_info).filter(filter_expression).build();
    auto const reader = cudf::io::chunked_parquet_reader(
      output_read_limit, pass_read_limit, options, cudf::get_default_stream());

    auto const [result, num_chunks, num_rows_per_source] = read_table_and_nrows_per_source(reader);
    EXPECT_TRUE(num_rows_per_source.empty());

    std::vector<int64_t> int64_data_filtered;
    int64_data_filtered.reserve(num_sources * num_rows);
    std::for_each(cuda::counting_iterator<int>(0),
                  cuda::counting_iterator<int>(num_sources),
                  [&](auto const i) {
                    std::copy_if(int64_data.begin(),
                                 int64_data.end(),
                                 std::back_inserter(int64_data_filtered),
                                 [=](auto val) { return val <= max_value; });
                  });
    auto const int64_col_filtered =
      int64s_col(int64_data_filtered.begin(), int64_data_filtered.end()).release();

    CUDF_TEST_EXPECT_COLUMNS_EQUAL(int64_col_filtered->view(), result->view().column(0));
  }

  // Chunked-read rows_to_read rows skipping rows_to_skip from eight data sources
  {
    auto const rows_to_skip          = 25'571;
    auto const rows_to_read          = 11'232;
    auto constexpr output_read_limit = 15'000;
    auto constexpr pass_read_limit   = 35'000;
    auto const nsources              = 8;
    std::vector<int64_t> int64_selected_data{};
    int64_selected_data.reserve(nsources * num_rows);

    std::for_each(
      cuda::counting_iterator<int>{0}, cuda::counting_iterator{nsources}, [&](auto const i) {
        std::copy(int64_data.begin(), int64_data.end(), std::back_inserter(int64_selected_data));
      });

    std::vector<std::string> const datasources(nsources, filepath);

    auto const options =
      cudf::io::parquet_reader_options_builder(cudf::io::source_info{datasources})
        .skip_rows(rows_to_skip)
        .num_rows(rows_to_read)
        .build();
    auto const reader = cudf::io::chunked_parquet_reader(
      output_read_limit, pass_read_limit, options, cudf::get_default_stream());

    auto const [result, num_chunks, num_rows_per_source] = read_table_and_nrows_per_source(reader);

    // Initialize expected_counts
    auto const expected_counts =
      initialize_expected_counts(nsources, num_rows, rows_to_skip, rows_to_read);

    // Initialize expected table
    auto int64_col_selected = int64s_col(int64_selected_data.begin() + rows_to_skip,
                                         int64_selected_data.begin() + +rows_to_skip + rows_to_read)
                                .release();

    cudf::table_view const expected_selected({int64_col_selected->view()});

    CUDF_TEST_EXPECT_TABLES_EQUAL(expected_selected, result->view());
    EXPECT_EQ(num_rows_per_source.size(), nsources);
    EXPECT_TRUE(
      std::equal(expected_counts.cbegin(), expected_counts.cend(), num_rows_per_source.cbegin()));
  }

  // Chunked-read four data sources skipping three files completely
  {
    auto const nsources              = 4;
    int constexpr rows_to_skip       = num_rows * 3 + 1;
    auto constexpr output_read_limit = 15'000;
    auto constexpr pass_read_limit   = 35'000;
    std::vector<int64_t> int64_selected_data{};
    int64_selected_data.reserve(nsources * num_rows);

    std::for_each(
      cuda::counting_iterator<int>{0}, cuda::counting_iterator{nsources}, [&](auto const i) {
        std::copy(int64_data.begin(), int64_data.end(), std::back_inserter(int64_selected_data));
      });

    std::vector<std::string> const datasources(nsources, filepath);
    auto const options =
      cudf::io::parquet_reader_options_builder(cudf::io::source_info{datasources})
        .skip_rows(rows_to_skip)
        .build();
    auto const reader = cudf::io::chunked_parquet_reader(
      output_read_limit, pass_read_limit, options, cudf::get_default_stream());

    auto const [result, num_chunks, num_rows_per_source] = read_table_and_nrows_per_source(reader);

    // Initialize expected_counts
    auto const expected_counts =
      initialize_expected_counts(nsources, num_rows, rows_to_skip, num_rows * nsources);

    // Initialize expected table
    auto int64_col_selected =
      int64s_col(int64_selected_data.begin() + rows_to_skip, int64_selected_data.end()).release();

    cudf::table_view const expected_selected({int64_col_selected->view()});

    CUDF_TEST_EXPECT_TABLES_EQUAL(expected_selected, result->view());
    EXPECT_EQ(num_rows_per_source.size(), nsources);
    EXPECT_TRUE(
      std::equal(expected_counts.cbegin(), expected_counts.cend(), num_rows_per_source.cbegin()));
  }
}

TEST_F(ParquetChunkedReaderTest, TestRowIndexColumnMultipleSources)
{
  constexpr int num_rows          = 10'723;  // A prime number
  constexpr int rows_in_row_group = 500;

  // Table with single col of random int64 values
  auto const int64_data = random_values<int64_t>(num_rows);
  auto int64_col        = int64s_col(int64_data.begin(), int64_data.end()).release();

  std::vector<std::unique_ptr<cudf::column>> input_columns;
  input_columns.emplace_back(std::move(int64_col));

  // Write to Parquet
  auto const [expected, filepath] = write_file(input_columns,
                                               "row_index_column",
                                               false,
                                               false,
                                               cudf::io::default_max_page_size_bytes,
                                               rows_in_row_group);

  // Chunked-read four data sources entirely with prepended source and row index columns
  {
    auto const nsources              = 4;
    auto constexpr output_read_limit = 15'000;
    auto constexpr pass_read_limit   = 35'000;
    std::vector<std::string> const datasources(nsources, filepath);

    auto const options =
      cudf::io::parquet_reader_options_builder(cudf::io::source_info{datasources})
        .prepend_source_index_column(true)
        .prepend_row_index_column(true)
        .build();
    auto const reader = cudf::io::chunked_parquet_reader(
      output_read_limit, pass_read_limit, options, cudf::get_default_stream());

    auto const [result, num_chunks, num_rows_per_source] = read_table_and_nrows_per_source(reader);

    EXPECT_EQ(result->num_columns(), 3);

    // Expected source and (file-local) row index columns
    auto const src_indices = std::views::iota(cudf::size_type{0}) |
                             std::views::transform([](cudf::size_type i) { return i / num_rows; });
    auto const src_index          = src_indices.begin();
    auto const expected_src_index = cudf::test::fixed_width_column_wrapper<cudf::size_type>(
      src_index, src_index + nsources * num_rows);
    auto const row_indices =
      std::views::iota(cudf::size_type{0}) |
      std::views::transform([](cudf::size_type i) -> size_t { return i % num_rows; });
    auto const row_index = row_indices.begin();
    auto const expected_row_index =
      cudf::test::fixed_width_column_wrapper<size_t>(row_index, row_index + nsources * num_rows);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view().column(0), expected_src_index);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view().column(1), expected_row_index);
  }

  // Chunked-read rows_to_read rows skipping rows_to_skip from four data sources
  {
    auto const rows_to_skip          = 15'201;
    auto const rows_to_read          = 20'232;
    auto constexpr output_read_limit = 15'000;
    auto constexpr pass_read_limit   = 35'000;
    auto const nsources              = 4;
    std::vector<std::string> const datasources(nsources, filepath);

    auto const options =
      cudf::io::parquet_reader_options_builder(cudf::io::source_info{datasources})
        .skip_rows(rows_to_skip)
        .num_rows(rows_to_read)
        .prepend_source_index_column(true)
        .prepend_row_index_column(true)
        .build();
    auto const reader = cudf::io::chunked_parquet_reader(
      output_read_limit, pass_read_limit, options, cudf::get_default_stream());

    auto const [result, num_chunks, num_rows_per_source] = read_table_and_nrows_per_source(reader);

    EXPECT_EQ(result->num_columns(), 3);
    EXPECT_EQ(result->num_rows(), rows_to_read);

    // Expected source and (file-local) row index columns
    auto const src_indices = std::views::iota(static_cast<cudf::size_type>(rows_to_skip)) |
                             std::views::transform([](cudf::size_type i) { return i / num_rows; });
    auto const src_index = src_indices.begin();
    auto const expected_src_index =
      cudf::test::fixed_width_column_wrapper<cudf::size_type>(src_index, src_index + rows_to_read);
    auto const row_indices =
      std::views::iota(static_cast<cudf::size_type>(rows_to_skip)) |
      std::views::transform([](cudf::size_type i) -> size_t { return i % num_rows; });
    auto const row_index = row_indices.begin();
    auto const expected_row_index =
      cudf::test::fixed_width_column_wrapper<size_t>(row_index, row_index + rows_to_read);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view().column(0), expected_src_index);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view().column(1), expected_row_index);
  }

  // Filtered chunked-read from four data sources with prepended source and row index columns. The
  // row index must reflect each surviving row's original file-local position, not its output row.
  {
    auto const nsources              = 4;
    auto constexpr output_read_limit = 15'000;
    auto constexpr pass_read_limit   = 35'000;
    auto const max_value             = int64_data[int64_data.size() / 2];
    std::vector<std::string> const datasources(nsources, filepath);

    auto literal_value = cudf::numeric_scalar<int64_t>{max_value};
    auto literal       = cudf::ast::literal{literal_value};
    auto col_ref       = cudf::ast::column_reference(0);
    auto filter = cudf::ast::operation(cudf::ast::ast_operator::LESS_EQUAL, col_ref, literal);

    auto const options =
      cudf::io::parquet_reader_options_builder(cudf::io::source_info{datasources})
        .filter(filter)
        .prepend_source_index_column(true)
        .prepend_row_index_column(true)
        .build();
    auto const reader = cudf::io::chunked_parquet_reader(
      output_read_limit, pass_read_limit, options, cudf::get_default_stream());

    auto const [result, num_chunks, num_rows_per_source] = read_table_and_nrows_per_source(reader);

    EXPECT_EQ(result->num_columns(), 3);

    // Per source: the file-local indices (and values) of the rows that survive the filter
    std::vector<cudf::size_type> src_index_data;
    std::vector<size_t> row_index_data;
    std::vector<int64_t> values_data;
    for (cudf::size_type s = 0; s < nsources; ++s) {
      for (cudf::size_type i = 0; i < num_rows; ++i) {
        if (int64_data[i] <= max_value) {
          src_index_data.push_back(s);
          row_index_data.push_back(static_cast<size_t>(i));
          values_data.push_back(int64_data[i]);
        }
      }
    }

    auto const expected_src_index = cudf::test::fixed_width_column_wrapper<cudf::size_type>(
      src_index_data.begin(), src_index_data.end());
    auto const expected_row_index =
      cudf::test::fixed_width_column_wrapper<size_t>(row_index_data.begin(), row_index_data.end());
    auto const expected_values = int64s_col(values_data.begin(), values_data.end());
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view().column(0), expected_src_index);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view().column(1), expected_row_index);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view().column(2), expected_values);
  }
}

TEST_F(ParquetChunkedReaderTest, TestNumRowsPerSourceEmptyTable)
{
  auto constexpr output_read_limit = 4'500;
  auto constexpr pass_read_limit   = 8'500;
  auto const nsources              = 10;

  // Table with single col of random int64 values
  auto int64_empty_col = int64s_col{}.release();

  std::vector<std::unique_ptr<cudf::column>> input_empty_columns;
  input_empty_columns.emplace_back(std::move(int64_empty_col));

  // Write to Parquet
  auto const [expected_empty, filepath_empty] = write_file(input_empty_columns,
                                                           "num_rows_per_source_empty",
                                                           false,
                                                           false,
                                                           cudf::io::default_max_page_size_bytes,
                                                           500);

  std::vector<std::string> const datasources(nsources, filepath_empty);

  auto const options =
    cudf::io::parquet_reader_options_builder(cudf::io::source_info{datasources}).build();
  auto const reader = cudf::io::chunked_parquet_reader(
    output_read_limit, pass_read_limit, options, cudf::get_default_stream());

  auto const [result, num_chunks, num_rows_per_source] = read_table_and_nrows_per_source(reader);

  // Initialize expected_counts
  std::vector<std::size_t> const expected_counts(nsources, 0);

  CUDF_TEST_EXPECT_TABLES_EQUAL(expected_empty->view(), result->view());

  EXPECT_EQ(num_chunks, 1);
  EXPECT_EQ(num_rows_per_source.size(), nsources);
  EXPECT_TRUE(
    std::equal(expected_counts.cbegin(), expected_counts.cend(), num_rows_per_source.cbegin()));
}

TEST_F(ParquetReaderTest, BooleanList)
{
  std::mt19937 gen(0xcaffe);

  // Parquet file
  auto const parquet_filepath = temp_env->get_temp_filepath("BooleanList.parquet");
  {
    auto constexpr num_rows = num_ordered_rows;

    // Validity helpers
    std::bernoulli_distribution bn(0.7f);
    auto valids = std::vector<bool>(num_rows);
    std::generate(valids.begin(), valids.end(), [&] { return bn(gen); });
    auto const list_valid_values =
      std::views::iota(0) | std::views::transform([](int index) { return index % 100; });
    auto const list_valids = list_valid_values.begin();

    // str(non-nullable)
    auto col0 = testdata::ascending<cudf::string_view>();

    // list<bool(nullable)>(nullable)
    auto const bool_values =
      std::views::iota(0) | std::views::transform([](auto i) { return i % 2; });
    auto const bools_iter = bool_values.begin();
    auto bools_col        = cudf::test::fixed_width_column_wrapper<bool>(
      bools_iter, bools_iter + num_rows, valids.begin());
    auto offsets_iter = cuda::counting_iterator<cudf::size_type>{0};
    auto offsets_col =
      cudf::test::fixed_width_column_wrapper<int32_t>(offsets_iter, offsets_iter + num_rows + 1);
    auto [null_mask, null_count] =
      cudf::test::detail::make_null_mask(list_valids, list_valids + num_rows);
    auto _col1 = cudf::make_lists_column(
      num_rows, offsets_col.release(), bools_col.release(), null_count, std::move(null_mask));
    auto col1 = cudf::purge_nonempty_nulls(*_col1);

    // list<list<bool(nullable)>(nullable)>(nullable)
    auto col2 = make_parquet_list_list_col<bool>(0, num_rows, 5, 8, true);

    // Input table
    auto constexpr num_concat = 3;
    auto table                = cudf::table_view{{col0, *col1, *col2}};
    auto expected             = cudf::concatenate(std::vector<table_view>(num_concat, table));
    table                     = expected->view();
    // Write to parquet buffer
    cudf::io::parquet_writer_options out_opts =
      cudf::io::parquet_writer_options::builder(cudf::io::sink_info{parquet_filepath}, table)
        // Note: The following writer options have been chosen to work with the chunked reader's
        // empirical memory limits. We may need to adjust them in the future.
        .row_group_size_rows(num_rows)
        .max_page_size_rows(page_size_for_ordered_tests)
        .compression(cudf::io::compression_type::SNAPPY)
        .dictionary_policy(cudf::io::dictionary_policy::ALWAYS);

    cudf::io::write_parquet(out_opts);
  }

  // Parquet reader options
  cudf::io::parquet_reader_options const options =
    cudf::io::parquet_reader_options::builder(cudf::io::source_info(parquet_filepath));

  // Read parquet using the chunked parquet reader
  auto const read = [&]() {
    // Note that this test relies on these empirically chosen memory limits to have the chunked
    // reader create subpasses such that we end a subpass at `page.num_rows - 1` and let next
    // subpass read that last row from that page. We may need to adjust these limits in the future
    // to hit this edge case in chunking.
    auto constexpr input_mem_limit  = 102400;
    auto constexpr output_mem_limit = 0;
    auto reader = cudf::io::chunked_parquet_reader(output_mem_limit, input_mem_limit, options);

    auto table_chunks = std::vector<std::unique_ptr<cudf::table>>();
    while (reader.has_next()) {
      auto chunk = reader.read_chunk();
      table_chunks.push_back(std::move(chunk.tbl));
    }

    // Commented as future changes to chunking logic may change the number of table_chunks
    // EXPECT_GT(table_chunks.size(), 1);

    auto out_tviews = std::vector<cudf::table_view>{};
    for (auto const& tbl : table_chunks) {
      out_tviews.emplace_back(tbl->view());
    }

    return cudf::concatenate(out_tviews);
  }();

  // Read using the main parquet reader
  auto const expected = cudf::io::read_parquet(options).tbl;

  CUDF_TEST_EXPECT_TABLES_EQUAL(expected->view(), read->view());
}

TEST_F(ParquetReaderTest, ManyLargeLists)
{
  // this test runs over 3 hours when racecheck is used
  if (getenv("LIBCUDF_RACECHECK_ENABLED")) { GTEST_SKIP() << "Takes over 3 hours under racecheck"; }

  auto const stream = cudf::get_default_stream();

  // Generate a large list<bool> column
  constexpr cudf::size_type num_rows = 10'000'000;

  // Helper to test chunked-read a parquet table with a large list<bool> column
  auto const test_chunked_read_many_large_lists = [&](cudf::size_type bools_per_row,
                                                      cudf::mask_state bools_col_state) {
    // Offsets column
    auto offsets_iter =
      cudf::detail::make_counting_transform_iterator(0, offset_gen{bools_per_row});
    auto offsets_col = cudf::make_fixed_width_column(
      cudf::data_type{cudf::type_id::INT32}, num_rows + 1, cudf::mask_state::UNALLOCATED);
    thrust::copy(rmm::exec_policy_nosync(stream),
                 offsets_iter,
                 offsets_iter + num_rows + 1,
                 offsets_col->mutable_view().begin<int>());

    // Booleans column
    auto bools_iter = cudf::detail::make_counting_transform_iterator(0, bool_gen{});
    auto bools_col  = cudf::make_fixed_width_column(
      cudf::data_type{cudf::type_id::BOOL8}, num_rows * bools_per_row, bools_col_state);
    thrust::copy(rmm::exec_policy_nosync(stream),
                 bools_iter,
                 bools_iter + (num_rows * bools_per_row),
                 bools_col->mutable_view().begin<bool>());

    stream.sync();

    // list<bool> column
    auto list_col =
      cudf::make_lists_column(num_rows,
                              std::move(offsets_col),
                              std::move(bools_col),
                              0,
                              cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

    auto const table    = cudf::table_view({*list_col});
    auto const filepath = temp_env->get_temp_filepath("ManyLargeLists.parquet");
    auto const out_opts =
      cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, table).build();
    // Write the table to parquet
    cudf::io::write_parquet(out_opts);

    // Times to concat filepath to (just slightly) overflow cudf column size limits
    auto const reads_to_overflow = static_cast<cudf::size_type>(
      (std::numeric_limits<cudf::size_type>::max() / (num_rows * bools_per_row)) + 1);

    auto const in_opts =
      cudf::io::parquet_reader_options::builder(
        cudf::io::source_info{std::vector<std::string>(reads_to_overflow, filepath)})
        .build();

    // Expect an overflow error when reading the files
    EXPECT_THROW(cudf::io::read_parquet(in_opts), std::overflow_error);

    // Now read the files with the chunked reader (no limits) without the overflow error
    auto const reader = cudf::io::chunked_parquet_reader(0, 0, in_opts);
    auto num_chunks   = 0;
    while (reader.has_next()) {
      ASSERT_NO_THROW(std::ignore = reader.read_chunk());
      num_chunks++;
    }
    // We will end up with exactly two chunks as the total number of leaf rows is just above 2B
    // rows per table chunk limit and we haven't set any chunk or pass read limits
    EXPECT_EQ(num_chunks, 2);
  };

  // Test the case where the number of top-level (list) rows does not exceed the cudf column size
  // limit but the number of leaf (bool) values (not rows) does
  auto constexpr bools_per_row_for_excess_leaf_rows = 4;
  test_chunked_read_many_large_lists(bools_per_row_for_excess_leaf_rows,
                                     cudf::mask_state::UNALLOCATED);

  // Test the case where the number of top-level (list) rows exceeds the cudf column size
  // limit but the number of leaf (bool) values (not rows) does not
  auto constexpr bools_per_row_for_excess_top_level_rows = 1;
  test_chunked_read_many_large_lists(bools_per_row_for_excess_top_level_rows,
                                     cudf::mask_state::ALL_NULL);

  // Note: The chunked reader will always fail if the number of leaf (bool) rows (values + nulls)
  // exceeds the cudf column size limit unless a smaller `pass_read_limit` is specified.
}

TEST_P(ParquetChunkedDecompressionTest, RoundTripBasic)
{
  auto const compression_type = std::get<1>(GetParam());

  srand(31337);
  auto expected = create_compressible_fixed_table<int>(4, 23456, 3, true);

  auto const filepath = temp_env->get_temp_filepath("chunked_decompression");
  cudf::io::parquet_writer_options args =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, *expected)
      .compression(compression_type)
      .row_group_size_rows(2000);
  cudf::io::write_parquet(args);

  {
    auto const [result, num_chunks] = chunked_read(filepath, 0, 2'400'000);
    EXPECT_EQ(num_chunks, 1);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected, *result);
  }

  {
    auto const [result, num_chunks] = chunked_read(filepath, 0, 240'000);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected, *result);
  }

  {
    auto const [result, num_chunks] = chunked_read(filepath, 0, 24'000);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected, *result);
  }
}

INSTANTIATE_TEST_CASE_P(Nvcomp,
                        ParquetChunkedDecompressionTest,
                        ::testing::Combine(::testing::Values("NVCOMP"),
                                           ::testing::Values(cudf::io::compression_type::AUTO,
                                                             cudf::io::compression_type::SNAPPY,
                                                             cudf::io::compression_type::LZ4,
                                                             cudf::io::compression_type::ZSTD)));

INSTANTIATE_TEST_CASE_P(DeviceInternal,
                        ParquetChunkedDecompressionTest,
                        ::testing::Combine(::testing::Values("DEVICE_INTERNAL"),
                                           ::testing::Values(cudf::io::compression_type::AUTO,
                                                             cudf::io::compression_type::SNAPPY)));

INSTANTIATE_TEST_CASE_P(Host,
                        ParquetChunkedDecompressionTest,
                        ::testing::Combine(::testing::Values("HOST"),
                                           ::testing::Values(cudf::io::compression_type::AUTO,
                                                             cudf::io::compression_type::SNAPPY,
                                                             cudf::io::compression_type::ZSTD)));

TEST_F(ParquetChunkedReaderTest, ReadStringsWithRowBounds)
{
  constexpr int num_rows              = 40'000;
  constexpr int rows_in_row_group     = 1'000;
  constexpr int rows_to_skip          = 501;  // intentionally past a row group boundary
  constexpr int rows_to_read          = 20'000;
  constexpr std::size_t max_page_size = 4 * 1024;  // 4 KB pages → many pages per row group
  constexpr auto output_read_limit    = std::size_t{256};
  constexpr auto pass_read_limit      = std::size_t{256};

  // Generate strings of varying length (~6-10 chars each) to produce enough
  // data for the chunked reader to return more than one chunk.
  auto const str_values =
    std::views::iota(cudf::size_type{0}) |
    std::views::transform([](cudf::size_type i) { return "str_" + std::to_string(i); });
  auto const str_iter = str_values.begin();
  std::vector<std::unique_ptr<cudf::column>> input_columns;
  input_columns.emplace_back(strings_col(str_iter, str_iter + num_rows).release());

  // Write to Parquet with small pages and row groups.  Small pages create many
  // partially-overlapping pages when skip_rows splits a row group, which is the
  // condition that triggers the OOB read in compute_string_page_bounds_kernel.
  auto const [full_table, filepath] = write_file(
    input_columns, "chunked_read_strings_row_bounds", true, true, max_page_size, rows_in_row_group);

  // Build the expected table by slicing the original write_file output.
  auto const expected =
    cudf::slice(full_table->view(), {rows_to_skip, rows_to_skip + rows_to_read});

  auto const src              = cudf::io::source_info{filepath};
  auto const non_chunked_read = cudf::io::read_parquet(cudf::io::parquet_reader_options_builder(src)
                                                         .skip_rows(rows_to_skip)
                                                         .num_rows(rows_to_read)
                                                         .build());
  CUDF_TEST_EXPECT_TABLES_EQUAL(expected[0], non_chunked_read.tbl->view());

  auto const options = cudf::io::parquet_reader_options_builder(src)
                         .skip_rows(rows_to_skip)
                         .num_rows(rows_to_read)
                         .build();
  // Without a pass limit, the subpass also holds the pages before and after the row bounds, whose
  // levels are not decoded
  for (auto const pass_limit : {pass_read_limit, std::size_t{0}}) {
    auto const [result, num_chunks] = chunked_read(options, output_read_limit, pass_limit);
    EXPECT_GT(num_chunks, 1);
    CUDF_TEST_EXPECT_TABLES_EQUAL(expected[0], result->view());
  }
}
