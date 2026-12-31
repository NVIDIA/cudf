/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "hybrid_scan_common.hpp"
#include "hybrid_scan_composer.hpp"
#include "tests/io/parquet_common.hpp"

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_utilities.hpp>
#include <cudf_test/cudf_gtest.hpp>
#include <cudf_test/table_utilities.hpp>
#include <cudf_test/type_lists.hpp>

#include <cudf/ast/expressions.hpp>
#include <cudf/copying.hpp>
#include <cudf/detail/utilities/buffer_factories.hpp>
#include <cudf/io/datasource.hpp>
#include <cudf/io/experimental/hybrid_scan.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/io/parquet_io_utils.hpp>
#include <cudf/io/parquet_metadata.hpp>
#include <cudf/io/text/byte_range_info.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/span.hpp>

#include <cuda/iterator>
#include <cuda/std/limits>
#include <cuda/std/type_traits>

#include <src/io/parquet/parquet_gpu.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

// Base test fixture for tests
struct HybridScanFiltersTest : public cudf::test::BaseFixture {};

TEST_F(HybridScanFiltersTest, Metadata)
{
  srand(0xf00d);
  using T = uint32_t;

  // Create a table with several row groups each with a single page.
  auto constexpr num_concat         = 1;
  auto constexpr rows_per_row_group = page_size_for_ordered_tests;
  auto const& file_buffer           = std::get<1>(create_parquet_with_stats<T, num_concat>());

  // Filtering AST - table[0] < 100
  auto literal_value     = cudf::numeric_scalar<T>(100, true, cudf::get_default_stream());
  auto literal           = cudf::ast::literal(literal_value);
  auto col_ref_0         = cudf::ast::column_name_reference("coL0");
  auto filter_expression = cudf::ast::operation(cudf::ast::ast_operator::LESS, col_ref_0, literal);

  // Create reader options with empty source info
  cudf::io::parquet_reader_options options = cudf::io::parquet_reader_options::builder()
                                               .filter(filter_expression)
                                               .case_sensitive_names(false);

  // Input file buffer span
  auto const datasource = cudf::io::datasource::create(cudf::host_span<std::byte const>(
    reinterpret_cast<std::byte const*>(file_buffer.data()), file_buffer.size()));
  auto datasource_ref   = std::ref(*datasource);

  // Fetch footer and page index bytes from the buffer.
  auto const footer_buffer = cudf::io::parquet::fetch_footer_to_host(datasource_ref);

  // Create hybrid scan reader with footer bytes
  auto const reader = std::make_unique<cudf::io::parquet::experimental::hybrid_scan_reader>(
    cudf::host_span<uint8_t const>{static_cast<uint8_t const*>(footer_buffer->data()),
                                   footer_buffer->size()},
    options);

  // Get Parquet file metadata from the reader
  auto parquet_metadata = *reader->parquet_metadata();

  // Check that the offset and column indices are not present
  EXPECT_FALSE(parquet_metadata.row_groups[0].columns[0].offset_index.has_value());
  EXPECT_FALSE(parquet_metadata.row_groups[0].columns[0].column_index.has_value());

  // Get page index byte range from the reader
  auto const page_index_byte_range = reader->page_index_byte_range();

  // Fetch page index bytes from the input buffer
  auto const page_index_buffer =
    cudf::io::parquet::fetch_page_index_to_host(datasource_ref, page_index_byte_range);

  // Setup page index
  reader->setup_page_index(cudf::host_span<uint8_t const>{
    static_cast<uint8_t const*>(page_index_buffer->data()), page_index_buffer->size()});

  // Get Parquet file metadata from the reader again
  parquet_metadata = *reader->parquet_metadata();

  // Check that the offset and column indices are now present
  EXPECT_TRUE(parquet_metadata.row_groups[0].columns[0].offset_index.has_value());
  EXPECT_TRUE(parquet_metadata.row_groups[0].columns[0].column_index.has_value());

  // Get all row groups from the reader
  auto input_row_group_indices = reader->all_row_groups(options);
  // Expect 4 = 20000 rows / 5000 rows per row group
  EXPECT_EQ(input_row_group_indices.size(), 4);

  // Explicitly set the row groups to read
  options.set_row_groups({{0, 1}});

  // Get all row groups from the reader again
  input_row_group_indices = reader->all_row_groups(options);
  // Expect only 2 row groups now
  EXPECT_EQ(input_row_group_indices.size(), 2);
  EXPECT_EQ(reader->total_rows_in_row_groups(input_row_group_indices), 2 * rows_per_row_group);
}

TEST_F(HybridScanFiltersTest, MultiSourceMetadata)
{
  srand(0xdede);
  using T = uint32_t;

  // Helper to test multi-source metadata
  auto const test_multisource_metadata = [&](auto num_sources) {
    auto const& file_buffer = std::get<1>(create_parquet_with_stats<T, 1>());

    std::vector<std::unique_ptr<cudf::io::datasource>> datasources(num_sources);
    std::vector<std::reference_wrapper<cudf::io::datasource>> datasource_refs{};
    std::transform(datasources.begin(),
                   datasources.end(),
                   std::back_inserter(datasource_refs),
                   [&](auto& datasource) {
                     datasource = cudf::io::datasource::create(cudf::host_span<std::byte const>(
                       reinterpret_cast<std::byte const*>(file_buffer.data()), file_buffer.size()));
                     return std::ref(*datasource);
                   });

    // Fetch all footers at once
    auto const footer_buffers =
      cudf::io::parquet::fetch_footers_to_host({datasource_refs.data(), datasource_refs.size()});
    ASSERT_EQ(footer_buffers.size(), num_sources);

    // Fetch all page indexes at once
    auto const reader = std::make_unique<cudf::io::parquet::experimental::hybrid_scan_reader>(
      cudf::host_span<uint8_t const>{static_cast<uint8_t const*>(footer_buffers.front()->data()),
                                     footer_buffers.front()->size()},
      cudf::io::parquet_reader_options::builder().build());
    std::vector<cudf::io::parquet::byte_range_info> page_index_byte_ranges(
      num_sources, reader->page_index_byte_range());
    auto const page_index_buffers = cudf::io::parquet::fetch_page_indexes_to_host(
      {datasource_refs.data(), datasource_refs.size()},
      {page_index_byte_ranges.data(), page_index_byte_ranges.size()});
    ASSERT_EQ(page_index_buffers.size(), num_sources);

    // Footer and page index from multi-source and single-source APIs should match
    auto const single_footer     = cudf::io::parquet::fetch_footer_to_host(datasource_refs.front());
    auto const single_page_index = cudf::io::parquet::fetch_page_index_to_host(
      datasource_refs.front(), reader->page_index_byte_range());

    auto const iter = cuda::make_zip_iterator(footer_buffers.begin(), page_index_buffers.begin());
    std::for_each(iter, iter + num_sources, [&](auto const& pair) {
      auto const& [footer_buffer, page_index_buffer] = pair;
      ASSERT_EQ(footer_buffer->size(), single_footer->size());
      EXPECT_EQ(std::memcmp(footer_buffer->data(), single_footer->data(), single_footer->size()),
                0);
      ASSERT_EQ(page_index_buffer->size(), single_page_index->size());
      EXPECT_EQ(std::memcmp(
                  page_index_buffer->data(), single_page_index->data(), single_page_index->size()),
                0);
    });
  };

  auto num_sources = 4;
  test_multisource_metadata(num_sources);
  num_sources = 32;
  test_multisource_metadata(num_sources);
}

TEST_F(HybridScanFiltersTest, ExternalMetadata)
{
  srand(0xcaffe);

  auto parquet_metadata = [&]() {
    // Create a table with several row groups each with a single page.
    auto constexpr num_concat = 1;
    auto const& file_buffer =
      std::get<1>(create_parquet_with_stats<cudf::timestamp_ms, num_concat>());
    // Input file buffer span
    auto const datasource = cudf::io::datasource::create(cudf::host_span<std::byte const>(
      reinterpret_cast<std::byte const*>(file_buffer.data()), file_buffer.size()));
    auto datasource_ref   = std::ref(*datasource);

    // Fetch footer and page index bytes from the buffer.
    auto const footer_buffer = cudf::io::parquet::fetch_footer_to_host(datasource_ref);

    auto const reader = std::make_unique<cudf::io::parquet::experimental::hybrid_scan_reader>(
      cudf::host_span<uint8_t const>{static_cast<uint8_t const*>(footer_buffer->data()),
                                     footer_buffer->size()},
      cudf::io::parquet_reader_options::builder().build());

    // Get page index byte range from the reader
    auto const page_index_byte_range = reader->page_index_byte_range();

    // Fetch page index bytes from the input buffer
    auto const page_index_buffer =
      cudf::io::parquet::fetch_page_index_to_host(datasource_ref, page_index_byte_range);

    // Setup page index
    reader->setup_page_index(cudf::host_span<uint8_t const>{
      static_cast<uint8_t const*>(page_index_buffer->data()), page_index_buffer->size()});

    return *reader->parquet_metadata();
  }();

  // Filtering AST - 100 > table[0]
  using T = cudf::timestamp_ms;
  auto literal_value =
    cudf::timestamp_scalar<T>(T(typename T::duration(100)), true, cudf::get_default_stream());
  auto literal   = cudf::ast::literal(literal_value);
  auto col_ref_0 = cudf::ast::column_name_reference("col0");
  auto filter_expression =
    cudf::ast::operation(cudf::ast::ast_operator::GREATER, literal, col_ref_0);

  // Create reader options with empty source info
  cudf::io::parquet_reader_options options =
    cudf::io::parquet_reader_options::builder().filter(filter_expression);

  // Get Parquet file metadata from the reader
  auto const reader = std::make_unique<cudf::io::parquet::experimental::hybrid_scan_reader>(
    parquet_metadata, options);

  // Get Parquet file metadata from the reader
  parquet_metadata = *reader->parquet_metadata();

  // Check that the offset and column indices are present
  EXPECT_TRUE(parquet_metadata.row_groups[0].columns[0].offset_index.has_value());
  EXPECT_TRUE(parquet_metadata.row_groups[0].columns[0].column_index.has_value());

  // Get all row groups from the reader
  auto input_row_group_indices = reader->all_row_groups(options);
  // Expect 4 = 20000 rows / 5000 rows per row group
  EXPECT_EQ(input_row_group_indices.size(), 4);

  // Explicitly set the row groups to read
  options.set_row_groups({{2, 3}});

  // Get all row groups from the reader again
  input_row_group_indices = reader->all_row_groups(options);
  // Expect only 2 row groups now
  EXPECT_EQ(input_row_group_indices.size(), 2);

  auto constexpr rows_per_row_group = page_size_for_ordered_tests;
  EXPECT_EQ(reader->total_rows_in_row_groups(input_row_group_indices), 2 * rows_per_row_group);
}

TEST_F(HybridScanFiltersTest, FilterRowGroupsWithByteRanges)
{
  using T                      = cudf::string_view;
  auto const [table, filepath] = create_parquet_typed_with_stats<T>("ByteBounds.parquet");

  auto const file_size = std::filesystem::file_size(filepath);
  std::vector<char> file_buffer(file_size);
  std::ifstream file{filepath, std::ifstream::binary};
  file.read(file_buffer.data(), file_size);
  file.close();

  // Input file buffer span
  auto const datasource = cudf::io::datasource::create(cudf::host_span<std::byte const>(
    reinterpret_cast<std::byte const*>(file_buffer.data()), file_buffer.size()));

  // Fetch footer and page index bytes from the buffer.
  auto const footer_buffer = cudf::io::parquet::fetch_footer_to_host(*datasource);

  // Create hybrid scan reader with footer bytes
  auto options      = cudf::io::parquet_reader_options::builder().build();
  auto const reader = std::make_unique<cudf::io::parquet::experimental::hybrid_scan_reader>(
    cudf::host_span<uint8_t const>{static_cast<uint8_t const*>(footer_buffer->data()),
                                   footer_buffer->size()},
    options);

  auto const input_row_group_indices = reader->all_row_groups(options);

  // @note: In the above parquet file, the row groups start at the following byte offsets: 4, 75224,
  // 150332, 225561. The `skip_bytes` and `num_bytes` have been chosen to have enough cushion but
  // may need to be adjusted in the future if this test suddenly starts failing.

  {
    // Start with all row groups and only read row group 0 as only it will start in [0, 1000) byte
    // range
    auto constexpr num_bytes = 1000;
    options.set_num_bytes(num_bytes);
    auto const filtered_row_group_indices =
      reader->filter_row_groups_with_byte_range(input_row_group_indices, options);
    auto const expected_row_group_indices = std::vector<cudf::size_type>{0};
    EXPECT_EQ(filtered_row_group_indices, expected_row_group_indices);
  }

  {
    // Start with all row groups and skip row group 0 as it won't start in [1000, inf) byte range
    auto skip_bytes = 1000;
    options.set_skip_bytes(skip_bytes);
    options.set_num_bytes(std::numeric_limits<size_t>::max());
    auto filtered_row_group_indices =
      reader->filter_row_groups_with_byte_range(input_row_group_indices, options);
    auto expected_row_group_indices = std::vector<cudf::size_type>{1, 2, 3};
    EXPECT_EQ(filtered_row_group_indices, expected_row_group_indices);

    // Now start with filtered row groups and only read row group 1 as only it starts in [50000,
    // 100000) byte range
    skip_bytes               = 50000;
    auto constexpr num_bytes = 50000;
    options.set_skip_bytes(skip_bytes);
    options.set_num_bytes(num_bytes);
    filtered_row_group_indices =
      reader->filter_row_groups_with_byte_range(filtered_row_group_indices, options);
    expected_row_group_indices = std::vector<cudf::size_type>{1};
    EXPECT_EQ(filtered_row_group_indices, expected_row_group_indices);
  }

  {
    // Start with all row groups and skip all row groups as [500000, inf) byte range is beyond the
    // file size
    auto constexpr skip_bytes = 500'000;
    options.set_skip_bytes(skip_bytes);
    auto const filtered_row_group_indices =
      reader->filter_row_groups_with_byte_range(input_row_group_indices, options);
    auto const expected_row_group_indices = std::vector<cudf::size_type>{};
    EXPECT_EQ(filtered_row_group_indices, expected_row_group_indices);
  }
}

TEST_F(HybridScanFiltersTest, FilterRowGroupsWithStats)
{
  srand(0xc001);
  using T = uint32_t;

  // Create a table with 4 row groups each with a single page.
  auto constexpr num_concat                = 1;
  auto constexpr rows_per_row_group        = page_size_for_ordered_tests;
  auto const& [written_table, file_buffer] = create_parquet_with_stats<T, num_concat, false>();

  // Filtering AST - table[0] < 50 and table[2] < "000010000"
  auto literal_value1     = cudf::numeric_scalar<T>(50, true, cudf::get_default_stream());
  auto literal1           = cudf::ast::literal(literal_value1);
  auto col_ref0           = cudf::ast::column_reference(0);
  auto filter_expression1 = cudf::ast::operation(cudf::ast::ast_operator::LESS, col_ref0, literal1);

  auto literal_value2 = cudf::string_scalar("000010000", true, cudf::get_default_stream());
  auto literal2       = cudf::ast::literal(literal_value2);
  auto col_ref2       = cudf::ast::column_reference(2);
  auto filter_expression2 =
    cudf::ast::operation(cudf::ast::ast_operator::GREATER, literal2, col_ref2);

  auto filter_expression = cudf::ast::operation(
    cudf::ast::ast_operator::LOGICAL_AND, filter_expression1, filter_expression2);

  // Create reader options with empty source info
  cudf::io::parquet_reader_options options =
    cudf::io::parquet_reader_options::builder().filter(filter_expression);

  // Input datasource
  auto const datasource = cudf::io::datasource::create(cudf::host_span<std::byte const>(
    reinterpret_cast<std::byte const*>(file_buffer.data()), file_buffer.size()));

  // Fetch footer and page index bytes from the buffer.
  auto const footer_buffer = cudf::io::parquet::fetch_footer_to_host(*datasource);

  // Create hybrid scan reader with footer bytes
  auto const reader = std::make_unique<cudf::io::parquet::experimental::hybrid_scan_reader>(
    cudf::host_span<uint8_t const>{static_cast<uint8_t const*>(footer_buffer->data()),
                                   footer_buffer->size()},
    options);

  // Get all row groups from the reader
  auto input_row_group_indices = reader->all_row_groups(options);
  // Expect 4 = 20000 rows / 5000 rows per row group
  EXPECT_EQ(input_row_group_indices.size(), 4);
  EXPECT_EQ(reader->total_rows_in_row_groups(input_row_group_indices), 4 * rows_per_row_group);

  auto stats_filtered_row_groups = reader->filter_row_groups_with_stats(
    input_row_group_indices, options, cudf::get_default_stream());
  // Expect 3 row groups to be filtered out with stats
  EXPECT_EQ(stats_filtered_row_groups.size(), 1);
  EXPECT_EQ(reader->total_rows_in_row_groups(stats_filtered_row_groups), rows_per_row_group);

  // Use custom input row group indices
  input_row_group_indices   = {1, 2};
  stats_filtered_row_groups = reader->filter_row_groups_with_stats(
    input_row_group_indices, options, cudf::get_default_stream());
  // Expect all row groups to be filtered out with stats
  EXPECT_EQ(stats_filtered_row_groups.size(), 0);
  EXPECT_EQ(reader->total_rows_in_row_groups(stats_filtered_row_groups), 0);
}

TEST_F(HybridScanFiltersTest, FilterRowGroupsWithComplexExpressions)
{
  srand(0xc002);
  using T = uint32_t;

  // Create a table with 4 row groups each with a single page.
  auto constexpr num_concat                = 1;
  auto constexpr rows_per_row_group        = page_size_for_ordered_tests;
  auto const& [written_table, file_buffer] = create_parquet_with_stats<T, num_concat, false>();

  auto col_ref0 = cudf::ast::column_reference(0);
  auto col_ref1 = cudf::ast::column_reference(1);

  cudf::io::parquet_reader_options options = cudf::io::parquet_reader_options::builder().build();

  // Input datasource
  auto const datasource    = cudf::io::datasource::create(cudf::host_span<std::byte const>(
    reinterpret_cast<std::byte const*>(file_buffer.data()), file_buffer.size()));
  auto const footer_buffer = cudf::io::parquet::fetch_footer_to_host(*datasource);
  auto const reader =
    std::make_unique<cudf::io::parquet::experimental::hybrid_scan_reader>(*footer_buffer, options);

  // Filter: col0 < col1 (col op col, no literal)
  // Stats filter will pass this through keeping all 4 row groups
  {
    auto filter = cudf::ast::operation(cudf::ast::ast_operator::LESS, col_ref0, col_ref1);
    options.set_filter(filter);

    auto input_row_group_indices = reader->all_row_groups(options);
    EXPECT_EQ(input_row_group_indices.size(), 4);

    auto stats_filtered = reader->filter_row_groups_with_stats(
      input_row_group_indices, options, cudf::get_default_stream());
    EXPECT_EQ(stats_filtered.size(), 4);
  }

  // Filter: (col0 < 50) and (col0 < col1)
  // Stats filter will prune based on col0 < 50 but pass through col0 < col1
  {
    auto literal_value = cudf::numeric_scalar<T>(50, true, cudf::get_default_stream());
    auto literal       = cudf::ast::literal(literal_value);
    auto lhs           = cudf::ast::operation(cudf::ast::ast_operator::LESS, col_ref0, literal);
    auto rhs           = cudf::ast::operation(cudf::ast::ast_operator::LESS, col_ref0, col_ref1);
    auto filter        = cudf::ast::operation(cudf::ast::ast_operator::LOGICAL_AND, lhs, rhs);
    options.set_filter(filter);
    reader->reset_column_selection();

    auto input_row_group_indices = reader->all_row_groups(options);
    auto stats_filtered          = reader->filter_row_groups_with_stats(
      input_row_group_indices, options, cudf::get_default_stream());
    // col0 < 50 should prune row groups where min(col0) >= 50
    EXPECT_EQ(stats_filtered.size(), 1);
    EXPECT_EQ(reader->total_rows_in_row_groups(stats_filtered), rows_per_row_group);
  }

  // Filter: (col0 < 50) or (col0 < col1)
  // col0 < col1 will be passed through by stats, so the LOGICAL_OR will keep all row groups
  {
    auto literal_value = cudf::numeric_scalar<T>(50, true, cudf::get_default_stream());
    auto literal       = cudf::ast::literal(literal_value);
    auto lhs           = cudf::ast::operation(cudf::ast::ast_operator::LESS, col_ref0, literal);
    auto rhs           = cudf::ast::operation(cudf::ast::ast_operator::LESS, col_ref0, col_ref1);
    auto filter        = cudf::ast::operation(cudf::ast::ast_operator::LOGICAL_OR, lhs, rhs);
    options.set_filter(filter);
    reader->reset_column_selection();

    auto input_row_group_indices = reader->all_row_groups(options);
    auto stats_filtered          = reader->filter_row_groups_with_stats(
      input_row_group_indices, options, cudf::get_default_stream());
    EXPECT_EQ(stats_filtered.size(), 4);
  }

  // Filter: NOT(col0 < 50)
  // Negated to col0 >= 50, stats transform: vmax >= 50. Prunes RG0 (vmax=49).
  {
    auto literal_value = cudf::numeric_scalar<T>(50, true, cudf::get_default_stream());
    auto literal       = cudf::ast::literal(literal_value);
    auto inner         = cudf::ast::operation(cudf::ast::ast_operator::LESS, col_ref0, literal);
    auto filter        = cudf::ast::operation(cudf::ast::ast_operator::NOT, inner);
    options.set_filter(filter);
    reader->reset_column_selection();

    auto input_row_group_indices = reader->all_row_groups(options);
    auto stats_filtered          = reader->filter_row_groups_with_stats(
      input_row_group_indices, options, cudf::get_default_stream());
    EXPECT_EQ(stats_filtered.size(), 3);
    EXPECT_EQ(reader->total_rows_in_row_groups(stats_filtered), 3 * rows_per_row_group);
  }

  // Filter: NOT(col0 > 50)
  // Negated to col0 <= 50, stats transform: vmin <= 50. Prunes RG2 and RG3.
  {
    auto literal_value = cudf::numeric_scalar<T>(50, true, cudf::get_default_stream());
    auto literal       = cudf::ast::literal(literal_value);
    auto inner         = cudf::ast::operation(cudf::ast::ast_operator::GREATER, col_ref0, literal);
    auto filter        = cudf::ast::operation(cudf::ast::ast_operator::NOT, inner);
    options.set_filter(filter);
    reader->reset_column_selection();

    auto input_row_group_indices = reader->all_row_groups(options);
    auto stats_filtered          = reader->filter_row_groups_with_stats(
      input_row_group_indices, options, cudf::get_default_stream());
    EXPECT_EQ(stats_filtered.size(), 2);
    EXPECT_EQ(reader->total_rows_in_row_groups(stats_filtered), 2 * rows_per_row_group);
  }

  // Filter: NOT(col0 != 50 AND col0 != 100) becomes col0 == 50 OR col0 == 100. Prunes RG0 and RG3.
  {
    auto literal_50_value  = cudf::numeric_scalar<T>(50, true, cudf::get_default_stream());
    auto literal_50        = cudf::ast::literal(literal_50_value);
    auto literal_100_value = cudf::numeric_scalar<T>(100, true, cudf::get_default_stream());
    auto literal_100       = cudf::ast::literal(literal_100_value);
    auto ne_50  = cudf::ast::operation(cudf::ast::ast_operator::NOT_EQUAL, col_ref0, literal_50);
    auto ne_100 = cudf::ast::operation(cudf::ast::ast_operator::NOT_EQUAL, col_ref0, literal_100);
    auto inner  = cudf::ast::operation(cudf::ast::ast_operator::LOGICAL_AND, ne_50, ne_100);
    auto filter = cudf::ast::operation(cudf::ast::ast_operator::NOT, inner);
    options.set_filter(filter);
    reader->reset_column_selection();

    auto input_row_group_indices = reader->all_row_groups(options);
    auto stats_filtered          = reader->filter_row_groups_with_stats(
      input_row_group_indices, options, cudf::get_default_stream());
    auto const expected = std::vector<cudf::size_type>{1, 2};
    EXPECT_EQ(stats_filtered, expected);
  }

  // Filter: NOT(NOT(col0 < 100) OR col0 > 150)
  // De Morgan plus double-negation returns col0 < 100 AND NOT(col0 > 150), stats transform:
  // vmin < 100 AND vmin <= 150. Prunes RG2 (vmin=100) and RG3 (vmin=150).
  {
    auto literal_100_value = cudf::numeric_scalar<T>(100, true, cudf::get_default_stream());
    auto literal_100       = cudf::ast::literal(literal_100_value);
    auto literal_150_value = cudf::numeric_scalar<T>(150, true, cudf::get_default_stream());
    auto literal_150       = cudf::ast::literal(literal_150_value);
    auto lt_100 = cudf::ast::operation(cudf::ast::ast_operator::LESS, col_ref0, literal_100);
    auto not_lt = cudf::ast::operation(cudf::ast::ast_operator::NOT, lt_100);
    auto gt_150 = cudf::ast::operation(cudf::ast::ast_operator::GREATER, col_ref0, literal_150);
    auto inner  = cudf::ast::operation(cudf::ast::ast_operator::LOGICAL_OR, not_lt, gt_150);
    auto filter = cudf::ast::operation(cudf::ast::ast_operator::NOT, inner);
    options.set_filter(filter);
    reader->reset_column_selection();

    auto input_row_group_indices = reader->all_row_groups(options);
    auto stats_filtered          = reader->filter_row_groups_with_stats(
      input_row_group_indices, options, cudf::get_default_stream());
    EXPECT_EQ(stats_filtered.size(), 2);
    EXPECT_EQ(reader->total_rows_in_row_groups(stats_filtered), 2 * rows_per_row_group);
  }
}

TEST_F(HybridScanFiltersTest, FilterColumnSelection)
{
  srand(0xc0al);
  using T = uint32_t;

  // Create a table with 4 row groups each with a single page.
  auto constexpr num_concat                = 1;
  auto const& [written_table, file_buffer] = create_parquet_with_stats<T, num_concat, false>();

  // Create datasource
  auto const datasource    = cudf::io::datasource::create(cudf::host_span<std::byte const>(
    reinterpret_cast<std::byte const*>(file_buffer.data()), file_buffer.size()));
  auto const footer_buffer = cudf::io::parquet::fetch_footer_to_host(*datasource);

  auto const options = cudf::io::parquet_reader_options::builder().build();
  auto const reader =
    std::make_unique<cudf::io::parquet::experimental::hybrid_scan_reader>(*footer_buffer, options);

  // Get input row group indices
  auto const input_row_group_indices = [&]() { return reader->all_row_groups(options); }();
  EXPECT_EQ(input_row_group_indices.size(), 4);

  // Helper to test filter column selection
  auto const test_filter_column_selection = [&](cudf::io::parquet_reader_options const& options) {
    reader->reset_column_selection();
    auto stats_filtered_row_groups = reader->filter_row_groups_with_stats(
      input_row_group_indices, options, cudf::get_default_stream());
    // Expect 1 remaining row group after filtering
    EXPECT_EQ(stats_filtered_row_groups.size(), 1);
  };

  auto literal_value1 = cudf::numeric_scalar<T>(50, true, cudf::get_default_stream());
  auto literal1       = cudf::ast::literal(literal_value1);
  auto col_name0      = cudf::ast::column_name_reference("col0");
  auto col_ref0       = cudf::ast::column_reference(0);

  auto literal_value2 = cudf::string_scalar("000010000", true, cudf::get_default_stream());
  auto literal2       = cudf::ast::literal(literal_value2);
  auto col_name2      = cudf::ast::column_name_reference("col2");
  auto col_ref2       = cudf::ast::column_reference(2);

  // Test columns selection by names and filter expression. Column selection is
  // irrelevant here as we can collect column names from the filter expression itself
  {
    auto filter_expression1 =
      cudf::ast::operation(cudf::ast::ast_operator::LESS, col_name0, literal1);
    auto filter_expression2 =
      cudf::ast::operation(cudf::ast::ast_operator::LESS, col_name2, literal2);
    auto filter_expression = cudf::ast::operation(
      cudf::ast::ast_operator::LOGICAL_AND, filter_expression1, filter_expression2);

    auto options = cudf::io::parquet_reader_options::builder().filter(filter_expression).build();
    options.set_column_names({"col0", "col1", "col2"});
    test_filter_column_selection(options);
    options.set_column_names({"col1"});
    test_filter_column_selection(options);
    options.set_column_names({});
    test_filter_column_selection(options);

    options = cudf::io::parquet_reader_options::builder().filter(filter_expression).build();
    options.set_column_indices({0, 1, 2});
    test_filter_column_selection(options);
    options.set_column_indices({0, 1});
    test_filter_column_selection(options);
    options.set_column_indices({});
    test_filter_column_selection(options);
  }

  // Test column selection by name and index and filter expression. Since `col2` is referred by
  // index, it must be present in column selection (or no column selection should be specified)
  {
    auto filter_expression1 =
      cudf::ast::operation(cudf::ast::ast_operator::LESS, col_name0, literal1);
    auto filter_expression2 =
      cudf::ast::operation(cudf::ast::ast_operator::GREATER, literal2, col_ref2);
    auto filter_expression = cudf::ast::operation(
      cudf::ast::ast_operator::LOGICAL_AND, filter_expression1, filter_expression2);

    auto options = cudf::io::parquet_reader_options::builder().filter(filter_expression).build();
    test_filter_column_selection(options);
    options.set_column_names({"col0", "col1", "col2"});
    test_filter_column_selection(options);
    options.set_column_names({"col1"});
    EXPECT_ANY_THROW(test_filter_column_selection(options));
    options.set_column_names({});
    EXPECT_ANY_THROW(test_filter_column_selection(options));

    options = cudf::io::parquet_reader_options::builder().filter(filter_expression).build();
    options.set_column_indices({0, 1, 2});
    test_filter_column_selection(options);
    options.set_column_indices({2});
    EXPECT_ANY_THROW(test_filter_column_selection(options));
    options.set_column_indices({});
    EXPECT_ANY_THROW(test_filter_column_selection(options));

    // `col2` is actually in our column selection at index 0, so we can select it using the index in
    // selection
    {
      auto updated_col_ref2 = cudf::ast::column_reference(0);
      filter_expression2 =
        cudf::ast::operation(cudf::ast::ast_operator::LESS, updated_col_ref2, literal2);
      options.set_column_indices({2});
      test_filter_column_selection(options);
    }
  }

  // Test columns selection by index and filter expression. Since both columns are referred by
  // index, they must be present in the column selection at respective indices (or the filter
  // expression must be modified)
  {
    auto filter_expression1 =
      cudf::ast::operation(cudf::ast::ast_operator::LESS, col_ref0, literal1);
    auto filter_expression2 =
      cudf::ast::operation(cudf::ast::ast_operator::LESS, col_ref2, literal2);
    auto filter_expression = cudf::ast::operation(
      cudf::ast::ast_operator::LOGICAL_AND, filter_expression1, filter_expression2);

    auto options = cudf::io::parquet_reader_options::builder().filter(filter_expression).build();
    test_filter_column_selection(options);
    options.set_column_names({"col0", "col1", "col2"});
    test_filter_column_selection(options);
    options.set_column_names({"col0", "col1"});
    EXPECT_ANY_THROW(test_filter_column_selection(options));
    options.set_column_names({"col1"});
    EXPECT_ANY_THROW(test_filter_column_selection(options));
    options.set_column_names({});
    EXPECT_ANY_THROW(test_filter_column_selection(options));

    options = cudf::io::parquet_reader_options::builder().filter(filter_expression).build();
    options.set_column_indices({0, 1, 2});
    test_filter_column_selection(options);
    options.set_column_indices({2});
    EXPECT_ANY_THROW(test_filter_column_selection(options));
    options.set_column_indices({});
    EXPECT_ANY_THROW(test_filter_column_selection(options));
  }

  // Both columns are in the selection, so we can select them using the correct indices in the
  // selection
  {
    auto col_ref1 = cudf::ast::column_reference(2);
    auto col_ref2 = cudf::ast::column_reference(1);
    auto filter_expression1 =
      cudf::ast::operation(cudf::ast::ast_operator::LESS, col_ref1, literal1);
    auto filter_expression2 =
      cudf::ast::operation(cudf::ast::ast_operator::LESS, col_ref2, literal2);
    auto filter_expression = cudf::ast::operation(
      cudf::ast::ast_operator::LOGICAL_AND, filter_expression1, filter_expression2);

    auto options = cudf::io::parquet_reader_options::builder()
                     .filter(filter_expression)
                     .column_indices({1, 2, 0})
                     .build();
    test_filter_column_selection(options);
    options = cudf::io::parquet_reader_options::builder()
                .filter(filter_expression)
                .column_names({"col1", "col2", "col0"})
                .build();
    test_filter_column_selection(options);
  }

  // Pandas index columns are selected with the filter columns only
  {
    auto col0 = cudf::test::fixed_width_column_wrapper<T>{1};
    auto col1 = cudf::test::fixed_width_column_wrapper<T>{2};
    auto col2 = cudf::test::fixed_width_column_wrapper<T>{3};
    std::vector<char> buffer;
    cudf::io::write_parquet(cudf::io::parquet_writer_options::builder(
                              cudf::io::sink_info{&buffer}, cudf::table_view{{col0, col1, col2}})
                              .key_value_metadata({{{"pandas", R"("index_columns": ["_col1"])"}}})
                              .build());

    auto col_name = cudf::ast::column_name_reference("_col0");
    auto filter_expression =
      cudf::ast::operation(cudf::ast::ast_operator::LESS, col_name, literal1);
    auto const options = cudf::io::parquet_reader_options::builder()
                           .filter(filter_expression)
                           .column_names({"_col1", "_col2"})
                           .build();
    auto const footer = cudf::io::parquet::fetch_footer_to_host(
      *cudf::io::datasource::create(cudf::host_span<std::byte const>(
        reinterpret_cast<std::byte const*>(buffer.data()), buffer.size())));
    auto const reader =
      std::make_unique<cudf::io::parquet::experimental::hybrid_scan_reader>(*footer, options);
    auto const row_groups = reader->all_row_groups(options);
    EXPECT_EQ(reader->filter_column_chunks_byte_ranges(row_groups, options).size(), 2);
    EXPECT_EQ(reader->payload_column_chunks_byte_ranges(row_groups, options).size(), 1);
  }
}

TEST_F(HybridScanFiltersTest, CaseInsensitiveFilterByColumnIndex)
{
  auto col0        = cudf::test::fixed_width_column_wrapper<int32_t>{1, 2, 3, 4, 5};
  auto col1        = cudf::test::strings_column_wrapper{"v", "w", "x", "y", "z"};
  auto const table = cudf::table_view{{col0, col1}};

  std::vector<char> buffer;
  cudf::io::table_input_metadata metadata(table);
  metadata.column_metadata[0].set_name("a");
  metadata.column_metadata[1].set_name("A");
  cudf::io::write_parquet(
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{&buffer}, table)
      .metadata(std::move(metadata))
      .stats_level(cudf::io::statistics_freq::STATISTICS_COLUMN)
      .build());

  // Filter on column 1 (`A`) by index
  auto literal_value = cudf::string_scalar("y");
  auto literal       = cudf::ast::literal(literal_value);
  auto col_ref       = cudf::ast::column_reference(1);
  auto filter        = cudf::ast::operation(cudf::ast::ast_operator::EQUAL, col_ref, literal);

  auto const stream = cudf::get_default_stream();
  auto const mr     = cudf::get_current_device_resource_ref();
  auto datasource   = cudf::io::datasource::create(cudf::host_span<std::byte const>(
    reinterpret_cast<std::byte const*>(buffer.data()), buffer.size()));

  auto const predicate = cudf::test::fixed_width_column_wrapper<bool>{0, 0, 0, 1, 0}.release();
  auto const expected  = cudf::apply_retention_mask(table, predicate->view());

  // `A` is the filter column and `a` the payload column
  auto const [filter_table, payload_table] =
    hybrid_scan(*datasource, filter, {}, false, false, stream, mr);
  CUDF_TEST_EXPECT_TABLES_EQUIVALENT(filter_table->view(), expected->select({1}));
  CUDF_TEST_EXPECT_TABLES_EQUIVALENT(payload_table->view(), expected->select({0}));
}

template <typename T>
struct PageFilteringWithPageIndexStats : public HybridScanFiltersTest {};

// Unsigned numeric types except booleans for columns 0 and 1 for page index stats tests
using SignedIntegralTypesNotBool =
  cudf::test::ContainedIn<cudf::test::Types<int8_t, int16_t, int32_t, int64_t>>;
using PageFilteringTestTypes =
  cudf::test::RemoveIf<SignedIntegralTypesNotBool,
                       cudf::test::Concat<cudf::test::IntegralTypesNotBool>>;

TYPED_TEST_SUITE(PageFilteringWithPageIndexStats, PageFilteringTestTypes);

TYPED_TEST(PageFilteringWithPageIndexStats, FilterPages)
{
  using T = TypeParam;

  srand(31337);

  // A table concatenated multiple times by itself with result in a parquet file with a row group
  // per concatenation with multiple pages per row group. Since all row groups will be identical, we
  // can only prune pages based on page index stats
  auto constexpr num_concat = 2;
  auto const& file_buffer   = std::get<1>(create_parquet_with_stats<T, num_concat, false>());

  // Input datasource
  auto const datasource = cudf::io::datasource::create(cudf::host_span<std::byte const>(
    reinterpret_cast<std::byte const*>(file_buffer.data()), file_buffer.size()));

  // Fetch footer and page index bytes from the buffer.
  auto const footer_buffer = cudf::io::parquet::fetch_footer_to_host(*datasource);

  // Create hybrid scan reader with footer bytes
  auto options = cudf::io::parquet_reader_options::builder().build();
  auto const reader =
    std::make_unique<cudf::io::parquet::experimental::hybrid_scan_reader>(*footer_buffer, options);

  // Get all row groups from the reader
  auto input_row_group_indices = reader->all_row_groups(options);

  auto stream = cudf::get_default_stream();
  auto mr     = cudf::get_current_device_resource_ref();

  // Helper function to test data page filteration using page index stats
  auto const test_filter_data_pages_with_stats = [&](
                                                   cudf::ast::operation const& filter_expression,
                                                   cudf::size_type const expected_surviving_rows) {
    // Set the filter expression and reset column selection
    options.set_filter(filter_expression);
    reader->reset_column_selection();

    // Filter the data pages with page index stats
    auto const row_mask =
      reader->build_row_mask_with_page_index_stats(input_row_group_indices, options, stream, mr);

    auto const expected_num_rows = reader->total_rows_in_row_groups(input_row_group_indices);
    EXPECT_EQ(row_mask->type().id(), cudf::type_id::BOOL8);
    EXPECT_EQ(row_mask->size(), expected_num_rows);
    EXPECT_EQ(row_mask->null_count(), 0);

    // Copy the row mask to the host and count the number of surviving rows
    auto const host_row_mask = cudf::detail::make_host_vector<bool>(
      cudf::device_span<bool const>(row_mask->view().data<bool>(),
                                    static_cast<size_t>(row_mask->view().size())),
      stream);
    EXPECT_EQ(std::count(host_row_mask.begin(), host_row_mask.end(), true),
              expected_surviving_rows);
  };

  // Calling `test_filter_data_pages_with_stats` before setting up the page index should raise an
  // error
  {
    auto literal_value     = cudf::numeric_scalar<T>(T{100}, true, stream);
    auto const literal     = cudf::ast::literal(literal_value);
    auto const col_ref     = cudf::ast::column_name_reference("col0");
    auto filter_expression = cudf::ast::operation(cudf::ast::ast_operator::LESS, col_ref, literal);
    EXPECT_THROW(test_filter_data_pages_with_stats(filter_expression, 0), std::runtime_error);
  }

  // Set up the page index
  auto const page_index_byte_range = reader->page_index_byte_range();
  auto const page_index_buffer =
    cudf::io::parquet::fetch_page_index_to_host(*datasource, page_index_byte_range);
  reader->setup_page_index(cudf::host_span<uint8_t const>{
    static_cast<uint8_t const*>(page_index_buffer->data()), page_index_buffer->size()});

  // Filtering AST - table[0] < 100
  {
    auto literal_value = cudf::numeric_scalar<T>(T{100}, true, stream);
    auto const literal = cudf::ast::literal(literal_value);
    auto const col_ref = cudf::ast::column_name_reference("col0");
    auto filter_expression =
      cudf::ast::operation(cudf::ast::ast_operator::GREATER, literal, col_ref);
    // Half the pages (unsigned) or 3/4th the pages (signed) should be filtered out by the page
    // index filter
    auto constexpr expected_surviving_rows =
      (num_concat * num_ordered_rows) / (cuda::std::is_signed_v<T> ? 4 : 2);
    test_filter_data_pages_with_stats(filter_expression, expected_surviving_rows);
  }

  // Filtering AST - table[2] >= 10000
  {
    auto literal_value = cudf::string_scalar("000010000", true, stream);
    auto literal       = cudf::ast::literal(literal_value);
    auto col_ref       = cudf::ast::column_name_reference("col2");
    auto filter_expression =
      cudf::ast::operation(cudf::ast::ast_operator::GREATER_EQUAL, col_ref, literal);
    // Half the pages (unsigned) or 3/4th the pages (signed) should be filtered out by the page
    // index filter
    auto constexpr expected_surviving_rows =
      (num_concat * num_ordered_rows) / (cuda::std::is_signed_v<T> ? 4 : 2);
    test_filter_data_pages_with_stats(filter_expression, expected_surviving_rows);
  }

  // Filtering AST - table[0] < 50 AND table[2] < "000010000"
  {
    auto literal_value1 = cudf::numeric_scalar<T>(T{50}, true, stream);
    auto const literal1 = cudf::ast::literal(literal_value1);
    auto const col_ref1 = cudf::ast::column_name_reference("col0");
    auto filter_expression1 =
      cudf::ast::operation(cudf::ast::ast_operator::LESS, col_ref1, literal1);

    auto literal_value2 = cudf::string_scalar("000010000", true, stream);
    auto literal2       = cudf::ast::literal(literal_value2);
    auto col_ref2       = cudf::ast::column_name_reference("col2");
    auto filter_expression2 =
      cudf::ast::operation(cudf::ast::ast_operator::LESS, col_ref2, literal2);

    auto filter_expression = cudf::ast::operation(
      cudf::ast::ast_operator::LOGICAL_AND, filter_expression1, filter_expression2);
    // Only one page per num_concat per filter column should survive
    auto constexpr expected_surviving_rows = num_concat * page_size_for_ordered_tests;
    test_filter_data_pages_with_stats(filter_expression, expected_surviving_rows);
  }

  // Filtering AST - table[0] > 150 OR table[2] < "000005000"
  {
    auto literal_value1 = cudf::numeric_scalar<T>(T{150}, true, stream);
    auto const literal1 = cudf::ast::literal(literal_value1);
    auto const col_ref1 = cudf::ast::column_name_reference("col0");
    auto filter_expression1 =
      cudf::ast::operation(cudf::ast::ast_operator::GREATER, col_ref1, literal1);

    auto literal_value2 = cudf::string_scalar("000005000", true, stream);
    auto literal2       = cudf::ast::literal(literal_value2);
    auto col_ref2       = cudf::ast::column_name_reference("col2");
    auto filter_expression2 =
      cudf::ast::operation(cudf::ast::ast_operator::LESS, col_ref2, literal2);

    auto filter_expression = cudf::ast::operation(
      cudf::ast::ast_operator::LOGICAL_OR, filter_expression1, filter_expression2);
    // Two pages (3rd and 0th from respective conditions) per num_concat per filter column should
    // survive
    auto constexpr expected_surviving_rows = 2 * num_concat * page_size_for_ordered_tests;
    test_filter_data_pages_with_stats(filter_expression, expected_surviving_rows);
  }

  // Filtering AST - table[0] > 150 OR table[0] < table[1]. Page statistics cannot evaluate
  // table[0] < table[1] so the filter cannot prune anything
  {
    auto literal_value  = cudf::numeric_scalar<T>(T{150}, true, stream);
    auto const literal  = cudf::ast::literal(literal_value);
    auto const col_ref0 = cudf::ast::column_name_reference("col0");
    auto const col_ref1 = cudf::ast::column_name_reference("col1");
    auto filter_expression0 =
      cudf::ast::operation(cudf::ast::ast_operator::GREATER, col_ref0, literal);
    auto filter_expression1 =
      cudf::ast::operation(cudf::ast::ast_operator::LESS, col_ref0, col_ref1);

    auto filter_expression = cudf::ast::operation(
      cudf::ast::ast_operator::LOGICAL_OR, filter_expression0, filter_expression1);
    auto constexpr expected_surviving_rows = num_concat * num_ordered_rows;
    test_filter_data_pages_with_stats(filter_expression, expected_surviving_rows);
  }
}

TEST_F(HybridScanFiltersTest, FilterNestedNulls)
{
  using cudf::ast::ast_operator;
  using cudf::ast::column_name_reference;
  using cudf::ast::operation;
  using cudf::test::fixed_width_column_wrapper;

  auto child = fixed_width_column_wrapper<int32_t>{{1, 2, 3, 4}, {true, false, true, true}};
  auto const validity  = std::array{false, true, false, true};
  auto const structure = cudf::test::structs_column_wrapper{{child}, validity.begin()};
  auto const list  = cudf::test::lists_column_wrapper<int32_t>{{{}, {}, {}, {4}}, validity.begin()};
  auto const input = cudf::table_view{{structure, list}};
  auto metadata    = cudf::io::table_input_metadata{input};
  metadata.column_metadata[0].set_name("structure");
  metadata.column_metadata[1].set_name("list");

  std::vector<char> buffer;
  auto const writer_options =
    cudf::io::chunked_parquet_writer_options::builder(cudf::io::sink_info{&buffer})
      .metadata(std::move(metadata))
      .stats_level(cudf::io::statistics_freq::STATISTICS_PAGE)
      .build();
  cudf::io::chunked_parquet_writer writer(writer_options);
  for (auto const& row_group : cudf::slice(input, {0, 2, 2, 4})) {
    writer.write(row_group);
  }
  writer.close();
  auto const datasource = cudf::io::datasource::create(cudf::host_span<std::byte const>{
    reinterpret_cast<std::byte const*>(buffer.data()), buffer.size()});
  auto const footer     = cudf::io::parquet::fetch_footer_to_host(*datasource);
  auto const stream     = cudf::get_default_stream();
  auto const mr         = cudf::get_current_device_resource_ref();

  auto const all_rows      = fixed_width_column_wrapper<bool>{true, true, true, true};
  auto const expected_null = fixed_width_column_wrapper<bool>{true, false, true, false};
  for (auto const* name : {"structure", "list"}) {
    SCOPED_TRACE(name);
    auto const ref        = column_name_reference{name};
    auto const filter     = operation{ast_operator::IS_NULL, ref};
    auto const options    = cudf::io::parquet_reader_options::builder().filter(filter).build();
    auto reader           = cudf::io::parquet::experimental::hybrid_scan_reader{*footer, options};
    auto const all_groups = reader.all_row_groups(options);
    auto const row_groups = reader.filter_row_groups_with_stats(all_groups, options, stream);
    ASSERT_EQ(row_groups, all_groups);

    auto const page_index =
      cudf::io::parquet::fetch_page_index_to_host(*datasource, reader.page_index_byte_range());
    reader.setup_page_index(*page_index);
    auto row_mask = reader.build_row_mask_with_page_index_stats(row_groups, options, stream, mr);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(all_rows, row_mask->view());

    auto const byte_ranges = reader.filter_column_chunks_byte_ranges(row_groups, options);
    auto [buffers, column_data, read_tasks] = cudf::io::parquet::fetch_byte_ranges_to_device_async(
      *datasource, byte_ranges, cudf::io::parquet::io_submission_policy::SERIALIZE, stream, mr);
    read_tasks.get();
    auto row_mask_view = row_mask->mutable_view();
    auto const result =
      reader.materialize_filter_columns(row_groups,
                                        column_data,
                                        row_mask_view,
                                        cudf::io::parquet::experimental::use_data_page_mask::YES,
                                        options,
                                        stream,
                                        mr);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected_null, row_mask_view);
    EXPECT_EQ(result.tbl->num_rows(), 2);
  }
}

TEST_F(HybridScanFiltersTest, IncompletePageStats)
{
  auto const input = cudf::test::fixed_width_column_wrapper<double>{
    {3.0, 0.0, 1.0, 0.0, 2.0, 0.0}, {true, false, true, false, true, false}};
  auto const payload = cudf::test::fixed_width_column_wrapper<int32_t>{10, 20, 30, 40, 50, 60};
  auto const table   = cudf::table_view{{input, payload}};
  auto buffer        = std::vector<char>{};

  auto metadata = cudf::io::table_input_metadata{table};
  metadata.column_metadata[0].set_name("col");
  metadata.column_metadata[1].set_name("payload");
  auto writer_options =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{&buffer}, table)
      .metadata(std::move(metadata))
      .stats_level(cudf::io::statistics_freq::STATISTICS_COLUMN)
      .build();
  cudf::io::write_parquet(writer_options);

  auto column_ref = cudf::ast::column_name_reference{"col"};
  auto filter     = cudf::ast::operation{cudf::ast::ast_operator::IS_NULL, column_ref};
  auto options    = cudf::io::parquet_reader_options::builder().filter(filter).build();

  auto datasource = cudf::io::datasource::create(cudf::host_span<std::byte const>{
    reinterpret_cast<std::byte const*>(buffer.data()), buffer.size()});
  auto footer     = cudf::io::parquet::fetch_footer_to_host(*datasource);
  auto reader     = cudf::io::parquet::experimental::hybrid_scan_reader{*footer, options};

  auto page_index =
    cudf::io::parquet::fetch_page_index_to_host(*datasource, reader.page_index_byte_range());
  reader.setup_page_index(*page_index);

  auto const stream     = cudf::get_default_stream();
  auto const mr         = cudf::get_current_device_resource_ref();
  auto const row_groups = reader.all_row_groups(options);
  auto row_mask = reader.build_row_mask_with_page_index_stats(row_groups, options, stream, mr);

  ASSERT_EQ(row_mask->size(), table.num_rows());
  ASSERT_EQ(row_mask->null_count(), 0);

  auto const byte_ranges = reader.filter_column_chunks_byte_ranges(row_groups, options);
  auto [column_buffers, column_data, read_tasks] =
    cudf::io::parquet::fetch_byte_ranges_to_device_async(
      *datasource, byte_ranges, cudf::io::parquet::io_submission_policy::SERIALIZE, stream, mr);
  read_tasks.get();

  // Input row mask excludes row 1 (false) and row 3 (null) out of the rows passing the filter
  auto input_row_mask = cudf::test::fixed_width_column_wrapper<bool>{
    {true, false, true, true, true, true}, {true, true, true, false, true, true}};
  auto row_mask_view = static_cast<cudf::mutable_column_view>(input_row_mask);
  auto result =
    reader.materialize_filter_columns(row_groups,
                                      column_data,
                                      row_mask_view,
                                      cudf::io::parquet::experimental::use_data_page_mask::YES,
                                      options,
                                      stream,
                                      mr);

  auto const expected = cudf::test::fixed_width_column_wrapper<double>{{0.0}, {false}};
  CUDF_TEST_EXPECT_TABLES_EQUAL(cudf::table_view{{expected}}, result.tbl->view());

  auto const expected_row_mask =
    cudf::test::fixed_width_column_wrapper<bool>{false, false, false, false, false, true};
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(expected_row_mask, row_mask_view);
  EXPECT_EQ(row_mask_view.null_count(), 0);

  // Payload columns select the same rows as the filter columns
  auto const payload_ranges = reader.payload_column_chunks_byte_ranges(row_groups, options);
  auto [payload_buffers, payload_data, payload_tasks] =
    cudf::io::parquet::fetch_byte_ranges_to_device_async(
      *datasource, payload_ranges, cudf::io::parquet::io_submission_policy::SERIALIZE, stream, mr);
  payload_tasks.get();

  auto payload_result =
    reader.materialize_payload_columns(row_groups,
                                       payload_data,
                                       row_mask_view,
                                       cudf::io::parquet::experimental::use_data_page_mask::YES,
                                       options,
                                       stream,
                                       mr);

  auto const expected_payload = cudf::test::fixed_width_column_wrapper<int32_t>{60};
  CUDF_TEST_EXPECT_TABLES_EQUAL(cudf::table_view{{expected_payload}}, payload_result.tbl->view());
}

TEST_F(HybridScanFiltersTest, FilteringWithTruncatedStats)
{
  // Long strings with two rows per page and four per row group. The second row group's last page
  // max ("\x7f"s) cannot be truncated to a valid upper bound, so the column index keeps it in full
  // if it fits `statistics_truncate_length`, else is omitted for the chunk.
  auto strings = std::vector<std::string>{};
  for (auto const c : {'a', 'b', 'c', 'd', 'e', 'f', '\x7f', '\x7f'}) {
    strings.emplace_back(100, c);
  }
  auto const input = cudf::test::strings_column_wrapper(strings.begin(), strings.end());
  auto const table = cudf::table_view{{input}};

  auto literal_value = cudf::string_scalar(strings[2]);
  auto literal       = cudf::ast::literal(literal_value);
  auto column_ref    = cudf::ast::column_name_reference{"col"};
  auto filter        = cudf::ast::operation{cudf::ast::ast_operator::EQUAL, column_ref, literal};
  auto options       = cudf::io::parquet_reader_options::builder().filter(filter).build();
  auto const stream  = cudf::get_default_stream();

  for (auto const stats_length : {64, 0}) {
    SCOPED_TRACE("stats_length=" + std::to_string(stats_length));
    auto buffer   = std::vector<char>{};
    auto metadata = cudf::io::table_input_metadata{table};
    metadata.column_metadata[0].set_name("col");
    cudf::io::write_parquet(
      cudf::io::parquet_writer_options::builder(cudf::io::sink_info{&buffer}, table)
        .metadata(std::move(metadata))
        .stats_level(cudf::io::statistics_freq::STATISTICS_COLUMN)
        .statistics_truncate_length(stats_length)
        .row_group_size_rows(4)
        .max_page_size_rows(2)
        .max_page_fragment_size(2)
        .build());

    auto datasource = cudf::io::datasource::create(cudf::host_span<std::byte const>{
      reinterpret_cast<std::byte const*>(buffer.data()), buffer.size()});
    auto footer     = cudf::io::parquet::fetch_footer_to_host(*datasource);
    auto reader     = cudf::io::parquet::experimental::hybrid_scan_reader{*footer, options};
    auto page_index =
      cudf::io::parquet::fetch_page_index_to_host(*datasource, reader.page_index_byte_range());
    reader.setup_page_index(*page_index);
    auto const all_row_groups = reader.all_row_groups(options);

    // Only the first row group survives filtering with the chunk statistics
    EXPECT_EQ(reader.filter_row_groups_with_stats(all_row_groups, options, stream),
              std::vector<cudf::size_type>{0});

    // Starting from all row groups, the first page ("a", "b") is pruned, and the second row
    // group's pages only if it has a column index
    auto const row_mask = reader.build_row_mask_with_page_index_stats(
      all_row_groups, options, stream, cudf::get_current_device_resource_ref());
    auto const has_column_index = stats_length == 0;
    auto const expected         = cudf::test::fixed_width_column_wrapper<bool>{false,
                                                                               false,
                                                                               true,
                                                                               true,
                                                                               not has_column_index,
                                                                               not has_column_index,
                                                                               not has_column_index,
                                                                               not has_column_index};
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(expected, row_mask->view());
  }
}

TEST_F(HybridScanFiltersTest, OffsetIndexOnlyDataPageMask)
{
  using T                                  = uint32_t;
  auto constexpr num_concat                = 2;
  auto const& [written_table, file_buffer] = create_parquet_with_stats<T, num_concat, false>();

  auto const datasource    = cudf::io::datasource::create(cudf::host_span<std::byte const>(
    reinterpret_cast<std::byte const*>(file_buffer.data()), file_buffer.size()));
  auto const footer_buffer = cudf::io::parquet::fetch_footer_to_host(*datasource);
  auto options             = cudf::io::parquet_reader_options::builder().build();
  auto reader = cudf::io::parquet::experimental::hybrid_scan_reader(*footer_buffer, options);

  auto const page_index_buffer =
    cudf::io::parquet::fetch_page_index_to_host(*datasource, reader.page_index_byte_range());
  reader.setup_page_index(*page_index_buffer);

  auto metadata = *reader.parquet_metadata();
  for (auto& row_group : metadata.row_groups) {
    for (auto& column : row_group.columns) {
      column.column_index.reset();
    }
  }

  auto offset_only_reader = cudf::io::parquet::experimental::hybrid_scan_reader(metadata, options);
  auto const selected_row_groups = offset_only_reader.all_row_groups(options);
  auto const total_rows          = offset_only_reader.total_rows_in_row_groups(selected_row_groups);

  auto row_mask_values = cudf::detail::make_counting_transform_iterator(
    0, [total_rows](auto const row) { return std::cmp_greater_equal(row, total_rows / 2); });
  auto row_mask =
    cudf::test::fixed_width_column_wrapper<bool>(row_mask_values, row_mask_values + total_rows);
  auto const row_mask_view = static_cast<cudf::column_view>(row_mask);
  auto const stream        = cudf::get_default_stream();
  auto const mr            = cudf::get_current_device_resource_ref();
  auto const byte_ranges =
    offset_only_reader.payload_column_chunks_byte_ranges(selected_row_groups, options);
  auto [column_buffers, column_data, read_tasks] =
    cudf::io::parquet::fetch_byte_ranges_to_device_async(
      *datasource, byte_ranges, cudf::io::parquet::io_submission_policy::SERIALIZE, stream, mr);
  read_tasks.get();

  // Materialization maps the row mask to pages using only offset index, then applies the row mask.
  auto const result = offset_only_reader.materialize_payload_columns(
    selected_row_groups,
    column_data,
    row_mask_view,
    cudf::io::parquet::experimental::use_data_page_mask::YES,
    options,
    stream,
    mr);
  auto const expected =
    cudf::apply_retention_mask(written_table->view(), row_mask_view, stream, mr);
  CUDF_TEST_EXPECT_TABLES_EQUIVALENT(expected->view(), result.tbl->view());

  // Without an offset index, data-page pruning derives page ranges from decoded page headers.
  for (auto& row_group : metadata.row_groups) {
    for (auto& column : row_group.columns) {
      column.offset_index.reset();
      ASSERT_FALSE(column.offset_index.has_value());
    }
  }
  auto no_index_reader = cudf::io::parquet::experimental::hybrid_scan_reader(metadata, options);
  auto const no_index_row_groups = no_index_reader.all_row_groups(options);
  auto const no_index_ranges =
    no_index_reader.payload_column_chunks_byte_ranges(no_index_row_groups, options);
  auto [no_index_buffers, no_index_data, no_index_tasks] =
    cudf::io::parquet::fetch_byte_ranges_to_device_async(
      *datasource, no_index_ranges, cudf::io::parquet::io_submission_policy::SERIALIZE, stream, mr);
  no_index_tasks.get();
  auto const no_index_result = no_index_reader.materialize_payload_columns(
    no_index_row_groups,
    no_index_data,
    row_mask_view,
    cudf::io::parquet::experimental::use_data_page_mask::YES,
    options,
    stream,
    mr);
  CUDF_TEST_EXPECT_TABLES_EQUIVALENT(expected->view(), no_index_result.tbl->view());
}

TEST_F(HybridScanFiltersTest, NoOffsetIndexListColumns)
{
  // List pages cannot safely be mapped to rows from page headers alone, because a leaf page may
  // begin in the middle of a list row. Verify the header-derived fallback retains correct output.
  using T = uint32_t;
  std::mt19937 gen(0xc0c0a);
  auto list_col    = make_list_str_column(gen, false, false);
  auto scalar_col  = testdata::ascending<T>();
  auto list_table  = cudf::table_view{{scalar_col, *list_col}};
  auto list_buffer = std::vector<char>{};
  auto list_writer =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{&list_buffer}, list_table)
      .row_group_size_rows(num_ordered_rows)
      .max_page_size_rows(page_size_for_ordered_tests)
      .stats_level(cudf::io::statistics_freq::STATISTICS_COLUMN)
      .build();
  cudf::io::write_parquet(list_writer);

  auto const list_datasource = cudf::io::datasource::create(cudf::host_span<std::byte const>(
    reinterpret_cast<std::byte const*>(list_buffer.data()), list_buffer.size()));
  auto const list_footer     = cudf::io::parquet::fetch_footer_to_host(*list_datasource);
  auto options               = cudf::io::parquet_reader_options::builder().build();
  auto list_reader = cudf::io::parquet::experimental::hybrid_scan_reader(*list_footer, options);
  auto const list_row_groups      = list_reader.all_row_groups(options);
  auto const list_row_mask_values = cudf::detail::make_counting_transform_iterator(
    0, [](auto const row) { return std::cmp_less(row, num_ordered_rows / 2); });
  auto list_row_mask = cudf::test::fixed_width_column_wrapper<bool>(
    list_row_mask_values, list_row_mask_values + num_ordered_rows);
  auto const list_row_mask_view = static_cast<cudf::column_view>(list_row_mask);
  auto const stream             = cudf::get_default_stream();
  auto const mr                 = cudf::get_current_device_resource_ref();
  auto const list_byte_ranges =
    list_reader.payload_column_chunks_byte_ranges(list_row_groups, options);
  auto [list_buffers, list_data, list_tasks] = cudf::io::parquet::fetch_byte_ranges_to_device_async(
    *list_datasource,
    list_byte_ranges,
    cudf::io::parquet::io_submission_policy::SERIALIZE,
    stream,
    mr);
  list_tasks.get();

  auto const list_result = list_reader.materialize_payload_columns(
    list_row_groups,
    list_data,
    list_row_mask_view,
    cudf::io::parquet::experimental::use_data_page_mask::YES,
    options,
    stream,
    mr);
  auto const list_expected = cudf::apply_retention_mask(list_table, list_row_mask_view, stream, mr);
  CUDF_TEST_EXPECT_TABLES_EQUIVALENT(list_expected->view(), list_result.tbl->view());
}

template <typename T>
struct TimestampPageFiltering : public HybridScanFiltersTest {};

using MismatchedTimestampTypes = cudf::test::Types<cudf::timestamp_us, cudf::timestamp_ns>;
TYPED_TEST_SUITE(TimestampPageFiltering, MismatchedTimestampTypes);

TYPED_TEST(TimestampPageFiltering, MismatchedPrecisions)
{
  using NativeTimestamp = cudf::timestamp_ms;
  using NativeDuration  = typename NativeTimestamp::duration;
  using NativeRep       = typename NativeDuration::rep;

  using TargetTimestamp = TypeParam;
  using TargetDuration  = typename TargetTimestamp::duration;

  srand(31337);

  // Concatenate the table twice so we get multiple row groups with identical data. This forces
  // pruning to happen at the page level rather than at the row-group level.
  auto constexpr num_concat = 2;
  auto const& file_buffer   = std::get<1>(create_parquet_with_stats<NativeTimestamp, num_concat>());

  auto const datasource = cudf::io::datasource::create(cudf::host_span<std::byte const>(
    reinterpret_cast<std::byte const*>(file_buffer.data()), file_buffer.size()));

  auto const footer_buffer = cudf::io::parquet::fetch_footer_to_host(*datasource);

  auto options = cudf::io::parquet_reader_options::builder()
                   .timestamp_type(cudf::data_type{cudf::type_to_id<TargetTimestamp>()})
                   .build();

  auto const reader =
    std::make_unique<cudf::io::parquet::experimental::hybrid_scan_reader>(*footer_buffer, options);

  auto stream = cudf::get_default_stream();
  auto mr     = cudf::get_current_device_resource_ref();

  // Set up the page index before running any page-level filtering.
  auto const page_index_byte_range = reader->page_index_byte_range();
  auto const page_index_buffer =
    cudf::io::parquet::fetch_page_index_to_host(*datasource, page_index_byte_range);
  reader->setup_page_index(cudf::host_span<uint8_t const>{
    static_cast<uint8_t const*>(page_index_buffer->data()), page_index_buffer->size()});

  auto const test_filter_data_pages_with_stats = [&](
                                                   cudf::ast::operation const& filter_expression,
                                                   cudf::size_type const expected_surviving_rows) {
    auto const input_row_group_indices = reader->all_row_groups(options);

    auto const row_mask =
      reader->build_row_mask_with_page_index_stats(input_row_group_indices, options, stream, mr);

    auto const host_row_mask = cudf::detail::make_host_vector<bool>(
      cudf::device_span<bool const>(row_mask->view().data<bool>(),
                                    static_cast<size_t>(row_mask->view().size())),
      stream);
    EXPECT_EQ(std::count(host_row_mask.begin(), host_row_mask.end(), true),
              expected_surviving_rows);
  };

  auto constexpr page_size        = page_size_for_ordered_tests;
  auto constexpr page_boundary_ms = NativeRep{2 * page_size};
  auto const threshold_output =
    cuda::std::chrono::duration_cast<TargetDuration>(NativeDuration{page_boundary_ms});

  // Only the first two pages per row group should survive (values < 10000 ms).
  auto constexpr expected_surviving_rows = num_concat * 2 * page_size;

  auto literal_value =
    cudf::timestamp_scalar<TargetTimestamp>(TargetTimestamp{threshold_output}, true, stream);
  auto const literal     = cudf::ast::literal(literal_value);
  auto const col_ref     = cudf::ast::column_name_reference("col0");
  auto filter_expression = cudf::ast::operation(cudf::ast::ast_operator::LESS, col_ref, literal);
  options.set_filter(filter_expression);
  test_filter_data_pages_with_stats(filter_expression, expected_surviving_rows);
}

TEST_F(HybridScanFiltersTest, FilterRowGroupsWithDictionary)
{
  srand(0xcafe);
  using T = uint32_t;

  // A table with several row groups each containing a single page per column. The data page and row
  // group stats are identical so only row groups can be pruned using stats
  auto constexpr num_concat = 1;
  auto const& buffer        = std::get<1>(create_parquet_with_stats<T, num_concat>());
  auto stream               = cudf::get_default_stream();
  auto mr                   = cudf::get_current_device_resource_ref();

  // Input datasource
  auto const datasource     = cudf::io::datasource::create(cudf::host_span<std::byte const>(
    reinterpret_cast<std::byte const*>(buffer.data()), buffer.size()));
  auto const datasource_ref = std::ref(*datasource);

  // Hybrid scan reader
  auto options             = cudf::io::parquet_reader_options::builder().build();
  auto const footer_buffer = cudf::io::parquet::fetch_footer_to_host(*datasource);
  auto const reader =
    std::make_unique<cudf::io::parquet::experimental::hybrid_scan_reader>(*footer_buffer, options);
  auto const page_index_byte_range = reader->page_index_byte_range();
  auto const page_index_buffer =
    cudf::io::parquet::fetch_page_index_to_host(*datasource, page_index_byte_range);
  reader->setup_page_index(*page_index_buffer);

  auto const reader_ref = std::ref(*reader);

  auto col0_ref = cudf::ast::column_name_reference("col0");
  auto col2_ref = cudf::ast::column_name_reference("col2");

  {
    // Filtering - table[0] != 1000
    auto uint_literal_value = cudf::numeric_scalar<T>(1000, true, stream);
    auto uint_literal       = cudf::ast::literal(uint_literal_value);
    auto filter_expression =
      cudf::ast::operation(cudf::ast::ast_operator::NOT_EQUAL, col0_ref, uint_literal);
    constexpr size_t expected_row_groups = 4;
    auto const options =
      cudf::io::parquet_reader_options::builder().filter(filter_expression).build();
    EXPECT_EQ(
      filter_row_groups_with_dictionaries(datasource_ref, reader_ref, options, stream, mr).size(),
      expected_row_groups);
  }

  {
    // Filtering - table[0] == 1000
    auto uint_literal_value = cudf::numeric_scalar<T>(1000, true, stream);
    auto uint_literal       = cudf::ast::literal(uint_literal_value);
    auto filter_expression =
      cudf::ast::operation(cudf::ast::ast_operator::EQUAL, uint_literal, col0_ref);
    constexpr size_t expected_row_groups = 0;
    auto const options =
      cudf::io::parquet_reader_options::builder().filter(filter_expression).build();
    EXPECT_EQ(
      filter_row_groups_with_dictionaries(datasource_ref, reader_ref, options, stream, mr).size(),
      expected_row_groups);
  }

  {
    // Filtering - table[2] != 0100
    auto str_literal_value = cudf::string_scalar("0100", true, stream);  // in all row groups
    auto str_literal       = cudf::ast::literal(str_literal_value);
    auto filter_expression =
      cudf::ast::operation(cudf::ast::ast_operator::NOT_EQUAL, col2_ref, str_literal);

    constexpr size_t expected_row_groups = 0;
    auto const options =
      cudf::io::parquet_reader_options::builder().filter(filter_expression).build();
    EXPECT_EQ(
      filter_row_groups_with_dictionaries(datasource_ref, reader_ref, options, stream, mr).size(),
      expected_row_groups);
  }

  {
    // Filtering - table[2] == 0100
    auto str_literal_value = cudf::string_scalar("0100", true, stream);  // in all row groups
    auto str_literal       = cudf::ast::literal(str_literal_value);
    auto filter_expression =
      cudf::ast::operation(cudf::ast::ast_operator::EQUAL, col2_ref, str_literal);

    constexpr size_t expected_row_groups = 4;
    auto const options =
      cudf::io::parquet_reader_options::builder().filter(filter_expression).build();
    EXPECT_EQ(
      filter_row_groups_with_dictionaries(datasource_ref, reader_ref, options, stream, mr).size(),
      expected_row_groups);
  }

  {
    // Filtering - table[0] != 50 AND table[2] == 0100
    auto uint_literal_value = cudf::numeric_scalar<T>(50, true, stream);
    auto uint_literal       = cudf::ast::literal(uint_literal_value);
    auto uint_filter_expression =
      cudf::ast::operation(cudf::ast::ast_operator::NOT_EQUAL, col0_ref, uint_literal);

    auto str_literal_value = cudf::string_scalar("0100", true, stream);
    auto str_literal       = cudf::ast::literal(str_literal_value);
    auto str_filter_expression =
      cudf::ast::operation(cudf::ast::ast_operator::EQUAL, col2_ref, str_literal);
    auto filter_expression = cudf::ast::operation(
      cudf::ast::ast_operator::LOGICAL_AND, uint_filter_expression, str_filter_expression);

    constexpr size_t expected_row_groups = 4;
    auto const options =
      cudf::io::parquet_reader_options::builder().filter(filter_expression).build();
    EXPECT_EQ(
      filter_row_groups_with_dictionaries(datasource_ref, reader_ref, options, stream, mr).size(),
      expected_row_groups);
  }

  {
    // Filtering -  table[0] != 50 and table[0] != 100
    auto uint_literal_value  = cudf::numeric_scalar<T>(50, true, stream);
    auto uint_literal_value2 = cudf::numeric_scalar<T>(100, true, stream);
    auto uint_literal        = cudf::ast::literal(uint_literal_value);
    auto uint_literal2       = cudf::ast::literal(uint_literal_value2);
    auto uint_filter_expression =
      cudf::ast::operation(cudf::ast::ast_operator::NOT_EQUAL, col0_ref, uint_literal);
    auto uint_filter_expression2 =
      cudf::ast::operation(cudf::ast::ast_operator::NOT_EQUAL, col0_ref, uint_literal2);
    auto filter_expression = cudf::ast::operation(
      cudf::ast::ast_operator::LOGICAL_AND, uint_filter_expression, uint_filter_expression2);

    constexpr size_t expected_row_groups = 4;
    auto const options =
      cudf::io::parquet_reader_options::builder().filter(filter_expression).build();
    EXPECT_EQ(
      filter_row_groups_with_dictionaries(datasource_ref, reader_ref, options, stream, mr).size(),
      expected_row_groups);
  }

  {
    // Filtering - table[0] != 50 and table[0] == 50, reusing the same literal expression
    auto uint_literal_value = cudf::numeric_scalar<T>(50, true, stream);
    auto uint_literal       = cudf::ast::literal(uint_literal_value);
    auto uint_filter_expression =
      cudf::ast::operation(cudf::ast::ast_operator::NOT_EQUAL, col0_ref, uint_literal);
    auto uint_filter_expression2 =
      cudf::ast::operation(cudf::ast::ast_operator::EQUAL, col0_ref, uint_literal);
    auto filter_expression = cudf::ast::operation(
      cudf::ast::ast_operator::LOGICAL_AND, uint_filter_expression, uint_filter_expression2);

    constexpr size_t expected_row_groups = 1;
    auto const options =
      cudf::io::parquet_reader_options::builder().filter(filter_expression).build();
    EXPECT_EQ(
      filter_row_groups_with_dictionaries(datasource_ref, reader_ref, options, stream, mr).size(),
      expected_row_groups);
  }

  {
    // Filtering - table[2] != 0100 or table[2] != 0101
    auto str_literal_value  = cudf::string_scalar("0100", true, stream);  // in all row groups
    auto str_literal_value2 = cudf::string_scalar("0101", true, stream);  // in no row group
    auto str_literal        = cudf::ast::literal(str_literal_value);
    auto str_literal2       = cudf::ast::literal(str_literal_value2);
    auto str_filter_expression =
      cudf::ast::operation(cudf::ast::ast_operator::NOT_EQUAL, col2_ref, str_literal);
    auto str_filter_expression2 =
      cudf::ast::operation(cudf::ast::ast_operator::NOT_EQUAL, col2_ref, str_literal2);
    auto filter_expression = cudf::ast::operation(
      cudf::ast::ast_operator::LOGICAL_OR, str_filter_expression, str_filter_expression2);

    constexpr size_t expected_row_groups = 4;
    auto const options =
      cudf::io::parquet_reader_options::builder().filter(filter_expression).build();
    EXPECT_EQ(
      filter_row_groups_with_dictionaries(datasource_ref, reader_ref, options, stream, mr).size(),
      expected_row_groups);
  }

  {
    // Filtering - table[0] != 50 or table[2] != 0100
    auto uint_literal_value = cudf::numeric_scalar<T>(50, true, stream);
    auto uint_literal       = cudf::ast::literal(uint_literal_value);
    auto uint_filter_expression =
      cudf::ast::operation(cudf::ast::ast_operator::NOT_EQUAL, col0_ref, uint_literal);

    auto str_literal_value = cudf::string_scalar("0100", true, stream);
    auto str_literal       = cudf::ast::literal(str_literal_value);
    auto str_filter_expression =
      cudf::ast::operation(cudf::ast::ast_operator::NOT_EQUAL, col2_ref, str_literal);
    auto filter_expression = cudf::ast::operation(
      cudf::ast::ast_operator::LOGICAL_OR, uint_filter_expression, str_filter_expression);

    constexpr size_t expected_row_groups = 4;
    auto const options =
      cudf::io::parquet_reader_options::builder().filter(filter_expression).build();
    EXPECT_EQ(
      filter_row_groups_with_dictionaries(datasource_ref, reader_ref, options, stream, mr).size(),
      expected_row_groups);
  }

  {
    // Filtering - table[0] == 1000 or table[0] < 100. Dictionaries cannot evaluate table[0] < 100
    // so the filter cannot prune anything.
    auto uint_literal_value  = cudf::numeric_scalar<T>(1000, true, stream);
    auto uint_literal_value2 = cudf::numeric_scalar<T>(100, true, stream);
    auto uint_literal        = cudf::ast::literal(uint_literal_value);
    auto uint_literal2       = cudf::ast::literal(uint_literal_value2);
    auto uint_filter_expression =
      cudf::ast::operation(cudf::ast::ast_operator::EQUAL, col0_ref, uint_literal);
    auto uint_filter_expression2 =
      cudf::ast::operation(cudf::ast::ast_operator::LESS, col0_ref, uint_literal2);
    auto filter_expression = cudf::ast::operation(
      cudf::ast::ast_operator::LOGICAL_OR, uint_filter_expression, uint_filter_expression2);

    auto options = cudf::io::parquet_reader_options::builder().filter(filter_expression).build();
    reader->reset_column_selection();
    EXPECT_TRUE(
      reader->dictionary_pages_byte_ranges(reader->all_row_groups(options), options).empty());

    constexpr size_t expected_row_groups = 4;
    EXPECT_EQ(
      filter_row_groups_with_dictionaries(datasource_ref, reader_ref, options, stream, mr).size(),
      expected_row_groups);

    // AND'ing a `table[2] == "9999"` to the filter must only fetch col2's dictionaries.
    auto str_value   = cudf::string_scalar("9999", true, stream);
    auto str_literal = cudf::ast::literal(str_value);
    auto str_filter  = cudf::ast::operation(cudf::ast::ast_operator::EQUAL, col2_ref, str_literal);

    options.set_filter(str_filter);
    reader->reset_column_selection();
    auto const expected_ranges =
      reader->dictionary_pages_byte_ranges(reader->all_row_groups(options), options);
    ASSERT_FALSE(expected_ranges.empty());

    auto conjunction =
      cudf::ast::operation(cudf::ast::ast_operator::LOGICAL_AND, filter_expression, str_filter);
    options.set_filter(conjunction);

    reader->reset_column_selection();
    auto const dict_ranges =
      reader->dictionary_pages_byte_ranges(reader->all_row_groups(options), options);

    ASSERT_EQ(dict_ranges.size(), expected_ranges.size());
    EXPECT_TRUE(std::equal(dict_ranges.begin(),
                           dict_ranges.end(),
                           expected_ranges.begin(),
                           expected_ranges.end(),
                           [](auto const& lhs, auto const& rhs) {
                             return lhs.offset() == rhs.offset() and lhs.size() == rhs.size();
                           }));
    EXPECT_TRUE(
      filter_row_groups_with_dictionaries(datasource_ref, reader_ref, options, stream, mr).empty());
  }

  {
    // Filtering - table[0] == 1000. The collector must report byte ranges to be fetched
    auto uint_literal_value = cudf::numeric_scalar<T>(1000, true, stream);
    auto uint_literal       = cudf::ast::literal(uint_literal_value);
    auto filter_expression =
      cudf::ast::operation(cudf::ast::ast_operator::EQUAL, col0_ref, uint_literal);
    auto const options =
      cudf::io::parquet_reader_options::builder().filter(filter_expression).build();

    reader->reset_column_selection();
    EXPECT_FALSE(
      reader->dictionary_pages_byte_ranges(reader->all_row_groups(options), options).empty());
  }

  {
    // Filtering - table[0] != 50 and table[2] != 0100
    auto uint_literal_value = cudf::numeric_scalar<T>(50, true, stream);
    auto uint_literal       = cudf::ast::literal(uint_literal_value);
    auto uint_filter_expression =
      cudf::ast::operation(cudf::ast::ast_operator::NOT_EQUAL, col0_ref, uint_literal);

    auto str_literal_value = cudf::string_scalar("0100", true, stream);
    auto str_literal       = cudf::ast::literal(str_literal_value);
    auto str_filter_expression =
      cudf::ast::operation(cudf::ast::ast_operator::NOT_EQUAL, col2_ref, str_literal);
    auto filter_expression = cudf::ast::operation(
      cudf::ast::ast_operator::LOGICAL_AND, uint_filter_expression, str_filter_expression);

    constexpr size_t expected_row_groups = 0;
    auto const options =
      cudf::io::parquet_reader_options::builder().filter(filter_expression).build();
    EXPECT_EQ(
      filter_row_groups_with_dictionaries(datasource_ref, reader_ref, options, stream, mr).size(),
      expected_row_groups);

    reader->reset_column_selection();
    EXPECT_FALSE(
      reader->dictionary_pages_byte_ranges(reader->all_row_groups(options), options).empty());
  }

  {
    // Filtering - table[0] == 50 or table[0] == 100 or table[0] == 150
    auto uint_literal_value  = cudf::numeric_scalar<T>(50, true, stream);
    auto uint_literal_value2 = cudf::numeric_scalar<T>(100, true, stream);
    auto uint_literal_value3 = cudf::numeric_scalar<T>(150, true, stream);
    auto uint_literal        = cudf::ast::literal(uint_literal_value);
    auto uint_literal2       = cudf::ast::literal(uint_literal_value2);
    auto uint_literal3       = cudf::ast::literal(uint_literal_value3);
    auto uint_filter_expression =
      cudf::ast::operation(cudf::ast::ast_operator::EQUAL, col0_ref, uint_literal);
    auto uint_filter_expression2 =
      cudf::ast::operation(cudf::ast::ast_operator::EQUAL, col0_ref, uint_literal2);
    auto uint_filter_expression3 =
      cudf::ast::operation(cudf::ast::ast_operator::EQUAL, col0_ref, uint_literal3);
    auto composed_filter_expression = cudf::ast::operation(
      cudf::ast::ast_operator::LOGICAL_OR, uint_filter_expression, uint_filter_expression2);
    auto filter_expression = cudf::ast::operation(
      cudf::ast::ast_operator::LOGICAL_OR, composed_filter_expression, uint_filter_expression3);

    constexpr size_t expected_row_groups = 3;
    auto const options =
      cudf::io::parquet_reader_options::builder().filter(filter_expression).build();
    EXPECT_EQ(
      filter_row_groups_with_dictionaries(datasource_ref, reader_ref, options, stream, mr).size(),
      expected_row_groups);
  }

  {
    // Filtering - table[0] != 50 or table[0] != 100 or table[0] != 150
    auto uint_literal_value  = cudf::numeric_scalar<T>(50, true, stream);
    auto uint_literal_value2 = cudf::numeric_scalar<T>(100, true, stream);
    auto uint_literal_value3 = cudf::numeric_scalar<T>(150, true, stream);
    auto uint_literal        = cudf::ast::literal(uint_literal_value);
    auto uint_literal2       = cudf::ast::literal(uint_literal_value2);
    auto uint_literal3       = cudf::ast::literal(uint_literal_value3);
    auto uint_filter_expression =
      cudf::ast::operation(cudf::ast::ast_operator::NOT_EQUAL, col0_ref, uint_literal);
    auto uint_filter_expression2 =
      cudf::ast::operation(cudf::ast::ast_operator::NOT_EQUAL, col0_ref, uint_literal2);
    auto uint_filter_expression3 =
      cudf::ast::operation(cudf::ast::ast_operator::NOT_EQUAL, col0_ref, uint_literal3);
    auto composed_filter_expression = cudf::ast::operation(
      cudf::ast::ast_operator::LOGICAL_OR, uint_filter_expression, uint_filter_expression2);
    auto filter_expression = cudf::ast::operation(
      cudf::ast::ast_operator::LOGICAL_OR, composed_filter_expression, uint_filter_expression3);

    constexpr size_t expected_row_groups = 4;
    auto const options =
      cudf::io::parquet_reader_options::builder().filter(filter_expression).build();
    EXPECT_EQ(
      filter_row_groups_with_dictionaries(datasource_ref, reader_ref, options, stream, mr).size(),
      expected_row_groups);
  }

  {
    // Filtering - table[2] != 0100 and table[2] != 0101 and table[2] != 0150
    auto str_literal_value  = cudf::string_scalar("0100", true, stream);
    auto str_literal_value2 = cudf::string_scalar("0101", true, stream);
    auto str_literal_value3 = cudf::string_scalar("0150", true, stream);
    auto str_literal        = cudf::ast::literal(str_literal_value);
    auto str_literal2       = cudf::ast::literal(str_literal_value2);
    auto str_literal3       = cudf::ast::literal(str_literal_value3);
    auto str_filter_expression =
      cudf::ast::operation(cudf::ast::ast_operator::NOT_EQUAL, col2_ref, str_literal);
    auto str_filter_expression2 =
      cudf::ast::operation(cudf::ast::ast_operator::NOT_EQUAL, col2_ref, str_literal2);
    auto str_filter_expression3 =
      cudf::ast::operation(cudf::ast::ast_operator::NOT_EQUAL, col2_ref, str_literal3);
    auto composed_filter_expression = cudf::ast::operation(
      cudf::ast::ast_operator::LOGICAL_AND, str_filter_expression, str_filter_expression2);
    auto filter_expression = cudf::ast::operation(
      cudf::ast::ast_operator::LOGICAL_AND, composed_filter_expression, str_filter_expression3);

    constexpr size_t expected_row_groups = 0;
    auto const options =
      cudf::io::parquet_reader_options::builder().filter(filter_expression).build();
    EXPECT_EQ(
      filter_row_groups_with_dictionaries(datasource_ref, reader_ref, options, stream, mr).size(),
      expected_row_groups);
  }

  // Filtering - (50 == table[0]) AND (table[0] != table[2])
  {
    auto uint_literal_value = cudf::numeric_scalar<T>(50, true, stream);
    auto uint_literal       = cudf::ast::literal(uint_literal_value);
    auto lhs = cudf::ast::operation(cudf::ast::ast_operator::EQUAL, col0_ref, uint_literal);
    auto rhs = cudf::ast::operation(cudf::ast::ast_operator::NOT_EQUAL, col0_ref, col2_ref);
    auto const filter_expression =
      cudf::ast::operation(cudf::ast::ast_operator::LOGICAL_AND, lhs, rhs);
    auto const options =
      cudf::io::parquet_reader_options::builder().filter(filter_expression).build();
    auto const result =
      filter_row_groups_with_dictionaries(datasource_ref, reader_ref, options, stream, mr);
    auto const expected = std::vector<cudf::size_type>{1};
    EXPECT_EQ(result, expected);
  }

  // Filtering - NOT(table[2] == "0100")
  // Rewritten to table[2] != "0100". Every dictionary holds "0100" and nothing else, so all four
  // row groups are pruned
  {
    auto str_literal_value = cudf::string_scalar("0100", true, stream);
    auto str_literal       = cudf::ast::literal(str_literal_value);
    auto inner = cudf::ast::operation(cudf::ast::ast_operator::EQUAL, col2_ref, str_literal);
    auto const filter_expression = cudf::ast::operation(cudf::ast::ast_operator::NOT, inner);
    auto const options =
      cudf::io::parquet_reader_options::builder().filter(filter_expression).build();
    auto const result =
      filter_row_groups_with_dictionaries(datasource_ref, reader_ref, options, stream, mr);
    auto const expected = std::vector<cudf::size_type>{};
    EXPECT_EQ(result, expected);

    // `NOT(col == v)` and `col != v` are the same predicate and must prune identically
    auto const not_equal =
      cudf::ast::operation(cudf::ast::ast_operator::NOT_EQUAL, col2_ref, str_literal);
    auto const not_equal_options =
      cudf::io::parquet_reader_options::builder().filter(not_equal).build();
    EXPECT_EQ(result,
              filter_row_groups_with_dictionaries(
                datasource_ref, reader_ref, not_equal_options, stream, mr));
  }

  // Filtering - NOT(table[0] == 50)
  // Rewritten to table[0] != 50, which prunes only when 50 is the *only* dictionary value. Row
  // group 1 holds 50..99, so nothing is pruned - negating the membership result instead would prune
  // it and drop its non-50 rows
  {
    auto uint_literal_value = cudf::numeric_scalar<T>(50, true, stream);
    auto uint_literal       = cudf::ast::literal(uint_literal_value);
    auto inner = cudf::ast::operation(cudf::ast::ast_operator::EQUAL, col0_ref, uint_literal);
    auto const filter_expression = cudf::ast::operation(cudf::ast::ast_operator::NOT, inner);
    auto const options =
      cudf::io::parquet_reader_options::builder().filter(filter_expression).build();
    auto const result =
      filter_row_groups_with_dictionaries(datasource_ref, reader_ref, options, stream, mr);
    auto const expected = std::vector<cudf::size_type>{0, 1, 2, 3};
    EXPECT_EQ(result, expected);
  }

  // Filtering - NOT(table[0] != 50) AND (table[0] NULL_EQUAL 100)
  // Rewritten to (table[0] == 50) AND NULL_EQUAL(...). NULL_EQUAL has no dictionary transform and
  // relaxes, so only the equality prunes, keeping the row group whose dictionary holds 50
  {
    auto literal_50_value  = cudf::numeric_scalar<T>(50, true, stream);
    auto literal_50        = cudf::ast::literal(literal_50_value);
    auto literal_100_value = cudf::numeric_scalar<T>(100, true, stream);
    auto literal_100       = cudf::ast::literal(literal_100_value);
    auto ne_50     = cudf::ast::operation(cudf::ast::ast_operator::NOT_EQUAL, col0_ref, literal_50);
    auto not_ne_50 = cudf::ast::operation(cudf::ast::ast_operator::NOT, ne_50);
    auto null_eq_100 =
      cudf::ast::operation(cudf::ast::ast_operator::NULL_EQUAL, col0_ref, literal_100);
    auto const filter_expression =
      cudf::ast::operation(cudf::ast::ast_operator::LOGICAL_AND, not_ne_50, null_eq_100);
    auto const options =
      cudf::io::parquet_reader_options::builder().filter(filter_expression).build();
    auto const result =
      filter_row_groups_with_dictionaries(datasource_ref, reader_ref, options, stream, mr);
    auto const expected = std::vector<cudf::size_type>{1};
    EXPECT_EQ(result, expected);
  }

  // Filtering - NOT((table[0] != 50) AND (table[0] != 150))
  // De Morgan and the equality complement give (table[0] == 50) OR (table[0] == 150), keeping only
  // the row groups whose dictionaries hold 50 and 150
  {
    auto literal_50_value  = cudf::numeric_scalar<T>(50, true, stream);
    auto literal_50        = cudf::ast::literal(literal_50_value);
    auto literal_150_value = cudf::numeric_scalar<T>(150, true, stream);
    auto literal_150       = cudf::ast::literal(literal_150_value);
    auto ne_50  = cudf::ast::operation(cudf::ast::ast_operator::NOT_EQUAL, col0_ref, literal_50);
    auto ne_150 = cudf::ast::operation(cudf::ast::ast_operator::NOT_EQUAL, col0_ref, literal_150);
    auto conjunction = cudf::ast::operation(cudf::ast::ast_operator::LOGICAL_AND, ne_50, ne_150);
    auto const filter_expression = cudf::ast::operation(cudf::ast::ast_operator::NOT, conjunction);
    auto const options =
      cudf::io::parquet_reader_options::builder().filter(filter_expression).build();
    auto const result =
      filter_row_groups_with_dictionaries(datasource_ref, reader_ref, options, stream, mr);
    auto const expected = std::vector<cudf::size_type>{1, 3};
    EXPECT_EQ(result, expected);

    // The De Morgan rewrite must prune exactly like the directly spelled disjunction
    auto eq_50  = cudf::ast::operation(cudf::ast::ast_operator::EQUAL, col0_ref, literal_50);
    auto eq_150 = cudf::ast::operation(cudf::ast::ast_operator::EQUAL, col0_ref, literal_150);
    auto const disjunction =
      cudf::ast::operation(cudf::ast::ast_operator::LOGICAL_OR, eq_50, eq_150);
    auto const disjunction_options =
      cudf::io::parquet_reader_options::builder().filter(disjunction).build();
    EXPECT_EQ(result,
              filter_row_groups_with_dictionaries(
                datasource_ref, reader_ref, disjunction_options, stream, mr));
  }
}

template <typename T>
struct RowGroupFilteringWithDictTest : public HybridScanFiltersTest {};

// Booleans are not supported for dictionary based filtering
using DictionaryTestTypes =
  cudf::test::RemoveIf<cudf::test::ContainedIn<cudf::test::Types<bool>>, SupportedTestTypesAST>;

TYPED_TEST_SUITE(RowGroupFilteringWithDictTest, DictionaryTestTypes);

TYPED_TEST(RowGroupFilteringWithDictTest, FilterFewLiteralsTyped)
{
  srand(0xace);
  using T = TypeParam;

  auto constexpr num_concat          = 1;
  auto constexpr is_constant_strings = true;
  auto constexpr is_nullable         = true;

  // Specifying ZSTD compression to explicitly test decompression of dictionary pages
  auto const& buffer =
    std::get<1>(create_parquet_with_stats<T, num_concat, is_constant_strings, is_nullable>(
      100, cudf::io::compression_type::ZSTD));

  // For string tests use `col2` containing constant "0100" and for temporal and fixed-point types
  // use `col1` containing low cardinality descending values. For all other types use `col0`
  // containing ascending values.
  auto col_name = [&]() {
    if (cuda::std::is_same_v<T, cudf::string_view>) {
      return cudf::ast::column_name_reference("col2");
    } else if (cudf::is_duration<T>() or cudf::is_timestamp<T>() or cudf::is_fixed_point<T>()) {
      return cudf::ast::column_name_reference("col1");
    } else {
      return cudf::ast::column_name_reference("col0");
    }
  }();

  // Same logic as above for column reference
  auto col_ref = [&]() {
    if (cuda::std::is_same_v<T, cudf::string_view>) {
      return cudf::ast::column_reference(2);
    } else if (cudf::is_duration<T>() or cudf::is_timestamp<T>() or cudf::is_fixed_point<T>()) {
      return cudf::ast::column_reference(1);
    } else {
      return cudf::ast::column_reference(0);
    }
  }();

  auto stream = cudf::get_default_stream();
  auto mr     = cudf::get_current_device_resource_ref();

  // Input datasource
  auto const datasource     = cudf::io::datasource::create(cudf::host_span<std::byte const>(
    reinterpret_cast<std::byte const*>(buffer.data()), buffer.size()));
  auto const datasource_ref = std::ref(*datasource);

  // Hybrid scan reader
  auto options             = cudf::io::parquet_reader_options::builder().build();
  auto const footer_buffer = cudf::io::parquet::fetch_footer_to_host(*datasource);
  auto const reader =
    std::make_unique<cudf::io::parquet::experimental::hybrid_scan_reader>(*footer_buffer, options);
  auto const page_index_byte_range = reader->page_index_byte_range();
  auto const page_index_buffer =
    cudf::io::parquet::fetch_page_index_to_host(*datasource, page_index_byte_range);
  reader->setup_page_index(*page_index_buffer);

  auto const reader_ref = std::ref(*reader);

  // Filtering AST
  auto literal_value = [&]() {
    if constexpr (cudf::is_timestamp<T>()) {
      // table[1] == 100 timestamp d/s/ms/us/ns
      return cudf::timestamp_scalar<T>(T(typename T::duration(100)), true, stream);  // i (0-200)
    } else if constexpr (cudf::is_duration<T>()) {
      // table[1] == 100 d/s/ms/us/ns
      return cudf::duration_scalar<T>(T(100), true, stream);  // i (0-200)
    } else if constexpr (std::is_same_v<T, cudf::string_view>) {
      // table[2] == "0100"
      return cudf::string_scalar("0100", true, stream);  // i (0-200)
    } else if constexpr (cudf::is_fixed_point<T>()) {
      // table[1] == -25
      return cudf::fixed_point_scalar<T>(
        -25, numeric::scale_type{0}, true, stream);  // (10000 - i)/100 (100 to -99)
    } else {
      // table[0] == 0 or 100u
      return cudf::numeric_scalar<T>(
        (100 - 100 * cuda::std::is_signed_v<T>), true, stream);  // i/100 (-100-100/ 0-200)
    }
  }();

  // Filtering AST - col_ref == 100
  {
    // Expected row group indices after filtering
    auto const expected_row_groups = [&]() {
      if constexpr (cuda::std::is_same_v<T, cudf::string_view>) {
        return std::vector<cudf::size_type>{
          0, 1, 2, 3};  // Constant string value "0100" is present in all RGs
      } else if constexpr (cudf::is_chrono<T>() or cuda::std::is_signed_v<T>) {
        return std::vector<cudf::size_type>{
          1, 2};  // Descending temporal and signed value (100) is present in RGs: 1,2
      } else if constexpr (cudf::is_fixed_point<T>()) {
        return std::vector<cudf::size_type>{
          2};  // Descending fixed-point value (-25) is present in RG: 2
      } else {
        return std::vector<cudf::size_type>{2};  // Ascending value (100) is present in RG: 1
      }
    }();

    // Build the filter expression
    auto const literal = cudf::ast::literal(literal_value);
    auto const filter_expression =
      cudf::ast::operation(cudf::ast::ast_operator::EQUAL, col_ref, literal);

    // Check the results
    auto const options =
      cudf::io::parquet_reader_options::builder().filter(filter_expression).build();
    EXPECT_EQ(filter_row_groups_with_dictionaries(datasource_ref, reader_ref, options, stream, mr),
              expected_row_groups);
  }

  // Filtering AST - col_ref != 100
  {
    // Expected row group indices after filtering
    auto const expected_row_groups = [&]() {
      if constexpr (cuda::std::is_same_v<T, cudf::string_view>) {
        return std::vector<cudf::size_type>{};
      } else {
        return std::vector<cudf::size_type>{0, 1, 2, 3};
      }
    }();

    // Build the filter expression
    auto const literal = cudf::ast::literal(literal_value);
    auto const filter_expression =
      cudf::ast::operation(cudf::ast::ast_operator::NOT_EQUAL, col_name, literal);

    // Check the results
    auto const options =
      cudf::io::parquet_reader_options::builder().filter(filter_expression).build();
    EXPECT_EQ(filter_row_groups_with_dictionaries(datasource_ref, reader_ref, options, stream, mr),
              expected_row_groups);
  }
}

TYPED_TEST(RowGroupFilteringWithDictTest, FilterManyLiteralsTyped)
{
  srand(0xcabab);
  using T = TypeParam;

  auto constexpr num_concat          = 1;
  auto constexpr is_constant_strings = true;
  auto constexpr is_nullable         = false;

  // Specifying no compression to explicitly test uncompressed dictionary pages
  auto const& buffer =
    std::get<1>(create_parquet_with_stats<T, num_concat, is_constant_strings, is_nullable>(
      100, cudf::io::compression_type::NONE));

  // For string tests use `col2` containing constant "0100" and for temporal and fixed-point types
  // use `col1` containing low cardinality descending values. For all other types use `col0`
  // containing ascending values.
  auto col_name = [&]() {
    if (cuda::std::is_same_v<T, cudf::string_view>) {
      return cudf::ast::column_name_reference("col2");
    } else if (cudf::is_duration<T>() or cudf::is_timestamp<T>() or cudf::is_fixed_point<T>()) {
      return cudf::ast::column_name_reference("col1");
    } else {
      return cudf::ast::column_name_reference("col0");
    }
  }();

  // Same logic as above for column reference
  auto col_ref = [&]() {
    if (cuda::std::is_same_v<T, cudf::string_view>) {
      return cudf::ast::column_reference(2);
    } else if (cudf::is_duration<T>() or cudf::is_timestamp<T>() or cudf::is_fixed_point<T>()) {
      return cudf::ast::column_reference(1);
    } else {
      return cudf::ast::column_reference(0);
    }
  }();

  auto stream = cudf::get_default_stream();
  auto mr     = cudf::get_current_device_resource_ref();

  // Input datasource
  auto const datasource     = cudf::io::datasource::create(cudf::host_span<std::byte const>(
    reinterpret_cast<std::byte const*>(buffer.data()), buffer.size()));
  auto const datasource_ref = std::ref(*datasource);

  // Hybrid scan reader
  auto options             = cudf::io::parquet_reader_options::builder().build();
  auto const footer_buffer = cudf::io::parquet::fetch_footer_to_host(*datasource);
  auto const reader =
    std::make_unique<cudf::io::parquet::experimental::hybrid_scan_reader>(*footer_buffer, options);
  auto const page_index_byte_range = reader->page_index_byte_range();
  auto const page_index_buffer =
    cudf::io::parquet::fetch_page_index_to_host(*datasource, page_index_byte_range);
  reader->setup_page_index(*page_index_buffer);

  auto const reader_ref = std::ref(*reader);

  // First literal value
  auto literal_value1 = [&]() {
    if constexpr (cudf::is_timestamp<T>()) {
      // table[1] == 100 timestamp d/s/ms/us/ns
      return cudf::timestamp_scalar<T>(T(typename T::duration(100)), true, stream);  // i (0-200)
    } else if constexpr (cudf::is_duration<T>()) {
      // table[1] == 100 d/s/ms/us/ns
      return cudf::duration_scalar<T>(T(100), true, stream);  // i (0-200)
    } else if constexpr (std::is_same_v<T, cudf::string_view>) {
      // table[2] == "0100"
      return cudf::string_scalar("0100", true, stream);  // i (0-200)
    } else if constexpr (cudf::is_fixed_point<T>()) {
      // table[1] == -75
      return cudf::fixed_point_scalar<T>(
        -75, numeric::scale_type{0}, true, stream);  // (10000 - i)/100 (100 to -99)
    } else {
      // table[0] == -100 or 100u
      return cudf::numeric_scalar<T>(
        (100 - 200 * cuda::std::is_signed_v<T>), true, stream);  // i/100 (-100-100/ 0-200)
    }
  }();

  // Second literal value
  auto literal_value2 = [&]() {
    if constexpr (cudf::is_timestamp<T>()) {
      // table[1] == 50 timestamp d/s/ms/us/ns
      return cudf::timestamp_scalar<T>(T(typename T::duration(50)), true, stream);  // i (0-200)
    } else if constexpr (cudf::is_duration<T>()) {
      // table[1] == 50 d/s/ms/us/ns
      return cudf::duration_scalar<T>(T(50), true, stream);  // i (0-200)
    } else if constexpr (std::is_same_v<T, cudf::string_view>) {
      // table[2] == "0050"
      return cudf::string_scalar("0050", true, stream);  // i (0-200)
    } else if constexpr (cudf::is_fixed_point<T>()) {
      // table[1] == -25
      return cudf::fixed_point_scalar<T>(
        -25, numeric::scale_type{0}, true, stream);  // (10000 - i)/100 (100 to -99)
    } else {
      // table[0] == -50 or 50u
      return cudf::numeric_scalar<T>(
        (50 - 100 * cuda::std::is_signed_v<T>), true, stream);  // i/100 (-100-100/ 0-200)
    }
  }();

  // Third literal value
  auto literal_value3 = [&]() {
    if constexpr (cudf::is_timestamp<T>()) {
      // table[1] == 25 timestamp d/s/ms/us/ns
      return cudf::timestamp_scalar<T>(T(typename T::duration(25)), true, stream);  // i (0-200)
    } else if constexpr (cudf::is_duration<T>()) {
      // table[1] == 25 d/s/ms/us/ns
      return cudf::duration_scalar<T>(T(25), true, stream);  // i (0-200)
    } else if constexpr (std::is_same_v<T, cudf::string_view>) {
      // table[2] == "0025"
      return cudf::string_scalar("0025", true, stream);  // i (0-200)
    } else if constexpr (cudf::is_fixed_point<T>()) {
      // table[1] == 25
      return cudf::fixed_point_scalar<T>(
        25, numeric::scale_type{0}, true, stream);  // (10000 - i)/100 (100 to -99)
    } else {
      // table[0] == -25 or 25u
      return cudf::numeric_scalar<T>(
        (25 - 50 * cuda::std::is_signed_v<T>), true, stream);  // i/100 (-100-100/ 0-200)
    }
  }();

  // Filtering AST - col_ref == 100 or col_ref == 50 or col_ref == 25
  {
    // Expected row group indices after filtering
    auto const expected_row_groups = [&]() {
      if constexpr (cuda::std::is_same_v<T, cudf::string_view>) {
        return std::vector<cudf::size_type>{
          0, 1, 2, 3};  // Constant string value present in all RGs
      } else if constexpr (cudf::is_chrono<T>()) {
        return std::vector<cudf::size_type>{
          1, 2, 3};  // Descending temporal values present in three RGs: 1,2,3
      } else if constexpr (cuda::std::is_signed_v<T>) {
        return std::vector<cudf::size_type>{0,
                                            1};  // Signed ascending values present in two RGs: 0,1
      } else if constexpr (cudf::is_fixed_point<T>()) {
        return std::vector<cudf::size_type>{
          1, 2, 3};  // Descending fixed-point values (25, -25, -75) present in RGs: 1,2,3
      } else {
        return std::vector<cudf::size_type>{
          0, 1, 2};  // Ascending values present in three RGs: 0,1,2
      }
    }();

    // Build the filter expression
    auto const literal1 = cudf::ast::literal(literal_value1);
    auto const literal2 = cudf::ast::literal(literal_value2);
    auto const literal3 = cudf::ast::literal(literal_value3);

    auto const filter_expression1 =
      cudf::ast::operation(cudf::ast::ast_operator::EQUAL, col_name, literal1);
    auto const filter_expression2 =
      cudf::ast::operation(cudf::ast::ast_operator::EQUAL, col_ref, literal2);
    auto const filter_expression3 =
      cudf::ast::operation(cudf::ast::ast_operator::EQUAL, col_ref, literal3);
    auto const filter_expression12 = cudf::ast::operation(
      cudf::ast::ast_operator::LOGICAL_OR, filter_expression1, filter_expression2);
    auto const filter_expression = cudf::ast::operation(
      cudf::ast::ast_operator::LOGICAL_OR, filter_expression12, filter_expression3);

    // Check the results
    auto const options =
      cudf::io::parquet_reader_options::builder().filter(filter_expression).build();
    EXPECT_EQ(filter_row_groups_with_dictionaries(datasource_ref, reader_ref, options, stream, mr),
              expected_row_groups);
  }

  // Filtering AST - col_ref != 100 and col_ref != 50 and col_ref != 25
  {
    // Expected row group indices after filtering
    auto const expected_row_groups = [&]() {
      if constexpr (cuda::std::is_same_v<T, cudf::string_view>) {
        return std::vector<cudf::size_type>{};
      } else {
        return std::vector<cudf::size_type>{0, 1, 2, 3};
      }
    }();

    // Build the filter expression
    auto const literal1 = cudf::ast::literal(literal_value1);
    auto const literal2 = cudf::ast::literal(literal_value2);
    auto const literal3 = cudf::ast::literal(literal_value3);

    auto const filter_expression1 =
      cudf::ast::operation(cudf::ast::ast_operator::NOT_EQUAL, literal1, col_ref);
    auto const filter_expression2 =
      cudf::ast::operation(cudf::ast::ast_operator::NOT_EQUAL, col_ref, literal2);
    auto const filter_expression3 =
      cudf::ast::operation(cudf::ast::ast_operator::NOT_EQUAL, literal3, col_name);
    auto const filter_expression12 = cudf::ast::operation(
      cudf::ast::ast_operator::LOGICAL_AND, filter_expression1, filter_expression2);
    auto const filter_expression = cudf::ast::operation(
      cudf::ast::ast_operator::LOGICAL_AND, filter_expression12, filter_expression3);

    // Check the results
    auto const options =
      cudf::io::parquet_reader_options::builder().filter(filter_expression).build();
    EXPECT_EQ(filter_row_groups_with_dictionaries(datasource_ref, reader_ref, options, stream, mr),
              expected_row_groups);
  }
}

TEST_F(HybridScanFiltersTest, FilterRowGroupsWithDictionaryInt96AndBool)
{
  // Two row groups of INT96 timestamps (as written by Spark) on both sides of the epoch, with a
  // bool column. Row group 0 holds 10 timestamps at multiples of `step`, and row group 1 the same
  // values shifted by one microsecond, so only the dictionaries can tell them apart. Spark writes
  // INT96 with microsecond precision, so all values are whole microseconds.
  auto constexpr rows_per_row_group = 5000;
  auto constexpr step               = int64_t{1'000'007'000};
  auto const timestamps             = cudf::detail::make_counting_transform_iterator(0, [](auto i) {
    auto const row_group = i / rows_per_row_group;
    return cudf::timestamp_ns{cudf::duration_ns{(i % 10 - 5) * step + row_group * 1000}};
  });
  auto const ts_col                 = cudf::test::fixed_width_column_wrapper<cudf::timestamp_ns>(
    timestamps, timestamps + 2 * rows_per_row_group);
  auto const trues = cuda::make_constant_iterator(true);
  auto const bool_col =
    cudf::test::fixed_width_column_wrapper<bool>(trues, trues + 2 * rows_per_row_group);
  auto const table = cudf::table_view{{ts_col, bool_col}};

  auto table_metadata = cudf::io::table_input_metadata{table};
  table_metadata.column_metadata[0].set_name("ts");
  table_metadata.column_metadata[1].set_name("b");

  std::vector<char> buffer;
  auto const write_opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{&buffer}, table)
      .metadata(std::move(table_metadata))
      .row_group_size_rows(rows_per_row_group)
      .dictionary_policy(cudf::io::dictionary_policy::ALWAYS)
      .int96_timestamps(true)
      .build();
  cudf::io::write_parquet(write_opts);

  auto stream = cudf::get_default_stream();
  auto mr     = cudf::get_current_device_resource_ref();

  // Input datasource
  auto const datasource     = cudf::io::datasource::create(cudf::host_span<std::byte const>(
    reinterpret_cast<std::byte const*>(buffer.data()), buffer.size()));
  auto const datasource_ref = std::ref(*datasource);

  // Hybrid scan reader
  auto const default_options = cudf::io::parquet_reader_options::builder().build();
  auto const footer_buffer   = cudf::io::parquet::fetch_footer_to_host(*datasource);
  auto const reader = std::make_unique<cudf::io::parquet::experimental::hybrid_scan_reader>(
    *footer_buffer, default_options);
  auto const reader_ref = std::ref(*reader);

  auto const ts_ref       = cudf::ast::column_name_reference("ts");
  auto const b_ref        = cudf::ast::column_name_reference("b");
  auto bool_literal_value = cudf::numeric_scalar<bool>(true, true, stream);
  auto const bool_literal = cudf::ast::literal(bool_literal_value);
  auto const b_is_true = cudf::ast::operation(cudf::ast::ast_operator::EQUAL, b_ref, bool_literal);

  // Filtering - ts == value AND b == true, where the bool equality is not used for filtering
  for (auto const& [value, expected_row_groups] :
       {std::pair{-3 * step, std::vector<cudf::size_type>{0}},
        std::pair{-3 * step + 1000, std::vector<cudf::size_type>{1}},
        std::pair{-3 * step + 2000, std::vector<cudf::size_type>{}}}) {
    auto ts_literal_value = cudf::timestamp_scalar<cudf::timestamp_ns>(
      cudf::timestamp_ns{cudf::duration_ns{value}}, true, stream);
    auto const ts_literal = cudf::ast::literal(ts_literal_value);
    auto const ts_equal = cudf::ast::operation(cudf::ast::ast_operator::EQUAL, ts_ref, ts_literal);
    auto const filter_expression =
      cudf::ast::operation(cudf::ast::ast_operator::LOGICAL_AND, ts_equal, b_is_true);
    auto const options =
      cudf::io::parquet_reader_options::builder().filter(filter_expression).build();
    EXPECT_EQ(filter_row_groups_with_dictionaries(datasource_ref, reader_ref, options, stream, mr),
              expected_row_groups);
  }
}

TEST_F(HybridScanFiltersTest, FilterRowGroupsWithDictionaryNegativeDuration)
{
  // INT32 TIME_MILLIS column, shaped as two row groups. Only row group 0 holds negative values.
  auto const col =
    cudf::test::fixed_width_column_wrapper<cudf::duration_ms, int64_t>{-1, -2, -1, -2, 1, 2, 1, 2};
  auto const table = cudf::table_view{{col}};
  std::vector<char> buffer;
  cudf::io::write_parquet(
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{&buffer}, table)
      .dictionary_policy(cudf::io::dictionary_policy::ALWAYS)
      .row_group_size_rows(4)
      .max_page_fragment_size(4)
      .build());

  auto const stream = cudf::get_default_stream();
  auto const mr     = cudf::get_current_device_resource_ref();

  auto const col_ref = cudf::ast::column_reference(0);
  auto literal_value =
    cudf::duration_scalar<cudf::duration_ms>(cudf::duration_ms{-1}, true, stream);
  auto const literal = cudf::ast::literal(literal_value);
  auto const filter  = cudf::ast::operation(cudf::ast::ast_operator::EQUAL, col_ref, literal);
  auto const options = cudf::io::parquet_reader_options::builder().filter(filter).build();

  auto const datasource = cudf::io::datasource::create(cudf::host_span<std::byte const>(
    reinterpret_cast<std::byte const*>(buffer.data()), buffer.size()));
  auto const footer     = cudf::io::parquet::fetch_footer_to_host(*datasource);
  auto const reader =
    std::make_unique<cudf::io::parquet::experimental::hybrid_scan_reader>(*footer, options);

  EXPECT_EQ(filter_row_groups_with_dictionaries(
              std::ref(*datasource), std::ref(*reader), options, stream, mr),
            std::vector<cudf::size_type>{0});
}

TEST_F(HybridScanFiltersTest, TimestampOverflowNotPruned)
{
  // INT64 ms column, shaped as two row groups with two pages each. RG0 holds in-range values and
  // may be pruned. RG1 holds overflow values and must not be pruned.
  auto constexpr max_ms = std::numeric_limits<int64_t>::max() / 1000;

  // Repeat values for dictionary encoding
  auto const ts_col = cudf::test::fixed_width_column_wrapper<cudf::timestamp_ms, int64_t>{
    int64_t{1}, int64_t{2}, int64_t{1}, int64_t{2}, max_ms + 1, max_ms + 2, max_ms + 1, max_ms + 2};

  auto const table    = cudf::table_view{{ts_col}};
  auto table_metadata = cudf::io::table_input_metadata{table};
  std::vector<char> buffer;
  cudf::io::write_parquet(
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{&buffer}, table)
      .metadata(std::move(table_metadata))
      .stats_level(cudf::io::statistics_freq::STATISTICS_COLUMN)
      .dictionary_policy(cudf::io::dictionary_policy::ALWAYS)
      .row_group_size_rows(4)
      .max_page_size_rows(2)
      .max_page_fragment_size(2)
      .build());

  auto const stream = cudf::get_default_stream();
  auto const mr     = cudf::get_current_device_resource_ref();

  auto const ts_ref  = cudf::ast::column_reference(0);
  auto literal_value = cudf::timestamp_scalar<cudf::timestamp_us>(
    cudf::timestamp_us{cudf::duration_us{5}}, true, stream);
  auto const literal = cudf::ast::literal(literal_value);
  auto const filter  = cudf::ast::operation(cudf::ast::ast_operator::EQUAL, ts_ref, literal);
  auto const options = cudf::io::parquet_reader_options::builder()
                         .timestamp_type(cudf::data_type{cudf::type_id::TIMESTAMP_MICROSECONDS})
                         .filter(filter)
                         .build();

  auto const datasource = cudf::io::datasource::create(cudf::host_span<std::byte const>(
    reinterpret_cast<std::byte const*>(buffer.data()), buffer.size()));
  auto const footer     = cudf::io::parquet::fetch_footer_to_host(*datasource);
  auto const reader =
    std::make_unique<cudf::io::parquet::experimental::hybrid_scan_reader>(*footer, options);
  auto const all_row_groups = reader->all_row_groups(options);

  // Only the overflowing row group is kept by the statistics
  EXPECT_EQ(reader->filter_row_groups_with_stats(all_row_groups, options, stream),
            std::vector<cudf::size_type>{1});

  // Only the overflowing row group is kept by dictionaries
  EXPECT_EQ(filter_row_groups_with_dictionaries(
              std::ref(*datasource), std::ref(*reader), options, stream, mr),
            std::vector<cudf::size_type>{1});

  auto const page_index =
    cudf::io::parquet::fetch_page_index_to_host(*datasource, reader->page_index_byte_range());
  reader->setup_page_index(*page_index);

  // Only the overflowing pages are kept by the column index stats
  auto const row_mask =
    reader->build_row_mask_with_page_index_stats(all_row_groups, options, stream, mr);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
    cudf::test::fixed_width_column_wrapper<bool>{
      false, false, false, false, true, true, true, true},
    row_mask->view());
}

TEST_F(HybridScanFiltersTest, RowGroupPasses)
{
  auto constexpr num_rg      = 10;
  auto constexpr rows_per_rg = 1'000;

  // Create a per-row-group table (each write() call produces one row group)
  auto values = cuda::counting_iterator(0);
  cudf::test::fixed_width_column_wrapper<int32_t> col0(values, values + rows_per_rg);
  cudf::test::fixed_width_column_wrapper<double> col1(values, values + rows_per_rg);
  auto chunk_table = cudf::table_view{{col0, col1}};

  std::string parquet_filepath = temp_env->get_temp_filepath("RowGroupPassesBasic.parquet");
  {
    auto opts =
      cudf::io::chunked_parquet_writer_options::builder(cudf::io::sink_info{parquet_filepath})
        .build();
    auto writer = cudf::io::chunked_parquet_writer(opts);
    for (int i = 0; i < num_rg; ++i) {
      writer.write(chunk_table);
    }
    writer.close();
  }

  auto options = cudf::io::parquet_reader_options::builder().build();

  auto datasource          = cudf::io::datasource::create(parquet_filepath);
  auto const footer_buffer = cudf::io::parquet::fetch_footer_to_host(*datasource);
  auto reader =
    std::make_unique<cudf::io::parquet::experimental::hybrid_scan_reader>(*footer_buffer, options);

  auto const all_row_groups = reader->all_row_groups(options);
  EXPECT_EQ(static_cast<int>(all_row_groups.size()), num_rg);

  // No pass read limit. All row groups in a single pass
  {
    auto passes = reader->construct_row_group_passes(
      cudf::io::parquet::experimental::read_columns_mode::ALL_COLUMNS, all_row_groups, 0, options);
    EXPECT_EQ(passes.size(), 1);
    EXPECT_EQ(passes.front(), all_row_groups);
  }

  // Small pass limit would result in each row group in its own pass
  {
    auto passes = reader->construct_row_group_passes(
      cudf::io::parquet::experimental::read_columns_mode::ALL_COLUMNS, all_row_groups, 1, options);
    EXPECT_EQ(passes.size(), all_row_groups.size());
    auto zipped = cuda::make_zip_iterator(passes.begin(), all_row_groups.begin());
    std::for_each(zipped, zipped + passes.size(), [&](auto const& iter) {
      auto const& pass      = cuda::std::get<0>(iter);
      auto const& row_group = cuda::std::get<1>(iter);
      EXPECT_EQ(pass.size(), 1);
      EXPECT_EQ(pass.front(), row_group);
    });
  }

  // All passes should cover all row groups and be consecutive
  {
    auto passes = reader->construct_row_group_passes(
      cudf::io::parquet::experimental::read_columns_mode::ALL_COLUMNS,
      all_row_groups,
      1'024,
      options);
    std::vector<cudf::size_type> flattened;
    for (auto const& pass : passes) {
      EXPECT_GT(pass.size(), 0);
      flattened.insert(flattened.end(), pass.begin(), pass.end());
    }
    EXPECT_EQ(flattened.size(), all_row_groups.size());
    auto zipped = cuda::make_zip_iterator(flattened.begin(), all_row_groups.begin());
    std::for_each(zipped, zipped + flattened.size(), [&](auto const& iter) {
      auto const& flattened_value = cuda::std::get<0>(iter);
      auto const& row_group       = cuda::std::get<1>(iter);
      EXPECT_EQ(flattened_value, row_group);
    });
  }
}

TEST_F(HybridScanFiltersTest, FetchByteRangesInvalidRanges)
{
  std::vector<std::byte> data(1024);
  auto const datasource =
    cudf::io::datasource::create(cudf::host_span<std::byte const>(data.data(), data.size()));
  auto const stream = cudf::get_default_stream();
  auto const mr     = cudf::get_current_device_resource_ref();

  EXPECT_THROW(
    cudf::io::parquet::fetch_byte_ranges_to_device_async(
      *datasource,
      std::vector<cudf::io::text::byte_range_info>{cudf::io::text::byte_range_info{-1, 16}},
      cudf::io::parquet::io_submission_policy::SERIALIZE,
      stream,
      mr),
    cudf::logic_error);

  EXPECT_THROW(
    cudf::io::parquet::fetch_byte_ranges_to_device_async(
      *datasource,
      std::vector<cudf::io::text::byte_range_info>{cudf::io::text::byte_range_info{512, 1024}},
      cudf::io::parquet::io_submission_policy::SERIALIZE,
      stream,
      mr),
    cudf::logic_error);

  EXPECT_THROW(
    cudf::io::parquet::fetch_byte_ranges_to_device_async(
      *datasource,
      std::vector<cudf::io::text::byte_range_info>{cudf::io::text::byte_range_info{0, -1}},
      cudf::io::parquet::io_submission_policy::SERIALIZE,
      stream,
      mr),
    cudf::logic_error);

  EXPECT_NO_THROW(cudf::io::parquet::fetch_byte_ranges_to_device_async(
    *datasource,
    std::vector<cudf::io::text::byte_range_info>{cudf::io::text::byte_range_info{1023, 1}},
    cudf::io::parquet::io_submission_policy::SERIALIZE,
    stream,
    mr));
}

class DictionaryFilterGapTest : public HybridScanFiltersTest,
                                public ::testing::WithParamInterface<cudf::io::compression_type> {};

TEST_P(DictionaryFilterGapTest, FilterRowGroupsWithMissingDictPages)
{
  auto const compression                = GetParam();
  auto constexpr num_rows_per_row_group = 20'000;
  // RG 0 holds a single distinct value so it is dict encoded
  // RG 1 holds all distinct values so it falls back
  auto const strings = cudf::detail::make_counting_transform_iterator(0, [](auto const i) {
    return i < num_rows_per_row_group ? std::string{"dict_value"}
                                      : "plain_value_" + std::to_string(i - num_rows_per_row_group);
  });

  auto const column =
    cudf::test::strings_column_wrapper(strings, strings + 2 * num_rows_per_row_group);
  auto const table = cudf::table_view{{column}};

  auto table_metadata = cudf::io::table_input_metadata{table};
  table_metadata.column_metadata[0].set_name("col0");

  auto const filepath = temp_env->get_temp_filepath("DictionaryFilterGapTest.parquet");
  auto const write_opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, table)
      .metadata(std::move(table_metadata))
      .row_group_size_rows(num_rows_per_row_group)
      .dictionary_policy(cudf::io::dictionary_policy::ADAPTIVE)
      .max_dictionary_size(1024)
      .stats_level(cudf::io::statistics_freq::STATISTICS_COLUMN)
      .compression(compression)
      .write_v2_headers(false)
      .build();
  cudf::io::write_parquet(write_opts);

  // Input datasource
  auto stream = cudf::get_default_stream();
  auto mr     = cudf::get_current_device_resource_ref();

  auto const datasource     = cudf::io::datasource::create(filepath);
  auto const datasource_ref = std::ref(*datasource);

  // Hybrid scan reader
  auto const default_options = cudf::io::parquet_reader_options::builder().build();
  auto const footer_buffer   = cudf::io::parquet::fetch_footer_to_host(*datasource);
  auto const reader = std::make_unique<cudf::io::parquet::experimental::hybrid_scan_reader>(
    *footer_buffer, default_options);

  auto const reader_ref = std::ref(*reader);
  auto const col0_ref   = cudf::ast::column_name_reference("col0");

  // Sanity check: exactly one dictionary page byte range per row group and the second one is empty
  {
    auto literal_value = cudf::string_scalar("dict_value", true, stream);
    auto literal       = cudf::ast::literal(literal_value);
    auto const filter_expression =
      cudf::ast::operation(cudf::ast::ast_operator::EQUAL, col0_ref, literal);
    auto const options =
      cudf::io::parquet_reader_options::builder().filter(filter_expression).build();

    reader->reset_column_selection();
    auto const row_group_indices = reader->all_row_groups(options);
    ASSERT_EQ(row_group_indices.size(), 2);

    auto const dict_page_byte_ranges =
      reader->dictionary_pages_byte_ranges(row_group_indices, options);
    ASSERT_EQ(dict_page_byte_ranges.size(), 2);
    EXPECT_GT(dict_page_byte_ranges[0].size(), 0);
    EXPECT_EQ(dict_page_byte_ranges[1].size(), 0);
  }

  // Filtering - col0 == "plain_value_5": row group 0 is pruned by its dictionary, row group 1
  // cannot be pruned as it has no dictionary page
  {
    auto literal_value = cudf::string_scalar("plain_value_5", true, stream);
    auto literal       = cudf::ast::literal(literal_value);
    auto const filter_expression =
      cudf::ast::operation(cudf::ast::ast_operator::EQUAL, col0_ref, literal);
    auto const options =
      cudf::io::parquet_reader_options::builder().filter(filter_expression).build();

    auto const expected = std::vector<cudf::size_type>{1};
    EXPECT_EQ(filter_row_groups_with_dictionaries(datasource_ref, reader_ref, options, stream, mr),
              expected);
  }

  // Filtering - col0 == "dict_value": both row groups survive
  {
    auto literal_value = cudf::string_scalar("dict_value", true, stream);
    auto literal       = cudf::ast::literal(literal_value);
    auto const filter_expression =
      cudf::ast::operation(cudf::ast::ast_operator::EQUAL, col0_ref, literal);
    auto const options =
      cudf::io::parquet_reader_options::builder().filter(filter_expression).build();

    auto const expected = std::vector<cudf::size_type>{0, 1};
    EXPECT_EQ(filter_row_groups_with_dictionaries(datasource_ref, reader_ref, options, stream, mr),
              expected);
  }

  // Filtering - col0 != "dict_value": row group 0 is pruned as its dictionary holds only that one
  // value, row group 1 cannot be pruned
  {
    auto literal_value = cudf::string_scalar("dict_value", true, stream);
    auto literal       = cudf::ast::literal(literal_value);
    auto const filter_expression =
      cudf::ast::operation(cudf::ast::ast_operator::NOT_EQUAL, col0_ref, literal);
    auto const options =
      cudf::io::parquet_reader_options::builder().filter(filter_expression).build();

    auto const expected = std::vector<cudf::size_type>{1};
    EXPECT_EQ(filter_row_groups_with_dictionaries(datasource_ref, reader_ref, options, stream, mr),
              expected);
  }

  // The cases below give a column more than `MAX_INLINE_LITERALS` literals, which builds a hash set
  // per dictionary instead of evaluating the literals inline. A row group with no dictionary page
  // has no hash set built for it, so that path has to recognize it and keep the row group.

  // Filtering - col0 equals any of three plain values: row group 0 is pruned as its dictionary
  // holds none of them, row group 1 cannot be pruned
  {
    auto literal_value0 = cudf::string_scalar("plain_value_5", true, stream);
    auto literal_value1 = cudf::string_scalar("plain_value_6", true, stream);
    auto literal_value2 = cudf::string_scalar("plain_value_7", true, stream);
    auto literal0       = cudf::ast::literal(literal_value0);
    auto literal1       = cudf::ast::literal(literal_value1);
    auto literal2       = cudf::ast::literal(literal_value2);
    auto const equal0   = cudf::ast::operation(cudf::ast::ast_operator::EQUAL, col0_ref, literal0);
    auto const equal1   = cudf::ast::operation(cudf::ast::ast_operator::EQUAL, col0_ref, literal1);
    auto const equal2   = cudf::ast::operation(cudf::ast::ast_operator::EQUAL, col0_ref, literal2);
    auto const either   = cudf::ast::operation(cudf::ast::ast_operator::LOGICAL_OR, equal0, equal1);
    auto const filter_expression =
      cudf::ast::operation(cudf::ast::ast_operator::LOGICAL_OR, either, equal2);
    auto const options =
      cudf::io::parquet_reader_options::builder().filter(filter_expression).build();

    auto const expected = std::vector<cudf::size_type>{1};
    EXPECT_EQ(filter_row_groups_with_dictionaries(datasource_ref, reader_ref, options, stream, mr),
              expected);
  }

  // Filtering - col0 equals any of three values, one of which is in row group 0's dictionary: both
  // row groups survive
  {
    auto literal_value0 = cudf::string_scalar("dict_value", true, stream);
    auto literal_value1 = cudf::string_scalar("plain_value_5", true, stream);
    auto literal_value2 = cudf::string_scalar("plain_value_6", true, stream);
    auto literal0       = cudf::ast::literal(literal_value0);
    auto literal1       = cudf::ast::literal(literal_value1);
    auto literal2       = cudf::ast::literal(literal_value2);
    auto const equal0   = cudf::ast::operation(cudf::ast::ast_operator::EQUAL, col0_ref, literal0);
    auto const equal1   = cudf::ast::operation(cudf::ast::ast_operator::EQUAL, col0_ref, literal1);
    auto const equal2   = cudf::ast::operation(cudf::ast::ast_operator::EQUAL, col0_ref, literal2);
    auto const either   = cudf::ast::operation(cudf::ast::ast_operator::LOGICAL_OR, equal0, equal1);
    auto const filter_expression =
      cudf::ast::operation(cudf::ast::ast_operator::LOGICAL_OR, either, equal2);
    auto const options =
      cudf::io::parquet_reader_options::builder().filter(filter_expression).build();

    auto const expected = std::vector<cudf::size_type>{0, 1};
    EXPECT_EQ(filter_row_groups_with_dictionaries(datasource_ref, reader_ref, options, stream, mr),
              expected);
  }
}

INSTANTIATE_TEST_SUITE_P(Compression,
                         DictionaryFilterGapTest,
                         ::testing::Values(cudf::io::compression_type::NONE,
                                           cudf::io::compression_type::ZSTD));

template <typename T>
struct DecimalFiltering : public HybridScanFiltersTest {
  /**
   * @brief Whether every column chunk of the hybrid scan reader's file is dictionary encoded
   */
  static bool is_dictionary_encoded(
    cudf::io::parquet::experimental::hybrid_scan_reader const& reader)
  {
    return std::ranges::all_of(reader.parquet_metadata()->row_groups, [](auto const& row_group) {
      return std::ranges::all_of(row_group.columns, [](auto const& column) {
        return std::ranges::any_of(column.meta_data.encodings, [](auto const encoding) {
          return encoding == cudf::io::parquet::Encoding::PLAIN_DICTIONARY or
                 encoding == cudf::io::parquet::Encoding::RLE_DICTIONARY;
        });
      });
    });
  }

  /**
   * @brief Creates INT32, INT64 and FLBA decimal columns of the same values
   */
  static std::unique_ptr<cudf::table> create_fixed_width_decimals_table()
  {
    auto constexpr num_repeats = 4;
    auto const scale           = numeric::scale_type{-2};
    // Reads as 5 when the 64 and 128-bit columns are narrowed to DECIMAL32.
    auto constexpr reads_as_5_when_narrowed = (int64_t{1} << 32) + 5;
    auto const distinct_values              = std::vector<int64_t>{
      -300, -100, 200, -50, 100, 300, -600, -400, -500, 7, reads_as_5_when_narrowed};
    std::vector<int64_t> values;
    for (auto const value : distinct_values) {
      values.insert(values.end(), num_repeats, value);
    }
    auto const values32  = std::vector<int32_t>(values.begin(), values.end());
    auto const values128 = std::vector<__int128_t>(values.begin(), values.end());
    auto columns         = std::vector<std::unique_ptr<cudf::column>>{};
    columns.push_back(
      cudf::test::fixed_point_column_wrapper<int32_t>(values32.begin(), values32.end(), scale)
        .release());
    columns.push_back(
      cudf::test::fixed_point_column_wrapper<int64_t>(values.begin(), values.end(), scale)
        .release());
    columns.push_back(
      cudf::test::fixed_point_column_wrapper<__int128_t>(values128.begin(), values128.end(), scale)
        .release());
    return std::make_unique<cudf::table>(std::move(columns));
  }

  /**
   * @brief Converts decimals from `create_fixed_width_decimals_table` to (big-endian) BYTE_ARRAY
   * decimals
   */
  static std::unique_ptr<cudf::table> create_binary_decimals_table()
  {
    auto const decimals = create_fixed_width_decimals_table();
    auto columns        = std::vector<std::unique_ptr<cudf::column>>{};
    for (auto const& col : decimals->view()) {
      auto const as_128 =
        cudf::cast(col, cudf::data_type{cudf::type_id::DECIMAL128, col.type().scale()});
      auto const values   = cudf::test::to_host<__int128_t>(as_128->view()).first;
      auto const rep_size = static_cast<int>(cudf::size_of(col.type()));
      auto const bytes    = cudf::detail::make_counting_transform_iterator(0, [&](auto i) {
        auto const value = static_cast<int64_t>(values[i]);
        // Odd rows use the fewest bytes holding the magnitude and sign, even ones are sign extended
        auto const magnitude = static_cast<uint64_t>(value < 0 ? ~value : value);
        auto const num_bytes = i % 2 ? static_cast<int>(std::bit_width(magnitude) / 8 + 1)
                                        : rep_size + static_cast<int>(i % 4 / 2);
        std::string out(num_bytes, value < 0 ? '\xff' : '\0');
        for (auto b = 0; b < std::min(num_bytes, 8); ++b) {
          out[num_bytes - 1 - b] = static_cast<char>(value >> (8 * b));
        }
        return out;
      });
      columns.push_back(cudf::test::strings_column_wrapper(bytes, bytes + values.size()).release());
    }
    return std::make_unique<cudf::table>(std::move(columns));
  }

  /**
   * @brief Writes `table` as dictionary encoded row groups, binary columns as decimals
   */
  static std::pair<std::string, cudf::io::parquet::FileMetaData> write_decimals_table(
    cudf::table_view table, cudf::size_type row_group_size_rows = 12)
  {
    auto const is_binary = table.column(0).type().id() == cudf::type_id::STRING;
    auto metadata        = cudf::io::table_input_metadata{table};
    for (auto& column_metadata : metadata.column_metadata) {
      column_metadata.set_output_as_binary(is_binary);
    }
    auto const filepath =
      temp_env->get_temp_filepath(is_binary ? "BinaryDecimals.parquet" : "Decimals.parquet");
    cudf::io::write_parquet(
      cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, table)
        .metadata(std::move(metadata))
        .row_group_size_rows(row_group_size_rows)
        .max_page_fragment_size(row_group_size_rows)
        .dictionary_policy(cudf::io::dictionary_policy::ALWAYS)
        .build());

    auto footer =
      cudf::io::read_parquet_footers(cudf::io::make_datasources(cudf::io::source_info{filepath}))
        .front();
    if (is_binary) {
      auto const annotate = [&]<typename Rep>(int col) {
        auto constexpr scale     = 2;
        auto constexpr precision = cuda::std::numeric_limits<Rep>::digits10;
        auto& schema             = footer.schema[col + 1];
        schema.converted_type    = cudf::io::parquet::ConvertedType::DECIMAL;
        schema.decimal_scale     = scale;
        schema.decimal_precision = precision;
        schema.logical_type      = cudf::io::parquet::LogicalType{
          cudf::io::parquet::DecimalType{.scale = scale, .precision = precision}};
      };
      annotate.template operator()<int32_t>(0);
      annotate.template operator()<int64_t>(1);
      annotate.template operator()<__int128_t>(2);
    }
    return {filepath, std::move(footer)};
  }
};

TYPED_TEST_SUITE(DecimalFiltering, cudf::test::FixedPointTypes);

TYPED_TEST(DecimalFiltering, FilterRowGroups)
{
  // INT32, INT64 and FLBA decimals filtered with stats and dictionaries and a specified
  // `decimal_width`
  using RepType = typename TypeParam::rep;

  auto constexpr is_decimal32   = sizeof(RepType) == sizeof(int32_t);
  auto const stream             = cudf::get_default_stream();
  auto const mr                 = cudf::get_current_device_resource_ref();
  auto const table              = TestFixture::create_fixed_width_decimals_table();
  auto const [filepath, footer] = TestFixture::write_decimals_table(table->view());
  auto const datasource         = cudf::io::datasource::create(filepath);
  auto options                  = cudf::io::parquet_reader_options::builder()
                   .decimal_width(cudf::type_to_id<TypeParam>())
                   .build();
  auto const reader =
    std::make_unique<cudf::io::parquet::experimental::hybrid_scan_reader>(footer, options);
  auto const row_groups = reader->all_row_groups(options);
  ASSERT_EQ(row_groups.size(), 4);
  ASSERT_TRUE(TestFixture::is_dictionary_encoded(*reader));

  for (auto col = 0; col < 3; ++col) {
    SCOPED_TRACE(std::format("column {}", col));
    // Stats of the last row group are ignored when a wider column is narrowed as its max does not
    // fit, and its last value reads as 5
    auto const stats_ignored = col > 0 and is_decimal32;
    auto const reads_as_5    = col == 0 or is_decimal32;
    auto const col_ref       = cudf::ast::column_reference(col);
    auto const test_filter   = [&](cudf::ast::ast_operator op,
                                 RepType value,
                                 std::size_t expected_stats_row_groups,
                                 std::optional<std::size_t> expected_dict_row_groups) {
      auto literal_value =
        cudf::fixed_point_scalar<TypeParam>(value, numeric::scale_type{-2}, true, stream);
      auto const literal = cudf::ast::literal(literal_value);
      auto const filter  = cudf::ast::operation(op, col_ref, literal);
      reader->reset_column_selection();
      options.set_filter(filter);

      EXPECT_EQ(reader->filter_row_groups_with_stats(row_groups, options, stream).size(),
                expected_stats_row_groups);
      if (expected_dict_row_groups.has_value()) {
        EXPECT_EQ(
          filter_row_groups_with_dictionaries(*datasource, *reader, options, stream, mr).size(),
          expected_dict_row_groups.value());
      }
    };

    test_filter(cudf::ast::ast_operator::GREATER_EQUAL, -150, 3, std::nullopt);
    test_filter(cudf::ast::ast_operator::EQUAL, -400, stats_ignored ? 2 : 1, 1);
    test_filter(cudf::ast::ast_operator::EQUAL, 5, reads_as_5 ? 3 : 2, reads_as_5 ? 1 : 0);
  }
}

TYPED_TEST(DecimalFiltering, FilterByteArrayDictionaries)
{
  // BYTE_ARRAY decimals filtered with stats and dictionaries and a specified `decimal_width`, whose
  // dictionaries are sign extended or truncated to it
  using RepType = typename TypeParam::rep;

  auto constexpr is_decimal32   = sizeof(RepType) == sizeof(int32_t);
  auto const stream             = cudf::get_default_stream();
  auto const mr                 = cudf::get_current_device_resource_ref();
  auto const table              = TestFixture::create_binary_decimals_table();
  auto const [filepath, footer] = TestFixture::write_decimals_table(table->view());
  auto const datasource         = cudf::io::datasource::create(filepath);
  auto options                  = cudf::io::parquet_reader_options::builder()
                   .decimal_width(cudf::type_to_id<TypeParam>())
                   .build();
  auto const reader =
    std::make_unique<cudf::io::parquet::experimental::hybrid_scan_reader>(footer, options);
  ASSERT_TRUE(TestFixture::is_dictionary_encoded(*reader));

  for (auto col = 0; col < 3; ++col) {
    SCOPED_TRACE(std::format("column {}", col));
    auto const col_ref     = cudf::ast::column_reference(col);
    auto const test_filter = [&](RepType value, std::size_t expected_row_groups) {
      auto literal_value =
        cudf::fixed_point_scalar<TypeParam>(value, numeric::scale_type{-2}, true, stream);
      auto const literal = cudf::ast::literal(literal_value);
      auto const filter  = cudf::ast::operation(cudf::ast::ast_operator::EQUAL, col_ref, literal);
      reader->reset_column_selection();
      options.set_filter(filter);
      EXPECT_EQ(
        filter_row_groups_with_dictionaries(*datasource, *reader, options, stream, mr).size(),
        expected_row_groups);
    };

    test_filter(-400, 1);
    test_filter(5, col == 0 or is_decimal32 ? 1 : 0);
  }
}

TYPED_TEST(DecimalFiltering, StoredTypeLiteralThrows)
{
  // Literals with types different from the specified `decimal_width` fail
  auto const stream = cudf::get_default_stream();
  auto const mr     = cudf::get_current_device_resource_ref();

  auto const test = [&](std::pair<std::string, cudf::io::parquet::FileMetaData> const& file) {
    auto const& [filepath, footer] = file;
    auto const datasource          = cudf::io::datasource::create(filepath);
    auto options                   = cudf::io::parquet_reader_options::builder()
                     .decimal_width(cudf::type_to_id<TypeParam>())
                     .build();
    auto const reader =
      std::make_unique<cudf::io::parquet::experimental::hybrid_scan_reader>(footer, options);
    auto const row_groups = reader->all_row_groups(options);

    auto const expect_throw = [&]<typename Stored>(cudf::size_type col) {
      if constexpr (not cuda::std::is_same_v<Stored, TypeParam>) {
        auto literal_value = cudf::fixed_point_scalar<Stored>(5, numeric::scale_type{-2});
        auto const literal = cudf::ast::literal(literal_value);
        auto const col_ref = cudf::ast::column_reference(col);
        auto const filter  = cudf::ast::operation(cudf::ast::ast_operator::EQUAL, col_ref, literal);
        reader->reset_column_selection();
        options.set_filter(filter);
        EXPECT_THROW(
          std::ignore = reader->filter_row_groups_with_stats(row_groups, options, stream),
          cudf::logic_error);
        EXPECT_THROW(std::ignore = filter_row_groups_with_dictionaries(
                       *datasource, *reader, options, stream, mr),
                     cudf::logic_error);
      }
    };
    expect_throw.template operator()<numeric::decimal32>(0);
    expect_throw.template operator()<numeric::decimal64>(1);
    expect_throw.template operator()<numeric::decimal128>(2);
  };

  auto const fixed_width_table = TestFixture::create_fixed_width_decimals_table();
  auto const binary_table      = TestFixture::create_binary_decimals_table();
  test(TestFixture::write_decimals_table(fixed_width_table->view()));
  test(TestFixture::write_decimals_table(binary_table->view()));
}

TYPED_TEST(DecimalFiltering, FilterByteArrayDictionariesNativeWidth)
{
  // BYTE_ARRAY decimals of the precision of T, read at their native width
  using T = TypeParam;

  // Big-endian BYTE_ARRAY decimals; row group 1 holds row group 0's 10 values plus one
  auto constexpr rows_per_row_group = 5000;
  auto constexpr step               = int64_t{70'001};
  auto constexpr scale              = 2;
  auto constexpr precision          = cuda::std::numeric_limits<typename T::rep>::digits10;

  auto stream = cudf::get_default_stream();
  auto mr     = cudf::get_current_device_resource_ref();

  // Write the decimals as a binary column, since no writer produces BYTE_ARRAY decimals
  auto const filepath = temp_env->get_temp_filepath("FilterByteArrayDecimals.parquet");
  {
    auto const byte_array_decimals =
      cudf::detail::make_counting_transform_iterator(0, [](int64_t i) {
        auto const value = (i % 10 - 5) * step + i / rows_per_row_group;
        // Odd values use the fewest bytes that hold the magnitude bits plus a sign bit, and even
        // values are sign-extended to `sizeof(T)` and `sizeof(T) + 1` bytes in alternation
        auto const magnitude = static_cast<uint64_t>(value < 0 ? ~value : value);
        auto const num_bytes = i % 2 ? static_cast<int>(std::bit_width(magnitude) / 8 + 1)
                                     : static_cast<int>(sizeof(typename T::rep) + i % 4 / 2);
        std::string bytes(num_bytes, value < 0 ? '\xff' : '\0');
        for (auto b = 0; b < std::min(num_bytes, 8); ++b) {
          bytes[num_bytes - 1 - b] = static_cast<char>(value >> (8 * b));
        }
        return bytes;
      });

    auto const col = cudf::test::strings_column_wrapper(
      byte_array_decimals, byte_array_decimals + 2 * rows_per_row_group);
    auto const table = cudf::table_view{{col}};

    auto metadata = cudf::io::table_input_metadata{table};
    metadata.column_metadata[0].set_name("dec").set_output_as_binary(true);

    cudf::io::write_parquet(
      cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, table)
        .metadata(std::move(metadata))
        .row_group_size_rows(rows_per_row_group)
        .dictionary_policy(cudf::io::dictionary_policy::ALWAYS)
        .build(),
      stream);

    stream.sync();
  }

  // Annotate the binary column as a decimal in file metadata
  auto const datasources   = cudf::io::make_datasources(cudf::io::source_info{filepath});
  auto metadata            = cudf::io::read_parquet_footers(datasources).front();
  auto& schema             = metadata.schema[1];
  schema.converted_type    = cudf::io::parquet::ConvertedType::DECIMAL;
  schema.decimal_scale     = scale;
  schema.decimal_precision = precision;
  schema.logical_type      = cudf::io::parquet::LogicalType{
    cudf::io::parquet::DecimalType{.scale = scale, .precision = precision}};

  // Create the reader with annotated footer
  auto const reader = std::make_unique<cudf::io::parquet::experimental::hybrid_scan_reader>(
    metadata, cudf::io::parquet_reader_options::builder().build());

  auto const col_ref            = cudf::ast::column_name_reference("dec");
  auto const make_literal_value = [&](int64_t value) {
    return cudf::fixed_point_scalar<T>(
      static_cast<typename T::rep>(value), numeric::scale_type{-scale}, true, stream);
  };

  for (auto const& [value, expected_row_groups] :
       {std::pair{-3 * step, std::vector<cudf::size_type>{0}},
        std::pair{-3 * step + 1, std::vector<cudf::size_type>{1}},
        std::pair{-3 * step + 2, std::vector<cudf::size_type>{}},
        std::pair{-4 * step, std::vector<cudf::size_type>{0}}}) {
    auto literal_value = make_literal_value(value);
    auto const literal = cudf::ast::literal(literal_value);
    auto const filter_expression =
      cudf::ast::operation(cudf::ast::ast_operator::EQUAL, col_ref, literal);
    auto const options =
      cudf::io::parquet_reader_options::builder().filter(filter_expression).build();
    EXPECT_EQ(
      filter_row_groups_with_dictionaries(*datasources.front(), *reader, options, stream, mr),
      expected_row_groups);
  }

  // Many literals path - only row group 1 should survive
  {
    auto literal_value0 = make_literal_value(-3 * step + 1);
    auto literal_value1 = make_literal_value(-3 * step + 2);
    auto literal_value2 = make_literal_value(-3 * step + 3);
    auto const literal0 = cudf::ast::literal(literal_value0);
    auto const literal1 = cudf::ast::literal(literal_value1);
    auto const literal2 = cudf::ast::literal(literal_value2);
    auto const equal0   = cudf::ast::operation(cudf::ast::ast_operator::EQUAL, col_ref, literal0);
    auto const equal1   = cudf::ast::operation(cudf::ast::ast_operator::EQUAL, col_ref, literal1);
    auto const equal2   = cudf::ast::operation(cudf::ast::ast_operator::EQUAL, col_ref, literal2);
    auto const equal01  = cudf::ast::operation(cudf::ast::ast_operator::LOGICAL_OR, equal0, equal1);
    auto const equal012 =
      cudf::ast::operation(cudf::ast::ast_operator::LOGICAL_OR, equal01, equal2);
    auto const options = cudf::io::parquet_reader_options::builder().filter(equal012).build();
    EXPECT_EQ(
      filter_row_groups_with_dictionaries(*datasources.front(), *reader, options, stream, mr),
      std::vector<cudf::size_type>{1});
  }
}

TEST_F(HybridScanFiltersTest, DictionaryByteRangesIncludeUnbounded)
{
  auto constexpr num_rows_per_row_group = 20'000;
  // RG 0 holds a single distinct value so it is dict encoded
  // RG 1 holds all distinct values so it falls back
  auto const strings = cudf::detail::make_counting_transform_iterator(0, [](auto const i) {
    return i < num_rows_per_row_group ? std::string{"dict_value"}
                                      : "plain_value_" + std::to_string(i - num_rows_per_row_group);
  });

  auto const column =
    cudf::test::strings_column_wrapper(strings, strings + 2 * num_rows_per_row_group);
  auto const table = cudf::table_view{{column}};

  auto const filepath = temp_env->get_temp_filepath("DictionaryIncludeUnbounded.parquet");
  auto const write_opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, table)
      .row_group_size_rows(num_rows_per_row_group)
      .dictionary_policy(cudf::io::dictionary_policy::ADAPTIVE)
      .max_dictionary_size(1024)
      .stats_level(cudf::io::statistics_freq::STATISTICS_COLUMN)
      .write_v2_headers(false)
      .build();
  cudf::io::write_parquet(write_opts);

  auto stream = cudf::get_default_stream();

  auto const datasource = cudf::io::datasource::create(filepath);
  auto const col0_ref   = cudf::ast::column_name_reference("_col0");

  auto literal_value = cudf::string_scalar("dict_value", true, stream);
  auto literal       = cudf::ast::literal(literal_value);
  auto const filter_expression =
    cudf::ast::operation(cudf::ast::ast_operator::EQUAL, col0_ref, literal);
  auto const options =
    cudf::io::parquet_reader_options::builder().filter(filter_expression).build();

  auto absent_literal_value = cudf::string_scalar("absent_value", true, stream);
  auto absent_literal       = cudf::ast::literal(absent_literal_value);
  auto const absent_filter_expression =
    cudf::ast::operation(cudf::ast::ast_operator::EQUAL, col0_ref, absent_literal);
  auto const absent_options =
    cudf::io::parquet_reader_options::builder().filter(absent_filter_expression).build();

  // Footer metadata that a reader built from an edited copy of it can still resolve columns with,
  // and without the page index. A raw thrift parse leaves the derived schema fields unset, and
  // `read_parquet_footers` also loads the offset index, so go through a reader built from the
  // footer bytes instead.
  auto const footer_buffer = cudf::io::parquet::fetch_footer_to_host(*datasource);
  auto const footer_reader = std::make_unique<cudf::io::parquet::experimental::hybrid_scan_reader>(
    *footer_buffer, cudf::io::parquet_reader_options::builder().build());
  auto const footer_metadata = *footer_reader->parquet_metadata();

  for (auto const drop_stats : {false, true}) {
    for (auto const hide_offsets : {false, true}) {
      SCOPED_TRACE("drop_stats=" + std::to_string(drop_stats) +
                   " hide_offsets=" + std::to_string(hide_offsets));

      auto metadata = footer_metadata;
      if (drop_stats) {
        for (auto& row_group : metadata.row_groups) {
          for (auto& column : row_group.columns) {
            column.meta_data.encoding_stats.reset();
          }
        }
      }
      // Leave dictionary_page_offset unset with data_page_offset pointing at the dictionary page,
      // as some writers do. cudf's writer always sets it, so this is the only way to get such a
      // footer.
      if (hide_offsets) {
        for (auto& row_group : metadata.row_groups) {
          for (auto& column : row_group.columns) {
            auto& col_meta = column.meta_data;
            if (col_meta.dictionary_page_offset <= 0) { continue; }
            col_meta.data_page_offset       = col_meta.dictionary_page_offset;
            col_meta.dictionary_page_offset = 0;
          }
        }
      }

      // Never call setup_page_index(), so there is no offset index to bound a page with either
      auto const reader = std::make_unique<cudf::io::parquet::experimental::hybrid_scan_reader>(
        metadata, cudf::io::parquet_reader_options::builder().build());

      auto const row_group_indices = reader->all_row_groups(options);
      ASSERT_EQ(row_group_indices.size(), 2);

      auto const exact = reader->dictionary_pages_byte_ranges(row_group_indices, options);
      auto const unbounded =
        reader->dictionary_pages_byte_ranges_include_unbounded(row_group_indices, options);

      // RG 0's range is only a bound once its dictionary_page_offset is hidden. RG 1 fell back, so
      // it has nothing to prune with either way.
      ASSERT_EQ(unbounded.size(), 2);
      EXPECT_EQ(unbounded[0].is_exact, not hide_offsets);
      EXPECT_GT(unbounded[0].byte_range.size(), 0);
      EXPECT_EQ(unbounded[1].byte_range.size(), 0);

      // Empty the upper-bound ranges in place, since each entry maps to a column chunk, and expect
      // no ranges at all when nothing is left
      auto bounded = std::vector<cudf::io::text::byte_range_info>{};
      std::ranges::transform(unbounded, std::back_inserter(bounded), [](auto const& r) {
        return r.is_exact ? r.byte_range : cudf::io::text::byte_range_info{};
      });
      if (std::ranges::all_of(bounded, [](auto const& r) { return r.size() == 0; })) {
        bounded.clear();
      }

      EXPECT_TRUE(std::ranges::equal(bounded, exact, [](auto const& lhs, auto const& rhs) {
        return lhs.offset() == rhs.offset() and lhs.size() == rhs.size();
      }));

      // With hidden offsets there are no exact ranges, so there is nothing to prune with
      if (hide_offsets) {
        EXPECT_TRUE(exact.empty());
        continue;
      }

      // Prune with the exact ranges. RG 1 has no dictionary to prune with, so only an absent
      // literal prunes RG 0.
      auto const mr = cudf::get_current_device_resource_ref();
      EXPECT_EQ(filter_row_groups_with_dictionaries(*datasource, *reader, options, stream, mr),
                (std::vector<cudf::size_type>{0, 1}));
      EXPECT_EQ(
        filter_row_groups_with_dictionaries(*datasource, *reader, absent_options, stream, mr),
        (std::vector<cudf::size_type>{1}));
    }
  }
}

TEST_F(HybridScanFiltersTest, FilterRowGroupsWithBloomFiltersValidatesBitsets)
{
  srand(0xb10f);
  using T = uint32_t;

  // 4 row groups. cuDF's Parquet writer does not emit bloom filters, but the bitsets passed to
  // `filter_row_groups_with_bloom_filters` are validated regardless
  auto const& file_buffer = std::get<1>(create_parquet_with_stats<T, 1>());

  auto const stream  = cudf::get_default_stream();
  auto literal_value = cudf::numeric_scalar<T>(T{42}, true, stream);
  auto literal       = cudf::ast::literal(literal_value);
  auto col_ref       = cudf::ast::column_name_reference("col0");
  auto filter        = cudf::ast::operation(cudf::ast::ast_operator::EQUAL, col_ref, literal);
  auto options       = cudf::io::parquet_reader_options::builder().filter(filter).build();

  auto const datasource    = cudf::io::datasource::create(cudf::host_span<std::byte const>(
    reinterpret_cast<std::byte const*>(file_buffer.data()), file_buffer.size()));
  auto const footer_buffer = cudf::io::parquet::fetch_footer_to_host(*datasource);
  auto const reader        = std::make_unique<cudf::io::parquet::experimental::hybrid_scan_reader>(
    cudf::host_span<uint8_t const>{static_cast<uint8_t const*>(footer_buffer->data()),
                                          footer_buffer->size()},
    options);
  auto const row_groups = reader->all_row_groups(options);
  ASSERT_EQ(row_groups.size(), 4);

  // One bitset span per row group for the single equality predicate column
  auto const buffer = cudf::detail::make_zeroed_device_buffer<uint8_t>(
    256, stream, cudf::get_current_device_resource_ref());
  auto const* base = buffer.data();
  auto const spans = [&](std::size_t offset, std::size_t size) {
    return std::vector<cudf::device_span<uint8_t const>>(
      row_groups.size(), cudf::device_span<uint8_t const>{base + offset, size});
  };

  // Empty spans mean "no bloom filter" and keep every row group
  EXPECT_EQ(reader->filter_row_groups_with_bloom_filters(spans(0, 0), row_groups, options, stream),
            row_groups);
  // An all-zero bitset holds no values, so every row group is pruned
  EXPECT_TRUE(
    reader->filter_row_groups_with_bloom_filters(spans(0, 64), row_groups, options, stream)
      .empty());
  // Sizes that are not a multiple of 32 bytes are rejected (e.g. most header-included ranges)
  EXPECT_THROW(std::ignore = reader->filter_row_groups_with_bloom_filters(
                 spans(0, 47), row_groups, options, stream),
               std::invalid_argument);
  // Bitsets must be 32-byte aligned
  EXPECT_THROW(std::ignore = reader->filter_row_groups_with_bloom_filters(
                 spans(15, 32), row_groups, options, stream),
               std::invalid_argument);
}
