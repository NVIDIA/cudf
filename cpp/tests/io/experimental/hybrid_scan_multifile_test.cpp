/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "hybrid_scan_common.hpp"
#include "hybrid_scan_multifile_composer.hpp"
#include "tests/io/parquet_common.hpp"

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/table_utilities.hpp>

#include <cudf/ast/expressions.hpp>
#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/io/experimental/hybrid_scan.hpp>
#include <cudf/io/experimental/hybrid_scan_multifile.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/io/parquet_io_utils.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cuda/iterator>

#include <algorithm>
#include <cstddef>
#include <iterator>
#include <memory>
#include <numeric>
#include <random>
#include <ranges>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {

using cudf::io::parquet::experimental::use_data_page_mask;

/**
 * @brief Helper to test multifile hybrid scan single-shot materialization
 *
 * Writes the input table to multiple parquet sources and compares filter, payload, and all-column
 * materialization output with the regular multi-source parquet reader. The filter expression is
 * `col0 >= literal_value`.
 *
 * @note The first column in the input table must be constructed with
 * `cudf::test::ascending<uint32_t>()`
 */
template <int num_sources = 2, int num_rows = num_ordered_rows>
void test_hybrid_scan_multifile(std::vector<cudf::column_view> const& columns,
                                bool case_sensitive_names = true,
                                uint32_t literal_value    = 100)
{
  auto const table = cudf::table_view{columns};
  cudf::io::table_input_metadata expected_metadata(table);
  expected_metadata.column_metadata[0].set_name("col0");

  std::vector<std::vector<char>> parquet_buffers(num_sources);
  for (auto& parquet_buffer : parquet_buffers) {
    auto out_opts =
      cudf::io::parquet_writer_options::builder(cudf::io::sink_info{&parquet_buffer}, table)
        .metadata(expected_metadata)
        .row_group_size_rows(num_rows)
        .max_page_size_rows(page_size_for_ordered_tests)
        .compression(cudf::io::compression_type::AUTO)
        .dictionary_policy(cudf::io::dictionary_policy::ALWAYS)
        .stats_level(cudf::io::statistics_freq::STATISTICS_COLUMN);
    cudf::io::write_parquet(out_opts);
  }

  auto scalar    = cudf::numeric_scalar<uint32_t>(literal_value);
  auto literal   = cudf::ast::literal(scalar);
  auto col_ref_0 = cudf::ast::column_name_reference(case_sensitive_names ? "col0" : "CoL0");
  auto filter_expression =
    cudf::ast::operation(cudf::ast::ast_operator::GREATER_EQUAL, col_ref_0, literal);

  auto const stream = cudf::get_default_stream();
  auto const mr     = cudf::get_current_device_resource_ref();
  auto source_info  = build_source_info(parquet_buffers);

  auto const expected_options = cudf::io::parquet_reader_options::builder(source_info)
                                  .filter(filter_expression)
                                  .case_sensitive_names(case_sensitive_names)
                                  .build();
  auto const expected = cudf::io::read_parquet(expected_options, stream, mr);

  auto const [filter_table, payload_table] =
    hybrid_scan_multifile(source_info, filter_expression, {}, case_sensitive_names, stream, mr);

  auto const all_table = hybrid_scan_multifile_single_step(
    source_info, filter_expression, {}, case_sensitive_names, stream, mr);

  auto const [chunked_filter_table, chunked_payload_table] = chunked_hybrid_scan_multifile(
    source_info, filter_expression, {}, case_sensitive_names, stream, mr);

  auto const [sparse_filter_table, sparse_payload_table] = chunked_sparse_hybrid_scan_multifile(
    source_info, filter_expression, {}, case_sensitive_names, stream, mr);

  auto const chunked_all_table = chunked_hybrid_scan_multifile_single_step(
    source_info, filter_expression, {}, case_sensitive_names, stream, mr);

  CUDF_TEST_EXPECT_TABLES_EQUIVALENT(expected.tbl->select({0}), filter_table->view());
  CUDF_TEST_EXPECT_TABLES_EQUIVALENT(expected.tbl->select({0}), chunked_filter_table->view());
  CUDF_TEST_EXPECT_TABLES_EQUIVALENT(expected.tbl->select({0}), sparse_filter_table->view());
  CUDF_TEST_EXPECT_TABLES_EQUIVALENT(chunked_filter_table->view(), sparse_filter_table->view());

  auto payload_column_indices = std::vector<cudf::size_type>(columns.size() - 1);
  std::iota(payload_column_indices.begin(), payload_column_indices.end(), 1);
  CUDF_TEST_EXPECT_TABLES_EQUIVALENT(expected.tbl->select(payload_column_indices),
                                     payload_table->view());
  CUDF_TEST_EXPECT_TABLES_EQUIVALENT(expected.tbl->select(payload_column_indices),
                                     chunked_payload_table->view());
  CUDF_TEST_EXPECT_TABLES_EQUIVALENT(expected.tbl->select(payload_column_indices),
                                     sparse_payload_table->view());
  CUDF_TEST_EXPECT_TABLES_EQUIVALENT(chunked_payload_table->view(), sparse_payload_table->view());
  CUDF_TEST_EXPECT_TABLES_EQUIVALENT(expected.tbl->view(), all_table->view());
  CUDF_TEST_EXPECT_TABLES_EQUIVALENT(expected.tbl->view(), chunked_all_table->view());
}

}  // namespace

struct HybridScanMultifileTest : public cudf::test::BaseFixture {};

TEST_F(HybridScanMultifileTest, EmptyResult)
{
  std::mt19937 gen(0xc0c0a);

  auto col0 = testdata::ascending<uint32_t>();
  auto col1 = make_list_str_column(gen, false, false);
  auto col2 = make_list_str_column(gen, false, true);
  auto col3 = make_list_str_column(gen, true, false);
  auto col4 = make_list_str_column(gen, true, true);

  auto constexpr literal_value = static_cast<uint32_t>(num_ordered_rows);
  test_hybrid_scan_multifile({col0, *col1, *col2, *col3, *col4}, false, literal_value);
}

TEST_F(HybridScanMultifileTest, MaterializeLists)
{
  std::mt19937 gen(0xadd);

  auto constexpr num_rows          = num_ordered_rows;
  auto constexpr lists_per_row     = 2;
  auto constexpr max_vals_per_list = 3;

  auto col0 = testdata::ascending<uint32_t>();
  auto col1 = make_parquet_list_col<int32_t>(gen, num_rows, max_vals_per_list, true);
  auto col2 =
    make_parquet_list_list_col<int32_t>(0, num_rows, lists_per_row, max_vals_per_list, true);
  auto col3 = make_parquet_list_col<int32_t>(gen, num_rows, max_vals_per_list, false);
  auto col4 =
    make_parquet_list_list_col<int32_t>(0, num_rows, lists_per_row, max_vals_per_list, false);
  auto col5 = make_parquet_list_list_col<bool>(0, num_rows, lists_per_row, max_vals_per_list, true);

  test_hybrid_scan_multifile({col0, *col1, *col2, *col3, *col4, *col5});
}

TEST_F(HybridScanMultifileTest, MaterializeListsOfStrings)
{
  std::mt19937 gen(0xc0c0a);

  auto col0 = testdata::ascending<uint32_t>();
  auto col1 = make_list_str_column(gen, false, false);
  auto col2 = make_list_str_column(gen, false, true);
  auto col3 = make_list_str_column(gen, true, false);
  auto col4 = make_list_str_column(gen, true, true);

  test_hybrid_scan_multifile({col0, *col1, *col2, *col3, *col4}, false);
}

TEST_F(HybridScanMultifileTest, PrependIndexColumns)
{
  using T = int32_t;
  using cudf::io::parquet::experimental::use_data_page_mask;

  // Small single-column table with sequence values [0, 10)
  auto constexpr num_rows    = 10;
  auto constexpr num_sources = 3;
  auto values                = cuda::counting_iterator<T>{0};
  cudf::test::fixed_width_column_wrapper<T> col0(values, values + num_rows);
  auto const table = cudf::table_view{{col0, col0}};

  cudf::io::table_input_metadata expected_metadata(table);
  expected_metadata.column_metadata[0].set_name("col0");
  expected_metadata.column_metadata[1].set_name("col1");

  // Write the table once and reference the same file for all sources
  auto const parquet_filepath = temp_env->get_temp_filepath("PrependIndexColumns.parquet");
  {
    auto out_opts =
      cudf::io::parquet_writer_options::builder(cudf::io::sink_info{parquet_filepath}, table)
        .metadata(expected_metadata)
        .build();
    cudf::io::write_parquet(out_opts);
  }

  // Filtering AST - col0 % 2 == 0, removes odd rows (half the rows) from each source
  auto two_scalar     = cudf::numeric_scalar<T>(2);
  auto two_literal    = cudf::ast::literal(two_scalar);
  auto zero_scalar    = cudf::numeric_scalar<T>(0);
  auto zero_literal   = cudf::ast::literal(zero_scalar);
  auto col_ref_0      = cudf::ast::column_name_reference("col0");
  auto mod_expression = cudf::ast::operation(cudf::ast::ast_operator::MOD, col_ref_0, two_literal);
  auto filter_expression =
    cudf::ast::operation(cudf::ast::ast_operator::EQUAL, mod_expression, zero_literal);

  // Build expected table with source and row index columns
  auto const source_index =
    cudf::detail::make_counting_transform_iterator(0, [](cudf::size_type i) { return i / 5; });
  auto const expected_source_index = cudf::test::fixed_width_column_wrapper<cudf::size_type>(
    source_index, source_index + num_sources * 5);

  auto const row_index = cudf::detail::make_counting_transform_iterator(
    0, [](cudf::size_type i) -> size_t { return (i % 5) * 2; });
  auto const expected_row_index =
    cudf::test::fixed_width_column_wrapper<size_t>(row_index, row_index + num_sources * 5);

  auto const filtered_values = cudf::detail::make_counting_transform_iterator(
    0, [](cudf::size_type i) -> T { return static_cast<T>((i % 5) * 2); });
  auto const expected_values =
    cudf::test::fixed_width_column_wrapper<T>(filtered_values, filtered_values + num_sources * 5);

  auto const expected_table =
    cudf::table_view{{expected_source_index, expected_row_index, expected_values}};

  // Hybrid scan multifile reader options
  auto const options = cudf::io::parquet_reader_options::builder()
                         .filter(filter_expression)
                         .prepend_source_index_column(true)
                         .prepend_row_index_column(true)
                         .build();

  auto const parquet_filepaths = std::vector<std::string>(num_sources, parquet_filepath);
  auto inputs                  = multifile_inputs(cudf::io::source_info(parquet_filepaths));
  auto reader =
    cudf::io::parquet::experimental::hybrid_scan_multifile{inputs.footer_byte_spans, options};

  auto const stream = cudf::get_default_stream();
  auto const mr     = cudf::get_current_device_resource_ref();

  auto const row_group_indices = reader.all_row_groups(options);
  auto row_mask                = reader.build_all_true_row_mask(row_group_indices, stream, mr);

  // Materialize filter column prepended with index columns
  auto filter_column_chunks = fetch_multisource_device_data(
    inputs, reader.filter_column_chunks_byte_ranges(row_group_indices, options), stream, mr);
  auto row_mask_view = row_mask->mutable_view();
  auto filter_result = reader.materialize_filter_columns(row_group_indices,
                                                         filter_column_chunks.flat_spans,
                                                         row_mask_view,
                                                         use_data_page_mask::NO,
                                                         options,
                                                         stream,
                                                         mr);

  ASSERT_EQ(filter_result.tbl->num_columns(), 3);
  CUDF_TEST_EXPECT_TABLES_EQUIVALENT(expected_table, filter_result.tbl->view());

  // Materialize payload column (no prepended index columns)
  auto payload_column_chunks = fetch_multisource_device_data(
    inputs, reader.payload_column_chunks_byte_ranges(row_group_indices, options), stream, mr);
  auto payload_result = reader.materialize_payload_columns(row_group_indices,
                                                           payload_column_chunks.flat_spans,
                                                           row_mask->view(),
                                                           use_data_page_mask::NO,
                                                           options,
                                                           stream,
                                                           mr);
  ASSERT_EQ(payload_result.tbl->num_columns(), 1);
  // col1 (payload) must be identical to col0 (filter) with the same row_mask
  CUDF_TEST_EXPECT_TABLES_EQUIVALENT(expected_table.select({2}), payload_result.tbl->view());
}

TEST_F(HybridScanMultifileTest, MaterializeStructs)
{
  std::mt19937 gen(0xbaLL);

  auto constexpr num_rows = num_ordered_rows;

  auto col0 = testdata::ascending<uint32_t>();

  std::bernoulli_distribution bn(0.7f);
  auto valids =
    cudf::detail::make_counting_transform_iterator(0, [&](int index) { return bn(gen); });
  auto struct_valids_iter =
    cudf::detail::make_counting_transform_iterator(0, [&](int index) { return index % 121; });
  std::vector<bool> struct_valids(num_rows);
  std::copy(struct_valids_iter, struct_valids_iter + num_rows, struct_valids.begin());

  std::vector<std::string> strings{
    "abc", "x", "bananas", "gpu", "minty", "backspace", "", "cayenne", "turbine", "soft"};
  std::uniform_int_distribution<int> uni(0, strings.size() - 1);
  auto string_iter = cudf::detail::make_counting_transform_iterator(
    0, [&](cudf::size_type idx) { return strings[uni(gen)]; });

  auto values    = cuda::counting_iterator<int>{0};
  auto col1_list = make_list_str_column(gen, true, true);
  cudf::test::fixed_width_column_wrapper<int> col1_ints(values, values + num_rows, valids);
  cudf::test::fixed_width_column_wrapper<float> col1_floats(values, values + num_rows);
  std::vector<std::unique_ptr<cudf::column>> col1_children;
  col1_children.push_back(std::move(col1_list));
  col1_children.push_back(col1_ints.release());
  col1_children.push_back(col1_floats.release());
  cudf::test::structs_column_wrapper _col1(std::move(col1_children), struct_valids);
  auto col1 = cudf::purge_nonempty_nulls(_col1);

  auto col2_str = cudf::test::strings_column_wrapper{string_iter, string_iter + num_rows, valids};
  auto col2_str_non_nullable =
    cudf::test::strings_column_wrapper{string_iter, string_iter + num_rows};
  auto col2_bool = cudf::test::fixed_width_column_wrapper<bool>(values, values + num_rows, valids);
  std::vector<std::unique_ptr<cudf::column>> col2_children;
  col2_children.push_back(col2_str.release());
  col2_children.push_back(col2_str_non_nullable.release());
  col2_children.push_back(col2_bool.release());
  cudf::test::structs_column_wrapper _col2(std::move(col2_children));
  auto col2 = cudf::purge_nonempty_nulls(_col2);

  test_hybrid_scan_multifile({col0, *col1, *col2});
}

TEST_F(HybridScanMultifileTest, SparseDictionaryEncodedPages)
{
  auto constexpr num_sources          = 2;
  auto const& [table, parquet_buffer] = create_parquet_with_stats<uint32_t, 1>();
  auto const payload_table            = table->view().select({2});
  auto parquet_buffers                = std::vector<std::vector<char>>(num_sources, parquet_buffer);

  auto const source_info = build_source_info(parquet_buffers);
  auto const reader_options =
    cudf::io::parquet_reader_options::builder().column_names({"col2"}).build();
  auto inputs = multifile_inputs(source_info);
  auto reader = cudf::io::parquet::experimental::hybrid_scan_multifile{inputs.footer_byte_spans,
                                                                       reader_options};
  setup_page_indexes(reader, inputs);

  // Retain only the first data page of every other row group
  auto const is_row_retained = [](int64_t row) {
    return row % (2 * page_size_for_ordered_tests) < page_size_for_ordered_tests / 5;
  };
  auto const row_groups = reader.all_row_groups(reader_options);
  auto row_mask_values =
    cudf::detail::make_counting_transform_iterator(cudf::size_type{0}, is_row_retained);
  auto row_mask = cudf::test::fixed_width_column_wrapper<bool>(
    row_mask_values, row_mask_values + reader.total_rows_in_row_groups(row_groups));
  auto const stream = cudf::get_default_stream();
  auto const mr     = cudf::get_current_device_resource_ref();

  auto const page_ranges =
    reader.payload_pages_byte_ranges(row_groups, row_mask, reader_options, stream);

  // Expect exact page byte ranges: the dictionary page is kept only along with a data page and
  // pruned pages have empty byte ranges
  auto expected_ranges = std::vector<std::pair<int64_t, int64_t>>{};
  auto row_offset      = int64_t{0};
  for (auto const& metadata : reader.parquet_metadatas()) {
    for (auto const& row_group : metadata->row_groups) {
      auto const& column_chunk = row_group.columns[2];
      ASSERT_TRUE(column_chunk.offset_index.has_value());
      ASSERT_GT(column_chunk.meta_data.dictionary_page_offset, 0);
      auto const& page_locations  = column_chunk.offset_index->page_locations;
      auto const is_page_retained = [&](auto const& page) {
        return is_row_retained(row_offset + page.first_row_index);
      };
      auto const dict_offset = column_chunk.meta_data.dictionary_page_offset;
      expected_ranges.emplace_back(dict_offset,
                                   std::ranges::any_of(page_locations, is_page_retained)
                                     ? column_chunk.meta_data.data_page_offset - dict_offset
                                     : 0);
      std::ranges::transform(page_locations, std::back_inserter(expected_ranges), [&](auto page) {
        return std::pair<int64_t, int64_t>{page.offset,
                                           is_page_retained(page) ? page.compressed_page_size : 0};
      });
      row_offset += row_group.num_rows;
    }
  }
  auto actual_ranges = std::vector<std::pair<int64_t, int64_t>>{};
  std::ranges::transform(page_ranges.first, std::back_inserter(actual_ranges), [](auto range) {
    return std::pair{range.offset(), range.size()};
  });
  EXPECT_EQ(expected_ranges, actual_ranges);

  auto page_data = fetch_multisource_device_data(inputs, page_ranges, stream, mr);
  reader.setup_chunking_for_payload_pages(
    0, 0, row_groups, row_mask, page_data.flat_spans, reader_options, stream, mr);

  ASSERT_TRUE(reader.has_next_table_chunk());
  auto const result = reader.materialize_payload_columns_chunk(row_mask);
  EXPECT_FALSE(reader.has_next_table_chunk());

  auto const input =
    cudf::concatenate(std::vector<cudf::table_view>(num_sources, payload_table), stream, mr);
  auto const expected = cudf::apply_retention_mask(input->view(), row_mask, stream, mr);
  CUDF_TEST_EXPECT_TABLES_EQUIVALENT(expected->view(), result.tbl->view());
}

TEST_F(HybridScanMultifileTest, SparsePayloadWithAsymmetricRowGroupOrdering)
{
  using T = uint32_t;

  auto parquet_buffers = std::vector<std::vector<char>>{};
  parquet_buffers.emplace_back(std::get<1>(create_parquet_with_stats<T, 1>()));
  // Name the descending column `col0` so this source retains earlier row groups.
  parquet_buffers.emplace_back(std::get<1>(create_parquet_with_stats<T, 1>(
    100, cudf::io::compression_type::AUTO, {"col0", "col1", "col2"}, {1, 0, 2})));

  auto const source_info = build_source_info(parquet_buffers);
  auto const stream      = cudf::get_default_stream();
  auto const mr          = cudf::get_current_device_resource_ref();
  auto scalar            = cudf::numeric_scalar<T>(75);
  auto literal           = cudf::ast::literal(scalar);
  auto col_ref           = cudf::ast::column_name_reference("col0");
  auto filter_expression =
    cudf::ast::operation(cudf::ast::ast_operator::GREATER_EQUAL, col_ref, literal);
  auto const options =
    cudf::io::parquet_reader_options::builder().filter(filter_expression).build();

  auto inputs = multifile_inputs(source_info);
  auto reader =
    cudf::io::parquet::experimental::hybrid_scan_multifile{inputs.footer_byte_spans, options};
  auto const row_groups =
    reader.filter_row_groups_with_stats(reader.all_row_groups(options), options, stream);
  EXPECT_EQ(row_groups, (std::vector<std::vector<cudf::size_type>>{{1, 2, 3}, {0, 1, 2}}));

  auto const expected = cudf::io::read_parquet(
    cudf::io::parquet_reader_options::builder(source_info).filter(filter_expression), stream, mr);
  auto const [filter_table, payload_table] =
    chunked_sparse_hybrid_scan_multifile(source_info, filter_expression, {}, true, stream, mr);

  CUDF_TEST_EXPECT_TABLES_EQUIVALENT(expected.tbl->select({0}), filter_table->view());
  CUDF_TEST_EXPECT_TABLES_EQUIVALENT(expected.tbl->select({1, 2}), payload_table->view());
}

TEST_F(HybridScanMultifileTest, SparsePayloadEmptyAndAllPrunedPageData)
{
  using T = uint32_t;

  // Create two sources with page indexes for sparse payload materialization.
  auto file_buffers = std::vector<std::vector<char>>{};
  file_buffers.emplace_back(std::get<1>(create_parquet_with_stats<T, 1, false>()));
  file_buffers.emplace_back(std::get<1>(create_parquet_with_stats<T, 1, false>()));
  auto inputs = multifile_inputs(build_source_info(file_buffers));

  auto const options = cudf::io::parquet_reader_options::builder().column_names({"col1"}).build();
  auto const stream  = cudf::get_default_stream();
  auto const mr      = cudf::get_current_device_resource_ref();

  // Empty row-group selection accepts an empty outer page-data span.
  {
    auto reader = std::make_unique<cudf::io::parquet::experimental::hybrid_scan_multifile>(
      inputs.footer_byte_spans, options);
    auto const row_groups =
      std::vector<std::vector<cudf::size_type>>(inputs.footer_byte_spans.size());
    auto const empty_page_data = std::vector<cudf::device_span<uint8_t const>>{};
    auto false_scalar          = cudf::numeric_scalar<bool>{false};
    auto row_mask              = cudf::make_column_from_scalar(false_scalar, 0);

    EXPECT_NO_THROW(reader->setup_chunking_for_payload_pages(
      0, 0, row_groups, row_mask->view(), empty_page_data, options, stream, mr));
    ASSERT_TRUE(reader->has_next_table_chunk());
    auto const result = reader->materialize_payload_columns_chunk(row_mask->view());
    EXPECT_EQ(result.tbl->num_rows(), 0);
    EXPECT_EQ(result.metadata.num_input_row_groups, 0);
    EXPECT_FALSE(reader->has_next_table_chunk());
  }

  // An empty outer span is invalid when the selected row groups contain pages.
  {
    auto reader = std::make_unique<cudf::io::parquet::experimental::hybrid_scan_multifile>(
      inputs.footer_byte_spans, options);
    setup_page_indexes(*reader, inputs);

    auto const row_groups      = reader->all_row_groups(options);
    auto const row_mask        = reader->build_all_true_row_mask(row_groups, stream, mr);
    auto const empty_page_data = std::vector<cudf::device_span<uint8_t const>>{};

    EXPECT_THROW(reader->setup_chunking_for_payload_pages(
                   0, 0, row_groups, row_mask->view(), empty_page_data, options, stream, mr),
                 cudf::logic_error);
  }

  // An all-false row mask prunes every page and yields an empty payload table.
  {
    auto reader = std::make_unique<cudf::io::parquet::experimental::hybrid_scan_multifile>(
      inputs.footer_byte_spans, options);
    setup_page_indexes(*reader, inputs);

    auto const row_groups = reader->all_row_groups(options);
    auto false_scalar     = cudf::numeric_scalar<bool>{false};
    auto row_mask =
      cudf::make_column_from_scalar(false_scalar, reader->total_rows_in_row_groups(row_groups));
    auto const page_ranges =
      reader->payload_pages_byte_ranges(row_groups, row_mask->view(), options, stream);

    ASSERT_FALSE(page_ranges.first.empty());
    EXPECT_TRUE(std::all_of(page_ranges.first.begin(),
                            page_ranges.first.end(),
                            [](auto const& range) { return range.is_empty(); }));
    auto const all_pruned_page_data =
      std::vector<cudf::device_span<uint8_t const>>(page_ranges.first.size());
    reader->setup_chunking_for_payload_pages(
      0, 0, row_groups, row_mask->view(), all_pruned_page_data, options, stream, mr);
    ASSERT_TRUE(reader->has_next_table_chunk());
    auto const result = reader->materialize_payload_columns_chunk(row_mask->view());
    EXPECT_EQ(result.tbl->num_rows(), 0);
    EXPECT_EQ(result.tbl->num_columns(), 1);
    // Two sources with four row groups each
    EXPECT_EQ(result.metadata.num_input_row_groups, 8);
    EXPECT_FALSE(reader->has_next_table_chunk());
  }
}

TEST_F(HybridScanMultifileTest, AllColumnsPreservesRequiredNullability)
{
  auto const& [input_table, parquet_buffer] = create_parquet_with_stats<int64_t, 1>();
  auto const parquet_buffers                = std::vector<std::vector<char>>{parquet_buffer};
  auto const source_info                    = build_source_info(parquet_buffers);
  auto const options                        = cudf::io::parquet_reader_options::builder().build();
  auto inputs                               = multifile_inputs(source_info);
  auto reader =
    cudf::io::parquet::experimental::hybrid_scan_multifile{inputs.footer_byte_spans, options};

  // Check footer metadata
  ASSERT_EQ(reader.parquet_metadatas().front()->schema[1].repetition_type,
            cudf::io::parquet::FieldRepetitionType::REQUIRED);

  // Materialize all columns
  auto const row_groups = reader.all_row_groups(options);
  auto const stream     = cudf::get_default_stream();
  auto const mr         = cudf::get_current_device_resource_ref();
  auto column_data      = fetch_multisource_device_data(
    inputs, reader.all_column_chunks_byte_ranges(row_groups, options), stream, mr);
  auto const result =
    reader.materialize_all_columns(row_groups, column_data.flat_spans, options, stream, mr);

  // Check results
  EXPECT_FALSE(result.tbl->view().column(0).nullable());
  CUDF_TEST_EXPECT_TABLES_EQUAL(input_table->view(), result.tbl->view());
}

TEST_F(HybridScanMultifileTest, MismatchedSchemaNullabilityDoesNotLeakIntoMetadata)
{
  // The first source has REQUIRED columns and the second one has the same columns, reordered and
  // nullable. The output must be nullable, but the metadata handed back by the reader must keep
  // reporting the repetition types that were read from the file footers, both before and after
  // materialization.
  auto const& buffer_a = std::get<1>(create_parquet_with_stats<int64_t, 1>());
  auto const& buffer_b = std::get<1>(create_parquet_with_stats<int64_t, 1, true, true>(
    100, cudf::io::compression_type::AUTO, {"col2", "col0", "col1"}, {2, 0, 1}));

  auto const parquet_buffers = std::vector<std::vector<char>>{buffer_a, buffer_b};
  auto const source_info     = build_source_info(parquet_buffers);
  auto inputs                = multifile_inputs(source_info);
  auto const stream          = cudf::get_default_stream();
  auto const mr              = cudf::get_current_device_resource_ref();

  auto const expected =
    cudf::io::read_parquet(cudf::io::parquet_reader_options::builder(source_info)
                             .allow_mismatched_pq_schemas(true)
                             .column_names({"col0", "col1", "col2"})
                             .build(),
                           stream,
                           mr);

  auto const options =
    cudf::io::parquet_reader_options::builder().allow_mismatched_pq_schemas(true).build();
  auto reader =
    cudf::io::parquet::experimental::hybrid_scan_multifile{inputs.footer_byte_spans, options};

  // `col0` is REQUIRED in the first source, and stays REQUIRED in the reported metadata even
  // though the second source declares it nullable
  auto const col0_repetition_type = [](auto const& metadatas) {
    return metadatas.front()->schema[1].repetition_type;
  };
  ASSERT_EQ(reader.parquet_metadatas().front()->schema[1].name, "col0");
  EXPECT_EQ(col0_repetition_type(reader.parquet_metadatas()),
            cudf::io::parquet::FieldRepetitionType::REQUIRED);

  auto const row_groups = reader.all_row_groups(options);
  auto column_data      = fetch_multisource_device_data(
    inputs, reader.all_column_chunks_byte_ranges(row_groups, options), stream, mr);
  auto const result =
    reader.materialize_all_columns(row_groups, column_data.flat_spans, options, stream, mr);

  CUDF_TEST_EXPECT_TABLES_EQUAL(expected.tbl->view(), result.tbl->view());
  EXPECT_TRUE(result.tbl->view().column(0).nullable());
  EXPECT_TRUE(result.metadata.schema_info[0].is_nullable);

  // Materializing must not have rewritten the reported repetition type
  auto const metadatas = reader.parquet_metadatas();
  EXPECT_EQ(col0_repetition_type(metadatas), cudf::io::parquet::FieldRepetitionType::REQUIRED);

  // A reader built from that metadata must produce the same table, i.e. no fabricated nullability
  // carried over from the first reader
  auto reader_from_metadata = cudf::io::parquet::experimental::hybrid_scan_multifile{
    copy_parquet_metadatas(metadatas), options};
  auto downstream_column_data = fetch_multisource_device_data(
    inputs, reader_from_metadata.all_column_chunks_byte_ranges(row_groups, options), stream, mr);
  auto const downstream_result = reader_from_metadata.materialize_all_columns(
    row_groups, downstream_column_data.flat_spans, options, stream, mr);

  CUDF_TEST_EXPECT_TABLES_EQUAL(expected.tbl->view(), downstream_result.tbl->view());
  EXPECT_EQ(col0_repetition_type(reader_from_metadata.parquet_metadatas()),
            cudf::io::parquet::FieldRepetitionType::REQUIRED);

  // Same for a reader sharing pre-parsed metadata: the promotion stays in the reader
  auto const shared_metadata =
    cudf::io::parquet::experimental::hybrid_scan_metadata{inputs.footer_byte_spans};
  auto reader_from_handles =
    cudf::io::parquet::experimental::hybrid_scan_multifile{shared_metadata, options};
  auto handles_column_data = fetch_multisource_device_data(
    inputs, reader_from_handles.all_column_chunks_byte_ranges(row_groups, options), stream, mr);
  auto const handles_result = reader_from_handles.materialize_all_columns(
    row_groups, handles_column_data.flat_spans, options, stream, mr);

  CUDF_TEST_EXPECT_TABLES_EQUAL(expected.tbl->view(), handles_result.tbl->view());
  EXPECT_EQ(shared_metadata.parquet_metadata(0)->schema[1].repetition_type,
            cudf::io::parquet::FieldRepetitionType::REQUIRED);
}

TEST_F(HybridScanMultifileTest, ReadColumnsFromMismatchedSchemas)
{
  using T = cudf::timestamp_ms;

  // Create two sources with mismatched schemas
  auto const& buffer_a = std::get<1>(create_parquet_with_stats<T, 1>());
  auto const& buffer_b = std::get<1>(create_parquet_with_stats<T, 1>(
    100, cudf::io::compression_type::AUTO, {"col2", "col0", "col1"}, {2, 0, 1}));

  auto const parquet_buffers = std::vector<std::vector<char>>{buffer_a, buffer_b};
  auto const source_info     = build_source_info(parquet_buffers);
  auto inputs                = multifile_inputs(source_info);
  auto const stream          = cudf::get_default_stream();
  auto const mr              = cudf::get_current_device_resource_ref();

  // Read ms timestamps as us so that page statistics need scaling in every source
  auto const timestamp_type = cudf::data_type{cudf::type_id::TIMESTAMP_MICROSECONDS};

  // Reading mismatched schemas must be opted into, even without a column projection
  EXPECT_THROW(cudf::io::parquet::experimental::hybrid_scan_multifile(
                 inputs.footer_byte_spans, cudf::io::parquet_reader_options::builder().build()),
               cudf::logic_error);

  // Expected table from the regular reader
  auto const expected =
    cudf::io::read_parquet(cudf::io::parquet_reader_options::builder(source_info)
                             .allow_mismatched_pq_schemas(true)
                             .column_names({"col0", "col1", "col2"})
                             .timestamp_type(timestamp_type)
                             .build(),
                           stream,
                           mr);

  auto options = cudf::io::parquet_reader_options::builder()
                   .allow_mismatched_pq_schemas(true)
                   .timestamp_type(timestamp_type)
                   .build();
  auto reader =
    cudf::io::parquet::experimental::hybrid_scan_multifile{inputs.footer_byte_spans, options};
  auto const row_groups = reader.all_row_groups(options);

  // Single step materialize with hybrid scan
  {
    auto column_data = fetch_multisource_device_data(
      inputs, reader.all_column_chunks_byte_ranges(row_groups, options), stream, mr);
    auto const result =
      reader.materialize_all_columns(row_groups, column_data.flat_spans, options, stream, mr);
    CUDF_TEST_EXPECT_TABLES_EQUAL(expected.tbl->view(), result.tbl->view());
  }

  // Two step materialize with hybrid scan, pruning pages with per-source mapped page indexes
  {
    auto literal_value = cudf::timestamp_scalar<cudf::timestamp_us>(
      cudf::timestamp_us{cudf::duration_us{4'900'000}}, true);
    auto literal = cudf::ast::literal(literal_value);
    auto col_ref = cudf::ast::column_name_reference("col0");
    auto filter  = cudf::ast::operation(cudf::ast::ast_operator::LESS, col_ref, literal);

    options.set_filter(filter);
    reader.reset_column_selection();

    auto const expected_filtered =
      cudf::io::read_parquet(cudf::io::parquet_reader_options::builder(source_info)
                               .allow_mismatched_pq_schemas(true)
                               .column_names({"col0", "col1", "col2"})
                               .timestamp_type(timestamp_type)
                               .filter(filter)
                               .build(),
                             stream,
                             mr);

    setup_page_indexes(reader, inputs);
    auto row_mask = reader.build_row_mask_with_page_index_stats(row_groups, options, stream, mr);
    auto row_mask_view = row_mask->mutable_view();

    // `col0` is 0..19999 ms (read as us), so only the first 5 of the 20 pages in each source can
    // satisfy `col0 < 4900 ms`
    EXPECT_EQ(std::ranges::count(cudf::test::to_host<bool>(row_mask->view()).first, true),
              2 * page_size_for_ordered_tests);

    auto filter_column_chunks = fetch_multisource_device_data(
      inputs, reader.filter_column_chunks_byte_ranges(row_groups, options), stream, mr);
    auto const filter_result = reader.materialize_filter_columns(row_groups,
                                                                 filter_column_chunks.flat_spans,
                                                                 row_mask_view,
                                                                 use_data_page_mask::YES,
                                                                 options,
                                                                 stream,
                                                                 mr);

    auto payload_column_chunks = fetch_multisource_device_data(
      inputs, reader.payload_column_chunks_byte_ranges(row_groups, options), stream, mr);
    auto const payload_result = reader.materialize_payload_columns(row_groups,
                                                                   payload_column_chunks.flat_spans,
                                                                   row_mask_view,
                                                                   use_data_page_mask::YES,
                                                                   options,
                                                                   stream,
                                                                   mr);

    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(expected_filtered.tbl->select({0}),
                                       filter_result.tbl->view());
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(expected_filtered.tbl->select({1, 2}),
                                       payload_result.tbl->view());
  }
}

TEST_F(HybridScanMultifileTest, SharedMetadataPageIndexSetup)
{
  using cudf::io::parquet::experimental::hybrid_scan_metadata;
  using cudf::io::parquet::experimental::hybrid_scan_multifile;

  auto const& [table, buffer] = create_parquet_with_stats<uint32_t, 1>();
  auto const parquet_buffers  = std::vector<std::vector<char>>{buffer, buffer};
  auto const inputs           = multifile_inputs(build_source_info(parquet_buffers));
  auto const options          = cudf::io::parquet_reader_options::builder().build();
  auto const metadata         = hybrid_scan_metadata{inputs.footer_byte_spans};
  auto const stream           = cudf::get_default_stream();
  auto const mr               = cudf::get_current_device_resource_ref();

  // Page indexes set up through one reader are visible to the metadata and other readers
  auto const reader_a = hybrid_scan_multifile{metadata, options};
  auto reader_b       = hybrid_scan_multifile{metadata, options};
  setup_page_indexes(reader_a, inputs);
  for (auto const& range : reader_b.page_index_byte_ranges()) {
    EXPECT_TRUE(range.is_empty());
  }
  for (auto const& file_metadata : metadata.parquet_metadatas()) {
    EXPECT_TRUE(file_metadata->row_groups.front().columns.front().offset_index.has_value());
  }

  auto const row_groups = reader_b.all_row_groups(options);
  auto column_data      = fetch_multisource_device_data(
    inputs, reader_b.all_column_chunks_byte_ranges(row_groups, options), stream, mr);
  auto const result =
    reader_b.materialize_all_columns(row_groups, column_data.flat_spans, options, stream, mr);
  auto const expected =
    cudf::concatenate(std::vector<cudf::table_view>{table->view(), table->view()}, stream, mr);
  CUDF_TEST_EXPECT_TABLES_EQUAL(expected->view(), result.tbl->view());
}

TEST_F(HybridScanMultifileTest, SharedMetadataPageIndexSetupSkipsEmptyBytes)
{
  using cudf::io::parquet::experimental::hybrid_scan_metadata;
  using cudf::io::parquet::experimental::hybrid_scan_multifile;

  auto const& [table, buffer] = create_parquet_with_stats<uint32_t, 1>();
  auto const parquet_buffers  = std::vector<std::vector<char>>{buffer, buffer};
  auto const inputs           = multifile_inputs(build_source_info(parquet_buffers));
  auto const options          = cudf::io::parquet_reader_options::builder().build();
  auto const metadata         = hybrid_scan_metadata{inputs.footer_byte_spans};

  // Sources with empty page index bytes are skipped
  auto const reader             = hybrid_scan_multifile{metadata, options};
  auto const page_index_buffers = cudf::io::parquet::fetch_page_indexes_to_host(
    inputs.datasource_refs, reader.page_index_byte_ranges());
  auto const& first_page_index = *page_index_buffers.front();
  auto const page_index_spans =
    std::vector<std::span<uint8_t const>>{{first_page_index.data(), first_page_index.size()}, {}};
  reader.setup_page_indexes(page_index_spans);
  auto const ranges = hybrid_scan_multifile{metadata, options}.page_index_byte_ranges();
  EXPECT_TRUE(ranges.front().is_empty());
  EXPECT_FALSE(ranges.back().is_empty());
}

TEST_F(HybridScanMultifileTest, SharedMetadataSliceSelectCombine)
{
  using cudf::io::parquet::experimental::hybrid_scan_metadata;
  using cudf::io::parquet::experimental::hybrid_scan_multifile;

  // Distinct sources so that reordered reads are distinguishable
  auto const& [table_a, buffer_a] = create_parquet_with_stats<uint32_t, 1>();
  auto const& [table_b, buffer_b] = create_parquet_with_stats<uint32_t, 1>(200);
  auto const parquet_buffers      = std::vector<std::vector<char>>{buffer_a, buffer_b};
  auto const inputs               = multifile_inputs(build_source_info(parquet_buffers));
  auto const options              = cudf::io::parquet_reader_options::builder().build();
  auto const metadata             = hybrid_scan_metadata{inputs.footer_byte_spans};
  auto const stream               = cudf::get_default_stream();
  auto const mr                   = cudf::get_current_device_resource_ref();

  // Slices, selections and combinations share the per-file metadata instead of copying it
  EXPECT_EQ(metadata.num_sources(), std::size_t{2});
  auto const second = metadata.slice(1, 2);
  EXPECT_EQ(second.num_sources(), std::size_t{1});
  EXPECT_EQ(second.parquet_metadata(0).get(), metadata.parquet_metadata(1).get());
  auto const reversed = metadata.select(std::vector<std::size_t>{1, 0});
  EXPECT_EQ(reversed.parquet_metadata(0).get(), metadata.parquet_metadata(1).get());
  EXPECT_EQ(reversed.parquet_metadata(1).get(), metadata.parquet_metadata(0).get());
  auto const combined =
    hybrid_scan_metadata{std::vector{metadata.slice(0, 1), metadata.slice(1, 2)}};
  EXPECT_EQ(combined.parquet_metadata(0).get(), metadata.parquet_metadata(0).get());
  EXPECT_EQ(combined.parquet_metadata(1).get(), metadata.parquet_metadata(1).get());

  // A reader over the reversed selection reads the sources in reversed order
  auto reader                 = hybrid_scan_multifile{reversed, options};
  auto const reversed_buffers = std::vector<std::vector<char>>{buffer_b, buffer_a};
  auto const reversed_inputs  = multifile_inputs(build_source_info(reversed_buffers));
  auto const row_groups       = reader.all_row_groups(options);
  auto column_data            = fetch_multisource_device_data(
    reversed_inputs, reader.all_column_chunks_byte_ranges(row_groups, options), stream, mr);
  auto const result =
    reader.materialize_all_columns(row_groups, column_data.flat_spans, options, stream, mr);
  auto const expected =
    cudf::concatenate(std::vector<cudf::table_view>{table_b->view(), table_a->view()}, stream, mr);
  CUDF_TEST_EXPECT_TABLES_EQUAL(expected->view(), result.tbl->view());
}

TEST_F(HybridScanMultifileTest, SharedMetadataSingleFileReader)
{
  using cudf::io::parquet::experimental::hybrid_scan_metadata;
  using cudf::io::parquet::experimental::hybrid_scan_reader;

  auto const& [table, buffer] = create_parquet_with_stats<uint32_t, 1>();
  auto const parquet_buffers  = std::vector<std::vector<char>>{buffer, buffer};
  auto const inputs           = multifile_inputs(build_source_info(parquet_buffers));
  auto const options          = cudf::io::parquet_reader_options::builder().build();
  auto const metadata         = hybrid_scan_metadata{inputs.footer_byte_spans};

  // A single-file reader can share a slice with one source and throws otherwise
  auto const reader = hybrid_scan_reader{metadata.slice(1, 2), options};
  EXPECT_EQ(reader.parquet_metadata().get(), metadata.parquet_metadata(1).get());
  EXPECT_THROW(std::ignore = hybrid_scan_reader(metadata, options), std::invalid_argument);

  // The shared pointer returned by `parquet_metadata()` stays valid after the reader is destroyed
  auto const outlived_metadata =
    hybrid_scan_reader{hybrid_scan_metadata{inputs.footer_byte_spans}.slice(0, 1), options}
      .parquet_metadata();
  EXPECT_EQ(outlived_metadata.use_count(), 1);
  EXPECT_FALSE(outlived_metadata->row_groups.empty());
}

TEST_F(HybridScanMultifileTest, SharedMetadataDifferentOptions)
{
  using cudf::io::parquet::experimental::hybrid_scan_metadata;
  using cudf::io::parquet::experimental::hybrid_scan_multifile;

  auto const& [table, buffer] = create_parquet_with_stats<uint32_t, 1>();
  auto const parquet_buffers  = std::vector<std::vector<char>>{buffer};
  auto const inputs           = multifile_inputs(build_source_info(parquet_buffers));
  auto const metadata         = hybrid_scan_metadata{inputs.footer_byte_spans};

  // Readers with different options share the same metadata
  auto const options_a = cudf::io::parquet_reader_options::builder().build();
  auto const options_b =
    cudf::io::parquet_reader_options::builder().use_arrow_schema(false).build();
  auto const reader_a = hybrid_scan_multifile{metadata, options_a};
  auto const reader_b = hybrid_scan_multifile{metadata, options_b};
  EXPECT_EQ(reader_a.parquet_metadatas().front().get(), reader_b.parquet_metadatas().front().get());
}

TEST_F(HybridScanMultifileTest, SharedMetadataInvalidIndices)
{
  using cudf::io::parquet::experimental::hybrid_scan_metadata;

  auto const& [table, buffer] = create_parquet_with_stats<uint32_t, 1>();
  auto const parquet_buffers  = std::vector<std::vector<char>>{buffer, buffer};
  auto const inputs           = multifile_inputs(build_source_info(parquet_buffers));
  auto const metadata         = hybrid_scan_metadata{inputs.footer_byte_spans};
  auto constexpr num_sources  = std::size_t{2};

  EXPECT_THROW(std::ignore = metadata.parquet_metadata(num_sources), std::out_of_range);
  EXPECT_THROW(std::ignore = metadata.slice(1, num_sources + 1), std::out_of_range);
  EXPECT_THROW(std::ignore = metadata.select(std::vector<std::size_t>{num_sources}),
               std::out_of_range);
}

TEST_F(HybridScanMultifileTest, SharedMultifileMetadataArrowTypes)
{
  // Footers parsed by the shared metadata carry their arrow:schema types
  auto col = cudf::test::fixed_width_column_wrapper<cudf::duration_ms, int64_t>{1, 2, 3};
  auto parquet_buffers = std::vector<std::vector<char>>(1);
  cudf::io::write_parquet(cudf::io::parquet_writer_options::builder(
                            cudf::io::sink_info{&parquet_buffers.front()}, cudf::table_view{{col}})
                            .write_arrow_schema(true)
                            .build());
  auto const source_info = build_source_info(parquet_buffers);
  auto const inputs      = multifile_inputs(source_info);
  auto const metadata =
    cudf::io::parquet::experimental::hybrid_scan_metadata{inputs.footer_byte_spans};
  EXPECT_EQ(metadata.parquet_metadata(0)->schema[1].arrow_type,
            cudf::type_id::DURATION_MILLISECONDS);
}

TEST_F(HybridScanMultifileTest, EmptySources)
{
  // Arrow schema is applied during metadata construction, so make sure empty inputs are rejected
  // before any metadata is touched
  auto const options = cudf::io::parquet_reader_options::builder().use_arrow_schema(true).build();

  EXPECT_THROW(cudf::io::parquet::experimental::hybrid_scan_multifile(
                 std::span<std::span<uint8_t const> const>{}, options),
               std::invalid_argument);
  EXPECT_THROW(cudf::io::parquet::experimental::hybrid_scan_multifile(
                 cudf::host_span<cudf::io::parquet::FileMetaData const>{}, options),
               std::invalid_argument);
  EXPECT_THROW(cudf::io::parquet::experimental::hybrid_scan_multifile(
                 std::vector<cudf::io::parquet::FileMetaData>{}, options),
               std::invalid_argument);
  EXPECT_THROW(cudf::io::parquet::experimental::hybrid_scan_multifile(
                 cudf::io::parquet::experimental::hybrid_scan_metadata{
                   std::span<std::span<uint8_t const> const>{}},
                 options),
               std::invalid_argument);
}
