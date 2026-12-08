/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "hybrid_scan_common.hpp"
#include "hybrid_scan_composer.hpp"
#include "hybrid_scan_multifile_composer.hpp"
#include "tests/io/parquet_common.hpp"

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/io_metadata_utilities.hpp>
#include <cudf_test/iterator_utilities.hpp>
#include <cudf_test/memory_resource_utilities.hpp>
#include <cudf_test/table_utilities.hpp>

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/dictionary/dictionary_column_view.hpp>
#include <cudf/dictionary/encode.hpp>
#include <cudf/io/experimental/hybrid_scan.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/io/parquet_io_utils.hpp>
#include <cudf/io/text/byte_range_info.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/replace.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/transform.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/span.hpp>

#include <cuda/iterator>

#include <src/io/parquet/timestamp_utils.cuh>

#include <algorithm>
#include <array>
#include <chrono>
#include <format>
#include <functional>
#include <iterator>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

/**
 * @brief Helper to test the hybrid scan reader
 *
 * Concatenates the input table and writes it to parquet. Then reads it back using the regular and
 * the chunked hybrid scan readers. The filter expression used is as follows: table[0] >= 100. The
 * output filter and payload tables from both readers are compared with the expected table (read via
 * the mainline parquet reader) for equivalence (as nullability may be different for the read
 * tables).
 *
 *
 * @note The first column in the input table must be constructed with
 * `cudf::test::ascending<uint32_t>()`
 *
 * @tparam num_concat Number of times to concatenate the table before writing to parquet
 * @tparam num_rows Number of rows in the input table
 *
 * @param columns List of column views in the input table
 */
template <int num_concat = 2, int num_rows = num_ordered_rows>
void test_hybrid_scan(std::vector<cudf::column_view> const& columns,
                      bool case_sensitive_names = true)
{
  // Input table
  auto table    = cudf::table_view{columns};
  auto expected = cudf::concatenate(std::vector<table_view>(num_concat, table));
  table         = expected->view();
  cudf::io::table_input_metadata expected_metadata(table);
  expected_metadata.column_metadata[0].set_name("col0");

  // Parquet buffer
  std::vector<char> parquet_buffer;
  {
    cudf::io::parquet_writer_options out_opts =
      cudf::io::parquet_writer_options::builder(cudf::io::sink_info{&parquet_buffer}, table)
        .metadata(std::move(expected_metadata))
        .row_group_size_rows(num_rows)
        .max_page_size_rows(page_size_for_ordered_tests)
        .compression(cudf::io::compression_type::AUTO)
        .dictionary_policy(cudf::io::dictionary_policy::ALWAYS)
        .stats_level(cudf::io::statistics_freq::STATISTICS_COLUMN);
    cudf::io::write_parquet(out_opts);
  }

  // Filtering AST - table[0] >= 100
  auto constexpr num_filter_columns = 1;
  auto literal_value                = cudf::numeric_scalar<uint32_t>(100);
  auto literal                      = cudf::ast::literal(literal_value);
  auto col_ref_0 = cudf::ast::column_name_reference(case_sensitive_names ? "col0" : "Col0");
  auto filter_expression =
    cudf::ast::operation(cudf::ast::ast_operator::GREATER_EQUAL, col_ref_0, literal);

  auto stream = cudf::get_default_stream();
  auto mr     = cudf::get_current_device_resource_ref();

  auto datasource     = cudf::io::datasource::create(cudf::host_span<std::byte const>(
    reinterpret_cast<std::byte const*>(parquet_buffer.data()), parquet_buffer.size()));
  auto datasource_ref = std::ref(*datasource);

  // Read parquet using the hybrid scan reader
  auto const [read_filter_table, read_payload_table] =
    hybrid_scan(datasource_ref, filter_expression, {}, case_sensitive_names, false, stream, mr);

  // Read parquet using the chunked hybrid scan reader
  auto const [read_filter_table_chunked, read_payload_table_chunked] =
    chunked_hybrid_scan(datasource_ref, filter_expression, {}, case_sensitive_names, stream, mr);

  // Check equivalence (equal without checking nullability) with the parquet file read with the
  // original reader
  auto const options =
    cudf::io::parquet_reader_options::builder(cudf::io::source_info(cudf::host_span<char const>(
                                                parquet_buffer.data(), parquet_buffer.size())))
      .filter(filter_expression)
      .case_sensitive_names(case_sensitive_names)
      .build();
  auto [expected_tbl, expected_meta] = cudf::io::read_parquet(options, stream);

  CUDF_EXPECTS(
    expected_tbl->num_rows() == read_filter_table->num_rows(),
    "Tables read by the mainline and hybrid scan readers must have the same number of rows");

  // Check equivalence for the filter column
  CUDF_TEST_EXPECT_TABLES_EQUIVALENT(expected_tbl->select({0}), read_filter_table->view());
  CUDF_TEST_EXPECT_TABLES_EQUIVALENT(expected_tbl->select({0}), read_filter_table_chunked->view());

  // Check equivalence for the payload columns: [num_filter_columns, num_columns)
  auto payload_column_indices = std::vector<cudf::size_type>(columns.size() - num_filter_columns);
  std::iota(payload_column_indices.begin(), payload_column_indices.end(), num_filter_columns);
  auto const expected_payload_table = expected_tbl->select(payload_column_indices);

  CUDF_TEST_EXPECT_TABLES_EQUIVALENT(expected_payload_table, read_payload_table->view());
  CUDF_TEST_EXPECT_TABLES_EQUIVALENT(expected_payload_table, read_payload_table_chunked->view());

  // Read parquet using the hybrid scan reader in a single step
  auto const read_single_step_table = hybrid_scan_single_step(
    datasource_ref, filter_expression, {}, case_sensitive_names, false, stream, mr);

  CUDF_TEST_EXPECT_TABLES_EQUIVALENT(expected_tbl->view(), read_single_step_table->view());

  // Read parquet using the chunked hybrid scan reader in a single step
  auto const read_chunked_single_step_table = chunked_hybrid_scan_single_step(
    datasource_ref, filter_expression, {}, case_sensitive_names, stream, mr);

  CUDF_TEST_EXPECT_TABLES_EQUIVALENT(expected_tbl->view(), read_chunked_single_step_table->view());
}

/**
 * @brief Helper to test the hybrid scan reader with filter pushdown and column selection
 *
 * Reads the input parquet buffer using hybrid scan single and two-step compositions with specified
 * column selection.
 *
 * @param parquet_buffer Input parquet buffer
 * @param filter_expression Filter expression
 * @param filter_column_name Name of filter column
 * @param payload_column_indices Indices of payload columns to read
 * @param payload_column_names Names of payload columns to read, if any
 * @param case_sensitive_names Whether column names are case sensitive
 * @param stream CUDA stream
 * @param mr Device memory resource
 *
 * @return Read table
 */
std::unique_ptr<cudf::table> test_hybrid_scan_column_selection(
  cudf::host_span<char const> parquet_buffer,
  cudf::ast::operation const& filter_expression,
  std::string_view filter_column_name,
  std::vector<cudf::size_type> const& payload_column_indices,
  std::optional<std::vector<std::string>> const& payload_column_names,
  bool case_sensitive_names,
  cuda::stream_ref stream,
  rmm::device_async_resource_ref mr)
{
  auto datasource     = cudf::io::datasource::create(cudf::host_span<std::byte const>(
    reinterpret_cast<std::byte const*>(parquet_buffer.data()), parquet_buffer.size()));
  auto datasource_ref = std::ref(*datasource);

  {
    auto const [read_filter_table, read_payload_table]                 = hybrid_scan(datasource_ref,
                                                                     filter_expression,
                                                                     payload_column_names,
                                                                     case_sensitive_names,
                                                                     false,
                                                                     stream,
                                                                     mr);
    auto const [read_filter_table_chunked, read_payload_table_chunked] = chunked_hybrid_scan(
      datasource_ref, filter_expression, payload_column_names, case_sensitive_names, stream, mr);

    // Read parquet using the main reader
    cudf::io::parquet_reader_options const options =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info(parquet_buffer))
        .filter(filter_expression)
        .case_sensitive_names(case_sensitive_names);
    auto const expected_tbl = cudf::io::read_parquet(options, stream, mr).tbl;

    // Validate
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(expected_tbl->select({0}), read_filter_table->view());
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(expected_tbl->select({0}),
                                       read_filter_table_chunked->view());
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(expected_tbl->select(payload_column_indices),
                                       read_payload_table->view());
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(expected_tbl->select(payload_column_indices),
                                       read_payload_table_chunked->view());
  }

  // All column names for single step readers
  auto all_column_names = std::optional<std::vector<std::string>>{};
  if (payload_column_names.has_value()) {
    all_column_names = std::vector<std::string>{};
    if (not filter_column_name.empty()) { all_column_names->emplace_back(filter_column_name); }
    all_column_names->insert(all_column_names->end(),
                             payload_column_names.value().begin(),
                             payload_column_names.value().end());
  }

  auto read_single_step = hybrid_scan_single_step(
    datasource_ref, filter_expression, all_column_names, case_sensitive_names, false, stream, mr);

  auto const read_chunked_single_step = chunked_hybrid_scan_single_step(
    datasource_ref, filter_expression, all_column_names, case_sensitive_names, stream, mr);

  cudf::io::parquet_reader_options options =
    cudf::io::parquet_reader_options::builder(cudf::io::source_info(parquet_buffer))
      .filter(filter_expression)
      .case_sensitive_names(case_sensitive_names);
  if (all_column_names.has_value()) { options.set_column_names(all_column_names.value()); }
  auto const expected_tbl = cudf::io::read_parquet(options, stream, mr).tbl;

  // Validate
  CUDF_TEST_EXPECT_TABLES_EQUIVALENT(expected_tbl->view(), read_single_step->view());
  CUDF_TEST_EXPECT_TABLES_EQUIVALENT(expected_tbl->view(), read_chunked_single_step->view());

  return read_single_step;
}

auto constexpr dictionary32_num_rows = cudf::size_type{4000};

template <typename Predicate>
std::unique_ptr<cudf::table> make_dictionary32_table(Predicate row_pred)
{
  std::vector<int32_t> keys;
  std::vector<std::string> a;
  std::vector<std::string> b;
  std::vector<bool> b_valid;
  for (cudf::size_type i = 0; i < dictionary32_num_rows; ++i) {
    if (not row_pred(i)) { continue; }
    keys.push_back(i);
    a.push_back("a_" + std::to_string(i % 5));
    b.push_back("b_" + std::to_string(i % 11));
    b_valid.push_back(i % 13 != 0);
  }
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(
    cudf::test::fixed_width_column_wrapper<int32_t>(keys.begin(), keys.end()).release());
  columns.push_back(cudf::test::strings_column_wrapper(a.begin(), a.end()).release());
  columns.push_back(
    cudf::test::strings_column_wrapper(b.begin(), b.end(), b_valid.begin()).release());
  return std::make_unique<cudf::table>(std::move(columns));
}

void write_dictionary32_parquet(cudf::table_view const& input, std::string const& filepath)
{
  auto metadata = cudf::io::table_input_metadata{input};
  metadata.column_metadata[0].set_name("key");
  metadata.column_metadata[1].set_name("a");
  metadata.column_metadata[2].set_name("b");
  auto const options =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, input)
      .metadata(std::move(metadata))
      .dictionary_policy(cudf::io::dictionary_policy::ALWAYS)
      .row_group_size_rows(1000)
      .max_page_fragment_size(1000)
      .build();
  cudf::io::write_parquet(options);
}

void expect_dictionary32_column(cudf::column_view const& read_col,
                                cudf::column_view const& expected)
{
  ASSERT_EQ(read_col.type().id(), cudf::type_id::DICTIONARY32);
  auto const decoded = cudf::dictionary::decode(cudf::dictionary_column_view(read_col));
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(expected, decoded->view());
}

std::pair<cudf::io::table_with_metadata, cudf::io::table_with_metadata>
materialize_dictionary32_filter_and_payload(cudf::io::datasource& datasource,
                                            cudf::io::parquet_reader_options const& options)
{
  auto const stream        = cudf::get_default_stream();
  auto const mr            = cudf::get_current_device_resource_ref();
  auto const footer_buffer = cudf::io::parquet::fetch_footer_to_host(datasource);
  auto reader =
    std::make_unique<cudf::io::parquet::experimental::hybrid_scan_reader>(*footer_buffer, options);
  auto const row_groups = reader->all_row_groups(options);
  auto row_mask         = reader->build_all_true_row_mask(row_groups, stream, mr);
  auto row_mask_view    = row_mask->mutable_view();

  auto const filter_ranges = reader->filter_column_chunks_byte_ranges(row_groups, options);
  auto [filter_buffers, filter_data, filter_tasks] =
    cudf::io::parquet::fetch_byte_ranges_to_device_async(
      datasource, filter_ranges, cudf::io::parquet::io_submission_policy::SERIALIZE, stream, mr);
  filter_tasks.get();
  auto filter_result =
    reader->materialize_filter_columns(row_groups,
                                       filter_data,
                                       row_mask_view,
                                       cudf::io::parquet::experimental::use_data_page_mask::NO,
                                       options,
                                       stream,
                                       mr);

  auto const payload_ranges = reader->payload_column_chunks_byte_ranges(row_groups, options);
  auto [payload_buffers, payload_data, payload_tasks] =
    cudf::io::parquet::fetch_byte_ranges_to_device_async(
      datasource, payload_ranges, cudf::io::parquet::io_submission_policy::SERIALIZE, stream, mr);
  payload_tasks.get();
  auto payload_result =
    reader->materialize_payload_columns(row_groups,
                                        payload_data,
                                        row_mask_view,
                                        cudf::io::parquet::experimental::use_data_page_mask::NO,
                                        options,
                                        stream,
                                        mr);

  return {std::move(filter_result), std::move(payload_result)};
}

}  // namespace

// Base test fixture for tests
struct HybridScanTest : public cudf::test::BaseFixture {};

TEST_F(HybridScanTest, PageIndexOverflowThrows)
{
  auto const& [written_table, parquet_buffer] = create_parquet_with_stats<uint32_t, 1>();

  auto datasource          = cudf::io::datasource::create(cudf::host_span<std::byte const>{
    reinterpret_cast<std::byte const*>(parquet_buffer.data()), parquet_buffer.size()});
  auto const footer_buffer = cudf::io::parquet::fetch_footer_to_host(*datasource);

  auto const options = cudf::io::parquet_reader_options::builder().build();
  auto reader =
    std::make_unique<cudf::io::parquet::experimental::hybrid_scan_reader>(*footer_buffer, options);

  ASSERT_FALSE(reader->page_index_byte_range().is_empty());

  enum class CorruptionType : bool { COLUMN_INDEX = true, OFFSET_INDEX = false };

  // Corrupt the column index or the offset index byte range of the first column chunk
  auto const test_overflow = [&](CorruptionType corruption_type) {
    SCOPED_TRACE(
      std::format("Corrupt {} index byte range",
                  corruption_type == CorruptionType::COLUMN_INDEX ? "column" : "offset"));
    auto file_metadata = *reader->parquet_metadata();
    auto& column       = file_metadata.row_groups.front().columns.front();
    if (corruption_type == CorruptionType::COLUMN_INDEX) {
      column.column_index_offset = std::numeric_limits<int64_t>::max() - 1;
      column.column_index_length = 8;
    } else {
      column.offset_index_offset = std::numeric_limits<int64_t>::max() - 1;
      column.offset_index_length = 8;
    }

    // Reset the reader with the corrupted metadata, by copy or by move
    reader = corruption_type == CorruptionType::COLUMN_INDEX
               ? std::make_unique<cudf::io::parquet::experimental::hybrid_scan_reader>(
                   file_metadata, options)
               : std::make_unique<cudf::io::parquet::experimental::hybrid_scan_reader>(
                   std::move(file_metadata), options);

    // Check for overflow error
    EXPECT_THROW(std::ignore = reader->page_index_byte_range(), std::overflow_error);
  };

  test_overflow(CorruptionType::COLUMN_INDEX);
  test_overflow(CorruptionType::OFFSET_INDEX);
}

TEST_F(HybridScanTest, FilterRowGroupsOnlyAndScanSelectColumns)
{
  srand(0xc0ffee);
  using T = uint32_t;

  // A table with several row groups each containing a single page per column. The data page and row
  // group stats are identical so only row groups can be pruned using stats
  auto constexpr num_concat                   = 1;
  auto const& [written_table, parquet_buffer] = create_parquet_with_stats<T, num_concat>();

  // Filtering AST - table[0] < 100
  auto literal_value     = cudf::numeric_scalar<uint32_t>(100);
  auto literal           = cudf::ast::literal(literal_value);
  auto col_ref_0         = cudf::ast::column_name_reference("Col0");
  auto filter_expression = cudf::ast::operation(cudf::ast::ast_operator::LESS, col_ref_0, literal);

  auto stream                         = cudf::get_default_stream();
  auto mr                             = cudf::get_current_device_resource_ref();
  auto constexpr case_sensitive_names = false;

  // No column selection (all columns)
  {
    auto const payload_column_indices = std::vector<cudf::size_type>{1, 2};
    std::ignore                       = test_hybrid_scan_column_selection(parquet_buffer,
                                                    filter_expression,
                                                    "col0",
                                                    payload_column_indices,
                                                                          {},
                                                    case_sensitive_names,
                                                    stream,
                                                    mr);
  }

  // Columns: col0, col2
  {
    auto const payload_column_names   = std::vector<std::string>{"Col0", "Col2"};
    auto const payload_column_indices = std::vector<cudf::size_type>{2};
    std::ignore                       = test_hybrid_scan_column_selection(parquet_buffer,
                                                    filter_expression,
                                                    "col0",
                                                    payload_column_indices,
                                                    payload_column_names,
                                                    case_sensitive_names,
                                                    stream,
                                                    mr);
  }

  // Columns: col2, col1
  {
    auto const payload_column_names   = std::vector<std::string>{"cOl2", "coL1"};
    auto const payload_column_indices = std::vector<cudf::size_type>{2, 1};
    std::ignore                       = test_hybrid_scan_column_selection(parquet_buffer,
                                                    filter_expression,
                                                    "col0",
                                                    payload_column_indices,
                                                    payload_column_names,
                                                    case_sensitive_names,
                                                    stream,
                                                    mr);
  }
}

TEST_F(HybridScanTest, FilterDataPagesOnlyAndScanAllColumns)
{
  srand(0xf00d);
  using T = cudf::duration_ms;

  // A table concatenated with itself results in a parquet file with a row group per concatenated
  // table, each containing multiple pages per column. All row groups will be identical so only data
  // pages can be pruned using page index stats
  auto constexpr num_concat                   = 2;
  auto const& [written_table, parquet_buffer] = create_parquet_with_stats<T, num_concat>();

  // Filtering AST - table[0] < 100
  auto literal_value     = cudf::duration_scalar<T>(T{100});
  auto literal           = cudf::ast::literal(literal_value);
  auto col_ref_0         = cudf::ast::column_name_reference("Col0");
  auto filter_expression = cudf::ast::operation(cudf::ast::ast_operator::LESS, col_ref_0, literal);

  auto stream                         = cudf::get_default_stream();
  auto mr                             = cudf::get_current_device_resource_ref();
  auto constexpr case_sensitive_names = false;

  auto const payload_column_indices = std::vector<cudf::size_type>{1, 2};
  auto read_table                   = test_hybrid_scan_column_selection(
    parquet_buffer, filter_expression, "col0", {1, 2}, {}, case_sensitive_names, stream, mr);

  // Check equivalence (equal without checking nullability) with the original table with the
  // applied boolean mask
  {
    auto col_ref_0 = cudf::ast::column_reference(0);
    auto filter_expression =
      cudf::ast::operation(cudf::ast::ast_operator::LESS, col_ref_0, literal);
    auto predicate = cudf::compute_column(written_table->view(), filter_expression);
    EXPECT_EQ(predicate->view().type().id(), cudf::type_id::BOOL8)
      << "Predicate filter should return a boolean";
    auto expected = cudf::apply_retention_mask(written_table->view(), *predicate);

    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(expected->view(), read_table->view());
  }
}

TEST_F(HybridScanTest, FilterFloatsWithNanCounts)
{
  using T = float;

  // Four single-page row groups holding ascending values: [-100, -50], [-50, 0], [0, 49] and
  // [50, 99]. The written NaN counts are replaced in the metadata below.
  auto const& [written_table, parquet_buffer] = create_parquet_with_stats<T, 1>();

  auto const stream = cudf::get_default_stream();
  auto const mr     = cudf::get_current_device_resource_ref();

  auto datasource          = cudf::io::datasource::create(cudf::host_span<std::byte const>(
    reinterpret_cast<std::byte const*>(parquet_buffer.data()), parquet_buffer.size()));
  auto const footer_buffer = cudf::io::parquet::fetch_footer_to_host(*datasource);
  auto const options       = cudf::io::parquet_reader_options::builder().build();
  auto reader =
    std::make_unique<cudf::io::parquet::experimental::hybrid_scan_reader>(*footer_buffer, options);
  auto const page_index_buffer =
    cudf::io::parquet::fetch_page_index_to_host(*datasource, reader->page_index_byte_range());
  reader->setup_page_index(*page_index_buffer);
  auto const metadata   = *reader->parquet_metadata();
  auto const row_groups = reader->all_row_groups(options);

  // `NOT(col0 < 1)` and `col0 != -100`, which a NaN satisfies, and `NOT(col0 < NaN)` and
  // `col0 != NaN`, which every value satisfies
  auto one_value       = cudf::numeric_scalar<T>(1);
  auto one             = cudf::ast::literal(one_value);
  auto min_value       = cudf::numeric_scalar<T>(-100);
  auto min             = cudf::ast::literal(min_value);
  auto nan_value       = cudf::numeric_scalar<T>(std::numeric_limits<T>::quiet_NaN());
  auto nan             = cudf::ast::literal(nan_value);
  auto col_ref_0       = cudf::ast::column_name_reference("col0");
  auto col0_lt_1       = cudf::ast::operation(cudf::ast::ast_operator::LESS, col_ref_0, one);
  auto not_col0_lt_1   = cudf::ast::operation(cudf::ast::ast_operator::NOT, col0_lt_1);
  auto col0_lt_nan     = cudf::ast::operation(cudf::ast::ast_operator::LESS, col_ref_0, nan);
  auto not_col0_lt_nan = cudf::ast::operation(cudf::ast::ast_operator::NOT, col0_lt_nan);
  auto col0_ne_min     = cudf::ast::operation(cudf::ast::ast_operator::NOT_EQUAL, col_ref_0, min);
  auto col0_ne_nan     = cudf::ast::operation(cudf::ast::ast_operator::NOT_EQUAL, col_ref_0, nan);

  // Patches the NaN counts of the first column into the metadata, with `nan_count` NaNs in the
  // first row group and its first page, and none elsewhere. std::nullopt removes them. The
  // first row group and page are also made constant at their minimum so that `!=` can prune them,
  // or entirely null if `first_all_null` is set. `drop_first_column_index` removes the first
  // chunk's column index, as cudf writes for chunks with NaNs
  auto const prune = [&](cudf::ast::operation const& filter,
                         std::optional<int64_t> nan_count,
                         bool first_all_null          = false,
                         bool drop_first_column_index = false) {
    auto patched      = metadata;
    auto& first_chunk = patched.row_groups.front().columns.front();
    if (first_all_null) {
      first_chunk.meta_data.statistics             = {};
      first_chunk.meta_data.statistics.null_count  = first_chunk.meta_data.num_values;
      first_chunk.column_index->null_pages.front() = true;
    } else {
      first_chunk.meta_data.statistics.max_value   = first_chunk.meta_data.statistics.min_value;
      first_chunk.column_index->max_values.front() = first_chunk.column_index->min_values.front();
    }
    for (auto& row_group : patched.row_groups) {
      auto& chunk = row_group.columns.front();
      if (not nan_count.has_value()) {
        chunk.meta_data.statistics.nan_count.reset();
        chunk.column_index->nan_counts.reset();
        continue;
      }
      auto const is_first                  = &row_group == &patched.row_groups.front();
      auto const num_pages                 = chunk.column_index->min_values.size();
      auto& page_nan_counts                = chunk.column_index->nan_counts.emplace(num_pages, 0);
      chunk.meta_data.statistics.nan_count = is_first ? *nan_count : 0;
      page_nan_counts.front()              = is_first ? *nan_count : 0;
    }
    if (drop_first_column_index) { first_chunk.column_index.reset(); }
    auto const filter_options = cudf::io::parquet_reader_options::builder().filter(filter).build();
    auto patched_reader =
      cudf::io::parquet::experimental::hybrid_scan_reader(patched, filter_options);
    auto const kept_row_groups =
      patched_reader.filter_row_groups_with_stats(row_groups, filter_options, stream);
    auto const row_mask =
      patched_reader.build_row_mask_with_page_index_stats(row_groups, filter_options, stream, mr);
    // A null in the row mask means the statistics could not decide, which keeps the row
    auto const kept_mask =
      cudf::replace_nulls(*row_mask, cudf::numeric_scalar<bool>(true), stream, mr);
    auto const kept_rows = std::ranges::count(cudf::test::to_host<bool>(*kept_mask).first, true);
    return std::pair{kept_row_groups, kept_rows};
  };

  auto constexpr rows_per_page = page_size_for_ordered_tests;
  using row_groups_type        = std::vector<cudf::size_type>;

  // Unknown NaN counts keep every row group and page
  EXPECT_EQ(prune(not_col0_lt_1, std::nullopt),
            std::pair(row_groups_type{0, 1, 2, 3}, int64_t{num_ordered_rows}));
  // Known NaN-free chunks and pages are pruned by their statistics
  EXPECT_EQ(prune(not_col0_lt_1, 0),
            std::pair(row_groups_type{2, 3}, int64_t{num_ordered_rows / 2}));
  // The row group and page holding a NaN are kept, as are those with an invalid negative count
  EXPECT_EQ(prune(not_col0_lt_1, 1),
            std::pair(row_groups_type{0, 2, 3}, int64_t{num_ordered_rows / 2 + rows_per_page}));
  EXPECT_EQ(prune(not_col0_lt_1, -1),
            std::pair(row_groups_type{0, 2, 3}, int64_t{num_ordered_rows / 2 + rows_per_page}));
  // A NaN literal keeps every row group and page even when they are NaN-free
  EXPECT_EQ(prune(not_col0_lt_nan, 0),
            std::pair(row_groups_type{0, 1, 2, 3}, int64_t{num_ordered_rows}));
  EXPECT_EQ(prune(col0_ne_nan, 0),
            std::pair(row_groups_type{0, 1, 2, 3}, int64_t{num_ordered_rows}));
  // `col0 != -100` prunes the constant row group and page only when they are known NaN-free
  EXPECT_EQ(prune(col0_ne_min, std::nullopt),
            std::pair(row_groups_type{0, 1, 2, 3}, int64_t{num_ordered_rows}));
  EXPECT_EQ(prune(col0_ne_min, 0),
            std::pair(row_groups_type{1, 2, 3}, int64_t{num_ordered_rows - rows_per_page}));
  EXPECT_EQ(prune(col0_ne_min, 1),
            std::pair(row_groups_type{0, 1, 2, 3}, int64_t{num_ordered_rows}));
  EXPECT_EQ(prune(col0_ne_min, -1),
            std::pair(row_groups_type{0, 1, 2, 3}, int64_t{num_ordered_rows}));
  // An all-null row group and page hold no NaN, so they are pruned even with unknown NaN counts
  EXPECT_EQ(prune(col0_ne_min, /*nan_count=*/std::nullopt, /*first_all_null=*/true),
            std::pair(row_groups_type{1, 2, 3}, int64_t{num_ordered_rows - rows_per_page}));
  EXPECT_EQ(prune(not_col0_lt_1, /*nan_count=*/std::nullopt, /*first_all_null=*/true),
            std::pair(row_groups_type{1, 2, 3}, int64_t{num_ordered_rows - rows_per_page}));
  // A chunk without a column index keeps all its pages
  EXPECT_EQ(prune(not_col0_lt_1, 0, /*first_all_null=*/false, /*drop_first_column_index=*/true),
            std::pair(row_groups_type{2, 3}, int64_t{num_ordered_rows / 2 + rows_per_page}));
}

TEST_F(HybridScanTest, FilterInt96Stats)
{
  // libcudf doesn't write INT96 min/max, so inject them into the footer metadata. Per the Parquet
  // spec, INT96 min/max are only usable with the INT96_TIMESTAMP_ORDER column order
  using cudf::io::parquet::ColumnOrder;
  using cudf::io::parquet::detail::duration_to_int96;
  // The default page fragment size, so each row group is a single page
  constexpr auto rows_per_row_group = 5000;
  constexpr auto num_rows           = 2 * rows_per_row_group;
  constexpr auto ns_per_row         = int64_t{1'000'000'000};

  // Two identical columns, one second apart per row, the second one nullable. Row group 0 is
  // pre-epoch: [-5000 s, -1 s]
  auto const timestamp = [](int64_t row) {
    return cudf::duration_ns{(row - rows_per_row_group) * ns_per_row};
  };
  auto iter = cudf::detail::make_counting_transform_iterator(
    0, [&](auto i) { return cudf::timestamp_ns{timestamp(i)}; });
  auto const ts0 =
    cudf::test::fixed_width_column_wrapper<cudf::timestamp_ns>(iter, iter + num_rows);
  auto const ts1 = cudf::test::fixed_width_column_wrapper<cudf::timestamp_ns>(
    iter, iter + num_rows, cudf::test::iterators::no_nulls());
  auto const written_table = cudf::table_view{{ts0, ts1}};
  auto table_metadata      = cudf::io::table_input_metadata{written_table};
  table_metadata.column_metadata[0].set_name("col0");
  table_metadata.column_metadata[1].set_name("col1");

  std::vector<char> buffer;
  cudf::io::write_parquet(
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{&buffer}, written_table)
      .metadata(table_metadata)
      .int96_timestamps(true)
      .row_group_size_rows(rows_per_row_group)
      .stats_level(cudf::io::statistics_freq::STATISTICS_COLUMN)
      .build());

  auto const stream = cudf::get_default_stream();
  auto const mr     = cudf::get_current_device_resource_ref();

  auto datasource          = cudf::io::datasource::create(cudf::host_span<std::byte const>(
    reinterpret_cast<std::byte const*>(buffer.data()), buffer.size()));
  auto const footer_buffer = cudf::io::parquet::fetch_footer_to_host(*datasource);
  auto const options       = cudf::io::parquet_reader_options::builder().build();
  auto reader =
    std::make_unique<cudf::io::parquet::experimental::hybrid_scan_reader>(*footer_buffer, options);
  auto const page_index_buffer =
    cudf::io::parquet::fetch_page_index_to_host(*datasource, reader->page_index_byte_range());
  reader->setup_page_index(*page_index_buffer);
  auto const metadata   = *reader->parquet_metadata();
  auto const row_groups = reader->all_row_groups(options);

  // 9999-12-31, a common open-ended sentinel that overflows `timestamp_ns`
  auto const sentinel = to_int96_bytes(duration_to_int96(cudf::duration_D{
    std::chrono::sys_days{std::chrono::December / 31 / 9999}.time_since_epoch().count()}));

  // Patches the column orders and the min/max of both columns into the metadata, then lets `tweak`
  // modify the statistics and page index of each column chunk, given its row group index
  using cudf::io::parquet::ColumnChunk;
  auto const prune = [&](std::optional<std::vector<ColumnOrder>> const& column_orders,
                         cudf::ast::expression const& filter,
                         std::function<void(int, ColumnChunk&)> const& tweak = {}) {
    auto patched          = metadata;
    patched.column_orders = column_orders;
    for (auto rg = 0; auto& row_group : patched.row_groups) {
      auto const min = to_int96_bytes(duration_to_int96(timestamp(rg * rows_per_row_group)));
      auto const max =
        to_int96_bytes(duration_to_int96(timestamp((rg + 1) * rows_per_row_group - 1)));
      for (auto& chunk : row_group.columns) {
        auto& stats = chunk.meta_data.statistics;
        stats.min = stats.min_value = chunk.column_index->min_values.front() = min;
        stats.max = stats.max_value = chunk.column_index->max_values.front() = max;
        // The writer skips INT96 statistics, so its pages are all marked as null
        chunk.column_index->null_pages.front() = false;
        if (tweak) { tweak(rg, chunk); }
      }
      ++rg;
    }
    auto const filter_options = cudf::io::parquet_reader_options::builder().filter(filter).build();
    auto patched_reader =
      cudf::io::parquet::experimental::hybrid_scan_reader(patched, filter_options);
    auto const kept_row_groups =
      patched_reader.filter_row_groups_with_stats(row_groups, filter_options, stream);
    auto const row_mask =
      patched_reader.build_row_mask_with_page_index_stats(row_groups, filter_options, stream, mr);
    // A null in the row mask means the statistics could not decide, which keeps the row
    auto const kept_mask =
      cudf::replace_nulls(*row_mask, cudf::numeric_scalar<bool>(true), stream, mr);
    auto const kept_rows = std::ranges::count(cudf::test::to_host<bool>(*kept_mask).first, true);
    return std::pair{kept_row_groups, kept_rows};
  };

  // Filters on `col1` against -1 s, the pre-epoch max, and 0 s, the post-epoch min
  auto const col1_ref = cudf::ast::column_name_reference("col1");
  auto minus_one_value =
    cudf::timestamp_scalar<cudf::timestamp_ns>(cudf::duration_ns{-ns_per_row}, true);
  auto zero_value      = cudf::timestamp_scalar<cudf::timestamp_ns>(cudf::duration_ns{0}, true);
  auto const minus_one = cudf::ast::literal(minus_one_value);
  auto const zero      = cudf::ast::literal(zero_value);
  using cudf::ast::ast_operator;
  auto const ge_minus_one = cudf::ast::operation(ast_operator::GREATER_EQUAL, col1_ref, minus_one);
  auto const gt_minus_one = cudf::ast::operation(ast_operator::GREATER, col1_ref, minus_one);
  auto const ge_zero      = cudf::ast::operation(ast_operator::GREATER_EQUAL, col1_ref, zero);
  auto const lt_zero      = cudf::ast::operation(ast_operator::LESS, col1_ref, zero);
  auto const le_zero      = cudf::ast::operation(ast_operator::LESS_EQUAL, col1_ref, zero);
  auto const is_null      = cudf::ast::operation(ast_operator::IS_NULL, col1_ref);

  using row_groups_type = std::vector<cudf::size_type>;
  auto const all        = std::pair(row_groups_type{0, 1}, int64_t{num_rows});
  auto const pre_epoch  = std::pair(row_groups_type{0}, int64_t{rows_per_row_group});
  auto const post_epoch = std::pair(row_groups_type{1}, int64_t{rows_per_row_group});
  auto const none       = std::pair(row_groups_type{}, int64_t{0});

  auto const type_order  = ColumnOrder{ColumnOrder::TYPE_ORDER};
  auto const int96_order = ColumnOrder{ColumnOrder::INT96_TIMESTAMP_ORDER};

  // Unordered INT96 min/max of `col1` are ignored: no column orders, `TYPE_ORDER`, or no entry
  for (auto const& column_orders : {std::optional<std::vector<ColumnOrder>>{},
                                    std::optional{std::vector{int96_order, type_order}},
                                    std::optional{std::vector{int96_order}}}) {
    SCOPED_TRACE(column_orders.has_value() ? column_orders->size() : 0);
    EXPECT_EQ(prune(column_orders, ge_zero), all);
    // Null counts are still used
    EXPECT_EQ(prune(column_orders, is_null), none);
  }

  // Ordered INT96 min/max of `col1` prune at the boundaries
  auto const ordered = std::optional{std::vector{type_order, int96_order}};
  EXPECT_EQ(prune(ordered, ge_minus_one), all);
  EXPECT_EQ(prune(ordered, gt_minus_one), post_epoch);
  EXPECT_EQ(prune(ordered, lt_zero), pre_epoch);
  EXPECT_EQ(prune(ordered, le_zero), all);
  // Deprecated INT96 min/max have no defined order, so only the page index prunes
  auto const deprecated_only = [](int, ColumnChunk& chunk) {
    chunk.meta_data.statistics.min_value.reset();
    chunk.meta_data.statistics.max_value.reset();
  };
  EXPECT_EQ(prune(ordered, ge_zero, deprecated_only),
            std::pair(row_groups_type{0, 1}, int64_t{rows_per_row_group}));
  // A min alone cannot rule out a max that overflows, so only the page index prunes
  auto const min_only = [](int, ColumnChunk& chunk) {
    chunk.meta_data.statistics.max.reset();
    chunk.meta_data.statistics.max_value.reset();
  };
  EXPECT_EQ(prune(ordered, lt_zero, min_only),
            std::pair(row_groups_type{0, 1}, int64_t{rows_per_row_group}));
  // A max that overflows `timestamp_ns` is ignored along with its min, as rows holding such
  // values wrap around when read
  auto const overflow_max = [&](int rg, ColumnChunk& chunk) {
    if (rg == 1) {
      chunk.meta_data.statistics.max           = chunk.meta_data.statistics.max_value =
        chunk.column_index->max_values.front() = sentinel;
    }
  };
  EXPECT_EQ(prune(ordered, ge_zero, overflow_max), post_epoch);
  EXPECT_EQ(prune(ordered, lt_zero, overflow_max), all);
  // A post-epoch min written as a full day of nanoseconds on the day before no longer orders like
  // the converted values, so it is ignored along with its max
  auto const unnormalized_min = [](int rg, ColumnChunk& chunk) {
    if (rg == 1) {
      auto const [nanos, days]       = duration_to_int96(cudf::duration_ns{0});
      chunk.meta_data.statistics.min = chunk.meta_data.statistics.min_value =
        chunk.column_index->min_values.front() =
          to_int96_bytes({nanos + 86'400 * ns_per_row, days - 1});
    }
  };
  EXPECT_EQ(prune(ordered, lt_zero, unnormalized_min), all);
}

TEST_F(HybridScanTest, FilterWrittenNaNCounts)
{
  // Row groups of three 4-row pages
  auto constexpr nan = std::numeric_limits<float>::quiet_NaN();
  auto const col     = cudf::test::fixed_width_column_wrapper<float>{
    {1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f,    // no NaN
         1.f, 1.f, 1.f, 1.f, 2.f, 3.f, 4.f, 5.f, 1.f, 1.f, 1.f, 1.f,    // no NaN
         1.f, 1.f, 1.f, 1.f, nan, 1.f, 1.f, 1.f, nan, nan, nan, nan}};  // no, partial, and all NaN
  std::vector<char> buffer;
  cudf::io::write_parquet(
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{&buffer}, cudf::table_view{{col}})
      .stats_level(cudf::io::statistics_freq::STATISTICS_COLUMN)
      .row_group_size_rows(12)
      .max_page_size_rows(4)
      .max_page_fragment_size(4));

  auto const stream = cudf::get_default_stream();
  auto const mr     = cudf::get_current_device_resource_ref();

  // `col0 != 1`, which a NaN satisfies
  auto one_value     = cudf::numeric_scalar<float>(1, true, stream, mr);
  auto one           = cudf::ast::literal(one_value);
  auto col_ref_0     = cudf::ast::column_reference(0);
  auto const filter  = cudf::ast::operation(cudf::ast::ast_operator::NOT_EQUAL, col_ref_0, one);
  auto const options = cudf::io::parquet_reader_options::builder().filter(filter).build();

  auto datasource = cudf::io::datasource::create(cudf::host_span<std::byte const>(
    reinterpret_cast<std::byte const*>(buffer.data()), buffer.size()));
  auto reader     = cudf::io::parquet::experimental::hybrid_scan_reader(
    *cudf::io::parquet::fetch_footer_to_host(*datasource), options);
  reader.setup_page_index(
    *cudf::io::parquet::fetch_page_index_to_host(*datasource, reader.page_index_byte_range()));
  auto const row_groups = reader.all_row_groups(options);
  ASSERT_EQ(row_groups.size(), 3ul);
  // cudf writes no column index for the chunk with NaN pages, so its pages are all kept
  EXPECT_EQ(reader.parquet_metadata()->row_groups[2].columns[0].column_index_length, 0);

  // The NaN-free constant row group and pages are pruned, and the NaN pages are kept
  EXPECT_EQ(reader.filter_row_groups_with_stats(row_groups, options, stream),
            (std::vector<cudf::size_type>{1, 2}));
  auto const row_mask = cudf::replace_nulls(
    *reader.build_row_mask_with_page_index_stats(row_groups, options, stream, mr),
    cudf::numeric_scalar<bool>(true, true, stream, mr),
    stream,
    mr);
  EXPECT_EQ(std::ranges::count(cudf::test::to_host<bool>(*row_mask).first, true), 16);

  // The NaN rows come back
  auto const expected =
    cudf::test::fixed_width_column_wrapper<float>{{2.f, 3.f, 4.f, 5.f, nan, nan, nan, nan, nan}};
  auto const result = hybrid_scan_single_step(*datasource, filter, {}, false, false, stream, mr);
  CUDF_TEST_EXPECT_TABLES_EQUIVALENT(cudf::table_view{{expected}}, result->view());
}

TEST_F(HybridScanTest, MaterializeStrings)
{
  std::mt19937 gen(0xbee);

  auto const num_concat   = 2;
  auto constexpr num_rows = num_ordered_rows;

  // uint32_t(non-nullable)
  auto col0 = testdata::ascending<uint32_t>();

  // str(non-nullable)
  auto col1 = testdata::ascending<cudf::string_view>();

  // str(nullable)
  std::vector<std::string> strings{
    "abc", "x", "bananas", "gpu", "minty", "backspace", "", "cayenne", "turbine", "soft"};
  std::uniform_int_distribution<int> uni(0, strings.size() - 1);
  auto string_iter = cudf::detail::make_counting_transform_iterator(
    0, [&](cudf::size_type idx) { return strings[uni(gen)]; });
  std::bernoulli_distribution bn(0.7f);
  auto string_valids =
    cudf::detail::make_counting_transform_iterator(0, [&](int index) { return bn(gen); });
  auto col2 =
    cudf::test::strings_column_wrapper{string_iter, string_iter + num_rows, string_valids};

  test_hybrid_scan<num_concat, num_rows>({col0, col1, col2});
}

TEST_F(HybridScanTest, MaterializeLists)
{
  std::mt19937 gen(0xadd);

  auto const num_concat            = 2;
  auto constexpr num_rows          = num_ordered_rows;
  auto constexpr lists_per_row     = 2;
  auto constexpr max_vals_per_list = 3;

  // uint32_t(non-nullable)
  auto col0 = testdata::ascending<uint32_t>();

  // list<int32_t(nullable)>(nullable)
  auto col1 = make_parquet_list_col<int32_t>(gen, num_rows, max_vals_per_list, true);

  // list<list<int32_t(nullable)>(nullable)>(nullable)
  auto col2 =
    make_parquet_list_list_col<int32_t>(0, num_rows, lists_per_row, max_vals_per_list, true);

  // list<int32_t(non-nullable)>(non-nullable)
  auto col3 = make_parquet_list_col<int32_t>(gen, num_rows, max_vals_per_list, false);

  // list<list<int32_t(non-nullable)>(non-nullable)>(non-nullable)
  auto col4 =
    make_parquet_list_list_col<int32_t>(0, num_rows, lists_per_row, max_vals_per_list, false);

  // list<list<bool(nullable)>(nullable)>(nullable)
  auto col5 = make_parquet_list_list_col<bool>(0, num_rows, lists_per_row, max_vals_per_list, true);

  test_hybrid_scan<num_concat, num_rows>({col0, *col1, *col2, *col3, *col4, *col5});
}

TEST_F(HybridScanTest, MaterializeListsOfStrings)
{
  std::mt19937 gen(0xc0c0a);

  // uint32_t(non-nullable)
  auto col0 = testdata::ascending<uint32_t>();

  // list<str(non-nullable)>(non-nullable)
  auto col1 = make_list_str_column(gen, false, false);

  // list<str(non-nullable)>(nullable)
  auto col2 = make_list_str_column(gen, false, true);

  // list<str(nullable)>(non-nullable)
  auto col3 = make_list_str_column(gen, true, false);

  // list<list<str(nullable)>>(nullable)
  auto col4 = make_list_str_column(gen, true, true);

  test_hybrid_scan({col0, *col1, *col2, *col3, *col4}, false);
}

TEST_F(HybridScanTest, ConsecutivePrunedPageOffsets)
{
  std::mt19937 gen(0x5ca1e);
  auto constexpr num_rows = num_ordered_rows;

  auto col0 = testdata::ascending<uint32_t>();
  auto col1 = testdata::ascending<cudf::string_view>();
  auto col2 = make_parquet_list_col<int32_t>(gen, num_rows, 3, true);
  col2      = cudf::purge_nonempty_nulls(col2->view());
  auto col3 = make_parquet_list_list_col<int32_t>(0, num_rows, 2, 3, true);
  col3      = cudf::purge_nonempty_nulls(col3->view());
  auto col4 = make_list_str_column(gen, true, true);
  col4      = cudf::purge_nonempty_nulls(col4->view());

  auto const input = cudf::table_view{{col0, col1, *col2, *col3, *col4}};

  auto const filepath = temp_env->get_temp_filepath("ConsecutivePrunedPageOffsets.parquet");
  {
    auto metadata = cudf::io::table_input_metadata(input);
    metadata.column_metadata[0].set_name("col0");

    auto const write_options =
      cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, input)
        .metadata(std::move(metadata))
        .row_group_size_rows(num_rows)
        .max_page_size_rows(page_size_for_ordered_tests)
        .stats_level(cudf::io::statistics_freq::STATISTICS_COLUMN)
        .build();
    cudf::io::write_parquet(write_options);
  }

  auto const stream = cudf::get_default_stream();
  auto const mr     = cudf::get_current_device_resource_ref();

  // Helper to validate monotonic string and list offsets
  auto const expect_monotonic_offsets = [](auto& self, cudf::column_view const& column) -> void {
    EXPECT_FALSE(cudf::has_nonempty_nulls(column));

    if (column.type().id() == cudf::type_id::STRING) {
      auto const offsets      = cudf::strings_column_view{column}.offsets();
      auto const host_offsets = cudf::test::to_host<cudf::size_type>(offsets).first;
      EXPECT_TRUE(std::is_sorted(host_offsets.begin(), host_offsets.end()));
      return;
    }

    if (column.type().id() == cudf::type_id::LIST) {
      auto const lists        = cudf::lists_column_view{column};
      auto const host_offsets = cudf::test::to_host<cudf::size_type>(lists.offsets()).first;
      EXPECT_TRUE(std::is_sorted(host_offsets.begin(), host_offsets.end()));
      self(self, lists.child());
      return;
    }

    for (auto index = cudf::size_type{0}; index < column.num_children(); ++index) {
      self(self, column.child(index));
    }
  };

  // Helper to validate the `offsets` children of string and list column
  auto const validate = [&](cudf::ast::operation const& filter,
                            std::vector<cudf::size_type> const& expected_slices) {
    auto datasource = cudf::io::datasource::create({filepath});

    auto const expected = cudf::concatenate(cudf::slice(input, expected_slices));
    // Read with column chunk-level and page-level payload I/O
    auto const results =
      std::array{hybrid_scan(*datasource, filter, {}, true, false, stream, mr),
                 chunked_sparse_hybrid_scan_multifile(
                   cudf::io::source_info{filepath}, filter, {}, true, stream, mr)};

    for (auto const& [filter_table, payload_table] : results) {
      CUDF_TEST_EXPECT_TABLES_EQUIVALENT(expected->view().select({0}), filter_table->view());
      CUDF_TEST_EXPECT_TABLES_EQUIVALENT(expected->view().select({1, 2, 3, 4}),
                                         payload_table->view());
      for (auto const& column : payload_table->view()) {
        expect_monotonic_offsets(expect_monotonic_offsets, column);
      }
    }
  };

  auto const col_ref = cudf::ast::column_name_reference{"col0"};

  // Prune two leading pages.
  auto middle_value = cudf::numeric_scalar<uint32_t>{2 * page_size_for_ordered_tests / 100};
  auto middle       = cudf::ast::literal{middle_value};
  auto const keep_trailing =
    cudf::ast::operation{cudf::ast::ast_operator::GREATER_EQUAL, col_ref, middle};
  validate(keep_trailing, {2 * page_size_for_ordered_tests, num_rows});

  // Prune two trailing pages.
  auto const keep_leading = cudf::ast::operation{cudf::ast::ast_operator::LESS, col_ref, middle};
  validate(keep_leading, {0, 2 * page_size_for_ordered_tests});

  // Prune two middle pages.
  auto lower_value      = cudf::numeric_scalar<uint32_t>{page_size_for_ordered_tests / 100};
  auto upper_value      = cudf::numeric_scalar<uint32_t>{3 * page_size_for_ordered_tests / 100};
  auto lower            = cudf::ast::literal{lower_value};
  auto upper            = cudf::ast::literal{upper_value};
  auto const keep_first = cudf::ast::operation{cudf::ast::ast_operator::LESS, col_ref, lower};
  auto const keep_last =
    cudf::ast::operation{cudf::ast::ast_operator::GREATER_EQUAL, col_ref, upper};
  auto const keep_outer =
    cudf::ast::operation{cudf::ast::ast_operator::LOGICAL_OR, keep_first, keep_last};
  validate(keep_outer, {0, page_size_for_ordered_tests, 3 * page_size_for_ordered_tests, num_rows});
}

TEST_F(HybridScanTest, MaterializeUsesMemoryResources)
{
  auto constexpr num_rows = 10'000;
  auto const sequence     = cuda::counting_iterator<int32_t>{0};
  auto const valids       = cuda::transform_iterator(sequence, [](auto i) { return i % 7 != 0; });
  auto const strings =
    cuda::transform_iterator(sequence, [](auto i) { return "value_" + std::to_string(i % 100); });

  // Filter column: INT32. Payload columns: nullable STRING, DECIMAL32 and LIST<DECIMAL32>
  cudf::test::fixed_width_column_wrapper<int32_t> ints(sequence, sequence + num_rows);
  cudf::test::strings_column_wrapper strs(strings, strings + num_rows, valids);
  cudf::test::fixed_point_column_wrapper<int32_t> decimals(
    sequence, sequence + num_rows, valids, numeric::scale_type{-2});
  auto const offsets = cuda::transform_iterator(sequence, [](auto i) { return 2 * i; });
  cudf::test::fixed_width_column_wrapper<int32_t> list_offsets(offsets, offsets + num_rows + 1);
  cudf::test::fixed_point_column_wrapper<int32_t> list_decimals(
    sequence, sequence + 2 * num_rows, numeric::scale_type{-2});
  auto const lists =
    cudf::make_lists_column(num_rows,
                            list_offsets.release(),
                            list_decimals.release(),
                            0,
                            cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
  auto const input =
    cudf::table_view{std::vector<cudf::column_view>{ints, strs, decimals, lists->view()}};

  cudf::io::table_input_metadata metadata(input);
  for (auto i = 0; i < input.num_columns(); ++i) {
    metadata.column_metadata[i].set_name("col" + std::to_string(i));
  }
  std::vector<char> buffer;
  cudf::io::write_parquet(
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{&buffer}, input)
      .metadata(std::move(metadata))
      .compression(cudf::io::compression_type::SNAPPY)
      .dictionary_policy(cudf::io::dictionary_policy::NEVER)
      .row_group_size_rows(num_rows / 4)
      .max_page_size_rows(num_rows / 16)
      .build());

  // Filtering AST - col0 < num_rows / 3
  auto literal_value = cudf::numeric_scalar<int32_t>(num_rows / 3);
  auto literal       = cudf::ast::literal(literal_value);
  auto col_ref       = cudf::ast::column_name_reference("col0");
  auto filter        = cudf::ast::operation(cudf::ast::ast_operator::LESS, col_ref, literal);
  auto const options =
    cudf::io::parquet_reader_options::builder(
      cudf::io::source_info{cudf::host_span<char const>(buffer.data(), buffer.size())})
      .filter(filter)
      .decimal_width(cudf::type_id::DECIMAL128)
      .prepend_row_index_column(true)
      .build();

  auto const stream   = cudf::test::get_default_stream();
  auto const expected = cudf::io::read_parquet(options, stream);

  auto datasource          = cudf::io::datasource::create(cudf::host_span<std::byte const>(
    reinterpret_cast<std::byte const*>(buffer.data()), buffer.size()));
  auto const footer_buffer = cudf::io::parquet::fetch_footer_to_host(*datasource);
  auto reader =
    std::make_unique<cudf::io::parquet::experimental::hybrid_scan_reader>(*footer_buffer, options);
  auto const row_groups = reader->all_row_groups(options);

  // Inputs to the materialize calls come from the setup resource
  cudf::test::memory_resource_test_harness harness;
  auto row_mask =
    reader->build_all_true_row_mask(row_groups, stream, cudf::memory_resources{harness.setup_mr()});
  auto row_mask_view = row_mask->mutable_view();
  auto [filter_buffers, filter_data, filter_tasks] =
    cudf::io::parquet::fetch_byte_ranges_to_device_async(
      *datasource,
      reader->filter_column_chunks_byte_ranges(row_groups, options),
      cudf::io::parquet::io_submission_policy::SERIALIZE,
      stream,
      harness.setup_mr());
  filter_tasks.get();
  auto [payload_buffers, payload_data, payload_tasks] =
    cudf::io::parquet::fetch_byte_ranges_to_device_async(
      *datasource,
      reader->payload_column_chunks_byte_ranges(row_groups, options),
      cudf::io::parquet::io_submission_policy::SERIALIZE,
      stream,
      harness.setup_mr());
  payload_tasks.get();

  {
    auto const filter_table =
      reader
        ->materialize_filter_columns(row_groups,
                                     filter_data,
                                     row_mask_view,
                                     cudf::io::parquet::experimental::use_data_page_mask::NO,
                                     options,
                                     stream,
                                     harness.resources())
        .tbl;
    auto const payload_table =
      reader
        ->materialize_payload_columns(row_groups,
                                      payload_data,
                                      row_mask->view(),
                                      cudf::io::parquet::experimental::use_data_page_mask::NO,
                                      options,
                                      stream,
                                      harness.resources())
        .tbl;
    // The reader holds its temporary intermediates until it is destroyed
    reader.reset();
    harness.expect_resource_usage(filter_table->alloc_size() + payload_table->alloc_size(),
                                  {cudf::test::output_allocation_expectation::EXACT,
                                   cudf::test::temporary_allocation_expectation::SOME},
                                  stream);

    // Expected columns: row_index, col0, col1, col2, col3
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(expected.tbl->view().select({0, 1}), filter_table->view());
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(expected.tbl->view().select({2, 3, 4}),
                                       payload_table->view());
  }
  harness.expect_no_live_allocations(stream);
}

TEST_F(HybridScanTest, MaterializeStructs)
{
  std::mt19937 gen(0xbaLL);

  auto const num_concat   = 2;
  auto constexpr num_rows = num_ordered_rows;

  // uint32_t(non-nullable)
  auto col0 = testdata::ascending<uint32_t>();

  // Validity helpers
  std::bernoulli_distribution bn(0.7f);
  auto valids =
    cudf::detail::make_counting_transform_iterator(0, [&](int index) { return bn(gen); });
  auto struct_valids_iter =
    cudf::detail::make_counting_transform_iterator(0, [&](int index) { return index % 121; });
  std::vector<bool> struct_valids(num_rows);
  std::copy(struct_valids_iter, struct_valids_iter + num_rows, struct_valids.begin());

  // strings helpers
  std::vector<std::string> strings{
    "abc", "x", "bananas", "gpu", "minty", "backspace", "", "cayenne", "turbine", "soft"};
  std::uniform_int_distribution<int> uni(0, strings.size() - 1);
  auto string_iter = cudf::detail::make_counting_transform_iterator(
    0, [&](cudf::size_type idx) { return strings[uni(gen)]; });

  // struct<list<str(nullable)>(nullable), int(nullable), float(non-nullable)>(nullable)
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

  // struct<str(nullable), str(non-nullable), bool(nullable)>(nullable)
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

  test_hybrid_scan<num_concat, num_rows>({col0, *col1, *col2});
}

TEST_F(HybridScanTest, MaterializeListsOfStructs)
{
  std::mt19937 gen(0xcaLL);

  auto constexpr num_concat = 2;
  auto constexpr num_rows   = num_ordered_rows;

  // uint32_t(non-nullable)
  auto col0 = testdata::ascending<uint32_t>();

  // Validity helpers
  std::bernoulli_distribution bn(0.7f);
  auto valids =
    cudf::detail::make_counting_transform_iterator(0, [&](int index) { return bn(gen); });
  auto list_valids =
    cudf::detail::make_counting_transform_iterator(0, [&](int index) { return index % 100; });
  auto struct_valids_iter =
    cudf::detail::make_counting_transform_iterator(0, [&](int index) { return index % 150; });
  std::vector<bool> struct_valids(num_rows);
  std::copy(struct_valids_iter, struct_valids_iter + num_rows, struct_valids.begin());

  // list<struct<list<str(nullable)>(nullable), int(nullable),
  // float(non-nullable)>(nullable)>(nullable)
  auto struct1_list = make_list_str_column(gen, true, true);
  auto values       = cuda::counting_iterator<int>{0};
  cudf::test::fixed_width_column_wrapper<float> struct1_floats(values, values + num_rows, valids);
  std::vector<std::unique_ptr<cudf::column>> struct1_children;
  struct1_children.push_back(std::move(struct1_list));
  struct1_children.push_back(struct1_floats.release());
  cudf::test::structs_column_wrapper _struct1(std::move(struct1_children), struct_valids);
  auto struct1 = cudf::purge_nonempty_nulls(_struct1);

  auto col1_offsets_iter = cuda::counting_iterator<int32_t>{0};
  auto col1_offsets_col  = cudf::test::fixed_width_column_wrapper<int32_t>(
    col1_offsets_iter, col1_offsets_iter + num_rows + 1);
  auto [null_mask, null_count] =
    cudf::test::detail::make_null_mask(list_valids, list_valids + num_rows);
  auto col1 = cudf::make_lists_column(
    num_rows, col1_offsets_col.release(), std::move(struct1), null_count, std::move(null_mask));

  // strings helpers
  std::vector<std::string> strings{
    "abc", "x", "bananas", "gpu", "minty", "backspace", "", "cayenne", "turbine", "soft"};
  std::uniform_int_distribution<int> uni(0, strings.size() - 1);
  auto string_iter = cudf::detail::make_counting_transform_iterator(
    0, [&](cudf::size_type idx) { return strings[uni(gen)]; });

  // list<struct<str(nullable), str(non-nullable), bool(nullable)>(non-nullable)>(nullable)
  auto struct2_str =
    cudf::test::strings_column_wrapper{string_iter, string_iter + num_rows, valids};
  auto struct2_str_non_nullable =
    cudf::test::strings_column_wrapper{string_iter, string_iter + num_rows};
  auto struct2_bool =
    cudf::test::fixed_width_column_wrapper<bool>(values, values + num_rows, valids);
  std::vector<std::unique_ptr<cudf::column>> struct2_children;
  struct2_children.push_back(struct2_str.release());
  struct2_children.push_back(struct2_str_non_nullable.release());
  struct2_children.push_back(struct2_bool.release());
  cudf::test::structs_column_wrapper _struct2(std::move(struct2_children));
  auto struct2 = cudf::purge_nonempty_nulls(_struct2);

  auto col2_offsets_iter = cuda::counting_iterator<int32_t>{0};
  auto col2_offsets_col  = cudf::test::fixed_width_column_wrapper<int32_t>(
    col2_offsets_iter, col2_offsets_iter + num_rows + 1);
  std::tie(null_mask, null_count) =
    cudf::test::detail::make_null_mask(list_valids, list_valids + num_rows);
  auto col2 = cudf::make_lists_column(
    num_rows, col2_offsets_col.release(), std::move(struct2), null_count, std::move(null_mask));

  test_hybrid_scan<num_concat, num_rows>({col0, *col1, *col2});
}

TEST_F(HybridScanTest, MaterializeMixedPayloadColumns)
{
  std::mt19937 gen(0xcaffe);

  auto constexpr num_rows = num_ordered_rows;

  // uint32_t(non-nullable)
  auto col0 = testdata::ascending<uint32_t>();
  // str(non-nullable)
  auto col1 = testdata::ascending<cudf::string_view>();

  // Validity helpers
  std::bernoulli_distribution bn(0.7f);
  auto valids =
    cudf::detail::make_counting_transform_iterator(0, [&](int index) { return bn(gen); });
  auto list_valids =
    cudf::detail::make_counting_transform_iterator(0, [&](int index) { return index % 100; });
  auto struct_valids_iter =
    cudf::detail::make_counting_transform_iterator(0, [&](int index) { return index % 121; });
  std::vector<bool> struct_valids(num_rows);
  std::copy(struct_valids_iter, struct_valids_iter + num_rows, struct_valids.begin());

  // str and list<str> helpers
  std::vector<std::string> strings{
    "abc", "x", "bananas", "gpu", "minty", "backspace", "", "cayenne", "turbine", "soft"};
  std::uniform_int_distribution<int> uni(0, strings.size() - 1);
  auto string_iter = cudf::detail::make_counting_transform_iterator(
    0, [&](cudf::size_type idx) { return strings[uni(gen)]; });

  // list<bool(nullable)>(nullable)
  auto bools_iter = cudf::detail::make_counting_transform_iterator(0, [](auto i) { return i % 2; });
  auto bools_col =
    cudf::test::fixed_width_column_wrapper<bool>(bools_iter, bools_iter + num_rows, valids);
  auto offsets_iter = cuda::counting_iterator<int32_t>{0};
  auto offsets_col =
    cudf::test::fixed_width_column_wrapper<int32_t>(offsets_iter, offsets_iter + num_rows + 1);
  auto [null_mask, null_count] =
    cudf::test::detail::make_null_mask(list_valids, list_valids + num_rows);
  auto col2 = cudf::make_lists_column(
    num_rows, offsets_col.release(), bools_col.release(), null_count, std::move(null_mask));
  // list<list<bool(nullable)>(nullable)>(nullable)
  auto col3 = make_parquet_list_list_col<bool>(0, num_rows, 5, 8, true);

  // list<str(nullable)>(must be non-nullable)
  auto const make_list_str_column = [&](bool is_nullable) {
    constexpr int string_per_row  = 3;
    constexpr int num_string_rows = num_rows * string_per_row;
    cudf::test::strings_column_wrapper string_col{
      string_iter, string_iter + num_string_rows, valids};
    auto offset_iter = cudf::detail::make_counting_transform_iterator(
      0, [](cudf::size_type idx) { return idx * string_per_row; });
    cudf::test::fixed_width_column_wrapper<cudf::size_type> offsets(offset_iter,
                                                                    offset_iter + num_rows + 1);
    auto [null_mask, null_count] = [&]() {
      if (is_nullable) {
        return cudf::test::detail::make_null_mask(list_valids, list_valids + num_rows);
      } else {
        return std::make_pair(cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED), 0);
      }
    }();
    return cudf::make_lists_column(
      num_rows, offsets.release(), string_col.release(), null_count, std::move(null_mask));
  };

  // str(nullable)
  auto col4 = cudf::test::strings_column_wrapper{string_iter, string_iter + num_rows, valids};

  // list<str(nullable)>(non-nullable)
  auto col5 = make_list_str_column(false);

  // list<str(nullable)>(nullable)
  auto col6 = make_list_str_column(true);

  // struct<list<str(nullable)>(nullable), int(nullable), float(nullable)>(nullable)
  auto values    = cuda::counting_iterator<int>{0};
  auto col7_list = make_list_str_column(true);
  cudf::test::fixed_width_column_wrapper<int> col7_ints(values, values + num_rows, valids);
  cudf::test::fixed_width_column_wrapper<float> col7_floats(values, values + num_rows, valids);
  std::vector<std::unique_ptr<cudf::column>> col7_children;
  col7_children.push_back(std::move(col7_list));
  col7_children.push_back(col7_ints.release());
  col7_children.push_back(col7_floats.release());
  cudf::test::structs_column_wrapper _col7(std::move(col7_children), struct_valids);
  auto col7 = cudf::purge_nonempty_nulls(_col7);

  // struct<str(nullable), bool(nullable)>(nullable)
  auto col8_str = cudf::test::strings_column_wrapper{string_iter, string_iter + num_rows, valids};
  cudf::test::fixed_width_column_wrapper<bool> col8_bools(values, values + num_rows, valids);
  std::vector<std::unique_ptr<cudf::column>> col8_children;
  col8_children.push_back(col8_str.release());
  col8_children.push_back(col8_bools.release());
  cudf::test::structs_column_wrapper _col8(std::move(col8_children), struct_valids);
  auto col8 = cudf::purge_nonempty_nulls(_col8);

  // list<list<str(nullable)>(nullable)>(nullable)
  constexpr int string_per_row  = 3;
  constexpr int lists_per_list  = 2;
  constexpr int num_string_rows = num_rows * string_per_row * lists_per_list;
  cudf::test::strings_column_wrapper string_col{string_iter, string_iter + num_string_rows, valids};
  auto offset_iter = cudf::detail::make_counting_transform_iterator(
    0, [](cudf::size_type idx) { return idx * string_per_row; });
  cudf::test::fixed_width_column_wrapper<cudf::size_type> list_offsets(
    offset_iter, offset_iter + (num_rows * lists_per_list) + 1);
  std::tie(null_mask, null_count) =
    cudf::test::detail::make_null_mask(list_valids, list_valids + (num_rows * lists_per_list));

  auto list_col = cudf::make_lists_column(num_rows * lists_per_list,
                                          list_offsets.release(),
                                          string_col.release(),
                                          null_count,
                                          std::move(null_mask));

  auto list_list_offsets_iter = cudf::detail::make_counting_transform_iterator(
    0, [](cudf::size_type idx) { return idx * lists_per_list; });
  cudf::test::fixed_width_column_wrapper<cudf::size_type> list_list_offsets(
    list_list_offsets_iter, list_list_offsets_iter + num_rows + 1);
  auto list_list_valids =
    cudf::detail::make_counting_transform_iterator(0, [&](int index) { return index % 80; });
  std::tie(null_mask, null_count) =
    cudf::test::detail::make_null_mask(list_list_valids, list_list_valids + num_rows);

  auto col9 = cudf::make_lists_column(
    num_rows, list_list_offsets.release(), std::move(list_col), null_count, std::move(null_mask));

  auto constexpr num_concat = 3;
  test_hybrid_scan<num_concat, num_rows>(
    {col0, col1, *col2, *col3, col4, *col5, *col6, *col7, *col8, *col9}, false);
}

template <bool use_jit_filter>
void extended_filter_expressions_test()
{
  srand(0xbeef);
  using T = uint64_t;

  auto constexpr num_concat                   = 1;
  auto const& [written_table, parquet_buffer] = create_parquet_with_stats<T, num_concat>();

  auto stream = cudf::get_default_stream();
  auto mr     = cudf::get_current_device_resource_ref();

  // Create datasource from buffer
  auto const datasource     = cudf::io::datasource::create(cudf::host_span<std::byte const>(
    reinterpret_cast<std::byte const*>(parquet_buffer.data()), parquet_buffer.size()));
  auto const datasource_ref = std::ref(*datasource);

  auto col_ref0 = cudf::ast::column_reference(0);
  auto col_ref1 = cudf::ast::column_reference(1);

  auto constexpr case_sensitive_names = true;

  // Filter: (col0 < 100) and (col0 < col1)
  {
    auto literal_value = cudf::numeric_scalar<T>(100);
    auto literal       = cudf::ast::literal(literal_value);
    auto col0_lt_100   = cudf::ast::operation(cudf::ast::ast_operator::LESS, col_ref0, literal);
    auto col0_lt_col1  = cudf::ast::operation(cudf::ast::ast_operator::LESS, col_ref0, col_ref1);
    auto filter =
      cudf::ast::operation(cudf::ast::ast_operator::LOGICAL_AND, col0_lt_100, col0_lt_col1);

    auto [filter_table, payload_table] = hybrid_scan(
      datasource_ref, filter, std::nullopt, case_sensitive_names, use_jit_filter, stream, mr);

    auto read_single_step = hybrid_scan_single_step(
      datasource_ref, filter, std::nullopt, case_sensitive_names, use_jit_filter, stream, mr);

    auto predicate = cudf::compute_column(written_table->view(), filter);
    auto expected  = cudf::apply_retention_mask(written_table->view(), *predicate);

    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(expected->view(), read_single_step->view());
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(expected->select({1, 0}), filter_table->view());
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(expected->select({2}), payload_table->view());
  }

  // Filter: (col0 < 10) or ((col0 + col1 > 0) and (col1 < 1))
  {
    auto literal_10_value = cudf::numeric_scalar<T>(10);
    auto literal_10       = cudf::ast::literal(literal_10_value);
    auto literal_0_value  = cudf::numeric_scalar<T>(0);
    auto literal_0        = cudf::ast::literal(literal_0_value);
    auto literal_1_value  = cudf::numeric_scalar<T>(1);
    auto literal_1        = cudf::ast::literal(literal_1_value);

    auto col0_lt_10     = cudf::ast::operation(cudf::ast::ast_operator::LESS, col_ref0, literal_10);
    auto col0_plus_col1 = cudf::ast::operation(cudf::ast::ast_operator::ADD, col_ref0, col_ref1);
    auto col0_plus_col1_gt_0 =
      cudf::ast::operation(cudf::ast::ast_operator::GREATER, col0_plus_col1, literal_0);
    auto col1_lt_1 = cudf::ast::operation(cudf::ast::ast_operator::LESS, col_ref1, literal_1);
    auto col0_plus_col1_gt_0_expr =
      cudf::ast::operation(cudf::ast::ast_operator::LOGICAL_AND, col0_plus_col1_gt_0, col1_lt_1);

    auto filter = cudf::ast::operation(
      cudf::ast::ast_operator::LOGICAL_OR, col0_lt_10, col0_plus_col1_gt_0_expr);

    auto [filter_table, payload_table] = hybrid_scan(
      datasource_ref, filter, std::nullopt, case_sensitive_names, use_jit_filter, stream, mr);

    auto read_single_step = hybrid_scan_single_step(
      datasource_ref, filter, std::nullopt, case_sensitive_names, use_jit_filter, stream, mr);

    auto predicate = cudf::compute_column(written_table->view(), filter);
    auto expected  = cudf::apply_retention_mask(written_table->view(), *predicate);

    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(expected->view(), read_single_step->view());
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(expected->select({1, 0}), filter_table->view());
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(expected->select({2}), payload_table->view());
  }
}

TEST_F(HybridScanTest, ExtendedFilterExpressionsAST) { extended_filter_expressions_test<false>(); }

TEST_F(HybridScanTest, ExtendedFilterExpressionsJIT) { extended_filter_expressions_test<true>(); }

TEST_F(HybridScanTest, StructChildFilterColumn)
{
  // struct<a:int32_t, b:int32_t> column
  auto child_a    = cudf::test::fixed_width_column_wrapper<int32_t>{0, 1, 2, 3, 4};
  auto child_b    = cudf::test::fixed_width_column_wrapper<int32_t>{10, 11, 12, 13, 14};
  auto struct_col = cudf::test::structs_column_wrapper{{child_a, child_b}}.release();

  auto input = cudf::table_view({*struct_col});

  cudf::io::table_input_metadata input_metadata(input);
  input_metadata.column_metadata[0].set_name("struct");
  input_metadata.column_metadata[0].child(0).set_name("a");
  input_metadata.column_metadata[0].child(1).set_name("b");

  auto const filepath = temp_env->get_temp_filepath("struct_col.parquet");
  {
    auto write_opts =
      cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, input)
        .metadata(std::move(input_metadata))
        .build();
    cudf::io::write_parquet(write_opts);
  }

  auto stream = cudf::get_default_stream();
  auto mr     = cudf::get_current_device_resource_ref();

  auto const col_ref = cudf::ast::column_name_reference("struct.a");
  auto scalar_val    = cudf::numeric_scalar<int32_t>(3);
  auto literal       = cudf::ast::literal(scalar_val);
  auto filter_expr   = cudf::ast::operation(cudf::ast::ast_operator::LESS, col_ref, literal);

  auto options = cudf::io::parquet_reader_options::builder().filter(filter_expr).build();

  auto datasource          = cudf::io::datasource::create(filepath);
  auto const footer_buffer = cudf::io::parquet::fetch_footer_to_host(*datasource);
  auto reader =
    std::make_unique<cudf::io::parquet::experimental::hybrid_scan_reader>(*footer_buffer, options);

  auto row_groups = reader->all_row_groups(options);
  auto row_mask   = reader->build_all_true_row_mask(row_groups, stream, mr);

  // Error case: Materialize filter column (struct_col.a)
  auto const filter_byte_ranges = reader->filter_column_chunks_byte_ranges(row_groups, options);
  auto [filter_bufs, filter_data, filter_tasks] =
    cudf::io::parquet::fetch_byte_ranges_to_device_async(
      *datasource,
      filter_byte_ranges,
      cudf::io::parquet::io_submission_policy::SERIALIZE,
      stream,
      mr);
  filter_tasks.get();

  using cudf::io::parquet::experimental::use_data_page_mask;
  auto row_mask_mutable = row_mask->mutable_view();
  EXPECT_THROW(
    std::ignore = reader->materialize_filter_columns(
      row_groups, filter_data, row_mask_mutable, use_data_page_mask::NO, options, stream, mr),
    std::invalid_argument);
}

TEST_F(HybridScanTest, SharedMetadataReaderMatchesReadParquet)
{
  using T                                     = int32_t;
  auto constexpr num_concat                   = 2;
  auto const& [written_table, parquet_buffer] = create_parquet_with_stats<T, num_concat>();

  auto const stream  = cudf::get_default_stream();
  auto const mr      = cudf::get_current_device_resource_ref();
  auto const options = cudf::io::parquet_reader_options::builder().build();

  auto datasource          = cudf::io::datasource::create(cudf::host_span<std::byte const>(
    reinterpret_cast<std::byte const*>(parquet_buffer.data()), parquet_buffer.size()));
  auto const footer_buffer = cudf::io::parquet::fetch_footer_to_host(*datasource);

  // Parse the file metadata once and share it across independent readers.
  auto const metadata =
    cudf::io::parquet::experimental::hybrid_scan_metadata{*footer_buffer, options};

  // Read all columns (single step) through a reader that borrows the shared metadata.
  auto const read_all_columns = [&] {
    auto const reader =
      std::make_unique<cudf::io::parquet::experimental::hybrid_scan_reader>(metadata);
    auto const row_groups       = reader->all_row_groups(options);
    auto const chunk_ranges     = reader->all_column_chunks_byte_ranges(row_groups, options);
    auto [buffers, data, tasks] = cudf::io::parquet::fetch_byte_ranges_to_device_async(
      *datasource, chunk_ranges, cudf::io::parquet::io_submission_policy::SERIALIZE, stream, mr);
    tasks.get();
    return reader->materialize_all_columns(row_groups, data, options, stream, mr).tbl;
  };

  // Two readers sharing one metadata instance each produce the same table as the main reader.
  auto const table_a = read_all_columns();
  auto const table_b = read_all_columns();

  auto const expected =
    cudf::io::read_parquet(
      cudf::io::parquet_reader_options::builder(cudf::io::source_info(cudf::host_span<char const>(
                                                  parquet_buffer.data(), parquet_buffer.size())))
        .build(),
      stream)
      .tbl;

  CUDF_TEST_EXPECT_TABLES_EQUIVALENT(expected->view(), table_a->view());
  CUDF_TEST_EXPECT_TABLES_EQUIVALENT(expected->view(), table_b->view());
}

TEST_F(HybridScanTest, SharedMetadataFromFileMetaDataMatchesReadParquet)
{
  using T                                     = int32_t;
  auto constexpr num_concat                   = 2;
  auto const& [written_table, parquet_buffer] = create_parquet_with_stats<T, num_concat>();

  auto const stream  = cudf::get_default_stream();
  auto const mr      = cudf::get_current_device_resource_ref();
  auto const options = cudf::io::parquet_reader_options::builder().build();

  auto datasource = cudf::io::datasource::create(cudf::host_span<std::byte const>(
    reinterpret_cast<std::byte const*>(parquet_buffer.data()), parquet_buffer.size()));

  // Obtain FileMetaData from an initial reader, then build shared metadata from it.
  auto const footer_buffer = cudf::io::parquet::fetch_footer_to_host(*datasource);
  auto const seed_reader =
    std::make_unique<cudf::io::parquet::experimental::hybrid_scan_reader>(*footer_buffer, options);
  auto file_metadata = *seed_reader->parquet_metadata();

  // Build shared metadata from the FileMetaData by copy and by move
  auto const copied_metadata =
    cudf::io::parquet::experimental::hybrid_scan_metadata{file_metadata, options};
  auto const moved_metadata =
    cudf::io::parquet::experimental::hybrid_scan_metadata{std::move(file_metadata), options};

  // Readers from either FileMetaData-derived metadata each produce the correct table.
  auto const read_all_columns = [&](auto const& metadata) {
    auto const reader =
      std::make_unique<cudf::io::parquet::experimental::hybrid_scan_reader>(metadata);
    auto const row_groups       = reader->all_row_groups(options);
    auto const chunk_ranges     = reader->all_column_chunks_byte_ranges(row_groups, options);
    auto [buffers, data, tasks] = cudf::io::parquet::fetch_byte_ranges_to_device_async(
      *datasource, chunk_ranges, cudf::io::parquet::io_submission_policy::SERIALIZE, stream, mr);
    tasks.get();
    return reader->materialize_all_columns(row_groups, data, options, stream, mr).tbl;
  };

  auto const table_a = read_all_columns(copied_metadata);
  auto const table_b = read_all_columns(moved_metadata);

  auto const expected =
    cudf::io::read_parquet(
      cudf::io::parquet_reader_options::builder(cudf::io::source_info(cudf::host_span<char const>(
                                                  parquet_buffer.data(), parquet_buffer.size())))
        .build(),
      stream)
      .tbl;

  CUDF_TEST_EXPECT_TABLES_EQUIVALENT(expected->view(), table_a->view());
  CUDF_TEST_EXPECT_TABLES_EQUIVALENT(expected->view(), table_b->view());
}

TEST_F(HybridScanTest, SharedMetadataConcurrentReadersMatchReadParquet)
{
  using T                                     = uint32_t;
  auto constexpr num_concat                   = 4;
  auto const& [written_table, parquet_buffer] = create_parquet_with_stats<T, num_concat>();

  auto const stream  = cudf::get_default_stream();
  auto const mr      = cudf::get_current_device_resource_ref();
  auto const options = cudf::io::parquet_reader_options::builder().build();

  auto datasource          = cudf::io::datasource::create(cudf::host_span<std::byte const>(
    reinterpret_cast<std::byte const*>(parquet_buffer.data()), parquet_buffer.size()));
  auto const footer_buffer = cudf::io::parquet::fetch_footer_to_host(*datasource);

  // Parse the metadata once and share it, by value, across two readers that are alive at the
  // same time, each responsible for a disjoint range of the file's row groups.
  auto const metadata =
    cudf::io::parquet::experimental::hybrid_scan_metadata{*footer_buffer, options};
  auto const reader_a =
    std::make_unique<cudf::io::parquet::experimental::hybrid_scan_reader>(metadata);
  auto const reader_b =
    std::make_unique<cudf::io::parquet::experimental::hybrid_scan_reader>(metadata);

  // Only one of the readers sharing this metadata sets up the page index.
  auto const page_index_byte_range = reader_a->page_index_byte_range();
  ASSERT_FALSE(page_index_byte_range.is_empty());
  auto const page_index_buffer =
    cudf::io::parquet::fetch_page_index_to_host(*datasource, page_index_byte_range);
  reader_a->setup_page_index(*page_index_buffer);

  // The page index materialized through `reader_a` must be visible through `reader_b` since both
  // readers share the same underlying metadata.
  auto const metadata_from_b = reader_b->parquet_metadata();
  ASSERT_GT(metadata_from_b->row_groups.size(), 1);
  for (auto const& row_group : metadata_from_b->row_groups) {
    for (auto const& column_chunk : row_group.columns) {
      EXPECT_TRUE(column_chunk.column_index.has_value());
      EXPECT_TRUE(column_chunk.offset_index.has_value());
    }
  }

  // Split the row groups into two disjoint ranges and read each range through a different reader
  // sharing the metadata, with both readers alive and used concurrently.
  auto const all_row_groups = reader_a->all_row_groups(options);
  auto const split          = all_row_groups.size() / 2;
  auto const row_groups_a =
    std::vector<cudf::size_type>(all_row_groups.begin(), all_row_groups.begin() + split);
  auto const row_groups_b =
    std::vector<cudf::size_type>(all_row_groups.begin() + split, all_row_groups.end());

  auto const materialize = [&](auto const& reader, auto const& row_group_indices) {
    auto const chunk_ranges     = reader->all_column_chunks_byte_ranges(row_group_indices, options);
    auto [buffers, data, tasks] = cudf::io::parquet::fetch_byte_ranges_to_device_async(
      *datasource, chunk_ranges, cudf::io::parquet::io_submission_policy::SERIALIZE, stream, mr);
    tasks.get();
    return reader->materialize_all_columns(row_group_indices, data, options, stream, mr).tbl;
  };

  auto const table_a = materialize(reader_a, row_groups_a);
  auto const table_b = materialize(reader_b, row_groups_b);

  auto const table =
    cudf::concatenate(std::vector<cudf::table_view>{table_a->view(), table_b->view()});
  auto const expected =
    cudf::io::read_parquet(
      cudf::io::parquet_reader_options::builder(cudf::io::source_info(cudf::host_span<char const>(
                                                  parquet_buffer.data(), parquet_buffer.size())))
        .build(),
      stream)
      .tbl;

  CUDF_TEST_EXPECT_TABLES_EQUIVALENT(expected->view(), table->view());
}

TEST_F(HybridScanTest, AllRowsPrunedReportsInputRowGroups)
{
  using cudf::io::parquet::experimental::use_data_page_mask;

  auto constexpr num_rows = 10;

  // Single row group, single filter column (col0) and single payload column (col1)
  auto values = cuda::counting_iterator<uint32_t>{0};
  cudf::test::fixed_width_column_wrapper<uint32_t> col0(values, values + num_rows);
  cudf::test::fixed_width_column_wrapper<uint32_t> col1(values, values + num_rows);
  auto table = cudf::table_view{{col0, col1}};

  std::string const filepath = temp_env->get_temp_filepath("AllRowsPruned.parquet");
  {
    cudf::io::table_input_metadata input_metadata(table);
    input_metadata.column_metadata[0].set_name("col0");
    auto out_opts = cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, table)
                      .metadata(std::move(input_metadata))
                      .build();
    cudf::io::write_parquet(out_opts);
  }

  auto const stream = cudf::get_default_stream();
  auto const mr     = cudf::get_current_device_resource_ref();

  auto scalar    = cudf::numeric_scalar<uint32_t>(0, true, stream);
  auto literal   = cudf::ast::literal(scalar);
  auto col_ref_0 = cudf::ast::column_name_reference("col0");
  auto filter_expression =
    cudf::ast::operation(cudf::ast::ast_operator::GREATER_EQUAL, col_ref_0, literal);

  auto options = cudf::io::parquet_reader_options::builder().filter(filter_expression).build();

  auto datasource          = cudf::io::datasource::create(filepath);
  auto const footer_buffer = cudf::io::parquet::fetch_footer_to_host(*datasource);
  auto reader =
    std::make_unique<cudf::io::parquet::experimental::hybrid_scan_reader>(*footer_buffer, options);

  auto const row_groups = reader->all_row_groups(options);
  auto false_iter       = cuda::make_constant_iterator(false);
  auto valid_iter =
    cudf::detail::make_counting_transform_iterator(0, [](auto const row) { return row % 2 == 0; });
  auto row_mask =
    cudf::test::fixed_width_column_wrapper<bool>(false_iter, false_iter + num_rows, valid_iter)
      .release();
  auto row_mask_view = row_mask->mutable_view();

  auto const filter_byte_ranges = reader->filter_column_chunks_byte_ranges(row_groups, options);
  auto [filter_buffers, filter_data, filter_tasks] =
    cudf::io::parquet::fetch_byte_ranges_to_device_async(
      *datasource,
      filter_byte_ranges,
      cudf::io::parquet::io_submission_policy::SERIALIZE,
      stream,
      mr);
  filter_tasks.get();

  auto const filter_result = reader->materialize_filter_columns(
    row_groups, filter_data, row_mask_view, use_data_page_mask::YES, options, stream, mr);
  EXPECT_EQ(filter_result.tbl->num_rows(), 0);
  EXPECT_EQ(filter_result.metadata.num_input_row_groups,
            static_cast<cudf::size_type>(row_groups.size()));

  // Payload columns: same expectation
  auto const payload_byte_ranges = reader->payload_column_chunks_byte_ranges(row_groups, options);
  auto [payload_buffers, payload_data, payload_tasks] =
    cudf::io::parquet::fetch_byte_ranges_to_device_async(
      *datasource,
      payload_byte_ranges,
      cudf::io::parquet::io_submission_policy::SERIALIZE,
      stream,
      mr);
  payload_tasks.get();

  auto const payload_result = reader->materialize_payload_columns(
    row_groups, payload_data, row_mask_view, use_data_page_mask::YES, options, stream, mr);
  EXPECT_EQ(payload_result.tbl->num_rows(), 0);
  EXPECT_EQ(payload_result.metadata.num_input_row_groups,
            static_cast<cudf::size_type>(row_groups.size()));
}

template <bool use_jit_filter>
void chunked_read_row_mask_per_pass_test()
{
  using T = uint32_t;

  // A multi-row-group table so that the row groups can be split into more than one pass
  auto constexpr num_concat                   = 4;
  auto const& [written_table, parquet_buffer] = create_parquet_with_stats<T, num_concat>();

  // Filtering AST - col0 < 100
  auto literal_value     = cudf::numeric_scalar<T>(100);
  auto literal           = cudf::ast::literal(literal_value);
  auto col_ref_0         = cudf::ast::column_name_reference("col0");
  auto filter_expression = cudf::ast::operation(cudf::ast::ast_operator::LESS, col_ref_0, literal);

  auto const stream = cudf::get_default_stream();
  auto const mr     = cudf::get_current_device_resource_ref();

  auto const options = cudf::io::parquet_reader_options::builder()
                         .filter(filter_expression)
                         .use_jit_filter(use_jit_filter)
                         .build();

  auto datasource = cudf::io::datasource::create(cudf::host_span<std::byte const>(
    reinterpret_cast<std::byte const*>(parquet_buffer.data()), parquet_buffer.size()));

  auto const footer_buffer = cudf::io::parquet::fetch_footer_to_host(*datasource);
  auto reader =
    std::make_unique<cudf::io::parquet::experimental::hybrid_scan_reader>(*footer_buffer, options);

  auto const page_index_byte_range = reader->page_index_byte_range();
  if (not page_index_byte_range.is_empty()) {
    auto const page_index_buffer =
      cudf::io::parquet::fetch_page_index_to_host(*datasource, page_index_byte_range);
    reader->setup_page_index(*page_index_buffer);
  }

  auto const all_row_groups = reader->all_row_groups(options);

  std::vector<std::unique_ptr<cudf::table>> filter_tables;
  std::vector<std::unique_ptr<cudf::table>> payload_tables;

  auto const materialize_pass = [&](cudf::host_span<cudf::size_type const> row_group_indices) {
    // Build a per-pass row mask for just this pass's row groups
    auto row_mask =
      reader->build_row_mask_with_page_index_stats(row_group_indices, options, stream, mr);
    auto row_mask_view = row_mask->mutable_view();

    // Materialize filter columns for this pass
    auto const filter_byte_ranges =
      reader->filter_column_chunks_byte_ranges(row_group_indices, options);
    auto [filter_buffers, filter_data, filter_tasks] =
      cudf::io::parquet::fetch_byte_ranges_to_device_async(
        *datasource,
        filter_byte_ranges,
        cudf::io::parquet::io_submission_policy::SERIALIZE,
        stream,
        mr);
    filter_tasks.get();

    filter_tables.push_back(
      reader
        ->materialize_filter_columns(row_group_indices,
                                     filter_data,
                                     row_mask_view,
                                     cudf::io::parquet::experimental::use_data_page_mask::YES,
                                     options,
                                     stream,
                                     mr)
        .tbl);

    // Materialize payload columns for this pass using the same per-pass row mask
    auto const payload_byte_ranges =
      reader->payload_column_chunks_byte_ranges(row_group_indices, options);
    auto [payload_buffers, payload_data, payload_tasks] =
      cudf::io::parquet::fetch_byte_ranges_to_device_async(
        *datasource,
        payload_byte_ranges,
        cudf::io::parquet::io_submission_policy::SERIALIZE,
        stream,
        mr);
    payload_tasks.get();

    payload_tables.push_back(
      reader
        ->materialize_payload_columns(row_group_indices,
                                      payload_data,
                                      row_mask_view,
                                      cudf::io::parquet::experimental::use_data_page_mask::YES,
                                      options,
                                      stream,
                                      mr)
        .tbl);

    // Read payload columns again using page-level (sparse) I/O in chunks and expect a match
    auto const page_byte_ranges =
      reader->payload_pages_byte_ranges(row_group_indices, row_mask_view, options, stream);
    auto [page_buffers, page_data, page_tasks] =
      cudf::io::parquet::fetch_byte_ranges_to_device_async(
        *datasource,
        page_byte_ranges,
        cudf::io::parquet::io_submission_policy::SERIALIZE,
        stream,
        mr);
    page_tasks.get();

    auto constexpr chunk_read_limit = 1024;
    reader->setup_chunking_for_payload_pages(
      chunk_read_limit, 0, row_group_indices, row_mask_view, page_data, options, stream, mr);
    auto sparse_chunks = std::vector<std::unique_ptr<cudf::table>>{};
    while (reader->has_next_table_chunk()) {
      sparse_chunks.push_back(reader->materialize_payload_columns_chunk(row_mask_view).tbl);
    }
    auto sparse_chunk_views = std::vector<cudf::table_view>{};
    std::ranges::transform(sparse_chunks,
                           std::back_inserter(sparse_chunk_views),
                           [](auto const& chunk) { return chunk->view(); });
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(payload_tables.back()->view(),
                                       cudf::concatenate(sparse_chunk_views)->view());
  };

  // Split the row groups into two passes and materialize each pass independently
  auto const row_group_span = cudf::host_span<cudf::size_type const>(all_row_groups);
  ASSERT_GT(row_group_span.size(), 1);
  auto const split = row_group_span.size() / 2;
  materialize_pass(row_group_span.subspan(0, split));
  materialize_pass(row_group_span.subspan(split, row_group_span.size() - split));

  auto const filter_table = cudf::concatenate(
    std::vector<cudf::table_view>{filter_tables[0]->view(), filter_tables[1]->view()});
  auto const payload_table = cudf::concatenate(
    std::vector<cudf::table_view>{payload_tables[0]->view(), payload_tables[1]->view()});

  // Read the same file with the mainline parquet reader for comparison
  auto const expected_options =
    cudf::io::parquet_reader_options::builder(cudf::io::source_info(cudf::host_span<char const>(
                                                parquet_buffer.data(), parquet_buffer.size())))
      .filter(filter_expression)
      .build();
  auto const expected = cudf::io::read_parquet(expected_options, stream).tbl;

  // The filter column (col0) and payload columns (col1, col2) must match the mainline reader
  CUDF_TEST_EXPECT_TABLES_EQUIVALENT(expected->select({0}), filter_table->view());
  CUDF_TEST_EXPECT_TABLES_EQUIVALENT(expected->select({1, 2}), payload_table->view());
}

TEST_F(HybridScanTest, ChunkedReadRowMaskPerPassAST)
{
  chunked_read_row_mask_per_pass_test<false>();
}

TEST_F(HybridScanTest, ChunkedReadRowMaskPerPassJIT)
{
  chunked_read_row_mask_per_pass_test<true>();
}

TEST_F(HybridScanTest, RowGroupPassesMatchesChunkedReader)
{
  auto constexpr num_rg      = 10;
  auto constexpr rows_per_rg = 1'000;

  // Create a per-row-group table (each write() call produces one row group)
  auto values = cuda::counting_iterator(0);
  cudf::test::fixed_width_column_wrapper<int32_t> col0(values, values + rows_per_rg);
  cudf::test::fixed_width_column_wrapper<float> col1(values, values + rows_per_rg);
  auto chunk_table = cudf::table_view{{col0, col1}};

  auto const stream = cudf::get_default_stream();
  auto const mr     = cudf::get_current_device_resource_ref();

  std::string parquet_filepath =
    temp_env->get_temp_filepath("RowGroupPassesMatchesChunkedReader.parquet");
  {
    auto opts =
      cudf::io::chunked_parquet_writer_options::builder(cudf::io::sink_info{parquet_filepath})
        .build();
    auto writer = cudf::io::chunked_parquet_writer(opts, stream);
    for (int i = 0; i < num_rg; ++i) {
      writer.write(chunk_table);
    }
    writer.close();
    stream.sync();
  }

  // Pick a pass_read_limit that forces multiple passes but groups some row groups together
  std::size_t const pass_read_limit = 2'048;

  // Table chunks from hybrid scan passes
  std::vector<std::unique_ptr<cudf::table>> hybrid_scan_tables;
  {
    auto options    = cudf::io::parquet_reader_options::builder().build();
    auto datasource = cudf::io::datasource::create(parquet_filepath);

    auto const footer_buffer = cudf::io::parquet::fetch_footer_to_host(*datasource);
    auto reader = std::make_unique<cudf::io::parquet::experimental::hybrid_scan_reader>(
      *footer_buffer, options);

    auto const all_row_groups = reader->all_row_groups(options);
    auto const passes         = reader->construct_row_group_passes(
      cudf::io::parquet::experimental::read_columns_mode::ALL_COLUMNS,
      all_row_groups,
      pass_read_limit,
      options);

    for (auto const& pass_row_groups : passes) {
      auto const chunk_byte_ranges =
        reader->all_column_chunks_byte_ranges(pass_row_groups, options);
      auto [buffers, col_data, tasks] = cudf::io::parquet::fetch_byte_ranges_to_device_async(
        *datasource,
        chunk_byte_ranges,
        cudf::io::parquet::io_submission_policy::SERIALIZE,
        stream,
        mr);
      tasks.get();

      reader->setup_chunking_for_all_columns(
        0, pass_read_limit, pass_row_groups, col_data, options, stream, mr);

      while (reader->has_next_table_chunk()) {
        auto chunk = reader->materialize_all_columns_chunk();
        hybrid_scan_tables.push_back(std::move(chunk.tbl));
      }
    }
  }

  // Read with the chunked parquet reader using the same pass_read_limit and chunk_read_limit == 0
  std::vector<std::unique_ptr<cudf::table>> chunked_reader_tables;
  {
    auto opts =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info(parquet_filepath)).build();
    auto chunked_reader = cudf::io::chunked_parquet_reader(0, pass_read_limit, opts, stream, mr);
    while (chunked_reader.has_next()) {
      auto chunk = chunked_reader.read_chunk();
      chunked_reader_tables.push_back(std::move(chunk.tbl));
    }
  }

  // Check
  EXPECT_EQ(hybrid_scan_tables.size(), chunked_reader_tables.size());
  auto iter = cuda::make_zip_iterator(hybrid_scan_tables.begin(), chunked_reader_tables.begin());
  std::for_each(iter, iter + hybrid_scan_tables.size(), [&](auto const& iter) {
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(cuda::std::get<0>(iter)->view(),
                                       cuda::std::get<1>(iter)->view());
  });
}

TEST_F(HybridScanTest, RowGroupPassesUseSelectedColumns)
{
  auto constexpr num_rg      = 4;
  auto constexpr rows_per_rg = 100;

  auto values = cuda::counting_iterator(0);
  cudf::test::fixed_width_column_wrapper<int32_t> filter_col(values, values + rows_per_rg);
  auto payload_iter = cuda::constant_iterator(std::string(1'024, 'x'));
  auto payload_col  = cudf::test::strings_column_wrapper(payload_iter, payload_iter + rows_per_rg);
  auto chunk_table  = cudf::table_view{{filter_col, payload_col}};

  auto const parquet_filepath =
    temp_env->get_temp_filepath("RowGroupPassesUseSelectedColumns.parquet");
  {
    auto full_table = cudf::concatenate(std::vector<cudf::table_view>(num_rg, chunk_table));
    cudf::io::table_input_metadata metadata(full_table->view());
    metadata.column_metadata[0].set_name("filter_col");
    metadata.column_metadata[1].set_name("payload_col");
    auto const opts = cudf::io::parquet_writer_options::builder(
                        cudf::io::sink_info{parquet_filepath}, full_table->view())
                        .metadata(std::move(metadata))
                        .row_group_size_rows(rows_per_rg)
                        .max_page_fragment_size(rows_per_rg)
                        .compression(cudf::io::compression_type::NONE)
                        .dictionary_policy(cudf::io::dictionary_policy::NEVER)
                        .build();
    cudf::io::write_parquet(opts);
  }

  auto literal_value     = cudf::numeric_scalar<int32_t>(0);
  auto const literal     = cudf::ast::literal(literal_value);
  auto const col_ref     = cudf::ast::column_name_reference("filter_col");
  auto const filter_expr = cudf::ast::operation(cudf::ast::ast_operator::GREATER, col_ref, literal);
  auto const options     = cudf::io::parquet_reader_options::builder().filter(filter_expr).build();

  auto datasource          = cudf::io::datasource::create(parquet_filepath);
  auto const footer_buffer = cudf::io::parquet::fetch_footer_to_host(*datasource);
  auto reader =
    std::make_unique<cudf::io::parquet::experimental::hybrid_scan_reader>(*footer_buffer, options);
  auto const all_row_groups      = reader->all_row_groups(options);
  auto constexpr pass_read_limit = 50'000;

  auto const filter_passes = reader->construct_row_group_passes(
    cudf::io::parquet::experimental::read_columns_mode::FILTER_COLUMNS,
    all_row_groups,
    pass_read_limit,
    options);
  auto const payload_passes = reader->construct_row_group_passes(
    cudf::io::parquet::experimental::read_columns_mode::PAYLOAD_COLUMNS,
    all_row_groups,
    pass_read_limit,
    options);
  auto const all_passes = reader->construct_row_group_passes(
    cudf::io::parquet::experimental::read_columns_mode::ALL_COLUMNS,
    all_row_groups,
    pass_read_limit,
    options);

  auto const expect_all_row_groups = [&](auto const& passes) {
    auto flattened = std::vector<cudf::size_type>{};
    for (auto const& pass : passes) {
      ASSERT_FALSE(pass.empty());
      flattened.insert(flattened.end(), pass.begin(), pass.end());
    }
    EXPECT_EQ(flattened, all_row_groups);
  };
  expect_all_row_groups(filter_passes);
  expect_all_row_groups(payload_passes);
  expect_all_row_groups(all_passes);

  EXPECT_LT(filter_passes.size(), payload_passes.size());
  EXPECT_LT(filter_passes.size(), all_passes.size());
  EXPECT_LE(payload_passes.size(), all_passes.size());
}

TEST_F(HybridScanTest, MisusePassesThrows)
{
  auto constexpr num_rg      = 4;
  auto constexpr rows_per_rg = 1'000;

  auto values = cuda::counting_iterator(0);
  cudf::test::fixed_width_column_wrapper<int32_t> col0(values, values + rows_per_rg);
  cudf::test::fixed_width_column_wrapper<float> col1(values, values + rows_per_rg);
  auto chunk_table = cudf::table_view{{col0, col1}};

  auto const stream = cudf::get_default_stream();
  auto const mr     = cudf::get_current_device_resource_ref();

  auto const parquet_filepath = temp_env->get_temp_filepath("MisusePassesThrows.parquet");
  {
    auto full_table = cudf::concatenate(std::vector<cudf::table_view>(num_rg, chunk_table), stream);
    cudf::io::table_input_metadata metadata(full_table->view());
    metadata.column_metadata[0].set_name("col0");
    metadata.column_metadata[1].set_name("col1");
    auto opts = cudf::io::parquet_writer_options::builder(cudf::io::sink_info{parquet_filepath},
                                                          full_table->view())
                  .metadata(std::move(metadata))
                  .row_group_size_rows(rows_per_rg)
                  .max_page_fragment_size(rows_per_rg)
                  .build();
    cudf::io::write_parquet(opts, stream);
    stream.sync();
  }

  // Filter so FILTER_COLUMNS has something to select
  auto literal_value     = cudf::numeric_scalar<int32_t>(0, true, stream);
  auto const literal     = cudf::ast::literal(literal_value);
  auto const col_ref     = cudf::ast::column_name_reference("col0");
  auto const filter_expr = cudf::ast::operation(cudf::ast::ast_operator::GREATER, col_ref, literal);
  auto options           = cudf::io::parquet_reader_options::builder().filter(filter_expr).build();

  auto datasource          = cudf::io::datasource::create(parquet_filepath);
  auto const footer_buffer = cudf::io::parquet::fetch_footer_to_host(*datasource);
  auto reader =
    std::make_unique<cudf::io::parquet::experimental::hybrid_scan_reader>(*footer_buffer, options);

  auto const all_row_groups       = reader->all_row_groups(options);
  auto const chunk_ranges         = reader->all_column_chunks_byte_ranges(all_row_groups, options);
  auto [buffers, col_data, tasks] = cudf::io::parquet::fetch_byte_ranges_to_device_async(
    *datasource, chunk_ranges, cudf::io::parquet::io_submission_policy::SERIALIZE, stream, mr);
  tasks.get();

  reader->setup_chunking_for_all_columns(0, 0, all_row_groups, col_data, options, stream, mr);

  // Construct passes for filter columns after chunking is set up.
  std::ignore = reader->construct_row_group_passes(
    cudf::io::parquet::experimental::read_columns_mode::FILTER_COLUMNS, all_row_groups, 1, options);

  // All column materialization now throws as the column selection is now stale
  EXPECT_THROW(std::ignore = reader->materialize_all_columns_chunk(), cudf::logic_error);
}

TEST_F(HybridScanTest, Dict32EncodedColumnsMaterializeAllColumns)
{
  auto const input    = make_dictionary32_table([](auto) { return true; });
  auto const filepath = temp_env->get_temp_filepath("HybridScanDictionary32AllColumns.parquet");
  write_dictionary32_parquet(input->view(), filepath);

  auto const stream = cudf::get_default_stream();
  auto const mr     = cudf::get_current_device_resource_ref();
  auto datasource   = cudf::io::datasource::create(filepath);

  auto const read_all_columns = [&](cudf::io::parquet_reader_options const& options) {
    auto const footer_buffer = cudf::io::parquet::fetch_footer_to_host(*datasource);
    auto reader = std::make_unique<cudf::io::parquet::experimental::hybrid_scan_reader>(
      *footer_buffer, options);
    auto const row_groups           = reader->all_row_groups(options);
    auto const chunk_ranges         = reader->all_column_chunks_byte_ranges(row_groups, options);
    auto [buffers, col_data, tasks] = cudf::io::parquet::fetch_byte_ranges_to_device_async(
      *datasource, chunk_ranges, cudf::io::parquet::io_submission_policy::SERIALIZE, stream, mr);
    tasks.get();
    return reader->materialize_all_columns(row_groups, col_data, options, stream, mr).tbl;
  };

  auto const selected = read_all_columns(
    cudf::io::parquet_reader_options::builder().dict32_encoded_columns({"b"}).build());
  ASSERT_EQ(selected->num_columns(), 3);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(input->view().column(0), selected->view().column(0));
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(input->view().column(1), selected->view().column(1));
  expect_dictionary32_column(selected->view().column(2), input->view().column(2));

  auto const all = read_all_columns(
    cudf::io::parquet_reader_options::builder().dict32_encoded_columns({}).build());
  ASSERT_EQ(all->num_columns(), 3);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(input->view().column(0), all->view().column(0));
  expect_dictionary32_column(all->view().column(1), input->view().column(1));
  expect_dictionary32_column(all->view().column(2), input->view().column(2));
}

TEST_F(HybridScanTest, Dict32EncodedColumnsMaterializePayloadColumns)
{
  auto const input    = make_dictionary32_table([](auto) { return true; });
  auto const filepath = temp_env->get_temp_filepath("HybridScanDictionary32Payload.parquet");
  write_dictionary32_parquet(input->view(), filepath);
  auto datasource = cudf::io::datasource::create(filepath);

  auto literal_value = cudf::numeric_scalar<int32_t>(1000);
  auto const literal = cudf::ast::literal(literal_value);
  auto const col_ref = cudf::ast::column_name_reference("key");
  auto const filter_expr =
    cudf::ast::operation(cudf::ast::ast_operator::GREATER_EQUAL, col_ref, literal);
  auto const options = cudf::io::parquet_reader_options::builder()
                         .filter(filter_expr)
                         .dict32_encoded_columns({"b"})
                         .build();

  auto const [filter_result, payload_result] =
    materialize_dictionary32_filter_and_payload(*datasource, options);
  auto const expected = make_dictionary32_table([](auto i) { return i >= 1000; });

  ASSERT_EQ(filter_result.tbl->num_columns(), 1);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(expected->view().column(0),
                                      filter_result.tbl->view().column(0));

  ASSERT_EQ(payload_result.tbl->num_columns(), 2);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(expected->view().column(1),
                                      payload_result.tbl->view().column(0));
  expect_dictionary32_column(payload_result.tbl->view().column(1), expected->view().column(2));
}

TEST_F(HybridScanTest, Dict32EncodedColumnsMaterializeFilterColumns)
{
  auto const input    = make_dictionary32_table([](auto) { return true; });
  auto const filepath = temp_env->get_temp_filepath("HybridScanDictionary32Filter.parquet");
  write_dictionary32_parquet(input->view(), filepath);
  auto datasource = cudf::io::datasource::create(filepath);

  auto literal_value     = cudf::string_scalar("a_3");
  auto const literal     = cudf::ast::literal(literal_value);
  auto const col_ref     = cudf::ast::column_name_reference("a");
  auto const filter_expr = cudf::ast::operation(cudf::ast::ast_operator::EQUAL, col_ref, literal);
  auto const options     = cudf::io::parquet_reader_options::builder()
                         .filter(filter_expr)
                         .dict32_encoded_columns({"a"})
                         .prepend_source_index_column(true)
                         .build();

  auto const [filter_result, payload_result] =
    materialize_dictionary32_filter_and_payload(*datasource, options);
  auto const expected = make_dictionary32_table([](auto i) { return i % 5 == 3; });

  ASSERT_EQ(filter_result.tbl->num_columns(), 2);
  ASSERT_EQ(filter_result.tbl->num_rows(), expected->num_rows());
  EXPECT_EQ(filter_result.tbl->view().column(0).type().id(), cudf::type_id::INT32);
  expect_dictionary32_column(filter_result.tbl->view().column(1), expected->view().column(1));

  ASSERT_EQ(payload_result.tbl->num_columns(), 2);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(expected->view().column(0),
                                      payload_result.tbl->view().column(0));
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(expected->view().column(2),
                                      payload_result.tbl->view().column(1));
}

TEST_F(HybridScanTest, Dict32EncodedColumnsMissingNamesThrowWithoutIgnoreMissingColumns)
{
  auto const input    = make_dictionary32_table([](auto) { return true; });
  auto const filepath = temp_env->get_temp_filepath("HybridScanDictionary32MissingNames.parquet");
  write_dictionary32_parquet(input->view(), filepath);
  auto datasource = cudf::io::datasource::create(filepath);

  auto literal_value = cudf::numeric_scalar<int32_t>(1000);
  auto const literal = cudf::ast::literal(literal_value);
  auto const col_ref = cudf::ast::column_name_reference("key");
  auto const filter_expr =
    cudf::ast::operation(cudf::ast::ast_operator::GREATER_EQUAL, col_ref, literal);

  auto const missing_options = cudf::io::parquet_reader_options::builder()
                                 .filter(filter_expr)
                                 .dict32_encoded_columns({"b", "missing"})
                                 .ignore_missing_columns(false)
                                 .build();
  EXPECT_THROW(
    std::ignore = materialize_dictionary32_filter_and_payload(*datasource, missing_options),
    std::invalid_argument);

  auto const options = cudf::io::parquet_reader_options::builder()
                         .filter(filter_expr)
                         .dict32_encoded_columns({"b"})
                         .ignore_missing_columns(false)
                         .build();
  auto const [filter_result, payload_result] =
    materialize_dictionary32_filter_and_payload(*datasource, options);
  auto const expected = make_dictionary32_table([](auto i) { return i >= 1000; });

  ASSERT_EQ(payload_result.tbl->num_columns(), 2);
  expect_dictionary32_column(payload_result.tbl->view().column(1), expected->view().column(2));
}
