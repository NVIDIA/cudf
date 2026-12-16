/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "hybrid_scan_common.hpp"
#include "hybrid_scan_composer.hpp"
#include "tests/io/parquet_common.hpp"

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/cudf_gtest.hpp>
#include <cudf_test/memory_resource_utilities.hpp>

#include <cudf/ast/expressions.hpp>
#include <cudf/copying.hpp>
#include <cudf/dictionary/dictionary_column_view.hpp>
#include <cudf/dictionary/encode.hpp>
#include <cudf/io/datasource.hpp>
#include <cudf/io/experimental/hybrid_scan.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/io/parquet_io_utils.hpp>
#include <cudf/reduction/distinct_count.hpp>
#include <cudf/scalar/scalar.hpp>

#include <format>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {
auto make_source_and_footer(std::vector<char> const& bytes)
{
  auto source = cudf::io::datasource::create(cudf::host_span<std::byte const>{
    reinterpret_cast<std::byte const*>(bytes.data()), bytes.size()});
  auto footer = cudf::io::parquet::fetch_footer_to_host(*source);
  return std::pair{std::move(source), std::move(footer)};
}

auto fetch_column_chunks(cudf::io::datasource& source,
                         std::span<cudf::io::parquet::byte_range_info const> ranges,
                         cuda::stream_ref stream,
                         cudf::memory_resources mr)
{
  auto [buffers, data, tasks] = cudf::io::parquet::fetch_byte_ranges_to_device_async(
    source, ranges, cudf::io::parquet::io_submission_policy::SERIALIZE, stream, mr);
  tasks.get();
  // Keep the owning buffers alongside the spans for the entire materialization.
  return std::pair{std::move(buffers), std::move(data)};
}

void expect_strings(cudf::column_view actual,
                    cudf::column_view expected,
                    bool dictionary,
                    bool equivalent = false)
{
  ASSERT_EQ(actual.type().id(), dictionary ? cudf::type_id::DICTIONARY32 : cudf::type_id::STRING);
  ASSERT_EQ(actual.size(), expected.size());
  auto const compare = [&](cudf::column_view values) {
    if (equivalent) {
      CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(expected, values);
    } else {
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, values);
    }
  };
  if (dictionary) {
    auto dict = cudf::dictionary_column_view{actual};
    EXPECT_EQ(dict.keys().type().id(), cudf::type_id::STRING);
    // decode() returns EMPTY for an empty dictionary, so check its schema and row count above.
    if (actual.is_empty()) { return; }
    auto decoded = cudf::dictionary::decode(dict);
    compare(decoded->view());
  } else {
    compare(actual);
  }
}

enum class row_selection { MATCHING, PREPRUNED, NO_ROW_GROUPS };

void expect_dictionary32_column(cudf::column_view const& read_col,
                                cudf::column_view const& expected)
{
  ASSERT_EQ(read_col.type().id(), cudf::type_id::DICTIONARY32);
  auto const decoded = cudf::dictionary::decode(cudf::dictionary_column_view(read_col));
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(expected, decoded->view());
}
}  // namespace

struct HybridScanDictEncodeTest : public cudf::test::BaseFixture {};

// Parametrized over selecting all string columns (`true`) or only `col1` (`false`), and over the
// columns that the hybrid scan reader materializes
struct HybridScanDict32Test
  : public HybridScanDictEncodeTest,
    public ::testing::WithParamInterface<
      std::tuple<bool, cudf::io::parquet::experimental::read_columns_mode>> {};

INSTANTIATE_TEST_SUITE_P(
  AllOrSubset,
  HybridScanDict32Test,
  ::testing::Combine(
    ::testing::Bool(),
    ::testing::Values(cudf::io::parquet::experimental::read_columns_mode::ALL_COLUMNS,
                      cudf::io::parquet::experimental::read_columns_mode::FILTER_COLUMNS,
                      cudf::io::parquet::experimental::read_columns_mode::PAYLOAD_COLUMNS)),
  [](auto const& info) {
    auto const select_all   = std::get<0>(info.param);
    auto const columns_mode = std::get<1>(info.param);
    auto const columns_name =
      columns_mode == cudf::io::parquet::experimental::read_columns_mode::ALL_COLUMNS ? "All"
      : columns_mode == cudf::io::parquet::experimental::read_columns_mode::FILTER_COLUMNS
        ? "Filter"
        : "Payload";
    return std::string{select_all ? "AllColumns" : "Subset"} + columns_name;
  });

TEST_P(HybridScanDict32Test, Dict32EncodedColumns)
{
  auto const [select_all, columns_mode] = GetParam();
  auto const stream                     = cudf::get_default_stream();
  auto const mr                         = cudf::get_current_device_resource_ref();

  auto const& [written_table, parquet_buffer] = create_parquet_with_stats<cudf::string_view, 1>();
  auto datasource = cudf::io::datasource::create(cudf::host_span<std::byte const>(
    reinterpret_cast<std::byte const*>(parquet_buffer.data()), parquet_buffer.size()));

  auto literal_value = cudf::string_scalar(std::format("{:09d}", num_ordered_rows / 2));
  auto const literal = cudf::ast::literal(literal_value);
  auto const col_ref = cudf::ast::column_name_reference("col0");
  auto const filter_expr =
    cudf::ast::operation(cudf::ast::ast_operator::GREATER_EQUAL, col_ref, literal);

  auto const expected =
    cudf::io::read_parquet(
      cudf::io::parquet_reader_options::builder(cudf::io::source_info(cudf::host_span<char const>(
                                                  parquet_buffer.data(), parquet_buffer.size())))
        .filter(filter_expr)
        .build(),
      stream,
      mr)
      .tbl;
  ASSERT_LT(expected->num_rows(), written_table->num_rows());

  auto const options = cudf::io::parquet_reader_options::builder()
                         .prepend_source_index_column(true)
                         .dict32_encoded_columns(select_all ? std::vector<std::string>{}
                                                            : std::vector<std::string>{"col1"})
                         .build();

  std::unique_ptr<cudf::table> read_table;
  std::vector<cudf::size_type> expected_indices;
  if (columns_mode == cudf::io::parquet::experimental::read_columns_mode::ALL_COLUMNS) {
    read_table = hybrid_scan_single_step(
      *datasource, filter_expr, std::nullopt, true, false, stream, mr, options);
    expected_indices = {0, 1, 2};
  } else {
    auto [filter_table, payload_table] =
      hybrid_scan(*datasource, filter_expr, std::nullopt, true, false, stream, mr, options);
    if (columns_mode == cudf::io::parquet::experimental::read_columns_mode::FILTER_COLUMNS) {
      read_table       = std::move(filter_table);
      expected_indices = {0};
    } else {
      read_table       = std::move(payload_table);
      expected_indices = {1, 2};
    }
  }

  // Payload columns do not get the prepended source index column
  auto const num_prepended =
    columns_mode == cudf::io::parquet::experimental::read_columns_mode::PAYLOAD_COLUMNS ? 0 : 1;
  ASSERT_EQ(read_table->num_columns(),
            static_cast<cudf::size_type>(expected_indices.size()) + num_prepended);
  for (std::size_t i = 0; i < expected_indices.size(); ++i) {
    auto const expected_index = expected_indices[i];
    auto const expected_col   = expected->get_column(expected_index).view();
    auto const read_col =
      read_table->view().column(static_cast<cudf::size_type>(i) + num_prepended);
    if (select_all or expected_index == 1) {
      expect_dictionary32_column(read_col, expected_col);
    } else {
      CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(expected_col, read_col);
    }
  }
}

TEST_F(HybridScanDictEncodeTest, Dict32EncodedColumnsAllRowGroupsPruned)
{
  auto const stream = cudf::get_default_stream();
  auto const mr     = cudf::get_current_device_resource_ref();

  auto const& [written_table, parquet_buffer] = create_parquet_with_stats<cudf::string_view, 1>();
  auto datasource = cudf::io::datasource::create(cudf::host_span<std::byte const>(
    reinterpret_cast<std::byte const*>(parquet_buffer.data()), parquet_buffer.size()));

  auto literal_value = cudf::string_scalar(std::format("{:09d}", num_ordered_rows));
  auto const literal = cudf::ast::literal(literal_value);
  auto const col_ref = cudf::ast::column_name_reference("col0");
  auto const filter_expr =
    cudf::ast::operation(cudf::ast::ast_operator::GREATER_EQUAL, col_ref, literal);

  auto const options =
    cudf::io::parquet_reader_options::builder().dict32_encoded_columns({}).build();
  auto const [filter_table, payload_table] =
    hybrid_scan(*datasource, filter_expr, std::nullopt, true, false, stream, mr, options);

  for (auto const& table : {filter_table->view(), payload_table->view()}) {
    EXPECT_EQ(table.num_rows(), 0);
    for (auto const& col : table) {
      EXPECT_EQ(col.type().id(), cudf::type_id::DICTIONARY32);
    }
  }
}

TEST_F(HybridScanDictEncodeTest, Dict32EncodedColumnsMissingNamesThrowWithoutIgnoreMissingColumns)
{
  auto const stream = cudf::get_default_stream();
  auto const mr     = cudf::get_current_device_resource_ref();

  auto const& [written_table, parquet_buffer] = create_parquet_with_stats<cudf::string_view, 1>();
  auto datasource = cudf::io::datasource::create(cudf::host_span<std::byte const>(
    reinterpret_cast<std::byte const*>(parquet_buffer.data()), parquet_buffer.size()));

  auto literal_value = cudf::string_scalar(std::format("{:09d}", num_ordered_rows / 2));
  auto const literal = cudf::ast::literal(literal_value);
  auto const col_ref = cudf::ast::column_name_reference("col0");
  auto const filter_expr =
    cudf::ast::operation(cudf::ast::ast_operator::GREATER_EQUAL, col_ref, literal);

  auto const options = cudf::io::parquet_reader_options::builder()
                         .dict32_encoded_columns({"col1", "missing"})
                         .ignore_missing_columns(false)
                         .build();
  EXPECT_THROW(std::ignore = hybrid_scan(
                 *datasource, filter_expr, std::nullopt, true, false, stream, mr, options),
               std::invalid_argument);
}

TEST_F(HybridScanDictEncodeTest, Dict32EncodedColumnsAcceptsNamesFromEitherPass)
{
  auto const stream = cudf::get_default_stream();
  auto const mr     = cudf::get_current_device_resource_ref();

  auto const& [written_table, parquet_buffer] = create_parquet_with_stats<cudf::string_view, 1>();
  auto datasource = cudf::io::datasource::create(cudf::host_span<std::byte const>(
    reinterpret_cast<std::byte const*>(parquet_buffer.data()), parquet_buffer.size()));

  auto literal_value = cudf::string_scalar(std::format("{:09d}", num_ordered_rows / 2));
  auto const literal = cudf::ast::literal(literal_value);
  auto const col_ref = cudf::ast::column_name_reference("col0");
  auto const filter_expr =
    cudf::ast::operation(cudf::ast::ast_operator::GREATER_EQUAL, col_ref, literal);

  auto const options = cudf::io::parquet_reader_options::builder()
                         .dict32_encoded_columns({"col0", "col1"})
                         .ignore_missing_columns(false)
                         .build();
  auto const [filter_table, payload_table] =
    hybrid_scan(*datasource, filter_expr, std::nullopt, true, false, stream, mr, options);

  EXPECT_EQ(filter_table->get_column(0).type().id(), cudf::type_id::DICTIONARY32);
  EXPECT_EQ(payload_table->get_column(0).type().id(), cudf::type_id::DICTIONARY32);

  // A pass with no requested names outputs no DICTIONARY32 columns
  auto const filter_only_options = cudf::io::parquet_reader_options::builder()
                                     .dict32_encoded_columns({"col0"})
                                     .ignore_missing_columns(false)
                                     .build();
  auto const [filter_only_table, string_payload_table] = hybrid_scan(
    *datasource, filter_expr, std::nullopt, true, false, stream, mr, filter_only_options);
  EXPECT_EQ(filter_only_table->get_column(0).type().id(), cudf::type_id::DICTIONARY32);
  for (auto const& col : string_payload_table->view()) {
    EXPECT_EQ(col.type().id(), cudf::type_id::STRING);
  }
}

TEST_F(HybridScanDictEncodeTest, Dict32EncodedColumnsNonStringPayloadThrowsWithoutIgnoreMissingColumns)
{
  // `col1` is a non-string payload column, so it cannot be output as DICTIONARY32
  auto const stream = cudf::get_default_stream();
  auto const mr     = cudf::get_current_device_resource_ref();

  auto const& [written_table, parquet_buffer] = create_parquet_with_stats<uint32_t, 1>();
  auto datasource = cudf::io::datasource::create(cudf::host_span<std::byte const>(
    reinterpret_cast<std::byte const*>(parquet_buffer.data()), parquet_buffer.size()));

  auto literal_value = cudf::numeric_scalar<uint32_t>(num_ordered_rows / 2);
  auto const literal = cudf::ast::literal(literal_value);
  auto const col_ref = cudf::ast::column_name_reference("col0");
  auto const filter_expr =
    cudf::ast::operation(cudf::ast::ast_operator::GREATER_EQUAL, col_ref, literal);

  auto const options = cudf::io::parquet_reader_options::builder()
                         .dict32_encoded_columns({"col1"})
                         .ignore_missing_columns(false)
                         .build();
  EXPECT_THROW(std::ignore = hybrid_scan(
                 *datasource, filter_expr, std::nullopt, true, false, stream, mr, options),
               cudf::data_type_error);

  // With missing columns ignored, `col1` is read as a plain UINT32 column
  auto const lenient_options = cudf::io::parquet_reader_options::builder()
                                 .dict32_encoded_columns({"col1"})
                                 .ignore_missing_columns(true)
                                 .build();
  auto const [filter_table, payload_table] =
    hybrid_scan(*datasource, filter_expr, std::nullopt, true, false, stream, mr, lenient_options);
  EXPECT_EQ(payload_table->get_column(0).type().id(), cudf::type_id::UINT32);
}

TEST_F(HybridScanDictEncodeTest, ReusedReaderHonorsDict32EncodedColumns)
{
  auto const stream = cudf::get_default_stream();
  auto const mr     = cudf::get_current_device_resource_ref();
  cudf::test::strings_column_wrapper strings{"A", "é", "Ω", "é", "A", "🚀"};
  std::vector<char> bytes;
  cudf::io::write_parquet(cudf::io::parquet_writer_options::builder(cudf::io::sink_info{&bytes},
                                                                    cudf::table_view{{strings}})
                            .dictionary_policy(cudf::io::dictionary_policy::ALWAYS)
                            .row_group_size_rows(2)
                            .max_page_fragment_size(2)
                            .compression(cudf::io::compression_type::NONE)
                            .build(),
                          stream);
  auto [datasource, footer] = make_source_and_footer(bytes);
  auto const options        = cudf::io::parquet_reader_options::builder().build();
  auto const dict_options =
    cudf::io::parquet_reader_options::builder().dict32_encoded_columns({}).build();
  cudf::test::memory_resource_test_harness harness;
  auto reader =
    std::make_unique<cudf::io::parquet::experimental::hybrid_scan_reader>(*footer, options);
  auto const groups = reader->all_row_groups(options);
  ASSERT_EQ(groups.size(), 3);
  auto const ranges     = reader->all_column_chunks_byte_ranges(groups, options);
  auto [buffers, spans] = fetch_column_chunks(*datasource, ranges, stream, mr);
  std::unique_ptr<cudf::table> output;
  for (bool dictionary : {false, true, false}) {
    SCOPED_TRACE(::testing::Message() << "dictionary=" << dictionary);
    auto const output_bytes_before = harness.output_mr().get_bytes_counter().total;
    output                         = reader
               ->materialize_all_columns(
                 groups, spans, dictionary ? dict_options : options, stream, harness.resources())
               .tbl;
    stream.sync();
    EXPECT_EQ(harness.output_mr().get_bytes_counter().total - output_bytes_before,
              output->alloc_size());
    expect_strings(output->view().column(0), strings, dictionary);
  }
  reader.reset();
  harness.expect_temporary_allocations_released(stream);
  EXPECT_EQ(harness.output_mr().get_bytes_counter().value, output->alloc_size());
  expect_strings(output->view().column(0), strings, false);
  output.reset();
  harness.expect_no_live_allocations(stream);
}

class HybridScanDictionaryMaterializationTest
  : public cudf::test::BaseFixtureWithParam<row_selection> {};

TEST_P(HybridScanDictionaryMaterializationTest, FilterAndPayloadOutput)
{
  auto const selection = GetParam();
  auto const stream    = cudf::get_default_stream();
  cudf::test::strings_column_wrapper filter_strings{"é", "B", "é", "C"};
  cudf::test::strings_column_wrapper payload_strings{{"réd", "blue", "green", "réd"},
                                                     {true, true, false, true}};
  cudf::test::fixed_width_column_wrapper<int32_t> numbers{11, 22, 33, 44};
  cudf::test::fixed_width_column_wrapper<int64_t> nullable_numbers{{101, 202, 303, 404},
                                                                   {false, true, true, true}};
  cudf::test::strings_column_wrapper labels{{"一", "two", "三", "four"}, {true, false, true, true}};
  auto const input =
    cudf::table_view{{filter_strings, numbers, payload_strings, nullable_numbers, labels}};
  cudf::io::table_input_metadata metadata(input);
  metadata.column_metadata[0].set_name("filter");
  metadata.column_metadata[1].set_name("numbers");
  metadata.column_metadata[2].set_name("payload");
  metadata.column_metadata[3].set_name("nullable_numbers");
  metadata.column_metadata[4].set_name("labels");
  std::vector<char> bytes;
  cudf::io::write_parquet(
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{&bytes}, input)
      .metadata(std::move(metadata))
      .dictionary_policy(cudf::io::dictionary_policy::ALWAYS)
      .compression(cudf::io::compression_type::NONE)
      .build());

  // Evaluate a string predicate before converting the surviving strings to dictionaries.
  cudf::string_scalar value("é");
  cudf::ast::literal literal(value);
  cudf::ast::column_name_reference column("filter");
  cudf::ast::operation filter(cudf::ast::ast_operator::EQUAL, column, literal);
  auto const options = cudf::io::parquet_reader_options::builder().filter(filter).build();
  auto const dict_options =
    cudf::io::parquet_reader_options::builder().filter(filter).dict32_encoded_columns({}).build();
  auto [datasource, footer] = make_source_and_footer(bytes);

  cudf::test::memory_resource_test_harness harness;
  auto reader =
    std::make_unique<cudf::io::parquet::experimental::hybrid_scan_reader>(*footer, options);
  auto groups = reader->all_row_groups(options);
  if (selection == row_selection::NO_ROW_GROUPS) { groups.clear(); }
  auto [filter_buffers, filter_data] =
    fetch_column_chunks(*datasource,
                        reader->filter_column_chunks_byte_ranges(groups, options),
                        stream,
                        harness.setup_mr());
  auto [payload_buffers, payload_data] =
    fetch_column_chunks(*datasource,
                        reader->payload_column_chunks_byte_ranges(groups, options),
                        stream,
                        harness.setup_mr());

  auto expected_filter  = cudf::test::strings_column_wrapper{"é", "é"}.release();
  auto expected_payload = cudf::test::strings_column_wrapper({"réd", ""}, {true, false}).release();
  auto expected_numbers = cudf::test::fixed_width_column_wrapper<int32_t>{11, 33}.release();
  auto expected_nullable_numbers =
    cudf::test::fixed_width_column_wrapper<int64_t>({0, 303}, {false, true}).release();
  auto expected_labels = cudf::test::strings_column_wrapper({"一", "三"}, {true, true}).release();
  if (selection != row_selection::MATCHING) {
    expected_filter           = cudf::empty_like(expected_filter->view());
    expected_payload          = cudf::empty_like(expected_payload->view());
    expected_numbers          = cudf::empty_like(expected_numbers->view());
    expected_nullable_numbers = cudf::empty_like(expected_nullable_numbers->view());
    expected_labels           = cudf::empty_like(expected_labels->view());
  }
  auto const expect_payload = [&](cudf::table_view actual, bool dictionary) {
    ASSERT_EQ(actual.num_columns(), 4);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected_numbers->view(), actual.column(0));
    expect_strings(actual.column(1), expected_payload->view(), dictionary);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected_nullable_numbers->view(), actual.column(2));
    expect_strings(actual.column(3), expected_labels->view(), dictionary);
  };

  std::unique_ptr<cudf::table> filter_table, payload_table;
  for (bool dictionary : {true, false, true}) {
    SCOPED_TRACE(::testing::Message() << "dictionary=" << dictionary);
    auto const& read_options = dictionary ? dict_options : options;
    // Reset the mask because filter materialization updates it in place.
    std::vector<bool> mask(selection == row_selection::NO_ROW_GROUPS ? 0 : 4,
                           selection != row_selection::PREPRUNED);
    cudf::test::fixed_width_column_wrapper<bool> row_mask(mask.begin(), mask.end());
    cudf::mutable_column_view mask_view = row_mask;
    auto const output_bytes_before      = harness.output_mr().get_bytes_counter().total;
    filter_table =
      reader
        ->materialize_filter_columns(groups,
                                     filter_data,
                                     mask_view,
                                     cudf::io::parquet::experimental::use_data_page_mask::NO,
                                     read_options,
                                     stream,
                                     harness.resources())
        .tbl;
    payload_table =
      reader
        ->materialize_payload_columns(groups,
                                      payload_data,
                                      mask_view,
                                      cudf::io::parquet::experimental::use_data_page_mask::NO,
                                      read_options,
                                      stream,
                                      harness.resources())
        .tbl;
    stream.sync();
    EXPECT_EQ(harness.output_mr().get_bytes_counter().total - output_bytes_before,
              filter_table->alloc_size() + payload_table->alloc_size());
    ASSERT_EQ(filter_table->num_columns(), 1);
    expect_strings(filter_table->view().column(0), expected_filter->view(), dictionary);
    expect_payload(payload_table->view(), dictionary);
  }

  // Returned columns must survive reader destruction and use the output resource.
  reader.reset();
  harness.expect_temporary_allocations_released(stream);
  EXPECT_EQ(harness.output_mr().get_bytes_counter().value,
            filter_table->alloc_size() + payload_table->alloc_size());
  expect_strings(filter_table->view().column(0), expected_filter->view(), true);
  expect_payload(payload_table->view(), true);
  filter_table.reset();
  payload_table.reset();
  harness.expect_no_live_allocations(stream);
}

INSTANTIATE_TEST_SUITE_P(HybridScanDictEncode,
                         HybridScanDictionaryMaterializationTest,
                         ::testing::Values(row_selection::MATCHING,
                                           row_selection::PREPRUNED,
                                           row_selection::NO_ROW_GROUPS));

TEST_F(HybridScanDictEncodeTest, FilteredRowGroupsAndPageMaskedChunks)
{
  auto const stream = cudf::get_default_stream();
  auto const mr     = cudf::get_current_device_resource_ref();
  std::vector<std::string> filter_values, payload_values, expected_values;
  for (int group = 0; group < 3; ++group) {
    for (int row = 0; row < 40; ++row) {
      bool const keep = row >= 10;
      filter_values.push_back(keep ? "keep" : "drop");
      payload_values.push_back((keep ? "value_" : "unused_") + std::to_string(group));
      if (keep) { expected_values.push_back(payload_values.back()); }
    }
  }
  cudf::test::strings_column_wrapper filter_strings(filter_values.begin(), filter_values.end());
  cudf::test::strings_column_wrapper payload_strings(payload_values.begin(), payload_values.end());
  cudf::test::strings_column_wrapper expected_payload(expected_values.begin(),
                                                      expected_values.end());
  std::vector<std::string> expected_filter_values(expected_values.size(), "keep");
  cudf::test::strings_column_wrapper expected_filter(expected_filter_values.begin(),
                                                     expected_filter_values.end());
  auto const input = cudf::table_view{{filter_strings, payload_strings}};
  cudf::io::table_input_metadata metadata(input);
  metadata.column_metadata[0].set_name("filter");
  metadata.column_metadata[1].set_name("payload");
  std::vector<char> bytes;
  cudf::io::write_parquet(
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{&bytes}, input)
      .metadata(std::move(metadata))
      .dictionary_policy(cudf::io::dictionary_policy::ALWAYS)
      .compression(cudf::io::compression_type::NONE)
      .stats_level(cudf::io::statistics_freq::STATISTICS_COLUMN)
      .row_group_size_rows(40)
      .max_page_size_rows(10)
      .max_page_fragment_size(10)
      .build());

  cudf::string_scalar value("keep");
  cudf::ast::literal literal(value);
  cudf::ast::column_name_reference column("filter");
  cudf::ast::operation filter(cudf::ast::ast_operator::EQUAL, column, literal);
  auto options =
    cudf::io::parquet_reader_options::builder().filter(filter).dict32_encoded_columns({}).build();
  auto [datasource, footer] = make_source_and_footer(bytes);
  cudf::io::parquet::experimental::hybrid_scan_reader reader(*footer, options);
  auto const groups = reader.all_row_groups(options);
  ASSERT_EQ(groups.size(), 3);
  auto [all_buffers, all_data] = fetch_column_chunks(
    *datasource, reader.all_column_chunks_byte_ranges(groups, options), stream, mr);
  auto all = reader.materialize_all_columns(groups, all_data, options, stream, mr);
  ASSERT_EQ(all.tbl->num_columns(), 2);
  expect_strings(all.tbl->view().column(0), expected_filter, true);
  expect_strings(all.tbl->view().column(1), expected_payload, true);
  // The unreferenced payload uses direct transcode and merges all three row-group dictionaries,
  // retaining even the keys from rows rejected by the filter.
  EXPECT_EQ(cudf::dictionary_column_view(all.tbl->view().column(1)).keys().size(), 6);

  auto const index_range = reader.page_index_byte_range();
  ASSERT_FALSE(index_range.is_empty());
  auto const page_index = cudf::io::parquet::fetch_page_index_to_host(*datasource, index_range);
  reader.setup_page_index(*page_index);
  auto row_mask  = reader.build_row_mask_with_page_index_stats(groups, options, stream, mr);
  auto mask_view = row_mask->mutable_view();
  // Page statistics prune the first ten rows of each row group before decoding.
  std::vector<bool> expected_mask;
  for (int row = 0; row < 120; ++row) {
    expected_mask.push_back(row % 40 >= 10);
  }
  cudf::test::fixed_width_column_wrapper<bool> expected_row_mask(expected_mask.begin(),
                                                                 expected_mask.end());
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected_row_mask, row_mask->view());

  auto const check_chunks = [&](bool filter_columns, cudf::column_view expected) {
    cudf::size_type offset = 0;
    int chunks             = 0;
    while (reader.has_next_table_chunk()) {
      auto chunk = filter_columns ? reader.materialize_filter_columns_chunk(mask_view)
                                  : reader.materialize_payload_columns_chunk(mask_view);
      ASSERT_EQ(chunk.tbl->num_columns(), 1);
      auto const count = chunk.tbl->num_rows();
      ASSERT_LE(offset + count, expected.size());
      auto const expected_slice = cudf::slice(expected, {offset, offset + count})[0];
      // Page pruning may leave an all-valid mask on an otherwise non-nullable column.
      expect_strings(chunk.tbl->view().column(0), expected_slice, true, true);
      // Keys contain exactly the distinct surviving values, independent of chunk boundaries.
      EXPECT_EQ(cudf::dictionary_column_view(chunk.tbl->view().column(0)).keys().size(),
                cudf::distinct_count(
                  expected_slice, cudf::null_policy::EXCLUDE, cudf::nan_policy::NAN_IS_VALID));
      offset += count;
      ++chunks;
    }
    EXPECT_EQ(offset, expected.size());
    EXPECT_GT(chunks, 1);
  };

  auto [filter_buffers, filter_data] = fetch_column_chunks(
    *datasource, reader.filter_column_chunks_byte_ranges(groups, options), stream, mr);
  reader.setup_chunking_for_filter_columns(1,
                                           0,
                                           groups,
                                           mask_view,
                                           cudf::io::parquet::experimental::use_data_page_mask::YES,
                                           filter_data,
                                           options,
                                           stream,
                                           mr);
  check_chunks(true, expected_filter);

  auto [payload_buffers, payload_data] = fetch_column_chunks(
    *datasource, reader.payload_column_chunks_byte_ranges(groups, options), stream, mr);
  reader.setup_chunking_for_payload_columns(
    1,
    0,
    groups,
    mask_view,
    cudf::io::parquet::experimental::use_data_page_mask::YES,
    payload_data,
    options,
    stream,
    mr);
  check_chunks(false, expected_payload);
}
