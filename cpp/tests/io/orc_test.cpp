/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "compression_common.hpp"
#include "io_test_utils.hpp"

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/cudf_gtest.hpp>
#include <cudf_test/io_metadata_utilities.hpp>
#include <cudf_test/iterator_utilities.hpp>
#include <cudf_test/memory_resource_utilities.hpp>
#include <cudf_test/random.hpp>
#include <cudf_test/table_utilities.hpp>
#include <cudf_test/testing_main.hpp>
#include <cudf_test/type_lists.hpp>

#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/detail/iterator.cuh>
#include <cudf/io/data_sink.hpp>
#include <cudf/io/orc.hpp>
#include <cudf/io/orc_metadata.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/utilities/span.hpp>

#include <rmm/error.hpp>
#include <rmm/mr/callback_memory_resource.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>

#include <cuda/iterator>
#include <cuda/std/limits>

#include <src/io/orc/orc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <optional>
#include <ranges>
#include <type_traits>
#include <vector>

template <typename T, typename SourceElementT = T>
using column_wrapper =
  std::conditional_t<std::is_same_v<T, cudf::string_view>,
                     cudf::test::strings_column_wrapper,
                     cudf::test::fixed_width_column_wrapper<T, SourceElementT>>;

using str_col     = column_wrapper<cudf::string_view>;
using bool_col    = column_wrapper<bool>;
using int8_col    = column_wrapper<int8_t>;
using int16_col   = column_wrapper<int16_t>;
using int32_col   = column_wrapper<int32_t>;
using int64_col   = column_wrapper<int64_t>;
using float32_col = column_wrapper<float>;
using float64_col = column_wrapper<double>;
using dec32_col   = cudf::test::fixed_point_column_wrapper<numeric::decimal32::rep>;
using dec64_col   = cudf::test::fixed_point_column_wrapper<numeric::decimal64::rep>;
using dec128_col  = cudf::test::fixed_point_column_wrapper<numeric::decimal128::rep>;
using struct_col  = cudf::test::structs_column_wrapper;
template <typename T>
using list_col = cudf::test::lists_column_wrapper<T>;

using column     = cudf::column;
using table      = cudf::table;
using table_view = cudf::table_view;

// Global environment for temporary files
auto const temp_env = static_cast<cudf::test::TempDirTestEnvironment*>(
  ::testing::AddGlobalTestEnvironment(new cudf::test::TempDirTestEnvironment));

template <typename T>
std::unique_ptr<cudf::table> create_random_fixed_table(cudf::size_type num_columns,
                                                       cudf::size_type num_rows,
                                                       bool include_validity)
{
  auto valids = cudf::test::iterators::valids_at_multiples_of(2);
  std::vector<column_wrapper<T>> src_cols(num_columns);
  for (int idx = 0; idx < num_columns; idx++) {
    auto rand_elements =
      cudf::detail::make_counting_transform_iterator(0, [](T i) { return rand(); });
    if (include_validity) {
      src_cols[idx] = column_wrapper<T>(rand_elements, rand_elements + num_rows, valids);
    } else {
      src_cols[idx] = column_wrapper<T>(rand_elements, rand_elements + num_rows);
    }
  }
  std::vector<std::unique_ptr<cudf::column>> columns(num_columns);
  std::transform(src_cols.begin(), src_cols.end(), columns.begin(), [](column_wrapper<T>& in) {
    auto ret                    = in.release();
    [[maybe_unused]] auto nulls = ret->has_nulls();  // pre-cache the null count
    return ret;
  });
  return std::make_unique<cudf::table>(std::move(columns));
}

// Base test fixture for tests
struct OrcWriterTest : public cudf::test::BaseFixture {};

// Typed test fixture for numeric type tests
template <typename T>
struct OrcWriterNumericTypeTest : public OrcWriterTest {
  auto type() { return cudf::data_type{cudf::type_to_id<T>()}; }
};

// Typed test fixture for timestamp type tests
template <typename T>
struct OrcWriterTimestampTypeTest : public OrcWriterTest {
  auto type() { return cudf::data_type{cudf::type_to_id<T>()}; }
};

// Declare typed test cases
// TODO: Replace with `NumericTypes` when unsigned support is added. Issue #5351
using SupportedTypes = cudf::test::Types<int8_t, int16_t, int32_t, int64_t, bool, float, double>;
TYPED_TEST_SUITE(OrcWriterNumericTypeTest, SupportedTypes);
using SupportedTimestampTypes =
  cudf::test::RemoveIf<cudf::test::ContainedIn<cudf::test::Types<cudf::timestamp_D>>,
                       cudf::test::TimestampTypes>;
TYPED_TEST_SUITE(OrcWriterTimestampTypeTest, SupportedTimestampTypes);

// Base test fixture for chunked writer tests
struct OrcChunkedWriterTest : public cudf::test::BaseFixture {};

// Typed test fixture for numeric type tests
template <typename T>
struct OrcChunkedWriterNumericTypeTest : public OrcChunkedWriterTest {
  auto type() { return cudf::data_type{cudf::type_to_id<T>()}; }
};

// Declare typed test cases
TYPED_TEST_SUITE(OrcChunkedWriterNumericTypeTest, SupportedTypes);

// Test fixture for reader tests
struct OrcReaderTest : public cudf::test::BaseFixture {};

// Test fixture for statistics tests
struct OrcStatisticsTest : public cudf::test::BaseFixture {};

// Test fixture for metadata tests
struct OrcMetadataReaderTest : public cudf::test::BaseFixture {};

using OrcCompressionTest = CompressionTest<OrcWriterTest>;

using OrcDecompressionTest = DecompressionTest<OrcReaderTest>;

namespace {
// Generates a vector of uniform random values of type T
template <typename T>
inline auto random_values(size_t size)
{
  std::vector<T> values(size);

  using T1 = T;
  using uniform_distribution =
    typename std::conditional_t<std::is_same_v<T1, bool>,
                                std::bernoulli_distribution,
                                std::conditional_t<std::is_floating_point_v<T1>,
                                                   std::uniform_real_distribution<T1>,
                                                   std::uniform_int_distribution<T1>>>;

  static constexpr auto seed = 0xf00d;
  static std::mt19937 engine{seed};
  static uniform_distribution dist{};
  std::generate_n(values.begin(), size, [&]() { return T{dist(engine)}; });

  return values;
}

struct SkipRowTest {
  int test_calls{0};
  SkipRowTest() {}

  std::unique_ptr<table> get_expected_result(std::string const& filepath,
                                             int skip_rows,
                                             int file_num_rows,
                                             int read_num_rows)
  {
    auto sequence = cuda::counting_iterator{0};
    column_wrapper<int32_t, typename decltype(sequence)::value_type> input_col(
      sequence, sequence + file_num_rows);
    table_view input_table({input_col});

    cudf::io::orc_writer_options out_opts =
      cudf::io::orc_writer_options::builder(cudf::io::sink_info{filepath}, input_table);
    cudf::io::write_orc(out_opts);

    auto begin_sequence = sequence, end_sequence = sequence;
    if (skip_rows < file_num_rows) {
      begin_sequence += skip_rows;
      end_sequence += std::min(skip_rows + read_num_rows, file_num_rows);
    }
    column_wrapper<int32_t, typename decltype(sequence)::value_type> output_col(begin_sequence,
                                                                                end_sequence);
    std::vector<std::unique_ptr<column>> output_cols;
    output_cols.push_back(output_col.release());
    return std::make_unique<table>(std::move(output_cols));
  }

  void test(int skip_rows, int file_num_rows, int read_num_rows)
  {
    auto filepath =
      temp_env->get_temp_filepath("SkipRowTest" + std::to_string(test_calls++) + ".orc");
    auto expected_result = get_expected_result(filepath, skip_rows, file_num_rows, read_num_rows);
    cudf::io::orc_reader_options in_opts =
      cudf::io::orc_reader_options::builder(cudf::io::source_info{filepath})
        .use_index(false)
        .skip_rows(skip_rows)
        .num_rows(read_num_rows);
    auto result = cudf::io::read_orc(in_opts);
    CUDF_TEST_EXPECT_TABLES_EQUAL(expected_result->view(), result.tbl->view());
  }

  void test(int skip_rows, int file_num_rows)
  {
    auto filepath =
      temp_env->get_temp_filepath("SkipRowTest" + std::to_string(test_calls++) + ".orc");
    auto expected_result =
      get_expected_result(filepath, skip_rows, file_num_rows, file_num_rows - skip_rows);
    cudf::io::orc_reader_options in_opts =
      cudf::io::orc_reader_options::builder(cudf::io::source_info{filepath})
        .use_index(false)
        .skip_rows(skip_rows);
    auto result = cudf::io::read_orc(in_opts);
    CUDF_TEST_EXPECT_TABLES_EQUAL(expected_result->view(), result.tbl->view());
  }
};

void expect_selected_nested_empty_struct_table(cudf::table_view expected, cudf::table_view actual)
{
  ASSERT_EQ(1, actual.num_columns());
  ASSERT_EQ(1, actual.column(0).num_children());
  ASSERT_EQ(cudf::type_id::STRUCT, actual.column(0).child(0).type().id());
  ASSERT_EQ(0, actual.column(0).child(0).num_children());
  CUDF_TEST_EXPECT_TABLES_EQUAL(expected, actual);
}

void expect_selected_nested_empty_struct_round_trip(std::unique_ptr<cudf::column> input_column,
                                                    std::string const& filename)
{
  std::vector<std::unique_ptr<cudf::column>> input_columns;
  input_columns.emplace_back(std::move(input_column));

  auto expected = std::make_unique<cudf::table>(std::move(input_columns));
  cudf::io::table_input_metadata metadata(expected->view());
  metadata.column_metadata[0].set_name("name");
  metadata.column_metadata[0].child(0).set_name("empty");

  auto const filepath = temp_env->get_temp_filepath(filename);
  auto const write_opts =
    cudf::io::orc_writer_options::builder(cudf::io::sink_info{filepath}, *expected)
      .metadata(std::move(metadata))
      .build();
  cudf::io::write_orc(write_opts);

  auto const read_opts = cudf::io::orc_reader_options::builder(cudf::io::source_info{filepath})
                           .columns({"name"})
                           .build();
  auto result = cudf::io::read_orc(read_opts);
  expect_selected_nested_empty_struct_table(expected->view(), result.tbl->view());
}

}  // namespace

TYPED_TEST(OrcWriterNumericTypeTest, SingleColumn)
{
  auto sequence = cuda::counting_iterator{0};

  constexpr auto num_rows = 100;
  column_wrapper<TypeParam, typename decltype(sequence)::value_type> col(sequence,
                                                                         sequence + num_rows);
  table_view expected({col});

  auto filepath = temp_env->get_temp_filepath("OrcSingleColumn.orc");
  cudf::io::orc_writer_options out_opts =
    cudf::io::orc_writer_options::builder(cudf::io::sink_info{filepath}, expected);
  cudf::io::write_orc(out_opts);

  cudf::io::orc_reader_options in_opts =
    cudf::io::orc_reader_options::builder(cudf::io::source_info{filepath}).use_index(false);
  auto result = cudf::io::read_orc(in_opts);

  CUDF_TEST_EXPECT_TABLES_EQUAL(expected, result.tbl->view());
}

TYPED_TEST(OrcWriterNumericTypeTest, SingleColumnWithNulls)
{
  auto sequence = cuda::counting_iterator{0};
  auto validity = cudf::test::iterators::nulls_at_multiples_of(2);

  constexpr auto num_rows = 100;
  column_wrapper<TypeParam, typename decltype(sequence)::value_type> col(
    sequence, sequence + num_rows, validity);
  table_view expected({col});

  auto filepath = temp_env->get_temp_filepath("OrcSingleColumnWithNulls.orc");
  cudf::io::orc_writer_options out_opts =
    cudf::io::orc_writer_options::builder(cudf::io::sink_info{filepath}, expected);
  cudf::io::write_orc(out_opts);

  cudf::io::orc_reader_options in_opts =
    cudf::io::orc_reader_options::builder(cudf::io::source_info{filepath}).use_index(false);
  auto result = cudf::io::read_orc(in_opts);

  CUDF_TEST_EXPECT_TABLES_EQUAL(expected, result.tbl->view());
}

TYPED_TEST(OrcWriterTimestampTypeTest, Timestamps)
{
  auto sequence =
    cudf::detail::make_counting_transform_iterator(0, [](auto i) { return (std::rand() / 10); });

  constexpr auto num_rows = 100;
  column_wrapper<TypeParam, typename decltype(sequence)::value_type> col(sequence,
                                                                         sequence + num_rows);
  table_view expected({col});

  auto filepath = temp_env->get_temp_filepath("OrcTimestamps.orc");
  cudf::io::orc_writer_options out_opts =
    cudf::io::orc_writer_options::builder(cudf::io::sink_info{filepath}, expected);
  cudf::io::write_orc(out_opts);

  cudf::io::orc_reader_options in_opts =
    cudf::io::orc_reader_options::builder(cudf::io::source_info{filepath})
      .use_index(false)
      .timestamp_type(this->type());
  auto result = cudf::io::read_orc(in_opts);

  CUDF_TEST_EXPECT_TABLES_EQUAL(expected, result.tbl->view());
}

TYPED_TEST(OrcWriterTimestampTypeTest, TimestampsWithNulls)
{
  auto sequence =
    cudf::detail::make_counting_transform_iterator(0, [](auto i) { return (std::rand() / 10); });
  auto validity =
    cudf::detail::make_counting_transform_iterator(0, [](auto i) { return (i > 30) && (i < 60); });

  constexpr auto num_rows = 100;
  column_wrapper<TypeParam, typename decltype(sequence)::value_type> col(
    sequence, sequence + num_rows, validity);
  table_view expected({col});

  auto filepath = temp_env->get_temp_filepath("OrcTimestampsWithNulls.orc");
  cudf::io::orc_writer_options out_opts =
    cudf::io::orc_writer_options::builder(cudf::io::sink_info{filepath}, expected);
  cudf::io::write_orc(out_opts);

  cudf::io::orc_reader_options in_opts =
    cudf::io::orc_reader_options::builder(cudf::io::source_info{filepath})
      .use_index(false)
      .timestamp_type(this->type());
  auto result = cudf::io::read_orc(in_opts);

  CUDF_TEST_EXPECT_TABLES_EQUAL(expected, result.tbl->view());
}

TYPED_TEST(OrcWriterTimestampTypeTest, TimestampOverflow)
{
  constexpr int64_t max = std::numeric_limits<int64_t>::max();
  auto sequence = cudf::detail::make_counting_transform_iterator(0, [](auto i) { return max - i; });

  constexpr auto num_rows = 100;
  column_wrapper<TypeParam, typename decltype(sequence)::value_type> col(sequence,
                                                                         sequence + num_rows);
  table_view expected({col});

  auto filepath = temp_env->get_temp_filepath("OrcTimestampOverflow.orc");
  cudf::io::orc_writer_options out_opts =
    cudf::io::orc_writer_options::builder(cudf::io::sink_info{filepath}, expected);
  cudf::io::write_orc(out_opts);

  cudf::io::orc_reader_options in_opts =
    cudf::io::orc_reader_options::builder(cudf::io::source_info{filepath})
      .use_index(false)
      .timestamp_type(this->type());
  auto result = cudf::io::read_orc(in_opts);

  CUDF_TEST_EXPECT_TABLES_EQUAL(expected, result.tbl->view());
}

TEST_F(OrcWriterTest, MultiColumn)
{
  constexpr auto num_rows = 10;

  auto col0_data = random_values<bool>(num_rows);
  auto col1_data = random_values<int8_t>(num_rows);
  auto col2_data = random_values<int16_t>(num_rows);
  auto col3_data = random_values<int32_t>(num_rows);
  auto col4_data = random_values<float>(num_rows);
  auto col5_data = random_values<double>(num_rows);
  auto col6_vals = random_values<int64_t>(num_rows);

  bool_col col0(col0_data.begin(), col0_data.end());
  int8_col col1(col1_data.begin(), col1_data.end());
  int16_col col2(col2_data.begin(), col2_data.end());
  int32_col col3(col3_data.begin(), col3_data.end());
  float32_col col4(col4_data.begin(), col4_data.end());
  float64_col col5(col5_data.begin(), col5_data.end());
  dec128_col col6{col6_vals.begin(), col6_vals.end(), numeric::scale_type{12}};
  dec128_col col7{col6_vals.begin(), col6_vals.end(), numeric::scale_type{-12}};

  list_col<int64_t> col8{
    {9, 8}, {7, 6, 5}, {}, {4}, {3, 2, 1, 0}, {20, 21, 22, 23, 24}, {}, {66, 666}, {}, {-1, -2}};

  int32_col child_col{48, 27, 25, 31, 351, 351, 29, 15, -1, -99};
  struct_col col9{child_col};

  table_view expected({col0, col1, col2, col3, col4, col5, col6, col7, col8, col9});

  cudf::io::table_input_metadata expected_metadata(expected);
  expected_metadata.column_metadata[0].set_name("bools");
  expected_metadata.column_metadata[1].set_name("int8s");
  expected_metadata.column_metadata[2].set_name("int16s");
  expected_metadata.column_metadata[3].set_name("int32s");
  expected_metadata.column_metadata[4].set_name("floats");
  expected_metadata.column_metadata[5].set_name("doubles");
  expected_metadata.column_metadata[6].set_name("decimal_pos_scale");
  expected_metadata.column_metadata[7].set_name("decimal_neg_scale");
  expected_metadata.column_metadata[8].set_name("lists");
  expected_metadata.column_metadata[9].set_name("structs");

  auto filepath = temp_env->get_temp_filepath("OrcMultiColumn.orc");
  cudf::io::orc_writer_options out_opts =
    cudf::io::orc_writer_options::builder(cudf::io::sink_info{filepath}, expected)
      .metadata(expected_metadata);
  cudf::io::write_orc(out_opts);

  cudf::io::orc_reader_options in_opts =
    cudf::io::orc_reader_options::builder(cudf::io::source_info{filepath}).use_index(false);
  auto result = cudf::io::read_orc(in_opts);

  CUDF_TEST_EXPECT_TABLES_EQUAL(expected, result.tbl->view());
  cudf::test::expect_metadata_equal(expected_metadata, result.metadata);
}

TEST_F(OrcWriterTest, MultiColumnWithNulls)
{
  constexpr auto num_rows = 10;

  auto col0_data = random_values<bool>(num_rows);
  auto col1_data = random_values<int8_t>(num_rows);
  auto col2_data = random_values<int16_t>(num_rows);
  auto col3_data = random_values<int32_t>(num_rows);
  auto col4_data = random_values<float>(num_rows);
  auto col5_data = random_values<double>(num_rows);
  auto col6_vals = random_values<int32_t>(num_rows);
  auto col0_mask = cudf::test::iterators::nulls_at_multiples_of(2);
  auto col1_mask =
    cudf::detail::make_counting_transform_iterator(0, [](auto i) { return (i < 2); });
  auto col3_mask =
    cudf::detail::make_counting_transform_iterator(0, [](auto i) { return (i == (num_rows - 1)); });
  auto col4_mask =
    cudf::detail::make_counting_transform_iterator(0, [](auto i) { return (i >= 4 && i <= 6); });
  auto col5_mask =
    cudf::detail::make_counting_transform_iterator(0, [](auto i) { return (i > 8); });
  auto col6_mask = cudf::test::iterators::nulls_at_multiples_of(3);

  bool_col col0{col0_data.begin(), col0_data.end(), col0_mask};
  int8_col col1{col1_data.begin(), col1_data.end(), col1_mask};
  int16_col col2(col2_data.begin(), col2_data.end());
  int32_col col3{col3_data.begin(), col3_data.end(), col3_mask};
  float32_col col4{col4_data.begin(), col4_data.end(), col4_mask};
  float64_col col5{col5_data.begin(), col5_data.end(), col5_mask};
  dec64_col col6{col6_vals.begin(), col6_vals.end(), col6_mask, numeric::scale_type{2}};
  list_col<int32_t> col7{
    {{9, 8}, {7, 6, 5}, {}, {4}, {3, 2, 1, 0}, {20, 21, 22, 23, 24}, {}, {66, 666}, {}, {-1, -2}},
    col0_mask};
  auto ages_col = cudf::test::fixed_width_column_wrapper<int32_t>{
    {48, 27, 25, 31, 351, 351, 29, 15, -1, -99}, {1, 0, 1, 1, 0, 1, 1, 1, 0, 1}};
  struct_col col8{{ages_col}, {0, 1, 1, 0, 1, 1, 0, 1, 1, 0}};
  table_view expected({col0, col1, col2, col3, col4, col5, col6, col7, col8});

  cudf::io::table_input_metadata expected_metadata(expected);
  expected_metadata.column_metadata[0].set_name("bools");
  expected_metadata.column_metadata[1].set_name("int8s");
  expected_metadata.column_metadata[2].set_name("int16s");
  expected_metadata.column_metadata[3].set_name("int32s");
  expected_metadata.column_metadata[4].set_name("floats");
  expected_metadata.column_metadata[5].set_name("doubles");
  expected_metadata.column_metadata[6].set_name("decimal");
  expected_metadata.column_metadata[7].set_name("lists");
  expected_metadata.column_metadata[8].set_name("structs");

  auto filepath = temp_env->get_temp_filepath("OrcMultiColumnWithNulls.orc");
  cudf::io::orc_writer_options out_opts =
    cudf::io::orc_writer_options::builder(cudf::io::sink_info{filepath}, expected)
      .metadata(expected_metadata);
  cudf::io::write_orc(out_opts);

  cudf::io::orc_reader_options in_opts =
    cudf::io::orc_reader_options::builder(cudf::io::source_info{filepath}).use_index(false);
  auto result = cudf::io::read_orc(in_opts);

  CUDF_TEST_EXPECT_TABLES_EQUAL(expected, result.tbl->view());
  cudf::test::expect_metadata_equal(expected_metadata, result.metadata);
}

TEST_F(OrcWriterTest, ReadZeroRows)
{
  auto sequence = cuda::counting_iterator{0};

  constexpr auto num_rows = 10;
  column_wrapper<int64_t, typename decltype(sequence)::value_type> col(sequence,
                                                                       sequence + num_rows);
  table_view expected({col});

  auto filepath = temp_env->get_temp_filepath("OrcSingleColumn.orc");
  cudf::io::orc_writer_options out_opts =
    cudf::io::orc_writer_options::builder(cudf::io::sink_info{filepath}, expected);
  cudf::io::write_orc(out_opts);

  cudf::io::orc_reader_options in_opts =
    cudf::io::orc_reader_options::builder(cudf::io::source_info{filepath})
      .use_index(false)
      .num_rows(0);
  auto result = cudf::io::read_orc(in_opts);

  EXPECT_EQ(0, result.tbl->num_rows());
  EXPECT_EQ(1, result.tbl->num_columns());
}

TEST_F(OrcWriterTest, Strings)
{
  std::vector<char const*> strings{
    "Monday", "Monday", "Friday", "Monday", "Friday", "Friday", "Friday", "Funday"};
  auto const num_rows = strings.size();

  auto seq_col0 = random_values<int>(num_rows);
  auto seq_col2 = random_values<float>(num_rows);

  int32_col col0(seq_col0.begin(), seq_col0.end());
  str_col col1(strings.begin(), strings.end());
  float32_col col2(seq_col2.begin(), seq_col2.end());

  table_view expected({col0, col1, col2});

  cudf::io::table_input_metadata expected_metadata(expected);
  expected_metadata.column_metadata[0].set_name("col_other");
  expected_metadata.column_metadata[1].set_name("col_string");
  expected_metadata.column_metadata[2].set_name("col_another");

  auto filepath = temp_env->get_temp_filepath("OrcStrings.orc");
  cudf::io::orc_writer_options out_opts =
    cudf::io::orc_writer_options::builder(cudf::io::sink_info{filepath}, expected)
      .metadata(expected_metadata);
  cudf::io::write_orc(out_opts);

  cudf::io::orc_reader_options in_opts =
    cudf::io::orc_reader_options::builder(cudf::io::source_info{filepath}).use_index(false);
  auto result = cudf::io::read_orc(in_opts);

  CUDF_TEST_EXPECT_TABLES_EQUAL(expected, result.tbl->view());
  cudf::test::expect_metadata_equal(expected_metadata, result.metadata);
}

TEST_F(OrcWriterTest, SlicedTable)
{
  // This test checks for writing zero copy, offsetted views into existing cudf tables

  std::vector<char const*> strings{
    "Monday", "Monday", "Friday", "Monday", "Friday", "Friday", "Friday", "Funday"};
  auto const num_rows = strings.size();

  auto seq_col0  = random_values<int32_t>(num_rows);
  auto seq_col2  = random_values<float>(num_rows);
  auto vals_col3 = random_values<int32_t>(num_rows);

  int32_col col0(seq_col0.begin(), seq_col0.end());
  str_col col1(strings.begin(), strings.end());
  float32_col col2(seq_col2.begin(), seq_col2.end());
  dec64_col col3{vals_col3.begin(), vals_col3.end(), numeric::scale_type{2}};

  list_col<int64_t> col4{
    {9, 8}, {7, 6, 5}, {}, {4}, {3, 2, 1, 0}, {20, 21, 22, 23, 24}, {}, {66, 666}};

  int16_col ages_col{{48, 27, 25, 31, 351, 351, 29, 15}, cudf::test::iterators::null_at(5)};
  struct_col col5{{ages_col}, cudf::test::iterators::null_at(4)};

  table_view expected({col0, col1, col2, col3, col4, col5});

  cudf::io::table_input_metadata expected_metadata(expected);
  expected_metadata.column_metadata[0].set_name("col_other");
  expected_metadata.column_metadata[1].set_name("col_string");
  expected_metadata.column_metadata[2].set_name("col_another");
  expected_metadata.column_metadata[3].set_name("col_decimal");
  expected_metadata.column_metadata[4].set_name("lists");
  expected_metadata.column_metadata[5].set_name("structs");

  auto expected_slice = cudf::slice(expected, {2, static_cast<cudf::size_type>(num_rows)});

  auto filepath = temp_env->get_temp_filepath("SlicedTable.orc");
  cudf::io::orc_writer_options out_opts =
    cudf::io::orc_writer_options::builder(cudf::io::sink_info{filepath}, expected_slice)
      .metadata(expected_metadata);
  cudf::io::write_orc(out_opts);

  cudf::io::orc_reader_options in_opts =
    cudf::io::orc_reader_options::builder(cudf::io::source_info{filepath});
  auto result = cudf::io::read_orc(in_opts);

  CUDF_TEST_EXPECT_TABLES_EQUAL(expected_slice, result.tbl->view());
  cudf::test::expect_metadata_equal(expected_metadata, result.metadata);
}

TEST_F(OrcWriterTest, HostBuffer)
{
  constexpr auto num_rows = 100 << 10;
  auto const seq_col      = random_values<int>(num_rows);
  int32_col col(seq_col.begin(), seq_col.end());

  table_view expected{{col}};

  cudf::io::table_input_metadata expected_metadata(expected);
  expected_metadata.column_metadata[0].set_name("col_other");

  std::vector<char> out_buffer;
  cudf::io::orc_writer_options out_opts =
    cudf::io::orc_writer_options::builder(cudf::io::sink_info(&out_buffer), expected)
      .metadata(expected_metadata);
  cudf::io::write_orc(out_opts);

  cudf::io::orc_reader_options in_opts =
    cudf::io::orc_reader_options::builder(
      cudf::io::source_info{cudf::host_span<std::byte const>{
        reinterpret_cast<std::byte const*>(out_buffer.data()), out_buffer.size()}})
      .use_index(false);
  auto const result = cudf::io::read_orc(in_opts);

  CUDF_TEST_EXPECT_TABLES_EQUAL(expected, result.tbl->view());
  cudf::test::expect_metadata_equal(expected_metadata, result.metadata);
}

TEST_F(OrcWriterTest, negTimestampsNano)
{
  // This is a separate test because ORC format has a bug where writing a timestamp between -1 and 0
  // seconds from UNIX epoch is read as that timestamp + 1 second. We mimic that behavior and so
  // this test has to hardcode test values which are < -1 second.
  // Details: https://github.com/NVIDIA/cudf/pull/5529#issuecomment-648768925
  auto timestamps_ns =
    cudf::test::fixed_width_column_wrapper<cudf::timestamp_ns, cudf::timestamp_ns::rep>{
      -131968727238000000,
      -1530705634500000000,
      -1674638741932929000,
    };
  cudf::table_view expected({timestamps_ns});

  auto filepath = temp_env->get_temp_filepath("OrcNegTimestamp.orc");
  cudf::io::orc_writer_options out_opts =
    cudf::io::orc_writer_options::builder(cudf::io::sink_info{filepath}, expected);

  cudf::io::write_orc(out_opts);

  cudf::io::orc_reader_options in_opts =
    cudf::io::orc_reader_options::builder(cudf::io::source_info{filepath}).use_index(false);
  auto result = cudf::io::read_orc(in_opts);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(
    expected.column(0), result.tbl->view().column(0), cudf::test::debug_output_level::ALL_ERRORS);
  CUDF_TEST_EXPECT_TABLES_EQUAL(expected, result.tbl->view());
}

// Tests for the `writer_timezone` option. ORC timestamps are wall-clock values, stored relative to
// the ORC epoch as it occurs in the writer's timezone, so reading a file written with timezone `W`
// holding instant `I` gives `I + offset(W, I)`, or `I + offset(W, 2015-01-01)` when the timezone is
// ignored. The tests pin both, which is what a footer-only change would fail.
// The tests need a system TZif database in /usr/share/zoneinfo, which the writer reads directly.
namespace {
// Offsets from UT at the ORC epoch, 2015-01-01
constexpr int64_t shanghai_offset     = cudf::duration_s{cudf::duration_h{8}}.count();
constexpr int64_t new_york_offset     = cudf::duration_s{cudf::duration_h{-5}}.count();
constexpr int64_t new_york_dst_offset = cudf::duration_s{cudf::duration_h{-4}}.count();
constexpr int64_t phoenix_offset      = cudf::duration_s{cudf::duration_h{-7}}.count();
constexpr int64_t kolkata_offset      = cudf::duration_s{cudf::duration_m{5 * 60 + 30}}.count();
constexpr int64_t kathmandu_offset    = cudf::duration_s{cudf::duration_m{5 * 60 + 45}}.count();

// UTC instants falling in New York's standard and daylight saving periods, respectively
constexpr cudf::timestamp_s::rep during_est = 1421323200;  // 2015-01-15T12:00:00Z
constexpr cudf::timestamp_s::rep during_edt = 1435752000;  // 2015-07-01T12:00:00Z

std::vector<char> write_orc_with_timezone(cudf::table_view const& table,
                                          std::optional<std::string> const& timezone)
{
  std::vector<char> buffer;
  auto builder = cudf::io::orc_writer_options::builder(cudf::io::sink_info(&buffer), table);
  if (timezone.has_value()) { builder.writer_timezone(*timezone); }
  cudf::io::write_orc(builder.build());
  return buffer;
}

// File-level statistics of one column, by its index in the file's schema. Entry zero is the root
// struct that wraps the table, so the table's first column is entry one.
cudf::io::column_statistics column_stats(std::vector<char> const& buffer, size_t column = 1)
{
  auto const stats =
    cudf::io::read_parsed_orc_statistics(cudf::io::source_info{cudf::host_span<std::byte const>{
      reinterpret_cast<std::byte const*>(buffer.data()), buffer.size()}});
  return stats.file_stats[column];
}

cudf::io::timestamp_statistics timestamp_stats(std::vector<char> const& buffer, size_t column = 1)
{
  return std::get<cudf::io::timestamp_statistics>(column_stats(buffer, column).type_specific_stats);
}

cudf::io::table_with_metadata read_orc_buffer(std::vector<char> const& buffer,
                                              bool ignore_timezone      = false,
                                              cudf::data_type timestamp = cudf::data_type{
                                                cudf::type_id::TIMESTAMP_SECONDS})
{
  auto builder =
    cudf::io::orc_reader_options::builder(cudf::io::source_info{cudf::host_span<std::byte const>{
      reinterpret_cast<std::byte const*>(buffer.data()), buffer.size()}});
  return cudf::io::read_orc(
    builder.ignore_timezone_in_stripe_footer(ignore_timezone).timestamp_type(timestamp).build());
}
}  // namespace

TEST_F(OrcWriterTest, WriterTimezoneDefaultsToUtc)
{
  auto const timestamps =
    column_wrapper<cudf::timestamp_s, cudf::timestamp_s::rep>{-3000, -1, 0, 1, 1420070400};
  table_view expected({timestamps});

  auto const with_default = write_orc_with_timezone(expected, std::nullopt);
  auto const with_utc     = write_orc_with_timezone(expected, "UTC");
  EXPECT_EQ(with_default, with_utc);

  CUDF_TEST_EXPECT_TABLES_EQUAL(expected, read_orc_buffer(with_default).tbl->view());
}

TEST_F(OrcWriterTest, WriterTimezoneNonUtc)
{
  auto const timestamps =
    column_wrapper<cudf::timestamp_s, cudf::timestamp_s::rep>{-3000, 0, 1421323200};

  auto const buffer = write_orc_with_timezone(table_view({timestamps}), "Asia/Shanghai");

  // Asia/Shanghai has no daylight saving time, so the shift is the same either way
  auto const expected = column_wrapper<cudf::timestamp_s, cudf::timestamp_s::rep>{
    -3000 + shanghai_offset, 0 + shanghai_offset, 1421323200 + shanghai_offset};

  CUDF_TEST_EXPECT_TABLES_EQUAL(table_view({expected}), read_orc_buffer(buffer).tbl->view());
  CUDF_TEST_EXPECT_TABLES_EQUAL(table_view({expected}),
                                read_orc_buffer(buffer, /*ignore_timezone=*/true).tbl->view());
}

TEST_F(OrcWriterTest, WriterTimezoneNearEpochBorrow)
{
  // Values straddling the window where UTC and the writer's local time disagree on the sign, and
  // so on the borrow: `[-offset, 0)` for a positive offset, `[0, -offset)` for a negative one. All
  // have a fractional part, since a whole second never borrows.
  auto const near_epoch_ms = [](int64_t offset_s) {
    auto const lo = std::min<cudf::timestamp_ms::rep>(-offset_s * 1000, 0);
    auto const hi = std::max<cudf::timestamp_ms::rep>(-offset_s * 1000, 0);
    return std::vector<cudf::timestamp_ms::rep>{
      lo - 1'117, lo + 1, (lo + hi) / 2 + 117, hi - 1'117, hi + 1'117};
  };

  auto const agrees_whether_timezone_ignored = [&](std::string const& timezone, int64_t offset_s) {
    auto const inputs = near_epoch_ms(offset_s);
    auto const timestamps =
      column_wrapper<cudf::timestamp_ms, cudf::timestamp_ms::rep>(inputs.begin(), inputs.end());
    auto const buffer = write_orc_with_timezone(table_view({timestamps}), timezone);

    auto shifted = inputs;
    std::transform(shifted.begin(), shifted.end(), shifted.begin(), [offset_s](auto v) {
      return v + offset_s * 1000;
    });
    auto const expected =
      column_wrapper<cudf::timestamp_ms, cudf::timestamp_ms::rep>(shifted.begin(), shifted.end());

    auto const ms = cudf::data_type{cudf::type_id::TIMESTAMP_MILLISECONDS};
    CUDF_TEST_EXPECT_TABLES_EQUAL(
      table_view({expected}), read_orc_buffer(buffer, /*ignore_timezone=*/false, ms).tbl->view());
    CUDF_TEST_EXPECT_TABLES_EQUAL(
      table_view({expected}), read_orc_buffer(buffer, /*ignore_timezone=*/true, ms).tbl->view());
  };

  // Cover timezone offsets of both signs.
  agrees_whether_timezone_ignored("Asia/Shanghai", shanghai_offset);
  agrees_whether_timezone_ignored("America/Phoenix", phoenix_offset);
}

TEST_F(OrcWriterTest, WriterTimezoneFractionalOffset)
{
  // Neither zone observes daylight saving time, so every value shifts by the same amount
  auto const round_trip_shifts_by = [](std::string const& timezone,
                                       std::vector<cudf::timestamp_s::rep> const& values,
                                       int64_t offset) {
    auto const timestamps =
      column_wrapper<cudf::timestamp_s, cudf::timestamp_s::rep>(values.begin(), values.end());
    auto const buffer = write_orc_with_timezone(table_view({timestamps}), timezone);

    auto shifted = values;
    std::transform(
      shifted.begin(), shifted.end(), shifted.begin(), [offset](auto v) { return v + offset; });
    auto const expected =
      column_wrapper<cudf::timestamp_s, cudf::timestamp_s::rep>(shifted.begin(), shifted.end());

    CUDF_TEST_EXPECT_TABLES_EQUAL(table_view({expected}), read_orc_buffer(buffer).tbl->view());
  };

  round_trip_shifts_by("Asia/Kolkata", {-3000, 0, 1421323200}, kolkata_offset);
  // Kathmandu moved from +05:30 to +05:45 in 1986, so keep the values on one side of that
  round_trip_shifts_by("Asia/Kathmandu", {631152000, 1421323200}, kathmandu_offset);
}

TEST_F(OrcWriterTest, WriterTimezoneUsesFixedEpochOffsetAcrossDst)
{
  auto const timestamps =
    column_wrapper<cudf::timestamp_s, cudf::timestamp_s::rep>{during_est, during_edt};

  auto const buffer = write_orc_with_timezone(table_view({timestamps}), "America/New_York");

  // The whole file is re-based on the offset at the ORC epoch, which ignoring the timezone exposes
  auto const stored = column_wrapper<cudf::timestamp_s, cudf::timestamp_s::rep>{
    during_est + new_york_offset, during_edt + new_york_offset};
  CUDF_TEST_EXPECT_TABLES_EQUAL(table_view({stored}),
                                read_orc_buffer(buffer, /*ignore_timezone=*/true).tbl->view());

  // Applying the timezone shifts each value by the offset in effect for that value
  auto const converted = column_wrapper<cudf::timestamp_s, cudf::timestamp_s::rep>{
    during_est + new_york_offset, during_edt + new_york_dst_offset};
  CUDF_TEST_EXPECT_TABLES_EQUAL(table_view({converted}), read_orc_buffer(buffer).tbl->view());
}

TEST_F(OrcWriterTest, WriterTimezoneNegativeTimestampsNano)
{
  // Same values as `negTimestampsNano`, to cover the nanosecond borrow with a shifted epoch
  auto const timestamps = column_wrapper<cudf::timestamp_ns, cudf::timestamp_ns::rep>{
    -131968727238000000, -1530705634500000000, -1674638741932929000};

  auto const buffer = write_orc_with_timezone(table_view({timestamps}), "Asia/Shanghai");

  auto constexpr shift = shanghai_offset * 1000000000L;
  auto const expected  = column_wrapper<cudf::timestamp_ns, cudf::timestamp_ns::rep>{
    -131968727238000000 + shift, -1530705634500000000 + shift, -1674638741932929000 + shift};
  CUDF_TEST_EXPECT_TABLES_EQUAL(
    table_view({expected}),
    read_orc_buffer(
      buffer, /*ignore_timezone=*/false, cudf::data_type{cudf::type_id::TIMESTAMP_NANOSECONDS})
      .tbl->view());
}

TEST_F(OrcWriterTest, WriterTimezoneStatistics)
{
  auto const top_level =
    column_wrapper<cudf::timestamp_s, cudf::timestamp_s::rep>{during_est, during_edt};
  cudf::test::lists_column_wrapper<cudf::timestamp_s, cudf::timestamp_s::rep> const nested{
    {during_est}, {during_edt, during_est}};
  table_view input({top_level, nested});

  auto const bounds_shift_with_the_values =
    [&](std::optional<std::string> const& timezone, int64_t min_offset, int64_t max_offset) {
      SCOPED_TRACE(timezone.value_or("default"));
      auto const buffer = write_orc_with_timezone(input, timezone);

      // Entries one and two are the table's columns, three is the list's timestamp child
      for (auto const column : {1, 3}) {
        auto const stats = timestamp_stats(buffer, column);
        EXPECT_EQ(stats.minimum_utc, (during_est + min_offset) * 1000);
        EXPECT_EQ(stats.maximum_utc, (during_edt + max_offset) * 1000);
        // The legacy pair holds instants, which only match the wall clock when writing UTC
        if (min_offset == 0 and max_offset == 0) {
          EXPECT_EQ(stats.minimum, stats.minimum_utc);
          EXPECT_EQ(stats.maximum, stats.maximum_utc);
        } else {
          EXPECT_FALSE(stats.minimum.has_value());
          EXPECT_FALSE(stats.maximum.has_value());
        }
      }
    };

  bounds_shift_with_the_values(std::nullopt, 0, 0);
  bounds_shift_with_the_values("UTC", 0, 0);
  bounds_shift_with_the_values("Asia/Shanghai", shanghai_offset, shanghai_offset);
  bounds_shift_with_the_values("America/New_York", new_york_offset, new_york_dst_offset);
}

TEST_F(OrcWriterTest, WriterTimezoneStatisticsSlicedSubsecond)
{
  // Sub-second resolution and a value before the epoch, whose fractional part makes the second it
  // falls in one lower, so the offset is looked up for the right second only when the division
  // rounds towards negative infinity. Sliced, and the last row of the slice is null, pinning the
  // rows the statistics cover to the ones the slice holds.
  auto constexpr negative_ms = cudf::timestamp_ms::rep{-1'500};  // 1969-12-31T23:59:58.500Z
  auto const timestamps      = column_wrapper<cudf::timestamp_ms, cudf::timestamp_ms::rep>{
    {0L, negative_ms, during_est * 1000, during_edt * 1000, 0L}, {true, true, true, true, false}};
  auto const sliced = cudf::slice(static_cast<cudf::column_view>(timestamps), {1, 5}).front();

  auto const stats =
    column_stats(write_orc_with_timezone(table_view({sliced}), "America/New_York"));
  EXPECT_EQ(stats.number_of_values, 3);
  EXPECT_EQ(stats.has_null, true);

  auto const ts_stats = std::get<cudf::io::timestamp_statistics>(stats.type_specific_stats);
  EXPECT_EQ(ts_stats.minimum_utc, negative_ms + new_york_offset * 1000);
  EXPECT_EQ(ts_stats.maximum_utc, (during_edt + new_york_dst_offset) * 1000);
  EXPECT_FALSE(ts_stats.minimum.has_value());
  EXPECT_FALSE(ts_stats.maximum.has_value());
}

TEST_F(OrcWriterTest, WriterTimezoneStatisticsOutsideNanosecondRange)
{
  // The outermost whole seconds an int64 nanosecond count holds
  auto constexpr highest_s = cudf::timestamp_s::rep{9'223'372'036};   // 2262-04-11T23:47:16Z
  auto constexpr lowest_s  = cudf::timestamp_s::rep{-9'223'372'036};  // 1677-09-21T00:12:44Z

  // Fixed-offset zones, because the offset a named zone had in 1677 is local mean time and varies
  // between tzdata releases. One entry each, with a non-zero offset, so the shift still runs.
  auto constexpr east_offset = cudf::duration_s{cudf::duration_h{8}}.count();   // Etc/GMT-8
  auto constexpr west_offset = cudf::duration_s{cudf::duration_h{-5}}.count();  // Etc/GMT+5

  // Shifting these onto the wall clock leaves the range an int64 nanosecond count covers, in one
  // direction or the other, so bounds reduced as absolute nanoseconds wrap and change sign
  auto const bounds_survive_the_shift = [](auto const& input, auto timezone, int64_t expected_ms) {
    SCOPED_TRACE(timezone);
    auto const stats = timestamp_stats(write_orc_with_timezone(table_view({input}), timezone));
    EXPECT_EQ(stats.minimum_utc, expected_ms);
    EXPECT_EQ(stats.maximum_utc, expected_ms);
  };

  for (auto const value : {highest_s, lowest_s}) {
    SCOPED_TRACE(value);
    // Every resolution holds the value, and all three are encoded as the same millisecond bound
    auto const seconds = column_wrapper<cudf::timestamp_s, cudf::timestamp_s::rep>{value};
    auto const micros =
      column_wrapper<cudf::timestamp_us, cudf::timestamp_us::rep>{value * 1'000'000};
    auto const nanos =
      column_wrapper<cudf::timestamp_ns, cudf::timestamp_ns::rep>{value * 1'000'000'000};

    // The eastern offset leaves the range at the top, the western one at the bottom
    for (auto const& [timezone, offset] :
         {std::pair{"Etc/GMT-8", east_offset}, std::pair{"Etc/GMT+5", west_offset}}) {
      auto const expected_ms = (value + offset) * 1000;
      bounds_survive_the_shift(seconds, timezone, expected_ms);
      bounds_survive_the_shift(micros, timezone, expected_ms);
      bounds_survive_the_shift(nanos, timezone, expected_ms);
    }
  }
}

TEST_F(OrcWriterTest, WriterTimezoneInvalid)
{
  auto const timestamps = column_wrapper<cudf::timestamp_s, cudf::timestamp_s::rep>{0, 1};
  table_view input({timestamps});

  EXPECT_THROW(write_orc_with_timezone(input, "Not/AZone"), cudf::logic_error);
  // Empty would omit writerTimezone, which other readers resolve as their own local timezone
  EXPECT_THROW(write_orc_with_timezone(input, ""), cudf::logic_error);
}

TEST_F(OrcChunkedWriterTest, WriterTimezone)
{
  auto const first  = column_wrapper<cudf::timestamp_s, cudf::timestamp_s::rep>{0, 1421323200};
  auto const second = column_wrapper<cudf::timestamp_s, cudf::timestamp_s::rep>{-3000, 1};
  auto const table1 = table_view({first});
  auto const table2 = table_view({second});

  std::vector<char> buffer;
  cudf::io::chunked_orc_writer_options opts =
    cudf::io::chunked_orc_writer_options::builder(cudf::io::sink_info(&buffer))
      .writer_timezone("Asia/Shanghai");
  cudf::io::orc_chunked_writer(opts).write(table1).write(table2);

  auto const expected = column_wrapper<cudf::timestamp_s, cudf::timestamp_s::rep>{
    shanghai_offset, 1421323200 + shanghai_offset, -3000 + shanghai_offset, 1 + shanghai_offset};
  // Equivalent rather than equal because the chunked writer makes the column nullable
  CUDF_TEST_EXPECT_TABLES_EQUIVALENT(table_view({expected}), read_orc_buffer(buffer).tbl->view());

  // The file statistics merge the per-stripe chunks each write produced, and the writes share one
  // transition table, loaded on the first write
  auto const stats = timestamp_stats(buffer);
  EXPECT_EQ(stats.minimum_utc, (-3000 + shanghai_offset) * 1000);
  EXPECT_EQ(stats.maximum_utc, (1421323200 + shanghai_offset) * 1000);
  EXPECT_FALSE(stats.minimum.has_value());
  EXPECT_FALSE(stats.maximum.has_value());
}

TEST_F(OrcChunkedWriterTest, WriterTimezoneInvalid)
{
  std::vector<char> buffer;
  cudf::io::chunked_orc_writer_options opts =
    cudf::io::chunked_orc_writer_options::builder(cudf::io::sink_info(&buffer))
      .writer_timezone("Not/AZone");

  // The chunked writer resolves the timezone when it is constructed, before any write
  EXPECT_THROW(cudf::io::orc_chunked_writer{opts}, cudf::logic_error);
}

template <typename T>
void test_timestamp_roundtrip(std::vector<typename T::rep> const& values,
                              std::vector<typename T::rep> const& expected_values)
{
  cudf::test::fixed_width_column_wrapper<T, typename T::rep> const input(values.begin(),
                                                                         values.end());
  cudf::test::fixed_width_column_wrapper<T, typename T::rep> const expected(expected_values.begin(),
                                                                            expected_values.end());
  cudf::table_view const input_table({input});

  std::vector<char> out_buffer;
  cudf::io::orc_writer_options const out_opts =
    cudf::io::orc_writer_options::builder(cudf::io::sink_info{&out_buffer}, input_table);
  cudf::io::write_orc(out_opts);

  cudf::io::orc_reader_options const in_opts =
    cudf::io::orc_reader_options::builder(
      cudf::io::source_info{cudf::host_span<std::byte const>{
        reinterpret_cast<std::byte const*>(out_buffer.data()), out_buffer.size()}})
      .use_index(false)
      .timestamp_type(cudf::data_type{cudf::type_to_id<T>()});
  auto const result = cudf::io::read_orc(in_opts);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(
    expected, result.tbl->view().column(0), cudf::test::debug_output_level::ALL_ERRORS);
}

TEST_F(OrcWriterTest, NegativeFractionalTimestamps)
{
  // ORC readers handle remainders of >= 1 ms above the lower second differently, so cover both
  auto const timestamps_us = std::vector<cudf::timestamp_us::rep>{
    -54'218'791'351'223'251L,  // 776.749 ms above the lower second, so >= 1 ms
    -5'999'999L,               // 1 us above the lower second, so < 1 ms
  };
  test_timestamp_roundtrip<cudf::timestamp_us>(timestamps_us, timestamps_us);

  auto const timestamps_ns = std::vector<cudf::timestamp_ns::rep>{
    -131'968'727'238'000'000L,  // 762 ms above the lower second, so >= 1 ms
    -5'999'999'999L,            // 1 ns above the lower second, so < 1 ms
  };
  test_timestamp_roundtrip<cudf::timestamp_ns>(timestamps_ns, timestamps_ns);

  // Millisecond timestamps cannot have a < 1 ms remainder
  auto const timestamps_ms = std::vector<cudf::timestamp_ms::rep>{
    -123'456L,  // 544 ms above the lower second
    -5'999L,    // 1 ms above the lower second, the smallest remainder at this resolution
  };
  test_timestamp_roundtrip<cudf::timestamp_ms>(timestamps_ms, timestamps_ms);
}

// Timestamps in the last 999 ms before the epoch are not representable in ORC; they are read back
// one second later, as with the Apache ORC writer, whose own tests assert the same values (ORC-763,
// ORC-771).
TEST_F(OrcWriterTest, NegativeTimestampsNearEpoch)
{
  auto const timestamps_us = std::vector<cudf::timestamp_us::rep>{-1L, -500L, -500'000L, -999'000L};
  auto const read_back_us =
    std::vector<cudf::timestamp_us::rep>{999'999L, 999'500L, 500'000L, 1'000L};
  test_timestamp_roundtrip<cudf::timestamp_us>(timestamps_us, read_back_us);

  test_timestamp_roundtrip<cudf::timestamp_ns>({-1L, -999'000'000L}, {999'999'999L, 1'000'000L});

  test_timestamp_roundtrip<cudf::timestamp_ms>({-1L, -999L}, {999L, 1L});
}

TEST_F(OrcWriterTest, Slice)
{
  int32_col col{{1, 2, 3, 4, 5}, cudf::test::iterators::null_at(3)};
  std::vector<cudf::size_type> indices{2, 5};
  std::vector<cudf::column_view> result = cudf::slice(col, indices);
  cudf::table_view tbl{result};

  auto filepath = temp_env->get_temp_filepath("Slice.orc");
  cudf::io::orc_writer_options out_opts =
    cudf::io::orc_writer_options::builder(cudf::io::sink_info{filepath}, tbl);
  cudf::io::write_orc(out_opts);

  cudf::io::orc_reader_options in_opts =
    cudf::io::orc_reader_options::builder(cudf::io::source_info{filepath});
  auto read_table = cudf::io::read_orc(in_opts);

  CUDF_TEST_EXPECT_TABLES_EQUIVALENT(read_table.tbl->view(), tbl);
}

TEST_F(OrcWriterTest, BoolColumnLongRLE)
{
  // Test boolean column with extremely long RLE runs
  // Pattern: 130 trues followed by 130 falses, repeating for 10,000 rows
  constexpr auto num_rows   = 10000;
  constexpr auto run_length = 130;

  std::vector<bool> bool_data(num_rows);
  for (int i = 0; i < num_rows; ++i) {
    // Alternating runs of 130 trues and 130 falses
    bool_data[i] = ((i / run_length) % 2) == 0;
  }

  bool_col col(bool_data.begin(), bool_data.end());
  table_view expected({col});

  cudf::io::table_input_metadata expected_metadata(expected);
  expected_metadata.column_metadata[0].set_name("bools_long_rle");

  auto filepath = temp_env->get_temp_filepath("BoolColumnLongRLE.orc");
  cudf::io::orc_writer_options out_opts =
    cudf::io::orc_writer_options::builder(cudf::io::sink_info{filepath}, expected)
      .metadata(expected_metadata);
  cudf::io::write_orc(out_opts);

  cudf::io::orc_reader_options in_opts =
    cudf::io::orc_reader_options::builder(cudf::io::source_info{filepath}).use_index(false);
  auto result = cudf::io::read_orc(in_opts);

  CUDF_TEST_EXPECT_TABLES_EQUAL(expected, result.tbl->view());
}

TEST_F(OrcChunkedWriterTest, SingleTable)
{
  srand(31337);
  auto table1 = create_random_fixed_table<int>(5, 5, true);

  auto filepath = temp_env->get_temp_filepath("ChunkedSingle.orc");
  cudf::io::chunked_orc_writer_options opts =
    cudf::io::chunked_orc_writer_options::builder(cudf::io::sink_info{filepath});
  cudf::io::orc_chunked_writer(opts).write(*table1);

  cudf::io::orc_reader_options read_opts =
    cudf::io::orc_reader_options::builder(cudf::io::source_info{filepath});
  auto result = cudf::io::read_orc(read_opts);

  CUDF_TEST_EXPECT_TABLES_EQUAL(*result.tbl, *table1);
}

TEST_F(OrcChunkedWriterTest, SimpleTable)
{
  srand(31337);
  auto table1 = create_random_fixed_table<int>(5, 5, true);
  auto table2 = create_random_fixed_table<int>(5, 5, true);

  auto full_table = cudf::concatenate(std::vector<table_view>({*table1, *table2}));

  auto filepath = temp_env->get_temp_filepath("ChunkedSimple.orc");
  cudf::io::chunked_orc_writer_options opts =
    cudf::io::chunked_orc_writer_options::builder(cudf::io::sink_info{filepath});
  cudf::io::orc_chunked_writer(opts).write(*table1).write(*table2);

  cudf::io::orc_reader_options read_opts =
    cudf::io::orc_reader_options::builder(cudf::io::source_info{filepath});
  auto result = cudf::io::read_orc(read_opts);

  CUDF_TEST_EXPECT_TABLES_EQUAL(*result.tbl, *full_table);
}

TEST_F(OrcChunkedWriterTest, RootStatisticsAccumulateRows)
{
  auto table1 = create_random_fixed_table<int>(1, 5, false);
  auto table2 = create_random_fixed_table<int>(1, 1, false);
  auto table3 = create_random_fixed_table<int>(1, 0, false);

  auto filepath = temp_env->get_temp_filepath("ChunkedRootStatistics.orc");
  cudf::io::chunked_orc_writer_options opts =
    cudf::io::chunked_orc_writer_options::builder(cudf::io::sink_info{filepath});
  cudf::io::orc_chunked_writer(opts).write(*table1).write(*table2).write(*table3);

  auto const stats = cudf::io::read_parsed_orc_statistics(cudf::io::source_info{filepath});
  ASSERT_FALSE(stats.file_stats.empty());
  ASSERT_TRUE(stats.file_stats.front().number_of_values.has_value());
  EXPECT_EQ(*stats.file_stats.front().number_of_values, 6);
}

TEST_F(OrcChunkedWriterTest, LargeTables)
{
  srand(31337);
  auto table1 = create_random_fixed_table<int>(512, 4096, true);
  auto table2 = create_random_fixed_table<int>(512, 8192, true);

  auto full_table = cudf::concatenate(std::vector<table_view>({*table1, *table2}));

  auto filepath = temp_env->get_temp_filepath("ChunkedLarge.orc");
  cudf::io::chunked_orc_writer_options opts =
    cudf::io::chunked_orc_writer_options::builder(cudf::io::sink_info{filepath});
  cudf::io::orc_chunked_writer(opts).write(*table1).write(*table2);

  cudf::io::orc_reader_options read_opts =
    cudf::io::orc_reader_options::builder(cudf::io::source_info{filepath});
  auto result = cudf::io::read_orc(read_opts);

  CUDF_TEST_EXPECT_TABLES_EQUAL(*result.tbl, *full_table);
}

TEST_F(OrcChunkedWriterTest, ManyTables)
{
  srand(31337);
  std::vector<std::unique_ptr<table>> tables;
  std::vector<table_view> table_views;
  constexpr int num_tables = 96;
  for (int idx = 0; idx < num_tables; idx++) {
    auto tbl = create_random_fixed_table<int>(16, 64, true);
    table_views.push_back(*tbl);
    tables.push_back(std::move(tbl));
  }

  auto expected = cudf::concatenate(table_views);

  auto filepath = temp_env->get_temp_filepath("ChunkedManyTables.orc");
  cudf::io::chunked_orc_writer_options opts =
    cudf::io::chunked_orc_writer_options::builder(cudf::io::sink_info{filepath});
  cudf::io::orc_chunked_writer writer(opts);
  std::for_each(table_views.begin(), table_views.end(), [&writer](table_view const& tbl) {
    writer.write(tbl);
  });
  writer.close();

  cudf::io::orc_reader_options read_opts =
    cudf::io::orc_reader_options::builder(cudf::io::source_info{filepath});
  auto result = cudf::io::read_orc(read_opts);

  CUDF_TEST_EXPECT_TABLES_EQUAL(*result.tbl, *expected);
}

TEST_F(OrcChunkedWriterTest, Metadata)
{
  std::vector<char const*> strings{
    "Monday", "Tuesday", "THURSDAY", "Wednesday", "Friday", "Sunday", "Saturday"};
  auto const num_rows = strings.size();

  auto seq_col0 = random_values<int>(num_rows);
  auto seq_col2 = random_values<float>(num_rows);

  int32_col col0(seq_col0.begin(), seq_col0.end());
  str_col col1{strings.begin(), strings.end()};
  float32_col col2(seq_col2.begin(), seq_col2.end());

  table_view expected({col0, col1, col2});

  cudf::io::table_input_metadata expected_metadata(expected);
  expected_metadata.column_metadata[0].set_name("col_other");
  expected_metadata.column_metadata[1].set_name("col_string");
  expected_metadata.column_metadata[2].set_name("col_another");

  auto filepath = temp_env->get_temp_filepath("ChunkedMetadata.orc");
  cudf::io::chunked_orc_writer_options opts =
    cudf::io::chunked_orc_writer_options::builder(cudf::io::sink_info{filepath})
      .metadata(expected_metadata);
  cudf::io::orc_chunked_writer(opts).write(expected).write(expected);

  cudf::io::orc_reader_options read_opts =
    cudf::io::orc_reader_options::builder(cudf::io::source_info{filepath});
  auto result = cudf::io::read_orc(read_opts);

  cudf::test::expect_metadata_equal(expected_metadata, result.metadata);
}

TEST_F(OrcChunkedWriterTest, Strings)
{
  std::array mask1{true, true, false, true, true, true, true};
  std::vector<char const*> h_strings1{"four", "score", "and", "seven", "years", "ago", "abcdefgh"};
  str_col strings1(h_strings1.begin(), h_strings1.end(), mask1.data());
  table_view tbl1({strings1});

  std::array mask2{false, true, true, true, true, true, true};
  std::vector<char const*> h_strings2{"ooooo", "ppppppp", "fff", "j", "cccc", "bbb", "zzzzzzzzzzz"};
  str_col strings2(h_strings2.begin(), h_strings2.end(), mask2.data());
  table_view tbl2({strings2});

  auto expected = cudf::concatenate(std::vector<table_view>({tbl1, tbl2}));

  auto filepath = temp_env->get_temp_filepath("ChunkedStrings.orc");
  cudf::io::chunked_orc_writer_options opts =
    cudf::io::chunked_orc_writer_options::builder(cudf::io::sink_info{filepath});
  cudf::io::orc_chunked_writer(opts).write(tbl1).write(tbl2);

  cudf::io::orc_reader_options read_opts =
    cudf::io::orc_reader_options::builder(cudf::io::source_info{filepath});
  auto result = cudf::io::read_orc(read_opts);

  CUDF_TEST_EXPECT_TABLES_EQUAL(*result.tbl, *expected);
}

TEST_F(OrcChunkedWriterTest, MismatchedTypes)
{
  srand(31337);
  auto table1 = create_random_fixed_table<int>(4, 4, true);
  auto table2 = create_random_fixed_table<float>(4, 4, true);

  auto filepath = temp_env->get_temp_filepath("ChunkedMismatchedTypes.orc");
  cudf::io::chunked_orc_writer_options opts =
    cudf::io::chunked_orc_writer_options::builder(cudf::io::sink_info{filepath});
  cudf::io::orc_chunked_writer writer(opts);
  writer.write(*table1);
  EXPECT_THROW(writer.write(*table2), cudf::logic_error);
  writer.close();

  // The mismatched write is rejected without affecting earlier writes
  auto const result =
    cudf::io::read_orc(cudf::io::orc_reader_options::builder(cudf::io::source_info{filepath}));
  CUDF_TEST_EXPECT_TABLES_EQUAL(*result.tbl, *table1);
}

TEST_F(OrcChunkedWriterTest, ChunkedWritingAfterClosing)
{
  srand(31337);
  auto table1 = create_random_fixed_table<int>(4, 4, true);

  auto filepath = temp_env->get_temp_filepath("ChunkedWritingAfterClosing.orc");
  cudf::io::chunked_orc_writer_options opts =
    cudf::io::chunked_orc_writer_options::builder(cudf::io::sink_info{filepath});
  cudf::io::orc_chunked_writer writer(opts);
  writer.write(*table1);
  writer.close();
  EXPECT_THROW(writer.write(*table1), cudf::logic_error);
}

TEST_F(OrcChunkedWriterTest, MismatchedStructure)
{
  srand(31337);
  auto table1 = create_random_fixed_table<int>(4, 4, true);
  auto table2 = create_random_fixed_table<int>(3, 4, true);

  auto filepath = temp_env->get_temp_filepath("ChunkedMismatchedStructure.orc");
  cudf::io::chunked_orc_writer_options opts =
    cudf::io::chunked_orc_writer_options::builder(cudf::io::sink_info{filepath});
  cudf::io::orc_chunked_writer writer(opts);
  writer.write(*table1);
  EXPECT_THROW(writer.write(*table2), cudf::logic_error);
  writer.close();

  // The mismatched write is rejected without affecting earlier writes
  auto const result =
    cudf::io::read_orc(cudf::io::orc_reader_options::builder(cudf::io::source_info{filepath}));
  CUDF_TEST_EXPECT_TABLES_EQUAL(*result.tbl, *table1);
}

TEST_F(OrcChunkedWriterTest, ReadStripes)
{
  srand(31337);
  auto table1 = create_random_fixed_table<int>(5, 5, true);
  auto table2 = create_random_fixed_table<int>(5, 5, true);

  auto full_table = cudf::concatenate(std::vector<table_view>({*table2, *table1, *table2}));

  auto filepath = temp_env->get_temp_filepath("ChunkedStripes.orc");
  cudf::io::chunked_orc_writer_options opts =
    cudf::io::chunked_orc_writer_options::builder(cudf::io::sink_info{filepath});
  cudf::io::orc_chunked_writer(opts).write(*table1).write(*table2);

  cudf::io::orc_reader_options read_opts =
    cudf::io::orc_reader_options::builder(cudf::io::source_info{filepath}).stripes({{1, 0, 1}});
  auto result = cudf::io::read_orc(read_opts);

  CUDF_TEST_EXPECT_TABLES_EQUAL(*result.tbl, *full_table);
}

TEST_F(OrcChunkedWriterTest, ReadStripesError)
{
  srand(31337);
  auto table1 = create_random_fixed_table<int>(5, 5, true);

  auto filepath = temp_env->get_temp_filepath("ChunkedStripesError.orc");
  cudf::io::chunked_orc_writer_options opts =
    cudf::io::chunked_orc_writer_options::builder(cudf::io::sink_info{filepath});
  cudf::io::orc_chunked_writer(opts).write(*table1);

  cudf::io::orc_reader_options read_opts =
    cudf::io::orc_reader_options::builder(cudf::io::source_info{filepath}).stripes({{0, 1}});
  EXPECT_THROW(cudf::io::read_orc(read_opts), cudf::logic_error);
  read_opts.set_stripes({{-1}});
  EXPECT_THROW(cudf::io::read_orc(read_opts), cudf::logic_error);
}

TYPED_TEST(OrcChunkedWriterNumericTypeTest, UnalignedSize)
{
  // write out two 31 row tables and make sure they get
  // read back with all their validity bits in the right place

  using T = TypeParam;

  constexpr int num_els{31};

  std::array<bool, num_els> mask{false, true, true, true, true, true, true, true, true, true, true,
                                 true,  true, true, true, true, true, true, true, true, true, true,
                                 true,  true, true, true, true, true, true, true, true};

  std::array<T, num_els> c1a;
  std::fill(c1a.begin(), c1a.end(), static_cast<T>(5));
  std::array<T, num_els> c1b;
  std::fill(c1b.begin(), c1b.end(), static_cast<T>(5));
  column_wrapper<T> c1a_w(c1a.begin(), c1a.end(), mask.begin());
  column_wrapper<T> c1b_w(c1b.begin(), c1b.end(), mask.begin());
  table_view tbl1({c1a_w, c1b_w});

  std::array<T, num_els> c2a;
  std::fill(c2a.begin(), c2a.end(), static_cast<T>(8));
  std::array<T, num_els> c2b;
  std::fill(c2b.begin(), c2b.end(), static_cast<T>(9));
  column_wrapper<T> c2a_w(c2a.begin(), c2a.end(), mask.begin());
  column_wrapper<T> c2b_w(c2b.begin(), c2b.end(), mask.begin());
  table_view tbl2({c2a_w, c2b_w});

  auto expected = cudf::concatenate(std::vector<table_view>({tbl1, tbl2}));

  auto filepath = temp_env->get_temp_filepath("ChunkedUnalignedSize.orc");
  cudf::io::chunked_orc_writer_options opts =
    cudf::io::chunked_orc_writer_options::builder(cudf::io::sink_info{filepath});
  cudf::io::orc_chunked_writer(opts).write(tbl1).write(tbl2);

  cudf::io::orc_reader_options read_opts =
    cudf::io::orc_reader_options::builder(cudf::io::source_info{filepath});
  auto result = cudf::io::read_orc(read_opts);

  CUDF_TEST_EXPECT_TABLES_EQUAL(*result.tbl, *expected);
}

TYPED_TEST(OrcChunkedWriterNumericTypeTest, UnalignedSize2)
{
  // write out two 33 row tables and make sure they get
  // read back with all their validity bits in the right place

  using T = TypeParam;

  constexpr int num_els = 33;

  std::array<bool, num_els> mask{false, true, true, true, true, true, true, true, true, true, true,
                                 true,  true, true, true, true, true, true, true, true, true, true,
                                 true,  true, true, true, true, true, true, true, true, true, true};

  std::array<T, num_els> c1a;
  std::fill(c1a.begin(), c1a.end(), static_cast<T>(5));
  std::array<T, num_els> c1b;
  std::fill(c1b.begin(), c1b.end(), static_cast<T>(5));
  column_wrapper<T> c1a_w(c1a.begin(), c1a.end(), mask.begin());
  column_wrapper<T> c1b_w(c1b.begin(), c1b.end(), mask.begin());
  table_view tbl1({c1a_w, c1b_w});

  std::array<T, num_els> c2a;
  std::fill(c2a.begin(), c2a.end(), static_cast<T>(8));
  std::array<T, num_els> c2b;
  std::fill(c2b.begin(), c2b.end(), static_cast<T>(9));
  column_wrapper<T> c2a_w(c2a.begin(), c2a.end(), mask.begin());
  column_wrapper<T> c2b_w(c2b.begin(), c2b.end(), mask.begin());
  table_view tbl2({c2a_w, c2b_w});

  auto expected = cudf::concatenate(std::vector<table_view>({tbl1, tbl2}));

  auto filepath = temp_env->get_temp_filepath("ChunkedUnalignedSize2.orc");
  cudf::io::chunked_orc_writer_options opts =
    cudf::io::chunked_orc_writer_options::builder(cudf::io::sink_info{filepath});
  cudf::io::orc_chunked_writer(opts).write(tbl1).write(tbl2);

  cudf::io::orc_reader_options read_opts =
    cudf::io::orc_reader_options::builder(cudf::io::source_info{filepath});
  auto result = cudf::io::read_orc(read_opts);

  CUDF_TEST_EXPECT_TABLES_EQUAL(*result.tbl, *expected);
}

TEST_F(OrcReaderTest, ReadUsesMemoryResources)
{
  auto const stream = cudf::test::get_default_stream();
  cudf::test::strings_column_wrapper strings({"alpha", "beta", "alpha"}, {true, false, true});
  auto const input = cudf::table_view{{strings}};
  std::vector<char> buffer;
  cudf::io::write_orc(
    cudf::io::orc_writer_options::builder(cudf::io::sink_info{&buffer}, input).build(), stream);
  auto const options = cudf::io::orc_reader_options::builder(
                         cudf::io::source_info{cudf::host_span<char const>{buffer}})
                         .build();

  cudf::test::memory_resource_test_harness harness;
  cudf::test::expect_api_uses_memory_resources(
    harness,
    [&](auto mr) { return cudf::io::read_orc(options, stream, mr); },
    [](auto const& result) { return result.tbl->alloc_size(); },
    [&](auto const& result) { CUDF_TEST_EXPECT_TABLES_EQUAL(input, result.tbl->view()); },
    {cudf::test::output_allocation_expectation::AT_LEAST_LIVE,
     cudf::test::temporary_allocation_expectation::SOME},
    stream);
}

TEST_F(OrcReaderTest, CombinedSkipRowTest)
{
  SkipRowTest skip_row;
  skip_row.test(50, 75);
  skip_row.test(2, 100);
  skip_row.test(2, 100, 50);
  skip_row.test(2, 100, 98);
  skip_row.test(2, 100, 99);
  skip_row.test(2, 100, 100);
  skip_row.test(2, 100, 110);
}

TEST_F(OrcStatisticsTest, Basic)
{
  auto sequence = cuda::counting_iterator{0};
  auto ts_sequence =
    cudf::detail::make_counting_transform_iterator(0, [](auto i) { return (i - 4) * 1000002; });
  auto dec_sequence =
    cudf::detail::make_counting_transform_iterator(0, [&](auto i) { return i * 1001; });
  auto validity = cudf::test::iterators::nulls_at_multiples_of(2);

  std::vector<char const*> strings{
    "Monday", "Monday", "Friday", "Monday", "Friday", "Friday", "Friday", "Wednesday", "Tuesday"};
  int num_rows = strings.size();

  column_wrapper<int32_t, typename decltype(sequence)::value_type> col1(
    sequence, sequence + num_rows, validity);
  column_wrapper<float, typename decltype(sequence)::value_type> col2(
    sequence, sequence + num_rows, validity);
  str_col col3{strings.begin(), strings.end()};
  column_wrapper<cudf::timestamp_ns, typename decltype(sequence)::value_type> col4(
    ts_sequence, ts_sequence + num_rows, validity);
  column_wrapper<cudf::timestamp_us, typename decltype(sequence)::value_type> col5(
    ts_sequence, ts_sequence + num_rows, validity);
  bool_col col6({true, true, true, true, true, false, false, false, false}, validity);

  cudf::test::fixed_point_column_wrapper<int64_t> col7(
    dec_sequence, dec_sequence + num_rows, numeric::scale_type{-1});

  table_view expected({col1, col2, col3, col4, col5, col6, col7});

  auto filepath = temp_env->get_temp_filepath("OrcStatsMerge.orc");

  cudf::io::orc_writer_options out_opts =
    cudf::io::orc_writer_options::builder(cudf::io::sink_info{filepath}, expected);
  cudf::io::write_orc(out_opts);

  auto const stats = cudf::io::read_parsed_orc_statistics(cudf::io::source_info{filepath});

  auto expected_column_names = std::vector<std::string>{""};
  std::generate_n(
    std::back_inserter(expected_column_names),
    expected.num_columns(),
    [starting_index = 0]() mutable { return "_col" + std::to_string(starting_index++); });
  EXPECT_EQ(stats.column_names, expected_column_names);

  auto validate_statistics = [&](std::vector<cudf::io::column_statistics> const& stats) {
    ASSERT_EQ(stats.size(), expected.num_columns() + 1);
    auto& s0 = stats[0];
    EXPECT_EQ(*s0.number_of_values, 9ul);
    EXPECT_TRUE(s0.has_null.has_value());
    EXPECT_FALSE(*s0.has_null);

    auto& s1 = stats[1];
    EXPECT_EQ(*s1.number_of_values, 4ul);
    EXPECT_TRUE(*s1.has_null);
    auto& ts1 = std::get<cudf::io::integer_statistics>(s1.type_specific_stats);
    EXPECT_EQ(*ts1.minimum, 1);
    EXPECT_EQ(*ts1.maximum, 7);
    EXPECT_EQ(*ts1.sum, 16);

    auto& s2 = stats[2];
    EXPECT_EQ(*s2.number_of_values, 4ul);
    EXPECT_TRUE(*s2.has_null);
    auto& ts2 = std::get<cudf::io::double_statistics>(s2.type_specific_stats);
    EXPECT_EQ(*ts2.minimum, 1.);
    EXPECT_EQ(*ts2.maximum, 7.);
    EXPECT_EQ(*ts2.sum, 16.);

    auto& s3 = stats[3];
    EXPECT_EQ(*s3.number_of_values, 9ul);
    EXPECT_FALSE(*s3.has_null);
    auto& ts3 = std::get<cudf::io::string_statistics>(s3.type_specific_stats);
    EXPECT_EQ(*ts3.minimum, "Friday");
    EXPECT_EQ(*ts3.maximum, "Wednesday");
    EXPECT_EQ(*ts3.sum, 58ul);

    auto& s4 = stats[4];
    EXPECT_EQ(*s4.number_of_values, 4ul);
    EXPECT_TRUE(*s4.has_null);
    auto& ts4 = std::get<cudf::io::timestamp_statistics>(s4.type_specific_stats);
    EXPECT_EQ(*ts4.minimum, -4);
    EXPECT_EQ(*ts4.maximum, 3);
    EXPECT_EQ(*ts4.minimum_utc, -4);
    EXPECT_EQ(*ts4.maximum_utc, 3);
    EXPECT_EQ(*ts4.minimum_nanos, 999994);
    EXPECT_EQ(*ts4.maximum_nanos, 6);

    auto& s5 = stats[5];
    EXPECT_EQ(*s5.number_of_values, 4ul);
    EXPECT_TRUE(*s5.has_null);
    auto& ts5 = std::get<cudf::io::timestamp_statistics>(s5.type_specific_stats);
    EXPECT_EQ(*ts5.minimum, -3001);
    EXPECT_EQ(*ts5.maximum, 3000);
    EXPECT_EQ(*ts5.minimum_utc, -3001);
    EXPECT_EQ(*ts5.maximum_utc, 3000);
    EXPECT_EQ(*ts5.minimum_nanos, 994000);
    EXPECT_EQ(*ts5.maximum_nanos, 6000);

    auto& s6 = stats[6];
    EXPECT_EQ(*s6.number_of_values, 4ul);
    EXPECT_TRUE(*s6.has_null);
    auto& ts6 = std::get<cudf::io::bucket_statistics>(s6.type_specific_stats);
    EXPECT_EQ(ts6.count[0], 2);

    auto& s7 = stats[7];
    EXPECT_EQ(*s7.number_of_values, 9ul);
    EXPECT_FALSE(*s7.has_null);
    auto& ts7 = std::get<cudf::io::decimal_statistics>(s7.type_specific_stats);
    EXPECT_EQ(*ts7.minimum, "0.0");
    EXPECT_EQ(*ts7.maximum, "800.8");
    EXPECT_EQ(*ts7.sum, "3603.6");
  };

  validate_statistics(stats.file_stats);
  // There's only one stripe, so column stats are the same as stripe stats
  validate_statistics(stats.stripes_stats[0]);
}

TEST_F(OrcWriterTest, SlicedValidMask)
{
  std::vector<char const*> strings;
  // Need more than 32 elements to reproduce the issue
  for (int i = 0; i < 34; ++i)
    strings.emplace_back("a long string to make sure overflow affects the output");
  // An element is null only to enforce the output column to be nullable
  str_col col{strings.begin(), strings.end(), cudf::test::iterators::null_at(32)};

  // Bug tested here is easiest to reproduce when column_offset % 32 is 31
  std::vector<cudf::size_type> indices{31, 34};
  auto sliced_col = cudf::slice(static_cast<cudf::column_view>(col), indices);
  cudf::table_view tbl{sliced_col};

  cudf::io::table_input_metadata expected_metadata(tbl);
  expected_metadata.column_metadata[0].set_name("col_string");

  auto filepath = temp_env->get_temp_filepath("OrcStrings.orc");
  cudf::io::orc_writer_options out_opts =
    cudf::io::orc_writer_options::builder(cudf::io::sink_info{filepath}, tbl)
      .metadata(expected_metadata);
  cudf::io::write_orc(out_opts);

  cudf::io::orc_reader_options in_opts =
    cudf::io::orc_reader_options::builder(cudf::io::source_info{filepath}).use_index(false);
  auto result = cudf::io::read_orc(in_opts);

  CUDF_TEST_EXPECT_TABLES_EQUAL(tbl, result.tbl->view());
  cudf::test::expect_metadata_equal(expected_metadata, result.metadata);
}

TEST_F(OrcReaderTest, ZeroColumnsPreservesRowCount)
{
  GTEST_SKIP() << "Zero-column / N-row ORC reads are not yet supported. See "
                  "https://github.com/NVIDIA/cudf/issues/22935).";

  constexpr cudf::size_type num_rows = 8;
  cudf::test::fixed_width_column_wrapper<int32_t> col{0, 1, 2, 3, 4, 5, 6, 7};
  cudf::table_view input{{col}};

  auto filepath = temp_env->get_temp_filepath("OrcZeroColumns.orc");
  cudf::io::write_orc(cudf::io::orc_writer_options::builder(cudf::io::sink_info{filepath}, input));

  // Project no columns: the result should be (num_rows, 0), not (0, 0).
  auto in_opts = cudf::io::orc_reader_options::builder(cudf::io::source_info{filepath})
                   .columns(std::vector<std::string>{})
                   .build();
  auto result = cudf::io::read_orc(in_opts);

  EXPECT_EQ(result.tbl->view().num_columns(), 0);
  EXPECT_EQ(result.tbl->view().num_rows(), num_rows);
}

TEST_F(OrcReaderTest, TimestampTypeMustHaveSecondBasedUnit)
{
  // The decode kernel converts timestamps to seconds, milliseconds, microseconds or nanoseconds
  // and stores 64-bit values, so a request for TIMESTAMP_DAYS would write 8-byte nanosecond
  // counts into a column allocated at 4 bytes per row.
  auto options = cudf::io::orc_reader_options{};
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
  EXPECT_THROW(cudf::io::orc_reader_options_builder{}.timestamp_type(
                 cudf::data_type{cudf::type_id::TIMESTAMP_DAYS}),
               std::invalid_argument);
}

TEST_F(OrcReaderTest, SingleInputs)
{
  srand(31533);
  auto table1 = create_random_fixed_table<int>(5, 5, true);

  auto filepath1 = temp_env->get_temp_filepath("SimpleTable1.orc");
  cudf::io::orc_writer_options write_opts =
    cudf::io::orc_writer_options::builder(cudf::io::sink_info{filepath1}, table1->view());
  cudf::io::write_orc(write_opts);

  cudf::io::orc_reader_options read_opts =
    cudf::io::orc_reader_options::builder(cudf::io::source_info{{filepath1}});
  auto result = cudf::io::read_orc(read_opts);

  CUDF_TEST_EXPECT_TABLES_EQUAL(*result.tbl, *table1);
}

TEST_F(OrcReaderTest, zstdCompressionRegression)
{
  // Test with zstd compressed orc file with high compression ratio.
  constexpr std::array<uint8_t, 170> input_buffer{
    0x4f, 0x52, 0x43, 0x5a, 0x00, 0x00, 0x28, 0xb5, 0x2f, 0xfd, 0xa4, 0x34, 0xc7, 0x03, 0x00, 0x74,
    0x00, 0x00, 0x18, 0x41, 0xff, 0xaa, 0x02, 0x00, 0xbb, 0xff, 0x45, 0xc8, 0x01, 0x25, 0x30, 0x04,
    0x65, 0x00, 0x00, 0x10, 0xaa, 0x1f, 0x02, 0x00, 0x01, 0x29, 0x0b, 0xc7, 0x39, 0xb8, 0x02, 0xcb,
    0xaf, 0x38, 0xc0, 0x07, 0x00, 0x00, 0x40, 0x01, 0xc0, 0x05, 0x00, 0x00, 0x46, 0x4d, 0x45, 0x00,
    0x00, 0x0a, 0x06, 0x08, 0x01, 0x10, 0x01, 0x18, 0x30, 0x0a, 0x06, 0x08, 0x02, 0x10, 0x01, 0x18,
    0x06, 0x0a, 0x06, 0x08, 0x03, 0x10, 0x01, 0x18, 0x05, 0x12, 0x02, 0x08, 0x00, 0x12, 0x04, 0x08,
    0x03, 0x10, 0x02, 0x59, 0x00, 0x00, 0x08, 0x03, 0x10, 0x63, 0x1a, 0x0c, 0x08, 0x03, 0x10, 0x00,
    0x18, 0x3b, 0x20, 0x25, 0x28, 0xa0, 0x9e, 0x75, 0x22, 0x10, 0x08, 0x0c, 0x12, 0x01, 0x01, 0x1a,
    0x09, 0x63, 0x64, 0x5f, 0x67, 0x65, 0x6e, 0x64, 0x65, 0x72, 0x22, 0x02, 0x08, 0x07, 0x30, 0xa0,
    0x9e, 0x75, 0x08, 0x2f, 0x10, 0x05, 0x18, 0x80, 0x80, 0x10, 0x22, 0x02, 0x00, 0x0c, 0x28, 0x00,
    0x30, 0x09, 0x82, 0xf4, 0x03, 0x03, 0x4f, 0x52, 0x43, 0x17};

  auto source = cudf::io::source_info{cudf::host_span<std::byte const>{
    reinterpret_cast<std::byte const*>(input_buffer.data()), input_buffer.size()}};
  cudf::io::orc_reader_options in_opts =
    cudf::io::orc_reader_options::builder(source).use_index(false);

  cudf::io::table_with_metadata result;
  CUDF_EXPECT_NO_THROW(result = cudf::io::read_orc(in_opts));
  EXPECT_EQ(1920800, result.tbl->num_rows());
}

TEST_F(OrcReaderTest, MultipleInputs)
{
  srand(31537);
  auto table1 = create_random_fixed_table<int>(5, 5, true);
  auto table2 = create_random_fixed_table<int>(5, 5, true);

  auto full_table = cudf::concatenate(std::vector<table_view>({*table1, *table2}));

  auto const filepath1 = temp_env->get_temp_filepath("SimpleTable1.orc");
  {
    cudf::io::orc_writer_options out_opts =
      cudf::io::orc_writer_options::builder(cudf::io::sink_info{filepath1}, table1->view());
    cudf::io::write_orc(out_opts);
  }

  auto const filepath2 = temp_env->get_temp_filepath("SimpleTable2.orc");
  {
    cudf::io::orc_writer_options out_opts =
      cudf::io::orc_writer_options::builder(cudf::io::sink_info{filepath2}, table2->view());
    cudf::io::write_orc(out_opts);
  }

  cudf::io::orc_reader_options read_opts =
    cudf::io::orc_reader_options::builder(cudf::io::source_info{{filepath1, filepath2}});
  auto result = cudf::io::read_orc(read_opts);

  CUDF_TEST_EXPECT_TABLES_EQUAL(*result.tbl, *full_table);
}

struct OrcWriterTestDecimal
  : public OrcWriterTest,
    public ::testing::WithParamInterface<std::tuple<int, int, cudf::io::compression_type>> {};

TEST_P(OrcWriterTestDecimal, Decimal64)
{
  auto const [num_rows, scale, compression] = GetParam();

  // Using int16_t because scale causes values to overflow if they already require 32 bits
  auto const vals = random_values<int32_t>(num_rows);
  auto mask       = cudf::test::iterators::valids_at_multiples_of(7);
  dec64_col col{vals.begin(), vals.end(), mask, numeric::scale_type{scale}};
  cudf::table_view tbl({static_cast<cudf::column_view>(col)});

  auto filepath = temp_env->get_temp_filepath("Decimal64.orc");
  cudf::io::orc_writer_options out_opts =
    cudf::io::orc_writer_options::builder(cudf::io::sink_info{filepath}, tbl)
      .compression(compression);

  cudf::io::write_orc(out_opts);

  cudf::io::orc_reader_options in_opts =
    cudf::io::orc_reader_options::builder(cudf::io::source_info{filepath});
  auto result = cudf::io::read_orc(in_opts);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(tbl.column(0), result.tbl->view().column(0));
}

// The cases with more than 10000 rows and no compression test the writer's non-compaction path,
// where encoded streams are written straight from the encoder output, because decimal data stream
// sizes are known exactly up front and uncompressed streams get no alignment padding, which leaves
// the chunks of a multi-rowgroup stripe already contiguous.
INSTANTIATE_TEST_CASE_P(OrcWriterTest,
                        OrcWriterTestDecimal,
                        ::testing::Combine(::testing::Values(1, 10000, 10001, 34567),
                                           ::testing::Values(-2, 0, 2),
                                           ::testing::Values(cudf::io::compression_type::AUTO,
                                                             cudf::io::compression_type::NONE)));

TEST_F(OrcWriterTest, Decimal32)
{
  constexpr auto num_rows = 12000;

  // Using int16_t because scale causes values to overflow if they already require 32 bits
  auto const vals = random_values<int16_t>(num_rows);
  auto mask       = cudf::test::iterators::nulls_at_multiples_of(13);
  dec32_col col{vals.begin(), vals.end(), mask, numeric::scale_type{2}};
  cudf::table_view expected({col});

  auto filepath = temp_env->get_temp_filepath("Decimal32.orc");
  cudf::io::orc_writer_options out_opts =
    cudf::io::orc_writer_options::builder(cudf::io::sink_info{filepath}, expected);

  cudf::io::write_orc(out_opts);

  cudf::io::orc_reader_options in_opts =
    cudf::io::orc_reader_options::builder(cudf::io::source_info{filepath});
  auto result = cudf::io::read_orc(in_opts);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(col, result.tbl->view().column(0));
}

struct OrcNestedColumnCountsTest
  : public OrcStatisticsTest,
    public ::testing::WithParamInterface<std::tuple<cudf::size_type, bool, bool>> {};

TEST_P(OrcNestedColumnCountsTest, NestedColumnCounts)
{
  auto const [num_rows, nullable, chunked] = GetParam();
  auto const values                        = cuda::counting_iterator{0};
  auto const validity                      = cudf::detail::make_counting_transform_iterator(
    0, [nullable](auto i) { return not nullable or i % 3 != 1; });
  int32_col elements(values, values + num_rows);
  struct_col structs{{elements}, validity};
  int32_col offsets(values, values + num_rows + 1);
  auto [null_mask, null_count] = cudf::test::detail::make_null_mask(validity, validity + num_rows);
  auto lists                   = cudf::purge_nonempty_nulls(
    cudf::make_lists_column(
      num_rows, offsets.release(), elements.release(), null_count, std::move(null_mask))
      ->view());
  table_view input{{structs, lists->view()}};
  auto const non_nulls = num_rows - null_count;

  auto const path = temp_env->get_temp_filepath("NestedColumnCounts.orc");
  if (chunked) {
    cudf::io::chunked_orc_writer_options options =
      cudf::io::chunked_orc_writer_options::builder(cudf::io::sink_info{path});
    cudf::io::orc_chunked_writer(options).write(input).write(input);
  } else {
    cudf::io::orc_writer_options options =
      cudf::io::orc_writer_options::builder(cudf::io::sink_info{path}, input);
    cudf::io::write_orc(options);
  }
  auto const stats = cudf::io::read_parsed_orc_statistics(cudf::io::source_info{path});
  ASSERT_EQ(stats.file_stats.size(), 5);
  auto const writes = chunked ? 2 : 1;
  EXPECT_EQ(stats.file_stats[0].number_of_values, writes * num_rows);
  for (auto const column : {1, 2, 3, 4}) {
    auto const has_null = nullable and column != 4;
    EXPECT_EQ(stats.file_stats[column].number_of_values, writes * non_nulls);
    EXPECT_EQ(stats.file_stats[column].has_null, has_null);
    uint64_t stripe_values = 0;
    for (auto const& stripe : stats.stripes_stats) {
      ASSERT_EQ(stripe.size(), 5);
      ASSERT_TRUE(stripe[column].number_of_values.has_value());
      stripe_values += *stripe[column].number_of_values;
      EXPECT_EQ(stripe[column].has_null, has_null);
    }
    EXPECT_EQ(stripe_values, writes * non_nulls);
  }
}

INSTANTIATE_TEST_SUITE_P(OrcStatisticsTest,
                         OrcNestedColumnCountsTest,
                         ::testing::Combine(::testing::Values(5, 1025),
                                            ::testing::Bool(),
                                            ::testing::Bool()));

TEST_F(OrcStatisticsTest, Overflow)
{
  using int64_limits     = cuda::std::numeric_limits<int64_t>;
  using double_limits    = cuda::std::numeric_limits<double>;
  using int128_limits    = cuda::std::numeric_limits<__int128_t>;
  constexpr int num_rows = 10;

  auto too_large_seq = cudf::detail::make_counting_transform_iterator(
    0, [](auto i) { return i * (int64_limits::max() / 20); });
  auto too_small_seq = cudf::detail::make_counting_transform_iterator(
    0, [](auto i) { return i * (int64_limits::min() / 20); });
  auto not_too_large_seq = cudf::detail::make_counting_transform_iterator(
    0, [](auto i) { return i * (int64_limits::max() / 200); });
  auto not_too_small_seq = cudf::detail::make_counting_transform_iterator(
    0, [](auto i) { return i * (int64_limits::min() / 200); });
  // Partial sums overflow but the total (-5) does not
  auto int64_cancel_seq = cudf::detail::make_counting_transform_iterator(
    0, [](auto i) { return i < 5 ? int64_limits::max() : int64_limits::min(); });
  auto double_large_seq = cudf::detail::make_counting_transform_iterator(
    0, [](auto i) { return i == 0 ? double_limits::max() / 2 : 0.; });
  auto double_overflow_seq = cuda::make_constant_iterator(double_limits::max());
  auto int128_cancel_seq   = cudf::detail::make_counting_transform_iterator(
    0, [](auto i) { return i < 5 ? int128_limits::max() : int128_limits::min(); });
  auto int128_overflow_seq = cudf::detail::make_counting_transform_iterator(
    0, [](auto i) { return i == 0 ? int128_limits::max() : __int128_t{1}; });
  // Fits __int128_t but exceeds ORC's 38-digit decimal limit
  auto int128_too_many_digits_seq = cudf::detail::make_counting_transform_iterator(
    0, [](auto i) { return i == 0 ? numeric::detail::exp10<__int128_t>(38) - 1 : __int128_t{1}; });
  auto validity = cudf::test::iterators::nulls_at_multiples_of(2);

  column_wrapper<int64_t, typename decltype(too_large_seq)::value_type> col1(
    too_large_seq, too_large_seq + num_rows, validity);
  column_wrapper<int64_t, typename decltype(too_small_seq)::value_type> col2(
    too_small_seq, too_small_seq + num_rows, validity);
  column_wrapper<int64_t, typename decltype(not_too_large_seq)::value_type> col3(
    not_too_large_seq, not_too_large_seq + num_rows, validity);
  column_wrapper<int64_t, typename decltype(not_too_small_seq)::value_type> col4(
    not_too_small_seq, not_too_small_seq + num_rows, validity);
  column_wrapper<int64_t> col5(int64_cancel_seq, int64_cancel_seq + num_rows);
  column_wrapper<double> col6(double_large_seq, double_large_seq + num_rows);
  column_wrapper<double> col7(double_overflow_seq, double_overflow_seq + num_rows);
  dec128_col col8(int128_cancel_seq, int128_cancel_seq + num_rows, numeric::scale_type{0});
  dec128_col col9(int128_overflow_seq, int128_overflow_seq + num_rows, numeric::scale_type{0});
  dec128_col col10(
    int128_too_many_digits_seq, int128_too_many_digits_seq + num_rows, numeric::scale_type{0});
  table_view tbl({col1, col2, col3, col4, col5, col6, col7, col8, col9, col10});

  auto filepath = temp_env->get_temp_filepath("OrcStatsOverflow.orc");

  cudf::io::orc_writer_options out_opts =
    cudf::io::orc_writer_options::builder(cudf::io::sink_info{filepath}, tbl);
  cudf::io::write_orc(out_opts);

  auto const has_sum = [](cudf::io::column_statistics const& s) {
    return std::visit(
      [](auto const& ts) {
        if constexpr (requires { ts.sum; }) {
          return ts.sum.has_value();
        } else {
          return false;
        }
      },
      s.type_specific_stats);
  };

  auto const stats = cudf::io::read_parsed_orc_statistics(cudf::io::source_info{filepath});
  // Floating-point sums are always published, including +/-Infinity and NaN (column 6 overflows
  // to +Infinity); integer and decimal sums are omitted when they overflow.
  auto const expected_has_sum =
    std::array{false, false, true, true, true, true, true, true, false, false};
  for (auto const idx : std::views::iota(size_t{0}, expected_has_sum.size())) {
    EXPECT_EQ(has_sum(stats.file_stats[idx + 1]), expected_has_sum[idx]) << "column " << idx;
  }

  // A stripe without a sum must invalidate the merged file sum
  column_wrapper<int64_t> overflow_col{int64_limits::max(), int64_limits::max()};
  column_wrapper<int64_t> small_col{1, 1};
  std::vector<char> buffer;
  cudf::io::orc_chunked_writer(
    cudf::io::chunked_orc_writer_options::builder(cudf::io::sink_info{&buffer}).build())
    .write(table_view{{overflow_col}})
    .write(table_view{{small_col}})
    .close();
  auto const merged_stats = cudf::io::read_parsed_orc_statistics(
    cudf::io::source_info{cudf::host_span<char const>{buffer.data(), buffer.size()}});
  ASSERT_EQ(merged_stats.stripes_stats.size(), 2);
  EXPECT_FALSE(has_sum(merged_stats.stripes_stats[0][1]));
  EXPECT_TRUE(has_sum(merged_stats.stripes_stats[1][1]));
  EXPECT_FALSE(has_sum(merged_stats.file_stats[1]));
}

TEST_F(OrcStatisticsTest, DecimalSum)
{
  using int64_limits = cuda::std::numeric_limits<int64_t>;
  // Negative sum
  dec32_col col1{{-3, -2}, numeric::scale_type{0}};
  // Negative sum below int64 min
  dec64_col col2{{int64_limits::min(), -1}, numeric::scale_type{0}};
  // Positive sum above int64 max
  dec64_col col3{{int64_limits::max(), int64_limits::max()}, numeric::scale_type{0}};
  // Valid sum that exceeds max() / non_nulls; must still be written
  dec128_col col4{{__int128_t{1} << 126, 1}, numeric::scale_type{0}};
  table_view tbl({col1, col2, col3, col4});

  auto const filepath = temp_env->get_temp_filepath("OrcStatsDecimalSum.orc");
  cudf::io::write_orc(
    cudf::io::orc_writer_options::builder(cudf::io::sink_info{filepath}, tbl).build());

  auto const stats         = cudf::io::read_parsed_orc_statistics(cudf::io::source_info{filepath});
  auto const expected_sums = std::array{
    "-5", "-9223372036854775809", "18446744073709551614", "85070591730234615865843651857942052865"};
  for (auto const& col_stats : {stats.file_stats, stats.stripes_stats[0]}) {
    for (auto const idx : std::views::iota(size_t{0}, expected_sums.size())) {
      auto const& ts =
        std::get<cudf::io::decimal_statistics>(col_stats[idx + 1].type_specific_stats);
      ASSERT_TRUE(ts.sum.has_value());
      EXPECT_EQ(*ts.sum, expected_sums[idx]);
    }
  }
}

TEST_F(OrcStatisticsTest, Decimal128Sum)
{
  // Valid sum that exceeds max() / non_nulls; must still be written
  std::vector<__int128_t> const vals{__int128_t{1} << 126, 1};
  dec128_col col{vals.begin(), vals.end(), numeric::scale_type{0}};
  table_view tbl({col});

  auto const filepath = temp_env->get_temp_filepath("OrcStatsDecimal128Sum.orc");
  cudf::io::write_orc(
    cudf::io::orc_writer_options::builder(cudf::io::sink_info{filepath}, tbl).build());

  auto const stats = cudf::io::read_parsed_orc_statistics(cudf::io::source_info{filepath});
  auto const& ts = std::get<cudf::io::decimal_statistics>(stats.file_stats[1].type_specific_stats);
  ASSERT_TRUE(ts.sum.has_value());
  EXPECT_EQ(*ts.sum, "85070591730234615865843651857942052865");
}

TEST_F(OrcStatisticsTest, HasNull)
{
  // This test can now be implemented with libcudf; keeping the pandas version to keep the test
  // inputs diversified
  // Method to create file:
  // >>> import pandas as pd
  // >>> df = pd.DataFrame({'a':pd.Series([1, 2, None], dtype="Int64"), 'b':[3, 4, 5]})
  // >>> df.to_orc("temp.orc")
  //
  // Contents of file:
  // >>> import pyarrow.orc as po
  // >>> po.ORCFile('temp.orc').read()
  // pyarrow.Table
  // a: int64
  // b: int64
  // ----
  // a: [[1,2,null]]
  // b: [[3,4,5]]
  auto nulls_orc = std::array<uint8_t, 308>{
    0x4F, 0x52, 0x43, 0x1D, 0x00, 0x00, 0x0A, 0x0C, 0x0A, 0x04, 0x00, 0x00, 0x00, 0x00, 0x12, 0x04,
    0x08, 0x03, 0x50, 0x00, 0x2C, 0x00, 0x00, 0xE3, 0x12, 0xE7, 0x62, 0x67, 0x80, 0x00, 0x21, 0x1E,
    0x0E, 0x26, 0x21, 0x36, 0x0E, 0x26, 0x01, 0x16, 0x09, 0xB6, 0x00, 0x46, 0x00, 0x2C, 0x00, 0x00,
    0xE3, 0x12, 0xE7, 0x62, 0x67, 0x80, 0x00, 0x21, 0x1E, 0x0E, 0x66, 0x21, 0x36, 0x0E, 0x36, 0x01,
    0x2E, 0x09, 0x89, 0x00, 0x06, 0x00, 0x05, 0x00, 0x00, 0xFF, 0xE0, 0x05, 0x00, 0x00, 0xFF, 0xC0,
    0x07, 0x00, 0x00, 0x46, 0x01, 0x24, 0x05, 0x00, 0x00, 0xFF, 0xE0, 0x09, 0x00, 0x00, 0x46, 0x02,
    0x68, 0xA0, 0x68, 0x00, 0x00, 0xE3, 0x62, 0xE3, 0x60, 0x13, 0x60, 0x90, 0x10, 0xE4, 0x02, 0xD1,
    0x8C, 0x12, 0x92, 0x60, 0x9A, 0x09, 0x4C, 0x33, 0x00, 0xC5, 0x59, 0xC1, 0x34, 0x23, 0x98, 0x66,
    0x04, 0xD2, 0x6C, 0x60, 0x3E, 0x13, 0x94, 0xCF, 0x24, 0xC1, 0x2E, 0xC4, 0x02, 0x52, 0x07, 0x24,
    0x99, 0x60, 0xA4, 0x14, 0x73, 0x68, 0x88, 0x33, 0x00, 0x46, 0x00, 0x00, 0xE3, 0x52, 0xE2, 0x62,
    0xE1, 0x60, 0x0E, 0x60, 0xE0, 0xE2, 0xE1, 0x60, 0x12, 0x62, 0xE3, 0x60, 0x12, 0x60, 0x91, 0x60,
    0x0B, 0x60, 0x04, 0xF2, 0x98, 0x81, 0x3C, 0x36, 0x01, 0x2E, 0x09, 0x89, 0x00, 0x06, 0x00, 0xB4,
    0x00, 0x00, 0xE3, 0x60, 0x16, 0x98, 0xC6, 0x28, 0xC5, 0xC5, 0xC1, 0x2C, 0xE0, 0x2C, 0x21, 0xA3,
    0x60, 0xAE, 0xC1, 0xAC, 0x24, 0xC4, 0xC1, 0x23, 0xC4, 0xC4, 0xC8, 0x24, 0xC5, 0x98, 0x28, 0xC5,
    0x98, 0xA4, 0xC0, 0xA0, 0xC1, 0x60, 0xC0, 0xA0, 0xC4, 0xC1, 0xC1, 0x82, 0xCE, 0x32, 0x60, 0xB6,
    0x62, 0xE1, 0x60, 0x0E, 0x60, 0xB0, 0xE2, 0xE1, 0x60, 0x12, 0x62, 0xE3, 0x60, 0x12, 0x60, 0x91,
    0x60, 0x0B, 0x60, 0x04, 0xF2, 0x98, 0x81, 0x3C, 0x36, 0x01, 0x2E, 0x09, 0x89, 0x00, 0x06, 0x87,
    0x09, 0x7E, 0x1E, 0x8C, 0x49, 0xAC, 0x86, 0x7A, 0xE6, 0x7A, 0xA6, 0x00, 0x08, 0x5D, 0x10, 0x01,
    0x18, 0x80, 0x80, 0x04, 0x22, 0x02, 0x00, 0x0C, 0x28, 0x26, 0x30, 0x06, 0x82, 0xF4, 0x03, 0x03,
    0x4F, 0x52, 0x43, 0x17,
  };

  auto const stats =
    cudf::io::read_parsed_orc_statistics(cudf::io::source_info{cudf::host_span<std::byte const>{
      reinterpret_cast<std::byte const*>(nulls_orc.data()), nulls_orc.size()}});

  EXPECT_EQ(stats.file_stats[1].has_null, true);
  EXPECT_EQ(stats.file_stats[2].has_null, false);

  EXPECT_EQ(stats.stripes_stats[0][1].has_null, true);
  EXPECT_EQ(stats.stripes_stats[0][2].has_null, false);
}

struct OrcWriterTestStripes
  : public OrcWriterTest,
    public ::testing::WithParamInterface<std::tuple<size_t, cudf::size_type>> {};

TEST_P(OrcWriterTestStripes, StripeSize)
{
  constexpr auto num_rows            = 1000000;
  auto const [size_bytes, size_rows] = GetParam();

  auto const seq_col  = random_values<int>(num_rows);
  auto const validity = cudf::test::iterators::no_nulls();
  column_wrapper<int64_t> col{seq_col.begin(), seq_col.end(), validity};

  std::vector<std::unique_ptr<column>> cols;
  cols.push_back(col.release());
  auto const expected = std::make_unique<table>(std::move(cols));

  auto validate =
    [&, &size_bytes = size_bytes, &size_rows = size_rows](std::vector<char> const& orc_buffer) {
      auto const expected_stripe_num =
        std::max<cudf::size_type>(num_rows / size_rows, (num_rows * sizeof(int64_t)) / size_bytes);
      auto const stats =
        cudf::io::read_parsed_orc_statistics(cudf::io::source_info{cudf::host_span<std::byte const>{
          reinterpret_cast<std::byte const*>(orc_buffer.data()), orc_buffer.size()}});
      EXPECT_EQ(stats.stripes_stats.size(), expected_stripe_num);

      cudf::io::orc_reader_options in_opts =
        cudf::io::orc_reader_options::builder(
          cudf::io::source_info{cudf::host_span<std::byte const>{
            reinterpret_cast<std::byte const*>(orc_buffer.data()), orc_buffer.size()}})
          .use_index(false);
      auto result = cudf::io::read_orc(in_opts);

      CUDF_TEST_EXPECT_TABLES_EQUAL(expected->view(), result.tbl->view());
    };

  {
    std::vector<char> out_buffer_chunked;
    cudf::io::chunked_orc_writer_options opts =
      cudf::io::chunked_orc_writer_options::builder(cudf::io::sink_info(&out_buffer_chunked))
        .stripe_size_rows(size_rows)
        .stripe_size_bytes(size_bytes);
    cudf::io::orc_chunked_writer(opts).write(expected->view());
    validate(out_buffer_chunked);
  }
  {
    std::vector<char> out_buffer;
    cudf::io::orc_writer_options out_opts =
      cudf::io::orc_writer_options::builder(cudf::io::sink_info(&out_buffer), expected->view())
        .stripe_size_rows(size_rows)
        .stripe_size_bytes(size_bytes);
    cudf::io::write_orc(out_opts);
    validate(out_buffer);
  }
}

INSTANTIATE_TEST_CASE_P(OrcWriterTest,
                        OrcWriterTestStripes,
                        ::testing::Values(std::make_tuple(800000ul, 1000000),
                                          std::make_tuple(2000000ul, 1000000),
                                          std::make_tuple(4000000ul, 1000000),
                                          std::make_tuple(8000000ul, 1000000),
                                          std::make_tuple(8000000ul, 500000),
                                          std::make_tuple(8000000ul, 250000),
                                          std::make_tuple(8000000ul, 100000)));

TEST_F(OrcWriterTest, StripeSizeInvalid)
{
  auto const unused_table = std::make_unique<table>();
  std::vector<char> out_buffer;

  EXPECT_THROW(
    cudf::io::orc_writer_options::builder(cudf::io::sink_info(&out_buffer), unused_table->view())
      .stripe_size_rows(511),
    cudf::logic_error);
  EXPECT_THROW(
    cudf::io::orc_writer_options::builder(cudf::io::sink_info(&out_buffer), unused_table->view())
      .stripe_size_bytes(63 << 10),
    cudf::logic_error);
  EXPECT_THROW(
    cudf::io::orc_writer_options::builder(cudf::io::sink_info(&out_buffer), unused_table->view())
      .row_index_stride(511),
    cudf::logic_error);
}

TEST_F(OrcWriterTest, TestMap)
{
  auto const num_rows       = 1200000;
  auto const lists_per_row  = 4;
  auto const num_child_rows = (num_rows * lists_per_row) / 2;  // half due to validity

  auto keys      = random_values<int>(num_child_rows);
  auto vals      = random_values<float>(num_child_rows);
  auto vals_mask = cudf::test::iterators::nulls_at_multiples_of(3);
  int32_col keys_col(keys.begin(), keys.end());
  float32_col vals_col{vals.begin(), vals.end(), vals_mask};
  auto s_col = struct_col({keys_col, vals_col}).release();

  auto valids = cudf::test::iterators::nulls_at_multiples_of(2);

  std::vector<int> row_offsets(num_rows + 1);
  int offset = 0;
  for (int idx = 0; idx < (num_rows) + 1; ++idx) {
    row_offsets[idx] = offset;
    if (valids[idx]) { offset += lists_per_row; }
  }
  int32_col offsets(row_offsets.begin(), row_offsets.end());

  auto num_list_rows           = static_cast<cudf::column_view>(offsets).size() - 1;
  auto [null_mask, null_count] = cudf::test::detail::make_null_mask(valids, valids + num_list_rows);
  auto list_col                = cudf::make_lists_column(
    num_list_rows, offsets.release(), std::move(s_col), null_count, std::move(null_mask));

  table_view expected({*list_col});

  cudf::io::table_input_metadata expected_metadata(expected);
  expected_metadata.column_metadata[0].set_list_column_as_map();

  auto filepath = temp_env->get_temp_filepath("MapColumn.orc");
  cudf::io::orc_writer_options out_opts =
    cudf::io::orc_writer_options::builder(cudf::io::sink_info{filepath}, expected)
      .metadata(expected_metadata);
  cudf::io::write_orc(out_opts);

  cudf::io::orc_reader_options in_opts =
    cudf::io::orc_reader_options::builder(cudf::io::source_info{filepath}).use_index(false);
  auto result = cudf::io::read_orc(in_opts);

  CUDF_TEST_EXPECT_TABLES_EQUAL(expected, result.tbl->view());
  cudf::test::expect_metadata_equal(expected_metadata, result.metadata);
}

TEST_F(OrcReaderTest, NestedColumnSelection)
{
  auto const num_rows  = 1000;
  auto child_col1_data = random_values<int32_t>(num_rows);
  auto child_col2_data = random_values<int64_t>(num_rows);
  auto validity        = cudf::test::iterators::nulls_at_multiples_of(3);
  int32_col child_col1{child_col1_data.begin(), child_col1_data.end(), validity};
  int64_col child_col2{child_col2_data.begin(), child_col2_data.end(), validity};
  struct_col s_col{child_col1, child_col2};
  table_view expected({s_col});

  cudf::io::table_input_metadata expected_metadata(expected);
  expected_metadata.column_metadata[0].set_name("struct_s");
  expected_metadata.column_metadata[0].child(0).set_name("field_a");
  expected_metadata.column_metadata[0].child(1).set_name("field_b");

  auto filepath = temp_env->get_temp_filepath("OrcNestedSelection.orc");
  cudf::io::orc_writer_options out_opts =
    cudf::io::orc_writer_options::builder(cudf::io::sink_info{filepath}, expected)
      .metadata(std::move(expected_metadata));
  cudf::io::write_orc(out_opts);

  cudf::io::orc_reader_options in_opts =
    cudf::io::orc_reader_options::builder(cudf::io::source_info{filepath})
      .use_index(false)
      .columns({"struct_s.field_b"});
  auto result = cudf::io::read_orc(in_opts);

  // Verify that only one child column is included in the output table
  ASSERT_EQ(1, result.tbl->view().column(0).num_children());
  // Verify that the first child column is `field_b`
  int64_col expected_col{child_col2_data.begin(), child_col2_data.end(), validity};
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(expected_col, result.tbl->view().column(0).child(0));
  ASSERT_EQ("field_b", result.metadata.schema_info[0].children[0].name);
}

TEST_F(OrcReaderTest, NestedEmptyStructColumnSelection)
{
  auto const validity = std::vector<bool>{true, false};
  auto const num_rows = static_cast<cudf::size_type>(validity.size());
  auto [null_mask, null_count] =
    cudf::test::detail::make_null_mask(validity.begin(), validity.end());

  std::vector<std::unique_ptr<cudf::column>> struct_children;
  struct_children.emplace_back(cudf::make_structs_column(
    num_rows, {}, 0, cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED)));
  auto input_column = cudf::make_structs_column(
    num_rows, std::move(struct_children), null_count, std::move(null_mask));
  ASSERT_TRUE(input_column->nullable());
  ASSERT_EQ(null_count, input_column->null_count());
  // Struct parent nulls are superimposed on their children by make_structs_column.
  ASSERT_TRUE(input_column->child(0).nullable());
  ASSERT_EQ(null_count, input_column->child(0).null_count());

  expect_selected_nested_empty_struct_round_trip(std::move(input_column),
                                                 "reader_nested_empty_struct_outer_nullable.orc");
}

TEST_F(OrcReaderTest, NullableEmptyStructChildColumnSelection)
{
  auto const validity = std::vector<bool>{true, false};
  auto const num_rows = static_cast<cudf::size_type>(validity.size());
  auto [null_mask, null_count] =
    cudf::test::detail::make_null_mask(validity.begin(), validity.end());

  std::vector<std::unique_ptr<cudf::column>> struct_children;
  struct_children.emplace_back(
    cudf::make_structs_column(num_rows, {}, null_count, std::move(null_mask)));
  auto input_column =
    cudf::make_structs_column(num_rows,
                              std::move(struct_children),
                              0,
                              cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
  ASSERT_FALSE(input_column->nullable());
  ASSERT_TRUE(input_column->child(0).nullable());
  ASSERT_EQ(null_count, input_column->child(0).null_count());

  expect_selected_nested_empty_struct_round_trip(std::move(input_column),
                                                 "reader_nested_empty_struct_inner_nullable.orc");
}

TEST_F(OrcReaderTest, DecimalOptions)
{
  constexpr auto num_rows = 10;
  auto col_vals           = random_values<int64_t>(num_rows);
  auto mask               = cudf::test::iterators::valids_at_multiples_of(3);

  dec128_col col{col_vals.begin(), col_vals.end(), mask, numeric::scale_type{2}};
  table_view expected({col});

  cudf::io::table_input_metadata expected_metadata(expected);
  expected_metadata.column_metadata[0].set_name("dec");

  auto filepath = temp_env->get_temp_filepath("OrcDecimalOptions.orc");
  cudf::io::orc_writer_options out_opts =
    cudf::io::orc_writer_options::builder(cudf::io::sink_info{filepath}, expected)
      .metadata(std::move(expected_metadata));
  cudf::io::write_orc(out_opts);

  cudf::io::orc_reader_options valid_opts =
    cudf::io::orc_reader_options::builder(cudf::io::source_info{filepath})
      .decimal128_columns({"dec", "fake_name"});
  // Should not throw, even with "fake name"
  EXPECT_NO_THROW(cudf::io::read_orc(valid_opts));
}

TEST_F(OrcWriterTest, DecimalOptionsNested)
{
  auto const num_rows = 100;

  auto dec_vals = random_values<int32_t>(num_rows);
  dec64_col dec1_col{dec_vals.begin(), dec_vals.end(), numeric::scale_type{2}};
  dec128_col dec2_col{dec_vals.begin(), dec_vals.end(), numeric::scale_type{2}};
  auto child_struct_col = cudf::test::structs_column_wrapper{dec1_col, dec2_col};

  auto int_vals = random_values<int32_t>(num_rows);
  int32_col int_col(int_vals.begin(), int_vals.end());
  auto map_struct_col = struct_col({child_struct_col, int_col}).release();

  std::vector<int> row_offsets(num_rows + 1);
  std::iota(row_offsets.begin(), row_offsets.end(), 0);
  int32_col offsets(row_offsets.begin(), row_offsets.end());

  auto map_list_col =
    cudf::make_lists_column(num_rows,
                            offsets.release(),
                            std::move(map_struct_col),
                            0,
                            cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

  table_view expected({*map_list_col});

  cudf::io::table_input_metadata expected_metadata(expected);
  expected_metadata.column_metadata[0].set_name("maps");
  expected_metadata.column_metadata[0].set_list_column_as_map();
  expected_metadata.column_metadata[0].child(1).child(0).child(0).set_name("dec64");
  expected_metadata.column_metadata[0].child(1).child(0).child(1).set_name("dec128");

  auto filepath = temp_env->get_temp_filepath("OrcMultiColumn.orc");
  cudf::io::orc_writer_options out_opts =
    cudf::io::orc_writer_options::builder(cudf::io::sink_info{filepath}, expected)
      .metadata(std::move(expected_metadata));
  cudf::io::write_orc(out_opts);

  cudf::io::orc_reader_options in_opts =
    cudf::io::orc_reader_options::builder(cudf::io::source_info{filepath})
      .use_index(false)
      // One less level of nesting because children of map columns are the child struct's children
      .decimal128_columns({"maps.0.dec64"});
  auto result = cudf::io::read_orc(in_opts);

  // Both columns should be read as decimal128
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result.tbl->view().column(0).child(1).child(0).child(0),
                                      result.tbl->view().column(0).child(1).child(0).child(1));
}

TEST_F(OrcReaderTest, EmptyColumnsParam)
{
  srand(31337);
  auto const expected = create_random_fixed_table<int>(2, 4, false);

  std::vector<char> out_buffer;
  cudf::io::orc_writer_options args =
    cudf::io::orc_writer_options::builder(cudf::io::sink_info{&out_buffer}, *expected);
  cudf::io::write_orc(args);

  cudf::io::orc_reader_options read_opts =
    cudf::io::orc_reader_options::builder(
      cudf::io::source_info{cudf::host_span<std::byte const>{
        reinterpret_cast<std::byte const*>(out_buffer.data()), out_buffer.size()}})
      .columns({});
  auto const result = cudf::io::read_orc(read_opts);

  EXPECT_EQ(result.tbl->num_columns(), 0);
  EXPECT_EQ(result.tbl->num_rows(), 0);
}

TEST_F(OrcWriterTest, ProlepticCalendar)
{
  using calendar = cudf::io::orc::CalendarKind;
  // 1001-01-01, 1200-01-01, both sides of the cutover, a date inside the hybrid
  // calendar's gap, the Unix epoch, and a modern date. The last row is null.
  column_wrapper<cudf::timestamp_D, int32_t> dates(
    {-353920, -281237, -141438, -141432, -141427, 0, 19849, 0},
    {true, true, true, true, true, true, true, false});
  struct_col nested{dates};
  cudf::test::lists_column_wrapper<cudf::timestamp_D, int32_t> lists{
    {-353920}, {-281237}, {-141438}, {-141432}, {-141427}, {}, {19849}, {0}};
  table_view expected({dates, nested, lists});

  auto const compression = cudf::io::compression_type::SNAPPY;

  for (bool chunked : {false, true}) {
    SCOPED_TRACE(chunked);
    std::vector<char> buffer;
    if (chunked) {
      auto opts = cudf::io::chunked_orc_writer_options::builder(cudf::io::sink_info{&buffer})
                    .compression(compression)
                    .calendar_kind(calendar::PROLEPTIC_GREGORIAN)
                    .build();
      cudf::io::orc_chunked_writer writer(opts);
      auto const chunks = cudf::slice(expected, {0, 3, 3, 8});
      writer.write(chunks[0]).write(chunks[1]);
      writer.close();
    } else {
      // Exercise the default, which must describe the values the writer actually encodes.
      auto opts = cudf::io::orc_writer_options::builder(cudf::io::sink_info{&buffer}, expected)
                    .compression(compression)
                    .build();
      EXPECT_EQ(opts.get_calendar_kind(), calendar::UNKNOWN_CALENDAR);
      cudf::io::write_orc(opts);
    }
    cudf::io::source_info source{cudf::host_span<std::byte const>{
      reinterpret_cast<std::byte const*>(buffer.data()), buffer.size()}};
    EXPECT_EQ(cudf::io::read_orc_metadata(source).calendar_kind(), calendar::PROLEPTIC_GREGORIAN);
    auto const result = cudf::io::read_orc(
      cudf::io::orc_reader_options::builder(source).use_np_dtypes(false).build());
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(expected, result.tbl->view());
    auto const stats = cudf::io::read_parsed_orc_statistics(source);
    auto const date_stats =
      std::get<cudf::io::date_statistics>(stats.file_stats[1].type_specific_stats);
    EXPECT_EQ(date_stats.minimum, -353920);
    EXPECT_EQ(date_stats.maximum, 19849);
  }
}

TEST_F(OrcWriterTest, LegacyCalendar)
{
  using calendar = cudf::io::orc::CalendarKind;
  column_wrapper<cudf::timestamp_D, int32_t> dates(
    {-719528, -719162, -353920, -281237, -141438, -141427, 0, 19849, -141432},
    {true, true, true, true, true, true, true, true, false});
  std::vector<int64_t> expected_ms{
    -719528, -719162, -353920, -281237, -141438, -141427, 0, 19849, -141432};
  for (auto& day : expected_ms) {
    day *= 86'400'000;
  }
  column_wrapper<cudf::timestamp_ms, int64_t> expected_numpy(
    expected_ms.begin(),
    expected_ms.end(),
    {true, true, true, true, true, true, true, true, false});
  struct_col nested{dates};
  cudf::test::lists_column_wrapper<cudf::timestamp_D, int32_t> lists{
    {-719528}, {}, {-353920}, {-281237}, {-141438}, {-141427}, {0}, {19849}, {}};
  table_view input({dates, nested, lists});
  auto const compression = cudf::io::compression_type::SNAPPY;

  for (bool chunked : {false, true}) {
    std::vector<char> buffer;
    if (chunked) {
      cudf::io::orc_chunked_writer writer(
        cudf::io::chunked_orc_writer_options::builder(cudf::io::sink_info{&buffer})
          .compression(compression)
          .calendar_kind(calendar::JULIAN_GREGORIAN));
      auto chunks = cudf::slice(input, {0, 3, 3, 9});
      writer.write(chunks[0]).write(chunks[1]);
      writer.close();
    } else {
      cudf::io::write_orc(cudf::io::orc_writer_options::builder(cudf::io::sink_info{&buffer}, input)
                            .compression(compression)
                            .calendar_kind(calendar::JULIAN_GREGORIAN));
    }
    cudf::io::source_info source{cudf::host_span<std::byte const>{
      reinterpret_cast<std::byte const*>(buffer.data()), buffer.size()}};
    EXPECT_EQ(cudf::io::read_orc_metadata(source).calendar_kind(), calendar::JULIAN_GREGORIAN);
    auto result = cudf::io::read_orc(
      cudf::io::orc_reader_options::builder(source).use_np_dtypes(false).convert_dates_to_proleptic(
        true));
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(input, result.tbl->view());
    auto numpy_result = cudf::io::read_orc(
      cudf::io::orc_reader_options::builder(source).columns({"_col0"}).convert_dates_to_proleptic(
        true));
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected_numpy, numpy_result.tbl->view().column(0));
    // Independent Julian epoch-day values, including astronomical year zero.
    column_wrapper<cudf::timestamp_D, int32_t> raw(
      {-719530, -719164, -353914, -281230, -141428, -141427, 0, 19849, 0},
      {true, true, true, true, true, true, true, true, false});
    auto raw_result = cudf::io::read_orc(
      cudf::io::orc_reader_options::builder(source).columns({"_col0"}).use_np_dtypes(false));
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(raw, raw_result.tbl->view().column(0));
    auto stats      = cudf::io::read_parsed_orc_statistics(source);
    auto date_stats = std::get<cudf::io::date_statistics>(stats.file_stats[1].type_specific_stats);
    EXPECT_EQ(date_stats.minimum, -719530);
    EXPECT_EQ(date_stats.maximum, 19849);
  }
}

TEST_F(OrcWriterTest, LegacyCalendarRejectsLossyValues)
{
  using calendar = cudf::io::orc::CalendarKind;
  std::vector<char> buffer;
  auto options = cudf::io::orc_writer_options::builder(cudf::io::sink_info{&buffer}, table_view{})
                   .calendar_kind(calendar::JULIAN_GREGORIAN)
                   .build();
  for (int32_t day : {INT32_MIN, -141437, -141428}) {
    column_wrapper<cudf::timestamp_D, int32_t> dates{day};
    options.set_table(table_view{{dates}});
    EXPECT_THROW(cudf::io::write_orc(options), cudf::logic_error);
    EXPECT_TRUE(buffer.empty());
  }
  column_wrapper<cudf::timestamp_s, int64_t> timestamps{0};
  struct_col nested{timestamps};
  options.set_table(table_view{{nested}});
  EXPECT_THROW(cudf::io::write_orc(options), cudf::logic_error);
  EXPECT_TRUE(buffer.empty());
}

TEST_F(OrcWriterTest, LegacyCalendarSliceIgnoresUnwrittenGap)
{
  column_wrapper<cudf::timestamp_D, int32_t> dates{-141432, -353920, -141432};
  struct_col nested{dates};
  cudf::test::lists_column_wrapper<cudf::timestamp_D, int32_t> lists{
    {-141432}, {-353920}, {-141432}};
  auto input = cudf::slice(table_view{{nested, lists}}, {1, 2})[0];
  std::vector<char> buffer;
  cudf::io::write_orc(cudf::io::orc_writer_options::builder(cudf::io::sink_info{&buffer}, input)
                        .calendar_kind(cudf::io::orc::CalendarKind::JULIAN_GREGORIAN));
  cudf::io::source_info source{cudf::host_span<std::byte const>{
    reinterpret_cast<std::byte const*>(buffer.data()), buffer.size()}};
  auto result = cudf::io::read_orc(
    cudf::io::orc_reader_options::builder(source).use_np_dtypes(false).convert_dates_to_proleptic(
      true));
  CUDF_TEST_EXPECT_TABLES_EQUIVALENT(input, result.tbl->view());
  auto const stats = cudf::io::read_parsed_orc_statistics(source);
  for (auto column_id : {2, 4}) {
    auto const date_stats =
      std::get<cudf::io::date_statistics>(stats.file_stats[column_id].type_specific_stats);
    EXPECT_EQ(date_stats.minimum, -353'914);
    EXPECT_EQ(date_stats.maximum, -353'914);
    EXPECT_EQ(stats.file_stats[column_id].number_of_values, 1);
  }
}

TEST_F(OrcWriterTest, LegacyCalendarSliceAllocation)
{
  // All backing columns are allocated before installing the write-only allocation budget.
  // An offset-sized DATE scratch buffer would request 4 MB for a one-row slice or empty list.
  constexpr cudf::size_type rows = 1'000'000;
  std::vector<int32_t> values(rows, -353'920);
  std::vector<std::string> text(rows, "x");
  column_wrapper<cudf::timestamp_D, int32_t> dates(values.begin(), values.end());
  str_col strings(text.begin(), text.end());
  struct_col nested{dates, strings};
  auto const write_with_budget = [](table_view const& input) {
    rmm::mr::cuda_memory_resource upstream;
    rmm::mr::callback_memory_resource mr{
      [&](cuda::stream_ref stream, std::size_t bytes, std::size_t alignment, void*) -> void* {
        if (bytes > 1'048'576) { throw rmm::bad_alloc{"ORC slice allocation exceeds budget"}; }
        return upstream.allocate(stream, bytes, alignment);
      },
      [&](cuda::stream_ref stream, void* ptr, std::size_t bytes, std::size_t alignment, void*) {
        upstream.deallocate(stream, ptr, bytes, alignment);
      }};
    std::vector<char> buffer;
    {
      cudf::test::scoped_current_device_resource scope{mr};
      cudf::io::write_orc(cudf::io::orc_writer_options::builder(cudf::io::sink_info{&buffer}, input)
                            .compression(cudf::io::compression_type::NONE)
                            .calendar_kind(cudf::io::orc::CalendarKind::JULIAN_GREGORIAN));
    }
    return buffer;
  };
  auto const check = [&](table_view const& input) {
    auto buffer = write_with_budget(input);
    cudf::io::source_info source{cudf::host_span<std::byte const>{
      reinterpret_cast<std::byte const*>(buffer.data()), buffer.size()}};
    auto result = cudf::io::read_orc(
      cudf::io::orc_reader_options::builder(source).use_np_dtypes(false).convert_dates_to_proleptic(
        true));
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(input, result.tbl->view());
  };
  // The compacted STRUCT also owns a STRING child whose statistics outlive encoding.
  check(cudf::slice(table_view{{dates, nested, strings}}, {rows - 1, rows})[0]);
  int32_col offsets{0, 0, rows - 1, rows};
  auto lists = cudf::make_lists_column(3,
                                       offsets.release(),
                                       dates.release(),
                                       0,
                                       cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
  check(cudf::slice(table_view{{lists->view()}}, {0, 1})[0]);
  check(cudf::slice(table_view{{lists->view()}}, {2, 3})[0]);
}

TEST_F(OrcWriterTest, LegacyCalendarIndexedRead)
{
  column_wrapper<cudf::timestamp_D, int32_t> dates{-353'920, -281'237, -141'438, -141'427, 19'849};
  table_view seed{{dates}};
  auto input = cudf::concatenate(std::vector<table_view>(129, seed));
  std::vector<char> buffer;
  cudf::io::write_orc(
    cudf::io::orc_writer_options::builder(cudf::io::sink_info{&buffer}, input->view())
      .row_index_stride(512)
      .calendar_kind(cudf::io::orc::CalendarKind::JULIAN_GREGORIAN));
  cudf::io::source_info source{cudf::host_span<std::byte const>{
    reinterpret_cast<std::byte const*>(buffer.data()), buffer.size()}};
  auto opts = cudf::io::orc_reader_options::builder(source)
                .use_np_dtypes(false)
                .convert_dates_to_proleptic(true)
                .build();
  for (bool index : {false, true}) {
    opts.enable_use_index(index);
    auto result = cudf::io::read_orc(opts);
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(input->view(), result.tbl->view());
  }
}

TEST_F(OrcWriterTest, LegacyMixedCalendarsAndChunkedRead)
{
  using calendar = cudf::io::orc::CalendarKind;
  column_wrapper<cudf::timestamp_D, int32_t> dates{-353920, -281237, -141438, -141427, 19849};
  table_view input{{dates}};
  std::vector<std::string> paths;
  for (auto kind : {calendar::JULIAN_GREGORIAN, calendar::PROLEPTIC_GREGORIAN}) {
    paths.push_back(
      temp_env->get_temp_filepath("calendar-" + std::to_string(static_cast<int>(kind))));
    cudf::io::write_orc(
      cudf::io::orc_writer_options::builder(cudf::io::sink_info{paths.back()}, input)
        .calendar_kind(kind));
  }
  auto opts = cudf::io::orc_reader_options::builder(cudf::io::source_info{paths})
                .use_np_dtypes(false)
                .convert_dates_to_proleptic(true)
                .build();
  auto expected = cudf::concatenate(std::vector<table_view>{input, input});
  cudf::io::chunked_orc_reader reader(16, 0, 1, opts);
  std::vector<std::unique_ptr<table>> chunks;
  while (reader.has_next()) {
    chunks.push_back(std::move(reader.read_chunk().tbl));
  }
  std::vector<table_view> views;
  for (auto const& chunk : chunks) {
    views.push_back(chunk->view());
  }
  auto result = cudf::concatenate(views);
  CUDF_TEST_EXPECT_TABLES_EQUIVALENT(expected->view(), result->view());
  opts.set_skip_rows(1);
  opts.set_num_rows(8);
  auto subset = cudf::io::read_orc(opts);
  CUDF_TEST_EXPECT_TABLES_EQUIVALENT(cudf::slice(expected->view(), {1, 9})[0], subset.tbl->view());
}

TEST_F(OrcWriterTest, LegacyCalendarRetryAfterInvalidChunk)
{
  column_wrapper<cudf::timestamp_D, int32_t> good{-353920};
  column_wrapper<cudf::timestamp_D, int32_t> gap{-141432};
  std::vector<char> buffer;
  cudf::io::orc_chunked_writer writer(
    cudf::io::chunked_orc_writer_options::builder(cudf::io::sink_info{&buffer})
      .calendar_kind(cudf::io::orc::CalendarKind::JULIAN_GREGORIAN));
  writer.write(table_view{{good}});
  auto const size = buffer.size();
  EXPECT_THROW(writer.write(table_view{{gap}}), cudf::logic_error);
  EXPECT_EQ(buffer.size(), size);
  writer.write(table_view{{good}});
  writer.close();
  cudf::io::source_info source{cudf::host_span<std::byte const>{
    reinterpret_cast<std::byte const*>(buffer.data()), buffer.size()}};
  auto result = cudf::io::read_orc(
    cudf::io::orc_reader_options::builder(source).use_np_dtypes(false).convert_dates_to_proleptic(
      true));
  column_wrapper<cudf::timestamp_D, int32_t> expected{-353920, -353920};
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(expected, result.tbl->view().column(0));
}

TEST_F(OrcWriterTest, LegacyCalendarWideDateDomain)
{
  column_wrapper<cudf::timestamp_D, int32_t> dates{
    INT32_MIN + 100000, -1800000000, -1000000000, -365000000, -10000000, INT32_MAX};
  std::vector<char> buffer;
  table_view input{{dates}};
  cudf::io::write_orc(cudf::io::orc_writer_options::builder(cudf::io::sink_info{&buffer}, input)
                        .calendar_kind(cudf::io::orc::CalendarKind::JULIAN_GREGORIAN));
  cudf::io::source_info source{cudf::host_span<std::byte const>{
    reinterpret_cast<std::byte const*>(buffer.data()), buffer.size()}};
  auto result = cudf::io::read_orc(
    cudf::io::orc_reader_options::builder(source).use_np_dtypes(false).convert_dates_to_proleptic(
      true));
  CUDF_TEST_EXPECT_TABLES_EQUIVALENT(input, result.tbl->view());
}

TEST_F(OrcWriterTest, CalendarRejectsUnsupportedModes)
{
  using calendar = cudf::io::orc::CalendarKind;
  cudf::io::orc_writer_options opts;
  cudf::io::chunked_orc_writer_options chunked_opts;
  for (auto kind : {calendar::UNKNOWN_CALENDAR, static_cast<calendar>(3)}) {
    EXPECT_THROW(opts.set_calendar_kind(kind), cudf::logic_error);
    EXPECT_THROW(chunked_opts.set_calendar_kind(kind), cudf::logic_error);
  }
}

TEST_F(OrcMetadataReaderTest, CalendarPresenceAndKinds)
{
  // A minimal uncompressed ORC file, expressed as wire bytes independently of libcudf's
  // serializer. The footer contains header/content lengths, an empty root STRUCT, and no rows.
  using calendar = cudf::io::orc::CalendarKind;
  for (auto kind : std::vector<std::optional<calendar>>{std::nullopt,
                                                        calendar::UNKNOWN_CALENDAR,
                                                        calendar::JULIAN_GREGORIAN,
                                                        calendar::PROLEPTIC_GREGORIAN,
                                                        static_cast<calendar>(3),
                                                        static_cast<calendar>(257),
                                                        static_cast<calendar>(258),
                                                        static_cast<calendar>(UINT32_MAX)}) {
    std::vector<char> buffer{
      'O', 'R', 'C', 0x08, 0x03, 0x10, 0x03, 0x22, 0x02, 0x08, 0x0c, 0x30, 0x00};
    if (kind) {
      buffer.push_back(0x58);  // Footer.calendar, protobuf field 11, varint
      auto value = static_cast<uint32_t>(*kind);
      while (value > 0x7f) {
        buffer.push_back(static_cast<char>((value & 0x7f) | 0x80));
        value >>= 7;
      }
      buffer.push_back(static_cast<char>(value));
    }
    auto const footer_size = static_cast<char>(buffer.size() - 3);
    buffer.insert(buffer.end(), {0x08, footer_size, 0x10, 0x00, 0x04});
    cudf::io::source_info source{cudf::host_span<std::byte const>{
      reinterpret_cast<std::byte const*>(buffer.data()), buffer.size()}};
    EXPECT_EQ(cudf::io::read_orc_metadata(source).calendar_kind(), kind);
  }
}

TEST_F(OrcWriterTest, CalendarOnEmptyInput)
{
  column_wrapper<cudf::timestamp_D, int32_t> dates{};
  for (auto kind : {cudf::io::orc::CalendarKind::PROLEPTIC_GREGORIAN,
                    cudf::io::orc::CalendarKind::JULIAN_GREGORIAN}) {
    for (bool chunked : {false, true}) {
      std::vector<char> buffer;
      table_view empty({dates});
      if (chunked) {
        cudf::io::orc_chunked_writer writer(
          cudf::io::chunked_orc_writer_options::builder(cudf::io::sink_info{&buffer})
            .calendar_kind(kind));
        writer.write(empty);
        writer.close();
      } else {
        cudf::io::write_orc(
          cudf::io::orc_writer_options::builder(cudf::io::sink_info{&buffer}, empty)
            .calendar_kind(kind));
      }
      cudf::io::source_info source{cudf::host_span<std::byte const>{
        reinterpret_cast<std::byte const*>(buffer.data()), buffer.size()}};
      auto const meta = cudf::io::read_orc_metadata(source);
      EXPECT_EQ(meta.num_rows(), 0);
      EXPECT_EQ(meta.calendar_kind(), kind);
    }
  }
}

TEST_F(OrcMetadataReaderTest, TestBasic)
{
  auto const num_rows = 1'200'000;

  auto ints   = random_values<int>(num_rows);
  auto floats = random_values<float>(num_rows);
  int32_col int_col(ints.begin(), ints.end());
  float32_col float_col(floats.begin(), floats.end());

  table_view expected({int_col, float_col});

  cudf::io::table_input_metadata expected_metadata(expected);
  expected_metadata.column_metadata[0].set_name("int_col");
  expected_metadata.column_metadata[1].set_name("float_col");

  auto filepath = temp_env->get_temp_filepath("MetadataTest.orc");
  cudf::io::orc_writer_options out_opts =
    cudf::io::orc_writer_options::builder(cudf::io::sink_info{filepath}, expected)
      .metadata(std::move(expected_metadata));
  cudf::io::write_orc(out_opts);

  auto meta = read_orc_metadata(cudf::io::source_info{filepath});
  EXPECT_EQ(meta.num_rows(), num_rows);

  EXPECT_EQ(meta.schema().root().name(), "");
  EXPECT_EQ(meta.schema().root().type_kind(), cudf::io::orc::STRUCT);
  ASSERT_EQ(meta.schema().root().num_children(), 2);

  EXPECT_EQ(meta.schema().root().child(0).name(), "int_col");
  EXPECT_EQ(meta.schema().root().child(1).name(), "float_col");
}

TEST_F(OrcMetadataReaderTest, TestNested)
{
  auto const num_rows       = 1'200'000;
  auto const lists_per_row  = 4;
  auto const num_child_rows = num_rows * lists_per_row;

  auto keys = random_values<int>(num_child_rows);
  auto vals = random_values<float>(num_child_rows);
  int32_col keys_col(keys.begin(), keys.end());
  float32_col vals_col(vals.begin(), vals.end());
  auto s_col = struct_col({keys_col, vals_col}).release();

  std::vector<int> row_offsets(num_rows + 1);
  for (int idx = 0; idx < num_rows + 1; ++idx) {
    row_offsets[idx] = idx * lists_per_row;
  }
  int32_col offsets(row_offsets.begin(), row_offsets.end());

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

  auto filepath = temp_env->get_temp_filepath("MetadataTest.orc");
  cudf::io::orc_writer_options out_opts =
    cudf::io::orc_writer_options::builder(cudf::io::sink_info{filepath}, expected)
      .metadata(std::move(expected_metadata));
  cudf::io::write_orc(out_opts);

  auto meta = read_orc_metadata(cudf::io::source_info{filepath});
  EXPECT_EQ(meta.num_rows(), num_rows);

  EXPECT_EQ(meta.schema().root().name(), "");
  EXPECT_EQ(meta.schema().root().type_kind(), cudf::io::orc::STRUCT);
  ASSERT_EQ(meta.schema().root().num_children(), 2);

  auto const& out_map_col = meta.schema().root().child(0);
  EXPECT_EQ(out_map_col.name(), "maps");
  EXPECT_EQ(out_map_col.type_kind(), cudf::io::orc::MAP);
  ASSERT_EQ(out_map_col.num_children(), 2);
  EXPECT_EQ(out_map_col.child(0).name(), "");  // keys (no name in ORC)
  EXPECT_EQ(out_map_col.child(1).name(), "");  // values (no name in ORC)

  auto const& out_list_col = meta.schema().root().child(1);
  EXPECT_EQ(out_list_col.name(), "lists");
  EXPECT_EQ(out_list_col.type_kind(), cudf::io::orc::LIST);
  ASSERT_EQ(out_list_col.num_children(), 1);

  auto const& out_list_struct_col = out_list_col.child(0);
  EXPECT_EQ(out_list_struct_col.name(), "");  // elements (no name in ORC)
  EXPECT_EQ(out_list_struct_col.type_kind(), cudf::io::orc::STRUCT);
  ASSERT_EQ(out_list_struct_col.num_children(), 2);

  auto const& out_int_col = out_list_struct_col.child(0);
  EXPECT_EQ(out_int_col.name(), "int_field");
  EXPECT_EQ(out_int_col.type_kind(), cudf::io::orc::INT);

  auto const& out_float_col = out_list_struct_col.child(1);
  EXPECT_EQ(out_float_col.name(), "float_field");
  EXPECT_EQ(out_float_col.type_kind(), cudf::io::orc::FLOAT);
}

TEST_F(OrcReaderTest, ZstdMaxCompressionRate)
{
  // Encodes as 64KB of zeros, which compresses to 18 bytes with ZSTD
  std::vector<float> const h_data(8 * 1024);
  float32_col col(h_data.begin(), h_data.end());
  table_view expected({col});

  auto filepath = temp_env->get_temp_filepath("OrcHugeCompRatio.orc");
  cudf::io::orc_writer_options out_opts =
    cudf::io::orc_writer_options::builder(cudf::io::sink_info{filepath}, expected)
      .compression(cudf::io::compression_type::ZSTD);
  cudf::io::write_orc(out_opts);

  cudf::io::orc_reader_options in_opts =
    cudf::io::orc_reader_options::builder(cudf::io::source_info{filepath}).use_index(false);
  auto result = cudf::io::read_orc(in_opts);

  CUDF_TEST_EXPECT_TABLES_EQUAL(expected, result.tbl->view());
}

TEST_F(OrcWriterTest, CompStats)
{
  auto table = create_random_fixed_table<int>(1, 100000, true);

  auto const stats = std::make_shared<cudf::io::writer_compression_statistics>();

  std::vector<char> unused_buffer;
  cudf::io::orc_writer_options opts =
    cudf::io::orc_writer_options::builder(cudf::io::sink_info{&unused_buffer}, table->view())
      .compression_statistics(stats);
  cudf::io::write_orc(opts);

  EXPECT_NE(stats->num_compressed_bytes(), 0);
  EXPECT_EQ(stats->num_failed_bytes(), 0);
  EXPECT_EQ(stats->num_skipped_bytes(), 0);
  EXPECT_FALSE(std::isnan(stats->compression_ratio()));
}

TEST_P(OrcCompressionTest, CompStats)
{
  auto const compression_type = std::get<1>(GetParam());

  auto table = create_random_fixed_table<int>(1, 55000, true);

  auto const stats = std::make_shared<cudf::io::writer_compression_statistics>();

  std::vector<char> unused_buffer;
  cudf::io::chunked_orc_writer_options opts =
    cudf::io::chunked_orc_writer_options::builder(cudf::io::sink_info{&unused_buffer})
      .compression(compression_type)
      .compression_statistics(stats);
  cudf::io::orc_chunked_writer(opts).write(*table);

  EXPECT_NE(stats->num_compressed_bytes(), 0);
  EXPECT_EQ(stats->num_failed_bytes(), 0);
  EXPECT_EQ(stats->num_skipped_bytes(), 0);
  EXPECT_FALSE(std::isnan(stats->compression_ratio()));

  auto const single_table_comp_stats = *stats;
  cudf::io::orc_chunked_writer(opts).write(*table);

  EXPECT_EQ(stats->compression_ratio(), single_table_comp_stats.compression_ratio());
  EXPECT_EQ(stats->num_compressed_bytes(), 2 * single_table_comp_stats.num_compressed_bytes());

  EXPECT_EQ(stats->num_failed_bytes(), 0);
  EXPECT_EQ(stats->num_skipped_bytes(), 0);
}

void expect_compression_stats_empty(cudf::io::writer_compression_statistics const* stats)
{
  EXPECT_EQ(stats->num_compressed_bytes(), 0);
  EXPECT_EQ(stats->num_failed_bytes(), 0);
  EXPECT_EQ(stats->num_skipped_bytes(), 0);
  EXPECT_TRUE(std::isnan(stats->compression_ratio()));
}

TEST_P(OrcCompressionTest, CompStatsEmptyTable)
{
  auto const compression_type = std::get<1>(GetParam());

  auto table_no_rows = create_random_fixed_table<int>(20, 0, false);

  auto const stats = std::make_shared<cudf::io::writer_compression_statistics>();

  std::vector<char> unused_buffer;
  cudf::io::orc_writer_options opts = cudf::io::orc_writer_options::builder(
                                        cudf::io::sink_info{&unused_buffer}, table_no_rows->view())
                                        .compression(compression_type)
                                        .compression_statistics(stats);
  cudf::io::write_orc(opts);

  expect_compression_stats_empty(stats.get());
}

TEST_P(OrcCompressionTest, ChunkedCompStatsEmptyTable)
{
  auto const compression_type = std::get<1>(GetParam());

  auto table_no_rows = create_random_fixed_table<int>(20, 0, false);

  auto const stats = std::make_shared<cudf::io::writer_compression_statistics>();

  std::vector<char> unused_buffer;
  cudf::io::chunked_orc_writer_options opts =
    cudf::io::chunked_orc_writer_options::builder(cudf::io::sink_info{&unused_buffer})
      .compression(compression_type)
      .compression_statistics(stats);
  cudf::io::orc_chunked_writer(opts).write(*table_no_rows);

  expect_compression_stats_empty(stats.get());
}

TEST_F(OrcWriterTest, EmptyRowGroup)
{
  std::vector<int> ints(10000 + 5, -1);
  auto mask = cudf::detail::make_counting_transform_iterator(0, [](auto i) { return i >= 10000; });
  int32_col col{ints.begin(), ints.end(), mask};
  table_view expected({col});

  auto filepath = temp_env->get_temp_filepath("OrcEmptyRowGroup.orc");
  cudf::io::orc_writer_options out_opts =
    cudf::io::orc_writer_options::builder(cudf::io::sink_info{filepath}, expected);
  cudf::io::write_orc(out_opts);

  cudf::io::orc_reader_options in_opts =
    cudf::io::orc_reader_options::builder(cudf::io::source_info{filepath});
  auto result = cudf::io::read_orc(in_opts);
  CUDF_TEST_EXPECT_TABLES_EQUAL(expected, result.tbl->view());
}

TEST_F(OrcReaderTest, NullDecodeSpanningRowGroups)
{
  // The reader only decodes nulls one row group per block when the row index is in use, which needs
  // more rows than the 10000-row index stride. Reading the same file with the index disabled forces
  // the whole-stripe decode instead, giving a direct comparison between the two paths.
  constexpr cudf::size_type num_rows = 75'000;

  // Mix long runs with scattered nulls so both RLE run kinds appear in the PRESENT stream and row
  // group boundaries land inside runs rather than neatly on them.
  auto const valids = cudf::detail::make_counting_transform_iterator(0, [](auto i) {
    if (i < 12'345) { return true; }
    if (i < 12'400) { return false; }
    return (i % 7) != 0;
  });

  auto const ints = cuda::counting_iterator<int32_t>{0};
  int32_col int_column{ints, ints + num_rows, valids};

  std::vector<std::string> strings(num_rows);
  std::generate(strings.begin(), strings.end(), [i = 0]() mutable {
    return "value_" + std::to_string(i++ % 1000);
  });
  str_col string_column{strings.begin(), strings.end(), valids};

  table_view expected({int_column, string_column});

  auto filepath = temp_env->get_temp_filepath("OrcNullDecodeRowGroups.orc");
  cudf::io::write_orc(
    cudf::io::orc_writer_options::builder(cudf::io::sink_info{filepath}, expected).build());

  auto const indexed =
    cudf::io::read_orc(cudf::io::orc_reader_options::builder(cudf::io::source_info{filepath}));
  auto const unindexed = cudf::io::read_orc(
    cudf::io::orc_reader_options::builder(cudf::io::source_info{filepath}).use_index(false));

  CUDF_TEST_EXPECT_TABLES_EQUAL(expected, indexed.tbl->view());
  CUDF_TEST_EXPECT_TABLES_EQUAL(indexed.tbl->view(), unindexed.tbl->view());
}

TEST_F(OrcWriterTest, NoNullsAsNonNullable)
{
  auto valids = cudf::test::iterators::no_nulls();
  column_wrapper<int32_t> col{{1, 2, 3}, valids};
  table_view expected({col});

  cudf::io::table_input_metadata expected_metadata(expected);
  expected_metadata.column_metadata[0].set_nullability(false);

  auto filepath = temp_env->get_temp_filepath("NonNullable.orc");
  cudf::io::orc_writer_options out_opts =
    cudf::io::orc_writer_options::builder(cudf::io::sink_info{filepath}, expected)
      .metadata(std::move(expected_metadata));
  // Writer should be able to write a column without nulls as non-nullable
  EXPECT_NO_THROW(cudf::io::write_orc(out_opts));
}

TEST_F(OrcWriterTest, SlicedStringColumn)
{
  for (bool const repetitive : {false, true}) {
    std::vector<std::string> values;
    std::vector<uint8_t> valid;
    for (int i = 0; i < 4096; ++i) {
      auto const row    = repetitive ? i % 43 : i;
      auto const length = (row * 13) % 513;
      std::string value = std::to_string(row);
      value.resize(length, static_cast<char>('a' + row % 26));
      values.push_back(value);
      valid.push_back(i % 13 != 0);
    }
    str_col column(values.begin(), values.end(), valid.begin());
    cudf::column_view const view = column;
    auto const expected          = cudf::slice(table_view({view}), {2, view.size() - 1}).front();
    for (auto const compression :
         {cudf::io::compression_type::NONE, cudf::io::compression_type::SNAPPY}) {
      auto const file = temp_env->get_temp_filepath("SlicedTable.orc");
      cudf::io::write_orc(cudf::io::orc_writer_options::builder(cudf::io::sink_info{file}, expected)
                            .compression(compression));
      auto const output =
        cudf::io::read_orc(cudf::io::orc_reader_options::builder(cudf::io::source_info{file}));
      CUDF_TEST_EXPECT_TABLES_EQUAL(expected, output.tbl->view());
    }
  }
}

TEST_F(OrcWriterTest, EmptyChildStringColumn)
{
  list_col<cudf::string_view> col{{}, {}};
  table_view expected({col});

  auto filepath = temp_env->get_temp_filepath("OrcEmptyChildStringColumn.orc");
  cudf::io::orc_writer_options out_opts =
    cudf::io::orc_writer_options::builder(cudf::io::sink_info{filepath}, expected);
  cudf::io::write_orc(out_opts);

  cudf::io::orc_reader_options in_opts =
    cudf::io::orc_reader_options::builder(cudf::io::source_info{filepath}).use_index(false);
  auto result = cudf::io::read_orc(in_opts);

  CUDF_TEST_EXPECT_TABLES_EQUAL(expected, result.tbl->view());
}

template <typename T>
void check_all_null_stats(cudf::io::column_statistics const& stats)
{
  EXPECT_EQ(stats.number_of_values, 0);
  EXPECT_TRUE(stats.has_null);

  auto const ts = std::get<T>(stats.type_specific_stats);
  EXPECT_FALSE(ts.minimum.has_value());
  EXPECT_FALSE(ts.maximum.has_value());
  EXPECT_TRUE(ts.sum.has_value());
  EXPECT_EQ(*ts.sum, 0);
}

TEST_F(OrcStatisticsTest, AllNulls)
{
  float64_col double_col({0., 0., 0.}, cudf::test::iterators::all_nulls());
  int32_col int_col({0, 0, 0}, cudf::test::iterators::all_nulls());
  str_col string_col({"", "", ""}, cudf::test::iterators::all_nulls());

  cudf::table_view expected({int_col, double_col, string_col});

  std::vector<char> out_buffer;
  cudf::io::orc_writer_options out_opts =
    cudf::io::orc_writer_options::builder(cudf::io::sink_info{&out_buffer}, expected);
  cudf::io::write_orc(out_opts);

  auto const stats =
    cudf::io::read_parsed_orc_statistics(cudf::io::source_info{cudf::host_span<std::byte const>{
      reinterpret_cast<std::byte const*>(out_buffer.data()), out_buffer.size()}});

  check_all_null_stats<cudf::io::integer_statistics>(stats.file_stats[1]);
  check_all_null_stats<cudf::io::double_statistics>(stats.file_stats[2]);
  check_all_null_stats<cudf::io::string_statistics>(stats.file_stats[3]);
}

namespace {

// The only stripe of an uncompressed ORC file
struct orc_stripe {
  cudf::io::orc::detail::StripeInformation info;
  cudf::io::orc::detail::StripeFooter footer;

  [[nodiscard]] size_t footer_offset() const
  {
    return info.offset + info.indexLength + info.dataLength;
  }

  // Returns the file offset and length of the given stream
  [[nodiscard]] std::pair<size_t, size_t> find_stream(cudf::io::orc::StreamKind kind,
                                                      uint32_t column_id) const
  {
    // Streams are laid out in the order the stripe footer lists them
    auto const& streams = footer.streams;
    auto const stream   = std::ranges::find_if(
      streams, [&](auto const& s) { return s.kind == kind and s.column_id == column_id; });
    CUDF_EXPECTS(stream != streams.end(), "Stream not found");
    auto const preceding = std::ranges::subrange(streams.begin(), stream) |
                           std::views::transform(&cudf::io::orc::detail::Stream::length);
    return {info.offset + std::accumulate(preceding.begin(), preceding.end(), uint64_t{0}),
            stream->length};
  }
};

std::vector<orc_stripe> read_orc_stripes(std::vector<char> const& file)
{
  using namespace cudf::io::orc::detail;
  auto const data    = reinterpret_cast<uint8_t const*>(file.data());
  auto const ps_len  = data[file.size() - 1];
  auto const ps_data = data + file.size() - 1 - ps_len;
  PostScript ps;
  protobuf_reader(ps_data, ps_len).read(ps);
  CUDF_EXPECTS(ps.compression == cudf::io::orc::NONE, "File must be uncompressed");
  Footer footer;
  protobuf_reader(ps_data - ps.footerLength, ps.footerLength).read(footer);
  std::vector<orc_stripe> stripes;
  stripes.reserve(footer.stripes.size());
  for (auto const& info : footer.stripes) {
    orc_stripe stripe{info, {}};
    protobuf_reader(data + stripe.footer_offset(), stripe.info.footerLength).read(stripe.footer);
    stripes.push_back(std::move(stripe));
  }
  return stripes;
}

orc_stripe read_only_stripe(std::vector<char> const& file)
{
  auto stripes = read_orc_stripes(file);
  CUDF_EXPECTS(stripes.size() == 1, "File must have a single stripe");
  return std::move(stripes.front());
}

struct double_stats_summary {
  std::optional<uint64_t> number_of_values;
  std::optional<bool> has_null;
  std::optional<double> minimum;
  std::optional<double> maximum;
  std::optional<double> sum;
};

double_stats_summary summarize(cudf::io::column_statistics const& cs)
{
  auto const& s = std::get<cudf::io::double_statistics>(cs.type_specific_stats);
  return {cs.number_of_values, cs.has_null, s.minimum, s.maximum, s.sum};
}

struct row_index_double_stats : double_stats_summary {
  bool statistics_empty = true;
};

// Reads the row index statistics of a double column in the given stripe of an uncompressed file
std::vector<row_index_double_stats> read_row_index_double_stats(std::vector<char> const& file,
                                                                uint32_t const stripe_idx,
                                                                uint32_t const column_id)
{
  using namespace cudf::io::orc::detail;
  auto const stripes = read_orc_stripes(file);
  CUDF_EXPECTS(stripe_idx < stripes.size(), "Stripe index out of range");
  auto const [offset, length] =
    stripes[stripe_idx].find_stream(cudf::io::orc::ROW_INDEX, column_id);
  auto const stream_data = reinterpret_cast<uint8_t const*>(file.data()) + offset;
  auto const stream_end  = stream_data + length;

  auto read_varint = [](uint8_t const*& cur, uint8_t const* end) {
    uint64_t value = 0;
    for (int shift = 0; cur < end; shift += 7) {
      auto const byte = *cur++;
      value |= static_cast<uint64_t>(byte & 0x7f) << shift;
      if ((byte & 0x80) == 0) { break; }
    }
    CUDF_EXPECTS(cur <= end, "Truncated varint in row index");
    return value;
  };

  std::vector<row_index_double_stats> result;
  // RowIndex { repeated RowIndexEntry entry = 1; }
  // RowIndexEntry { repeated uint64 positions = 1 [packed]; ColumnStatistics statistics = 2; }
  for (auto cur = stream_data; cur < stream_end;) {
    auto const key = read_varint(cur, stream_end);
    CUDF_EXPECTS((key >> 3) == 1 and (key & 0x7) == 2, "Unexpected row index field");
    auto const entry_len = read_varint(cur, stream_end);
    auto const entry_end = cur + entry_len;
    auto entry           = cur;
    cur                  = entry_end;

    row_index_double_stats stats;
    while (entry < entry_end) {
      auto const field_key = read_varint(entry, entry_end);
      auto const field_num = field_key >> 3;
      auto const wire_type = field_key & 0x7;
      if (wire_type == 2) {
        auto const field_len  = read_varint(entry, entry_end);
        auto const field_data = entry;
        entry += field_len;
        if (field_num == 2) {
          stats.statistics_empty = (field_len == 0);
          cudf::io::orc::detail::column_statistics col_stats;
          cudf::io::orc::detail::protobuf_reader(field_data, field_len).read(col_stats);
          stats.number_of_values = col_stats.number_of_values;
          stats.has_null         = col_stats.has_null;
          if (col_stats.double_stats) {
            stats.minimum = col_stats.double_stats->minimum;
            stats.maximum = col_stats.double_stats->maximum;
            stats.sum     = col_stats.double_stats->sum;
          }
        }
      } else if (wire_type == 0) {
        static_cast<void>(read_varint(entry, entry_end));
      } else if (wire_type == 1) {
        entry += 8;
      } else if (wire_type == 5) {
        entry += 4;
      } else {
        CUDF_FAIL("Unsupported protobuf wire type in row index");
      }
    }
    result.push_back(std::move(stats));
  }
  return result;
}

cudf::io::parsed_orc_statistics parse_orc_stats(std::vector<char> const& buffer)
{
  return cudf::io::read_parsed_orc_statistics(
    cudf::io::source_info{cudf::host_span<std::byte const>{
      reinterpret_cast<std::byte const*>(buffer.data()), buffer.size()}});
}

}  // namespace

TEST_F(OrcStatisticsTest, RowGroupNaN)
{
  auto constexpr stride = 512;
  auto constexpr nan    = std::numeric_limits<double>::quiet_NaN();
  // Row groups: no NaN, half NaN, all NaN
  auto const values = cudf::detail::make_counting_transform_iterator(0, [](auto i) {
    if (i < stride) { return static_cast<double>(i); }
    if (i < 2 * stride) { return i % 2 == 0 ? nan : -static_cast<double>(i); }
    return nan;
  });
  float64_col col(values, values + 3 * stride);
  table_view const tbl({col});

  std::vector<char> out_buffer;
  cudf::io::write_orc(cudf::io::orc_writer_options::builder(cudf::io::sink_info{&out_buffer}, tbl)
                        .compression(cudf::io::compression_type::NONE)
                        .row_index_stride(stride));

  auto const row_groups = read_row_index_double_stats(out_buffer, 0, 1);
  ASSERT_EQ(row_groups.size(), 3ul);
  ASSERT_TRUE(row_groups[0].minimum.has_value());
  ASSERT_TRUE(row_groups[0].maximum.has_value());
  EXPECT_EQ(*row_groups[0].minimum, 0.);
  EXPECT_EQ(*row_groups[0].maximum, stride - 1.);
  ASSERT_TRUE(row_groups[1].minimum.has_value());
  ASSERT_TRUE(row_groups[1].maximum.has_value());
  EXPECT_EQ(*row_groups[1].minimum, -(2 * stride - 1.));
  EXPECT_EQ(*row_groups[1].maximum, -(stride + 1.));
  // All-NaN row group publishes NaN bounds like Apache ORC writers
  ASSERT_TRUE(row_groups[2].minimum.has_value());
  ASSERT_TRUE(row_groups[2].maximum.has_value());
  EXPECT_TRUE(std::isnan(*row_groups[2].minimum));
  EXPECT_TRUE(std::isnan(*row_groups[2].maximum));
}

TEST_F(OrcStatisticsTest, NaNStatisticsRowGroupStripeFile)
{
  // Three row groups (stride 512): finite, mixed NaN + finite ([1, NaN, 3] at the start), and
  // all NaN. Every level must carry the NaN signal (sum == NaN); an all-NaN group publishes
  // NaN bounds like Apache ORC writers, and a mixed group keeps the finite extrema plus a NaN
  // sum.
  auto constexpr stride = 512;
  auto const nan        = std::numeric_limits<double>::quiet_NaN();
  auto const nan_f      = std::numeric_limits<float>::quiet_NaN();
  auto const num_rows   = 3 * stride;

  std::vector<double> dvals(num_rows);
  std::vector<float> fvals(num_rows);
  for (int i = 0; i < num_rows; ++i) {
    if (i < stride) {
      dvals[i] = static_cast<double>(i);
      fvals[i] = static_cast<float>(i);
    } else if (i < 2 * stride) {
      auto const j = i - stride;
      dvals[i]     = (j == 0) ? 1.0 : (j == 1) ? nan : (j == 2) ? 3.0 : nan;
      fvals[i]     = (j == 0) ? 1.0f : (j == 1) ? nan_f : (j == 2) ? 3.0f : nan_f;
    } else {
      dvals[i] = nan;
      fvals[i] = nan_f;
    }
  }
  float64_col dcol(dvals.begin(), dvals.end());
  float32_col fcol(fvals.begin(), fvals.end());
  std::vector<double> all_nan_vals(num_rows, nan);
  float64_col all_nan_col(all_nan_vals.begin(), all_nan_vals.end());
  table_view const expected({static_cast<cudf::column_view>(dcol),
                             static_cast<cudf::column_view>(fcol),
                             static_cast<cudf::column_view>(all_nan_col)});

  std::vector<char> out_buffer;
  cudf::io::write_orc(
    cudf::io::orc_writer_options::builder(cudf::io::sink_info{&out_buffer}, expected)
      .compression(cudf::io::compression_type::NONE)
      .row_index_stride(stride));

  auto const stats = parse_orc_stats(out_buffer);
  ASSERT_EQ(stats.stripes_stats.size(), 1u);

  auto check_summary = [](double_stats_summary const& s) {
    ASSERT_TRUE(s.minimum.has_value());
    ASSERT_TRUE(s.maximum.has_value());
    EXPECT_EQ(*s.minimum, 0.0);
    EXPECT_EQ(*s.maximum, 511.0);
    ASSERT_TRUE(s.sum.has_value());
    EXPECT_TRUE(std::isnan(*s.sum));
    ASSERT_TRUE(s.number_of_values.has_value());
    EXPECT_EQ(*s.number_of_values, 3ul * 512ul);
  };
  // File level and stripe level for both float and double
  check_summary(summarize(stats.file_stats[1]));
  check_summary(summarize(stats.file_stats[2]));
  check_summary(summarize(stats.stripes_stats[0][1]));
  check_summary(summarize(stats.stripes_stats[0][2]));

  // All-NaN column: file and stripe levels must emit NaN bounds and NaN sum
  auto check_all_nan = [](double_stats_summary const& s) {
    ASSERT_TRUE(s.minimum.has_value());
    ASSERT_TRUE(s.maximum.has_value());
    EXPECT_TRUE(std::isnan(*s.minimum));
    EXPECT_TRUE(std::isnan(*s.maximum));
    ASSERT_TRUE(s.sum.has_value());
    EXPECT_TRUE(std::isnan(*s.sum));
    ASSERT_TRUE(s.number_of_values.has_value());
    EXPECT_EQ(*s.number_of_values, 3ul * 512ul);
  };
  check_all_nan(summarize(stats.file_stats[3]));
  check_all_nan(summarize(stats.stripes_stats[0][3]));

  for (uint32_t col_id : {1u, 2u}) {
    auto const entries = read_row_index_double_stats(out_buffer, 0, col_id);
    ASSERT_EQ(entries.size(), 3ul);

    // Row group 0: only finite values -> finite sum, no NaN signal
    auto const& s0 = entries[0];
    ASSERT_TRUE(s0.minimum.has_value());
    ASSERT_TRUE(s0.maximum.has_value());
    EXPECT_EQ(*s0.minimum, 0.0);
    EXPECT_EQ(*s0.maximum, 511.0);
    ASSERT_TRUE(s0.sum.has_value());
    EXPECT_DOUBLE_EQ(*s0.sum, 512.0 * 511.0 / 2.0);

    // Row group 1: mixed [1, NaN, 3] -> finite bounds and NaN sum
    auto const& s1 = entries[1];
    ASSERT_TRUE(s1.minimum.has_value());
    ASSERT_TRUE(s1.maximum.has_value());
    EXPECT_EQ(*s1.minimum, 1.0);
    EXPECT_EQ(*s1.maximum, 3.0);
    ASSERT_TRUE(s1.sum.has_value());
    EXPECT_TRUE(std::isnan(*s1.sum));

    // Row group 2: all NaN -> NaN bounds and NaN sum (matches Apache ORC writers)
    auto const& s2 = entries[2];
    ASSERT_TRUE(s2.minimum.has_value());
    ASSERT_TRUE(s2.maximum.has_value());
    EXPECT_TRUE(std::isnan(*s2.minimum));
    EXPECT_TRUE(std::isnan(*s2.maximum));
    ASSERT_TRUE(s2.sum.has_value());
    EXPECT_TRUE(std::isnan(*s2.sum));
    ASSERT_TRUE(s2.number_of_values.has_value());
    EXPECT_EQ(*s2.number_of_values, 512ul);
  }
}

TEST_F(OrcStatisticsTest, NaNStatisticsMergedAcrossStripesAndChunks)
{
  auto constexpr num_rows = 512;
  auto const nan          = std::numeric_limits<double>::quiet_NaN();
  auto const finite_sum   = 512.0 * 513.0 / 2.0;  // 1..512

  std::vector<double> finite(num_rows);
  std::iota(finite.begin(), finite.end(), 1.0);
  std::vector<double> with_nan(num_rows, nan);
  with_nan[0] = 1.0;
  with_nan[1] = nan;
  with_nan[2] = 3.0;

  auto check_stats = [&](cudf::io::parsed_orc_statistics const& stats) {
    ASSERT_EQ(stats.stripes_stats.size(), 2u);

    auto const& stripe0 = summarize(stats.stripes_stats[0][1]);
    ASSERT_TRUE(stripe0.minimum.has_value());
    ASSERT_TRUE(stripe0.maximum.has_value());
    EXPECT_EQ(*stripe0.minimum, 1.0);
    EXPECT_EQ(*stripe0.maximum, 512.0);
    ASSERT_TRUE(stripe0.sum.has_value());
    EXPECT_DOUBLE_EQ(*stripe0.sum, finite_sum);

    auto const& stripe1 = summarize(stats.stripes_stats[1][1]);
    ASSERT_TRUE(stripe1.minimum.has_value());
    ASSERT_TRUE(stripe1.maximum.has_value());
    EXPECT_EQ(*stripe1.minimum, 1.0);
    EXPECT_EQ(*stripe1.maximum, 3.0);
    ASSERT_TRUE(stripe1.sum.has_value());
    EXPECT_TRUE(std::isnan(*stripe1.sum));

    auto const& file_stats = summarize(stats.file_stats[1]);
    ASSERT_TRUE(file_stats.minimum.has_value());
    ASSERT_TRUE(file_stats.maximum.has_value());
    EXPECT_EQ(*file_stats.minimum, 1.0);
    EXPECT_EQ(*file_stats.maximum, 512.0);
    ASSERT_TRUE(file_stats.sum.has_value());
    EXPECT_TRUE(std::isnan(*file_stats.sum));
  };

  // 1) A single write spanning two stripes: stripe 0 finite, stripe 1 contains NaN.
  //    The file-level merge must keep the NaN signal from stripe 1.
  std::vector<double> all;
  all.reserve(2 * num_rows);
  all.insert(all.end(), finite.begin(), finite.end());
  all.insert(all.end(), with_nan.begin(), with_nan.end());
  float64_col multi_col(all.begin(), all.end());
  std::vector<char> multi_buffer;
  cudf::io::write_orc(cudf::io::orc_writer_options::builder(
                        cudf::io::sink_info{&multi_buffer},
                        cudf::table_view{{static_cast<cudf::column_view>(multi_col)}})
                        .compression(cudf::io::compression_type::NONE)
                        .stripe_size_rows(num_rows));
  check_stats(parse_orc_stats(multi_buffer));

  // 2) Chunked writer: two half-full stripes (stripe_size_rows=1000; write 512 finite rows
  //    then 488 rows containing NaN). The persisted stripe statistics must merge across
  //    write() calls into a NaN-bearing file-level sum.
  auto constexpr nan_chunk_rows = 488;
  std::vector<double> nan_chunk(with_nan.begin(), with_nan.begin() + nan_chunk_rows);
  float64_col finite_col(finite.begin(), finite.end());
  float64_col nan_col(nan_chunk.begin(), nan_chunk.end());
  std::vector<char> chunked_buffer;
  cudf::io::chunked_orc_writer_options chunked_opts =
    cudf::io::chunked_orc_writer_options::builder(cudf::io::sink_info{&chunked_buffer})
      .compression(cudf::io::compression_type::NONE)
      .stripe_size_rows(1000);
  cudf::io::orc_chunked_writer(chunked_opts)
    .write(cudf::table_view{{static_cast<cudf::column_view>(finite_col)}})
    .write(cudf::table_view{{static_cast<cudf::column_view>(nan_col)}})
    .close();
  check_stats(parse_orc_stats(chunked_buffer));
}

TEST_F(OrcStatisticsTest, FloatingPointStatisticsLevels)
{
  // Three stripes/row groups (stride 512) covering floating point edge cases at file, stripe
  // and row-group levels:
  //   1: +Inf only            2: -Inf only            3: all NaN (double)
  //   4: all NULL             5: mixed +/-Inf/NaN/0   6: all NaN (float)
  //   7: NaN + Inf only       8: NaN + null           9: DBL_MAX overflow + NaN
  //  10: +/-Inf mixed (no NaN)
  auto constexpr stride = 512;
  auto const num_rows   = 3 * stride;
  auto const inf        = std::numeric_limits<double>::infinity();
  auto const nan        = std::numeric_limits<double>::quiet_NaN();
  auto const nan_f      = std::numeric_limits<float>::quiet_NaN();
  auto const dmax       = std::numeric_limits<double>::max();

  std::vector<double> pos_inf_vals(num_rows, inf);
  std::vector<double> neg_inf_vals(num_rows, -inf);
  std::vector<double> all_nan_vals(num_rows, nan);
  std::vector<double> null_vals(num_rows, 1.0);
  std::vector<double> mixed_vals(num_rows);
  std::vector<float> all_nan_f_vals(num_rows, nan_f);
  std::vector<double> nan_plus_inf(num_rows);
  std::vector<double> nan_plus_null(num_rows, nan);
  std::vector<double> overflow_nan(num_rows);
  std::vector<double> pos_neg_inf(num_rows);
  for (int i = 0; i < num_rows; ++i) {
    switch (i % 5) {
      case 0: mixed_vals[i] = 5.0; break;
      case 1: mixed_vals[i] = inf; break;
      case 2: mixed_vals[i] = -inf; break;
      case 3: mixed_vals[i] = 0.0; break;
      default: mixed_vals[i] = nan; break;
    }
    nan_plus_inf[i] = (i % 2 == 0) ? nan : inf;
    pos_neg_inf[i]  = (i % 2 == 0) ? inf : -inf;
    overflow_nan[i] = (i % 3 == 2) ? nan : dmax;
  }
  auto const valid_even =
    cudf::detail::make_counting_transform_iterator(0, [](auto i) { return i % 2 == 0; });

  float64_col pos_inf_col(pos_inf_vals.begin(), pos_inf_vals.end());
  float64_col neg_inf_col(neg_inf_vals.begin(), neg_inf_vals.end());
  float64_col all_nan_col(all_nan_vals.begin(), all_nan_vals.end());
  float64_col null_col(null_vals.begin(), null_vals.end(), cudf::test::iterators::all_nulls());
  float64_col mixed_col(mixed_vals.begin(), mixed_vals.end());
  float32_col all_nan_f_col(all_nan_f_vals.begin(), all_nan_f_vals.end());
  float64_col nan_plus_inf_col(nan_plus_inf.begin(), nan_plus_inf.end());
  float64_col nan_plus_null_col(nan_plus_null.begin(), nan_plus_null.end(), valid_even);
  float64_col overflow_nan_col(overflow_nan.begin(), overflow_nan.end());
  float64_col pos_neg_inf_col(pos_neg_inf.begin(), pos_neg_inf.end());
  table_view const expected({static_cast<cudf::column_view>(pos_inf_col),
                             static_cast<cudf::column_view>(neg_inf_col),
                             static_cast<cudf::column_view>(all_nan_col),
                             static_cast<cudf::column_view>(null_col),
                             static_cast<cudf::column_view>(mixed_col),
                             static_cast<cudf::column_view>(all_nan_f_col),
                             static_cast<cudf::column_view>(nan_plus_inf_col),
                             static_cast<cudf::column_view>(nan_plus_null_col),
                             static_cast<cudf::column_view>(overflow_nan_col),
                             static_cast<cudf::column_view>(pos_neg_inf_col)});

  std::vector<char> out_buffer;
  cudf::io::write_orc(
    cudf::io::orc_writer_options::builder(cudf::io::sink_info{&out_buffer}, expected)
      .compression(cudf::io::compression_type::NONE)
      .row_index_stride(stride)
      .stripe_size_rows(stride));

  auto const stats = parse_orc_stats(out_buffer);
  ASSERT_EQ(stats.stripes_stats.size(), 3u);
  ASSERT_EQ(read_orc_stripes(out_buffer).size(), 3ul);

  auto check_levels = [&](uint32_t col_id, auto validate) {
    validate(summarize(stats.file_stats[col_id]), static_cast<uint64_t>(num_rows));
    for (std::size_t stripe = 0; stripe < 3; ++stripe) {
      validate(summarize(stats.stripes_stats[stripe][col_id]), static_cast<uint64_t>(stride));
      auto const entries = read_row_index_double_stats(out_buffer, stripe, col_id);
      ASSERT_EQ(entries.size(), 1ul);
      validate(entries[0], static_cast<uint64_t>(stride));
    }
  };

  auto check_infinity = [](double_stats_summary const& cs, uint64_t count, double expected) {
    ASSERT_TRUE(cs.number_of_values.has_value());
    EXPECT_EQ(*cs.number_of_values, count);
    ASSERT_TRUE(cs.minimum.has_value());
    ASSERT_TRUE(cs.maximum.has_value());
    EXPECT_EQ(*cs.minimum, expected);
    EXPECT_EQ(*cs.maximum, expected);
    ASSERT_TRUE(cs.sum.has_value());
    EXPECT_EQ(*cs.sum, expected);
  };
  check_levels(
    1, [&](double_stats_summary const& cs, uint64_t count) { check_infinity(cs, count, inf); });
  check_levels(
    2, [&](double_stats_summary const& cs, uint64_t count) { check_infinity(cs, count, -inf); });

  auto check_nan_bounds = [](double_stats_summary const& cs, uint64_t count) {
    ASSERT_TRUE(cs.number_of_values.has_value());
    EXPECT_EQ(*cs.number_of_values, count);
    ASSERT_TRUE(cs.minimum.has_value());
    ASSERT_TRUE(cs.maximum.has_value());
    EXPECT_TRUE(std::isnan(*cs.minimum));
    EXPECT_TRUE(std::isnan(*cs.maximum));
    ASSERT_TRUE(cs.sum.has_value());
    EXPECT_TRUE(std::isnan(*cs.sum));
  };
  check_levels(3, check_nan_bounds);
  check_levels(6, check_nan_bounds);

  check_levels(4, [](double_stats_summary const& cs, uint64_t) {
    ASSERT_TRUE(cs.number_of_values.has_value());
    EXPECT_EQ(*cs.number_of_values, 0ul);
    ASSERT_TRUE(cs.has_null.has_value());
    EXPECT_TRUE(*cs.has_null);
    EXPECT_FALSE(cs.minimum.has_value());
    EXPECT_FALSE(cs.maximum.has_value());
    ASSERT_TRUE(cs.sum.has_value());
    EXPECT_EQ(*cs.sum, 0.0);
  });

  check_levels(5, [](double_stats_summary const& cs, uint64_t count) {
    ASSERT_TRUE(cs.number_of_values.has_value());
    EXPECT_EQ(*cs.number_of_values, count);
    ASSERT_TRUE(cs.minimum.has_value());
    ASSERT_TRUE(cs.maximum.has_value());
    EXPECT_EQ(*cs.minimum, -std::numeric_limits<double>::infinity());
    EXPECT_EQ(*cs.maximum, std::numeric_limits<double>::infinity());
    ASSERT_TRUE(cs.sum.has_value());
    EXPECT_TRUE(std::isnan(*cs.sum));
  });

  check_levels(7, [&](double_stats_summary const& cs, uint64_t count) {
    ASSERT_TRUE(cs.number_of_values.has_value());
    EXPECT_EQ(*cs.number_of_values, count);
    ASSERT_TRUE(cs.minimum.has_value());
    ASSERT_TRUE(cs.maximum.has_value());
    EXPECT_EQ(*cs.minimum, inf);
    EXPECT_EQ(*cs.maximum, inf);
    ASSERT_TRUE(cs.sum.has_value());
    EXPECT_TRUE(std::isnan(*cs.sum));
  });

  check_levels(8, [&](double_stats_summary const& cs, uint64_t count) {
    ASSERT_TRUE(cs.has_null.has_value());
    EXPECT_TRUE(*cs.has_null);
    check_nan_bounds(cs, count / 2);
  });

  check_levels(9, [&](double_stats_summary const& cs, uint64_t count) {
    ASSERT_TRUE(cs.number_of_values.has_value());
    EXPECT_EQ(*cs.number_of_values, count);
    ASSERT_TRUE(cs.minimum.has_value());
    ASSERT_TRUE(cs.maximum.has_value());
    EXPECT_EQ(*cs.minimum, dmax);
    EXPECT_EQ(*cs.maximum, dmax);
    ASSERT_TRUE(cs.sum.has_value());
    EXPECT_TRUE(std::isnan(*cs.sum));
  });

  // +/-Inf mixed without NaN: min=-Inf, max=+Inf, and the IEEE NaN sum is still published
  check_levels(10, [](double_stats_summary const& cs, uint64_t count) {
    ASSERT_TRUE(cs.number_of_values.has_value());
    EXPECT_EQ(*cs.number_of_values, count);
    ASSERT_TRUE(cs.minimum.has_value());
    ASSERT_TRUE(cs.maximum.has_value());
    EXPECT_EQ(*cs.minimum, -std::numeric_limits<double>::infinity());
    EXPECT_EQ(*cs.maximum, std::numeric_limits<double>::infinity());
    ASSERT_TRUE(cs.sum.has_value());
    EXPECT_TRUE(std::isnan(*cs.sum));
  });
}

TEST_F(OrcStatisticsTest, InfinitySumGroupingInvariant)
{
  // +Inf and -Inf blocks in separate or identical row groups must produce the same file-level
  // and stripe-level statistics: min=-Inf, max=+Inf and the IEEE NaN sum.
  auto constexpr stride = 512;
  auto const inf        = std::numeric_limits<double>::infinity();
  std::vector<double> vals(2 * stride, inf);
  std::fill(vals.begin() + stride, vals.end(), -inf);
  float64_col col(vals.begin(), vals.end());
  table_view const expected({static_cast<cudf::column_view>(col)});

  for (auto const rowgroup_size : {stride, 2 * stride}) {
    std::vector<char> out_buffer;
    cudf::io::write_orc(
      cudf::io::orc_writer_options::builder(cudf::io::sink_info{&out_buffer}, expected)
        .compression(cudf::io::compression_type::NONE)
        .row_index_stride(rowgroup_size));

    auto const stats = parse_orc_stats(out_buffer);
    ASSERT_EQ(stats.stripes_stats.size(), 1u);

    auto const check = [&](double_stats_summary const& s) {
      ASSERT_TRUE(s.minimum.has_value()) << "rowgroup_size=" << rowgroup_size;
      ASSERT_TRUE(s.maximum.has_value()) << "rowgroup_size=" << rowgroup_size;
      EXPECT_EQ(*s.minimum, -inf);
      EXPECT_EQ(*s.maximum, inf);
      ASSERT_TRUE(s.sum.has_value()) << "rowgroup_size=" << rowgroup_size;
      EXPECT_TRUE(std::isnan(*s.sum)) << "rowgroup_size=" << rowgroup_size;
    };
    check(summarize(stats.file_stats[1]));
    check(summarize(stats.stripes_stats[0][1]));
  }
}

TEST_F(OrcStatisticsTest, StatisticsFreqStripeNaN)
{
  auto const nan = std::numeric_limits<double>::quiet_NaN();
  int32_col col{1, 2, 3, 4, 5};
  float64_col nan_col{{1.0, nan, 3.0, 4.0, 5.0}};
  table_view const expected(
    {static_cast<cudf::column_view>(col), static_cast<cudf::column_view>(nan_col)});

  std::vector<char> out_buffer;
  cudf::io::write_orc(
    cudf::io::orc_writer_options::builder(cudf::io::sink_info{&out_buffer}, expected)
      .compression(cudf::io::compression_type::NONE)
      .enable_statistics(cudf::io::ORC_STATISTICS_STRIPE));

  // Stripe granularity: no per-row-group statistics in the row index
  for (uint32_t col_id : {1u, 2u}) {
    auto const entries = read_row_index_double_stats(out_buffer, 0, col_id);
    ASSERT_EQ(entries.size(), 1ul);
    EXPECT_TRUE(entries[0].statistics_empty);
  }

  auto const stats = parse_orc_stats(out_buffer);
  ASSERT_EQ(stats.stripes_stats.size(), 1u);
  ASSERT_TRUE(stats.stripes_stats[0][1].number_of_values.has_value());
  EXPECT_EQ(*stats.stripes_stats[0][1].number_of_values, 5ul);
  auto const& int_stats =
    std::get<cudf::io::integer_statistics>(stats.stripes_stats[0][1].type_specific_stats);
  ASSERT_TRUE(int_stats.minimum.has_value());
  ASSERT_TRUE(int_stats.maximum.has_value());
  EXPECT_EQ(*int_stats.minimum, 1);
  EXPECT_EQ(*int_stats.maximum, 5);

  // NaN signal must still reach stripe and file statistics without row-group blobs
  auto const& stripe_double = summarize(stats.stripes_stats[0][2]);
  ASSERT_TRUE(stripe_double.minimum.has_value());
  ASSERT_TRUE(stripe_double.maximum.has_value());
  EXPECT_EQ(*stripe_double.minimum, 1.0);
  EXPECT_EQ(*stripe_double.maximum, 5.0);
  ASSERT_TRUE(stripe_double.sum.has_value());
  EXPECT_TRUE(std::isnan(*stripe_double.sum));

  auto const& file_double = summarize(stats.file_stats[2]);
  ASSERT_TRUE(file_double.minimum.has_value());
  ASSERT_TRUE(file_double.maximum.has_value());
  EXPECT_EQ(*file_double.minimum, 1.0);
  EXPECT_EQ(*file_double.maximum, 5.0);
  ASSERT_TRUE(file_double.sum.has_value());
  EXPECT_TRUE(std::isnan(*file_double.sum));
}

TEST_F(OrcStatisticsTest, StatisticsFreqColumnNaN)
{
  // Coarser (no row-group statistics blob) granularity: the NaN signal computed on device must
  // still reach the file-level footer statistics.
  auto const nan = std::numeric_limits<double>::quiet_NaN();
  float64_col nan_col{{1.0, nan, 3.0, 4.0, 5.0}};
  table_view const expected({static_cast<cudf::column_view>(nan_col)});

  std::vector<char> out_buffer;
  cudf::io::write_orc(
    cudf::io::orc_writer_options::builder(cudf::io::sink_info{&out_buffer}, expected)
      .compression(cudf::io::compression_type::NONE)
      .enable_statistics(cudf::io::statistics_freq::STATISTICS_COLUMN));

  auto const entries = read_row_index_double_stats(out_buffer, 0, 1);
  ASSERT_EQ(entries.size(), 1ul);
  EXPECT_TRUE(entries[0].statistics_empty);

  auto const stats        = parse_orc_stats(out_buffer);
  auto const& file_double = summarize(stats.file_stats[1]);
  ASSERT_TRUE(file_double.minimum.has_value());
  ASSERT_TRUE(file_double.maximum.has_value());
  EXPECT_EQ(*file_double.minimum, 1.0);
  EXPECT_EQ(*file_double.maximum, 5.0);
  ASSERT_TRUE(file_double.sum.has_value());
  EXPECT_TRUE(std::isnan(*file_double.sum));
}

TEST_F(OrcReaderTest, DictionaryLargerThanLengthStreamThrows)
{
  auto constexpr num_rows      = 1000;
  auto constexpr num_dict_vals = 10;
  auto const values            = cudf::detail::make_counting_transform_iterator(
    0, [](auto i) { return "s" + std::to_string(i % num_dict_vals); });
  str_col col(values, values + num_rows);
  table_view const tbl({col});

  std::vector<char> buffer;
  cudf::io::write_orc(cudf::io::orc_writer_options::builder(cudf::io::sink_info{&buffer}, tbl)
                        .compression(cudf::io::compression_type::NONE));

  // Claim more dictionary entries than the LENGTH stream holds.
  // ColumnEncoding { kind = 1 (varint); dictionarySize = 2 (varint) }
  auto const stripe       = read_only_stripe(buffer);
  auto const footer_begin = buffer.begin() + stripe.footer_offset();
  auto const footer_end   = footer_begin + stripe.info.footerLength;
  std::array<char, 4> const encoding_bytes{0x08, cudf::io::orc::DICTIONARY_V2, 0x10, num_dict_vals};
  auto const found =
    std::ranges::search(footer_begin, footer_end, encoding_bytes.begin(), encoding_bytes.end());
  ASSERT_FALSE(found.empty());
  found.back() = 2 * num_dict_vals;

  auto const read_opts = cudf::io::orc_reader_options::builder(
                           cudf::io::source_info{cudf::host_span<char const>{buffer}})
                           .build();
  EXPECT_THROW(cudf::io::read_orc(read_opts), cudf::logic_error);
}

TEST_F(OrcReaderTest, ListLengthOverflowThrows)
{
  // Lengths that don't follow a delta pattern, so the LENGTH stream is long enough to overwrite
  auto constexpr num_rows = 100;
  std::vector<int32_t> row_offsets(num_rows + 1, 0);
  for (int i = 0; i < num_rows; ++i) {
    row_offsets[i + 1] = row_offsets[i] + i % 7;
  }
  auto const list_col = cudf::make_lists_column(
    num_rows,
    int32_col(row_offsets.begin(), row_offsets.end()).release(),
    cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT32}, row_offsets.back()),
    0,
    cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
  table_view const tbl({*list_col});

  std::vector<char> buffer;
  cudf::io::write_orc(cudf::io::orc_writer_options::builder(cudf::io::sink_info{&buffer}, tbl)
                        .compression(cudf::io::compression_type::NONE));

  // Overwrite the list lengths with RLEv2 SHORT_REPEAT runs: three copies of 2^32, followed by runs
  // of ten zeros to fill the rest of the stream.
  // SHORT_REPEAT header: bits 5-3 are the value width in bytes - 1, bits 2-0 the count - 3
  auto const [offset, length] = read_only_stripe(buffer).find_stream(cudf::io::orc::LENGTH, 1);
  auto const value_width      = length % 2 == 0 ? 5 : 6;
  auto const num_zero_runs    = (static_cast<int64_t>(length) - 1 - value_width) / 2;
  ASSERT_GE(3 + 10 * num_zero_runs, num_rows);
  auto const lengths = buffer.begin() + offset;
  std::fill(lengths, lengths + length, 0);
  lengths[0]               = (value_width - 1) << 3;
  lengths[value_width - 4] = 1;  // 2^32, big-endian
  for (size_t i = 1 + value_width; i < length; i += 2) {
    lengths[i] = 0x07;
  }

  auto const read_opts = cudf::io::orc_reader_options::builder(
                           cudf::io::source_info{cudf::host_span<char const>{buffer}})
                           .build();
  EXPECT_THROW(cudf::io::read_orc(read_opts), cudf::logic_error);
}

TEST_F(OrcWriterTest, UnorderedDictionary)
{
  std::vector<char const*> strings{
    "BBBB", "BBBB", "CCCC", "BBBB", "CCCC", "EEEE", "CCCC", "AAAA", "DDDD", "EEEE"};
  str_col col(strings.begin(), strings.end());

  table_view expected({col});

  std::vector<char> out_buffer_sorted;
  cudf::io::orc_writer_options out_opts_sorted =
    cudf::io::orc_writer_options::builder(cudf::io::sink_info{&out_buffer_sorted}, expected);
  cudf::io::write_orc(out_opts_sorted);

  cudf::io::orc_reader_options in_opts_sorted =
    cudf::io::orc_reader_options::builder(cudf::io::source_info{cudf::host_span<std::byte const>{
      reinterpret_cast<std::byte const*>(out_buffer_sorted.data()), out_buffer_sorted.size()}});
  auto const from_sorted = cudf::io::read_orc(in_opts_sorted).tbl;

  std::vector<char> out_buffer_unsorted;
  cudf::io::orc_writer_options out_opts_unsorted =
    cudf::io::orc_writer_options::builder(cudf::io::sink_info{&out_buffer_unsorted}, expected)
      .enable_dictionary_sort(false);
  cudf::io::write_orc(out_opts_unsorted);

  cudf::io::orc_reader_options in_opts_unsorted =
    cudf::io::orc_reader_options::builder(cudf::io::source_info{cudf::host_span<std::byte const>{
      reinterpret_cast<std::byte const*>(out_buffer_unsorted.data()), out_buffer_unsorted.size()}});
  auto const from_unsorted = cudf::io::read_orc(in_opts_unsorted).tbl;

  CUDF_TEST_EXPECT_TABLES_EQUAL(*from_sorted, *from_unsorted);
}

TEST_F(OrcWriterTest, DictionaryMultipleBlocksPerStripe)
{
  constexpr cudf::size_type num_rows = 5000;

  // Few distinct values, so dictionary encoding is cheaper than direct encoding and gets enabled
  std::vector<std::string> const values{
    "alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta"};
  auto const keys = cudf::detail::make_counting_transform_iterator(
    0, [&](auto i) { return values[i % values.size()]; });
  auto const validity =
    cudf::detail::make_counting_transform_iterator(0, [](auto i) { return i % 11 != 0; });
  str_col col(keys, keys + num_rows, validity);

  table_view expected({col});

  std::vector<char> out_buffer;
  cudf::io::orc_writer_options out_opts =
    cudf::io::orc_writer_options::builder(cudf::io::sink_info{&out_buffer}, expected);
  cudf::io::write_orc(out_opts);

  cudf::io::orc_reader_options in_opts =
    cudf::io::orc_reader_options::builder(cudf::io::source_info{cudf::host_span<std::byte const>{
      reinterpret_cast<std::byte const*>(out_buffer.data()), out_buffer.size()}});
  auto const result = cudf::io::read_orc(in_opts);

  CUDF_TEST_EXPECT_TABLES_EQUAL(expected, result.tbl->view());
}

TEST_F(OrcStatisticsTest, Empty)
{
  int32_col col0{};
  float64_col col1{};
  str_col col2{};
  dec64_col col3{{}, numeric::scale_type{0}};
  column_wrapper<cudf::timestamp_ns, cudf::timestamp_ns::rep> col4;
  bool_col col5{};
  table_view expected({col0, col1, col2, col3, col4, col5});

  std::vector<char> out_buffer;

  cudf::io::orc_writer_options out_opts =
    cudf::io::orc_writer_options::builder(cudf::io::sink_info{&out_buffer}, expected);
  cudf::io::write_orc(out_opts);

  auto const stats =
    cudf::io::read_parsed_orc_statistics(cudf::io::source_info{cudf::host_span<std::byte const>{
      reinterpret_cast<std::byte const*>(out_buffer.data()), out_buffer.size()}});

  auto expected_column_names = std::vector<std::string>{""};
  std::generate_n(
    std::back_inserter(expected_column_names),
    expected.num_columns(),
    [starting_index = 0]() mutable { return "_col" + std::to_string(starting_index++); });
  EXPECT_EQ(stats.column_names, expected_column_names);

  EXPECT_EQ(stats.column_names.size(), 7);
  EXPECT_EQ(stats.stripes_stats.size(), 0);

  auto const& fstats = stats.file_stats;
  ASSERT_EQ(fstats.size(), 7);
  auto& s0 = fstats[0];
  EXPECT_TRUE(s0.number_of_values.has_value());
  EXPECT_EQ(*s0.number_of_values, 0ul);
  EXPECT_TRUE(s0.has_null.has_value());
  EXPECT_FALSE(*s0.has_null);

  auto& s1 = fstats[1];
  EXPECT_EQ(*s1.number_of_values, 0ul);
  EXPECT_FALSE(*s1.has_null);
  auto& ts1 = std::get<cudf::io::integer_statistics>(s1.type_specific_stats);
  EXPECT_FALSE(ts1.minimum.has_value());
  EXPECT_FALSE(ts1.maximum.has_value());
  EXPECT_TRUE(ts1.sum.has_value());
  EXPECT_EQ(*ts1.sum, 0);

  auto& s2 = fstats[2];
  EXPECT_EQ(*s2.number_of_values, 0ul);
  EXPECT_FALSE(*s2.has_null);
  auto& ts2 = std::get<cudf::io::double_statistics>(s2.type_specific_stats);
  EXPECT_FALSE(ts2.minimum.has_value());
  EXPECT_FALSE(ts2.maximum.has_value());
  EXPECT_TRUE(ts2.sum.has_value());
  EXPECT_EQ(*ts2.sum, 0);

  auto& s3 = fstats[3];
  EXPECT_EQ(*s3.number_of_values, 0ul);
  EXPECT_FALSE(*s3.has_null);
  auto& ts3 = std::get<cudf::io::string_statistics>(s3.type_specific_stats);
  EXPECT_FALSE(ts3.minimum.has_value());
  EXPECT_FALSE(ts3.maximum.has_value());
  EXPECT_TRUE(ts3.sum.has_value());
  EXPECT_EQ(*ts3.sum, 0);

  auto& s4 = fstats[4];
  EXPECT_EQ(*s4.number_of_values, 0ul);
  EXPECT_FALSE(*s4.has_null);
  auto& ts4 = std::get<cudf::io::decimal_statistics>(s4.type_specific_stats);
  EXPECT_FALSE(ts4.minimum.has_value());
  EXPECT_FALSE(ts4.maximum.has_value());
  EXPECT_TRUE(ts4.sum.has_value());
  EXPECT_EQ(*ts4.sum, "0");

  auto& s5 = fstats[5];
  EXPECT_EQ(*s5.number_of_values, 0ul);
  EXPECT_FALSE(*s5.has_null);
  auto& ts5 = std::get<cudf::io::timestamp_statistics>(s5.type_specific_stats);
  EXPECT_FALSE(ts5.minimum.has_value());
  EXPECT_FALSE(ts5.maximum.has_value());
  EXPECT_FALSE(ts5.minimum_utc.has_value());
  EXPECT_FALSE(ts5.maximum_utc.has_value());
  EXPECT_FALSE(ts5.minimum_nanos.has_value());
  EXPECT_FALSE(ts5.maximum_nanos.has_value());

  auto& s6 = fstats[6];
  EXPECT_EQ(*s6.number_of_values, 0ul);
  EXPECT_FALSE(*s6.has_null);
  auto& ts6 = std::get<cudf::io::bucket_statistics>(s6.type_specific_stats);
  EXPECT_EQ(ts6.count[0], 0);
}

void round_trip_basic(cudf::io::compression_type compression_type)
{
  constexpr auto num_rows = 12345;

  // Generate compressible data
  auto int_sequence =
    cudf::detail::make_counting_transform_iterator(0, [](auto i) { return i % 100; });
  auto float_sequence =
    cudf::detail::make_counting_transform_iterator(0, [](auto i) { return i / 32; });

  int32_col int_col(int_sequence, int_sequence + num_rows);
  float32_col float_col(float_sequence, float_sequence + num_rows);

  table_view expected({int_col, float_col});

  auto const stats = std::make_shared<cudf::io::writer_compression_statistics>();

  std::vector<char> out_buffer;
  cudf::io::orc_writer_options out_opts =
    cudf::io::orc_writer_options::builder(cudf::io::sink_info{&out_buffer}, expected)
      .compression(compression_type)
      .compression_statistics(stats);
  cudf::io::write_orc(out_opts);

  cudf::io::orc_reader_options in_opts =
    cudf::io::orc_reader_options::builder(cudf::io::source_info{cudf::host_span<std::byte const>{
      reinterpret_cast<std::byte const*>(out_buffer.data()), out_buffer.size()}});
  auto result = cudf::io::read_orc(in_opts);

  CUDF_TEST_EXPECT_TABLES_EQUAL(expected, result.tbl->view());

  EXPECT_NE(stats->num_compressed_bytes(), 0);
  EXPECT_EQ(stats->num_failed_bytes(), 0);
  EXPECT_EQ(stats->num_skipped_bytes(), 0);
  EXPECT_FALSE(std::isnan(stats->compression_ratio()));
}

TEST_P(OrcCompressionTest, RoundTripBasic) { round_trip_basic(std::get<1>(GetParam())); }

TEST_P(OrcDecompressionTest, RoundTripBasic) { round_trip_basic(std::get<1>(GetParam())); }

TEST_F(OrcWriterTest, BounceBufferBug)
{
  auto sequence = cudf::detail::make_counting_transform_iterator(0, [](auto i) { return i % 100; });

  constexpr auto num_rows = 150000;
  column_wrapper<int8_t> col(sequence, sequence + num_rows);
  table_view expected({col});

  auto filepath = temp_env->get_temp_filepath("BounceBufferBug.orc");
  cudf::io::orc_writer_options out_opts =
    cudf::io::orc_writer_options::builder(cudf::io::sink_info{filepath}, expected)
      .compression(cudf::io::compression_type::ZSTD);
  cudf::io::write_orc(out_opts);
}

TEST_F(OrcReaderTest, SizeTypeRowsOverflow)
{
  // this test runs over 1.5 hours when racecheck is used
  if (getenv("LIBCUDF_RACECHECK_ENABLED")) {
    GTEST_SKIP() << "Takes over 1.5 hours under racecheck";
  }

  using cudf::test::iterators::no_nulls;
  constexpr auto num_rows   = 50'000'000l;
  constexpr auto num_reps   = 50;
  constexpr auto total_rows = num_rows * num_reps;
  static_assert(total_rows > std::numeric_limits<cudf::size_type>::max());

  auto sequence = cudf::detail::make_counting_transform_iterator(0, [](auto i) { return i % 127; });
  column_wrapper<int8_t> col(sequence, sequence + num_rows);
  table_view chunk_table({col});

  std::vector<char> out_buffer;
  {
    cudf::io::chunked_orc_writer_options write_opts =
      cudf::io::chunked_orc_writer_options::builder(cudf::io::sink_info{&out_buffer});

    auto writer = cudf::io::orc_chunked_writer(write_opts);
    for (int i = 0; i < num_reps; i++) {
      writer.write(chunk_table);
    }
  }

  // Test reading the metadata
  auto metadata = read_orc_metadata(cudf::io::source_info{cudf::host_span<std::byte const>{
    reinterpret_cast<std::byte const*>(out_buffer.data()), out_buffer.size()}});
  EXPECT_EQ(metadata.num_rows(), total_rows);
  EXPECT_EQ(metadata.num_stripes(), total_rows / 1'000'000);

  auto const stats =
    cudf::io::read_parsed_orc_statistics(cudf::io::source_info{cudf::host_span<std::byte const>{
      reinterpret_cast<std::byte const*>(out_buffer.data()), out_buffer.size()}});
  ASSERT_FALSE(stats.file_stats.empty());
  ASSERT_TRUE(stats.file_stats.front().number_of_values.has_value());
  EXPECT_EQ(*stats.file_stats.front().number_of_values, static_cast<uint64_t>(total_rows));

  constexpr auto num_rows_to_read = 1'000'000;
  auto const num_rows_to_skip     = metadata.num_rows() - num_rows_to_read;

  // Read the last million rows
  cudf::io::orc_reader_options skip_opts =
    cudf::io::orc_reader_options::builder(
      cudf::io::source_info{cudf::host_span<std::byte const>{
        reinterpret_cast<std::byte const*>(out_buffer.data()), out_buffer.size()}})
      .use_index(false)
      .skip_rows(num_rows_to_skip);
  auto const got_with_skip = cudf::io::read_orc(skip_opts).tbl;

  auto const sequence_start = num_rows_to_skip % num_rows;
  column_wrapper<int8_t, typename decltype(sequence)::value_type> skipped_col(
    sequence + sequence_start, sequence + sequence_start + num_rows_to_read, no_nulls());
  table_view expected({skipped_col});

  CUDF_TEST_EXPECT_TABLES_EQUAL(expected, got_with_skip->view());

  // Read the last stripe (still the last million rows)
  cudf::io::orc_reader_options stripe_opts =
    cudf::io::orc_reader_options::builder(
      cudf::io::source_info{cudf::host_span<std::byte const>{
        reinterpret_cast<std::byte const*>(out_buffer.data()), out_buffer.size()}})
      .use_index(false)
      .stripes({{metadata.num_stripes() - 1}});
  auto const got_with_stripe_selection = cudf::io::read_orc(stripe_opts).tbl;

  CUDF_TEST_EXPECT_TABLES_EQUAL(expected, got_with_stripe_selection->view());
}

TEST_F(OrcChunkedWriterTest, NoWriteCloseNotThrow)
{
  std::vector<char> out_buffer;

  cudf::io::chunked_orc_writer_options write_opts =
    cudf::io::chunked_orc_writer_options::builder(cudf::io::sink_info{&out_buffer});
  auto writer = cudf::io::orc_chunked_writer(write_opts);

  EXPECT_NO_THROW(writer.close());
}

TEST_F(OrcChunkedWriterTest, FailedWriteCloseNotThrow)
{
  // A sink that throws on write()
  class throw_sink : public cudf::io::data_sink {
   public:
    void host_write(void const* data, size_t size) override { throw std::runtime_error("write"); }
    void flush() override {}
    size_t bytes_written() override { return 0; }
  };

  auto sequence = cuda::counting_iterator<int32_t>{0};
  column_wrapper<int8_t, int32_t> col(sequence, sequence + 10);
  table_view table({col});

  throw_sink sink;
  cudf::io::chunked_orc_writer_options write_opts =
    cudf::io::chunked_orc_writer_options::builder(cudf::io::sink_info{&sink});
  auto writer = cudf::io::orc_chunked_writer(write_opts);

  EXPECT_THROW(writer.write(table), std::runtime_error);
  EXPECT_THROW(writer.write(table), cudf::logic_error);
  EXPECT_NO_THROW(writer.close());
}

TEST_F(OrcChunkedWriterTest, OutOfMemoryRetry)
{
  int32_col ints{1, 2, 3};
  str_col strings{"a", "bb", "ccc"};  // persisting string statistics allocates
  table_view input{{ints, strings}};

  std::vector<char> out_buffer;
  std::size_t output_start = 0;
  bool fail_allocation     = false;
  // Not the current resource, which is replaced below
  rmm::mr::cuda_memory_resource upstream;
  rmm::mr::callback_memory_resource mr{
    [&](cuda::stream_ref stream, std::size_t bytes, std::size_t alignment, void*) -> void* {
      // An allocation after output starts could fail when the write can no longer be retried
      EXPECT_EQ(out_buffer.size(), output_start);
      if (fail_allocation) { throw rmm::bad_alloc{"Injected ORC OOM"}; }
      return upstream.allocate(stream, bytes, alignment);
    },
    [&](cuda::stream_ref stream, void* ptr, std::size_t bytes, std::size_t alignment, void*) {
      upstream.deallocate(stream, ptr, bytes, alignment);
    }};
  {
    cudf::test::scoped_current_device_resource resource_scope{mr};
    cudf::io::orc_chunked_writer writer{
      cudf::io::chunked_orc_writer_options::builder(cudf::io::sink_info{&out_buffer})
        .enable_statistics(cudf::io::statistics_freq::STATISTICS_ROWGROUP)};
    writer.write(input);
    output_start = out_buffer.size();

    fail_allocation = true;
    EXPECT_THROW(writer.write(input), rmm::bad_alloc);
    EXPECT_THROW(writer.close(), rmm::bad_alloc);
    fail_allocation = false;
    EXPECT_EQ(out_buffer.size(), output_start);

    writer.write(input);
    output_start = out_buffer.size();
    writer.close();
  }

  auto const source =
    cudf::io::source_info{cudf::host_span<char const>{out_buffer.data(), out_buffer.size()}};
  auto const result   = cudf::io::read_orc(cudf::io::orc_reader_options::builder(source));
  auto const expected = cudf::concatenate(std::vector<table_view>{input, input});
  CUDF_TEST_EXPECT_TABLES_EQUIVALENT(expected->view(), result.tbl->view());

  // The failed write and close must not leave their chunk in the statistics
  auto const stats = cudf::io::read_parsed_orc_statistics(source);
  EXPECT_EQ(stats.stripes_stats.size(), 2ul);
  ASSERT_EQ(stats.file_stats.size(), 3ul);
  EXPECT_EQ(*stats.file_stats[0].number_of_values, 6ul);

  auto const& int_stats =
    std::get<cudf::io::integer_statistics>(stats.file_stats[1].type_specific_stats);
  EXPECT_EQ(*int_stats.sum, 12);

  auto const& str_stats =
    std::get<cudf::io::string_statistics>(stats.file_stats[2].type_specific_stats);
  EXPECT_EQ(*str_stats.minimum, "a");
  EXPECT_EQ(*str_stats.maximum, "ccc");
  EXPECT_EQ(*str_stats.sum, 12);
}

TEST_F(OrcChunkedWriterTest, NoDataInSinkWhenNoWrite)
{
  std::vector<char> out_buffer;

  cudf::io::chunked_orc_writer_options write_opts =
    cudf::io::chunked_orc_writer_options::builder(cudf::io::sink_info{&out_buffer});
  auto writer = cudf::io::orc_chunked_writer(write_opts);

  EXPECT_NO_THROW(writer.close());
  EXPECT_EQ(out_buffer.size(), 0);
}

// Tests whether Y dimension of grid sizes depends on the number of row groups
// Disabled because of the high execution time (especially compared to the likelihood of regression)
TEST_F(OrcReaderTest, DISABLED_Over65kRowGroups)
{
  auto constexpr row_group_size = 512;
  constexpr auto num_rows       = (1 << 16) * row_group_size + 1;

  auto vals_col = random_values<int32_t>(num_rows);
  dec64_col col{vals_col.begin(), vals_col.end(), numeric::scale_type{2}};
  table_view chunk_table({col});

  std::vector<char> out_buffer;
  cudf::io::orc_writer_options out_opts =
    cudf::io::orc_writer_options::builder(cudf::io::sink_info{&out_buffer}, chunk_table)
      .row_index_stride(row_group_size);

  cudf::io::write_orc(out_opts);

  cudf::io::orc_reader_options read_opts =
    cudf::io::orc_reader_options::builder(cudf::io::source_info{cudf::host_span<std::byte const>{
      reinterpret_cast<std::byte const*>(out_buffer.data()), out_buffer.size()}});
  auto result = cudf::io::read_orc(read_opts);
  CUDF_TEST_EXPECT_TABLES_EQUAL(chunk_table, result.tbl->view());
}

// Tests whether Y dimension of grid sizes depends on the number of stripes
// Disabled because of the high execution time (especially compared to the likelihood of regression)
TEST_F(OrcReaderTest, DISABLED_Over65kStripes)
{
  auto constexpr stripe_size = 512;
  constexpr auto num_rows    = (1 << 16) * stripe_size + 1;

  auto vals_col = random_values<int32_t>(num_rows);
  dec64_col col{vals_col.begin(), vals_col.end(), numeric::scale_type{2}};
  table_view chunk_table({col});

  std::vector<char> out_buffer;
  cudf::io::orc_writer_options out_opts =
    cudf::io::orc_writer_options::builder(cudf::io::sink_info{&out_buffer}, chunk_table)
      .stripe_size_rows(stripe_size)
      .compression(cudf::io::compression_type::NONE);

  cudf::io::write_orc(out_opts);

  cudf::io::orc_reader_options read_opts =
    cudf::io::orc_reader_options::builder(cudf::io::source_info{cudf::host_span<std::byte const>{
      reinterpret_cast<std::byte const*>(out_buffer.data()), out_buffer.size()}});
  auto result = cudf::io::read_orc(read_opts);
  CUDF_TEST_EXPECT_TABLES_EQUAL(chunk_table, result.tbl->view());
}

// Tests whether Y dimension of grid sizes depends on the number of columns
// Disabled because of the high execution time (especially compared to the likelihood of regression)
TEST_F(OrcWriterTest, DISABLED_Over65kColumns)
{
  auto vals_col = random_values<int32_t>(8);
  dec64_col col{vals_col.begin(), vals_col.end(), numeric::scale_type{2}};
  cudf::column_view col_view = col;
  table_view expected(std::vector<cudf::column_view>{(1 << 16) + 1, col_view});

  std::vector<char> out_buffer;
  cudf::io::orc_writer_options out_opts =
    cudf::io::orc_writer_options::builder(cudf::io::sink_info{&out_buffer}, expected)
      .compression(cudf::io::compression_type::NONE);
  cudf::io::write_orc(out_opts);

  cudf::io::orc_reader_options in_opts =
    cudf::io::orc_reader_options::builder(cudf::io::source_info{cudf::host_span<std::byte const>{
      reinterpret_cast<std::byte const*>(out_buffer.data()), out_buffer.size()}});
  auto result = cudf::io::read_orc(in_opts);
  CUDF_TEST_EXPECT_TABLES_EQUAL(expected, result.tbl->view());
}

TEST_F(OrcWriterTest, MultipleBlocksInStripeFooter)
{
  // Regression test for host-side writing of stripe footers that span multiple compression
  // blocks. Very slow under racecheck due to thousands of small kernel launches.
  if (getenv("LIBCUDF_RACECHECK_ENABLED")) { GTEST_SKIP() << "Too slow under racecheck"; }

  // Each column adds ~22 bytes to the stripe footer, so 12500 columns exceed the 256KB block size
  auto sequence = cuda::counting_iterator<int64_t>{0};
  int64_col col(sequence, sequence + 8);
  std::vector<cudf::column_view> const columns(12500, col);
  table_view expected(columns);

  std::vector<char> out_buffer;
  cudf::io::orc_writer_options out_opts =
    cudf::io::orc_writer_options::builder(cudf::io::sink_info{&out_buffer}, expected);
  // Write with compression on (default)
  cudf::io::write_orc(out_opts);

  cudf::io::orc_reader_options in_opts =
    cudf::io::orc_reader_options::builder(cudf::io::source_info{cudf::host_span<std::byte const>{
      reinterpret_cast<std::byte const*>(out_buffer.data()), out_buffer.size()}});
  auto result = cudf::io::read_orc(in_opts);
  // Compare concatenated columns, as column-by-column comparison dominates the runtime
  auto const result_view = result.tbl->view();
  std::vector<cudf::column_view> const result_columns(result_view.begin(), result_view.end());
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*cudf::concatenate(columns), *cudf::concatenate(result_columns));
  CUDF_TEST_EXPECT_TABLE_PROPERTIES_EQUAL(expected, result_view);
}

TEST_F(OrcReaderTest, DeviceReadAsyncThrows)
{
  // Create a simple ORC file in memory
  auto col0           = cudf::test::fixed_width_column_wrapper<int>{{1, 2, 3, 4, 5}};
  auto table_to_write = table_view{{col0}};

  std::vector<char> out_buffer;
  cudf::io::orc_writer_options write_args =
    cudf::io::orc_writer_options::builder(cudf::io::sink_info{&out_buffer}, table_to_write);
  cudf::io::write_orc(write_args);

  // Create our throwing datasource
  auto throwing_source = std::make_unique<cudf::test::ThrowingDeviceReadDatasource>(out_buffer);
  cudf::io::source_info source_info(throwing_source.get());

  // Try to read the ORC file - this should either succeed or propagate AsyncException
  // from device_read_async.
  cudf::io::orc_reader_options read_args = cudf::io::orc_reader_options::builder(source_info);
  try {
    cudf::io::read_orc(read_args);
    // Test passes if no exception is thrown
  } catch (cudf::test::AsyncException const&) {
    // Test passes if AsyncException is thrown (expected test exception)
  } catch (std::exception const& e) {
    // Test fails if any other exception is thrown
    FAIL() << "Unexpected exception thrown: " << e.what();
  }
}

TEST_F(OrcReaderTest, DeviceWriteAsyncThrows)
{
  // Create a simple table to write
  auto col0           = cudf::test::fixed_width_column_wrapper<int>{{1, 2, 3, 4, 5}};
  auto table_to_write = table_view{{col0}};

  auto throwing_sink = std::make_unique<cudf::test::ThrowingDeviceWriteDataSink>();

  cudf::io::orc_writer_options write_args =
    cudf::io::orc_writer_options::builder(cudf::io::sink_info{throwing_sink.get()}, table_to_write);

  // The write_orc call should either succeed or throw AsyncException.
  // Should only fail if a different exception is thrown.
  try {
    cudf::io::write_orc(write_args);
    // Test passes if no exception is thrown
  } catch (cudf::test::AsyncException const&) {
    // Test passes if AsyncException is thrown (expected test exception)
  } catch (std::exception const& e) {
    // Test fails if any other exception is thrown
    FAIL() << "Unexpected exception thrown: " << e.what();
  }
}

INSTANTIATE_TEST_CASE_P(Nvcomp,
                        OrcCompressionTest,
                        ::testing::Combine(::testing::Values("NVCOMP"),
                                           ::testing::Values(cudf::io::compression_type::AUTO,
                                                             cudf::io::compression_type::SNAPPY,
                                                             cudf::io::compression_type::LZ4,
                                                             cudf::io::compression_type::ZLIB,
                                                             cudf::io::compression_type::ZSTD)));

INSTANTIATE_TEST_CASE_P(DeviceInternal,
                        OrcCompressionTest,
                        ::testing::Combine(::testing::Values("DEVICE_INTERNAL"),
                                           ::testing::Values(cudf::io::compression_type::AUTO,
                                                             cudf::io::compression_type::SNAPPY)));

INSTANTIATE_TEST_CASE_P(Host,
                        OrcCompressionTest,
                        ::testing::Combine(::testing::Values("HOST"),
                                           ::testing::Values(cudf::io::compression_type::AUTO,
                                                             cudf::io::compression_type::SNAPPY,
                                                             cudf::io::compression_type::ZSTD)));

INSTANTIATE_TEST_CASE_P(Nvcomp,
                        OrcDecompressionTest,
                        ::testing::Combine(::testing::Values("NVCOMP"),
                                           ::testing::Values(cudf::io::compression_type::AUTO,
                                                             cudf::io::compression_type::SNAPPY,
                                                             cudf::io::compression_type::LZ4,
                                                             cudf::io::compression_type::ZLIB,
                                                             cudf::io::compression_type::ZSTD)));

INSTANTIATE_TEST_CASE_P(DeviceInternal,
                        OrcDecompressionTest,
                        ::testing::Combine(::testing::Values("DEVICE_INTERNAL"),
                                           ::testing::Values(cudf::io::compression_type::AUTO,
                                                             cudf::io::compression_type::SNAPPY)));

INSTANTIATE_TEST_CASE_P(Host,
                        OrcDecompressionTest,
                        ::testing::Combine(::testing::Values("HOST", "HYBRID", "AUTO"),
                                           ::testing::Values(cudf::io::compression_type::AUTO,
                                                             cudf::io::compression_type::SNAPPY,
                                                             cudf::io::compression_type::ZSTD)));

TEST_F(OrcWriterTest, DISABLED_SizeTypeOverflow)
{
  constexpr auto num_rows = std::numeric_limits<cudf::size_type>::max();

  auto const val = cudf::numeric_scalar<bool>(true, true);
  auto const col = cudf::make_column_from_scalar(val, num_rows);
  ASSERT_EQ(col->size(), num_rows);

  std::vector<char> buffer;
  buffer.reserve(num_rows);
  cudf::io::orc_writer_options const options = cudf::io::orc_writer_options::builder(
    cudf::io::sink_info{&buffer}, cudf::table_view({col->view()}));
  EXPECT_NO_THROW(cudf::io::write_orc(options));

  cudf::io::orc_reader_options const read_opts = cudf::io::orc_reader_options::builder(
    cudf::io::source_info{cudf::host_span<char const>(buffer.data(), buffer.size())});
  auto const result = cudf::io::read_orc(read_opts);

  CUDF_TEST_EXPECT_TABLES_EQUAL(cudf::table_view({col->view()}), result.tbl->view());
}

CUDF_TEST_PROGRAM_MAIN()
