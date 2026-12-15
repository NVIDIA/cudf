/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/iterator_utilities.hpp>
#include <cudf_test/nanoarrow_utils.hpp>
#include <cudf_test/table_utilities.hpp>
#include <cudf_test/type_lists.hpp>

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/copying.hpp>
#include <cudf/detail/interop.hpp>
#include <cudf/dictionary/dictionary_column_view.hpp>
#include <cudf/dictionary/dictionary_factories.hpp>
#include <cudf/interop.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>

#include <cuda/iterator>
#include <cuda/std/type_traits>

#include <array>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>

namespace {

void release_schema(ArrowSchema* schema) { schema->release = nullptr; }

void release_array(ArrowArray* array) { array->release = nullptr; }

struct direct_arrow_c_producer {
  static constexpr int64_t num_rows = 5;

  std::array<int32_t, num_rows> int_values{1, 2, 5, 2, 7};
  std::array<uint8_t, 1> int_validity{0b00011101};

  std::array<int32_t, num_rows + 1> string_offsets{0, 3, 6, 6, 6, 9};
  std::array<char, 9> string_chars{'f', 'f', 'f', 'a', 'a', 'a', 'c', 'c', 'c'};
  std::array<uint8_t, 1> string_validity{0b00010111};

  ArrowSchema schema{};
  std::array<ArrowSchema, 2> child_schemas{};
  std::array<ArrowSchema*, 2> child_schema_ptrs{};

  ArrowArray array{};
  std::array<ArrowArray, 2> child_arrays{};
  std::array<ArrowArray*, 2> child_array_ptrs{};
  std::array<void const*, 1> parent_buffers{nullptr};
  std::array<void const*, 2> int_buffers{int_validity.data(), int_values.data()};
  std::array<void const*, 3> string_buffers{
    string_validity.data(), string_offsets.data(), string_chars.data()};

  direct_arrow_c_producer()
  {
    child_schema_ptrs = {&child_schemas[0], &child_schemas[1]};
    child_array_ptrs  = {&child_arrays[0], &child_arrays[1]};

    schema.format     = "+s";
    schema.name       = "";
    schema.flags      = 0;
    schema.n_children = child_schemas.size();
    schema.children   = child_schema_ptrs.data();
    schema.release    = release_schema;

    child_schemas[0].format  = "i";
    child_schemas[0].name    = "ints";
    child_schemas[0].flags   = ARROW_FLAG_NULLABLE;
    child_schemas[0].release = release_schema;

    child_schemas[1].format  = "u";
    child_schemas[1].name    = "strings";
    child_schemas[1].flags   = ARROW_FLAG_NULLABLE;
    child_schemas[1].release = release_schema;

    array.length     = num_rows;
    array.null_count = 0;
    array.n_buffers  = parent_buffers.size();
    array.n_children = child_arrays.size();
    array.buffers    = parent_buffers.data();
    array.children   = child_array_ptrs.data();
    array.release    = release_array;

    child_arrays[0].length     = num_rows;
    child_arrays[0].null_count = 1;
    child_arrays[0].n_buffers  = int_buffers.size();
    child_arrays[0].buffers    = int_buffers.data();
    child_arrays[0].release    = release_array;

    child_arrays[1].length     = num_rows;
    child_arrays[1].null_count = 1;
    child_arrays[1].n_buffers  = string_buffers.size();
    child_arrays[1].buffers    = string_buffers.data();
    child_arrays[1].release    = release_array;
  }

  ArrowDeviceArray device_array() const
  {
    ArrowDeviceArray out{};
    std::memcpy(&out.array, &array, sizeof(ArrowArray));
    out.device_type = ARROW_DEVICE_CPU;
    out.device_id   = -1;
    return out;
  }
};

}  // namespace

struct FromArrowHostDeviceTest : public cudf::test::BaseFixture {};

template <typename T>
struct FromArrowHostDeviceTestDurationsTest : public cudf::test::BaseFixture {};

template <typename T>
struct FromArrowHostDeviceTestDecimalsTest : public cudf::test::BaseFixture {};

TYPED_TEST_SUITE(FromArrowHostDeviceTestDurationsTest, cudf::test::DurationTypes);
using FixedPointTypes = cudf::test::Types<int32_t, int64_t, __int128_t>;
TYPED_TEST_SUITE(FromArrowHostDeviceTestDecimalsTest, FixedPointTypes);

TEST_F(FromArrowHostDeviceTest, EmptyTable)
{
  auto [tbl, schema, arr] = get_nanoarrow_host_tables(0);

  auto expected_cudf_table = tbl->view();
  ArrowDeviceArray input;
  memcpy(&input.array, arr.get(), sizeof(ArrowArray));
  input.device_id   = -1;
  input.device_type = ARROW_DEVICE_CPU;

  auto got_cudf_table = cudf::from_arrow_host(schema.get(), &input);
  CUDF_TEST_EXPECT_TABLES_EQUAL(expected_cudf_table, got_cudf_table->view());
}

TEST_F(FromArrowHostDeviceTest, DirectArrowCProducerTable)
{
  direct_arrow_c_producer producer;
  auto input = producer.device_array();

  auto const expected_ints =
    cudf::test::fixed_width_column_wrapper<int32_t>{{1, 2, 5, 2, 7}, {1, 0, 1, 1, 1}};
  auto const expected_strings =
    cudf::test::strings_column_wrapper{{"fff", "aaa", "", "xxx", "ccc"}, {1, 1, 1, 0, 1}};
  auto const expected = cudf::table_view{{expected_ints, expected_strings}};

  auto got_cudf_table = cudf::from_arrow_host(&producer.schema, &input);
  CUDF_TEST_EXPECT_TABLES_EQUIVALENT(expected, got_cudf_table->view());
}

TEST_F(FromArrowHostDeviceTest, ZeroColumnsWithRows)
{
  constexpr cudf::size_type num_rows = 5;

  nanoarrow::UniqueSchema input_schema;
  ArrowSchemaInit(input_schema.get());
  NANOARROW_THROW_NOT_OK(ArrowSchemaSetTypeStruct(input_schema.get(), 0));

  nanoarrow::UniqueArray input_array;
  NANOARROW_THROW_NOT_OK(ArrowArrayInitFromSchema(input_array.get(), input_schema.get(), nullptr));
  input_array->length     = num_rows;
  input_array->null_count = 0;
  NANOARROW_THROW_NOT_OK(
    ArrowArrayFinishBuilding(input_array.get(), NANOARROW_VALIDATION_LEVEL_MINIMAL, nullptr));

  ArrowDeviceArray input;
  memcpy(&input.array, input_array.get(), sizeof(ArrowArray));
  input.device_id   = -1;
  input.device_type = ARROW_DEVICE_CPU;

  auto got_cudf_table = cudf::from_arrow_host(input_schema.get(), &input);
  EXPECT_EQ(got_cudf_table->num_columns(), 0);
  EXPECT_EQ(got_cudf_table->num_rows(), num_rows);
}

TEST_F(FromArrowHostDeviceTest, DateTimeTable)
{
  auto data = std::vector<int64_t>{1, 2, 3, 4, 5, 6};
  auto col  = cudf::test::fixed_width_column_wrapper<cudf::timestamp_ms, cudf::timestamp_ms::rep>(
    data.begin(), data.end(), cuda::constant_iterator<bool>(true));
  cudf::table_view expected_table_view({col});

  // construct equivalent arrow schema with nanoarrow
  nanoarrow::UniqueSchema input_schema;
  ArrowSchemaInit(input_schema.get());
  NANOARROW_THROW_NOT_OK(ArrowSchemaSetTypeStruct(input_schema.get(), 1));
  ArrowSchemaInit(input_schema->children[0]);
  NANOARROW_THROW_NOT_OK(ArrowSchemaSetTypeDateTime(
    input_schema->children[0], NANOARROW_TYPE_TIMESTAMP, NANOARROW_TIME_UNIT_MILLI, nullptr));
  NANOARROW_THROW_NOT_OK(ArrowSchemaSetName(input_schema->children[0], "a"));

  // equivalent arrow record batch
  nanoarrow::UniqueArray input_array;
  NANOARROW_THROW_NOT_OK(ArrowArrayInitFromSchema(input_array.get(), input_schema.get(), nullptr));
  input_array->length     = 6;
  input_array->null_count = 0;

  auto arr = get_nanoarrow_array<int64_t>(data);
  arr.move(input_array->children[0]);
  NANOARROW_THROW_NOT_OK(
    ArrowArrayFinishBuilding(input_array.get(), NANOARROW_VALIDATION_LEVEL_MINIMAL, nullptr));

  ArrowDeviceArray input;
  memcpy(&input.array, input_array.get(), sizeof(ArrowArray));
  input.device_id   = -1;
  input.device_type = ARROW_DEVICE_CPU;

  // test that we get the same cudf table as we expect by converting the
  // host arrow memory to a cudf table
  auto got_cudf_table = cudf::from_arrow_host(input_schema.get(), &input);
  CUDF_TEST_EXPECT_TABLES_EQUAL(expected_table_view, got_cudf_table->view());

  // test that we get a cudf table with a single struct column that is equivalent
  // if we use from_arrow_host_column
  auto got_cudf_col = cudf::from_arrow_host_column(input_schema.get(), &input);
  EXPECT_EQ(got_cudf_col->type(), cudf::data_type{cudf::type_id::STRUCT});
  auto got_cudf_col_view = got_cudf_col->view();
  cudf::table_view from_struct{
    std::vector<cudf::column_view>(got_cudf_col_view.child_begin(), got_cudf_col_view.child_end())};
  CUDF_TEST_EXPECT_TABLES_EQUAL(got_cudf_table->view(), from_struct);
}

TYPED_TEST(FromArrowHostDeviceTestDurationsTest, DurationTable)
{
  using T = TypeParam;
  if (cudf::type_to_id<TypeParam>() == cudf::type_id::DURATION_DAYS) { return; }

  auto data = {T{1}, T{2}, T{3}, T{4}, T{5}, T{6}};
  auto col  = cudf::test::fixed_width_column_wrapper<T>(data, cuda::constant_iterator<bool>(true));

  cudf::table_view expected_table_view({col});
  ArrowTimeUnit const time_unit = [&] {
    switch (cudf::type_to_id<TypeParam>()) {
      case cudf::type_id::DURATION_SECONDS: return NANOARROW_TIME_UNIT_SECOND;
      case cudf::type_id::DURATION_MILLISECONDS: return NANOARROW_TIME_UNIT_MILLI;
      case cudf::type_id::DURATION_MICROSECONDS: return NANOARROW_TIME_UNIT_MICRO;
      case cudf::type_id::DURATION_NANOSECONDS: return NANOARROW_TIME_UNIT_NANO;
      default: CUDF_FAIL("Unsupported duration unit in arrow");
    }
  }();

  nanoarrow::UniqueSchema input_schema;
  ArrowSchemaInit(input_schema.get());
  NANOARROW_THROW_NOT_OK(ArrowSchemaSetTypeStruct(input_schema.get(), 1));

  ArrowSchemaInit(input_schema->children[0]);
  NANOARROW_THROW_NOT_OK(ArrowSchemaSetTypeDateTime(
    input_schema->children[0], NANOARROW_TYPE_DURATION, time_unit, nullptr));
  NANOARROW_THROW_NOT_OK(ArrowSchemaSetName(input_schema->children[0], "a"));

  nanoarrow::UniqueArray input_array;
  NANOARROW_THROW_NOT_OK(ArrowArrayInitFromSchema(input_array.get(), input_schema.get(), nullptr));
  input_array->length     = expected_table_view.num_rows();
  input_array->null_count = 0;

  auto arr = get_nanoarrow_array<T>(data);
  arr.move(input_array->children[0]);
  NANOARROW_THROW_NOT_OK(
    ArrowArrayFinishBuilding(input_array.get(), NANOARROW_VALIDATION_LEVEL_MINIMAL, nullptr));

  ArrowDeviceArray input;
  memcpy(&input.array, input_array.get(), sizeof(ArrowArray));
  input.device_id   = -1;
  input.device_type = ARROW_DEVICE_CPU;

  // converting arrow host memory to cudf table gives us the expected table
  auto got_cudf_table = cudf::from_arrow_host(input_schema.get(), &input);
  CUDF_TEST_EXPECT_TABLES_EQUAL(expected_table_view, got_cudf_table->view());

  // converting to a cudf table with a single struct column gives us the expected
  // result column
  auto got_cudf_col = cudf::from_arrow_host_column(input_schema.get(), &input);
  EXPECT_EQ(got_cudf_col->type(), cudf::data_type{cudf::type_id::STRUCT});
  auto got_cudf_col_view = got_cudf_col->view();
  cudf::table_view from_struct{
    std::vector<cudf::column_view>(got_cudf_col_view.child_begin(), got_cudf_col_view.child_end())};
  CUDF_TEST_EXPECT_TABLES_EQUAL(got_cudf_table->view(), from_struct);
}

template <typename T>
using fp_wrapper = cudf::test::fixed_point_column_wrapper<T>;

TYPED_TEST(FromArrowHostDeviceTestDecimalsTest, FixedPointTable)
{
  using T = TypeParam;
  using namespace numeric;

  auto const precision = get_decimal_precision<T>();
  for (auto const scale : {3, 2, 1, 0, -1, -2, -3}) {
    auto const data = std::vector<T>{1, 2, 3, 4, 5, 6};
    auto const col  = fp_wrapper<T>(
      data.cbegin(), data.cend(), cuda::constant_iterator<bool>(true), scale_type{scale});
    auto const expected = cudf::table_view({col});

    nanoarrow::UniqueSchema input_schema;
    ArrowSchemaInit(input_schema.get());
    NANOARROW_THROW_NOT_OK(ArrowSchemaSetTypeStruct(input_schema.get(), 1));
    ArrowSchemaInit(input_schema->children[0]);
    NANOARROW_THROW_NOT_OK(ArrowSchemaSetTypeDecimal(
      input_schema->children[0], nanoarrow_decimal_type<T>::type, precision, -scale));
    NANOARROW_THROW_NOT_OK(ArrowSchemaSetName(input_schema->children[0], "a"));

    nanoarrow::UniqueArray input_array;
    NANOARROW_THROW_NOT_OK(
      ArrowArrayInitFromSchema(input_array.get(), input_schema.get(), nullptr));
    input_array->length     = expected.num_rows();
    input_array->null_count = 0;

    auto arr = get_nanoarrow_array<T>(data);
    arr.move(input_array->children[0]);
    NANOARROW_THROW_NOT_OK(
      ArrowArrayFinishBuilding(input_array.get(), NANOARROW_VALIDATION_LEVEL_MINIMAL, nullptr));

    ArrowDeviceArray input;
    memcpy(&input.array, input_array.get(), sizeof(ArrowArray));
    input.device_id   = -1;
    input.device_type = ARROW_DEVICE_CPU;

    // converting arrow host memory to cudf table gives us the expected table
    auto got_cudf_table = cudf::from_arrow_host(input_schema.get(), &input);
    CUDF_TEST_EXPECT_TABLES_EQUAL(expected, got_cudf_table->view());

    // converting to a cudf table with a single struct column gives us the expected
    // result column
    auto got_cudf_col = cudf::from_arrow_host_column(input_schema.get(), &input);
    EXPECT_EQ(got_cudf_col->type(), cudf::data_type{cudf::type_id::STRUCT});
    auto got_cudf_col_view = got_cudf_col->view();
    cudf::table_view from_struct{std::vector<cudf::column_view>(got_cudf_col_view.child_begin(),
                                                                got_cudf_col_view.child_end())};
    CUDF_TEST_EXPECT_TABLES_EQUAL(got_cudf_table->view(), from_struct);
  }
}

TYPED_TEST(FromArrowHostDeviceTestDecimalsTest, FixedPointTableLarge)
{
  using T = TypeParam;
  using namespace numeric;

  auto const precision        = get_decimal_precision<T>();
  auto constexpr NUM_ELEMENTS = 1000;

  for (auto const scale : {3, 2, 1, 0, -1, -2, -3}) {
    auto iota       = cudf::detail::make_counting_transform_iterator(1, [](int i) { return T{i}; });
    auto const data = std::vector<T>(iota, iota + NUM_ELEMENTS);
    auto const col  = fp_wrapper<T>(
      iota, iota + NUM_ELEMENTS, cuda::constant_iterator<bool>(true), scale_type{scale});
    auto const expected = cudf::table_view({col});

    nanoarrow::UniqueSchema input_schema;
    ArrowSchemaInit(input_schema.get());
    NANOARROW_THROW_NOT_OK(ArrowSchemaSetTypeStruct(input_schema.get(), 1));
    ArrowSchemaInit(input_schema->children[0]);
    NANOARROW_THROW_NOT_OK(ArrowSchemaSetTypeDecimal(
      input_schema->children[0], nanoarrow_decimal_type<T>::type, precision, -scale));
    NANOARROW_THROW_NOT_OK(ArrowSchemaSetName(input_schema->children[0], "a"));

    nanoarrow::UniqueArray input_array;
    NANOARROW_THROW_NOT_OK(
      ArrowArrayInitFromSchema(input_array.get(), input_schema.get(), nullptr));
    input_array->length     = expected.num_rows();
    input_array->null_count = 0;

    auto arr = get_nanoarrow_array<T>(data);
    arr.move(input_array->children[0]);
    NANOARROW_THROW_NOT_OK(
      ArrowArrayFinishBuilding(input_array.get(), NANOARROW_VALIDATION_LEVEL_MINIMAL, nullptr));

    ArrowDeviceArray input;
    memcpy(&input.array, input_array.get(), sizeof(ArrowArray));
    input.device_id   = -1;
    input.device_type = ARROW_DEVICE_CPU;

    // converting arrow host memory to cudf table gives us the expected table
    auto got_cudf_table = cudf::from_arrow_host(input_schema.get(), &input);
    CUDF_TEST_EXPECT_TABLES_EQUAL(expected, got_cudf_table->view());

    // converting to a cudf table with a single struct column gives us the expected
    // result column
    auto got_cudf_col = cudf::from_arrow_host_column(input_schema.get(), &input);
    EXPECT_EQ(got_cudf_col->type(), cudf::data_type{cudf::type_id::STRUCT});
    auto got_cudf_col_view = got_cudf_col->view();
    cudf::table_view from_struct{std::vector<cudf::column_view>(got_cudf_col_view.child_begin(),
                                                                got_cudf_col_view.child_end())};
    CUDF_TEST_EXPECT_TABLES_EQUAL(got_cudf_table->view(), from_struct);
  }
}

TYPED_TEST(FromArrowHostDeviceTestDecimalsTest, FixedPointTableNulls)
{
  using T = TypeParam;
  using namespace numeric;

  auto const precision = get_decimal_precision<T>();
  for (auto const scale : {3, 2, 1, 0, -1, -2, -3}) {
    auto const data     = std::vector<T>{1, 2, 3, 4, 5, 6};
    auto const validity = std::vector<uint8_t>{1, 1, 1, 1, 1, 1, 0, 0};
    auto const col = fp_wrapper<T>({1, 2, 3, 4, 5, 6}, {1, 1, 1, 1, 1, 1, 0, 0}, scale_type{scale});
    auto const expected = cudf::table_view({col});

    nanoarrow::UniqueSchema input_schema;
    ArrowSchemaInit(input_schema.get());
    NANOARROW_THROW_NOT_OK(ArrowSchemaSetTypeStruct(input_schema.get(), 1));
    ArrowSchemaInit(input_schema->children[0]);
    NANOARROW_THROW_NOT_OK(ArrowSchemaSetTypeDecimal(
      input_schema->children[0], nanoarrow_decimal_type<T>::type, precision, -scale));
    NANOARROW_THROW_NOT_OK(ArrowSchemaSetName(input_schema->children[0], "a"));

    nanoarrow::UniqueArray input_array;
    NANOARROW_THROW_NOT_OK(
      ArrowArrayInitFromSchema(input_array.get(), input_schema.get(), nullptr));
    input_array->length = expected.num_rows();

    auto arr = get_nanoarrow_array<T>(data, validity);
    arr.move(input_array->children[0]);
    NANOARROW_THROW_NOT_OK(
      ArrowArrayFinishBuilding(input_array.get(), NANOARROW_VALIDATION_LEVEL_MINIMAL, nullptr));

    ArrowDeviceArray input;
    memcpy(&input.array, input_array.get(), sizeof(ArrowArray));
    input.device_id   = -1;
    input.device_type = ARROW_DEVICE_CPU;

    // converting arrow host memory to cudf table gives us the expected table
    auto got_cudf_table = cudf::from_arrow_host(input_schema.get(), &input);
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(expected, got_cudf_table->view());

    // converting to a cudf table with a single struct column gives us the expected
    // result column
    auto got_cudf_col = cudf::from_arrow_host_column(input_schema.get(), &input);
    EXPECT_EQ(got_cudf_col->type(), cudf::data_type{cudf::type_id::STRUCT});
    auto got_cudf_col_view = got_cudf_col->view();
    cudf::table_view from_struct{std::vector<cudf::column_view>(got_cudf_col_view.child_begin(),
                                                                got_cudf_col_view.child_end())};
    CUDF_TEST_EXPECT_TABLES_EQUAL(got_cudf_table->view(), from_struct);
  }
}

TYPED_TEST(FromArrowHostDeviceTestDecimalsTest, FixedPointTableLargeNulls)
{
  using T = TypeParam;
  using namespace numeric;

  auto const precision        = get_decimal_precision<T>();
  auto constexpr NUM_ELEMENTS = 1000;

  for (auto const scale : {3, 2, 1, 0, -1, -2, -3}) {
    auto every_other = [](auto i) { return i % 2 ? 0 : 1; };
    auto validity    = cudf::detail::make_counting_transform_iterator(0, every_other);
    std::vector<uint8_t> validity_vec(validity, validity + NUM_ELEMENTS);
    auto iota       = cudf::detail::make_counting_transform_iterator(1, [](int i) { return T{i}; });
    auto const data = std::vector<T>(iota, iota + NUM_ELEMENTS);
    auto const col  = fp_wrapper<T>(iota,
                                   iota + NUM_ELEMENTS,
                                   cudf::detail::make_counting_transform_iterator(0, every_other),
                                   scale_type{scale});
    auto const expected = cudf::table_view({col});

    nanoarrow::UniqueSchema input_schema;
    ArrowSchemaInit(input_schema.get());
    NANOARROW_THROW_NOT_OK(ArrowSchemaSetTypeStruct(input_schema.get(), 1));
    ArrowSchemaInit(input_schema->children[0]);
    NANOARROW_THROW_NOT_OK(ArrowSchemaSetTypeDecimal(
      input_schema->children[0], nanoarrow_decimal_type<T>::type, precision, -scale));
    NANOARROW_THROW_NOT_OK(ArrowSchemaSetName(input_schema->children[0], "a"));

    nanoarrow::UniqueArray input_array;
    NANOARROW_THROW_NOT_OK(
      ArrowArrayInitFromSchema(input_array.get(), input_schema.get(), nullptr));
    input_array->length = expected.num_rows();

    auto arr = get_nanoarrow_array<T>(data, validity_vec);
    arr.move(input_array->children[0]);
    NANOARROW_THROW_NOT_OK(
      ArrowArrayFinishBuilding(input_array.get(), NANOARROW_VALIDATION_LEVEL_MINIMAL, nullptr));

    ArrowDeviceArray input;
    memcpy(&input.array, input_array.get(), sizeof(ArrowArray));
    input.device_id   = -1;
    input.device_type = ARROW_DEVICE_CPU;

    // converting arrow host memory to cudf table gives us the expected table
    auto got_cudf_table = cudf::from_arrow_host(input_schema.get(), &input);
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(expected, got_cudf_table->view());

    // converting to a cudf table with a single struct column gives us the expected
    // result column
    auto got_cudf_col = cudf::from_arrow_host_column(input_schema.get(), &input);
    EXPECT_EQ(got_cudf_col->type(), cudf::data_type{cudf::type_id::STRUCT});
    auto got_cudf_col_view = got_cudf_col->view();
    cudf::table_view from_struct{std::vector<cudf::column_view>(got_cudf_col_view.child_begin(),
                                                                got_cudf_col_view.child_end())};
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(got_cudf_table->view(), from_struct);
  }
}

TEST_F(FromArrowHostDeviceTest, NestedList)
{
  auto valids = cudf::test::iterators::nulls_at_multiples_of(3);
  using LCW   = cudf::test::lists_column_wrapper<int64_t>;
  auto col    = LCW({{{{1, 2}, valids}, {{3, 4}, valids}, {5}},
                     {{{6}, {}, {{7, 8, 9}, valids}}, cudf::test::iterators::null_at(1)}},
                 valids);
  cudf::table_view expected_table_view({col});

  nanoarrow::UniqueSchema input_schema;
  ArrowSchemaInit(input_schema.get());
  NANOARROW_THROW_NOT_OK(ArrowSchemaSetTypeStruct(input_schema.get(), 1));

  NANOARROW_THROW_NOT_OK(ArrowSchemaInitFromType(input_schema->children[0], NANOARROW_TYPE_LIST));
  NANOARROW_THROW_NOT_OK(ArrowSchemaSetName(input_schema->children[0], "a"));
  input_schema->children[0]->flags = ARROW_FLAG_NULLABLE;

  NANOARROW_THROW_NOT_OK(
    ArrowSchemaInitFromType(input_schema->children[0]->children[0], NANOARROW_TYPE_LIST));
  NANOARROW_THROW_NOT_OK(ArrowSchemaSetName(input_schema->children[0]->children[0], "element"));
  input_schema->children[0]->children[0]->flags = 0;

  NANOARROW_THROW_NOT_OK(ArrowSchemaInitFromType(
    input_schema->children[0]->children[0]->children[0], NANOARROW_TYPE_INT64));
  NANOARROW_THROW_NOT_OK(
    ArrowSchemaSetName(input_schema->children[0]->children[0]->children[0], "element"));
  input_schema->children[0]->children[0]->children[0]->flags = ARROW_FLAG_NULLABLE;

  // create the base arrow list array: [5], [6], null (spans 1, 2), [null, 8, 9]
  auto list_arr = get_nanoarrow_list_array<int64_t>(
    {5, 6, 1, 2, 7, 8, 9}, {0, 1, 2, 4, 7}, {1, 1, 1, 1, 0, 1, 1}, {1, 1, 0, 1});
  // the null top-level row spans the base row [5]
  std::vector<int32_t> offset{0, 1, 4};

  // populate the bitmask we're going to use for the top level list
  ArrowBitmap mask;
  ArrowBitmapInit(&mask);
  NANOARROW_THROW_NOT_OK(ArrowBitmapReserve(&mask, 2));
  NANOARROW_THROW_NOT_OK(ArrowBitmapAppend(&mask, 0, 1));
  NANOARROW_THROW_NOT_OK(ArrowBitmapAppend(&mask, 1, 1));

  nanoarrow::UniqueArray input_array;
  EXPECT_EQ(NANOARROW_OK, ArrowArrayInitFromSchema(input_array.get(), input_schema.get(), nullptr));
  input_array->length     = expected_table_view.num_rows();
  input_array->null_count = 0;

  ArrowArraySetValidityBitmap(input_array->children[0], &mask);
  input_array->children[0]->length     = expected_table_view.num_rows();
  input_array->children[0]->null_count = 1;
  auto offset_buf                      = ArrowArrayBuffer(input_array->children[0], 1);
  EXPECT_EQ(
    NANOARROW_OK,
    ArrowBufferAppend(
      offset_buf, reinterpret_cast<void const*>(offset.data()), offset.size() * sizeof(int32_t)));

  // move our base list to be the child of the one we just created
  // so that we now have an equivalent value to what we created for cudf
  list_arr.move(input_array->children[0]->children[0]);
  NANOARROW_THROW_NOT_OK(
    ArrowArrayFinishBuilding(input_array.get(), NANOARROW_VALIDATION_LEVEL_NONE, nullptr));

  ArrowDeviceArray input;
  memcpy(&input.array, input_array.get(), sizeof(ArrowArray));
  input.device_id   = -1;
  input.device_type = ARROW_DEVICE_CPU;

  // converting from arrow host memory to cudf gives us the expected table
  auto got_cudf_table = cudf::from_arrow_host(input_schema.get(), &input);
  CUDF_TEST_EXPECT_TABLES_EQUIVALENT(expected_table_view, got_cudf_table->view());

  // converting to a single column cudf table gives us the expected struct column
  auto got_cudf_col = cudf::from_arrow_host_column(input_schema.get(), &input);
  EXPECT_EQ(got_cudf_col->type(), cudf::data_type{cudf::type_id::STRUCT});
  auto got_cudf_col_view = got_cudf_col->view();
  cudf::table_view from_struct{
    std::vector<cudf::column_view>(got_cudf_col_view.child_begin(), got_cudf_col_view.child_end())};
  CUDF_TEST_EXPECT_TABLES_EQUAL(got_cudf_table->view(), from_struct);
}

namespace {
ArrowDeviceArray as_host_device_array(nanoarrow::UniqueArray const& array)
{
  ArrowDeviceArray input{};
  memcpy(&input.array, array.get(), sizeof(ArrowArray));
  input.device_id   = -1;
  input.device_type = ARROW_DEVICE_CPU;
  return input;
}

}  // namespace

TEST_F(FromArrowHostDeviceTest, FixedSizeListColumn)
{
  constexpr int32_t width    = 3;
  constexpr int64_t num_rows = 4;
  std::vector<int64_t> values{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};

  auto expected_col =
    cudf::test::lists_column_wrapper<int64_t>{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}, {10, 11, 12}};
  cudf::table_view expected_table_view({expected_col});

  auto input_schema = make_struct_fixed_size_list_int64_schema(width, /*nullable=*/false);
  auto input_array  = make_struct_fixed_size_list_int64_array(input_schema.get(), values, num_rows);
  auto input        = as_host_device_array(input_array);

  auto got_cudf_table = cudf::from_arrow_host(input_schema.get(), &input);
  EXPECT_EQ(got_cudf_table->get_column(0).type(), cudf::data_type{cudf::type_id::LIST});
  CUDF_TEST_EXPECT_TABLES_EQUIVALENT(expected_table_view, got_cudf_table->view());

  ArrowDeviceArray direct_input;
  memcpy(&direct_input.array, input_array->children[0], sizeof(ArrowArray));
  direct_input.device_id   = -1;
  direct_input.device_type = ARROW_DEVICE_CPU;
  direct_input.sync_event  = nullptr;
  auto got_direct_col      = cudf::from_arrow_host_column(input_schema->children[0], &direct_input);
  EXPECT_EQ(got_direct_col->type(), cudf::data_type{cudf::type_id::LIST});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(expected_col, got_direct_col->view());

  auto got_cudf_col = cudf::from_arrow_host_column(input_schema.get(), &input);
  EXPECT_EQ(got_cudf_col->type(), cudf::data_type{cudf::type_id::STRUCT});
  auto got_cudf_col_view = got_cudf_col->view();
  cudf::table_view from_struct{
    std::vector<cudf::column_view>(got_cudf_col_view.child_begin(), got_cudf_col_view.child_end())};
  CUDF_TEST_EXPECT_TABLES_EQUAL(got_cudf_table->view(), from_struct);
}

TEST_F(FromArrowHostDeviceTest, FixedSizeListColumnNulls)
{
  constexpr int32_t width    = 2;
  constexpr int64_t num_rows = 4;
  // a null fixed-size-list row still occupies `width` child slots in Arrow. libcudf requires
  // null lists to be empty, so the copy drops the child values 3, 4, 7 and 8.
  std::vector<int64_t> values{1, 2, 3, 4, 5, 6, 7, 8};
  std::vector<uint8_t> list_validity{1, 0, 1, 0};
  auto expected =
    cudf::test::lists_column_wrapper<int64_t>({{1, 2}, {}, {5, 6}, {}}, list_validity.begin());

  auto input_schema = make_struct_fixed_size_list_int64_schema(width, /*nullable=*/true);
  auto input_array =
    make_struct_fixed_size_list_int64_array(input_schema.get(), values, num_rows, list_validity);
  auto input = as_host_device_array(input_array);

  auto got_cudf_table = cudf::from_arrow_host(input_schema.get(), &input);
  auto const got      = got_cudf_table->get_column(0).view();

  EXPECT_FALSE(cudf::has_nonempty_nulls(got));
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(expected, got);
}

TEST_F(FromArrowHostDeviceTest, ListColumnNonEmptyNulls)
{
  using LCW = cudf::test::lists_column_wrapper<int64_t>;

  nanoarrow::UniqueSchema schema;
  NANOARROW_THROW_NOT_OK(ArrowSchemaInitFromType(schema.get(), NANOARROW_TYPE_LIST));
  NANOARROW_THROW_NOT_OK(ArrowSchemaSetType(schema->children[0], NANOARROW_TYPE_INT64));

  // [[1], null, [4, 5], null, [7]], where the null rows span the child values 2, 3 and 6, which
  // Arrow allows
  auto array = get_nanoarrow_list_array<int64_t>(
    {1, 2, 3, 4, 5, 6, 7}, {0, 1, 3, 5, 6, 7}, {}, {1, 0, 1, 0, 1});
  NANOARROW_THROW_NOT_OK(
    ArrowArrayFinishBuilding(array.get(), NANOARROW_VALIDATION_LEVEL_NONE, nullptr));
  auto input = as_host_device_array(array);

  // The full array.
  {
    auto expected = LCW({{1}, {}, {4, 5}, {}, {7}}, cudf::test::iterators::nulls_at({1, 3}));
    auto got      = cudf::from_arrow_host_column(schema.get(), &input);
    EXPECT_FALSE(cudf::has_nonempty_nulls(got->view()));
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(expected, got->view());
  }

  // Rows 1 to 3, whose offsets start at a non-zero value.
  {
    input.array.offset = 1;
    input.array.length = 3;
    auto expected      = LCW({{}, {4, 5}, {}}, cudf::test::iterators::nulls_at({0, 2}));
    auto got           = cudf::from_arrow_host_column(schema.get(), &input);
    EXPECT_FALSE(cudf::has_nonempty_nulls(got->view()));
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(expected, got->view());
  }
}

TEST_F(FromArrowHostDeviceTest, FixedSizeListOfNullColumnNulls)
{
  nanoarrow::UniqueSchema schema;
  ArrowSchemaInit(schema.get());
  NANOARROW_THROW_NOT_OK(
    ArrowSchemaSetTypeFixedSize(schema.get(), NANOARROW_TYPE_FIXED_SIZE_LIST, 2));
  NANOARROW_THROW_NOT_OK(ArrowSchemaSetType(schema->children[0], NANOARROW_TYPE_NA));

  // [[null, null], null], where the null row spans two child slots
  nanoarrow::UniqueArray array;
  NANOARROW_THROW_NOT_OK(ArrowArrayInitFromSchema(array.get(), schema.get(), nullptr));
  NANOARROW_THROW_NOT_OK(ArrowArrayStartAppending(array.get()));
  NANOARROW_THROW_NOT_OK(ArrowArrayAppendNull(array->children[0], 2));
  NANOARROW_THROW_NOT_OK(ArrowArrayFinishElement(array.get()));
  NANOARROW_THROW_NOT_OK(ArrowArrayAppendNull(array.get(), 1));
  NANOARROW_THROW_NOT_OK(ArrowArrayFinishBuildingDefault(array.get(), nullptr));
  auto input = as_host_device_array(array);

  // gather does not support EMPTY columns yet, so the column keeps its non-empty nulls
  auto got = cudf::from_arrow_host_column(schema.get(), &input);
  EXPECT_EQ(got->null_count(), 1);
  auto const got_lists = cudf::lists_column_view(got->view());
  EXPECT_EQ(got_lists.child().type().id(), cudf::type_id::EMPTY);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(cudf::test::fixed_width_column_wrapper<int32_t>{0, 2, 4},
                                 got_lists.offsets());
}

TEST_F(FromArrowHostDeviceTest, StringColumnNonEmptyNulls)
{
  nanoarrow::UniqueSchema schema;
  NANOARROW_THROW_NOT_OK(ArrowSchemaInitFromType(schema.get(), NANOARROW_TYPE_STRING));

  // ["a", null, "d"], where the null row spans the characters "bc"
  nanoarrow::UniqueArray array;
  NANOARROW_THROW_NOT_OK(ArrowArrayInitFromSchema(array.get(), schema.get(), nullptr));
  NANOARROW_THROW_NOT_OK(ArrowArrayStartAppending(array.get()));
  for (auto const* str : {"a", "bc", "d"}) {
    NANOARROW_THROW_NOT_OK(ArrowArrayAppendString(array.get(), ArrowCharView(str)));
  }
  std::vector<int8_t> validity{1, 0, 1};
  ArrowBitmap bitmap;
  ArrowBitmapInit(&bitmap);
  NANOARROW_THROW_NOT_OK(ArrowBitmapReserve(&bitmap, validity.size()));
  ArrowBitmapAppendInt8Unsafe(&bitmap, validity.data(), validity.size());
  ArrowArraySetValidityBitmap(array.get(), &bitmap);
  array->null_count = 1;
  NANOARROW_THROW_NOT_OK(
    ArrowArrayFinishBuilding(array.get(), NANOARROW_VALIDATION_LEVEL_NONE, nullptr));
  auto input = as_host_device_array(array);

  auto expected = cudf::test::strings_column_wrapper({"a", "", "d"}, {true, false, true});
  auto got      = cudf::from_arrow_host_column(schema.get(), &input);
  EXPECT_FALSE(cudf::has_nonempty_nulls(got->view()));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, got->view());
}

TEST_F(FromArrowHostDeviceTest, StructWithNullFieldNonEmptyNulls)
{
  nanoarrow::UniqueSchema schema;
  ArrowSchemaInit(schema.get());
  NANOARROW_THROW_NOT_OK(ArrowSchemaSetTypeStruct(schema.get(), 2));
  NANOARROW_THROW_NOT_OK(ArrowSchemaSetType(schema->children[0], NANOARROW_TYPE_NA));
  NANOARROW_THROW_NOT_OK(ArrowSchemaSetName(schema->children[0], "a"));
  NANOARROW_THROW_NOT_OK(ArrowSchemaSetType(schema->children[1], NANOARROW_TYPE_LIST));
  NANOARROW_THROW_NOT_OK(ArrowSchemaSetName(schema->children[1], "b"));
  NANOARROW_THROW_NOT_OK(
    ArrowSchemaSetType(schema->children[1]->children[0], NANOARROW_TYPE_INT64));

  // {a: null, b: [1]}, {a: null, b: null}, {a: null, b: [4]}, where the null b row spans 2 and 3
  nanoarrow::UniqueArray array;
  NANOARROW_THROW_NOT_OK(ArrowArrayInitFromType(array.get(), NANOARROW_TYPE_STRUCT));
  NANOARROW_THROW_NOT_OK(ArrowArrayAllocateChildren(array.get(), 2));
  NANOARROW_THROW_NOT_OK(ArrowArrayInitFromType(array->children[0], NANOARROW_TYPE_NA));
  array->children[0]->length     = 3;
  array->children[0]->null_count = 3;
  get_nanoarrow_list_array<int64_t>({1, 2, 3, 4}, {0, 1, 3, 4}, {}, {1, 0, 1})
    .move(array->children[1]);
  array->length = 3;
  NANOARROW_THROW_NOT_OK(
    ArrowArrayFinishBuilding(array.get(), NANOARROW_VALIDATION_LEVEL_NONE, nullptr));
  auto input = as_host_device_array(array);

  // gather does not support EMPTY columns yet, so b keeps its non-empty nulls
  auto expected_b =
    cudf::test::lists_column_wrapper<int64_t>({{1}, {}, {4}}, cudf::test::iterators::null_at(1));
  auto got = cudf::from_arrow_host_column(schema.get(), &input);
  EXPECT_EQ(got->view().child(0).type().id(), cudf::type_id::EMPTY);
  EXPECT_EQ(got->view().child(0).size(), 3);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*cudf::purge_nonempty_nulls(got->view().child(1)),
                                      expected_b);
}

TEST_F(FromArrowHostDeviceTest, FixedSizeListColumnNullsSliced)
{
  constexpr int32_t width    = 3;
  constexpr int64_t num_rows = 4;
  std::vector<int64_t> values{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
  std::vector<uint8_t> list_validity{1, 0, 1, 0};
  auto expected =
    cudf::test::lists_column_wrapper<int64_t>({{}, {7, 8, 9}}, cudf::test::iterators::null_at(0));

  auto input_schema = make_struct_fixed_size_list_int64_schema(width, /*nullable=*/true);
  auto input_array =
    make_struct_fixed_size_list_int64_array(input_schema.get(), values, num_rows, list_validity);
  auto input = as_host_device_array(input_array);
  slice_host_nanoarrow(&input.array, 1, 3);

  auto got_cudf_table = cudf::from_arrow_host(input_schema.get(), &input);
  auto const got      = got_cudf_table->get_column(0).view();
  EXPECT_FALSE(cudf::has_nonempty_nulls(got));
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(expected, got);
}

TEST_F(FromArrowHostDeviceTest, FixedSizeListColumnSliced)
{
  constexpr int32_t width    = 3;
  constexpr int64_t num_rows = 4;
  std::vector<int64_t> values{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};

  auto full_col =
    cudf::test::lists_column_wrapper<int64_t>{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}, {10, 11, 12}};
  auto sliced = cudf::slice(full_col, {1, 3});
  cudf::table_view expected_table_view({sliced.front()});

  auto input_schema = make_struct_fixed_size_list_int64_schema(width, /*nullable=*/false);
  auto input_array  = make_struct_fixed_size_list_int64_array(input_schema.get(), values, num_rows);
  auto input        = as_host_device_array(input_array);
  // this is what catches an incorrect `input->offset * width`, since the child range must
  // start at row 1 * width rather than at zero
  slice_host_nanoarrow(&input.array, 1, 3);

  auto got_cudf_table = cudf::from_arrow_host(input_schema.get(), &input);
  CUDF_TEST_EXPECT_TABLES_EQUIVALENT(expected_table_view, got_cudf_table->view());
}

TEST_F(FromArrowHostDeviceTest, FixedSizeListColumnZeroLength)
{
  constexpr int32_t width = 3;

  auto expected_col = cudf::test::lists_column_wrapper<int64_t>{};
  cudf::table_view expected_table_view({expected_col});

  auto input_schema = make_struct_fixed_size_list_int64_schema(width, /*nullable=*/false);
  auto input_array  = make_struct_fixed_size_list_int64_array(input_schema.get(), {}, 0);
  auto input        = as_host_device_array(input_array);

  auto got_cudf_table = cudf::from_arrow_host(input_schema.get(), &input);
  EXPECT_EQ(got_cudf_table->num_rows(), 0);
  EXPECT_EQ(got_cudf_table->get_column(0).type(), cudf::data_type{cudf::type_id::LIST});
  CUDF_TEST_EXPECT_TABLES_EQUIVALENT(expected_table_view, got_cudf_table->view());
}

TEST_F(FromArrowHostDeviceTest, FixedSizeListColumnZeroWidth)
{
  constexpr cudf::size_type num_rows = 3;
  auto offsets  = cudf::test::fixed_width_column_wrapper<int32_t>{0, 0, 0, 0}.release();
  auto child    = cudf::test::fixed_width_column_wrapper<int64_t>{}.release();
  auto expected = cudf::make_lists_column(num_rows,
                                          std::move(offsets),
                                          std::move(child),
                                          0,
                                          cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

  // nanoarrow's schema builder rejects width zero, but ArrowSchemaView accepts it from a
  // foreign producer. Replace a normally constructed fixed-size-list format to exercise it.
  auto input_schema = make_struct_fixed_size_list_int64_schema(1, /*nullable=*/false);
  NANOARROW_THROW_NOT_OK(ArrowSchemaSetFormat(input_schema->children[0], "+w:0"));
  auto input_array = make_struct_fixed_size_list_int64_array(input_schema.get(), {}, num_rows);
  auto input       = as_host_device_array(input_array);

  auto result = cudf::from_arrow_host(input_schema.get(), &input);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected->view(), result->get_column(0));
}

TEST_F(FromArrowHostDeviceTest, FixedSizeListColumnLarge)
{
  constexpr int32_t width = 2;

  constexpr cudf::size_type num_rows = 1025;
  std::vector<int64_t> values(num_rows * width);
  std::iota(values.begin(), values.end(), int64_t{0});
  std::vector<int32_t> offsets(num_rows + 1);
  for (cudf::size_type i = 0; i <= num_rows; ++i) {
    offsets[i] = static_cast<int32_t>(i) * width;
  }

  auto expected_offsets =
    cudf::test::fixed_width_column_wrapper<int32_t>(offsets.begin(), offsets.end());
  auto expected_child =
    cudf::test::fixed_width_column_wrapper<int64_t>(values.begin(), values.end());

  auto input_schema = make_struct_fixed_size_list_int64_schema(width, /*nullable=*/false);
  auto input_array  = make_struct_fixed_size_list_int64_array(input_schema.get(), values, num_rows);
  auto input        = as_host_device_array(input_array);

  auto result       = cudf::from_arrow_host(input_schema.get(), &input);
  auto result_lists = cudf::lists_column_view{result->get_column(0)};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected_offsets, result_lists.offsets());
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected_child, result_lists.child());
}

TEST_F(FromArrowHostDeviceTest, FixedSizeListInvalidBounds)
{
  auto input_schema = make_struct_fixed_size_list_int64_schema(3, /*nullable=*/false);
  auto input_array  = make_struct_fixed_size_list_int64_array(input_schema.get(), {1, 2, 3}, 1);

  ArrowDeviceArray input;
  memcpy(&input.array, input_array->children[0], sizeof(ArrowArray));
  input.device_id   = -1;
  input.device_type = ARROW_DEVICE_CPU;
  input.sync_event  = nullptr;

  input.array.offset = -1;
  EXPECT_THROW(cudf::from_arrow_host_column(input_schema->children[0], &input),
               std::invalid_argument);

  input.array.offset = 0;
  input.array.length = -1;
  EXPECT_THROW(cudf::from_arrow_host_column(input_schema->children[0], &input),
               std::invalid_argument);

  input.array.length = std::numeric_limits<cudf::size_type>::max();
  EXPECT_THROW(cudf::from_arrow_host_column(input_schema->children[0], &input),
               std::overflow_error);

  input.array.offset = std::numeric_limits<int64_t>::max();
  input.array.length = 1;
  EXPECT_THROW(cudf::from_arrow_host_column(input_schema->children[0], &input),
               std::overflow_error);

  input.array.offset = std::numeric_limits<int64_t>::max() / 3 + 1;
  input.array.length = 1;
  EXPECT_THROW(cudf::from_arrow_host_column(input_schema->children[0], &input),
               std::overflow_error);

  input.array.offset              = 0;
  input.array.length              = 1;
  input.array.children[0]->length = 2;
  EXPECT_THROW(cudf::from_arrow_host_column(input_schema->children[0], &input),
               std::invalid_argument);
}

TEST_F(FromArrowHostDeviceTest, SpoofedRowCounts)
{
  // The row count checks run before any buffer is read, so arrays of a single row whose length
  // claims more rows exercise them without large allocations.
  constexpr auto max_rows = static_cast<int64_t>(std::numeric_limits<cudf::size_type>::max());

  auto make_schema = [](ArrowType type) {
    nanoarrow::UniqueSchema schema;
    NANOARROW_THROW_NOT_OK(ArrowSchemaInitFromType(schema.get(), type));
    if (type == NANOARROW_TYPE_LIST || type == NANOARROW_TYPE_LARGE_LIST) {
      NANOARROW_THROW_NOT_OK(ArrowSchemaSetType(schema->children[0], NANOARROW_TYPE_INT32));
    }
    return schema;
  };
  auto make_array = [](ArrowSchema const* schema) {
    nanoarrow::UniqueArray array;
    NANOARROW_THROW_NOT_OK(ArrowArrayInitFromSchema(array.get(), schema, nullptr));
    NANOARROW_THROW_NOT_OK(ArrowArrayStartAppending(array.get()));
    NANOARROW_THROW_NOT_OK(ArrowArrayAppendEmpty(array.get(), 1));
    NANOARROW_THROW_NOT_OK(
      ArrowArrayFinishBuilding(array.get(), NANOARROW_VALIDATION_LEVEL_MINIMAL, nullptr));
    return array;
  };
  auto convert_with_length = [&](ArrowType type, int64_t length) {
    auto schema        = make_schema(type);
    auto array         = make_array(schema.get());
    auto input         = as_host_device_array(array);
    input.array.length = length;
    return cudf::from_arrow_host_column(schema.get(), &input);
  };

  EXPECT_THROW(convert_with_length(NANOARROW_TYPE_INT32, -1), std::invalid_argument);
  EXPECT_THROW(convert_with_length(NANOARROW_TYPE_INT32, max_rows + 1), std::overflow_error);
  // A column of `max_rows` rows fits, but its offsets child of `max_rows + 1` rows does not.
  EXPECT_THROW(convert_with_length(NANOARROW_TYPE_STRING, max_rows), std::overflow_error);
  EXPECT_THROW(convert_with_length(NANOARROW_TYPE_LIST, max_rows), std::overflow_error);
  EXPECT_THROW(convert_with_length(NANOARROW_TYPE_LARGE_LIST, max_rows), std::overflow_error);

  // A large list whose child has more rows than the int32 offsets of a cudf list can address.
  {
    auto schema = make_schema(NANOARROW_TYPE_LARGE_LIST);
    auto array  = make_array(schema.get());
    auto input  = as_host_device_array(array);
    std::array<int64_t, 2> offsets{0, max_rows + 1};
    std::array<void const*, 2> buffers{nullptr, offsets.data()};
    input.array.buffers = buffers.data();
    EXPECT_THROW(cudf::from_arrow_host_column(schema.get(), &input), std::overflow_error);
  }

  // A table without columns takes its row count from the struct length.
  {
    nanoarrow::UniqueSchema schema;
    ArrowSchemaInit(schema.get());
    NANOARROW_THROW_NOT_OK(ArrowSchemaSetTypeStruct(schema.get(), 0));
    auto array         = make_array(schema.get());
    auto input         = as_host_device_array(array);
    input.array.length = max_rows + 1;
    EXPECT_THROW(cudf::from_arrow_host(schema.get(), &input), std::overflow_error);
  }
}

TEST_F(FromArrowHostDeviceTest, LargeListSlicedOffsets)
{
  using LCW = cudf::test::lists_column_wrapper<int32_t>;

  nanoarrow::UniqueSchema schema;
  NANOARROW_THROW_NOT_OK(ArrowSchemaInitFromType(schema.get(), NANOARROW_TYPE_LARGE_LIST));
  NANOARROW_THROW_NOT_OK(ArrowSchemaSetType(schema->children[0], NANOARROW_TYPE_INT32));

  // Rows: [2, 3], [], [4, 5, 6], [7, 8, 9], []. The int64 offsets are {0, 2, 2, 5, 8, 8}, so the
  // slice below starts at a non-zero offset and has to be rebased to zero.
  nanoarrow::UniqueArray array;
  NANOARROW_THROW_NOT_OK(ArrowArrayInitFromSchema(array.get(), schema.get(), nullptr));
  NANOARROW_THROW_NOT_OK(ArrowArrayStartAppending(array.get()));
  for (auto const& row : std::vector<std::vector<int32_t>>{{2, 3}, {}, {4, 5, 6}, {7, 8, 9}, {}}) {
    for (auto const value : row) {
      NANOARROW_THROW_NOT_OK(ArrowArrayAppendInt(array->children[0], value));
    }
    NANOARROW_THROW_NOT_OK(ArrowArrayFinishElement(array.get()));
  }
  NANOARROW_THROW_NOT_OK(
    ArrowArrayFinishBuilding(array.get(), NANOARROW_VALIDATION_LEVEL_MINIMAL, nullptr));

  auto input = as_host_device_array(array);

  // The full array.
  {
    auto expected = LCW{{2, 3}, {}, {4, 5, 6}, {7, 8, 9}, {}};
    auto got      = cudf::from_arrow_host_column(schema.get(), &input);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(expected, got->view());
  }

  // Rows 1 to 3.
  {
    input.array.offset = 1;
    input.array.length = 3;
    auto expected      = LCW{{}, {4, 5, 6}, {7, 8, 9}};
    auto got           = cudf::from_arrow_host_column(schema.get(), &input);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(expected, got->view());
  }
}

TEST_F(FromArrowHostDeviceTest, StructColumn)
{
  // Create cudf table
  auto nested_type_field_names =
    std::vector<std::vector<std::string>>{{"string", "integral", "bool", "nested_list", "struct"}};
  auto str_col =
    cudf::test::strings_column_wrapper{
      "Samuel Vimes", "Carrot Ironfoundersson", "Angua von Überwald"}
      .release();
  auto str_col2 =
    cudf::test::strings_column_wrapper{{"CUDF", "ROCKS", "EVERYWHERE"}, {0, 1, 0}}.release();
  int num_rows{str_col->size()};
  auto int_col = cudf::test::fixed_width_column_wrapper<int32_t, int32_t>{{48, 27, 25}}.release();
  auto int_col2 =
    cudf::test::fixed_width_column_wrapper<int32_t, int32_t>{{12, 24, 47}, {1, 0, 1}}.release();
  auto bool_col = cudf::test::fixed_width_column_wrapper<bool>{{true, true, false}}.release();
  using LCW     = cudf::test::lists_column_wrapper<int64_t>;
  auto list_col = LCW{{{1, 2}, {3, 4}, {5}}, {{6}}, {{7}, {8, 9}}}.release();
  vector_of_columns cols2;
  cols2.push_back(std::move(str_col2));
  cols2.push_back(std::move(int_col2));
  auto [null_mask, null_count] =
    cudf::bools_to_mask(cudf::test::fixed_width_column_wrapper<bool>{{true, true, false}});
  auto sub_struct_col =
    cudf::make_structs_column(num_rows, std::move(cols2), null_count, std::move(*null_mask));
  vector_of_columns cols;
  cols.push_back(std::move(str_col));
  cols.push_back(std::move(int_col));
  cols.push_back(std::move(bool_col));
  cols.push_back(std::move(list_col));
  cols.push_back(std::move(sub_struct_col));

  auto struct_col = cudf::make_structs_column(
    num_rows, std::move(cols), 0, cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
  cudf::table_view expected_table_view({struct_col->view()});

  // Create name metadata
  auto sub_metadata          = cudf::column_metadata{"struct"};
  sub_metadata.children_meta = {{"string2"}, {"integral2"}};
  auto metadata              = cudf::column_metadata{"a"};
  metadata.children_meta     = {{"string"}, {"integral"}, {"bool"}, {"nested_list"}, sub_metadata};

  // create the equivalent arrow schema using nanoarrow
  nanoarrow::UniqueSchema input_schema;
  ArrowSchemaInit(input_schema.get());
  NANOARROW_THROW_NOT_OK(ArrowSchemaSetTypeStruct(input_schema.get(), 1));

  ArrowSchemaInit(input_schema->children[0]);
  NANOARROW_THROW_NOT_OK(ArrowSchemaSetTypeStruct(input_schema->children[0], 5));
  NANOARROW_THROW_NOT_OK(ArrowSchemaSetName(input_schema->children[0], "a"));
  input_schema->children[0]->flags = 0;

  auto child = input_schema->children[0];
  NANOARROW_THROW_NOT_OK(ArrowSchemaInitFromType(child->children[0], NANOARROW_TYPE_STRING));
  NANOARROW_THROW_NOT_OK(ArrowSchemaSetName(child->children[0], "string"));
  child->children[0]->flags = 0;

  NANOARROW_THROW_NOT_OK(ArrowSchemaInitFromType(child->children[1], NANOARROW_TYPE_INT32));
  NANOARROW_THROW_NOT_OK(ArrowSchemaSetName(child->children[1], "integral"));
  child->children[1]->flags = 0;

  NANOARROW_THROW_NOT_OK(ArrowSchemaInitFromType(child->children[2], NANOARROW_TYPE_BOOL));
  NANOARROW_THROW_NOT_OK(ArrowSchemaSetName(child->children[2], "bool"));
  child->children[2]->flags = 0;

  NANOARROW_THROW_NOT_OK(ArrowSchemaInitFromType(child->children[3], NANOARROW_TYPE_LIST));
  NANOARROW_THROW_NOT_OK(ArrowSchemaSetName(child->children[3], "nested_list"));
  child->children[3]->flags = 0;
  NANOARROW_THROW_NOT_OK(
    ArrowSchemaInitFromType(child->children[3]->children[0], NANOARROW_TYPE_LIST));
  NANOARROW_THROW_NOT_OK(ArrowSchemaSetName(child->children[3]->children[0], "element"));
  child->children[3]->children[0]->flags = 0;
  NANOARROW_THROW_NOT_OK(
    ArrowSchemaInitFromType(child->children[3]->children[0]->children[0], NANOARROW_TYPE_INT64));
  NANOARROW_THROW_NOT_OK(
    ArrowSchemaSetName(child->children[3]->children[0]->children[0], "element"));
  child->children[3]->children[0]->children[0]->flags = 0;

  ArrowSchemaInit(child->children[4]);
  NANOARROW_THROW_NOT_OK(ArrowSchemaSetTypeStruct(child->children[4], 2));
  NANOARROW_THROW_NOT_OK(ArrowSchemaSetName(child->children[4], "struct"));

  NANOARROW_THROW_NOT_OK(
    ArrowSchemaInitFromType(child->children[4]->children[0], NANOARROW_TYPE_STRING));
  NANOARROW_THROW_NOT_OK(ArrowSchemaSetName(child->children[4]->children[0], "string2"));
  NANOARROW_THROW_NOT_OK(
    ArrowSchemaInitFromType(child->children[4]->children[1], NANOARROW_TYPE_INT32));
  NANOARROW_THROW_NOT_OK(ArrowSchemaSetName(child->children[4]->children[1], "integral2"));

  // create nanoarrow table
  // first our underlying arrays
  std::vector<std::string> str{"Samuel Vimes", "Carrot Ironfoundersson", "Angua von Überwald"};
  std::vector<std::string> str2{"CUDF", "ROCKS", "EVERYWHERE"};
  auto str_array  = get_nanoarrow_array<cudf::string_view>(str);
  auto int_array  = get_nanoarrow_array<int32_t>({48, 27, 25});
  auto str2_array = get_nanoarrow_array<cudf::string_view>(str2, {0, 1, 0});
  auto int2_array = get_nanoarrow_array<int32_t, uint8_t>({12, 24, 47}, {1, 0, 1});
  auto bool_array = get_nanoarrow_array<bool>({true, true, false});
  auto list_arr =
    get_nanoarrow_list_array<int64_t>({1, 2, 3, 4, 5, 6, 7, 8, 9}, {0, 2, 4, 5, 6, 7, 9});
  std::vector<int32_t> offset{0, 3, 4, 6};

  // create the struct array
  nanoarrow::UniqueArray input_array;
  NANOARROW_THROW_NOT_OK(ArrowArrayInitFromSchema(input_array.get(), input_schema.get(), nullptr));

  input_array->length = expected_table_view.num_rows();

  auto array_a        = input_array->children[0];
  auto view_a         = expected_table_view.column(0);
  array_a->length     = view_a.size();
  array_a->null_count = view_a.null_count();
  // populate the children of our struct by moving them from the original arrays
  str_array.move(array_a->children[0]);
  int_array.move(array_a->children[1]);
  bool_array.move(array_a->children[2]);

  array_a->children[3]->length     = expected_table_view.num_rows();
  array_a->children[3]->null_count = 0;
  auto offset_buf                  = ArrowArrayBuffer(array_a->children[3], 1);
  EXPECT_EQ(
    NANOARROW_OK,
    ArrowBufferAppend(
      offset_buf, reinterpret_cast<void const*>(offset.data()), offset.size() * sizeof(int32_t)));

  list_arr.move(array_a->children[3]->children[0]);

  // set our struct bitmap validity mask
  ArrowBitmap mask;
  ArrowBitmapInit(&mask);
  NANOARROW_THROW_NOT_OK(ArrowBitmapReserve(&mask, 3));
  NANOARROW_THROW_NOT_OK(ArrowBitmapAppend(&mask, 1, 2));
  NANOARROW_THROW_NOT_OK(ArrowBitmapAppend(&mask, 0, 1));

  auto array_struct = array_a->children[4];
  auto view_struct  = view_a.child(4);
  ArrowArraySetValidityBitmap(array_struct, &mask);
  array_struct->null_count = view_struct.null_count();
  array_struct->length     = view_struct.size();

  str2_array.move(array_struct->children[0]);
  int2_array.move(array_struct->children[1]);

  NANOARROW_THROW_NOT_OK(
    ArrowArrayFinishBuilding(input_array.get(), NANOARROW_VALIDATION_LEVEL_NONE, nullptr));

  ArrowDeviceArray input;
  memcpy(&input.array, input_array.get(), sizeof(ArrowArray));
  input.device_id   = -1;
  input.device_type = ARROW_DEVICE_CPU;

  // test we get the expected cudf::table from the arrow host memory data
  auto got_cudf_table = cudf::from_arrow_host(input_schema.get(), &input);
  CUDF_TEST_EXPECT_TABLES_EQUIVALENT(expected_table_view, got_cudf_table->view());

  // test we get the expected cudf struct column
  auto got_cudf_col = cudf::from_arrow_host_column(input_schema.get(), &input);
  EXPECT_EQ(got_cudf_col->type(), cudf::data_type{cudf::type_id::STRUCT});
  auto got_cudf_col_view = got_cudf_col->view();
  cudf::table_view from_struct{
    std::vector<cudf::column_view>(got_cudf_col_view.child_begin(), got_cudf_col_view.child_end())};
  CUDF_TEST_EXPECT_TABLES_EQUAL(got_cudf_table->view(), from_struct);
}

TEST_F(FromArrowHostDeviceTest, DictionaryIndicesType)
{
  // test dictionary arrays with different index types
  // cudf asserts that the index type must be unsigned
  auto array1 =
    get_nanoarrow_dict_array<int64_t, int8_t>({1, 2, 5, 7}, {0, 1, 2, 1, 3}, {1, 0, 1, 1, 1});
  auto array2 =
    get_nanoarrow_dict_array<int64_t, int16_t>({1, 2, 5, 7}, {0, 1, 2, 1, 3}, {1, 0, 1, 1, 1});
  auto array3 =
    get_nanoarrow_dict_array<int64_t, int64_t>({1, 2, 5, 7}, {0, 1, 2, 1, 3}, {1, 0, 1, 1, 1});

  // create equivalent cudf dictionary columns
  auto keys_col = cudf::test::fixed_width_column_wrapper<int64_t>({1, 2, 5, 7});
  auto ind1_col = cudf::test::fixed_width_column_wrapper<int8_t>({0, 1, 2, 1, 3}, {1, 0, 1, 1, 1});
  auto ind2_col = cudf::test::fixed_width_column_wrapper<int16_t>({0, 1, 2, 1, 3}, {1, 0, 1, 1, 1});
  auto ind3_col = cudf::test::fixed_width_column_wrapper<int64_t>({0, 1, 2, 1, 3}, {1, 0, 1, 1, 1});

  vector_of_columns columns;
  columns.emplace_back(cudf::make_dictionary_column(keys_col, ind1_col));
  columns.emplace_back(cudf::make_dictionary_column(keys_col, ind2_col));
  columns.emplace_back(cudf::make_dictionary_column(keys_col, ind3_col));

  cudf::table expected_table(std::move(columns));

  nanoarrow::UniqueSchema input_schema;
  ArrowSchemaInit(input_schema.get());
  NANOARROW_THROW_NOT_OK(ArrowSchemaSetTypeStruct(input_schema.get(), 3));

  NANOARROW_THROW_NOT_OK(ArrowSchemaInitFromType(input_schema->children[0], NANOARROW_TYPE_INT8));
  NANOARROW_THROW_NOT_OK(ArrowSchemaSetName(input_schema->children[0], "a"));
  NANOARROW_THROW_NOT_OK(ArrowSchemaAllocateDictionary(input_schema->children[0]));
  NANOARROW_THROW_NOT_OK(
    ArrowSchemaInitFromType(input_schema->children[0]->dictionary, NANOARROW_TYPE_INT64));

  NANOARROW_THROW_NOT_OK(ArrowSchemaInitFromType(input_schema->children[1], NANOARROW_TYPE_INT16));
  NANOARROW_THROW_NOT_OK(ArrowSchemaSetName(input_schema->children[1], "b"));
  NANOARROW_THROW_NOT_OK(ArrowSchemaAllocateDictionary(input_schema->children[1]));
  NANOARROW_THROW_NOT_OK(
    ArrowSchemaInitFromType(input_schema->children[1]->dictionary, NANOARROW_TYPE_INT64));

  NANOARROW_THROW_NOT_OK(ArrowSchemaInitFromType(input_schema->children[2], NANOARROW_TYPE_INT64));
  NANOARROW_THROW_NOT_OK(ArrowSchemaSetName(input_schema->children[2], "c"));
  NANOARROW_THROW_NOT_OK(ArrowSchemaAllocateDictionary(input_schema->children[2]));
  NANOARROW_THROW_NOT_OK(
    ArrowSchemaInitFromType(input_schema->children[2]->dictionary, NANOARROW_TYPE_INT64));

  nanoarrow::UniqueArray input_array;
  NANOARROW_THROW_NOT_OK(ArrowArrayInitFromSchema(input_array.get(), input_schema.get(), nullptr));
  input_array->length     = expected_table.num_rows();
  input_array->null_count = 0;

  array1.move(input_array->children[0]);
  array2.move(input_array->children[1]);
  array3.move(input_array->children[2]);

  NANOARROW_THROW_NOT_OK(
    ArrowArrayFinishBuilding(input_array.get(), NANOARROW_VALIDATION_LEVEL_NONE, nullptr));

  ArrowDeviceArray input;
  memcpy(&input.array, input_array.get(), sizeof(ArrowArray));
  input.device_id   = -1;
  input.device_type = ARROW_DEVICE_CPU;

  // test we get the expected cudf table when we convert from Arrow host memory
  auto got_cudf_table = cudf::from_arrow_host(input_schema.get(), &input);
  CUDF_TEST_EXPECT_TABLES_EQUAL(expected_table.view(), got_cudf_table->view());

  // test we get the expected cudf::column as a struct column
  auto got_cudf_col = cudf::from_arrow_host_column(input_schema.get(), &input);
  EXPECT_EQ(got_cudf_col->type(), cudf::data_type{cudf::type_id::STRUCT});
  auto got_cudf_col_view = got_cudf_col->view();
  cudf::table_view from_struct{
    std::vector<cudf::column_view>(got_cudf_col_view.child_begin(), got_cudf_col_view.child_end())};
  CUDF_TEST_EXPECT_TABLES_EQUAL(got_cudf_table->view(), from_struct);
}

TEST_F(FromArrowHostDeviceTest, StringViewType)
{
  auto data = std::vector<std::string>({"hello",
                                        "worldy",
                                        "much longer string",
                                        "",
                                        "another even longer string",
                                        "",
                                        "other string"});

  auto validity = std::vector<bool>{true, true, true, false, true, true, true};

  ArrowArray input;
  NANOARROW_THROW_NOT_OK(ArrowArrayInitFromType(&input, NANOARROW_TYPE_STRING_VIEW));
  NANOARROW_THROW_NOT_OK(ArrowArrayStartAppending(&input));

  // Set up validity bitmap
  ArrowBitmap validity_bitmap;
  ArrowBitmapInit(&validity_bitmap);
  NANOARROW_THROW_NOT_OK(ArrowBitmapReserve(&validity_bitmap, validity.size()));

  for (size_t i = 0; i < data.size(); ++i) {
    if (validity[i]) {
      auto item = ArrowStringView{data[i].c_str(), static_cast<int64_t>(data[i].size())};
      NANOARROW_THROW_NOT_OK(ArrowArrayAppendString(&input, item));
      NANOARROW_THROW_NOT_OK(ArrowBitmapAppend(&validity_bitmap, 1, 1));
    } else {
      NANOARROW_THROW_NOT_OK(ArrowArrayAppendNull(&input, 1));
      NANOARROW_THROW_NOT_OK(ArrowBitmapAppend(&validity_bitmap, 0, 1));
    }
  }

  // Set the validity bitmap on the array
  ArrowArraySetValidityBitmap(&input, &validity_bitmap);
  input.null_count = std::count(validity.begin(), validity.end(), false);

  NANOARROW_THROW_NOT_OK(
    ArrowArrayFinishBuilding(&input, NANOARROW_VALIDATION_LEVEL_NONE, nullptr));

  ArrowSchema schema;
  NANOARROW_THROW_NOT_OK(ArrowSchemaInitFromType(&schema, NANOARROW_TYPE_STRING_VIEW));

  auto result = cudf::from_arrow_column(&schema, &input);

  auto expected = cudf::test::strings_column_wrapper(data.begin(), data.end(), validity.begin());
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->view(), expected);

  // test with sliced (and include a null row)
  slice_host_nanoarrow(&input, 2, 4);
  auto sliced_result = cudf::from_arrow_column(&schema, &input);
  auto sliced_expected =
    cudf::test::strings_column_wrapper(data.begin() + 2, data.begin() + 4, validity.begin() + 2);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(sliced_result->view(), sliced_expected);
}

struct FromArrowHostDeviceTestSlice
  : public FromArrowHostDeviceTest,
    public ::testing::WithParamInterface<std::tuple<cudf::size_type, cudf::size_type>> {};

TEST_P(FromArrowHostDeviceTestSlice, SliceTest)
{
  auto [table, schema, array] = get_nanoarrow_host_tables(10000);
  auto cudf_table_view        = table->view();
  auto const [start, end]     = GetParam();

  auto sliced_cudf_table   = cudf::slice(cudf_table_view, {start, end})[0];
  auto expected_cudf_table = cudf::table{sliced_cudf_table};
  slice_host_nanoarrow(array.get(), start, end);

  ArrowDeviceArray input;
  memcpy(&input.array, array.get(), sizeof(ArrowArray));
  input.device_id   = -1;
  input.device_type = ARROW_DEVICE_CPU;

  auto got_cudf_table = cudf::from_arrow_host(schema.get(), &input);

  if (got_cudf_table->num_rows() == 0 and sliced_cudf_table.num_rows() == 0) {
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(expected_cudf_table.view(), got_cudf_table->view());

    auto got_cudf_col = cudf::from_arrow_host_column(schema.get(), &input);
    EXPECT_EQ(got_cudf_col->type(), cudf::data_type{cudf::type_id::STRUCT});
    auto got_cudf_col_view = got_cudf_col->view();
    cudf::table_view from_struct{std::vector<cudf::column_view>(got_cudf_col_view.child_begin(),
                                                                got_cudf_col_view.child_end())};
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(got_cudf_table->view(), from_struct);
  } else {
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(expected_cudf_table.view(), got_cudf_table->view());

    auto got_cudf_col = cudf::from_arrow_host_column(schema.get(), &input);
    EXPECT_EQ(got_cudf_col->type(), cudf::data_type{cudf::type_id::STRUCT});
    auto got_cudf_col_view = got_cudf_col->view();
    cudf::table_view from_struct{std::vector<cudf::column_view>(got_cudf_col_view.child_begin(),
                                                                got_cudf_col_view.child_end())};
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(got_cudf_table->view(), from_struct);
  }
}

INSTANTIATE_TEST_CASE_P(FromArrowHostDeviceTest,
                        FromArrowHostDeviceTestSlice,
                        ::testing::Values(std::make_tuple(0, 10000),
                                          std::make_tuple(2912, 2915),
                                          std::make_tuple(100, 3000),
                                          std::make_tuple(0, 0),
                                          std::make_tuple(0, 3000),
                                          std::make_tuple(10000, 10000)));

namespace {
template <typename IndexType>
std::unique_ptr<cudf::column> dictionary_from_arrow_host(std::vector<int64_t> const& keys,
                                                         std::vector<IndexType> const& indices,
                                                         std::vector<uint8_t> const& validity,
                                                         int64_t offset = 0)
{
  nanoarrow::UniqueSchema schema;
  NANOARROW_THROW_NOT_OK(
    ArrowSchemaInitFromType(schema.get(), nanoarrow_storage_type<IndexType>::type));
  NANOARROW_THROW_NOT_OK(ArrowSchemaAllocateDictionary(schema.get()));
  NANOARROW_THROW_NOT_OK(ArrowSchemaInitFromType(schema->dictionary, NANOARROW_TYPE_INT64));

  auto array = get_nanoarrow_dict_array<int64_t, IndexType>(keys, indices, validity);
  NANOARROW_THROW_NOT_OK(
    ArrowArrayFinishBuilding(array.get(), NANOARROW_VALIDATION_LEVEL_NONE, nullptr));
  slice_host_nanoarrow(array.get(), offset, static_cast<int64_t>(indices.size()));

  ArrowDeviceArray input;
  memcpy(&input.array, array.get(), sizeof(ArrowArray));
  input.device_id   = -1;
  input.device_type = ARROW_DEVICE_CPU;
  return cudf::from_arrow_host_column(schema.get(), &input);
}

template <typename SignedType>
std::unique_ptr<cudf::column> expected_dictionary(std::vector<int64_t> const& keys,
                                                  std::vector<SignedType> const& indices,
                                                  std::vector<uint8_t> const& validity)
{
  auto keys_col    = cudf::test::fixed_width_column_wrapper<int64_t>(keys.begin(), keys.end());
  auto indices_col = cudf::test::fixed_width_column_wrapper<SignedType>(
    indices.begin(), indices.end(), validity.begin());
  return cudf::make_dictionary_column(keys_col, indices_col);
}

std::vector<int64_t> sequential_keys(int64_t num_keys)
{
  std::vector<int64_t> keys(num_keys);
  std::iota(keys.begin(), keys.end(), int64_t{0});
  return keys;
}

}  // namespace

template <typename T>
struct FromArrowHostDictionaryUnsignedIndicesTest : public cudf::test::BaseFixture {};

using UnsignedIndexTypes = cudf::test::Types<uint8_t, uint16_t, uint32_t>;
TYPED_TEST_SUITE(FromArrowHostDictionaryUnsignedIndicesTest, UnsignedIndexTypes);

TYPED_TEST(FromArrowHostDictionaryUnsignedIndicesTest, SameWidthWhenKeysFit)
{
  using IndexType  = TypeParam;
  using SignedType = cuda::std::make_signed_t<IndexType>;
  std::vector<int64_t> keys{10, 20, 30, 40};
  std::vector<uint8_t> validity{1, 0, 1, 1, 1};

  auto got =
    dictionary_from_arrow_host<IndexType>(keys, std::vector<IndexType>{3, 0, 1, 2, 3}, validity);

  auto expected =
    expected_dictionary<SignedType>(keys, std::vector<SignedType>{3, 0, 1, 2, 3}, validity);
  EXPECT_EQ(cudf::dictionary_column_view(got->view()).indices().type(),
            cudf::data_type{cudf::type_to_id<SignedType>()});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected->view(), got->view());
}

TYPED_TEST(FromArrowHostDictionaryUnsignedIndicesTest, AllNullWithNoKeysKeepsRows)
{
  using IndexType  = TypeParam;
  using SignedType = cuda::std::make_signed_t<IndexType>;
  std::vector<uint8_t> validity{0, 0, 0};

  auto got = dictionary_from_arrow_host<IndexType>({}, std::vector<IndexType>{0, 0, 0}, validity);

  EXPECT_EQ(got->size(), 3);
  EXPECT_EQ(got->null_count(), 3);
  EXPECT_EQ(cudf::dictionary_column_view(got->view()).indices().type(),
            cudf::data_type{cudf::type_to_id<SignedType>()});
}

template <typename T>
struct FromArrowHostDictionaryNarrowIndicesTest : public cudf::test::BaseFixture {};

using NarrowUnsignedIndexTypes = cudf::test::Types<uint8_t, uint16_t>;
TYPED_TEST_SUITE(FromArrowHostDictionaryNarrowIndicesTest, NarrowUnsignedIndexTypes);

TYPED_TEST(FromArrowHostDictionaryNarrowIndicesTest, ReinterpretAtSignedLimit)
{
  using IndexType          = TypeParam;
  using SignedType         = cuda::std::make_signed_t<IndexType>;
  auto constexpr max_index = std::numeric_limits<SignedType>::max();
  auto const keys          = sequential_keys(int64_t{max_index} + 1);
  std::vector<uint8_t> validity{1, 0, 1};

  auto got = dictionary_from_arrow_host<IndexType>(
    keys, std::vector<IndexType>{static_cast<IndexType>(max_index), 0, 1}, validity);

  auto expected =
    expected_dictionary<SignedType>(keys, std::vector<SignedType>{max_index, 0, 1}, validity);
  EXPECT_EQ(cudf::dictionary_column_view(got->view()).indices().type(),
            cudf::data_type{cudf::type_to_id<SignedType>()});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected->view(), got->view());
}

TYPED_TEST(FromArrowHostDictionaryNarrowIndicesTest, WidenAboveSignedLimit)
{
  using IndexType = TypeParam;
  using WiderType = std::conditional_t<std::is_same_v<IndexType, uint8_t>, int16_t, int32_t>;
  auto constexpr max_index =
    static_cast<WiderType>(std::numeric_limits<cuda::std::make_signed_t<IndexType>>::max() + 1);
  auto const keys = sequential_keys(int64_t{max_index} + 1);
  std::vector<uint8_t> validity{1, 0, 1};

  auto got = dictionary_from_arrow_host<IndexType>(
    keys, std::vector<IndexType>{static_cast<IndexType>(max_index), 0, 1}, validity);

  auto expected =
    expected_dictionary<WiderType>(keys, std::vector<WiderType>{max_index, 0, 1}, validity);
  EXPECT_EQ(cudf::dictionary_column_view(got->view()).indices().type(),
            cudf::data_type{cudf::type_to_id<WiderType>()});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected->view(), got->view());

  auto got_sliced = dictionary_from_arrow_host<IndexType>(
    keys, std::vector<IndexType>{static_cast<IndexType>(max_index), 0, 1}, validity, 1);
  auto expected_sliced = cudf::slice(expected->view(), {1, 3}).front();
  EXPECT_EQ(cudf::dictionary_column_view(got_sliced->view()).indices().type(),
            cudf::data_type{cudf::type_to_id<WiderType>()});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected_sliced, got_sliced->view());
}
