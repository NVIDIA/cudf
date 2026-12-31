/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "row_operator_tests_utilities.hpp"

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/memory_resource_utilities.hpp>
#include <cudf_test/testing_main.hpp>
#include <cudf_test/type_lists.hpp>

#include <cudf/column/column.hpp>
#include <cudf/column/column_device_view_base.cuh>
#include <cudf/column/column_factories.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/copying.hpp>
#include <cudf/detail/row_operator/equality.cuh>
#include <cudf/detail/row_operator/hashing.cuh>
#include <cudf/detail/row_operator/lexicographic.cuh>
#include <cudf/detail/row_operator/preprocessed_table.cuh>
#include <cudf/detail/row_operator/primitive_hashing.cuh>
#include <cudf/detail/row_operator/spark_hashing.cuh>
#include <cudf/hashing.hpp>
#include <cudf/hashing/detail/spark_murmurhash3.cuh>
#include <cudf/hashing/detail/xxhash_64.cuh>
#include <cudf/null_mask.hpp>
#include <cudf/search.hpp>
#include <cudf/sorting.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/table/table_device_view.cuh>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <rmm/exec_policy.hpp>

#include <cuda/iterator>
#include <cuda/stream_ref>
#include <thrust/transform.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

template <typename T>
struct TypedTableViewTest : public cudf::test::BaseFixtureWithHarness {};

using NumericTypesNotBool =
  cudf::test::Concat<cudf::test::IntegralTypesNotBool, cudf::test::FloatingPointTypes>;
TYPED_TEST_SUITE(TypedTableViewTest, NumericTypesNotBool);

template <typename PhysicalElementComparator>
std::unique_ptr<cudf::column> self_comparison(cudf::table_view input,
                                              std::vector<cudf::order> const& column_order,
                                              PhysicalElementComparator comparator,
                                              cuda::stream_ref stream,
                                              cudf::memory_resources mr);
template <typename PhysicalElementComparator>
std::unique_ptr<cudf::column> two_table_comparison(cudf::table_view lhs,
                                                   cudf::table_view rhs,
                                                   std::vector<cudf::order> const& column_order,
                                                   PhysicalElementComparator comparator,
                                                   cuda::stream_ref stream,
                                                   cudf::memory_resources mr);
template <typename PhysicalElementComparator>
std::unique_ptr<cudf::column> two_table_equality(cudf::table_view lhs,
                                                 cudf::table_view rhs,
                                                 std::vector<cudf::order> const& column_order,
                                                 PhysicalElementComparator comparator,
                                                 cuda::stream_ref stream,
                                                 cudf::memory_resources mr);
template <typename PhysicalElementComparator>
std::unique_ptr<cudf::column> sorted_order(
  std::shared_ptr<cudf::detail::row::lexicographic::preprocessed_table> preprocessed_input,
  cudf::size_type num_rows,
  bool has_nested,
  PhysicalElementComparator comparator,
  cuda::stream_ref stream,
  cudf::memory_resources mr);

TYPED_TEST(TypedTableViewTest, TestLexicographicalComparatorTwoTables)
{
  using T = TypeParam;

  auto const stream = this->stream();
  auto const mr     = this->resources();

  auto const col1         = cudf::test::fixed_width_column_wrapper<T>{{1, 2, 3, 4}, stream, mr};
  auto const col2         = cudf::test::fixed_width_column_wrapper<T>{{0, 1, 4, 3}, stream, mr};
  auto const column_order = std::vector{cudf::order::DESCENDING};
  auto const lhs          = cudf::table_view{{col1}};
  auto const rhs          = cudf::table_view{{col2}};

  auto const expected = cudf::test::fixed_width_column_wrapper<bool>{{1, 1, 0, 1}, stream, mr};
  auto const guard    = this->harness().fail_on_current_device_resource_use();
  auto const got =
    two_table_comparison(lhs,
                         rhs,
                         column_order,
                         cudf::detail::row::lexicographic::physical_element_comparator{},
                         stream,
                         mr);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(
    expected, got->view(), cudf::test::debug_output_level::FIRST_ERROR, stream, mr);

  auto const sorting_got =
    two_table_comparison(lhs,
                         rhs,
                         column_order,
                         cudf::detail::row::lexicographic::sorting_physical_element_comparator{},
                         stream,
                         mr);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(
    expected, sorting_got->view(), cudf::test::debug_output_level::FIRST_ERROR, stream, mr);
}

TYPED_TEST(TypedTableViewTest, TestLexicographicalComparatorSameTable)
{
  using T = TypeParam;

  auto const stream = this->stream();
  auto const mr     = this->resources();

  auto const col1         = cudf::test::fixed_width_column_wrapper<T>{{1, 2, 3, 4}, stream, mr};
  auto const column_order = std::vector{cudf::order::DESCENDING};
  auto const input_table  = cudf::table_view{{col1}};

  auto const expected = cudf::test::fixed_width_column_wrapper<bool>{{0, 0, 0, 0}, stream, mr};
  auto const guard    = this->harness().fail_on_current_device_resource_use();
  auto const got      = self_comparison(input_table,
                                   column_order,
                                   cudf::detail::row::lexicographic::physical_element_comparator{},
                                   stream,
                                   mr);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(
    expected, got->view(), cudf::test::debug_output_level::FIRST_ERROR, stream, mr);

  auto const sorting_got =
    self_comparison(input_table,
                    column_order,
                    cudf::detail::row::lexicographic::sorting_physical_element_comparator{},
                    stream,
                    mr);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(
    expected, sorting_got->view(), cudf::test::debug_output_level::FIRST_ERROR, stream, mr);
}

TYPED_TEST(TypedTableViewTest, TestSortSameTableFromTwoTables)
{
  using data_col   = cudf::test::fixed_width_column_wrapper<TypeParam>;
  using int32s_col = cudf::test::fixed_width_column_wrapper<int32_t>;

  auto const stream = this->stream();
  auto const mr     = this->resources();

  auto const col1      = data_col{{5, 2, 7, 1, 3}, stream, mr};
  auto const col2      = data_col{};  // empty
  auto const lhs       = cudf::table_view{{col1}};
  auto const empty_rhs = cudf::table_view{{col2}};

  auto const test_sort =
    [stream, mr](
      auto const& preprocessed, auto const& input, auto const& comparator, auto const& expected) {
      auto const order = sorted_order(
        preprocessed, input.num_rows(), cudf::has_nested_columns(input), comparator, stream, mr);
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(
        expected, order->view(), cudf::test::debug_output_level::FIRST_ERROR, stream, mr);
    };

  auto const test_sort_two_tables = [&](auto const& preprocessed_lhs,
                                        auto const& preprocessed_empty_rhs) {
    auto const expected_lhs = int32s_col{{3, 1, 4, 0, 2}, stream, mr};
    test_sort(preprocessed_lhs,
              lhs,
              cudf::detail::row::lexicographic::physical_element_comparator{},
              expected_lhs);
    test_sort(preprocessed_lhs,
              lhs,
              cudf::detail::row::lexicographic::sorting_physical_element_comparator{},
              expected_lhs);

    auto const expected_empty_rhs = int32s_col{};
    test_sort(preprocessed_empty_rhs,
              empty_rhs,
              cudf::detail::row::lexicographic::physical_element_comparator{},
              expected_empty_rhs);
    test_sort(preprocessed_empty_rhs,
              empty_rhs,
              cudf::detail::row::lexicographic::sorting_physical_element_comparator{},
              expected_empty_rhs);
  };

  auto const guard = this->harness().fail_on_current_device_resource_use();

  // Generate preprocessed data for both lhs and lhs at the same time.
  // Switching order of lhs and rhs tables then sorting them using their preprocessed data should
  // produce exactly the same result.
  {
    auto const [preprocessed_lhs, preprocessed_empty_rhs] =
      cudf::detail::row::lexicographic::preprocessed_table::create(
        lhs, empty_rhs, std::vector{cudf::order::ASCENDING}, {}, stream, mr);
    test_sort_two_tables(preprocessed_lhs, preprocessed_empty_rhs);
  }
  {
    auto const [preprocessed_empty_rhs, preprocessed_lhs] =
      cudf::detail::row::lexicographic::preprocessed_table::create(
        empty_rhs, lhs, std::vector{cudf::order::ASCENDING}, {}, stream, mr);
    test_sort_two_tables(preprocessed_lhs, preprocessed_empty_rhs);
  }
}

TYPED_TEST(TypedTableViewTest, TestSortSameTableFromTwoTablesWithListsOfStructs)
{
  using data_col    = cudf::test::fixed_width_column_wrapper<TypeParam>;
  using int32s_col  = cudf::test::fixed_width_column_wrapper<int32_t>;
  using strings_col = cudf::test::strings_column_wrapper;
  using structs_col = cudf::test::structs_column_wrapper;

  auto const stream = this->stream();
  auto const mr     = this->resources();

  auto const col1 = [stream, mr] {
    auto const get_structs = [stream, mr] {
      auto child0 = data_col{{0, 3, 0, 2}, stream, mr};
      auto child1 = strings_col{{"a", "c", "a", "b"}, stream, mr};
      return structs_col{{child0, child1}, {}, stream, mr};
    };
    return cudf::make_lists_column(2,
                                   int32s_col{{0, 2, 4}, stream, mr}.release(),
                                   get_structs().release(),
                                   0,
                                   cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
  }();
  auto const col2 = [] {
    auto const get_structs = [] {
      auto child0 = data_col{};
      auto child1 = strings_col{};
      return structs_col{{child0, child1}};
    };
    return cudf::make_lists_column(0,
                                   int32s_col{}.release(),
                                   get_structs().release(),
                                   0,
                                   cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
  }();

  auto const column_order = std::vector{cudf::order::ASCENDING};
  auto const lhs          = cudf::table_view{{*col1}};
  auto const empty_rhs    = cudf::table_view{{*col2}};

  auto const test_sort =
    [stream, mr](
      auto const& preprocessed, auto const& input, auto const& comparator, auto const& expected) {
      auto const order = sorted_order(
        preprocessed, input.num_rows(), cudf::has_nested_columns(input), comparator, stream, mr);
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(
        expected, order->view(), cudf::test::debug_output_level::FIRST_ERROR, stream, mr);
    };

  auto const test_sort_two_tables = [&](auto const& preprocessed_lhs,
                                        auto const& preprocessed_empty_rhs) {
    auto const expected_lhs = int32s_col{{1, 0}, stream, mr};
    test_sort(preprocessed_lhs,
              lhs,
              cudf::detail::row::lexicographic::sorting_physical_element_comparator{},
              expected_lhs);

    auto const expected_empty_rhs = int32s_col{};
    test_sort(preprocessed_empty_rhs,
              empty_rhs,
              cudf::detail::row::lexicographic::sorting_physical_element_comparator{},
              expected_empty_rhs);

    EXPECT_THROW(test_sort(preprocessed_lhs,
                           lhs,
                           cudf::detail::row::lexicographic::physical_element_comparator{},
                           expected_lhs),
                 cudf::logic_error);
    EXPECT_THROW(test_sort(preprocessed_empty_rhs,
                           empty_rhs,
                           cudf::detail::row::lexicographic::physical_element_comparator{},
                           expected_empty_rhs),
                 cudf::logic_error);
  };

  // Generate preprocessed data for both lhs and lhs at the same time.
  // Switching order of lhs and rhs tables then sorting them using their preprocessed data should
  // produce exactly the same result.
  {
    auto const [preprocessed_lhs, preprocessed_empty_rhs] =
      cudf::detail::row::lexicographic::preprocessed_table::create(
        lhs, empty_rhs, std::vector{cudf::order::ASCENDING}, {}, stream, mr);
    test_sort_two_tables(preprocessed_lhs, preprocessed_empty_rhs);
  }
  {
    auto const [preprocessed_empty_rhs, preprocessed_lhs] =
      cudf::detail::row::lexicographic::preprocessed_table::create(
        empty_rhs, lhs, std::vector{cudf::order::ASCENDING}, {}, stream, mr);
    test_sort_two_tables(preprocessed_lhs, preprocessed_empty_rhs);
  }
}

template <typename T>
struct NaNTableViewTest : public cudf::test::BaseFixtureWithHarness {};

TYPED_TEST_SUITE(NaNTableViewTest, cudf::test::FloatingPointTypes);

TYPED_TEST(NaNTableViewTest, TestLexicographicalComparatorTwoTableNaNCase)
{
  using T = TypeParam;

  auto const stream = this->stream();
  auto const mr     = this->resources();

  auto const col1 =
    cudf::test::fixed_width_column_wrapper<T>{{T(NAN), T(NAN), T(1), T(1)}, stream, mr};
  auto const col2 =
    cudf::test::fixed_width_column_wrapper<T>{{T(NAN), T(1), T(NAN), T(1)}, stream, mr};
  auto const column_order = std::vector{cudf::order::DESCENDING};

  auto const lhs = cudf::table_view{{col1}};
  auto const rhs = cudf::table_view{{col2}};

  auto const expected = cudf::test::fixed_width_column_wrapper<bool>{{0, 0, 0, 0}, stream, mr};
  auto const guard    = this->harness().fail_on_current_device_resource_use();
  auto const got =
    two_table_comparison(lhs,
                         rhs,
                         column_order,
                         cudf::detail::row::lexicographic::physical_element_comparator{},
                         stream,
                         mr);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(
    expected, got->view(), cudf::test::debug_output_level::FIRST_ERROR, stream, mr);

  auto const sorting_expected =
    cudf::test::fixed_width_column_wrapper<bool>{{0, 1, 0, 0}, stream, mr};
  auto const sorting_got =
    two_table_comparison(lhs,
                         rhs,
                         column_order,
                         cudf::detail::row::lexicographic::sorting_physical_element_comparator{},
                         stream,
                         mr);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(
    sorting_expected, sorting_got->view(), cudf::test::debug_output_level::FIRST_ERROR, stream, mr);
}

TYPED_TEST(NaNTableViewTest, TestEqualityComparatorTwoTableNaNCase)
{
  using T = TypeParam;

  auto const stream = this->stream();
  auto const mr     = this->resources();

  auto const col1 =
    cudf::test::fixed_width_column_wrapper<T>{{T(NAN), T(NAN), T(1), T(1)}, stream, mr};
  auto const col2 =
    cudf::test::fixed_width_column_wrapper<T>{{T(NAN), T(1), T(NAN), T(1)}, stream, mr};
  auto const column_order = std::vector{cudf::order::DESCENDING};

  auto const lhs = cudf::table_view{{col1}};
  auto const rhs = cudf::table_view{{col2}};

  auto const expected = cudf::test::fixed_width_column_wrapper<bool>{{0, 0, 0, 1}, stream, mr};
  auto const got      = two_table_equality(lhs,
                                      rhs,
                                      column_order,
                                      cudf::detail::row::equality::physical_equality_comparator{},
                                      stream,
                                      mr);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(
    expected, got->view(), cudf::test::debug_output_level::FIRST_ERROR, stream, mr);

  auto const nan_equal_expected =
    cudf::test::fixed_width_column_wrapper<bool>{{1, 0, 0, 1}, stream, mr};
  auto const nan_equal_got =
    two_table_equality(lhs,
                       rhs,
                       column_order,
                       cudf::detail::row::equality::nan_equal_physical_equality_comparator{},
                       stream,
                       mr);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(nan_equal_expected,
                                 nan_equal_got->view(),
                                 cudf::test::debug_output_level::FIRST_ERROR,
                                 stream,
                                 mr);
}

struct RowOperatorTest : public cudf::test::BaseFixtureWithHarness {};

struct RowPreprocessingMemoryResourceTest : public RowOperatorTest,
                                            public ::testing::WithParamInterface<bool> {};

TEST_P(RowPreprocessingMemoryResourceTest, EqualityPreprocessingMemoryResources)
{
  auto const stream             = this->stream();
  auto const has_nonempty_nulls = GetParam();
  auto& resources               = this->harness();
  auto const setup = cudf::memory_resources{resources.setup_mr(), resources.setup_mr()};
  auto strings =
    cudf::test::strings_column_wrapper{{"", "a", "b"}, {false, true, true}, stream, setup}
      .release();
  if (has_nonempty_nulls) {
    cudf::set_null_mask(strings->mutable_view().null_mask(), 1, 2, false, stream);
    strings->set_null_count(2);
  }
  auto expected =
    cudf::test::strings_column_wrapper{{"", "", "b"}, {false, false, true}, stream, setup}
      .release();
  // The device table owns its column views; nonempty null rows require an owning sanitized column.
  auto constexpr alignment     = alignof(cudf::column_device_view);
  auto const padded_view_bytes = cudf::column_device_view::extent(strings->view()) + alignment - 1;
  // device_buffer rounds the padded allocation up to its requested alignment.
  auto const retained_bytes = ((padded_view_bytes + alignment - 1) / alignment) * alignment +
                              (has_nonempty_nulls ? expected->alloc_size() : 0);
  cudf::test::expect_api_uses_memory_resources(
    resources,
    [&](cudf::memory_resources mr) {
      return cudf::detail::row::equality::preprocessed_table::create(
        cudf::table_view{{strings->view()}}, stream, mr);
    },
    [&](auto const&) { return retained_bytes; },
    [](auto const& result) {
      auto const view = static_cast<cudf::table_device_view>(*result);
      EXPECT_EQ(view.num_rows(), 3);
      EXPECT_EQ(view.num_columns(), 1);
    },
    {cudf::test::output_allocation_expectation::EXACT,
     cudf::test::temporary_allocation_expectation::SOME},
    stream);
}

INSTANTIATE_TEST_SUITE_P(NullRowContents,
                         RowPreprocessingMemoryResourceTest,
                         ::testing::Bool(),
                         [](auto const& info) {
                           return info.param ? "NonEmptyNullRows" : "EmptyNullRows";
                         });

TEST_F(RowOperatorTest, TestTwoTableComparatorColumnCountCheck)
{
  auto const stream = this->stream();
  auto const mr     = this->resources();

  auto left_col1         = cudf::test::fixed_width_column_wrapper<int32_t>{{1, 2}, stream, mr};
  auto left_col2         = cudf::test::fixed_width_column_wrapper<int32_t>{{3, 4}, stream, mr};
  auto const left_table  = cudf::table_view{{left_col1, left_col2}};
  auto right_col         = cudf::test::fixed_width_column_wrapper<int32_t>{{1, 2}, stream, mr};
  auto const right_table = cudf::table_view{{right_col}};

  auto left_preprocessed = cudf::detail::row::equality::preprocessed_table::create(
    left_table, stream, mr.get_temporary_mr());
  auto right_preprocessed = cudf::detail::row::equality::preprocessed_table::create(
    right_table, stream, mr.get_temporary_mr());

  EXPECT_THROW(
    cudf::detail::row::equality::two_table_comparator(left_preprocessed, right_preprocessed),
    std::invalid_argument);
}

TEST_F(RowOperatorTest, TestCheckShapeCompatibility)
{
  auto const stream = this->stream();
  auto const mr     = this->resources();

  auto left_col1_2       = cudf::test::fixed_width_column_wrapper<int32_t>{{1, 2}, stream, mr};
  auto left_col2_2       = cudf::test::fixed_width_column_wrapper<int32_t>{{3, 4}, stream, mr};
  auto const left_table  = cudf::table_view{{left_col1_2, left_col2_2}};
  auto right_col_2       = cudf::test::fixed_width_column_wrapper<int32_t>{{1, 2}, stream, mr};
  auto const right_table = cudf::table_view{{right_col_2}};

  EXPECT_THROW(cudf::detail::row::equality::two_table_comparator(
                 left_table, right_table, stream, mr.get_temporary_mr()),
               std::invalid_argument);

  auto int_col           = cudf::test::fixed_width_column_wrapper<int32_t>{{1, 2}, stream, mr};
  auto const int_table   = cudf::table_view{{int_col}};
  auto float_col         = cudf::test::fixed_width_column_wrapper<float>{{1.0f, 2.0f}, stream, mr};
  auto const float_table = cudf::table_view{{float_col}};

  EXPECT_THROW(cudf::detail::row::equality::two_table_comparator(
                 int_table, float_table, stream, mr.get_temporary_mr()),
               std::invalid_argument);

  auto str_col             = cudf::test::strings_column_wrapper({"hello", "world"}, stream, mr);
  auto const string_table  = cudf::table_view{{str_col}};
  auto num_col             = cudf::test::fixed_width_column_wrapper<int32_t>({1, 2}, stream, mr);
  auto const numeric_table = cudf::table_view{{num_col}};

  EXPECT_THROW(cudf::detail::row::equality::two_table_comparator(
                 string_table, numeric_table, stream, mr.get_temporary_mr()),
               std::invalid_argument);
}

TEST_F(RowOperatorTest, TestRowHasher64BitHash)
{
  auto const stream = this->stream();
  auto const mr     = this->resources();

  auto const col = cudf::test::fixed_width_column_wrapper<int32_t>{{0, 42, 123456789}, stream, mr};
  auto const input = cudf::table_view{{col}};

  auto const preprocessed =
    cudf::detail::row::hash::preprocessed_table::create(input, stream, mr.get_temporary_mr());
  auto const row_hasher = cudf::detail::row::hash::row_hasher{preprocessed};
  auto const hasher     = row_hasher.device_hasher<cudf::hashing::detail::XXHash_64>(
    cudf::nullate::DYNAMIC{false}, static_cast<std::uint64_t>(cudf::DEFAULT_HASH_SEED));

  auto results = cudf::test::fixed_width_column_wrapper<std::uint64_t>{{0, 0, 0}, stream, mr};
  thrust::transform(rmm::exec_policy_nosync(stream, mr.get_temporary_mr()),
                    cuda::counting_iterator<cudf::size_type>{0},
                    cuda::counting_iterator<cudf::size_type>{3},
                    cudf::mutable_column_view{results}.begin<std::uint64_t>(),
                    hasher);

  // Expected values match cuCollections xxhash_64 reference implementation
  // https://github.com/NVIDIA/cuCollections/blob/4f03dcccb3a944594c693aa8cebc89302bbd8e20/tests/utility/hash_test.cu#L134-L137
  auto const expected = cudf::test::fixed_width_column_wrapper<std::uint64_t>{
    {4246796580750024372ul, 15516826743637085169ul, 9462334144942111946ul}, stream, mr};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(
    results, expected, cudf::test::debug_output_level::FIRST_ERROR, stream, mr);
}

TEST_F(RowOperatorTest, TestSparkMurmurRowHasher)
{
  using limits = std::numeric_limits<int32_t>;

  auto const stream = this->stream();
  auto const mr     = this->resources();

  // The last five rows pair the extremes so that both the first and second column exercise the
  // minimum and maximum `int32_t`.
  auto const first = cudf::test::fixed_width_column_wrapper<int32_t>{
    {0, 1, -1, 42, 123456789, limits::min(), limits::max(), limits::min(), limits::max(), 0},
    stream,
    mr};
  auto const second = cudf::test::fixed_width_column_wrapper<int32_t>{{10,
                                                                       20,
                                                                       30,
                                                                       -40,
                                                                       -987654321,
                                                                       limits::min(),
                                                                       limits::max(),
                                                                       limits::max(),
                                                                       limits::min(),
                                                                       limits::min()},
                                                                      stream,
                                                                      mr};
  auto const input  = cudf::table_view{{first, second}};

  auto const row_hasher = cudf::detail::row::hash::row_hasher{input, stream, mr.get_temporary_mr()};
  auto const hasher     = row_hasher.device_hasher<cudf::hashing::detail::Spark_MurmurHash3_x86_32,
                                                   cudf::detail::row::hash::spark_device_row_hasher>(
    cudf::nullate::DYNAMIC{false}, 42);

  auto results =
    cudf::test::fixed_width_column_wrapper<int32_t>{{0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, stream, mr};
  thrust::transform(rmm::exec_policy_nosync(stream),
                    cuda::counting_iterator<cudf::size_type>{0},
                    cuda::counting_iterator<cudf::size_type>{input.num_rows()},
                    cudf::mutable_column_view{results}.begin<int32_t>(),
                    hasher);

  // Values produced by Apache Spark for the same input and seed.
  auto const expected = cudf::test::fixed_width_column_wrapper<int32_t>{{-1721723333,
                                                                         1151116018,
                                                                         1549484878,
                                                                         -1287750896,
                                                                         -1980733329,
                                                                         -36760162,
                                                                         -1141491041,
                                                                         -1676088145,
                                                                         -1252530078,
                                                                         363576572},
                                                                        stream,
                                                                        mr};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(
    results, expected, cudf::test::debug_output_level::FIRST_ERROR, stream, mr);
}

TEST_F(RowOperatorTest, TestPrimitiveRowHasher64BitHash)
{
  auto const stream      = this->stream();
  auto const mr          = this->resources();
  auto const hash_column = [&](cudf::column_view col) {
    auto const d_input =
      cudf::table_device_view::create(cudf::table_view{{col}}, stream, mr.get_temporary_mr());
    auto const hasher = cudf::detail::row::primitive::row_hasher<cudf::hashing::detail::XXHash_64>(
      cudf::nullate::DYNAMIC{false}, *d_input, static_cast<std::uint64_t>(cudf::DEFAULT_HASH_SEED));
    auto result = cudf::make_numeric_column(cudf::data_type{cudf::type_id::UINT64},
                                            col.size(),
                                            cudf::mask_state::UNALLOCATED,
                                            stream,
                                            mr.get_output_mr());
    thrust::transform(rmm::exec_policy_nosync(stream, mr.get_temporary_mr()),
                      cuda::counting_iterator<cudf::size_type>{0},
                      cuda::counting_iterator<cudf::size_type>{col.size()},
                      result->mutable_view().begin<std::uint64_t>(),
                      hasher);
    return result;
  };

  auto const col = cudf::test::fixed_width_column_wrapper<int32_t>{{0, 42, 123456789}, stream, mr};
  auto const results = hash_column(col);
  // Expected values match cuCollections xxhash_64 reference implementation
  // https://github.com/NVIDIA/cuCollections/blob/4f03dcccb3a944594c693aa8cebc89302bbd8e20/tests/utility/hash_test.cu#L134-L137
  auto const expected = cudf::test::fixed_width_column_wrapper<std::uint64_t>{
    {4246796580750024372ul, 15516826743637085169ul, 9462334144942111946ul}, stream, mr};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(
    results->view(), expected, cudf::test::debug_output_level::FIRST_ERROR, stream, mr);

  // Construct noncanonical BOOL8 input to verify hashing normalizes it to the logical bool values.
  auto const bytes = cudf::test::fixed_width_column_wrapper<uint8_t>{{0, 1, 2, 255}, stream, mr};
  auto const raw_bools = cudf::column_view{
    cudf::data_type{cudf::type_id::BOOL8}, 4, cudf::column_view{bytes}.head(), nullptr, 0};
  auto const canonical =
    cudf::test::fixed_width_column_wrapper<bool>{{false, true, true, true}, stream, mr};
  auto const bool_results  = hash_column(raw_bools);
  auto const bool_expected = hash_column(canonical);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(bool_results->view(),
                                 bool_expected->view(),
                                 cudf::test::debug_output_level::FIRST_ERROR,
                                 stream,
                                 mr);
}

TEST_F(RowOperatorTest, TestRowHasherDictionaryColumn)
{
  auto const stream = this->stream();
  auto const mr     = this->resources();

  // Dictionary and equivalent string column should produce identical hashes.
  // This also verifies same logical values get same hashes (e.g., "baz" at rows 0 and 2).
  auto const dict_col = cudf::test::dictionary_column_wrapper<std::string>(
    {"baz", "foo", "baz", "bar", "foo"}, stream, mr);
  auto const str_col =
    cudf::test::strings_column_wrapper({"baz", "foo", "baz", "bar", "foo"}, stream, mr);

  auto const dict_row_hasher = cudf::detail::row::hash::row_hasher(
    cudf::table_view{{dict_col}}, stream, mr.get_temporary_mr());
  auto const str_row_hasher =
    cudf::detail::row::hash::row_hasher(cudf::table_view{{str_col}}, stream, mr.get_temporary_mr());

  auto const dict_hasher =
    dict_row_hasher.device_hasher<cudf::hashing::detail::XXHash_64>(cudf::nullate::DYNAMIC{false});
  auto const str_hasher =
    str_row_hasher.device_hasher<cudf::hashing::detail::XXHash_64>(cudf::nullate::DYNAMIC{false});

  auto dict_results =
    cudf::test::fixed_width_column_wrapper<std::uint64_t>{{0, 0, 0, 0, 0}, stream, mr};
  auto str_results =
    cudf::test::fixed_width_column_wrapper<std::uint64_t>{{0, 0, 0, 0, 0}, stream, mr};

  thrust::transform(rmm::exec_policy_nosync(stream, mr.get_temporary_mr()),
                    cuda::counting_iterator<cudf::size_type>{0},
                    cuda::counting_iterator<cudf::size_type>{5},
                    cudf::mutable_column_view{dict_results}.begin<std::uint64_t>(),
                    dict_hasher);
  thrust::transform(rmm::exec_policy_nosync(stream, mr.get_temporary_mr()),
                    cuda::counting_iterator<cudf::size_type>{0},
                    cuda::counting_iterator<cudf::size_type>{5},
                    cudf::mutable_column_view{str_results}.begin<std::uint64_t>(),
                    str_hasher);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(
    dict_results, str_results, cudf::test::debug_output_level::FIRST_ERROR, stream, mr);
}

TEST_F(RowOperatorTest, TestRowHasherDictionaryColumnWithNulls)
{
  auto const stream = this->stream();
  auto const mr     = this->resources();

  auto const dict_col = cudf::test::dictionary_column_wrapper<int64_t>(
    {100, 200, 300, 100, 200}, {1, 0, 1, 0, 1}, stream, mr);
  auto const int_col = cudf::test::fixed_width_column_wrapper<int64_t>(
    {100, 200, 300, 100, 200}, {1, 0, 1, 0, 1}, stream, mr);

  auto const dict_row_hasher = cudf::detail::row::hash::row_hasher(
    cudf::table_view{{dict_col}}, stream, mr.get_temporary_mr());
  auto const int_row_hasher =
    cudf::detail::row::hash::row_hasher(cudf::table_view{{int_col}}, stream, mr.get_temporary_mr());

  auto const dict_hasher =
    dict_row_hasher.device_hasher<cudf::hashing::detail::XXHash_64>(cudf::nullate::DYNAMIC{true});
  auto const int_hasher =
    int_row_hasher.device_hasher<cudf::hashing::detail::XXHash_64>(cudf::nullate::DYNAMIC{true});

  auto dict_results =
    cudf::test::fixed_width_column_wrapper<std::uint64_t>{{0, 0, 0, 0, 0}, stream, mr};
  auto int_results =
    cudf::test::fixed_width_column_wrapper<std::uint64_t>{{0, 0, 0, 0, 0}, stream, mr};

  thrust::transform(rmm::exec_policy_nosync(stream, mr.get_temporary_mr()),
                    cuda::counting_iterator<cudf::size_type>{0},
                    cuda::counting_iterator<cudf::size_type>{5},
                    cudf::mutable_column_view{dict_results}.begin<std::uint64_t>(),
                    dict_hasher);
  thrust::transform(rmm::exec_policy_nosync(stream, mr.get_temporary_mr()),
                    cuda::counting_iterator<cudf::size_type>{0},
                    cuda::counting_iterator<cudf::size_type>{5},
                    cudf::mutable_column_view{int_results}.begin<std::uint64_t>(),
                    int_hasher);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(
    dict_results, int_results, cudf::test::debug_output_level::FIRST_ERROR, stream, mr);
}

TEST_F(RowOperatorTest, StructChildrenWithOwnOffsets)
{
  auto const stream = this->stream();
  auto const mr     = this->resources();

  // A struct view whose children are sliced independently of the struct.
  auto const ints       = cudf::test::fixed_width_column_wrapper<int32_t>{{5, 5, 6, 6}, stream, mr};
  auto const strings    = cudf::test::strings_column_wrapper{{"a", "b", "c", "a"}, stream, mr};
  auto const ints_slice = cudf::slice(ints, {1, 4}, stream, mr).front();
  auto const strings_slice = cudf::slice(strings, {1, 4}, stream, mr).front();
  auto const input         = cudf::column_view{
    cudf::data_type{cudf::type_id::STRUCT}, 3, nullptr, nullptr, 0, 0, {ints_slice, strings_slice}};

  auto expected_ints    = cudf::test::fixed_width_column_wrapper<int32_t>{{5, 6, 6}, stream, mr};
  auto expected_strings = cudf::test::strings_column_wrapper{{"b", "c", "a"}, stream, mr};
  auto const expected =
    cudf::test::structs_column_wrapper{{expected_ints, expected_strings}, {}, stream, mr};

  // Hashing uses the equality preprocessing.
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(
    *cudf::hashing::murmurhash3_x86_32(
      cudf::table_view{{input}}, cudf::DEFAULT_HASH_SEED, stream, mr),
    *cudf::hashing::murmurhash3_x86_32(
      cudf::table_view{{expected}}, cudf::DEFAULT_HASH_SEED, stream, mr),
    cudf::test::debug_output_level::FIRST_ERROR,
    stream,
    mr);

  auto const expected_order =
    cudf::test::fixed_width_column_wrapper<cudf::size_type>{{0, 2, 1}, stream, mr};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*cudf::sorted_order(cudf::table_view{{input}}, {}, {}, stream, mr),
                                 expected_order,
                                 cudf::test::debug_output_level::FIRST_ERROR,
                                 stream,
                                 mr);

  auto haystack_ints    = cudf::test::fixed_width_column_wrapper<int32_t>{{5, 6, 6}, stream, mr};
  auto haystack_strings = cudf::test::strings_column_wrapper{{"b", "a", "c"}, stream, mr};
  auto const haystack =
    cudf::test::structs_column_wrapper{{haystack_ints, haystack_strings}, {}, stream, mr};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*cudf::lower_bound(cudf::table_view{{haystack}},
                                                    cudf::table_view{{input}},
                                                    {cudf::order::ASCENDING},
                                                    {cudf::null_order::BEFORE},
                                                    stream,
                                                    mr),
                                 expected_order,
                                 cudf::test::debug_output_level::FIRST_ERROR,
                                 stream,
                                 mr);
}

TEST_F(RowOperatorTest, NullableSlicedStructWithOwnChildOffset)
{
  auto const stream = this->stream();
  auto const mr     = this->resources();

  auto const ints = cudf::test::fixed_width_column_wrapper<int32_t>{
    {10, 20, 30, 40, 50}, {true, true, false, false, true}, stream, mr};
  // {20, null, null, 50}; row 2 is also null in the struct.
  auto const ints_slice  = cudf::slice(ints, {1, 5}, stream, mr).front();
  auto const struct_mask = cudf::test::fixed_width_column_wrapper<int32_t>{
    {0, 0, 0, 0}, {true, true, false, true}, stream, mr};
  auto const unsliced = cudf::column_view{cudf::data_type{cudf::type_id::STRUCT},
                                          4,
                                          nullptr,
                                          cudf::column_view{struct_mask}.null_mask(),
                                          1,
                                          0,
                                          {ints_slice}};
  // Rows 1-3: {null}, null, {50}.
  auto const input = cudf::slice(unsliced, {1, 4}, stream, mr).front();

  auto expected_ints =
    cudf::test::fixed_width_column_wrapper<int32_t>{{0, 0, 50}, {false, false, true}, stream, mr};
  auto const expected =
    cudf::test::structs_column_wrapper{{expected_ints}, {true, false, true}, stream, mr};

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(
    *cudf::hashing::murmurhash3_x86_32(
      cudf::table_view{{input}}, cudf::DEFAULT_HASH_SEED, stream, mr),
    *cudf::hashing::murmurhash3_x86_32(
      cudf::table_view{{expected}}, cudf::DEFAULT_HASH_SEED, stream, mr),
    cudf::test::debug_output_level::FIRST_ERROR,
    stream,
    mr);
}

namespace {

constexpr cudf::size_type num_values = 48;

/**
 * @brief Checks hashing, sorting and searching structs whose second child is a slice of `values`
 * against copies of the same structs, which apply the child offsets.
 *
 * Child offsets 1 and 33 copy a null mask; 32 moves its pointer by whole words. Each struct is
 * checked both unsliced and as a slice of a nullable struct.
 */
void expect_struct_child_offsets_applied(cudf::column_view const& values,
                                         cuda::stream_ref stream,
                                         cudf::memory_resources mr)
{
  // A constant first child, so the second child decides the sort order.
  auto const zero_values = std::vector<int32_t>(num_values, 0);
  auto const zeros       = cudf::test::fixed_width_column_wrapper<int32_t>(
    zero_values.begin(), zero_values.end(), stream, mr);
  auto const first           = cudf::slice(zeros, {3, num_values}, stream, mr).front();
  auto const struct_validity = cudf::test::fixed_width_column_wrapper<int32_t>{
    {0, 0, 0, 0, 0, 0, 0}, {1, 0, 1, 1, 0, 1, 1}, stream, mr};

  auto const check = [&](cudf::column_view const& input) {
    auto const expected = cudf::column(input, stream, mr);
    auto const level    = cudf::test::debug_output_level::FIRST_ERROR;
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(
      *cudf::hashing::murmurhash3_x86_32(
        cudf::table_view{{input}}, cudf::DEFAULT_HASH_SEED, stream, mr),
      *cudf::hashing::murmurhash3_x86_32(
        cudf::table_view{{expected}}, cudf::DEFAULT_HASH_SEED, stream, mr),
      level,
      stream,
      mr);
    auto const order = cudf::stable_sorted_order(cudf::table_view{{expected}}, {}, {}, stream, mr);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(
      *cudf::stable_sorted_order(cudf::table_view{{input}}, {}, {}, stream, mr),
      *order,
      level,
      stream,
      mr);
    auto const haystack = cudf::gather(
      cudf::table_view{{expected}}, *order, cudf::out_of_bounds_policy::DONT_CHECK, stream, mr);
    auto const search = [&](cudf::column_view const& needles) {
      return cudf::lower_bound(*haystack,
                               cudf::table_view{{needles}},
                               {cudf::order::ASCENDING},
                               {cudf::null_order::BEFORE},
                               stream,
                               mr);
    };
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*search(input), *search(expected), level, stream, mr);
  };

  for (cudf::size_type const offset : {1, 32, 33}) {
    SCOPED_TRACE("child offset " + std::to_string(offset));
    auto const second      = cudf::slice(values, {offset, values.size()}, stream, mr).front();
    auto const struct_type = cudf::data_type{cudf::type_id::STRUCT};
    {
      SCOPED_TRACE("unsliced struct");
      check(cudf::column_view{struct_type, 5, nullptr, nullptr, 0, 0, {first, second}});
    }
    {
      SCOPED_TRACE("sliced nullable struct");
      auto const parent = cudf::column_view{struct_type,
                                            7,
                                            nullptr,
                                            cudf::column_view{struct_validity}.null_mask(),
                                            2,
                                            0,
                                            {first, second}};
      check(cudf::slice(parent, {2, 7}, stream, mr).front());
    }
  }
}

std::vector<bool> make_validity()
{
  std::vector<bool> validity(num_values);
  for (cudf::size_type i = 0; i < num_values; ++i) {
    validity[i] = i % 5 != 0;
  }
  return validity;
}

std::vector<std::string> make_strings()
{
  std::vector<std::string> strings(num_values);
  for (cudf::size_type i = 0; i < num_values; ++i) {
    strings[i] = std::string(i % 4, 'x') + std::to_string((i * 37) % 11);
  }
  return strings;
}

}  // namespace

struct StructChildOffsetTest : public cudf::test::BaseFixtureWithHarness {};

TEST_F(StructChildOffsetTest, Int32)
{
  std::vector<int32_t> values(num_values);
  for (cudf::size_type i = 0; i < num_values; ++i) {
    values[i] = (i * 37) % 11;
  }
  auto const validity = make_validity();
  auto const col      = cudf::test::fixed_width_column_wrapper<int32_t>(
    values.begin(), values.end(), validity.begin(), this->stream(), this->resources());
  expect_struct_child_offsets_applied(col, this->stream(), this->resources());
}

TEST_F(StructChildOffsetTest, Bool8)
{
  std::vector<bool> values(num_values);
  for (cudf::size_type i = 0; i < num_values; ++i) {
    values[i] = (i * 37) % 3 == 0;
  }
  auto const col = cudf::test::fixed_width_column_wrapper<bool>(
    values.begin(), values.end(), this->stream(), this->resources());
  expect_struct_child_offsets_applied(col, this->stream(), this->resources());
}

TEST_F(StructChildOffsetTest, Decimal128)
{
  std::vector<__int128_t> values(num_values);
  for (cudf::size_type i = 0; i < num_values; ++i) {
    values[i] = (static_cast<__int128_t>((i * 37) % 11) << 70) - i;
  }
  auto const validity = make_validity();
  auto const col      = cudf::test::fixed_point_column_wrapper<__int128_t>(values.begin(),
                                                                      values.end(),
                                                                      validity.begin(),
                                                                      numeric::scale_type{-2},
                                                                      this->stream(),
                                                                      this->resources());
  expect_struct_child_offsets_applied(col, this->stream(), this->resources());
}

TEST_F(StructChildOffsetTest, Strings)
{
  auto const strings  = make_strings();
  auto const validity = make_validity();
  auto const col      = cudf::test::strings_column_wrapper(
    strings.begin(), strings.end(), validity.begin(), this->stream(), this->resources());
  expect_struct_child_offsets_applied(col, this->stream(), this->resources());
}

TEST_F(StructChildOffsetTest, StringsWithInt64Offsets)
{
  auto const strings  = make_strings();
  auto const validity = make_validity();
  auto const col      = cudf::test::strings_column_wrapper(
    strings.begin(), strings.end(), validity.begin(), this->stream(), this->resources());
  auto const view          = cudf::column_view{col};
  auto const offsets       = cudf::cast(view.child(cudf::strings_column_view::offsets_column_index),
                                  cudf::data_type{cudf::type_id::INT64},
                                  this->stream(),
                                  this->resources());
  auto const int64_strings = cudf::column_view{
    view.type(), view.size(), view.head(), view.null_mask(), view.null_count(), 0, {*offsets}};
  expect_struct_child_offsets_applied(int64_strings, this->stream(), this->resources());
}

TEST_F(StructChildOffsetTest, Lists)
{
  // Null rows are empty lists.
  auto const validity = make_validity();
  std::vector<int32_t> offsets{0};
  std::vector<int32_t> elements;
  for (cudf::size_type i = 0; i < num_values; ++i) {
    for (cudf::size_type j = 0; validity[i] and j < i % 4; ++j) {
      elements.push_back((i * 13 + j) % 7);
    }
    offsets.push_back(static_cast<int32_t>(elements.size()));
  }
  auto const offsets_col = cudf::test::fixed_width_column_wrapper<int32_t>(
    offsets.begin(), offsets.end(), this->stream(), this->resources());
  auto const elements_col = cudf::test::fixed_width_column_wrapper<int32_t>(
    elements.begin(), elements.end(), this->stream(), this->resources());
  auto const mask_col = cudf::test::fixed_width_column_wrapper<int32_t>(
    offsets.begin(), offsets.end() - 1, validity.begin(), this->stream(), this->resources());
  auto const lists = cudf::column_view{cudf::data_type{cudf::type_id::LIST},
                                       num_values,
                                       nullptr,
                                       cudf::column_view{mask_col}.null_mask(),
                                       cudf::column_view{mask_col}.null_count(),
                                       0,
                                       {offsets_col, elements_col}};
  expect_struct_child_offsets_applied(lists, this->stream(), this->resources());
}

TEST_F(StructChildOffsetTest, Dictionary)
{
  auto const strings  = make_strings();
  auto const validity = make_validity();
  auto const col      = cudf::test::dictionary_column_wrapper<std::string>(
    strings.begin(), strings.end(), validity.begin(), this->stream(), this->resources());
  expect_struct_child_offsets_applied(col, this->stream(), this->resources());
}

TEST_F(StructChildOffsetTest, Struct)
{
  // A nullable struct whose own children carry offsets 2 and 5. Its null rows are also null in
  // both children, as libcudf expects of struct columns.
  auto const is_null_struct_row = [](cudf::size_type row) { return row % 7 == 3; };
  std::vector<int32_t> ints(num_values);
  auto ints_validity = make_validity();
  std::vector<bool> strings_validity(num_values, true);
  for (cudf::size_type i = 0; i < num_values; ++i) {
    ints[i] = (i * 37) % 11;
    if (i >= 2 and is_null_struct_row(i - 2)) { ints_validity[i] = false; }
    if (i >= 5 and is_null_struct_row(i - 5)) { strings_validity[i] = false; }
  }
  auto const strings  = make_strings();
  auto const ints_col = cudf::test::fixed_width_column_wrapper<int32_t>(
    ints.begin(), ints.end(), ints_validity.begin(), this->stream(), this->resources());
  auto const strings_col = cudf::test::strings_column_wrapper(
    strings.begin(), strings.end(), strings_validity.begin(), this->stream(), this->resources());
  auto constexpr num_rows = num_values - 5;
  std::vector<bool> struct_validity(num_rows);
  for (cudf::size_type i = 0; i < num_rows; ++i) {
    struct_validity[i] = not is_null_struct_row(i);
  }
  auto const mask_col = cudf::test::fixed_width_column_wrapper<int32_t>(ints.begin(),
                                                                        ints.begin() + num_rows,
                                                                        struct_validity.begin(),
                                                                        this->stream(),
                                                                        this->resources());
  auto const structs  = cudf::column_view{
    cudf::data_type{cudf::type_id::STRUCT},
    num_rows,
    nullptr,
    cudf::column_view{mask_col}.null_mask(),
    cudf::column_view{mask_col}.null_count(),
    0,
     {cudf::slice(ints_col, {2, num_values}, this->stream(), this->resources()).front(),
      cudf::slice(strings_col, {5, num_values}, this->stream(), this->resources()).front()}};
  expect_struct_child_offsets_applied(structs, this->stream(), this->resources());
}

CUDF_TEST_PROGRAM_MAIN()
