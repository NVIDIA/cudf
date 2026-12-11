/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/default_stream.hpp>
#include <cudf_test/iterator_utilities.hpp>
#include <cudf_test/memory_resource_utilities.hpp>
#include <cudf_test/testing_main.hpp>
#include <cudf_test/type_list_utilities.hpp>
#include <cudf_test/type_lists.hpp>

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/sorting.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/concepts.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cuda/std/type_traits>

#include <vector>

namespace testdata {
// ----- most numerics

template <cudf::concepts::arithmetic_not_bool T>
cudf::test::fixed_width_column_wrapper<T> ascending()
{
  return cuda::std::is_signed_v<T>
           ? cudf::test::fixed_width_column_wrapper<T>({std::numeric_limits<T>::lowest(),
                                                        T(-100),
                                                        T(-10),
                                                        T(-1),
                                                        T(0),
                                                        T(1),
                                                        T(10),
                                                        T(100),
                                                        std::numeric_limits<T>::max()})
           : cudf::test::fixed_width_column_wrapper<T>({std::numeric_limits<T>::lowest(),
                                                        T(0),
                                                        T(1),
                                                        T(10),
                                                        T(100),
                                                        std::numeric_limits<T>::max()});
}

template <cudf::concepts::arithmetic_not_bool T>
cudf::test::fixed_width_column_wrapper<T> descending()
{
  return cuda::std::is_signed_v<T>
           ? cudf::test::fixed_width_column_wrapper<T>({std::numeric_limits<T>::max(),
                                                        T(100),
                                                        T(10),
                                                        T(1),
                                                        T(0),
                                                        T(-1),
                                                        T(-10),
                                                        T(-100),
                                                        std::numeric_limits<T>::lowest()})
           : cudf::test::fixed_width_column_wrapper<T>({std::numeric_limits<T>::max(),
                                                        T(100),
                                                        T(10),
                                                        T(1),
                                                        T(0),
                                                        std::numeric_limits<T>::lowest()});
}

template <typename T>
auto empty()
{
  return cudf::test::fixed_width_column_wrapper<T>();
}

template <typename T>
auto nulls_after()
{
  return cudf::test::fixed_width_column_wrapper<T, int32_t>({0, 0}, {1, 0});
}

template <typename T>
auto nulls_before()
{
  return cudf::test::fixed_width_column_wrapper<T, int32_t>({0, 0}, {0, 1});
}

// ----- bool

template <cudf::concepts::boolean T>
cudf::test::fixed_width_column_wrapper<bool> ascending()
{
  return cudf::test::fixed_width_column_wrapper<bool>({false, false, true, true});
}

template <cudf::concepts::boolean T>
cudf::test::fixed_width_column_wrapper<bool> descending()
{
  return cudf::test::fixed_width_column_wrapper<bool>({true, true, false, false});
}

// ----- chrono types

template <cudf::concepts::chrono T>
cudf::test::fixed_width_column_wrapper<T> ascending()
{
  return cudf::test::fixed_width_column_wrapper<T>({T::min(), T::max()});
}

template <cudf::concepts::chrono T>
cudf::test::fixed_width_column_wrapper<T> descending()
{
  return cudf::test::fixed_width_column_wrapper<T>({T::max(), T::min()});
}

// ----- string_view

template <cudf::concepts::string_view T>
cudf::test::strings_column_wrapper ascending()
{
  return cudf::test::strings_column_wrapper({"A", "B"});
}

template <cudf::concepts::string_view T>
cudf::test::strings_column_wrapper descending()
{
  return cudf::test::strings_column_wrapper({"B", "A"});
}

template <>
auto empty<cudf::string_view>()
{
  return cudf::test::strings_column_wrapper();
}

template <>
auto nulls_after<cudf::string_view>()
{
  return cudf::test::strings_column_wrapper({"identical", ""}, {true, false});
}

template <>
auto nulls_before<cudf::string_view>()
{
  return cudf::test::strings_column_wrapper({"", "identical"}, {false, true});
}

// ----- struct_view {"nestedInt" : {"Int" : 0 }, "float" : 1}

template <cudf::concepts::struct_view T>
cudf::test::structs_column_wrapper ascending()
{
  using T1     = int32_t;
  auto int_col = cudf::test::fixed_width_column_wrapper<int32_t>({std::numeric_limits<T1>::lowest(),
                                                                  T1(-100),
                                                                  T1(-10),
                                                                  T1(-10),
                                                                  T1(0),
                                                                  T1(10),
                                                                  T1(10),
                                                                  T1(100),
                                                                  std::numeric_limits<T1>::max()});
  auto nestedInt_col = cudf::test::structs_column_wrapper{{int_col}};
  auto float_col     = ascending<float>();
  return cudf::test::structs_column_wrapper{{nestedInt_col, float_col}};
}

template <cudf::concepts::struct_view T>
cudf::test::structs_column_wrapper descending()
{
  using T1 = int32_t;
  auto int_col =
    cudf::test::fixed_width_column_wrapper<int32_t>({std::numeric_limits<T1>::max(),
                                                     T1(100),
                                                     T1(10),
                                                     T1(10),
                                                     T1(0),
                                                     T1(-10),
                                                     T1(-10),
                                                     T1(-100),
                                                     std::numeric_limits<T1>::lowest()});
  auto nestedInt_col = cudf::test::structs_column_wrapper{{int_col}};
  auto float_col     = descending<float>();
  return cudf::test::structs_column_wrapper{{nestedInt_col, float_col}};
}

template <>
auto empty<cudf::struct_view>()
{
  auto int_col = cudf::test::fixed_width_column_wrapper<int32_t>();
  auto col1    = cudf::test::structs_column_wrapper{{int_col}};
  auto col2    = cudf::test::fixed_width_column_wrapper<float>();
  return cudf::test::structs_column_wrapper{{col1, col2}};
}

template <>
auto nulls_after<cudf::struct_view>()
{
  auto int_col = cudf::test::fixed_width_column_wrapper<int32_t>({1, 1});
  auto col1    = cudf::test::structs_column_wrapper{{int_col}};
  auto col2    = cudf::test::fixed_width_column_wrapper<float>({1, 1});
  return cudf::test::structs_column_wrapper{{col1, col2}, {true, false}};
}

template <>
auto nulls_before<cudf::struct_view>()
{
  auto int_col = cudf::test::fixed_width_column_wrapper<int32_t>({1, 1});
  auto col1    = cudf::test::structs_column_wrapper{{int_col}};
  auto col2    = cudf::test::fixed_width_column_wrapper<float>({1, 1});
  return cudf::test::structs_column_wrapper{{col1, col2}, {false, true}};
}

using lcw = cudf::test::lists_column_wrapper<int32_t>;
using cudf::test::iterators::null_at;
/*
List<List<List<int>
[
  [[[0]], [[0]], [[0]]],                        0
  [[[0], [0], [0]]],                            1
  [[[0, 0]], [[0, 0, 0, 0, 0, 0, 0, 0]], [[0]]] 2
  [[[0, 0, 0]]],                                3
  [[[0, 0, 0]], [[0]], [[0]]],                  4
]
*/

template <cudf::concepts::list_view T>
lcw ascending()
{
  return lcw{{{{0}}, {{0}}, {{0}}},
             {{{0}, {0}, {0}}},
             {{{0, 0}}, {{0, 0, 0, 0, 0, 0, 0, 0}}, {{0}}},
             {{{0, 0, 0}}},
             {{{0, 0, 0}}, {{0}}, {{0}}}};
}

template <cudf::concepts::list_view T>
lcw descending()
{
  return lcw{{{{0, 0, 0}}, {{0}}, {{0}}},
             {{{0, 0, 0}}},
             {{{0, 0}}, {{0, 0, 0, 0, 0, 0, 0, 0}}, {{0}}},

             {{{0}, {0}, {0}}},
             {{{0}}, {{0}}, {{0}}}};
}

template <>
auto empty<cudf::list_view>()
{
  return lcw{};
}

template <>
auto nulls_after<cudf::list_view>()
{
  return lcw{{{1}, {2, 2}, {0}}, null_at(2)};
}

template <>
auto nulls_before<cudf::list_view>()
{
  return lcw{{{0}, {1}, {2, 2}}, null_at(0)};
}

}  // namespace testdata

// =============================================================================
// ---- tests ------------------------------------------------------------------

template <typename T>
struct IsSortedTest : public cudf::test::BaseFixture {};

using SupportedTypes = cudf::test::
  Concat<cudf::test::ComparableTypes, cudf::test::Types<cudf::struct_view>, cudf::test::ListTypes>;
TYPED_TEST_SUITE(IsSortedTest, SupportedTypes);

TYPED_TEST(IsSortedTest, NoColumns)
{
  cudf::table_view in{std::vector<cudf::table_view>{}};
  std::vector<cudf::order> order{};
  std::vector<cudf::null_order> null_precedence{};

  auto actual = cudf::is_sorted(in, order, null_precedence);

  EXPECT_EQ(true, actual);
}

TYPED_TEST(IsSortedTest, NoRows)
{
  using T = TypeParam;

  if (std::is_same_v<T, cudf::string_view>) {
    // cudf::test::strings_column_wrapper does not yet support empty columns.
    return;
  } else {
    auto col1 = testdata::empty<T>();
    auto col2 = testdata::empty<T>();

    cudf::table_view in{{col1, col2}};
    std::vector<cudf::order> order{cudf::order::ASCENDING, cudf::order::DESCENDING};
    std::vector<cudf::null_order> null_precedence{};

    auto actual = cudf::is_sorted(in, order, null_precedence);

    EXPECT_EQ(true, actual);
  }
}

TYPED_TEST(IsSortedTest, Ascending)
{
  using T = TypeParam;

  auto col1 = testdata::ascending<T>();
  cudf::table_view in{{col1}};
  std::vector<cudf::order> order{cudf::order::ASCENDING};
  std::vector<cudf::null_order> null_precedence{};

  auto actual = cudf::is_sorted(in, order, null_precedence);

  EXPECT_EQ(true, actual);
}

TYPED_TEST(IsSortedTest, AscendingFalse)
{
  using T = TypeParam;

  auto col1 = testdata::descending<T>();
  cudf::table_view in{{col1}};
  std::vector<cudf::order> order{cudf::order::ASCENDING};
  std::vector<cudf::null_order> null_precedence{};

  auto actual = cudf::is_sorted(in, order, {});

  EXPECT_EQ(false, actual);
}

TYPED_TEST(IsSortedTest, Descending)
{
  using T = TypeParam;

  auto col1 = testdata::descending<T>();

  cudf::table_view in{{col1}};
  std::vector<cudf::order> order{cudf::order::DESCENDING};
  std::vector<cudf::null_order> null_precedence{};

  auto actual = cudf::is_sorted(in, order, null_precedence);

  EXPECT_EQ(true, actual);
}

TYPED_TEST(IsSortedTest, DescendingFalse)
{
  using T = TypeParam;

  auto col1 = testdata::ascending<T>();

  cudf::table_view in{{col1}};
  std::vector<cudf::order> order{cudf::order::DESCENDING};
  std::vector<cudf::null_order> null_precedence{};

  auto actual = cudf::is_sorted(in, order, null_precedence);

  EXPECT_EQ(false, actual);
}

TYPED_TEST(IsSortedTest, NullsAfter)
{
  using T = TypeParam;

  auto col1 = testdata::nulls_after<T>();

  cudf::table_view in{{col1}};
  std::vector<cudf::order> order{};
  std::vector<cudf::null_order> null_precedence{cudf::null_order::AFTER};

  auto actual = cudf::is_sorted(in, order, null_precedence);

  EXPECT_EQ(true, actual);
}

TYPED_TEST(IsSortedTest, NullsAfterFalse)
{
  using T = TypeParam;

  auto col1 = testdata::nulls_before<T>();

  cudf::table_view in{{col1}};
  std::vector<cudf::order> order{};
  std::vector<cudf::null_order> null_precedence{cudf::null_order::AFTER};

  auto actual = cudf::is_sorted(in, order, null_precedence);

  EXPECT_EQ(false, actual);
}

TYPED_TEST(IsSortedTest, NullsBefore)
{
  using T = TypeParam;

  auto col1 = testdata::nulls_before<T>();

  cudf::table_view in{{col1}};
  std::vector<cudf::order> order{};
  std::vector<cudf::null_order> null_precedence{cudf::null_order::BEFORE};

  auto actual = cudf::is_sorted(in, order, null_precedence);

  EXPECT_EQ(true, actual);
}

TYPED_TEST(IsSortedTest, NullsBeforeFalse)
{
  using T = TypeParam;

  auto col1 = testdata::nulls_after<T>();

  cudf::table_view in{{col1}};
  std::vector<cudf::order> order{};
  std::vector<cudf::null_order> null_precedence{cudf::null_order::BEFORE};

  auto actual = cudf::is_sorted(in, order, null_precedence);

  EXPECT_EQ(false, actual);
}

TYPED_TEST(IsSortedTest, OrderArgsTooFew)
{
  using T = TypeParam;

  auto col1 = testdata::ascending<T>();
  auto col2 = testdata::ascending<T>();

  cudf::table_view in{{col1, col2}};
  std::vector<cudf::order> order{cudf::order::ASCENDING};
  std::vector<cudf::null_order> null_precedence{};

  EXPECT_THROW(cudf::is_sorted(in, order, null_precedence), cudf::logic_error);
}

TYPED_TEST(IsSortedTest, OrderArgsTooMany)
{
  using T = TypeParam;

  auto col1 = testdata::ascending<T>();

  cudf::table_view in{{col1}};
  std::vector<cudf::order> order{cudf::order::ASCENDING, cudf::order::ASCENDING};
  std::vector<cudf::null_order> null_precedence{};

  EXPECT_THROW(cudf::is_sorted(in, order, null_precedence), cudf::logic_error);
}

TYPED_TEST(IsSortedTest, NullOrderArgsTooFew)
{
  using T = TypeParam;

  auto col1 = testdata::nulls_before<T>();
  auto col2 = testdata::nulls_before<T>();

  cudf::table_view in{{col1, col2}};
  std::vector<cudf::order> order{};
  std::vector<cudf::null_order> null_precedence{cudf::null_order::BEFORE};

  EXPECT_THROW(cudf::is_sorted(in, order, null_precedence), cudf::logic_error);
}

TYPED_TEST(IsSortedTest, NullOrderArgsTooMany)
{
  using T = TypeParam;

  auto col1 = testdata::nulls_before<T>();

  cudf::table_view in{{col1}};
  std::vector<cudf::order> order{};
  std::vector<cudf::null_order> null_precedence{cudf::null_order::BEFORE, cudf::null_order::BEFORE};

  EXPECT_THROW(cudf::is_sorted(in, order, null_precedence), cudf::logic_error);
}

struct IsSortedNestedTest : public cudf::test::BaseFixture {};

TEST_F(IsSortedNestedTest, ListOfStructsExplicitMemoryResources)
{
  auto values  = cudf::test::fixed_width_column_wrapper<int32_t>{1, 2, 1, 3};
  auto offsets = cudf::test::fixed_width_column_wrapper<cudf::size_type>{0, 2, 4};
  auto structs = cudf::test::structs_column_wrapper{{values}};
  auto const lists =
    cudf::make_lists_column(2,
                            offsets.release(),
                            structs.release(),
                            0,
                            cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
  auto const input = cudf::table_view{{lists->view()}};
  auto harness     = cudf::test::memory_resource_test_harness{};
  cudf::test::expect_api_uses_memory_resources(
    harness,
    [&](cudf::memory_resources mr) {
      return cudf::is_sorted(input, {}, {}, cudf::test::get_default_stream(), mr);
    },
    [](auto) { return 0; },
    [](auto result) { EXPECT_TRUE(result); },
    {cudf::test::output_allocation_expectation::EXACT,
     cudf::test::temporary_allocation_expectation::SOME});
}

TEST_F(IsSortedNestedTest, EqualAdjacentRows)
{
  // https://github.com/rapidsai/cudf/issues/25964
  using int32s  = cudf::test::fixed_width_column_wrapper<int32_t>;
  using lcw     = cudf::test::lists_column_wrapper<int32_t>;
  auto const AS = std::vector<cudf::order>{cudf::order::ASCENDING};
  auto const DS = std::vector<cudf::order>{cudf::order::DESCENDING};
  auto const NB = std::vector<cudf::null_order>{cudf::null_order::BEFORE};

  {
    auto child   = int32s{1, 1, 2};
    auto structs = cudf::test::structs_column_wrapper{{child}};
    EXPECT_TRUE(cudf::is_sorted(cudf::table_view{{structs}}, AS, NB));
  }
  {
    auto child   = int32s{2, 1, 1};
    auto structs = cudf::test::structs_column_wrapper{{child}};
    EXPECT_TRUE(cudf::is_sorted(cudf::table_view{{structs}}, DS, NB));
    EXPECT_FALSE(cudf::is_sorted(cudf::table_view{{structs}}, AS, NB));
  }
  {
    // [null, null, {1}]
    auto child   = int32s{0, 0, 1};
    auto structs = cudf::test::structs_column_wrapper{{child}, {false, false, true}};
    EXPECT_TRUE(cudf::is_sorted(cudf::table_view{{structs}}, AS, NB));
  }
  {
    auto lists = lcw{{1}, {1}, {2}};
    EXPECT_TRUE(cudf::is_sorted(cudf::table_view{{lists}}, AS, NB));
  }
  {
    auto lists = lcw{{2}, {1}, {1}};
    EXPECT_TRUE(cudf::is_sorted(cudf::table_view{{lists}}, DS, NB));
    EXPECT_FALSE(cudf::is_sorted(cudf::table_view{{lists}}, AS, NB));
  }
  {
    // tie across the whole row with one nested column
    auto col0     = int32s{1, 1, 2};
    auto child    = int32s{3, 3, 1};
    auto structs  = cudf::test::structs_column_wrapper{{child}};
    auto const in = cudf::table_view{{col0, structs}};
    EXPECT_TRUE(cudf::is_sorted(in, {cudf::order::ASCENDING, cudf::order::ASCENDING}, {}));
  }
  {
    // output of sort with duplicates must pass is_sorted
    auto lists        = lcw{{2}, {1}, {2}, {1}, {}};
    auto const in     = cudf::table_view{{lists}};
    auto const sorted = cudf::sort(in, AS, NB);
    EXPECT_TRUE(cudf::is_sorted(sorted->view(), AS, NB));
  }
}

TEST_F(IsSortedNestedTest, SlicedListsOfStructsWithNulls)
{
  // https://github.com/rapidsai/cudf/issues/25965
  using int32s              = cudf::test::fixed_width_column_wrapper<int32_t>;
  auto const AS             = std::vector<cudf::order>{cudf::order::ASCENDING};
  auto const NB             = std::vector<cudf::null_order>{cudf::null_order::BEFORE};
  auto const expected_order = cudf::test::fixed_width_column_wrapper<cudf::size_type>{0, 1};

  // [ [{1}], null, [{0}] ]
  auto const make_lists_of_structs = [] {
    auto child                   = int32s{1, 0};
    auto structs                 = cudf::test::structs_column_wrapper{{child}};
    auto valids                  = std::vector<bool>{true, false, true};
    auto [null_mask, null_count] = cudf::test::detail::make_null_mask(valids.begin(), valids.end());
    return cudf::make_lists_column(
      3, int32s{0, 1, 1, 2}.release(), structs.release(), null_count, std::move(null_mask));
  };
  {
    auto const full  = make_lists_of_structs();
    auto const view  = cudf::slice(full->view(), {1, 3}).front();  // [null, [{0}]]
    auto const input = cudf::table_view{{view}};
    EXPECT_TRUE(cudf::is_sorted(input, AS, NB));
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*cudf::sorted_order(input, AS, NB), expected_order);
  }
  {
    // [ [[{1}]], null, [[{0}]] ]
    auto valids                  = std::vector<bool>{true, false, true};
    auto [null_mask, null_count] = cudf::test::detail::make_null_mask(valids.begin(), valids.end());
    auto inner                   = [] {
      auto child   = int32s{1, 0};
      auto structs = cudf::test::structs_column_wrapper{{child}};
      return cudf::make_lists_column(2,
                                     int32s{0, 1, 2}.release(),
                                     structs.release(),
                                     0,
                                     cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
    }();
    auto const full = cudf::make_lists_column(
      3, int32s{0, 1, 1, 2}.release(), std::move(inner), null_count, std::move(null_mask));
    auto const view  = cudf::slice(full->view(), {1, 3}).front();  // [null, [[{0}]]]
    auto const input = cudf::table_view{{view}};
    EXPECT_TRUE(cudf::is_sorted(input, AS, NB));
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*cudf::sorted_order(input, AS, NB), expected_order);
  }
}

TEST_F(IsSortedNestedTest, EmptySliceOfListsOfStructs)
{
  // https://github.com/rapidsai/cudf/issues/25966
  using int32s  = cudf::test::fixed_width_column_wrapper<int32_t>;
  auto const AS = std::vector<cudf::order>{cudf::order::ASCENDING};
  auto const NB = std::vector<cudf::null_order>{cudf::null_order::BEFORE};

  // [ [], [null] ]
  auto child   = int32s{{0}, {false}};
  auto structs = cudf::test::structs_column_wrapper{{child}, {false}};
  auto const full =
    cudf::make_lists_column(2,
                            int32s{0, 0, 1}.release(),
                            structs.release(),
                            0,
                            cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
  auto const view  = cudf::slice(full->view(), {0, 1}).front();  // [ [] ]
  auto const input = cudf::table_view{{view}};
  EXPECT_TRUE(cudf::is_sorted(input, AS, NB));
  auto const expected_order = cudf::test::fixed_width_column_wrapper<cudf::size_type>{0};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*cudf::sorted_order(input, AS, NB), expected_order);
}

template <typename T>
struct IsSortedFixedWidthOnly : public cudf::test::BaseFixture {};

TYPED_TEST_SUITE(IsSortedFixedWidthOnly, cudf::test::FixedWidthTypes);

CUDF_TEST_PROGRAM_MAIN()
