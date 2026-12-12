/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/iterator_utilities.hpp>
#include <cudf_test/memory_resource_utilities.hpp>
#include <cudf_test/type_lists.hpp>

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/copying.hpp>
#include <cudf/fixed_point/fixed_point.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/lists/sorting.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/sorting.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <cuda/iterator>

#include <algorithm>
#include <cmath>
#include <iterator>
#include <limits>
#include <memory>
#include <source_location>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

using TestTypes = cudf::test::
  Concat<cudf::test::IntegralTypesNotBool, cudf::test::FloatingPointTypes, cudf::test::ChronoTypes>;

namespace {
// top_k and top_k_order return rows in no particular order, so tests sort before comparing.
std::unique_ptr<cudf::column> sorted(std::unique_ptr<cudf::column> col)
{
  return std::move(cudf::sort(cudf::table_view({col->view()}))->release().front());
}

// segmented_top_k and segmented_top_k_order return each segment's rows in no particular order, so
// tests sort each list of both the expected and the result columns before comparing them. This
// checks which rows are selected, not their order. Which rows are selected among values tied at
// the k-th position is also unspecified, so the tests avoid such ties.
void expect_lists_equal_unordered(
  cudf::column_view const& expected,
  cudf::column_view const& result,
  std::source_location const& location = std::source_location::current())
{
  SCOPED_TRACE("Original failure location: " + std::string{location.file_name()} + ":" +
               std::to_string(location.line()));
  auto constexpr asc   = cudf::order::ASCENDING;
  auto constexpr after = cudf::null_order::AFTER;
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(
    cudf::lists::sort_lists(cudf::lists_column_view(expected), asc, after)->view(),
    cudf::lists::sort_lists(cudf::lists_column_view(result), asc, after)->view());
}

void expect_lists_equivalent_unordered(
  cudf::column_view const& expected,
  cudf::column_view const& result,
  std::source_location const& location = std::source_location::current())
{
  SCOPED_TRACE("Original failure location: " + std::string{location.file_name()} + ":" +
               std::to_string(location.line()));
  auto constexpr asc   = cudf::order::ASCENDING;
  auto constexpr after = cudf::null_order::AFTER;
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
    cudf::lists::sort_lists(cudf::lists_column_view(expected), asc, after)->view(),
    cudf::lists::sort_lists(cudf::lists_column_view(result), asc, after)->view());
}
}  // namespace

template <typename T>
struct TopKTypes : public cudf::test::BaseFixture {};

TYPED_TEST_SUITE(TopKTypes, TestTypes);

TYPED_TEST(TopKTypes, TopK)
{
  using T = TypeParam;

  auto itr   = cuda::counting_iterator<int32_t>{0};
  auto input = cudf::test::fixed_width_column_wrapper<T, int32_t>(itr, itr + 100);
  auto expected =
    cudf::test::fixed_width_column_wrapper<T, int32_t>({90, 91, 92, 93, 94, 95, 96, 97, 98, 99});
  auto result = cudf::top_k(input, 10);
  result      = std::move(cudf::sort(cudf::table_view({result->view()}))->release().front());
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(expected, result->view());
  result = cudf::top_k_order(input, 10);
  result = std::move(cudf::sort(cudf::table_view({result->view()}))->release().front());
  auto expected_order = cudf::test::fixed_width_column_wrapper<cudf::size_type>(
    {90, 91, 92, 93, 94, 95, 96, 97, 98, 99});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(expected_order, result->view());

  result   = cudf::top_k(input, 10, cudf::order::ASCENDING);
  result   = std::move(cudf::sort(cudf::table_view({result->view()}))->release().front());
  expected = cudf::test::fixed_width_column_wrapper<T, int32_t>({0, 1, 2, 3, 4, 5, 6, 7, 8, 9});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(expected, result->view());
  result = cudf::top_k_order(input, 10, cudf::order::ASCENDING);
  result = std::move(cudf::sort(cudf::table_view({result->view()}))->release().front());
  expected_order =
    cudf::test::fixed_width_column_wrapper<cudf::size_type>({0, 1, 2, 3, 4, 5, 6, 7, 8, 9});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(expected_order, result->view());
}

TYPED_TEST(TopKTypes, TopK_Nulls)
{
  using T = TypeParam;

  // Row 4 is null. Nulls are ordered after every non-null row in either direction, so it never
  // reaches the top 10.
  auto itr   = cuda::counting_iterator<int32_t>{0};
  auto input = cudf::test::fixed_width_column_wrapper<T, int32_t>(
    itr, itr + 100, cudf::test::iterators::null_at(4));

  auto expected =
    cudf::test::fixed_width_column_wrapper<T, int32_t>({90, 91, 92, 93, 94, 95, 96, 97, 98, 99});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(expected, sorted(cudf::top_k(input, 10))->view());
  auto expected_order = cudf::test::fixed_width_column_wrapper<cudf::size_type>(
    {90, 91, 92, 93, 94, 95, 96, 97, 98, 99});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(expected_order, sorted(cudf::top_k_order(input, 10))->view());

  expected = cudf::test::fixed_width_column_wrapper<T, int32_t>({0, 1, 2, 3, 5, 6, 7, 8, 9, 10});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
    expected, sorted(cudf::top_k(input, 10, cudf::order::ASCENDING))->view());
  expected_order =
    cudf::test::fixed_width_column_wrapper<cudf::size_type>({0, 1, 2, 3, 5, 6, 7, 8, 9, 10});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
    expected_order, sorted(cudf::top_k_order(input, 10, cudf::order::ASCENDING))->view());
}

TYPED_TEST(TopKTypes, TopKNullsLast)
{
  using T = TypeParam;

  // Values 0-9 with rows 3 and 7 null. A null is selected only when k exceeds the number of
  // non-null rows. The non-null values are distinct, so each expected set is unique.
  auto input = cudf::test::fixed_width_column_wrapper<T, int32_t>({0, 1, 2, 0, 4, 5, 6, 0, 8, 9},
                                                                  {1, 1, 1, 0, 1, 1, 1, 0, 1, 1});

  // Ascending: the three smallest values.
  auto expected = cudf::test::fixed_width_column_wrapper<cudf::size_type>({0, 1, 2});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
    expected, sorted(cudf::top_k_order(input, 3, cudf::order::ASCENDING))->view());

  // Descending: the three largest values.
  expected = cudf::test::fixed_width_column_wrapper<cudf::size_type>({6, 8, 9});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
    expected, sorted(cudf::top_k_order(input, 3, cudf::order::DESCENDING))->view());

  // k equal to the number of non-null rows takes exactly those rows, in either direction.
  expected = cudf::test::fixed_width_column_wrapper<cudf::size_type>({0, 1, 2, 4, 5, 6, 8, 9});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
    expected, sorted(cudf::top_k_order(input, 8, cudf::order::ASCENDING))->view());
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
    expected, sorted(cudf::top_k_order(input, 8, cudf::order::DESCENDING))->view());

  // A larger k adds a null. Compare values, since which null row is taken is unspecified.
  auto padded = cudf::test::fixed_width_column_wrapper<T, int32_t>({0, 0, 1, 2, 4, 5, 6, 8, 9},
                                                                   {0, 1, 1, 1, 1, 1, 1, 1, 1});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
    padded, sorted(cudf::top_k(input, 9, cudf::order::ASCENDING))->view());
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
    padded, sorted(cudf::top_k(input, 9, cudf::order::DESCENDING))->view());

  // top_k takes the same path, so check it once.
  auto expected_values = cudf::test::fixed_width_column_wrapper<T, int32_t>({6, 8, 9});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
    expected_values, sorted(cudf::top_k(input, 3, cudf::order::DESCENDING))->view());
}

TYPED_TEST(TopKTypes, TopKNullsFirst)
{
  using T = TypeParam;

  // Values 0-9 with rows 3 and 7 null. With NULLS FIRST, nulls appear as the smallest
  // (ASCENDING + BEFORE) or largest (DESCENDING + AFTER) values, entering the top k ahead of
  // non-null rows. Every non-null value is distinct, so each expected set is unique.
  auto input = cudf::test::fixed_width_column_wrapper<T, int32_t>({0, 1, 2, 0, 4, 5, 6, 0, 8, 9},
                                                                  {1, 1, 1, 0, 1, 1, 1, 0, 1, 1});

  // Ascending, nulls first: both nulls, then the smallest value.
  auto expected = cudf::test::fixed_width_column_wrapper<cudf::size_type>({0, 3, 7});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
    expected,
    sorted(cudf::top_k_order(input, 3, cudf::order::ASCENDING, cudf::null_order::BEFORE))->view());

  // Descending, nulls first: both nulls, then the largest value.
  expected = cudf::test::fixed_width_column_wrapper<cudf::size_type>({3, 7, 9});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
    expected,
    sorted(cudf::top_k_order(input, 3, cudf::order::DESCENDING, cudf::null_order::AFTER))->view());

  // k equal to the null count takes exactly the null rows.
  expected = cudf::test::fixed_width_column_wrapper<cudf::size_type>({3, 7});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
    expected,
    sorted(cudf::top_k_order(input, 2, cudf::order::ASCENDING, cudf::null_order::BEFORE))->view());

  // top_k (ascending, nulls first): sorted() uses nulls-first by default, so nulls precede the
  // valid value.
  auto expected_values = cudf::test::fixed_width_column_wrapper<T, int32_t>({0, 0, 0}, {0, 0, 1});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
    expected_values,
    sorted(cudf::top_k(input, 3, cudf::order::ASCENDING, cudf::null_order::BEFORE))->view());

  // top_k (descending, nulls first): two nulls then 9, sorted nulls-first.
  expected_values = cudf::test::fixed_width_column_wrapper<T, int32_t>({0, 0, 9}, {0, 0, 1});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
    expected_values,
    sorted(cudf::top_k(input, 3, cudf::order::DESCENDING, cudf::null_order::AFTER))->view());
}

TYPED_TEST(TopKTypes, TopKNullsSliced)
{
  using T = TypeParam;

  // Values equal their row index and every seventh row is null. The slice starts at row 33, which
  // is not a multiple of the bitmask word size, so null checks must apply the view's offset.
  auto const is_valid = [](cudf::size_type row) { return row % 7 != 0; };
  auto const rows     = cuda::counting_iterator<int32_t>{0};
  auto const full     = cudf::test::fixed_width_column_wrapper<T, int32_t>(
    rows, rows + 100, cuda::transform_iterator(rows, is_valid));
  auto const input = cudf::slice(full, {33, 95}).front();

  // Indices are relative to the slice: row 89 is index 56.
  auto expected = cudf::test::fixed_width_column_wrapper<cudf::size_type>({56, 57, 59, 60, 61});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(expected, sorted(cudf::top_k_order(input, 5))->view());
  expected = cudf::test::fixed_width_column_wrapper<cudf::size_type>({0, 1, 3, 4, 5});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
    expected, sorted(cudf::top_k_order(input, 5, cudf::order::ASCENDING))->view());

  // The slice holds 53 non-null rows, so k = 55 takes all of them plus two nulls.
  auto valid_values = std::vector<int32_t>{};
  std::copy_if(rows + 33, rows + 95, std::back_inserter(valid_values), is_valid);
  auto const expected_values =
    cudf::test::fixed_width_column_wrapper<T, int32_t>(valid_values.begin(), valid_values.end());
  for (auto const topk_order : {cudf::order::ASCENDING, cudf::order::DESCENDING}) {
    auto const result = sorted(cudf::top_k(input, 55, topk_order));
    EXPECT_EQ(result->null_count(), 2);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(expected_values,
                                        cudf::slice(result->view(), {2, 55}).front());
  }
}

template <typename T>
struct TopKFloatingPoint : public cudf::test::BaseFixture {};

TYPED_TEST_SUITE(TopKFloatingPoint, cudf::test::FloatingPointTypes);

TYPED_TEST(TopKFloatingPoint, NaNsOrderLast)
{
  using T = TypeParam;

  auto const nan     = std::numeric_limits<T>::quiet_NaN();
  auto const neg_nan = std::copysign(nan, T{-1});

  // NaNs compare equal to each other and greater than every other value, whatever their sign. Each
  // k avoids splitting a group of equal values, so the expected set is unique.
  auto input = cudf::test::fixed_width_column_wrapper<T>({T{2}, neg_nan, T{1}, nan, T{3}});

  auto result         = sorted(cudf::top_k_order(input, 3, cudf::order::ASCENDING));
  auto expected_order = cudf::test::fixed_width_column_wrapper<cudf::size_type>({0, 2, 4});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected_order, result->view());

  result         = sorted(cudf::top_k_order(input, 2));
  expected_order = cudf::test::fixed_width_column_wrapper<cudf::size_type>({1, 3});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected_order, result->view());

  result         = sorted(cudf::top_k_order(input, 3));
  expected_order = cudf::test::fixed_width_column_wrapper<cudf::size_type>({1, 3, 4});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected_order, result->view());
}

TYPED_TEST(TopKFloatingPoint, Infinities)
{
  using T = TypeParam;

  auto const nan = std::numeric_limits<T>::quiet_NaN();
  auto const inf = std::numeric_limits<T>::infinity();

  // NaN ranks above +infinity.
  auto input = cudf::test::fixed_width_column_wrapper<T>({inf, -inf, T{0}, nan});

  auto result         = sorted(cudf::top_k_order(input, 2, cudf::order::ASCENDING));
  auto expected_order = cudf::test::fixed_width_column_wrapper<cudf::size_type>({1, 2});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected_order, result->view());

  result         = sorted(cudf::top_k_order(input, 2));
  expected_order = cudf::test::fixed_width_column_wrapper<cudf::size_type>({0, 3});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected_order, result->view());

  auto values   = sorted(cudf::top_k(input, 2, cudf::order::ASCENDING));
  auto expected = cudf::test::fixed_width_column_wrapper<T>({-inf, T{0}});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, values->view());
}

TYPED_TEST(TopKFloatingPoint, SignedZeros)
{
  using T = TypeParam;

  // -0.0 and +0.0 compare equal. Each k takes both, so the expected set is unique.
  auto input = cudf::test::fixed_width_column_wrapper<T>({T{-0.0}, T{1}, T{0.0}, T{-1}});

  auto result         = sorted(cudf::top_k_order(input, 3, cudf::order::ASCENDING));
  auto expected_order = cudf::test::fixed_width_column_wrapper<cudf::size_type>({0, 2, 3});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected_order, result->view());

  result         = sorted(cudf::top_k_order(input, 3));
  expected_order = cudf::test::fixed_width_column_wrapper<cudf::size_type>({0, 1, 2});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected_order, result->view());
}

TYPED_TEST(TopKFloatingPoint, NullsAndNaNs)
{
  using T = TypeParam;

  auto const nan = std::numeric_limits<T>::quiet_NaN();
  auto const inf = std::numeric_limits<T>::infinity();

  // Ascending order is -inf(4) < 1(0) < 2(5) < NaN(1) == NaN(6). Rows 2 and 3 are null, which
  // neither direction reaches here.
  auto input = cudf::test::fixed_width_column_wrapper<T>({T{1}, nan, T{0}, T{0}, -inf, T{2}, nan},
                                                         {1, 1, 0, 0, 1, 1, 1});

  // Ascending: -inf, then 1.
  auto expected = cudf::test::fixed_width_column_wrapper<cudf::size_type>({0, 4});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
    expected, sorted(cudf::top_k_order(input, 2, cudf::order::ASCENDING))->view());

  // Descending: the two NaNs, which outrank every value.
  expected = cudf::test::fixed_width_column_wrapper<cudf::size_type>({1, 6});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
    expected, sorted(cudf::top_k_order(input, 2, cudf::order::DESCENDING))->view());
}

TYPED_TEST(TopKFloatingPoint, MultiBlock)
{
  using T = TypeParam;

  // Distinct finite values mixed with NaNs of both signs, infinities, and signed zeros, with and
  // without nulls. Each k ends among the distinct finite values, so the expected set is unique.
  auto constexpr num_rows = cudf::size_type{100'000};
  auto const nan          = std::numeric_limits<T>::quiet_NaN();
  auto const inf          = std::numeric_limits<T>::infinity();
  auto values             = std::vector<T>(num_rows);
  for (cudf::size_type row = 0; row < num_rows; ++row) {
    switch (row % 1000) {
      case 7: values[row] = std::copysign(nan, row % 2000 == 7 ? T{1} : T{-1}); break;
      case 11: values[row] = inf; break;
      case 13: values[row] = -inf; break;
      case 17: values[row] = T{-0.0}; break;
      case 19: values[row] = T{0.0}; break;
      default: values[row] = static_cast<T>(row) - T{50'000}; break;
    }
  }
  auto const is_valid = [](cudf::size_type row) { return row % 10 != 5; };

  // NaNs compare equal to each other and greater than every other value.
  auto const less = [](T lhs, T rhs) {
    return std::isnan(rhs) ? !std::isnan(lhs) : (!std::isnan(lhs) && lhs < rhs);
  };
  auto const expected_rows = [&](cudf::size_type k, cudf::order topk_order, bool with_nulls) {
    auto rows = std::vector<cudf::size_type>{};
    for (cudf::size_type row = 0; row < num_rows; ++row) {
      if (!with_nulls || is_valid(row)) { rows.push_back(row); }
    }
    std::stable_sort(rows.begin(), rows.end(), [&](auto lhs, auto rhs) {
      return topk_order == cudf::order::ASCENDING ? less(values[lhs], values[rhs])
                                                  : less(values[rhs], values[lhs]);
    });
    rows.resize(k);
    std::sort(rows.begin(), rows.end());
    return cudf::test::fixed_width_column_wrapper<cudf::size_type>(rows.begin(), rows.end());
  };

  auto const rows     = cuda::counting_iterator<cudf::size_type>{0};
  auto const nullable = cudf::test::fixed_width_column_wrapper<T>(
    values.begin(), values.end(), cuda::transform_iterator(rows, is_valid));
  auto const non_nullable = cudf::test::fixed_width_column_wrapper<T>(values.begin(), values.end());

  // 100 NaNs and 100 +infinities lead in descending order; 100 -infinities lead in ascending order.
  for (auto const with_nulls : {false, true}) {
    auto const input = with_nulls ? cudf::column_view{nullable} : cudf::column_view{non_nullable};
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected_rows(210, cudf::order::DESCENDING, with_nulls),
                                   sorted(cudf::top_k_order(input, 210))->view());
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(
      expected_rows(110, cudf::order::ASCENDING, with_nulls),
      sorted(cudf::top_k_order(input, 110, cudf::order::ASCENDING))->view());
  }
}

TYPED_TEST(TopKFloatingPoint, Segmented)
{
  using T    = TypeParam;
  using LCW  = cudf::test::lists_column_wrapper<T>;
  using LCWO = cudf::test::lists_column_wrapper<cudf::size_type>;

  auto const nan     = std::numeric_limits<T>::quiet_NaN();
  auto const neg_nan = std::copysign(nan, T{-1});
  auto const inf     = std::numeric_limits<T>::infinity();

  // NaNs compare equal to each other and greater than every other value, whatever their sign;
  // -0.0 compares equal to +0.0; nulls are ordered last in either direction. k = 3 never splits a
  // group of equal values, so each expected set is unique. Segment 4 has fewer than k rows.
  // clang-format off
  auto input = cudf::test::fixed_width_column_wrapper<T>(
    {T{2}, nan, T{1}, neg_nan, T{3},      // [0, 5):   NaNs of both signs
     inf, -inf, T{0}, nan,                // [5, 9):   infinities
     T{-0.0}, T{1}, T{0.0}, T{-1},        // [9, 13):  signed zeros
     nan, T{0}, T{5}, nan, T{0},          // [13, 18): rows 14 and 17 are null
     neg_nan, nan},                       // [18, 20): only NaNs
    {1, 1, 1, 1, 1,
     1, 1, 1, 1,
     1, 1, 1, 1,
     1, 0, 1, 1, 0,
     1, 1});
  // clang-format on
  auto offsets = cudf::test::fixed_width_column_wrapper<cudf::size_type>({0, 5, 9, 13, 18, 20});

  {
    auto const expected = LCW{
      {T{3}, nan, nan}, {T{0}, inf, nan}, {T{-0.0}, T{0.0}, T{1}}, {T{5}, nan, nan}, {nan, nan}};
    auto const expected_order = LCWO{{1, 3, 4}, {5, 7, 8}, {9, 10, 11}, {13, 15, 16}, {18, 19}};
    expect_lists_equivalent_unordered(expected, cudf::segmented_top_k(input, offsets, 3)->view());
    expect_lists_equivalent_unordered(expected_order,
                                      cudf::segmented_top_k_order(input, offsets, 3)->view());
  }
  {
    auto const expected       = LCW{{T{1}, T{2}, T{3}},
                                    {-inf, T{0}, inf},
                                    {T{-1}, T{-0.0}, T{0.0}},
                                    {T{5}, nan, nan},
                                    {nan, nan}};
    auto const expected_order = LCWO{{0, 2, 4}, {5, 6, 7}, {9, 11, 12}, {13, 15, 16}, {18, 19}};
    expect_lists_equivalent_unordered(
      expected, cudf::segmented_top_k(input, offsets, 3, cudf::order::ASCENDING)->view());
    expect_lists_equivalent_unordered(
      expected_order,
      cudf::segmented_top_k_order(input, offsets, 3, cudf::order::ASCENDING)->view());
  }
}

TYPED_TEST(TopKFloatingPoint, SegmentedMultiBlock)
{
  using T = TypeParam;

  // Distinct finite values mixed with NaNs of both signs, infinities, a -0.0, and nulls, in
  // segments of 1, 3000, 0, 10000, and 257 rows. In each segment with more than k rows, the NaNs
  // and +infinities (descending) or the -infinities (ascending) number fewer than k, and every
  // other valid value is distinct, so each expected set is unique.
  auto constexpr num_rows = cudf::size_type{13'258};
  auto constexpr k        = cudf::size_type{100};
  auto const nan          = std::numeric_limits<T>::quiet_NaN();
  auto const inf          = std::numeric_limits<T>::infinity();
  auto values             = std::vector<T>(num_rows);
  for (cudf::size_type row = 0; row < num_rows; ++row) {
    switch (row % 1000) {
      case 0: values[row] = nan; break;
      case 500: values[row] = std::copysign(nan, T{-1}); break;
      case 250: values[row] = inf; break;
      case 750: values[row] = -inf; break;
      default: values[row] = static_cast<T>(row) - T{6001}; break;
    }
  }
  values[6001]            = T{-0.0};
  auto const is_valid     = [](cudf::size_type row) { return row % 13 != 5; };
  auto const offsets_host = std::vector<cudf::size_type>{0, 1, 3001, 3001, 13'001, num_rows};

  auto const rows  = cuda::counting_iterator<cudf::size_type>{0};
  auto const input = cudf::test::fixed_width_column_wrapper<T>(
    values.begin(), values.end(), cuda::transform_iterator(rows, is_valid));
  auto const offsets = cudf::test::fixed_width_column_wrapper<cudf::size_type>(offsets_host.begin(),
                                                                               offsets_host.end());

  // NaNs compare equal to each other and greater than every other value.
  auto const less = [](T lhs, T rhs) {
    return std::isnan(rhs) ? !std::isnan(lhs) : (!std::isnan(lhs) && lhs < rhs);
  };
  auto const check = [&](cudf::order topk_order) {
    auto expected_values  = std::vector<T>{};
    auto expected_rows    = std::vector<cudf::size_type>{};
    auto expected_offsets = std::vector<cudf::size_type>{0};
    for (std::size_t seg = 0; seg + 1 < offsets_host.size(); ++seg) {
      auto seg_rows = std::vector<cudf::size_type>{};
      for (auto row = offsets_host[seg]; row < offsets_host[seg + 1]; ++row) {
        if (is_valid(row)) { seg_rows.push_back(row); }
      }
      // Each segment has at least min(k, segment size) valid rows, so no nulls are selected
      auto const seg_size = offsets_host[seg + 1] - offsets_host[seg];
      ASSERT_GE(static_cast<cudf::size_type>(seg_rows.size()), std::min(k, seg_size));
      std::stable_sort(seg_rows.begin(), seg_rows.end(), [&](auto lhs, auto rhs) {
        return topk_order == cudf::order::ASCENDING ? less(values[lhs], values[rhs])
                                                    : less(values[rhs], values[lhs]);
      });
      seg_rows.resize(std::min(k, static_cast<cudf::size_type>(seg_rows.size())));
      auto seg_values = std::vector<T>{};
      for (auto row : seg_rows) {
        seg_values.push_back(values[row]);
      }
      std::sort(seg_rows.begin(), seg_rows.end());
      std::sort(seg_values.begin(), seg_values.end(), less);
      expected_rows.insert(expected_rows.end(), seg_rows.begin(), seg_rows.end());
      expected_values.insert(expected_values.end(), seg_values.begin(), seg_values.end());
      expected_offsets.push_back(static_cast<cudf::size_type>(expected_rows.size()));
    }
    auto const make_lists = [&](auto&& child) {
      auto offsets_col = cudf::test::fixed_width_column_wrapper<cudf::size_type>(
        expected_offsets.begin(), expected_offsets.end());
      return cudf::make_lists_column(static_cast<cudf::size_type>(expected_offsets.size() - 1),
                                     offsets_col.release(),
                                     child.release(),
                                     0,
                                     cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
    };
    auto const expected = make_lists(
      cudf::test::fixed_width_column_wrapper<T>(expected_values.begin(), expected_values.end()));
    auto const expected_order = make_lists(cudf::test::fixed_width_column_wrapper<cudf::size_type>(
      expected_rows.begin(), expected_rows.end()));

    expect_lists_equivalent_unordered(expected->view(),
                                      cudf::segmented_top_k(input, offsets, k, topk_order)->view());
    expect_lists_equivalent_unordered(
      expected_order->view(), cudf::segmented_top_k_order(input, offsets, k, topk_order)->view());
  };
  check(cudf::order::DESCENDING);
  check(cudf::order::ASCENDING);
}

template <typename T>
struct TopKFixedPoint : public cudf::test::BaseFixture {};

TYPED_TEST_SUITE(TopKFixedPoint, cudf::test::FixedPointTypes);

TYPED_TEST(TopKFixedPoint, Nulls)
{
  using RepType    = cudf::device_storage_type_t<TypeParam>;
  using fp_wrapper = cudf::test::fixed_point_column_wrapper<RepType>;
  auto const scale = numeric::scale_type{-2};

  // Rows 2 and 5 are null.
  auto const input =
    fp_wrapper({500, -300, 0, 1200, -4500, 700, 100}, {1, 1, 0, 1, 1, 0, 1}, scale);

  auto expected = cudf::test::fixed_width_column_wrapper<cudf::size_type>({0, 3});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, sorted(cudf::top_k_order(input, 2))->view());
  expected = cudf::test::fixed_width_column_wrapper<cudf::size_type>({1, 4});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(
    expected, sorted(cudf::top_k_order(input, 2, cudf::order::ASCENDING))->view());
  expected = cudf::test::fixed_width_column_wrapper<cudf::size_type>({0, 1, 3, 4, 6});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, sorted(cudf::top_k_order(input, 5))->view());

  auto const expected_values = fp_wrapper({500, 1200}, scale);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(expected_values, sorted(cudf::top_k(input, 2))->view());
}

TYPED_TEST(TopKTypes, TopKSegmented)
{
  using T    = TypeParam;
  using LCW  = cudf::test::lists_column_wrapper<T, int32_t>;
  using LCWO = cudf::test::lists_column_wrapper<cudf::size_type>;

  auto itr   = cuda::counting_iterator<int32_t>{0};
  auto input = cudf::test::fixed_width_column_wrapper<T, int32_t>(
    itr, itr + 100, cudf::test::iterators::null_at(4));
  auto offsets =
    cudf::test::fixed_width_column_wrapper<int32_t>({0, 15, 20, 23, 40, 42, 60, 70, 80, 90, 100});
  {
    // clang-format off
    LCW expected({
      {14, 13, 12}, {19, 18, 17}, {22, 21, 20}, {39, 38, 37}, {41, 40},
      {59, 58, 57}, {69, 68, 67}, {79, 78, 77}, {89, 88, 87}, {99, 98, 97}});
    LCWO expected_order({
      {14, 13, 12}, {19, 18, 17}, {22, 21, 20}, {39, 38, 37}, {41, 40},
      {59, 58, 57}, {69, 68, 67}, {79, 78, 77}, {89, 88, 87}, {99, 98, 97}});
    // clang-format on
    auto result = cudf::segmented_top_k(input, offsets, 3);
    expect_lists_equivalent_unordered(expected, result->view());
    result = cudf::segmented_top_k_order(input, offsets, 3);
    expect_lists_equivalent_unordered(expected_order, result->view());
  }

  {
    // clang-format off
    LCW expected({
      {0,  1,  2},  {15, 16, 17}, {20, 21, 22}, {23, 24, 25}, {40, 41},
      {42, 43, 44}, {60, 61, 62}, {70, 71, 72}, {80, 81, 82}, {90, 91, 92}});
     LCWO expected_order({
      {0,  1,  2},  {15, 16, 17}, {20, 21, 22}, {23, 24, 25}, {40, 41},
      {42, 43, 44}, {60, 61, 62}, {70, 71, 72}, {80, 81, 82}, {90, 91, 92}});
    // clang-format on
    auto result = cudf::segmented_top_k(input, offsets, 3, cudf::order::ASCENDING);
    expect_lists_equivalent_unordered(expected, result->view());
    result = cudf::segmented_top_k_order(input, offsets, 3, cudf::order::ASCENDING);
    expect_lists_equivalent_unordered(expected_order, result->view());
  }
}

// Empty segments (leading, trailing, interior, or consecutive) must produce empty result lists.
TYPED_TEST(TopKTypes, TopKSegmentedEmpty)
{
  using T    = TypeParam;
  using LCW  = cudf::test::lists_column_wrapper<T, int32_t>;
  using LCWO = cudf::test::lists_column_wrapper<cudf::size_type>;

  {
    // Interior empty segment: offsets [0,3,3,7]; seg1=[3,3) is empty.
    // Seg0 desc top2: 30@1,20@2 ; seg2 desc top2: 50@3,45@5.
    auto input   = cudf::test::fixed_width_column_wrapper<T, int32_t>({10, 30, 20, 50, 15, 45, 25});
    auto offsets = cudf::test::fixed_width_column_wrapper<int32_t>({0, 3, 3, 7});
    LCW expected({{30, 20}, {}, {50, 45}});
    LCWO expected_order({{1, 2}, {}, {3, 5}});
    auto result = cudf::segmented_top_k(input, offsets, 2);
    expect_lists_equal_unordered(expected, result->view());
    result = cudf::segmented_top_k_order(input, offsets, 2);
    expect_lists_equal_unordered(expected_order, result->view());
  }

  {
    // Leading empty segment: offsets [0,0,4]; seg0=[0,0) is empty.
    // Seg1 desc top2: 40@0,30@2.
    auto input   = cudf::test::fixed_width_column_wrapper<T, int32_t>({40, 10, 30, 20});
    auto offsets = cudf::test::fixed_width_column_wrapper<int32_t>({0, 0, 4});
    LCW expected({{}, {40, 30}});
    LCWO expected_order({{}, {0, 2}});
    auto result = cudf::segmented_top_k(input, offsets, 2);
    expect_lists_equal_unordered(expected, result->view());
    result = cudf::segmented_top_k_order(input, offsets, 2);
    expect_lists_equal_unordered(expected_order, result->view());
  }

  {
    // Trailing empty segment: offsets [0,4,4]; seg1=[4,4) is empty.
    auto input   = cudf::test::fixed_width_column_wrapper<T, int32_t>({40, 10, 30, 20});
    auto offsets = cudf::test::fixed_width_column_wrapper<int32_t>({0, 4, 4});
    LCW expected({{40, 30}, {}});
    LCWO expected_order({{0, 2}, {}});
    auto result = cudf::segmented_top_k(input, offsets, 2);
    expect_lists_equal_unordered(expected, result->view());
    result = cudf::segmented_top_k_order(input, offsets, 2);
    expect_lists_equal_unordered(expected_order, result->view());
  }

  {
    // Consecutive interior empty segments: offsets [0,3,3,3,7]; seg1 and seg2 are both empty.
    auto input   = cudf::test::fixed_width_column_wrapper<T, int32_t>({10, 30, 20, 50, 15, 45, 25});
    auto offsets = cudf::test::fixed_width_column_wrapper<int32_t>({0, 3, 3, 3, 7});
    LCW expected({{30, 20}, {}, {}, {50, 45}});
    LCWO expected_order({{1, 2}, {}, {}, {3, 5}});
    auto result = cudf::segmented_top_k(input, offsets, 2);
    expect_lists_equal_unordered(expected, result->view());
    result = cudf::segmented_top_k_order(input, offsets, 2);
    expect_lists_equal_unordered(expected_order, result->view());
  }

  {
    // Empty segment beside a segment holding fewer than k elements. offsets [0,1,1,4], k=2;
    // seg0=[0,1) has one (<k) element, seg1=[1,1) empty, seg2=[1,4) has three.
    auto input   = cudf::test::fixed_width_column_wrapper<T, int32_t>({7, 3, 9, 1});
    auto offsets = cudf::test::fixed_width_column_wrapper<int32_t>({0, 1, 1, 4});
    LCW expected({{7}, {}, {9, 3}});
    LCWO expected_order({{0}, {}, {2, 1}});
    auto result = cudf::segmented_top_k(input, offsets, 2);
    expect_lists_equal_unordered(expected, result->view());
    result = cudf::segmented_top_k_order(input, offsets, 2);
    expect_lists_equal_unordered(expected_order, result->view());
  }

  {
    // ASCENDING with an interior empty segment. offsets [0,3,3,7]; seg1=[3,3) empty.
    // Seg0 asc top2: 10@0,20@2 ; seg2 asc top2: 15@4,25@6.
    auto input   = cudf::test::fixed_width_column_wrapper<T, int32_t>({10, 30, 20, 50, 15, 45, 25});
    auto offsets = cudf::test::fixed_width_column_wrapper<int32_t>({0, 3, 3, 7});
    LCW expected({{10, 20}, {}, {15, 25}});
    LCWO expected_order({{0, 2}, {}, {4, 6}});
    auto result = cudf::segmented_top_k(input, offsets, 2, cudf::order::ASCENDING);
    expect_lists_equal_unordered(expected, result->view());
    result = cudf::segmented_top_k_order(input, offsets, 2, cudf::order::ASCENDING);
    expect_lists_equal_unordered(expected_order, result->view());
  }
}

// A null value sitting on the boundary of an interior empty segment: the empty segment must still
// produce an empty list, and the null must not perturb its neighbours' top-k selection.
TYPED_TEST(TopKTypes, TopKSegmentedEmptyWithNulls)
{
  using T    = TypeParam;
  using LCW  = cudf::test::lists_column_wrapper<T, int32_t>;
  using LCWO = cudf::test::lists_column_wrapper<cudf::size_type>;

  // offsets [0,3,3,7]; seg1=[3,3) empty. Row 2 (last row of seg0) is null. Descending top-2 of
  // seg0 excludes the null, leaving 30@1,10@0 ; seg2 desc top2: 50@3,45@5.
  auto input = cudf::test::fixed_width_column_wrapper<T, int32_t>(
    {10, 30, 20, 50, 15, 45, 25}, cudf::test::iterators::null_at(2));
  auto offsets = cudf::test::fixed_width_column_wrapper<int32_t>({0, 3, 3, 7});
  LCW expected({{30, 10}, {}, {50, 45}});
  LCWO expected_order({{1, 0}, {}, {3, 5}});
  auto result = cudf::segmented_top_k(input, offsets, 2);
  expect_lists_equivalent_unordered(expected, result->view());
  result = cudf::segmented_top_k_order(input, offsets, 2);
  expect_lists_equal_unordered(expected_order, result->view());
}

// Sliced input and offsets with a trailing empty segment: both views begin at a non-zero offset.
TYPED_TEST(TopKTypes, TopKSegmentedEmptySliced)
{
  using T    = TypeParam;
  using LCW  = cudf::test::lists_column_wrapper<T, int32_t>;
  using LCWO = cudf::test::lists_column_wrapper<cudf::size_type>;

  // Front-padded; sliced views are input=[40,10,30,20], offsets=[0,4,4] (seg1=[4,4) empty).
  // Seg0 desc top2: 40@0,30@2.
  auto input_full   = cudf::test::fixed_width_column_wrapper<T, int32_t>({0, 40, 10, 30, 20});
  auto offsets_full = cudf::test::fixed_width_column_wrapper<int32_t>({9, 0, 4, 4});
  auto input        = cudf::slice(input_full, {1, 5})[0];
  auto offsets      = cudf::slice(offsets_full, {1, 4})[0];

  LCW expected({{40, 30}, {}});
  LCWO expected_order({{0, 2}, {}});
  auto result = cudf::segmented_top_k(input, offsets, 2);
  expect_lists_equal_unordered(expected, result->view());
  result = cudf::segmented_top_k_order(input, offsets, 2);
  expect_lists_equal_unordered(expected_order, result->view());
}

struct TopK : public cudf::test::BaseFixture {};

TEST_F(TopK, Empty)
{
  auto input = cudf::test::fixed_width_column_wrapper<int32_t>({0, 1, 2, 3});

  auto result = cudf::top_k(input, 0);
  EXPECT_EQ(result->size(), 0);
  result = cudf::top_k_order(input, 0);
  EXPECT_EQ(result->size(), 0);
  result = cudf::segmented_top_k(input, input, 0);
  EXPECT_EQ(result->size(), 0);
  result = cudf::segmented_top_k_order(input, input, 0);
  EXPECT_EQ(result->size(), 0);
}

TEST_F(TopK, SegmentedUncoveredTail)
{
  // Rows 8-9 hold the largest values but lie past the last offset: they are in no segment.
  auto input =
    cudf::test::fixed_width_column_wrapper<int32_t>({40, 10, 20, 30, 50, 15, 25, 5, 90, 80});
  auto offsets = cudf::test::fixed_width_column_wrapper<int32_t>({0, 5, 8});

  // Segment [0,5)={40,10,20,30,50} -> top-2 {50,40}; segment [5,8)={15,25,5} -> top-2 {25,15}.
  auto expected = cudf::test::lists_column_wrapper<int32_t>({{50, 40}, {25, 15}});
  auto result   = cudf::segmented_top_k(input, offsets, 2);
  expect_lists_equal_unordered(expected, result->view());

  auto expected_order = cudf::test::lists_column_wrapper<cudf::size_type>({{4, 0}, {6, 5}});
  result              = cudf::segmented_top_k_order(input, offsets, 2);
  expect_lists_equal_unordered(expected_order, result->view());
}

TEST_F(TopK, SegmentedUncoveredHead)
{
  // Rows 0-1 hold the largest values but precede the first offset: they are in no segment.
  auto input   = cudf::test::fixed_width_column_wrapper<int32_t>({100, 90, 7, 9, 8});
  auto offsets = cudf::test::fixed_width_column_wrapper<int32_t>({2, 5});

  // Single segment [2,5)={7,9,8} -> top-2 {9,8} at rows {3,4}.
  auto expected = cudf::test::lists_column_wrapper<int32_t>({{9, 8}});
  auto result   = cudf::segmented_top_k(input, offsets, 2);
  expect_lists_equal_unordered(expected, result->view());

  auto expected_order = cudf::test::lists_column_wrapper<cudf::size_type>({{3, 4}});
  result              = cudf::segmented_top_k_order(input, offsets, 2);
  expect_lists_equal_unordered(expected_order, result->view());

  {
    // Head-uncovered layout with multiple real segments: offsets {2,5,8} over 8 rows leave
    // rows 0-1 (the largest values) uncovered, then segments [2,5) and [5,8).
    auto input   = cudf::test::fixed_width_column_wrapper<int32_t>({100, 90, 7, 9, 8, 30, 10, 20});
    auto offsets = cudf::test::fixed_width_column_wrapper<int32_t>({2, 5, 8});

    // Segment [2,5)={7,9,8} -> top-2 {9,8} at rows {3,4};
    // segment [5,8)={30,10,20} -> top-2 {30,20} at rows {5,7}.
    auto expected = cudf::test::lists_column_wrapper<int32_t>({{9, 8}, {30, 20}});
    auto result   = cudf::segmented_top_k(input, offsets, 2);
    expect_lists_equal_unordered(expected, result->view());

    auto expected_order = cudf::test::lists_column_wrapper<cudf::size_type>({{3, 4}, {5, 7}});
    result              = cudf::segmented_top_k_order(input, offsets, 2);
    expect_lists_equal_unordered(expected_order, result->view());
  }
}

TEST_F(TopK, SegmentedUncoveredBoth)
{
  // Same shape as the segmented_sorted_order doc example: offsets {3,7} over 10 rows leave
  // rows 0-2 and 7-9 uncovered on both sides of the single segment.
  auto input   = cudf::test::fixed_width_column_wrapper<int32_t>({9, 8, 7, 6, 5, 4, 3, 2, 1, 0});
  auto offsets = cudf::test::fixed_width_column_wrapper<int32_t>({3, 7});

  {
    // Segment [3,7)={6,5,4,3} -> top-3 {6,5,4} at rows {3,4,5}.
    auto expected = cudf::test::lists_column_wrapper<int32_t>({{6, 5, 4}});
    auto result   = cudf::segmented_top_k(input, offsets, 3);
    expect_lists_equal_unordered(expected, result->view());

    auto expected_order = cudf::test::lists_column_wrapper<cudf::size_type>({{3, 4, 5}});
    result              = cudf::segmented_top_k_order(input, offsets, 3);
    expect_lists_equal_unordered(expected_order, result->view());
  }
  {
    // ASCENDING: smallest-3 of segment [3,7)={6,5,4,3} -> {3,4,5} at rows {6,5,4}.
    auto expected = cudf::test::lists_column_wrapper<int32_t>({{3, 4, 5}});
    auto result   = cudf::segmented_top_k(input, offsets, 3, cudf::order::ASCENDING);
    expect_lists_equal_unordered(expected, result->view());

    auto expected_order = cudf::test::lists_column_wrapper<cudf::size_type>({{6, 5, 4}});
    result              = cudf::segmented_top_k_order(input, offsets, 3, cudf::order::ASCENDING);
    expect_lists_equal_unordered(expected_order, result->view());
  }
}

TEST_F(TopK, SegmentedUncoveredAll)
{
  // A single offset defines zero segments: every row is uncovered so the result has no rows.
  auto input   = cudf::test::fixed_width_column_wrapper<int32_t>({1, 2, 3, 4, 5, 6, 7, 8});
  auto offsets = cudf::test::fixed_width_column_wrapper<int32_t>({5});

  // Both APIs must return a well-formed empty LIST column: zero rows, no nulls, and a child of the
  // expected element type (values for segmented_top_k, size_type indices for
  // segmented_top_k_order).
  auto result = cudf::segmented_top_k(input, offsets, 2);
  EXPECT_EQ(result->size(), 0);
  EXPECT_EQ(result->type().id(), cudf::type_id::LIST);
  EXPECT_EQ(result->null_count(), 0);
  EXPECT_EQ(cudf::lists_column_view(result->view()).child().type().id(), cudf::type_id::INT32);

  result = cudf::segmented_top_k_order(input, offsets, 2);
  EXPECT_EQ(result->size(), 0);
  EXPECT_EQ(result->type().id(), cudf::type_id::LIST);
  EXPECT_EQ(result->null_count(), 0);
  EXPECT_EQ(cudf::lists_column_view(result->view()).child().type().id(), cudf::type_id::INT32);
}

TEST_F(TopK, SegmentedUncoveredNull)
{
  // A NULL occupies an uncovered tail row (row 8): coverage exclusion must happen before any
  // null ordering, so the null never appears in the result. Row 9 is uncovered too. In DESCENDING
  // a null would otherwise sort first (null_order::BEFORE), so this sharply checks coverage wins.
  auto input = cudf::test::fixed_width_column_wrapper<int32_t>(
    {40, 10, 20, 30, 50, 15, 25, 5, 0, 80}, cudf::test::iterators::null_at(8));
  auto offsets = cudf::test::fixed_width_column_wrapper<int32_t>({0, 5, 8});

  // Segment [0,5)={40,10,20,30,50} -> top-2 {50,40} at rows {4,0};
  // segment [5,8)={15,25,5} -> top-2 {25,15} at rows {6,5}; rows 8(null) and 9 excluded.
  // The input is nullable, so segmented_top_k gathers into a nullable (all-valid) leaf. Build
  // expected with a matching nullable, all-valid leaf so the strict EQUAL nullability check passes;
  // a nested lists_column_wrapper drops the leaf mask, so assemble the list column directly.
  auto expected_values = cudf::test::fixed_width_column_wrapper<int32_t>(
    {50, 40, 25, 15}, cudf::test::iterators::no_nulls());
  auto expected_offsets = cudf::test::fixed_width_column_wrapper<int32_t>({0, 2, 4});
  auto expected         = cudf::make_lists_column(2,
                                          expected_offsets.release(),
                                          expected_values.release(),
                                          0,
                                          cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
  auto result           = cudf::segmented_top_k(input, offsets, 2);
  expect_lists_equal_unordered(expected->view(), result->view());

  auto expected_order = cudf::test::lists_column_wrapper<cudf::size_type>({{4, 0}, {6, 5}});
  result              = cudf::segmented_top_k_order(input, offsets, 2);
  expect_lists_equal_unordered(expected_order, result->view());
}

TEST_F(TopK, SegmentedUncoveredSmallSegment)
{
  // A covered segment with fewer than k elements must return ALL of its elements, while the
  // uncovered head (row 0) and tail (row 7) stay excluded. Here k=3 with a size-2 segment [1,3).
  auto input   = cudf::test::fixed_width_column_wrapper<int32_t>({50, 8, 4, 9, 1, 6, 7, 99});
  auto offsets = cudf::test::fixed_width_column_wrapper<int32_t>({1, 3, 7});

  // Segment [1,3)={8,4} (size 2 < k) -> all {8,4} at rows {1,2};
  // segment [3,7)={9,1,6,7} -> top-3 {9,7,6} at rows {3,6,5}; rows 0 and 7 excluded.
  auto expected = cudf::test::lists_column_wrapper<int32_t>({{8, 4}, {9, 7, 6}});
  auto result   = cudf::segmented_top_k(input, offsets, 3);
  expect_lists_equal_unordered(expected, result->view());

  auto expected_order = cudf::test::lists_column_wrapper<cudf::size_type>({{1, 2}, {3, 6, 5}});
  result              = cudf::segmented_top_k_order(input, offsets, 3);
  expect_lists_equal_unordered(expected_order, result->view());
}

TEST_F(TopK, Errors)
{
  auto itr   = cuda::counting_iterator<int64_t>{0};
  auto input = cudf::test::fixed_width_column_wrapper<int64_t>(itr, itr + 100);

  EXPECT_THROW(cudf::top_k(input, -1), std::invalid_argument);
  EXPECT_THROW(cudf::top_k_order(input, -1), std::invalid_argument);
  EXPECT_THROW(cudf::top_k(input, -1, cudf::order::DESCENDING, cudf::null_order::BEFORE),
               std::invalid_argument);
  EXPECT_THROW(cudf::top_k_order(input, -1, cudf::order::DESCENDING, cudf::null_order::BEFORE),
               std::invalid_argument);

  auto offsets = cudf::test::fixed_width_column_wrapper<int32_t>({0, 15, 20, 23, 40, 42});
  EXPECT_THROW(cudf::segmented_top_k(input, offsets, -1), std::invalid_argument);
  EXPECT_THROW(cudf::segmented_top_k_order(input, offsets, -1), std::invalid_argument);
  offsets = cudf::test::fixed_width_column_wrapper<int32_t>({});
  EXPECT_THROW(cudf::segmented_top_k(input, offsets, 10), std::invalid_argument);
  EXPECT_THROW(cudf::segmented_top_k_order(input, offsets, 10), std::invalid_argument);
  offsets = cudf::test::fixed_width_column_wrapper<int32_t>({0, 15}, {1, 0});
  EXPECT_THROW(cudf::segmented_top_k(input, offsets, 10), std::invalid_argument);
  EXPECT_THROW(cudf::segmented_top_k_order(input, offsets, 10), std::invalid_argument);

  EXPECT_THROW(cudf::segmented_top_k(input, input, 10), cudf::data_type_error);
  EXPECT_THROW(cudf::segmented_top_k_order(input, input, 10), cudf::data_type_error);
}

// Dedicated sanitizer-safe case: exercises ONLY segmented_top_k_order (which has no gather), so
// compute-sanitizer initcheck flags the uninitialized empty-segment size read in
// make_offsets_child_column without triggering the full segmented_top_k gather over a
// garbage-sized index map.
TEST_F(TopK, TopKSegmentedEmptyOrderInitcheck)
{
  using LCWO = cudf::test::lists_column_wrapper<cudf::size_type>;
  // Interior empty segment: offsets [0,3,3,7]; seg1=[3,3) empty.
  // Seg0 desc top2: 30@1,20@2 ; seg2 desc top2: 50@3,45@5.
  auto input   = cudf::test::fixed_width_column_wrapper<int32_t>({10, 30, 20, 50, 15, 45, 25});
  auto offsets = cudf::test::fixed_width_column_wrapper<int32_t>({0, 3, 3, 7});
  LCWO expected_order({{1, 2}, {}, {3, 5}});
  auto result = cudf::segmented_top_k_order(input, offsets, 2);
  expect_lists_equal_unordered(expected_order, result->view());
}

// Multi-block: 300 rows span more than one thread block (256 threads/block), so the
// resolve_segment_indices grid crosses a block boundary while an interior empty segment leaves a
// size slot unwritten. Kept out of the typed suite deliberately: 0..299 distinct, order-preserving
// values do not fit an 8-bit type, so a >256-row (multi-block) segment cannot be typed. int32
// storage exercises both the order and the value (gather) path at this scale.
TEST_F(TopK, TopKSegmentedEmptyMultiBlock)
{
  using LCW    = cudf::test::lists_column_wrapper<int32_t>;
  using LCWO   = cudf::test::lists_column_wrapper<cudf::size_type>;
  auto itr     = cuda::counting_iterator<int32_t>{0};
  auto input   = cudf::test::fixed_width_column_wrapper<int32_t>(itr, itr + 300);
  auto offsets = cudf::test::fixed_width_column_wrapper<int32_t>({0, 150, 150, 300});
  // offsets [0,150,150,300]; seg1=[150,150) empty. Values equal their row index.
  LCW expected({{149, 148}, {}, {299, 298}});
  LCWO expected_order({{149, 148}, {}, {299, 298}});
  auto result = cudf::segmented_top_k(input, offsets, 2);
  expect_lists_equal_unordered(expected, result->view());
  result = cudf::segmented_top_k_order(input, offsets, 2);
  expect_lists_equal_unordered(expected_order, result->view());
}

// Every tenth of 100'000 rows is null, and values equal their row index, so every expected set is
// unique. k is taken on both sides of the number of non-null rows.
TEST_F(TopK, TopKNullsMultiBlock)
{
  auto constexpr num_rows = cudf::size_type{100'000};
  auto const is_valid     = [](cudf::size_type row) { return row % 10 != 0; };
  auto const rows         = cuda::counting_iterator<cudf::size_type>{0};
  auto input              = cudf::test::fixed_width_column_wrapper<cudf::size_type>(
    rows, rows + num_rows, cuda::transform_iterator(rows, is_valid));

  auto valid_rows = std::vector<cudf::size_type>{};
  std::copy_if(rows, rows + num_rows, std::back_inserter(valid_rows), is_valid);
  auto const num_valid = static_cast<cudf::size_type>(valid_rows.size());

  for (auto const topk_order : {cudf::order::ASCENDING, cudf::order::DESCENDING}) {
    // One short of every non-null row leaves out the last one in the requested direction.
    auto const first = valid_rows.begin() + (topk_order == cudf::order::DESCENDING ? 1 : 0);
    auto expected =
      cudf::test::fixed_width_column_wrapper<cudf::size_type>(first, first + num_valid - 1);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
      expected, sorted(cudf::top_k_order(input, num_valid - 1, topk_order))->view());

    expected =
      cudf::test::fixed_width_column_wrapper<cudf::size_type>(valid_rows.begin(), valid_rows.end());
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
      expected, sorted(cudf::top_k_order(input, num_valid, topk_order))->view());

    // Which null rows pad the result is unspecified, so compare values; sorting puts nulls first.
    auto const padded = sorted(cudf::top_k(input, num_valid + 5, topk_order));
    EXPECT_EQ(padded->null_count(), 5);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(expected,
                                        cudf::slice(padded->view(), {5, num_valid + 5}).front());
  }
}

TEST_F(TopK, NullsBool)
{
  // Row 2 is null; the non-null rows hold two trues and three falses.
  auto const input = cudf::test::fixed_width_column_wrapper<bool>(
    {true, false, true, false, true, false}, {1, 1, 0, 1, 1, 1});

  auto expected = cudf::test::fixed_width_column_wrapper<cudf::size_type>({0, 4});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, sorted(cudf::top_k_order(input, 2))->view());
  expected = cudf::test::fixed_width_column_wrapper<cudf::size_type>({1, 3, 5});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(
    expected, sorted(cudf::top_k_order(input, 3, cudf::order::ASCENDING))->view());
}

TEST_F(TopK, NullsTiesAtKth)
{
  // Which tied rows are returned is unspecified, but the returned keys are not
  auto const input = cudf::test::fixed_width_column_wrapper<int32_t>({5, 1, 5, 5, 9, 5, 0, 5},
                                                                     {1, 1, 1, 1, 1, 1, 0, 1});
  // The result is gathered from a nullable input, so it is nullable (with no nulls selected)
  auto expected = cudf::test::fixed_width_column_wrapper<int32_t>({1, 5, 5}, {1, 1, 1});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected,
                                 sorted(cudf::top_k(input, 3, cudf::order::ASCENDING))->view());
  expected = cudf::test::fixed_width_column_wrapper<int32_t>({5, 5, 9}, {1, 1, 1});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, sorted(cudf::top_k(input, 3))->view());
}

TEST_F(TopK, AllNulls)
{
  auto const input = cudf::test::fixed_width_column_wrapper<int32_t>(
    {1, 2, 3, 4, 5}, cudf::test::iterators::all_nulls());

  for (auto const topk_order : {cudf::order::ASCENDING, cudf::order::DESCENDING}) {
    auto const result = cudf::top_k(input, 3, topk_order);
    EXPECT_EQ(result->size(), 3);
    EXPECT_EQ(result->null_count(), 3);
  }
}

TEST_F(TopK, NullsStrings)
{
  // Strings take the sort path, which also orders nulls after every non-null row. Rows 1 and 4 are
  // null.
  auto const input = cudf::test::strings_column_wrapper({"b", "", "d", "a", ""}, {1, 0, 1, 1, 0});

  auto expected = cudf::test::fixed_width_column_wrapper<cudf::size_type>({0, 2});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, sorted(cudf::top_k_order(input, 2))->view());
  expected = cudf::test::fixed_width_column_wrapper<cudf::size_type>({0, 3});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(
    expected, sorted(cudf::top_k_order(input, 2, cudf::order::ASCENDING))->view());

  // k = 4 exceeds the three non-null rows, so exactly one null is returned.
  for (auto const topk_order : {cudf::order::ASCENDING, cudf::order::DESCENDING}) {
    EXPECT_EQ(cudf::top_k(input, 4, topk_order)->null_count(), 1);
  }
}

TEST_F(TopK, SortFallbackMemoryResources)
{
  auto const input            = cudf::test::strings_column_wrapper({"b", "a", "d"});
  auto const expected_values  = cudf::test::strings_column_wrapper({"d"});
  auto const expected_indices = cudf::test::fixed_width_column_wrapper<cudf::size_type>({2});
  auto const stream           = cudf::test::get_default_stream();
  auto harness                = cudf::test::memory_resource_test_harness{};
  auto const result_size      = [](auto const& result) { return result->alloc_size(); };
  auto const expectations =
    cudf::test::memory_resource_expectations{cudf::test::output_allocation_expectation::EXACT,
                                             cudf::test::temporary_allocation_expectation::SOME};

  cudf::test::expect_api_uses_memory_resources(
    harness,
    [&](cudf::memory_resources mr) {
      return cudf::top_k(input, 1, cudf::order::DESCENDING, stream, mr);
    },
    result_size,
    [&](auto const& result) { CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected_values, result->view()); },
    expectations,
    stream);
  auto order_harness = cudf::test::memory_resource_test_harness{};
  cudf::test::expect_api_uses_memory_resources(
    order_harness,
    [&](cudf::memory_resources mr) {
      return cudf::top_k_order(input, 1, cudf::order::DESCENDING, stream, mr);
    },
    result_size,
    [&](auto const& result) { CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected_indices, result->view()); },
    expectations,
    stream);
}
