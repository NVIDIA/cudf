/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <tests/groupby/groupby_test_util.hpp>

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/type_lists.hpp>

#include <cudf/aggregation.hpp>
#include <cudf/copying.hpp>
#include <cudf/groupby.hpp>
#include <cudf/sorting.hpp>
#include <cudf/table/table_view.hpp>

#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <source_location>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

// min/max follow the IEEE 754-2019 minimum/maximum operations for floating-point values:
// NaN propagates and -0 is less than +0. Combining a NaN with another value gives the canonical
// quiet NaN, so the result bits do not depend on the evaluation order. argmin/argmax select the
// row holding the min/max result: the first NaN, and -0 before +0 for argmin.

/**
 * @brief Checks the MIN, MAX, ARGMIN, and ARGMAX groupby results for the same input
 */
void test_minmax_aggs(cudf::column_view const& keys,
                      cudf::column_view const& vals,
                      cudf::column_view const& expect_keys,
                      cudf::column_view const& expect_min,
                      cudf::column_view const& expect_max,
                      cudf::column_view const& expect_argmin,
                      cudf::column_view const& expect_argmax,
                      std::source_location const& location = std::source_location::current())
{
  SCOPED_TRACE("Original failure location: " + std::string{location.file_name()} + ":" +
               std::to_string(location.line()));

  auto min_agg    = cudf::make_min_aggregation<cudf::groupby_aggregation>();
  auto max_agg    = cudf::make_max_aggregation<cudf::groupby_aggregation>();
  auto argmin_agg = cudf::make_argmin_aggregation<cudf::groupby_aggregation>();
  auto argmax_agg = cudf::make_argmax_aggregation<cudf::groupby_aggregation>();
  test_single_agg(keys, vals, expect_keys, expect_min, std::move(min_agg));
  test_single_agg(keys, vals, expect_keys, expect_max, std::move(max_agg));

  // streaming groupby does not support ARGMIN/ARGMAX
  auto constexpr null_keys = cudf::null_policy::EXCLUDE;
  auto constexpr unsorted  = cudf::sorted::NO;
  test_single_agg(keys,
                  vals,
                  expect_keys,
                  expect_argmin,
                  std::move(argmin_agg),
                  null_keys,
                  unsorted,
                  {},
                  {},
                  unsorted,
                  test_streaming::NO);
  test_single_agg(keys,
                  vals,
                  expect_keys,
                  expect_argmax,
                  std::move(argmax_agg),
                  null_keys,
                  unsorted,
                  {},
                  {},
                  unsorted,
                  test_streaming::NO);
}

template <typename T>
struct GroupbyMinMaxNaNTest : public cudf::test::BaseFixture {};

TYPED_TEST_SUITE(GroupbyMinMaxNaNTest, cudf::test::FloatingPointTypes);

TYPED_TEST(GroupbyMinMaxNaNTest, MinMaxArgMinArgMax)
{
  using T            = TypeParam;
  auto constexpr NaN = std::numeric_limits<T>::quiet_NaN();
  using keys_col     = cudf::test::fixed_width_column_wrapper<int32_t>;
  using vals_col     = cudf::test::fixed_width_column_wrapper<T>;
  using idx_col      = cudf::test::fixed_width_column_wrapper<cudf::size_type>;

  // groups: [1, NaN, 3], [NaN, 1, 3], [NaN, NaN], [1, 3, 2], [null(NaN), 5]
  auto const keys = keys_col{0, 0, 0, 1, 1, 1, 2, 2, 3, 3, 3, 4, 4};
  auto const vals =
    vals_col{{T{1}, NaN, T{3}, NaN, T{1}, T{3}, NaN, NaN, T{1}, T{3}, T{2}, NaN, T{5}},
             {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1}};
  auto const expect_keys = keys_col{0, 1, 2, 3, 4};

  test_minmax_aggs(keys,
                   vals,
                   expect_keys,
                   vals_col{NaN, NaN, NaN, T{1}, T{5}},
                   vals_col{NaN, NaN, NaN, T{3}, T{5}},
                   idx_col{1, 3, 6, 8, 12},
                   idx_col{1, 3, 6, 9, 12});
}

TYPED_TEST(GroupbyMinMaxNaNTest, Large)
{
  using T            = TypeParam;
  auto constexpr NaN = std::numeric_limits<T>::quiet_NaN();

  // Rows are interleaved across 4 groups so each group is updated from many threads
  cudf::size_type constexpr size = 100'000;
  std::vector<int32_t> keys(size);
  std::vector<T> values(size);
  for (cudf::size_type i = 0; i < size; ++i) {
    keys[i]   = i % 4;
    values[i] = static_cast<T>(i);
  }
  // groups 1 and 2 contain NaNs; groups 0 and 3 do not
  for (auto row : {50'001, 70'002, 90'002}) {
    values[row] = NaN;
  }
  auto const keys_col = cudf::test::fixed_width_column_wrapper<int32_t>(keys.begin(), keys.end());
  auto const vals_col = cudf::test::fixed_width_column_wrapper<T>(values.begin(), values.end());
  auto const expect_keys = cudf::test::fixed_width_column_wrapper<int32_t>{0, 1, 2, 3};
  using vals_wrapper     = cudf::test::fixed_width_column_wrapper<T>;
  using idx_wrapper      = cudf::test::fixed_width_column_wrapper<cudf::size_type>;

  test_minmax_aggs(keys_col,
                   vals_col,
                   expect_keys,
                   vals_wrapper{T{0}, NaN, NaN, T{3}},
                   vals_wrapper{T{99'996}, NaN, NaN, T{99'999}},
                   idx_wrapper{0, 50'001, 70'002, 3},
                   idx_wrapper{99'996, 50'001, 70'002, 99'999});
}

TYPED_TEST(GroupbyMinMaxNaNTest, Sliced)
{
  using T            = TypeParam;
  auto constexpr NaN = std::numeric_limits<T>::quiet_NaN();
  using keys_col     = cudf::test::fixed_width_column_wrapper<int32_t>;
  using vals_col     = cudf::test::fixed_width_column_wrapper<T>;
  using idx_col      = cudf::test::fixed_width_column_wrapper<cudf::size_type>;

  // The NaNs outside the slice belong to group 0 and must not affect it
  auto const keys_all    = keys_col{0, 0, 0, 1, 1, 0};
  auto const vals_all    = vals_col{NaN, T{1}, T{2}, NaN, T{3}, NaN};
  auto const keys        = cudf::slice(keys_all, {1, 5}).front();
  auto const vals        = cudf::slice(vals_all, {1, 5}).front();  // [1, 2, NaN, 3]
  auto const expect_keys = keys_col{0, 1};

  test_minmax_aggs(keys,
                   vals,
                   expect_keys,
                   vals_col{T{1}, NaN},
                   vals_col{T{2}, NaN},
                   idx_col{0, 2},
                   idx_col{1, 2});
}

TYPED_TEST(GroupbyMinMaxNaNTest, SignedZeros)
{
  using T = TypeParam;

  auto const keys = cudf::test::fixed_width_column_wrapper<int32_t>{0, 0, 0, 1, 1, 1};
  auto const vals =
    cudf::test::fixed_width_column_wrapper<T>{T{0}, -T{0}, T{0}, -T{0}, T{0}, -T{0}};

  std::vector<cudf::groupby::aggregation_request> requests(1);
  requests[0].values = vals;
  requests[0].aggregations.push_back(cudf::make_min_aggregation<cudf::groupby_aggregation>());
  requests[0].aggregations.push_back(cudf::make_max_aggregation<cudf::groupby_aggregation>());
  requests[0].aggregations.push_back(cudf::make_argmin_aggregation<cudf::groupby_aggregation>());
  requests[0].aggregations.push_back(cudf::make_argmax_aggregation<cudf::groupby_aggregation>());
  auto gb_obj                       = cudf::groupby::groupby(cudf::table_view({keys}));
  auto const [result_keys, results] = gb_obj.aggregate(requests);

  auto const order  = cudf::sorted_order(result_keys->view());
  auto const sorted = cudf::gather(cudf::table_view({results[0].results[0]->view(),
                                                     results[0].results[1]->view(),
                                                     results[0].results[2]->view(),
                                                     results[0].results[3]->view()}),
                                   *order);
  auto const mins   = cudf::test::to_host<T>(sorted->get_column(0).view()).first;
  auto const maxs   = cudf::test::to_host<T>(sorted->get_column(1).view()).first;
  for (std::size_t i = 0; i < mins.size(); ++i) {
    EXPECT_EQ(mins[i], T{0});
    EXPECT_TRUE(std::signbit(mins[i]));
    EXPECT_EQ(maxs[i], T{0});
    EXPECT_FALSE(std::signbit(maxs[i]));
  }

  // argmin/argmax select the row holding the min/max result: -0 for argmin and +0 for argmax
  using idx_col = cudf::test::fixed_width_column_wrapper<cudf::size_type>;
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(idx_col{1, 3}, sorted->get_column(2).view());
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(idx_col{0, 4}, sorted->get_column(3).view());
}

TYPED_TEST(GroupbyMinMaxNaNTest, CanonicalNaN)
{
  using T            = TypeParam;
  auto constexpr NaN = std::numeric_limits<T>::quiet_NaN();
  using bits_t       = std::conditional_t<sizeof(T) == sizeof(uint32_t), uint32_t, uint64_t>;

  // The sign and payload of the input NaNs do not affect the NaN result, whatever the order of
  // the atomic updates
  auto const neg_nan     = std::copysign(NaN, T{-1});
  auto const payload_nan = std::bit_cast<T>(std::bit_cast<bits_t>(NaN) | bits_t{5});
  auto constexpr size    = 10'000;
  auto keys              = std::vector<int32_t>(size);
  auto vals              = std::vector<T>(size);
  for (int32_t row = 0; row < size; ++row) {
    keys[row] = row % 10;
    switch (row % 3) {
      case 0: vals[row] = neg_nan; break;
      case 1: vals[row] = payload_nan; break;
      default: vals[row] = static_cast<T>(row); break;
    }
  }
  auto const keys_col = cudf::test::fixed_width_column_wrapper<int32_t>(keys.begin(), keys.end());
  auto const vals_col = cudf::test::fixed_width_column_wrapper<T>(vals.begin(), vals.end());

  std::vector<cudf::groupby::aggregation_request> requests(1);
  requests[0].values = vals_col;
  requests[0].aggregations.push_back(cudf::make_min_aggregation<cudf::groupby_aggregation>());
  requests[0].aggregations.push_back(cudf::make_max_aggregation<cudf::groupby_aggregation>());
  auto gb_obj                 = cudf::groupby::groupby(cudf::table_view({keys_col}));
  auto const [_keys, results] = gb_obj.aggregate(requests);
  auto const canonical        = std::bit_cast<bits_t>(NaN);
  for (auto const& result : results[0].results) {
    auto const values = cudf::test::to_host<T>(result->view()).first;
    EXPECT_EQ(values.size(), 10);
    for (auto value : values) {
      EXPECT_EQ(std::bit_cast<bits_t>(value), canonical);
    }
  }
}

TYPED_TEST(GroupbyMinMaxNaNTest, Scan)
{
  using T            = TypeParam;
  auto constexpr NaN = std::numeric_limits<T>::quiet_NaN();
  using keys_col     = cudf::test::fixed_width_column_wrapper<int32_t>;
  using vals_col     = cudf::test::fixed_width_column_wrapper<T>;

  auto const keys        = keys_col{0, 0, 0, 0, 1, 1, 1};
  auto const vals        = vals_col{T{1}, NaN, T{3}, T{0}, T{2}, T{1}, T{3}};
  auto const expect_keys = keys_col{0, 0, 0, 0, 1, 1, 1};

  auto min_agg = cudf::make_min_aggregation<cudf::groupby_scan_aggregation>();
  auto max_agg = cudf::make_max_aggregation<cudf::groupby_scan_aggregation>();
  test_single_scan(
    keys, vals, expect_keys, vals_col{T{1}, NaN, NaN, NaN, T{2}, T{1}, T{1}}, std::move(min_agg));
  test_single_scan(
    keys, vals, expect_keys, vals_col{T{1}, NaN, NaN, NaN, T{2}, T{2}, T{3}}, std::move(max_agg));
}

TYPED_TEST(GroupbyMinMaxNaNTest, TotallyOrderedNotSupported)
{
  using T          = TypeParam;
  auto const keys  = cudf::test::fixed_width_column_wrapper<int32_t>{0, 0, 1};
  auto const vals  = cudf::test::fixed_width_column_wrapper<T>{T{1}, T{2}, T{3}};
  auto const order = cudf::nan_semantics::TOTALLY_ORDERED;
  cudf::groupby::groupby gb(cudf::table_view{{keys}});

  std::vector<cudf::groupby::aggregation_request> requests(1);
  requests[0].values = vals;
  requests[0].aggregations.push_back(cudf::make_min_aggregation<cudf::groupby_aggregation>(order));
  EXPECT_THROW(gb.aggregate(requests), std::invalid_argument);

  std::vector<cudf::groupby::scan_request> scan_requests(1);
  scan_requests[0].values = vals;
  scan_requests[0].aggregations.push_back(
    cudf::make_max_aggregation<cudf::groupby_scan_aggregation>(order));
  EXPECT_THROW(gb.scan(scan_requests), std::invalid_argument);
}
