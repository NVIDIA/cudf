/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <tests/groupby/groupby_test_util.hpp>

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/cudf_gtest.hpp>
#include <cudf_test/default_stream.hpp>
#include <cudf_test/iterator_utilities.hpp>

#include <cudf/aggregation.hpp>
#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/copying.hpp>
#include <cudf/groupby.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/error.hpp>

#include <cuda/iterator>

#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

namespace {
template <typename T>
using col     = cudf::test::fixed_width_column_wrapper<T>;
using structs = cudf::test::structs_column_wrapper;
using agg     = cudf::groupby_aggregation;

structs states(
  col<int64_t> n, col<double> mx, col<double> my, col<double> xx, col<double> yy, col<double> xy)
{
  return structs{{n, mx, my, xx, yy, xy}};
}

std::unique_ptr<cudf::column> aggregate(cudf::column_view keys,
                                        cudf::column_view values,
                                        std::unique_ptr<agg> op)
{
  std::vector<cudf::groupby::aggregation_request> requests(1);
  requests[0].values = values;
  requests[0].aggregations.push_back(std::move(op));
  cudf::groupby::groupby gb{cudf::table_view{{keys}}};
  auto result = gb.aggregate(requests, cudf::test::get_default_stream());
  return std::move(result.second[0].results[0]);
}
}  // namespace

struct GroupbyComomentTest : public cudf::test::BaseFixture {};

TEST_F(GroupbyComomentTest, SlicedPairs)
{
  using namespace cudf::test::iterators;
  col<int32_t> keys{1, 1, 1, 1, 1, 2, 3};
  col<int16_t> x{{99, 1, 2, 3, 4, 5, 6, 7}, null_at(2)};
  cudf::test::dictionary_column_wrapper<double> y{{99, 6, 4, 2, 9, 8, 7, 1}, nulls_at({4, 6})};
  structs pairs{{x, y}, null_at(5)};
  auto const expected = states({2, 0, 1}, {2, 0, 7}, {4, 0, 1}, {2, 0, 0}, {8, 0, 0}, {-4, 0, 0});
  test_single_agg(keys,
                  cudf::slice(pairs, {1, 8})[0],
                  col<int32_t>{1, 2, 3},
                  expected,
                  cudf::make_comoment_aggregation<agg>());
}

TEST_F(GroupbyComomentTest, SlicedPartials)
{
  using namespace cudf::test::iterators;
  col<int32_t> keys{0, 0, 0, 0, 0, 0, 1};
  col<int64_t> n{{9, 2, 1, 0, 1, 1, 1, 0}, null_at(4)};
  col<double> mx{{9, 2, 5, 9, 9, 9, 9, 9}, null_at(5)};
  col<double> my{9, 4, 1, 9, 9, 9, 9, 9};
  col<double> xx{0, 2, 0, 0, 0, 0, 0, 0};
  col<double> yy{0, 8, 0, 0, 0, 0, 0, 0};
  col<double> xy{0, -4, 0, 0, 0, 0, 0, 0};
  structs partials{{n, mx, my, xx, yy, xy}, null_at(6)};
  auto const expected = states({3, 0}, {3, 0}, {3, 0}, {8, 0}, {14, 0}, {-10, 0});
  test_single_agg(keys,
                  cudf::slice(partials, {1, 8})[0],
                  col<int32_t>{0, 1},
                  expected,
                  cudf::make_merge_comoment_aggregation<agg>());
}

TEST_F(GroupbyComomentTest, MergeTree)
{
  col<int32_t> x{1, 2, 3, 4, 5, 6}, y{8, 4, 6, 2, 3, 1};
  structs pairs{{x, y}};
  col<int32_t> key{0};
  auto const expected = states({6}, {3.5}, {4}, {17.5}, {34}, {-21});
  test_single_agg(
    col<int32_t>{0, 0, 0, 0, 0, 0}, pairs, key, expected, cudf::make_comoment_aggregation<agg>());

  // Form three unequal partitions. Any two can be merged first, regardless of group order.
  auto const parts =
    aggregate(col<int32_t>{0, 1, 1, 2, 2, 2}, pairs, cudf::make_comoment_aggregation<agg>());
  test_single_agg(
    col<int32_t>{0, 0, 0}, *parts, key, expected, cudf::make_merge_comoment_aggregation<agg>());
  auto const merged =
    aggregate(col<int32_t>{0, 0, 1}, *parts, cudf::make_merge_comoment_aggregation<agg>());
  test_single_agg(
    col<int32_t>{0, 0}, *merged, key, expected, cudf::make_merge_comoment_aggregation<agg>());
}

TEST_F(GroupbyComomentTest, WideUnbalancedCounts)
{
  constexpr int64_t n31 = int64_t{1} << 31;
  constexpr int64_t n60 = int64_t{1} << 60;
  constexpr auto v      = static_cast<double>(n60);
  constexpr auto m2     = v * v;
  // Presorted keys keep operand order deterministic: group 0 tests constant means across wide
  // counts; groups 1 and 2 test light-into-heavy and heavy-into-light count skew.
  col<int64_t> counts{n31, int64_t{1}, int64_t{1}, n60, n60, int64_t{1}};
  col<double> x{0.1, 0.1, v, 1.0, 1.0, v}, y{1e305, 1e305, -v, -1.0, -1.0, -v};
  col<double> zero{0, 0, 0, 0, 0, 0};
  auto const expected = states({n31 + 1, n60 + 1, n60 + 1},
                               {0.1, 2.0, 2.0},
                               {1e305, -2.0, -2.0},
                               {0.0, m2, m2},
                               {0.0, m2, m2},
                               {0.0, -m2, -m2});
  test_single_agg(col<int32_t>{0, 0, 1, 1, 2, 2},
                  structs{{counts, x, y, zero, zero, zero}},
                  col<int32_t>{0, 1, 2},
                  expected,
                  cudf::make_merge_comoment_aggregation<agg>(),
                  cudf::null_policy::EXCLUDE,
                  cudf::sorted::YES);
}

TEST_F(GroupbyComomentTest, WideCountAndExtremeDifferences)
{
  constexpr int64_t n = int64_t{1} << 56;
  constexpr auto max  = std::numeric_limits<double>::max();
  constexpr auto min  = std::numeric_limits<double>::min();
  constexpr auto inf  = std::numeric_limits<double>::infinity();
  // min / (2 * n) underflows, but the cross product of the two differences is finite.
  constexpr auto xy = (max * min) * (n / 2);
  col<int64_t> counts{n, n, n, n};
  col<double> x{0.0, max, 0.0, min}, y{0.0, min, 0.0, max}, zero{0, 0, 0, 0};
  auto const expected = states(
    {2 * n, 2 * n}, {max / 2, min / 2}, {min / 2, max / 2}, {inf, 0.0}, {0.0, inf}, {xy, xy});
  test_single_agg(col<int32_t>{0, 0, 1, 1},
                  structs{{counts, x, y, zero, zero, zero}},
                  col<int32_t>{0, 1},
                  expected,
                  cudf::make_merge_comoment_aggregation<agg>());
}

TEST_F(GroupbyComomentTest, Empty)
{
  col<int32_t> keys;
  cudf::test::dictionary_column_wrapper<int32_t> x;
  col<double> y;
  structs pairs{{x, y}};
  auto const empty = states({}, {}, {}, {}, {}, {});
  test_single_agg(keys, pairs, keys, empty, cudf::make_comoment_aggregation<agg>());
  test_single_agg(keys, empty, keys, empty, cudf::make_merge_comoment_aggregation<agg>());

  col<int32_t> null_keys({1}, cudf::test::iterators::all_nulls());
  col<double> a{1}, b{2};
  test_single_agg(null_keys, structs{{a, b}}, keys, empty, cudf::make_comoment_aggregation<agg>());
}

TEST_F(GroupbyComomentTest, NonFinite)
{
  constexpr auto inf = std::numeric_limits<double>::infinity();
  constexpr auto nan = std::numeric_limits<double>::quiet_NaN();
  col<int32_t> keys{1, 1, 2, 2, 3, 3, 4}, groups{1, 2, 3, 4};
  col<double> x{inf, 5.0, 5.0, inf, inf, -inf, nan};
  col<double> y{1, 3, 3, 1, 2, 4, 0};
  auto const expected = states({2, 2, 2, 1},
                               {inf, inf, nan, nan},
                               {2, 2, 3, 0},
                               {nan, nan, nan, nan},
                               {2, 2, 2, 0},
                               {nan, nan, nan, nan});
  test_single_agg(keys, structs{{x, y}}, groups, expected, cudf::make_comoment_aggregation<agg>());
  col<int64_t> n{1, 1, 1, 1, 1, 1, 1};
  col<double> xx{nan, 0.0, 0.0, nan, nan, nan, nan}, yy{0, 0, 0, 0, 0, 0, 0};
  test_single_agg(keys,
                  structs{{n, x, y, xx, yy, xx}},
                  groups,
                  expected,
                  cudf::make_merge_comoment_aggregation<agg>());
}

TEST_F(GroupbyComomentTest, OverflowingMeanDifference)
{
  constexpr auto max = std::numeric_limits<double>::max();
  constexpr auto inf = std::numeric_limits<double>::infinity();
  col<int32_t> keys{1, 1, 2, 2, 3, 3, 4, 4}, groups{1, 2, 3, 4};
  col<double> x{max, -max, -max, max, max, -max, 1.0, 1.0};
  col<double> y{1.0, 3.0, 3.0, 1.0, 5.0, 5.0, -max, max};
  auto const expected = states({2, 2, 2, 2},
                               {0, 0, 0, 1},
                               {2, 2, 5, 0},
                               {inf, inf, inf, 0.0},
                               {2.0, 2.0, 0.0, inf},
                               {-inf, -inf, 0.0, 0.0});
  test_single_agg(keys, structs{{x, y}}, groups, expected, cudf::make_comoment_aggregation<agg>());
}

TEST_F(GroupbyComomentTest, SignedComomentOverflow)
{
  auto const h          = std::ldexp(1.0, 511);
  auto const q          = std::ldexp(1.0, 1023);
  auto const expected_c = -3.0 * std::ldexp(1.0, 1022);
  constexpr auto inf    = std::numeric_limits<double>::infinity();
  // Groups 0 and 1 test both operand orders of (-q, -q, +q/2); group 2 tests (+q, -q, -q)
  // where b.c_xy + corr overflows; group 3 tests (-q, -q, +2q) where corr itself overflows.
  col<int64_t> counts{2, 2, 2, 2, 4, 4, 2, 2};
  col<double> mx{0.0, h, h, 0.0, 0.0, h, 0.0, 2.0 * h};
  col<double> my{0.0, h, h, 0.0, 0.0, -h, 0.0, 2.0 * h};
  col<double> m2{q, q, q, q, q, q, q, q};
  col<double> cxy{-q, -q, -q, -q, q, -q, -q, -q};
  auto const expected = states({4, 4, 8, 4},
                               {0.5 * h, 0.5 * h, 0.5 * h, h},
                               {0.5 * h, 0.5 * h, -0.5 * h, h},
                               {inf, inf, inf, inf},
                               {inf, inf, inf, inf},
                               {expected_c, expected_c, -q, 0.0});
  test_single_agg(col<int32_t>{0, 0, 1, 1, 2, 2, 3, 3},
                  structs{{counts, mx, my, m2, m2, cxy}},
                  col<int32_t>{0, 1, 2, 3},
                  expected,
                  cudf::make_merge_comoment_aggregation<agg>(),
                  cudf::null_policy::EXCLUDE,
                  cudf::sorted::YES);
}

TEST_F(GroupbyComomentTest, ParallelGroups)
{
  for (auto const size : {33, 64, 1025, 2048}) {
    auto const ones  = cuda::make_constant_iterator(1);
    auto const zeros = cuda::make_constant_iterator(0.0);
    auto const i     = cuda::counting_iterator<int32_t>{0};
    for (bool const nullable : {false, true}) {
      SCOPED_TRACE(::testing::Message() << "size=" << size << " nullable=" << nullable);
      if (!nullable) {
        auto const x = cuda::transform_iterator{i, [](int32_t j) { return j % 2; }};
        auto const y = cuda::transform_iterator{i, [](int32_t j) { return 3 - 2 * (j % 2); }};
        col<int32_t> keys(ones, ones + size);
        col<double> a(x, x + size), b(y, y + size);
        auto const n   = static_cast<double>(size);
        auto const k   = static_cast<double>(size / 2);
        auto const m2x = k * (n - k) / n;
        auto const expected =
          states({size}, {k / n}, {(3.0 * n - 2.0 * k) / n}, {m2x}, {4.0 * m2x}, {-2.0 * m2x});
        test_single_agg(
          keys, structs{{a, b}}, col<int32_t>{1}, expected, cudf::make_comoment_aggregation<agg>());
        col<int64_t> counts(ones, ones + size);
        col<double> zero(zeros, zeros + size);
        test_single_agg(keys,
                        structs{{counts, a, b, zero, zero, zero}},
                        col<int32_t>{1},
                        expected,
                        cudf::make_merge_comoment_aggregation<agg>());
      } else {
        // Group 0: periodic parent/child nulls; group 1: all-null; group 2: one valid row.
        auto const total = 3 * size;
        auto const k_it  = cuda::transform_iterator{i, [size](int32_t j) { return j / size; }};
        auto const x_it = cuda::transform_iterator{i, [size](int32_t j) { return (j % size) % 2; }};
        auto const y_it =
          cuda::transform_iterator{i, [size](int32_t j) { return 3 - 2 * ((j % size) % 2); }};
        auto const pv = cuda::transform_iterator{
          i, [size](int32_t j) {
            auto const g = j / size;
            auto const r = j % size;
            return g == 0 ? (r % 5 != 0) : (g == 1 ? (r % 3 != 0) : (r == size - 1));
          }};
        auto const av =
          cuda::transform_iterator{i, [size](int32_t j) {
                                     auto const g = j / size;
                                     auto const r = j % size;
                                     return g == 0 ? (r % 7 != 1) : (g != 1 || r % 3 != 1);
                                   }};
        auto const bv =
          cuda::transform_iterator{i, [size](int32_t j) {
                                     auto const g = j / size;
                                     auto const r = j % size;
                                     return g == 0 ? (r % 11 != 2) : (g != 1 || r % 3 != 2);
                                   }};
        int64_t count = 0;
        int64_t odd   = 0;
        for (int32_t r = 0; r < size; ++r) {
          if (r % 5 != 0 && r % 7 != 1 && r % 11 != 2) {
            ++count;
            odd += r % 2;
          }
        }
        auto const n      = static_cast<double>(count);
        auto const k      = static_cast<double>(odd);
        auto const m2x    = k * (n - k) / n;
        auto const x_last = static_cast<double>((size - 1) % 2);
        auto const y_last = static_cast<double>(3 - 2 * ((size - 1) % 2));
        col<int32_t> keys(k_it, k_it + total);
        col<double> a(x_it, x_it + total, av), b(y_it, y_it + total, bv);
        auto const expected = states({count, int64_t{0}, int64_t{1}},
                                     {k / n, 0.0, x_last},
                                     {(3.0 * n - 2.0 * k) / n, 0.0, y_last},
                                     {m2x, 0.0, 0.0},
                                     {4.0 * m2x, 0.0, 0.0},
                                     {-2.0 * m2x, 0.0, 0.0});
        test_single_agg(keys,
                        structs{{a, b}, pv},
                        col<int32_t>{0, 1, 2},
                        expected,
                        cudf::make_comoment_aggregation<agg>());
        col<int64_t> counts(ones, ones + total);
        col<double> zero(zeros, zeros + total);
        test_single_agg(keys,
                        structs{{counts, a, b, zero, zero, zero}, pv},
                        col<int32_t>{0, 1, 2},
                        expected,
                        cudf::make_merge_comoment_aggregation<agg>());
      }
    }
  }
}

TEST_F(GroupbyComomentTest, InvalidSchema)
{
  col<int32_t> keys{1};
  col<double> x{1}, y{2};
  cudf::test::strings_column_wrapper s{"a"};
  auto const check = [&](cudf::column_view values, auto make_agg) {
    for (auto const size : {0, 1}) {
      EXPECT_THROW(
        aggregate(cudf::slice(keys, {0, size})[0], cudf::slice(values, {0, size})[0], make_agg()),
        cudf::logic_error);
    }
  };
  check(x, cudf::make_comoment_aggregation<agg>);
  check(structs{{x, s}}, cudf::make_comoment_aggregation<agg>);
  check(structs{{x, y}}, cudf::make_merge_comoment_aggregation<agg>);
  check(structs{{keys, x, y, x, y, x}}, cudf::make_merge_comoment_aggregation<agg>);
  check(structs{{x, x, y, x, y, x}}, cudf::make_merge_comoment_aggregation<agg>);
}
