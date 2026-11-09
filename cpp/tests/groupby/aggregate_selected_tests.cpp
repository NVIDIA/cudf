/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/cudf_gtest.hpp>
#include <cudf_test/table_utilities.hpp>
#include <cudf_test/testing_main.hpp>

#include <cudf/aggregation.hpp>
#include <cudf/copying.hpp>
#include <cudf/detail/utilities/cuda_memcpy.hpp>
#include <cudf/groupby.hpp>
#include <cudf/selection.hpp>
#include <cudf/types.hpp>

#include <rmm/cuda_stream.hpp>
#include <rmm/device_uvector.hpp>

#include <cuda/stream_ref>

#include <exception>
#include <iostream>
#include <memory>
#include <span>
#include <utility>
#include <vector>

// Every test maps to a row of the DESIGN §6 correctness matrix owned by this step; the row is
// named in a trailing comment on each TEST_F. Every case additionally checks the oracle:
// `aggregate_selected` must equal `gather(selected_table_view)` followed by a stock
// `groupby::aggregate` over the materialized columns.

// A real stream, not the default: the CUDA 13 batched-memcpy path rejects the legacy and
// per-thread default streams, and the selection buffers below are built with it.
static rmm::cuda_stream test_stream_value{};
auto const test_stream = cuda::stream_ref{test_stream_value.value()};

namespace {

template <typename T>
rmm::device_uvector<T> to_device(std::vector<T> const& host)
{
  auto dev = rmm::device_uvector<T>(host.size(), test_stream);
  if (not host.empty()) {
    cudf::detail::cuda_memcpy_async<T>(
      cudf::device_span<T>{dev}, cudf::host_span<T const>{host}, test_stream);
  }
  return dev;
}

// One explicit selection axis: `absent_rows` indexes the output rows whose presence bit is
// clear (their map values are placeholders that are never dereferenced). An empty `host_map`
// denotes an IDENTITY axis over `num_rows` rows.
struct axis {
  std::vector<cudf::size_type> host_map;
  std::vector<cudf::size_type> absent_rows;
};

struct selected_case {
  std::vector<cudf::table_view> sources;
  std::vector<cudf::column_binding> bindings;
  std::vector<axis> axes;
  cudf::size_type num_rows;
  std::vector<cudf::size_type> key_columns;
  std::vector<cudf::groupby::selected_aggregation_request> requests;
  cudf::null_policy null_handling = cudf::null_policy::INCLUDE;
};

// Aggregations are move-only, so requests are built element-wise rather than braced.
cudf::groupby::selected_aggregation_request make_request(
  cudf::size_type column, std::unique_ptr<cudf::groupby_aggregation> agg)
{
  auto request   = cudf::groupby::selected_aggregation_request{};
  request.column = column;
  request.aggregations.push_back(std::move(agg));
  return request;
}

struct both_results {
  std::unique_ptr<cudf::table> keys;
  std::vector<cudf::groupby::aggregation_result> results;
  std::unique_ptr<cudf::table> oracle_keys;
  std::vector<cudf::groupby::aggregation_result> oracle_results;
};

both_results run_case(selected_case const& spec)
{
  // The device buffers and the maps vector back the views and must outlive both calls.
  std::vector<rmm::device_uvector<cudf::size_type>> map_buffers;
  std::vector<rmm::device_uvector<cudf::bitmask_type>> presence_buffers;
  auto maps = std::vector<cudf::row_map_view>{};
  maps.reserve(spec.axes.size());
  for (auto const& ax : spec.axes) {
    auto& entry = maps.emplace_back();
    if (ax.host_map.empty()) {
      entry.kind = cudf::row_map_kind::IDENTITY;
      continue;
    }
    entry.kind = cudf::row_map_kind::EXPLICIT;
    map_buffers.push_back(to_device(ax.host_map));
    entry.map = cudf::device_span<cudf::size_type const>{map_buffers.back().data(),
                                                         map_buffers.back().size()};
    if (not ax.absent_rows.empty()) {
      auto words =
        std::vector<cudf::bitmask_type>((spec.num_rows + 31) / 32, ~cudf::bitmask_type{0});
      for (auto const row : ax.absent_rows) {
        words[row / 32] &= ~(cudf::bitmask_type{1} << (row % 32));
      }
      presence_buffers.push_back(to_device(words));
      entry.presence = cudf::device_span<cudf::bitmask_type const>{presence_buffers.back().data(),
                                                                   presence_buffers.back().size()};
    }
  }
  auto const rows =
    cudf::selection_view{spec.num_rows, std::span<cudf::row_map_view const>{maps}, {}};
  auto const selected =
    cudf::selected_table_view{std::span<cudf::table_view const>{spec.sources},
                              std::span<cudf::column_binding const>{spec.bindings},
                              rows};

  auto const keys =
    cudf::host_span<cudf::size_type const>{spec.key_columns.data(), spec.key_columns.size()};
  auto const requests = std::span<cudf::groupby::selected_aggregation_request const>{
    spec.requests.data(), spec.requests.size()};
  auto [out_keys, out_results] = cudf::groupby::groupby::aggregate_selected(
    selected, keys, requests, spec.null_handling, test_stream);

  // Oracle: materialize the selection, then run the stock groupby on the gathered columns.
  auto materialized = cudf::gather(selected, test_stream);
  auto key_views    = std::vector<cudf::column_view>{};
  key_views.reserve(spec.key_columns.size());
  for (auto const k : spec.key_columns) {
    key_views.push_back(materialized->view().column(k));
  }
  auto stock_requests = std::vector<cudf::groupby::aggregation_request>{};
  stock_requests.reserve(spec.requests.size());
  for (auto const& request : spec.requests) {
    auto& out  = stock_requests.emplace_back();
    out.values = materialized->view().column(request.column);
    for (auto const& agg : request.aggregations) {
      out.aggregations.emplace_back(
        dynamic_cast<cudf::groupby_aggregation*>(agg->clone().release()));
    }
  }
  auto stock_gby = cudf::groupby::groupby{
    cudf::table_view{key_views}, spec.null_handling, cudf::sorted::NO, {}, {}};
  auto [oracle_keys, oracle_results] =
    stock_gby.aggregate(std::span<cudf::groupby::aggregation_request const>{stock_requests.data(),
                                                                            stock_requests.size()},
                        test_stream);

  return {
    std::move(out_keys), std::move(out_results), std::move(oracle_keys), std::move(oracle_results)};
}

void expect_oracle_match(both_results const& results, std::size_t num_requests)
{
  CUDF_TEST_EXPECT_TABLES_EQUAL(results.keys->view(), results.oracle_keys->view());
  ASSERT_EQ(results.results.size(), results.oracle_results.size());
  ASSERT_EQ(results.results.size(), num_requests);
  for (std::size_t i = 0; i < results.results.size(); ++i) {
    ASSERT_EQ(results.results[i].results.size(), results.oracle_results[i].results.size());
    for (std::size_t j = 0; j < results.results[i].results.size(); ++j) {
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(results.results[i].results[j]->view(),
                                     results.oracle_results[i].results[j]->view());
    }
  }
}

}  // namespace

class AggregateSelectedTest : public cudf::test::BaseFixture {};

// §6: absence contributes a NULL measure value; the absent row is still a row of its group.
TEST_F(AggregateSelectedTest, AbsentRowNullContribution)
{
  auto keys = cudf::test::fixed_width_column_wrapper<int32_t>{{1, 1, 2, 2}};
  auto vals = cudf::test::fixed_width_column_wrapper<int64_t>{{10, 20, 30, 40}};
  auto src  = cudf::table_view{{keys, vals}};

  auto spec        = selected_case{};
  spec.sources     = {src};
  spec.bindings    = {{0, 0}, {0, 1}};
  spec.axes        = {axis{{255, 0, 1, 3}, {0}}};
  spec.num_rows    = 4;
  spec.key_columns = {0};
  spec.requests.push_back(make_request(1, cudf::make_sum_aggregation<cudf::groupby_aggregation>()));
  spec.requests.push_back(
    make_request(1, cudf::make_count_aggregation<cudf::groupby_aggregation>()));
  spec.requests.push_back(make_request(
    1, cudf::make_count_aggregation<cudf::groupby_aggregation>(cudf::null_policy::INCLUDE)));

  auto const results = run_case(spec);
  expect_oracle_match(results, 3);

  auto const expect_keys = cudf::test::fixed_width_column_wrapper<int32_t>{{9, 1, 2}, {0, 1, 1}};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(results.keys->get_column(0).view(), expect_keys);
  auto const expect_sum = cudf::test::fixed_width_column_wrapper<int64_t>{{9, 30, 40}, {0, 1, 1}};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(results.results[0].results[0]->view(), expect_sum);
  auto const expect_valid = cudf::test::fixed_width_column_wrapper<int32_t>{{0, 2, 1}};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(results.results[1].results[0]->view(), expect_valid);
  auto const expect_all = cudf::test::fixed_width_column_wrapper<int32_t>{{1, 2, 1}};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(results.results[2].results[0]->view(), expect_all);
}

// §6: all-null SUM is null, not 0; COUNT_ALL vs COUNT_VALID over null values.
TEST_F(AggregateSelectedTest, AllNullSumYieldsNull)
{
  auto keys = cudf::test::fixed_width_column_wrapper<int32_t>{{1, 1, 1}};
  auto vals = cudf::test::fixed_width_column_wrapper<int64_t>{{9, 9, 9}, {0, 0, 0}};
  auto src  = cudf::table_view{{keys, vals}};

  auto spec        = selected_case{};
  spec.sources     = {src};
  spec.bindings    = {{0, 0}, {0, 1}};
  spec.axes        = {axis{}};
  spec.num_rows    = 3;
  spec.key_columns = {0};
  spec.requests.push_back(make_request(1, cudf::make_sum_aggregation<cudf::groupby_aggregation>()));
  spec.requests.push_back(
    make_request(1, cudf::make_count_aggregation<cudf::groupby_aggregation>()));
  spec.requests.push_back(make_request(
    1, cudf::make_count_aggregation<cudf::groupby_aggregation>(cudf::null_policy::INCLUDE)));

  auto const results = run_case(spec);
  expect_oracle_match(results, 3);

  auto const expect_sum = cudf::test::fixed_width_column_wrapper<int64_t>{{9}, {0}};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(results.results[0].results[0]->view(), expect_sum);
  auto const expect_valid = cudf::test::fixed_width_column_wrapper<int32_t>{{0}};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(results.results[1].results[0]->view(), expect_valid);
  auto const expect_all = cudf::test::fixed_width_column_wrapper<int32_t>{{3}};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(results.results[2].results[0]->view(), expect_all);
}

// §6: a group whose measure reads are all absent yields a null SUM (not 0) while its keys
// stay present - per-axis absence through a two-axis selection.
TEST_F(AggregateSelectedTest, AllAbsentMeasureGroupYieldsNullSum)
{
  auto keys = cudf::test::fixed_width_column_wrapper<int32_t>{{1, 1, 2, 2}};
  auto vals = cudf::test::fixed_width_column_wrapper<int64_t>{{10, 20, 30, 40}};
  auto src0 = cudf::table_view{{keys}};
  auto src1 = cudf::table_view{{vals}};

  auto spec        = selected_case{};
  spec.sources     = {src0, src1};
  spec.bindings    = {{0, 0}, {1, 0}};
  spec.axes        = {axis{}, axis{{255, 255, 1, 255}, {0, 1, 3}}};
  spec.num_rows    = 4;
  spec.key_columns = {0};
  spec.requests.push_back(make_request(1, cudf::make_sum_aggregation<cudf::groupby_aggregation>()));
  spec.requests.push_back(
    make_request(1, cudf::make_count_aggregation<cudf::groupby_aggregation>()));
  spec.requests.push_back(make_request(
    1, cudf::make_count_aggregation<cudf::groupby_aggregation>(cudf::null_policy::INCLUDE)));

  auto const results = run_case(spec);
  expect_oracle_match(results, 3);

  auto const expect_sum = cudf::test::fixed_width_column_wrapper<int64_t>{{9, 20}, {0, 1}};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(results.results[0].results[0]->view(), expect_sum);
  auto const expect_valid = cudf::test::fixed_width_column_wrapper<int32_t>{{0, 1}};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(results.results[1].results[0]->view(), expect_valid);
  auto const expect_all = cudf::test::fixed_width_column_wrapper<int32_t>{{2, 2}};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(results.results[2].results[0]->view(), expect_all);
}

// §6: the target query's shape - pass-through keys on axis 0, join-output keys and measures
// on axis 1, INT64 and FLOAT64 SUM buffers, one measure absent in one group.
TEST_F(AggregateSelectedTest, WorkloadShapeFourKeysTwoSums)
{
  auto ts      = cudf::test::fixed_width_column_wrapper<int64_t>{{1, 1, 2, 2, 1}};
  auto camp    = cudf::test::fixed_width_column_wrapper<int32_t>{{10, 10, 11, 11, 10}};
  auto synd    = cudf::test::fixed_width_column_wrapper<int32_t>{{100, 100, 101, 101, 100}};
  auto src0    = cudf::table_view{{ts, camp, synd}};
  auto udd     = cudf::test::fixed_width_column_wrapper<int32_t>{{0, 1, 0, 1, 0}};
  auto imp     = cudf::test::fixed_width_column_wrapper<int64_t>{{1, 1, 1, 1, 1}};
  auto revenue = cudf::test::fixed_width_column_wrapper<double>{{0.5, 1.5, 2.5, 3.5, 0.5}};
  auto src1    = cudf::table_view{{udd, imp, revenue}};

  auto spec        = selected_case{};
  spec.sources     = {src0, src1};
  spec.bindings    = {{0, 0}, {0, 1}, {0, 2}, {1, 0}, {1, 1}, {1, 2}};
  spec.axes        = {axis{}, axis{{0, 1, 0, 1, 255}, {4}}};
  spec.num_rows    = 5;
  spec.key_columns = {0, 1, 2, 3};
  spec.requests.push_back(make_request(4, cudf::make_sum_aggregation<cudf::groupby_aggregation>()));
  spec.requests.push_back(make_request(5, cudf::make_sum_aggregation<cudf::groupby_aggregation>()));

  auto const results = run_case(spec);
  expect_oracle_match(results, 2);

  // Default INCLUDE keeps the axis-1-absent row (null udd key) as its own group; groups
  // come out in first-encounter order, so the null-key group is last.
  auto const expect_ts   = cudf::test::fixed_width_column_wrapper<int64_t>{{1, 1, 2, 2, 1}};
  auto const expect_camp = cudf::test::fixed_width_column_wrapper<int32_t>{{10, 10, 11, 11, 10}};
  auto const expect_synd =
    cudf::test::fixed_width_column_wrapper<int32_t>{{100, 100, 101, 101, 100}};
  auto const expect_udd =
    cudf::test::fixed_width_column_wrapper<int32_t>{{0, 1, 0, 1, 0}, {1, 1, 1, 1, 0}};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(results.keys->get_column(0).view(), expect_ts);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(results.keys->get_column(1).view(), expect_camp);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(results.keys->get_column(2).view(), expect_synd);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(results.keys->get_column(3).view(), expect_udd);
  auto const expect_imp =
    cudf::test::fixed_width_column_wrapper<int64_t>{{1, 1, 1, 1, 0}, {1, 1, 1, 1, 0}};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(results.results[0].results[0]->view(), expect_imp);
  auto const expect_revenue =
    cudf::test::fixed_width_column_wrapper<double>{{0.5, 1.5, 0.5, 1.5, 0.0}, {1, 1, 1, 1, 0}};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(results.results[1].results[0]->view(), expect_revenue);
}

// §6: empty selection gives zero groups, not an error.
TEST_F(AggregateSelectedTest, EmptySelectionZeroGroups)
{
  auto keys = cudf::test::fixed_width_column_wrapper<int32_t>{{1, 2}};
  auto vals = cudf::test::fixed_width_column_wrapper<int64_t>{{10, 20}};
  auto src  = cudf::table_view{{keys, vals}};

  auto spec        = selected_case{};
  spec.sources     = {src};
  spec.bindings    = {{0, 0}, {0, 1}};
  spec.axes        = {axis{}};
  spec.num_rows    = 0;
  spec.key_columns = {0};
  spec.requests.push_back(make_request(1, cudf::make_sum_aggregation<cudf::groupby_aggregation>()));

  auto const results = run_case(spec);
  expect_oracle_match(results, 1);
  EXPECT_EQ(results.keys->num_rows(), 0);
  EXPECT_EQ(results.keys->num_columns(), 1);
  ASSERT_EQ(results.results.size(), 1);
  ASSERT_EQ(results.results[0].results.size(), 1);
  EXPECT_EQ(results.results[0].results[0]->size(), 0);
}

// §6: repeated identical calls on the same sources are stateless (spill/retry proof).
TEST_F(AggregateSelectedTest, RepeatedCallsAreStateless)
{
  auto keys = cudf::test::fixed_width_column_wrapper<int32_t>{{1, 1, 2}};
  auto vals = cudf::test::fixed_width_column_wrapper<int64_t>{{10, 20, 30}};
  auto src  = cudf::table_view{{keys, vals}};

  auto spec        = selected_case{};
  spec.sources     = {src};
  spec.bindings    = {{0, 0}, {0, 1}};
  spec.axes        = {axis{{2, 0, 1}, {}}};
  spec.num_rows    = 3;
  spec.key_columns = {0};
  spec.requests.push_back(make_request(1, cudf::make_sum_aggregation<cudf::groupby_aggregation>()));

  auto const first  = run_case(spec);
  auto const second = run_case(spec);

  CUDF_TEST_EXPECT_TABLES_EQUAL(first.keys->view(), second.keys->view());
  for (std::size_t i = 0; i < first.results.size(); ++i) {
    ASSERT_EQ(first.results[i].results.size(), second.results[i].results.size());
    for (std::size_t j = 0; j < first.results[i].results.size(); ++j) {
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(first.results[i].results[j]->view(),
                                     second.results[i].results[j]->view());
    }
  }
}

// §6: merge-buffer schema equality - the partial column types match across batches even
// when null masks differ (data-dependent mask presence is not schema).
TEST_F(AggregateSelectedTest, SchemaEqualityAcrossBatches)
{
  auto keys_a = cudf::test::fixed_width_column_wrapper<int32_t>{{1, 1}};
  auto vals_a = cudf::test::fixed_width_column_wrapper<int64_t>{{9, 9}, {0, 0}};
  auto src_a  = cudf::table_view{{keys_a, vals_a}};
  auto keys_b = cudf::test::fixed_width_column_wrapper<int32_t>{{3, 3}};
  auto vals_b = cudf::test::fixed_width_column_wrapper<int64_t>{{7, 8}};
  auto src_b  = cudf::table_view{{keys_b, vals_b}};

  auto make_spec = [](cudf::table_view const& src) {
    auto spec        = selected_case{};
    spec.sources     = {src};
    spec.bindings    = {{0, 0}, {0, 1}};
    spec.axes        = {axis{}};
    spec.num_rows    = 2;
    spec.key_columns = {0};
    spec.requests.push_back(
      make_request(1, cudf::make_sum_aggregation<cudf::groupby_aggregation>()));
    return spec;
  };

  auto const a = run_case(make_spec(src_a));
  auto const b = run_case(make_spec(src_b));

  ASSERT_EQ(a.keys->num_columns(), b.keys->num_columns());
  for (int i = 0; i < a.keys->num_columns(); ++i) {
    EXPECT_EQ(a.keys->get_column(i).type(), b.keys->get_column(i).type());
  }
  ASSERT_EQ(a.results.size(), b.results.size());
  for (std::size_t i = 0; i < a.results.size(); ++i) {
    ASSERT_EQ(a.results[i].results.size(), b.results[i].results.size());
    for (std::size_t j = 0; j < a.results[i].results.size(); ++j) {
      EXPECT_EQ(a.results[i].results[j]->type(), b.results[i].results[j]->type());
    }
  }
}

// §6: sliced (nonzero-offset) source columns on both axes.
TEST_F(AggregateSelectedTest, SlicedSourceColumns)
{
  auto keys    = cudf::test::fixed_width_column_wrapper<int32_t>{{9, 1, 1, 2}};
  auto vals    = cudf::test::fixed_width_column_wrapper<int64_t>{{-5, 10, 20, 30}};
  auto udd     = cudf::test::fixed_width_column_wrapper<int32_t>{{7, 0, 1, 0}};
  auto revenue = cudf::test::fixed_width_column_wrapper<double>{{9.0, 0.5, 1.5, 2.5}};

  auto const sliced_keys    = cudf::slice(keys, {1, 4});
  auto const sliced_vals    = cudf::slice(vals, {1, 4});
  auto const sliced_udd     = cudf::slice(udd, {1, 4});
  auto const sliced_revenue = cudf::slice(revenue, {1, 4});
  auto src0                 = cudf::table_view{{sliced_keys[0], sliced_vals[0]}};
  auto src1                 = cudf::table_view{{sliced_udd[0], sliced_revenue[0]}};

  auto spec        = selected_case{};
  spec.sources     = {src0, src1};
  spec.bindings    = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};
  spec.axes        = {axis{}, axis{{2, 0, 1}, {}}};
  spec.num_rows    = 3;
  spec.key_columns = {0, 2};
  spec.requests.push_back(make_request(1, cudf::make_sum_aggregation<cudf::groupby_aggregation>()));
  spec.requests.push_back(make_request(3, cudf::make_sum_aggregation<cudf::groupby_aggregation>()));

  auto const results = run_case(spec);
  expect_oracle_match(results, 2);
  auto const expect_sum = cudf::test::fixed_width_column_wrapper<int64_t>{{30, 30}};
  auto const expect_rev = cudf::test::fixed_width_column_wrapper<double>{{3.0, 1.5}};
  auto const expect_udd = cudf::test::fixed_width_column_wrapper<int32_t>{{0, 1}};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(results.keys->get_column(1).view(), expect_udd);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(results.results[0].results[0]->view(), expect_sum);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(results.results[1].results[0]->view(), expect_rev);
}

// §6: groups wider than the reduction chunk size (duplicate keys across chunk boundaries).
TEST_F(AggregateSelectedTest, LargeGroupsChunkedReduction)
{
  auto keys = cudf::test::fixed_width_column_wrapper<int32_t>{{7, 8}};
  auto vals = cudf::test::fixed_width_column_wrapper<int64_t>{{100, 200}};

  constexpr cudf::size_type num_rows = 3000;
  auto key_map                       = std::vector<cudf::size_type>(num_rows);
  auto val_map                       = std::vector<cudf::size_type>(num_rows);
  for (int i = 0; i < num_rows; ++i) {
    key_map[i] = i % 2;
    val_map[i] = i % 2;
  }

  auto spec        = selected_case{};
  spec.sources     = {cudf::table_view{{keys}}, cudf::table_view{{vals}}};
  spec.bindings    = {{0, 0}, {1, 0}};
  spec.axes        = {axis{key_map, {}}, axis{val_map, {}}};
  spec.num_rows    = num_rows;
  spec.key_columns = {0};
  spec.requests.push_back(make_request(1, cudf::make_sum_aggregation<cudf::groupby_aggregation>()));
  spec.requests.push_back(
    make_request(1, cudf::make_count_aggregation<cudf::groupby_aggregation>()));

  auto const results = run_case(spec);
  expect_oracle_match(results, 2);

  auto const expect_keys = cudf::test::fixed_width_column_wrapper<int32_t>{{7, 8}};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(results.keys->get_column(0).view(), expect_keys);
  auto const expect_sum = cudf::test::fixed_width_column_wrapper<int64_t>{{150'000, 300'000}};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(results.results[0].results[0]->view(), expect_sum);
  auto const expect_count = cudf::test::fixed_width_column_wrapper<int32_t>{{1500, 1500}};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(results.results[1].results[0]->view(), expect_count);
}

// §6: null keys read through the selection are grouped under INCLUDE and dropped under EXCLUDE.
TEST_F(AggregateSelectedTest, NullKeyPolicy)
{
  auto keys = cudf::test::fixed_width_column_wrapper<int32_t>{{1, 2}};
  auto vals = cudf::test::fixed_width_column_wrapper<int64_t>{{10, 20}};
  auto src  = cudf::table_view{{keys, vals}};

  auto make_spec = [&src](cudf::null_policy policy) {
    auto spec        = selected_case{};
    spec.sources     = {src};
    spec.bindings    = {{0, 0}, {0, 1}};
    spec.axes        = {axis{{255, 0, 1}, {0}}};
    spec.num_rows    = 3;
    spec.key_columns = {0};
    spec.requests.push_back(
      make_request(1, cudf::make_sum_aggregation<cudf::groupby_aggregation>()));
    spec.null_handling = policy;
    return spec;
  };

  auto const included = run_case(make_spec(cudf::null_policy::INCLUDE));
  expect_oracle_match(included, 1);
  auto const expect_keys_in = cudf::test::fixed_width_column_wrapper<int32_t>{{9, 1, 2}, {0, 1, 1}};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(included.keys->get_column(0).view(), expect_keys_in);
  auto const expect_sum_in =
    cudf::test::fixed_width_column_wrapper<int64_t>{{9, 10, 20}, {0, 1, 1}};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(included.results[0].results[0]->view(), expect_sum_in);

  auto const excluded = run_case(make_spec(cudf::null_policy::EXCLUDE));
  expect_oracle_match(excluded, 1);
  auto const expect_keys_ex = cudf::test::fixed_width_column_wrapper<int32_t>{{1, 2}, {1, 1}};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(excluded.keys->get_column(0).view(), expect_keys_ex);
  auto const expect_sum_ex = cudf::test::fixed_width_column_wrapper<int64_t>{{10, 20}, {1, 1}};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(excluded.results[0].results[0]->view(), expect_sum_ex);
}

// Unsupported kinds (compound aggregations, null instances) are rejected.
TEST_F(AggregateSelectedTest, UnsupportedAggregationsRejected)
{
  auto keys = cudf::test::fixed_width_column_wrapper<int32_t>{{1, 1}};
  auto vals = cudf::test::fixed_width_column_wrapper<int64_t>{{10, 20}};
  auto src  = cudf::table_view{{keys, vals}};

  auto maps              = std::vector<cudf::row_map_view>{cudf::row_map_view{}};
  auto const rows        = cudf::selection_view{2, std::span<cudf::row_map_view const>{maps}, {}};
  auto const bindings    = std::vector<cudf::column_binding>{{0, 0}, {0, 1}};
  auto const selected    = cudf::selected_table_view{std::span<cudf::table_view const>{&src, 1},
                                                  std::span<cudf::column_binding const>{bindings},
                                                  rows};
  auto const key_indices = std::vector<cudf::size_type>{0};
  auto const keys_span =
    cudf::host_span<cudf::size_type const>{key_indices.data(), key_indices.size()};

  auto mean_request = std::vector<cudf::groupby::selected_aggregation_request>{};
  mean_request.push_back(make_request(1, cudf::make_mean_aggregation<cudf::groupby_aggregation>()));
  EXPECT_THROW(cudf::groupby::groupby::aggregate_selected(
                 selected,
                 keys_span,
                 std::span<cudf::groupby::selected_aggregation_request const>{mean_request.data(),
                                                                              mean_request.size()},
                 cudf::null_policy::INCLUDE,
                 test_stream),
               cudf::logic_error);

  auto null_agg_request = std::vector<cudf::groupby::selected_aggregation_request>{};
  null_agg_request.push_back(make_request(1, nullptr));
  EXPECT_THROW(cudf::groupby::groupby::aggregate_selected(
                 selected,
                 keys_span,
                 std::span<cudf::groupby::selected_aggregation_request const>{
                   null_agg_request.data(), null_agg_request.size()},
                 cudf::null_policy::INCLUDE,
                 test_stream),
               cudf::logic_error);

  auto const bad_key_indices = std::vector<cudf::size_type>{5};
  EXPECT_THROW(
    cudf::groupby::groupby::aggregate_selected(
      selected,
      cudf::host_span<cudf::size_type const>{bad_key_indices.data(), bad_key_indices.size()},
      std::span<cudf::groupby::selected_aggregation_request const>{},
      cudf::null_policy::INCLUDE,
      test_stream),
    cudf::logic_error);
}
