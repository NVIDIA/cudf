/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/memory_resource_utilities.hpp>
#include <cudf_test/table_utilities.hpp>
#include <cudf_test/type_lists.hpp>

#include <cudf/aggregation.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/detail/aggregation/aggregation.hpp>
#include <cudf/groupby.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/sorting.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/traits.hpp>

#include <rmm/error.hpp>
#include <rmm/mr/callback_memory_resource.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>

#include <cuda/stream>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <unordered_set>
#include <vector>

static std::vector<cudf::size_type> const KEY_COL{0};
static cudf::size_type constexpr DEFAULT_MAX_DISTINCT_KEYS = 1024;

namespace {

void sort_and_compare(std::unique_ptr<cudf::table>& lhs_keys,
                      std::vector<cudf::groupby::aggregation_result>& lhs_results,
                      std::unique_ptr<cudf::table>& rhs_keys,
                      std::vector<cudf::groupby::aggregation_result>& rhs_results,
                      std::vector<cudf::null_order> const& null_prec = {})
{
  auto const lhs_order = cudf::sorted_order(lhs_keys->view(), {}, null_prec);
  auto const rhs_order = cudf::sorted_order(rhs_keys->view(), {}, null_prec);

  EXPECT_EQ(lhs_keys->num_rows(), rhs_keys->num_rows());
  auto const lhs_sorted_keys = cudf::gather(lhs_keys->view(), *lhs_order);
  auto const rhs_sorted_keys = cudf::gather(rhs_keys->view(), *rhs_order);
  CUDF_TEST_EXPECT_TABLES_EQUAL(lhs_sorted_keys->view(), rhs_sorted_keys->view());

  ASSERT_EQ(lhs_results.size(), rhs_results.size());
  for (size_t r = 0; r < lhs_results.size(); ++r) {
    ASSERT_EQ(lhs_results[r].results.size(), rhs_results[r].results.size());
    for (size_t c = 0; c < lhs_results[r].results.size(); ++c) {
      auto const lhs_sorted =
        cudf::gather(cudf::table_view{{lhs_results[r].results[c]->view()}}, *lhs_order);
      auto const rhs_sorted =
        cudf::gather(cudf::table_view{{rhs_results[r].results[c]->view()}}, *rhs_order);

      auto const& lhs_col = lhs_sorted->get_column(0);
      auto const& rhs_col = rhs_sorted->get_column(0);

      if (lhs_col.type() == rhs_col.type()) {
        CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(lhs_col, rhs_col);
      } else if (cudf::is_fixed_width(lhs_col.type()) && cudf::is_fixed_width(rhs_col.type())) {
        auto const lhs_cast = cudf::cast(lhs_col, rhs_col.type());
        CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*lhs_cast, rhs_col);
      } else {
        CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(lhs_col, rhs_col);
      }
    }
  }
}

void verify_against_groupby(
  std::unique_ptr<cudf::table>& streaming_keys,
  std::vector<cudf::groupby::aggregation_result>& streaming_results,
  std::vector<cudf::table_view> const& batches,
  std::vector<cudf::size_type> const& key_indices,
  std::vector<cudf::groupby::streaming_aggregation_request> const& requests,
  cudf::null_policy null_handling = cudf::null_policy::EXCLUDE)
{
  auto const all_data = cudf::concatenate(batches);

  std::vector<cudf::column_view> key_cols;
  for (auto idx : key_indices) {
    key_cols.push_back(all_data->view().column(idx));
  }
  cudf::groupby::groupby reference_groupby{cudf::table_view{key_cols}, null_handling};

  std::vector<cudf::groupby::aggregation_request> ref_requests;
  for (auto const& req : requests) {
    cudf::groupby::aggregation_request ref_req;
    ref_req.values = all_data->view().column(req.column_index);
    ref_req.aggregations.push_back(std::unique_ptr<cudf::groupby_aggregation>{
      dynamic_cast<cudf::groupby_aggregation*>(req.aggregation->clone().release())});
    ref_requests.push_back(std::move(ref_req));
  }

  auto [ref_keys, ref_results] = reference_groupby.aggregate(ref_requests);

  sort_and_compare(streaming_keys, streaming_results, ref_keys, ref_results);
}

void check(std::unique_ptr<cudf::table>& keys,
           std::vector<cudf::groupby::aggregation_result>& results,
           cudf::table_view expect_keys,
           std::vector<cudf::column_view> const& expect_vals)
{
  auto const order       = cudf::sorted_order(keys->view());
  auto const sorted_keys = cudf::gather(keys->view(), *order);
  CUDF_TEST_EXPECT_TABLES_EQUAL(expect_keys, sorted_keys->view());

  size_t val_idx = 0;
  for (auto& agg_res : results) {
    for (auto& col : agg_res.results) {
      auto const sorted = cudf::gather(cudf::table_view{{col->view()}}, *order);
      CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(expect_vals[val_idx], sorted->get_column(0));
      ++val_idx;
    }
  }
}

cudf::groupby::streaming_aggregation_request make_req(
  cudf::size_type col_idx, std::unique_ptr<cudf::groupby_aggregation>&& agg)
{
  cudf::groupby::streaming_aggregation_request req;
  req.column_index = col_idx;
  req.aggregation  = std::move(agg);
  return req;
}

std::vector<cudf::groupby::streaming_aggregation_request> single_agg_req(
  cudf::size_type col_idx, std::unique_ptr<cudf::groupby_aggregation>&& agg)
{
  std::vector<cudf::groupby::streaming_aggregation_request> reqs;
  reqs.push_back(make_req(col_idx, std::move(agg)));
  return reqs;
}

}  // namespace

struct StreamingGroupbyTest : public cudf::test::BaseFixture {};

TEST_F(StreamingGroupbyTest, MemoryResource)
{
  cudf::test::fixed_width_column_wrapper<int32_t> keys{1, 2, 3, 1};
  cudf::test::fixed_width_column_wrapper<int32_t> values{10, 20, 30, 40};
  cudf::table_view batch{{keys, values}};

  auto reqs = single_agg_req(1, cudf::make_sum_aggregation<cudf::groupby_aggregation>());
  auto mr   = rmm::mr::statistics_resource_adaptor(cudf::get_current_device_resource_ref());

  cudf::groupby::streaming_groupby streaming_agg(
    KEY_COL, reqs, DEFAULT_MAX_DISTINCT_KEYS, cudf::null_policy::EXCLUDE, mr);
  streaming_agg.aggregate(batch);

  EXPECT_GT(mr.get_bytes_counter().peak, 0);
}

TEST_F(StreamingGroupbyTest, AggregateAndMergeMemoryResources)
{
  auto harness      = cudf::test::memory_resource_test_harness{};
  auto const stream = cudf::get_default_stream();
  cudf::test::fixed_width_column_wrapper<int32_t> keys{{1, 2, 3, 1, 4}, {1, 1, 1, 1, 0}};
  cudf::test::fixed_width_column_wrapper<int32_t> values{10, 20, 30, 40, 50};
  cudf::table_view batch{{keys, values}};
  auto reqs = single_agg_req(1, cudf::make_sum_aggregation<cudf::groupby_aggregation>());

  cudf::groupby::streaming_groupby lhs(
    KEY_COL, reqs, DEFAULT_MAX_DISTINCT_KEYS, cudf::null_policy::EXCLUDE, harness.output_mr());
  cudf::groupby::streaming_groupby rhs(
    KEY_COL, reqs, DEFAULT_MAX_DISTINCT_KEYS, cudf::null_policy::EXCLUDE, harness.output_mr());
  {
    auto current_scope = harness.fail_on_current_device_resource_use();
    lhs.aggregate(batch, stream, harness.resources());
    rhs.aggregate(batch, stream, harness.resources());
    lhs.merge(rhs, stream, harness.resources());
    harness.synchronize(stream);
  }
  harness.expect_output_allocations_live(stream);
  harness.expect_temporary_allocation_activity(stream);
  harness.expect_temporary_allocations_released(stream);

  auto [result_keys, results] = lhs.finalize(stream);
  verify_against_groupby(result_keys, results, {batch, batch}, KEY_COL, reqs);
}

TEST_F(StreamingGroupbyTest, NullableStructKeyMemoryResources)
{
  auto harness      = cudf::test::memory_resource_test_harness{};
  auto const stream = cudf::get_default_stream();
  // The child has a null mask but no nulls, so preprocessing ANDs the parent and child masks
  // without counting child nulls in get_sliced_child, which allocates from the current resource.
  cudf::test::fixed_width_column_wrapper<int32_t> child{{1, 2, 3, 1, 4, 2}, {1, 1, 1, 1, 1, 1}};
  cudf::test::fixed_width_column_wrapper<int32_t> parent_validity{{0, 0, 0, 0, 0, 0},
                                                                  {1, 1, 1, 1, 0, 1}};
  cudf::column_view keys{cudf::data_type{cudf::type_id::STRUCT},
                         6,
                         nullptr,
                         cudf::column_view{parent_validity}.null_mask(),
                         1,
                         0,
                         {child}};
  cudf::test::fixed_width_column_wrapper<int32_t> values{10, 20, 30, 40, 50, 60};
  cudf::table_view batch{{keys, values}};
  auto reqs = single_agg_req(1, cudf::make_sum_aggregation<cudf::groupby_aggregation>());

  cudf::groupby::streaming_groupby streaming_agg(
    KEY_COL, reqs, DEFAULT_MAX_DISTINCT_KEYS, cudf::null_policy::INCLUDE, harness.output_mr());
  {
    auto current_scope = harness.fail_on_current_device_resource_use();
    streaming_agg.aggregate(batch, stream, harness.resources());
    harness.synchronize(stream);
  }
  harness.expect_output_allocations_live(stream);
  harness.expect_temporary_allocation_activity(stream);
  harness.expect_temporary_allocations_released(stream);

  auto [result_keys, results] = streaming_agg.finalize(stream);
  verify_against_groupby(result_keys, results, {batch}, KEY_COL, reqs, cudf::null_policy::INCLUDE);
}

TEST_F(StreamingGroupbyTest, SumTwoBatches)
{
  using K = int32_t;
  using V = int32_t;

  cudf::test::fixed_width_column_wrapper<K> keys1{1, 2, 3, 1};
  cudf::test::fixed_width_column_wrapper<V> vals1{10, 20, 30, 40};

  cudf::test::fixed_width_column_wrapper<K> keys2{2, 3, 1, 4};
  cudf::test::fixed_width_column_wrapper<V> vals2{5, 15, 25, 35};

  cudf::table_view batch1{{keys1, vals1}};
  cudf::table_view batch2{{keys2, vals2}};

  auto reqs = single_agg_req(1, cudf::make_sum_aggregation<cudf::groupby_aggregation>());

  cudf::groupby::streaming_groupby streaming_agg(KEY_COL, reqs, DEFAULT_MAX_DISTINCT_KEYS);
  streaming_agg.aggregate(batch1);
  streaming_agg.aggregate(batch2);
  auto [keys, results] = streaming_agg.finalize();

  verify_against_groupby(keys, results, {batch1, batch2}, KEY_COL, reqs);
}

TEST_F(StreamingGroupbyTest, MinMaxTwoBatches)
{
  using K = int32_t;
  using V = double;

  cudf::test::fixed_width_column_wrapper<K> keys1{1, 2, 1};
  cudf::test::fixed_width_column_wrapper<V> vals1{5.0, 2.0, 8.0};

  cudf::test::fixed_width_column_wrapper<K> keys2{1, 2, 3};
  cudf::test::fixed_width_column_wrapper<V> vals2{3.0, 9.0, 1.0};

  cudf::table_view batch1{{keys1, vals1}};
  cudf::table_view batch2{{keys2, vals2}};

  std::vector<cudf::groupby::streaming_aggregation_request> reqs;
  reqs.push_back(make_req(1, cudf::make_min_aggregation<cudf::groupby_aggregation>()));
  reqs.push_back(make_req(1, cudf::make_max_aggregation<cudf::groupby_aggregation>()));

  cudf::groupby::streaming_groupby streaming_agg(KEY_COL, reqs, DEFAULT_MAX_DISTINCT_KEYS);
  streaming_agg.aggregate(batch1);
  streaming_agg.aggregate(batch2);
  auto [keys, results] = streaming_agg.finalize();

  verify_against_groupby(keys, results, {batch1, batch2}, KEY_COL, reqs);
}

TEST_F(StreamingGroupbyTest, CountValidTwoBatches)
{
  using K = int32_t;
  using V = int32_t;

  cudf::test::fixed_width_column_wrapper<K> keys1{1, 2, 1, 2};
  cudf::test::fixed_width_column_wrapper<V> vals1{{10, 20, 30, 40}, {true, false, true, true}};

  cudf::test::fixed_width_column_wrapper<K> keys2{1, 2};
  cudf::test::fixed_width_column_wrapper<V> vals2{{50, 60}, {false, true}};

  cudf::table_view batch1{{keys1, vals1}};
  cudf::table_view batch2{{keys2, vals2}};

  auto reqs = single_agg_req(
    1, cudf::make_count_aggregation<cudf::groupby_aggregation>(cudf::null_policy::EXCLUDE));

  cudf::groupby::streaming_groupby streaming_agg(KEY_COL, reqs, DEFAULT_MAX_DISTINCT_KEYS);
  streaming_agg.aggregate(batch1);
  streaming_agg.aggregate(batch2);
  auto [keys, results] = streaming_agg.finalize();

  verify_against_groupby(keys, results, {batch1, batch2}, KEY_COL, reqs);
}

TEST_F(StreamingGroupbyTest, MeanTwoBatches)
{
  using K = int32_t;
  using V = double;

  cudf::test::fixed_width_column_wrapper<K> keys1{1, 2, 1};
  cudf::test::fixed_width_column_wrapper<V> vals1{10.0, 20.0, 30.0};

  cudf::test::fixed_width_column_wrapper<K> keys2{1, 2};
  cudf::test::fixed_width_column_wrapper<V> vals2{50.0, 40.0};

  cudf::table_view batch1{{keys1, vals1}};
  cudf::table_view batch2{{keys2, vals2}};

  auto reqs = single_agg_req(1, cudf::make_mean_aggregation<cudf::groupby_aggregation>());

  cudf::groupby::streaming_groupby streaming_agg(KEY_COL, reqs, DEFAULT_MAX_DISTINCT_KEYS);
  streaming_agg.aggregate(batch1);
  streaming_agg.aggregate(batch2);
  auto [keys, results] = streaming_agg.finalize();

  verify_against_groupby(keys, results, {batch1, batch2}, KEY_COL, reqs);
}

TEST_F(StreamingGroupbyTest, AllNullGroupMeanVarianceStd)
{
  cudf::test::fixed_width_column_wrapper<int32_t> keys1{0, 0, 1, 1};
  cudf::test::fixed_width_column_wrapper<double> values1{{0, 0, 2, 4}, {false, false, true, true}};
  cudf::test::fixed_width_column_wrapper<int32_t> keys2{0, 1, 2, 2};
  cudf::test::fixed_width_column_wrapper<double> values2{{0, 0, 0, 0},
                                                         {false, false, false, false}};
  cudf::table_view const batch1{{keys1, values1}};
  cudf::table_view const batch2{{keys2, values2}};
  std::vector<cudf::groupby::streaming_aggregation_request> requests;
  requests.push_back(make_req(1, cudf::make_mean_aggregation<cudf::groupby_aggregation>()));
  requests.push_back(make_req(1, cudf::make_variance_aggregation<cudf::groupby_aggregation>()));
  requests.push_back(make_req(1, cudf::make_std_aggregation<cudf::groupby_aggregation>()));

  cudf::groupby::streaming_groupby streaming_agg(KEY_COL, requests, DEFAULT_MAX_DISTINCT_KEYS);
  streaming_agg.aggregate(batch1);
  {
    auto [keys, results] = streaming_agg.finalize();
    cudf::test::fixed_width_column_wrapper<int32_t> expected_keys{0, 1};
    cudf::test::fixed_width_column_wrapper<double> expected_mean{{0, 3}, {false, true}};
    cudf::test::fixed_width_column_wrapper<double> expected_variance{{0, 2}, {false, true}};
    cudf::test::fixed_width_column_wrapper<double> expected_std{{0.0, std::sqrt(2.0)},
                                                                {false, true}};
    check(keys,
          results,
          cudf::table_view{{expected_keys}},
          {expected_mean, expected_variance, expected_std});
  }

  // A later all-null batch preserves existing groups and introduces another null result.
  streaming_agg.aggregate(batch2);
  auto [keys, results] = streaming_agg.finalize();
  cudf::test::fixed_width_column_wrapper<int32_t> expected_keys{0, 1, 2};
  cudf::test::fixed_width_column_wrapper<double> expected_mean{{0, 3, 0}, {false, true, false}};
  cudf::test::fixed_width_column_wrapper<double> expected_variance{{0, 2, 0}, {false, true, false}};
  cudf::test::fixed_width_column_wrapper<double> expected_std{{0.0, std::sqrt(2.0), 0.0},
                                                              {false, true, false}};
  check(keys,
        results,
        cudf::table_view{{expected_keys}},
        {expected_mean, expected_variance, expected_std});
}

TEST_F(StreamingGroupbyTest, CountBeforeMeanPreservesInputType)
{
  cudf::test::fixed_width_column_wrapper<int32_t> input_keys{0, 0, 1, 1};
  cudf::test::fixed_width_column_wrapper<cudf::duration_s> durations{{100, 300, 500, 700},
                                                                     {true, true, true, false}};
  cudf::test::fixed_point_column_wrapper<int64_t> decimals{
    {100, 300, 500, 700}, {true, true, true, false}, numeric::scale_type{-2}};
  std::vector<cudf::groupby::streaming_aggregation_request> requests;
  for (auto const column_index : {1, 2}) {
    requests.push_back(make_req(
      column_index,
      cudf::make_count_aggregation<cudf::groupby_aggregation>(cudf::null_policy::EXCLUDE)));
    requests.push_back(
      make_req(column_index, cudf::make_mean_aggregation<cudf::groupby_aggregation>()));
  }
  cudf::groupby::streaming_groupby streaming_agg(KEY_COL, requests, DEFAULT_MAX_DISTINCT_KEYS);
  auto const batches =
    cudf::slice(cudf::table_view{{input_keys, durations, decimals}}, {0, 2, 2, 4});
  for (auto const& batch : batches) {
    streaming_agg.aggregate(batch);
  }
  auto [keys, results] = streaming_agg.finalize();
  cudf::test::fixed_width_column_wrapper<int32_t> expected_keys{0, 1};
  cudf::test::fixed_width_column_wrapper<int32_t> expected_count{2, 1};
  cudf::test::fixed_width_column_wrapper<cudf::duration_s> expected_duration{200, 500};
  cudf::test::fixed_point_column_wrapper<int64_t> expected_decimal{{200, 500},
                                                                   numeric::scale_type{-2}};
  std::vector<cudf::column_view> const expected{
    expected_count, expected_duration, expected_count, expected_decimal};
  ASSERT_EQ(results.size(), expected.size());
  for (std::size_t i = 0; i < expected.size(); ++i) {
    ASSERT_EQ(results[i].results.size(), 1);
    EXPECT_EQ(results[i].results.front()->type(), expected[i].type());
  }
  EXPECT_EQ(results[3].results.front()->type().scale(), -2);
  check(keys, results, cudf::table_view{{expected_keys}}, expected);
}

TEST_F(StreamingGroupbyTest, EmptyResultsPreserveDistinctInputTypes)
{
  cudf::test::fixed_width_column_wrapper<int32_t> input_keys{{0, 1}, {false, false}};
  cudf::test::fixed_width_column_wrapper<int8_t> values1{1, 2};
  cudf::test::fixed_width_column_wrapper<int16_t> values2{3, 4};
  std::vector<cudf::groupby::streaming_aggregation_request> requests;
  requests.push_back(make_req(1, cudf::make_sum_aggregation<cudf::groupby_aggregation>()));
  requests.push_back(make_req(1, cudf::make_min_aggregation<cudf::groupby_aggregation>()));
  requests.push_back(make_req(2, cudf::make_max_aggregation<cudf::groupby_aggregation>()));
  requests.push_back(make_req(2, cudf::make_sum_aggregation<cudf::groupby_aggregation>()));
  cudf::groupby::streaming_groupby streaming_agg(KEY_COL, requests, DEFAULT_MAX_DISTINCT_KEYS);
  streaming_agg.aggregate(cudf::table_view{{input_keys, values1, values2}});
  auto [keys, results] = streaming_agg.finalize();
  EXPECT_EQ(keys->num_rows(), 0);
  std::vector<cudf::type_id> const expected_types{
    cudf::type_id::INT64, cudf::type_id::INT8, cudf::type_id::INT16, cudf::type_id::INT64};
  ASSERT_EQ(results.size(), expected_types.size());
  for (std::size_t i = 0; i < expected_types.size(); ++i) {
    ASSERT_EQ(results[i].results.size(), 1);
    EXPECT_EQ(results[i].results.front()->size(), 0);
    EXPECT_EQ(results[i].results.front()->type().id(), expected_types[i]);
  }
}

TEST_F(StreamingGroupbyTest, MultiplePartialAggregationsGrowMergeAndSelfMerge)
{
  constexpr cudf::size_type num_rows = 65536;
  std::vector<int32_t> key_data(num_rows), value_data(num_rows);
  std::vector<bool> validity(num_rows);
  for (cudf::size_type i = 0; i < num_rows; ++i) {
    key_data[i]   = i % 4;
    value_data[i] = (i / 4) % 16 - 8;
    validity[i]   = i % 13 != 0;
  }
  cudf::test::fixed_width_column_wrapper<int32_t> input_keys(key_data.begin(), key_data.end());
  cudf::test::fixed_width_column_wrapper<int32_t> input_values(
    value_data.begin(), value_data.end(), validity.begin());
  cudf::table_view const repeated_batch{{input_keys, input_values}};
  std::vector<cudf::groupby::streaming_aggregation_request> requests;
  requests.push_back(make_req(1, cudf::make_sum_aggregation<cudf::groupby_aggregation>()));
  requests.push_back(make_req(1, cudf::make_min_aggregation<cudf::groupby_aggregation>()));
  requests.push_back(make_req(1, cudf::make_max_aggregation<cudf::groupby_aggregation>()));
  requests.push_back(make_req(1, cudf::make_mean_aggregation<cudf::groupby_aggregation>()));
  requests.push_back(make_req(
    1, cudf::make_count_aggregation<cudf::groupby_aggregation>(cudf::null_policy::EXCLUDE)));
  requests.push_back(make_req(
    1, cudf::make_count_aggregation<cudf::groupby_aggregation>(cudf::null_policy::INCLUDE)));
  requests.push_back(make_req(1, cudf::make_variance_aggregation<cudf::groupby_aggregation>()));

  cudf::groupby::streaming_groupby source(KEY_COL, requests, num_rows);
  // 65,536 rows and four groups create 64 partials per group with the 256-row block size.
  source.aggregate(repeated_batch);
  {
    SCOPED_TRACE("finalize multiple partials");
    auto [keys, results] = source.finalize();
    verify_against_groupby(keys, results, {repeated_batch}, KEY_COL, requests);
  }

  cudf::test::fixed_width_column_wrapper<int32_t> destination_keys{0, 4};
  cudf::test::fixed_width_column_wrapper<int32_t> destination_values{20, 30};
  cudf::table_view const destination_batch{{destination_keys, destination_values}};
  cudf::groupby::streaming_groupby destination(KEY_COL, requests, num_rows);
  destination.aggregate(destination_batch);
  destination.merge(source);
  {
    SCOPED_TRACE("merge a source with multiple partials");
    auto [keys, results] = destination.finalize();
    verify_against_groupby(keys, results, {destination_batch, repeated_batch}, KEY_COL, requests);
  }

  source.merge(source);
  {
    SCOPED_TRACE("self-merge multiple partials");
    auto [keys, results] = source.finalize();
    verify_against_groupby(keys, results, {repeated_batch, repeated_batch}, KEY_COL, requests);
  }

  // Growing from four to 1,024 groups collapses the old partials into a single partial per group.
  std::vector<int32_t> new_keys(1020), new_values(1020);
  for (std::size_t i = 0; i < new_keys.size(); ++i) {
    new_keys[i]   = static_cast<int32_t>(i) + 4;
    new_values[i] = static_cast<int32_t>(i % 16) - 8;
  }
  cudf::test::fixed_width_column_wrapper<int32_t> growth_keys(new_keys.begin(), new_keys.end());
  cudf::test::fixed_width_column_wrapper<int32_t> growth_values(new_values.begin(),
                                                                new_values.end());
  cudf::table_view const growth_batch{{growth_keys, growth_values}};
  source.aggregate(growth_batch);
  SCOPED_TRACE("grow capacity after multiple partials");
  EXPECT_EQ(source.distinct_keys(), 1024);
  auto [keys, results] = source.finalize();
  verify_against_groupby(
    keys, results, {repeated_batch, repeated_batch, growth_batch}, KEY_COL, requests);
}

TEST_F(StreamingGroupbyTest, ColumnwiseGrowthPreservesResultsOnAllocationFailure)
{
  constexpr cudf::size_type num_rows = 65536;
  constexpr std::size_t num_columns  = 3;
  // Four groups initially have 64 partials each. Growth to 1,024 groups collapses them to one.
  constexpr std::size_t old_column_bytes = 4 * 64 * sizeof(int64_t);
  constexpr std::size_t new_column_bytes = 1024 * sizeof(int64_t);
  std::vector<int32_t> key_data(num_rows);
  std::vector<int64_t> value_data(num_rows);
  std::vector<bool> validity(num_rows);
  for (cudf::size_type i = 0; i < num_rows; ++i) {
    key_data[i]   = i % 4;
    value_data[i] = (i / 4) % 16 - 8;
    validity[i]   = i % 4 != 3 && i % 13 != 0;
  }
  cudf::test::fixed_width_column_wrapper<int32_t> input_keys(key_data.begin(), key_data.end());
  cudf::test::fixed_width_column_wrapper<int64_t> input_values(
    value_data.begin(), value_data.end(), validity.begin());
  cudf::table_view const repeated_batch{{input_keys, input_values}};

  std::vector<int32_t> new_keys(1020);
  std::vector<int64_t> new_values(1020);
  for (std::size_t i = 0; i < new_keys.size(); ++i) {
    new_keys[i]   = static_cast<int32_t>(i) + 4;
    new_values[i] = static_cast<int64_t>(i % 16) - 8;
  }
  cudf::test::fixed_width_column_wrapper<int32_t> growth_keys(new_keys.begin(), new_keys.end());
  cudf::test::fixed_width_column_wrapper<int64_t> growth_values(new_values.begin(),
                                                                new_values.end());
  cudf::table_view const growth_batch{{growth_keys, growth_values}};
  std::vector<cudf::groupby::streaming_aggregation_request> requests;
  requests.push_back(make_req(1, cudf::make_sum_aggregation<cudf::groupby_aggregation>()));
  requests.push_back(make_req(1, cudf::make_min_aggregation<cudf::groupby_aggregation>()));
  requests.push_back(make_req(1, cudf::make_max_aggregation<cudf::groupby_aggregation>()));

  for (std::size_t const fail_after : {0, 1, 2}) {
    SCOPED_TRACE(fail_after);
    std::unordered_set<void*> old_buffers;
    std::size_t retired_columns  = 0;
    std::size_t grown_columns    = 0;
    std::size_t peak_state_bytes = 0;
    bool growing                 = false;
    rmm::mr::cuda_memory_resource upstream;
    rmm::mr::callback_memory_resource mr{
      [&](cuda::stream_ref stream, std::size_t bytes, std::size_t alignment, void*) -> void* {
        // Fail only after a replacement was committed and its old buffer was freed, leaving
        // both the new single-partial layout and the old multiple-partial layout live.
        if (growing && fail_after != 0 && retired_columns == fail_after) {
          throw rmm::bad_alloc{"Injected streaming groupby growth failure"};
        }
        auto* ptr = upstream.allocate(stream, bytes, alignment);
        if (!growing && bytes == old_column_bytes) { old_buffers.insert(ptr); }
        if (growing && bytes == new_column_bytes) {
          ++grown_columns;
          EXPECT_EQ(retired_columns + 1, grown_columns);
          peak_state_bytes =
            std::max(peak_state_bytes,
                     old_buffers.size() * old_column_bytes + grown_columns * new_column_bytes);
        }
        return ptr;
      },
      [&](cuda::stream_ref stream, void* ptr, std::size_t bytes, std::size_t alignment, void*) {
        if (old_buffers.erase(ptr) != 0 && growing) { ++retired_columns; }
        upstream.deallocate(stream, ptr, bytes, alignment);
      }};
    cudf::groupby::streaming_groupby agg{
      KEY_COL, requests, num_rows, cudf::null_policy::EXCLUDE, mr};
    agg.aggregate(repeated_batch);
    cudf::get_default_stream().sync();
    ASSERT_EQ(old_buffers.size(), num_columns);

    growing = true;
    if (fail_after == 0) {
      EXPECT_NO_THROW(agg.aggregate(growth_batch));
    } else {
      EXPECT_THROW(agg.aggregate(growth_batch), rmm::bad_alloc);
    }
    growing                     = false;
    auto const expected_columns = fail_after == 0 ? num_columns : fail_after;
    EXPECT_EQ(retired_columns, expected_columns);
    EXPECT_EQ(grown_columns, expected_columns);
    EXPECT_LE(peak_state_bytes, num_columns * new_column_bytes + old_column_bytes);
    EXPECT_EQ(agg.distinct_keys(), fail_after == 0 ? 1024 : 4);
    if (fail_after != 0) { EXPECT_THROW(agg.aggregate(repeated_batch), cudf::logic_error); }

    auto const batches   = fail_after == 0
                             ? std::vector<cudf::table_view>{repeated_batch, growth_batch}
                             : std::vector<cudf::table_view>{repeated_batch};
    auto [keys, results] = agg.finalize();
    verify_against_groupby(keys, results, batches, KEY_COL, requests);
    auto [released_keys, released_results] = std::move(agg).finalize_and_release();
    sort_and_compare(released_keys, released_results, keys, results);
    EXPECT_EQ(agg.distinct_keys(), 0);
  }
}

template <typename T>
struct StreamingGroupbyFloatingPointTest : public cudf::test::BaseFixture {};

TYPED_TEST_SUITE(StreamingGroupbyFloatingPointTest, cudf::test::FloatingPointTypes);

TYPED_TEST(StreamingGroupbyFloatingPointTest, MinMaxNaNAndSignedZerosInOneWarp)
{
  using T            = TypeParam;
  auto constexpr nan = std::numeric_limits<T>::quiet_NaN();
  cudf::test::fixed_width_column_wrapper<int32_t> input_keys{0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 3, 3};
  cudf::test::fixed_width_column_wrapper<T> input_values{
    nan, -T{0}, T{0}, nan, T{0}, -T{0}, -T{0}, T{0}, T{-2}, -T{0}, T{0}, T{3}};
  std::vector<cudf::groupby::streaming_aggregation_request> requests;
  requests.push_back(make_req(1, cudf::make_min_aggregation<cudf::groupby_aggregation>()));
  requests.push_back(make_req(1, cudf::make_max_aggregation<cudf::groupby_aggregation>()));
  cudf::groupby::streaming_groupby streaming_agg(KEY_COL, requests, DEFAULT_MAX_DISTINCT_KEYS);
  streaming_agg.aggregate(cudf::table_view{{input_keys, input_values}});
  auto [keys, results] = streaming_agg.finalize();
  auto const order     = cudf::sorted_order(keys->view());
  ASSERT_EQ(keys->num_rows(), 4);
  ASSERT_EQ(results.size(), 2);
  for (std::size_t i = 0; i < results.size(); ++i) {
    ASSERT_EQ(results[i].results.size(), 1);
    auto const sorted =
      cudf::gather(cudf::table_view{{results[i].results.front()->view()}}, *order);
    EXPECT_EQ(sorted->get_column(0).null_count(), 0);
    auto const values = cudf::test::to_host<T>(sorted->view().column(0)).first;
    // NaN propagates and -0 is less than +0, independent of the atomic update order:
    // groups 1 and 2 mix zero signs, so MIN (i == 0) is -0 and MAX is +0
    EXPECT_TRUE(std::isnan(values[0]));
    EXPECT_EQ(values[1], T{0});
    EXPECT_EQ(std::signbit(values[1]), i == 0);
    EXPECT_EQ(values[2], T{0});
    EXPECT_EQ(std::signbit(values[2]), i == 0);
    EXPECT_EQ(values[3], i == 0 ? T{-2} : T{3});
  }
}

TEST_F(StreamingGroupbyTest, ProductTwoBatches)
{
  using K = int32_t;
  using V = int32_t;

  cudf::test::fixed_width_column_wrapper<K> keys1{1, 2};
  cudf::test::fixed_width_column_wrapper<V> vals1{3, 5};

  cudf::test::fixed_width_column_wrapper<K> keys2{1, 2};
  cudf::test::fixed_width_column_wrapper<V> vals2{4, 2};

  cudf::table_view batch1{{keys1, vals1}};
  cudf::table_view batch2{{keys2, vals2}};

  auto reqs = single_agg_req(1, cudf::make_product_aggregation<cudf::groupby_aggregation>());

  cudf::groupby::streaming_groupby streaming_agg(KEY_COL, reqs, DEFAULT_MAX_DISTINCT_KEYS);
  streaming_agg.aggregate(batch1);
  streaming_agg.aggregate(batch2);
  auto [keys, results] = streaming_agg.finalize();

  verify_against_groupby(keys, results, {batch1, batch2}, KEY_COL, reqs);
}

TEST_F(StreamingGroupbyTest, MaxMinOnIntegers)
{
  using K = int32_t;

  cudf::test::fixed_width_column_wrapper<K> keys1{1, 2};
  cudf::test::fixed_width_column_wrapper<int32_t> vals1{0, 1};

  cudf::test::fixed_width_column_wrapper<K> keys2{1, 2};
  cudf::test::fixed_width_column_wrapper<int32_t> vals2{1, 1};

  cudf::table_view batch1{{keys1, vals1}};
  cudf::table_view batch2{{keys2, vals2}};

  std::vector<cudf::groupby::streaming_aggregation_request> reqs;
  reqs.push_back(make_req(1, cudf::make_max_aggregation<cudf::groupby_aggregation>()));
  reqs.push_back(make_req(1, cudf::make_min_aggregation<cudf::groupby_aggregation>()));

  cudf::groupby::streaming_groupby streaming_agg(KEY_COL, reqs, DEFAULT_MAX_DISTINCT_KEYS);
  streaming_agg.aggregate(batch1);
  streaming_agg.aggregate(batch2);
  auto [keys, results] = streaming_agg.finalize();

  verify_against_groupby(keys, results, {batch1, batch2}, KEY_COL, reqs);
}

TEST_F(StreamingGroupbyTest, MergeTwoObjects)
{
  using K = int32_t;
  using V = int32_t;
  using R = int64_t;

  cudf::test::fixed_width_column_wrapper<K> keys1{1, 2, 1};
  cudf::test::fixed_width_column_wrapper<V> vals1{10, 20, 30};

  cudf::test::fixed_width_column_wrapper<K> keys2{2, 3};
  cudf::test::fixed_width_column_wrapper<V> vals2{40, 50};

  auto reqs1 = single_agg_req(1, cudf::make_sum_aggregation<cudf::groupby_aggregation>());
  cudf::groupby::streaming_groupby worker1(KEY_COL, reqs1, DEFAULT_MAX_DISTINCT_KEYS);
  worker1.aggregate(cudf::table_view{{keys1, vals1}});

  auto reqs2 = single_agg_req(1, cudf::make_sum_aggregation<cudf::groupby_aggregation>());
  cudf::groupby::streaming_groupby worker2(KEY_COL, reqs2, DEFAULT_MAX_DISTINCT_KEYS);
  worker2.aggregate(cudf::table_view{{keys2, vals2}});

  worker1.merge(worker2);
  auto [keys, results] = worker1.finalize();

  cudf::test::fixed_width_column_wrapper<K> ek{1, 2, 3};
  cudf::test::fixed_width_column_wrapper<R> ev{40, 60, 50};
  check(keys, results, cudf::table_view{{ek}}, {ev});
}

TEST_F(StreamingGroupbyTest, ConcurrentAggregate)
{
  using K = int32_t;
  using V = int32_t;

  constexpr int num_batches = 8;

  // Every batch re-hits keys 0 and 1 and introduces one key of its own, so concurrent calls
  // both collide on existing groups and discover new keys at the same time.
  std::vector<cudf::test::fixed_width_column_wrapper<K>> keys;
  std::vector<cudf::test::fixed_width_column_wrapper<V>> vals;
  keys.reserve(num_batches);
  vals.reserve(num_batches);
  for (int i = 0; i < num_batches; ++i) {
    keys.emplace_back(std::initializer_list<K>{0, 1, static_cast<K>(i + 2)});
    vals.emplace_back(std::initializer_list<V>{1, 10, 100});
  }

  std::vector<cudf::table_view> batches;
  batches.reserve(num_batches);
  for (int i = 0; i < num_batches; ++i) {
    batches.push_back(cudf::table_view{{keys[i], vals[i]}});
  }

  int device{};
  CUDF_CUDA_TRY(cudaGetDevice(&device));
  auto const stream_device = cuda::device_ref{device};
  std::vector<std::unique_ptr<cuda::stream>> streams;
  streams.reserve(num_batches);
  for (int i = 0; i < num_batches; ++i) {
    streams.push_back(std::make_unique<cuda::stream>(stream_device));
  }

  auto reqs = single_agg_req(1, cudf::make_sum_aggregation<cudf::groupby_aggregation>());
  cudf::groupby::streaming_groupby streaming_agg(KEY_COL, reqs, DEFAULT_MAX_DISTINCT_KEYS);
  // Keys 0 to num_batches + 1 double as group IDs.
  cudf::groupby::direct_groupby direct_agg(num_batches + 2, reqs);

  std::vector<std::thread> threads;
  std::vector<std::exception_ptr> errors(num_batches);
  // `ready` lets the main thread wait until every worker is spinning, and `start` then releases
  // them together, so the aggregate() calls actually overlap.
  std::atomic<int> ready{0};
  std::atomic<bool> start{false};
  threads.reserve(num_batches);
  for (int i = 0; i < num_batches; ++i) {
    threads.emplace_back([&, i] {
      CUDF_CUDA_TRY(cudaSetDevice(device));
      ready.fetch_add(1, std::memory_order_relaxed);
      while (!start.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
      try {
        streaming_agg.aggregate(batches[i], *streams[i]);
        direct_agg.aggregate(batches[i].column(0), batches[i], *streams[i]);
        // This read overlaps the aggregate() calls of the other threads.
        static_cast<void>(direct_agg.finalize(*streams[i]));
      } catch (...) {
        errors[i] = std::current_exception();
      }
    });
  }
  while (ready.load(std::memory_order_relaxed) != num_batches) {
    std::this_thread::yield();
  }
  start.store(true, std::memory_order_release);
  for (auto& thread : threads) {
    thread.join();
  }
  for (auto const& error : errors) {
    EXPECT_FALSE(error);
  }

  // The worker streams are not synchronized: finalize() waits for their work itself.
  auto [out_keys, results] = streaming_agg.finalize();
  auto direct_results      = direct_agg.finalize();
  verify_against_groupby(out_keys, results, batches, KEY_COL, reqs);
  auto direct_keys = cudf::sort(out_keys->view());
  verify_against_groupby(direct_keys, direct_results, batches, KEY_COL, reqs);

  // aggregate() can be called again after finalize().
  direct_agg.aggregate(batches[0].column(0), batches[0]);
  batches.push_back(batches[0]);
  direct_results = direct_agg.finalize();
  verify_against_groupby(direct_keys, direct_results, batches, KEY_COL, reqs);
}

TEST_F(StreamingGroupbyTest, EmptyBatch)
{
  using K = int32_t;
  using V = int32_t;
  using R = int64_t;

  cudf::test::fixed_width_column_wrapper<K> keys1{1, 2};
  cudf::test::fixed_width_column_wrapper<V> vals1{10, 20};

  cudf::test::fixed_width_column_wrapper<K> keys_empty{};
  cudf::test::fixed_width_column_wrapper<V> vals_empty{};

  auto reqs = single_agg_req(1, cudf::make_sum_aggregation<cudf::groupby_aggregation>());

  cudf::groupby::streaming_groupby streaming_agg(KEY_COL, reqs, DEFAULT_MAX_DISTINCT_KEYS);
  streaming_agg.aggregate(cudf::table_view{{keys_empty, vals_empty}});
  streaming_agg.aggregate(cudf::table_view{{keys1, vals1}});
  auto [keys, results] = streaming_agg.finalize();

  cudf::test::fixed_width_column_wrapper<K> ek{1, 2};
  cudf::test::fixed_width_column_wrapper<R> ev{10, 20};
  check(keys, results, cudf::table_view{{ek}}, {ev});
}

TEST_F(StreamingGroupbyTest, SingleBatch)
{
  using K = int32_t;
  using V = int32_t;

  cudf::test::fixed_width_column_wrapper<K> keys1{1, 2, 1, 3, 2};
  cudf::test::fixed_width_column_wrapper<V> vals1{10, 20, 30, 40, 50};

  cudf::table_view batch1{{keys1, vals1}};

  auto reqs = single_agg_req(1, cudf::make_sum_aggregation<cudf::groupby_aggregation>());

  cudf::groupby::streaming_groupby streaming_agg(KEY_COL, reqs, DEFAULT_MAX_DISTINCT_KEYS);
  streaming_agg.aggregate(batch1);
  auto [keys, results] = streaming_agg.finalize();

  verify_against_groupby(keys, results, {batch1}, KEY_COL, reqs);
}

TEST_F(StreamingGroupbyTest, NewKeysInLaterBatches)
{
  using K = int32_t;
  using V = int32_t;

  cudf::test::fixed_width_column_wrapper<K> keys1{1, 2};
  cudf::test::fixed_width_column_wrapper<V> vals1{10, 20};

  cudf::test::fixed_width_column_wrapper<K> keys2{3, 4};
  cudf::test::fixed_width_column_wrapper<V> vals2{30, 40};

  cudf::test::fixed_width_column_wrapper<K> keys3{1, 4};
  cudf::test::fixed_width_column_wrapper<V> vals3{50, 60};

  cudf::table_view batch1{{keys1, vals1}};
  cudf::table_view batch2{{keys2, vals2}};
  cudf::table_view batch3{{keys3, vals3}};

  auto reqs = single_agg_req(1, cudf::make_sum_aggregation<cudf::groupby_aggregation>());

  cudf::groupby::streaming_groupby streaming_agg(KEY_COL, reqs, DEFAULT_MAX_DISTINCT_KEYS);
  streaming_agg.aggregate(batch1);
  streaming_agg.aggregate(batch2);
  streaming_agg.aggregate(batch3);
  auto [keys, results] = streaming_agg.finalize();

  verify_against_groupby(keys, results, {batch1, batch2, batch3}, KEY_COL, reqs);
}

TEST_F(StreamingGroupbyTest, MultipleRequestsOnDifferentColumns)
{
  using K = int32_t;

  cudf::test::fixed_width_column_wrapper<K> keys1{1, 2, 1};
  cudf::test::fixed_width_column_wrapper<int32_t> col_a1{10, 20, 30};
  cudf::test::fixed_width_column_wrapper<double> col_b1{1.0, 2.0, 3.0};

  cudf::test::fixed_width_column_wrapper<K> keys2{2, 1};
  cudf::test::fixed_width_column_wrapper<int32_t> col_a2{40, 50};
  cudf::test::fixed_width_column_wrapper<double> col_b2{4.0, 5.0};

  cudf::table_view batch1{{keys1, col_a1, col_b1}};
  cudf::table_view batch2{{keys2, col_a2, col_b2}};

  std::vector<cudf::groupby::streaming_aggregation_request> reqs;
  reqs.push_back(make_req(1, cudf::make_sum_aggregation<cudf::groupby_aggregation>()));
  reqs.push_back(make_req(2, cudf::make_min_aggregation<cudf::groupby_aggregation>()));

  cudf::groupby::streaming_groupby streaming_agg(KEY_COL, reqs, DEFAULT_MAX_DISTINCT_KEYS);
  streaming_agg.aggregate(batch1);
  streaming_agg.aggregate(batch2);
  auto [keys, results] = streaming_agg.finalize();

  verify_against_groupby(keys, results, {batch1, batch2}, KEY_COL, reqs);
}

TEST_F(StreamingGroupbyTest, RequestsOnAliasedColumns)
{
  // Both value positions hold one view in the first batch and different columns in the second.
  cudf::test::fixed_width_column_wrapper<int32_t> keys1{1, 2, 1};
  cudf::test::fixed_width_column_wrapper<double> vals1{1.0, 2.0, 3.0};
  cudf::test::fixed_width_column_wrapper<int32_t> keys2{2, 1};
  cudf::test::fixed_width_column_wrapper<double> vals_a2{4.0, 5.0};
  cudf::test::fixed_width_column_wrapper<double> vals_b2{40.0, 50.0};
  cudf::table_view aliased_batch{{keys1, vals1, vals1}};
  cudf::table_view distinct_batch{{keys2, vals_a2, vals_b2}};

  std::vector<cudf::groupby::streaming_aggregation_request> reqs;
  reqs.push_back(make_req(1, cudf::make_sum_aggregation<cudf::groupby_aggregation>()));
  reqs.push_back(make_req(2, cudf::make_sum_aggregation<cudf::groupby_aggregation>()));
  reqs.push_back(make_req(1, cudf::make_mean_aggregation<cudf::groupby_aggregation>()));
  reqs.push_back(make_req(2, cudf::make_variance_aggregation<cudf::groupby_aggregation>()));

  cudf::groupby::streaming_groupby streaming_agg(KEY_COL, reqs, DEFAULT_MAX_DISTINCT_KEYS);
  streaming_agg.aggregate(aliased_batch);
  streaming_agg.aggregate(distinct_batch);
  auto [keys, results] = streaming_agg.finalize();

  verify_against_groupby(keys, results, {aliased_batch, distinct_batch}, KEY_COL, reqs);
}

TEST_F(StreamingGroupbyTest, FinalizeDoesNotModifyState)
{
  using K = int32_t;
  using V = int32_t;
  using R = int64_t;

  cudf::test::fixed_width_column_wrapper<K> keys1{1, 2};
  cudf::test::fixed_width_column_wrapper<V> vals1{10, 20};

  cudf::test::fixed_width_column_wrapper<K> keys2{1};
  cudf::test::fixed_width_column_wrapper<V> vals2{30};

  auto reqs = single_agg_req(1, cudf::make_sum_aggregation<cudf::groupby_aggregation>());

  cudf::groupby::streaming_groupby streaming_agg(KEY_COL, reqs, DEFAULT_MAX_DISTINCT_KEYS);
  streaming_agg.aggregate(cudf::table_view{{keys1, vals1}});

  {
    auto [k1, r1] = streaming_agg.finalize();
  }

  streaming_agg.aggregate(cudf::table_view{{keys2, vals2}});
  auto [keys, results] = streaming_agg.finalize();

  cudf::test::fixed_width_column_wrapper<K> ek{1, 2};
  cudf::test::fixed_width_column_wrapper<R> ev{40, 20};
  check(keys, results, cudf::table_view{{ek}}, {ev});
}

TEST_F(StreamingGroupbyTest, NullKeysExcluded)
{
  using K = int32_t;
  using V = int32_t;

  cudf::test::fixed_width_column_wrapper<K> keys1{{1, 2, 3}, {true, false, true}};
  cudf::test::fixed_width_column_wrapper<V> vals1{10, 20, 30};

  cudf::test::fixed_width_column_wrapper<K> keys2{{1, 2}, {true, false}};
  cudf::test::fixed_width_column_wrapper<V> vals2{40, 50};

  cudf::table_view batch1{{keys1, vals1}};
  cudf::table_view batch2{{keys2, vals2}};

  auto reqs = single_agg_req(1, cudf::make_sum_aggregation<cudf::groupby_aggregation>());

  cudf::groupby::streaming_groupby streaming_agg(
    KEY_COL, reqs, DEFAULT_MAX_DISTINCT_KEYS, cudf::null_policy::EXCLUDE);
  streaming_agg.aggregate(batch1);
  streaming_agg.aggregate(batch2);
  auto [keys, results] = streaming_agg.finalize();

  verify_against_groupby(
    keys, results, {batch1, batch2}, KEY_COL, reqs, cudf::null_policy::EXCLUDE);
}

TEST_F(StreamingGroupbyTest, NullKeysIncluded)
{
  using K = int32_t;
  using V = int32_t;
  using R = int64_t;

  cudf::test::fixed_width_column_wrapper<K> keys1{{1, 2, 3}, {true, false, true}};
  cudf::test::fixed_width_column_wrapper<V> vals1{10, 20, 30};

  cudf::test::fixed_width_column_wrapper<K> keys2{{1, 2}, {true, false}};
  cudf::test::fixed_width_column_wrapper<V> vals2{40, 50};

  auto reqs = single_agg_req(1, cudf::make_sum_aggregation<cudf::groupby_aggregation>());

  cudf::groupby::streaming_groupby streaming_agg(
    KEY_COL, reqs, DEFAULT_MAX_DISTINCT_KEYS, cudf::null_policy::INCLUDE);
  streaming_agg.aggregate(cudf::table_view{{keys1, vals1}});
  streaming_agg.aggregate(cudf::table_view{{keys2, vals2}});
  auto [keys, results] = streaming_agg.finalize();

  EXPECT_EQ(keys->num_rows(), 3);

  auto const order       = cudf::sorted_order(keys->view(), {}, {cudf::null_order::AFTER});
  auto const sorted_keys = cudf::gather(keys->view(), *order);
  auto const sorted_vals = cudf::gather(cudf::table_view{{results[0].results[0]->view()}}, *order);

  cudf::test::fixed_width_column_wrapper<K> ek{{1, 3, 2}, {true, true, false}};
  cudf::test::fixed_width_column_wrapper<R> ev{50, 30, 70};
  CUDF_TEST_EXPECT_TABLES_EQUAL(cudf::table_view{{ek}}, sorted_keys->view());
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(ev, sorted_vals->get_column(0));
}

TEST_F(StreamingGroupbyTest, AllNullKeysExcluded)
{
  using K = int32_t;
  using V = int32_t;

  cudf::test::fixed_width_column_wrapper<K> keys1{{1, 2}, {false, false}};
  cudf::test::fixed_width_column_wrapper<V> vals1{10, 20};

  auto reqs = single_agg_req(1, cudf::make_sum_aggregation<cudf::groupby_aggregation>());

  cudf::groupby::streaming_groupby streaming_agg(
    KEY_COL, reqs, DEFAULT_MAX_DISTINCT_KEYS, cudf::null_policy::EXCLUDE);
  streaming_agg.aggregate(cudf::table_view{{keys1, vals1}});
  auto [keys, results] = streaming_agg.finalize();

  EXPECT_EQ(keys->num_rows(), 0);
  EXPECT_EQ(results[0].results[0]->size(), 0);
}

template <typename V>
struct StreamingGroupbySumTypedTest : public cudf::test::BaseFixture {};

using SumSupportedTypes =
  cudf::test::Concat<cudf::test::Types<int8_t, int16_t, int32_t, int64_t, float, double>,
                     cudf::test::DurationTypes>;

TYPED_TEST_SUITE(StreamingGroupbySumTypedTest, SumSupportedTypes);

TYPED_TEST(StreamingGroupbySumTypedTest, TwoBatches)
{
  using K = int32_t;
  using V = TypeParam;

  cudf::test::fixed_width_column_wrapper<K> keys1{1, 2, 3, 1, 2, 2, 1, 3, 3, 2};
  cudf::test::fixed_width_column_wrapper<V> vals1{0, 1, 2, 3, 4, 5, 6, 7, 8, 9};

  cudf::test::fixed_width_column_wrapper<K> keys2{1, 2, 3};
  cudf::test::fixed_width_column_wrapper<V> vals2{10, 20, 30};

  cudf::table_view batch1{{keys1, vals1}};
  cudf::table_view batch2{{keys2, vals2}};

  auto reqs = single_agg_req(1, cudf::make_sum_aggregation<cudf::groupby_aggregation>());

  cudf::groupby::streaming_groupby streaming_agg(KEY_COL, reqs, DEFAULT_MAX_DISTINCT_KEYS);
  streaming_agg.aggregate(batch1);
  streaming_agg.aggregate(batch2);
  auto [keys, results] = streaming_agg.finalize();

  verify_against_groupby(keys, results, {batch1, batch2}, KEY_COL, reqs);
}

TEST_F(StreamingGroupbyTest, Decimal128SupportedAggregations)
{
  auto const type = cudf::data_type{cudf::type_id::DECIMAL128, -2};
  EXPECT_TRUE(cudf::groupby::is_streaming_groupby_supported(type, cudf::aggregation::SUM));
  EXPECT_FALSE(cudf::groupby::is_streaming_groupby_supported(type, cudf::aggregation::MIN));
  EXPECT_FALSE(cudf::groupby::is_streaming_groupby_supported(type, cudf::aggregation::MAX));
}

struct StreamingGroupbyDecimal128Test
  : public cudf::test::BaseFixture,
    public testing::WithParamInterface<std::tuple<int32_t, cudf::null_policy>> {
  using fp128                      = cudf::test::fixed_point_column_wrapper<__int128_t>;
  static constexpr __int128_t high = static_cast<__int128_t>(1) << 80;
  static constexpr __int128_t word = static_cast<__int128_t>(1) << 64;
  static constexpr auto key_scale  = numeric::scale_type{-3};

  numeric::scale_type scale() const { return numeric::scale_type{std::get<0>(GetParam())}; }
  cudf::null_policy null_handling() const { return std::get<1>(GetParam()); }

  // Expected rows are sorted, with the null key first.
  void check_result(cudf::groupby::streaming_groupby const& streaming_agg,
                    cudf::table_view expected) const
  {
    auto [keys, results] = streaming_agg.finalize();
    EXPECT_EQ(keys->get_column(0).type().id(), cudf::type_id::DECIMAL128);
    EXPECT_EQ(keys->get_column(0).type().scale(), static_cast<int32_t>(key_scale));
    ASSERT_EQ(results.size(), 1);
    ASSERT_EQ(results[0].results.size(), 1);
    EXPECT_EQ(results[0].results[0]->type().id(), cudf::type_id::DECIMAL128);
    EXPECT_EQ(results[0].results[0]->type().scale(), static_cast<int32_t>(scale()));
    if (null_handling() == cudf::null_policy::EXCLUDE) {
      expected = cudf::slice(expected, {1, expected.num_rows()})[0];
    }
    auto const order  = cudf::sorted_order(keys->view());
    auto const sorted = cudf::gather(
      cudf::table_view{{keys->view().column(0), results[0].results[0]->view()}}, *order);
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(expected, sorted->view());
  }
};

TEST_P(StreamingGroupbyDecimal128Test, SumSlicedBatches)
{
  // Distinct keys share their low word. Values cross the low-word boundary in both directions.
  auto const a = high + 3;
  auto const b = 2 * high + 3;
  auto const c = -high + 3;
  fp128 keys1{
    {0, a, b, a, c, c, 0, 0}, {true, true, true, true, true, true, false, true}, key_scale};
  fp128 vals1{{0, high + word - 1, -high - word + 1, 2, 0, 0, high + 9, 0},
              {true, true, true, true, false, false, true, true},
              scale()};
  fp128 keys2{{0, a, b, b, c, 0, 0}, {true, true, true, true, true, false, true}, key_scale};
  fp128 vals2{
    {0, high + 3, -2, 0, 0, -high - 4, 0}, {true, true, true, false, false, true, true}, scale()};
  auto const batch1 = cudf::slice(cudf::table_view{{keys1, vals1}}, {1, 7})[0];
  auto const batch2 = cudf::slice(cudf::table_view{{keys2, vals2}}, {1, 6})[0];
  auto reqs         = single_agg_req(1, cudf::make_sum_aggregation<cudf::groupby_aggregation>());
  cudf::groupby::streaming_groupby streaming_agg(
    KEY_COL, reqs, DEFAULT_MAX_DISTINCT_KEYS, null_handling());
  streaming_agg.aggregate(batch1);
  streaming_agg.aggregate(batch2);

  fp128 expected_keys{{0, c, a, b}, {false, true, true, true}, key_scale};
  fp128 expected_vals{
    {5, 0, 2 * high + word + 4, -high - word - 1}, {true, false, true, true}, scale()};
  check_result(streaming_agg, cudf::table_view{{expected_keys, expected_vals}});
}

TEST_P(StreamingGroupbyDecimal128Test, SumMergeAndContinue)
{
  auto const a = -high + 7;
  auto const b = high + 7;
  auto const c = 2 * high + 7;
  auto const d = 3 * high + 7;
  fp128 keys1{{a, b, d, 0}, {true, true, true, false}, key_scale};
  fp128 vals1{{high + word - 1, -high - word + 1, 0, high + 1}, {true, true, false, true}, scale()};
  fp128 keys2{{a, b, c, d, 0}, {true, true, true, true, false}, key_scale};
  fp128 vals2{{2, -2, 2 * high + 3, 0, -high + 4}, {true, true, true, false, true}, scale()};
  auto reqs = single_agg_req(1, cudf::make_sum_aggregation<cudf::groupby_aggregation>());
  cudf::groupby::streaming_groupby destination(
    KEY_COL, reqs, DEFAULT_MAX_DISTINCT_KEYS, null_handling());
  cudf::groupby::streaming_groupby source(
    KEY_COL, reqs, DEFAULT_MAX_DISTINCT_KEYS, null_handling());
  destination.aggregate(cudf::table_view{{keys1, vals1}});
  source.aggregate(cudf::table_view{{keys2, vals2}});
  destination.merge(source);

  fp128 expected_keys{{0, a, b, c, d}, {false, true, true, true, true}, key_scale};
  fp128 expected_vals{{5, high + word + 1, -high - word - 1, 2 * high + 3, 0},
                      {true, true, true, true, false},
                      scale()};
  check_result(destination, cudf::table_view{{expected_keys, expected_vals}});
  fp128 source_vals{{-high + 4, 2, -2, 2 * high + 3, 0}, {true, true, true, true, false}, scale()};
  check_result(source, cudf::table_view{{expected_keys, source_vals}});

  // Merging and finalizing leave the source usable; further input does not affect the destination.
  source.aggregate(cudf::table_view{{keys1, vals1}});
  check_result(source, cudf::table_view{{expected_keys, expected_vals}});
  check_result(destination, cudf::table_view{{expected_keys, expected_vals}});
}

INSTANTIATE_TEST_SUITE_P(Decimal128,
                         StreamingGroupbyDecimal128Test,
                         testing::Combine(testing::Values(-2, 0, 2),
                                          testing::Values(cudf::null_policy::INCLUDE,
                                                          cudf::null_policy::EXCLUDE)));

TEST_F(StreamingGroupbyTest, Decimal128SumRepeatedKeys)
{
  using fp128                        = cudf::test::fixed_point_column_wrapper<__int128_t>;
  constexpr cudf::size_type num_rows = 65536;
  constexpr __int128_t high          = static_cast<__int128_t>(1) << 80;
  constexpr __int128_t word          = static_cast<__int128_t>(1) << 64;
  auto const scale                   = numeric::scale_type{-2};
  std::vector<__int128_t> key_data(num_rows), value_data(num_rows), sums(2, 0);
  for (cudf::size_type i = 0; i < num_rows; ++i) {
    auto const group = i % 2;
    key_data[i]      = (group + 1) * high + 3;
    value_data[i]    = high + word - 1 + i % 7;
    if (i % 3 == 0) { value_data[i] = -value_data[i]; }
    sums[group] += value_data[i];
  }
  fp128 input_keys(key_data.begin(), key_data.end(), scale);
  fp128 input_vals(value_data.begin(), value_data.end(), scale);
  auto reqs = single_agg_req(1, cudf::make_sum_aggregation<cudf::groupby_aggregation>());
  cudf::groupby::streaming_groupby streaming_agg(KEY_COL, reqs, num_rows);
  streaming_agg.aggregate(cudf::table_view{{input_keys, input_vals}});
  streaming_agg.aggregate(cudf::table_view{{input_keys, input_vals}});
  auto [keys, results] = streaming_agg.finalize();

  fp128 expected_keys{{high + 3, 2 * high + 3}, scale};
  fp128 expected_vals{{2 * sums[0], 2 * sums[1]}, scale};
  check(keys, results, cudf::table_view{{expected_keys}}, {expected_vals});
}

TEST_F(StreamingGroupbyTest, Decimal128SumNullsInLaterBatch)
{
  using fp128               = cudf::test::fixed_point_column_wrapper<__int128_t>;
  constexpr __int128_t high = static_cast<__int128_t>(1) << 80;
  auto const scale          = numeric::scale_type{-2};
  fp128 keys1{{high + 1}, scale};
  fp128 vals1{{high}, scale};
  fp128 keys2{{high + 1, high + 2}, scale};
  fp128 vals2{{0, 0}, {false, false}, scale};
  auto reqs = single_agg_req(1, cudf::make_sum_aggregation<cudf::groupby_aggregation>());
  cudf::groupby::streaming_groupby streaming_agg(KEY_COL, reqs, DEFAULT_MAX_DISTINCT_KEYS);
  streaming_agg.aggregate(cudf::table_view{{keys1, vals1}});
  streaming_agg.aggregate(cudf::table_view{{keys2, vals2}});
  auto [keys, results] = streaming_agg.finalize();

  fp128 expected_vals{{high, 0}, {true, false}, scale};
  check(keys, results, cudf::table_view{{keys2}}, {expected_vals});

  cudf::groupby::streaming_groupby destination(KEY_COL, reqs, DEFAULT_MAX_DISTINCT_KEYS);
  cudf::groupby::streaming_groupby source(KEY_COL, reqs, DEFAULT_MAX_DISTINCT_KEYS);
  destination.aggregate(cudf::table_view{{keys1, vals1}});
  source.aggregate(cudf::table_view{{keys2, vals2}});
  destination.merge(source);
  auto [merged_keys, merged_results] = destination.finalize();
  check(merged_keys, merged_results, cudf::table_view{{keys2}}, {expected_vals});

  fp128 valid_vals{{2, -high - 7}, scale};
  fp128 expected_valid_vals{{high + 2, -high - 7}, scale};
  for (auto* worker : {&streaming_agg, &destination}) {
    worker->aggregate(cudf::table_view{{keys2, valid_vals}});
    auto [valid_keys, valid_results] = worker->finalize();
    check(valid_keys, valid_results, cudf::table_view{{keys2}}, {expected_valid_vals});
  }
}

template <typename V>
struct StreamingGroupbyMinTypedTest : public cudf::test::BaseFixture {};

using MinSupportedTypes =
  cudf::test::Concat<cudf::test::Types<int8_t, int16_t, int32_t, int64_t, float, double>,
                     cudf::test::DurationTypes>;

TYPED_TEST_SUITE(StreamingGroupbyMinTypedTest, MinSupportedTypes);

TYPED_TEST(StreamingGroupbyMinTypedTest, TwoBatches)
{
  using K = int32_t;
  using V = TypeParam;

  cudf::test::fixed_width_column_wrapper<K> keys1{1, 2, 1};
  cudf::test::fixed_width_column_wrapper<V> vals1{5, 2, 8};

  cudf::test::fixed_width_column_wrapper<K> keys2{1, 2};
  cudf::test::fixed_width_column_wrapper<V> vals2{3, 9};

  cudf::table_view batch1{{keys1, vals1}};
  cudf::table_view batch2{{keys2, vals2}};

  auto reqs = single_agg_req(1, cudf::make_min_aggregation<cudf::groupby_aggregation>());

  cudf::groupby::streaming_groupby streaming_agg(KEY_COL, reqs, DEFAULT_MAX_DISTINCT_KEYS);
  streaming_agg.aggregate(batch1);
  streaming_agg.aggregate(batch2);
  auto [keys, results] = streaming_agg.finalize();

  verify_against_groupby(keys, results, {batch1, batch2}, KEY_COL, reqs);
}

TEST_F(StreamingGroupbyTest, VarianceBasic)
{
  using K = int32_t;
  using V = double;

  cudf::test::fixed_width_column_wrapper<K> keys1{1, 2, 3, 1, 2};
  cudf::test::fixed_width_column_wrapper<V> vals1{0, 1, 2, 3, 4};

  cudf::test::fixed_width_column_wrapper<K> keys2{2, 1, 3, 3, 2};
  cudf::test::fixed_width_column_wrapper<V> vals2{5, 6, 7, 8, 9};

  cudf::table_view batch1{{keys1, vals1}};
  cudf::table_view batch2{{keys2, vals2}};

  auto reqs = single_agg_req(1, cudf::make_variance_aggregation<cudf::groupby_aggregation>());

  cudf::groupby::streaming_groupby streaming_agg(KEY_COL, reqs, DEFAULT_MAX_DISTINCT_KEYS);
  streaming_agg.aggregate(batch1);
  streaming_agg.aggregate(batch2);
  auto [keys, results] = streaming_agg.finalize();

  verify_against_groupby(keys, results, {batch1, batch2}, KEY_COL, reqs);
}

TEST_F(StreamingGroupbyTest, StdBasic)
{
  using K = int32_t;
  using V = double;

  cudf::test::fixed_width_column_wrapper<K> keys1{1, 2, 3, 1, 2};
  cudf::test::fixed_width_column_wrapper<V> vals1{0, 1, 2, 3, 4};

  cudf::test::fixed_width_column_wrapper<K> keys2{2, 1, 3, 3, 2};
  cudf::test::fixed_width_column_wrapper<V> vals2{5, 6, 7, 8, 9};

  cudf::table_view batch1{{keys1, vals1}};
  cudf::table_view batch2{{keys2, vals2}};

  auto reqs = single_agg_req(1, cudf::make_std_aggregation<cudf::groupby_aggregation>());

  cudf::groupby::streaming_groupby streaming_agg(KEY_COL, reqs, DEFAULT_MAX_DISTINCT_KEYS);
  streaming_agg.aggregate(batch1);
  streaming_agg.aggregate(batch2);
  auto [keys, results] = streaming_agg.finalize();

  verify_against_groupby(keys, results, {batch1, batch2}, KEY_COL, reqs);
}

TEST_F(StreamingGroupbyTest, UnsupportedAggThrows)
{
  auto reqs = single_agg_req(1, cudf::make_collect_list_aggregation<cudf::groupby_aggregation>());
  EXPECT_THROW(cudf::groupby::streaming_groupby(KEY_COL, reqs, DEFAULT_MAX_DISTINCT_KEYS),
               std::invalid_argument);

  reqs = single_agg_req(1, cudf::make_count_aggregation<cudf::groupby_aggregation>());
  reqs.front().output_type = cudf::data_type{cudf::type_id::INT64};
  EXPECT_THROW(cudf::groupby::streaming_groupby(KEY_COL, reqs, DEFAULT_MAX_DISTINCT_KEYS),
               std::invalid_argument);
}

TEST_F(StreamingGroupbyTest, BatchExceedsMaxDistinctKeysThrows)
{
  using K = int32_t;
  using V = int32_t;

  cudf::test::fixed_width_column_wrapper<K> keys{1, 2, 3, 4, 5};
  cudf::test::fixed_width_column_wrapper<V> vals{10, 20, 30, 40, 50};

  auto reqs = single_agg_req(1, cudf::make_sum_aggregation<cudf::groupby_aggregation>());

  cudf::groupby::streaming_groupby streaming_agg(KEY_COL, reqs, 3);
  EXPECT_THROW(streaming_agg.aggregate(cudf::table_view{{keys, vals}}), std::invalid_argument);
}

TEST_F(StreamingGroupbyTest, DisjointKeysAcrossBatches)
{
  using K = int32_t;
  using V = int32_t;

  cudf::test::fixed_width_column_wrapper<K> keys1{1, 2};
  cudf::test::fixed_width_column_wrapper<V> vals1{10, 20};

  cudf::test::fixed_width_column_wrapper<K> keys2{3, 4};
  cudf::test::fixed_width_column_wrapper<V> vals2{30, 40};

  cudf::table_view batch1{{keys1, vals1}};
  cudf::table_view batch2{{keys2, vals2}};

  auto reqs = single_agg_req(1, cudf::make_sum_aggregation<cudf::groupby_aggregation>());

  cudf::groupby::streaming_groupby streaming_agg(KEY_COL, reqs, DEFAULT_MAX_DISTINCT_KEYS);
  streaming_agg.aggregate(batch1);
  streaming_agg.aggregate(batch2);
  auto [keys, results] = streaming_agg.finalize();

  verify_against_groupby(keys, results, {batch1, batch2}, KEY_COL, reqs);
}

TEST_F(StreamingGroupbyTest, AllDuplicateKeysAcrossBatches)
{
  using K = int32_t;
  using V = int32_t;

  cudf::test::fixed_width_column_wrapper<K> keys1{1, 2};
  cudf::test::fixed_width_column_wrapper<V> vals1{10, 20};

  cudf::test::fixed_width_column_wrapper<K> keys2{1, 2};
  cudf::test::fixed_width_column_wrapper<V> vals2{30, 40};

  cudf::test::fixed_width_column_wrapper<K> keys3{1, 2};
  cudf::test::fixed_width_column_wrapper<V> vals3{50, 60};

  cudf::table_view batch1{{keys1, vals1}};
  cudf::table_view batch2{{keys2, vals2}};
  cudf::table_view batch3{{keys3, vals3}};

  auto reqs = single_agg_req(1, cudf::make_sum_aggregation<cudf::groupby_aggregation>());

  cudf::groupby::streaming_groupby streaming_agg(KEY_COL, reqs, DEFAULT_MAX_DISTINCT_KEYS);
  streaming_agg.aggregate(batch1);
  streaming_agg.aggregate(batch2);
  streaming_agg.aggregate(batch3);
  auto [keys, results] = streaming_agg.finalize();

  verify_against_groupby(keys, results, {batch1, batch2, batch3}, KEY_COL, reqs);
}

TEST_F(StreamingGroupbyTest, SingleRowBatches)
{
  using K = int32_t;
  using V = int32_t;

  auto reqs = single_agg_req(1, cudf::make_sum_aggregation<cudf::groupby_aggregation>());
  cudf::groupby::streaming_groupby streaming_agg(KEY_COL, reqs, DEFAULT_MAX_DISTINCT_KEYS);

  std::vector<cudf::table_view> batches;
  std::vector<std::unique_ptr<cudf::column>> key_owners;
  std::vector<std::unique_ptr<cudf::column>> val_owners;

  for (int32_t i = 0; i < 10; ++i) {
    auto k = std::make_unique<cudf::column>(cudf::test::fixed_width_column_wrapper<K>{i % 3});
    auto v = std::make_unique<cudf::column>(cudf::test::fixed_width_column_wrapper<V>{i * 10});
    cudf::table_view batch{{k->view(), v->view()}};
    streaming_agg.aggregate(batch);
    key_owners.push_back(std::move(k));
    val_owners.push_back(std::move(v));
  }

  auto [keys, results] = streaming_agg.finalize();
  EXPECT_EQ(keys->num_rows(), 3);
}

// Regression test for staging-offset corruption: when a batch has internal duplicate keys,
// the last distinct key's canonical position in the staging buffer equals the distinct-key
// count, not the end of the written range.  Without the fix, the next batch writes at the
// wrong offset and corrupts the canonical entry for that key.
TEST_F(StreamingGroupbyTest, InternalDuplicatesDoNotCorruptStaging)
{
  using K = int32_t;
  using V = int32_t;

  // Batch 1: key 1 is a duplicate at position 1, so key 3 ends up at position 3
  // (three distinct keys).  Without the fix, batch 2 writes at offset 3, overwriting
  // the canonical slot for key 3 with key 4, making them appear identical.
  cudf::test::fixed_width_column_wrapper<K> keys1{1, 1, 2, 3};
  cudf::test::fixed_width_column_wrapper<V> vals1{10, 10, 20, 30};

  cudf::test::fixed_width_column_wrapper<K> keys2{4, 5};
  cudf::test::fixed_width_column_wrapper<V> vals2{40, 50};

  cudf::table_view batch1{{keys1, vals1}};
  cudf::table_view batch2{{keys2, vals2}};

  auto reqs = single_agg_req(1, cudf::make_sum_aggregation<cudf::groupby_aggregation>());

  cudf::groupby::streaming_groupby streaming_agg(KEY_COL, reqs, DEFAULT_MAX_DISTINCT_KEYS);
  streaming_agg.aggregate(batch1);
  streaming_agg.aggregate(batch2);
  auto [keys, results] = streaming_agg.finalize();

  verify_against_groupby(keys, results, {batch1, batch2}, KEY_COL, reqs);
}

TEST_F(StreamingGroupbyTest, SumAndMeanOnSameColumn)
{
  using K = int32_t;
  using V = double;

  cudf::test::fixed_width_column_wrapper<K> keys1{1, 2, 1};
  cudf::test::fixed_width_column_wrapper<V> vals1{10.0, 20.0, 30.0};

  cudf::test::fixed_width_column_wrapper<K> keys2{2, 1};
  cudf::test::fixed_width_column_wrapper<V> vals2{40.0, 50.0};

  cudf::table_view batch1{{keys1, vals1}};
  cudf::table_view batch2{{keys2, vals2}};

  std::vector<cudf::groupby::streaming_aggregation_request> reqs;
  reqs.push_back(make_req(1, cudf::make_sum_aggregation<cudf::groupby_aggregation>()));
  reqs.push_back(make_req(1, cudf::make_mean_aggregation<cudf::groupby_aggregation>()));

  cudf::groupby::streaming_groupby streaming_agg(KEY_COL, reqs, DEFAULT_MAX_DISTINCT_KEYS);
  streaming_agg.aggregate(batch1);
  streaming_agg.aggregate(batch2);
  auto [keys, results] = streaming_agg.finalize();

  verify_against_groupby(keys, results, {batch1, batch2}, KEY_COL, reqs);
}

// Test that many small batches accumulate correctly within the fixed-capacity key table.
TEST_F(StreamingGroupbyTest, ManySmallBatches)
{
  using K = int32_t;
  using V = int32_t;

  auto reqs = single_agg_req(1, cudf::make_sum_aggregation<cudf::groupby_aggregation>());
  // 10 batches of 4 rows = 40 total rows; set max_distinct_keys=40 to fit all rows.
  cudf::groupby::streaming_groupby streaming_agg(KEY_COL, reqs, 40);

  std::vector<cudf::table_view> batches;
  std::vector<std::unique_ptr<cudf::column>> key_owners;
  std::vector<std::unique_ptr<cudf::column>> val_owners;

  for (int32_t b = 0; b < 10; ++b) {
    auto k = std::make_unique<cudf::column>(
      cudf::test::fixed_width_column_wrapper<K>{b % 8, (b + 1) % 8, (b + 2) % 8, (b + 3) % 8});
    auto v = std::make_unique<cudf::column>(
      cudf::test::fixed_width_column_wrapper<V>{b * 10, b * 10 + 1, b * 10 + 2, b * 10 + 3});
    cudf::table_view batch{{k->view(), v->view()}};
    streaming_agg.aggregate(batch);
    batches.push_back(batch);
    key_owners.push_back(std::move(k));
    val_owners.push_back(std::move(v));
  }

  auto [keys, results] = streaming_agg.finalize();
  verify_against_groupby(keys, results, batches, KEY_COL, reqs);
}

template <typename T>
struct StreamingGroupbyMeanOverflowTest : public cudf::test::BaseFixture {};

using mean_overflow_types = cudf::test::Types<int64_t, uint64_t>;
TYPED_TEST_SUITE(StreamingGroupbyMeanOverflowTest, mean_overflow_types);

// Each batch and each merged object adds to a SUM that wraps V while the MEAN of the same column
// accumulates in double. A group with only null values has a null SUM and MEAN.
TYPED_TEST(StreamingGroupbyMeanOverflowTest, SumWrapsWhileMeanDoesNot)
{
  using K = int32_t;
  using V = TypeParam;

  auto constexpr max = std::numeric_limits<V>::max();

  std::vector<cudf::groupby::streaming_aggregation_request> reqs;
  reqs.push_back(make_req(1, cudf::make_sum_aggregation<cudf::groupby_aggregation>()));
  reqs.push_back(make_req(1, cudf::make_mean_aggregation<cudf::groupby_aggregation>()));
  cudf::groupby::streaming_groupby worker1(KEY_COL, reqs, DEFAULT_MAX_DISTINCT_KEYS);
  cudf::groupby::streaming_groupby worker2(KEY_COL, reqs, DEFAULT_MAX_DISTINCT_KEYS);
  for (int b = 0; b < 3; ++b) {
    cudf::test::fixed_width_column_wrapper<K> keys{0, 0, 1, 2};
    cudf::test::fixed_width_column_wrapper<V> vals{{max, max, static_cast<V>(b), V{7}},
                                                   {true, true, true, false}};
    (b < 2 ? worker1 : worker2).aggregate(cudf::table_view{{keys, vals}});
  }
  worker1.merge(worker2);
  auto [keys, results] = worker1.finalize();

  using S                = cudf::detail::target_type_t<V, cudf::aggregation::SUM>;
  auto const wrapped_sum = static_cast<S>(6 * static_cast<uint64_t>(max));
  cudf::test::fixed_width_column_wrapper<K> ek{0, 1, 2};
  cudf::test::fixed_width_column_wrapper<S> e_sum{{wrapped_sum, S{3}, S{0}}, {true, true, false}};
  cudf::test::fixed_width_column_wrapper<double> e_mean{{static_cast<double>(max), 1.0, 0.0},
                                                        {true, true, false}};
  check(keys, results, cudf::table_view{{ek}}, {e_sum, e_mean});
}

// Test that exceeding distinct-key capacity throws.
TEST_F(StreamingGroupbyTest, ExceedsDistinctKeyCapacityThrows)
{
  using K = int32_t;
  using V = int32_t;

  auto reqs = single_agg_req(1, cudf::make_sum_aggregation<cudf::groupby_aggregation>());
  // max_distinct_keys=4: can hold at most 4 distinct keys.
  cudf::groupby::streaming_groupby streaming_agg(KEY_COL, reqs, 4);

  // Batch with 4 distinct keys fills distinct-key capacity.
  cudf::test::fixed_width_column_wrapper<K> k1{0, 1, 2, 3};
  cudf::test::fixed_width_column_wrapper<V> v1{10, 20, 30, 40};
  streaming_agg.aggregate(cudf::table_view{{k1, v1}});

  // Any further batch with a new distinct key exceeds distinct-key capacity (4 + 1 > 4).
  cudf::test::fixed_width_column_wrapper<K> k2{4};
  cudf::test::fixed_width_column_wrapper<V> v2{50};
  EXPECT_THROW(streaming_agg.aggregate(cudf::table_view{{k2, v2}}), cudf::logic_error);

  // The object is now invalidated: even an empty batch is rejected, while finalize() still
  // recovers the groups inserted before the failure.
  cudf::test::fixed_width_column_wrapper<K> k_empty{};
  cudf::test::fixed_width_column_wrapper<V> v_empty{};
  EXPECT_THROW(streaming_agg.aggregate(cudf::table_view{{k_empty, v_empty}}), cudf::logic_error);
  auto [keys, results] = streaming_agg.finalize();
  EXPECT_EQ(keys->num_rows(), 4);
}

// Test that sliced input columns with non-zero offsets work correctly.
TEST_F(StreamingGroupbyTest, SlicedInputColumns)
{
  using K = int32_t;
  using V = int32_t;

  cudf::test::fixed_width_column_wrapper<K> full_keys{0, 1, 2, 3, 1, 2};
  cudf::test::fixed_width_column_wrapper<V> full_vals{10, 20, 30, 40, 50, 60};

  // Slice to get a view with offset=2: keys={2,3,1,2}, vals={30,40,50,60}
  auto sliced = cudf::slice(cudf::table_view{{full_keys, full_vals}}, {2, 6});
  ASSERT_EQ(sliced[0].num_rows(), 4);

  auto reqs = single_agg_req(1, cudf::make_sum_aggregation<cudf::groupby_aggregation>());
  cudf::groupby::streaming_groupby streaming_agg(KEY_COL, reqs, DEFAULT_MAX_DISTINCT_KEYS);
  streaming_agg.aggregate(sliced[0]);
  auto [keys, results] = streaming_agg.finalize();

  verify_against_groupby(keys, results, {sliced[0]}, KEY_COL, reqs);
}

TEST_F(StreamingGroupbyTest, FinalizeAndRelease)
{
  cudf::test::fixed_width_column_wrapper<int32_t> keys{1, 1, 2, 2};
  cudf::test::fixed_width_column_wrapper<int32_t> values{{2, 4, 0, 0}, {true, true, false, false}};
  cudf::table_view const batch{{keys, values}};
  std::vector<cudf::groupby::streaming_aggregation_request> requests;
  requests.push_back(make_req(1, cudf::make_sum_aggregation<cudf::groupby_aggregation>()));
  requests.push_back(make_req(1, cudf::make_mean_aggregation<cudf::groupby_aggregation>()));
  cudf::groupby::streaming_groupby agg{KEY_COL, requests, DEFAULT_MAX_DISTINCT_KEYS};
  agg.aggregate(batch);
  std::ignore = agg.finalize();
  // Non-destructive finalization must still allow subsequent updates.
  agg.aggregate(batch);
  auto [expected_keys, expected_results] = agg.finalize();
  auto [out_keys, out_results]           = std::move(agg).finalize_and_release();
  sort_and_compare(out_keys, out_results, expected_keys, expected_results);
  EXPECT_EQ(agg.distinct_keys(), 0);
  EXPECT_THROW(agg.aggregate(batch), cudf::logic_error);
  EXPECT_THROW(static_cast<void>(agg.finalize()), cudf::logic_error);
  EXPECT_THROW(static_cast<void>(std::move(agg).finalize_and_release()), cudf::logic_error);
  cudf::groupby::streaming_groupby other{KEY_COL, requests, DEFAULT_MAX_DISTINCT_KEYS};
  other.aggregate(batch);
  EXPECT_THROW(other.merge(agg), cudf::logic_error);
  EXPECT_THROW(agg.merge(other), cudf::logic_error);
}

TEST_F(StreamingGroupbyTest, FinalizeAndReleaseDifferentStream)
{
  cudf::test::strings_column_wrapper keys1{{"a", "b", "c"}, {true, false, true}};
  cudf::test::strings_column_wrapper keys2{"a", "d"};
  cudf::test::fixed_width_column_wrapper<int32_t> values1{{2, 4, 0}, {true, true, false}};
  cudf::test::fixed_width_column_wrapper<int32_t> values2{3, 5};
  cudf::table_view const batch1{{keys1, values1}};
  cudf::table_view const batch2{{keys2, values2}};
  auto requests = single_agg_req(1, cudf::make_sum_aggregation<cudf::groupby_aggregation>());

  int device{};
  CUDF_CUDA_TRY(cudaGetDevice(&device));
  cuda::stream aggregate_stream{cuda::device_ref{device}};
  cuda::stream finalize_stream{cuda::device_ref{device}};
  cudf::get_default_stream().sync();
  cudf::groupby::streaming_groupby agg{
    KEY_COL, requests, DEFAULT_MAX_DISTINCT_KEYS, cudf::null_policy::INCLUDE};
  agg.aggregate(batch1, aggregate_stream);
  agg.aggregate(batch2, aggregate_stream);
  aggregate_stream.sync();

  auto [out_keys, out_results] = std::move(agg).finalize_and_release(finalize_stream);
  finalize_stream.sync();
  verify_against_groupby(
    out_keys, out_results, {batch1, batch2}, KEY_COL, requests, cudf::null_policy::INCLUDE);
  EXPECT_EQ(agg.distinct_keys(), 0);
}

TEST_F(StreamingGroupbyTest, FinalizeAndReleaseEmpty)
{
  cudf::test::fixed_width_column_wrapper<int32_t> keys{};
  cudf::test::fixed_width_column_wrapper<int32_t> values{};
  std::vector<cudf::groupby::streaming_aggregation_request> requests;
  requests.push_back(make_req(1, cudf::make_sum_aggregation<cudf::groupby_aggregation>()));
  cudf::groupby::streaming_groupby agg{KEY_COL, requests, DEFAULT_MAX_DISTINCT_KEYS};
  agg.aggregate(cudf::table_view{{keys, values}});
  EXPECT_THROW(static_cast<void>(std::move(agg).finalize_and_release()), cudf::logic_error);

  cudf::test::fixed_width_column_wrapper<int32_t> nonempty_keys{1};
  cudf::test::fixed_width_column_wrapper<int32_t> nonempty_values{2};
  agg.aggregate(cudf::table_view{{nonempty_keys, nonempty_values}});
  EXPECT_EQ(agg.distinct_keys(), 1);
}

TEST_F(StreamingGroupbyTest, FinalizeAndReleaseBeforeAggregateThrows)
{
  std::vector<cudf::groupby::streaming_aggregation_request> requests;
  requests.push_back(make_req(1, cudf::make_sum_aggregation<cudf::groupby_aggregation>()));
  cudf::groupby::streaming_groupby agg{KEY_COL, requests, DEFAULT_MAX_DISTINCT_KEYS};
  EXPECT_THROW(static_cast<void>(std::move(agg).finalize_and_release()), cudf::logic_error);
  EXPECT_EQ(agg.distinct_keys(), 0);
  EXPECT_THROW(static_cast<void>(agg.finalize()), cudf::logic_error);
}

// Test that finalize() before any aggregate() throws.
TEST_F(StreamingGroupbyTest, FinalizeBeforeAggregateThrows)
{
  auto reqs = single_agg_req(1, cudf::make_sum_aggregation<cudf::groupby_aggregation>());
  cudf::groupby::streaming_groupby streaming_agg(KEY_COL, reqs, DEFAULT_MAX_DISTINCT_KEYS);
  EXPECT_THROW(static_cast<void>(streaming_agg.finalize()), cudf::logic_error);
}

// Test merge with MEAN aggregation (compound: SUM + COUNT intermediates).
TEST_F(StreamingGroupbyTest, MergeMeanTwoBatches)
{
  using K = int32_t;
  using V = double;

  cudf::test::fixed_width_column_wrapper<K> keys1{1, 2, 1};
  cudf::test::fixed_width_column_wrapper<V> vals1{10.0, 20.0, 30.0};

  cudf::test::fixed_width_column_wrapper<K> keys2{2, 1, 3};
  cudf::test::fixed_width_column_wrapper<V> vals2{40.0, 50.0, 60.0};

  auto reqs1 = single_agg_req(1, cudf::make_mean_aggregation<cudf::groupby_aggregation>());
  cudf::groupby::streaming_groupby worker1(KEY_COL, reqs1, DEFAULT_MAX_DISTINCT_KEYS);
  worker1.aggregate(cudf::table_view{{keys1, vals1}});

  auto reqs2 = single_agg_req(1, cudf::make_mean_aggregation<cudf::groupby_aggregation>());
  cudf::groupby::streaming_groupby worker2(KEY_COL, reqs2, DEFAULT_MAX_DISTINCT_KEYS);
  worker2.aggregate(cudf::table_view{{keys2, vals2}});

  worker1.merge(worker2);
  auto [keys, results] = worker1.finalize();

  cudf::table_view batch1{{keys1, vals1}};
  cudf::table_view batch2{{keys2, vals2}};
  verify_against_groupby(keys, results, {batch1, batch2}, KEY_COL, reqs1);
}

// Test merge with COUNT_VALID aggregation (counts must be summed, not incremented).
TEST_F(StreamingGroupbyTest, MergeCountTwoBatches)
{
  using K = int32_t;
  using V = int32_t;

  cudf::test::fixed_width_column_wrapper<K> keys1{1, 2, 1, 1};
  cudf::test::fixed_width_column_wrapper<V> vals1{10, 20, 30, 40};

  cudf::test::fixed_width_column_wrapper<K> keys2{2, 1, 2};
  cudf::test::fixed_width_column_wrapper<V> vals2{50, 60, 70};

  auto reqs1 = single_agg_req(
    1, cudf::make_count_aggregation<cudf::groupby_aggregation>(cudf::null_policy::EXCLUDE));
  cudf::groupby::streaming_groupby worker1(KEY_COL, reqs1, DEFAULT_MAX_DISTINCT_KEYS);
  worker1.aggregate(cudf::table_view{{keys1, vals1}});

  auto reqs2 = single_agg_req(
    1, cudf::make_count_aggregation<cudf::groupby_aggregation>(cudf::null_policy::EXCLUDE));
  cudf::groupby::streaming_groupby worker2(KEY_COL, reqs2, DEFAULT_MAX_DISTINCT_KEYS);
  worker2.aggregate(cudf::table_view{{keys2, vals2}});

  worker1.merge(worker2);
  auto [keys, results] = worker1.finalize();

  cudf::table_view batch1{{keys1, vals1}};
  cudf::table_view batch2{{keys2, vals2}};
  verify_against_groupby(keys, results, {batch1, batch2}, KEY_COL, reqs1);
}

// Test merge with VARIANCE aggregation (compound: SUM_OF_SQUARES + SUM + COUNT intermediates).
TEST_F(StreamingGroupbyTest, MergeVarianceTwoBatches)
{
  using K = int32_t;
  using V = double;

  cudf::test::fixed_width_column_wrapper<K> keys1{1, 2, 3, 1, 2};
  cudf::test::fixed_width_column_wrapper<V> vals1{0, 1, 2, 3, 4};

  cudf::test::fixed_width_column_wrapper<K> keys2{2, 1, 3, 3, 2};
  cudf::test::fixed_width_column_wrapper<V> vals2{5, 6, 7, 8, 9};

  auto reqs1 = single_agg_req(1, cudf::make_variance_aggregation<cudf::groupby_aggregation>());
  cudf::groupby::streaming_groupby worker1(KEY_COL, reqs1, DEFAULT_MAX_DISTINCT_KEYS);
  worker1.aggregate(cudf::table_view{{keys1, vals1}});

  auto reqs2 = single_agg_req(1, cudf::make_variance_aggregation<cudf::groupby_aggregation>());
  cudf::groupby::streaming_groupby worker2(KEY_COL, reqs2, DEFAULT_MAX_DISTINCT_KEYS);
  worker2.aggregate(cudf::table_view{{keys2, vals2}});

  worker1.merge(worker2);
  auto [keys, results] = worker1.finalize();

  cudf::table_view batch1{{keys1, vals1}};
  cudf::table_view batch2{{keys2, vals2}};
  verify_against_groupby(keys, results, {batch1, batch2}, KEY_COL, reqs1);
}

TEST_F(StreamingGroupbyTest, SumOfSquaresBasic)
{
  using K = int32_t;
  using V = double;

  cudf::test::fixed_width_column_wrapper<K> keys1{1, 2, 1};
  cudf::test::fixed_width_column_wrapper<V> vals1{3.0, 4.0, 5.0};

  cudf::test::fixed_width_column_wrapper<K> keys2{2, 1};
  cudf::test::fixed_width_column_wrapper<V> vals2{6.0, 7.0};

  cudf::table_view batch1{{keys1, vals1}};
  cudf::table_view batch2{{keys2, vals2}};

  auto reqs = single_agg_req(1, cudf::make_sum_of_squares_aggregation<cudf::groupby_aggregation>());

  cudf::groupby::streaming_groupby streaming_agg(KEY_COL, reqs, DEFAULT_MAX_DISTINCT_KEYS);
  streaming_agg.aggregate(batch1);
  streaming_agg.aggregate(batch2);
  auto [keys, results] = streaming_agg.finalize();

  verify_against_groupby(keys, results, {batch1, batch2}, KEY_COL, reqs);
}

TEST_F(StreamingGroupbyTest, M2Basic)
{
  using K = int32_t;
  using V = double;

  cudf::test::fixed_width_column_wrapper<K> keys1{1, 2, 1, 2};
  cudf::test::fixed_width_column_wrapper<V> vals1{1.0, 2.0, 3.0, 4.0};

  cudf::test::fixed_width_column_wrapper<K> keys2{1, 2};
  cudf::test::fixed_width_column_wrapper<V> vals2{5.0, 6.0};

  cudf::table_view batch1{{keys1, vals1}};
  cudf::table_view batch2{{keys2, vals2}};

  auto reqs = single_agg_req(1, cudf::make_m2_aggregation<cudf::groupby_aggregation>());

  cudf::groupby::streaming_groupby streaming_agg(KEY_COL, reqs, DEFAULT_MAX_DISTINCT_KEYS);
  streaming_agg.aggregate(batch1);
  streaming_agg.aggregate(batch2);
  auto [keys, results] = streaming_agg.finalize();

  verify_against_groupby(keys, results, {batch1, batch2}, KEY_COL, reqs);
}

TEST_F(StreamingGroupbyTest, StdWithNullValues)
{
  using K = int32_t;
  using V = double;

  cudf::test::fixed_width_column_wrapper<K> keys1{1, 2, 1, 2};
  cudf::test::fixed_width_column_wrapper<V> vals1{{1.0, 2.0, 3.0, 4.0}, {true, true, false, true}};

  cudf::test::fixed_width_column_wrapper<K> keys2{1, 2, 1};
  cudf::test::fixed_width_column_wrapper<V> vals2{{5.0, 6.0, 7.0}, {true, false, true}};

  cudf::table_view batch1{{keys1, vals1}};
  cudf::table_view batch2{{keys2, vals2}};

  auto reqs = single_agg_req(1, cudf::make_std_aggregation<cudf::groupby_aggregation>());

  cudf::groupby::streaming_groupby streaming_agg(KEY_COL, reqs, DEFAULT_MAX_DISTINCT_KEYS);
  streaming_agg.aggregate(batch1);
  streaming_agg.aggregate(batch2);
  auto [keys, results] = streaming_agg.finalize();

  verify_against_groupby(keys, results, {batch1, batch2}, KEY_COL, reqs);
}

// ===== String key tests =====

TEST_F(StreamingGroupbyTest, StringKeySumTwoBatches)
{
  using V = int32_t;

  cudf::test::strings_column_wrapper keys1{"a", "b", "c", "a"};
  cudf::test::fixed_width_column_wrapper<V> vals1{10, 20, 30, 40};

  cudf::test::strings_column_wrapper keys2{"b", "c", "a", "d"};
  cudf::test::fixed_width_column_wrapper<V> vals2{5, 15, 25, 35};

  cudf::table_view batch1{{keys1, vals1}};
  cudf::table_view batch2{{keys2, vals2}};

  auto reqs = single_agg_req(1, cudf::make_sum_aggregation<cudf::groupby_aggregation>());

  cudf::groupby::streaming_groupby streaming_agg(KEY_COL, reqs, DEFAULT_MAX_DISTINCT_KEYS);
  streaming_agg.aggregate(batch1);
  streaming_agg.aggregate(batch2);
  auto [keys, results] = streaming_agg.finalize();

  verify_against_groupby(keys, results, {batch1, batch2}, KEY_COL, reqs);
}

TEST_F(StreamingGroupbyTest, StringKeyNonAsciiUtf8)
{
  using V = int32_t;

  cudf::test::strings_column_wrapper keys1{"αλφα", "βητα", "γαμμα", "αλφα"};
  cudf::test::fixed_width_column_wrapper<V> vals1{10, 20, 30, 40};

  cudf::test::strings_column_wrapper keys2{"βητα", "δελτα", "αλφα", "🙂"};
  cudf::test::fixed_width_column_wrapper<V> vals2{5, 15, 25, 35};

  cudf::table_view batch1{{keys1, vals1}};
  cudf::table_view batch2{{keys2, vals2}};

  auto reqs = single_agg_req(1, cudf::make_sum_aggregation<cudf::groupby_aggregation>());

  cudf::groupby::streaming_groupby streaming_agg(KEY_COL, reqs, DEFAULT_MAX_DISTINCT_KEYS);
  streaming_agg.aggregate(batch1);
  streaming_agg.aggregate(batch2);
  auto [keys, results] = streaming_agg.finalize();

  verify_against_groupby(keys, results, {batch1, batch2}, KEY_COL, reqs);
}

TEST_F(StreamingGroupbyTest, StringKeyMinMaxTwoBatches)
{
  cudf::test::strings_column_wrapper keys1{"cat", "dog", "cat"};
  cudf::test::fixed_width_column_wrapper<double> vals1{5.0, 2.0, 8.0};

  cudf::test::strings_column_wrapper keys2{"cat", "dog", "bird"};
  cudf::test::fixed_width_column_wrapper<double> vals2{3.0, 9.0, 1.0};

  cudf::table_view batch1{{keys1, vals1}};
  cudf::table_view batch2{{keys2, vals2}};

  std::vector<cudf::groupby::streaming_aggregation_request> reqs;
  reqs.push_back(make_req(1, cudf::make_min_aggregation<cudf::groupby_aggregation>()));
  reqs.push_back(make_req(1, cudf::make_max_aggregation<cudf::groupby_aggregation>()));

  cudf::groupby::streaming_groupby streaming_agg(KEY_COL, reqs, DEFAULT_MAX_DISTINCT_KEYS);
  streaming_agg.aggregate(batch1);
  streaming_agg.aggregate(batch2);
  auto [keys, results] = streaming_agg.finalize();

  verify_against_groupby(keys, results, {batch1, batch2}, KEY_COL, reqs);
}

TEST_F(StreamingGroupbyTest, StringKeyManySmallBatches)
{
  using V = int32_t;

  std::vector<std::string> key_universe{"alpha", "beta", "gamma", "delta"};

  auto reqs = single_agg_req(1, cudf::make_sum_aggregation<cudf::groupby_aggregation>());
  cudf::groupby::streaming_groupby streaming_agg(KEY_COL, reqs, DEFAULT_MAX_DISTINCT_KEYS);

  std::vector<cudf::table_view> batches;
  std::vector<std::unique_ptr<cudf::column>> key_owners;
  std::vector<std::unique_ptr<cudf::column>> val_owners;

  for (int32_t b = 0; b < 8; ++b) {
    auto k = std::make_unique<cudf::column>(
      cudf::test::strings_column_wrapper{key_universe[b % 4], key_universe[(b + 1) % 4]});
    auto v =
      std::make_unique<cudf::column>(cudf::test::fixed_width_column_wrapper<V>{b * 10, b * 10 + 1});
    cudf::table_view batch{{k->view(), v->view()}};
    streaming_agg.aggregate(batch);
    batches.push_back(batch);
    key_owners.push_back(std::move(k));
    val_owners.push_back(std::move(v));
  }

  auto [keys, results] = streaming_agg.finalize();
  verify_against_groupby(keys, results, batches, KEY_COL, reqs);
}

TEST_F(StreamingGroupbyTest, StringKeyDisjointBatches)
{
  using V = int32_t;

  cudf::test::strings_column_wrapper keys1{"x", "y"};
  cudf::test::fixed_width_column_wrapper<V> vals1{10, 20};

  cudf::test::strings_column_wrapper keys2{"z", "w"};
  cudf::test::fixed_width_column_wrapper<V> vals2{30, 40};

  cudf::test::strings_column_wrapper keys3{"x", "w"};
  cudf::test::fixed_width_column_wrapper<V> vals3{50, 60};

  cudf::table_view batch1{{keys1, vals1}};
  cudf::table_view batch2{{keys2, vals2}};
  cudf::table_view batch3{{keys3, vals3}};

  auto reqs = single_agg_req(1, cudf::make_sum_aggregation<cudf::groupby_aggregation>());

  cudf::groupby::streaming_groupby streaming_agg(KEY_COL, reqs, DEFAULT_MAX_DISTINCT_KEYS);
  streaming_agg.aggregate(batch1);
  streaming_agg.aggregate(batch2);
  streaming_agg.aggregate(batch3);
  auto [keys, results] = streaming_agg.finalize();

  verify_against_groupby(keys, results, {batch1, batch2, batch3}, KEY_COL, reqs);
}

TEST_F(StreamingGroupbyTest, StringKeyNullKeysExcluded)
{
  using V = int32_t;

  cudf::test::strings_column_wrapper keys1(std::initializer_list<std::string>{"a", "b", "c"},
                                           std::initializer_list<bool>{true, false, true});
  cudf::test::fixed_width_column_wrapper<V> vals1{10, 20, 30};

  cudf::test::strings_column_wrapper keys2(std::initializer_list<std::string>{"a", "b"},
                                           std::initializer_list<bool>{true, false});
  cudf::test::fixed_width_column_wrapper<V> vals2{40, 50};

  cudf::table_view batch1{{keys1, vals1}};
  cudf::table_view batch2{{keys2, vals2}};

  auto reqs = single_agg_req(1, cudf::make_sum_aggregation<cudf::groupby_aggregation>());

  cudf::groupby::streaming_groupby streaming_agg(
    KEY_COL, reqs, DEFAULT_MAX_DISTINCT_KEYS, cudf::null_policy::EXCLUDE);
  streaming_agg.aggregate(batch1);
  streaming_agg.aggregate(batch2);
  auto [keys, results] = streaming_agg.finalize();

  verify_against_groupby(
    keys, results, {batch1, batch2}, KEY_COL, reqs, cudf::null_policy::EXCLUDE);
}

TEST_F(StreamingGroupbyTest, StringKeyMerge)
{
  using V = int32_t;

  cudf::test::strings_column_wrapper keys1{"a", "b"};
  cudf::test::fixed_width_column_wrapper<V> vals1{10, 20};

  cudf::test::strings_column_wrapper keys2{"b", "c"};
  cudf::test::fixed_width_column_wrapper<V> vals2{30, 40};

  auto reqs = single_agg_req(1, cudf::make_sum_aggregation<cudf::groupby_aggregation>());

  cudf::groupby::streaming_groupby obj1(KEY_COL, reqs, DEFAULT_MAX_DISTINCT_KEYS);
  obj1.aggregate(cudf::table_view{{keys1, vals1}});

  cudf::groupby::streaming_groupby obj2(KEY_COL, reqs, DEFAULT_MAX_DISTINCT_KEYS);
  obj2.aggregate(cudf::table_view{{keys2, vals2}});

  obj1.merge(obj2);
  auto [keys, results] = obj1.finalize();

  verify_against_groupby(keys,
                         results,
                         {cudf::table_view{{keys1, vals1}}, cudf::table_view{{keys2, vals2}}},
                         KEY_COL,
                         reqs);
}

TEST_F(StreamingGroupbyTest, CountAllTwoBatches)
{
  using K = int32_t;
  using V = int32_t;

  cudf::test::fixed_width_column_wrapper<K> keys1{1, 2, 1};
  cudf::test::fixed_width_column_wrapper<V> vals1{{10, 20, 30}, {true, false, true}};

  cudf::test::fixed_width_column_wrapper<K> keys2{2, 1};
  cudf::test::fixed_width_column_wrapper<V> vals2{{40, 50}, {false, true}};

  cudf::table_view batch1{{keys1, vals1}};
  cudf::table_view batch2{{keys2, vals2}};

  auto reqs = single_agg_req(1, cudf::make_count_aggregation<cudf::groupby_aggregation>());

  cudf::groupby::streaming_groupby streaming_agg(KEY_COL, reqs, DEFAULT_MAX_DISTINCT_KEYS);
  streaming_agg.aggregate(batch1);
  streaming_agg.aggregate(batch2);
  auto [keys, results] = streaming_agg.finalize();

  verify_against_groupby(keys, results, {batch1, batch2}, KEY_COL, reqs);
}

TEST_F(StreamingGroupbyTest, MultiColumnKeys)
{
  using K = int32_t;
  using V = int32_t;

  cudf::test::fixed_width_column_wrapper<K> k1a{1, 1, 2};
  cudf::test::fixed_width_column_wrapper<K> k1b{10, 20, 10};
  cudf::test::fixed_width_column_wrapper<V> v1{100, 200, 300};

  cudf::test::fixed_width_column_wrapper<K> k2a{1, 2};
  cudf::test::fixed_width_column_wrapper<K> k2b{10, 10};
  cudf::test::fixed_width_column_wrapper<V> v2{400, 500};

  cudf::table_view batch1{{k1a, k1b, v1}};
  cudf::table_view batch2{{k2a, k2b, v2}};

  std::vector<cudf::size_type> key_cols{0, 1};
  auto reqs = single_agg_req(2, cudf::make_sum_aggregation<cudf::groupby_aggregation>());

  cudf::groupby::streaming_groupby streaming_agg(key_cols, reqs, DEFAULT_MAX_DISTINCT_KEYS);
  streaming_agg.aggregate(batch1);
  streaming_agg.aggregate(batch2);
  auto [keys, results] = streaming_agg.finalize();

  verify_against_groupby(keys, results, {batch1, batch2}, key_cols, reqs);
}

// A single batch larger than `max_distinct_keys` cannot be encoded because transient
// batch values (`max_distinct_keys + row_idx`) would collide with stored dense IDs.
TEST_F(StreamingGroupbyTest, BatchExceedingMaxDistinctKeysThrows)
{
  using K = int32_t;
  using V = int32_t;

  auto reqs = single_agg_req(1, cudf::make_sum_aggregation<cudf::groupby_aggregation>());
  cudf::groupby::streaming_groupby streaming_agg(KEY_COL, reqs, 3);

  cudf::test::fixed_width_column_wrapper<K> k{0, 1, 2, 3};
  cudf::test::fixed_width_column_wrapper<V> v{10, 20, 30, 40};
  EXPECT_THROW(streaming_agg.aggregate(cudf::table_view{{k, v}}), std::invalid_argument);
}

// Cumulative input rows are not bounded by `max_distinct_keys` — only cumulative distinct
// keys are.  Re-feeding the same batch many times keeps distinct_keys constant and
// must never throw, regardless of how many cumulative rows have been processed.
TEST_F(StreamingGroupbyTest, CumulativeRowsCanExceedMaxDistinctKeys)
{
  using K = int32_t;
  using V = int32_t;

  auto reqs = single_agg_req(1, cudf::make_sum_aggregation<cudf::groupby_aggregation>());
  cudf::groupby::streaming_groupby streaming_agg(KEY_COL, reqs, 3);

  cudf::test::fixed_width_column_wrapper<K> k{0, 1, 2};
  cudf::test::fixed_width_column_wrapper<V> v{10, 20, 30};
  cudf::table_view batch{{k, v}};

  // Five repeats: 15 cumulative rows >> max_distinct_keys=3, distinct_keys stays at 3.
  streaming_agg.aggregate(batch);
  streaming_agg.aggregate(batch);
  streaming_agg.aggregate(batch);
  streaming_agg.aggregate(batch);
  streaming_agg.aggregate(batch);

  EXPECT_EQ(streaming_agg.distinct_keys(), 3);

  auto [keys, results] = streaming_agg.finalize();
  verify_against_groupby(keys, results, {batch, batch, batch, batch, batch}, KEY_COL, reqs);
}

TEST_F(StreamingGroupbyTest, StructKeySumTwoBatches)
{
  using V = int32_t;

  // Struct key: {int, int}
  cudf::test::fixed_width_column_wrapper<int32_t> s1a{1, 1, 2};
  cudf::test::fixed_width_column_wrapper<int32_t> s1b{10, 20, 10};
  auto keys1 = cudf::test::structs_column_wrapper{{s1a, s1b}};
  cudf::test::fixed_width_column_wrapper<V> vals1{100, 200, 300};

  cudf::test::fixed_width_column_wrapper<int32_t> s2a{1, 2};
  cudf::test::fixed_width_column_wrapper<int32_t> s2b{10, 10};
  auto keys2 = cudf::test::structs_column_wrapper{{s2a, s2b}};
  cudf::test::fixed_width_column_wrapper<V> vals2{400, 500};

  cudf::table_view batch1{{keys1, vals1}};
  cudf::table_view batch2{{keys2, vals2}};

  auto reqs = single_agg_req(1, cudf::make_sum_aggregation<cudf::groupby_aggregation>());

  cudf::groupby::streaming_groupby streaming_agg(KEY_COL, reqs, DEFAULT_MAX_DISTINCT_KEYS);
  streaming_agg.aggregate(batch1);
  streaming_agg.aggregate(batch2);
  auto [keys, results] = streaming_agg.finalize();

  verify_against_groupby(keys, results, {batch1, batch2}, KEY_COL, reqs);
}

TEST_F(StreamingGroupbyTest, StructKeyNullChildIntroducedLater)
{
  cudf::test::fixed_width_column_wrapper<int32_t> child1{1, 2};
  cudf::test::fixed_width_column_wrapper<int32_t> child2{{1, 0, 2, 0}, {true, false, true, false}};
  cudf::test::structs_column_wrapper keys1{{child1}};
  cudf::test::structs_column_wrapper keys2{{child2}};
  cudf::test::fixed_width_column_wrapper<int32_t> values1{10, 20};
  cudf::test::fixed_width_column_wrapper<int32_t> values2{100, 40, 200, 60};
  cudf::table_view const batch1{{keys1, values1}};
  cudf::table_view const batch2{{keys2, values2}};
  ASSERT_FALSE(batch1.column(0).nullable());
  ASSERT_FALSE(batch2.column(0).nullable());
  ASSERT_FALSE(batch1.column(0).child(0).nullable());
  ASSERT_TRUE(batch2.column(0).child(0).has_nulls());
  auto const requests = single_agg_req(1, cudf::make_sum_aggregation<cudf::groupby_aggregation>());

  for (auto const policy : {cudf::null_policy::INCLUDE, cudf::null_policy::EXCLUDE}) {
    for (auto const merge : {false, true}) {
      SCOPED_TRACE(::testing::Message()
                   << "include_nulls=" << (policy == cudf::null_policy::INCLUDE)
                   << ", merge=" << merge);
      cudf::groupby::streaming_groupby destination(
        KEY_COL, requests, DEFAULT_MAX_DISTINCT_KEYS, policy);
      destination.aggregate(batch1);
      if (merge) {
        cudf::groupby::streaming_groupby source(
          KEY_COL, requests, DEFAULT_MAX_DISTINCT_KEYS, policy);
        source.aggregate(batch2);
        destination.merge(source);
      } else {
        destination.aggregate(batch2);
      }
      auto [keys, results] = destination.finalize();
      verify_against_groupby(keys, results, {batch1, batch2}, KEY_COL, requests, policy);
    }
  }
}

TEST_F(StreamingGroupbyTest, DenseAggregationsNullableFlatAndNestedKeys)
{
  // Stable key nullability layouts isolate launcher delegation from cross-batch key schema
  // transitions.
  cudf::test::fixed_width_column_wrapper<int32_t> keys1{{1, 2, 1}, {true, true, true}};
  cudf::test::fixed_width_column_wrapper<int32_t> keys2{{2, 3, 0}, {true, true, false}};
  cudf::test::fixed_width_column_wrapper<int32_t> values1{{10, 0, 30}, {true, false, true}};
  cudf::test::fixed_width_column_wrapper<int32_t> values2{40, 50, 60};
  cudf::test::structs_column_wrapper nested_keys1{{keys1}, {true, true, true}};
  cudf::test::structs_column_wrapper nested_keys2{{keys2}, {true, true, false}};

  cudf::test::fixed_width_column_wrapper<int32_t> expected_keys{1, 2, 3};
  cudf::test::structs_column_wrapper expected_nested_keys{{expected_keys}};
  cudf::test::fixed_width_column_wrapper<int64_t> expected_sum{40, 40, 50};
  cudf::test::fixed_width_column_wrapper<int32_t> expected_min{10, 40, 50};
  cudf::test::fixed_width_column_wrapper<int32_t> expected_max{30, 40, 50};
  cudf::test::fixed_width_column_wrapper<int32_t> expected_count{2, 1, 1};

  std::vector<cudf::groupby::streaming_aggregation_request> requests;
  requests.push_back(make_req(1, cudf::make_sum_aggregation<cudf::groupby_aggregation>()));
  requests.push_back(make_req(1, cudf::make_min_aggregation<cudf::groupby_aggregation>()));
  requests.push_back(make_req(1, cudf::make_max_aggregation<cudf::groupby_aggregation>()));
  requests.push_back(make_req(
    1, cudf::make_count_aggregation<cudf::groupby_aggregation>(cudf::null_policy::EXCLUDE)));

  // Multiple kinds exercise concurrent updates by streaming's dense-output kernel.
  // Explicit expectations make the regression independent of the reference implementation.
  struct {
    char const* name;
    cudf::column_view first_keys;
    cudf::column_view second_keys;
    cudf::column_view expected_keys;
  } const key_parameters[] = {
    {"top-level", keys1, keys2, expected_keys},
    {"nested", nested_keys1, nested_keys2, expected_nested_keys},
  };
  for (auto const& [name, first_keys, second_keys, expected_key_view] : key_parameters) {
    SCOPED_TRACE(name);
    cudf::table_view const batch1{{first_keys, values1}};
    cudf::table_view const batch2{{second_keys, values2}};
    // The null-key row must contribute to none of the expected aggregates.
    cudf::groupby::streaming_groupby streaming_agg(
      KEY_COL, requests, DEFAULT_MAX_DISTINCT_KEYS, cudf::null_policy::EXCLUDE);
    streaming_agg.aggregate(batch1);
    streaming_agg.aggregate(batch2);
    auto [keys, results] = streaming_agg.finalize();

    ASSERT_EQ(results.size(), requests.size());
    for (std::size_t i = 0; i < results.size(); ++i) {
      ASSERT_EQ(results[i].results.size(), 1) << "aggregation request " << i;
    }
    check(keys,
          results,
          cudf::table_view{{expected_key_view}},
          {expected_sum, expected_min, expected_max, expected_count});
  }
}

TEST_F(StreamingGroupbyTest, SharedM2DependenciesPreserveRequestOrder)
{
  cudf::test::fixed_width_column_wrapper<int32_t> input_keys{0, 0, 1, 1};
  cudf::test::fixed_width_column_wrapper<float> values{{1, 3, 2, 4}, {true, true, false, false}};
  cudf::table_view const batch{{input_keys, values}};
  for (bool m2_first : {false, true}) {
    std::vector<cudf::groupby::streaming_aggregation_request> requests;
    requests.push_back(make_req(1, cudf::make_count_aggregation<cudf::groupby_aggregation>()));
    requests.push_back(make_req(1, cudf::make_m2_aggregation<cudf::groupby_aggregation>()));
    requests.push_back(make_req(1, cudf::make_variance_aggregation<cudf::groupby_aggregation>(0)));
    requests.push_back(make_req(1, cudf::make_std_aggregation<cudf::groupby_aggregation>(0)));
    requests.push_back(make_req(1, cudf::make_m2_aggregation<cudf::groupby_aggregation>()));
    if (!m2_first) { std::swap(requests[1], requests[2]); }
    cudf::groupby::streaming_groupby gb(KEY_COL, requests, DEFAULT_MAX_DISTINCT_KEYS);
    gb.aggregate(batch);
    // A snapshot followed by destructive finalization exercises both finalization paths.
    auto [keys, results] = gb.finalize();
    cudf::test::fixed_width_column_wrapper<int32_t> expected_keys{0, 1}, counts{2, 0};
    cudf::test::fixed_width_column_wrapper<double> m2{2, 0};
    cudf::test::fixed_width_column_wrapper<double> variance{{1, 0}, {true, false}};
    std::vector<cudf::column_view> expected{counts, m2, variance, variance, m2};
    if (!m2_first) { std::swap(expected[1], expected[2]); }
    check(keys, results, cudf::table_view{{expected_keys}}, expected);
    auto [released_keys, released_results] = std::move(gb).finalize_and_release();
    check(released_keys, released_results, cudf::table_view{{expected_keys}}, expected);
  }
}

TEST_F(StreamingGroupbyTest, TotallyOrderedNotSupported)
{
  std::vector<cudf::groupby::streaming_aggregation_request> reqs;
  reqs.push_back(make_req(
    1,
    cudf::make_min_aggregation<cudf::groupby_aggregation>(cudf::nan_semantics::TOTALLY_ORDERED)));
  EXPECT_THROW(cudf::groupby::streaming_groupby(KEY_COL, reqs, DEFAULT_MAX_DISTINCT_KEYS),
               std::invalid_argument);

  reqs.clear();
  reqs.push_back(make_req(
    1,
    cudf::make_max_aggregation<cudf::groupby_aggregation>(cudf::nan_semantics::TOTALLY_ORDERED)));
  EXPECT_THROW(cudf::groupby::streaming_groupby(KEY_COL, reqs, DEFAULT_MAX_DISTINCT_KEYS),
               std::invalid_argument);
}

struct DirectGroupbyTest : public cudf::test::BaseFixture {
  static constexpr cudf::size_type num_groups = 4;
  // This many rows over four groups raise the state to two partials per group.
  static constexpr cudf::size_type num_rows = 2'048;
  static constexpr auto default_type        = cudf::data_type{cudf::type_id::EMPTY};
  static constexpr auto int64_type          = cudf::data_type{cudf::type_id::INT64};

  // Groups 1 and 3 never receive a row.
  cudf::test::fixed_width_column_wrapper<cudf::size_type> small_ids{0, 2, -1};
  cudf::test::fixed_width_column_wrapper<int32_t> small_values{3, 3, 3};

  // COUNT_ALL, COUNT_VALID, SUM, MEAN, VARIANCE and STD of column 0. Only the counts can name an
  // output type.
  static std::vector<cudf::groupby::streaming_aggregation_request> make_requests(
    cudf::data_type count_all_type = default_type, cudf::data_type count_valid_type = default_type)
  {
    std::vector<cudf::groupby::streaming_aggregation_request> requests;
    requests.push_back(make_req(
      0, cudf::make_count_aggregation<cudf::groupby_aggregation>(cudf::null_policy::INCLUDE)));
    requests.push_back(make_req(
      0, cudf::make_count_aggregation<cudf::groupby_aggregation>(cudf::null_policy::EXCLUDE)));
    requests.push_back(make_req(0, cudf::make_sum_aggregation<cudf::groupby_aggregation>()));
    requests.push_back(make_req(0, cudf::make_mean_aggregation<cudf::groupby_aggregation>()));
    requests.push_back(make_req(0, cudf::make_variance_aggregation<cudf::groupby_aggregation>()));
    requests.push_back(make_req(0, cudf::make_std_aggregation<cudf::groupby_aggregation>()));
    requests[0].output_type = count_all_type;
    requests[1].output_type = count_valid_type;
    return requests;
  }

  // `num_rows` rows of group IDs and values, half of the IDs negative. The rows follow a leading
  // row of group 1 that `sliced_view` skips, so its columns have an offset.
  static std::unique_ptr<cudf::table> make_batch()
  {
    constexpr std::array<cudf::size_type, 4> id_cycle{
      0, 2, -2, std::numeric_limits<cudf::size_type>::min()};
    std::vector<cudf::size_type> ids(num_rows + 1, 1);
    std::vector<int32_t> values(num_rows + 1, 100);
    std::vector<bool> validity(num_rows + 1, true);
    for (cudf::size_type i = 0; i < num_rows; ++i) {
      ids[i + 1] = id_cycle[i % 4];
      // Half of the valid values of each group are 1 and half are 5.
      values[i + 1]   = (i / 8) % 2 == 0 ? 1 : 5;
      validity[i + 1] = i % 8 != 0;
    }
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(
      cudf::test::fixed_width_column_wrapper<cudf::size_type>(ids.begin(), ids.end()).release());
    columns.push_back(cudf::test::fixed_width_column_wrapper<int32_t>(
                        values.begin(), values.end(), validity.begin())
                        .release());
    return std::make_unique<cudf::table>(std::move(columns));
  }
  static cudf::table_view sliced_view(cudf::table_view batch)
  {
    return cudf::slice(batch, {1, num_rows + 1}).front();
  }
};

TEST_F(DirectGroupbyTest, InvalidArguments)
{
  EXPECT_THROW(cudf::groupby::direct_groupby(0, make_requests()), std::invalid_argument);
  EXPECT_THROW(
    cudf::groupby::direct_groupby(num_groups, make_requests(cudf::data_type{cudf::type_id::INT8})),
    cudf::data_type_error);
  auto sum_with_output_type           = make_requests();
  sum_with_output_type[2].output_type = int64_type;
  EXPECT_THROW(cudf::groupby::direct_groupby(num_groups, sum_with_output_type),
               cudf::data_type_error);

  // Two requests for the same count share one result, so they cannot differ in output type.
  auto conflicting_requests = make_requests(default_type, int64_type);
  conflicting_requests.push_back(make_req(
    0, cudf::make_count_aggregation<cudf::groupby_aggregation>(cudf::null_policy::EXCLUDE)));
  cudf::groupby::direct_groupby conflicting(num_groups, conflicting_requests);
  EXPECT_THROW(
    conflicting.aggregate(cudf::column_view{small_ids}, cudf::table_view{{small_values}}),
    std::invalid_argument);

  // The first non-empty batch decides whether the value types are supported.
  cudf::test::strings_column_wrapper strings{"a", "b", "c"};
  cudf::groupby::direct_groupby string_sum(
    num_groups, single_agg_req(0, cudf::make_sum_aggregation<cudf::groupby_aggregation>()));
  EXPECT_THROW(string_sum.aggregate(cudf::column_view{small_ids}, cudf::table_view{{strings}}),
               std::invalid_argument);
  cudf::groupby::direct_groupby string_mean(
    num_groups, single_agg_req(0, cudf::make_mean_aggregation<cudf::groupby_aggregation>()));
  EXPECT_THROW(string_mean.aggregate(cudf::column_view{small_ids}, cudf::table_view{{strings}}),
               cudf::logic_error);

  cudf::test::fixed_width_column_wrapper<int32_t> two_values{1, 1};
  cudf::groupby::direct_groupby direct(num_groups, make_requests());
  EXPECT_THROW(direct.aggregate(cudf::column_view{small_ids}, cudf::table_view{{two_values}}),
               std::invalid_argument);

  // An empty batch leaves nothing to finalize.
  cudf::test::fixed_width_column_wrapper<cudf::size_type> no_ids{};
  cudf::test::fixed_width_column_wrapper<int32_t> no_values{};
  direct.aggregate(cudf::column_view{no_ids}, cudf::table_view{{no_values}});
  EXPECT_THROW(static_cast<void>(direct.finalize()), cudf::logic_error);

  auto const moved_to = std::move(direct);
  EXPECT_THROW(direct.aggregate(cudf::column_view{small_ids}, cudf::table_view{{small_values}}),
               cudf::logic_error);
  EXPECT_THROW(static_cast<void>(direct.finalize()), cudf::logic_error);
}

TEST_F(DirectGroupbyTest, ColumnsSharingOneView)
{
  // Requests on two columns stay independent when both columns are one view in the first batch.
  std::vector<cudf::groupby::streaming_aggregation_request> requests;
  requests.push_back(make_req(
    0, cudf::make_count_aggregation<cudf::groupby_aggregation>(cudf::null_policy::EXCLUDE)));
  requests.push_back(make_req(
    1, cudf::make_count_aggregation<cudf::groupby_aggregation>(cudf::null_policy::EXCLUDE)));
  requests[0].output_type = int64_type;
  cudf::groupby::direct_groupby direct(num_groups, requests);
  direct.aggregate(cudf::column_view{small_ids}, cudf::table_view{{small_values, small_values}});
  cudf::test::fixed_width_column_wrapper<int32_t> other_values{{1, 1, 1}, {true, false, true}};
  direct.aggregate(cudf::column_view{small_ids}, cudf::table_view{{small_values, other_values}});
  auto const results = direct.finalize();
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(cudf::test::fixed_width_column_wrapper<int64_t>({2, 0, 2, 0}),
                                 *results[0].results[0]);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(
    cudf::test::fixed_width_column_wrapper<cudf::size_type>({2, 0, 1, 0}), *results[1].results[0]);
}

TEST_F(DirectGroupbyTest, NegativeIdsAndEmptyGroups)
{
  auto harness      = cudf::test::memory_resource_test_harness{};
  auto const stream = cudf::get_default_stream();
  cudf::groupby::direct_groupby direct(num_groups, make_requests(), harness.output_mr());
  direct.aggregate(cudf::column_view{small_ids}, cudf::table_view{{small_values}});

  // Unless skipped, the -2 rows in a block of the second partial land in group 2 of the first
  // partial.
  auto const full_batch = make_batch();
  auto const batch      = sliced_view(full_batch->view());
  {
    auto const current_scope = harness.fail_on_current_device_resource_use();
    direct.aggregate(batch.column(0), batch.select({1}), stream, harness.resources());
    harness.synchronize(stream);
  }
  harness.expect_output_allocations_live(stream);
  harness.expect_temporary_allocation_activity(stream);
  harness.expect_temporary_allocations_released(stream);

  auto const results = direct.finalize();
  cudf::test::fixed_width_column_wrapper<cudf::size_type> count_all{513, 0, 513, 0};
  cudf::test::fixed_width_column_wrapper<cudf::size_type> count_valid{257, 0, 513, 0};
  cudf::test::fixed_width_column_wrapper<int64_t> sum{{771, 0, 1'539, 0},
                                                      {true, false, true, false}};
  cudf::test::fixed_width_column_wrapper<double> mean{{3., 0., 3., 0.}, {true, false, true, false}};
  cudf::test::fixed_width_column_wrapper<double> variance{{4., 0., 4., 0.},
                                                          {true, false, true, false}};
  cudf::test::fixed_width_column_wrapper<double> std_dev{{2., 0., 2., 0.},
                                                         {true, false, true, false}};
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(count_all, *results[0].results[0]);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(count_valid, *results[1].results[0]);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(sum, *results[2].results[0]);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(mean, *results[3].results[0]);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(variance, *results[4].results[0]);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(std_dev, *results[5].results[0]);

  // finalize() leaves the state unchanged, so a second call returns the same results.
  auto const repeated_results = direct.finalize();
  for (std::size_t i = 0; i < results.size(); ++i) {
    SCOPED_TRACE(::testing::Message() << "request=" << i);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results[i].results[0], *repeated_results[i].results[0]);
  }
}

TEST_F(DirectGroupbyTest, CountOutputTypes)
{
  auto const full_batch = make_batch();
  auto const batch      = sliced_view(full_batch->view());
  auto const aggregate  = [&](cudf::data_type count_all_type, cudf::data_type count_valid_type) {
    cudf::groupby::direct_groupby direct(num_groups,
                                         make_requests(count_all_type, count_valid_type));
    direct.aggregate(cudf::column_view{small_ids}, cudf::table_view{{small_values}});
    direct.aggregate(batch.column(0), batch.select({1}));
    return direct.finalize();
  };
  auto const results = aggregate(default_type, default_type);

  // An INT64 count changes its own type and nothing else, also when only one count has it.
  for (auto const count_valid_type : {int64_type, cudf::data_type{cudf::type_id::INT32}}) {
    auto const results_int64 = aggregate(int64_type, count_valid_type);
    for (std::size_t i = 0; i < results.size(); ++i) {
      SCOPED_TRACE(::testing::Message() << "count_valid_int64=" << (count_valid_type == int64_type)
                                        << ", request=" << i);
      auto const& expected = *results[i].results[0];
      auto const& result   = *results_int64[i].results[0];
      if (i == 0 || (i == 1 && count_valid_type == int64_type)) {
        CUDF_TEST_EXPECT_COLUMNS_EQUAL(*cudf::cast(expected, int64_type), result);
      } else {
        CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(expected, result);
      }
    }
  }
}

TEST_F(DirectGroupbyTest, CountAboveInt32)
{
  // Group 0 receives more rows than an INT32 count holds.
  constexpr cudf::size_type batch_rows = 1 << 24;
  constexpr int64_t num_batches        = 129;
  auto const zero_ids =
    cudf::make_column_from_scalar(cudf::numeric_scalar<cudf::size_type>{0}, batch_rows);
  auto const ones = cudf::make_column_from_scalar(cudf::numeric_scalar<int32_t>{1}, batch_rows);
  cudf::groupby::direct_groupby direct(num_groups, make_requests(int64_type, int64_type));
  for (int64_t i = 0; i < num_batches; ++i) {
    direct.aggregate(zero_ids->view(), cudf::table_view{{ones->view()}});
  }
  auto const results = direct.finalize();
  cudf::test::fixed_width_column_wrapper<int64_t> large_count{
    num_batches * batch_rows, int64_t{0}, int64_t{0}, int64_t{0}};
  cudf::test::fixed_width_column_wrapper<double> ones_mean{{1., 0., 0., 0.},
                                                           {true, false, false, false}};
  cudf::test::fixed_width_column_wrapper<double> ones_spread{{0., 0., 0., 0.},
                                                             {true, false, false, false}};
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(large_count, *results[0].results[0]);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(large_count, *results[1].results[0]);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(ones_mean, *results[3].results[0]);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(ones_spread, *results[4].results[0]);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(ones_spread, *results[5].results[0]);
}

TEST_F(DirectGroupbyTest, AllocationFailures)
{
  // Number of allocations that succeed before one fails; negative when none fails.
  int allocations_before_failure = -1;
  rmm::mr::cuda_memory_resource upstream;
  rmm::mr::callback_memory_resource mr{
    [&](cuda::stream_ref stream, std::size_t bytes, std::size_t alignment, void*) -> void* {
      if (allocations_before_failure >= 0 && allocations_before_failure-- == 0) {
        throw rmm::bad_alloc{"Injected direct groupby allocation failure"};
      }
      return upstream.allocate(stream, bytes, alignment);
    },
    [&](cuda::stream_ref stream, void* ptr, std::size_t bytes, std::size_t alignment, void*) {
      upstream.deallocate(stream, ptr, bytes, alignment);
    }};
  auto const ids =
    cudf::make_column_from_scalar(cudf::numeric_scalar<cudf::size_type>{1}, num_rows);
  auto const values  = cudf::make_column_from_scalar(cudf::numeric_scalar<int32_t>{1}, num_rows);
  auto const doubles = cudf::make_column_from_scalar(cudf::numeric_scalar<double>{1}, num_rows);
  auto const small_batch = cudf::table_view{{small_values}};
  cudf::test::fixed_width_column_wrapper<int64_t> small_sums{{3, 0, 3, 0},
                                                             {true, false, true, false}};

  // The first allocation holds the aggregation kinds and the second belongs to the aggregate
  // state. Nothing has changed when either fails, so the object accepts another first batch, even
  // one with a different value type.
  for (int const successful_allocations : {0, 1}) {
    SCOPED_TRACE(::testing::Message() << "successful_allocations=" << successful_allocations);
    cudf::groupby::direct_groupby direct(
      num_groups, single_agg_req(0, cudf::make_sum_aggregation<cudf::groupby_aggregation>()), mr);
    allocations_before_failure = successful_allocations;
    EXPECT_THROW(direct.aggregate(ids->view(), cudf::table_view{{doubles->view()}}),
                 rmm::bad_alloc);
    EXPECT_THROW(static_cast<void>(direct.finalize()), cudf::logic_error);
    direct.aggregate(cudf::column_view{small_ids}, small_batch);

    // A failed read leaves the state readable.
    allocations_before_failure = 0;
    EXPECT_THROW(static_cast<void>(direct.finalize(cudf::get_default_stream(), mr)),
                 rmm::bad_alloc);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(small_sums, *direct.finalize()[0].results[0]);

    // A failure while the state grows to a second partial per group ends aggregation, and the
    // results accumulated before it stay readable.
    allocations_before_failure = 0;
    EXPECT_THROW(direct.aggregate(ids->view(), cudf::table_view{{values->view()}}), rmm::bad_alloc);
    EXPECT_THROW(direct.aggregate(cudf::column_view{small_ids}, small_batch), cudf::logic_error);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(small_sums, *direct.finalize()[0].results[0]);
  }
}
