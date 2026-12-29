/*
 * SPDX-FileCopyrightText: Copyright (c) 2020-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "groupby_test_util.hpp"

#include <cudf_test/column_utilities.hpp>
#include <cudf_test/cudf_gtest.hpp>
#include <cudf_test/default_stream.hpp>
#include <cudf_test/table_utilities.hpp>

#include <cudf/column/column_view.hpp>
#include <cudf/copying.hpp>
#include <cudf/dictionary/dictionary_column_view.hpp>
#include <cudf/filling.hpp>
#include <cudf/groupby.hpp>
#include <cudf/sorting.hpp>
#include <cudf/table/table.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/traits.hpp>

void test_single_agg(cudf::column_view const& keys,
                     cudf::column_view const& values,
                     cudf::column_view const& expect_keys,
                     cudf::column_view const& expect_vals,
                     std::unique_ptr<cudf::groupby_aggregation>&& agg,
                     cudf::null_policy include_null_keys,
                     cudf::sorted keys_are_sorted,
                     std::vector<cudf::order> const& column_order,
                     std::vector<cudf::null_order> const& null_precedence,
                     cudf::sorted reference_keys_are_sorted,
                     test_streaming use_streaming,
                     std::source_location const& location)
{
  SCOPED_TRACE("Original failure location: " + std::string{location.file_name()} + ":" +
               std::to_string(location.line()));

  auto const [sorted_expect_keys, sorted_expect_vals] = [&]() {
    if (reference_keys_are_sorted == cudf::sorted::NO) {
      auto const sort_expect_order =
        cudf::sorted_order(cudf::table_view{{expect_keys}}, column_order, null_precedence);
      auto sorted_expect_keys = cudf::gather(cudf::table_view{{expect_keys}}, *sort_expect_order);
      auto sorted_expect_vals = cudf::gather(cudf::table_view{{expect_vals}}, *sort_expect_order);
      return std::make_pair(std::move(sorted_expect_keys), std::move(sorted_expect_vals));
    } else {
      auto sorted_expect_keys = std::make_unique<cudf::table>(cudf::table_view{{expect_keys}});
      auto sorted_expect_vals = std::make_unique<cudf::table>(cudf::table_view{{expect_vals}});
      return std::make_pair(std::move(sorted_expect_keys), std::move(sorted_expect_vals));
    }
  }();

  // --- Standard groupby path ---
  {
    std::vector<cudf::groupby::aggregation_request> requests;
    requests.emplace_back();
    requests[0].values = values;

    requests[0].aggregations.push_back(std::unique_ptr<cudf::groupby_aggregation>{
      dynamic_cast<cudf::groupby_aggregation*>(agg->clone().release())});

    // since the default behavior of cudf::groupby(...) for an empty null_precedence vector is
    // null_order::AFTER whereas for cudf::sorted_order(...) it's null_order::BEFORE
    auto const precedence = null_precedence.empty()
                              ? std::vector<cudf::null_order>(1, cudf::null_order::BEFORE)
                              : null_precedence;

    cudf::groupby::groupby gb_obj(
      cudf::table_view({keys}), include_null_keys, keys_are_sorted, column_order, precedence);

    auto result = gb_obj.aggregate(requests, cudf::test::get_default_stream());

    // Group order is unspecified. Some aggregations, like multiple quantiles, produce a contiguous
    // block of values for each key, so sort the values by their repeated keys.
    auto const result_keys = result.first->view();
    auto const result_vals = result.second[0].results[0]->view();
    auto const per_key =
      result_keys.num_rows() == 0 ? 1 : result_vals.size() / result_keys.num_rows();
    auto const repeated_keys = cudf::repeat(result_keys, per_key);
    auto const sorted_vals   = cudf::stable_sort_by_key(
      cudf::table_view{{result_vals}}, repeated_keys->view(), column_order, precedence);
    auto const sorted_keys = cudf::sort(result_keys, column_order, precedence);

    CUDF_TEST_EXPECT_TABLES_EQUAL(*sorted_expect_keys, *sorted_keys);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(sorted_expect_vals->get_column(0),
                                        sorted_vals->get_column(0));
  }

  // --- Streaming groupby path (single-batch, validates against same expected output) ---
  // Skip streaming for: empty input (finalize throws), unsupported aggregations, or pre-sorted
  // keys (streaming doesn't support sorted mode).
  auto const values_type = cudf::is_dictionary(values.type())
                             ? cudf::dictionary_column_view(values).keys().type()
                             : values.type();
  auto const skip_streaming =
    keys.size() == 0 || expect_keys.size() == 0 ||
    !cudf::groupby::is_streaming_groupby_supported(values_type, agg->kind) ||
    keys_are_sorted == cudf::sorted::YES;

  if (use_streaming == test_streaming::YES && !skip_streaming) {
    SCOPED_TRACE("streaming groupby path");

    cudf::table_view data{{keys, values}};
    std::vector<cudf::size_type> key_indices{0};

    cudf::groupby::streaming_aggregation_request sreq;
    sreq.column_index = 1;
    sreq.aggregation  = std::unique_ptr<cudf::groupby_aggregation>{
      dynamic_cast<cudf::groupby_aggregation*>(agg->clone().release())};

    std::vector<cudf::groupby::streaming_aggregation_request> sreqs;
    sreqs.push_back(std::move(sreq));

    auto const max_distinct_keys = std::max(keys.size(), cudf::size_type{64});
    cudf::groupby::streaming_groupby sgb(key_indices, sreqs, max_distinct_keys, include_null_keys);
    sgb.aggregate(data, cudf::test::get_default_stream());
    auto [skeys, sresults] = sgb.finalize(cudf::test::get_default_stream());

    auto const precedence = null_precedence.empty()
                              ? std::vector<cudf::null_order>(1, cudf::null_order::BEFORE)
                              : null_precedence;

    auto const sort_order  = cudf::sorted_order(skeys->view(), column_order, precedence);
    auto const sorted_keys = cudf::gather(skeys->view(), *sort_order);
    auto const sorted_vals =
      cudf::gather(cudf::table_view({sresults[0].results[0]->view()}), *sort_order);

    CUDF_TEST_EXPECT_TABLES_EQUAL(*sorted_expect_keys, *sorted_keys);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(sorted_expect_vals->get_column(0),
                                        sorted_vals->get_column(0));
  }
}

void test_sum_agg(cudf::column_view const& keys,
                  cudf::column_view const& values,
                  cudf::column_view const& expected_keys,
                  cudf::column_view const& expected_values,
                  std::source_location const& location)
{
  test_single_agg(keys,
                  values,
                  expected_keys,
                  expected_values,
                  cudf::make_sum_aggregation<cudf::groupby_aggregation>(),
                  cudf::null_policy::INCLUDE,
                  cudf::sorted::NO,
                  {},
                  {},
                  cudf::sorted::NO,
                  test_streaming::YES,
                  location);
}

void test_single_scan(cudf::column_view const& keys,
                      cudf::column_view const& values,
                      cudf::column_view const& expect_keys,
                      cudf::column_view const& expect_vals,
                      std::unique_ptr<cudf::groupby_scan_aggregation>&& agg,
                      cudf::null_policy include_null_keys,
                      cudf::sorted keys_are_sorted,
                      std::vector<cudf::order> const& column_order,
                      std::vector<cudf::null_order> const& null_precedence,
                      std::source_location const& location)
{
  SCOPED_TRACE("Original failure location: " + std::string{location.file_name()} + ":" +
               std::to_string(location.line()));

  std::vector<cudf::groupby::scan_request> requests;
  requests.emplace_back();
  requests[0].values = values;
  requests[0].aggregations.push_back(std::move(agg));

  cudf::groupby::groupby gb_obj(
    cudf::table_view({keys}), include_null_keys, keys_are_sorted, column_order, null_precedence);

  auto result = gb_obj.scan(requests);

  if (keys_are_sorted == cudf::sorted::YES) {
    CUDF_TEST_EXPECT_TABLES_EQUAL(cudf::table_view({expect_keys}), result.first->view());
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(expect_vals, *result.second[0].results[0]);
  } else {
    // Group order is unspecified; preserve each group's row order when normalizing it.
    auto const actual_order   = cudf::stable_sorted_order(result.first->view());
    auto const expected_order = cudf::stable_sorted_order(cudf::table_view{{expect_keys}});
    auto const actual_keys    = cudf::gather(result.first->view(), *actual_order);
    auto const actual_values =
      cudf::gather(cudf::table_view{{result.second[0].results[0]->view()}}, *actual_order);
    auto const expected_keys   = cudf::gather(cudf::table_view{{expect_keys}}, *expected_order);
    auto const expected_values = cudf::gather(cudf::table_view{{expect_vals}}, *expected_order);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*expected_keys, *actual_keys);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(expected_values->get_column(0),
                                        actual_values->get_column(0));
  }
}
