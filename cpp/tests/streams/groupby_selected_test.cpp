/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/testing_main.hpp>
#include <cudf_test/type_lists.hpp>

#include <cudf/aggregation.hpp>
#include <cudf/groupby.hpp>
#include <cudf/selection.hpp>

#include <span>
#include <vector>

using K = int32_t;  // Key type.

template <typename V>
struct groupby_selected_stream_test : public cudf::test::BaseFixture {
  void test_selected_aggregate()
  {
    cudf::test::fixed_width_column_wrapper<K> keys{1, 2, 1};
    cudf::test::fixed_width_column_wrapper<V> vals{0, 1, 2};

    auto src               = cudf::table_view{{keys, vals}};
    auto maps              = std::vector<cudf::row_map_view>{cudf::row_map_view{}};
    auto const rows        = cudf::selection_view{3, std::span<cudf::row_map_view const>{maps}, {}};
    auto const bindings    = std::vector<cudf::column_binding>{{0, 0}, {0, 1}};
    auto const selected    = cudf::selected_table_view{std::span<cudf::table_view const>{&src, 1},
                                                    std::span<cudf::column_binding const>{bindings},
                                                    rows};
    auto const key_indices = std::vector<cudf::size_type>{0};

    auto request   = cudf::groupby::selected_aggregation_request{};
    request.column = 1;
    request.aggregations.push_back(cudf::make_count_aggregation<cudf::groupby_aggregation>());
    request.aggregations.push_back(
      cudf::make_count_aggregation<cudf::groupby_aggregation>(cudf::null_policy::INCLUDE));
    auto requests = std::vector<cudf::groupby::selected_aggregation_request>{};
    requests.push_back(std::move(request));
    cudf::groupby::groupby::aggregate_selected(
      selected,
      cudf::host_span<cudf::size_type const>{key_indices.data(), key_indices.size()},
      std::span<cudf::groupby::selected_aggregation_request const>{requests.data(),
                                                                   requests.size()},
      cudf::null_policy::INCLUDE,
      cudf::test::get_default_stream());
    // No need to verify results, for stream test.
  }
};

TYPED_TEST_SUITE(groupby_selected_stream_test, cudf::test::FixedWidthTypes);

TYPED_TEST(groupby_selected_stream_test, test_aggregate_selected)
{
  this->test_selected_aggregate();
}

CUDF_TEST_PROGRAM_MAIN()
