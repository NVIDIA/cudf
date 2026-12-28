/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/memory_resource_utilities.hpp>

#include <cudf/aggregation/host_udf.hpp>
#include <cudf/column/column_device_view.cuh>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/groupby.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <rmm/exec_policy.hpp>

#include <cuda/buffer>
#include <cuda/iterator>
#include <cuda/memory_resource>
#include <cuda/std/concepts>
#include <cuda/std/limits>
#include <cuda/std/tuple>
#include <thrust/transform.h>

using doubles_col = cudf::test::fixed_width_column_wrapper<double>;
using int32s_col  = cudf::test::fixed_width_column_wrapper<int32_t>;

namespace {
/**
 * @brief A host-based UDF implementation for groupby.
 *
 * For each group of values, the aggregation computes
 * `(group_idx + 1) * group_sum_of_squares - group_max * group_sum`.
 */
struct host_udf_groupby_example : cudf::groupby_host_udf {
  host_udf_groupby_example() = default;

  [[nodiscard]] std::unique_ptr<cudf::column> get_empty_output(
    cuda::stream_ref, cudf::memory_resources) const override
  {
    return cudf::make_empty_column(
      cudf::data_type{cudf::type_to_id<typename groupby_fn::OutputType>()});
  }

  [[nodiscard]] std::unique_ptr<cudf::column> operator()(cuda::stream_ref stream,
                                                         cudf::memory_resources mr) const override
  {
    auto const values = get_grouped_values();
    return cudf::type_dispatcher(values.type(), groupby_fn{*this}, stream, mr);
  }

  [[nodiscard]] bool is_equal(host_udf_base const& other) const override
  {
    // Just check if the other object is also instance of this class.
    return dynamic_cast<host_udf_groupby_example const*>(&other) != nullptr;
  }

  [[nodiscard]] std::unique_ptr<host_udf_base> clone() const override
  {
    return std::make_unique<host_udf_groupby_example>();
  }

  struct groupby_fn {
    // Store pointer to the parent class so we can call its functions.
    host_udf_groupby_example const& parent;

    // For simplicity, this example only accepts a single type input and output.
    using InputType  = double;
    using OutputType = double;

    template <typename T, typename... Args>
      requires(not cuda::std::same_as<InputType, T>)
    std::unique_ptr<cudf::column> operator()(Args...) const
    {
      CUDF_FAIL("Unsupported input type.");
    }

    template <cuda::std::same_as<InputType> T>
    std::unique_ptr<cudf::column> operator()(cuda::stream_ref stream,
                                             cudf::memory_resources mr) const
    {
      auto const values = parent.get_grouped_values();
      if (values.size() == 0) { return parent.get_empty_output(stream, mr); }

      auto const offsets = parent.get_group_offsets();
      CUDF_EXPECTS(offsets.size() > 0, "Invalid offsets.");
      auto const num_groups    = static_cast<int>(offsets.size()) - 1;
      auto const group_indices = parent.get_group_labels();
      auto const group_max =
        parent.compute_aggregation(cudf::make_max_aggregation<cudf::groupby_aggregation>());
      auto const group_sum =
        parent.compute_aggregation(cudf::make_sum_aggregation<cudf::groupby_aggregation>());

      auto const values_dv_ptr =
        cudf::column_device_view::create(values, stream, mr.as_temporary());
      auto const output = cudf::make_numeric_column(cudf::data_type{cudf::type_to_id<OutputType>()},
                                                    num_groups,
                                                    cudf::mask_state::UNALLOCATED,
                                                    stream,
                                                    mr.as_temporary());

      // Store row index if it is valid, otherwise store a negative value denoting a null row.
      cuda::device_buffer<cudf::size_type> valid_idx(
        stream, mr.get_temporary_mr(), num_groups, cuda::no_init);

      thrust::transform(
        rmm::exec_policy_nosync(stream, mr.get_temporary_mr()),
        cuda::counting_iterator<cudf::size_type>{0},
        cuda::counting_iterator{num_groups},
        cuda::make_zip_iterator(output->mutable_view().begin<OutputType>(), valid_idx.begin()),
        transform_fn{*values_dv_ptr,
                     offsets,
                     group_indices,
                     group_max.begin<InputType>(),
                     group_sum.begin<InputType>()});

      auto const valid_idx_cv =
        cudf::column_view{cudf::device_span<cudf::size_type const>{valid_idx}};
      return std::move(cudf::gather(cudf::table_view{{output->view()}},
                                    valid_idx_cv,
                                    cudf::out_of_bounds_policy::NULLIFY,
                                    stream,
                                    mr)
                         ->release()
                         .front());
    }

    struct transform_fn {
      cudf::column_device_view values;
      cudf::device_span<cudf::size_type const> offsets;
      cudf::device_span<cudf::size_type const> group_indices;
      InputType const* group_max;
      InputType const* group_sum;

      cuda::std::tuple<OutputType, cudf::size_type> __device__ operator()(cudf::size_type idx) const
      {
        auto const start = offsets[idx];
        auto const end   = offsets[idx + 1];

        auto constexpr invalid_idx = cuda::std::numeric_limits<cudf::size_type>::lowest();
        if (start == end) { return {OutputType{0}, invalid_idx}; }

        auto sum_sqr = OutputType{0};
        bool has_valid{false};
        for (auto i = start; i < end; ++i) {
          if (values.is_null(i)) { continue; }
          has_valid      = true;
          auto const val = static_cast<OutputType>(values.element<InputType>(i));
          sum_sqr += val * val;
        }

        if (!has_valid) { return {OutputType{0}, invalid_idx}; }
        return {static_cast<OutputType>(group_indices[start] + 1) * sum_sqr -
                  static_cast<OutputType>(group_max[idx]) * static_cast<OutputType>(group_sum[idx]),
                idx};
      }
    };
  };
};

struct resource_checking_groupby_udf : host_udf_groupby_example {
  resource_checking_groupby_udf(cudf::test::memory_resource_test_harness& harness,
                                int& empty_calls,
                                int& aggregate_calls)
    : harness(harness), empty_calls(empty_calls), aggregate_calls(aggregate_calls)
  {
  }

  std::unique_ptr<cudf::column> get_empty_output(cuda::stream_ref stream,
                                                 cudf::memory_resources mr) const override
  {
    ++empty_calls;
    expect_resources(mr);
    return host_udf_groupby_example::get_empty_output(stream, mr);
  }

  std::unique_ptr<cudf::column> operator()(cuda::stream_ref stream,
                                           cudf::memory_resources mr) const override
  {
    ++aggregate_calls;
    expect_resources(mr);
    return host_udf_groupby_example::operator()(stream, mr);
  }

  std::unique_ptr<host_udf_base> clone() const override
  {
    return std::make_unique<resource_checking_groupby_udf>(harness, empty_calls, aggregate_calls);
  }

  void expect_resources(cudf::memory_resources mr) const
  {
    EXPECT_TRUE(mr.get_output_mr() == cuda::mr::device_resource_ref{harness.output_mr()});
    EXPECT_TRUE(mr.get_temporary_mr() == cuda::mr::device_resource_ref{harness.temporary_mr()});
  }

  cudf::test::memory_resource_test_harness& harness;
  int& empty_calls;
  int& aggregate_calls;
};

}  // namespace

struct HostUDFGroupbyExampleTest : cudf::test::BaseFixture {};

struct HostUDFGroupbyResourcesTest : cudf::test::BaseFixture {
  void test_resources(bool empty)
  {
    auto harness        = cudf::test::memory_resource_test_harness{};
    auto const keys     = empty ? int32s_col{} : int32s_col{0, 0};
    auto const vals     = empty ? doubles_col{} : doubles_col{1.0, 2.0};
    int empty_calls     = 0;
    int aggregate_calls = 0;
    cudf::test::expect_api_uses_memory_resources(
      harness,
      [&](cudf::memory_resources mr) {
        cudf::groupby::groupby gb(cudf::table_view{{keys}});
        auto udf =
          std::make_unique<resource_checking_groupby_udf>(harness, empty_calls, aggregate_calls);
        std::vector<cudf::groupby::aggregation_request> requests(1);
        requests[0].values = vals;
        requests[0].aggregations.push_back(
          cudf::make_host_udf_aggregation<cudf::groupby_aggregation>(std::move(udf)));
        return gb.aggregate(requests, cudf::test::get_default_stream(), mr);
      },
      [](auto const& result) {
        return result.first->alloc_size() + result.second[0].results[0]->alloc_size();
      },
      [&](auto const& result) {
        auto const expected_keys = empty ? int32s_col{} : int32s_col{0};
        auto const expected      = empty ? doubles_col{} : doubles_col{{-1.0}, {true}};
        CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected_keys, result.first->view().column(0));
        CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, *result.second[0].results[0]);
      },
      {cudf::test::output_allocation_expectation::AT_LEAST_LIVE,
       empty ? cudf::test::temporary_allocation_expectation::NONE
             : cudf::test::temporary_allocation_expectation::SOME});
    EXPECT_EQ(empty_calls, empty ? 1 : 0);
    EXPECT_EQ(aggregate_calls, empty ? 0 : 1);
  }
};

TEST_F(HostUDFGroupbyResourcesTest, Aggregate) { test_resources(false); }

TEST_F(HostUDFGroupbyResourcesTest, EmptyAggregate) { test_resources(true); }

TEST_F(HostUDFGroupbyExampleTest, SimpleInput)
{
  double constexpr null = 0.0;
  auto const keys       = int32s_col{0, 1, 2, 0, 1, 2, 0, 1, 2, 0};
  auto const vals       = doubles_col{{0.0, null, 2.0, 3.0, null, 5.0, null, null, 8.0, 9.0},
                                      {true, false, true, true, false, true, false, false, true, true}};
  auto agg              = cudf::make_host_udf_aggregation<cudf::groupby_aggregation>(
    std::make_unique<host_udf_groupby_example>());

  std::vector<cudf::groupby::aggregation_request> requests;
  requests.emplace_back();
  requests[0].values = vals;
  requests[0].aggregations.push_back(std::move(agg));
  cudf::groupby::groupby gb_obj(
    cudf::table_view({keys}), cudf::null_policy::INCLUDE, cudf::sorted::NO, {}, {});

  auto const grp_result = gb_obj.aggregate(requests, cudf::test::get_default_stream());
  auto const& result    = grp_result.second[0].results[0];

  // Output type of groupby is double.
  // Values grouped by keys: [ {0, 3, null, 9}, {null, null, null}, {2, 5, 8} ]
  // Group sum_sqr: [ 90, null, 93 ]
  // Group max: [ 9, null, 8 ]
  // Group sum: [ 12, null, 15 ]
  // The UDF includes the group index in its result, and group order is unspecified.
  auto const [group_keys, key_validity] =
    cudf::test::to_host<int32_t>(grp_result.first->view().column(0));
  std::vector<double> expected_values;
  std::vector<bool> expected_validity;
  for (std::size_t group = 0; group < group_keys.size(); ++group) {
    auto const key = group_keys[group];
    expected_values.push_back(key == 0   ? (group + 1) * 90.0 - 9.0 * 12.0
                              : key == 2 ? (group + 1) * 93.0 - 8.0 * 15.0
                                         : null);
    expected_validity.push_back(key != 1);
  }
  auto const expected =
    doubles_col{expected_values.begin(), expected_values.end(), expected_validity.begin()};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, *result);
}

TEST_F(HostUDFGroupbyExampleTest, EmptyInput)
{
  auto const keys = int32s_col{};
  auto const vals = doubles_col{};
  auto agg        = cudf::make_host_udf_aggregation<cudf::groupby_aggregation>(
    std::make_unique<host_udf_groupby_example>());

  std::vector<cudf::groupby::aggregation_request> requests;
  requests.emplace_back();
  requests[0].values = vals;
  requests[0].aggregations.push_back(std::move(agg));
  cudf::groupby::groupby gb_obj(
    cudf::table_view({keys}), cudf::null_policy::INCLUDE, cudf::sorted::NO, {}, {});

  auto const grp_result = gb_obj.aggregate(requests, cudf::test::get_default_stream());
  auto const& result    = grp_result.second[0].results[0];
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(vals, *result);
}
