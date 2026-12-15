/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf/aggregation/host_udf.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/detail/aggregation/aggregation.hpp>
#include <cudf/detail/nvtx/ranges.hpp>
#include <cudf/reduction.hpp>
#include <cudf/reduction/detail/segmented_reduction_functions.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/type_checks.hpp>

#include <cuda/stream>

namespace cudf {
namespace reduction {
namespace detail {
namespace {

struct segmented_reduce_dispatch_functor {
  column_view const& col;
  device_span<size_type const> offsets;
  data_type output_dtype;
  null_policy null_handling;
  std::optional<std::reference_wrapper<scalar const>> init;
  cuda::stream_ref stream;
  cudf::memory_resources mr;

  segmented_reduce_dispatch_functor(column_view const& segmented_values,
                                    device_span<size_type const> offsets,
                                    data_type output_dtype,
                                    null_policy null_handling,
                                    std::optional<std::reference_wrapper<scalar const>> init,
                                    cuda::stream_ref stream,
                                    cudf::memory_resources mr)
    : col(segmented_values),
      offsets(offsets),
      output_dtype(output_dtype),
      null_handling(null_handling),
      init(init),
      stream(stream),
      mr(std::move(mr))
  {
  }

  segmented_reduce_dispatch_functor(column_view const& segmented_values,
                                    device_span<size_type const> offsets,
                                    data_type output_dtype,
                                    null_policy null_handling,
                                    cuda::stream_ref stream,
                                    cudf::memory_resources mr)
    : segmented_reduce_dispatch_functor(
        segmented_values, offsets, output_dtype, null_handling, std::nullopt, stream, mr)
  {
  }

  template <segmented_reduce_aggregation::Kind k>
  std::unique_ptr<column> operator()(segmented_reduce_aggregation const& agg)
  {
    if constexpr (segmented_reduces_any<k>) {
      return algebraic_segmented_reduce<k>(
        col, offsets, output_dtype, null_handling, init, agg, stream, mr);
    } else if constexpr (k == segmented_reduce_aggregation::NUNIQUE) {
      return segmented_nunique(col, offsets, null_handling, stream, mr);
    } else if constexpr (k == aggregation::HOST_UDF) {
      auto const& udf_base_ptr =
        dynamic_cast<cudf::detail::host_udf_aggregation const&>(agg).udf_ptr;
      auto const udf_ptr = dynamic_cast<segmented_reduce_host_udf const*>(udf_base_ptr.get());
      CUDF_EXPECTS(udf_ptr != nullptr, "Invalid HOST_UDF instance for segmented reduction.");
      return (*udf_ptr)(col, offsets, output_dtype, null_handling, init, stream, mr);
    } else {
      CUDF_FAIL("Unsupported aggregation type.");
    }
  }
};

struct segmented_reduction_supports_init {
  template <cudf::aggregation::Kind k>
  [[nodiscard]] constexpr bool operator()() const noexcept
  {
    return segmented_reduces_any_with_init<k> or k == aggregation::HOST_UDF;
  }
};

std::unique_ptr<column> segmented_reduce(column_view const& segmented_values,
                                         device_span<size_type const> offsets,
                                         segmented_reduce_aggregation const& agg,
                                         data_type output_dtype,
                                         null_policy null_handling,
                                         std::optional<std::reference_wrapper<scalar const>> init,
                                         cuda::stream_ref stream,
                                         cudf::memory_resources mr)
{
  CUDF_EXPECTS(!init.has_value() || cudf::have_same_types(segmented_values, init.value().get()),
               "column and initial value must be the same type",
               cudf::data_type_error);
  if (init.has_value() and
      not cudf::detail::aggregation_dispatcher(agg.kind, segmented_reduction_supports_init{})) {
    CUDF_FAIL("Initial value is not supported for this aggregation type");
  }

  if (segmented_values.is_empty() && offsets.empty()) {
    return cudf::make_empty_column(output_dtype);
  }

  CUDF_EXPECTS(offsets.size() > 0, "`offsets` should have at least 1 element.");

  return cudf::detail::aggregation_dispatcher(
    agg.kind,
    segmented_reduce_dispatch_functor{
      segmented_values, offsets, output_dtype, null_handling, init, stream, mr},
    agg);
}
}  // namespace
}  // namespace detail
}  // namespace reduction

std::unique_ptr<column> segmented_reduce(column_view const& segmented_values,
                                         device_span<size_type const> offsets,
                                         segmented_reduce_aggregation const& agg,
                                         data_type output_dtype,
                                         null_policy null_handling,
                                         cuda::stream_ref stream,
                                         cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  return reduction::detail::segmented_reduce(
    segmented_values, offsets, agg, output_dtype, null_handling, std::nullopt, stream, mr);
}

std::unique_ptr<column> segmented_reduce(column_view const& segmented_values,
                                         device_span<size_type const> offsets,
                                         segmented_reduce_aggregation const& agg,
                                         data_type output_dtype,
                                         null_policy null_handling,
                                         std::optional<std::reference_wrapper<scalar const>> init,
                                         cuda::stream_ref stream,
                                         cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  return reduction::detail::segmented_reduce(
    segmented_values, offsets, agg, output_dtype, null_handling, init, stream, mr);
}

}  // namespace cudf
