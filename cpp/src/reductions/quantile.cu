/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf/detail/copy.hpp>
#include <cudf/detail/quantiles.hpp>
#include <cudf/detail/sorting.hpp>
#include <cudf/detail/utilities/cuda.cuh>
#include <cudf/reduction/detail/reduction_functions.hpp>
#include <cudf/scalar/scalar_device_view.cuh>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/traits.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <cuda/std/type_traits>
#include <cuda/stream>

namespace cudf {
namespace reduction {
namespace detail {
namespace {

template <typename InputType, typename OutputType>
struct assign_scalar_fn {
  __device__ void operator()() const
  {
    d_output.set_value(static_cast<OutputType>(d_input.value()));
    d_output.set_valid(d_input.is_valid());
  }

  cudf::numeric_scalar_device_view<InputType> d_input;
  mutable cudf::numeric_scalar_device_view<OutputType> d_output;
};

template <typename InputType>
struct cast_numeric_scalar_fn {
  template <cudf::concepts::arithmetic ResultType>
  std::unique_ptr<scalar> operator()(numeric_scalar<InputType>* input,
                                     cuda::stream_ref stream,
                                     cudf::memory_resources mr) const
  {
    auto d_input  = cudf::get_scalar_device_view(*input);
    auto result   = std::make_unique<numeric_scalar<ResultType>>(ResultType{}, true, stream, mr);
    auto d_output = cudf::get_scalar_device_view(*result);
    cudf::detail::device_single_thread(assign_scalar_fn<InputType, ResultType>{d_input, d_output},
                                       stream);
    return result;
  }

  template <typename ResultType>
    requires(not cudf::concepts::arithmetic<ResultType>)
  std::unique_ptr<scalar> operator()(numeric_scalar<InputType>*,
                                     cuda::stream_ref,
                                     cudf::memory_resources) const
  {
    CUDF_FAIL("input data type is not convertible to output data type");
  }
};

}  // namespace

std::unique_ptr<cudf::scalar> quantile(column_view const& col,
                                       double quantile_value,
                                       cudf::interpolation interpolation,
                                       cudf::data_type const output_type,
                                       cuda::stream_ref stream,
                                       cudf::memory_resources mr)
{
  auto const temp_mr = mr.as_temporary();
  auto sorted_indices =
    cudf::detail::sorted_order(table_view{{col}}, {}, {null_order::AFTER}, stream, temp_mr);
  auto valid_sorted_indices =
    cudf::detail::split(*sorted_indices, {col.size() - col.null_count()}, stream)[0];
  // only perform an exact quantile calculation for output-type FLOAT64
  // @see cudf::quantile for more details on this parameter
  auto exact   = output_type.id() == cudf::type_id::FLOAT64;
  auto col_ptr = cudf::detail::quantile(
    col, {quantile_value}, interpolation, valid_sorted_indices, exact, stream, temp_mr);
  auto result = cudf::detail::get_element(*col_ptr, 0, stream, mr);
  if (result->type().id() == output_type.id()) { return result; }
  return cudf::type_dispatcher(output_type,
                               cast_numeric_scalar_fn<double>{},
                               static_cast<numeric_scalar<double>*>(result.get()),
                               stream,
                               mr);
}
}  // namespace detail
}  // namespace reduction
}  // namespace cudf
