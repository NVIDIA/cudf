/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "reduction_operators.cuh"

#include <cudf/column/column_factories.hpp>
#include <cudf/detail/device_scalar.hpp>
#include <cudf/detail/utilities/cast_functor.cuh>
#include <cudf/detail/utilities/execution_env.hpp>
#include <cudf/reduction/detail/reduction_policy.cuh>
#include <cudf/utilities/concepts.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <cub/device/device_reduce.cuh>
#include <cuda/execution.tune.h>
#include <cuda/std/execution>
#include <cuda/std/iterator>
#include <cuda/stream>
#include <thrust/for_each.h>

#include <cstdint>
#include <optional>
#include <type_traits>

namespace cudf {
namespace reduction {
namespace detail {

/**
 * @brief Compute the specified simple reduction over the input range of elements.
 *
 * @tparam Op               the reduction operator with device binary operator
 * @tparam InputIterator    the input column iterator
 * @tparam OutputType       the output type of reduction
 *
 * @param d_in      the begin iterator
 * @param num_items the number of items
 * @param op        the reduction operator
 * @param init      Optional initial value of the reduction
 * @param stream    CUDA stream used for device memory operations and kernel launches
 * @param mr        Device memory resource used to allocate the returned scalar's device memory
 * @returns Output scalar in device memory
 */
template <typename Op,
          typename InputIterator,
          cudf::concepts::fixed_width OutputType = cuda::std::iter_value_t<InputIterator>>
std::unique_ptr<scalar> reduce(InputIterator d_in,
                               cudf::size_type num_items,
                               op::simple_op<Op> op,
                               std::optional<OutputType> init,
                               cuda::stream_ref stream,
                               cudf::memory_resources mr)
{
  auto const binary_op     = cudf::detail::cast_functor<OutputType>(op.get_binary_op());
  auto const initial_value = init.value_or(op.template get_identity<OutputType>());
  using ScalarType         = cudf::scalar_type_t<OutputType>;
  auto result              = std::make_unique<ScalarType>(initial_value, true, stream, mr);

  CUDF_CUDA_TRY(cub::DeviceReduce::Reduce(
    d_in, result->data(), num_items, binary_op, initial_value, cudf::detail::make_env(stream, mr)));
  return result;
}

template <typename Op,
          typename InputIterator,
          cudf::concepts::fixed_point OutputType = cuda::std::iter_value_t<InputIterator>>
std::unique_ptr<scalar> reduce(InputIterator d_in,
                               cudf::size_type num_items,
                               op::simple_op<Op> op,
                               std::optional<OutputType> init,
                               cuda::stream_ref stream,
                               cudf::memory_resources mr)
{
  CUDF_FAIL(
    "This function should never be called. fixed_point reduce should always go through the reduce "
    "for the corresponding device_storage_type_t");
}

// @brief string_view specialization of simple reduction
template <typename Op,
          typename InputIterator,
          cudf::concepts::string_view OutputType = cuda::std::iter_value_t<InputIterator>>
std::unique_ptr<scalar> reduce(InputIterator d_in,
                               cudf::size_type num_items,
                               op::simple_op<Op> op,
                               std::optional<OutputType> init,
                               cuda::stream_ref stream,
                               cudf::memory_resources mr)
{
  auto const binary_op     = cudf::detail::cast_functor<OutputType>(op.get_binary_op());
  auto const initial_value = init.value_or(op.template get_identity<OutputType>());
  auto dev_result =
    cudf::detail::device_scalar<OutputType>{initial_value, stream, mr.get_temporary_mr()};

  CUDF_CUDA_TRY(cub::DeviceReduce::Reduce(d_in,
                                          dev_result.data(),
                                          num_items,
                                          binary_op,
                                          initial_value,
                                          cudf::detail::make_env(stream, mr)));

  return std::make_unique<cudf::string_scalar>(dev_result.value(stream), true, stream, mr);
}

// Named functor independent of InputIterator so post-reduction scalar finalization instantiates
// once per (Op, OutputType, IntermediateType) instead of once per input column type and iterator.
template <typename Op, typename OutputType, typename IntermediateType>
struct compound_finalize_fn {
  OutputType* dres;
  op::compound_op<Op> op;
  cudf::size_type valid_count;
  cudf::size_type ddof;

  __device__ void operator()(IntermediateType const& i) const
  {
    *dres = op.template compute_result<OutputType>(i, valid_count, ddof);
  }
};

/**
 * @brief compute reduction by the compound operator (reduce and transform)
 *
 * The reduction operator must have `intermediate::compute_result()` method.
 * This method performs reduction using binary operator `Op::Op` and transforms the
 * result to `OutputType` using `compute_result()` transform method.
 *
 * @tparam Op               the reduction operator with device binary operator
 * @tparam InputIterator    the input column iterator
 * @tparam OutputType       the output type of reduction
 *
 * @param d_in        the begin iterator
 * @param num_items   the number of items
 * @param op          the reduction operator
 * @param valid_count Number of valid items
 * @param ddof        Delta degrees of freedom used for standard deviation and variance
 * @param stream      CUDA stream used for device memory operations and kernel launches
 * @param mr          Device memory resource used to allocate the returned scalar's device memory
 * @returns Output scalar in device memory
 */
template <typename Op,
          typename InputIterator,
          typename OutputType,
          typename IntermediateType = cuda::std::iter_value_t<InputIterator>>
std::unique_ptr<scalar> reduce(InputIterator d_in,
                               cudf::size_type num_items,
                               op::compound_op<Op> op,
                               cudf::size_type valid_count,
                               cudf::size_type ddof,
                               cuda::stream_ref stream,
                               cudf::memory_resources mr)
{
  auto const binary_op     = cudf::detail::cast_functor<IntermediateType>(op.get_binary_op());
  auto const initial_value = op.template get_identity<IntermediateType>();

  cudf::detail::device_scalar<IntermediateType> intermediate_result{
    initial_value, stream, mr.get_temporary_mr()};

  auto const env = [&] {
    if constexpr (std::is_same_v<Op, op::variance> || std::is_same_v<Op, op::standard_deviation>) {
      return cudf::detail::make_env(
        stream,
        mr,
        cuda::execution::tune(
          variance_reduce_policy<IntermediateType, std::remove_cv_t<decltype(binary_op)>>{}));
    } else {
      return cudf::detail::make_env(stream, mr);
    }
  }();
  CUDF_CUDA_TRY(cub::DeviceReduce::Reduce(
    d_in, intermediate_result.data(), num_items, binary_op, initial_value, env));

  // compute the result value from intermediate value in device
  using ScalarType = cudf::scalar_type_t<OutputType>;
  auto result      = std::make_unique<ScalarType>(OutputType{0}, true, stream, mr);
  thrust::for_each_n(
    cudf::detail::exec_policy_nosync(stream, mr),
    intermediate_result.data(),
    1,
    compound_finalize_fn<Op, OutputType, IntermediateType>{result->data(), op, valid_count, ddof});
  return result;
}

}  // namespace detail
}  // namespace reduction
}  // namespace cudf
