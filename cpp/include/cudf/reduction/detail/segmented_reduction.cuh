/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "reduction_operators.cuh"

#include <cudf/detail/utilities/cast_functor.cuh>
#include <cudf/detail/utilities/execution_env.hpp>
#include <cudf/reduction/detail/reduction_policy.cuh>
#include <cudf/utilities/concepts.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cub/device/device_segmented_reduce.cuh>
#include <cuda/buffer>
#include <cuda/execution.tune.h>
#include <cuda/iterator>
#include <cuda/std/execution>
#include <cuda/stream>
#include <thrust/transform.h>

#include <type_traits>

namespace cudf {
namespace reduction {
namespace detail {

/**
 * @brief Compute the specified simple reduction over each of the segments in the
 * input range of elements
 *
 * @tparam InputIterator    Input iterator type
 * @tparam OffsetIterator   Offset iterator type
 * @tparam OutputIterator   Output iterator type
 * @tparam BinaryOp         Binary operator used for reduce
 * @tparam OutputType       The output type derived from the OutputIterator
 *
 * @param d_in           Input data iterator
 * @param d_offset_begin Begin iterator to segment indices
 * @param d_offset_end   End iterator to segment indices
 * @param d_out          Output data iterator
 * @param op             The reduction operator
 * @param initial_value  Initial value of the reduction
 * @param stream         CUDA stream used for device memory operations and kernel launches
 * @param mr             Memory resources whose temporary resource is used for scratch allocations
 *
 */
template <typename InputIterator,
          typename OffsetIterator,
          typename OutputIterator,
          typename BinaryOp,
          cudf::concepts::fixed_width OutputType = cuda::std::iter_value_t<OutputIterator>>
void segmented_reduce(InputIterator d_in,
                      OffsetIterator d_offset_begin,
                      OffsetIterator d_offset_end,
                      OutputIterator d_out,
                      BinaryOp op,
                      OutputType initial_value,
                      cuda::stream_ref stream,
                      cudf::memory_resources mr)
  requires(not cudf::concepts::fixed_point<OutputType>)
{
  auto const num_segments = static_cast<size_type>(std::distance(d_offset_begin, d_offset_end)) - 1;
  auto const binary_op    = cudf::detail::cast_functor<OutputType>(op);
  CUDF_CUDA_TRY(
    cub::DeviceSegmentedReduce::Reduce(d_in,
                                       d_out,
                                       num_segments,
                                       d_offset_begin,
                                       d_offset_begin + 1,
                                       binary_op,
                                       initial_value,
                                       cudf::detail::make_env(stream, mr.as_temporary())));
}

template <typename InputIterator,
          typename OffsetIterator,
          typename OutputIterator,
          typename BinaryOp,
          typename OutputType = cuda::std::iter_value_t<OutputIterator>>
void segmented_reduce(InputIterator,
                      OffsetIterator,
                      OffsetIterator,
                      OutputIterator,
                      BinaryOp,
                      OutputType,
                      cuda::stream_ref,
                      cudf::memory_resources)
{
  CUDF_FAIL(
    "Unsupported data types called on segmented_reduce. Only numeric and chrono types are "
    "supported.");
}

// Named functor independent of InputIterator/OffsetIterator so post-reduction finalization
// instantiates once per (Op, OutputType, IntermediateType) instead of per input type and iterator.
template <typename Op, typename OutputType, typename IntermediateType>
struct segmented_compound_finalize_fn {
  IntermediateType const* ir;
  op::compound_op<Op> op;
  size_type const* d_valid_counts;
  size_type ddof;

  __device__ OutputType operator()(size_type idx) const
  {
    auto const count = d_valid_counts[idx];
    return count > 0 ? op.template compute_result<OutputType>(ir[idx], count, ddof) : OutputType{0};
  }
};

/**
 * @brief Compute reduction by the compound operator (reduce and transform)
 *
 * The reduction operator must have an `intermediate::compute_result()` method.
 * This method performs reduction using binary operator `Op::Op` and calculates the
 * result to `OutputType` using `compute_result()` through the transform method.
 *
 * @tparam Op              Reduction operator
 * @tparam InputIterator   Input iterator type
 * @tparam OffsetIterator  Offsets iterator type
 * @tparam OutputIterator  Output iterator type
 *
 * @param d_in           Input data iterator
 * @param d_offset_begin Begin iterator to segment indices
 * @param d_offset_end   End iterator to segment indices
 * @param d_out          Output data iterator
 * @param op             The reduction operator
 * @param ddof           Delta degrees of freedom used for standard deviation and variance
 * @param d_valid_counts Number of valid values per segment
 * @param stream         CUDA stream used for device memory operations and kernel launches
 * @param mr             Memory resources whose temporary resource is used for scratch allocations
 */
template <typename Op, typename InputIterator, typename OffsetIterator, typename OutputIterator>
void segmented_reduce(InputIterator d_in,
                      OffsetIterator d_offset_begin,
                      OffsetIterator d_offset_end,
                      OutputIterator d_out,
                      op::compound_op<Op> op,
                      size_type ddof,
                      size_type* d_valid_counts,
                      cuda::stream_ref stream,
                      cudf::memory_resources mr)
{
  using OutputType       = cuda::std::iter_value_t<OutputIterator>;
  using IntermediateType = cuda::std::iter_value_t<InputIterator>;
  auto num_segments      = static_cast<size_type>(std::distance(d_offset_begin, d_offset_end)) - 1;
  auto const initial_value = op.template get_identity<IntermediateType>();
  auto const binary_op     = cudf::detail::cast_functor<IntermediateType>(op.get_binary_op());

  cuda::device_buffer<IntermediateType> intermediate_result{
    stream, mr.get_temporary_mr(), static_cast<std::size_t>(num_segments), cuda::no_init};

  auto const env = [&] {
    if constexpr (std::is_same_v<Op, op::variance> || std::is_same_v<Op, op::standard_deviation>) {
      return cudf::detail::make_env(
        stream,
        mr.as_temporary(),
        cuda::execution::tune(
          variance_segmented_reduce_policy<IntermediateType,
                                           cuda::std::iter_value_t<OffsetIterator>,
                                           std::remove_cv_t<decltype(binary_op)>>{}));
    } else {
      return cudf::detail::make_env(stream, mr.as_temporary());
    }
  }();
  CUDF_CUDA_TRY(cub::DeviceSegmentedReduce::Reduce(d_in,
                                                   intermediate_result.data(),
                                                   num_segments,
                                                   d_offset_begin,
                                                   d_offset_begin + 1,
                                                   binary_op,
                                                   initial_value,
                                                   env));

  // compute the result value from intermediate value in device
  thrust::transform(cudf::detail::exec_policy_nosync(stream, mr),
                    cuda::counting_iterator<size_type>{0},
                    cuda::counting_iterator<size_type>{num_segments},
                    d_out,
                    segmented_compound_finalize_fn<Op, OutputType, IntermediateType>{
                      intermediate_result.data(), op, d_valid_counts, ddof});
}

}  // namespace detail
}  // namespace reduction
}  // namespace cudf
