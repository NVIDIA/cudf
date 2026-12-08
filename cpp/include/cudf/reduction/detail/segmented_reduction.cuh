/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cudf/detail/aggregation/algebra/concepts.hpp>
#include <cudf/detail/utilities/cast_functor.cuh>
#include <cudf/detail/utilities/execution_env.hpp>
#include <cudf/reduction/detail/reduction_policy.cuh>
#include <cudf/utilities/concepts.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cub/device/device_segmented_reduce.cuh>
#include <cuda/execution.tune.h>
#include <cuda/std/execution>
#include <cuda/std/iterator>
#include <cuda/stream>

namespace cudf {
namespace reduction {

namespace algebra = cudf::detail::algebra;

namespace detail {

/**
 * @brief Combine each segment of lifted states of a commutative leaf into one state per segment.
 */
template <algebra::commutative_monoid Leaf,
          typename InputIterator,
          typename OffsetIterator,
          typename OutputIterator>
void segmented_reduce_states(InputIterator d_in,
                             OffsetIterator d_offset_begin,
                             OffsetIterator d_offset_end,
                             Leaf const& leaf,
                             typename Leaf::state_type const& initial_value,
                             OutputIterator d_result,
                             cuda::stream_ref stream)
{
  auto const num_segments =
    static_cast<size_type>(cuda::std::distance(d_offset_begin, d_offset_end)) - 1;
  using BinaryOp       = algebra::combine_fn<Leaf>;
  auto const binary_op = BinaryOp{leaf};
  auto const env       = [&] {
    if constexpr (algebra::prefers_raking_block_reduce<Leaf>) {
      return cudf::detail::make_env(
        stream,
        cudf::get_current_device_resource_ref(),
        cuda::execution::tune(segmented_block_reduce_policy<typename Leaf::state_type,
                                                                  cuda::std::iter_value_t<OffsetIterator>,
                                                                  BinaryOp,
                                                                  cub::BLOCK_REDUCE_RAKING>{}));
    } else {
      return cudf::detail::make_env(stream, cudf::get_current_device_resource_ref());
    }
  }();
  CUDF_CUDA_TRY(cub::DeviceSegmentedReduce::Reduce(d_in,
                                                   d_result,
                                                   num_segments,
                                                   d_offset_begin,
                                                   d_offset_begin + 1,
                                                   binary_op,
                                                   initial_value,
                                                   env));
}

/**
 * @brief Compute a segmented reduction over an input range with a custom binary operator.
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
  auto const num_segments =
    static_cast<size_type>(cuda::std::distance(d_offset_begin, d_offset_end)) - 1;
  auto const binary_op = cudf::detail::cast_functor<OutputType>(op);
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

}  // namespace detail
}  // namespace reduction
}  // namespace cudf
