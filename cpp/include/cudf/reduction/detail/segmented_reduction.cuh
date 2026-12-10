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
 *
 * @tparam Leaf           The leaf of `cudf::detail::algebra` whose states are combined
 * @tparam InputIterator  Input iterator yielding lifted states
 * @tparam OffsetIterator Iterator over segment boundary indices
 * @tparam OutputIterator Output iterator to which one combined state per segment is assigned
 *
 * @param d_in           Begin iterator of lifted input states
 * @param d_offset_begin Begin iterator to segment boundary indices
 * @param d_offset_end   End iterator to segment boundary indices (`d_offset_end - d_offset_begin -
 * 1` segments)
 * @param leaf           The leaf monoid
 * @param initial_value  Initial state combined into each segment
 * @param d_result       Device iterator to write each segment's combined state to
 * @param stream         CUDA stream used for device memory operations and kernel launches
 * @param mr             Memory resources whose temporary resource is used for scratch allocations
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
                             cuda::stream_ref stream,
                             cudf::memory_resources mr)
{
  auto const num_segments =
    static_cast<size_type>(cuda::std::distance(d_offset_begin, d_offset_end)) - 1;
  using BinaryOp       = algebra::combine_fn<Leaf>;
  auto const binary_op = BinaryOp{leaf};
  auto const env       = [&] {
    if constexpr (algebra::prefers_raking_block_reduce<Leaf>) {
      return cudf::detail::make_env(
        stream,
        mr.get_temporary_mr(),
        cuda::execution::tune(segmented_block_reduce_policy<typename Leaf::state_type,
                                                                  cuda::std::iter_value_t<OffsetIterator>,
                                                                  BinaryOp,
                                                                  cub::BLOCK_REDUCE_RAKING>{}));
    } else {
      return cudf::detail::make_env(stream, mr.get_temporary_mr());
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
