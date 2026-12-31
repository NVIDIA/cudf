/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "reductions/jit/reduce_kernel.cuh"
#include "reductions/sort_tile_by_segment.cuh"

#include <cudf/column/column_device_view_base.cuh>
#include <cudf/detail/evaluation_status.hpp>
#include <cudf/detail/utilities/cuda.cuh>
#include <cudf/types.hpp>

#include <cuda/cmath>
#include <cuda/std/algorithm.min.h>
#include <cuda/std/cstdint>
#include <cuda/std/tuple>

namespace cudf::detail {

// Partitions the tile's rows into segment ranges and writes one block partial per segment.
//
// This function is similar to `reduce_segments_thread_local` but it supports larger states and
// segment count by performing reduction in shared memory
//
// To remove contention and improve coalescing, it performs tile-partitioning and workload
// re-distribution.
//
// The caller supplies `num_segments` in `[1, BlockSize / LanesPerSegment]`.
template <bool NullAware,
          typename Inputs,
          typename FilterInputs,
          int32_t BlockSize,
          int32_t ItemsPerThread,
          int32_t LanesPerSegment,
          typename SegmentAt,
          typename State,
          typename Init,
          typename Filter,
          typename Update,
          typename Merge>
  requires(cuda::is_power_of_two(BlockSize) && BlockSize >= warp_size && BlockSize <= 1024 &&
           ItemsPerThread > 0 && cuda::is_power_of_two(LanesPerSegment) &&
           LanesPerSegment <= warp_size)
__device__ packed_evaluation_status
reduce_segments_tile_partitioned(SegmentAt&& segment_at,
                                 int64_t num_rows,
                                 int32_t num_segments,
                                 encoded_column_device_view const* __restrict__ inputs,
                                 bitmask_type const* __restrict__ varying,
                                 encoded_column_device_view const* __restrict__ filter_inputs,
                                 bitmask_type const* __restrict__ filter_inputs_varying,
                                 State* __restrict__ results,
                                 Init&& init,
                                 Filter&& filter,
                                 Update&& update,
                                 Merge&& merge_fn)
{
  constexpr auto rows_per_tile      = static_cast<int64_t>(BlockSize) * ItemsPerThread;
  constexpr auto segments_per_block = BlockSize / LanesPerSegment;

  auto const thread_rank = static_cast<int64_t>(threadIdx.x);
  auto const block       = static_cast<int64_t>(blockIdx.x);
  auto const tile_start  = block * rows_per_tile;

  __shared__ uint32_t sorted_segments[rows_per_tile];
  __shared__ uint32_t row_offsets[rows_per_tile];
  __shared__ uint32_t begins[segments_per_block];
  __shared__ uint32_t ends[segments_per_block];

  auto status = evaluation_status::success;

  auto do_merge = [&](auto a, auto const& b) {
    auto error = merge(a, b, merge_fn);
    status     = cuda::std::min(status, evaluation_status::make(error, evaluation_status::no_row));
    return a;
  };

  auto reduce_tile_segment = [&](bool active, int32_t segment, int64_t lane, size_type stride) {
    State local{};
    auto init_error = cuda::std::apply([&](auto&... fields) { return init(&fields...); }, local);

    // Inactive lanes return the initialized state.
    if (!active) { return local; }

    status = cuda::std::min(status, evaluation_status::make(init_error, evaluation_status::no_row));

    for (auto position = begins[segment] + lane; position < ends[segment]; position += stride) {
      auto row   = tile_start + row_offsets[position];
      auto error = update_row<NullAware, Inputs, FilterInputs>(
        local, inputs, varying, filter_inputs, filter_inputs_varying, row, filter, update);

      status = cuda::std::min(status, evaluation_status::make(error, static_cast<size_type>(row)));
    }
    return local;
  };

  auto tile_length = sort_tile_by_segment<BlockSize, ItemsPerThread>(segment_at,
                                                                     thread_rank,
                                                                     block,
                                                                     rows_per_tile,
                                                                     num_rows,
                                                                     num_segments,
                                                                     sorted_segments,
                                                                     row_offsets,
                                                                     begins,
                                                                     ends);

  // sync shmem operations
  __syncthreads();

  auto hot_segment =
    find_dominant_segment(tile_length, num_segments, sorted_segments, begins, ends);

  // If one segment accounts for at least two thirds of the tile's rows, use the entire block
  // to reduce that segment.
  if (hot_segment.has_value()) {
    auto local    = reduce_tile_segment(true, *hot_segment, thread_rank, BlockSize);
    auto combined = block_combine<BlockSize>(local, do_merge);

    if (thread_rank == 0) { results[(*hot_segment) * gridDim.x + block] = combined; }
  }

  auto segment = static_cast<int32_t>(thread_rank / LanesPerSegment);
  auto lane    = thread_rank % LanesPerSegment;
  auto is_hot  = hot_segment == segment;
  auto active  = segment < num_segments && !is_hot && ends[segment] != begins[segment];

  auto local    = reduce_tile_segment(active, segment, lane, LanesPerSegment);
  auto combined = warp_combine<LanesPerSegment>(local, do_merge, active);

  // Lane 0 writes one partial per segment, including the initial state for empty segments.
  if (lane == 0 && segment < num_segments) {
    // The block-wide path already wrote the partial for the hot segment.
    if (!is_hot) { results[static_cast<int64_t>(segment) * gridDim.x + block] = combined; }
  }

  return status;
}

}  // namespace cudf::detail
