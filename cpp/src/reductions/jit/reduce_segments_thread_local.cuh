/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "reductions/jit/reduce_kernel.cuh"

#include <cudf/column/column_device_view_base.cuh>
#include <cudf/detail/evaluation_status.hpp>
#include <cudf/detail/utilities/cuda.cuh>
#include <cudf/types.hpp>

#include <cuda/cmath>
#include <cuda/std/algorithm.min.h>
#include <cuda/std/cstdint>
#include <cuda/std/tuple>

namespace cudf::detail {

// Reduce segments using thread-local storage.
// Best for segmented reduction on a small number of segments whose states can fit in thread-local
// storage.
//
// Each lane uses segment_at(row) to select its local state. Merge within each warp,
// then merge the warp partials to write one state per segment and tile.
template <bool NullAware,
          typename Inputs,
          typename FilterInputs,
          int32_t BlockSize,
          int32_t ItemsPerThread,
          int32_t SegmentsPerThread,
          typename SegmentAt,
          typename State,
          typename Init,
          typename Filter,
          typename Update,
          typename Merge>
  requires(cuda::is_power_of_two(BlockSize) && BlockSize >= warp_size && BlockSize <= 1024 &&
           ItemsPerThread > 0 && SegmentsPerThread > 0 && SegmentsPerThread <= warp_size)
__device__ packed_evaluation_status
reduce_segments_thread_local(SegmentAt&& segment_at,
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
                             Merge&& merge)
{
  constexpr auto rows_per_tile = static_cast<int64_t>(BlockSize) * ItemsPerThread;
  constexpr auto warps         = BlockSize / warp_size;
  auto const block             = static_cast<int64_t>(blockIdx.x);
  auto const warp              = threadIdx.x / warp_size;
  auto const lane              = threadIdx.x % warp_size;
  auto const begin             = block * rows_per_tile;
  auto const end               = cuda::std::min(begin + rows_per_tile, num_rows);

  auto status = evaluation_status::success;
  State local[SegmentsPerThread]{};

#pragma unroll
  for (int32_t segment = 0; segment < SegmentsPerThread; ++segment) {
    auto error =
      cuda::std::apply([&](auto&... fields) { return init(&fields...); }, local[segment]);
    if (segment < num_segments) {
      status = cuda::std::min(status, evaluation_status::make(error, evaluation_status::no_row));
    }
  }

#pragma unroll 1
  for (int64_t row = begin + threadIdx.x; row < end; row += BlockSize) {
    auto row_segment = segment_at(row);
    // Keep the state index constant at each update so the states can live in registers.

#pragma unroll
    for (int32_t segment = 0; segment < SegmentsPerThread; ++segment) {
      if (row_segment == segment) {
        auto error = update_row<NullAware, Inputs, FilterInputs>(local[segment],
                                                                 inputs,
                                                                 varying,
                                                                 filter_inputs,
                                                                 filter_inputs_varying,
                                                                 row,
                                                                 filter,
                                                                 update);
        status =
          cuda::std::min(status, evaluation_status::make(error, static_cast<size_type>(row)));
      }
    }
  }

  __shared__ __align__(alignof(State)) char storage[SegmentsPerThread * warps * sizeof(State)];

  auto* warp_partials = reinterpret_cast<State*>(storage);

#pragma unroll
  for (int32_t segment = 0; segment < SegmentsPerThread; ++segment) {
    auto partial = warp_combine<warp_size>(local[segment], merge, segment < num_segments);

    if (lane == 0 && segment < num_segments) { warp_partials[segment * warps + warp] = partial; }
  }

  __syncthreads();

  // Assign consecutive lanes to the warp partials of each segment.
  auto segment = static_cast<int32_t>(threadIdx.x / warps);
  auto active  = segment < num_segments;

  State warp_state{};

  if (active) { warp_state = warp_partials[threadIdx.x]; }

  auto combined = warp_combine<warps>(warp_state, merge, active);

  if (active && threadIdx.x % warps == 0) {
    results[static_cast<int64_t>(segment) * gridDim.x + block] = combined;
  }

  return status;
}

}  // namespace cudf::detail
