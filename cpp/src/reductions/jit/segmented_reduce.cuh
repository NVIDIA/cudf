/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <reductions/jit/reduce_kernel.cuh>

namespace cudf {
namespace detail {

// The reflected callback type records whether a segmented prefix is present.
// Bind it here so the scalar helpers keep their ordinary, unindexed callback ABI.
template <typename Fn, typename... Args>
__device__ errc invoke_segment(Fn&& fn, size_type segment, Args... args)
{
  if constexpr (cuda::std::is_invocable_v<Fn, size_type, Args...>) {
    return fn(segment, args...);
  } else {
    return fn(args...);
  }
}

template <typename Fn, typename... Args>
__device__ errc invoke_segment_row(Fn&& fn, size_type segment, size_type row, Args... args)
{
  if constexpr (cuda::std::is_invocable_v<Fn, size_type, size_type, Args...>) {
    return fn(segment, row, args...);
  } else {
    return fn(args...);
  }
}

}  // namespace detail

/**
 * @brief Executes a reduction or partial-state merge independently for each segment.
 *
 * Blocks visit segment/rank tiles in grid-stride order. REDUCE writes
 * `results[segment * blocks_per_segment + rank]`; GRID_MERGE writes `results[segment]`.
 * A single-tile segment also finalizes when `finalize_inline` is true. Output views are
 * independent single-row columns in segment/output order, and each segment has its own
 * packed evaluation status. Row errors use the input row, rather than a segment-relative row.
 *
 * @pre Launch exactly BlockSize threads per block. Offsets are nonnegative, nondecreasing,
 * and within the input bounds. Scratch holds gridDim.x * BlockSize states for wide states.
 */
template <bool NullAware,
          typename Inputs,
          typename FilterInputs,
          typename Outputs,
          int BlockSize,
          bool UseWarpReduce,
          typename State,
          typename Init,
          typename Filter,
          typename Update,
          typename Merge,
          typename Finalize>
__device__ void segmented_reduce_kernel(reduce_phase phase,
                                        bool finalize_inline,
                                        size_type num_segments,
                                        size_type const* __restrict__ offsets,
                                        column_device_view_core const* __restrict__ inputs,
                                        column_device_view_core const* __restrict__ filter_inputs,
                                        mutable_column_device_view_core const* __restrict__ outputs,
                                        size_type blocks_per_segment,
                                        State const* __restrict__ partials,
                                        State* __restrict__ results,
                                        State* __restrict__ scratch,
                                        detail::packed_evaluation_status* __restrict__ status,
                                        Init&& init,
                                        Filter&& filter,
                                        Update&& update,
                                        Merge&& merge,
                                        Finalize&& finalize)
{
  auto const tiles_per_segment = phase == reduce_phase::REDUCE ? blocks_per_segment : size_type{1};
  auto const num_tiles         = static_cast<thread_index_type>(num_segments) * tiles_per_segment;

  for (auto tile = static_cast<thread_index_type>(blockIdx.x); tile < num_tiles;
       tile += gridDim.x) {
    auto const segment = static_cast<size_type>(tile / tiles_per_segment);
    auto const rank    = tile % tiles_per_segment;
    State local{};
    auto init_error = cuda::std::apply(
      [&](auto&... fields) { return detail::invoke_segment(init, segment, &fields...); }, local);
    auto thread_status = detail::evaluation_status::make(init_error, -1);

    auto do_merge = [&](auto a, auto const& b) {
      auto error = detail::merge(
        a, b, [&](auto... args) { return detail::invoke_segment(merge, segment, args...); });
      thread_status = cuda::std::min(thread_status, detail::evaluation_status::make(error, -1));
      return a;
    };

    if (phase == reduce_phase::REDUCE) {
      auto const end    = static_cast<thread_index_type>(offsets[segment + 1]);
      auto const stride = static_cast<thread_index_type>(blocks_per_segment) * BlockSize;
      for (auto row =
             static_cast<thread_index_type>(offsets[segment]) + rank * BlockSize + threadIdx.x;
           row < end;
           row += stride) {
        auto error = detail::update_row<NullAware, Inputs, FilterInputs>(
          local,
          inputs,
          filter_inputs,
          row,
          [&](auto... args) { return detail::invoke_segment_row(filter, segment, row, args...); },
          [&](auto... args) { return detail::invoke_segment_row(update, segment, row, args...); });
        thread_status = cuda::std::min(thread_status, detail::evaluation_status::make(error, row));
      }
    } else {
      auto const base = static_cast<thread_index_type>(segment) * blocks_per_segment;
      for (auto i = static_cast<thread_index_type>(threadIdx.x); i < blocks_per_segment;
           i += BlockSize) {
        local = do_merge(local, partials[base + i]);
      }
    }

    auto const result_index = phase == reduce_phase::REDUCE ? tile : segment;
    if constexpr (UseWarpReduce) {
      auto combined = detail::block_combine<BlockSize>(local, do_merge);
      if (threadIdx.x == 0) { results[result_index] = combined; }
    } else {
      auto* block        = scratch + static_cast<size_t>(blockIdx.x) * BlockSize;
      block[threadIdx.x] = local;
      __syncthreads();
      for (int offset = BlockSize / 2; offset != 0; offset /= 2) {
        if (threadIdx.x < offset) {
          block[threadIdx.x] = do_merge(block[threadIdx.x], block[threadIdx.x + offset]);
        }
        __syncthreads();
      }
      if (threadIdx.x == 0) { results[result_index] = block[0]; }
    }

    if (finalize_inline && threadIdx.x == 0) {
      auto error = detail::finalize<NullAware, Outputs>(
        results[result_index],
        outputs + static_cast<size_t>(segment) * Outputs::size,
        [&](auto... args) { return detail::invoke_segment(finalize, segment, args...); });
      thread_status = cuda::std::min(thread_status, detail::evaluation_status::make(error, -1));
    }
    if (thread_status != detail::evaluation_status::success) {
      atomicMin(status + segment, thread_status);
    }

    // A physical block reuses its shared leaders and scratch for the next segment tile.
    __syncthreads();
  }
}

}  // namespace cudf
