/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <reductions/jit/segmented_reduce.cuh>

namespace cudf {

/**
 * @brief Reduces each short segment in a fixed-size group of lanes in one warp.
 *
 * All physical lanes participate in shuffles, including lanes beyond the last segment.
 * Active groups initialize and finalize the identity even for empty or fully filtered segments.
 * Output views and packed evaluation statuses follow segmented_reduce_kernel.
 *
 * @pre BlockSize is a power of two between 32 and 1024 and matches blockDim.x. GroupSize is
 * a power of two at most 32. Offsets describe valid nonnegative, nondecreasing input ranges.
 */
template <bool NullAware,
          typename Inputs,
          typename FilterInputs,
          typename Outputs,
          int BlockSize,
          int GroupSize,
          typename State,
          typename Init,
          typename Filter,
          typename Update,
          typename Merge,
          typename Finalize>
__device__ void small_groups_segmented_reduce_kernel(
  size_type num_segments,
  size_type const* __restrict__ offsets,
  column_device_view_core const* __restrict__ inputs,
  column_device_view_core const* __restrict__ filter_inputs,
  mutable_column_device_view_core const* __restrict__ outputs,
  detail::packed_evaluation_status* __restrict__ status,
  Init&& init,
  Filter&& filter,
  Update&& update,
  Merge&& merge,
  Finalize&& finalize)
{
  constexpr int groups_per_warp = detail::warp_size / GroupSize;
  auto const lane               = threadIdx.x % detail::warp_size;
  auto const rank               = lane % GroupSize;
  auto const warp =
    (static_cast<thread_index_type>(blockIdx.x) * BlockSize + threadIdx.x) / detail::warp_size;
  auto const stride =
    static_cast<thread_index_type>(gridDim.x) * (BlockSize / detail::warp_size) * groups_per_warp;

  for (auto first_segment = warp * groups_per_warp; first_segment < num_segments;
       first_segment += stride) {
    auto const segment = first_segment + lane / GroupSize;
    auto const active  = segment < num_segments;
    State local{};
    auto thread_status = detail::evaluation_status::success;
    auto do_merge      = [&](auto a, auto const& b) {
      auto error = detail::merge(
        a, b, [&](auto... args) { return detail::invoke_segment(merge, segment, args...); });
      thread_status = cuda::std::min(thread_status, detail::evaluation_status::make(error, -1));
      return a;
    };

    if (active) {
      auto init_error = cuda::std::apply(
        [&](auto&... fields) { return detail::invoke_segment(init, segment, &fields...); }, local);
      thread_status = detail::evaluation_status::make(init_error, -1);
      for (auto row = static_cast<thread_index_type>(offsets[segment]) + rank;
           row < offsets[segment + 1];
           row += GroupSize) {
        auto error = detail::update_row<NullAware, Inputs, FilterInputs>(
          local,
          inputs,
          filter_inputs,
          row,
          [&](auto... args) { return detail::invoke_segment_row(filter, segment, row, args...); },
          [&](auto... args) { return detail::invoke_segment_row(update, segment, row, args...); });
        thread_status = cuda::std::min(thread_status, detail::evaluation_status::make(error, row));
      }
    }

    auto combined = detail::warp_combine<GroupSize>(local, do_merge, active);
    if (active && rank == 0) {
      auto error = detail::finalize<NullAware, Outputs>(
        combined, outputs + static_cast<size_t>(segment) * Outputs::size, [&](auto... args) {
          return detail::invoke_segment(finalize, segment, args...);
        });
      thread_status = cuda::std::min(thread_status, detail::evaluation_status::make(error, -1));
    }
    if (active && thread_status != detail::evaluation_status::success) {
      atomicMin(status + segment, thread_status);
    }
  }
}

}  // namespace cudf
