/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "cudf/detail/evaluation_status.hpp"
#include "reductions/jit/reduce_kernel.cuh"
#include "reductions/segment_chunk.hpp"

#include <cudf/detail/utilities/cuda.cuh>

#include <cuda/std/algorithm.min.h>
#include <cuda/std/array>
#include <cuda/std/cstdint>
#include <cuda/std/tuple>

namespace cudf::detail {

enum class segmented_reduce_phase : uint8_t {
  REDUCE_SHORT_SEGMENTS  = 0,  ///< Reduce and finalize segments up to warp size, one per thread.
  REDUCE_WHOLE_SEGMENTS  = 1,  ///< Reduce and finalize a scheduled segment with one warp or block.
  REDUCE_SEGMENT_CHUNKS  = 2,  ///< Write one partial state per long-segment chunk, one per block.
  FINALIZE_LONG_SEGMENTS = 3   ///< Merge partial states and finalize each long segment.
};

// Execute one phase of a user-defined reduction over precomputed segments.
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
__device__ void segmented_reduce_kernel(segmented_reduce_phase phase,
                                        int64_t num_items,
                                        size_type const* __restrict__ offsets,
                                        size_type const* __restrict__ scheduled_item_ids,
                                        segment_chunk const* __restrict__ chunk_ranges,
                                        size_type const* __restrict__ row_indices,
                                        column_device_view_core const* __restrict__ inputs,
                                        column_device_view_core const* __restrict__ filter_inputs,
                                        mutable_column_device_view_core const* __restrict__ outputs,
                                        size_type* __restrict__ null_counts,
                                        State* __restrict__ partials,
                                        State* __restrict__ scratch,
                                        packed_evaluation_status* __restrict__ status,
                                        Init&& init,
                                        Filter&& filter,
                                        Update&& update,
                                        Merge&& merge_fn,
                                        Finalize&& finalize_fn)
{
  auto thread_status = evaluation_status::success;

  cuda::std::array<size_type, NullAware ? Outputs::size : 0> thread_null_counts{};

  auto reduce_rows = [&](int64_t begin, int64_t end, int32_t lane, int32_t lanes) {
    State local{};

    auto error = cuda::std::apply([&](auto&... fields) { return init(&fields...); }, local);

    auto status = evaluation_status::make(error, evaluation_status::no_row);

    for (auto pos = begin + lane; pos < end; pos += lanes) {
      auto row   = row_indices[pos];
      auto error = update_row<NullAware, Inputs, FilterInputs>(
        local, inputs, filter_inputs, row, filter, update);
      status = cuda::std::min(status, evaluation_status::make(error, static_cast<size_type>(row)));
    }

    thread_status = cuda::std::min(thread_status, status);

    return local;
  };

  auto do_merge = [&](auto a, auto const& b) {
    auto error = merge(a, b, merge_fn);
    thread_status =
      cuda::std::min(thread_status, evaluation_status::make(error, evaluation_status::no_row));
    return a;
  };

  auto write_output = [&](State const& state, size_type segment) {
    auto error = finalize<true, NullAware, Outputs>(
      state, outputs, thread_null_counts.data(), segment, finalize_fn);
    thread_status =
      cuda::std::min(thread_status, evaluation_status::make(error, evaluation_status::no_row));
  };

  auto const block  = static_cast<int64_t>(blockIdx.x);
  auto const thread = block * BlockSize + threadIdx.x;
  auto const stride = static_cast<int64_t>(gridDim.x) * BlockSize;

  // Each block reduces a scheduled item and its first thread stores the result.
  auto reduce_segment_blocks = [&](auto&& make_state, auto&& store_state) {
    for (auto i = block; i < num_items; i += gridDim.x) {
      auto item_id = scheduled_item_ids[i];
      auto result =
        block_combine<BlockSize, UseWarpReduce>(make_state(i, item_id), scratch, do_merge);

      if (threadIdx.x == 0) { store_state(result, item_id); }

      // All threads must finish reading the reduction storage before the next item reuses it.
      __syncthreads();
    }
  };

  switch (phase) {
    case segmented_reduce_phase::REDUCE_SHORT_SEGMENTS: {
      // Scan the original segment IDs.
      for (auto i = thread; i < num_items; i += stride) {
        auto segment = static_cast<size_type>(i);
        auto begin   = offsets[segment];
        auto end     = offsets[segment + 1];
        // One thread handles each short segment. Longer segments are reduced in later launches.
        if ((end - begin) <= warp_size) { write_output(reduce_rows(begin, end, 0, 1), segment); }
      }
    } break;

    case segmented_reduce_phase::REDUCE_WHOLE_SEGMENTS: {
      if constexpr (UseWarpReduce) {
        auto lane = threadIdx.x % warp_size;

        for (auto i = thread / warp_size; i < num_items; i += stride / warp_size) {
          auto segment  = scheduled_item_ids[i];
          auto local    = reduce_rows(offsets[segment], offsets[segment + 1], lane, warp_size);
          auto combined = warp_combine<warp_size>(local, do_merge, true);
          if (lane == 0) { write_output(combined, segment); }
        }
      } else {
        reduce_segment_blocks(
          [&](int64_t, size_type segment) {
            return reduce_rows(offsets[segment], offsets[segment + 1], threadIdx.x, BlockSize);
          },
          write_output);
      }
    } break;

    case segmented_reduce_phase::REDUCE_SEGMENT_CHUNKS: {
      reduce_segment_blocks(
        [&](int64_t, size_type chunk) {
          auto range = chunk_ranges[chunk];
          return reduce_rows(range.begin, range.end, threadIdx.x, BlockSize);
        },
        [&](State const& state, size_type chunk) { partials[chunk] = state; });
    } break;

    case segmented_reduce_phase::FINALIZE_LONG_SEGMENTS: {
      reduce_segment_blocks(
        [&](int64_t i, size_type) {
          // The schedule position selects the partials. The segment ID selects the output row.
          State state{};

          auto error = cuda::std::apply([&](auto&... fields) { return init(&fields...); }, state);

          thread_status = cuda::std::min(thread_status,
                                         evaluation_status::make(error, evaluation_status::no_row));

          for (auto partial = static_cast<int64_t>(offsets[i]) + threadIdx.x;
               partial < offsets[i + 1];
               partial += BlockSize) {
            state = do_merge(state, partials[partial]);
          }

          return state;
        },
        write_output);
    } break;
  }

  if constexpr (NullAware) {
    // Chunk reduction writes partial states. Their output nulls are counted during finalization.
    if (phase != segmented_reduce_phase::REDUCE_SEGMENT_CHUNKS) {
      Outputs::for_each([&]<typename Out> {
        flush_null_count(null_counts + Out::index, thread_null_counts[Out::index]);
      });
    }
  }

  flush_status(status, thread_status);
}

}  // namespace cudf::detail
