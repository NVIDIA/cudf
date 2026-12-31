/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "reductions/jit/reduce_kernel.cuh"
#include "reductions/jit/reduce_segments_thread_local.cuh"
#include "reductions/jit/reduce_segments_tile_partitioned.cuh"

#include <cudf/column/column_device_view_base.cuh>
#include <cudf/detail/evaluation_status.hpp>
#include <cudf/types.hpp>

#include <cuda/std/algorithm.min.h>
#include <cuda/std/array>
#include <cuda/std/cstdint>
#include <cuda/std/tuple>
#include <cuda/std/utility>

namespace cudf::detail {

enum class keyed_reduce_phase : int8_t {
  REDUCE_TILE         = 0,  ///< Reduce one input tile to one partial state per group.
  MERGE_PARTIAL_CHUNK = 1,  ///< Merge a chunk of a group's partial states into one partial.
  FINALIZE_GROUP      = 2   ///< Merge a group's remaining partial states and write its output row.
};

/// Maps bounded keys to their lexicographic segment ID.
__device__ inline int64_t keys_to_segment(__int128_t const* __restrict__ keys,
                                          __int128_t const* __restrict__ min_keys,
                                          __int128_t const* __restrict__ max_keys,
                                          int64_t num_keys)
{
  __int128_t segment = 0;
  for (int64_t i = 0; i < num_keys; ++i) {
    auto min_key = min_keys[i];
    auto digit   = keys[i] - min_key;
    auto radix   = (max_keys[i] - min_key) + 1;
    segment      = segment * radix + digit;
  }
  return static_cast<int64_t>(segment);
}

/// Recovers one key from a lexicographic segment ID.
__device__ inline __int128_t segment_to_key(int64_t segment,
                                            __int128_t min_key,
                                            int64_t width,
                                            int64_t stride)
{
  return min_key + ((segment / stride) % width);
}

// Executes one phase of a user-defined reduction by key.
// Partials for the same group are stored consecutively in tile or chunk order.
template <bool NullAware,
          typename Inputs,
          typename FilterInputs,
          typename Outputs,
          typename Keys,
          int32_t BlockSize,
          int32_t ItemsPerThread,
          int32_t LanesPerGroup,
          typename State,
          int32_t GroupsPerThread,
          typename Init,
          typename Filter,
          typename Update,
          typename Merge,
          typename Finalize>
__device__ void reduce_by_key_kernel(keyed_reduce_phase phase,
                                     size_type num_rows,
                                     size_type num_groups,
                                     size_type num_partials,
                                     size_type chunks_per_group,
                                     column_device_view_core const* __restrict__ keys,
                                     __int128_t const* __restrict__ min_keys,
                                     __int128_t const* __restrict__ max_keys,
                                     column_device_view_core const* __restrict__ inputs,
                                     column_device_view_core const* __restrict__ filter_inputs,
                                     mutable_column_device_view_core const* __restrict__ outputs,
                                     size_type* __restrict__ null_counts,
                                     State const* __restrict__ partials,
                                     bool const* __restrict__ partials_present,
                                     State* __restrict__ results,
                                     bool* __restrict__ results_present,
                                     packed_evaluation_status* __restrict__ status,
                                     Init&& init,
                                     Filter&& filter,
                                     Update&& update,
                                     Merge&& merge_fn,
                                     Finalize&& finalize_fn)
{
  constexpr auto rows_per_tile = BlockSize * ItemsPerThread;
  auto thread_status           = evaluation_status::success;

  auto const thread_rank = static_cast<int64_t>(threadIdx.x);
  auto const block       = static_cast<int64_t>(blockIdx.x);

  auto do_merge = [&](auto a, auto const& b) {
    auto error = merge(a, b, merge_fn);
    thread_status =
      cuda::std::min(thread_status, evaluation_status::make(error, evaluation_status::no_row));
    return a;
  };

  // Merges a range of one group's partials into a single state for the block.
  auto merge_partials = [&](int64_t group, int64_t begin, int64_t end) {
    State local{};

    auto error = cuda::std::apply([&](auto&... fields) { return init(&fields...); }, local);
    thread_status =
      cuda::std::min(thread_status, evaluation_status::make(error, evaluation_status::no_row));

    auto offset      = group * num_partials;
    bool has_partial = false;

    for (auto index = begin + thread_rank; index < end; index += BlockSize) {
      has_partial |= partials_present[offset + index];
      local = do_merge(local, partials[offset + index]);
    }

    bool present = __syncthreads_or(has_partial);
    return cuda::std::pair{block_combine<BlockSize>(local, do_merge), present};
  };

  switch (phase) {
    case keyed_reduce_phase::REDUCE_TILE: {
      auto segment_at = [&](int64_t row) {
        return Keys::map([&]<typename... Key> {
          __int128_t const key[]{Key::element(keys, row)...};
          return keys_to_segment(key, min_keys, max_keys, sizeof...(Key));
        });
      };

      if constexpr (GroupsPerThread > 0) {
        auto status   = reduce_segments_thread_local<NullAware,
                                                     Inputs,
                                                     FilterInputs,
                                                     BlockSize,
                                                     ItemsPerThread,
                                                     GroupsPerThread>(segment_at,
                                                                    num_rows,
                                                                    num_groups,
                                                                    inputs,
                                                                    filter_inputs,
                                                                    results,
                                                                    results_present,
                                                                    init,
                                                                    filter,
                                                                    update,
                                                                    do_merge);
        thread_status = cuda::std::min(thread_status, status);
      } else {
        thread_status = reduce_segments_tile_partitioned<NullAware,
                                                         Inputs,
                                                         FilterInputs,
                                                         BlockSize,
                                                         ItemsPerThread,
                                                         LanesPerGroup>(segment_at,
                                                                        num_rows,
                                                                        num_groups,
                                                                        inputs,
                                                                        filter_inputs,
                                                                        results,
                                                                        results_present,
                                                                        init,
                                                                        filter,
                                                                        update,
                                                                        merge_fn);
      }
    } break;

    case keyed_reduce_phase::MERGE_PARTIAL_CHUNK: {
      auto group = block / chunks_per_group;
      auto begin = (block % chunks_per_group) * rows_per_tile;
      auto end   = cuda::std::min(begin + rows_per_tile, static_cast<int64_t>(num_partials));
      auto [combined, present] = merge_partials(group, begin, end);

      if (thread_rank == 0) {
        results_present[block] = present;
        results[block]         = combined;
      }
    } break;

    case keyed_reduce_phase::FINALIZE_GROUP: {
      // Finalization launches one block per group.
      auto [combined, present] = merge_partials(block, 0, num_partials);
      if (thread_rank == 0) {
        results_present[block] = present;
        cuda::std::array<size_type, NullAware ? Outputs::size : 0> counts{};
        auto error =
          finalize<true, NullAware, Outputs>(combined, outputs, counts.data(), block, finalize_fn);
        thread_status =
          cuda::std::min(thread_status, evaluation_status::make(error, evaluation_status::no_row));

        if constexpr (NullAware) {
          Outputs::for_each(
            [&]<typename Out> { flush_null_count(null_counts + Out::index, counts[Out::index]); });
        }
      }
    } break;
  }

  flush_status(status, thread_status);
}

}  // namespace cudf::detail
