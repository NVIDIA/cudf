/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cudf/detail/utilities/cuda.cuh>

#include <cub/agent/single_pass_scan_operators.cuh>
#include <cuda/std/cstddef>
#include <cuda/std/cstdint>
#include <cuda/std/functional>

namespace cudf::tile {

template <typename T>
struct exclusive_scan {
  using value_type      = T;
  using state_type      = cub::ScanTileState<value_type>;
  using prefix_callback = cub::TilePrefixCallbackOp<value_type, cuda::std::plus<>, state_type>;

  struct shmem {
    typename prefix_callback::TempStorage temporary;
    value_type tile_prefix;
  };

  static constexpr int32_t min_threads_per_block = detail::warp_size;

  // All threads of a 1D block participate. tile_count is uniform across the block.
  // Initialize indices with state_type::InitializeStatus before launching.
  // Predecessor tiles must already be scheduled. Callers can assign tile indices
  // with a monotonic atomic counter.
  // Callers must synchronize the block before reusing shmem.
  [[nodiscard]] static __device__ value_type run(value_type tile_count,
                                                 state_type indices,
                                                 shmem* __restrict__ storage,
                                                 int32_t tile_index)
  {
    // CUB's look-back callback requires cooperation from the first warp only.
    if (threadIdx.x < detail::warp_size) {
      // Tile zero has no predecessors, so its exclusive prefix is zero.
      if (tile_index == 0) {
        // Publish the first tile's total and initialize the shared prefix exactly once.
        if (threadIdx.x == 0) {
          indices.SetInclusive(0, tile_count);
          storage->tile_prefix = 0;
        }
      } else {
        prefix_callback callback(indices, storage->temporary, cuda::std::plus<>{}, tile_index);
        auto tile_prefix = callback(tile_count);

        // Store one copy of the warp's prefix for the other block threads to read.
        if (threadIdx.x == 0) { storage->tile_prefix = tile_prefix; }
      }
    }

    __syncthreads();
    auto result = storage->tile_prefix;
    return result;
  }
};

}  // namespace cudf::tile
