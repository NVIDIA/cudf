/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cudf/detail/utilities/cuda.cuh>
#include <cudf/detail/utilities/integer_utils.hpp>
#include <cudf/types.hpp>

#include <cub/warp/warp_scan.cuh>
#include <cuda/std/bit>
#include <cuda/std/cstdint>

namespace cudf::tile {

struct selection_offsets {
  using scan = cub::WarpScan<int64_t>;

  struct shmem {
    typename scan::TempStorage temporary;
    int64_t count;
  };

  static constexpr int32_t min_threads_per_block = detail::warp_size;

  // Every block thread participates. Synchronize before reusing storage after reading the result.
  [[nodiscard]] static __device__ int64_t run(uint32_t const* __restrict__ selections,
                                              int64_t count,
                                              int64_t* __restrict__ offsets,
                                              shmem* __restrict__ storage)
  {
    auto words = detail::div_rounding_up_safe<int64_t>(count, detail::warp_size);

    if (threadIdx.x < detail::warp_size) {
      int64_t total = 0;

      for (int64_t first = 0; first < words; first += detail::warp_size) {
        auto word = first + threadIdx.x;
        auto selected =
          word < words ? static_cast<int64_t>(cuda::std::popcount(selections[word])) : 0;
        int64_t prefix;
        int64_t aggregate;
        scan(storage->temporary).ExclusiveSum(selected, prefix, aggregate);

        if (word < words) { offsets[word] = total + prefix; }

        total += aggregate;
        __syncwarp();
      }

      if (threadIdx.x == 0) { storage->count = total; }
    }

    __syncthreads();
    return storage->count;
  }
};

[[nodiscard]] __device__ inline bool row_selected(uint32_t const* __restrict__ selections,
                                                  int64_t row)
{
  return (selections[row / detail::warp_size] & (uint32_t{1} << (row % detail::warp_size))) != 0;
}

[[nodiscard]] __device__ inline int64_t compacted_row(uint32_t const* __restrict__ selections,
                                                      int64_t const* __restrict__ offsets,
                                                      int64_t row)
{
  auto bits  = selections[row / detail::warp_size];
  auto lower = (uint32_t{1} << (row % detail::warp_size)) - 1;
  return offsets[row / detail::warp_size] + cuda::std::popcount(bits & lower);
}

}  // namespace cudf::tile
