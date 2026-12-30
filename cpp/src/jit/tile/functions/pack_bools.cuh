/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cudf/detail/utilities/cuda.cuh>
#include <cudf/types.hpp>
#include <cudf/utilities/bit.hpp>

#include <cuda/std/bit>
#include <cuda/std/cstdint>

namespace cudf::tile {

struct pack_bools {
  static constexpr int32_t min_threads_per_block = detail::warp_size;

  // Each warp owns one output word, with row's bit index matching the calling lane.
  // The first participating lane writes the word and returns its null count. Others return zero.
  [[nodiscard]] static __device__ int64_t run(int64_t row,
                                              bool valid,
                                              uint32_t participation_mask,
                                              uint32_t* __restrict__ validity)
  {
    auto lane = threadIdx.x % detail::warp_size;

    if ((participation_mask & (uint32_t{1} << lane)) == 0) { return 0; }

    auto bits = __ballot_sync(participation_mask, valid) & participation_mask;

    if (lane == __ffs(participation_mask) - 1) {
      if (validity != nullptr) { validity[row / detail::warp_size] = bits; }

      return cuda::std::popcount(participation_mask & ~bits);
    }

    return 0;
  }
};

}  // namespace cudf::tile
