/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cudf/detail/utilities/cuda.cuh>
#include <cudf/detail/utilities/integer_utils.hpp>
#include <cudf/types.hpp>

#include <cuda/std/cstdint>

namespace cudf::tile {

struct scatter_bits {
  using shmem = bool;

  static constexpr int32_t min_threads_per_block = detail::warp_size;

  static CUDF_HOST_DEVICE constexpr size_t shared_memory_bytes(int64_t rows)
  {
    return rows * sizeof(shmem);
  }

  static __device__ void stage(bool selected,
                               int64_t output_row,
                               bool valid,
                               bitmask_type participation_mask,
                               int64_t output_first,
                               shmem* __restrict__ storage)
  {
    auto lane = threadIdx.x % detail::warp_size;

    // Only participating, selected rows have a position in the compacted output.
    if (selected && (participation_mask & (bitmask_type{1} << lane)) != 0) {
      storage[output_row - output_first] = valid;
    }
  }

  // Stage every selected row before all threads of a 1D block with whole warps call run.
  // Boundary output words must initially be zero. Synchronize before reusing storage.
  static __device__ void run(int64_t output_first,
                             int64_t output_size,
                             shmem* __restrict__ storage,
                             bitmask_type* __restrict__ output)
  {
    // An empty output tile has no validity bits to stage or write.
    if (output_size == 0) { return; }

    __syncthreads();

    auto lane       = threadIdx.x % detail::warp_size;
    auto warp       = threadIdx.x / detail::warp_size;
    auto output_end = output_first + output_size;
    auto first_word = output_first / detail::warp_size;
    auto end_word   = detail::div_rounding_up_safe<int64_t>(output_end, detail::warp_size);

    for (auto word = first_word + warp; word < end_word; word += blockDim.x / detail::warp_size) {
      auto word_first = word * detail::warp_size;
      auto row        = word_first + lane;
      bool valid      = false;

      // Lanes outside this tile's output range contribute zero to boundary words.
      if (row >= output_first && row < output_end) { valid = storage[row - output_first]; }

      auto bits = __ballot_sync(0xffffffff, valid);

      // The ballot produces one mask per warp, so only one lane writes it.
      if (lane == 0) {
        // Assign fully owned words directly. Adjacent tiles may share partial words.
        if (word_first >= output_first && ((word_first + detail::warp_size) <= output_end)) {
          output[word] = bits;
        } else {
          atomicOr(output + word, bits);
        }
      }
    }
  }
};

}  // namespace cudf::tile
