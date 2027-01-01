/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cudf/detail/accessors.cuh>
#include <cudf/detail/utilities/cuda.cuh>
#include <cudf/detail/utilities/integer_utils.hpp>

#include <cuda/std/algorithm.min.h>

#include <jit/sync.cuh>
#include <jit/tile/functions/reduce.cuh>
#include <jit/type_list.cuh>

namespace cudf::detail {

template <typename Inputs>
__device__ void stencil_kernel(int64_t rows,
                               encoded_column_device_view const* __restrict__ inputs,
                               bitmask_type const* __restrict__ varying,
                               bitmask_type* __restrict__ stencil,
                               int64_t* __restrict__ null_count)
{
  int64_t const start       = int64_t{blockIdx.x} * blockDim.x + threadIdx.x;
  int64_t const stride      = int64_t{blockDim.x} * gridDim.x;
  int64_t thread_null_count = 0;
  constexpr bool all_native = Inputs::all([&]<typename Input>() { return Input::type::is_native; });

  if constexpr (all_native) {
    auto words = codec::detail::num_mask_words(rows);
    for (int64_t word = start; word < words; word += stride) {
      bitmask_type bits = ~bitmask_type{0};
      Inputs::for_each([&]<typename Input>() {
        auto const* input = Input::get(inputs);
        auto const* mask  = input->null_mask();
        if (mask == nullptr) { return; }
        auto offset = input->row_offset();
        if (!codec::detail::test_mask(varying, Input::index)) {
          bits &= codec::detail::test_mask(mask, offset) ? ~bitmask_type{0} : bitmask_type{0};
          return;
        }
        auto source_word = word + (offset >> 5);
        auto shift       = static_cast<uint32_t>(offset & 31);
        // A sliced final word may not have a following source word allocated.
        auto high = shift != 0 && source_word < ((offset + rows - 1) >> 5) ? mask[source_word + 1]
                                                                           : bitmask_type{0};
        bits &= __funnelshift_r(mask[source_word], high, shift);
      });
      auto count = cuda::std::min(int64_t{warp_size}, rows - word * warp_size);
      bits &= ~bitmask_type{0} >> (warp_size - count);
      stencil[word] = bits;
      thread_null_count += count - __popc(bits);
    }
  } else {
    auto padded = round_up_safe<int64_t>(rows, warp_size);
    for (int64_t row = start; row < padded; row += stride) {
      bool valid = row < rows;
      if (row < rows) {
        Inputs::for_each(
          [&]<typename Input>() { valid &= Input::validity_at(inputs, varying, row); });
      }
      auto bits = __ballot_sync(0xffff'ffffu, valid);
      if (warp_elect(0xffff'ffffu)) { stencil[row / warp_size] = bits; }
      thread_null_count += row < rows && !valid;
    }
  }

  tile::warp_reduce::null_count(thread_null_count, null_count);
}

}  // namespace cudf::detail
