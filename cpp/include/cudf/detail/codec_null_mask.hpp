/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cudf/types.hpp>

#include <cuda/std/cstdint>
#include <cuda/std/cstring>

namespace cudf::codec::detail {

[[nodiscard]] CUDF_HOST_DEVICE constexpr int64_t num_mask_words(int64_t size) noexcept
{
  return (size >> 5) + ((size & 31) != 0);
}

[[nodiscard]] CUDF_HOST_DEVICE constexpr bool test_mask(uint32_t const* __restrict__ mask,
                                                        int64_t index) noexcept
{
  return ((mask[index >> 5] >> (index & 31)) & uint32_t{1}) != 0;
}

CUDF_HOST_DEVICE constexpr void unset_mask(uint32_t* __restrict__ mask, int64_t index) noexcept
{
  auto* word = mask + (index >> 5);
  auto bit   = uint32_t{1} << (index & 31);

  if (__builtin_is_constant_evaluated()) {
    *word &= ~bit;
  } else {
#ifdef __CUDA_ARCH__
    atomicAnd(word, ~bit);
#else
    __atomic_fetch_and(word, ~bit, __ATOMIC_RELAXED);
#endif
  }
}

CUDF_HOST_DEVICE constexpr void set_mask(uint32_t* __restrict__ mask, int64_t index) noexcept
{
  auto* word = mask + (index >> 5);
  auto bit   = uint32_t{1} << (index & 31);

  if (__builtin_is_constant_evaluated()) {
    *word |= bit;
  } else {
#ifdef __CUDA_ARCH__
    atomicOr(word, bit);
#else
    __atomic_fetch_or(word, bit, __ATOMIC_RELAXED);
#endif
  }
}

CUDF_HOST_DEVICE constexpr bool test_valid(uint32_t const* __restrict__ mask,
                                           int64_t index) noexcept
{
  return mask == nullptr || test_mask(mask, index);
}

CUDF_HOST_DEVICE constexpr bool test_null(uint32_t const* __restrict__ mask, int64_t index) noexcept
{
  return mask != nullptr && !test_mask(mask, index);
}

CUDF_HOST_DEVICE constexpr void copy_mask(uint32_t const* __restrict__ src,
                                          int64_t offset,
                                          int64_t size,
                                          uint32_t* __restrict__ dst) noexcept
{
  if (size == 0) { return; }

  constexpr int64_t word_bits = 32;
  auto first                  = offset >> 5;
  auto shift                  = offset & 31;
  auto words                  = num_mask_words(size);

  if (offset == 0 && !__builtin_is_constant_evaluated()) {
    memcpy(dst, src, words * sizeof(uint32_t));
    auto remaining = size & 31;

    if (remaining != 0) { dst[words - 1] &= (uint32_t{1} << remaining) - 1; }

    return;
  }

  for (int64_t i = 0; i < words; ++i) {
    auto remaining = size - (i << 5);
    auto word      = src[first + i] >> shift;

    if (shift != 0 && remaining > word_bits - shift) {
      word |= src[first + i + 1] << (word_bits - shift);
    }

    if (remaining < word_bits) { word &= (uint32_t{1} << remaining) - 1; }

    dst[i] = word;
  }
}

}  // namespace cudf::codec::detail
