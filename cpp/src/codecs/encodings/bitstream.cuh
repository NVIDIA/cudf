/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cudf/codecs/integer.hpp>
#include <cudf/types.hpp>

#include <cuda/std/algorithm.min.h>
#include <cuda/std/cstdint>
#include <cuda/std/type_traits>

#include <encodings/bitpack_for/bitpack_for_decode.cuh>
#include <encodings/bitpack_for/bitpack_for_encode.cuh>

namespace cudf::codecs {

struct bitstream {
  static constexpr size_t guard_bytes = 16;

  template <int BlockThreads, typename Reader>
  static __device__ void tiled_encode(Reader reader,
                                      int32_t width,
                                      int64_t first,
                                      int64_t size,
                                      int64_t rows,
                                      uint32_t* __restrict__ output)
  {
    solpack::encodings::bitpack_for::descriptor<uint64_t> const descriptor{
      .value_count = static_cast<uint32_t>(size), .bit_width = static_cast<uint8_t>(width)};
    solpack::encodings::bitpack_for::block_encoder<uint64_t, BlockThreads>::encode(
      reader, descriptor, output + (first / 32) * width);

    // Only the final tile owns the padding; clearing per-tile tails would race with payload writes.
    if (first + size == rows && threadIdx.x < guard_bytes / sizeof(uint32_t)) {
      auto words                  = (rows >> 5) * width + (((rows & 31) * width + 31) >> 5);
      output[words + threadIdx.x] = 0;
    }
  }

  template <typename T>
  static __device__ cuda::std::make_unsigned_t<T> scalar_decode(uint32_t const* data,
                                                                int32_t width,
                                                                int64_t index)
  {
    if (width == 0) { return 0; }

    auto bit    = static_cast<uint64_t>(index) * static_cast<uint32_t>(width);
    auto* words = data + (bit >> 5);
    auto shift  = static_cast<uint32_t>(bit & 31);
    auto pair   = uint64_t{words[0]} | (uint64_t{words[1]} << 32);
    auto result = pair >> shift;

    if constexpr (sizeof(T) > sizeof(uint32_t)) {
      if (static_cast<uint32_t>(width) > 64 - shift) {
        result |= uint64_t{words[2]} << (64 - shift);
      }
    }

    using W   = cuda::std::conditional_t<(sizeof(T) <= sizeof(uint32_t)), uint32_t, uint64_t>;
    auto mask = width == sizeof(W) * 8 ? ~W{0} : (W{1} << width) - 1;
    return static_cast<cuda::std::make_unsigned_t<T>>(static_cast<W>(result) & mask);
  }

  template <typename T, int BlockThreads>
  static __device__ void tiled_decode(uint32_t const* data,
                                      int32_t width,
                                      int64_t first,
                                      int64_t size,
                                      T minimum,
                                      T* __restrict__ values)
  {
    using U       = cuda::std::make_unsigned_t<T>;
    using Widened = cuda::std::conditional_t<(sizeof(T) <= sizeof(uint32_t)), uint32_t, uint64_t>;

    constexpr int64_t vectorized_rows = 4 * BlockThreads;
    using Decoder =
      solpack::encodings::bitpack_for::block_decoder<T, Widened, BlockThreads, vectorized_rows>;

    auto prefix = cuda::std::min(size, (int64_t{32} - (first & 31)) & 31);
    for (int64_t i = threadIdx.x; i < prefix; i += BlockThreads) {
      values[i] =
        static_cast<T>(static_cast<U>(minimum) + scalar_decode<T>(data, width, first + i));
    }

    for (auto offset = prefix; offset < size; offset += vectorized_rows) {
      auto count = static_cast<uint32_t>(cuda::std::min(vectorized_rows, size - offset));
      solpack::encodings::bitpack_for::descriptor<Widened> const descriptor{
        .minimum     = static_cast<Widened>(static_cast<U>(minimum)),
        .value_count = count,
        .bit_width   = static_cast<uint8_t>(width)};
      auto* packed = data + ((first + offset) >> 5) * width;
      Decoder::decode(count, descriptor, packed, values + offset);
    }
  }
};

}  // namespace cudf::codecs
