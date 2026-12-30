/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "bitstream.cuh"
#include "stream.hpp"

#include <cuda/std/algorithm.min.h>

namespace cudf::codecs {

template <integer T, int TileDim>
struct for_bitpack_16b {
  using value_type              = T;
  using value_bit_type          = cuda::std::make_unsigned_t<value_type>;
  static constexpr int tile_dim = TileDim;

  static constexpr bool scalar_decodable = TileDim == 1;
  static constexpr bool tile_decodable   = TileDim > 1;
  static constexpr bool scalar_encodable = false;
  static constexpr bool tile_encodable   = TileDim > 1;

  static constexpr size_t decode_shmem_bytes = 0;
  static constexpr size_t encode_shmem_bytes = 0;

  static constexpr int64_t elements_per_tile = TileDim == 1 ? 1 : 4 * TileDim;

  using stream_type = for_bitpack_16b_stream<T>;

  static __device__ uint4 load_group(uint32_t const* words)
  {
    return uint4{words[0], words[1], words[2], words[3]};
  }

  static __device__ uint64_t field(uint4 words, uint32_t offset, uint32_t width)
  {
    if (width == 0) {
      return 0;
    }

    auto mask = ~uint64_t{0} >> (64 - width);
    auto low  = uint64_t{words.x} | (uint64_t{words.y} << 32);
    auto high = uint64_t{words.z} | (uint64_t{words.w} << 32);

    if (offset >= 64) {
      return (high >> (offset - 64)) & mask;
    }

    auto result = low >> offset;

    // Only crossing fields need the high half; this also excludes a shift by 64 at offset zero.
    if (width > 64 - offset) {
      result |= high << (64 - offset);
    }

    return result & mask;
  }

  template <integer Index>
  static __device__ void decode(
    stream_type const* __restrict__ input, Index row, int64_t, void*, T* __restrict__ values)
    requires(TileDim == 1)
  {
    using Row       = cuda::std::make_unsigned_t<Index>;
    auto& p         = input->params;
    auto index      = static_cast<Row>(row);
    auto group_size = static_cast<Row>(p.values_per_group);
    auto group      = index / group_size;
    auto local      = static_cast<uint32_t>(index - group * group_size);
    auto words      = load_group(input->data + static_cast<uint64_t>(group) * 4);
    auto minimum    = static_cast<value_bit_type>(field(words, 0, p.minimum_bit_width));
    auto residual   = static_cast<value_bit_type>(
      field(words, p.minimum_bit_width + local * p.difference_bit_width, p.difference_bit_width));
    *values = static_cast<T>(minimum + residual);
  }

  static __device__ void decode(stream_type const* __restrict__ input,
                                int64_t first,
                                int64_t size,
                                void*,
                                T* __restrict__ values)
    requires(TileDim > 1)
  {
    auto& p         = input->params;
    auto group_size = static_cast<uint32_t>(p.values_per_group);
    // Decode adjacent values together to reuse the group load and enable 128-bit stores.
    constexpr int32_t values_per_thread = 4;
    auto round_rows                     = values_per_thread * TileDim;

    for (int64_t offset = 0; offset < size; offset += round_rows) {
      auto count = static_cast<uint32_t>(cuda::std::min<int64_t>(round_rows, size - offset));
      auto i     = threadIdx.x * values_per_thread;

      if (i >= count) {
        continue;
      }

      // Keep absolute stream positions 64-bit and bound division of local indices to one round.
      auto round_first = first + offset;
      auto first_group = round_first / p.values_per_group;
      auto prefix      = static_cast<uint32_t>(round_first - first_group * p.values_per_group);
      auto local_row   = prefix + i;
      auto group       = first_group + local_row / group_size;
      auto local       = static_cast<uint32_t>(local_row % group_size);
      auto words       = load_group(input->data + group * 4);
      auto minimum     = static_cast<value_bit_type>(field(words, 0, p.minimum_bit_width));

      value_bit_type decoded[values_per_thread]{};

#pragma unroll
      for (int32_t j = 0; j < values_per_thread; ++j) {
        if (i + j < count) {
          if (local == group_size) {
            words   = load_group(input->data + (++group) * 4);
            minimum = static_cast<value_bit_type>(field(words, 0, p.minimum_bit_width));
            local   = 0;
          }

          auto residual = static_cast<value_bit_type>(field(
            words, p.minimum_bit_width + local * p.difference_bit_width, p.difference_bit_width));
          decoded[j]    = static_cast<value_bit_type>(minimum + residual);
          ++local;
        }
      }

      auto* output = values + offset + i;

      if (i + values_per_thread <= count && (reinterpret_cast<uintptr_t>(output) & 15) == 0) {
        if constexpr (sizeof(T) == sizeof(uint32_t)) {
          *reinterpret_cast<uint4*>(output) = uint4{decoded[0], decoded[1], decoded[2], decoded[3]};
          continue;
        } else if constexpr (sizeof(T) == sizeof(uint64_t)) {
          auto* pairs = reinterpret_cast<ulonglong2*>(output);
          pairs[0]    = ulonglong2{decoded[0], decoded[1]};
          pairs[1]    = ulonglong2{decoded[2], decoded[3]};
          continue;
        }
      }

#pragma unroll
      for (int32_t j = 0; j < values_per_thread; ++j) {
        if (i + j < count) {
          output[j] = static_cast<T>(decoded[j]);
        }
      }
    }
  }

  static __device__ void put(uint32_t* words, int32_t offset, int32_t width, uint64_t value)
  {
    for (int32_t consumed = 0; consumed < width;) {
      auto bit   = offset + consumed;
      auto count = cuda::std::min(width - consumed, 32 - (bit & 31));
      auto mask  = count == 32 ? ~uint32_t{0} : (uint32_t{1} << count) - 1;
      words[bit >> 5] |= (static_cast<uint32_t>(value >> consumed) & mask) << (bit & 31);
      consumed += count;
    }
  }

  static __device__ void encode(T const* __restrict__ values,
                                int64_t first,
                                int64_t size,
                                stream_type const* __restrict__ output)
    requires(TileDim > 1)
  {
    auto& p     = output->params;
    auto groups = (size + p.values_per_group - 1) / p.values_per_group;
    for (int64_t g = threadIdx.x; g < groups; g += TileDim) {
      auto begin = g * p.values_per_group;
      auto count = cuda::std::min<int64_t>(p.values_per_group, size - begin);
      T minimum  = values[begin];
      for (int64_t i = 1; i < count; ++i) {
        minimum = values[begin + i] < minimum ? values[begin + i] : minimum;
      }
      uint32_t words[4]{};
      put(words, 0, p.minimum_bit_width, static_cast<value_bit_type>(minimum));
      for (int32_t i = 0; i < count; ++i) {
        auto residual = static_cast<value_bit_type>(static_cast<value_bit_type>(values[begin + i]) -
                                                    static_cast<value_bit_type>(minimum));
        put(words,
            p.minimum_bit_width + i * p.difference_bit_width,
            p.difference_bit_width,
            residual);
      }
      auto* target =
        const_cast<uint32_t*>(output->data) + ((first + begin) / p.values_per_group) * 4;
      for (int32_t i = 0; i < 4; ++i) {
        target[i] = words[i];
      }
    }
  }
};

}  // namespace cudf::codecs
