/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "bitstream.cuh"
#include "stream.hpp"

#include <cuda/std/algorithm.min.h>

#include <encodings/delta_bitpack_for/delta.cuh>

namespace cudf::codecs {

template <integer T, int TileDim>
struct delta_bitpack {
  using value_type              = T;
  using value_bit_type          = cuda::std::make_unsigned_t<value_type>;
  static constexpr int tile_dim = TileDim;

  static constexpr bool scalar_decodable = false;
  static constexpr bool tile_decodable   = TileDim > 1;
  static constexpr bool scalar_encodable = false;
  static constexpr bool tile_encodable   = TileDim > 1;

  using stream_type  = delta_bitpack_stream<T>;
  using decoder_type = solpack::encodings::detail::block_delta_decoder<T, TileDim>;

  struct decode_shmem {
    typename decoder_type::temporary_storage prefix;
    T next;
  };

  static constexpr size_t decode_shmem_bytes = sizeof(decode_shmem);
  static constexpr size_t encode_shmem_bytes = 0;

  static constexpr int64_t elements_per_tile = TileDim == 1 ? 1 : 4 * TileDim;

  static __device__ value_bit_type difference(stream_type const* __restrict__ input, int64_t index)
  {
    auto field = bitstream::scalar_decode<T>(input->data, input->params.bit_width, index);

    if constexpr (cuda::std::is_signed_v<T>) {
      auto width = input->params.bit_width;
      if (width != 0 && width < sizeof(T) * 8) {
        auto sign = value_bit_type{1} << (width - 1);
        field     = static_cast<value_bit_type>((field ^ sign) - sign);
      }
    }
    return field;
  }

  static __device__ void decode(stream_type const* __restrict__ input,
                                int64_t first,
                                int64_t size,
                                void* __restrict__ shmem,
                                T* __restrict__ values)
    requires(TileDim > 1)
  {
    auto* scratch        = static_cast<decode_shmem*>(shmem);
    auto end             = first + size;
    auto checkpoint_rows = input->params.checkpoint_rows;
    auto checkpoint      = first / checkpoint_rows;

    for (auto begin = checkpoint * checkpoint_rows; begin < end; ++checkpoint) {
      auto checkpoint_end = begin + cuda::std::min(checkpoint_rows, end - begin);
      auto base           = input->params.checkpoints[checkpoint];

      while (begin < checkpoint_end) {
        auto count    = static_cast<uint32_t>(cuda::std::min<int64_t>(
          solpack::encodings::bitpack_for::chunk_size, checkpoint_end - begin));
        auto has_next = begin + count < checkpoint_end;

        auto write = [=] __device__(uint32_t i, T value) {
          if (begin + i >= first) { values[begin + i - first] = value; }

          if (has_next && i + 1 == count) {
            scratch->next =
              static_cast<T>(static_cast<value_bit_type>(value) + difference(input, begin + i));
          }
        };

        decoder_type::decode(
          base,
          [=] __device__(uint32_t i) { return difference(input, begin + i); },
          count,
          write,
          scratch->prefix);

        if (has_next) { base = scratch->next; }

        begin += count;
      }
    }
  }

  static __device__ void encode(T const* __restrict__ values,
                                int64_t first,
                                int64_t size,
                                stream_type const* __restrict__ output)
    requires(TileDim > 1)
  {
    auto checkpoint_rows  = output->params.checkpoint_rows;
    auto first_checkpoint = first == 0 ? int64_t{0} : first / checkpoint_rows + 1;
    auto last_checkpoint  = (first + size) / checkpoint_rows;

    for (auto checkpoint = first_checkpoint + threadIdx.x; checkpoint <= last_checkpoint;
         checkpoint += blockDim.x) {
      output->params.checkpoints[checkpoint] = values[checkpoint * checkpoint_rows - first];
    }

    auto read = [=] __device__(uint32_t row) -> uint64_t {
      return static_cast<value_bit_type>(static_cast<value_bit_type>(values[row + 1]) -
                                         static_cast<value_bit_type>(values[row]));
    };
    bitstream::tiled_encode<TileDim>(read,
                                     output->params.bit_width,
                                     first,
                                     size,
                                     output->size - 1,
                                     const_cast<uint32_t*>(output->data));
  }
};

template <integer T>
struct delta_bitpack<T, 1> {
  using value_type              = T;
  using value_bit_type          = cuda::std::make_unsigned_t<value_type>;
  static constexpr int tile_dim = 1;

  static constexpr bool scalar_decodable = false;
  static constexpr bool tile_decodable   = false;
  static constexpr bool scalar_encodable = false;
  static constexpr bool tile_encodable   = false;

  static constexpr size_t decode_shmem_bytes = 0;
  static constexpr size_t encode_shmem_bytes = 0;
  static constexpr int64_t elements_per_tile = 1;

  using stream_type = delta_bitpack_stream<T>;
};

}  // namespace cudf::codecs
