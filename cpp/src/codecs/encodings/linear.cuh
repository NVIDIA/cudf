/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "bitstream.cuh"
#include "stream.hpp"

namespace cudf::codecs {

template <integer T, int TileDim>
struct linear {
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

  using stream_type = linear_stream<T>;

  static __device__ value_bit_type reference(stream_type const* __restrict__ input, int64_t row)
  {
    return static_cast<value_bit_type>(static_cast<uint64_t>(input->params.intercept) +
                                       static_cast<uint64_t>(input->params.slope) *
                                         static_cast<uint64_t>(row));
  }

  static __device__ void decode(
    stream_type const* __restrict__ input, int64_t row, int64_t, void*, T* __restrict__ values)
    requires(TileDim == 1)
  {
    *values = static_cast<T>(reference(input, row) + bitstream::scalar_decode<T>(
                                                       input->data, input->params.bit_width, row));
  }

  static __device__ void decode(stream_type const* __restrict__ input,
                                int64_t first,
                                int64_t size,
                                void*,
                                T* __restrict__ values)
    requires(TileDim > 1)
  {
    bitstream::tiled_decode<T, TileDim>(
      input->data, input->params.bit_width, first, size, T{0}, values);

    __syncthreads();

    for (int64_t i = threadIdx.x; i < size; i += TileDim) {
      values[i] =
        static_cast<T>(reference(input, first + i) + static_cast<value_bit_type>(values[i]));
    }
  }

  static __device__ void encode(T const* __restrict__ values,
                                int64_t first,
                                int64_t size,
                                stream_type const* __restrict__ output)
    requires(TileDim > 1)
  {
    auto read = [=] __device__(uint32_t row) -> uint64_t {
      return static_cast<value_bit_type>(static_cast<value_bit_type>(values[row]) -
                                         reference(output, first + row));
    };
    bitstream::tiled_encode<TileDim>(read,
                                     output->params.bit_width,
                                     first,
                                     size,
                                     output->size,
                                     const_cast<uint32_t*>(output->data));
  }
};

}  // namespace cudf::codecs
