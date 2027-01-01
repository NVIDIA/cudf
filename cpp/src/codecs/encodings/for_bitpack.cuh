/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "bitstream.cuh"
#include "stream.hpp"

namespace cudf::codecs {

template <integer T, int TileDim>
struct for_bitpack {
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

  using stream_type = for_bitpack_stream<T>;

  static __device__ void decode(
    stream_type const* __restrict__ input, int64_t row, int64_t, void*, T* __restrict__ values)
    requires(TileDim == 1)
  {
    *values =
      static_cast<T>(static_cast<value_bit_type>(input->params.minimum) +
                     bitstream::scalar_decode<T>(input->data, input->params.bit_width, row));
  }

  static __device__ void decode(stream_type const* __restrict__ input,
                                int64_t first,
                                int64_t size,
                                void*,
                                T* __restrict__ values)
    requires(TileDim > 1)
  {
    bitstream::tiled_decode<T, TileDim>(
      input->data, input->params.bit_width, first, size, input->params.minimum, values);
  }

  static __device__ void encode(T const* __restrict__ values,
                                int64_t first,
                                int64_t size,
                                stream_type const* __restrict__ output)
    requires(TileDim > 1)
  {
    auto read = [=] __device__(uint32_t row) -> uint64_t {
      return static_cast<value_bit_type>(static_cast<value_bit_type>(values[row]) -
                                         static_cast<value_bit_type>(output->params.minimum));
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
