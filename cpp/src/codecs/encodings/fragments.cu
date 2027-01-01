/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "delta_bitpack.cuh"
#include "for_bitpack.cuh"
#include "for_bitpack_16b.cuh"
#include "jit/for_each_tile_dim.hpp"
#include "linear.cuh"

#include <cudf/detail/codec_abi.cuh>

namespace cudf {
namespace {

template <typename Codec>
__device__ __forceinline__ void decode(
  int64_t, int32_t, void const* data, int64_t first, int64_t size, void* scratch, void* values)
{
  auto const* input = static_cast<typename Codec::stream_type const*>(data);
  if constexpr (Codec::scalar_decodable || Codec::tile_decodable) {
    Codec::decode(input, first, size, scratch, static_cast<typename Codec::value_type*>(values));
  } else {
    __trap();
  }
}

template <typename Codec>
__device__ __forceinline__ void encode(
  int64_t, int32_t, void const* values, int64_t first, int64_t size, void*, void* data)
{
  if constexpr (Codec::scalar_encodable || Codec::tile_encodable) {
    Codec::encode(static_cast<typename Codec::value_type const*>(values),
                  first,
                  size,
                  static_cast<typename Codec::stream_type const*>(data));
  } else {
    __trap();
  }
}

}  // namespace

#define DECODE_CODEC_CASE(CODEC, TYPE, TILE_DIM) \
  case TILE_DIM:                                 \
    return decode<CODEC<TYPE, TILE_DIM>>(        \
      rows_per_tile, threads_per_block, data, first, size, scratch, values);

#define ENCODE_CODEC_CASE(CODEC, TYPE, TILE_DIM) \
  case TILE_DIM:                                 \
    return encode<CODEC<TYPE, TILE_DIM>>(        \
      rows_per_tile, threads_per_block, values, first, size, scratch, data);

#define DEFINE_CODEC(NAME, TYPE, SUFFIX, CODEC)                                              \
  __device__ __inline_hint__ void __cudf_##NAME##_decode_##SUFFIX(int64_t rows_per_tile,     \
                                                                  int32_t threads_per_block, \
                                                                  void const* data,          \
                                                                  int64_t first,             \
                                                                  int64_t size,              \
                                                                  void* scratch,             \
                                                                  void* values)              \
  {                                                                                          \
    CUDF_ABI_REQUIRE_CONSTANT_TILING(rows_per_tile, threads_per_block);                      \
    switch (threads_per_block) {                                                             \
      CUDF_FOR_EACH_TILE_DIM(DECODE_CODEC_CASE, CODEC, TYPE)                                 \
      default: __trap();                                                                     \
    }                                                                                        \
  }                                                                                          \
  __device__ __inline_hint__ void __cudf_##NAME##_encode_##SUFFIX(int64_t rows_per_tile,     \
                                                                  int32_t threads_per_block, \
                                                                  void const* values,        \
                                                                  int64_t first,             \
                                                                  int64_t size,              \
                                                                  void* scratch,             \
                                                                  void* data)                \
  {                                                                                          \
    CUDF_ABI_REQUIRE_CONSTANT_TILING(rows_per_tile, threads_per_block);                      \
    switch (threads_per_block) {                                                             \
      CUDF_FOR_EACH_TILE_DIM(ENCODE_CODEC_CASE, CODEC, TYPE)                                 \
      default: __trap();                                                                     \
    }                                                                                        \
  }

#define DEFINE_INTEGER_TYPES(NAME, CODEC)     \
  DEFINE_CODEC(NAME, int8_t, int8, CODEC)     \
  DEFINE_CODEC(NAME, int16_t, int16, CODEC)   \
  DEFINE_CODEC(NAME, int32_t, int32, CODEC)   \
  DEFINE_CODEC(NAME, int64_t, int64, CODEC)   \
  DEFINE_CODEC(NAME, uint8_t, uint8, CODEC)   \
  DEFINE_CODEC(NAME, uint16_t, uint16, CODEC) \
  DEFINE_CODEC(NAME, uint32_t, uint32, CODEC) \
  DEFINE_CODEC(NAME, uint64_t, uint64, CODEC)

extern "C" {

DEFINE_INTEGER_TYPES(for_bitpack, codecs::for_bitpack)
DEFINE_INTEGER_TYPES(linear, codecs::linear)
DEFINE_INTEGER_TYPES(delta_bitpack, codecs::delta_bitpack)
DEFINE_INTEGER_TYPES(for_bitpack_16b, codecs::for_bitpack_16b)

}  // extern "C"
}  // namespace cudf
