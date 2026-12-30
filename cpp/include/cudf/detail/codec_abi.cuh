/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cudf/codec_abi.cuh>

#if defined(__CUDACC__) || defined(__CUDACC_RTC__)
namespace cudf::abi::detail {
extern "C" __device__ void __cudf_codec_tiling_must_be_constant();

}  // namespace cudf::abi::detail
#endif

// LTO must eliminate this undefined call after propagating the bound configuration.
#define CUDF_ABI_REQUIRE_CONSTANT_TILING(TILE_ROWS, TILE_DIM)                      \
  do {                                                                             \
    if (!__builtin_constant_p((TILE_ROWS)) || !__builtin_constant_p((TILE_DIM))) { \
      cudf::abi::detail::__cudf_codec_tiling_must_be_constant();                   \
    }                                                                              \
  } while (false)

// Bindings pin the selected configuration while preserving the codec ABI.
#define CUDF_ABI_BIND_DECODER(INDEX, SYMBOL, TILE_ROWS, TILE_DIM)                                 \
  namespace cudf::jit::adapter {                                                                  \
  extern "C" __device__ cudf::abi::decode SYMBOL;                                                 \
  }                                                                                               \
  namespace cudf::detail {                                                                        \
  template <>                                                                                     \
  __device__ __inline_hint__ void lto_codec<INDEX, TILE_DIM>::decode(                             \
    int64_t, int32_t, void const* data, int64_t first, int64_t size, void* scratch, void* values) \
  {                                                                                               \
    cudf::jit::adapter::SYMBOL(TILE_ROWS, TILE_DIM, data, first, size, scratch, values);          \
  }                                                                                               \
  }

#define CUDF_ABI_BIND_ENCODER(SYMBOL, TILE_ROWS, TILE_DIM)                                        \
  namespace cudf::jit::adapter {                                                                  \
  extern "C" __device__ cudf::abi::encode SYMBOL;                                                 \
  }                                                                                               \
  namespace cudf::detail {                                                                        \
  extern "C" __device__ __inline_hint__ void __cudf_encode(                                       \
    int64_t, int32_t, void const* values, int64_t first, int64_t size, void* scratch, void* data) \
  {                                                                                               \
    cudf::jit::adapter::SYMBOL(TILE_ROWS, TILE_DIM, values, first, size, scratch, data);          \
  }                                                                                               \
  }
