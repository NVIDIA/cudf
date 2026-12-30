/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

/**
 * @file
 * @brief Lightweight value declarations for runtime-compiled UDF forwarding adapters.
 *
 * The nested namespaces mirror cuDF, numeric, and cuda::std so adapters compiled inside
 * cudf::jit::abi can reuse reflected type names without including cuDF or CCCL headers.
 * These declarations preserve the device ABI representations needed to forward arguments and
 * return values; they provide no value operations or ownership.
 */

namespace cudf::jit::abi {

using int8_t    = signed char;
using int16_t   = short;
using int32_t   = int;
using int64_t   = long long;
using int128_t  = __int128;
using uint8_t   = unsigned char;
using uint16_t  = unsigned short;
using uint32_t  = unsigned int;
using uint64_t  = unsigned long long;
using uint128_t = unsigned __int128;

namespace numeric {
enum class scale_type : int32_t;
struct decimal32;
struct decimal64;
struct decimal128;
}  // namespace numeric

namespace cuda::std {
template <typename T>
struct optional;
}  // namespace cuda::std

namespace cudf {

using int8       = int8_t;
using int16      = int16_t;
using int32      = int32_t;
using int64      = int64_t;
using int128     = int128_t;
using uint8      = uint8_t;
using uint16     = uint16_t;
using uint32     = uint32_t;
using uint64     = uint64_t;
using uint128    = uint128_t;
using float32    = float;
using float64    = double;
using bool8      = bool;
using decimal32  = numeric::decimal32;
using decimal64  = numeric::decimal64;
using decimal128 = numeric::decimal128;
using scale_type = numeric::scale_type;

template <typename T>
using optional = cuda::std::optional<T>;

using size_type = int32_t;
using voidptr_t = void*;

enum class errc : int32_t;

struct string_view {
  char const* _data;
  int64_t _bytes;
  int64_t _length;
};

struct mutable_string_view {
  char* _data;
  int64_t _bytes;
  int64_t _length;
};

template <typename T>
struct values_view {
  int64_t _offset;
  void const* _data;
  int64_t _size;
  numeric::scale_type _scale;
  int32_t _varlen_offset_size;
  void const* _varlen_offsets;
  void const* _nullmask;
};

struct duration_D {
  int32_t _count;
};

struct duration_h {
  int32_t _count;
};

struct duration_m {
  int32_t _count;
};

struct duration_s {
  int64_t _count;
};

struct duration_ms {
  int64_t _count;
};

struct duration_us {
  int64_t _count;
};

struct duration_ns {
  int64_t _count;
};

struct timestamp_D {
  duration_D _duration;
};

struct timestamp_h {
  duration_h _duration;
};

struct timestamp_m {
  duration_m _duration;
};

struct timestamp_s {
  duration_s _duration;
};

struct timestamp_ms {
  duration_ms _duration;
};

struct timestamp_us {
  duration_us _duration;
};

struct timestamp_ns {
  duration_ns _duration;
};

}  // namespace cudf

namespace numeric {

enum class scale_type : int32_t;

struct decimal32 {
  int32_t _value;
  scale_type _scale;
};

struct decimal64 {
  int64_t _value;
  scale_type _scale;
};

struct decimal128 {
  int128_t _value;
  scale_type _scale;
};

}  // namespace numeric

namespace cuda::std {

template <typename T>
struct optional {
  union storage {
    unsigned char _empty;
    T _value;
  } _storage;
  bool _engaged;
};

}  // namespace cuda::std

}  // namespace cudf::jit::abi
