/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cudf/fixed_point/fixed_point.hpp>

#include <cuda/std/cstdint>

/**
 * @file
 * @brief Named aliases for cuDF numeric value types.
 */

namespace CUDF_EXPORT cudf {

using int8    = int8_t;       ///< Signed 8-bit integer
using int16   = int16_t;      ///< Signed 16-bit integer
using int32   = int32_t;      ///< Signed 32-bit integer
using int64   = int64_t;      ///< Signed 64-bit integer
using int128  = __int128_t;   ///< Signed 128-bit integer
using uint8   = uint8_t;      ///< Unsigned 8-bit integer
using uint16  = uint16_t;     ///< Unsigned 16-bit integer
using uint32  = uint32_t;     ///< Unsigned 32-bit integer
using uint64  = uint64_t;     ///< Unsigned 64-bit integer
using uint128 = __uint128_t;  ///< Unsigned 128-bit integer
using float32 = float;        ///< 32-bit floating point
using float64 = double;       ///< 64-bit floating point
using bool8   = bool;         ///< Boolean value

using scale_type = numeric::scale_type;

using decimal32  = numeric::decimal32;   ///< 32-bit decimal fixed point
using decimal64  = numeric::decimal64;   ///< 64-bit decimal fixed point
using decimal128 = numeric::decimal128;  ///< 128-bit decimal fixed point

}  // namespace CUDF_EXPORT cudf
