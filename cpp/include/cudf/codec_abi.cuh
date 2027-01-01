/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cuda/std/cstdint>

namespace cudf::abi {

// Values are tile-local, including well-formed placeholders for null rows.
// Validity codecs decode/encode bool values, one per row. All counts and indices are rows.
using decode = void(int64_t rows_per_tile,
                    int32_t threads_per_block,
                    void const* data,
                    int64_t first,
                    int64_t size,
                    void* scratch,
                    void* values);

using encode = void(int64_t rows_per_tile,
                    int32_t threads_per_block,
                    void const* values,
                    int64_t first,
                    int64_t size,
                    void* scratch,
                    void* data);

}  // namespace cudf::abi
