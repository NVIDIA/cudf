/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "jit/column_output.cuh"

#include <cudf/encoded_type.hpp>
#include <cudf/column/column.hpp>

#include <cuda/buffer>
#include <cuda/std/cstdint>

namespace cudf::detail {

std::unique_ptr<column> materialize(encoded_type type,
                                    int64_t rows,
                                    int64_t null_count,
                                    column_output::sizing sizes,
                                    cuda::device_buffer<std::byte> values,
                                    cuda::device_buffer<uint32_t> validity,
                                    cuda::stream_ref stream,
                                    memory_resources mr);

}  // namespace cudf::detail
