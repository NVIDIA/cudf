/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "tiled_buffers.hpp"

#include <cudf/encoded_table_view.hpp>

#include <cuda/std/cstdint>

#include <jit/cache.hpp>
#include <jit/column_output.cuh>
#include <jit/column_tile.hpp>

namespace cudf::detail {

[[nodiscard]] std::tuple<kernel, column_tiling_plan> build_tiled_decode_kernel(
  encoded_column_view const& input);

void launch_tiled_decode_kernel(kernel_ref const& kernel,
                                column_tiling_plan const& plan,
                                int64_t rows,
                                encoded_column_device_view const* input,
                                uint32_t const* varying,
                                column_tile const* column_tiles,
                                column_output* output,
                                cuda::stream_ref stream);

}  // namespace cudf::detail
