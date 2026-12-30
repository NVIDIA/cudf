/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "jit/column_output.cuh"
#include "jit/column_tile.hpp"

#include <cudf/encoded_table_view.hpp>

#include <cuda/buffer>

#include <span>
#include <vector>

namespace cudf::detail {

struct tiled_output_spec {
  encoded_type type{};
  bool nullable = false;
};

struct tiled_output {
  cuda::device_buffer<std::byte> values;
  cuda::device_buffer<bitmask_type> validity;
};

struct tiled_buffers {
  encoded_table_view::device_buffer inputs;
  cuda::device_buffer<column_tile> column_tiles;
  cuda::device_buffer<column_output> outputs;
  std::vector<tiled_output> output_columns;

  [[nodiscard]] static tiled_buffers make(encoded_table_view const& input,
                                          column_tiling_plan const& plan,
                                          std::span<tiled_output_spec const> specs,
                                          int64_t output_capacity,
                                          bool zero_validity,
                                          cuda::stream_ref stream,
                                          memory_resources mr);
};

}  // namespace cudf::detail
