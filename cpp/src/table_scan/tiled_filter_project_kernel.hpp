/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "tiled_buffers.hpp"

#include <cudf/detail/evaluation_status.hpp>
#include <cudf/encoded_table_view.hpp>
#include <cudf/transform.hpp>
#include <cudf/utilities/span.hpp>

#include <cuda/std/cstdint>

#include <jit/cache.hpp>
#include <jit/column_output.cuh>
#include <jit/column_tile.hpp>

#include <span>
#include <vector>

namespace cudf::detail {

[[nodiscard]] std::tuple<kernel, column_tiling_plan> build_tiled_filter_project_kernel(
  transform_udf const& predicate,
  transform_udf const& project,
  std::span<encoded_column_view const> inputs,
  std::span<int32_t const> evaluation_columns,
  std::span<tiled_output_spec const> outputs);

struct tiled_filter_project_state {
  int32_t tiles_per_batch = 0;
  cuda::device_buffer<std::byte> prefix_storage;
  cuda::device_buffer<int64_t> tile_counter;
  cuda::device_buffer<int64_t> num_selected;
  cuda::host_buffer<packed_evaluation_status> host_status;
  cuda::device_buffer<packed_evaluation_status> status;

  [[nodiscard]] static tiled_filter_project_state make(int64_t rows,
                                                       column_tiling_plan const& plan,
                                                       cuda::stream_ref stream,
                                                       memory_resources mr);
};

void launch_tiled_filter_project_kernel(kernel_ref const& kernel,
                                        column_tiling_plan const& plan,
                                        int64_t first_row,
                                        int64_t rows,
                                        int64_t output_offset,
                                        int64_t output_capacity,
                                        encoded_column_device_view const* inputs,
                                        uint32_t const* varying,
                                        column_tile const* column_tiles,
                                        column_output* outputs,
                                        device_span<std::byte> prefix_storage,
                                        int64_t* tile_counter,
                                        int64_t* num_selected,
                                        packed_evaluation_status* status,
                                        cuda::stream_ref stream);

}  // namespace cudf::detail
