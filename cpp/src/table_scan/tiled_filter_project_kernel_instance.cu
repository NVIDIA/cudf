/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <cuda/std/cstdint>

#include <table_scan/tiled_filter_project_kernel.cuh>

#pragma nv_hdrstop
#include <cudf/detail/kernel_instance.cuh>

namespace cudf::detail {

extern "C" {

using predicate_udf_type = CUDF_PREDICATE_UDF_TYPE;
using project_udf_type   = CUDF_PROJECT_UDF_TYPE;

__device__ predicate_udf_type __cudf_predicate;
__device__ project_udf_type __cudf_project;

__global__ void __cudf_kernel(int64_t rows,
                              int64_t rows_per_tile,
                              int64_t first_row,
                              int64_t output_offset,
                              int64_t output_capacity,
                              encoded_column_device_view const* __restrict__ inputs,
                              uint32_t const* __restrict__ varying,
                              column_tile const* __restrict__ tile,
                              column_output* __restrict__ outputs,
                              tile::exclusive_scan<int64_t>::state_type prefix_state,
                              int64_t* __restrict__ tile_counter,
                              int64_t* __restrict__ num_selected,
                              packed_evaluation_status* __restrict__ status,
                              int64_t scratch_offset)
{
  CUDF_KERNEL_INSTANCE(rows,
                       rows_per_tile,
                       first_row,
                       output_offset,
                       output_capacity,
                       inputs,
                       varying,
                       tile,
                       outputs,
                       prefix_state,
                       tile_counter,
                       num_selected,
                       status,
                       scratch_offset,
                       __cudf_predicate,
                       __cudf_project);
}

}  // extern "C"

}  // namespace cudf::detail
