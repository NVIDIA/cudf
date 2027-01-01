/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <cuda/std/cstdint>

#include <table_scan/tiled_decode_kernel.cuh>

#pragma nv_hdrstop
#include <cudf/detail/kernel_instance.cuh>

namespace cudf::detail {

extern "C" __global__ void __cudf_kernel(encoded_column_device_view const* __restrict__ input,
                                         uint32_t const* __restrict__ varying,
                                         column_tile const* __restrict__ tile,
                                         int64_t rows,
                                         int64_t rows_per_tile,
                                         column_output* __restrict__ output,
                                         int64_t scratch_offset)
{
  CUDF_KERNEL_INSTANCE(input, varying, tile, rows, rows_per_tile, output, scratch_offset);
}

}  // namespace cudf::detail
