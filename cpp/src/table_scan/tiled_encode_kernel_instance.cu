/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <cudf/codec_abi.cuh>

#include <table_scan/tiled_encode_kernel.cuh>

#pragma nv_hdrstop
#include <cudf/detail/kernel_instance.cuh>

namespace cudf::detail {

using encode_function_type = CUDF_ENCODE_FUNCTION_TYPE;

extern "C" __device__ encode_function_type __cudf_encode;

extern "C" __global__ void __cudf_kernel(encoded_column_device_view const* __restrict__ input,
                                         uint32_t const* __restrict__ varying,
                                         column_tile const* __restrict__ tile,
                                         int64_t rows,
                                         int64_t rows_per_tile,
                                         int64_t first_tile,
                                         int64_t lookahead_rows,
                                         void* __restrict__ output,
                                         int64_t values_offset,
                                         int64_t scratch_offset)
{
  CUDF_KERNEL_INSTANCE(input,
                       varying,
                       tile,
                       rows,
                       rows_per_tile,
                       first_tile,
                       lookahead_rows,
                       output,
                       values_offset,
                       scratch_offset,
                       __cudf_encode);
}

}  // namespace cudf::detail
