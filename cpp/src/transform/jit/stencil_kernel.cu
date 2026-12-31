/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <jit/stencil_kernel.cuh>

#pragma nv_hdrstop

#include <cudf/detail/kernel_instance.cuh>

namespace cudf::detail {

extern "C" __global__ void __cudf_kernel(size_type rows,
                                         encoded_column_device_view const* __restrict__ inputs,
                                         bitmask_type const* __restrict__ varying,
                                         bitmask_type* __restrict__ stencil,
                                         int64_t* __restrict__ null_count)
{
  CUDF_KERNEL_INSTANCE(rows, inputs, varying, stencil, null_count);
}

}  // namespace cudf::detail
