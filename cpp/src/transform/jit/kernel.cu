/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <jit/pch.cuh>

// Keep kernel_instance.cuh outside the PCH because its definitions vary per kernel instance.
#pragma nv_hdrstop

#include <cudf/detail/kernel_instance.cuh>

namespace cudf {

extern "C" {

using transform_udf_type = CUDF_TRANSFORM_UDF_TYPE;

/// @brief The entry point for the kernel. C-ABI is used to reference the kernel independent of ABI
/// mangling.
__device__ transform_udf_type __cudf_transform;

/// @brief The entry point for the kernel.
/// It is a C-ABI function that will be used to retrieve the `CuFunction` for the kernel from
/// the compiled module. This workaround is necessary because tracking the scope-dependent C++
/// mangled name of the kernel is complex and error-prone without compiler support. We use
/// this fixed C-ABI symbol to reference the kernel and retrieve the `CuFunction` handle of the
/// kernel.
__global__ void __cudf_kernel(size_type num_rows,
                              encoded_column_device_view const* __restrict__ input_cols,
                              bitmask_type const* __restrict__ varying,
                              bitmask_type const* __restrict__ stencil,
                              mutable_column_device_view_core const* __restrict__ output_cols,
                              detail::packed_evaluation_status* __restrict__ status)
{
  CUDF_KERNEL_INSTANCE(
    num_rows, input_cols, varying, stencil, output_cols, status, __cudf_transform);
}
}

}  // namespace cudf
