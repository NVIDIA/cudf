/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf/column/column_device_view_base.cuh>
#include <cudf/detail/evaluation_status.hpp>
#include <cudf/errc.hpp>
#include <cudf/types.hpp>

#include <jit/column_accessor.cuh>
#include <jit/type_list.cuh>
#include <join/jit/filter_join_kernel.cuh>

// Keep kernel_instance.cuh outside the PCH because its definitions vary per kernel instance.
#pragma nv_hdrstop

#include <cudf/detail/kernel_instance.cuh>

namespace cudf {

extern "C" {

using transform_udf_type = CUDF_TRANSFORM_UDF_TYPE;

/// @brief UDF entry point for the kernel.
__device__ transform_udf_type cudf_transform_udf;

/// @brief The entry point for the kernel. C-ABI is used to reference the kernel independent of ABI
/// mangling.
__global__ void cudf_kernel_entry(size_type num_rows,
                                  size_type const* __restrict__ left_indices,
                                  size_type const* __restrict__ right_indices,
                                  column_device_view_core const* __restrict__ columns,
                                  bool* __restrict__ predicate_results,
                                  detail::packed_evaluation_status* __restrict__ status)
{
  CUDF_KERNEL_INSTANCE(num_rows,
                       left_indices,
                       right_indices,
                       columns,
                       predicate_results,
                       status,
                       [](size_type left_index, size_type right_index, auto... args) {
#if CUDF_TRANSFORM_UDF_INDEXED
                         return cudf_transform_udf(left_index, right_index, args...);
#else
      return cudf_transform_udf(args...);
#endif
                       });
}
}

}  // namespace cudf
