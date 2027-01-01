/*
 * SPDX-FileCopyrightText: Copyright (c) 2026-2027, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "reductions/jit/reduce_kernel.cuh"

#include <cudf/detail/kernel_instance.cuh>
#include <cudf/detail/layout.hpp>
#include <cudf/errc.hpp>

namespace cudf::detail {

extern "C" {

using reduce_init_udf_type     = CUDF_REDUCE_INIT_UDF_TYPE;
using reduce_filter_udf_type   = CUDF_REDUCE_FILTER_UDF_TYPE;
using reduce_update_udf_type   = CUDF_REDUCE_UPDATE_UDF_TYPE;
using reduce_merge_udf_type    = CUDF_REDUCE_MERGE_UDF_TYPE;
using reduce_finalize_udf_type = CUDF_REDUCE_FINALIZE_UDF_TYPE;

__device__ reduce_init_udf_type __cudf_reduce_init;
__device__ reduce_filter_udf_type __cudf_reduce_filter;
__device__ reduce_update_udf_type __cudf_reduce_update;
__device__ reduce_merge_udf_type __cudf_reduce_merge;
__device__ reduce_finalize_udf_type __cudf_reduce_finalize;

__device__ errc __cudf_all_true(bool* selected)
{
  *selected = true;
  return errc::SUCCESS;
}

static_assert(layout_of<CUDF_REDUCE_STATE> ==
                layout{.alignment = CUDF_REDUCE_STATE_ALIGNMENT, .size = CUDF_REDUCE_STATE_SIZE},
              "Fatal error: reduction state layout mismatch");

}  // extern "C"

}  // namespace cudf::detail
