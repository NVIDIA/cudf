/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "jit/column_accessor.cuh"
#include "jit/type_list.cuh"
#include "reductions/jit/segmented_reduce.cuh"

#include <cudf/column/column_device_view_base.cuh>
#include <cudf/detail/layout.hpp>
#include <cudf/errc.hpp>
#include <cudf/types.hpp>

#pragma nv_hdrstop  // Generated kernel configuration and UDF declarations vary per compilation.

#include <cudf/detail/kernel_instance.cuh>

namespace cudf {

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

static_assert(detail::layout_of<CUDF_REDUCE_STATE> ==
                detail::layout{.alignment = CUDF_REDUCE_STATE_ALIGNMENT,
                               .size      = CUDF_REDUCE_STATE_SIZE},
              "Fatal error: reduction state layout mismatch");

__global__ void __cudf_kernel(reduce_phase phase,
                              bool finalize_inline,
                              size_type num_segments,
                              size_type const* __restrict__ offsets,
                              column_device_view_core const* __restrict__ inputs,
                              column_device_view_core const* __restrict__ filter_inputs,
                              mutable_column_device_view_core const* __restrict__ outputs,
                              size_type* __restrict__ null_counts,
                              size_type blocks_per_segment,
                              void const* __restrict__ partials,
                              void* __restrict__ results,
                              void* __restrict__ scratch,
                              detail::packed_evaluation_status* __restrict__ status)
{
  CUDF_KERNEL_INSTANCE(phase,
                       finalize_inline,
                       num_segments,
                       offsets,
                       inputs,
                       filter_inputs,
                       outputs,
                       null_counts,
                       blocks_per_segment,
                       static_cast<CUDF_REDUCE_STATE const*>(partials),
                       static_cast<CUDF_REDUCE_STATE*>(results),
                       static_cast<CUDF_REDUCE_STATE*>(scratch),
                       status,
                       __cudf_reduce_init,
                       __cudf_reduce_filter,
                       __cudf_reduce_update,
                       __cudf_reduce_merge,
                       __cudf_reduce_finalize);
}

}  // extern "C"

}  // namespace cudf
