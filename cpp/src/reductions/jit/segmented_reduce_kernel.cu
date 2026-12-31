/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "jit/column_accessor.cuh"
#include "jit/type_list.cuh"
#include "reductions/jit/segmented_reduce_kernel.cuh"
#include "reductions/segment_chunk.hpp"

#include <cudf/column/column_device_view_base.cuh>
#include <cudf/types.hpp>

#include <cuda/std/cstdint>

#pragma nv_hdrstop  // Generated kernel configuration and UDF declarations vary per compilation.

#include "reductions/jit/reduce_udf_abi.cuh"

namespace cudf::detail {

extern "C" __global__ void __cudf_kernel(
  segmented_reduce_phase phase,
  int64_t num_items,
  size_type const* __restrict__ offsets,
  size_type const* __restrict__ scheduled_item_ids,
  segment_chunk const* __restrict__ chunk_ranges,
  size_type const* __restrict__ row_indices,
  encoded_column_device_view const* __restrict__ inputs,
  bitmask_type const* __restrict__ varying,
  encoded_column_device_view const* __restrict__ filter_inputs,
  bitmask_type const* __restrict__ filter_inputs_varying,
  mutable_column_device_view_core const* __restrict__ outputs,
  size_type* __restrict__ null_counts,
  void* __restrict__ partials,
  void* __restrict__ scratch,
  packed_evaluation_status* __restrict__ status)
{
  CUDF_KERNEL_INSTANCE(phase,
                       num_items,
                       offsets,
                       scheduled_item_ids,
                       chunk_ranges,
                       row_indices,
                       inputs,
                       varying,
                       filter_inputs,
                       filter_inputs_varying,
                       outputs,
                       null_counts,
                       static_cast<CUDF_REDUCE_STATE*>(partials),
                       static_cast<CUDF_REDUCE_STATE*>(scratch),
                       status,
                       __cudf_reduce_init,
                       __cudf_reduce_filter,
                       __cudf_reduce_update,
                       __cudf_reduce_merge,
                       __cudf_reduce_finalize);
}

}  // namespace cudf::detail
