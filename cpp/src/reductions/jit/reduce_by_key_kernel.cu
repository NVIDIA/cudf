/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "jit/column_accessor.cuh"
#include "jit/type_list.cuh"
#include "reductions/jit/reduce_by_key_kernel.cuh"

#include <cudf/column/column_device_view_base.cuh>
#include <cudf/types.hpp>

#pragma nv_hdrstop  // Generated kernel configuration and UDF declarations vary per compilation.

#include "reductions/jit/reduce_udf_abi.cuh"

namespace cudf::detail {

extern "C" __global__ void __cudf_kernel(
  keyed_reduce_phase phase,
  size_type num_rows,
  size_type num_groups,
  size_type num_partials,
  size_type chunks_per_group,
  encoded_column_device_view const* __restrict__ keys,
  __int128_t const* __restrict__ min_keys,
  __int128_t const* __restrict__ max_keys,
  encoded_column_device_view const* __restrict__ inputs,
  bitmask_type const* __restrict__ varying,
  encoded_column_device_view const* __restrict__ filter_inputs,
  bitmask_type const* __restrict__ filter_inputs_varying,
  mutable_column_device_view_core const* __restrict__ outputs,
  size_type* __restrict__ null_counts,
  void const* __restrict__ partials,
  void* __restrict__ results,
  packed_evaluation_status* __restrict__ status)
{
  CUDF_KERNEL_INSTANCE(phase,
                       num_rows,
                       num_groups,
                       num_partials,
                       chunks_per_group,
                       keys,
                       min_keys,
                       max_keys,
                       inputs,
                       varying,
                       filter_inputs,
                       filter_inputs_varying,
                       outputs,
                       null_counts,
                       static_cast<CUDF_REDUCE_STATE const*>(partials),
                       static_cast<CUDF_REDUCE_STATE*>(results),
                       status,
                       __cudf_reduce_init,
                       __cudf_reduce_filter,
                       __cudf_reduce_update,
                       __cudf_reduce_merge,
                       __cudf_reduce_finalize);
}

}  // namespace cudf::detail
