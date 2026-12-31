/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <jit/pch.cuh>

// Keep per-instance definitions outside the shared PCH.
#pragma nv_hdrstop

#include <cudf/detail/kernel_instance.cuh>

namespace cudf::join::jit {

// TODO: Create a JIT-compatible header for JoinNoMatch to avoid this duplication.
// This must match the definition in cudf/join/join.hpp
constexpr cudf::size_type JoinNoMatch = cuda::std::numeric_limits<cudf::size_type>::min();

template <bool is_null_aware, typename Accessors, typename RowOperation>
__device__ void filter_join_kernel(int64_t num_pairs,
                                   cudf::size_type const* __restrict__ left_indices,
                                   cudf::size_type const* __restrict__ right_indices,
                                   encoded_column_device_view const* __restrict__ left,
                                   bitmask_type const* __restrict__ left_varying,
                                   encoded_column_device_view const* __restrict__ right,
                                   bitmask_type const* __restrict__ right_varying,
                                   encoded_column_device_view const* __restrict__ extra,
                                   bitmask_type const* __restrict__ extra_varying,
                                   bool* __restrict__ predicate_results,
                                   detail::packed_evaluation_status* __restrict__ status,
                                   RowOperation&& operation)
{
  int64_t const start  = int64_t{blockIdx.x} * blockDim.x + threadIdx.x;
  int64_t const stride = int64_t{blockDim.x} * gridDim.x;

  auto thread_status = detail::evaluation_status::success;

  for (auto i = start; i < num_pairs; i += stride) {
    auto const left_row  = left_indices[i];
    auto const right_row = right_indices[i];
    // Skip if either index is JoinNoMatch
    if (left_row == JoinNoMatch || right_row == JoinNoMatch) {
      predicate_results[i] = false;
      continue;
    }

    // Row of each accessor's table: left (0), right (1), or the pair index for extra inputs (2).
    int64_t const indices[]{left_row, right_row, i};
    encoded_column_device_view const* const columns[]{left, right, extra};
    bitmask_type const* const varying[]{left_varying, right_varying, extra_varying};

    if constexpr (!is_null_aware) {
      auto any_null = Accessors::any([&]<typename A> {
        return !A::type::validity_at(columns[A::index], varying[A::index], indices[A::index]);
      });
      if (any_null) {
        predicate_results[i] = false;
        continue;
      }
    }

    cudf::jit::predication<is_null_aware> result;
    auto row_status = Accessors::map([&]<typename... A>() {
      return operation(&result.value,
                       A::type::template at<is_null_aware>(
                         columns[A::index], varying[A::index], indices[A::index])...);
    });
    thread_status =
      cuda::std::min(thread_status, detail::evaluation_status::make(row_status, left_row));
    predicate_results[i] = result.unwrap();
  }

  if (thread_status == detail::evaluation_status::success) { return; }

  atomicMin(status, thread_status);
}

}  // namespace cudf::join::jit

namespace cudf {

extern "C" {

using transform_udf_type = CUDF_TRANSFORM_UDF_TYPE;

/// @brief UDF entry point for the kernel.
__device__ transform_udf_type __cudf_transform;

/// @brief The entry point for the kernel. C-ABI is used to reference the kernel independent of ABI
/// mangling.
__global__ void __cudf_kernel(int64_t num_pairs,
                              size_type const* __restrict__ left_indices,
                              size_type const* __restrict__ right_indices,
                              encoded_column_device_view const* __restrict__ left,
                              bitmask_type const* __restrict__ left_varying,
                              encoded_column_device_view const* __restrict__ right,
                              bitmask_type const* __restrict__ right_varying,
                              encoded_column_device_view const* __restrict__ extra,
                              bitmask_type const* __restrict__ extra_varying,
                              bool* __restrict__ predicate_results,
                              detail::packed_evaluation_status* __restrict__ status)
{
  CUDF_KERNEL_INSTANCE(num_pairs,
                       left_indices,
                       right_indices,
                       left,
                       left_varying,
                       right,
                       right_varying,
                       extra,
                       extra_varying,
                       predicate_results,
                       status,
                       __cudf_transform);
}
}

}  // namespace cudf
