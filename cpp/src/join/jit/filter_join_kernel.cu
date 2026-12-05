/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf/column/column_device_view_base.cuh>
#include <cudf/detail/evaluation_status.hpp>
#include <cudf/detail/utilities/grid_1d.cuh>
#include <cudf/errc.hpp>
#include <cudf/types.hpp>

#include <cuda/std/algorithm.min.h>
#include <cuda/std/limits>
#include <cuda/std/optional>

#include <jit/column_accessor.cuh>
#include <jit/type_list.cuh>

#pragma nv_hdrstop  // The above headers are used by the kernel below and need to be included before
                    // it. Each UDF will have a different kernel_instance.cuh generated for it, so
                    // we need to put this pragma before including it to avoid PCH mismatch.

#include <cudf/detail/kernel_instance.cuh>

namespace cudf::join::jit {

// TODO: Create a JIT-compatible header for JoinNoMatch to avoid this duplication.
// This must match the definition in cudf/join/join.hpp
constexpr cudf::size_type JoinNoMatch = cuda::std::numeric_limits<cudf::size_type>::min();

template <bool is_null_aware, typename OutputType, typename Accessors, typename RowOperation>
__device__ void filter_join_kernel(cudf::thread_index_type num_pairs,
                                   cudf::size_type const* __restrict__ left_indices,
                                   cudf::size_type const* __restrict__ right_indices,
                                   cudf::column_device_view_core const* __restrict__ columns,
                                   bool* __restrict__ predicate_results,
                                   detail::packed_evaluation_status* __restrict__ status,
                                   RowOperation&& operation)
{
  auto const start  = cudf::detail::grid_1d::global_thread_id();
  auto const stride = cudf::detail::grid_1d::grid_stride();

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
    size_type const indices[]{left_row, right_row, static_cast<size_type>(i)};

    if constexpr (is_null_aware) {
      // Null-aware path: pass optional<T> inputs, get optional<bool> result
      cuda::std::optional<OutputType> result{false};
      auto row_status = Accessors::map([&]<typename... A>() {
        return operation(
          left_row, right_row, &result, A::nullable_element(columns, indices[A::table_index])...);
      });
      thread_status =
        cuda::std::min(thread_status, detail::evaluation_status::make(row_status, left_row));
      predicate_results[i] = result.has_value() && result.value();
    } else {
      // Non-null-aware path: if any input is null, predicate is false
      auto any_null = Accessors::map(
        [&]<typename... A>() { return (A::is_null(columns, indices[A::table_index]) || ...); });
      if (any_null) {
        predicate_results[i] = false;
        continue;
      }
      OutputType result = false;
      auto row_status   = Accessors::map([&]<typename... A>() {
        return operation(
          left_row, right_row, &result, A::element(columns, indices[A::table_index])...);
      });
      thread_status =
        cuda::std::min(thread_status, detail::evaluation_status::make(row_status, left_row));
      predicate_results[i] = result;
    }
  }

  if (thread_status == detail::evaluation_status::success) { return; }

  atomicMin(reinterpret_cast<unsigned long long*>(status), thread_status);
}

}  // namespace cudf::join::jit

namespace cudf {

extern "C" {

using transform_udf_type = CUDF_TRANSFORM_UDF_TYPE;

/// @brief UDF entry point for the kernel.
__device__ transform_udf_type cudf_transform_udf;

/// @brief The entry point for the kernel. C-ABI is used to reference the kernel independent of ABI
/// mangling.
__global__ void cudf_kernel_entry(thread_index_type num_pairs,
                                  size_type const* __restrict__ left_indices,
                                  size_type const* __restrict__ right_indices,
                                  column_device_view_core const* __restrict__ columns,
                                  bool* __restrict__ predicate_results,
                                  detail::packed_evaluation_status* __restrict__ status)
{
  CUDF_KERNEL_INSTANCE(num_pairs,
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
