/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cudf/column/column_device_view_base.cuh>
#include <cudf/detail/evaluation_status.hpp>
#include <cudf/detail/utilities/cuda.cuh>
#include <cudf/detail/utilities/grid_1d.cuh>
#include <cudf/detail/utilities/integer_utils.hpp>
#include <cudf/errc.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/bit.hpp>

#include <cuda/std/algorithm.min.h>

#include <jit/column_accessor.cuh>
#include <jit/sync.cuh>
#include <jit/type_list.cuh>

namespace cudf::detail {

// Every block contains complete warps. Only thread 0 receives the result;
// the final barrier allows the next reduction to reuse its shared storage.
template <typename T, typename WarpReduce>
__device__ T block_reduce(T value, T identity, WarpReduce warp_reduce)
{
  __shared__ T warp_results[detail::warp_size];
  auto const lane   = threadIdx.x % detail::warp_size;
  auto const warp   = threadIdx.x / detail::warp_size;
  auto const result = warp_reduce(value);
  if (lane == 0) { warp_results[warp] = result; }
  __syncthreads();

  auto block_result = identity;
  if (warp == 0) {
    value        = lane < blockDim.x / detail::warp_size ? warp_results[lane] : identity;
    block_result = warp_reduce(value);
  }
  __syncthreads();
  return block_result;
}

// Intrinsics avoid CUB's CUDA runtime type dependencies in NVRTC's --minimal mode.
__device__ inline size_type block_sum(size_type value)
{
  return block_reduce(value, size_type{0}, [](size_type value) {
#if __CUDA_ARCH__ >= 800
    return __reduce_add_sync(0xffff'ffffu, value);
#else
    for (int offset = detail::warp_size / 2; offset > 0; offset /= 2) {
      value += __shfl_down_sync(0xffff'ffffu, value, offset);
    }
    return value;
#endif
  });
}

__device__ inline packed_evaluation_status block_min(packed_evaluation_status value)
{
  return block_reduce(value, evaluation_status::success, [](packed_evaluation_status value) {
#if __CUDA_ARCH__ >= 800
    auto const high         = static_cast<uint32_t>(value >> 32);
    auto const minimum_high = __reduce_min_sync(0xffff'ffffu, high);
    // Preserve the complete packed ordering: only lanes with the smallest high word
    // contribute to the low-word minimum.
    auto const low = high == minimum_high ? static_cast<uint32_t>(value) : ~uint32_t{0};
    return (packed_evaluation_status{minimum_high} << 32) | __reduce_min_sync(0xffff'ffffu, low);
#else
    for (int offset = detail::warp_size / 2; offset > 0; offset /= 2) {
      value = cuda::std::min(value, __shfl_down_sync(0xffff'ffffu, value, offset));
    }
    return value;
#endif
  });
}

template <typename T>
inline constexpr bool is_fixed_width_repr_compatible =
  cudf::is_fixed_width<T>() && cudf::is_rep_layout_compatible<T>();

/**
 * @brief Applies a row operation using transform input and output accessors.
 *
 * `operation` is invoked as `operation(row, output_pointers..., input_values...)`.
 */
template <bool IsNullAware,
          typename InputAccessors,
          typename OutputAccessors,
          bool CountNulls,
          typename RowOperation>
__device__ void transform_kernel(size_type row_size,
                                 bitmask_type const* __restrict__ stencil,
                                 column_device_view_core const* __restrict__ input_cols,
                                 mutable_column_device_view_core const* __restrict__ output_cols,
                                 size_type* __restrict__ null_counts,
                                 packed_evaluation_status* __restrict__ status,
                                 RowOperation&& operation)
{
  if (grid_1d::global_thread_id(0, blockIdx.x, blockDim.x) >= row_size) { return; }

  constexpr auto all_fixed_width_repr_compatible = []<typename... A>() {
    return (is_fixed_width_repr_compatible<typename A::element_type> && ...);
  };
  constexpr bool direct_access = InputAccessors::map(all_fixed_width_repr_compatible) &&
                                 OutputAccessors::map(all_fixed_width_repr_compatible);

  auto const start   = grid_1d::global_thread_id();
  auto const stride  = grid_1d::grid_stride();
  auto thread_status = evaluation_status::success;

  // `row_index` is intentionally kept wide to reduce register pressure.
  // The row indexes are checked against the row sizes before use.
  // Both branches expand argument packs directly to avoid concatenated tuple types and
  // `cuda::std::apply` machinery, reducing frontend work, especially for JIT compilation.
  if constexpr (!IsNullAware) {
    for (auto row_index = start; row_index < row_size; row_index += stride) {
      if (stencil != nullptr && !bit_is_set(stencil, row_index)) { continue; }

      if constexpr (direct_access) {
        InputAccessors::map([&]<typename... In> {
          OutputAccessors::map([&]<typename... Out> {
            auto const status = operation(
              row_index,
              (Out::column(output_cols).template data<typename Out::element_type>() + row_index)...,
              In::column(input_cols)
                .template data<typename In::element_type>()[In::map_index(row_index)]...);
            thread_status =
              cuda::std::min(thread_status, evaluation_status::make(status, row_index));
          });
        });
      } else {
        OutputAccessors::map([&]<typename... Out> {
          [&](auto... outs) {
            InputAccessors::map([&]<typename... In> {
              auto const status =
                operation(row_index, &outs..., In::element(input_cols, row_index)...);
              (Out::assign(output_cols, row_index, outs), ...);

              thread_status =
                cuda::std::min(thread_status, evaluation_status::make(status, row_index));
            });
          }(Out::output_arg(output_cols, row_index)...);
        });
      }
    }
  } else {
    size_type thread_null_counts[OutputAccessors::size == 0 ? 1 : OutputAccessors::size]{};
    // Keep every lane in a warp on the same loop iteration when writing validity.
    auto const warp_padded_size =
      cudf::detail::round_up_safe<thread_index_type>(row_size, detail::warp_size);

    for (auto row_index = start; row_index < warp_padded_size; row_index += stride) {
      auto const active_mask = __ballot_sync(0xffff'ffffu, row_index < row_size);
      if (row_index >= row_size) { continue; }
      OutputAccessors::map([&]<typename... Out> {
        [&](auto... outs) {
          InputAccessors::map([&]<typename... In> {
            auto const status =
              operation(row_index, &outs..., In::nullable_element(input_cols, row_index)...);
            // Null outputs are disengaged; the value written for those rows is undefined.
            (Out::assign(
               output_cols, row_index, outs.value_or(typename decltype(outs)::value_type{})),
             ...);
            (jit::warp_compact_validity<Out>(active_mask, output_cols, row_index, outs.has_value()),
             ...);
            if constexpr (CountNulls) {
              ((thread_null_counts[Out::index] += !outs.has_value()), ...);
            }
            thread_status =
              cuda::std::min(thread_status, evaluation_status::make(status, row_index));
          });
        }(Out::nullable_output_arg(output_cols, row_index)...);
      });
    }
    if constexpr (CountNulls) {
      OutputAccessors::map([&]<typename... Out> {
        (
          [&] {
            auto const count = block_sum(thread_null_counts[Out::index]);
            if (threadIdx.x == 0) { atomicAdd(null_counts + Out::index, count); }
          }(),
          ...);
      });
    }
  }

  // This block-wide check keeps the 64-bit reduction off the successful path.
  if (!__syncthreads_or(thread_status != evaluation_status::success)) { return; }

  auto const block_status = block_min(thread_status);
  if (threadIdx.x == 0) { atomicMin(reinterpret_cast<unsigned long long*>(status), block_status); }
}

}  // namespace cudf::detail
