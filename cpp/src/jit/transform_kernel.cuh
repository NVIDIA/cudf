/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cudf/column/column_device_view_base.cuh>
#include <cudf/detail/accessors.cuh>
#include <cudf/detail/evaluation_status.hpp>
#include <cudf/detail/utilities/cuda.cuh>
#include <cudf/detail/utilities/integer_utils.hpp>
#include <cudf/errc.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/bit.hpp>
#include <cudf/utilities/concepts.hpp>

#include <cuda/std/algorithm.min.h>

#include <jit/column_accessor.cuh>
#include <jit/sync.cuh>
#include <jit/type_list.cuh>

namespace cudf::detail {

/**
 * @brief Applies a row operation using transform input and output accessors.
 *
 * `operation` is invoked as `operation(output_pointers..., input_values...)`.
 */
template <bool IsNullAware,
          typename InputAccessors,
          typename OutputAccessors,
          typename RowOperation>
__device__ void transform_kernel(size_type row_size,
                                 encoded_column_device_view const* __restrict__ input_cols,
                                 bitmask_type const* __restrict__ varying,
                                 bitmask_type const* __restrict__ stencil,
                                 mutable_column_device_view_core const* __restrict__ output_cols,
                                 packed_evaluation_status* __restrict__ status,
                                 RowOperation&& operation)
{
  constexpr bool direct_access =
    InputAccessors::all([&]<typename A>() {
      return concepts::rep_layout_compatible<typename A::type::value_type>;
    }) &&
    OutputAccessors::all(
      [&]<typename A>() { return concepts::rep_layout_compatible<typename A::element_type>; });

  int64_t const start  = int64_t{blockIdx.x} * blockDim.x + threadIdx.x;
  int64_t const stride = int64_t{blockDim.x} * gridDim.x;
  auto thread_status   = evaluation_status::success;

  if constexpr (!IsNullAware) {
    for (auto row_index = start; row_index < row_size; row_index += stride) {
      if (stencil != nullptr && !bit_is_set(stencil, row_index)) { continue; }

      if constexpr (direct_access) {
        InputAccessors::map([&]<typename... In> {
          OutputAccessors::map([&]<typename... Out> {
            auto const error = operation(
              (Out::column(output_cols).template data<typename Out::element_type>() + row_index)...,
              In::at(input_cols, varying, row_index)...);
            thread_status =
              cuda::std::min(thread_status, evaluation_status::make(error, row_index));
          });
        });
      } else {
        OutputAccessors::map([&]<typename... Out> {
          [&](auto... outs) {
            InputAccessors::map([&]<typename... In> {
              auto const error = operation(&outs..., In::at(input_cols, varying, row_index)...);
              (Out::assign(output_cols, row_index, outs), ...);
              thread_status =
                cuda::std::min(thread_status, evaluation_status::make(error, row_index));
            });
          }(Out::output_arg(output_cols, row_index)...);
        });
      }
    }
  } else {
    // Keep every lane in a warp on the same loop iteration when writing validity.
    auto const warp_padded_size = cudf::detail::round_up_safe<int64_t>(row_size, detail::warp_size);

    for (auto row_index = start; row_index < warp_padded_size; row_index += stride) {
      auto const active_mask = __ballot_sync(0xffff'ffffu, row_index < row_size);
      if (row_index >= row_size) { continue; }
      OutputAccessors::map([&]<typename... Out> {
        [&](auto... outs) {
          InputAccessors::map([&]<typename... In> {
            auto const status =
              operation(&outs..., In::template at<true>(input_cols, varying, row_index)...);
            // Null outputs are disengaged; the value written for those rows is undefined.
            (Out::assign(
               output_cols, row_index, outs.value_or(typename decltype(outs)::value_type{})),
             ...);
            (jit::warp_compact_validity<Out>(active_mask, output_cols, row_index, outs.has_value()),
             ...);
            thread_status =
              cuda::std::min(thread_status, evaluation_status::make(status, row_index));
          });
        }(Out::nullable_output_arg(output_cols, row_index)...);
      });
    }
  }

  if (thread_status == evaluation_status::success) { return; }

  atomicMin(status, thread_status);
}

}  // namespace cudf::detail
