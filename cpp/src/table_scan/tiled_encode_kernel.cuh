/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cudf/detail/accessors.cuh>
#include <cudf/encoded_type.hpp>

#include <cuda/std/algorithm.min.h>

#include <jit/tile/functions/load_inputs.cuh>
#include <jit/tiled_column_view.cuh>
#include <jit/type_list.cuh>

namespace cudf::detail {

template <typename InputAccessor, int32_t TileDim, typename Encode>
  requires concepts::encoded_value<typename InputAccessor::value_type>
__device__ void tiled_encode_kernel(encoded_column_device_view const* __restrict__ input,
                                    uint32_t const* __restrict__ varying,
                                    column_tile const* __restrict__ tile,
                                    int64_t rows,
                                    int64_t rows_per_tile,
                                    int64_t first_tile,
                                    int64_t lookahead_rows,
                                    void* __restrict__ output,
                                    int64_t values_offset,
                                    int64_t scratch_offset,
                                    Encode&& encode)
{
  using In = jit::type_list<indexed<0, InputAccessor>>;
  using T  = typename InputAccessor::value_type;

  extern __shared__ __align__(16) char shared[];

  auto first       = (first_tile + static_cast<int64_t>(blockIdx.x)) * rows_per_tile;
  auto remaining   = (rows - lookahead_rows) - first;
  auto count       = cuda::std::min(rows_per_tile, remaining);
  auto input_count = count + lookahead_rows;
  void* scratch    = shared + scratch_offset;

  cudf::tile::load_inputs<In>::run(
    input, varying, tile, first, input_count, shared, scratch, true, false);

  cudf::tiled_column_view<InputAccessor> column{static_cast<InputAccessor const*>(input),
                                                tile,
                                                shared,
                                                first,
                                                codec::detail::test_mask(varying, 0)};
  auto values_count = TileDim > 1 ? input_count : count;

  for (int64_t i = threadIdx.x; i < values_count; i += blockDim.x) {
    if constexpr (TileDim > 1) {
      if constexpr (concepts::fixed_point<T>) {
        reinterpret_cast<typename T::rep*>(shared + values_offset)[i] = column.element(i).value();
      } else if constexpr (InputAccessor::value_tile_dim == 1) {
        reinterpret_cast<T*>(shared + values_offset)[i] = column.element(i);
      }
    } else {
      auto value = column.element(i);

      if constexpr (concepts::fixed_point<T>) {
        auto repr = value.value();
        encode(1, TileDim, &repr, first + i, 1, nullptr, output);
      } else {
        encode(1, TileDim, &value, first + i, 1, nullptr, output);
      }
    }
  }

  if constexpr (TileDim > 1) {
    __syncthreads();
    encode(rows_per_tile, TileDim, shared + values_offset, first, count, scratch, output);
  }
}

}  // namespace cudf::detail
