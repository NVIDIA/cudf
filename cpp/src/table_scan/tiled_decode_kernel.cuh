/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cudf/detail/accessors.cuh>
#include <cudf/detail/encoded_column_device_view.cuh>
#include <cudf/detail/utilities/cuda.cuh>
#include <cudf/encoded_type.hpp>

#include <cuda/std/algorithm.min.h>
#include <cuda/std/cstdint>

#include <jit/column_output.cuh>
#include <jit/column_tile.cuh>
#include <jit/tile/functions/load_inputs.cuh>
#include <jit/tile/functions/pack_bools.cuh>
#include <jit/tile/functions/reduce.cuh>
#include <jit/tiled_column_view.cuh>
#include <jit/type_list.cuh>

namespace cudf::detail {

template <typename InputAccessor>
  requires concepts::encoded_value<typename InputAccessor::value_type>
__device__ void tiled_decode_kernel(encoded_column_device_view const* __restrict__ input,
                                    uint32_t const* __restrict__ varying,
                                    column_tile const* __restrict__ tile,
                                    int64_t rows,
                                    int64_t rows_per_tile,
                                    column_output* __restrict__ output,
                                    int64_t scratch_offset)
{
  using In = jit::type_list<indexed<0, InputAccessor>>;
  using T  = typename InputAccessor::value_type;

  extern __shared__ __align__(16) char shared[];
  auto first    = static_cast<int64_t>(blockIdx.x) * rows_per_tile;
  auto count    = cuda::std::min<int64_t>(rows_per_tile, rows - first);
  void* scratch = shared + scratch_offset;

  cudf::tile::load_inputs<In>::run(input,
                                   varying,
                                   tile,
                                   first,
                                   count,
                                   shared,
                                   scratch,
                                   output->values != nullptr,
                                   output->validity != nullptr);
  cudf::tiled_column_view<InputAccessor> column{static_cast<InputAccessor const*>(input),
                                                tile,
                                                shared,
                                                first,
                                                codec::detail::test_mask(varying, 0)};
  int64_t thread_null_count = 0;
  column_output::sizing thread_sizes{};

  for (int64_t offset = 0; offset < count; offset += blockDim.x) {
    auto i     = offset + threadIdx.x;
    bool valid = i < count && (output->validity == nullptr || column.is_valid(i));

    if (i < count && output->values != nullptr) {
      auto value = column.element(i);
      output->write(first + i, &value);
      if constexpr (concepts::string_view<T>) {
        thread_sizes.string.chars += varlen_size(value);
      } else if constexpr (concepts::values_view<T>) {
        if constexpr (concepts::string_view<typename T::value_type>) {
          thread_sizes.string_list.elements += varlen_size(value);
          thread_sizes.string_list.chars += value.chars_size();
        } else {
          thread_sizes.list.elements += varlen_size(value);
        }
      }
    }

    if (output->validity != nullptr) {
      auto participation_mask = __ballot_sync(0xffffffff, i < count);
      thread_null_count += cudf::tile::pack_bools::run(
        i < count ? first + i : first, valid, participation_mask, output->validity);
    }
  }

  if (output->validity != nullptr) {
    cudf::tile::warp_reduce::null_count(thread_null_count, &output->null_count);
  }

  if constexpr (concepts::string_view<T>) {
    cudf::tile::warp_reduce::sum(thread_sizes.string.chars, &output->sizes.string.chars);
  } else if constexpr (concepts::values_view<T>) {
    if constexpr (concepts::string_view<typename T::value_type>) {
      cudf::tile::warp_reduce::sum(thread_sizes.string_list.elements,
                                   &output->sizes.string_list.elements);
      cudf::tile::warp_reduce::sum(thread_sizes.string_list.chars,
                                   &output->sizes.string_list.chars);
    } else {
      cudf::tile::warp_reduce::sum(thread_sizes.list.elements, &output->sizes.list.elements);
    }
  }
}

}  // namespace cudf::detail
