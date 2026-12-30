/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cudf/detail/codec_null_mask.hpp>
#include <cudf/detail/encoded_column_device_view.cuh>

#include <cuda/std/algorithm.min.h>
#include <cuda/std/cstdint>

#include <jit/column_tile.cuh>

namespace cudf::tile {

template <typename Accessors>
struct load_inputs {
  // All block threads participate. Tiling offsets are relative to shared.
  // Decoder scratch must not overlap the staged values or validity.
  static __device__ void run(encoded_column_device_view const* __restrict__ columns,
                             uint32_t const* __restrict__ varying,
                             column_tile const* __restrict__ tile,
                             int64_t first,
                             int64_t size,
                             void* __restrict__ shared,
                             void* __restrict__ scratch,
                             bool load_values,
                             bool load_validity)
  {
    Accessors::map([&]<typename... A> {
      auto load = [&]<typename IndexedAccessor> {
        using Accessor   = typename IndexedAccessor::type;
        auto* input      = static_cast<Accessor const*>(columns + IndexedAccessor::index);
        auto& layout     = tile[IndexedAccessor::index];
        auto varies      = codec::detail::test_mask(varying, IndexedAccessor::index);
        auto input_first = int64_t{varies} * first;
        auto input_size  = varies ? size : cuda::std::min(size, int64_t{1});

        if constexpr (Accessor::value_tile_dim > 1) {
          if (load_values) {
            using value_type = typename Accessor::value_type;
            auto* decoded =
              reinterpret_cast<value_type*>(static_cast<char*>(shared) + layout.values_offset);

            for (int64_t offset = 0; offset < input_size; offset += layout.value_rows_per_tile) {
              auto count = cuda::std::min<int64_t>(layout.value_rows_per_tile, input_size - offset);
              input->tiled_decode_value(layout.value_rows_per_tile,
                                        blockDim.x,
                                        input_first + offset,
                                        count,
                                        scratch,
                                        decoded + offset);
              __syncthreads();
            }

            if (!varies) {
              for (int64_t i = threadIdx.x + 1; i < size; i += blockDim.x) {
                decoded[i] = decoded[0];
              }
              __syncthreads();
            }
          }
        }

        if constexpr (Accessor::validity_tile_dim > 1) {
          if (load_validity) {
            auto* validity =
              reinterpret_cast<bool*>(static_cast<char*>(shared) + layout.validity_offset);

            for (int64_t offset = 0; offset < input_size; offset += layout.validity_rows_per_tile) {
              auto count =
                cuda::std::min<int64_t>(layout.validity_rows_per_tile, input_size - offset);
              input->tiled_decode_validity(layout.validity_rows_per_tile,
                                           blockDim.x,
                                           input_first + offset,
                                           count,
                                           scratch,
                                           validity + offset);
              __syncthreads();
            }

            if (!varies) {
              for (int64_t i = threadIdx.x + 1; i < size; i += blockDim.x) {
                validity[i] = validity[0];
              }
            }

            __syncthreads();
          }
        }
      };

      (load.template operator()<A>(), ...);
    });
  }
};

}  // namespace cudf::tile
