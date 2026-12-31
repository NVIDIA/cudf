/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cuda/std/cstdint>
#include <cuda/std/optional>
#include <cuda/std/type_traits>

#include <jit/column_tile.cuh>

namespace cudf {

template <typename Accessor>
struct tiled_column_view {
  using value_type = typename Accessor::value_type;

  [[nodiscard]] __device__ int64_t project(int64_t row) const
  {
    return varying ? (first + row) : 0;
  }

  [[nodiscard]] __device__ bool is_valid(int64_t row) const
  {
    if constexpr (Accessor::validity_tile_dim > 1) {
      auto* validity =
        reinterpret_cast<bool const*>(static_cast<char const*>(shared) + tile->validity_offset);
      return validity[varying ? row : 0];
    } else {
      return column->is_valid(project(row));
    }
  }

  [[nodiscard]] __device__ value_type element(int64_t row) const
  {
    if constexpr (Accessor::value_tile_dim > 1) {
      return reinterpret_cast<value_type const*>(static_cast<char const*>(shared) +
                                                 tile->values_offset)[row];
    } else {
      return column->template get<false>(project(row));
    }
  }

  [[nodiscard]] __device__ auto nullable_element(int64_t row) const
  {
    if constexpr (cuda::std::is_same_v<value_type, void*>) {
      return element(row);
    } else if constexpr (Accessor::value_tile_dim == 1 && Accessor::validity_tile_dim == 1) {
      return column->template get<true>(project(row));
    } else {
      if (is_valid(row)) { return cuda::std::optional<value_type>{element(row)}; }

      return cuda::std::optional<value_type>{};
    }
  }

  template <bool Nullable>
  [[nodiscard]] __device__ auto get(int64_t row) const
  {
    if constexpr (Nullable) {
      return nullable_element(row);
    } else {
      return element(row);
    }
  }

  Accessor const* __restrict__ column;
  column_tile const* __restrict__ tile;
  void const* __restrict__ shared;
  int64_t first;
  bool varying;
};

}  // namespace cudf
