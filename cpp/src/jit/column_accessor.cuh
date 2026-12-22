/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cudf/column/column_device_view_base.cuh>
#include <cudf/types.hpp>

#include <cuda/std/optional>
#include <cuda/std/type_traits>

namespace cudf {
namespace jit {

template <int32_t Index, typename Element, bool AsScalar, int32_t TableIndex>
struct column_accessor {
  static constexpr int32_t index       = Index;
  using element_type                   = Element;
  static constexpr bool as_scalar      = AsScalar;
  static constexpr int32_t table_index = TableIndex;

  static constexpr bool is_inplace_output = concepts::mutable_string_view<element_type>;
  static constexpr bool is_index_input    = concepts::index_input<element_type>;

  static __device__ constexpr size_type map_index(size_type row)
  {
    if constexpr (as_scalar) {
      return 0;
    } else {
      return row;
    }
  }

  static __device__ auto& column(auto const* __restrict__ columns) { return columns[index]; }

  static __device__ auto element(auto const* __restrict__ columns,
                                 size_type row,
                                 size_type segment = 0)
  {
    if constexpr (cuda::std::is_same_v<element_type, cudf::segment_index>) {
      return segment;
    } else if constexpr (is_index_input) {
      return row;
    } else {
      return columns[index].template element<element_type>(map_index(row));
    }
  }

  static __device__ bool is_null(auto const* __restrict__ columns, size_type row)
  {
    if constexpr (is_index_input) {
      return false;
    } else {
      return columns[index].is_null(map_index(row));
    }
  }

  static __device__ bool is_valid(auto const* __restrict__ columns, size_type row)
  {
    return !is_null(columns, row);
  }

  static __device__ auto nullable_element(auto const* __restrict__ columns,
                                          size_type row,
                                          size_type segment = 0)
  {
    if constexpr (is_index_input) {
      return element(columns, row, segment);
    } else {
      return columns[index].template nullable_element<element_type>(map_index(row));
    }
  }

  static __device__ void set_null_mask_word(auto const* __restrict__ columns,
                                            size_type word_index,
                                            bitmask_type word)
    requires(!as_scalar)
  {
    auto* mask = columns[index].null_mask();

    if (mask == nullptr) { return; }

    mask[word_index] = word;
  }

  template <bool Nullable>
  static __device__ auto get(auto const* __restrict__ columns, size_type row, size_type segment = 0)
  {
    if constexpr (Nullable) {
      return nullable_element(columns, row, segment);
    } else {
      return element(columns, row, segment);
    }
  }

  static __device__ void assign(auto const* __restrict__ columns, size_type row, auto value)
    requires(!as_scalar)
  {
    columns[index].template assign<element_type>(row, value);
  }

  static __device__ auto output_arg(auto const* __restrict__ columns, size_type row)
    requires(!as_scalar)
  {
    if constexpr (is_inplace_output) {
      return element(columns, row);
    } else if constexpr (is_repr_element<element_type>) {
      return typename element_type::value_type{};
    } else {
      return element_type{};
    }
  }

  static __device__ auto nullable_output_arg(auto const* __restrict__ columns, size_type row)
    requires(!as_scalar)
  {
    if constexpr (is_inplace_output) {
      return cuda::std::optional<element_type>(element(columns, row));
    } else if constexpr (is_repr_element<element_type>) {
      return cuda::std::optional<typename element_type::value_type>{};
    } else {
      return cuda::std::optional<element_type>{};
    }
  }

  template <bool Nullable>
  static __device__ auto get_output_arg(auto const* __restrict__ columns, size_type row)
    requires(!as_scalar)
  {
    if constexpr (Nullable) {
      return nullable_output_arg(columns, row);
    } else {
      return output_arg(columns, row);
    }
  }
};

}  // namespace jit
}  // namespace cudf
