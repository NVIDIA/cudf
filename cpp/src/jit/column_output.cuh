/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cudf/fixed_point/fixed_point.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/concepts.hpp>

#include <cuda/std/cstdint>

namespace cudf {

template <concepts::string_view T>
[[nodiscard]] CUDF_HOST_DEVICE int64_t varlen_size(T const& value)
{
  return value.size_bytes();
}

template <concepts::values_view T>
[[nodiscard]] CUDF_HOST_DEVICE int64_t varlen_size(T const& value)
{
  return value.size();
}

struct column_output {
  union sizing {
    struct {
      int64_t parent;
      int64_t child;
    } all{};
    struct {
    } fixed_width;
    struct {
      int64_t chars;
    } string;
    struct {
      int64_t elements;
    } list;
    struct {
      int64_t elements;
      int64_t chars;
    } string_list;
  };

  // TODO: Compile with NVRTC --dlink-time-opt --gen-opt-lto and link with nvJitLink -lto -O3
  // to preserve restricted-pointer load reuse through LTO.
  template <typename T>
  __device__ void write(int64_t row, T const* __restrict__ value) const
  {
    if constexpr (concepts::fixed_point<T>) {
      auto repr = value->value();
      write(row, &repr);
    } else {
      // A restricted parameter gives the compiler alias information that a pointer member does not.
      [&](T* __restrict__ output) {
        output[row] = *value;
      }(static_cast<T*>(values));
    }
  }

  template <concepts::index_type IndexType>
  __device__ void write_index(int64_t row, int64_t index) const
  {
    auto value = static_cast<IndexType>(index);
    write(row, &value);
  }

  void* __restrict__ values;
  uint32_t* __restrict__ validity;
  int64_t null_count;
  sizing sizes;
};

}  // namespace cudf
