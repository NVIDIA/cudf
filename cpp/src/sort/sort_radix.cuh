/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cudf/types.hpp>

#include <cuda/std/cmath>
#include <cuda/std/tuple>

namespace cudf {
namespace detail {

/**
 * @brief Radix sort key for a floating-point value.
 *
 * The signed bias `s` is the most significant part of the key and is non-zero only for NaN values
 * (positive for ascending, negative for descending). For descending non-NaN values, `f` stores the
 * negated value so ascending radix sort produces descending order.
 */
template <typename F>
struct float_pair {
  size_type s;  // signed index bias for sorting NaNs
  F f;          // float value (negated for descending non-NaNs)
};

/**
 * @brief Decomposes a float_pair into its radix sort key parts for cub
 */
template <typename F>
struct float_decomposer {
  __device__ cuda::std::tuple<size_type&, F&> operator()(float_pair<F>& key) const
  {
    return {key.s, key.f};
  }
};

/**
 * @brief Builds an ascending-sortable float_pair radix sort key for row `idx`.
 *
 * Always sorting `float_pair<F>` in ascending order avoids instantiating CUB's descending
 * DeviceRadixSort kernels for `float_pair<float>` and `float_pair<double>`, reducing compile time
 * and binary size:
 * - Ascending: NaNs compare greater than all other values (`s = idx + 1 > 0`, preserving row
 *   order for stability); non-NaNs have `s = 0` and key `f`.
 * - Descending: NaNs sort first (`s = idx - size < 0`, preserving row order) and keep their
 *   original bit pattern; non-NaNs have `s = 0` and key `-f` (reversing finite order; CUB treats
 *   `-0.0` and `+0.0` as equal so stability preserves their original relative order).
 */
template <typename F>
struct float_to_pair_fn {
  F const* fs;
  size_type size;  // number of rows
  bool ascending;  // sort direction
  __device__ float_pair<F> operator()(size_type idx) const
  {
    auto const f = fs[idx];
    if (ascending) {
      auto const s = cuda::std::isnan(f) ? (idx + 1) : size_type{0};
      return float_pair<F>{s, f};
    }
    auto const is_nan = cuda::std::isnan(f);
    auto const s      = is_nan ? (idx - size) : size_type{0};
    return float_pair<F>{s, is_nan ? f : -f};
  }
};

/**
 * @brief Restores the original floating-point value from a sorted `float_pair`.
 *
 * Undoes the descending negation applied by `float_to_pair_fn` (NaNs were not negated).
 */
template <typename F>
struct pair_to_float_fn {
  bool ascending;
  __device__ F operator()(float_pair<F> const& p) const
  {
    return (ascending || cuda::std::isnan(p.f)) ? p.f : -p.f;
  }
};

}  // namespace detail
}  // namespace cudf
