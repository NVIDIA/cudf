/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cudf/detail/operators/aggregations/moments.cuh>
#include <cudf/detail/operators/arithmetic.cuh>
#include <cudf/detail/operators/comparison.cuh>
#include <cudf/strings/string_view.cuh>
#include <cudf/types.hpp>
#include <cudf/utilities/concepts.hpp>

#include <cuda/std/bit>
#include <cuda/std/cmath>
#include <cuda/std/functional>
#include <cuda/std/limits>
#include <cuda/std/optional>
#include <cuda/std/tuple>
#include <cuda/std/type_traits>

namespace cudf::detail::ops::aggregations {

/// A null accumulator represents an empty sum and preserves the first decimal value's scale.
template <typename T>
struct sum {
  __device__ static auto init() { return cuda::std::make_tuple(cuda::std::optional<T>{}); }

  template <typename Input>
  __device__ static auto update(cuda::std::optional<T> total, Input value)
  {
    auto next = static_cast<T>(value);
    if (total.has_value()) {
      if constexpr (cuda::std::is_integral_v<T> && cuda::std::is_signed_v<T>) {
        using unsigned_type = cuda::std::make_unsigned_t<T>;
        auto wrapped        = static_cast<unsigned_type>(static_cast<unsigned_type>(total.value()) +
                                                  static_cast<unsigned_type>(next));
        next                = cuda::std::bit_cast<T>(wrapped);
      } else {
        next = add(total.value(), next);
      }
    }
    return cuda::std::make_tuple(cuda::std::optional<T>{next});
  }

  __device__ static auto merge(cuda::std::optional<T> total, cuda::std::optional<T> other)
  {
    return other ? update(total, *other) : cuda::std::make_tuple(total);
  }

  __device__ static auto finalize(cuda::std::optional<T> total)
  {
    return cuda::std::make_tuple(total);
  }
};

template <typename T, typename Op>
struct bitwise : sum<T> {
  __device__ static auto update(cuda::std::optional<T> state, T value)
  {
    return cuda::std::make_tuple(cuda::std::optional<T>{state ? Op{}(*state, value) : value});
  }

  __device__ static auto merge(cuda::std::optional<T> state, cuda::std::optional<T> other)
  {
    return other ? update(state, *other) : cuda::std::make_tuple(state);
  }
};
template <typename T>
using bit_and = bitwise<T, cuda::std::bit_and<T>>;
template <typename T>
using bit_or = bitwise<T, cuda::std::bit_or<T>>;
template <typename T>
using bit_xor = bitwise<T, cuda::std::bit_xor<T>>;

template <bool IncludeNulls>
struct count {
  __device__ static auto init() { return cuda::std::make_tuple(size_type{0}); }

  template <typename T>
  __device__ static auto update(size_type count, cuda::std::optional<T> value)
  {
    return cuda::std::make_tuple(count + (IncludeNulls || value.has_value()));
  }

  __device__ static auto merge(size_type count, size_type other)
  {
    return cuda::std::make_tuple(count + other);
  }

  __device__ static auto finalize(size_type count) { return cuda::std::make_tuple(count); }
};

template <bool All>
struct logical : sum<bool> {
  template <typename T>
  __device__ static auto update(cuda::std::optional<bool> state, T value)
  {
    auto bit = static_cast<bool>(value);
    return cuda::std::make_tuple(
      cuda::std::optional<bool>{state ? (All ? *state && bit : *state || bit) : bit});
  }

  __device__ static auto merge(cuda::std::optional<bool> state, cuda::std::optional<bool> other)
  {
    return other ? update(state, *other) : cuda::std::make_tuple(state);
  }
};

template <bool Minimum, typename T>
struct extremum : sum<T> {
  __device__ static T select(T a, T b)
  {
    if constexpr (cuda::std::is_floating_point_v<T>) {
      if constexpr (Minimum) {
        return cudf::detail::ieee_minimum(a, b);
      } else {
        return cudf::detail::ieee_maximum(a, b);
      }
    } else {
      return Minimum ? (a < b ? a : b) : (a > b ? a : b);
    }
  }

  __device__ static auto update(cuda::std::optional<T> state, T value)
  {
    return cuda::std::make_tuple(
      cuda::std::optional<T>{state ? select(*state, value) : select(value, value)});
  }

  __device__ static auto merge(cuda::std::optional<T> state, cuda::std::optional<T> other)
  {
    return other ? update(state, *other) : cuda::std::make_tuple(state);
  }
};

template <typename T>
struct mean {
  __device__ static auto init()
  {
    return cuda::std::make_tuple(cuda::std::optional<T>{}, size_type{0});
  }

  template <typename Input>
  __device__ static auto update(cuda::std::optional<T> total, size_type count, Input value)
  {
    return cuda::std::make_tuple(cuda::std::get<0>(sum<T>::update(total, value)), count + 1);
  }

  __device__ static auto merge(cuda::std::optional<T> total,
                               size_type count,
                               cuda::std::optional<T> other,
                               size_type n)
  {
    return cuda::std::make_tuple(cuda::std::get<0>(sum<T>::merge(total, other)), count + n);
  }

  __device__ static auto denominator(size_type count)
  {
    if constexpr (cudf::concepts::fixed_point<T>) {
      return T{count, numeric::scale_type{0}};
    } else if constexpr (cudf::concepts::duration<T>) {
      return count;
    } else {
      return static_cast<T>(count);
    }
  }

  __device__ static auto finalize(cuda::std::optional<T> total, size_type count)
  {
    return cuda::std::make_tuple(
      count != 0 ? cuda::std::optional<T>{div(*total, denominator(count))} : cuda::std::nullopt);
  }
};

using m2 = moment2_state<double>;

template <int32_t Ddof, bool StandardDeviation>
struct variance : m2 {
  __device__ static auto finalize(double, double m2, size_type count)
  {
    cuda::std::optional<double> result;
    if (count > 0 && count > Ddof) {
      auto value = m2 / (static_cast<double>(count) - Ddof);
      result     = StandardDeviation ? cuda::std::sqrt(value) : value;
    }
    return cuda::std::make_tuple(result);
  }
};

/// Pairwise-complete CGL covariance state; marginal M2 states also provide Pearson correlation.
template <int32_t Ddof, bool Pearson>
struct covariance {
  __device__ static auto init()
  {
    return cuda::std::make_tuple(0.0, 0.0, 0.0, 0.0, 0.0, size_type{0});
  }

  __device__ static auto merge(double mean_x,
                               double mean_y,
                               double cross,
                               double m2_x,
                               double m2_y,
                               size_type m,
                               double other_x,
                               double other_y,
                               double other_cross,
                               double other_m2_x,
                               double other_m2_y,
                               size_type n)
  {
    if (n == 0) { return cuda::std::make_tuple(mean_x, mean_y, cross, m2_x, m2_y, m); }
    if (m == 0) {
      return cuda::std::make_tuple(other_x, other_y, other_cross, other_m2_x, other_m2_y, n);
    }
    auto dx         = other_x - mean_x;
    auto dy         = other_y - mean_y;
    auto correction = dx * (dy * static_cast<double>(n) / (static_cast<double>(m) + n)) * m;
    cross           = cuda::std::isfinite(mean_x) && cuda::std::isfinite(mean_y) &&
                cuda::std::isfinite(other_x) && cuda::std::isfinite(other_y)
                        ? cross + other_cross + correction
                        : cuda::std::numeric_limits<double>::quiet_NaN();
    auto x          = m2::merge(mean_x, m2_x, m, other_x, other_m2_x, n);
    auto y          = m2::merge(mean_y, m2_y, m, other_y, other_m2_y, n);
    return cuda::std::make_tuple(cuda::std::get<0>(x),
                                 cuda::std::get<0>(y),
                                 cross,
                                 cuda::std::get<1>(x),
                                 cuda::std::get<1>(y),
                                 cuda::std::get<2>(x));
  }

  template <typename X, typename Y>
  __device__ static auto update(
    double mean_x, double mean_y, double cross, double m2_x, double m2_y, size_type count, X x, Y y)
  {
    return merge(mean_x,
                 mean_y,
                 cross,
                 m2_x,
                 m2_y,
                 count,
                 static_cast<double>(x),
                 static_cast<double>(y),
                 0.0,
                 0.0,
                 0.0,
                 1);
  }

  __device__ static auto finalize(
    double, double, double cross, double m2_x, double m2_y, size_type count)
  {
    cuda::std::optional<double> result;
    if (count > 0 && count > Ddof) {
      if constexpr (Pearson) {
        result = cross / cuda::std::sqrt(m2_x) / cuda::std::sqrt(m2_y);
      } else {
        result = cross / (static_cast<double>(count) - Ddof);
      }
    }
    return cuda::std::make_tuple(result);
  }
};

}  // namespace cudf::detail::ops::aggregations
