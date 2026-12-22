/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cudf/detail/operators/concepts.cuh>
#include <cudf/types.hpp>
#include <cudf/utilities/export.hpp>

#include <cuda/std/bit>
#include <cuda/std/cmath>
#include <cuda/std/concepts>
#include <cuda/std/cstdint>
#include <cuda/std/limits>
#include <cuda/std/optional>
#include <cuda/std/type_traits>

namespace CUDF_EXPORT cudf {
namespace detail {
// The NaN tests and comparisons in the IEEE 754 helpers below operate on the integer bit pattern
// rather than using floating-point instructions. On many GPUs (for example workstation and
// consumer parts) double-precision throughput is 1/32 to 1/64 of single-precision, and the extra
// FP64 instructions needed for the NaN and signed-zero checks made double min/max compute-bound:
// reductions, scans, and groupby were up to 2x slower than the memory-bound single compare they
// replace. Integer operations run at full rate on all GPUs.

/**
 * @brief Signed integer type with the same size as the floating-point type `T`
 */
template <typename T>
  requires(cuda::std::is_floating_point_v<T>)
using float_bits_t = cuda::std::conditional_t<sizeof(T) == sizeof(int32_t), int32_t, int64_t>;

/**
 * @brief Returns true if `value` is NaN
 *
 * The test uses integer operations on the bit pattern. This avoids double-precision instructions,
 * which have low throughput on many GPUs.
 */
template <typename T>
  requires(cuda::std::is_floating_point_v<T>)
CUDF_HOST_DEVICE inline bool is_nan_bits(T value)
{
  using I = float_bits_t<T>;
  auto constexpr inf_bits =
    static_cast<I>(sizeof(T) == 4 ? 0x7f80'0000LL : 0x7ff0'0000'0000'0000LL);
  return (cuda::std::bit_cast<I>(value) & cuda::std::numeric_limits<I>::max()) > inf_bits;
}

/**
 * @brief Maps a non-NaN floating-point value to a signed integer with the same ordering
 *
 * Negative values have their magnitude bits inverted, so integer comparison orders the keys as
 * the values, with -0 less than +0.
 */
template <typename T>
  requires(cuda::std::is_floating_point_v<T>)
CUDF_HOST_DEVICE inline float_bits_t<T> ordered_bits(T value)
{
  using I         = float_bits_t<T>;
  auto const bits = cuda::std::bit_cast<I>(value);
  return bits ^ ((bits >> (sizeof(I) * 8 - 1)) & cuda::std::numeric_limits<I>::max());
}

/**
 * @brief IEEE 754-2019 `minimum` of two floating-point values
 *
 * NaN propagates and -0 is less than +0, so the operation is associative and commutative and the
 * result does not depend on the evaluation order. A NaN result is always the canonical quiet NaN,
 * so its sign and payload do not depend on the evaluation order either. Only integer operations
 * are used.
 */
template <typename T>
  requires(cuda::std::is_floating_point_v<T>)
CUDF_HOST_DEVICE inline T ieee_minimum(T lhs, T rhs)
{
  if (is_nan_bits(lhs) || is_nan_bits(rhs)) { return cuda::std::numeric_limits<T>::quiet_NaN(); }
  return ordered_bits(lhs) <= ordered_bits(rhs) ? lhs : rhs;
}

/**
 * @brief IEEE 754-2019 `maximum` of two floating-point values
 *
 * NaN propagates and +0 is greater than -0, so the operation is associative and commutative and
 * the result does not depend on the evaluation order. A NaN result is always the canonical quiet
 * NaN, so its sign and payload do not depend on the evaluation order either. Only integer
 * operations are used.
 */
template <typename T>
  requires(cuda::std::is_floating_point_v<T>)
CUDF_HOST_DEVICE inline T ieee_maximum(T lhs, T rhs)
{
  if (is_nan_bits(lhs) || is_nan_bits(rhs)) { return cuda::std::numeric_limits<T>::quiet_NaN(); }
  return ordered_bits(lhs) >= ordered_bits(rhs) ? lhs : rhs;
}

/**
 * @brief `minimum` of two floating-point values with `nan_semantics::TOTALLY_ORDERED` ordering
 *
 * NaN is greater than every other value, so a NaN is returned only when both inputs are NaN.
 * In that case the canonical quiet NaN is returned so the result does not depend on the order
 * of the inputs. As in `ieee_minimum`, -0 is less than +0 and only integer operations are used.
 */
template <typename T>
  requires(cuda::std::is_floating_point_v<T>)
CUDF_HOST_DEVICE inline T totally_ordered_minimum(T lhs, T rhs)
{
  auto const lhs_nan = is_nan_bits(lhs);
  auto const rhs_nan = is_nan_bits(rhs);
  if (lhs_nan || rhs_nan) {
    if (lhs_nan && rhs_nan) { return cuda::std::numeric_limits<T>::quiet_NaN(); }
    return lhs_nan ? rhs : lhs;
  }
  return ordered_bits(lhs) <= ordered_bits(rhs) ? lhs : rhs;
}

/**
 * @brief Returns true if `lhs` is selected before `rhs` by `totally_ordered_minimum`
 *
 * NaN is selected after every other value, and the other values are ordered with -0 less than
 * +0. The equivalence classes are the same as for `ieee_extremum_precedes`: every NaN is
 * equivalent to every other NaN and any other value is equivalent only to itself. ARGMIN with
 * `nan_semantics::TOTALLY_ORDERED` uses it to select the row that holds the MIN result.
 */
template <typename T>
  requires(cuda::std::is_floating_point_v<T>)
CUDF_HOST_DEVICE inline bool totally_ordered_minimum_precedes(T lhs, T rhs)
{
  auto const lhs_nan = is_nan_bits(lhs);
  auto const rhs_nan = is_nan_bits(rhs);
  if (lhs_nan || rhs_nan) { return !lhs_nan && rhs_nan; }
  return ordered_bits(lhs) < ordered_bits(rhs);
}

/**
 * @brief Returns true if `lhs` is selected before `rhs` by `ieee_minimum` (`IsMinimum`) or
 * `ieee_maximum`
 *
 * NaN is selected before every other value, and the other values are ordered with -0 less than
 * +0. This is a strict weak ordering in which every NaN is equivalent to every other NaN and any
 * other value is equivalent only to itself. ARGMIN/ARGMAX use it to select the row that holds the
 * MIN/MAX result: `ieee_minimum(lhs, rhs)` returns `rhs` exactly when
 * `ieee_extremum_precedes<true>(rhs, lhs)`, and likewise for `ieee_maximum`.
 */
template <bool IsMinimum, typename T>
  requires(cuda::std::is_floating_point_v<T>)
CUDF_HOST_DEVICE inline bool ieee_extremum_precedes(T lhs, T rhs)
{
  auto const lhs_nan = is_nan_bits(lhs);
  auto const rhs_nan = is_nan_bits(rhs);
  if (lhs_nan || rhs_nan) { return lhs_nan && !rhs_nan; }
  return IsMinimum ? ordered_bits(lhs) < ordered_bits(rhs) : ordered_bits(rhs) < ordered_bits(lhs);
}

namespace ops {

/**
 * @brief Tests `a == b`.
 *
 * @tparam A Left operand type.
 * @tparam B Right operand type.
 * @param a Left operand.
 * @param b Right operand.
 */
template <typename A, typename B>
__device__ bool equal(A a, B b)
  requires(!nullable<A> && !nullable<B> && requires { a == b; })
{
  return a == b;
}

/**
 * @brief Tests `a != b`.
 *
 * @tparam A Left operand type.
 * @tparam B Right operand type.
 * @param a Left operand.
 * @param b Right operand.
 */
template <typename A, typename B>
__device__ bool not_equal(A a, B b)
  requires(!nullable<A> && !nullable<B> && requires { a != b; })
{
  return a != b;
}

/**
 * @brief Tests `a > b`.
 *
 * @tparam A Left operand type.
 * @tparam B Right operand type.
 * @param a Left operand.
 * @param b Right operand.
 */
template <typename A, typename B>
__device__ bool greater(A a, B b)
  requires(!nullable<A> && !nullable<B> && requires { a > b; })
{
  return a > b;
}

/**
 * @brief Tests `a >= b`.
 *
 * @tparam A Left operand type.
 * @tparam B Right operand type.
 * @param a Left operand.
 * @param b Right operand.
 */
template <typename A, typename B>
__device__ bool greater_equal(A a, B b)
  requires(!nullable<A> && !nullable<B> && requires { a >= b; })
{
  return a >= b;
}

/**
 * @brief Tests `a < b`.
 *
 * @tparam A Left operand type.
 * @tparam B Right operand type.
 * @param a Left operand.
 * @param b Right operand.
 */
template <typename A, typename B>
__device__ bool less(A a, B b)
  requires(!nullable<A> && !nullable<B> && requires { a < b; })
{
  return a < b;
}

/**
 * @brief Tests `a <= b`.
 *
 * @tparam A Left operand type.
 * @tparam B Right operand type.
 * @param a Left operand.
 * @param b Right operand.
 */
template <typename A, typename B>
__device__ bool less_equal(A a, B b)
  requires(!nullable<A> && !nullable<B> && requires { a <= b; })
{
  return a <= b;
}

/**
 * @brief Tests equality between two values for null-aware equality semantics.
 *
 * @tparam A Left operand type.
 * @tparam B Right operand type.
 * @param a Left operand.
 * @param b Right operand.
 */
template <typename A, typename B>
__device__ bool null_equal(A a, B b)
  requires(!nullable<A> && !nullable<B> && requires { a == b; })
{
  return a == b;
}

template <typename A, typename B>
__device__ bool null_equal(cuda::std::optional<A> a, cuda::std::optional<B> b)
  requires(!nullable<A> && !nullable<B> && requires { a == b; })
{
  return a == b;
}

/**
 * @brief Tests inequality, treating two null values as equal.
 *
 * @tparam A Left operand type.
 * @tparam B Right operand type.
 * @param a Left operand.
 * @param b Right operand.
 */
template <typename A, typename B>
__device__ bool null_not_equal(A a, B b)
  requires(!nullable<A> && !nullable<B> && requires { a != b; })
{
  return a != b;
}

template <typename A, typename B>
__device__ bool null_not_equal(cuda::std::optional<A> a, cuda::std::optional<B> b)
  requires(!nullable<A> && !nullable<B> && requires { null_equal(a, b); })
{
  return !null_equal(a, b);
}

namespace detail {

template <bool Maximum, typename A, typename B, typename C = cuda::std::common_type_t<A, B>>
__device__ C extreme(A a, B b)
  requires(!nullable<A> && !nullable<B> && requires(C lhs, C rhs) {
    lhs < rhs;
    lhs > rhs;
  })
{
  auto const lhs = static_cast<C>(a);
  auto const rhs = static_cast<C>(b);
  if constexpr (Maximum) {
    return lhs > rhs ? lhs : rhs;
  } else {
    return lhs < rhs ? lhs : rhs;
  }
}

template <bool Maximum, typename A, typename B, typename C = cuda::std::common_type_t<A, B>>
__device__ cuda::std::optional<C> null_extreme(cuda::std::optional<A> a, cuda::std::optional<B> b)
  requires requires { extreme<Maximum>(a.value(), b.value()); }
{
  if (a.has_value() && b.has_value()) { return extreme<Maximum>(*a, *b); }
  if (a.has_value()) { return static_cast<C>(*a); }
  if (b.has_value()) { return static_cast<C>(*b); }
  return cuda::std::nullopt;
}

}  // namespace detail

/**
 * @brief Returns the greater operand, or the non-null operand when only one is valid.
 *
 * Two null operands produce null. Equal or unordered valid operands select the right operand.
 *
 * @tparam A Left operand type.
 * @tparam B Right operand type.
 * @param a Left operand.
 * @param b Right operand.
 */
template <typename A, typename B>
__device__ auto null_max(A a, B b) -> decltype(detail::extreme<true>(a, b))
{
  return detail::extreme<true>(a, b);
}

template <typename A, typename B>
__device__ auto null_max(cuda::std::optional<A> a, cuda::std::optional<B> b)
  -> decltype(detail::null_extreme<true>(a, b))
{
  return detail::null_extreme<true>(a, b);
}

/**
 * @brief Returns the lesser operand, or the non-null operand when only one is valid.
 *
 * Two null operands produce null. Equal or unordered valid operands select the right operand.
 *
 * @tparam A Left operand type.
 * @tparam B Right operand type.
 * @param a Left operand.
 * @param b Right operand.
 */
template <typename A, typename B>
__device__ auto null_min(A a, B b) -> decltype(detail::extreme<false>(a, b))
{
  return detail::extreme<false>(a, b);
}

template <typename A, typename B>
__device__ auto null_min(cuda::std::optional<A> a, cuda::std::optional<B> b)
  -> decltype(detail::null_extreme<false>(a, b))
{
  return detail::null_extreme<false>(a, b);
}

// The functions below implement `nan_semantics::TOTALLY_ORDERED` comparisons: NaNs are equal to
// each other and greater than every other value. Non-floating-point operands compare as usual.

/**
 * @brief Returns true if `value` is a floating-point NaN
 */
template <typename T>
__device__ inline bool is_nan_value(T value)
{
  if constexpr (cuda::std::floating_point<T>) {
    return cuda::std::isnan(value);
  } else {
    return false;
  }
}

template <typename A, typename B>
__device__ bool totally_ordered_equal(A a, B b)
  requires(!nullable<A> && !nullable<B> && requires { a == b; })
{
  auto const a_nan = is_nan_value(a);
  auto const b_nan = is_nan_value(b);
  return (a_nan || b_nan) ? (a_nan && b_nan) : (a == b);
}

template <typename A, typename B>
__device__ bool totally_ordered_less(A a, B b)
  requires(!nullable<A> && !nullable<B> && requires { a < b; })
{
  auto const a_nan = is_nan_value(a);
  auto const b_nan = is_nan_value(b);
  // With a NaN operand, a < b only when b is the NaN and a is not
  return (a_nan || b_nan) ? !a_nan : (a < b);
}

}  // namespace ops
}  // namespace detail
}  // namespace CUDF_EXPORT cudf
