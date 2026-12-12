/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cudf/detail/integral_math.cuh>
#include <cudf/detail/operators/concepts.cuh>
#include <cudf/fixed_point/fixed_point.hpp>
#include <cudf/utilities/export.hpp>

#include <cuda/std/cmath>
#include <cuda/std/concepts>
#include <cuda/std/type_traits>

namespace CUDF_EXPORT cudf {
namespace detail {
namespace ops {

/**
 * @brief Computes absolute value.
 *
 * @tparam T Value type.
 * @param a Input value.
 */
template <typename T>
__device__ T abs(T a)
  requires(cuda::std::is_signed_v<T>)
{
  return cuda::std::abs(a);
}

template <unsigned_integer T>
__device__ T abs(T a)
{
  return a;
}

template <typename R>
__device__ numeric::decimal<R> abs(numeric::decimal<R> a)
{
  auto rep = a.value() < 0 ? -a.value() : a.value();
  return numeric::decimal<R>{numeric::scaled_integer<R>{rep, a.scale()}};
}

/**
 * @brief Computes sum of two values.
 *
 * Floating-point results use round-to-nearest-even without multiply-add contraction.
 *
 * @tparam A Left operand type.
 * @tparam B Right operand type.
 * @param a Left operand.
 * @param b Right operand.
 */
template <typename A, typename B>
__device__ auto add(A a, B b) -> decltype(a + b)
{
#if defined(__CUDA_ARCH__)
  using result_type = decltype(a + b);
  if constexpr (cuda::std::is_same_v<result_type, float>) {
    return __fadd_rn(a, b);
  } else if constexpr (cuda::std::is_same_v<result_type, double>) {
    return __dadd_rn(a, b);
  }
#endif
  return a + b;
}

/**
 * @brief Computes quotient of two values.
 *
 * @tparam A Dividend type.
 * @tparam B Divisor type.
 * @param a Dividend.
 * @param b Divisor.
 */
template <typename A, typename B>
__device__ auto div(A a, B b) -> decltype(a / b)
{
  return a / b;
}

/**
 * @brief Computes floor division of two values.
 *
 * @tparam A Dividend type.
 * @tparam B Divisor type.
 * @param a Dividend.
 * @param b Divisor.
 */
template <concepts::integral_not_bool A, concepts::integral_not_bool B>
__device__ auto floor_div(A a, B b) -> decltype(cudf::detail::integral_floor_div(a, b))
{
  return cudf::detail::integral_floor_div(a, b);
}

template <typename A, typename B>
__device__ auto floor_div(A a, B b) -> cuda::std::common_type_t<A, B>
  requires(cuda::std::floating_point<cuda::std::common_type_t<A, B>>)
{
  return cuda::std::floor(a / b);
}

/**
 * @brief Computes remainder of two values.
 *
 * @tparam A Dividend type.
 * @tparam B Divisor type.
 * @param a Dividend.
 * @param b Divisor.
 */
template <typename A, typename B>
__device__ auto mod(A a, B b) -> decltype(a % b)
{
  return a % b;
}

template <typename A, typename B>
__device__ auto mod(A a, B b) -> cuda::std::common_type_t<A, B>
  requires(cuda::std::floating_point<cuda::std::common_type_t<A, B>>)
{
  using common_t = cuda::std::common_type_t<A, B>;
  return cuda::std::fmod(static_cast<common_t>(a), static_cast<common_t>(b));
}

/**
 * @brief Computes Python-style modulus.
 *
 * @tparam A Dividend type.
 * @tparam B Divisor type.
 * @param a Dividend.
 * @param b Divisor.
 */
template <typename A, typename B>
__device__ auto pymod(A a, B b) -> decltype((a % b + b) % b)
{
  return (a % b + b) % b;
}

template <cuda::std::floating_point A, cuda::std::floating_point B>
__device__ auto pymod(A a, B b) -> cuda::std::common_type_t<A, B>
{
  using common_t = cuda::std::common_type_t<A, B>;
  auto const x   = static_cast<common_t>(a);
  auto const y   = static_cast<common_t>(b);
  auto mod       = cuda::std::fmod(x, y);
  if (mod != common_t{0.0}) {
    if ((y < common_t{0.0}) != (mod < common_t{0.0})) { mod += y; }
  } else {
    mod = cuda::std::copysign(common_t{0.0}, y);
  }
  return mod;
}

/**
 * @brief Computes product of two values.
 *
 * Floating-point results use round-to-nearest-even without multiply-add contraction.
 *
 * @tparam A Left operand type.
 * @tparam B Right operand type.
 * @param a Left operand.
 * @param b Right operand.
 */
template <typename A, typename B>
__device__ auto mul(A a, B b) -> decltype(a * b)
{
#if defined(__CUDA_ARCH__)
  using result_type = decltype(a * b);
  if constexpr (cuda::std::is_same_v<result_type, float>) {
    return __fmul_rn(a, b);
  } else if constexpr (cuda::std::is_same_v<result_type, double>) {
    return __dmul_rn(a, b);
  }
#endif
  return a * b;
}

/**
 * @brief Computes unary negation.
 *
 * @tparam T Value type.
 * @param a Input value.
 */
template <typename T>
__device__ auto neg(T a) -> decltype(-a)
{
  return -a;
}

template <typename R>
__device__ numeric::decimal<R> neg(numeric::decimal<R> a)
{
  auto rep = -a.value();
  return numeric::decimal<R>{numeric::scaled_integer<R>{rep, a.scale()}};
}

/**
 * @brief Computes subtraction of two values.
 *
 * Floating-point results use round-to-nearest-even without multiply-add contraction.
 *
 * @tparam A Minuend type.
 * @tparam B Subtrahend type.
 * @param a Minuend.
 * @param b Subtrahend.
 */
template <typename A, typename B>
__device__ auto sub(A a, B b) -> decltype(a - b)
{
#if defined(__CUDA_ARCH__)
  using result_type = decltype(a - b);
  if constexpr (cuda::std::is_same_v<result_type, float>) {
    return __fsub_rn(a, b);
  } else if constexpr (cuda::std::is_same_v<result_type, double>) {
    return __dsub_rn(a, b);
  }
#endif
  return a - b;
}

/**
 * @brief Computes true division and returns a double.
 *
 * @tparam A Dividend type.
 * @tparam B Divisor type.
 * @param a Dividend.
 * @param b Divisor.
 */
template <typename A, typename B>
__device__ auto true_div(A a, B b) -> decltype(static_cast<double>(a) / static_cast<double>(b))
{
  return static_cast<double>(a) / static_cast<double>(b);
}

/**
 * @brief Computes positive modulus, adjusting negative remainders by the divisor.
 *
 * @tparam A Dividend type.
 * @tparam B Divisor type.
 * @param a Dividend.
 * @param b Divisor.
 */
template <typename A, typename B>
__device__ auto pmod(A a, B b)
  requires(cuda::std::integral<cuda::std::common_type_t<A, B>>)
{
  using common_t = cuda::std::common_type_t<A, B>;
  auto const lhs = static_cast<common_t>(a);
  auto const rhs = static_cast<common_t>(b);
  auto rem       = lhs % rhs;
  if constexpr (cuda::std::is_signed_v<decltype(rem)>) {
    if (rem < 0) { rem = (rem + rhs) % rhs; }
  }
  return rem;
}

template <typename A, typename B>
__device__ auto pmod(A a, B b)
  requires(cuda::std::floating_point<cuda::std::common_type_t<A, B>>)
{
  using common_t = cuda::std::common_type_t<A, B>;
  auto const lhs = static_cast<common_t>(a);
  auto const rhs = static_cast<common_t>(b);
  auto rem       = cuda::std::fmod(lhs, rhs);
  if (rem < 0) { rem = cuda::std::fmod(rem + rhs, rhs); }
  return rem;
}

template <concepts::fixed_point A, cuda::std::same_as<A> B>
__device__ auto pmod(A a, B b)
{
  auto const rem = a % b;
  return rem.value() < 0 ? (rem + b) % b : rem;
}

}  // namespace ops
}  // namespace detail
}  // namespace CUDF_EXPORT cudf
