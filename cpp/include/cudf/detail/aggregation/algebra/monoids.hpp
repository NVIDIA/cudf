/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

/**
 * @file
 * @brief Leaf monoids and aggregations of libcudf's aggregation state algebra.
 */

#include <cudf/detail/aggregation/aggregation.hpp>
#include <cudf/detail/aggregation/algebra/concepts.hpp>
#include <cudf/detail/utilities/device_operators.cuh>
#include <cudf/utilities/concepts.hpp>
#include <cudf/utilities/error.hpp>

#include <cuda/std/cmath>
#include <cuda/std/concepts>
#include <cuda/std/limits>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include <nv/target>
#include <stdexcept>

namespace cudf::detail::algebra {

/**
 * @brief Whether `Operator`, one of the `Device*` operators, combines states of type
 * `State` lifted by a cast from `Source`.
 */
template <typename Operator, typename Source, typename State>
concept device_operator_for =
  not cudf::concepts::fixed_point<Source> and not cudf::concepts::fixed_point<State> and
  not cudf::concepts::dictionary<Source> and not cudf::concepts::dictionary<State> and
  cuda::std::is_invocable_v<Operator, State, State> and
  requires(Source const& value) { static_cast<State>(value); };

/**
 * @brief A commutative monoid whose lift is a cast to `State` and whose combine and
 * identity are those of a `Device*` operator on `State`.
 *
 * The state may be wider than the source (an integer sum accumulated in `int64_t`),
 * narrower (ANY and ALL combine `bool`), or the same.
 */
template <typename Operator, typename Source, typename State>
struct device_operator_monoid {
  using value_type = Source;
  using state_type = State;

  static constexpr bool commutative = true;

  [[nodiscard]] CUDF_HOST_DEVICE constexpr state_type identity() const
  {
    return Operator::template identity<State>();
  }

  [[nodiscard]] CUDF_HOST_DEVICE constexpr state_type lift(value_type const& value) const
  {
    return static_cast<State>(value);
  }

  [[nodiscard]] CUDF_HOST_DEVICE state_type combine(state_type const& lhs,
                                                    state_type const& rhs) const
  {
    return static_cast<State>(Operator{}(lhs, rhs));
  }
};

/// SUM
template <typename Source, typename State>
  requires device_operator_for<DeviceSum, Source, State>
struct sum : device_operator_monoid<DeviceSum, Source, State> {};

/// PRODUCT
template <typename Source, typename State>
  requires device_operator_for<DeviceProduct, Source, State>
struct product : device_operator_monoid<DeviceProduct, Source, State> {
  static constexpr int32_t result_scale(int32_t scale, size_type count) { return scale * count; }
};

/// MIN. ALL is `min<Source, bool>`.
template <typename Source, typename State>
  requires device_operator_for<DeviceMin, Source, State>
struct min : device_operator_monoid<DeviceMin, Source, State> {};

/// MAX. ANY is `max<Source, bool>`.
template <typename Source, typename State>
  requires device_operator_for<DeviceMax, Source, State>
struct max : device_operator_monoid<DeviceMax, Source, State> {};

/**
 * @brief BITWISE_AGG: the bitwise AND, OR or XOR of the elements.
 *
 * This is the one kind whose operation is a parameter of the aggregation (`bitwise_op`)
 * and not part of the kind, so the leaf holds the operation and selects on it.
 */
template <cuda::std::integral Source, cuda::std::integral State>
struct bitwise {
  using value_type = Source;
  using state_type = State;

  static constexpr bool commutative = true;

  bitwise_op op;  ///< The operation that combines states

  [[nodiscard]] static bitwise from(cudf::aggregation const& request)
  {
    return {dynamic_cast<bitwise_aggregation const&>(request).bit_op};
  }

  [[nodiscard]] CUDF_HOST_DEVICE constexpr state_type identity() const
  {
    return op == bitwise_op::AND ? DeviceBitAnd::identity<State>() : State{0};
  }

  [[nodiscard]] CUDF_HOST_DEVICE constexpr state_type lift(value_type const& value) const
  {
    return static_cast<State>(value);
  }

  [[nodiscard]] CUDF_HOST_DEVICE state_type combine(state_type const& lhs,
                                                    state_type const& rhs) const
  {
    switch (op) {
      case bitwise_op::AND: return static_cast<State>(DeviceBitAnd{}(lhs, rhs));
      case bitwise_op::OR: return static_cast<State>(DeviceBitOr{}(lhs, rhs));
      default: return static_cast<State>(DeviceBitXor{}(lhs, rhs));
    }
  }
};

/// SUM_OF_SQUARES
template <typename Source, typename State>
  requires device_operator_for<DeviceSum, Source, State> and
           requires(State const& x) { static_cast<State>(x * x); }
struct sum_of_squares : device_operator_monoid<DeviceSum, Source, State> {
  [[nodiscard]] CUDF_HOST_DEVICE constexpr State lift(Source const& value) const
  {
    auto const x = static_cast<State>(value);
    return static_cast<State>(x * x);
  }

  [[nodiscard]] static constexpr int32_t result_scale(int32_t scale) { return scale * 2; }
};

/**
 * @brief The state of `moments`: the count, mean and sum of squared deviations from the
 * mean of the elements combined so far.
 */
template <typename Result>
struct moments_state {
  Result mean;
  Result m2;
  size_type count;
};

template <typename Source, typename Result>
concept moments_for =
  cuda::std::floating_point<Result> and not cudf::concepts::fixed_point<Source> and
  not cudf::concepts::dictionary<Source> and
  requires(Source const& value) { static_cast<Result>(value); };

/**
 * @brief The leaf of VARIANCE and STD.
 *
 * Uses the pairwise approach of Chan, Golub, and LeVeque, _Algorithms for computing the
 * sample variance: analysis and recommendations_ (1983),
 * https://doi.org/10.1080/00031305.1983.10483115. Also
 * http://www.cs.yale.edu/publications/techreports/tr222.pdf
 *
 * We track the running mean, rather than the running sum so that columns whose sum
 * overflows, but whose mean does not, produce finite variance. This is algebraically
 * equivalent to the CGL algorithm in exact arithmetic, and has similar small-step
 * backward error bounds.
 *
 * @tparam Source The type of the elements
 * @tparam Result The type of the mean and of the sum of squared deviations
 */
template <typename Source, typename Result>
  requires moments_for<Source, Result>
struct moments {
  using value_type = Source;
  using state_type = moments_state<Result>;

  static constexpr bool commutative = true;

  // Combining states is expensive. Raking block reductions use significantly less
  // collective floating-point arithmetic than CUB's default. Although this operator is
  // commutative, cub::BLOCK_REDUCE_RAKING_COMMUTATIVE_ONLY benchmarked as slower on B200.
  static constexpr bool prefer_raking_block_reduce = true;

  [[nodiscard]] CUDF_HOST_DEVICE constexpr state_type identity() const
  {
    return {Result{0}, Result{0}, 0};
  }

  [[nodiscard]] CUDF_HOST_DEVICE state_type lift(value_type const& value) const
  {
    return {static_cast<Result>(value), Result{0}, 1};
  }

  [[nodiscard]] CUDF_HOST_DEVICE state_type combine(state_type const& lhs,
                                                    state_type const& rhs) const
  {
    auto const m = lhs.count;
    auto const n = rhs.count;
    // Empty states are identities, including when the other state is non-finite.
    if (m == 0) { return rhs; }
    if (n == 0) { return lhs; }
    // Make non-finite results independent of the order in which states are merged.
    if (!cuda::std::isfinite(lhs.mean) || !cuda::std::isfinite(rhs.mean)) {
      auto constexpr nan = cuda::std::numeric_limits<Result>::quiet_NaN();
      return {nan, nan, m + n};
    }
    auto const delta   = rhs.mean - lhs.mean;
    auto const delta_n = delta * reciprocal(m + n);
    return {lhs.mean + delta_n * n, lhs.m2 + rhs.m2 + delta * delta_n * m * n, m + n};
  }

 private:
  // A rounded reciprocal avoids both full division and a count-dependent lookup.
  [[nodiscard]] CUDF_HOST_DEVICE static Result reciprocal(size_type count)
  {
    if constexpr (cuda::std::is_same_v<Result, float>) {
      // Counts up to 2^24 are exact in float, and rounding the double reciprocal to float
      // gives the same result as a float reciprocal (53 >= 2 * 24 + 2), so skip the
      // low-throughput fp64 path for FLOAT32 outputs.
      NV_IF_TARGET(NV_IS_DEVICE,
                   (if (count <= (1 << 24)) { return __frcp_rn(static_cast<float>(count)); }))
    }
    NV_IF_ELSE_TARGET(NV_IS_DEVICE,
                      (return __drcp_rn(static_cast<double>(count));),
                      (return 1.0 / static_cast<double>(count);))
  }
};

template <typename Source, typename Result>
  requires device_operator_for<DeviceSum, Source, Result> and
           requires(Result const& sum, size_type n) {
             { sum / n } -> cuda::std::convertible_to<Result>;
           }
struct mean {
  using leaves      = leaf_list<sum<Source, Result>>;
  using result_type = Result;

  [[nodiscard]] CUDF_HOST_DEVICE constexpr result_type finalize(Result const& sum,
                                                                size_type valid_count) const
  {
    return sum / valid_count;
  }
};

template <typename Source, typename Result>
  requires moments_for<Source, Result>
struct variance {
  using leaves      = leaf_list<moments<Source, Result>>;
  using result_type = Result;

  size_type ddof;  ///< Delta degrees of freedom: the divisor is `count - ddof`

  [[nodiscard]] static variance from(cudf::aggregation const& request)
  {
    auto ddof = dynamic_cast<var_aggregation const&>(request)._ddof;
    CUDF_EXPECTS(ddof >= 0, "ddof must be non-negative", std::domain_error);
    return {ddof};
  }

  [[nodiscard]] CUDF_HOST_DEVICE constexpr result_type finalize(
    moments_state<Result> const& state) const
  {
    return state.m2 / (state.count - ddof);
  }

  [[nodiscard]] CUDF_HOST_DEVICE constexpr bool is_valid(size_type valid_count) const
  {
    return valid_count > 0 and valid_count > ddof;
  }
};

template <typename Source, typename Result>
  requires moments_for<Source, Result>
struct standard_deviation {
  using leaves      = leaf_list<moments<Source, Result>>;
  using result_type = Result;

  size_type ddof;  ///< Delta degrees of freedom: the divisor is `count - ddof`

  [[nodiscard]] static standard_deviation from(cudf::aggregation const& request)
  {
    auto ddof = dynamic_cast<std_aggregation const&>(request)._ddof;
    CUDF_EXPECTS(ddof >= 0, "ddof must be non-negative", std::domain_error);
    return {ddof};
  }

  [[nodiscard]] CUDF_HOST_DEVICE result_type finalize(moments_state<Result> const& state) const
  {
    return static_cast<Result>(cuda::std::sqrt(variance<Source, Result>{ddof}.finalize(state)));
  }

  [[nodiscard]] CUDF_HOST_DEVICE constexpr bool is_valid(size_type valid_count) const
  {
    return variance<Source, Result>{ddof}.is_valid(valid_count);
  }
};

/**
 * @brief A leaf over the row indices of a column: the state is the index of the row
 * selected so far. MIN and MAX on types whose elements are not fixed-size states use it,
 * and gather the selected rows afterwards.
 *
 * `Precedes` closes over the column and decides between two of its rows: `precedes(later,
 * earlier)` is true when row `later` replaces row `earlier` as the selection, where
 * `earlier` was combined first. Any index outside `[0, num_rows)` is treated as an
 * identity. A consumer lifts a null row to `identity()`, or leaves the ordering of null
 * rows to `Precedes`.
 *
 * Which of two rows that `Precedes` does not distinguish is selected depends on the order
 * of combination, so the leaf is not commutative.
 */
template <typename Precedes>
struct arg_extremum {
  using value_type = size_type;
  using state_type = size_type;

  static constexpr bool commutative = false;

  size_type num_rows;
  Precedes precedes;

  [[nodiscard]] CUDF_HOST_DEVICE constexpr state_type identity() const { return num_rows; }
  [[nodiscard]] CUDF_HOST_DEVICE constexpr state_type lift(value_type const& row) const
  {
    return row;
  }
  [[nodiscard]] CUDF_HOST_DEVICE state_type combine(state_type const& lhs,
                                                    state_type const& rhs) const
  {
    // We must mask these updates to avoid out of bounds reads of uninitialised values
    // (https://github.com/NVIDIA/cccl/issues/789)
    if (lhs < 0 || lhs >= num_rows) { return rhs; }
    if (rhs < 0 || rhs >= num_rows) { return lhs; }
    return precedes(rhs, lhs) ? rhs : lhs;
  }
};

/**
 * @brief The monoid of affine maps under composition: the leaf of EWMA.
 *
 * The state `(a, b)` is the map `x -> a * x + b`, and `combine(f, g)` is "f, then g". It
 * is not commutative. A recurrence `y[i] = a[i] * y[i - 1] + b[i]` is solved by a scan of
 * the maps `(a[i], b[i])` (G. E. Blelloch, _Prefix sums and their applications_, Technical
 * Report CMU-CS-90-190, Nov. 1990, section 1.4).
 *
 * An element is already a map, so `lift` returns it unchanged. How a row becomes a map is
 * up to the aggregation.
 */
template <typename T>
struct affine {
  using state_type = cuda::std::pair<T, T>;
  using value_type = state_type;

  static constexpr bool commutative = false;

  [[nodiscard]] CUDF_HOST_DEVICE constexpr state_type identity() const { return {T{1}, T{0}}; }
  [[nodiscard]] CUDF_HOST_DEVICE constexpr state_type lift(value_type const& map) const
  {
    return map;
  }
  [[nodiscard]] CUDF_HOST_DEVICE constexpr state_type combine(state_type const& lhs,
                                                              state_type const& rhs) const
  {
    return {lhs.first * rhs.first, lhs.second * rhs.first + rhs.second};
  }
};

}  // namespace cudf::detail::algebra
