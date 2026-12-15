/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

/**
 * @file
 * @brief Monoid combinators of libcudf's aggregation state algebra.
 */

#include <cudf/detail/aggregation/algebra/concepts.hpp>
#include <cudf/utilities/concepts.hpp>

#include <cuda/std/concepts>
#include <cuda/std/tuple>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include <cstddef>

namespace cudf::detail::algebra {

/**
 * @brief A tuple of leaves all lifting from the same element type.
 *
 * Every operation is componentwise.
 *
 * Consumers can use a `direct_product` to compute several results in one pass over a
 * column. `cuda::std::get<I>` of a state is the state of component `I`.
 *
 * The tuple state type must be ordered so that there is no padding between elements
 * (checked for at compile time).
 *
 * @tparam Leaves The leaf monoids to combine componentwise
 */
template <monoid... Leaves>
  requires(sizeof...(Leaves) >= 2)
struct direct_product {
  using value_type = cuda::std::common_type_t<typename Leaves::value_type...>;
  using state_type = cuda::std::tuple<typename Leaves::state_type...>;

  static_assert((cuda::std::same_as<value_type, typename Leaves::value_type> and ...),
                "The leaves of a direct product lift the same elements");
  static_assert(sizeof(state_type) == (sizeof(typename Leaves::state_type) + ...),
                "The state of a direct product has no padding");

  static constexpr bool commutative = (Leaves::commutative and ...);

  cuda::std::tuple<Leaves...> leaves{};

  [[nodiscard]] CUDF_HOST_DEVICE state_type identity() const { return identity(indices{}); }
  [[nodiscard]] CUDF_HOST_DEVICE state_type lift(value_type const& value) const
  {
    return lift(value, indices{});
  }
  [[nodiscard]] CUDF_HOST_DEVICE state_type combine(state_type const& lhs,
                                                    state_type const& rhs) const
  {
    return combine(lhs, rhs, indices{});
  }

 private:
  using indices = cuda::std::index_sequence_for<Leaves...>;

  template <std::size_t... I>
  [[nodiscard]] CUDF_HOST_DEVICE state_type identity(cuda::std::index_sequence<I...>) const
  {
    return state_type{cuda::std::get<I>(leaves).identity()...};
  }

  template <std::size_t... I>
  [[nodiscard]] CUDF_HOST_DEVICE state_type lift(value_type const& value,
                                                 cuda::std::index_sequence<I...>) const
  {
    return state_type{cuda::std::get<I>(leaves).lift(value)...};
  }

  template <std::size_t... I>
  [[nodiscard]] CUDF_HOST_DEVICE state_type combine(state_type const& lhs,
                                                    state_type const& rhs,
                                                    cuda::std::index_sequence<I...>) const
  {
    return state_type{
      cuda::std::get<I>(leaves).combine(cuda::std::get<I>(lhs), cuda::std::get<I>(rhs))...};
  }
};

/**
 * @brief An aggregation that casts the combined state of `Leaf` to `Result`.
 *
 * Used when elements are accumulated in a wider state (such as `int64_t` or `double`) and
 * converted to the requested output type at finalization.
 *
 * @tparam Leaf The leaf monoid whose state is cast
 * @tparam Result The target output type
 */
template <monoid Leaf, typename Result>
  requires(not cuda::std::same_as<typename Leaf::state_type, Result> and
           not cudf::concepts::fixed_point<Result> and not cudf::concepts::dictionary<Result> and
           requires(typename Leaf::state_type const& s) { static_cast<Result>(s); })
struct cast_result {
  using leaves      = leaf_list<Leaf>;
  using result_type = Result;

  Leaf leaf{};

  [[nodiscard]] static cast_result from(cudf::aggregation const& request)
  {
    return {from_request<Leaf>(request)};
  }

  [[nodiscard]] CUDF_HOST_DEVICE constexpr result_type finalize(
    typename Leaf::state_type const& state) const
  {
    return static_cast<Result>(state);
  }

  [[nodiscard]] CUDF_HOST_DEVICE constexpr bool is_valid(size_type valid_count) const
  {
    return algebra::is_valid(leaf, valid_count);
  }
};

namespace impl {
template <typename T>
inline constexpr bool is_cast_result = false;

template <typename Leaf, typename Result>
inline constexpr bool is_cast_result<cast_result<Leaf, Result>> = true;
}  // namespace impl

/**
 * @brief Whether `Aggregation` finalizes its leaf's state purely by `static_cast` to its result.
 */
template <typename Aggregation>
concept casts_state = aggregation<Aggregation> and impl::is_cast_result<Aggregation>;

}  // namespace cudf::detail::algebra
