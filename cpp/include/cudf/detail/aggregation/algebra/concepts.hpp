/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

/**
 * @file
 * @brief Concepts and protocol functions of libcudf's aggregation state algebra.
 *
 * The algebra is modeled by two concepts: *leaves* (`monoid`) and *aggregations*
 * (`aggregation`).
 *
 * A *leaf* is a monoid over the elements of a column.
 *
 * @code{.cpp}
 * struct some_leaf {
 *   using value_type = ...;  // The type of the column elements
 *   // The type of the aggregated state. Must be trivially copyable and fixed size.
 *   using state_type = ...;
 *
 *   // Whether `combine(a, b) == combine(b, a)`.
 *   static constexpr bool commutative = ...;
 *
 *   state_type identity() const;  // The monoid's identity element.
 *   state_type lift(value_type const&) const;  // Function to turn a value into state.
 *   // An associative binary operator combining two states.
 *   state_type combine(state_type const&, state_type const&) const;
 * };
 * @endcode
 *
 * An *aggregation* is a request for an output: a leaf, and a projection from the state of
 * that leaf to a result.
 *
 * @code{.cpp}
 * struct some_aggregation {
 *   using leaves      = leaf_list<...>;
 *   using result_type = ...;  // type of the resulting aggregation
 *
 *   // Projection from the state to the aggregation. Either form can be provided, the
 *   // second is for aggregations that read the number of valid elements. The consumer
 *   // supplies the valid count using whichever route it has.
 *   result_type finalize(state_type const&) const;
 *   result_type finalize(state_type const&, size_type valid_count) const;
 *
 *   // Optional. Whether the result is valid. Defaults to `valid_count > 0`.
 *   bool is_valid(size_type valid_count) const;
 * };
 * @endcode
 *
 * Every leaf satisfies the aggregation concept with itself as its only leaf and its state
 * as its result.
 *
 * Members are non-static so that a leaf can close over a column, and an aggregation over
 * its parameters. Consumers of the algebra should, however, call the matching free
 * functions that dispatch appropriately and apply defaults.
 */

#include <cudf/aggregation.hpp>
#include <cudf/types.hpp>

#include <cuda/std/concepts>
#include <cuda/std/optional>
#include <cuda/std/utility>

namespace cudf::detail {
template <typename T>
struct value_and_validity;
}  // namespace cudf::detail

namespace cudf::detail::algebra {

/**
 * @brief The leaves of an aggregation.
 */
template <typename... Leaves>
struct leaf_list {};

namespace impl {
template <typename Aggregation>
struct leaves_of {
  using type = leaf_list<Aggregation>;
};

template <typename Aggregation>
  requires requires { typename Aggregation::leaves; }
struct leaves_of<Aggregation> {
  using type = typename Aggregation::leaves;
};

template <typename Leaves>
struct single_leaf;

template <typename Leaf>
struct single_leaf<leaf_list<Leaf>> {
  using type = Leaf;
};

template <typename Aggregation>
struct result_of {
  using type = typename Aggregation::state_type;
};

template <typename Aggregation>
  requires requires { typename Aggregation::result_type; }
struct result_of<Aggregation> {
  using type = typename Aggregation::result_type;
};
}  // namespace impl

/**
 * @brief The leaf monoids of an aggregation.
 */
template <typename Aggregation>
using leaves_t = typename impl::leaves_of<Aggregation>::type;

/**
 * @brief The leaf monoid of a singleton aggregation.
 */
template <typename Aggregation>
using single_leaf_t = typename impl::single_leaf<leaves_t<Aggregation>>::type;

/**
 * @brief The result type of `Aggregation`: its `result_type` member, or its state if it is
 * a leaf.
 */
template <typename Aggregation>
using result_t = typename impl::result_of<Aggregation>::type;

/**
 * @brief A monoid over the elements of a column.
 */
template <typename Leaf>
concept monoid = requires(Leaf const& leaf,
                          typename Leaf::value_type const& value,
                          typename Leaf::state_type const& state) {
  { Leaf::commutative } -> cuda::std::convertible_to<bool>;
  { leaf.identity() } -> cuda::std::convertible_to<typename Leaf::state_type>;
  { leaf.lift(value) } -> cuda::std::convertible_to<typename Leaf::state_type>;
  { leaf.combine(state, state) } -> cuda::std::convertible_to<typename Leaf::state_type>;
};

/**
 * @brief A monoid with a commutative binary operator.
 *
 * Reductions only accept commutative monoids since the underlying CUB primitives require
 * commutativity of the binary operator.
 */
template <typename Leaf>
concept commutative_monoid = monoid<Leaf> and Leaf::commutative;

/**
 * @brief Whether a leaf asks block-level reductions to use a raking collective.
 *
 * A leaf whose `combine` is expensive (such as `moments`) sets
 * `static constexpr bool prefer_raking_block_reduce = true;` to steer CUB block reductions
 * without coupling the algebra headers to CUB.
 */
template <typename Leaf>
concept prefers_raking_block_reduce =
  requires { Leaf::prefer_raking_block_reduce; } and bool{Leaf::prefer_raking_block_reduce};

/**
 * @brief Unary functor: lifts a value to state, or a missing value to the identity.
 *
 * It accepts what the iterators over a column yield, so a consumer chooses the iterator
 * and not the functor: a value (`begin`), a value and its validity (`pair_begin`, the
 * dictionary pair iterator) or an optional value (`optional_begin`). A value may be given
 * as anything that converts to one, such as the tuple of references that a zip iterator
 * yields for a leaf that lifts tuples.
 */
template <monoid Leaf>
struct lift_fn {
  using value_type = typename Leaf::value_type;
  using state_type = typename Leaf::state_type;

  Leaf leaf;

  template <cuda::std::convertible_to<value_type> Value>
  CUDF_HOST_DEVICE constexpr state_type operator()(Value const& value) const
  {
    return leaf.lift(value);
  }

  CUDF_HOST_DEVICE constexpr state_type operator()(
    value_and_validity<value_type> const& input) const
  {
    return input.is_valid ? leaf.lift(input.value) : leaf.identity();
  }

  CUDF_HOST_DEVICE constexpr state_type operator()(
    cuda::std::pair<value_type, bool> const& input) const
  {
    return input.second ? leaf.lift(input.first) : leaf.identity();
  }

  CUDF_HOST_DEVICE constexpr state_type operator()(
    cuda::std::optional<value_type> const& input) const
  {
    return input.has_value() ? leaf.lift(*input) : leaf.identity();
  }
};

/**
 * @brief Binary functor: `leaf.combine`.
 */
template <monoid Leaf>
struct combine_fn {
  Leaf leaf;

  CUDF_HOST_DEVICE typename Leaf::state_type operator()(typename Leaf::state_type const& lhs,
                                                        typename Leaf::state_type const& rhs) const
  {
    return leaf.combine(lhs, rhs);
  }
};

/**
 * @brief Whether the decimal scale of a state of `Leaf` depends on how many elements were
 * combined into it: the leaf has a member `result_scale(scale, count)`.
 *
 * A product does. Its consumer must then know the count to give the result a scale, and
 * states that combine different numbers of elements have different scales.
 */
template <typename Leaf>
concept scale_depends_on_count = requires(Leaf const& leaf, int32_t scale, size_type count) {
  { leaf.result_scale(scale, count) } -> cuda::std::same_as<int32_t>;
};

/**
 * @brief The decimal scale of a state that combines `count` lifted elements of scale
 * `scale`.
 *
 * It is the scale of the elements, unless the leaf says otherwise with a member
 * `result_scale(scale)` (a sum of squares has twice the scale) or, if the scale depends
 * on the count, `result_scale(scale, count)` (a product of `count` elements has `count`
 * times the scale).
 */
template <monoid Leaf>
constexpr int32_t result_scale(Leaf const& leaf, int32_t scale, size_type count)
{
  if constexpr (scale_depends_on_count<Leaf>) {
    return leaf.result_scale(scale, count);
  } else if constexpr (requires { leaf.result_scale(scale); }) {
    return leaf.result_scale(scale);
  } else {
    return scale;
  }
}

/**
 * @brief Compute the result of an aggregation from its state.
 *
 * @param aggregation The aggregation
 * @param state The combined state of the aggregation's leaf
 * @param valid_count The number of valid elements that were combined into `state`
 */
template <typename Aggregation, typename State>
CUDF_HOST_DEVICE constexpr auto finalize(Aggregation const& aggregation,
                                         State const& state,
                                         size_type valid_count)
{
  if constexpr (requires { aggregation.finalize(state, valid_count); }) {
    return aggregation.finalize(state, valid_count);
  } else if constexpr (requires { aggregation.finalize(state); }) {
    return aggregation.finalize(state);
  } else {
    return state;
  }
}

/**
 * @brief Whether the result of an aggregation over `valid_count` valid elements is valid.
 */
template <typename Aggregation>
CUDF_HOST_DEVICE constexpr bool is_valid(Aggregation const& aggregation, size_type valid_count)
{
  if constexpr (requires { aggregation.is_valid(valid_count); }) {
    return aggregation.is_valid(valid_count);
  } else {
    return valid_count > 0;
  }
}

/**
 * @brief An aggregation: a leaf, and a projection from the state of that leaf (and the
 * number of valid elements combined into it) to a result that may be null.
 *
 * Every leaf is an aggregation. No aggregation has more than one leaf yet, so this
 * requires exactly one.
 */
template <typename Aggregation>
concept aggregation =
  requires {
    typename single_leaf_t<Aggregation>;
    typename result_t<Aggregation>;
  } and monoid<single_leaf_t<Aggregation>> and
  requires(Aggregation const& agg,
           typename single_leaf_t<Aggregation>::state_type const& state,
           size_type valid_count) {
    { finalize(agg, state, valid_count) } -> cuda::std::convertible_to<result_t<Aggregation>>;
    { is_valid(agg, valid_count) } -> cuda::std::same_as<bool>;
  };

/**
 * @brief An aggregation whose result is the state of its leaf, unchanged: one without a
 * `finalize` member.
 */
template <typename Aggregation>
concept result_is_state =
  aggregation<Aggregation> and
  not requires(Aggregation const& agg,
               typename single_leaf_t<Aggregation>::state_type const& state,
               size_type valid_count) { agg.finalize(state, valid_count); } and
  not requires(Aggregation const& agg,
               typename single_leaf_t<Aggregation>::state_type const& state) {
    agg.finalize(state);
  };

/**
 * @brief Extract the leaf instance of a singleton aggregation.
 */
template <aggregation Aggregation>
[[nodiscard]] CUDF_HOST_DEVICE constexpr single_leaf_t<Aggregation> leaf_of(Aggregation const& agg)
{
  using Leaf = single_leaf_t<Aggregation>;
  if constexpr (cuda::std::same_as<Leaf, Aggregation>) {
    return agg;
  } else if constexpr (requires {
                         { agg.leaf } -> cuda::std::convertible_to<Leaf>;
                       }) {
    return agg.leaf;
  } else {
    return Leaf{};
  }
}

/**
 * @brief The struct `Algebra` for a requested aggregation.
 *
 * The parameters of an aggregation kind are members of its struct, which has a static
 * member `from` to read them from the request. A struct without parameters is default
 * constructed.
 */
template <typename Algebra>
Algebra from_request(cudf::aggregation const& request)
{
  if constexpr (requires { Algebra::from(request); }) {
    return Algebra::from(request);
  } else {
    return Algebra{};
  }
}

}  // namespace cudf::detail::algebra
