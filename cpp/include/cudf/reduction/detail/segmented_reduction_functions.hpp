/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cudf/aggregation.hpp>
#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/detail/aggregation/algebra/compose.hpp>
#include <cudf/detail/aggregation/algebra/concepts.hpp>
#include <cudf/detail/aggregation/algebra/monoids.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/utilities/concepts.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/span.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <cuda/std/concepts>
#include <cuda/std/type_traits>
#include <cuda/std/utility>
#include <cuda/stream>

#include <cstddef>
#include <functional>
#include <memory>
#include <optional>

namespace cudf {
namespace reduction::detail {

namespace segmented_impl {
template <typename T>
using rep_t = device_storage_type_t<T>;

template <cudf::concepts::arithmetic S>
using wide_t = cuda::std::conditional_t<cuda::std::is_integral_v<S>, int64_t, double>;

template <template <typename, typename> typename Monoid,
          cudf::concepts::arithmetic S,
          cudf::concepts::arithmetic R>
struct numeric_reduction {
  using type = cudf::detail::algebra::cast_result<Monoid<S, wide_t<S>>, R>;
};

template <template <typename, typename> typename Monoid,
          cudf::concepts::arithmetic S,
          cudf::concepts::arithmetic R>
  requires(cuda::std::same_as<S, R> or cuda::std::same_as<wide_t<S>, R>)
struct numeric_reduction<Monoid, S, R> {
  using type = Monoid<S, R>;
};

template <template <typename, typename> typename Monoid,
          cudf::concepts::arithmetic S,
          cudf::concepts::arithmetic R>
using numeric_reduction_t = typename numeric_reduction<Monoid, S, R>::type;
}  // namespace segmented_impl

/**
 * @brief Standalone admission table mapping `(K, Source, Result)` to its `cudf::detail::algebra`
 * implementation for `segmented_reduce`.
 *
 * Specializing `segmented_reduce_algebra` with a `type` alias admits `(K, Source, Result)` into
 * `algebraic_segmented_reduce<K>`. Setting `static constexpr bool accepts_init = true;` permits an
 * initial value scalar.
 *
 * MIN and MAX of string columns reduce row indices and gather afterwards: see
 * `segmented/minmax_special_case.cuh`.
 */
template <aggregation::Kind K, typename Source, typename Result>
struct segmented_reduce_algebra {};

template <cudf::concepts::arithmetic S, cudf::concepts::arithmetic R>
struct segmented_reduce_algebra<aggregation::SUM, S, R> {
  using type = segmented_impl::numeric_reduction_t<cudf::detail::algebra::sum, S, R>;
  static constexpr bool accepts_init = true;
};
template <typename T>
  requires(cudf::concepts::fixed_point<T> or cudf::concepts::duration<T>)
struct segmented_reduce_algebra<aggregation::SUM, T, T> {
  using type = cudf::detail::algebra::sum<segmented_impl::rep_t<T>, segmented_impl::rep_t<T>>;
  static constexpr bool accepts_init = true;
};

template <cudf::concepts::arithmetic S, cudf::concepts::arithmetic R>
struct segmented_reduce_algebra<aggregation::PRODUCT, S, R> {
  using type = segmented_impl::numeric_reduction_t<cudf::detail::algebra::product, S, R>;
  static constexpr bool accepts_init = true;
};
template <cudf::concepts::fixed_point T>
struct segmented_reduce_algebra<aggregation::PRODUCT, T, T> {
  using type = cudf::detail::algebra::product<segmented_impl::rep_t<T>, segmented_impl::rep_t<T>>;
  static constexpr bool accepts_init = true;
};

template <cudf::concepts::arithmetic S, cudf::concepts::arithmetic R>
struct segmented_reduce_algebra<aggregation::SUM_OF_SQUARES, S, R> {
  using type = segmented_impl::numeric_reduction_t<cudf::detail::algebra::sum_of_squares, S, R>;
};
template <cudf::concepts::fixed_point T>
struct segmented_reduce_algebra<aggregation::SUM_OF_SQUARES, T, T> {
  using type =
    cudf::detail::algebra::sum_of_squares<segmented_impl::rep_t<T>, segmented_impl::rep_t<T>>;
};

template <cudf::concepts::fixed_width T>
struct segmented_reduce_algebra<aggregation::MIN, T, T> {
  using type = cudf::detail::algebra::min<segmented_impl::rep_t<T>, segmented_impl::rep_t<T>>;
  static constexpr bool accepts_init = true;
};
template <cudf::concepts::fixed_width T>
struct segmented_reduce_algebra<aggregation::MAX, T, T> {
  using type = cudf::detail::algebra::max<segmented_impl::rep_t<T>, segmented_impl::rep_t<T>>;
  static constexpr bool accepts_init = true;
};

template <cudf::concepts::arithmetic S>
struct segmented_reduce_algebra<aggregation::ANY, S, bool> {
  using type                         = cudf::detail::algebra::max<S, bool>;
  static constexpr bool accepts_init = true;
};
template <cudf::concepts::arithmetic S>
struct segmented_reduce_algebra<aggregation::ALL, S, bool> {
  using type                         = cudf::detail::algebra::min<S, bool>;
  static constexpr bool accepts_init = true;
};

template <cudf::concepts::arithmetic S, cuda::std::floating_point R>
struct segmented_reduce_algebra<aggregation::MEAN, S, R> {
  using type = cudf::detail::algebra::mean<S, R>;
};
template <cudf::concepts::arithmetic S, cuda::std::floating_point R>
struct segmented_reduce_algebra<aggregation::VARIANCE, S, R> {
  using type = cudf::detail::algebra::variance<S, R>;
};
template <cudf::concepts::arithmetic S, cuda::std::floating_point R>
struct segmented_reduce_algebra<aggregation::STD, S, R> {
  using type = cudf::detail::algebra::standard_deviation<S, R>;
};

template <aggregation::Kind K, typename Source, typename Result>
using segmented_reduce_algebra_t = typename segmented_reduce_algebra<K, Source, Result>::type;

template <aggregation::Kind K, typename Source, typename Result>
concept segmented_reduces =
  requires { typename segmented_reduce_algebra<K, Source, Result>::type; };

template <aggregation::Kind K, typename Source, typename Result>
concept segmented_reduces_with_init = segmented_reduces<K, Source, Result> and requires {
  requires bool { segmented_reduce_algebra<K, Source, Result>::accepts_init };
};

namespace segmented_impl {
inline constexpr auto all_type_ids =
  cuda::std::make_index_sequence<static_cast<std::size_t>(type_id::NUM_TYPE_IDS)>{};

template <aggregation::Kind K, typename Source, std::size_t... Result>
constexpr bool reduces_from(cuda::std::index_sequence<Result...>)
{
  return (segmented_reduces<K, Source, id_to_type<static_cast<type_id>(Result)>> or ...);
}

template <aggregation::Kind K, typename Source, std::size_t... Result>
constexpr bool reduces_from_with_init(cuda::std::index_sequence<Result...>)
{
  return (segmented_reduces_with_init<K, Source, id_to_type<static_cast<type_id>(Result)>> or ...);
}

template <aggregation::Kind K, std::size_t... Source>
constexpr bool reduces_any(cuda::std::index_sequence<Source...>)
{
  return (reduces_from<K, id_to_type<static_cast<type_id>(Source)>>(all_type_ids) or ...);
}

template <aggregation::Kind K, std::size_t... Source>
constexpr bool reduces_any_with_init(cuda::std::index_sequence<Source...>)
{
  return (reduces_from_with_init<K, id_to_type<static_cast<type_id>(Source)>>(all_type_ids) or ...);
}
}  // namespace segmented_impl

template <aggregation::Kind K, typename Source>
concept segmented_reduces_from =
  segmented_impl::reduces_from<K, Source>(segmented_impl::all_type_ids);

template <aggregation::Kind K>
concept segmented_reduces_any = segmented_impl::reduces_any<K>(segmented_impl::all_type_ids);

template <aggregation::Kind K>
concept segmented_reduces_any_with_init =
  segmented_impl::reduces_any_with_init<K>(segmented_impl::all_type_ids);

/**
 * @brief Reduces each segment of `col` with the aggregation that `segmented_reduce_algebra` has
 * for kind `K`.
 */
template <aggregation::Kind K>
std::unique_ptr<column> algebraic_segmented_reduce(
  column_view const& col,
  device_span<size_type const> offsets,
  data_type output_dtype,
  null_policy null_handling,
  std::optional<std::reference_wrapper<scalar const>> init,
  segmented_reduce_aggregation const& agg,
  cuda::stream_ref stream,
  cudf::memory_resources mr);

/**
 * @brief Counts the number of unique values within each segment of a column.
 */
std::unique_ptr<column> segmented_nunique(column_view const& col,
                                          device_span<size_type const> offsets,
                                          null_policy null_handling,
                                          cuda::stream_ref stream,
                                          cudf::memory_resources mr);

}  // namespace reduction::detail
}  // namespace cudf
