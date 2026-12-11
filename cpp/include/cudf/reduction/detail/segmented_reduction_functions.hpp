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
#include <cudf/reduction/detail/reduction_functions.hpp>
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
  using type                         = impl::numeric_reduction_t<cudf::detail::algebra::sum, S, R>;
  static constexpr bool accepts_init = true;
};
template <typename T>
  requires(cudf::concepts::fixed_point<T> or cudf::concepts::duration<T>)
struct segmented_reduce_algebra<aggregation::SUM, T, T> {
  using type = cudf::detail::algebra::sum<device_storage_type_t<T>, device_storage_type_t<T>>;
  static constexpr bool accepts_init = true;
};

template <cudf::concepts::arithmetic S, cudf::concepts::arithmetic R>
struct segmented_reduce_algebra<aggregation::PRODUCT, S, R> {
  using type = impl::numeric_reduction_t<cudf::detail::algebra::product, S, R>;
  static constexpr bool accepts_init = true;
};
template <cudf::concepts::fixed_point T>
struct segmented_reduce_algebra<aggregation::PRODUCT, T, T> {
  using type = cudf::detail::algebra::product<device_storage_type_t<T>, device_storage_type_t<T>>;
  static constexpr bool accepts_init = true;
};

template <cudf::concepts::arithmetic S, cudf::concepts::arithmetic R>
struct segmented_reduce_algebra<aggregation::SUM_OF_SQUARES, S, R> {
  using type = impl::numeric_reduction_t<cudf::detail::algebra::sum_of_squares, S, R>;
};
template <cudf::concepts::fixed_point T>
struct segmented_reduce_algebra<aggregation::SUM_OF_SQUARES, T, T> {
  using type =
    cudf::detail::algebra::sum_of_squares<device_storage_type_t<T>, device_storage_type_t<T>>;
};

template <cudf::concepts::fixed_width T>
struct segmented_reduce_algebra<aggregation::MIN, T, T> {
  using type = cudf::detail::algebra::min<device_storage_type_t<T>, device_storage_type_t<T>>;
  static constexpr bool accepts_init = true;
};
template <cudf::concepts::fixed_width T>
struct segmented_reduce_algebra<aggregation::MAX, T, T> {
  using type = cudf::detail::algebra::max<device_storage_type_t<T>, device_storage_type_t<T>>;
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
  return (reduces_from<K, id_to_type<static_cast<type_id>(Source)>>(impl::all_type_ids) or ...);
}

template <aggregation::Kind K, std::size_t... Source>
constexpr bool reduces_any_with_init(cuda::std::index_sequence<Source...>)
{
  return (reduces_from_with_init<K, id_to_type<static_cast<type_id>(Source)>>(impl::all_type_ids) or
          ...);
}
}  // namespace segmented_impl

template <aggregation::Kind K, typename Source>
concept segmented_reduces_from = segmented_impl::reduces_from<K, Source>(impl::all_type_ids);

template <aggregation::Kind K>
concept segmented_reduces_any = segmented_impl::reduces_any<K>(impl::all_type_ids);

template <aggregation::Kind K>
concept segmented_reduces_any_with_init =
  segmented_impl::reduces_any_with_init<K>(impl::all_type_ids);

/**
 * @brief Reduces each segment of `col` with the aggregation that `segmented_reduce_algebra` has
 * for kind `K`.
 *
 * The definition is in `reductions/segmented/algebraic_segmented_reduction.cuh`. Each kind is
 * instantiated in a translation unit of its own.
 *
 * @throw cudf::logic_error if `segmented_reduce` does not compute the kind for the column type and
 * `output_dtype` (see `segmented_reduces`)
 *
 * @tparam K The aggregation kind
 * @param col The column of elements to reduce per segment
 * @param offsets Indices identifying segment boundaries (`offsets.size() - 1` segments)
 * @param output_dtype Requested data type of the output column. Numbers reduced to another type of
 * number are accumulated in `int64_t` or `double` and cast to this type
 * @param null_handling Specifies how null elements are processed within each segment
 * @param init Optional initial value to combine with each segment's elements
 * @param agg The requested aggregation, holding any parameters of the kind
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resources used for temporary allocations and the returned column
 * @return Column of `output_dtype` containing one reduced value per segment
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
