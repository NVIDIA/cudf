/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cudf/aggregation.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/detail/aggregation/algebra/compose.hpp>
#include <cudf/detail/aggregation/algebra/concepts.hpp>
#include <cudf/detail/aggregation/algebra/monoids.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/utilities/concepts.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <cuda/std/concepts>
#include <cuda/std/type_traits>
#include <cuda/std/utility>
#include <cuda/stream>

#include <cstddef>
#include <optional>
#include <utility>

namespace cudf {
namespace reduction::detail {

namespace impl {
// NOTE: Widening all integral types to `int64_t` preserves legacy `reduce` and
// `segmented_reduce` behavior, but may do the wrong thing for unsigned types (in
// particular `uint64_t` values >= 2^63 wrap negative before casting to the output type).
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
}  // namespace impl

/**
 * @brief Admission table mapping `(K, Source, Result)` to its `cudf::detail::algebra`
 * implementation for scalar `reduce`.
 *
 * Specializing `reduce_algebra` with a `type` alias admits `(K, Source, Result)` into
 * `algebraic_reduce<K>`. Setting `static constexpr bool accepts_init = true;` permits an initial
 * value scalar.
 *
 * MIN and MAX of nested columns are reduced without the algebra, as are non-algebraic kinds: see
 * `reductions.cpp` and `minmax_special_case.cuh`.
 */
template <aggregation::Kind K, typename Source, typename Result>
struct reduce_algebra {};

template <cudf::concepts::arithmetic S, cudf::concepts::arithmetic R>
struct reduce_algebra<aggregation::SUM, S, R> {
  using type                         = impl::numeric_reduction_t<cudf::detail::algebra::sum, S, R>;
  static constexpr bool accepts_init = true;
};
template <typename T>
  requires(cudf::concepts::fixed_point<T> or cudf::concepts::duration<T>)
struct reduce_algebra<aggregation::SUM, T, T> {
  using type = cudf::detail::algebra::sum<device_storage_type_t<T>, device_storage_type_t<T>>;
  static constexpr bool accepts_init = true;
};

template <cudf::concepts::arithmetic S, cudf::concepts::arithmetic R>
struct reduce_algebra<aggregation::PRODUCT, S, R> {
  using type = impl::numeric_reduction_t<cudf::detail::algebra::product, S, R>;
  static constexpr bool accepts_init = true;
};
template <cudf::concepts::fixed_point T>
struct reduce_algebra<aggregation::PRODUCT, T, T> {
  using type = cudf::detail::algebra::product<device_storage_type_t<T>, device_storage_type_t<T>>;
  static constexpr bool accepts_init = true;
};

template <cudf::concepts::arithmetic S, cudf::concepts::arithmetic R>
struct reduce_algebra<aggregation::SUM_OF_SQUARES, S, R> {
  using type = impl::numeric_reduction_t<cudf::detail::algebra::sum_of_squares, S, R>;
};
template <cudf::concepts::fixed_point T>
struct reduce_algebra<aggregation::SUM_OF_SQUARES, T, T> {
  using type =
    cudf::detail::algebra::sum_of_squares<device_storage_type_t<T>, device_storage_type_t<T>>;
};

template <typename T>
  requires(cudf::concepts::fixed_width<T> or cudf::concepts::string_view<T>)
struct reduce_algebra<aggregation::MIN, T, T> {
  using type = cudf::detail::algebra::min<device_storage_type_t<T>, device_storage_type_t<T>>;
  static constexpr bool accepts_init = true;
};
template <typename T>
  requires(cudf::concepts::fixed_width<T> or cudf::concepts::string_view<T>)
struct reduce_algebra<aggregation::MAX, T, T> {
  using type = cudf::detail::algebra::max<device_storage_type_t<T>, device_storage_type_t<T>>;
  static constexpr bool accepts_init = true;
};

template <cudf::concepts::arithmetic S>
struct reduce_algebra<aggregation::ANY, S, bool> {
  using type                         = cudf::detail::algebra::max<S, bool>;
  static constexpr bool accepts_init = true;
};
template <cudf::concepts::arithmetic S>
struct reduce_algebra<aggregation::ALL, S, bool> {
  using type                         = cudf::detail::algebra::min<S, bool>;
  static constexpr bool accepts_init = true;
};

template <cudf::concepts::arithmetic S, cuda::std::floating_point R>
struct reduce_algebra<aggregation::MEAN, S, R> {
  using type = cudf::detail::algebra::mean<S, R>;
};
template <cudf::concepts::arithmetic S, cuda::std::floating_point R>
struct reduce_algebra<aggregation::VARIANCE, S, R> {
  using type = cudf::detail::algebra::variance<S, R>;
};
template <cudf::concepts::arithmetic S, cuda::std::floating_point R>
struct reduce_algebra<aggregation::STD, S, R> {
  using type = cudf::detail::algebra::standard_deviation<S, R>;
};

template <cuda::std::integral T>
struct reduce_algebra<aggregation::BITWISE_AGG, T, T> {
  using type = cudf::detail::algebra::bitwise<T, T>;
};

template <aggregation::Kind K, typename Source, typename Result>
using reduce_algebra_t = typename reduce_algebra<K, Source, Result>::type;

/**
 * @brief Whether scalar `reduce` computes kind `K` of `Source` elements into a `Result` scalar
 * with `cudf::detail::algebra`.
 */
template <aggregation::Kind K, typename Source, typename Result>
concept reduces = requires { typename reduce_algebra<K, Source, Result>::type; };

/**
 * @brief Whether `(K, Source, Result)` is admitted by `reduce_algebra` and accepts an initial
 * value scalar.
 */
template <aggregation::Kind K, typename Source, typename Result>
concept reduces_with_init = reduces<K, Source, Result> and requires {
  requires bool { reduce_algebra<K, Source, Result>::accepts_init };
};

namespace impl {
inline constexpr auto all_type_ids =
  cuda::std::make_index_sequence<static_cast<std::size_t>(type_id::NUM_TYPE_IDS)>{};

template <aggregation::Kind K, typename Source, std::size_t... Result>
constexpr bool reduces_from(cuda::std::index_sequence<Result...>)
{
  return (reduces<K, Source, id_to_type<static_cast<type_id>(Result)>> or ...);
}

template <aggregation::Kind K, typename Source, std::size_t... Result>
constexpr bool reduces_from_with_init(cuda::std::index_sequence<Result...>)
{
  return (reduces_with_init<K, Source, id_to_type<static_cast<type_id>(Result)>> or ...);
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
}  // namespace impl

/**
 * @brief Whether scalar `reduce` computes kind `K` of `Source` elements into some output type.
 */
template <aggregation::Kind K, typename Source>
concept reduces_from = impl::reduces_from<K, Source>(impl::all_type_ids);

/**
 * @brief Whether kind `K` has any admission rule in `reduce_algebra`.
 */
template <aggregation::Kind K>
concept reduces_any = impl::reduces_any<K>(impl::all_type_ids);

/**
 * @brief Whether kind `K` accepts an initial value in `reduce_algebra`.
 */
template <aggregation::Kind K>
concept reduces_any_with_init = impl::reduces_any_with_init<K>(impl::all_type_ids);

/**
 * @brief Reduces a column with the aggregation that `cudf::detail::algebra` has for kind
 * `K`, one that `reduces` some element type
 *
 * The result is null if no element of the column is valid, or if the valid elements are
 * too few for the aggregation (a variance of fewer than `ddof + 1` elements).
 *
 * The definition is in `reductions/algebraic_reduction.cuh`. Each kind is instantiated in a
 * translation unit of its own.
 *
 * @throw cudf::logic_error if reduce does not compute the kind for the column type and
 * `output_dtype` (see `reduces`)
 *
 * @tparam K The aggregation kind
 * @param col The column to reduce
 * @param output_dtype The type of the result. Numbers reduced to another type of number
 * are accumulated in `int64_t` or `double` and the result is cast to this type
 * @param init An initial value to combine with the elements, for the kinds whose result
 * is their state
 * @param agg The requested aggregation, which holds any parameters of the kind
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resources used to allocate the returned scalar's device memory
 * @return The reduction as a scalar of type `output_dtype`
 */
template <aggregation::Kind K>
std::unique_ptr<scalar> algebraic_reduce(column_view const& col,
                                         data_type output_dtype,
                                         std::optional<std::reference_wrapper<scalar const>> init,
                                         reduce_aggregation const& agg,
                                         cuda::stream_ref stream,
                                         cudf::memory_resources mr);

/**
 * @brief Computes sum with overflow detection of signed integer or decimal elements in input column
 *
 * Returns a struct scalar with {sum: same type as input, overflow: bool} fields.
 * Supported input types: signed integers (int8/16/32/64) and decimals (decimal32/64/128).
 *
 * @throw std::invalid_argument if input column type is not a supported signed integer or decimal
 * @throw std::invalid_argument if `output_type` is not STRUCT
 *
 * @param col input column to compute sum with overflow detection
 * @param output_type data type of return type (must be STRUCT)
 * @param init initial value of the sum
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resource used to allocate the returned scalar's device memory
 * @return Struct scalar with sum and overflow flag
 */
std::unique_ptr<scalar> sum_overflow(column_view const& col,
                                     data_type const output_type,
                                     std::optional<std::reference_wrapper<scalar const>> init,
                                     cuda::stream_ref stream,
                                     cudf::memory_resources mr);

/**
 * @brief Computes index of the minimum element in the input column.
 *
 * If all elements in input column are null, output scalar is null.
 *
 * @param col input column to compute reduction
 * @param dispatch_type The type to dispatch on. For dictionary columns this must be the keys type;
 *                      for all other columns it must equal `col.type()`.
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resource used to allocate the returned scalar's device memory
 * @return Index of the minimum element as scalar of type `output_dtype`
 */
std::unique_ptr<scalar> argmin(column_view const& col,
                               data_type dispatch_type,
                               cuda::stream_ref stream,
                               cudf::memory_resources mr);

/**
 * @brief Computes index of the maximum element in the input column.
 *
 * If all elements in input column are null, output scalar is null.
 *
 * @param col input column to compute reduction
 * @param dispatch_type The type to dispatch on. For dictionary columns this must be the keys type;
 *                      for all other columns it must equal `col.type()`.
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resource used to allocate the returned scalar's device memory
 * @return Index of the maximum element as scalar of type `output_dtype`
 */
std::unique_ptr<scalar> argmax(column_view const& col,
                               data_type dispatch_type,
                               cuda::stream_ref stream,
                               cudf::memory_resources mr);

/**
 * @brief Computes the minimum and maximum values of the input column
 *
 * @param col input column to compute minmax
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resource used to allocate the returned column's device memory
 * @return A pair consisting of the minimum value and the maximum value
 */
std::pair<std::unique_ptr<scalar>, std::unique_ptr<scalar>> minmax(cudf::column_view const& col,
                                                                   cuda::stream_ref stream,
                                                                   cudf::memory_resources mr);

/**
 * @brief Compute frequency for each unique element in the input column.
 *
 * The result histogram is stored in structs column having two children. The first child contains
 * unique elements from the input, and the second child contains their corresponding frequencies.
 *
 * @param input The column to compute histogram
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resource used to allocate the returned scalar's device memory
 * @return A list_scalar storing a structs column as the result histogram
 */
std::unique_ptr<scalar> histogram(column_view const& input,
                                  cuda::stream_ref stream,
                                  cudf::memory_resources mr);

/**
 * @brief Merge multiple histograms together.
 *
 * @param input The input given as multiple histograms concatenated together
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resource used to allocate the returned scalar's device memory
 * @return A list_scalar storing the result histogram
 */
std::unique_ptr<scalar> merge_histogram(column_view const& input,
                                        cuda::stream_ref stream,
                                        cudf::memory_resources mr);

/**
 * @brief Returns nth element in input column
 *
 * A negative value `n` is interpreted as `n+count`, where `count` is the number of valid
 * elements in the input column if `null_handling` is `null_policy::EXCLUDE`, else `col.size()`.
 *
 * If all elements in input column are null, output scalar is null.
 *
 * @warning This function is expensive (invokes a kernel launch). So, it is not
 * recommended to be used in performance sensitive code or inside a loop.
 * It takes O(`col.size()`) time and space complexity for nullable column with
 * `null_policy::EXCLUDE` as input.
 *
 * @throw cudf::logic_error if n falls outside the range `[-count, count)` where `count` is the
 * number of valid * elements in the input column if `null_handling` is `null_policy::EXCLUDE`,
 * else `col.size()`.
 *
 * @param col input column to get nth element from
 * @param n index of element to get
 * @param null_handling Indicates if null values will be counted while indexing
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resource used to allocate the returned scalar's device memory
 * @return nth element as scalar
 */
std::unique_ptr<scalar> nth_element(column_view const& col,
                                    size_type n,
                                    null_policy null_handling,
                                    cuda::stream_ref stream,
                                    cudf::memory_resources mr);

/**
 * @brief Collect input column into a (list) scalar
 *
 * @param col input column to collect from
 * @param null_handling Indicates if null values will be counted while collecting
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resource used to allocate the returned scalar's device memory
 * @return collected list as scalar
 */
std::unique_ptr<scalar> collect_list(column_view const& col,
                                     null_policy null_handling,
                                     cuda::stream_ref stream,
                                     cudf::memory_resources mr);

/**
 * @brief Merge a bunch of list scalars into single list scalar
 *
 * @param col input list column representing numbers of list scalars to be merged
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resource used to allocate the returned scalar's device memory
 * @return merged list as scalar
 */
std::unique_ptr<scalar> merge_lists(lists_column_view const& col,
                                    cuda::stream_ref stream,
                                    cudf::memory_resources mr);

/**
 * @brief Collect input column into a (list) scalar without duplicated elements
 *
 * @param col input column to collect from
 * @param null_handling Indicates if null values will be counted while collecting
 * @param nulls_equal Indicates if null values will be considered as equal values
 * @param nans_equal Indicates if nan values will be considered as equal values
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resource used to allocate the returned scalar's device memory
 * @return collected list with unique elements as scalar
 */
std::unique_ptr<scalar> collect_set(column_view const& col,
                                    null_policy null_handling,
                                    null_equality nulls_equal,
                                    nan_equality nans_equal,
                                    cuda::stream_ref stream,
                                    cudf::memory_resources mr);

/**
 * @brief Merge a bunch of list scalars into single list scalar then drop duplicated elements
 *
 * @param col input list column representing numbers of list scalars to be merged
 * @param nulls_equal Indicates if null values will be considered as equal values
 * @param nans_equal Indicates if nan values will be considered as equal values
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resource used to allocate the returned scalar's device memory
 * @return collected list with unique elements as scalar
 */
std::unique_ptr<scalar> merge_sets(lists_column_view const& col,
                                   null_equality nulls_equal,
                                   nan_equality nans_equal,
                                   cuda::stream_ref stream,
                                   cudf::memory_resources mr);

/**
 * @brief Computes quantile value of the elements in the input column
 *
 * @see cudf::quantile for additional details
 *
 * @throw std::invalid_argument if the input column type is not an arithmetic type
 *
 * @param col Input column to compute quantile
 * @param quantile_value Quantile value in range [0,1]
 * @param interpolation Interpolation method
 * @param output_type Data type of return type
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resource used to allocate the returned scalar's device memory
 * @return Quantile as scalar of type `output_type`
 */
std::unique_ptr<cudf::scalar> quantile(column_view const& col,
                                       double quantile_value,
                                       cudf::interpolation interpolation,
                                       cudf::data_type const output_type,
                                       cuda::stream_ref stream,
                                       cudf::memory_resources mr);

/**
 * @brief Computes the number of unique elements in the input column
 *
 * @param col Input column to compute the number of unique elements
 * @param null_handling Indicates if null values will be counted while computing the number of
 * unique elements
 * @param output_dtype Data type of return type
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resource used to allocate the returned scalar's device memory
 * @return Number of unique elements as scalar of type `output_dtype`
 */
std::unique_ptr<scalar> nunique(column_view const& col,
                                null_policy null_handling,
                                data_type const output_dtype,
                                cuda::stream_ref stream,
                                cudf::memory_resources mr);

/**
 * @brief Returns the number of elements in the input column
 *
 * Returns `col.size()` or `col.size() - col.null_count()` depending on `null_handling`
 *
 * @param col Input column to compute the number of elements
 * @param null_handling Indicates if null values will be included in the count
 * @param output_type Data type of return type
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resource used to allocate the returned scalar's device memory
 * @return Number of elements as scalar of type `output_type`
 */
std::unique_ptr<scalar> count(column_view const& col,
                              null_policy null_handling,
                              data_type const output_type,
                              cuda::stream_ref stream,
                              cudf::memory_resources mr);

}  // namespace reduction::detail
}  // namespace cudf
