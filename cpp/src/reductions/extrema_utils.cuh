/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "nested_types_extrema_utils.cuh"

#include <cudf/aggregation.hpp>
#include <cudf/column/column_device_view.cuh>
#include <cudf/detail/utilities/device_operators.cuh>
#include <cudf/dictionary/detail/iterator.cuh>
#include <cudf/dictionary/dictionary_column_view.hpp>
#include <cudf/scalar/scalar_factories.hpp>
#include <cudf/utilities/concepts.hpp>
#include <cudf/utilities/traits.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <rmm/exec_policy.hpp>

#include <cuda/iterator>
#include <cuda/std/functional>
#include <cuda/std/type_traits>
#include <cuda/std/utility>
#include <cuda/stream>
#include <thrust/extrema.h>

namespace cudf::reduction::simple::detail {

/**
 * @brief An adapter to make a functor's operator() non-inlinable.
 *
 * This is to reduce compile time when compiling heavy binary comparators with thrust algorithms,
 * especially `thrust::reduce` and `thrust::min/max_element`.
 * @tparam Functor The functor to prevent inlining.
 */
template <typename Functor>
struct noinline_adapter_fn {
  Functor f;
  noinline_adapter_fn(Functor&& f_) : f{std::forward<Functor>(f_)} {}
  template <typename... Args>
  [[nodiscard]] __attribute__((noinline)) __device__ auto operator()(Args&&... args) const
    -> decltype(f(std::forward<Args>(args)...))
  {
    return f(std::forward<Args>(args)...);
  }
};

/**
 * @brief Orders row indices by `less` for ARGMIN and by its reverse for ARGMAX.
 *
 * Reversing `less` (rather than switching to `thrust::max_element`) lets ARGMIN and ARGMAX on
 * nested columns share one `thrust::min_element` instantiation, which still selects the first
 * occurrence of the extremum.
 */
template <typename Less>
struct directed_less_fn {
  Less less;
  bool is_min;

  __device__ bool operator()(size_type lhs, size_type rhs) const
  {
    return is_min ? less(lhs, rhs) : less(rhs, lhs);
  }
};

/**
 * @brief Unified strict-weak-ordering predicate for ARGMIN and ARGMAX via `thrust::min_element`.
 *
 * Returns true iff `lhs` strictly precedes `rhs` as the desired extremum (smaller for ARGMIN,
 * larger for ARGMAX). Floating-point values use `ieee_extremum_precedes` (NaN precedes all other
 * values; -0 < +0). Any valid element precedes any null element, and ties return false so
 * `thrust::min_element` always selects the first occurrence.
 */
struct arithmetic_extremum_precedes {
  bool is_min;

  template <typename T>
    requires(cuda::std::is_arithmetic_v<T>)
  __device__ bool operator()(T const& lhs, T const& rhs) const
  {
    if constexpr (cuda::std::is_floating_point_v<T>) {
      return is_min ? cudf::detail::ieee_extremum_precedes<true>(lhs, rhs)
                    : cudf::detail::ieee_extremum_precedes<false>(lhs, rhs);
    } else {
      return is_min ? (lhs < rhs) : (lhs > rhs);
    }
  }

  // Elements from `pair_begin`
  template <typename T>
  __device__ bool operator()(cudf::detail::value_and_validity<T> const& lhs,
                             cudf::detail::value_and_validity<T> const& rhs) const
  {
    return compare(lhs.is_valid, lhs.value, rhs.is_valid, rhs.value);
  }

  // Elements from `make_dictionary_pair_iterator`
  template <typename T>
  __device__ bool operator()(cuda::std::pair<T, bool> const& lhs,
                             cuda::std::pair<T, bool> const& rhs) const
  {
    return compare(lhs.second, lhs.first, rhs.second, rhs.first);
  }

 private:
  template <typename T>
  __device__ bool compare(bool lhs_valid, T const& lhs, bool rhs_valid, T const& rhs) const
  {
    if (lhs_valid && rhs_valid) { return (*this)(lhs, rhs); }
    return lhs_valid && !rhs_valid;
  }
};

/**
 * @brief Maps a floating-point row to an integer key that orders it for TOTALLY_ORDERED ARGMIN
 *
 * `find_totally_ordered_argmin` returns the first row with the smallest key, so ties select the
 * lowest index. The keys are signed integers ordered as
 * `-inf < ... < -0 < +0 < ... < +inf < NaN < null`:
 *
 * - A non-NaN value maps to `ordered_bits(value)`: its bit pattern as a signed integer, with the
 *   magnitude bits of a negative value inverted, so integer order matches floating-point order and
 *   -0 is less than +0, as in `totally_ordered_minimum`. The largest of these keys is that of
 *   +inf.
 * - Every NaN, whatever its sign and payload, maps to `max - 1`, which is greater than the key of
 *   +inf, so a NaN row is selected only when every valid row is NaN.
 * - A null row maps to `max`, so it is never selected over a valid row. `reduce` handles a column
 *   with no valid rows before ARGMIN runs.
 *
 * The selected row holds the MIN result.
 */
template <typename T>
struct totally_ordered_argmin_key_fn {
  using key_type = cudf::detail::float_bits_t<T>;

  __device__ key_type operator()(T value, bool is_valid = true) const
  {
    auto constexpr max_key = cuda::std::numeric_limits<key_type>::max();
    if (!is_valid) { return max_key; }
    if (cudf::detail::is_nan_bits(value)) { return max_key - 1; }
    return cudf::detail::ordered_bits(value);
  }

  // Elements from `pair_begin`
  __device__ key_type operator()(cudf::detail::value_and_validity<T> const& p) const
  {
    return (*this)(p.value, p.is_valid);
  }

  // Elements from `make_dictionary_pair_iterator`
  __device__ key_type operator()(cuda::std::pair<T, bool> const& p) const
  {
    return (*this)(p.first, p.second);
  }
};

/**
 * @brief Call reduce and return a scalar of the specified type for ARGMIN or ARGMAX.
 */
class arg_minmax_dispatcher {
  bool is_min_;              ///< ARGMIN if true, ARGMAX otherwise
  nan_semantics semantics_;  ///< NaN ordering for floating-point ARGMIN

  template <typename ElementType>
  static constexpr bool is_supported()
  {
    return !cudf::is_dictionary<ElementType>() && !std::is_same_v<ElementType, void>;
  }

  template <typename InputIterator, typename Comp = cuda::std::less<>>
  size_type find_min_idx(InputIterator it,
                         size_type size,
                         cuda::stream_ref stream,
                         cudf::memory_resources mr,
                         Comp&& comp = {}) const
  {
    auto const pos = thrust::min_element(rmm::exec_policy_nosync(stream, mr.get_temporary_mr()),
                                         it,
                                         it + size,
                                         std::forward<Comp>(comp));
    return static_cast<size_type>(cuda::std::distance(it, pos));
  }

  template <typename ElementType>
  [[nodiscard]] size_type find_totally_ordered_argmin(column_view const& input,
                                                      cuda::stream_ref stream,
                                                      cudf::memory_resources mr) const
  {
    auto const key_fn  = totally_ordered_argmin_key_fn<ElementType>{};
    auto const d_input = column_device_view::create(input, stream, mr.get_temporary_mr());
    if (is_dictionary(input.type())) {
      auto const p = cudf::dictionary::detail::make_dictionary_pair_iterator<ElementType>(
        *d_input, input.has_nulls());
      return find_min_idx(cuda::transform_iterator(p, key_fn), input.size(), stream, mr);
    }
    if (input.has_nulls()) {
      auto const it = cuda::transform_iterator(d_input->pair_begin<ElementType, true>(), key_fn);
      return find_min_idx(it, input.size(), stream, mr);
    }
    auto const it = cuda::transform_iterator(input.begin<ElementType>(), key_fn);
    return find_min_idx(it, input.size(), stream, mr);
  }

  template <cudf::concepts::nested ElementType>
  [[nodiscard]] size_type find_arg_minmax(column_view const& input,
                                          cuda::stream_ref stream,
                                          cudf::memory_resources mr) const
  {
    // Both generators have the same type; only their top-level null order differs.
    auto const find = [&](auto const& binop_generator) {
      using less_type = decltype(binop_generator.less());
      return find_min_idx(
        cuda::counting_iterator<cudf::size_type>{0},
        input.size(),
        stream,
        mr,
        noinline_adapter_fn{directed_less_fn<less_type>{binop_generator.less(), is_min_}});
    };
    using reduction::detail::arg_minmax_binop_generator;
    return is_min_
             ? find(arg_minmax_binop_generator::create<aggregation::ARGMIN>(input, stream, mr))
             : find(arg_minmax_binop_generator::create<aggregation::ARGMAX>(input, stream, mr));
  }

  // This function is used for types such as string, timestamp, fixed point, etc.
  // `input` may be the dictionary column itself (rather than its keys or a decoded column):
  // the lexicographic self_comparator compares `keys[indices[i]]` for dictionary columns
  // directly, so no decoding is required and no assumption is made that the keys are sorted.
  template <typename ElementType>
  [[nodiscard]] size_type find_arg_minmax(column_view const& input,
                                          cuda::stream_ref stream,
                                          cudf::memory_resources mr) const
    requires(not cudf::is_nested<ElementType>() and not cudf::is_numeric<ElementType>())
  {
    // ARGMAX orders DESCENDING so that both kinds select via `thrust::min_element`. DESCENDING
    // also inverts null comparisons, so null_order::BEFORE places nulls after every valid row for
    // ARGMAX just as null_order::AFTER does for ARGMIN.
    auto const col_orders = is_min_ ? std::vector<order>{} : std::vector<order>{order::DESCENDING};
    auto const null_orders =
      std::vector<null_order>{is_min_ ? null_order::AFTER : null_order::BEFORE};
    auto const comparator = cudf::detail::row::lexicographic::self_comparator{
      table_view{{input}}, col_orders, null_orders, stream, mr};
    auto d_comp =
      comparator.less<false /* has_nested_columns */>(nullate::DYNAMIC{input.has_nulls()});
    return find_min_idx(cuda::counting_iterator<cudf::size_type>{0},
                        input.size(),
                        stream,
                        mr,
                        noinline_adapter_fn{std::move(d_comp)});
  }

  template <cudf::concepts::arithmetic ElementType>  // integer + floating point numbers
  [[nodiscard]] size_type find_arg_minmax(column_view const& input,
                                          cuda::stream_ref stream,
                                          cudf::memory_resources mr) const
  {
    // TOTALLY_ORDERED only changes ARGMIN: both semantics select the first NaN for ARGMAX.
    if constexpr (cuda::std::is_floating_point_v<ElementType>) {
      if (is_min_ && semantics_ == nan_semantics::TOTALLY_ORDERED) {
        return find_totally_ordered_argmin<ElementType>(input, stream, mr);
      }
    }
    auto const precedes = arithmetic_extremum_precedes{is_min_};
    // Dictionary keys are not guaranteed to be sorted, so the index of the min/max index does
    // not identify the min/max key. Read `keys[indices[i]]` directly per row via a lazy
    // iterator instead of decoding (and copying) the whole column.
    if (is_dictionary(input.type())) {
      auto const d_dict = column_device_view::create(input, stream, mr.get_temporary_mr());
      if (input.has_nulls()) {
        auto const it =
          cudf::dictionary::detail::make_dictionary_pair_iterator<ElementType>(*d_dict, true);
        return find_min_idx(it, input.size(), stream, mr, precedes);
      } else {
        auto const it = cudf::dictionary::detail::make_dictionary_iterator<ElementType>(*d_dict);
        return find_min_idx(it, input.size(), stream, mr, precedes);
      }
    }
    if (input.has_nulls()) {
      auto const d_input = column_device_view::create(input, stream, mr.get_temporary_mr());
      return find_min_idx(
        d_input->pair_begin<ElementType, true>(), input.size(), stream, mr, precedes);
    } else {
      return find_min_idx(input.begin<ElementType>(), input.size(), stream, mr, precedes);
    }
  }

 public:
  explicit arg_minmax_dispatcher(bool is_min, nan_semantics semantics = nan_semantics::UNORDERED)
    : is_min_{is_min}, semantics_{semantics}
  {
  }

  /**
   * @brief Called by the type-dispatcher to reduce the input column.
   *
   * @tparam ElementType The input column type
   * @param input Input column
   * @param stream CUDA stream used for device memory operations and kernel launches
   * @param mr Memory resources used for temporary allocations and the returned scalar
   */
  template <typename ElementType>
  [[nodiscard]] std::unique_ptr<scalar> operator()(column_view const& input,
                                                   cuda::stream_ref stream,
                                                   cudf::memory_resources mr) const
    requires(is_supported<ElementType>())
  {
    auto const idx = find_arg_minmax<ElementType>(input, stream, mr.as_temporary());
    return make_fixed_width_scalar<size_type>(idx, stream, mr.get_output_mr());
  }

  template <typename ElementType>
  std::unique_ptr<scalar> operator()(column_view const&,
                                     cuda::stream_ref,
                                     cudf::memory_resources) const
    requires(not is_supported<ElementType>())
  {
    CUDF_FAIL("ARGMIN/ARGMAX is not supported for this type");
  }
};

}  // namespace cudf::reduction::simple::detail

namespace cudf::reduction::detail {

/**
 * @brief Shared ARGMIN/ARGMAX implementation, instantiated only in argmin.cu so that both
 * aggregations reuse the same kernels.
 *
 * @param input Input column
 * @param dispatch_type Type used to dispatch the input column
 * @param is_min Compute ARGMIN if true, ARGMAX otherwise
 * @param semantics NaN ordering for floating-point ARGMIN; ignored for ARGMAX
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Memory resources used for temporary allocations and the returned scalar
 * @return Scalar holding the index of the selected row
 */
std::unique_ptr<scalar> arg_minmax(column_view const& input,
                                   data_type dispatch_type,
                                   bool is_min,
                                   nan_semantics semantics,
                                   cuda::stream_ref stream,
                                   cudf::memory_resources mr);

}  // namespace cudf::reduction::detail
