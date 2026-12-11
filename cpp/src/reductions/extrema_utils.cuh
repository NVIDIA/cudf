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
 * @brief Ordering for arithmetic ARGMIN/ARGMAX that selects the row holding the MIN/MAX result
 *
 * `thrust::min_element` (ARGMIN) and `thrust::max_element` (ARGMAX) return the first row that is
 * ordered at the extreme. Floating-point values use `ieee_extremum_precedes`: NaN is selected
 * before every other value and -0 is less than +0, as in `DeviceMin`/`DeviceMax`.
 *
 * Elements given as (value, validity) pairs order a null after every valid element for ARGMIN
 * and before every valid element for ARGMAX, so a null row is selected only if every row is null.
 * Replacing nulls with the operator identity instead would tie with a valid infinity (or the
 * largest/smallest integer) and could select the null row.
 */
template <aggregation::Kind K>
struct arithmetic_extremum_less {
  template <typename T>
    requires(cuda::std::is_arithmetic_v<T>)
  __device__ bool operator()(T const& lhs, T const& rhs) const
  {
    if constexpr (cuda::std::is_floating_point_v<T>) {
      return K == aggregation::ARGMIN ? cudf::detail::ieee_extremum_precedes<true>(lhs, rhs)
                                      : cudf::detail::ieee_extremum_precedes<false>(rhs, lhs);
    } else {
      return lhs < rhs;
    }
  }

  // Elements from `make_pair_iterator`
  template <typename T>
  __device__ bool operator()(cudf::detail::value_and_validity<T> const& lhs,
                             cudf::detail::value_and_validity<T> const& rhs) const
  {
    return compare(lhs.value, lhs.is_valid, rhs.value, rhs.is_valid);
  }

  // Elements from `make_dictionary_pair_iterator`
  template <typename T>
  __device__ bool operator()(cuda::std::pair<T, bool> const& lhs,
                             cuda::std::pair<T, bool> const& rhs) const
  {
    return compare(lhs.first, lhs.second, rhs.first, rhs.second);
  }

 private:
  template <typename T>
  __device__ bool compare(T const& lhs, bool lhs_valid, T const& rhs, bool rhs_valid) const
  {
    if (lhs_valid && rhs_valid) { return (*this)(lhs, rhs); }
    return K == aggregation::ARGMIN ? (lhs_valid && !rhs_valid) : (!lhs_valid && rhs_valid);
  }
};

/**
 * @brief Call reduce and return a scalar of the specified type, specialized for ARGMIN and
 * ARGMAX aggregations.
 *
 * @tparam K The aggregation to execute on the column, must be either ARGMIN or ARGMAX.
 */
template <aggregation::Kind K>
class arg_minmax_dispatcher {
  static_assert(K == aggregation::ARGMIN or K == aggregation::ARGMAX,
                "Aggregation kind must be either ARGMIN or ARGMAX");

  template <typename ElementType>
  static constexpr bool is_supported()
  {
    return !cudf::is_dictionary<ElementType>() && !std::is_same_v<ElementType, void>;
  }

  template <typename InputIterator, typename... Args>
  size_type find_extremum_idx(InputIterator it,
                              size_type size,
                              cuda::stream_ref stream,
                              cudf::memory_resources mr,
                              Args&&... args) const
  {
    auto const temp_mr = mr.get_temporary_mr();
    auto const pos     = [&] {
      if constexpr (K == aggregation::ARGMIN) {
        return thrust::min_element(
          rmm::exec_policy_nosync(stream, temp_mr), it, it + size, std::forward<Args>(args)...);
      } else {
        return thrust::max_element(
          rmm::exec_policy_nosync(stream, temp_mr), it, it + size, std::forward<Args>(args)...);
      }
    }();
    return static_cast<size_type>(cuda::std::distance(it, pos));
  }

  template <cudf::concepts::nested ElementType>
  [[nodiscard]] size_type find_arg_minmax(column_view const& input,
                                          cuda::stream_ref stream,
                                          cudf::memory_resources mr) const
  {
    using Op = std::conditional_t<K == aggregation::ARGMIN,
                                  reduction::detail::op::min,
                                  reduction::detail::op::max>;
    auto const binop_generator =
      reduction::detail::arg_minmax_binop_generator::create<Op>(input, stream, mr);
    return find_extremum_idx(cuda::counting_iterator<cudf::size_type>{0},
                             input.size(),
                             stream,
                             mr,
                             noinline_adapter_fn{binop_generator.less()});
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
    // Nulls are considered "greater" (ARGMIN), or "less" (ARGMAX) than non-null values.
    auto const null_orders =
      std::vector<null_order>{K == aggregation::ARGMIN ? null_order::AFTER : null_order::BEFORE};
    auto const comparator = cudf::detail::row::lexicographic::self_comparator{
      table_view{{input}}, {}, null_orders, stream, mr};
    auto d_comp =
      comparator.less<false /* has_nested_columns */>(nullate::DYNAMIC{input.has_nulls()});
    return find_extremum_idx(cuda::counting_iterator<cudf::size_type>{0},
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
    auto const less = arithmetic_extremum_less<K>{};
    // Dictionary keys are not guaranteed to be sorted, so the index of the min/max index does
    // not identify the min/max key. Read `keys[indices[i]]` directly per row via a lazy
    // iterator instead of decoding (and copying) the whole column.
    if (is_dictionary(input.type())) {
      auto const d_dict = column_device_view::create(input, stream, mr.get_temporary_mr());
      if (input.has_nulls()) {
        auto const it =
          cudf::dictionary::detail::make_dictionary_pair_iterator<ElementType>(*d_dict, true);
        return find_extremum_idx(it, input.size(), stream, mr, less);
      }
      auto const it = cudf::dictionary::detail::make_dictionary_iterator<ElementType>(*d_dict);
      return find_extremum_idx(it, input.size(), stream, mr, less);
    }
    if (input.has_nulls()) {
      auto const d_input = column_device_view::create(input, stream, mr.get_temporary_mr());
      return find_extremum_idx(
        d_input->pair_begin<ElementType, true>(), input.size(), stream, mr, less);
    } else {
      return find_extremum_idx(input.begin<ElementType>(), input.size(), stream, mr, less);
    }
  }

 public:
  /**
   * @brief Called by the type-dispatcher to reduce the input column.
   *
   * @tparam ElementType The input column type
   * @param input Input column (must be numeric)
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
