/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cudf/column/column_device_view.cuh>
#include <cudf/detail/aggregation/aggregation.hpp>
#include <cudf/detail/aggregation/algebra/compose.hpp>
#include <cudf/detail/aggregation/algebra/concepts.hpp>
#include <cudf/detail/device_scalar.hpp>
#include <cudf/detail/utilities/execution_env.hpp>
#include <cudf/dictionary/dictionary_column_view.hpp>
#include <cudf/reduction/detail/reduction.cuh>
#include <cudf/reduction/detail/reduction_functions.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/scalar/scalar_factories.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/traits.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <cuda/iterator>
#include <cuda/std/concepts>
#include <cuda/std/type_traits>
#include <cuda/stream>
#include <thrust/for_each.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <type_traits>

/**
 * @file algebraic_reduction.cuh
 * @brief The definition of `algebraic_reduce`: the reduction of a column with an
 * aggregation of `cudf::detail::algebra`, written once for all of them.
 *
 * The translation unit of an aggregation kind includes this file and instantiates
 * `algebraic_reduce` for the kind. Nothing here names a kind: `reduce_algebra` gives both
 * admission and the aggregation type.
 */

namespace cudf::reduction::detail {

/**
 * @brief The columns that kind `K` reduces by other means than its struct in the algebra
 *
 * `algebraic_reduce<K>` calls `reduce` first, and reduces the column itself only if that
 * returns no scalar. A kind with such columns (nested columns for MIN and MAX, which
 * reduce row indices) specialises this in its translation unit, before it
 * instantiates `algebraic_reduce<K>`.
 */
template <aggregation::Kind K>
struct reduce_special_case {
  static std::unique_ptr<scalar> reduce(column_view const&,
                                        data_type,
                                        std::optional<std::reference_wrapper<scalar const>>,
                                        reduce_aggregation const&,
                                        cuda::stream_ref,
                                        cudf::memory_resources)
  {
    return nullptr;
  }
};

/**
 * @brief Reduce the elements of `col` into a single `Leaf` state on the device.
 *
 * Parameterized only on `Leaf` so that multiple requested output types sharing the same
 * intermediate leaf share one CUB reduction instantiation.
 */
template <algebra::commutative_monoid Leaf>
void reduce_column_states(column_view const& col,
                          Leaf const& leaf,
                          typename Leaf::state_type const& initial_state,
                          typename Leaf::state_type* d_state,
                          cuda::stream_ref stream,
                          cudf::memory_resources mr)
{
  using ElementType = typename Leaf::value_type;
  auto const dcol   = cudf::column_device_view::create(col, stream, mr.get_temporary_mr());
  if (col.has_nulls() or cudf::is_dictionary(col.type())) {
    reduce_states(make_row_state_iterator(col, *dcol, leaf),
                  col.size(),
                  leaf,
                  initial_state,
                  d_state,
                  stream,
                  mr);
  } else {
    reduce_states(
      cuda::transform_iterator(dcol->begin<ElementType>(), algebra::lift_fn<Leaf>{leaf}),
      col.size(),
      leaf,
      initial_state,
      d_state,
      stream,
      mr);
  }
}

template <typename State, typename Result>
void cast_state_scalar(State const* d_state,
                       Result* d_result,
                       cuda::stream_ref stream,
                       cudf::memory_resources mr)
{
  thrust::for_each_n(
    cudf::detail::exec_policy_nosync(stream, mr),
    d_state,
    1,
    [d_result] __device__(State const& state) { *d_result = static_cast<Result>(state); });
}

/**
 * @brief Reduces a column of `Source` elements (or dictionary keys) to a scalar of `Result` with
 * an aggregation of the algebra.
 *
 * The rows are lifted to states of the leaf of the aggregation, a null row to the identity.
 * The states are combined, and the aggregation finalizes the combined state.
 */
template <typename Source, typename Result, bool AcceptsInit, algebra::aggregation Aggregation>
  requires(algebra::commutative_monoid<algebra::single_leaf_t<Aggregation>> and
           cuda::std::same_as<typename algebra::single_leaf_t<Aggregation>::value_type,
                              device_storage_type_t<Source>> and
           cuda::std::same_as<algebra::result_t<Aggregation>, device_storage_type_t<Result>>)
std::unique_ptr<scalar> reduce_to_scalar(column_view const& col,
                                         data_type element_type,
                                         data_type output_dtype,
                                         std::optional<std::reference_wrapper<scalar const>> init,
                                         Aggregation const& aggregation,
                                         cuda::stream_ref stream,
                                         cudf::memory_resources mr)
{
  using Leaf  = algebra::single_leaf_t<Aggregation>;
  using State = typename Leaf::state_type;

  CUDF_EXPECTS(!init.has_value() or !cudf::is_dictionary(col.type()),
               "Initial value not supported for dictionary reductions");

  auto const valid_count = col.size() - col.null_count();
  if (not algebra::is_valid(aggregation, valid_count)) {
    // Default-constructed scalars are invalid (null).
    return make_default_constructed_scalar(output_dtype, stream, mr);
  }

  auto const leaf          = algebra::leaf_of(aggregation);
  auto const init_is_valid = not init.has_value() or init.value().get().is_valid(stream);
  auto const initial_state = [&]() -> State {
    if constexpr (AcceptsInit) {
      if (init.has_value() and init_is_valid) {
        using ScalarType = cudf::scalar_type_t<Source>;
        return leaf.lift(static_cast<ScalarType const*>(&init.value().get())->value(stream));
      }
    }
    return leaf.identity();
  }();

  // A valid scalar of `Result`, whose value is assigned on the device
  auto const make_result = [&] {
    if constexpr (cudf::is_fixed_point<Result>()) {
      CUDF_EXPECTS(output_dtype == element_type, "Output type must be same as input column type.");
      // The number of combined elements, on which the scale of a product depends
      auto const count = valid_count + (init.has_value() ? 1 : 0);
      auto const scale = algebra::result_scale(leaf, element_type.scale(), count);
      return std::make_unique<cudf::scalar_type_t<Result>>(
        device_storage_type_t<Result>{}, numeric::scale_type{scale}, true, stream, mr);
    } else {
      return std::make_unique<cudf::scalar_type_t<Result>>(Result{}, true, stream, mr);
    }
  };

  auto const temp_mr = mr.get_temporary_mr();
  auto result        = [&]() -> std::unique_ptr<scalar> {
    if constexpr (cudf::concepts::string_view<Result>) {
      // The combined state is a view of a row. The scalar copies the string.
      cudf::detail::device_scalar<State> state{initial_state, stream, temp_mr};
      reduce_column_states(col, leaf, initial_state, state.data(), stream, mr);
      return std::make_unique<cudf::string_scalar>(state.value(stream), true, stream, mr);
    } else if constexpr (algebra::result_is_state<Aggregation>) {
      auto result = make_result();
      reduce_column_states(col, leaf, initial_state, result->data(), stream, mr);
      return result;
    } else if constexpr (algebra::casts_state<Aggregation>) {
      cudf::detail::device_scalar<State> state{initial_state, stream, temp_mr};
      reduce_column_states(col, leaf, initial_state, state.data(), stream, mr);
      auto result = make_result();
      cast_state_scalar(state.data(), result->data(), stream, mr);
      return result;
    } else {
      cudf::detail::device_scalar<State> state{initial_state, stream, temp_mr};
      reduce_column_states(col, leaf, initial_state, state.data(), stream, mr);
      auto result = make_result();
      thrust::for_each_n(
        cudf::detail::exec_policy_nosync(stream, mr),
        state.data(),
        1,
        [d_result = result->data(), aggregation, valid_count] __device__(State const& state) {
          *d_result = algebra::finalize(aggregation, state, valid_count);
        });
      return result;
    }
  }();
  result->set_valid_async(init_is_valid, stream);
  return result;
}

/// Reduces a column with the aggregation of kind `K`. Dispatched on the element type of the
/// column.
template <aggregation::Kind K>
struct algebraic_reduction_fn {
  column_view const& col;
  data_type element_type;
  data_type output_dtype;
  std::optional<std::reference_wrapper<scalar const>> init;
  reduce_aggregation const& agg;
  cuda::stream_ref stream;
  cudf::memory_resources mr;

  /// Reduces `ElementType` elements to a result of the requested type. Dispatched on the
  /// requested type.
  template <typename ElementType>
  struct result_type_fn {
    algebraic_reduction_fn const& self;

    template <typename ResultType>
    [[nodiscard]] std::unique_ptr<scalar> operator()() const
    {
      if constexpr (reduces<K, ElementType, ResultType>) {
        using Aggregation          = reduce_algebra_t<K, ElementType, ResultType>;
        constexpr bool AcceptsInit = reduces_with_init<K, ElementType, ResultType>;
        return reduce_to_scalar<ElementType, ResultType, AcceptsInit>(
          self.col,
          self.element_type,
          self.output_dtype,
          self.init,
          algebra::from_request<Aggregation>(self.agg),
          self.stream,
          self.mr);
      } else {
        CUDF_FAIL("Unsupported output data type");
      }
    }
  };

  template <typename ElementType>
  [[nodiscard]] std::unique_ptr<scalar> operator()() const
  {
    if constexpr (reduces_from<K, ElementType>) {
      return cudf::type_dispatcher(output_dtype, result_type_fn<ElementType>{*this});
    } else {
      CUDF_FAIL("Reduction operator not supported for this type");
    }
  }
};

template <aggregation::Kind K>
std::unique_ptr<scalar> algebraic_reduce(column_view const& col,
                                         data_type output_dtype,
                                         std::optional<std::reference_wrapper<scalar const>> init,
                                         reduce_aggregation const& agg,
                                         cuda::stream_ref stream,
                                         cudf::memory_resources mr)
{
  static_assert(reduces_any<K>,
                "algebraic_reduce<K> instantiated for a kind with no reduce_algebra rule");
  if (auto result = reduce_special_case<K>::reduce(col, output_dtype, init, agg, stream, mr)) {
    return result;
  }
  // No element to reduce: a null of the output type
  if (col.size() == col.null_count()) {
    return cudf::is_nested(output_dtype)
             ? make_empty_scalar_like(col, stream, mr)
             : make_default_constructed_scalar(output_dtype, stream, mr);
  }
  auto const element_type =
    cudf::is_dictionary(col.type()) ? dictionary_column_view(col).keys().type() : col.type();
  return cudf::type_dispatcher(
    element_type,
    algebraic_reduction_fn<K>{col, element_type, output_dtype, init, agg, stream, mr});
}

}  // namespace cudf::reduction::detail
