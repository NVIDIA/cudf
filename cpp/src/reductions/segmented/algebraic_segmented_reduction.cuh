/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "counts.hpp"
#include "update_validity.hpp"

#include <cudf/column/column_device_view.cuh>
#include <cudf/column/column_factories.hpp>
#include <cudf/detail/aggregation/aggregation.hpp>
#include <cudf/detail/aggregation/algebra/compose.hpp>
#include <cudf/detail/aggregation/algebra/concepts.hpp>
#include <cudf/detail/utilities/execution_env.hpp>
#include <cudf/reduction/detail/segmented_reduction.cuh>
#include <cudf/reduction/detail/segmented_reduction_functions.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/utilities/concepts.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/span.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <cuda/buffer>
#include <cuda/functional>
#include <cuda/iterator>
#include <cuda/std/concepts>
#include <cuda/stream>
#include <thrust/reduce.h>
#include <thrust/transform.h>

#include <cstddef>
#include <functional>
#include <memory>
#include <optional>

namespace cudf::reduction::detail {

/**
 * @brief The columns that kind `K` segmented-reduces by other means than its struct in the algebra.
 *
 * `algebraic_segmented_reduce<K>` calls `reduce` first, and dispatches through
 * `segmented_reduce_algebra` only if that returns `nullptr`. A kind with such columns (string
 * columns for MIN and MAX, which reduce row indices) specializes this in its translation unit
 * before instantiating `algebraic_segmented_reduce<K>`.
 */
template <aggregation::Kind K>
struct segmented_reduce_special_case {
  static std::unique_ptr<column> reduce(column_view const&,
                                        device_span<size_type const>,
                                        data_type,
                                        null_policy,
                                        std::optional<std::reference_wrapper<scalar const>>,
                                        segmented_reduce_aggregation const&,
                                        cuda::stream_ref,
                                        cudf::memory_resources)
  {
    return nullptr;
  }
};

/**
 * @brief Reduce each segment of `col` into a `Leaf` state on the device.
 *
 * Parameterized only on `Leaf` so that multiple requested output types sharing the same
 * intermediate leaf share one CUB segmented-reduction instantiation.
 */
template <algebra::commutative_monoid Leaf>
void segmented_reduce_column_states(column_view const& col,
                                    device_span<size_type const> offsets,
                                    Leaf const& leaf,
                                    typename Leaf::state_type const& initial_state,
                                    typename Leaf::state_type* d_states,
                                    cuda::stream_ref stream,
                                    cudf::memory_resources mr)
{
  using ElementType = typename Leaf::value_type;
  auto const dcol   = cudf::column_device_view::create(col, stream, mr.get_temporary_mr());
  if (col.has_nulls()) {
    auto it =
      cuda::transform_iterator(dcol->pair_begin<ElementType, true>(), algebra::lift_fn<Leaf>{leaf});
    segmented_reduce_states(
      it, offsets.begin(), offsets.end(), leaf, initial_state, d_states, stream, mr);
  } else {
    auto it = cuda::transform_iterator(dcol->begin<ElementType>(), algebra::lift_fn<Leaf>{leaf});
    segmented_reduce_states(
      it, offsets.begin(), offsets.end(), leaf, initial_state, d_states, stream, mr);
  }
}

template <typename State, typename Result>
void cast_state_column(State const* d_states,
                       size_type num_segments,
                       Result* d_out,
                       cuda::stream_ref stream,
                       cudf::memory_resources mr)
{
  thrust::transform(
    cudf::detail::exec_policy_nosync(stream, mr),
    d_states,
    d_states + num_segments,
    d_out,
    [] __device__(State const& state) -> Result { return static_cast<Result>(state); });
}

template <typename Source, typename Result, bool AcceptsInit, algebra::aggregation Aggregation>
  requires(algebra::commutative_monoid<algebra::single_leaf_t<Aggregation>> and
           cuda::std::same_as<typename algebra::single_leaf_t<Aggregation>::value_type,
                              device_storage_type_t<Source>> and
           cuda::std::same_as<algebra::result_t<Aggregation>, device_storage_type_t<Result>>)
std::unique_ptr<column> segmented_reduce_to_column(
  column_view const& col,
  device_span<size_type const> offsets,
  data_type output_dtype,
  null_policy null_handling,
  std::optional<std::reference_wrapper<scalar const>> init,
  Aggregation const& aggregation,
  cuda::stream_ref stream,
  cudf::memory_resources mr)
{
  using Leaf      = algebra::single_leaf_t<Aggregation>;
  using State     = typename Leaf::state_type;
  using ResultRep = device_storage_type_t<Result>;

  if constexpr (cudf::concepts::fixed_point<Result>) {
    CUDF_EXPECTS(output_dtype == col.type(), "Output type must be same as input column type.");
  }

  auto const leaf          = algebra::leaf_of(aggregation);
  auto const init_is_valid = init.has_value() and init.value().get().is_valid(stream);
  auto const initial_state = [&]() -> State {
    if constexpr (AcceptsInit) {
      if (init_is_valid) {
        using ScalarType = cudf::scalar_type_t<Source>;
        return leaf.lift(static_cast<ScalarType const*>(&init.value().get())->value(stream));
      }
    }
    return leaf.identity();
  }();

  auto const temp_mr      = mr.get_temporary_mr();
  auto const num_segments = static_cast<size_type>(offsets.size()) - 1;
  auto const out_dtype    = [&] {
    if constexpr (cudf::concepts::fixed_point<Result>) {
      auto const max_count = [&]() -> size_type {
        if constexpr (algebra::scale_depends_on_count<Leaf>) {
          auto const counts = segmented_counts(col.null_mask(),
                                               col.has_nulls(),
                                               offsets,
                                               null_policy::EXCLUDE,
                                               stream,
                                               mr.as_temporary());
          return thrust::reduce(cudf::detail::exec_policy_nosync(stream, mr),
                                counts.begin(),
                                counts.end(),
                                size_type{0},
                                cuda::maximum<size_type>{});
        } else {
          return 0;
        }
      }();
      auto const scale = algebra::result_scale(leaf, col.type().scale(), max_count);
      return data_type{type_to_id<Result>(), scale};
    } else {
      return output_dtype;
    }
  }();

  auto result =
    make_fixed_width_column(out_dtype, num_segments, mask_state::UNALLOCATED, stream, mr);
  auto* d_out = result->mutable_view().template data<ResultRep>();

  if constexpr (algebra::result_is_state<Aggregation>) {
    segmented_reduce_column_states(col, offsets, leaf, initial_state, d_out, stream, mr);
  } else if constexpr (algebra::casts_state<Aggregation>) {
    cuda::device_buffer<State> states{
      stream, temp_mr, static_cast<std::size_t>(num_segments), cuda::no_init};
    segmented_reduce_column_states(col, offsets, leaf, initial_state, states.data(), stream, mr);
    cast_state_column(states.data(), num_segments, d_out, stream, mr);
  } else {
    auto const counts = segmented_counts(
      col.null_mask(), col.has_nulls(), offsets, null_handling, stream, mr.as_temporary());
    cuda::device_buffer<State> states{
      stream, temp_mr, static_cast<std::size_t>(num_segments), cuda::no_init};
    segmented_reduce_column_states(col, offsets, leaf, initial_state, states.data(), stream, mr);
    thrust::transform(cudf::detail::exec_policy_nosync(stream, mr),
                      cuda::counting_iterator<size_type>{0},
                      cuda::counting_iterator<size_type>{num_segments},
                      d_out,
                      [d_states = states.data(), d_counts = counts.data(), aggregation] __device__(
                        size_type idx) -> ResultRep {
                        auto const count = d_counts[idx];
                        return count > 0 ? algebra::finalize(aggregation, d_states[idx], count)
                                         : ResultRep{0};
                      });
  }

  segmented_update_validity(*result, col, offsets, null_handling, init, stream, mr);
  return result;
}

template <aggregation::Kind K>
struct algebraic_segmented_reduction_fn {
  column_view const& col;
  device_span<size_type const> offsets;
  data_type output_dtype;
  null_policy null_handling;
  std::optional<std::reference_wrapper<scalar const>> init;
  segmented_reduce_aggregation const& agg;
  cuda::stream_ref stream;
  cudf::memory_resources mr;

  template <typename ElementType>
  struct result_type_fn {
    algebraic_segmented_reduction_fn const& self;

    template <typename ResultType>
    [[nodiscard]] std::unique_ptr<column> operator()() const
    {
      if constexpr (segmented_reduces<K, ElementType, ResultType>) {
        using Aggregation          = segmented_reduce_algebra_t<K, ElementType, ResultType>;
        constexpr bool AcceptsInit = segmented_reduces_with_init<K, ElementType, ResultType>;
        return segmented_reduce_to_column<ElementType, ResultType, AcceptsInit>(
          self.col,
          self.offsets,
          self.output_dtype,
          self.null_handling,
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
  [[nodiscard]] std::unique_ptr<column> operator()() const
  {
    if constexpr (segmented_reduces_from<K, ElementType>) {
      return cudf::type_dispatcher(output_dtype, result_type_fn<ElementType>{*this});
    } else {
      CUDF_FAIL("Reduction operator not supported for this type");
    }
  }
};

template <aggregation::Kind K>
std::unique_ptr<column> algebraic_segmented_reduce(
  column_view const& col,
  device_span<size_type const> offsets,
  data_type output_dtype,
  null_policy null_handling,
  std::optional<std::reference_wrapper<scalar const>> init,
  segmented_reduce_aggregation const& agg,
  cuda::stream_ref stream,
  cudf::memory_resources mr)
{
  static_assert(segmented_reduces_any<K>,
                "algebraic_segmented_reduce<K> instantiated for a kind with no "
                "segmented_reduce_algebra rule");
  if (auto result = segmented_reduce_special_case<K>::reduce(
        col, offsets, output_dtype, null_handling, init, agg, stream, mr)) {
    return result;
  }
  return cudf::type_dispatcher(col.type(),
                               algebraic_segmented_reduction_fn<K>{
                                 col, offsets, output_dtype, null_handling, init, agg, stream, mr});
}

}  // namespace cudf::reduction::detail
