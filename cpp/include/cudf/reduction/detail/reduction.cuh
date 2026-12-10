/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cudf/column/column_device_view.cuh>
#include <cudf/column/column_factories.hpp>
#include <cudf/detail/aggregation/algebra/concepts.hpp>
#include <cudf/detail/device_scalar.hpp>
#include <cudf/detail/iterator.cuh>
#include <cudf/detail/utilities/execution_env.hpp>
#include <cudf/dictionary/dictionary_column_view.hpp>
#include <cudf/reduction/detail/reduction_policy.cuh>
#include <cudf/utilities/concepts.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <cub/device/device_reduce.cuh>
#include <cuda/execution.tune.h>
#include <cuda/std/execution>
#include <cuda/std/iterator>
#include <cuda/stream>
#include <thrust/for_each.h>

#include <cstdint>
#include <optional>
#include <type_traits>

namespace cudf {
namespace reduction {

namespace algebra = cudf::detail::algebra;

namespace detail {

/**
 * @brief Unary functor: the state of a leaf for a row of a column.
 *
 * A null row is the identity of the leaf. A row of a dictionary column is lifted from its
 * key, so `Leaf::value_type` is the type of the keys. Whether the column has nulls and
 * whether it is a dictionary are members and not template parameters, so that one
 * reduction is compiled for the columns that are not read through `begin`.
 */
template <algebra::monoid Leaf>
struct row_state_fn {
  column_device_view col;
  void const* indices;  ///< The indices of the rows of a dictionary column
  void const* keys;     ///< The keys of a dictionary column whose keys have fixed width
  Leaf leaf;
  type_id index_type;  ///< The type of `indices`, EMPTY if `col` is not a dictionary column
  bool has_nulls;      ///< Whether any row of `col` is null

  __device__ typename Leaf::state_type operator()(size_type row) const
  {
    using T = typename Leaf::value_type;
    if (has_nulls and not col.is_valid_nocheck(row)) { return leaf.identity(); }
    return leaf.lift(index_type == type_id::EMPTY ? col.element<T>(row) : key<T>(row));
  }

 private:
  /**
   * @brief The key of a row of a dictionary column
   *
   * It reads the indices and fixed-width keys through pointers rather than through the
   * child columns: a reduction reads its input in many places, and the lookup through
   * `element<dictionary32>`, which dispatches over every column type, compiled into each
   * of them doubles the time to compile a reduction.
   */
  template <typename T>
  [[nodiscard]] __device__ T key(size_type row) const
  {
    auto const index = [&]() -> size_type {
      switch (index_type) {
        case type_id::INT8: return static_cast<int8_t const*>(indices)[row];
        case type_id::INT16: return static_cast<int16_t const*>(indices)[row];
        case type_id::INT32: return static_cast<int32_t const*>(indices)[row];
        default: return static_cast<size_type>(static_cast<int64_t const*>(indices)[row]);
      }
    }();
    if constexpr (cudf::is_fixed_width<T>()) {
      return static_cast<T const*>(keys)[index];
    } else {
      return col.child(dictionary_column_view::keys_column_index).template element<T>(index);
    }
  }
};

/**
 * @brief An iterator over the states of a leaf for the rows of a column, for a column that
 * has nulls or is a dictionary.
 *
 * A column that has no nulls and is not a dictionary is read faster through
 * `column_device_view::begin` and `algebra::lift_fn`.
 *
 * @param col The column
 * @param d_col The device view of `col`
 * @param leaf The leaf, whose `value_type` is the type of the elements of `col`, or of
 * its keys if it is a dictionary column
 */
template <algebra::monoid Leaf>
auto make_row_state_iterator(column_view const& col,
                             column_device_view const& d_col,
                             Leaf const& leaf)
{
  CUDF_EXPECTS(col.has_nulls() or cudf::is_dictionary(col.type()),
               "make_row_state_iterator requires a nullable or dictionary column");
  if (not cudf::is_dictionary(col.type())) {
    return cudf::detail::make_counting_transform_iterator(
      size_type{0},
      row_state_fn<Leaf>{d_col, nullptr, nullptr, leaf, type_id::EMPTY, col.has_nulls()});
  }
  auto const dictionary = dictionary_column_view(col);
  auto const indices    = dictionary.get_indices_annotated();  // sliced as `col` is
  auto const keys       = dictionary.keys();
  return cudf::detail::make_counting_transform_iterator(
    size_type{0},
    row_state_fn<Leaf>{d_col,
                       indices.head<uint8_t>() + indices.offset() * cudf::size_of(indices.type()),
                       cudf::is_fixed_width(keys.type())
                         ? keys.head<uint8_t>() + keys.offset() * cudf::size_of(keys.type())
                         : nullptr,
                       leaf,
                       indices.type().id(),
                       col.has_nulls()});
}

/**
 * @brief Combine a range of states of a leaf into one state.
 *
 * The reduction folds over a permutation of the input, so the leaf must be commutative.
 *
 * @tparam Leaf           the leaf of `cudf::detail::algebra` whose states are combined
 * @tparam InputIterator  the input iterator, yielding lifted states
 * @tparam OutputIterator the output iterator, to which a state is assigned
 *
 * @param d_in          the begin iterator
 * @param num_items     the number of items
 * @param leaf          the leaf
 * @param initial_value the state to start from
 * @param d_result      device iterator to write the resulting state to
 * @param stream        CUDA stream used for device memory operations and kernel launches
 * @param mr            Memory resources whose temporary resource is used for scratch allocations
 */
template <algebra::commutative_monoid Leaf, typename InputIterator, typename OutputIterator>
void reduce_states(InputIterator d_in,
                   cudf::size_type num_items,
                   Leaf const& leaf,
                   typename Leaf::state_type const& initial_value,
                   OutputIterator d_result,
                   cuda::stream_ref stream,
                   cudf::memory_resources mr)
{
  using BinaryOp       = algebra::combine_fn<Leaf>;
  auto const binary_op = BinaryOp{leaf};
  auto const env       = [&] {
    if constexpr (algebra::prefers_raking_block_reduce<Leaf>) {
      return cudf::detail::make_env(
        stream,
        mr.get_temporary_mr(),
        cuda::execution::tune(
          block_reduce_policy<typename Leaf::state_type, BinaryOp, cub::BLOCK_REDUCE_RAKING>{}));
    } else {
      return cudf::detail::make_env(stream, mr.get_temporary_mr());
    }
  }();
  CUDF_CUDA_TRY(
    cub::DeviceReduce::Reduce(d_in, d_result, num_items, binary_op, initial_value, env));
}

}  // namespace detail
}  // namespace reduction
}  // namespace cudf
