/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "groupby/hash/single_pass_reductions.cuh"
#include "warp_aggregate.hpp"

#include <cudf/detail/copy.hpp>
#include <cudf/detail/utilities/device_atomics.cuh>
#include <cudf/detail/utilities/grid_1d.cuh>
#include <cudf/utilities/bit.hpp>
#include <cudf/utilities/concepts.hpp>
#include <cudf/utilities/traits.cuh>

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cuda/std/bit>
#include <cuda/std/cmath>
#include <cuda/std/concepts>
#include <cuda/std/type_traits>

#include <cstdint>

namespace cudf::groupby {
namespace {

namespace hash = detail::hash;
namespace cg   = cooperative_groups;

template <typename T, aggregation::Kind K>
constexpr bool is_warp_aggregation_supported = [] {
  if constexpr (cuda::std::same_as<T, numeric::decimal128> &&
                (K == aggregation::SUM || K == aggregation::MEAN)) {
    return true;  // These sums have a dedicated existing 128-bit atomic addition.
  }
  if constexpr (hash::is_reduction_supported<T>(K) &&
                (K == aggregation::SUM || K == aggregation::MEAN ||
                 K == aggregation::SUM_OF_SQUARES || K == aggregation::PRODUCT ||
                 K == aggregation::MIN || K == aggregation::MAX)) {
    using Result = hash::rep_type_t<cudf::detail::target_type_t<T, K>>;
    return sizeof(hash::rep_type_t<T>) <= sizeof(int64_t) && sizeof(Result) <= sizeof(int64_t) &&
           cudf::has_atomic_support<Result>();
  }
  return false;
}();

struct aggregation_column {
  void* output{};
  bitmask_type* validity{};
  bool is_int64{};  ///< Whether a count column is INT64 instead of `size_type`
};

struct aggregation_columns {
  aggregation_column sum, mean, min, max, product, sum_of_squares, count_valid, count_all;

  aggregation_column& operator[](aggregation::Kind kind)
  {
    switch (kind) {
      case aggregation::SUM: return sum;
      case aggregation::MEAN: return mean;
      case aggregation::MIN: return min;
      case aggregation::MAX: return max;
      case aggregation::PRODUCT: return product;
      case aggregation::SUM_OF_SQUARES: return sum_of_squares;
      case aggregation::COUNT_VALID: return count_valid;
      case aggregation::COUNT_ALL: return count_all;
      default: CUDF_FAIL("Unsupported kind for warp aggregation");
    }
  }
};

// Public CG collectives shuffle this trivially-copyable representation without narrowing it.
// Unsigned word arithmetic keeps every carry and avoids signed overflow in the local reduction.
struct int128_words {
  uint64_t low;
  uint64_t high;
};
static_assert(sizeof(int128_words) == sizeof(__int128_t));
static_assert(cuda::std::is_trivially_copyable_v<int128_words>);

struct int128_sum {
  __device__ int128_words operator()(int128_words lhs, int128_words rhs) const
  {
    auto const low = lhs.low + rhs.low;
    return {low, lhs.high + rhs.high + static_cast<uint64_t>(low < lhs.low)};
  }
};

template <typename T, typename Op>
__device__ T reduce_group_value(cg::coalesced_group const& thread_group, T value, Op operation)
{
  if constexpr (cuda::std::same_as<T, __int128_t>) {
    static_assert(cuda::std::same_as<Op, cudf::DeviceSum>);
    auto const bits = static_cast<__uint128_t>(value);
    auto const packed =
      int128_words{static_cast<uint64_t>(bits), static_cast<uint64_t>(bits >> 64)};
    auto const result = cg::reduce(thread_group, packed, int128_sum{});
    auto const output = (static_cast<__uint128_t>(result.high) << 64) | result.low;
    return cuda::std::bit_cast<__int128_t>(output);
  } else {
    return cg::reduce(thread_group, value, operation);
  }
}

template <typename T, aggregation::Kind K>
__device__ void aggregate_value(hash::rep_type_t<T> input,
                                cg::coalesced_group const& thread_group,
                                size_type target,
                                aggregation_column column)
{
  if constexpr (is_warp_aggregation_supported<T, K>) {
    if (column.output == nullptr) { return; }
    using Result = hash::rep_type_t<cudf::detail::target_type_t<T, K>>;
    using Op     = cudf::detail::corresponding_operator_t<K>;
    auto value   = static_cast<Result>(input);
    if constexpr (K == aggregation::SUM_OF_SQUARES) { value *= value; }
    auto combine = thread_group.size() > 1;
    if constexpr (cuda::std::is_floating_point_v<Result> &&
                  (cuda::std::same_as<Op, cudf::DeviceMin> ||
                   cuda::std::same_as<Op, cudf::DeviceMax>)) {
      if (combine) {
        // Existing MIN/MAX are order-sensitive for NaNs and signed-zero ties. Keep
        // every original atomic in those thread groups.
        auto const exceptional = cuda::std::isnan(value) || value == 0;
        combine = cg::reduce(thread_group, static_cast<int>(exceptional), cg::plus<int>{}) == 0;
      }
    }
    auto const combined = combine ? reduce_group_value(thread_group, value, Op{}) : value;
    if (!combine || thread_group.thread_rank() == 0) {
      if (column.validity != nullptr && !cudf::bit_is_set(column.validity, target)) {
        cudf::set_bit(column.validity, target);
      }
      auto* const output = static_cast<Result*>(column.output);
      if constexpr (cuda::std::same_as<Result, __int128_t>) {
        static_assert(cuda::std::same_as<Op, cudf::DeviceSum>);
        cudf::detail::atomic_add(output + target, combined);
      } else {
        cudf::detail::genericAtomicOperation(output + target, combined, Op{});
      }
    }
  }
}

__device__ void aggregate_count(cg::coalesced_group const& thread_group,
                                size_type target,
                                aggregation_column column)
{
  if (column.output != nullptr && thread_group.thread_rank() == 0) {
    if (column.is_int64) {
      cudf::detail::atomic_add(static_cast<int64_t*>(column.output) + target,
                               static_cast<int64_t>(thread_group.size()));
    } else {
      cudf::detail::atomic_add(static_cast<size_type*>(column.output) + target,
                               static_cast<size_type>(thread_group.size()));
    }
  }
}

// Equal targets can be noncontiguous within a warp; labeled_partition groups lanes with the same
// target. All requested aggregations share the input load and valid-row partition.
template <typename T>
CUDF_KERNEL void __launch_bounds__(partial_aggregation_block_size)
  aggregate_warp_kernel(size_type num_rows,
                        size_type const* group_ids,
                        size_type capacity,
                        size_type partials_per_group,
                        detail::value_accessor<hash::rep_type_t<T>> values,
                        bool has_nulls,
                        aggregation_columns outputs)
{
  auto const row = cudf::detail::grid_1d::global_thread_id();
  if (row >= num_rows) { return; }
  auto const group = group_ids[row];
  if (group < 0) { return; }
  auto const partial =
    static_cast<size_type>(blockIdx.x % static_cast<uint32_t>(partials_per_group));
  auto const target = partial * capacity + group;

  // COUNT_ALL also includes rows with null values.
  if (outputs.count_all.output != nullptr) {
    auto const all_rows = cg::labeled_partition(cg::coalesced_threads(), target);
    aggregate_count(all_rows, target, outputs.count_all);
  }
  if (has_nulls && values.col.is_null_nocheck(row)) { return; }

  auto const thread_group = cg::labeled_partition(cg::coalesced_threads(), target);
  aggregate_count(thread_group, target, outputs.count_valid);
  if constexpr (is_warp_aggregation_supported<T, aggregation::SUM> ||
                is_warp_aggregation_supported<T, aggregation::MEAN> ||
                is_warp_aggregation_supported<T, aggregation::MIN> ||
                is_warp_aggregation_supported<T, aggregation::MAX> ||
                is_warp_aggregation_supported<T, aggregation::PRODUCT> ||
                is_warp_aggregation_supported<T, aggregation::SUM_OF_SQUARES>) {
    // Count-only requests do not need to read or decode the input value.
    if (outputs.sum.output || outputs.mean.output || outputs.min.output || outputs.max.output ||
        outputs.product.output || outputs.sum_of_squares.output) {
      auto const value = values(row);
      aggregate_value<T, aggregation::SUM>(value, thread_group, target, outputs.sum);
      aggregate_value<T, aggregation::MEAN>(value, thread_group, target, outputs.mean);
      aggregate_value<T, aggregation::MIN>(value, thread_group, target, outputs.min);
      aggregate_value<T, aggregation::MAX>(value, thread_group, target, outputs.max);
      aggregate_value<T, aggregation::PRODUCT>(value, thread_group, target, outputs.product);
      aggregate_value<T, aggregation::SUM_OF_SQUARES>(
        value, thread_group, target, outputs.sum_of_squares);
    }
  }
}

struct aggregation_dispatch {
  template <typename T>
  void operator()(column_view const& input,
                  aggregation_columns outputs,
                  device_span<size_type const> group_ids,
                  size_type capacity,
                  size_type partials_per_group,
                  cuda::stream_ref stream,
                  cudf::memory_resources mr) const
  {
    CUDF_EXPECTS(
      (!outputs.sum.output || is_warp_aggregation_supported<T, aggregation::SUM>) &&
        (!outputs.mean.output || is_warp_aggregation_supported<T, aggregation::MEAN>) &&
        (!outputs.min.output || is_warp_aggregation_supported<T, aggregation::MIN>) &&
        (!outputs.max.output || is_warp_aggregation_supported<T, aggregation::MAX>) &&
        (!outputs.product.output || is_warp_aggregation_supported<T, aggregation::PRODUCT>) &&
        (!outputs.sum_of_squares.output ||
         is_warp_aggregation_supported<T, aggregation::SUM_OF_SQUARES>),
      "Unsupported type and aggregation kind for warp aggregation");
    auto const values   = column_device_view::create(input, stream, mr.get_temporary_mr());
    auto const num_rows = static_cast<size_type>(group_ids.size());
    cudf::detail::grid_1d const grid{num_rows, partial_aggregation_block_size};
    aggregate_warp_kernel<T><<<grid.num_blocks, grid.num_threads_per_block, 0, stream.get()>>>(
      num_rows,
      group_ids.data(),
      capacity,
      partials_per_group,
      detail::value_accessor<hash::rep_type_t<T>>{*values},
      input.has_nulls(),
      outputs);
    CUDF_CUDA_TRY(cudaGetLastError());
  }

  template <typename T>
    requires(cudf::concepts::nested<T> or cudf::concepts::dictionary<T>)
  void operator()(column_view const&,
                  aggregation_columns,
                  device_span<size_type const>,
                  size_type,
                  size_type,
                  cuda::stream_ref,
                  cudf::memory_resources) const
  {
    CUDF_FAIL("Unsupported type for warp aggregation");
  }
};

}  // namespace

void compute_warp_aggregates(table_view const& values,
                             host_span<aggregation::Kind const> kinds,
                             device_span<size_type const> group_ids,
                             size_type capacity,
                             size_type partials_per_group,
                             mutable_table_view const& output,
                             cuda::stream_ref stream,
                             cudf::memory_resources mr)
{
  CUDF_EXPECTS(partials_per_group > 0, "partials_per_group must be positive");
  CUDF_EXPECTS(output.num_columns() == 0 or
                 output.num_rows() >= static_cast<int64_t>(capacity) * partials_per_group,
               "Output is smaller than capacity * partials_per_group");

  for (size_type begin = 0; begin < values.num_columns();) {
    auto const& input = values.column(begin);
    aggregation_columns columns{};
    auto end = begin;
    while (end < values.num_columns() &&
           cudf::detail::is_shallow_equivalent(input, values.column(end))) {
      auto& column = columns[kinds[end]];
      // Separate requests can alias the same input. Keep both outputs for repeated kinds.
      if (column.output != nullptr) { break; }
      column = {output.column(end).head(),
                output.column(end).null_mask(),
                output.column(end).type().id() == type_id::INT64};
      ++end;
    }
    auto const type = cudf::is_dictionary(input.type())
                        ? dictionary_column_view(input).keys().type()
                        : input.type();
    type_dispatcher(type,
                    aggregation_dispatch{},
                    input,
                    columns,
                    group_ids,
                    capacity,
                    partials_per_group,
                    stream,
                    mr);
    begin = end;
  }
}

}  // namespace cudf::groupby
