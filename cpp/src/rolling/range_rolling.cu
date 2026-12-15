/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "detail/range_rolling.hpp"
#include "detail/rolling.hpp"

#include <cudf/column/column.hpp>
#include <cudf/column/column_device_view.cuh>
#include <cudf/column/column_view.hpp>
#include <cudf/detail/groupby/groupby_helper.hpp>
#include <cudf/detail/iterator.cuh>
#include <cudf/detail/nvtx/ranges.hpp>
#include <cudf/detail/rolling.hpp>
#include <cudf/detail/utilities/execution_env.hpp>
#include <cudf/rolling.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/resource_ref.hpp>

#include <cub/device/device_segmented_reduce.cuh>
#include <cuda/buffer>
#include <cuda/functional>
#include <cuda/iterator>
#include <cuda/stream>
#include <thrust/for_each.h>

#include <cstddef>
#include <memory>
#include <optional>
#include <utility>
#include <variant>

namespace CUDF_EXPORT cudf {
namespace detail {

cuda::device_buffer<cudf::size_type> nulls_per_group(column_view const& orderby,
                                                     device_span<size_type const> offsets,
                                                     cuda::stream_ref stream,
                                                     cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  auto d_orderby        = column_device_view::create(orderby, stream);
  auto const num_groups = offsets.size() - 1;
  std::size_t bytes{0};
  auto is_null_it = cudf::detail::make_counting_transform_iterator(
    cudf::size_type{0},
    cuda::proclaim_return_type<size_type>(
      [orderby = *d_orderby] __device__(size_type i) -> size_type {
        return static_cast<size_type>(orderby.is_null_nocheck(i));
      }));
  cuda::device_buffer<cudf::size_type> null_counts{
    stream, mr.get_output_mr(), num_groups, cuda::no_init};
  cub::DeviceSegmentedReduce::Sum(nullptr,
                                  bytes,
                                  is_null_it,
                                  null_counts.begin(),
                                  num_groups,
                                  offsets.begin(),
                                  offsets.begin() + 1,
                                  stream.get());
  auto tmp = cuda::device_buffer<std::byte>(stream, mr.get_temporary_mr(), bytes, cuda::no_init);
  cub::DeviceSegmentedReduce::Sum(tmp.data(),
                                  bytes,
                                  is_null_it,
                                  null_counts.begin(),
                                  num_groups,
                                  offsets.begin(),
                                  offsets.begin() + 1,
                                  stream.get());
  return null_counts;
}

std::unique_ptr<column> make_range_window(
  column_view const& orderby,
  std::optional<rolling::preprocessed_group_info> const& grouping,
  rolling::direction direction,
  order order,
  null_order null_order,
  range_window_type window,
  cuda::stream_ref stream,
  cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  bool const nulls_at_start = (order == order::ASCENDING && null_order == null_order::BEFORE) ||
                              (order == order::DESCENDING && null_order == null_order::AFTER);

  return std::visit(
    [&](auto const& window_bound) -> std::unique_ptr<column> {
      auto const delta = normalize_delta(window_bound);
      // Type-independent invariants for a per-row delta column are enforced once here, regardless
      // of the orderby type. The orderby-type-specific type relationship is checked per-type in
      // range_window_clamper::operator().
      if (auto const* delta_col = std::get_if<column_view>(&delta)) {
        CUDF_EXPECTS(delta_col->size() == orderby.size(),
                     "Delta column must have the same number of rows as the orderby column.");
        CUDF_EXPECTS(!delta_col->has_nulls(), "Delta column must not contain nulls.");
      }
      return dispatch_range_window(
        window_bound, orderby, direction, order, grouping, nulls_at_start, delta, stream, mr);
    },
    window);
}

std::pair<std::unique_ptr<column>, std::unique_ptr<column>> make_window_extents(
  table_view const& group_keys,
  column_view const& orderby,
  order order,
  null_order null_order,
  range_window_type preceding,
  range_window_type following,
  cuda::stream_ref stream,
  cudf::memory_resources mr)
{
  CUDF_EXPECTS(
    group_keys.num_columns() == 0 || group_keys.num_rows() == orderby.size(),
    "If a grouping table is provided, it must have same number of rows as the orderby column.");
  if (group_keys.num_columns() > 0) {
    using cudf::groupby::detail::groupby_helper;
    groupby_helper helper{group_keys, null_policy::INCLUDE, sorted::YES};
    auto const& labels  = helper.group_labels(stream, mr);
    auto const& offsets = helper.group_offsets(stream, mr);
    auto per_group_nulls =
      orderby.has_nulls()
        ? nulls_per_group(orderby, offsets, stream, mr.as_temporary())
        : cuda::device_buffer<size_type>{stream, mr.get_temporary_mr(), 0, cuda::no_init};
    auto grouping = detail::rolling::preprocessed_group_info{labels, offsets, per_group_nulls};
    return {
      make_range_window(
        orderby, grouping, rolling::direction::PRECEDING, order, null_order, preceding, stream, mr),
      make_range_window(orderby,
                        grouping,
                        rolling::direction::FOLLOWING,
                        order,
                        null_order,
                        following,
                        stream,
                        mr)};
  } else {
    return {make_range_window(orderby,
                              std::nullopt,
                              rolling::direction::PRECEDING,
                              order,
                              null_order,
                              preceding,
                              stream,
                              mr),
            make_range_window(orderby,
                              std::nullopt,
                              rolling::direction::FOLLOWING,
                              order,
                              null_order,
                              following,
                              stream,
                              mr)};
  }
}

void extents_to_relative_windows(mutable_column_view starts,
                                 mutable_column_view ends,
                                 cuda::stream_ref stream,
                                 cudf::memory_resources mr)
{
  if (starts.size() == 0) { return; }
  auto* d_starts = starts.begin<size_type>();
  auto* d_ends   = ends.begin<size_type>();
  thrust::for_each(cudf::detail::exec_policy_nosync(stream, mr),
                   cuda::counting_iterator<size_type>{0},
                   cuda::counting_iterator<size_type>{starts.size()},
                   [d_starts, d_ends] __device__(size_type i) {
                     d_starts[i] = i - d_starts[i] + 1;
                     d_ends[i]   = d_ends[i] - i - 1;
                   });
}

}  // namespace detail

std::pair<std::unique_ptr<column>, std::unique_ptr<column>> make_window_extents(
  table_view const& group_keys,
  column_view const& orderby,
  order order,
  null_order null_order,
  range_window_type preceding,
  range_window_type following,
  cuda::stream_ref stream,
  cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  return detail::make_window_extents(
    group_keys, orderby, order, null_order, preceding, following, stream, mr);
}

std::pair<std::unique_ptr<column>, std::unique_ptr<column>> make_range_windows(
  table_view const& group_keys,
  column_view const& orderby,
  order order,
  null_order null_order,
  range_window_type preceding,
  range_window_type following,
  cuda::stream_ref stream,
  cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  auto [starts, ends] = detail::make_window_extents(
    group_keys, orderby, order, null_order, preceding, following, stream, mr);
  detail::extents_to_relative_windows(starts->mutable_view(), ends->mutable_view(), stream, mr);
  return {std::move(starts), std::move(ends)};
}

}  // namespace CUDF_EXPORT cudf
