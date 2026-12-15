/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "detail/range_rolling.hpp"
#include "detail/rolling.hpp"
#include "detail/rolling_utils.cuh"

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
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
#include <cudf/utilities/span.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <rmm/resource_ref.hpp>

#include <cuda/functional>
#include <cuda/iterator>
#include <cuda/std/tuple>
#include <cuda/stream>
#include <thrust/copy.h>

#include <memory>
#include <optional>
#include <utility>
#include <variant>
#include <vector>

namespace CUDF_EXPORT cudf {
namespace detail {
namespace {

/**
 * @brief Computes window starts and ends from one group lookup
 */
template <typename Grouping>
struct unbounded_window_extents_fn {
  Grouping const groups;

  [[nodiscard]] __device__ cuda::std::tuple<size_type, size_type> operator()(
    size_type i) const noexcept
  {
    auto const row_info = groups.row_info(i);
    return cuda::std::tuple<size_type, size_type>{row_info.group_start(), row_info.group_end()};
  }
};

template <typename Grouping>
struct unbounded_window_bound_fn {
  Grouping const groups;
  rolling::direction const direction;

  [[nodiscard]] __device__ size_type operator()(size_type i) const noexcept
  {
    auto const row_info = groups.row_info(i);
    return direction == rolling::direction::PRECEDING ? row_info.group_start()
                                                      : row_info.group_end();
  }
};

/**
 * @brief Computes window starts and ends from different groupings.
 */
template <typename Preceding, typename Following>
struct mixed_unbounded_window_extents_fn {
  unbounded_window_bound_fn<Preceding> const window_start_fn;
  unbounded_window_bound_fn<Following> const window_end_fn;

  [[nodiscard]] __device__ cuda::std::tuple<size_type, size_type> operator()(
    size_type i) const noexcept
  {
    return cuda::std::tuple<size_type, size_type>{window_start_fn(i), window_end_fn(i)};
  }
};

/**
 * @brief Selects grouping and writes window starts and ends.
 */
template <typename GroupHelper>
void select_and_write_window_extents(range_window_type const& preceding,
                                     range_window_type const& following,
                                     std::optional<rolling::grouped> const& peers,
                                     std::optional<GroupHelper>& group_helper,
                                     mutable_column_view window_starts_view,
                                     mutable_column_view window_ends_view,
                                     size_type num_rows,
                                     cuda::stream_ref stream,
                                     cudf::memory_resources mr)
{
  // Write the window extents to the output columns
  auto const write_window_extents = [&](auto extent_fn) {
    auto const src_iter = cudf::detail::make_counting_transform_iterator(
      size_type{0}, cuda::proclaim_return_type<cuda::std::tuple<size_type, size_type>>(extent_fn));
    thrust::copy_n(cudf::detail::exec_policy_nosync(stream, mr),
                   src_iter,
                   num_rows,
                   cuda::zip_iterator(window_starts_view.begin<size_type>(),
                                      window_ends_view.begin<size_type>()));
  };

  // Write window extents for the current row case
  if (std::holds_alternative<current_row>(preceding) &&
      std::holds_alternative<current_row>(following)) {
    write_window_extents(unbounded_window_extents_fn<rolling::grouped>{peers.value()});
    // Write window extents for the unbounded case
  } else if (std::holds_alternative<unbounded>(preceding) &&
             std::holds_alternative<unbounded>(following)) {
    if (group_helper.has_value()) {
      write_window_extents(unbounded_window_extents_fn<rolling::grouped>{
        {group_helper->group_labels(stream, mr).data(),
         group_helper->group_offsets(stream, mr).data()}});
    } else {
      write_window_extents(unbounded_window_extents_fn<rolling::ungrouped>{{num_rows}});
    }
  } else {
    // Select groupings for preceding and following windows
    auto const select_grouping =
      [&](range_window_type const& window) -> std::variant<rolling::grouped, rolling::ungrouped> {
      if (std::holds_alternative<current_row>(window)) {
        return peers.value();
      } else if (group_helper.has_value()) {
        return rolling::grouped{group_helper->group_labels(stream, mr).data(),
                                group_helper->group_offsets(stream, mr).data()};
      } else {
        return rolling::ungrouped{num_rows};
      }
    };

    auto preceding_grouping = select_grouping(preceding);
    auto following_grouping = select_grouping(following);
    std::visit(
      [&](auto preceding_grouping, auto following_grouping) {
        write_window_extents(mixed_unbounded_window_extents_fn<decltype(preceding_grouping),
                                                               decltype(following_grouping)>{
          {preceding_grouping, rolling::direction::PRECEDING},
          {following_grouping, rolling::direction::FOLLOWING}});
      },
      preceding_grouping,
      following_grouping);
  }
}

}  // namespace

std::pair<std::unique_ptr<column>, std::unique_ptr<column>> make_window_extents(
  table_view const& group_keys,
  table_view const& orderby,
  host_span<order const> orders,
  host_span<null_order const> null_orders,
  range_window_type preceding,
  range_window_type following,
  cuda::stream_ref stream,
  cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  CUDF_EXPECTS(orderby.num_columns() > 0, "orderby must be non-empty");
  CUDF_EXPECTS(group_keys.num_columns() == 0 || group_keys.num_rows() == orderby.num_rows(),
               "Size mismatch between group_keys and orderby table.");
  CUDF_EXPECTS(orderby.num_columns() == static_cast<size_type>(orders.size()),
               "ORDER BY column count must match order vector");
  CUDF_EXPECTS(orderby.num_columns() == static_cast<size_type>(null_orders.size()),
               "ORDER BY column count must match null-order vector");

  if (orderby.num_columns() == 1) {
    return detail::make_window_extents(group_keys,
                                       orderby.column(0),
                                       orders.front(),
                                       null_orders.front(),
                                       preceding,
                                       following,
                                       stream,
                                       mr);
  }

  auto const is_peer_bound = [](range_window_type const& window) {
    return std::holds_alternative<unbounded>(window) || std::holds_alternative<current_row>(window);
  };
  CUDF_EXPECTS(is_peer_bound(preceding) && is_peer_bound(following),
               "Multi-column RANGE windows support only UNBOUNDED and CURRENT ROW bounds");

  using cudf::groupby::detail::groupby_helper;

  std::optional<groupby_helper> peer_helper;
  std::optional<rolling::grouped> peers;
  if (std::holds_alternative<current_row>(preceding) ||
      std::holds_alternative<current_row>(following)) {
    std::vector<column_view> peer_keys(group_keys.begin(), group_keys.end());
    peer_keys.insert(peer_keys.end(), orderby.begin(), orderby.end());
    peer_helper.emplace(table_view{peer_keys}, null_policy::INCLUDE, sorted::YES);
    peers = rolling::grouped{peer_helper->group_labels(stream, mr).data(),
                             peer_helper->group_offsets(stream, mr).data()};
  }

  std::optional<groupby_helper> group_helper;
  if (group_keys.num_columns() > 0 && (std::holds_alternative<unbounded>(preceding) ||
                                       std::holds_alternative<unbounded>(following))) {
    group_helper.emplace(group_keys, null_policy::INCLUDE, sorted::YES);
  }

  auto const num_rows = orderby.num_rows();
  auto window_starts  = make_numeric_column(
    data_type{type_to_id<size_type>()}, num_rows, mask_state::UNALLOCATED, stream, mr);
  auto window_ends = make_numeric_column(
    data_type{type_to_id<size_type>()}, num_rows, mask_state::UNALLOCATED, stream, mr);

  select_and_write_window_extents(preceding,
                                  following,
                                  peers,
                                  group_helper,
                                  window_starts->mutable_view(),
                                  window_ends->mutable_view(),
                                  num_rows,
                                  stream,
                                  mr);

  return std::pair{std::move(window_starts), std::move(window_ends)};
}

}  // namespace detail
}  // namespace CUDF_EXPORT cudf
