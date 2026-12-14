/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cudf/aggregation.hpp>
#include <cudf/detail/iterator.cuh>
#include <cudf/detail/rolling.hpp>
#include <cudf/types.hpp>

#include <cuda/functional>
#include <cuda/std/algorithm.clamp.h>
#include <cuda/std/algorithm.max.h>
#include <cuda/std/algorithm.min.h>
#include <cuda/std/cstdint>
#include <cuda/std/type_traits>

namespace cudf {
namespace detail::rolling {

/**
 * @brief Information about group bounds of the current row's group.
 */
struct group_info {
  size_type const start;  ///< The start of the group
  size_type const end;    ///< The end of the group
  [[nodiscard]] __device__ constexpr inline bool is_null(size_type) const noexcept { return false; }
  [[nodiscard]] __device__ constexpr inline size_type group_start() const noexcept { return start; }
  [[nodiscard]] __device__ constexpr inline size_type group_end() const noexcept { return end; }
  [[nodiscard]] __device__ constexpr inline size_type non_null_start() const noexcept
  {
    return start;
  }
  [[nodiscard]] __device__ constexpr inline size_type non_null_end() const noexcept { return end; }
  [[nodiscard]] __device__ constexpr inline size_type null_start() const noexcept { return start; }
  [[nodiscard]] __device__ constexpr inline size_type null_end() const noexcept { return start; }
};

/**
 * @brief Information about group bounds of the current row's group.
 *
 * The groups can contain nulls.
 */
struct group_info_with_nulls {
  size_type const group_start_;  ///< The start of the group
  size_type const group_end_;    ///< The end of the group
  size_type const null_count_;   ///< The null count of the group
  bool const nulls_at_start_;    ///< Do nulls sort at the start or the end of the group?
  [[nodiscard]] __device__ constexpr inline bool is_null(size_type i) const noexcept
  {
    return i < non_null_start() || i >= non_null_end();
  }
  [[nodiscard]] __device__ constexpr inline size_type group_start() const noexcept
  {
    return group_start_;
  }
  [[nodiscard]] __device__ constexpr inline size_type group_end() const noexcept
  {
    return group_end_;
  }
  [[nodiscard]] __device__ constexpr inline size_type non_null_start() const noexcept
  {
    return nulls_at_start_ ? group_start_ + null_count_ : group_start_;
  }
  [[nodiscard]] constexpr __device__ size_type inline non_null_end() const noexcept
  {
    return nulls_at_start_ ? group_end_ : group_end_ - null_count_;
  }
  [[nodiscard]] constexpr __device__ size_type inline null_start() const noexcept
  {
    return nulls_at_start_ ? group_start_ : group_end_ - null_count_;
  }
  [[nodiscard]] constexpr __device__ size_type inline null_end() const noexcept
  {
    return nulls_at_start_ ? group_start_ + null_count_ : group_end_;
  }
};

/**
 * @brief A group descriptor for an ungrouped rolling window.
 *
 * @param num_rows The number of rows to be rolled over.
 *
 * @note This is used for uniformity of interface between grouped and ungrouped iterator
 * construction.
 */
struct ungrouped {
  cudf::size_type const num_rows;

  /**
   * @brief Return information about the current row.
   *
   * @param i The row
   * @returns `range_group_info` with the information about the row.
   */
  [[nodiscard]] __device__ constexpr inline group_info row_info(size_type i) const noexcept
  {
    return {0, num_rows};
  }
};

/**
 * @brief A group descriptor for a grouped rolling window.
 *
 * @param labels The group labels, mapping from input rows to group.
 * @param offsets The group offsets providing the endpoints of each group.
 *
 * @note This is used for uniformity of interface between grouped and ungrouped iterator
 * construction.
 */
struct grouped {
  // Taking raw pointers here to avoid stealing two registers for the sizes which are never needed.
  cudf::size_type const* labels;
  cudf::size_type const* offsets;

  /**
   * @copydoc ungrouped::row_info
   */
  [[nodiscard]] __device__ constexpr inline group_info row_info(size_type i) const noexcept
  {
    auto const label       = labels[i];
    auto const group_start = offsets[label];
    auto const group_end   = offsets[label + 1];
    return {group_start, group_end};
  }
};

/**
 * @brief A group descriptor for an ungrouped rolling window with nulls
 *
 * @param nulls_at_start Are the nulls at the start or end?
 * @param num_rows The number of rows to be rolled over.
 * @param null_count The number of nulls.
 *
 * @note This is used for uniformity of interface between grouped and ungrouped
 * iterator construction.
 */
struct ungrouped_with_nulls {
  bool const nulls_at_start;
  cudf::size_type const num_rows;
  cudf::size_type const null_count;

  /**
   * @copydoc ungrouped::row_info
   */
  [[nodiscard]] __device__ constexpr inline group_info_with_nulls row_info(
    size_type i) const noexcept
  {
    return {0, num_rows, null_count, nulls_at_start};
  }
};

/**
 * @brief A group descriptor for a grouped rolling window with nulls
 *
 * @param nulls_at_start Are the nulls at the start of each group?
 * @param labels The group labels, mapping from input rows to group.
 * @param offsets The group offsets providing the endpoints of each group.
 * @param null_counts The null counts per group.
 * @param orderby The orderby column, sorted groupwise.
 *
 * @note This is used for uniformity of interface between grouped and ungrouped
 * iterator construction.
 */
struct grouped_with_nulls {
  bool const nulls_at_start;
  // Taking raw pointers here to avoid stealing three registers for the sizes which are never
  // needed.
  cudf::size_type const* labels;
  cudf::size_type const* offsets;
  cudf::size_type const* null_counts;

  /**
   * @copydoc ungrouped::row_info
   */
  [[nodiscard]] __device__ constexpr inline group_info_with_nulls row_info(
    size_type i) const noexcept
  {
    auto const label       = labels[i];
    auto const null_count  = null_counts[label];
    auto const group_start = offsets[label];
    auto const group_end   = offsets[label + 1];
    return {group_start, group_end, null_count, nulls_at_start};
  }
};

template <direction Direction, typename Grouping>
struct fixed_window_clamper {
  Grouping groups;
  cuda::std::int64_t delta;
  static_assert(cuda::std::is_same_v<Grouping, ungrouped> ||
                  cuda::std::is_same_v<Grouping, grouped>,
                "Invalid grouping descriptor");

  [[nodiscard]] __device__ constexpr cudf::size_type operator()(cudf::size_type i) const
  {
    group_info const row_info = groups.row_info(i);
    cuda::std::int64_t row    = i;
    if constexpr (Direction == direction::PRECEDING) {
      row = row - delta + 1;
    } else {
      row = row + delta + 1;
    }
    return static_cast<cudf::size_type>(
      cuda::std::clamp(row,
                       static_cast<cuda::std::int64_t>(row_info.group_start()),
                       static_cast<cuda::std::int64_t>(row_info.group_end())));
  }
};

/**
 * @brief Construct a clamped counting iterator for a row-based window offset
 *
 * @tparam Direction the direction of the window `PRECEDING` or `FOLLOWING`.
 * @tparam Grouping the group specification.
 * @param delta the window offset.
 * @param grouper the grouping object.
 *
 * @return An iterator suitable for passing to `cudf::detail::rolling_window`
 */
template <direction Direction, typename Grouping>
[[nodiscard]] auto inline make_clamped_window_iterator(cudf::size_type delta, Grouping grouper)
{
  return cudf::detail::make_counting_transform_iterator(
    cudf::size_type{0}, fixed_window_clamper<Direction, Grouping>{grouper, delta});
}

/**
 * @brief Number of rows in the half-open window `[start, end)`.
 *
 * Following SQL semantics, a reversed window (`start > end`) is empty rather than an error.
 *
 * @param start The inclusive start of the window (absolute row index).
 * @param end The exclusive end of the window (absolute row index).
 * @return `max(end - start, 0)`.
 */
[[nodiscard]] __device__ constexpr inline size_type window_size(size_type start,
                                                                size_type end) noexcept
{
  return cuda::std::max(end - start, size_type{0});
}

/**
 * @brief Compute the source row for a LEAD/LAG aggregation, given an absolute window.
 *
 * LEAD reads row `current + row_offset` and LAG reads row `current - row_offset`, provided that
 * row lies in the half-open window `[start, end)`. Otherwise `null_index` is returned. The window
 * need not contain `current` (e.g. fixed windows with negative extents), and may be empty
 * (`start >= end`, including reversed windows whether or not `end` has been normalized), in which
 * case `null_index` is always returned.
 *
 * The comparison in the direction of travel is deliberately written as
 * `row_offset > end - current - 1` (resp. `row_offset > current - start`) rather than
 * `current + row_offset >= end`: given `0 <= current, start, end <= INT32_MAX` both sides stay
 * within `size_type` for every `row_offset` in `[0, INT32_MAX]`, and `current + row_offset` is
 * only evaluated once it is known to be less than `end`.
 *
 * @tparam Kind `aggregation::LEAD` or `aggregation::LAG`.
 * @param current The current row index.
 * @param start The inclusive start of the window (absolute row index).
 * @param end The exclusive end of the window (absolute row index).
 * @param row_offset Non-negative LEAD/LAG offset (as normalized by `lead_lag_aggregation`).
 * @param null_index Value to return if the source row lies outside the window.
 * @return The absolute index of the source row, or `null_index`.
 */
template <aggregation::Kind Kind>
[[nodiscard]] __device__ constexpr inline size_type lead_lag_source_index(
  size_type current,
  size_type start,
  size_type end,
  size_type row_offset,
  size_type null_index) noexcept
{
  static_assert(Kind == aggregation::LEAD || Kind == aggregation::LAG,
                "Only valid for LEAD or LAG aggregations");
  if constexpr (Kind == aggregation::LEAD) {
    if (row_offset > end - current - 1) { return null_index; }
    auto const source = current + row_offset;
    return source < start ? null_index : source;
  } else {
    if (row_offset > current - start) { return null_index; }
    auto const source = current - row_offset;
    return source >= end ? null_index : source;
  }
}
}  // namespace detail::rolling
}  // namespace cudf
