/*
 * SPDX-FileCopyrightText: Copyright (c) 2021-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cudf/aggregation.hpp>
#include <cudf/rolling.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/span.hpp>

#include <cuda/buffer>
#include <cuda/stream>

#include <memory>

namespace cudf {
namespace detail {

namespace rolling {
/**
 * @brief Direction tag for a range-based rolling window.
 */
enum class direction : bool {
  PRECEDING,  ///< A preceding window.
  FOLLOWING,  ///< A following window.
};
/**
 * @brief Wrapper for preprocessed group information from sorted group keys.
 */
struct preprocessed_group_info {
  device_span<size_type const> labels;   ///< Mapping from row index to group label
  device_span<size_type const> offsets;  ///< Mapping from group label to row offsets
  cuda::device_buffer<size_type> const&
    nulls_per_group;  ///< Mapping from group label to null count in the group
};

}  // namespace rolling

/**
 * @brief Compute the number of nulls in each group.
 *
 * @param orderby Column with null mask.
 * @param offsets Offset array defining the (sorted) groups.
 * @param stream CUDA stream used for kernel launches
 * @return Buffer containing the null count per group.
 */
[[nodiscard]] cuda::device_buffer<cudf::size_type> nulls_per_group(
  column_view const& orderby,
  device_span<size_type const> offsets,
  cuda::stream_ref stream,
  cudf::memory_resources mr);

/**
 * @copydoc std::unique_ptr<column> rolling_window(
 *            column_view const& input,
 *            column_view const& preceding_window,
 *            column_view const& following_window,
 *            size_type min_periods,
 *            rolling_aggregation const& agg,
 *            cuda::stream_ref stream,
 *            cudf::memory_resources mr)
 */
std::unique_ptr<column> rolling_window(column_view const& input,
                                       column_view const& preceding_window,
                                       column_view const& following_window,
                                       size_type min_periods,
                                       rolling_aggregation const& agg,
                                       cuda::stream_ref stream,
                                       cudf::memory_resources mr);

/**
 * @copydoc cudf::aggregate_windows(
 *            column_view const& input,
 *            column_view const& window_starts,
 *            column_view const& window_ends,
 *            size_type min_periods,
 *            rolling_aggregation const& agg,
 *            cuda::stream_ref stream,
 *            cudf::memory_resources mr)
 */
std::unique_ptr<column> aggregate_windows(column_view const& input,
                                          column_view const& window_starts,
                                          column_view const& window_ends,
                                          size_type min_periods,
                                          rolling_aggregation const& agg,
                                          cuda::stream_ref stream,
                                          cudf::memory_resources mr);

/**
 * @brief Make a column representing the window offsets for a range-based window
 *
 * @param orderby Column use to define window ranges. If @p grouping is empty,
 * must be sorted. If
 * @p grouping is non-empty, must be sorted within each group. As well as
 * being sorted, must be sorted consistently with the @p order and @p null_order
 * parameters.
 * @param grouping Optional preprocessed grouping information.
 * @param direction The window direction (preceding or following)
 * @param order The sort order of the @p orderby column.
 * @param null_order The sort order of nulls in the @p orderby column.
 * @param window Descriptor specifying the window type.
 * @param stream CUDA stream used for device memory operations and kernel
 * launches.
 * @param mr Device memory resource used for allocations.
 * @return Column representing the window bounds as requested, suitable for passing to
 * `aggregate_windows`.
 */
[[nodiscard]] std::unique_ptr<column> make_range_window(
  column_view const& orderby,
  std::optional<rolling::preprocessed_group_info> const& grouping,
  rolling::direction direction,
  order order,
  null_order null_order,
  range_window_type window,
  cuda::stream_ref stream,
  cudf::memory_resources mr);

}  // namespace detail
}  // namespace cudf
