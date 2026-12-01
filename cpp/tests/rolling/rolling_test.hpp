/*
 * SPDX-FileCopyrightText: Copyright (c) 2021-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cudf_test/column_wrapper.hpp>

#include <cudf/aggregation.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/traits.hpp>

#include <utility>
#include <vector>

/**
 * @brief Convert window extents relative to the current row into absolute row indices.
 *
 * Many tests are most naturally written with per-row relative extents: row `i` aggregates over
 * `[i - preceding[i] + 1, i + following[i]]` (so `preceding` counts the current row). The
 * variable-window `rolling_window` API takes absolute half-open windows
 * `[preceding[i], following[i])`; this converts the former into the latter.
 *
 * The converted windows must be in bounds and not reversed (this is checked).
 */
inline std::pair<cudf::test::fixed_width_column_wrapper<cudf::size_type>,
                 cudf::test::fixed_width_column_wrapper<cudf::size_type>>
relative_to_absolute_windows(std::vector<cudf::size_type> preceding,
                             std::vector<cudf::size_type> following)
{
  CUDF_EXPECTS(preceding.size() == following.size(), "Mismatching window sizes");
  auto const n = static_cast<cudf::size_type>(preceding.size());
  for (cudf::size_type i = 0; i < n; ++i) {
    preceding[i] = i - preceding[i] + 1;
    following[i] = i + following[i] + 1;
    CUDF_EXPECTS(0 <= preceding[i] && preceding[i] <= following[i] && following[i] <= n,
                 "Relative window does not convert to a valid absolute window");
  }
  return {
    cudf::test::fixed_width_column_wrapper<cudf::size_type>(preceding.begin(), preceding.end()),
    cudf::test::fixed_width_column_wrapper<cudf::size_type>(following.begin(), following.end())};
}

// return true if the aggregation is valid for the specified ColumnType
// valid aggregations may still be further specialized (eg, is_string_specialized)
template <typename ColumnType, cudf::aggregation::Kind op>
static constexpr bool is_rolling_supported()
{
  if (cudf::is_numeric<ColumnType>() or cudf::is_duration<ColumnType>()) {
    return (op == cudf::aggregation::SUM) or (op == cudf::aggregation::MIN) or
           (op == cudf::aggregation::MAX) or (op == cudf::aggregation::COUNT_VALID) or
           (op == cudf::aggregation::COUNT_ALL) or (op == cudf::aggregation::MEAN) or
           (op == cudf::aggregation::ROW_NUMBER) or (op == cudf::aggregation::LEAD) or
           (op == cudf::aggregation::LAG) or (op == cudf::aggregation::COLLECT_LIST);
  } else if (cudf::is_timestamp<ColumnType>()) {
    return (op == cudf::aggregation::MIN) or (op == cudf::aggregation::MAX) or
           (op == cudf::aggregation::COUNT_VALID) or (op == cudf::aggregation::COUNT_ALL) or
           (op == cudf::aggregation::ROW_NUMBER) or (op == cudf::aggregation::LEAD) or
           (op == cudf::aggregation::LAG) or (op == cudf::aggregation::COLLECT_LIST);
  } else if (cudf::is_fixed_point<ColumnType>()) {
    return (op == cudf::aggregation::SUM) or (op == cudf::aggregation::MIN) or
           (op == cudf::aggregation::MAX) or (op == cudf::aggregation::COUNT_VALID) or
           (op == cudf::aggregation::COUNT_ALL) or (op == cudf::aggregation::ROW_NUMBER) or
           (op == cudf::aggregation::LEAD) or (op == cudf::aggregation::LAG) or
           (op == cudf::aggregation::COLLECT_LIST);
  } else if (std::is_same<ColumnType, cudf::string_view>()) {
    return (op == cudf::aggregation::MIN) or (op == cudf::aggregation::MAX) or
           (op == cudf::aggregation::COUNT_VALID) or (op == cudf::aggregation::COUNT_ALL) or
           (op == cudf::aggregation::ROW_NUMBER) or (op == cudf::aggregation::COLLECT_LIST);

  } else if (std::is_same<ColumnType, cudf::list_view>()) {
    return (op == cudf::aggregation::COUNT_VALID) or (op == cudf::aggregation::COUNT_ALL) or
           (op == cudf::aggregation::ROW_NUMBER) or (op == cudf::aggregation::COLLECT_LIST);
  } else if (std::is_same<ColumnType, cudf::struct_view>()) {
    // TODO: Add support for COUNT_VALID, COUNT_ALL, ROW_NUMBER.
    return op == cudf::aggregation::COLLECT_LIST;
  } else {
    return false;
  }
}
