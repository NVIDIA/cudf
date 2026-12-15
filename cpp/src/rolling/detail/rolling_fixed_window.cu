/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "rolling.cuh"
#include "rolling_utils.cuh"

#include <cudf/detail/aggregation/aggregation.hpp>
#include <cudf/detail/iterator.cuh>
#include <cudf/detail/nvtx/ranges.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>

namespace cudf::detail {

// Applies a fixed-size rolling window function to the values in a column.
std::unique_ptr<column> rolling_window(column_view const& input,
                                       column_view const& default_outputs,
                                       size_type preceding_window,
                                       size_type following_window,
                                       size_type min_periods,
                                       rolling_aggregation const& agg,
                                       cuda::stream_ref stream,
                                       cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();

  if (input.is_empty()) { return cudf::detail::empty_output_for_rolling_aggregation(input, agg); }

  CUDF_EXPECTS((min_periods >= 0), "min_periods must be non-negative");

  CUDF_EXPECTS((default_outputs.is_empty() || default_outputs.size() == input.size()),
               "Defaults column must be either empty or have as many rows as the input column.");

  namespace utils = cudf::detail::rolling;
  auto groups     = utils::ungrouped{input.size()};
  auto window_start_begin =
    utils::make_clamped_window_iterator<utils::direction::PRECEDING>(preceding_window, groups);
  auto window_end_begin =
    utils::make_clamped_window_iterator<utils::direction::FOLLOWING>(following_window, groups);
  return cudf::detail::rolling_window(input,
                                      default_outputs,
                                      window_start_begin,
                                      window_start_begin + input.size(),
                                      window_end_begin,
                                      min_periods,
                                      agg,
                                      stream,
                                      mr);
}
}  // namespace cudf::detail
