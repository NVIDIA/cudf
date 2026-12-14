/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "rolling.cuh"

#include <cudf/detail/aggregation/aggregation.hpp>
#include <cudf/detail/nvtx/ranges.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>

namespace cudf::detail {

// Applies a variable-size rolling window function to the values in a column.
std::unique_ptr<column> rolling_window(column_view const& input,
                                       column_view const& window_start,
                                       column_view const& window_end,
                                       size_type min_periods,
                                       rolling_aggregation const& agg,
                                       cuda::stream_ref stream,
                                       cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();

  CUDF_EXPECTS(window_start.size() == window_end.size(),
               "start_and end windows must be the same size");
  CUDF_EXPECTS(
    window_start.type().id() == type_id::INT32 && window_end.type().id() == type_id::INT32,
    "window_start/window_end must have type_id::INT32 type");

  auto defaults_col =
    cudf::is_dictionary(input.type()) ? dictionary_column_view(input).indices() : input;
  return cudf::detail::rolling_window(input,
                                      empty_like(defaults_col)->view(),
                                      window_start.begin<size_type>(),
                                      window_start.end<size_type>(),
                                      window_end.begin<size_type>(),
                                      min_periods,
                                      agg,
                                      stream,
                                      mr);
}

}  // namespace cudf::detail
