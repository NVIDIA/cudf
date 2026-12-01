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
                                       column_view const& preceding_window,
                                       column_view const& following_window,
                                       size_type min_periods,
                                       rolling_aggregation const& agg,
                                       cuda::stream_ref stream,
                                       cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();

  CUDF_EXPECTS(preceding_window.size() == following_window.size(),
               "preceding_and following windows must be the same size");
  // TODO: relax this restriction
  CUDF_EXPECTS(preceding_window.size() == input.size(), "Input must be same size as windows");
  CUDF_EXPECTS(preceding_window.type().id() == type_id::INT32 &&
                 following_window.type().id() == type_id::INT32,
               "preceding_window/following_window must have type_id::INT32 type");

  if (preceding_window.is_empty() || following_window.is_empty()) {
    return cudf::detail::empty_output_for_rolling_aggregation(input, agg);
  }

  auto defaults_col =
    cudf::is_dictionary(input.type()) ? dictionary_column_view(input).indices() : input;
  return cudf::detail::rolling_window(input,
                                      empty_like(defaults_col)->view(),
                                      preceding_window.begin<size_type>(),
                                      following_window.begin<size_type>(),
                                      min_periods,
                                      agg,
                                      stream,
                                      mr);
}

}  // namespace cudf::detail
