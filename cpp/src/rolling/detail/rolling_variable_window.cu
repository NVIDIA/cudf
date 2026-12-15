/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "rolling.cuh"

#include <cudf/copying.hpp>
#include <cudf/detail/aggregation/aggregation.hpp>
#include <cudf/detail/nvtx/ranges.hpp>
#include <cudf/detail/utilities/execution_env.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/span.hpp>

#include <cuda/buffer>
#include <cuda/iterator>
#include <thrust/for_each.h>

#include <cstddef>

namespace cudf::detail {

std::unique_ptr<column> aggregate_windows(column_view const& input,
                                          column_view const& window_starts,
                                          column_view const& window_ends,
                                          size_type min_periods,
                                          rolling_aggregation const& agg,
                                          cuda::stream_ref stream,
                                          cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();

  CUDF_EXPECTS(window_starts.size() == window_ends.size(),
               "start and end windows must be the same size");
  CUDF_EXPECTS(!window_starts.has_nulls() && !window_ends.has_nulls(),
               "start and end windows cannot have nulls");
  CUDF_EXPECTS(
    window_starts.type().id() == type_id::INT32 && window_ends.type().id() == type_id::INT32,
    "window_starts/window_ends must have type_id::INT32 type");

  return cudf::detail::rolling_window(input,
                                      empty_like(input)->view(),
                                      window_starts.begin<size_type>(),
                                      window_starts.end<size_type>(),
                                      window_ends.begin<size_type>(),
                                      min_periods,
                                      agg,
                                      stream,
                                      mr);
}

// Deprecated: applies a variable-size rolling window with relative preceding/following sizes.
std::unique_ptr<column> rolling_window(column_view const& input,
                                       column_view const& preceding_window,
                                       column_view const& following_window,
                                       size_type min_periods,
                                       rolling_aggregation const& agg,
                                       cuda::stream_ref stream,
                                       cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();

  CUDF_EXPECTS(preceding_window.type().id() == type_id::INT32 &&
                 following_window.type().id() == type_id::INT32,
               "preceding_window/following_window must have type_id::INT32 type");

  CUDF_EXPECTS(preceding_window.size() == input.size() && following_window.size() == input.size(),
               "preceding_window/following_window size must match input size");

  if (preceding_window.is_empty() || following_window.is_empty() || input.is_empty()) {
    return cudf::detail::empty_output_for_rolling_aggregation(input, agg);
  }

  auto const n = input.size();
  cuda::device_buffer<size_type> bounds{
    stream, mr.get_temporary_mr(), static_cast<std::size_t>(2) * n, cuda::no_init};
  auto* d_starts = bounds.data();
  auto* d_ends   = bounds.data() + n;
  thrust::for_each(cudf::detail::exec_policy_nosync(stream, mr),
                   cuda::counting_iterator<size_type>{0},
                   cuda::counting_iterator<size_type>{n},
                   [d_prec = preceding_window.begin<size_type>(),
                    d_foll = following_window.begin<size_type>(),
                    d_starts,
                    d_ends] __device__(size_type i) {
                     d_starts[i] = i - d_prec[i] + 1;
                     d_ends[i]   = i + d_foll[i] + 1;
                   });

  return detail::aggregate_windows(
    input,
    device_span<size_type const>{d_starts, static_cast<std::size_t>(n)},
    device_span<size_type const>{d_ends, static_cast<std::size_t>(n)},
    min_periods,
    agg,
    stream,
    mr);
}

}  // namespace cudf::detail
