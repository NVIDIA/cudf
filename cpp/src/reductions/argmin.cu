/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "extrema_utils.cuh"

namespace cudf::reduction::detail {

std::unique_ptr<scalar> arg_minmax(column_view const& input,
                                   data_type dispatch_type,
                                   bool is_min,
                                   nan_semantics semantics,
                                   cuda::stream_ref stream,
                                   cudf::memory_resources mr)
{
  return type_dispatcher(
    dispatch_type, simple::detail::arg_minmax_dispatcher{is_min, semantics}, input, stream, mr);
}

std::unique_ptr<scalar> argmin(column_view const& input,
                               data_type dispatch_type,
                               nan_semantics semantics,
                               cuda::stream_ref stream,
                               cudf::memory_resources mr)
{
  return arg_minmax(input, dispatch_type, true, semantics, stream, mr);
}

}  // namespace cudf::reduction::detail
