/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "extrema_utils.cuh"

namespace cudf::reduction::detail {

std::unique_ptr<scalar> argmax(column_view const& input,
                               data_type dispatch_type,
                               cuda::stream_ref stream,
                               cudf::memory_resources mr)
{
  return arg_minmax(input, dispatch_type, false, nan_semantics::UNORDERED, stream, mr);
}

}  // namespace cudf::reduction::detail
