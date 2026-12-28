/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cudf/types.hpp>

namespace cudf::detail {

/// Half-open range of input positions in a reduction chunk.
struct segment_chunk {
  size_type begin = 0;
  size_type end   = 0;
};

}  // namespace cudf::detail
