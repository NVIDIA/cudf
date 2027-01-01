/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cudf/types.hpp>

#include <cuda/std/cstdint>

namespace cudf {

struct column_tile {
  int64_t values_offset          = 0;
  int64_t validity_offset        = 0;
  int64_t value_rows_per_tile    = 0;
  int64_t validity_rows_per_tile = 0;
};

}  // namespace cudf
