/*
 * SPDX-FileCopyrightText: Copyright (c) 2027, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "join/hash_join/hash_csr.cuh"

#include <cudf/column/column_device_view_base.cuh>
#include <cudf/detail/evaluation_status.hpp>

namespace cudf::detail {

enum class jit_join_algorithm : int32_t { HASH_CSR = 0, DIRECT_CSR = 1, BLOCK_LOCAL = 2 };
enum class jit_join_phase : int32_t { BUILD = 0, FILL = 1, COUNT = 2, EMIT = 3 };

struct jit_join_key_range {
  uint64_t minimum;
  uint32_t width;
};

struct jit_join_args {
  size_type left_rows;
  size_type right_rows;
  size_type domain;
  column_device_view_core const* columns;
  bitmask_type const* left_selection;
  bitmask_type const* right_selection;
  jit_join_key_range const* bounds;
  hash_table_ref map;
  size_type* build_offsets;
  size_type* build_rows;
  size_type* representatives;
  size_type* probe_groups;
  int64_t* output_offsets;
  size_type* left_indices;
  size_type* right_indices;
  packed_evaluation_status* status;
};

}  // namespace cudf::detail
