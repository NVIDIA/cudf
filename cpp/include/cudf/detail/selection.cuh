/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cudf/detail/utilities/assert.cuh>
#include <cudf/selection.hpp>
#include <cudf/types.hpp>

#include <cuda/atomic>
#include <cuda/hierarchy>

namespace cudf {
namespace detail {

/**
 * @brief Returns whether `output_row` is present in `map`.
 *
 * Identity and strided axes are always present; explicit axes consult the presence
 * bits, with an empty presence span meaning all rows are present.
 */
__device__ inline bool row_is_present(row_map_view const& map, size_type output_row)
{
  switch (map.kind) {
    case row_map_kind::IDENTITY:
    case row_map_kind::STRIDED: return true;
    case row_map_kind::EXPLICIT:
      return map.presence.empty() or
             (map.presence[output_row / 32] >> (output_row % 32)) & bitmask_type{1};
    default: CUDF_UNREACHABLE("Invalid row_map_kind");
  }
}

/**
 * @brief Resolves `output_row` of `map` to its source row.
 *
 * The caller must verify `row_is_present` first; the resolved value at an absent
 * row is unspecified.
 */
__device__ inline size_type resolved_row(row_map_view const& map, size_type output_row)
{
  switch (map.kind) {
    case row_map_kind::IDENTITY: return output_row;
    case row_map_kind::STRIDED: return map.offset + output_row * map.stride;
    case row_map_kind::EXPLICIT: return map.map[output_row];
    default: CUDF_UNREACHABLE("Invalid row_map_kind");
  }
}

/**
 * @brief One-pass composition kernel.
 *
 * For each output row i: resolve through `level2` to an output row of `level1`, then
 * through `level1` to a source row. A row is absent when either level is absent or
 * when the intermediate row is out of bounds, mirroring `out_of_bounds_policy::NULLIFY`.
 * The map value at an absent output row is left unwritten; the presence bit is
 * authoritative. `out_presence` is null when neither level carries absence.
 */
CUDF_KERNEL void compose_rows_kernel(row_map_view level2,
                                     row_map_view level1,
                                     size_type level1_num_rows,
                                     size_type* out_map,
                                     bitmask_type* out_presence,
                                     size_type num_rows)
{
  auto const tid    = cuda::gpu_thread.index_as<thread_index_type>(cuda::grid).x;
  auto const stride = cuda::gpu_thread.dims_as<thread_index_type>(cuda::grid).x;
  auto const n      = static_cast<thread_index_type>(num_rows);
  for (auto i = tid; i < n; i += stride) {
    auto const row = static_cast<size_type>(i);
    if (not row_is_present(level2, row)) { continue; }
    auto const mid = resolved_row(level2, row);
    if (mid < 0 or mid >= level1_num_rows) { continue; }
    if (not row_is_present(level1, mid)) { continue; }
    out_map[row] = resolved_row(level1, mid);
    if (out_presence != nullptr) {
      cuda::atomic_ref<bitmask_type, cuda::thread_scope_device> ref{out_presence[row / 32]};
      ref.fetch_or(bitmask_type{1} << (row % 32));
    }
  }
}

}  // namespace detail
}  // namespace cudf
