/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cudf/selection.hpp>
#include <cudf/types.hpp>

#include <rmm/device_uvector.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda/stream>

namespace cudf {
namespace detail {

/**
 * @brief Validates host-side invariants of a selection view: axis count, explicit-map
 * sizes, presence-bit coverage, and strided-overflow bounds.
 *
 * @throws cudf::logic_error on any violation.
 */
void validate_selection_view(selection_view const& rows);

/**
 * @brief Materializes the resolved source-row indices of one selection axis.
 *
 * Present rows resolve through `map_view`; absent rows take `absent_sentinel`
 * (a caller-chosen out-of-bounds row index, never a negative value).
 *
 * @param map_view Axis to resolve.
 * @param num_rows Number of output rows.
 * @param absent_sentinel Value written for absent rows.
 * @param stream CUDA stream used for device memory operations and kernel launches.
 * @param temp_mr Resource for the returned buffer (scratch: callers must not return it).
 * @return Resolved indices, one per output row.
 */
rmm::device_uvector<size_type> resolve_rows(row_map_view const& map_view,
                                            size_type num_rows,
                                            size_type absent_sentinel,
                                            cuda::stream_ref stream,
                                            rmm::device_async_resource_ref temp_mr);

}  // namespace detail
}  // namespace cudf
