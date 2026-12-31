/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cudf/column/column.hpp>
#include <cudf/detail/bytes_column.hpp>
#include <cudf/detail/merge.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cuda/stream>

namespace cudf {
namespace strings::detail {
/**
 * @brief Merges two strings or binary columns
 *
 * The output column has the type of `lhs`; `lhs` and `rhs` must have the same type.
 *
 * @param lhs First column
 * @param rhs Second column
 * @param row_order Indices for each column
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resource used to allocate the returned column's device memory
 * @return New column of the same type as the inputs
 */
std::unique_ptr<column> merge(cudf::detail::bytes_column_view const& lhs,
                              cudf::detail::bytes_column_view const& rhs,
                              cudf::detail::index_vector const& row_order,
                              cuda::stream_ref stream,
                              cudf::memory_resources mr);

}  // namespace strings::detail
}  // namespace cudf
