/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cudf/column/column_device_view_base.cuh>
#include <cudf/detail/evaluation_status.hpp>
#include <cudf/types.hpp>

namespace cudf::join::jit {

/**
 * @brief JIT kernel for filtering join indices based on predicate
 *
 * @tparam is_null_aware Whether the expression needs input validity as part of its computation
 * @tparam OutputType Type of the predicate output
 * @tparam Accessors type list of accessors for columns used in the predicate
 * @tparam RowOperation Row callback type
 * @param num_pairs Number of index pairs to process
 * @param left_indices Device pointer to left table indices
 * @param right_indices Device pointer to right table indices
 * @param columns Device view of all columns involved in the predicate
 * @param predicate_results Output array for predicate evaluation results
 * @param status Device pointer to the packed status; its row index refers to the left table
 * @param operation Row callback
 */
template <bool is_null_aware, typename OutputType, typename Accessors, typename RowOperation>
__device__ void filter_join_kernel(cudf::thread_index_type num_pairs,
                                   cudf::size_type const* __restrict__ left_indices,
                                   cudf::size_type const* __restrict__ right_indices,
                                   cudf::column_device_view_core const* __restrict__ columns,
                                   bool* __restrict__ predicate_results,
                                   detail::packed_evaluation_status* __restrict__ status,
                                   RowOperation&& operation);

}  // namespace cudf::join::jit
