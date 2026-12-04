/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "common_utils.hpp"

#include <cudf/binaryop.hpp>
#include <cudf/stream_compaction.hpp>

/**
 * @file materialized.cpp
 * @brief Implementation A: gather, transform UDF, compare, then mask
 */

/**
 * @brief Implementation A: gathers both sequences of each pair, scores them with a transform UDF,
 * then keeps the pairs whose score reaches the minimum
 *
 * @copydetails run_smith_waterman
 */
template <>
pair_rows run_smith_waterman<impl::materialized>(cudf::column_view reads,
                                                 cudf::column_view windows,
                                                 pair_rows const& candidates,
                                                 scoring const& scorer,
                                                 cuda::stream_ref stream,
                                                 cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  auto const temp_mr = mr.as_temporary();

  // Score every candidate: both sequences are gathered into new columns first
  auto const scores = score_pairs(reads, windows, candidates, scorer, stream, temp_mr);
  auto const keep   = cudf::binary_operation(
    scores->view(),
    cudf::numeric_scalar<int32_t>{scorer.params().min_score, true, stream, temp_mr},
    cudf::binary_operator::GREATER_EQUAL,
    cudf::data_type{cudf::type_id::BOOL8},
    stream,
    temp_mr);
  auto columns = cudf::apply_retention_mask(
                   cudf::table_view{{candidates.read->view(), candidates.window->view()}},
                   keep->view(),
                   stream,
                   mr.get_output_mr())
                   ->release();
  return {std::move(columns[0]), std::move(columns[1])};
}
