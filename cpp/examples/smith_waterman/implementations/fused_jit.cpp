/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "common_utils.hpp"

#include <cudf/join/join.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/transform.hpp>

#include <array>
#include <utility>

/**
 * @file fused_jit.cpp
 * @brief Implementation B: one fused JIT join predicate
 */

namespace {

/**
 * @brief Returns a device span over an INT32 column
 *
 * @param column INT32 column
 * @return Span over the column's data
 */
cudf::device_span<cudf::size_type const> as_span(cudf::column_view const& column)
{
  return {column.data<cudf::size_type>(), static_cast<std::size_t>(column.size())};
}

/**
 * @brief Wraps the index vector returned by a join API in a column, without copying it
 *
 * @tparam Vector Index vector type
 * @param indices Index vector
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resources used to allocate the returned column
 * @return INT32 column owning `indices`
 */
template <typename Vector>
std::unique_ptr<cudf::column> make_column(Vector&& indices,
                                          cuda::stream_ref stream,
                                          cudf::memory_resources mr)
{
  return std::make_unique<cudf::column>(
    std::forward<Vector>(indices),
    cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream, mr.get_output_mr()),
    0);
}

}  // namespace

/**
 * @brief Implementation B: one join predicate UDF (`filter_join_indices_jit`) that scores each pair
 * from the read and window rows, without gathering them
 *
 * @copydetails run_smith_waterman
 */
template <>
pair_rows run_smith_waterman<impl::fused_jit>(cudf::column_view reads,
                                              cudf::column_view windows,
                                              pair_rows const& candidates,
                                              scoring const& scorer,
                                              cuda::stream_ref stream,
                                              cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  // The predicate reads both sequences by row, so no pair is gathered. Extra inputs: the
  // substitution matrix as user data and the minimum score as a broadcast scalar.
  std::array<cudf::transform_input, 2> const extra{scorer.substitution(), scorer.min_score_input()};
  auto [read, window] =
    cudf::filter_join_indices_jit(cudf::table_view{{reads}},
                                  cudf::table_view{{windows}},
                                  as_span(candidates.read->view()),
                                  as_span(candidates.window->view()),
                                  scorer.udf("sw_pass", cudf::null_aware::NO, false),
                                  cudf::join_kind::INNER_JOIN,
                                  extra,
                                  stream,
                                  mr.get_output_mr());
  return {make_column(std::move(*read), stream, mr), make_column(std::move(*window), stream, mr)};
}
