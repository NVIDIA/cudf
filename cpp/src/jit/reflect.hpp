/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cudf/transform.hpp>

#include <memory>
#include <span>
#include <string>
#include <vector>

namespace CUDF_EXPORT cudf {
namespace jit {

/// @brief Logical and physical specifications and reflections for a kernel and its UDF.
struct kernel_reflection {
  /// @brief Specifications and reflected names for one representation.
  struct type_reflection {
    std::vector<transform_input_spec> inputs{};    ///< Input storage specifications.
    std::vector<transform_output_spec> outputs{};  ///< Output storage specifications.
    std::string
      input_accessors{};  ///< Reflected input accessor list (`cudf::jit::column_accessor`).
    std::string
      output_accessors{};  ///< Reflected output accessor list (`cudf::jit::column_accessor`).
    std::vector<std::string> parameters{};  ///< UDF argument types.
    std::string udf_signature{};            ///< UDF signature for the selected null awareness.
  };

  type_reflection logical{};   ///< Original cuDF element types.
  type_reflection physical{};  ///< Normalized storage types (e.g. u32 can represent int32_t and
                               ///< float across ABI boundaries)
  null_aware is_null_aware = null_aware::NO;  ///< Whether UDF value parameters use optional types.
  int32_t index_count      = 0;  ///< Number of leading row indices in the UDF signature.

  /** @brief Derives kernel reflections from kernel input and output specifications.
   *
   * @param is_null_aware Whether the UDF is null-aware.
   * @param inputs The owned input type specifications.
   * @param outputs The owned output type specifications.
   * @param index_count Number of indices: zero if unindexed, one for transform, two for join.
   * @param input_table_sources Input table sources, or empty for table zero.
   * @param input_table_indices Input column indices, or empty for positional indices.
   * @param output_table_sources Output table sources, or empty for table zero.
   * @param output_table_indices Output column indices, or empty for positional indices.
   *
   * @return Logical and physical specifications, accessors, parameters, and UDF signatures.
   */
  [[nodiscard]] static kernel_reflection make(null_aware is_null_aware,
                                              std::vector<transform_input_spec> inputs,
                                              std::vector<transform_output_spec> outputs,
                                              int32_t index_count,
                                              std::span<int32_t const> input_table_sources  = {},
                                              std::span<int32_t const> input_table_indices  = {},
                                              std::span<int32_t const> output_table_sources = {},
                                              std::span<int32_t const> output_table_indices = {});

  /** @brief Derives kernel specifications and reflections directly from input and output columns.
   *
   * @param is_null_aware Whether the UDF is null-aware.
   * @param inputs The input columns, scalars, or user data.
   * @param outputs The requested output types.
   * @param string_offsets Preallocated string offsets, or empty if none are supplied.
   * @param index_count Number of leading row indices in the UDF signature.
   * @param input_table_sources Input table sources, or empty for table zero.
   * @param input_table_indices Input column indices, or empty for positional indices.
   * @param output_table_sources Output table sources, or empty for table zero.
   * @param output_table_indices Output column indices, or empty for positional indices.
   * @return Logical and physical specifications, accessors, parameters, and UDF signatures.
   */
  [[nodiscard]] static kernel_reflection make(
    null_aware is_null_aware,
    std::span<transform_input const> inputs,
    std::span<transform_output const> outputs,
    std::span<std::unique_ptr<column> const> string_offsets,
    int32_t index_count,
    std::span<int32_t const> input_table_sources  = {},
    std::span<int32_t const> input_table_indices  = {},
    std::span<int32_t const> output_table_sources = {},
    std::span<int32_t const> output_table_indices = {});
};

}  // namespace jit
}  // namespace CUDF_EXPORT cudf
