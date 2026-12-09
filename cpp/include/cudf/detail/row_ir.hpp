/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cudf/ast/expressions.hpp>
#include <cudf/column/column.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/transform.hpp>
#include <cudf/utilities/export.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cuda/stream>

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace CUDF_EXPORT cudf {
namespace detail {

namespace row_ir {
enum class opcode : int32_t;
}  // namespace row_ir

/**
 * @brief Identifies a fallible operator in generated row code.
 */
struct error_operator {
  std::variant<row_ir::opcode, std::string> op;  ///< Built-in opcode or external UDF symbol
  std::optional<int32_t> expression_id{};        ///< Caller-provided expression identifier
};

namespace row_ir {

/**
 * @brief The target for which the IR is generated.
 */
enum class target {
  CUDA = 0  ///< CUDA C++
};

/**
 * @brief Generated row-function source and the arguments needed to execute it with transform.
 *
 * `udf` contains the CUDA device-function source, named by `udf_expression`. Inputs and outputs
 * are ordered as the generated function expects. Input mappings identify table columns; scalar
 * literals have no table or column index. `scalar_columns` owns materialized scalar literals.
 *
 * Keep this result alive while using its scalar inputs. Input columns and borrowed scalar-column
 * views must remain valid through execution. Fragment descriptors and bytes must remain valid
 * through linking.
 */
struct [[nodiscard]] transform_args {
  std::vector<std::unique_ptr<column>> scalar_columns{};       ///< Materialized scalar owners
  std::vector<std::optional<int32_t>> input_table_sources{};   ///< Source table for each input
  std::vector<std::optional<int32_t>> input_column_indices{};  ///< Source column for each input
  std::string udf{};                                           ///< Generated device-function source
  udf_source_type source_type = udf_source_type::CUDA;         ///< Source language
  null_aware is_null_aware    = null_aware::NO;                ///< Function null-awareness
  std::optional<void*> user_data{};                       ///< Optional opaque user-data pointer
  std::vector<transform_input> inputs{};                  ///< Ordered column/scalar inputs
  std::vector<transform_output> outputs{};                ///< Output types and null policies
  std::vector<std::unique_ptr<column>> string_offsets{};  ///< String output offsets
  std::optional<size_type> row_size{};                    ///< Logical output row count
  std::string udf_expression{};                           ///< Generated device-function name
  cudf::lto_fragments lto_fragments{};                    ///< Borrowed device modules
  std::vector<error_operator> error_operator_map{};       ///< Packed operator-index mapping
};

/**
 * @brief Generates CUDA row-function source and execution metadata from AST expressions.
 *
 * This function generates source without compiling or launching the transform kernel. Scalar
 * literals may be materialized on `stream`. Include `<cudf/detail/row_ir/includes.hpp>`
 * before the generated source; supplied fragments provide any external UDF definitions.
 *
 * @param target Code generation target
 * @param expressions AST expressions, one for each output column
 * @param fragments Device modules to link with the generated function
 * @param left_table Left input table referenced by expressions
 * @param right_table Right input table referenced by expressions
 * @param function_name Name of the generated device function
 * @param stream CUDA stream used to materialize scalar literals
 * @param mr Memory resources used to materialize scalar literals
 * @return Generated source, symbol, input/output metadata, scalar owners, and error context
 * @throws cudf::logic_error If expressions is empty
 */
[[nodiscard]] transform_args lower_transform(
  target target,
  std::span<std::reference_wrapper<ast::expression const> const> expressions,
  cudf::lto_fragments fragments,
  table_view const& left_table,
  table_view const& right_table,
  std::string_view function_name,
  cuda::stream_ref stream,
  cudf::memory_resources mr);

/**
 * @brief Generates CUDA row-function source and execution metadata for an AST predicate.
 *
 * The generated function returns one Boolean output; a null predicate result is treated as false.
 * Compilation, execution, and input ownership follow `lower_transform`.
 *
 * @param target Code generation target
 * @param expr AST predicate expression
 * @param fragments Device modules to link with the generated function
 * @param left_table Left input table referenced by the expression
 * @param right_table Right input table referenced by the expression
 * @param function_name Name of the generated device function
 * @param stream CUDA stream used to materialize scalar literals
 * @param mr Memory resources used to materialize scalar literals
 * @return Generated predicate source, symbol, input/output metadata, scalar owners, and error
 * context
 */
[[nodiscard]] transform_args lower_filter(target target,
                                          ast::expression const& expr,
                                          cudf::lto_fragments fragments,
                                          table_view const& left_table,
                                          table_view const& right_table,
                                          std::string_view function_name,
                                          cuda::stream_ref stream,
                                          cudf::memory_resources mr);

}  // namespace row_ir
}  // namespace detail
}  // namespace CUDF_EXPORT cudf
