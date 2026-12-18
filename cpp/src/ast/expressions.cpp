/*
 * SPDX-FileCopyrightText: Copyright (c) 2021-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "jit/row_ir.hpp"

#include <cudf/ast/detail/expression_parser.hpp>
#include <cudf/ast/detail/expression_transformer.hpp>
#include <cudf/ast/detail/operators.hpp>
#include <cudf/ast/expressions.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/error.hpp>

#include <cuda/stream>

#include <algorithm>
#include <functional>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace cudf {
namespace ast {

operation::operation(ast_operator op,
                     expression const& input,
                     std::optional<int32_t> expression_id,
                     nan_semantics semantics)
  : expression{expression_id, semantics}, op{op}, operands{input}, target_scale{std::nullopt}
{
  CUDF_EXPECTS(cudf::ast::detail::ast_operator_arity(op) == 1,
               "The provided operator is not a unary operator.",
               std::invalid_argument);
  CUDF_EXPECTS(
    op != ast_operator::RESCALE, "RESCALE requires target scale metadata.", std::invalid_argument);
}

operation::operation(ast_operator op,
                     expression const& input,
                     numeric::scale_type target_scale,
                     std::optional<int32_t> expression_id,
                     nan_semantics semantics)
  : expression{expression_id, semantics}, op{op}, operands{input}, target_scale{target_scale}
{
  CUDF_EXPECTS(op == ast_operator::RESCALE,
               "Target scale metadata is only valid for RESCALE.",
               std::invalid_argument);
}

operation::operation(ast_operator op,
                     expression const& left,
                     expression const& right,
                     std::optional<int32_t> expression_id,
                     nan_semantics semantics)
  : expression{expression_id, semantics}, op{op}, operands{left, right}, target_scale{std::nullopt}
{
  CUDF_EXPECTS(cudf::ast::detail::ast_operator_arity(op) == 2,
               "The provided operator is not a binary operator.",
               std::invalid_argument);
}

std::vector<std::reference_wrapper<expression const>>
detail::expression_transformer::visit_operands(
  std::span<std::reference_wrapper<expression const> const> operands)
{
  std::vector<std::reference_wrapper<expression const>> transformed_operands;
  transformed_operands.reserve(operands.size());
  for (auto const& operand : operands) {
    transformed_operands.push_back(operand.get().accept(*this));
  }
  return transformed_operands;
}

cudf::size_type literal::accept(detail::expression_parser& visitor) const
{
  return visitor.visit(*this);
}

cudf::data_type column_reference::get_data_type(table_view const& table) const
{
  CUDF_EXPECTS(get_column_index() >= 0 && get_column_index() < table.num_columns(),
               "column index out of range",
               std::out_of_range);
  return table.column(get_column_index()).type();
}

cudf::data_type column_reference::get_data_type(table_view const& left_table,
                                                table_view const& right_table) const
{
  auto const table = [&] {
    if (get_table_source() == table_reference::LEFT) {
      return left_table;
    } else if (get_table_source() == table_reference::RIGHT) {
      return right_table;
    } else {
      CUDF_FAIL("Column reference data type cannot be determined from unknown table.");
    }
  }();
  CUDF_EXPECTS(get_column_index() >= 0 && get_column_index() < table.num_columns(),
               "column index out of range",
               std::out_of_range);
  return table.column(get_column_index()).type();
}

cudf::size_type column_reference::accept(detail::expression_parser& visitor) const
{
  return visitor.visit(*this);
}

cudf::size_type operation::accept(detail::expression_parser& visitor) const
{
  return visitor.visit(*this);
}

cudf::size_type column_name_reference::accept(detail::expression_parser& visitor) const
{
  return visitor.visit(*this);
}

auto literal::accept(detail::expression_transformer& visitor) const
  -> decltype(visitor.visit(*this))
{
  return visitor.visit(*this);
}

auto column_reference::accept(detail::expression_transformer& visitor) const
  -> decltype(visitor.visit(*this))
{
  return visitor.visit(*this);
}

auto operation::accept(detail::expression_transformer& visitor) const
  -> decltype(visitor.visit(*this))
{
  return visitor.visit(*this);
}

bool operation::may_evaluate_null(table_view const& left,
                                  table_view const& right,
                                  cuda::stream_ref stream) const
{
  return std::ranges::any_of(
    operands, [&left, &right, &stream](std::reference_wrapper<expression const> subexpr) {
      return subexpr.get().may_evaluate_null(left, right, stream);
    });
};

cudf::size_type detail::predicate::accept(detail::expression_parser& visitor) const
{
  CUDF_FAIL("predicate is an internal expression and should not be visited by expression_parser",
            std::invalid_argument);
}

std::reference_wrapper<expression const> detail::predicate::accept(
  detail::expression_transformer& visitor) const
{
  CUDF_FAIL(
    "predicate is an internal expression and should not be visited by "
    "expression_transformer",
    std::invalid_argument);
}

bool detail::predicate::may_evaluate_null(table_view const& left,
                                          table_view const& right,
                                          cuda::stream_ref stream) const
{
  return false;
}

auto column_name_reference::accept(detail::expression_transformer& visitor) const
  -> decltype(visitor.visit(*this))
{
  return visitor.visit(*this);
}

std::unique_ptr<cudf::detail::row_ir::node> literal::accept(
  cudf::detail::row_ir::ast_converter& converter) const
{
  return converter.add_ir_node(*this);
}

std::unique_ptr<cudf::detail::row_ir::node> column_reference::accept(
  cudf::detail::row_ir::ast_converter& converter) const
{
  return converter.add_ir_node(*this);
}

std::unique_ptr<cudf::detail::row_ir::node> operation::accept(
  cudf::detail::row_ir::ast_converter& converter) const
{
  return converter.add_ir_node(*this);
}

std::unique_ptr<cudf::detail::row_ir::node> column_name_reference::accept(
  cudf::detail::row_ir::ast_converter&) const
{
  CUDF_FAIL(
    "column_name_reference is not supported in row_ir. row_ir only supports resolved expressions",
    std::invalid_argument);
}

std::unique_ptr<cudf::detail::row_ir::node> detail::predicate::accept(
  cudf::detail::row_ir::ast_converter& converter) const
{
  return converter.add_ir_node(*this);
}

}  // namespace ast
}  // namespace cudf
