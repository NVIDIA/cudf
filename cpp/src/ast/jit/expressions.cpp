/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "ast/jit/expressions.hpp"

#include "jit/row_ir.hpp"

#include <cudf/ast/expressions.hpp>
#include <cudf/ast/jit/aggregation.hpp>
#include <cudf/ast/jit/udf.hpp>
#include <cudf/detail/row_ir/opcode.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/traits.hpp>

#include <cuda/stream>

#include <algorithm>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace cudf {
namespace ast {
namespace jit {
namespace detail {

cudf::size_type operation::accept(cudf::ast::detail::expression_parser& visitor) const
{
  CUDF_FAIL(
    "JIT operation is an internal expression and should not be visited by expression_parser",
    std::invalid_argument);
}

std::reference_wrapper<expression const> operation::accept(
  cudf::ast::detail::expression_transformer& visitor) const
{
  CUDF_FAIL(
    "JIT operation is an internal expression and should not be visited by "
    "expression_transformer",
    std::invalid_argument);
}

bool operation::may_evaluate_null(table_view const& left,
                                  table_view const& right,
                                  cuda::stream_ref stream) const
{
  CUDF_FAIL("JIT operation is an internal expression and should not be evaluated directly",
            std::invalid_argument);
}

std::unique_ptr<cudf::detail::row_ir::node> operation::accept(
  cudf::detail::row_ir::ast_converter& converter) const
{
  return converter.add_ir_node(*this);
}

cudf::size_type udf_call::accept(cudf::ast::detail::expression_parser& visitor) const
{
  CUDF_FAIL("JIT UDF call is an internal expression and should not be visited by expression_parser",
            std::invalid_argument);
}

std::reference_wrapper<expression const> udf_call::accept(
  cudf::ast::detail::expression_transformer& visitor) const
{
  CUDF_FAIL(
    "JIT UDF call is an internal expression and should not be visited by "
    "expression_transformer",
    std::invalid_argument);
}

bool udf_call::may_evaluate_null(table_view const& left,
                                 table_view const& right,
                                 cuda::stream_ref stream) const
{
  CUDF_FAIL("JIT UDF call is an internal expression and should not be evaluated directly",
            std::invalid_argument);
}

std::unique_ptr<cudf::detail::row_ir::node> udf_call::accept(
  cudf::detail::row_ir::ast_converter& converter) const
{
  return converter.add_ir_node(*this);
}

}  // namespace detail
}  // namespace jit

using opcode = cudf::detail::row_ir::opcode;

namespace {

[[nodiscard]] opcode as_opcode(cudf::ast::jit::op operator_id)
{
  using enum cudf::ast::jit::op;
  switch (operator_id) {
    case IDENTITY: return opcode::IDENTITY;
    case IS_NULL: return opcode::IS_NULL;
    case COALESCE: return opcode::COALESCE;
    case PREDICATE: return opcode::PREDICATE;
    case ADD: return opcode::ADD;
    case SUB: return opcode::SUB;
    case MUL: return opcode::MUL;
    case DIV: return opcode::DIV;
    case NEG: return opcode::NEG;
    case ABS: return opcode::ABS;
    case MOD: return opcode::MOD;
    case PYMOD: return opcode::PYMOD;
    case TRUE_DIV: return opcode::TRUE_DIV;
    case FLOOR_DIV: return opcode::FLOOR_DIV;
    case ADD_OVERFLOW: return opcode::ADD_OVERFLOW;
    case SUB_OVERFLOW: return opcode::SUB_OVERFLOW;
    case MUL_OVERFLOW: return opcode::MUL_OVERFLOW;
    case DIV_OVERFLOW: return opcode::DIV_OVERFLOW;
    case NEG_OVERFLOW: return opcode::NEG_OVERFLOW;
    case ABS_OVERFLOW: return opcode::ABS_OVERFLOW;
    case MOD_OVERFLOW: return opcode::MOD_OVERFLOW;
    case CHECK_PRECISION: return opcode::CHECK_PRECISION;
    case BITWISE_AND: return opcode::BITWISE_AND;
    case BITWISE_INVERT: return opcode::BITWISE_INVERT;
    case BITWISE_OR: return opcode::BITWISE_OR;
    case BITWISE_XOR: return opcode::BITWISE_XOR;
    case BITWISE_SHIFT_LEFT: return opcode::BITWISE_SHIFT_LEFT;
    case BITWISE_SHIFT_RIGHT: return opcode::BITWISE_SHIFT_RIGHT;
    case CAST_TO_BOOL8: return opcode::CAST_TO_BOOL8;
    case CAST_TO_INT8: return opcode::CAST_TO_INT8;
    case CAST_TO_INT16: return opcode::CAST_TO_INT16;
    case CAST_TO_INT32: return opcode::CAST_TO_INT32;
    case CAST_TO_INT64: return opcode::CAST_TO_INT64;
    case CAST_TO_UINT8: return opcode::CAST_TO_UINT8;
    case CAST_TO_UINT16: return opcode::CAST_TO_UINT16;
    case CAST_TO_UINT32: return opcode::CAST_TO_UINT32;
    case CAST_TO_UINT64: return opcode::CAST_TO_UINT64;
    case CAST_TO_FLOAT32: return opcode::CAST_TO_FLOAT32;
    case CAST_TO_FLOAT64: return opcode::CAST_TO_FLOAT64;
    case CAST_TO_DECIMAL32: return opcode::CAST_TO_DECIMAL32;
    case CAST_TO_DECIMAL64: return opcode::CAST_TO_DECIMAL64;
    case CAST_TO_DECIMAL128: return opcode::CAST_TO_DECIMAL128;
    case RESCALE: return opcode::RESCALE;
    case EQUAL: return opcode::EQUAL;
    case NOT_EQUAL: return opcode::NOT_EQUAL;
    case GREATER: return opcode::GREATER;
    case GREATER_EQUAL: return opcode::GREATER_EQUAL;
    case LESS: return opcode::LESS;
    case LESS_EQUAL: return opcode::LESS_EQUAL;
    case NULL_EQUAL: return opcode::NULL_EQUAL;
    case NULL_LOGICAL_AND: return opcode::NULL_LOGICAL_AND;
    case NULL_LOGICAL_OR: return opcode::NULL_LOGICAL_OR;
    case LOGICAL_AND: return opcode::LOGICAL_AND;
    case LOGICAL_OR: return opcode::LOGICAL_OR;
    case LOGICAL_NOT: return opcode::LOGICAL_NOT;
    case IF_ELSE: return opcode::IF_ELSE;
    case CBRT: return opcode::CBRT;
    case CEIL: return opcode::CEIL;
    case FLOOR: return opcode::FLOOR;
    case RINT: return opcode::RINT;
    case SQRT: return opcode::SQRT;
    case POW: return opcode::POW;
    case EXP: return opcode::EXP;
    case LOG: return opcode::LOG;
    case ARCCOS: return opcode::ARCCOS;
    case ARCCOSH: return opcode::ARCCOSH;
    case ARCSIN: return opcode::ARCSIN;
    case ARCSINH: return opcode::ARCSINH;
    case ARCTAN: return opcode::ARCTAN;
    case ARCTANH: return opcode::ARCTANH;
    case COS: return opcode::COS;
    case COSH: return opcode::COSH;
    case SIN: return opcode::SIN;
    case SINH: return opcode::SINH;
    case TAN: return opcode::TAN;
    case TANH: return opcode::TANH;
    default: CUDF_FAIL("Invalid JIT op", std::invalid_argument);
  }
}

}  // namespace

expression const& jit::operation(ast::tree& tree,
                                 op operator_id,
                                 std::vector<std::reference_wrapper<expression const>> const& args,
                                 cudf::error_policy error_policy,
                                 std::optional<int32_t> target_scale,
                                 std::optional<int32_t> expression_id)
{
  return tree.push(detail::operation(
    as_opcode(operator_id), std::move(args), error_policy, target_scale, expression_id));
}

expression const& jit::call(ast::tree& tree,
                            ast::jit::udf function,
                            std::vector<std::reference_wrapper<expression const>> args,
                            cudf::error_policy error_policy,
                            std::optional<int32_t> expression_id)
{
  return tree.push(
    detail::udf_call(std::move(function), std::move(args), error_policy, expression_id));
}

expression const& jit::operation(
  ast::tree& tree,
  op operator_id,
  std::initializer_list<std::reference_wrapper<expression const>> args,
  cudf::error_policy error_policy,
  std::optional<int32_t> target_scale,
  std::optional<int32_t> expression_id)
{
  return operation(tree,
                   operator_id,
                   std::vector<std::reference_wrapper<expression const>>(args),
                   error_policy,
                   target_scale,
                   expression_id);
}

}  // namespace ast
}  // namespace cudf

namespace cudf::ast::jit {
namespace {
[[noreturn]] void requires_row_ir()
{
  CUDF_FAIL("This expression requires Row IR", std::invalid_argument);
}

struct device_call final : aggregation_expression {
  device_call(udaf function,
              std::vector<std::reference_wrapper<expression const>> args,
              std::vector<std::reference_wrapper<expression const>> filter_args)
    : aggregation_expression(aggregation_kind::DEVICE_UDAF, std::move(args))
  {
    device_           = std::make_shared<udaf const>(std::move(function));
    filter_arguments_ = std::move(filter_args);
  }
};

struct host_aggregation_call final : aggregation_expression {
  host_aggregation_call(host_udaf function,
                        std::vector<std::reference_wrapper<expression const>> args)
    : aggregation_expression(aggregation_kind::HOST_UDAF, std::move(args))
  {
    host_ = std::make_shared<host_udaf const>(std::move(function));
  }
};
}  // namespace

aggregation_expression::aggregation_expression(
  aggregation_kind kind,
  std::vector<std::reference_wrapper<expression const>> arguments,
  aggregation_options options)
  : kind_(kind), arguments_(std::move(arguments)), options_(std::move(options))
{
}

aggregation_filter::aggregation_filter(aggregation_expression const& aggregate,
                                       expression const& predicate)
  : aggregation_expression(aggregate)
{
  CUDF_EXPECTS(aggregate.predicate() == nullptr,
               "Combine multiple aggregation predicates into a single expression",
               std::invalid_argument);
  predicate_ = &predicate;
}

size_type aggregation_expression::accept(ast::detail::expression_parser&) const
{
  requires_row_ir();
}
std::reference_wrapper<expression const> aggregation_expression::accept(
  ast::detail::expression_transformer&) const
{
  requires_row_ir();
}
std::unique_ptr<cudf::detail::row_ir::node> aggregation_expression::accept(
  cudf::detail::row_ir::ast_converter& visitor) const
{
  return visitor.add_ir_node(*this);
}
bool aggregation_expression::may_evaluate_null(table_view const&,
                                               table_view const&,
                                               cuda::stream_ref) const
{
  return kind() != aggregation_kind::COUNT && kind() != aggregation_kind::COUNT_DISTINCT &&
         kind() != aggregation_kind::APPROX_COUNT_DISTINCT;
}

size_type detail::host_call::accept(ast::detail::expression_parser&) const { requires_row_ir(); }
std::reference_wrapper<expression const> detail::host_call::accept(
  ast::detail::expression_transformer&) const
{
  requires_row_ir();
}
std::unique_ptr<cudf::detail::row_ir::node> detail::host_call::accept(
  cudf::detail::row_ir::ast_converter& visitor) const
{
  return visitor.add_ir_node(*this);
}
bool detail::host_call::may_evaluate_null(table_view const&,
                                          table_view const&,
                                          cuda::stream_ref) const
{
  return true;
}

expression const& call(ast::tree& tree,
                       udaf function,
                       std::vector<std::reference_wrapper<expression const>> args,
                       std::vector<std::reference_wrapper<expression const>> filter_args)
{
  CUDF_EXPECTS(args.size() == function.input_types.size() &&
                 filter_args.size() == function.filter_input_types.size(),
               "Device UDAF argument count does not match its declaration",
               std::invalid_argument);
  CUDF_EXPECTS(!function.initialize.empty() && !function.update.empty() &&
                 !function.merge.empty() && !function.finalize.empty(),
               "Device UDAF requires init, update, merge and finalize symbols",
               std::invalid_argument);
  return tree.emplace<device_call>(std::move(function), std::move(args), std::move(filter_args));
}

expression const& call(ast::tree& tree,
                       host_udaf function,
                       std::vector<std::reference_wrapper<expression const>> args)
{
  CUDF_EXPECTS(function.function && args.size() == function.input_types.size(),
               "Host UDAF requires a callback and matching argument declarations",
               std::invalid_argument);
  return tree.emplace<host_aggregation_call>(std::move(function), std::move(args));
}

expression const& call(ast::tree& tree,
                       host_udf function,
                       std::vector<std::reference_wrapper<expression const>> args)
{
  CUDF_EXPECTS(function.function && args.size() == function.input_types.size(),
               "Host UDF requires a callback and matching argument declarations",
               std::invalid_argument);
  return tree.emplace<detail::host_call>(std::move(function), std::move(args));
}
}  // namespace cudf::ast::jit
