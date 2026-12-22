/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "jit/row_ir.hpp"

#include "runtime/context.hpp"

#include <cudf/aggregation.hpp>
#include <cudf/ast/jit/aggregation.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/detail/aggregation/aggregation.hpp>
#include <cudf/detail/utilities/buffer_factories.hpp>
#include <cudf/detail/utilities/strings.hpp>
#include <cudf/detail/utilities/vector_factories.hpp>
#include <cudf/filling.hpp>
#include <cudf/hashing.hpp>
#include <cudf/hashing/detail/hashing.hpp>
#include <cudf/labeling/label_bins.hpp>
#include <cudf/reduction.hpp>
#include <cudf/reduction/approx_distinct_count.hpp>
#include <cudf/reduction/distinct_count.hpp>
#include <cudf/replace.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/scalar/scalar_factories.hpp>
#include <cudf/sorting.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/traits.hpp>

#include <cuda/std/inplace_vector>

#include <algorithm>
#include <array>
#include <format>
#include <iostream>
#include <iterator>
#include <numeric>
#include <set>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace cudf::detail::row_ir {

/**
 * @brief Indicates how an operator propagates null values
 */
enum class [[nodiscard]] null_output : uint8_t {
  PROPAGATE       = 0,
  ALWAYS_VALID    = 1,
  ALWAYS_NULLABLE = 2,
};

/**
 * @brief Get the output scale for a given operator and input scales
 * This function returns the output scale for a given operator based on the input scales and the
 * target scale (if applicable). The output scale is used for decimal operators to determine the
 * scale of the result based on the scales of the inputs and the operator being performed.
 */
[[nodiscard]] int32_t get_op_output_scale(opcode op,
                                          std::span<int32_t const> arg_scales,
                                          std::optional<int32_t> target_scale)
{
  // this implementation must be kept in sync with the implementation of
  // `cudf::ast::detail::operator_functor::fixed_point_result_scale`
  switch (op) {
    // pseudo-opcode with no argument
    case opcode::GET_INPUT: return 0;
    // divisions
    case opcode::FLOOR_DIV:
    case opcode::DIV_OVERFLOW:
    case opcode::DIV: return arg_scales[0] - arg_scales[1];
    // add/sub/mod
    case opcode::ADD:
    case opcode::SUB:
    case opcode::ADD_OVERFLOW:
    case opcode::SUB_OVERFLOW:
    case opcode::MOD:
    case opcode::MOD_OVERFLOW:
    case opcode::PYMOD: return std::min(arg_scales[0], arg_scales[1]);
    case opcode::MUL:
    case opcode::MUL_OVERFLOW: return arg_scales[0] + arg_scales[1];
    case opcode::RESCALE: return target_scale.value();
    default: return arg_scales[0];
  }
}

/**
 * @brief A type mask used to indicate the types of the arguments and output of an operator.
 */
enum class [[nodiscard]] types : uint64_t {
  NONE                   = 0x0,
  BOOL8                  = 0x1,
  INT8                   = 0x2,
  INT16                  = 0x4,
  INT32                  = 0x8,
  INT64                  = 0x10,
  UINT8                  = 0x20,
  UINT16                 = 0x40,
  UINT32                 = 0x80,
  UINT64                 = 0x100,
  FLOAT32                = 0x200,
  FLOAT64                = 0x400,
  DECIMAL32              = 0x800,
  DECIMAL64              = 0x1000,
  DECIMAL128             = 0x2000,
  TIMESTAMP_DAYS         = 0x4000,
  TIMESTAMP_SECONDS      = 0x8000,
  TIMESTAMP_MILLISECONDS = 0x10000,
  TIMESTAMP_MICROSECONDS = 0x20000,
  TIMESTAMP_NANOSECONDS  = 0x40000,
  DURATION_DAYS          = 0x80000,
  DURATION_SECONDS       = 0x100000,
  DURATION_MILLISECONDS  = 0x200000,
  DURATION_MICROSECONDS  = 0x400000,
  DURATION_NANOSECONDS   = 0x800000,
  STRING                 = 0x1000000,
  SIGNED_INTEGERS        = INT8 | INT16 | INT32 | INT64,
  UNSIGNED_INTEGERS      = UINT8 | UINT16 | UINT32 | UINT64,
  INTEGERS               = SIGNED_INTEGERS | UNSIGNED_INTEGERS,
  INTEGRALS              = INTEGERS | BOOL8,
  FLOATS                 = FLOAT32 | FLOAT64,
  DECIMALS               = DECIMAL32 | DECIMAL64 | DECIMAL128,
  ARITHMETIC             = INTEGERS | FLOATS | DECIMALS,
  SIGNED_ARITHMETIC      = SIGNED_INTEGERS | FLOATS | DECIMALS,
  ALL                    = 0x0FFFFFFF,
  INPUT                  = 0x20000000,
};

/**
 * @brief A reference to an argument of an operator. Used to indicate that an argument is the same
 * type as a previous argument.
 */
enum class arg_ref : uint8_t { ARG0 = 0, ARG1 = 1, ARG2 = 2, ARG3 = 3 };

constexpr types operator|(types lhs, types rhs)
{
  return static_cast<types>(static_cast<uint64_t>(lhs) | static_cast<uint64_t>(rhs));
}

constexpr types operator&(types lhs, types rhs)
{
  return static_cast<types>(static_cast<uint64_t>(lhs) & static_cast<uint64_t>(rhs));
}

constexpr types operator~(types t) { return static_cast<types>(~static_cast<uint64_t>(t)); }

struct [[nodiscard]] opcode_info {
  std::string_view name                                                = "";
  null_output null_policy                                              = null_output::PROPAGATE;
  bool is_null_dependent                                               = false;
  bool is_fallible                                                     = false;
  cuda::std::inplace_vector<std::variant<types, arg_ref>, 4> arg_types = {};
  std::variant<types, arg_ref> output_type                             = types::NONE;
};

/**
 * @brief Get the opcode information for a given operator
 */
[[nodiscard]] opcode_info get_op_info(opcode op, error_policy error_policy)
{
  using enum null_output;
  using enum types;
  using enum arg_ref;

  static opcode_info const map[] =  // NOLINT(modernize-avoid-c-arrays)
    {
      {"GET_INPUT", PROPAGATE, false, false, {}, INPUT},
      {"SET_OUTPUT", PROPAGATE, false, false, {ALL}, NONE},
      {"IDENTITY", PROPAGATE, false, false, {ALL}, ARG0},
      {"IS_NULL", ALWAYS_VALID, true, false, {ALL}, BOOL8},
      {"COALESCE", PROPAGATE, true, false, {ALL, ARG0}, ARG0},
      {"PREDICATE", ALWAYS_VALID, true, false, {BOOL8}, ARG0},
      {"ADD", PROPAGATE, false, false, {ARITHMETIC, ARG0}, ARG0},
      {"SUB", PROPAGATE, false, false, {ARITHMETIC, ARG0}, ARG0},
      {"MUL", PROPAGATE, false, false, {ARITHMETIC, ARG0}, ARG0},
      {"DIV", PROPAGATE, false, false, {ARITHMETIC, ARG0}, ARG0},
      {"NEG", PROPAGATE, false, false, {ARITHMETIC}, ARG0},
      {"ABS", PROPAGATE, false, false, {ARITHMETIC}, ARG0},
      {"MOD", PROPAGATE, false, false, {ARITHMETIC, ARG0}, ARG0},
      {"PYMOD", PROPAGATE, false, false, {ARITHMETIC, ARG0}, ARG0},
      {"TRUE_DIV", PROPAGATE, false, false, {FLOATS | INTEGERS, ARG0}, FLOAT64},
      {"FLOOR_DIV", PROPAGATE, false, false, {FLOATS | INTEGERS, ARG0}, ARG0},
      {"ADD_OVERFLOW", PROPAGATE, false, true, {ARITHMETIC, ARG0}, ARG0},
      {"SUB_OVERFLOW", PROPAGATE, false, true, {ARITHMETIC, ARG0}, ARG0},
      {"MUL_OVERFLOW", PROPAGATE, false, true, {ARITHMETIC, ARG0}, ARG0},
      {"DIV_OVERFLOW", PROPAGATE, false, true, {ARITHMETIC, ARG0}, ARG0},
      {"NEG_OVERFLOW", PROPAGATE, false, true, {ARITHMETIC}, ARG0},
      {"ABS_OVERFLOW", PROPAGATE, false, true, {ARITHMETIC}, ARG0},
      {"MOD_OVERFLOW", PROPAGATE, false, true, {ARITHMETIC, ARG0}, ARG0},
      {"CHECK_PRECISION", PROPAGATE, false, true, {DECIMALS, INT32}, ARG0},
      {"BITWISE_AND", PROPAGATE, false, false, {INTEGERS, ARG0}, ARG0},
      {"BITWISE_INVERT", PROPAGATE, false, false, {INTEGERS}, ARG0},
      {"BITWISE_OR", PROPAGATE, false, false, {INTEGERS, ARG0}, ARG0},
      {"BITWISE_XOR", PROPAGATE, false, false, {INTEGERS, ARG0}, ARG0},
      {"BITWISE_SHIFT_LEFT", PROPAGATE, false, false, {INTEGERS, ARG0}, ARG0},
      {"BITWISE_SHIFT_RIGHT", PROPAGATE, false, false, {INTEGERS, ARG0}, ARG0},
      {"CAST_TO_BOOL8", PROPAGATE, false, false, {ARITHMETIC | BOOL8}, BOOL8},
      {"CAST_TO_INT8", PROPAGATE, false, false, {ARITHMETIC | BOOL8}, INT8},
      {"CAST_TO_INT16", PROPAGATE, false, false, {ARITHMETIC | BOOL8}, INT16},
      {"CAST_TO_INT32", PROPAGATE, false, false, {ARITHMETIC | BOOL8}, INT32},
      {"CAST_TO_INT64", PROPAGATE, false, false, {ARITHMETIC | BOOL8}, INT64},
      {"CAST_TO_UINT8", PROPAGATE, false, false, {ARITHMETIC | BOOL8}, UINT8},
      {"CAST_TO_UINT16", PROPAGATE, false, false, {ARITHMETIC | BOOL8}, UINT16},
      {"CAST_TO_UINT32", PROPAGATE, false, false, {ARITHMETIC | BOOL8}, UINT32},
      {"CAST_TO_UINT64", PROPAGATE, false, false, {ARITHMETIC | BOOL8}, UINT64},
      {"CAST_TO_FLOAT32", PROPAGATE, false, false, {ARITHMETIC | BOOL8}, FLOAT32},
      {"CAST_TO_FLOAT64", PROPAGATE, false, false, {ARITHMETIC | BOOL8}, FLOAT64},
      {"CAST_TO_DECIMAL32", PROPAGATE, false, false, {ARITHMETIC | BOOL8}, DECIMAL32},
      {"CAST_TO_DECIMAL64", PROPAGATE, false, false, {ARITHMETIC | BOOL8}, DECIMAL64},
      {"CAST_TO_DECIMAL128", PROPAGATE, false, false, {DECIMALS}, DECIMAL128},
      {"RESCALE", PROPAGATE, false, false, {DECIMALS, INT32}, ARG0},
      {"EQUAL", PROPAGATE, false, false, {ALL, ARG0}, BOOL8},
      {"NOT_EQUAL", PROPAGATE, false, false, {ALL, ARG0}, BOOL8},
      {"GREATER", PROPAGATE, false, false, {ALL, ARG0}, BOOL8},
      {"GREATER_EQUAL", PROPAGATE, false, false, {ALL, ARG0}, BOOL8},
      {"LESS", PROPAGATE, false, false, {ALL, ARG0}, BOOL8},
      {"LESS_EQUAL", PROPAGATE, false, false, {ALL, ARG0}, BOOL8},
      {"NULL_EQUAL", ALWAYS_VALID, true, false, {ALL, ARG0}, BOOL8},
      {"NULL_LOGICAL_AND", ALWAYS_NULLABLE, true, false, {ARITHMETIC | BOOL8, ARG0}, BOOL8},
      {"NULL_LOGICAL_OR", ALWAYS_NULLABLE, true, false, {ARITHMETIC | BOOL8, ARG0}, BOOL8},
      {"LOGICAL_AND", PROPAGATE, false, false, {ARITHMETIC | BOOL8, ARG0}, BOOL8},
      {"LOGICAL_OR", PROPAGATE, false, false, {ARITHMETIC | BOOL8, ARG0}, BOOL8},
      {"LOGICAL_NOT", PROPAGATE, false, false, {ARITHMETIC | BOOL8}, BOOL8},
      {"IF_ELSE", PROPAGATE, true, false, {ALL, ARG0, INTEGRALS}, ARG0},
      {"CBRT", PROPAGATE, false, false, {FLOATS}, ARG0},
      {"CEIL", PROPAGATE, false, false, {FLOATS}, ARG0},
      {"FLOOR", PROPAGATE, false, false, {FLOATS}, ARG0},
      {"RINT", PROPAGATE, false, false, {FLOATS}, ARG0},
      {"SQRT", PROPAGATE, false, false, {FLOATS}, ARG0},
      {"POW", PROPAGATE, false, false, {FLOATS | INTEGERS, ARG0}, ARG0},
      {"EXP", PROPAGATE, false, false, {FLOATS}, ARG0},
      {"LOG", PROPAGATE, false, false, {FLOATS}, ARG0},
      {"ARCCOS", PROPAGATE, false, false, {FLOATS}, ARG0},
      {"ARCCOSH", PROPAGATE, false, false, {FLOATS}, ARG0},
      {"ARCSIN", PROPAGATE, false, false, {FLOATS}, ARG0},
      {"ARCSINH", PROPAGATE, false, false, {FLOATS}, ARG0},
      {"ARCTAN", PROPAGATE, false, false, {FLOATS}, ARG0},
      {"ARCTANH", PROPAGATE, false, false, {FLOATS}, ARG0},
      {"COS", PROPAGATE, false, false, {FLOATS}, ARG0},
      {"COSH", PROPAGATE, false, false, {FLOATS}, ARG0},
      {"SIN", PROPAGATE, false, false, {FLOATS}, ARG0},
      {"SINH", PROPAGATE, false, false, {FLOATS}, ARG0},
      {"TAN", PROPAGATE, false, false, {FLOATS}, ARG0},
      {"TANH", PROPAGATE, false, false, {FLOATS}, ARG0},
      // Placeholder that keeps the table aligned with the opcodes: a UDF_CALL node takes its
      // arity, null behaviour and types from its function declaration, never from this row.
      {"UDF_CALL", PROPAGATE, false, false, {}, NONE},
    };

  auto index = static_cast<size_t>(op);
  CUDF_EXPECTS(index < std::size(map),
               std::format("Invalid opcode: {}", static_cast<int>(op)),
               std::runtime_error);

  auto info = map[index];
  if (error_policy == cudf::error_policy::NULLIFY && info.is_fallible) {
    info.is_fallible = false;
    info.null_policy = null_output::ALWAYS_NULLABLE;
  }

  return info;
}

std::string_view to_string(opcode op) { return get_op_info(op, error_policy::PROPAGATE).name; }

std::optional<ast::jit::op> get_ast_operator(opcode op)
{
  using ast_op = ast::jit::op;
  using enum opcode;
  switch (op) {
    case IDENTITY: return ast_op::IDENTITY;
    case IS_NULL: return ast_op::IS_NULL;
    case COALESCE: return ast_op::COALESCE;
    case PREDICATE: return ast_op::PREDICATE;
    case ADD: return ast_op::ADD;
    case SUB: return ast_op::SUB;
    case MUL: return ast_op::MUL;
    case DIV: return ast_op::DIV;
    case NEG: return ast_op::NEG;
    case ABS: return ast_op::ABS;
    case MOD: return ast_op::MOD;
    case PYMOD: return ast_op::PYMOD;
    case TRUE_DIV: return ast_op::TRUE_DIV;
    case FLOOR_DIV: return ast_op::FLOOR_DIV;
    case ADD_OVERFLOW: return ast_op::ADD_OVERFLOW;
    case SUB_OVERFLOW: return ast_op::SUB_OVERFLOW;
    case MUL_OVERFLOW: return ast_op::MUL_OVERFLOW;
    case DIV_OVERFLOW: return ast_op::DIV_OVERFLOW;
    case NEG_OVERFLOW: return ast_op::NEG_OVERFLOW;
    case ABS_OVERFLOW: return ast_op::ABS_OVERFLOW;
    case MOD_OVERFLOW: return ast_op::MOD_OVERFLOW;
    case CHECK_PRECISION: return ast_op::CHECK_PRECISION;
    case BITWISE_AND: return ast_op::BITWISE_AND;
    case BITWISE_INVERT: return ast_op::BITWISE_INVERT;
    case BITWISE_OR: return ast_op::BITWISE_OR;
    case BITWISE_XOR: return ast_op::BITWISE_XOR;
    case BITWISE_SHIFT_LEFT: return ast_op::BITWISE_SHIFT_LEFT;
    case BITWISE_SHIFT_RIGHT: return ast_op::BITWISE_SHIFT_RIGHT;
    case CAST_TO_BOOL8: return ast_op::CAST_TO_BOOL8;
    case CAST_TO_INT8: return ast_op::CAST_TO_INT8;
    case CAST_TO_INT16: return ast_op::CAST_TO_INT16;
    case CAST_TO_INT32: return ast_op::CAST_TO_INT32;
    case CAST_TO_INT64: return ast_op::CAST_TO_INT64;
    case CAST_TO_UINT8: return ast_op::CAST_TO_UINT8;
    case CAST_TO_UINT16: return ast_op::CAST_TO_UINT16;
    case CAST_TO_UINT32: return ast_op::CAST_TO_UINT32;
    case CAST_TO_UINT64: return ast_op::CAST_TO_UINT64;
    case CAST_TO_FLOAT32: return ast_op::CAST_TO_FLOAT32;
    case CAST_TO_FLOAT64: return ast_op::CAST_TO_FLOAT64;
    case CAST_TO_DECIMAL32: return ast_op::CAST_TO_DECIMAL32;
    case CAST_TO_DECIMAL64: return ast_op::CAST_TO_DECIMAL64;
    case CAST_TO_DECIMAL128: return ast_op::CAST_TO_DECIMAL128;
    case RESCALE: return ast_op::RESCALE;
    case EQUAL: return ast_op::EQUAL;
    case NOT_EQUAL: return ast_op::NOT_EQUAL;
    case GREATER: return ast_op::GREATER;
    case GREATER_EQUAL: return ast_op::GREATER_EQUAL;
    case LESS: return ast_op::LESS;
    case LESS_EQUAL: return ast_op::LESS_EQUAL;
    case NULL_EQUAL: return ast_op::NULL_EQUAL;
    case NULL_LOGICAL_AND: return ast_op::NULL_LOGICAL_AND;
    case NULL_LOGICAL_OR: return ast_op::NULL_LOGICAL_OR;
    case LOGICAL_AND: return ast_op::LOGICAL_AND;
    case LOGICAL_OR: return ast_op::LOGICAL_OR;
    case LOGICAL_NOT: return ast_op::LOGICAL_NOT;
    case IF_ELSE: return ast_op::IF_ELSE;
    case CBRT: return ast_op::CBRT;
    case CEIL: return ast_op::CEIL;
    case FLOOR: return ast_op::FLOOR;
    case RINT: return ast_op::RINT;
    case SQRT: return ast_op::SQRT;
    case POW: return ast_op::POW;
    case EXP: return ast_op::EXP;
    case LOG: return ast_op::LOG;
    case ARCCOS: return ast_op::ARCCOS;
    case ARCCOSH: return ast_op::ARCCOSH;
    case ARCSIN: return ast_op::ARCSIN;
    case ARCSINH: return ast_op::ARCSINH;
    case ARCTAN: return ast_op::ARCTAN;
    case ARCTANH: return ast_op::ARCTANH;
    case COS: return ast_op::COS;
    case COSH: return ast_op::COSH;
    case SIN: return ast_op::SIN;
    case SINH: return ast_op::SINH;
    case TAN: return ast_op::TAN;
    case TANH: return ast_op::TANH;
    case GET_INPUT:
    case SET_OUTPUT:
    case UDF_CALL: return std::nullopt;
  }
  CUDF_FAIL(std::format("Invalid opcode: {}", static_cast<int>(op)), std::runtime_error);
}

opcode as_opcode(ast::ast_operator op)
{
  switch (op) {
    case ast::ast_operator::ADD: return opcode::ADD;
    case ast::ast_operator::SUB: return opcode::SUB;
    case ast::ast_operator::MUL: return opcode::MUL;
    case ast::ast_operator::DIV: return opcode::DIV;
    case ast::ast_operator::TRUE_DIV: return opcode::TRUE_DIV;
    case ast::ast_operator::FLOOR_DIV: return opcode::FLOOR_DIV;
    case ast::ast_operator::MOD: return opcode::MOD;
    case ast::ast_operator::PYMOD: return opcode::PYMOD;
    case ast::ast_operator::POW: return opcode::POW;
    case ast::ast_operator::EQUAL: return opcode::EQUAL;
    case ast::ast_operator::NULL_EQUAL: return opcode::NULL_EQUAL;
    case ast::ast_operator::NOT_EQUAL: return opcode::NOT_EQUAL;
    case ast::ast_operator::LESS: return opcode::LESS;
    case ast::ast_operator::GREATER: return opcode::GREATER;
    case ast::ast_operator::LESS_EQUAL: return opcode::LESS_EQUAL;
    case ast::ast_operator::GREATER_EQUAL: return opcode::GREATER_EQUAL;
    case ast::ast_operator::BITWISE_AND: return opcode::BITWISE_AND;
    case ast::ast_operator::BITWISE_OR: return opcode::BITWISE_OR;
    case ast::ast_operator::BITWISE_XOR: return opcode::BITWISE_XOR;
    case ast::ast_operator::LOGICAL_AND: return opcode::LOGICAL_AND;
    case ast::ast_operator::NULL_LOGICAL_AND: return opcode::NULL_LOGICAL_AND;
    case ast::ast_operator::LOGICAL_OR: return opcode::LOGICAL_OR;
    case ast::ast_operator::NULL_LOGICAL_OR: return opcode::NULL_LOGICAL_OR;
    case ast::ast_operator::IDENTITY: return opcode::IDENTITY;
    case ast::ast_operator::IS_NULL: return opcode::IS_NULL;
    case ast::ast_operator::SIN: return opcode::SIN;
    case ast::ast_operator::COS: return opcode::COS;
    case ast::ast_operator::TAN: return opcode::TAN;
    case ast::ast_operator::ARCSIN: return opcode::ARCSIN;
    case ast::ast_operator::ARCCOS: return opcode::ARCCOS;
    case ast::ast_operator::ARCTAN: return opcode::ARCTAN;
    case ast::ast_operator::SINH: return opcode::SINH;
    case ast::ast_operator::COSH: return opcode::COSH;
    case ast::ast_operator::TANH: return opcode::TANH;
    case ast::ast_operator::ARCSINH: return opcode::ARCSINH;
    case ast::ast_operator::ARCCOSH: return opcode::ARCCOSH;
    case ast::ast_operator::ARCTANH: return opcode::ARCTANH;
    case ast::ast_operator::EXP: return opcode::EXP;
    case ast::ast_operator::LOG: return opcode::LOG;
    case ast::ast_operator::SQRT: return opcode::SQRT;
    case ast::ast_operator::CBRT: return opcode::CBRT;
    case ast::ast_operator::CEIL: return opcode::CEIL;
    case ast::ast_operator::FLOOR: return opcode::FLOOR;
    case ast::ast_operator::ABS: return opcode::ABS;
    case ast::ast_operator::RINT: return opcode::RINT;
    case ast::ast_operator::BIT_INVERT: return opcode::BITWISE_INVERT;
    case ast::ast_operator::NOT: return opcode::LOGICAL_NOT;
    case ast::ast_operator::CAST_TO_INT64: return opcode::CAST_TO_INT64;
    case ast::ast_operator::CAST_TO_UINT64: return opcode::CAST_TO_UINT64;
    case ast::ast_operator::CAST_TO_FLOAT64: return opcode::CAST_TO_FLOAT64;
    case ast::ast_operator::CAST_TO_BOOL8: return opcode::CAST_TO_BOOL8;
    case ast::ast_operator::CAST_TO_INT8: return opcode::CAST_TO_INT8;
    case ast::ast_operator::CAST_TO_INT16: return opcode::CAST_TO_INT16;
    case ast::ast_operator::CAST_TO_INT32: return opcode::CAST_TO_INT32;
    case ast::ast_operator::CAST_TO_UINT8: return opcode::CAST_TO_UINT8;
    case ast::ast_operator::CAST_TO_UINT16: return opcode::CAST_TO_UINT16;
    case ast::ast_operator::CAST_TO_UINT32: return opcode::CAST_TO_UINT32;
    case ast::ast_operator::CAST_TO_FLOAT32: return opcode::CAST_TO_FLOAT32;
    case ast::ast_operator::CAST_TO_DECIMAL32: return opcode::CAST_TO_DECIMAL32;
    case ast::ast_operator::CAST_TO_DECIMAL64: return opcode::CAST_TO_DECIMAL64;
    case ast::ast_operator::CAST_TO_DECIMAL128: return opcode::CAST_TO_DECIMAL128;
    case ast::ast_operator::RESCALE: return opcode::RESCALE;
    default:
      CUDF_FAIL(std::format("Unrecognized operator type: {}.", static_cast<int>(op)),
                std::runtime_error);
  }
}

row_ir::types as_type(data_type type)
{
  switch (type.id()) {
    case type_id::BOOL8: return types::BOOL8;
    case type_id::INT8: return types::INT8;
    case type_id::INT16: return types::INT16;
    case type_id::INT32: return types::INT32;
    case type_id::INT64: return types::INT64;
    case type_id::UINT8: return types::UINT8;
    case type_id::UINT16: return types::UINT16;
    case type_id::UINT32: return types::UINT32;
    case type_id::UINT64: return types::UINT64;
    case type_id::FLOAT32: return types::FLOAT32;
    case type_id::FLOAT64: return types::FLOAT64;
    case type_id::DECIMAL32: return types::DECIMAL32;
    case type_id::DECIMAL64: return types::DECIMAL64;
    case type_id::DECIMAL128: return types::DECIMAL128;
    case type_id::TIMESTAMP_DAYS: return types::TIMESTAMP_DAYS;
    case type_id::TIMESTAMP_SECONDS: return types::TIMESTAMP_SECONDS;
    case type_id::TIMESTAMP_MILLISECONDS: return types::TIMESTAMP_MILLISECONDS;
    case type_id::TIMESTAMP_MICROSECONDS: return types::TIMESTAMP_MICROSECONDS;
    case type_id::TIMESTAMP_NANOSECONDS: return types::TIMESTAMP_NANOSECONDS;
    case type_id::DURATION_DAYS: return types::DURATION_DAYS;
    case type_id::DURATION_SECONDS: return types::DURATION_SECONDS;
    case type_id::DURATION_MILLISECONDS: return types::DURATION_MILLISECONDS;
    case type_id::DURATION_MICROSECONDS: return types::DURATION_MICROSECONDS;
    case type_id::DURATION_NANOSECONDS: return types::DURATION_NANOSECONDS;
    case type_id::STRING: return types::STRING;
    default:
      CUDF_FAIL(std::format("Unsupported data type for Row IR: {}", type_to_name(type)),
                std::invalid_argument);
  }
}

type_id as_type_id(types type)
{
  switch (type) {
    case types::BOOL8: return type_id::BOOL8;
    case types::INT8: return type_id::INT8;
    case types::INT16: return type_id::INT16;
    case types::INT32: return type_id::INT32;
    case types::INT64: return type_id::INT64;
    case types::UINT8: return type_id::UINT8;
    case types::UINT16: return type_id::UINT16;
    case types::UINT32: return type_id::UINT32;
    case types::UINT64: return type_id::UINT64;
    case types::FLOAT32: return type_id::FLOAT32;
    case types::FLOAT64: return type_id::FLOAT64;
    case types::DECIMAL32: return type_id::DECIMAL32;
    case types::DECIMAL64: return type_id::DECIMAL64;
    case types::DECIMAL128: return type_id::DECIMAL128;
    case types::TIMESTAMP_DAYS: return type_id::TIMESTAMP_DAYS;
    case types::TIMESTAMP_SECONDS: return type_id::TIMESTAMP_SECONDS;
    case types::TIMESTAMP_MILLISECONDS: return type_id::TIMESTAMP_MILLISECONDS;
    case types::TIMESTAMP_MICROSECONDS: return type_id::TIMESTAMP_MICROSECONDS;
    case types::TIMESTAMP_NANOSECONDS: return type_id::TIMESTAMP_NANOSECONDS;
    case types::DURATION_DAYS: return type_id::DURATION_DAYS;
    case types::DURATION_SECONDS: return type_id::DURATION_SECONDS;
    case types::DURATION_MILLISECONDS: return type_id::DURATION_MILLISECONDS;
    case types::DURATION_MICROSECONDS: return type_id::DURATION_MICROSECONDS;
    case types::DURATION_NANOSECONDS: return type_id::DURATION_NANOSECONDS;
    case types::STRING: return type_id::STRING;
    default:
      CUDF_FAIL(std::format("Invalid typing for {}: {}", __FUNCTION__, static_cast<int>(type)),
                std::invalid_argument);
  }
}

data_type get_return_type(opcode op,
                          std::span<data_type const> args,
                          std::optional<int32_t> target_scale)
{
  std::vector<row_ir::types> arg_types;
  std::vector<int32_t> arg_scales;

  for (auto& type : args) {
    arg_types.emplace_back(as_type(type));
    arg_scales.emplace_back(type.scale());
  }

  auto op_info  = get_op_info(op, error_policy::PROPAGATE);
  auto rescaled = get_op_output_scale(op, arg_scales, target_scale);

  for (size_t i = 0; i < args.size(); ++i) {
    auto spec     = op_info.arg_types[i];
    auto arg_type = arg_types[i];

    if (auto* ref = std::get_if<arg_ref>(&spec)) {
      auto src_index = static_cast<size_t>(*ref);
      CUDF_EXPECTS(
        src_index < i,
        std::format("Invalid type match rule for operator `{}` at argument #{}", op_info.name, i),
        std::runtime_error);
      CUDF_EXPECTS(args[i].id() == args[src_index].id(),
                   std::format("Argument #{} of operator `{}` does not match type of argument "
                               "#{}. Got `{}`, expected `{}`",
                               i,
                               op_info.name,
                               src_index,
                               type_to_name(args[i]),
                               type_to_name(args[src_index])));
    } else {
      auto required_type = std::get<types>(spec);
      CUDF_EXPECTS(
        (arg_type & required_type) != types::NONE,
        std::format("Argument #{} of operator `{}` does not match expected types. Got {}",
                    i,
                    op_info.name,
                    type_to_name(args[i])));
    }
  }

  auto type = [&] {
    if (auto* ref = std::get_if<arg_ref>(&op_info.output_type)) {
      auto arg_index = static_cast<size_t>(*ref);
      return args[arg_index].id();
    } else {
      auto required_type = std::get<types>(op_info.output_type);
      CUDF_EXPECTS(
        required_type != types::NONE,
        std::format("Invalid type match rule for operator `{}` return type", op_info.name),
        std::runtime_error);
      return as_type_id(required_type);
    }
  }();
  return is_fixed_point(data_type{type}) ? data_type{type, numeric::scale_type{rescaled}}
                                         : data_type{type};
}

int32_t instance_context::add_output()
{
  auto id     = static_cast<int32_t>(output_vars_.size());
  auto id_str = std::format("out_{}", id);
  output_vars_.emplace_back(std::move(id_str));
  return id;
}

int32_t instance_context::add_input(input in)
{
  if (auto* column = std::get_if<column_input>(&in);
      column != nullptr && column->table_source.has_value() && column->column_index.has_value()) {
    auto existing = std::ranges::find_if(inputs_, [&](auto const& input) {
      auto* in = std::get_if<column_input>(&input);
      return in != nullptr && in->table_source == column->table_source &&
             in->column_index == column->column_index;
    });
    if (existing != inputs_.end()) {
      return static_cast<int32_t>(std::distance(inputs_.begin(), existing));
    }
  }

  // TODO: deduplication for scalar inputs once they use scalar_column_view instead of a column type
  // Alternatively, use an inlined literal value type that is host-device accessible and hashable
  //

  auto id     = static_cast<int32_t>(inputs_.size());
  auto id_str = std::format("in_{}", id);

  data_type const type = [&in] {
    if (auto* col = std::get_if<column_input>(&in)) {
      return col->column.type();
    } else {
      auto& scalar = std::get<scalar_input>(in);
      if (auto* s = std::get_if<std::unique_ptr<column>>(&scalar)) {
        return (*s)->type();
      } else {
        return std::get<scalar_column_view>(scalar).type();
      }
    }
  }();
  inputs_.emplace_back(std::move(in));
  input_vars_.emplace_back(std::move(id_str), type);
  return id;
}

node const* instance_context::find_equivalent(node const& candidate) const
{
  auto [first, last] = cse_nodes_.equal_range(candidate.hash());
  auto found =
    std::find_if(first, last, [&](auto& entry) { return candidate.is_equivalent(*entry.second); });
  return found == last ? nullptr : found->second;
}

void instance_context::add_cse_node(node const& candidate)
{
  cse_nodes_.emplace(candidate.hash(), &candidate);
}

std::string instance_context::make_tmp_id()
{
  return std::format("{}{}", tmp_prefix_, num_tmp_vars_++);
}

bool instance_context::has_nulls() const { return has_nulls_; }

void instance_context::set_has_nulls(bool has_nulls) { has_nulls_ = has_nulls; }

std::span<input const> instance_context::get_inputs() const { return inputs_; }

std::span<var_info const> instance_context::get_input_vars() const { return input_vars_; }

std::span<untyped_var_info const> instance_context::get_output_vars() const { return output_vars_; }

size_t node::compute_hash() const
{
  auto h =
    std::hash<std::underlying_type_t<opcode>>{}(static_cast<std::underlying_type_t<opcode>>(op_));
  h = cudf::hashing::detail::hash_combine(
    h,
    std::hash<std::underlying_type_t<error_policy>>{}(
      static_cast<std::underlying_type_t<error_policy>>(error_policy_)));
  h = cudf::hashing::detail::hash_combine(h, std::hash<size_t>{}(reference_.index()));
  std::visit(
    [&](auto& r) {
      using reference_type = std::decay_t<decltype(r)>;
      if constexpr (!std::is_same_v<reference_type, std::monostate>) {
        h = cudf::hashing::detail::hash_combine(h, std::hash<size_t>{}(r.index));
      }
    },
    reference_);
  h = cudf::hashing::detail::hash_combine(
    h, target_scale_.has_value() ? std::hash<int32_t>{}(*target_scale_) : 0);
  if (udf_.has_value()) {
    h = cudf::hashing::detail::hash_combine(h, std::hash<std::string>{}(udf_->symbol));
  }
  for (auto& arg : args_) {
    h = cudf::hashing::detail::hash_combine(h, arg->hash());
  }
  return h;
}

node::node(opcode op,
           std::optional<int32_t> target_scale,
           error_policy error_policy,
           std::vector<std::unique_ptr<node>> args,
           std::optional<int32_t> expression_id)
  : op_{op},
    target_scale_{target_scale},
    error_policy_{error_policy},
    args_{std::move(args)},
    expression_id_{expression_id}
{
  auto op_info = get_op_info(op_, error_policy_);
  CUDF_EXPECTS(op_ != opcode::GET_INPUT && op_ != opcode::SET_OUTPUT,
               std::format("Invalid opcode `{}` for operation node.", op_info.name),
               std::runtime_error);

  if (!get_op_info(op_, error_policy::PROPAGATE).is_fallible) {
    CUDF_EXPECTS(error_policy_ != error_policy::NULLIFY,
                 std::format("Invalid error policy `NULLIFY` for operator `{}`. Only operators "
                             "that are fallible can use the NULLIFY error policy.",
                             op_info.name),
                 std::runtime_error);
  }

  if (op != opcode::RESCALE) {
    auto op_info        = get_op_info(op_, error_policy_);
    auto expected_arity = op_info.arg_types.size();
    auto actual_arity   = args_.size();
    CUDF_EXPECTS(actual_arity == expected_arity,
                 std::format("Invalid number of arguments for operator `{}`. Expected {}, Got {}.",
                             op_info.name,
                             expected_arity,
                             actual_arity),
                 std::runtime_error);
  } else {
    CUDF_EXPECTS(args_.size() == 1,
                 std::format("RESCALE operator expects exactly 1 argument. Got {}.", args_.size()));
    CUDF_EXPECTS(
      target_scale_.has_value(),
      std::format("Target scale must be provided for RESCALE operator and must be nullopt "
                  "for other operators."));
  }

  hash_ = compute_hash();
}

node::node(input_reference input)
  : reference_{input}, op_{opcode::GET_INPUT}  // NOLINT(modernize-use-default-member-init)
{
  hash_ = compute_hash();
}

node::node(ast::jit::udf udf,
           error_policy error_policy,
           std::vector<std::unique_ptr<node>> args,
           std::optional<int32_t> expression_id)
  : op_{opcode::UDF_CALL},
    error_policy_{error_policy},
    args_{std::move(args)},
    expression_id_{expression_id},
    udf_{std::move(udf)}
{
  hash_ = compute_hash();
}

node::node(repeated_reference reference)
  : op_{reference.first->op_},
    error_policy_{reference.first->error_policy_},
    hash_{reference.first->hash_},
    expression_id_{reference.first->expression_id_},
    udf_{reference.first->udf_},
    alias_{reference.first}
{
}

node::node(output_reference reference, std::unique_ptr<node> arg)
  : reference_{reference}, op_{opcode::SET_OUTPUT}
{
  args_.emplace_back(std::move(arg));
  hash_ = compute_hash();
}

node::node(output_reference reference, node arg)
  : node{reference, std::make_unique<node>(std::move(arg))}
{
  hash_ = compute_hash();
}

size_t node::hash() const { return hash_; }

bool node::is_equivalent(node const& other) const
{
  // A node that aliases another, such as a repeated reference to an AST call, has its value.
  if (alias_ != nullptr) { return alias_->is_equivalent(other); }
  if (other.alias_ != nullptr) { return is_equivalent(*other.alias_); }
  if (this == &other) { return true; }
  if (udf_.has_value() || other.udf_.has_value()) {
    // Calls of impure functions never merge.
    if (!udf_.has_value() || !other.udf_.has_value() || !udf_->is_pure || *udf_ != *other.udf_) {
      return false;
    }
  }
  return hash_ == other.hash_ && op_ == other.op_ && target_scale_ == other.target_scale_ &&
         error_policy_ == other.error_policy_ && reference_ == other.reference_ &&
         std::ranges::equal(args_, other.args_, [](auto const& lhs, auto const& rhs) {
           return lhs->is_equivalent(*rhs);
         });
}

std::string_view node::get_id() const { return id_; }

data_type node::get_type() const { return type_; }

std::optional<int32_t> node::get_target_scale() const { return target_scale_; }

opcode node::get_opcode() const { return op_; }

std::span<std::unique_ptr<node> const> node::get_args() const { return args_; }

std::optional<ast::jit::udf> node::get_udf() const { return udf_; }

bool node::is_null_aware() const
{
  if (alias_ != nullptr) { return alias_->is_null_aware(); }
  if (op_ == opcode::GET_INPUT) { return false; }

  // A NULLIFY call emits nulls for failing rows, so like an always-nullable operator it needs the
  // nullable form of the generated code.
  if (op_ == opcode::UDF_CALL) {
    return udf_->is_null_aware == null_aware::YES || error_policy_ == cudf::error_policy::NULLIFY ||
           std::ranges::any_of(args_, &node::is_null_aware);
  }

  // to emit nulls for always-nullable operators, we  need to mark them as null-aware
  auto op_info = get_op_info(op_, error_policy_);

  if (op_info.null_policy == null_output::ALWAYS_NULLABLE) { return true; }

  if (op_info.is_null_dependent) { return true; }

  CUDF_EXPECTS(!args_.empty(),
               "Unexpectedly found an operator node with no arguments. All operator nodes should "
               "have at least one argument.",
               std::runtime_error);

  return std::ranges::any_of(args_, &node::is_null_aware);
}

bool node::is_always_valid() const
{
  if (alias_ != nullptr) { return alias_->is_always_valid(); }
  if (op_ == opcode::GET_INPUT) { return false; }

  if (op_ == opcode::UDF_CALL) {
    if (udf_->is_null_aware == null_aware::YES || error_policy_ == cudf::error_policy::NULLIFY) {
      return false;
    }
    return std::ranges::all_of(args_, &node::is_always_valid);
  }

  auto null_policy = get_op_info(op_, error_policy_).null_policy;

  switch (null_policy) {
    case null_output::ALWAYS_NULLABLE: {
      return false;
    }
    case null_output::ALWAYS_VALID: {
      return true;
    }
    case null_output::PROPAGATE:
    default: break;
  }

  CUDF_EXPECTS(!args_.empty(),
               "Unexpectedly found an operator node with no arguments. All operator nodes should "
               "have at least one argument.",
               std::runtime_error);

  return std::ranges::all_of(args_, &node::is_always_valid);
}

std::string to_cuda_type(cudf::data_type type, bool nullable)
{
  auto name = type_to_name(type);
  return nullable ? std::format("cuda::std::optional<{}>", name) : name;
}

void node::instantiate(instance_context& ctx)
{
  for (auto& arg : args_) {
    arg->instantiate(ctx);
  }

  // check if an equivalent node has already been instantiated in this context. If so, alias the
  // node.
  if (auto equivalent = ctx.find_equivalent(*this)) {
    id_              = equivalent->id_;
    type_            = equivalent->type_;
    scale_reference_ = equivalent->scale_reference_;
    alias_           = equivalent;
    return;
  }

  id_ = ctx.make_tmp_id();

  switch (op_) {
    case opcode::GET_INPUT: {
      type_ = ctx.get_input_vars()[std::get<input_reference>(reference_).index].type;
    } break;
    case opcode::SET_OUTPUT: {
      type_ = args_[0]->get_type();
    } break;
    case opcode::UDF_CALL: {
      CUDF_EXPECTS(args_.size() == udf_->input_types.size(),
                   "UDF argument count does not match its declaration",
                   std::invalid_argument);
      for (size_t i = 0; i < args_.size(); ++i) {
        CUDF_EXPECTS(args_[i]->get_type() == udf_->input_types[i],
                     "UDF argument type does not match its declaration",
                     std::invalid_argument);
      }
      type_ = udf_->output_type;
    } break;
    default: {
      std::vector<data_type> arg_types;
      for (auto& arg : args_) {
        arg_types.emplace_back(arg->get_type());
      }

      if (op_ == opcode::RESCALE) {
        scale_reference_ = input_reference{ctx.add_input(cudf::numeric_scalar<int32_t>{
          target_scale_.value_or(0), true, ctx.get_stream(), ctx.get_mr()})};
        arg_types.emplace_back(cudf::type_id::INT32);
      }

      type_ = get_return_type(op_, arg_types, target_scale_);
    } break;
  }

  // add this node to the context's CSE map so that future equivalent nodes can reuse it.
  ctx.add_cse_node(*this);
}

void node::emit_code(instance_context& instance, target_info const& info, code_sink& sink)
{
  for (auto& arg : args_) {
    arg->emit_code(instance, info, sink);
  }

  if (alias_ != nullptr) {
    CUDF_EXPECTS(alias_->emitted_,
                 "Alias node has not been emitted yet. This should never happen.",
                 std::runtime_error);
    return;
  }

  switch (info.id) {
    case target::CUDA: {
      auto type = to_cuda_type(type_, instance.has_nulls());

      auto emit_call = [&](std::string const& call, bool is_fallible) {
        if (is_fallible && error_policy_ != cudf::error_policy::NULLIFY) {
          CUDF_EXPECTS(
            instance.error_operator_map_.size() < evaluation_status::max_error_map_entries,
            "Too many fallible operators in one row program",
            std::invalid_argument);
          auto const operator_id = instance.error_operator_map_.size();
          instance.error_operator_map_.push_back(udf_.has_value()
                                                   ? error_operator{udf_->symbol, expression_id_}
                                                   : error_operator{op_, expression_id_});
          sink.emit(std::format(
            "CUDF_ROW_IR_PROPAGATE_ERROR({}, {}, {}, {});\n", type, id_, operator_id, call));
        } else {
          sink.emit(std::format("{} {} = {};\n", type, id_, call));
        }
      };

      switch (op_) {
        case opcode::GET_INPUT: {
          sink.emit(std::format(
            R"***({} {} = {};
)***",
            type,
            id_,
            instance.get_input_vars()[std::get<input_reference>(reference_).index].id));
        } break;

        case opcode::SET_OUTPUT: {
          sink.emit(std::format(
            R"***({} {} = {};
*{} = {};
)***",
            type,
            id_,
            args_[0]->get_id(),
            instance.get_output_vars()[std::get<output_reference>(reference_).index].id,
            id_));
        } break;

        case opcode::UDF_CALL: {
          emit_call(std::format("cudf::detail::row_ir::invoke_udf<{}, {}, {}, &::{}, {}>({})",
                                instance.has_nulls(),
                                udf_->is_null_aware == null_aware::YES,
                                error_policy_ == cudf::error_policy::NULLIFY
                                  ? "cudf::error_policy::NULLIFY"
                                  : "cudf::error_policy::PROPAGATE",
                                udf_->symbol,
                                to_cuda_type(udf_->output_type, false),
                                cudf::detail::string_join(
                                  args_, [](auto const& arg) { return arg->get_id(); }, ", ")),
                    true);
        } break;

        default: {
          auto op_info = get_op_info(op_, error_policy_);
          auto args_str =
            cudf::detail::string_join(args_, [](auto const& arg) { return arg->get_id(); }, ", ");
          if (op_ == opcode::RESCALE) {
            args_str =
              std::format("{}, {}", args_str, instance.get_input_vars()[scale_reference_.index].id);
          }
          emit_call(
            std::format("cudf::detail::row_ir::evaluate<cudf::detail::row_ir::opcode::{}, {}>({})",
                        op_info.name,
                        error_policy_ == cudf::error_policy::NULLIFY
                          ? "cudf::error_policy::NULLIFY"
                          : "cudf::error_policy::PROPAGATE",
                        args_str),
            op_info.is_fallible);
        }
      }
      break;
    }

    default:
      CUDF_FAIL(std::format("Unsupported target: {}", static_cast<int>(info.id)),
                std::invalid_argument);
  }

  emitted_ = true;
}

std::unique_ptr<row_ir::node> ast_converter::add_ir_node(ast::literal const& expr)
{
  auto id = expr.is_scalar_column_view() ? instance_.add_input(expr.get_scalar_column_view())
                                         : instance_.add_input(expr.get_scalar());
  return std::make_unique<row_ir::node>(input_reference{id});
}

std::unique_ptr<row_ir::node> ast_converter::add_ir_node(ast::column_reference const& expr)
{
  CUDF_EXPECTS(!aggregate_result_,
               "Row-valued expressions require row evaluation, not aggregate evaluation",
               std::invalid_argument);
  // resolve the table for a column input spec, preferring left_table/right_table for join cases,
  // falling back to args.table for the single-table case.
  auto resolve = [&](ast::table_reference ref) {
    CUDF_EXPECTS(ref == ast::table_reference::LEFT || ref == ast::table_reference::RIGHT,
                 "Invalid table reference in column expression",
                 std::invalid_argument);
    return ref == ast::table_reference::LEFT ? left_table_ : right_table_;
  };

  auto table = resolve(expr.get_table_source());
  auto id    = instance_.add_input(
    column_input{.column       = table.column(expr.get_column_index()),
                    .table_source = (expr.get_table_source() == ast::table_reference::LEFT ? 0 : 1),
                    .column_index = static_cast<int32_t>(expr.get_column_index())});
  return std::make_unique<row_ir::node>(input_reference{id});
}

std::unique_ptr<row_ir::node> ast_converter::add_ir_node(ast::operation const& expr)
{
  std::vector<std::unique_ptr<row_ir::node>> args;
  for (auto& operand : expr.get_operands()) {
    args.emplace_back(operand.get().accept(*this));
  }
  return std::make_unique<row_ir::node>(as_opcode(expr.get_operator()),
                                        expr.get_target_scale(),
                                        error_policy::PROPAGATE,
                                        std::move(args),
                                        expr.get_expression_id());
}

std::unique_ptr<row_ir::node> ast_converter::add_ir_node(ast::detail::predicate const& expr)
{
  return std::make_unique<row_ir::node>(row_ir::opcode::PREDICATE,
                                        std::nullopt,
                                        error_policy::PROPAGATE,
                                        expr.get_operand().accept(*this));
}

std::unique_ptr<row_ir::node> ast_converter::add_ir_node(ast::jit::detail::operation const& expr)
{
  std::vector<std::unique_ptr<row_ir::node>> args;
  for (auto& arg : expr.get_arguments()) {
    args.emplace_back(arg.get().accept(*this));
  }
  return std::make_unique<row_ir::node>(expr.get_opcode(),
                                        expr.get_target_scale(),
                                        expr.get_error_policy(),
                                        std::move(args),
                                        expr.get_expression_id());
}

std::unique_ptr<row_ir::node> ast_converter::add_ir_node(ast::jit::detail::udf_call const& expr)
{
  // A call that the tree refers to more than once is evaluated once per row, so its references
  // agree even when the function is impure. A later reference becomes a node that merges with the
  // first one, without converting the arguments again.
  if (auto first = calls_.find(&expr); first != calls_.end()) {
    return std::make_unique<row_ir::node>(row_ir::repeated_reference{first->second});
  }
  std::vector<std::unique_ptr<row_ir::node>> args;
  for (auto& arg : expr.get_arguments()) {
    args.emplace_back(arg.get().accept(*this));
  }
  auto call = std::make_unique<row_ir::node>(
    expr.get_function(), expr.get_error_policy(), std::move(args), expr.get_expression_id());
  calls_.emplace(&expr, call.get());
  return call;
}

namespace {
using aggregate_kind = ast::jit::aggregation_kind;

std::unique_ptr<column> first_column(std::unique_ptr<table> result)
{
  return std::move(result->release().front());
}

// Generate declarations and forwarding calls only. Aggregation algorithms live in operators.
std::pair<std::string, std::vector<data_type>> aggregate_callbacks(
  aggregate_kind kind,
  ast::jit::aggregation_options options,
  std::span<data_type const> inputs,
  data_type output)
{
  auto type = to_cuda_type(output, false);
  std::vector<data_type> states{output};
  auto operation = [&]() -> std::string {
    switch (kind) {
      case aggregate_kind::SUM: return std::format("sum<{}>", type);
      case aggregate_kind::BIT_AND: return std::format("bit_and<{}>", type);
      case aggregate_kind::BIT_OR: return std::format("bit_or<{}>", type);
      case aggregate_kind::BIT_XOR: return std::format("bit_xor<{}>", type);
      case aggregate_kind::COUNT:
        return std::format("count<{}>", options.null_handling == null_policy::INCLUDE);
      case aggregate_kind::ALL: return "logical<true>";
      case aggregate_kind::ANY: return "logical<false>";
      case aggregate_kind::MIN: return std::format("extremum<true, {}>", type);
      case aggregate_kind::MAX: return std::format("extremum<false, {}>", type);
      case aggregate_kind::MEAN:
        states.push_back(data_type{type_id::INT32});
        return std::format("mean<{}>", type);
      case aggregate_kind::COVARIANCE:
      case aggregate_kind::CORRELATION:
        states = {data_type{type_id::FLOAT64},
                  data_type{type_id::FLOAT64},
                  data_type{type_id::FLOAT64},
                  data_type{type_id::FLOAT64},
                  data_type{type_id::FLOAT64},
                  data_type{type_id::INT32}};
        return std::format("covariance<{}, {}>",
                           kind == aggregate_kind::CORRELATION ? 1 : options.ddof,
                           kind == aggregate_kind::CORRELATION);
      case aggregate_kind::M2:
      case aggregate_kind::VARIANCE:
      case aggregate_kind::STDDEV:
        states = {
          data_type{type_id::FLOAT64}, data_type{type_id::FLOAT64}, data_type{type_id::INT32}};
        return kind == aggregate_kind::M2
                 ? "m2"
                 : std::format("variance<{}, {}>", options.ddof, kind == aggregate_kind::STDDEV);
      default: CUDF_FAIL("Aggregate requires a native cuDF invocation", std::invalid_argument);
    }
  }();
  std::vector<std::string> pointers, values, pointer_args, value_args;
  for (size_t i = 0; i < states.size(); ++i) {
    auto t = to_cuda_type(states[i], true);
    pointers.push_back(std::format("{}* s{}", t, i));
    values.push_back(std::format("{} v{}", t, i));
    pointer_args.push_back(std::format("*s{}", i));
    value_args.push_back(std::format("v{}", i));
  }
  auto join = [](auto const& list) {
    return detail::string_join(list, [](auto const& s) { return s; }, ", ");
  };
  auto p = join(pointers), v = join(values), pa = join(pointer_args), va = join(value_args);
  std::vector<std::string> declarations, arguments;
  for (size_t i = 0; i < inputs.size(); ++i) {
    declarations.push_back(std::format("{} input_{}", to_cuda_type(inputs[i], true), i));
    arguments.push_back(std::format("input_{}", i));
  }
  auto source = std::format(R"CUDA(
#include <cudf/detail/operators/aggregations/aggregation.cuh>
#include <cudf/detail/row_ir/aggregation.cuh>
using operation = cudf::detail::ops::aggregations::{0};
using adapter = cudf::detail::row_ir::aggregation_adapter<operation>;
CUDF_ROW_IR_AGGREGATION_CALLBACK(row_ir_init, ({1}), ({3}), operation::init())
CUDF_ROW_IR_AGGREGATION_CALLBACK(row_ir_update, ({1}, {5}), ({3}),
  adapter::update<{8}>(cuda::std::make_tuple({3}), {7}))
CUDF_ROW_IR_AGGREGATION_CALLBACK(row_ir_merge, ({1}, {2}), ({3}),
  adapter::merge(cuda::std::make_tuple({3}), cuda::std::make_tuple({4})))
CUDF_ROW_IR_AGGREGATION_CALLBACK(row_ir_finalize, ({6}* out, {2}), (*out),
  adapter::finalize(cuda::std::make_tuple({4})))
)CUDA",
                            operation,
                            p,
                            v,
                            pa,
                            va,
                            join(declarations),
                            to_cuda_type(output, true),
                            join(arguments),
                            kind == aggregate_kind::COUNT);
  return {std::move(source), std::move(states)};
}

data_type aggregate_type(aggregate_kind kind, data_type input)
{
  switch (kind) {
    case aggregate_kind::COUNT:
    case aggregate_kind::COUNT_DISTINCT: return data_type{type_id::INT32};
    case aggregate_kind::APPROX_COUNT_DISTINCT: return data_type{type_id::INT64};
    case aggregate_kind::MURMURHASH: return data_type{type_id::UINT32};
    case aggregate_kind::XXHASH: return data_type{type_id::UINT64};
    case aggregate_kind::BIT_AND:
    case aggregate_kind::BIT_OR:
    case aggregate_kind::BIT_XOR:
      CUDF_EXPECTS(
        is_integral(input), "Bitwise aggregates require integer inputs", std::invalid_argument);
      return input;
    case aggregate_kind::MIN_BY:
    case aggregate_kind::MAX_BY: return input;
    case aggregate_kind::COVARIANCE:
    case aggregate_kind::CORRELATION:
      CUDF_EXPECTS(is_numeric(input) || is_fixed_point(input),
                   "Statistical aggregates require numeric inputs",
                   std::invalid_argument);
      return data_type{type_id::FLOAT64};
    default: break;
  }
  auto native = [&] {
    switch (kind) {
      case aggregate_kind::ALL: return aggregation::ALL;
      case aggregate_kind::ANY: return aggregation::ANY;
      case aggregate_kind::M2: return aggregation::M2;
      case aggregate_kind::VARIANCE: return aggregation::VARIANCE;
      case aggregate_kind::STDDEV: return aggregation::STD;
      case aggregate_kind::MAX: return aggregation::MAX;
      case aggregate_kind::MEAN: return aggregation::MEAN;
      case aggregate_kind::MIN: return aggregation::MIN;
      case aggregate_kind::SUM: return aggregation::SUM;
      default: CUDF_FAIL("Invalid built-in aggregate", std::invalid_argument);
    }
  }();
  if (kind == aggregate_kind::ALL || kind == aggregate_kind::ANY) {
    CUDF_EXPECTS(
      is_numeric(input), "Logical aggregates require numeric inputs", std::invalid_argument);
  }
  if (kind == aggregate_kind::M2 || kind == aggregate_kind::VARIANCE ||
      kind == aggregate_kind::STDDEV) {
    CUDF_EXPECTS(is_numeric(input) || is_fixed_point(input),
                 "Statistical aggregates require numeric inputs",
                 std::invalid_argument);
  }
  auto result = detail::target_type(input, native);
  CUDF_EXPECTS(result.id() != type_id::EMPTY && detail::is_valid_aggregation(input, native),
               "Unsupported aggregate input type",
               std::invalid_argument);
  return result;
}

std::unique_ptr<column> native_aggregate(aggregate_kind kind,
                                         ast::jit::aggregation_options options,
                                         column_view input,
                                         data_type output,
                                         cuda::stream_ref stream,
                                         memory_resources mr)
{
  if (kind == aggregate_kind::APPROX_COUNT_DISTINCT) {
    cudf::approx_distinct_count sketch{table_view{},
                                       options.precision,
                                       options.null_handling,
                                       nan_policy::NAN_IS_VALID,
                                       stream,
                                       mr.get_temporary_mr()};
    sketch.add(table_view{{input}}, stream, mr.as_temporary());
    auto count = static_cast<int64_t>(sketch.estimate(stream));
    return make_column_from_scalar(
      numeric_scalar<int64_t>{count, true, stream, mr.as_temporary()}, 1, stream, mr);
  }
  if (kind == aggregate_kind::COUNT_DISTINCT) {
    auto count = cudf::distinct_count(
      input, options.null_handling, nan_policy::NAN_IS_VALID, stream, mr.as_temporary());
    return make_column_from_scalar(
      numeric_scalar<size_type>{count, true, stream, mr.as_temporary()}, 1, stream, mr);
  }
  std::unique_ptr<column> hashes;
  bool hash = kind == aggregate_kind::MURMURHASH || kind == aggregate_kind::XXHASH;
  if (hash) {
    // EXCLUDE removes null rows before hashing. INCLUDE hashes each null row as cuDF does.
    std::unique_ptr<table> valid;
    if (options.null_handling == null_policy::EXCLUDE) {
      std::vector<size_type> keys{0};
      valid = drop_nulls(table_view{{input}}, keys, 1, stream, mr.as_temporary());
      input = valid->view().column(0);
    }
    hashes =
      kind == aggregate_kind::MURMURHASH
        ? hashing::murmurhash3_x86_32(
            table_view{{input}}, static_cast<uint32_t>(options.seed), stream, mr.as_temporary())
        : hashing::xxhash_64(table_view{{input}}, options.seed, stream, mr.as_temporary());
    input = hashes->view();
    if (input.size() == 0) {
      std::unique_ptr<scalar> zero;
      if (output.id() == type_id::UINT32)
        zero = std::make_unique<numeric_scalar<uint32_t>>(0, true, stream, mr.as_temporary());
      else
        zero = std::make_unique<numeric_scalar<uint64_t>>(0, true, stream, mr.as_temporary());
      return make_column_from_scalar(*zero, 1, stream, mr);
    }
  }
  std::unique_ptr<column> widened;
  std::unique_ptr<reduce_aggregation> operation;
  if (hash) {
    operation = make_sum_aggregation<reduce_aggregation>();
  } else {
    if (input.type() != output) {
      widened = cudf::cast(input, output, stream, mr.as_temporary());
      input   = widened->view();
    }
    auto checked  = cudf::reduce(input,
                                *make_sum_overflow_aggregation<reduce_aggregation>(),
                                data_type{type_id::STRUCT},
                                stream,
                                mr.as_temporary());
    auto fields   = static_cast<struct_scalar const&>(*checked).view();
    auto overflow = get_element(fields.column(1), 0, stream, mr.as_temporary());
    bool failed   = static_cast<numeric_scalar<bool> const&>(*overflow).value(stream);
    CUDF_EXPECTS(!failed || options.overflow != ast::jit::overflow_policy::ERROR,
                 "SUM aggregation overflow",
                 std::overflow_error);
    auto result = std::make_unique<column>(fields.column(0), stream, mr);
    if (failed) result->set_null_mask(create_null_mask(1, mask_state::ALL_NULL, stream, mr), 1);
    return result;
  }
  auto result = cudf::reduce(input, *operation, output, stream, mr.as_temporary());
  return make_column_from_scalar(*result, 1, stream, mr);
}
std::unique_ptr<column> native_extremum_by(aggregate_kind kind,
                                           column_view values,
                                           column_view order,
                                           cuda::stream_ref stream,
                                           memory_resources mr)
{
  auto operation = kind == aggregate_kind::MIN_BY ? make_argmin_aggregation<reduce_aggregation>()
                                                  : make_argmax_aggregation<reduce_aggregation>();
  auto position =
    cudf::reduce(order, *operation, data_type{type_to_id<size_type>()}, stream, mr.as_temporary());
  if (!position->is_valid(stream)) {
    auto empty = make_empty_scalar_like(values, stream, mr.as_temporary());
    return make_column_from_scalar(*empty, 1, stream, mr);
  }
  auto index = make_column_from_scalar(*position, 1, stream, mr.as_temporary());
  return first_column(
    gather(table_view{{values}}, index->view(), out_of_bounds_policy::DONT_CHECK, stream, mr));
}

void validate_offsets(std::optional<device_span<size_type const>> offsets,
                      size_type rows,
                      cuda::stream_ref stream)
{
  if (!offsets) return;
  CUDF_EXPECTS(!offsets->empty(), "Offsets require at least one entry", std::invalid_argument);
  auto bounds = detail::make_host_vector(*offsets, stream);
  CUDF_EXPECTS(bounds.front() >= 0 && bounds.back() <= rows && std::ranges::is_sorted(bounds),
               "Invalid aggregate offsets",
               std::invalid_argument);
}
}  // namespace

std::unique_ptr<table> ast_converter::materialize(
  std::span<std::reference_wrapper<ast::expression const> const> expressions, bool aggregate_result)
{
  if (expressions.empty()) return std::make_unique<table>();
  ast_converter converter{stream_, mr_, left_table_, right_table_};
  converter.materialized_     = materialized_;
  converter.fragments_        = fragments_;
  converter.offsets_          = offsets_;
  converter.aggregate_result_ = aggregate_result;
  auto args = converter.make_transform_args(target::CUDA, expressions, "row_ir_projection");
  return row_ir::transform(std::move(args), stream_, mr_);
}

std::unique_ptr<node> ast_converter::materialized_input(ast::expression const& expression,
                                                        std::shared_ptr<column> result,
                                                        bool aggregate)
{
  materialized_->insert_or_assign(&expression, result);
  int32_t id;
  if (aggregate && !offsets_) {
    id = instance_.add_input(scalar_column_view{result->view()});
  } else if (aggregate && !aggregate_result_) {
    // Map a segment result back to each original row. Rows outside the offsets remain null.
    auto rows = sequence(left_table_.num_rows(),
                         numeric_scalar<size_type>{0, true, stream_, mr_.as_temporary()},
                         stream_,
                         mr_.as_temporary());
    auto n    = static_cast<size_type>(offsets_->size() - 1);
    column_view left{data_type{type_id::INT32}, n, offsets_->data(), nullptr, 0};
    column_view right{data_type{type_id::INT32}, n, offsets_->data() + 1, nullptr, 0};
    auto labels = label_bins(
      rows->view(), left, inclusive::YES, right, inclusive::NO, stream_, mr_.as_temporary());
    auto map      = replace_nulls(labels->view(),
                             numeric_scalar<size_type>{n, true, stream_, mr_.as_temporary()},
                             stream_,
                             mr_.as_temporary());
    auto expanded = first_column(gather(
      table_view{{result->view()}}, map->view(), out_of_bounds_policy::NULLIFY, stream_, mr_));
    auto owner    = std::shared_ptr<column>{std::move(expanded)};
    // The original AST node owns its group result; retain the expanded view separately.
    broadcast_columns_.push_back(owner);
    id = instance_.add_input(owner->view());
  } else {
    id = instance_.add_input(result->view());
  }
  return std::make_unique<node>(input_reference{id});
}

std::unique_ptr<node> ast_converter::add_ir_node(ast::jit::detail::host_call const& expression)
{
  CUDF_EXPECTS(materialized_ != nullptr,
               "Host and aggregate expressions require immediate Row IR evaluation",
               std::invalid_argument);
  if (auto found = materialized_->find(&expression); found != materialized_->end()) {
    return materialized_input(expression, found->second, false);
  }
  auto arguments       = materialize(expression.arguments(), aggregate_result_);
  auto views           = arguments->view();
  auto const& function = expression.function();
  CUDF_EXPECTS(views.num_columns() == static_cast<size_type>(function.input_types.size()),
               "Host UDF arity mismatch",
               std::invalid_argument);
  for (size_t i = 0; i < function.input_types.size(); ++i) {
    CUDF_EXPECTS(views.column(i).type() == function.input_types[i],
                 "Host UDF argument type mismatch",
                 std::invalid_argument);
  }
  auto result =
    function.function(std::vector<column_view>{views.begin(), views.end()}, stream_, mr_);
  auto rows = aggregate_result_ ? static_cast<size_type>(offsets_ ? offsets_->size() - 1 : 1)
                                : left_table_.num_rows();
  CUDF_EXPECTS(result && result->type() == function.output_type && result->size() == rows,
               "Host UDF returned an incompatible column",
               std::invalid_argument);
  return materialized_input(expression, std::shared_ptr<column>{std::move(result)}, false);
}

std::unique_ptr<node> ast_converter::add_ir_node(ast::jit::aggregation_expression const& expression)
{
  CUDF_EXPECTS(materialized_ != nullptr,
               "Host and aggregate expressions require immediate Row IR evaluation",
               std::invalid_argument);
  if (auto found = materialized_->find(&expression); found != materialized_->end()) {
    return materialized_input(expression, found->second, true);
  }
  ast_converter arguments_converter{stream_, mr_, left_table_, right_table_};
  arguments_converter.fragments_    = fragments_;
  arguments_converter.materialized_ = materialized_;
  std::unique_ptr<table> filtered;
  std::optional<cuda::device_buffer<size_type>> filtered_offsets;
  auto offsets = offsets_;
  if (auto predicate = expression.predicate()) {
    std::array<std::reference_wrapper<ast::expression const>, 1> predicates{*predicate};
    auto selection = materialize(predicates, false);
    CUDF_EXPECTS(selection->view().column(0).type().id() == type_id::BOOL8,
                 "Aggregate predicate must be BOOL8",
                 std::invalid_argument);
    auto bounds = offsets_ ? detail::make_host_vector(*offsets_, stream_)
                           : detail::make_host_vector<size_type>(2, stream_);
    if (!offsets_) {
      bounds[0] = 0;
      bounds[1] = left_table_.num_rows();
    }
    std::vector<std::unique_ptr<table>> parts;
    std::vector<table_view> views;
    std::vector<size_type> new_offsets{0};
    for (size_t i = 1; i < bounds.size(); ++i) {
      std::array<size_type, 2> range{bounds[i - 1], bounds[i]};
      auto input = slice(left_table_, range, stream_).front();
      auto mask  = slice(selection->view().column(0), range, stream_).front();
      parts.push_back(apply_retention_mask(input, mask, stream_, mr_.as_temporary()));
      views.push_back(parts.back()->view());
      new_offsets.push_back(new_offsets.back() + views.back().num_rows());
    }
    filtered =
      views.empty() ? empty_like(left_table_) : concatenate(views, stream_, mr_.as_temporary());
    if (offsets_) {
      filtered_offsets.emplace(
        detail::make_device_buffer(new_offsets, stream_, mr_.as_temporary()));
      offsets = device_span<size_type const>{filtered_offsets->data(), filtered_offsets->size()};
    }
    arguments_converter.left_table_ = filtered->view();
    // Materializations on the filtered table have a different row domain.
    arguments_converter.materialized_ = std::make_shared<materializations>();
  }
  std::vector<std::reference_wrapper<ast::expression const>> expressions(expression.arguments());
  expressions.insert(
    expressions.end(), expression.filter_arguments().begin(), expression.filter_arguments().end());
  std::unique_ptr<table> arguments = expressions.empty()
                                       ? std::make_unique<table>()
                                       : arguments_converter.materialize(expressions, false);
  auto argument_views              = arguments->view();
  std::vector<column_view> values(argument_views.begin(), argument_views.end());
  auto rows          = arguments_converter.left_table_.num_rows();
  auto num_arguments = expression.arguments().size();
  std::unique_ptr<column> result;
  if (auto host = expression.host_function()) {
    CUDF_EXPECTS(
      std::ranges::equal(values, host->input_types, {}, &column_view::type, std::identity{}),
      "Host UDAF argument types differ from its declaration",
      std::invalid_argument);
    std::optional<cuda::device_buffer<size_type>> scalar_offsets;
    if (!offsets) {
      scalar_offsets.emplace(
        detail::make_device_buffer(std::vector<size_type>{0, rows}, stream_, mr_.as_temporary()));
      offsets = device_span<size_type const>{scalar_offsets->data(), scalar_offsets->size()};
    }
    result = host->function(values, *offsets, stream_, mr_);
    CUDF_EXPECTS(result && result->type() == host->output_type &&
                   result->size() == static_cast<size_type>(offsets->size() - 1),
                 "Host UDAF returned an incompatible column",
                 std::invalid_argument);
  } else if (auto device = expression.device_function()) {
    for (size_t i = 0; i < num_arguments; ++i)
      CUDF_EXPECTS(values[i].type() == device->input_types[i],
                   "Device UDAF input type mismatch",
                   std::invalid_argument);
    for (size_t i = 0; i < device->filter_input_types.size(); ++i)
      CUDF_EXPECTS(values[num_arguments + i].type() == device->filter_input_types[i],
                   "Device UDAF filter input type mismatch",
                   std::invalid_argument);
    std::vector<reduce_input> inputs, filters;
    for (size_t i = 0; i < values.size(); ++i)
      (i < num_arguments ? inputs : filters).push_back(values[i]);
    std::vector<lto_fragment> modules(fragments_.begin(), fragments_.end());
    modules.insert(modules.end(), device->fragments.begin(), device->fragments.end());
    reduce_udf udf{modules,
                   device->initialize,
                   device->update,
                   device->merge,
                   device->finalize,
                   device->filter,
                   device->is_null_aware};
    std::array<data_type, 1> outputs{device->output_type};
    result = first_column(
      offsets ? cudf::segmented_reduce(udf,
                                       inputs,
                                       *offsets,
                                       device->state_types,
                                       outputs,
                                       std::nullopt,
                                       filters,
                                       stream_,
                                       mr_)
              : cudf::reduce(udf, inputs, device->state_types, outputs, filters, stream_, mr_));
  } else {
    auto kind   = expression.kind();
    bool binary = kind == aggregate_kind::COVARIANCE || kind == aggregate_kind::CORRELATION ||
                  kind == aggregate_kind::MIN_BY || kind == aggregate_kind::MAX_BY;
    CUDF_EXPECTS(
      kind == aggregate_kind::COUNT ? num_arguments <= 1 : num_arguments == (binary ? 2 : 1),
      "Invalid aggregate arity",
      std::invalid_argument);
    if (num_arguments == 0) {
      auto bounds = offsets ? detail::make_host_vector(*offsets, stream_)
                            : detail::make_host_vector<size_type>(2, stream_);
      if (!offsets) {
        bounds[0] = 0;
        bounds[1] = rows;
      }
      std::vector<size_type> counts;
      for (size_t i = 1; i < bounds.size(); ++i)
        counts.push_back(bounds[i] - bounds[i - 1]);
      auto data = detail::make_device_buffer(counts, stream_, mr_);
      result    = std::make_unique<column>(data_type{type_id::INT32},
                                        counts.size(),
                                        std::move(data),
                                        create_null_mask(0, mask_state::UNALLOCATED, stream_, mr_),
                                        0);
    } else {
      auto input       = values.front();
      auto output      = aggregate_type(kind, input.type());
      bool checked_sum = kind == aggregate_kind::SUM &&
                         expression.options().overflow != ast::jit::overflow_policy::WRAP;
      if (checked_sum) {
        CUDF_EXPECTS((is_integral(output) && is_signed(output)) || is_fixed_point(output),
                     "Checked SUM requires a signed integer or decimal result",
                     std::invalid_argument);
      }
      if (binary) {
        bool ordered = kind == aggregate_kind::MIN_BY || kind == aggregate_kind::MAX_BY;
        CUDF_EXPECTS(
          ordered ? detail::is_valid_aggregation(
                      values[1].type(),
                      kind == aggregate_kind::MIN_BY ? aggregation::ARGMIN : aggregation::ARGMAX)
                  : is_numeric(values[1].type()) || is_fixed_point(values[1].type()),
          "Unsupported second aggregate argument type",
          std::invalid_argument);
      }
      bool spill = kind == aggregate_kind::COUNT_DISTINCT ||
                   kind == aggregate_kind::APPROX_COUNT_DISTINCT || checked_sum ||
                   kind == aggregate_kind::MURMURHASH || kind == aggregate_kind::XXHASH;
      if (kind == aggregate_kind::MIN_BY || kind == aggregate_kind::MAX_BY) {
        if (!offsets) {
          result = native_extremum_by(kind, input, values[1], stream_, mr_);
        } else {
          auto bounds = detail::make_host_vector(*offsets, stream_);
          std::vector<std::unique_ptr<column>> parts;
          std::vector<column_view> views;
          for (size_t i = 1; i < bounds.size(); ++i) {
            std::array<size_type, 2> range{bounds[i - 1], bounds[i]};
            parts.push_back(native_extremum_by(kind,
                                               slice(input, range, stream_).front(),
                                               slice(values[1], range, stream_).front(),
                                               stream_,
                                               mr_));
            views.push_back(parts.back()->view());
          }
          result = views.empty() ? empty_like(input) : concatenate(views, stream_, mr_);
        }
      } else if (spill) {
        if (!offsets) {
          result = native_aggregate(kind, expression.options(), input, output, stream_, mr_);
        } else if (kind == aggregate_kind::COUNT_DISTINCT) {
          if (offsets->size() == 1) {
            result = make_empty_column(output);
          } else {
            column_view boundaries{data_type{type_id::INT32},
                                   static_cast<size_type>(offsets->size()),
                                   offsets->data(),
                                   nullptr,
                                   0};
            // Native segmented NUNIQUE counts adjacent runs; sort within each segment first.
            auto sorted = segmented_sort_by_key(table_view{{input}},
                                                table_view{{input}},
                                                boundaries,
                                                {},
                                                {},
                                                stream_,
                                                mr_.as_temporary());
            auto counts =
              cudf::segmented_reduce(sorted->view().column(0),
                                     *offsets,
                                     *make_nunique_aggregation<segmented_reduce_aggregation>(
                                       expression.options().null_handling),
                                     output,
                                     expression.options().null_handling,
                                     stream_,
                                     mr_.as_temporary());
            result = replace_nulls(counts->view(),
                                   numeric_scalar<size_type>{0, true, stream_, mr_.as_temporary()},
                                   stream_,
                                   mr_);
          }
        } else {
          auto bounds = detail::make_host_vector(*offsets, stream_);
          std::vector<std::unique_ptr<column>> parts;
          std::vector<column_view> views;
          for (size_t i = 1; i < bounds.size(); ++i) {
            std::array<size_type, 2> range{bounds[i - 1], bounds[i]};
            parts.push_back(native_aggregate(kind,
                                             expression.options(),
                                             slice(input, range, stream_).front(),
                                             output,
                                             stream_,
                                             mr_));
            views.push_back(parts.back()->view());
          }
          result = views.empty()
                     ? empty_like(native_aggregate(kind,
                                                   expression.options(),
                                                   slice(input, {0, 0}, stream_).front(),
                                                   output,
                                                   stream_,
                                                   mr_)
                                    ->view())
                     : concatenate(views, stream_, mr_);
        }
      } else {
        std::vector<data_type> input_types;
        for (auto const& value : values)
          input_types.push_back(value.type());
        auto [source, states] =
          aggregate_callbacks(kind, expression.options(), input_types, output);
        auto fragment = compile_cuda_to_lto_ir(source.c_str());
        std::array<lto_fragment, 1> modules{fragment.view()};
        reduce_udf udf{modules,
                       "row_ir_init",
                       "row_ir_update",
                       "row_ir_merge",
                       "row_ir_finalize",
                       {},
                       null_aware::YES};
        std::vector<reduce_input> inputs(values.begin(), values.end());
        std::array<data_type, 1> outputs{output};
        result = first_column(
          offsets ? cudf::segmented_reduce(
                      udf, inputs, *offsets, states, outputs, std::nullopt, {}, stream_, mr_)
                  : cudf::reduce(udf, inputs, states, outputs, {}, stream_, mr_));
      }
    }
  }
  return materialized_input(expression, std::shared_ptr<column>{std::move(result)}, true);
}

std::unique_ptr<table> ast_converter::evaluate(
  std::span<std::reference_wrapper<ast::expression const> const> expressions,
  cudf::lto_fragments fragments,
  table_view table,
  std::optional<device_span<size_type const>> offsets,
  cuda::stream_ref stream,
  cudf::memory_resources mr)
{
  validate_offsets(offsets, table.num_rows(), stream);
  if (expressions.empty())
    return std::make_unique<cudf::table>(std::vector<std::unique_ptr<column>>{}, table.num_rows());
  ast_converter converter{stream, mr, table, {}};
  converter.materialized_ = std::make_shared<materializations>();
  converter.fragments_    = fragments;
  converter.offsets_      = offsets;
  return converter.materialize(expressions, false);
}

std::unique_ptr<table> ast_converter::aggregate(
  std::span<std::reference_wrapper<ast::expression const> const> expressions,
  cudf::lto_fragments fragments,
  table_view table,
  std::optional<device_span<size_type const>> offsets,
  cuda::stream_ref stream,
  cudf::memory_resources mr)
{
  validate_offsets(offsets, table.num_rows(), stream);
  ast_converter converter{stream, mr, table, {}};
  converter.materialized_     = std::make_shared<materializations>();
  converter.aggregate_result_ = true;
  converter.fragments_        = fragments;
  converter.offsets_          = offsets;
  std::vector<std::unique_ptr<column>> results;
  for (auto const& expression : expressions) {
    if (auto aggregate = dynamic_cast<ast::jit::aggregation_expression const*>(&expression.get())) {
      auto ir = aggregate->accept(converter);
      results.push_back(
        std::make_unique<column>(converter.materialized_->at(aggregate)->view(), stream, mr));
    } else {
      std::array<std::reference_wrapper<ast::expression const>, 1> root{expression};
      results.push_back(first_column(converter.materialize(root, true)));
    }
  }
  return std::make_unique<cudf::table>(std::move(results),
                                       static_cast<size_type>(offsets ? offsets->size() - 1 : 1));
}

namespace {

bool is_nullable(scalar_input const& in)
{
  if (auto* s = std::get_if<std::unique_ptr<column>>(&in)) {
    return (*s)->nullable();
  } else {
    return std::get<scalar_column_view>(in).nullable();
  }
}

bool is_nullable(column_input const& in) { return in.column.nullable(); }

void declare_udfs(std::string_view function_name,
                  std::span<std::unique_ptr<node> const> output_irs,
                  code_sink& sink)
{
  auto by_symbol = [](ast::jit::udf const& lhs, ast::jit::udf const& rhs) {
    return lhs.symbol < rhs.symbol;
  };
  std::set<ast::jit::udf, decltype(by_symbol)> udfs{by_symbol};
  auto collect_udfs = [&](auto const& self, node const& ir) -> void {
    for (auto const& arg : ir.get_args()) {
      self(self, *arg);
    }
    if (auto udf = ir.get_udf()) {
      CUDF_EXPECTS(udf->symbol != function_name,
                   "UDF symbol must differ from the generated function name",
                   std::invalid_argument);
      // Only one declaration is emitted for each symbol. Decimal scales may differ between calls,
      // since the declared device types do not carry them.
      auto const same_type      = [](data_type lhs, data_type rhs) { return lhs.id() == rhs.id(); };
      auto const [it, inserted] = udfs.insert(*udf);
      CUDF_EXPECTS(inserted || (same_type(it->output_type, udf->output_type) &&
                                std::ranges::equal(it->input_types, udf->input_types, same_type) &&
                                it->is_null_aware == udf->is_null_aware),
                   "Calls of one UDF symbol must use one signature",
                   std::invalid_argument);
    }
  };
  for (auto const& ir : output_irs) {
    collect_udfs(collect_udfs, *ir);
  }

  for (auto const& udf : udfs) {
    auto params =
      std::format("{}* out", to_cuda_type(udf.output_type, udf.is_null_aware == null_aware::YES));
    params +=
      cudf::detail::string_join(udf.input_types, [&, index = 0](data_type input_type) mutable {
        return std::format(
          ", {} in_{}", to_cuda_type(input_type, udf.is_null_aware == null_aware::YES), index++);
      });
    sink.emit(std::format("extern \"C\" __device__ cudf::errc {}({});\n", udf.symbol, params));
  }
}

}  // namespace

std::tuple<std::string, null_aware, std::vector<output_nullability>> ast_converter::generate_code(
  target target_id,
  std::span<std::reference_wrapper<ast::expression const> const> expressions,
  std::string_view function_name)
{
  CUDF_EXPECTS(!expressions.empty(), "At least one output expression is required");

  for (auto& expression : expressions) {
    auto output_id = instance_.add_output();
    output_irs_.emplace_back(
      std::make_unique<row_ir::node>(output_reference{output_id}, expression.get().accept(*this)));
  }

  bool has_nullable_inputs = std::ranges::any_of(instance_.inputs_, [&](auto& in) {
    return std::visit([](auto& c) { return is_nullable(c); }, in);
  });

  bool is_null_aware = std::ranges::any_of(output_irs_, &node::is_null_aware);

  std::vector<output_nullability> null_policies;
  std::ranges::transform(output_irs_, std::back_inserter(null_policies), [&](auto& ir) {
    auto may_evaluate_null = !ir->is_always_valid() && (has_nullable_inputs || ir->is_null_aware());
    return may_evaluate_null ? output_nullability::PRESERVE : output_nullability::ALL_VALID;
  });

  // In a multi-output UDF, if any input is nullable, we need to generate a null mask for each
  // output.
  // Instead of generating a single null mask or multiple null masks, we make the UDF
  // null-aware and let the UDF handle null propagation for each output.
  auto needs_per_output_nullmask = output_irs_.size() > 1 && has_nullable_inputs;
  auto generate_null_aware_udf   = is_null_aware || needs_per_output_nullmask;

  instance_.set_has_nulls(generate_null_aware_udf);

  // instantiate the IR nodes
  for (auto& ir : output_irs_) {
    ir->instantiate(instance_);
  }

  target_info target{target_id};

  CUDF_EXPECTS(
    target.id == target::CUDA, "Unsupported target for code generation", std::invalid_argument);

  auto output_decl = [&](auto i) {
    auto& var = instance_.output_vars_[i];
    auto& ir  = output_irs_[i];
    return std::format("{}* {}", to_cuda_type(ir->get_type(), instance_.has_nulls()), var.id);
  };

  auto input_decl = [&](auto i) {
    auto& var = instance_.input_vars_[i];
    return std::format("{} {}", to_cuda_type(var.type, instance_.has_nulls()), var.id);
  };

  std::vector<std::string> arg_decls;

  for (size_t i = 0; i < instance_.output_vars_.size(); ++i) {
    arg_decls.emplace_back(output_decl(i));
  }

  for (size_t i = 0; i < instance_.input_vars_.size(); ++i) {
    arg_decls.emplace_back(input_decl(i));
  }

  auto args_decl = [&] {
    if (arg_decls.empty()) {
      return std::string{};
    } else if (arg_decls.size() == 1) {
      return arg_decls[0];
    } else {
      return std::accumulate(
        arg_decls.begin() + 1, arg_decls.end(), arg_decls[0], [](auto const& a, auto const& b) {
          return std::format("{}, {}", a, b);
        });
    }
  }();

  code_sink sink;
  sink.emit("#include <jit/pch.cuh>\n#pragma nv_hdrstop\n");
  declare_udfs(function_name, output_irs_, sink);
  sink.emit(std::format(R"CUDA(extern "C" __device__ cudf::errc {0}({1})
{{
)CUDA",
                        function_name,
                        args_decl));
  for (auto& ir : output_irs_) {
    ir->emit_code(instance_, target, sink);
  }
  sink.emit("return cudf::errc::SUCCESS;\n}");
  return {
    sink.get_code(), generate_null_aware_udf ? null_aware::YES : null_aware::NO, null_policies};
}

transform_input get_column_view(scalar_input const& in)
{
  if (auto* s = std::get_if<std::unique_ptr<column>>(&in)) {
    return scalar_column_view{**s};
  } else {
    return std::get<scalar_column_view>(in);
  }
}

transform_input get_column_view(column_input const& in) { return column_view{in.column}; }

// Due to the AST expression tree structure, we can't generate the IR without the target
// tables
transform_args ast_converter::compute_table(
  target target_id,
  std::span<std::reference_wrapper<ast::expression const> const> expressions,
  cudf::lto_fragments fragments,
  table_view const& left_table,
  table_view const& right_table,
  std::string_view function_name,
  cuda::stream_ref stream,
  cudf::memory_resources mr)
{
  ast_converter converter{stream, mr, left_table, right_table};
  converter.fragments_ = fragments;
  return converter.make_transform_args(target_id, expressions, function_name);
}

transform_args ast_converter::make_transform_args(
  target target_id,
  std::span<std::reference_wrapper<ast::expression const> const> expressions,
  std::string_view function_name)
{
  // TODO(lamarrr): consider deduplicating ast expression's input column references. See
  // TransformTest/1.DeeplyNestedArithmeticLogicalExpression for reference

  auto [code, is_null_aware, output_nullabilities] =
    generate_code(target_id, expressions, function_name);
  std::vector<transform_input> inputs;
  std::vector<std::unique_ptr<column>> scalar_columns;
  std::vector<std::optional<int32_t>> table_sources;
  std::vector<std::optional<int32_t>> column_indices;

  for (auto& input : instance_.inputs_) {
    if (auto* col = std::get_if<column_input>(&input)) {
      table_sources.emplace_back(col->table_source);
      column_indices.emplace_back(col->column_index);
    } else {
      table_sources.emplace_back(std::nullopt);
      column_indices.emplace_back(std::nullopt);
    }

    auto view = std::visit([](auto& in) { return get_column_view(in); }, input);
    inputs.emplace_back(view);

    if (auto* scalar = std::get_if<scalar_input>(&input)) {
      if (auto* c = std::get_if<std::unique_ptr<column>>(scalar)) {
        scalar_columns.emplace_back(std::move(*c));
      }
    }
  }

  std::vector<transform_output> outputs;
  for (size_t i = 0; i < output_irs_.size(); ++i) {
    outputs.push_back(
      transform_output{.type = output_irs_[i]->get_type(), .nullability = output_nullabilities[i]});
  }
  auto row_size = aggregate_result_ ? static_cast<size_type>(offsets_ ? offsets_->size() - 1 : 1)
                                    : std::max(left_table_.num_rows(), right_table_.num_rows());
  auto result   = transform_args{.scalar_columns       = std::move(scalar_columns),
                                 .input_table_sources  = std::move(table_sources),
                                 .input_column_indices = std::move(column_indices),
                                 .udf                  = std::move(code),
                                 .is_null_aware        = is_null_aware,
                                 .inputs               = inputs,
                                 .outputs              = std::move(outputs),
                                 .string_offsets{},
                                 .row_size           = row_size,
                                 .udf_expression     = std::string{function_name},
                                 .lto_fragments      = fragments_,
                                 .error_operator_map = std::move(instance_.error_operator_map_)};
  if (get_context().dump_codegen()) {
    std::cout << "Generated code for transform: \n" << result.udf << std::endl;
  }

  return result;
}

transform_args ast_converter::filter(target target_id,
                                     ast::expression const& expr,
                                     cudf::lto_fragments fragments,
                                     table_view const& left_table,
                                     table_view const& right_table,
                                     std::string_view function_name,
                                     cuda::stream_ref stream,
                                     cudf::memory_resources mr)
{
  auto filter = ast::detail::predicate{expr};
  std::array<std::reference_wrapper<ast::expression const>, 1> expressions{filter};
  return compute_table(
    target_id, expressions, fragments, left_table, right_table, function_name, stream, mr);
}

}  // namespace cudf::detail::row_ir
