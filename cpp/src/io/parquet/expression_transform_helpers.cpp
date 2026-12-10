/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "expression_transform_helpers.hpp"

#include "column_path_helpers.hpp"

#include <cudf/ast/detail/expression_transformer.hpp>
#include <cudf/ast/detail/operators.hpp>
#include <cudf/ast/expressions.hpp>
#include <cudf/detail/iterator.cuh>
#include <cudf/detail/transform.hpp>
#include <cudf/detail/utilities/vector_factories.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/utilities/bit.hpp>
#include <cudf/utilities/traits.hpp>

#include <cuda/iterator>

#include <algorithm>
#include <iterator>
#include <ranges>
#include <string>
#include <utility>

namespace cudf::io::parquet::detail {

namespace {

/**
 * @brief Classifies an AST operand as column reference, literal, or expression
 *
 * @param operand AST operand to classify
 * @return Classified operand kind
 */
[[nodiscard]] operand_kind classify_operand(ast::expression const& operand)
{
  if (dynamic_cast<ast::column_reference const*>(&operand) != nullptr) {
    return operand_kind::COLUMN_REF;
  } else if (dynamic_cast<ast::literal const*>(&operand) != nullptr) {
    return operand_kind::LITERAL;
  } else if (dynamic_cast<ast::column_name_reference const*>(&operand) != nullptr) {
    CUDF_UNREACHABLE("Column name references are not supported in Parquet expression transformers");
  } else {
    return operand_kind::EXPRESSION;
  }
}

}  // namespace

template <operator_transform mode>
  requires(mode == operator_transform::INVERT or mode == operator_transform::NEGATE)
std::optional<ast::ast_operator> transform_operator(ast::ast_operator op)
{
  if constexpr (mode == operator_transform::INVERT) {
    switch (op) {
      case ast::ast_operator::LESS: return ast::ast_operator::GREATER;
      case ast::ast_operator::GREATER: return ast::ast_operator::LESS;
      case ast::ast_operator::LESS_EQUAL: return ast::ast_operator::GREATER_EQUAL;
      case ast::ast_operator::GREATER_EQUAL: return ast::ast_operator::LESS_EQUAL;
      default: return std::make_optional(op);
    }
  } else {
    // mode == NEGATE
    switch (op) {
      case ast::ast_operator::LESS: return ast::ast_operator::GREATER_EQUAL;
      case ast::ast_operator::GREATER: return ast::ast_operator::LESS_EQUAL;
      case ast::ast_operator::LESS_EQUAL: return ast::ast_operator::GREATER;
      case ast::ast_operator::GREATER_EQUAL: return ast::ast_operator::LESS;
      case ast::ast_operator::EQUAL: return ast::ast_operator::NOT_EQUAL;
      case ast::ast_operator::NOT_EQUAL: return ast::ast_operator::EQUAL;
      default: return std::nullopt;
    }
  }
}

template std::optional<ast::ast_operator> transform_operator<operator_transform::INVERT>(
  ast::ast_operator op);
template std::optional<ast::ast_operator> transform_operator<operator_transform::NEGATE>(
  ast::ast_operator op);

std::optional<ast::ast_operator> de_morgan_operator(ast::ast_operator op)
{
  switch (op) {
    case ast::ast_operator::LOGICAL_AND: return ast::ast_operator::LOGICAL_OR;
    case ast::ast_operator::LOGICAL_OR: return ast::ast_operator::LOGICAL_AND;
    case ast::ast_operator::NULL_LOGICAL_AND: return ast::ast_operator::NULL_LOGICAL_OR;
    case ast::ast_operator::NULL_LOGICAL_OR: return ast::ast_operator::NULL_LOGICAL_AND;
    default: return std::nullopt;
  }
}

bool is_boolean_valued(ast::expression const& expr)
{
  using cudf::ast::ast_operator;

  // A literal knows its own type
  if (auto const* literal = dynamic_cast<ast::literal const*>(&expr); literal != nullptr) {
    return literal->get_data_type().id() == cudf::type_id::BOOL8;
  }

  // A column reference cannot be typed here - the normalizer runs before the output data types are
  // known - so report it as not provably boolean
  auto const* operation = dynamic_cast<ast::operation const*>(&expr);
  if (operation == nullptr) { return false; }

  switch (operation->get_operator()) {
    case ast_operator::EQUAL: [[fallthrough]];
    case ast_operator::NOT_EQUAL: [[fallthrough]];
    case ast_operator::NULL_EQUAL: [[fallthrough]];
    case ast_operator::LESS: [[fallthrough]];
    case ast_operator::GREATER: [[fallthrough]];
    case ast_operator::LESS_EQUAL: [[fallthrough]];
    case ast_operator::GREATER_EQUAL: [[fallthrough]];
    case ast_operator::LOGICAL_AND: [[fallthrough]];
    case ast_operator::LOGICAL_OR: [[fallthrough]];
    case ast_operator::NULL_LOGICAL_AND: [[fallthrough]];
    case ast_operator::NULL_LOGICAL_OR: [[fallthrough]];
    case ast_operator::IS_NULL: [[fallthrough]];
    case ast_operator::NOT: return true;
    default: return false;
  }
}

bool is_membership_queryable(cudf::data_type column_type, ast::literal const& literal)
{
  CUDF_EXPECTS(column_type.id() == literal.get_data_type().id(),
               "Mismatched predicate column and literal types");
  // Booleans and non-comparable compound types cannot be queried
  if (column_type.id() == cudf::type_id::BOOL8 or
      (cudf::is_compound(column_type) and column_type.id() != cudf::type_id::STRING)) {
    return false;
  }
  // A decimal literal with a different scale cannot be queried
  return not cudf::is_fixed_point(column_type) or
         column_type.scale() == literal.get_data_type().scale();
}

unary_operand extract_unary_operand(ast::operation const& expr)
{
  auto const& operands = expr.get_operands();
  CUDF_EXPECTS(operands.size() == 1, "Expected single operand for a unary operation");
  auto const& operand = operands[0].get();

  return {.operand_type = classify_operand(operand),
          .col_ref      = dynamic_cast<ast::column_reference const*>(&operand)};
}

binary_operands extract_binary_operands(ast::operation const& expr)
{
  auto const operands = expr.get_operands();
  auto const op       = expr.get_operator();
  CUDF_EXPECTS(operands.size() == 2, "Expected two operands for a binary operation");

  auto const& lhs = operands[0].get();
  auto const& rhs = operands[1].get();

  auto const lhs_kind = classify_operand(lhs);
  auto const rhs_kind = classify_operand(rhs);

  // Normalize `lit op col` to `col op lit` by inverting the operator
  if (lhs_kind == operand_kind::LITERAL and rhs_kind == operand_kind::COLUMN_REF) {
    return {.op       = transform_operator<operator_transform::INVERT>(op).value(),
            .lhs_type = rhs_kind,
            .rhs_type = lhs_kind,
            .col_ref  = dynamic_cast<ast::column_reference const*>(&rhs),
            .literal  = dynamic_cast<ast::literal const*>(&lhs)};
  } else {
    return {.op       = op,
            .lhs_type = lhs_kind,
            .rhs_type = rhs_kind,
            .col_ref  = (lhs_kind == operand_kind::COLUMN_REF)
                          ? dynamic_cast<ast::column_reference const*>(&lhs)
                          : dynamic_cast<ast::column_reference const*>(&rhs),
            .literal  = (rhs_kind == operand_kind::LITERAL)
                          ? dynamic_cast<ast::literal const*>(&rhs)
                          : dynamic_cast<ast::literal const*>(&lhs)};
  }
}

parquet_filter_normalizer::parquet_filter_normalizer(
  std::optional<std::reference_wrapper<ast::expression const>> expr,
  table_metadata const& metadata,
  bool case_sensitive_names,
  nan_semantics semantics)
  : _column_name_to_index(make_column_path_map<size_type>(case_sensitive_names))
{
  if (!expr.has_value()) { return; }
  // create map for column name.
  std::ranges::transform(
    metadata.schema_info,
    std::views::iota(std::size_t{0}, metadata.schema_info.size()),
    std::inserter(_column_name_to_index, _column_name_to_index.end()),
    [](auto const& sch, auto index) { return std::make_pair(sch.name, index); });

  expr.value().get().accept(*this);
  set_nan_semantics(expr.value().get(), semantics);
}

void parquet_filter_normalizer::set_nan_semantics(ast::expression const& expr,
                                                  nan_semantics semantics)
{
  auto const expr_semantics = expr.get_nan_semantics();
  CUDF_EXPECTS(expr_semantics == nan_semantics::DEFAULT or expr_semantics == semantics,
               "The NaN semantics of the filter expression must match the reader options",
               std::invalid_argument);
  // The setting of the root expression applies to the whole tree. Copy it to every operation so the
  // converted root has it, whichever operation that is.
  for (auto& op : _operators) {
    op.set_nan_semantics(semantics);
  }
}

std::reference_wrapper<ast::expression const> parquet_filter_normalizer::visit(
  ast::literal const& expr)
{
  _converted_expr = std::reference_wrapper<ast::expression const>(expr);
  return expr;
}

std::reference_wrapper<ast::expression const> parquet_filter_normalizer::visit(
  ast::column_reference const& expr)
{
  _converted_expr = std::reference_wrapper<ast::expression const>(expr);
  return expr;
}

std::reference_wrapper<ast::expression const> parquet_filter_normalizer::visit(
  ast::column_name_reference const& expr)
{
  // check if column name is in metadata
  auto col_index_it = _column_name_to_index.find(expr.get_column_name());
  CUDF_EXPECTS(col_index_it != _column_name_to_index.end(),
               "Column name in the filter expression not found in the "
               "metadata of selected columns. Note that only top-level "
               "columns except structs and lists are supported in "
               "Parquet filter expression",
               std::invalid_argument);
  auto col_index = col_index_it->second;
  _col_ref.emplace_back(col_index);
  _converted_expr = std::reference_wrapper<ast::expression const>(_col_ref.back());
  return std::reference_wrapper<ast::expression const>(_col_ref.back());
}

std::optional<std::reference_wrapper<ast::expression const>>
parquet_filter_normalizer::push_down_negation(ast::expression const& operand)
{
  using cudf::ast::ast_operator;

  auto const* child_operation = dynamic_cast<ast::operation const*>(&operand);
  if (child_operation == nullptr) { return std::nullopt; }

  auto const op       = child_operation->get_operator();
  auto const operands = child_operation->get_operands();

  // `NOT(NOT(x))` is `x`, including when `x` is null, but only when `x` is boolean.
  if (op == ast_operator::NOT and is_boolean_valued(operands.front().get())) {
    return operands.front().get().accept(*this);
  }

  // De Morgan's laws compute exact equivalences for both the null-propagating (`LOGICAL_*`) and the
  // Kleene (`NULL_LOGICAL_*`) operators, including when an operand is null
  if (auto const de_morgan_op = de_morgan_operator(op); de_morgan_op.has_value()) {
    // Negate both operands before emplacing the parent, as negating them appends to `_operators`
    auto const lhs = negate(operands.front().get());
    auto const rhs = negate(operands.back().get());
    _operators.emplace_back(de_morgan_op.value(), lhs, rhs);
    return std::reference_wrapper<ast::expression const>(_operators.back());
  }

  // Complement equality operators (exact for floats too) as `NaN == x` is false and `NaN != x` is
  // true. Ordering comparisons (every comparison with `NaN` is false) are excluded.
  if (op == ast_operator::EQUAL or op == ast_operator::NOT_EQUAL) {
    auto const negation = transform_operator<operator_transform::NEGATE>(op).value();
    auto new_operands   = visit_operands(operands);
    _operators.emplace_back(negation, new_operands.front(), new_operands.back());
    return std::reference_wrapper<ast::expression const>(_operators.back());
  }

  return std::nullopt;
}

std::reference_wrapper<ast::expression const> parquet_filter_normalizer::negate(
  ast::expression const& operand)
{
  // Push negation down to operands
  if (auto const negated = push_down_negation(operand); negated.has_value()) {
    return negated.value();
  }
  // No exact rewrite available, so convert the operand and wrap it back in a `NOT`
  auto const new_operand = operand.accept(*this);
  _operators.emplace_back(ast::ast_operator::NOT, new_operand);
  return std::reference_wrapper<ast::expression const>(_operators.back());
}

std::reference_wrapper<ast::expression const> parquet_filter_normalizer::visit(
  ast::operation const& expr)
{
  auto const operands       = expr.get_operands();
  auto op                   = expr.get_operator();
  auto const operator_arity = cudf::ast::detail::ast_operator_arity(op);

  // Push down negation to leaves so that downstream transformers don't have to handle `NOT` over
  // rewritten operands
  if (op == ast::ast_operator::NOT) {
    if (auto const negated = push_down_negation(operands.front().get()); negated.has_value()) {
      _converted_expr = negated.value();
      return negated.value();
    }
  }

  auto new_operands = visit_operands(operands);
  if (operator_arity == 2) {
    _operators.emplace_back(op, new_operands.front(), new_operands.back());
  } else if (operator_arity == 1) {
    if (expr.get_target_scale().has_value()) {
      _operators.emplace_back(op, new_operands.front(), expr.get_target_scale().value());
    } else {
      _operators.emplace_back(op, new_operands.front());
    }
  }
  _converted_expr = std::reference_wrapper<ast::expression const>(_operators.back());
  return std::reference_wrapper<ast::expression const>(_operators.back());
}

names_from_expression::names_from_expression(
  std::optional<std::reference_wrapper<ast::expression const>> expr,
  std::vector<std::string> const& skip_names,
  cudf::io::parquet_reader_options const& options,
  std::vector<SchemaElement> const& schema_tree)
  : _skip_names(make_column_path_set(options.is_enabled_case_sensitive_names()))
{
  _skip_names.insert(skip_names.cbegin(), skip_names.cend());

  if (!expr.has_value()) { return; }

  // Map original column names to indices
  auto constexpr case_sensitive_names = true;
  _column_indices_to_names =
    map_column_indices_to_names(options, schema_tree, case_sensitive_names);

  expr.value().get().accept(*this);
}

std::reference_wrapper<ast::expression const> names_from_expression::visit(ast::literal const& expr)
{
  return expr;
}

std::reference_wrapper<ast::expression const> names_from_expression::visit(
  ast::column_reference const& expr)
{
  // Map the column index to its name
  auto const col_name_iter = _column_indices_to_names.find(expr.get_column_index());
  CUDF_EXPECTS(
    col_name_iter != _column_indices_to_names.end(),
    "Column index in the filter expression not found in the column indices to names map. Note that "
    "only top-level columns except structs and lists are supported in "
    "Parquet filter expression",
    std::invalid_argument);
  auto const col_name = col_name_iter->second;
  // If the normalized column name is not in the skip_names, add it
  if (_skip_names.count(col_name) == 0) { _column_names.insert(col_name); }
  return expr;
}

std::reference_wrapper<ast::expression const> names_from_expression::visit(
  ast::column_name_reference const& expr)
{
  // collect column names
  auto const col_name = expr.get_column_name();
  // If the normalized column name is not in the skip_names, add it
  if (_skip_names.count(col_name) == 0) { _column_names.insert(col_name); }
  return expr;
}

std::reference_wrapper<ast::expression const> names_from_expression::visit(
  ast::operation const& expr)
{
  std::ignore = visit_operands(expr.get_operands());
  return expr;
}

std::vector<std::string> names_from_expression::to_vector() &&
{
  return {std::make_move_iterator(_column_names.begin()),
          std::make_move_iterator(_column_names.end())};
}

row_filter_expression_converter::row_filter_expression_converter(
  ast::expression const& expr, size_type offset, std::span<data_type const> col_types)
  : _offset{offset}, _col_types{col_types}, _converted_expr{expr}
{
  CUDF_EXPECTS(std::cmp_less_equal(offset, col_types.size()),
               "Number of prepended columns exceeds the number of input columns",
               std::invalid_argument);
  _converted_expr = expr.accept(*this);
}

std::optional<std::reference_wrapper<ast::expression const>>
parquet_filter_normalizer::get_converted_expr() const
{
  return _converted_expr;
}

std::reference_wrapper<ast::expression const> row_filter_expression_converter::visit(
  ast::literal const& expr)
{
  return expr;
}

std::reference_wrapper<ast::expression const> row_filter_expression_converter::visit(
  ast::column_reference const& expr)
{
  return _tree.push(
    ast::column_reference{expr.get_column_index() + _offset, expr.get_table_source()});
}

std::reference_wrapper<ast::expression const> row_filter_expression_converter::visit(
  ast::operation const& expr)
{
  if (expr.get_operator() == ast::ast_operator::IS_NULL) {
    auto const operand = extract_unary_operand(expr);
    if (operand.operand_type == operand_kind::COLUMN_REF) {
      auto const col_idx = operand.col_ref->get_column_index() + _offset;
      CUDF_EXPECTS(std::cmp_less(col_idx, _col_types.size()),
                   "Column index in the filter expression is out of range",
                   std::out_of_range);
      if (cudf::is_nested(_col_types[col_idx])) {
        // Reference the null check column of `col_idx`, appended after the input columns
        auto const it   = std::ranges::find(_null_check_cols, col_idx);
        auto const slot = std::distance(_null_check_cols.begin(), it);
        if (it == _null_check_cols.end()) { _null_check_cols.push_back(col_idx); }
        return _tree.push(ast::column_reference{static_cast<size_type>(_col_types.size() + slot)});
      }
    }
  }

  auto const new_operands = visit_operands(expr.get_operands());
  auto const arity        = cudf::ast::detail::ast_operator_arity(expr.get_operator());
  auto const semantics    = expr.get_nan_semantics();
  if (arity == 1) {
    return expr.get_target_scale().has_value()
             ? _tree.push(ast::operation{expr.get_operator(),
                                         new_operands.front(),
                                         expr.get_target_scale().value(),
                                         std::nullopt,
                                         semantics})
             : _tree.push(ast::operation{
                 expr.get_operator(), new_operands.front(), std::nullopt, semantics});
  }
  return _tree.push(ast::operation{
    expr.get_operator(), new_operands.front(), new_operands.back(), std::nullopt, semantics});
}

std::reference_wrapper<ast::expression const> row_filter_expression_converter::visit(
  ast::column_name_reference const&)
{
  CUDF_FAIL("Column name references are not supported in the normalized Parquet filter");
}

std::tuple<ast::tree, std::reference_wrapper<ast::expression const>, std::vector<size_type>>
row_filter_expression_converter::get_converted_expr() &&
{
  return {std::move(_tree), _converted_expr, std::move(_null_check_cols)};
}

[[nodiscard]] std::unordered_map<cudf::size_type, std::string> map_column_indices_to_names(
  cudf::io::parquet_reader_options const& options,
  std::span<SchemaElement const> schema_tree,
  bool case_sensitive_names)
{
  std::unordered_map<cudf::size_type, std::string> column_indices_to_names;

  auto const& selected_column_names     = options.get_column_names();
  auto const& selected_column_indices   = options.get_column_indices();
  auto const& selected_column_field_ids = options.get_column_field_ids();

  // Map counting indices to the selected column by names
  if (selected_column_names.has_value()) {
    std::transform(selected_column_names->begin(),
                   selected_column_names->end(),
                   cuda::counting_iterator<cudf::size_type>{0},
                   std::inserter(column_indices_to_names, column_indices_to_names.end()),
                   [case_sensitive_names](auto const& col_name, auto const col_index) {
                     return std::make_pair(col_index,
                                           normalize_column_path(col_name, case_sensitive_names));
                   });
  }
  // Map selected top-level column indices to their names from the schema tree
  else if (selected_column_indices.has_value()) {
    auto const& root = schema_tree.front();

    std::transform(
      selected_column_indices->begin(),
      selected_column_indices->end(),
      cuda::counting_iterator<cudf::size_type>{0},
      std::inserter(column_indices_to_names, column_indices_to_names.end()),
      [&](auto selected_col_idx, auto const mapped_col_idx) {
        CUDF_EXPECTS(
          selected_col_idx >= 0 and std::cmp_less(selected_col_idx, root.children_idx.size()),
          "Encountered an invalid col index in the top-level column selection",
          std::invalid_argument);
        auto const schema_idx = root.children_idx[selected_col_idx];
        return std::make_pair(
          mapped_col_idx,
          normalize_column_path(schema_tree[schema_idx].name, case_sensitive_names));
      });
  }
  // Map selected field ids to column paths from the schema tree
  else if (selected_column_field_ids.has_value()) {
    std::transform(
      selected_column_field_ids->begin(),
      selected_column_field_ids->end(),
      cuda::counting_iterator<cudf::size_type>{0},
      std::inserter(column_indices_to_names, column_indices_to_names.end()),
      [&](auto const& field_id, auto const mapped_col_idx) {
        auto const schema_iter =
          std::find_if(schema_tree.begin() + 1, schema_tree.end(), [field_id](auto const& schema) {
            return schema.field_id.has_value() and schema.field_id.value() == field_id;
          });
        CUDF_EXPECTS(schema_iter != schema_tree.end(),
                     "Encountered a non-existent Parquet field ID in selected columns",
                     std::invalid_argument);
        auto const schema_idx = static_cast<int>(std::distance(schema_tree.begin(), schema_iter));
        return std::make_pair(mapped_col_idx,
                              normalize_column_path(column_path_from_index(schema_tree, schema_idx),
                                                    case_sensitive_names));
      });
  }
  // Map all top-level column indices to their names from the schema tree
  else {
    auto const& root = schema_tree.front();

    std::for_each(
      cuda::counting_iterator<int32_t>{0},
      cuda::counting_iterator{static_cast<int32_t>(root.children_idx.size())},
      [&](auto col_idx) {
        auto const schema_idx = root.children_idx[col_idx];
        column_indices_to_names.insert(
          {col_idx, normalize_column_path(schema_tree[schema_idx].name, case_sensitive_names)});
      });
  }

  return column_indices_to_names;
}

parquet_expression_simplifier::parquet_expression_simplifier(
  std::span<cudf::data_type const> output_dtypes)
  : _output_dtypes{output_dtypes}
{
}

simplified_expression_opt parquet_expression_simplifier::simplify_unary_op(
  ast::ast_operator, ast::column_reference const&)
{
  return std::nullopt;
}

simplified_expression_opt parquet_expression_simplifier::simplify_negated_unary_op(
  ast::ast_operator, ast::column_reference const&)
{
  return std::nullopt;
}

simplified_expression_opt parquet_expression_simplifier::simplify_negated_comparison(
  ast::ast_operator, ast::column_reference const&, ast::literal const&)
{
  return std::nullopt;
}

void parquet_expression_simplifier::validate_column_reference(
  ast::column_reference const& col_ref) const
{
  CUDF_EXPECTS(col_ref.get_table_source() == ast::table_reference::LEFT,
               "Parquet filter expressions only support left-table column references",
               std::invalid_argument);
  auto const col_index = col_ref.get_column_index();
  CUDF_EXPECTS(col_index >= 0 and std::cmp_less(col_index, _output_dtypes.size()),
               std::format("Parquet filter column index {} is out of range of {} output columns",
                           col_index,
                           _output_dtypes.size()),
               std::out_of_range);
}

void parquet_expression_simplifier::validate_operands(ast::expression const& expr) const
{
  // Validate column references and traverse operations. Literals don't really need validation.
  if (auto const* col_ref = dynamic_cast<ast::column_reference const*>(&expr); col_ref != nullptr) {
    validate_column_reference(*col_ref);
    CUDF_EXPECTS(not cudf::is_nested(_output_dtypes[col_ref->get_column_index()]),
                 "Nested columns are only supported as operands of `IS_NULL` in Parquet filters",
                 std::invalid_argument);
  } else if (auto const* operation = dynamic_cast<ast::operation const*>(&expr);
             operation != nullptr) {
    auto const is_null = operation->get_operator() == ast::ast_operator::IS_NULL;
    for (auto const& operand : operation->get_operands()) {
      // Nested columns are only valid directly under IS_NULL as only their validity is known
      auto const* ref = dynamic_cast<ast::column_reference const*>(&operand.get());
      if (is_null and ref != nullptr) {
        validate_column_reference(*ref);
      } else {
        validate_operands(operand.get());
      }
    }
  } else if (dynamic_cast<ast::column_name_reference const*>(&expr) != nullptr) {
    // Column name references must not exist in the normalized filter expression
    CUDF_FAIL("Column name references are not supported in normalized Parquet filter expressions");
  }
}

simplified_expression_opt parquet_expression_simplifier::simplify_negation(
  ast::expression const& operand)
{
  auto const* operation = dynamic_cast<ast::operation const*>(&operand);
  if (operation == nullptr) { return std::nullopt; }

  // Unary operation
  if (cudf::ast::detail::ast_operator_arity(operation->get_operator()) == 1) {
    auto const [kind, col_ref] = extract_unary_operand(*operation);
    if (kind != operand_kind::COLUMN_REF) { return std::nullopt; }
    return simplify_negated_unary_op(operation->get_operator(), *col_ref);
  }

  // Binary operation
  auto const [op, lhs_kind, rhs_kind, col_ref, literal] = extract_binary_operands(*operation);
  if (lhs_kind != operand_kind::COLUMN_REF or rhs_kind != operand_kind::LITERAL) {
    return std::nullopt;
  }
  return simplify_negated_comparison(op, *col_ref, *literal);
}

ast::expression const& parquet_expression_simplifier::push_nan_equality_guard(
  ast::column_reference const& col_ref,
  ast::literal const& literal,
  ast::expression const& membership)
{
  using cudf::ast::ast_operator;

  if (_nan_semantics != nan_semantics::TOTALLY_ORDERED or
      not cudf::is_floating_point(_output_dtypes[col_ref.get_column_index()])) {
    return membership;
  }
  // `literal != literal` is true only for a `NaN` literal, as the tree is evaluated per IEEE-754
  auto const& lit        = _tree.push(literal);
  auto const& is_nan_lit = _tree.push(ast::operation{ast_operator::NOT_EQUAL, lit, lit});
  return _tree.push(ast::operation{ast_operator::NULL_LOGICAL_OR, membership, is_nan_lit});
}

simplified_expression_opt parquet_expression_simplifier::combine_logical_operands(
  ast::ast_operator op, simplified_expression_opt lhs, simplified_expression_opt rhs)
{
  using cudf::ast::ast_operator;

  switch (op) {
    // An AND operand that cannot filter can be dropped. The remaining expression still keeps every
    // row the filter might match.
    case ast_operator::LOGICAL_AND: [[fallthrough]];
    case ast_operator::NULL_LOGICAL_AND:
      if (lhs.has_value() and rhs.has_value()) {
        return _tree.push(ast::operation{ast_operator::NULL_LOGICAL_AND, lhs.value(), rhs.value()});
      }
      return lhs.has_value() ? lhs : rhs;

    // An OR operand that cannot filter must return std::nullopt.
    case ast_operator::LOGICAL_OR: [[fallthrough]];
    case ast_operator::NULL_LOGICAL_OR:
      if (lhs.has_value() and rhs.has_value()) {
        return _tree.push(ast::operation{ast_operator::NULL_LOGICAL_OR, lhs.value(), rhs.value()});
      }
      return std::nullopt;

    default: CUDF_UNREACHABLE("Invalid operator for expression combination");
  }
}

simplified_expression_opt parquet_expression_simplifier::simplify_expr(ast::expression const& expr)
{
  // Validate operands and simplify the expression. The setting of the root expression applies to
  // the whole tree.
  validate_operands(expr);
  _nan_semantics = expr.get_nan_semantics();
  return simplify_expr_impl(expr);
}

simplified_expression_opt parquet_expression_simplifier::simplify_expr_impl(
  ast::expression const& expr)
{
  using cudf::ast::ast_operator;

  auto const* operation = dynamic_cast<ast::operation const*>(&expr);

  // A column reference or literal cannot be simplified
  if (operation == nullptr) { return std::nullopt; }

  auto const input_op = operation->get_operator();

  // Unary operation
  if (cudf::ast::detail::ast_operator_arity(input_op) == 1) {
    auto const [kind, col_ref] = extract_unary_operand(*operation);

    if (kind == operand_kind::COLUMN_REF) { return simplify_unary_op(input_op, *col_ref); }

    // `parquet_filter_normalizer` has already pushed negations to the leaves, but only where an
    // exact rewrite exists, so `NOT` over an operation still reaches here.
    if (input_op == ast_operator::NOT) {
      return simplify_negation(operation->get_operands().front().get());
    }

    return std::nullopt;
  }

  auto const& operands = operation->get_operands();

  // Combine simplified logical operands.
  switch (input_op) {
    case ast_operator::LOGICAL_AND: [[fallthrough]];
    case ast_operator::NULL_LOGICAL_AND: [[fallthrough]];
    case ast_operator::LOGICAL_OR: [[fallthrough]];
    case ast_operator::NULL_LOGICAL_OR: {
      auto lhs = simplify_expr_impl(operands.front().get());
      auto rhs = simplify_expr_impl(operands.back().get());
      return combine_logical_operands(input_op, lhs, rhs);
    }
    default: break;
  }

  // Binary operation, with `lit op col` normalized to `col op lit`
  auto const [op, lhs_kind, rhs_kind, col_ref, literal] = extract_binary_operands(*operation);

  if (lhs_kind == operand_kind::COLUMN_REF and rhs_kind == operand_kind::LITERAL) {
    return simplify_comparison(op, *col_ref, *literal);
  }

  // Other binary expressions cannot be evaluated against chunk summaries.
  return std::nullopt;
}

[[nodiscard]] std::vector<std::string> get_column_names_in_expression(
  std::optional<std::reference_wrapper<ast::expression const>> expr,
  std::vector<std::string> const& skip_names,
  cudf::io::parquet_reader_options const& options,
  std::vector<SchemaElement> const& schema_tree)
{
  return names_from_expression(expr, skip_names, options, schema_tree).to_vector();
}

std::optional<std::vector<std::vector<size_type>>> collect_filtered_row_group_indices(
  cudf::table_view table,
  std::reference_wrapper<ast::expression const> ast_expr,
  std::span<std::vector<size_type> const> input_row_group_indices,
  cuda::stream_ref stream,
  cudf::memory_resources mr)
{
  // Filter the input table using AST expression
  auto predicate_col =
    cudf::detail::compute_column(table, ast_expr.get(), stream, mr.as_temporary());
  auto predicate = predicate_col->view();
  CUDF_EXPECTS(predicate.type().id() == cudf::type_id::BOOL8,
               "Filter expression must return a boolean column");

  auto host_bitmask = [&] {
    std::size_t const num_bitmasks = num_bitmask_words(predicate.size());
    if (predicate.nullable()) {
      return cudf::detail::make_pinned_vector(
        cudf::device_span<bitmask_type const>{predicate.null_mask(), num_bitmasks}, stream);
    } else {
      auto bitmask = cudf::detail::make_pinned_vector<bitmask_type>(num_bitmasks, stream);
      std::ranges::fill(bitmask, ~bitmask_type{0});
      return bitmask;
    }
  }();

  auto validity_it = cudf::detail::make_counting_transform_iterator(
    0, [bitmask = host_bitmask.data()](auto bit_index) { return bit_is_set(bitmask, bit_index); });

  // Return only filtered row groups based on predicate
  auto is_row_group_required = cudf::detail::make_pinned_vector(
    cudf::device_span<uint8_t const>{predicate.data<uint8_t>(),
                                     static_cast<size_t>(predicate.size())},
    stream);

  // Return if all are required, or all are nulls.
  if (predicate.null_count() == predicate.size() or
      std::ranges::all_of(is_row_group_required, [](auto i) { return bool(i); })) {
    return std::nullopt;
  }

  // Collect indices of the filtered row groups
  size_type is_required_idx = 0;
  std::vector<std::vector<size_type>> filtered_row_group_indices;
  for (auto const& input_row_group_index : input_row_group_indices) {
    std::vector<size_type> filtered_row_groups;
    for (auto const rg_idx : input_row_group_index) {
      if ((!validity_it[is_required_idx]) || is_row_group_required[is_required_idx]) {
        filtered_row_groups.push_back(rg_idx);
      }
      ++is_required_idx;
    }
    filtered_row_group_indices.push_back(std::move(filtered_row_groups));
  }

  return {filtered_row_group_indices};
}

}  // namespace cudf::io::parquet::detail
