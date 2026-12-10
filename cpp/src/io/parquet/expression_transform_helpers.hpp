/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "column_path_helpers.hpp"

#include <cudf/ast/detail/expression_transformer.hpp>
#include <cudf/ast/expressions.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/io/parquet_schema.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/span.hpp>

#include <cuda/stream>

#include <list>
#include <optional>
#include <span>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace cudf::io::parquet::detail {

/**
 * @brief Classification of an AST expression operand
 */
enum class operand_kind : uint8_t { COLUMN_REF = 0, LITERAL = 1, EXPRESSION = 2 };

/**
 * @brief Extracted unary operand from an AST operation
 */
struct unary_operand {
  operand_kind operand_type;
  ast::column_reference const* col_ref;  ///< Non-null only when the operand is COLUMN_REF
};

/**
 * @brief Extracted binary operator and operands from an AST operation
 *
 * For `lit op col` expressions, the input non-commutative operator is inverted and the
 * operands are normalized to `col op lit` form.
 */
struct binary_operands {
  ast::ast_operator op;  ///< Input or inverted operator to normalize the `lit op col` expressions
  operand_kind lhs_type;
  operand_kind rhs_type;
  ast::column_reference const*
    col_ref;  ///< Reliable only when the expression is of the form `col op lit` or `lit op col`
  ast::literal const*
    literal;  ///< Reliable only when the expression is of the form `col op lit` or `lit op col`
};

/**
 * @brief Extracts the unary operand from a unary operation
 */
[[nodiscard]] unary_operand extract_unary_operand(ast::operation const& expr);

/**
 * @brief Decomposes a binary operation into classified parts.
 *
 * When the expression is of the form `lit op col`, the operator is inverted and the result
 * is normalized so that col_ref and literal are set as if the form were `col op lit`.
 */
[[nodiscard]] binary_operands extract_binary_operands(ast::operation const& expr);

/**
 * @brief Specifies how to transform a comparison operator
 */
enum class operator_transform : uint8_t {
  INVERT,  ///< Swap operand sides: `a < b` becomes `b > a`
  NEGATE   ///< Logical negation: `NOT(a < b)` becomes `a >= b`
};

/**
 * @brief Applies the specified transformation to an operator
 *
 * INVERT swaps operand order (e.g. LESS => GREATER) for normalizing `lit op col` to `col op lit`.
 * NEGATE returns the logical complement (e.g. LESS => GREATER_EQUAL) for handling NOT(col op lit).
 *
 * @tparam mode Transformation mode
 *
 * @param op Operator to transform
 * @return Transformed operator or std::nullopt. For INVERT mode, commutative and
 * untransformable operators are returned as is (no std::nullopt)
 */
template <operator_transform mode>
  requires(mode == operator_transform::INVERT or mode == operator_transform::NEGATE)
[[nodiscard]] std::optional<ast::ast_operator> transform_operator(ast::ast_operator op);

/**
 * @brief Returns the De Morgan operator for the given operator
 *
 * @param op Operator to transform
 * @return De Morgan operator or std::nullopt
 */
[[nodiscard]] std::optional<ast::ast_operator> de_morgan_operator(ast::ast_operator op);

/**
 * @brief Returns whether an expression is boolean-valued
 *
 * Comparison, logical and null-checking operations always yield `BOOL8`, and a literal knows its
 * own type. A column reference cannot be typed here, as the filter is normalized before the output
 * data types are known, so it is reported as not boolean.
 *
 * @param expr Expression to classify
 * @return Whether the expression yields `BOOL8`
 */
[[nodiscard]] bool is_boolean_valued(ast::expression const& expr);

/**
 * @brief Whether a bloom filter or a dictionary page can be queried for an equality predicate
 * between a column and a literal
 *
 * @throws cudf::logic_error if the literal's type differs from the column's
 *
 * @param column_type Output type of the column
 * @param literal Literal compared against the column
 * @return Whether the predicate can be queried
 */
[[nodiscard]] bool is_membership_queryable(cudf::data_type column_type,
                                           ast::literal const& literal);

/**
 * @brief Collects column names from the expression ignoring the `skip_names`
 */
class names_from_expression : public ast::detail::expression_transformer {
 public:
  names_from_expression() = default;

  names_from_expression(std::optional<std::reference_wrapper<ast::expression const>> expr,
                        std::vector<std::string> const& skip_names,
                        cudf::io::parquet_reader_options const& options,
                        std::vector<SchemaElement> const& schema_tree);

  /**
   * @copydoc ast::detail::expression_transformer::visit(ast::literal const& )
   */
  std::reference_wrapper<ast::expression const> visit(ast::literal const& expr) override;

  /**
   * @copydoc ast::detail::expression_transformer::visit(ast::column_reference const& )
   */
  std::reference_wrapper<ast::expression const> visit(ast::column_reference const& expr) override;

  /**
   * @copydoc ast::detail::expression_transformer::visit(ast::column_name_reference const& )
   */
  std::reference_wrapper<ast::expression const> visit(
    ast::column_name_reference const& expr) override;

  /**
   * @copydoc ast::detail::expression_transformer::visit(ast::operation const& )
   */
  std::reference_wrapper<ast::expression const> visit(ast::operation const& expr) override;

  /**
   * @brief Returns the column names in AST.
   *
   * @return AST operation expression
   */
  [[nodiscard]] std::vector<std::string> to_vector() &&;

 private:
  std::unordered_map<cudf::size_type, std::string> _column_indices_to_names;
  std::unordered_set<std::string> _column_names;
  column_path_set _skip_names;
};

/**
 * @brief Converts named columns to index reference columns and rewrites the expression into
 * negation normal form, pushing logical negations down to the leaves.
 */
class parquet_filter_normalizer : public ast::detail::expression_transformer {
 public:
  parquet_filter_normalizer() = default;

  parquet_filter_normalizer(std::optional<std::reference_wrapper<ast::expression const>> expr,
                            table_metadata const& metadata,
                            bool case_sensitive_names,
                            nan_semantics semantics);

  /**
   * @copydoc ast::detail::expression_transformer::visit(ast::literal const& )
   */
  std::reference_wrapper<ast::expression const> visit(ast::literal const& expr) override;

  /**
   * @copydoc ast::detail::expression_transformer::visit(ast::column_reference const& )
   */
  std::reference_wrapper<ast::expression const> visit(ast::column_reference const& expr) override;

  /**
   * @copydoc ast::detail::expression_transformer::visit(ast::column_name_reference const& )
   */
  std::reference_wrapper<ast::expression const> visit(
    ast::column_name_reference const& expr) override;

  /**
   * @copydoc ast::detail::expression_transformer::visit(ast::operation const& )
   */
  std::reference_wrapper<ast::expression const> visit(ast::operation const& expr) override;

  /**
   * @brief Returns the converted AST expression
   *
   * @return Converted expression, if an input expression was provided
   */
  [[nodiscard]] std::optional<std::reference_wrapper<ast::expression const>> get_converted_expr()
    const;

 protected:
  /**
   * @brief Rewrites `NOT(operand)` into an equivalent expression with the negation pushed into
   * `operand`'s own operands
   *
   * Only rewrites that are exact in every case cudf's AST evaluates are applied, as the converted
   * expression also filters the decoded rows:
   *
   * - `NOT(NOT(x))` => `x`, but only when `x` is provably boolean. `NOT` yields `bool` for any
   *   operand, so for a non-boolean `x` the double negation means `x != 0` rather than `x`
   * - De Morgan forms: `NOT(a AND b)` => `NOT(a) OR NOT(b)` for both the null-propagating
   *   (`LOGICAL_*`) and the Kleene (`NULL_LOGICAL_*`) operators
   * - `NOT(a == b)` => `a != b` and vice versa
   * - `NOT(IS_NULL(x))` and `NOT(NULL_EQUAL(a, b))` => left alone as they have no complement
   * - Ordering comparisons (`<`, `>`, `<=`, `>=`) are *not* complemented as IEEE-754 makes every
   *   comparison with a `NaN` false, so `NOT(a < b)` is true while `a >= b` is not
   *
   * @param operand The operand of the `NOT` operation to rewrite
   * @return The rewritten expression, or std::nullopt if no exact rewrite exists
   */
  [[nodiscard]] std::optional<std::reference_wrapper<ast::expression const>> push_down_negation(
    ast::expression const& operand);

  /**
   * @brief Returns the converted negation of `operand`, pushing the negation down if possible and
   * otherwise wrapping the converted operand in a `NOT`
   */
  [[nodiscard]] std::reference_wrapper<ast::expression const> negate(
    ast::expression const& operand);

  /**
   * @brief Sets the NaN semantics of every converted operation, so that the converted root has it
   *
   * @throws std::invalid_argument if `expr` sets NaN semantics other than `semantics`
   *
   * @param expr Input filter expression
   * @param semantics NaN semantics of the reader options
   */
  void set_nan_semantics(ast::expression const& expr, nan_semantics semantics);

  column_path_map<size_type> _column_name_to_index;
  std::optional<std::reference_wrapper<ast::expression const>> _converted_expr;
  // Using std::list or std::deque to avoid reference invalidation
  std::list<ast::column_reference> _col_ref;
  std::list<ast::operation> _operators;
};

/**
 * @brief Converts a normalized Parquet filter expression into one evaluated on the decoded rows
 *
 * Offsets every column reference by `offset` to account for the prepended columns, and replaces
 * `IS_NULL` on the `k`-th distinct nested column with a reference to column `num_columns + k`,
 * where `num_columns` is the number of input columns. The caller must append `is_null` of each
 * input column whose index `get_converted_expr()` returns, in order, to the input columns.
 */
class row_filter_expression_converter : public ast::detail::expression_transformer {
 public:
  /**
   * @brief Constructs and converts the filter expression
   *
   * @param expr Normalized filter expression
   * @param offset Number of prepended columns in the input table
   * @param col_types Types of all input columns, including the prepended ones
   */
  row_filter_expression_converter(ast::expression const& expr,
                                  size_type offset,
                                  std::span<data_type const> col_types);

  /**
   * @copydoc ast::detail::expression_transformer::visit(ast::literal const& )
   */
  std::reference_wrapper<ast::expression const> visit(ast::literal const& expr) override;

  /**
   * @copydoc ast::detail::expression_transformer::visit(ast::column_reference const& )
   */
  std::reference_wrapper<ast::expression const> visit(ast::column_reference const& expr) override;

  /**
   * @copydoc ast::detail::expression_transformer::visit(ast::operation const& )
   */
  std::reference_wrapper<ast::expression const> visit(ast::operation const& expr) override;

  /**
   * @copydoc ast::detail::expression_transformer::visit(ast::column_name_reference const& )
   */
  std::reference_wrapper<ast::expression const> visit(
    ast::column_name_reference const& expr) override;

  /**
   * @brief Moves out the converted expression along with the input columns that need a null check
   *
   * @return Tuple of the AST tree owning the converted expression's nodes, the converted
   * expression, and the indices of the input columns whose `is_null` must be appended, in order
   */
  [[nodiscard]] std::
    tuple<ast::tree, std::reference_wrapper<ast::expression const>, std::vector<size_type>>
    get_converted_expr() &&;

 private:
  size_type _offset;
  std::span<data_type const> _col_types;
  ast::tree _tree;
  std::reference_wrapper<ast::expression const> _converted_expr;
  std::vector<size_type> _null_check_cols;
};

/**
 * @brief Simplified normalized Parquet filter expression. std::nullopt means no such expression was
 * derived
 */
using simplified_expression_opt = std::optional<std::reference_wrapper<ast::expression const>>;

/**
 * @brief Simplifies a normalized Parquet filter expression for row-group or page pruning
 *
 * This base class handles expression traversal and combination. Derived classes implement supported
 * leaf operations and return std::nullopt for unsupported ones.
 *
 * The result indicates whether a row group or page might contain matching rows. Conjunction and
 * disjunction combine partial results. Unsupported operators return std::nullopt (relax).
 *
 * | node                | rule                                                             |
 * | ------------------- | ---------------------------------------------------------------- |
 * | `col op lit`        | `simplify_comparison`                                            |
 * | `op(col)`           | `simplify_unary_op`                                              |
 * | `NOT(op(col))`      | `simplify_negated_unary_op`                                      |
 * | `NOT(col op lit)`   | `simplify_negated_comparison`                                    |
 * | `a AND b`           | both present => `AND`; one present => that one; neither => relax |
 * | `a OR b`            | both present => `OR`; otherwise relax                            |
 * | anything else       | std::nullopt                                                     |
 *
 */
class parquet_expression_simplifier {
 public:
  parquet_expression_simplifier(parquet_expression_simplifier const&)            = delete;
  parquet_expression_simplifier& operator=(parquet_expression_simplifier const&) = delete;

 protected:
  explicit parquet_expression_simplifier(std::span<cudf::data_type const> output_dtypes);

  ~parquet_expression_simplifier() = default;

  /**
   * @brief Simplifies a `col op lit` comparison
   *
   * @param op Comparison operator, normalized so that the column is the left operand
   * @param col_ref Column being compared
   * @param literal Literal being compared against
   * @return Simplified expression, or std::nullopt if the input expression filters nothing
   */
  [[nodiscard]] virtual simplified_expression_opt simplify_comparison(
    ast::ast_operator op, ast::column_reference const& col_ref, ast::literal const& literal) = 0;

  /**
   * @brief Simplifies a `NOT(col op lit)` comparison
   *
   * @return Simplified expression, or std::nullopt if the input expression filters nothing
   */
  [[nodiscard]] virtual simplified_expression_opt simplify_negated_comparison(
    ast::ast_operator op, ast::column_reference const& col_ref, ast::literal const& literal);

  /**
   * @brief Simplifies an `op(col)` unary operation
   *
   * @return Simplified expression, or std::nullopt if the input expression filters nothing
   */
  [[nodiscard]] virtual simplified_expression_opt simplify_unary_op(
    ast::ast_operator op, ast::column_reference const& col_ref);

  /**
   * @brief Simplifies a `NOT(op(col))` unary operation
   *
   * @return Simplified expression, or std::nullopt if the input expression filters nothing
   */
  [[nodiscard]] virtual simplified_expression_opt simplify_negated_unary_op(
    ast::ast_operator op, ast::column_reference const& col_ref);

  /**
   * @brief Simplifies `expr` for filtering row groups or pages
   *
   * @param expr Filter expression, already normalized into negation normal form
   * @return Simplified expression, or std::nullopt if the input expression filters nothing
   */
  [[nodiscard]] simplified_expression_opt simplify_expr(ast::expression const& expr);

  /**
   * @brief Validates a column reference
   */
  void validate_column_reference(ast::column_reference const& col_ref) const;

  /**
   * @brief Wraps a membership expression for `col == literal` so that a chunk is kept for a `NaN`
   * literal under `nan_semantics::TOTALLY_ORDERED`
   *
   * Bloom filters and dictionaries cannot find a `NaN`, which equals itself under this setting.
   *
   * @param col_ref Column being compared
   * @param literal Literal being compared against
   * @param membership Membership expression, already pushed onto the tree
   * @return The guarded membership expression
   */
  [[nodiscard]] ast::expression const& push_nan_equality_guard(ast::column_reference const& col_ref,
                                                               ast::literal const& literal,
                                                               ast::expression const& membership);

  std::span<cudf::data_type const> _output_dtypes;
  ast::tree _tree;
  nan_semantics _nan_semantics{nan_semantics::DEFAULT};  ///< Setting of the root expression

 private:
  /**
   * @brief Simplifies a `NOT` operation
   *
   * @param operand Operand of the `NOT` operation
   * @return Simplified expression, or std::nullopt if the negated operand filters nothing
   */
  [[nodiscard]] simplified_expression_opt simplify_negation(ast::expression const& operand);

  /**
   * @brief Implementation of recursive simplification of `expr` for filtering row groups or pages
   */
  [[nodiscard]] simplified_expression_opt simplify_expr_impl(ast::expression const& expr);

  /**
   * @brief Combines the simplified expressions of a binary operation's operands
   */
  [[nodiscard]] simplified_expression_opt combine_logical_operands(ast::ast_operator op,
                                                                   simplified_expression_opt lhs,
                                                                   simplified_expression_opt rhs);

  /**
   * @brief Validates operands in `expr`
   */
  void validate_operands(ast::expression const& expr) const;
};

/**
 * @brief Collects lists of equality predicate literals in the AST expression, one list per input
 * table column. This is used in row group filtering based on bloom filters.
 */
class equality_literals_collector : public parquet_expression_simplifier {
 public:
  /**
   * @brief Collects the equality literals in `expr` that bloom filters can be queried for
   *
   * @param expr Filter expression to collect from
   * @param output_dtypes Output data types of the table columns
   * @param bloom_hash_mismatch_mask Boolean span indicating if output columns cannot use bloom
   * filters, or empty to skip the check
   */
  equality_literals_collector(ast::expression const& expr,
                              std::span<cudf::data_type const> output_dtypes,
                              std::span<bool const> bloom_hash_mismatch_mask = {});

  /**
   * @brief Returns vectors of collected literals and their comparison operators in the AST
   * expression, one per input table column
   *
   * @return A pair of vectors of collected literals and their comparison operators, one per input
   * table column
   */
  [[nodiscard]] std::pair<std::vector<std::vector<ast::literal*>>,
                          std::vector<std::vector<ast::ast_operator>>>
  get_literals_and_operators() &&;

  /**
   * @brief Whether the membership filter built from the collected literals can prune anything
   *
   * @return Whether any row groups can be pruned by the filter
   */
  [[nodiscard]] bool can_filter() const;

 protected:
  /**
   * @brief Constructs a collector without walking for derived classes
   */
  equality_literals_collector(std::span<cudf::data_type const> output_dtypes,
                              std::span<bool const> bloom_hash_mismatch_mask);

  /**
   * @brief Simplifies `expr` and collects literals and operators from it
   *
   * @param expr Filter expression to simplify and collect from
   */
  void collect(ast::expression const& expr);

  /**
   * @copydoc parquet_expression_simplifier::simplify_comparison
   *
   * A bloom filter only evaluates if a row group may be present, so we can only evaluate equality
   * comparisons against literals.
   */
  [[nodiscard]] simplified_expression_opt simplify_comparison(ast::ast_operator op,
                                                              ast::column_reference const& col_ref,
                                                              ast::literal const& literal) override;

  std::vector<std::vector<ast::literal*>> _literals;
  std::vector<std::vector<ast::ast_operator>> _operators;

 private:
  /**
   * @brief Collects literals and operators from the simplified expression
   *
   * @param simplified_expr Simplified expression whose leaves are `col op lit` comparisons
   */
  void collect_surviving_predicates(ast::expression const& simplified_expr);

  std::span<bool const> _bloom_hash_mismatch_mask;
  bool _can_filter{false};
};

/**
 * @brief Maps indices of (all or selected) columns to their names
 *
 * @param options Parquet reader options
 * @param schema_tree Parquet schema tree
 *
 * @return Map of column indices to their names
 */
[[nodiscard]] std::unordered_map<cudf::size_type, std::string> map_column_indices_to_names(
  cudf::io::parquet_reader_options const& options,
  std::span<SchemaElement const> schema_tree,
  bool case_sensitive_names);

/**
 * @brief Get the column names in expression object
 *
 * @param expr The optional expression object to get the column names from
 * @param skip_names The names of column names to skip in returned column names
 * @param options Reader options
 * @param schema_tree The schema tree describing the file structure
 * @return The column names present in expression object except the skip_names
 */
[[nodiscard]] std::vector<std::string> get_column_names_in_expression(
  std::optional<std::reference_wrapper<ast::expression const>> expr,
  std::vector<std::string> const& skip_names,
  cudf::io::parquet_reader_options const& options,
  std::vector<SchemaElement> const& schema_tree);

/**
 * @brief Filter table using the provided (StatsAST or BloomfilterAST) expression and
 * collect filtered row group indices
 *
 * @param ast_table Table of stats or bloom filter membership columns
 * @param ast_expr StatsAST or BloomfilterAST expression to filter with
 * @param input_row_group_indices Lists of input row groups to read, one per source
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Memory resources used for temporary allocations
 *
 * @return Collected filtered row group indices, one vector per source, if any. A std::nullopt if
 * all row groups are required or if the computed predicate is all nulls
 */
[[nodiscard]] std::optional<std::vector<std::vector<size_type>>> collect_filtered_row_group_indices(
  cudf::table_view ast_table,
  std::reference_wrapper<ast::expression const> ast_expr,
  std::span<std::vector<size_type> const> input_row_group_indices,
  cuda::stream_ref stream,
  cudf::memory_resources mr);

/**
 * @brief Whether column values of the physical `type` may be wider than `width` bytes
 */
[[nodiscard]] inline bool is_column_wider_than(Type const type,
                                               int32_t const type_length,
                                               std::size_t const width)
{
  switch (type) {
    case Type::INT32: return width < sizeof(int32_t);
    case Type::INT64: return width < sizeof(int64_t);
    case Type::FIXED_LEN_BYTE_ARRAY: return std::cmp_less(width, type_length);
    case Type::BYTE_ARRAY: return width < sizeof(__int128_t);
    default: return false;
  }
}

}  // namespace cudf::io::parquet::detail
