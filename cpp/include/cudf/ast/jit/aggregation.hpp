/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cudf/ast/expressions.hpp>
#include <cudf/types.hpp>
#include <cudf/udf.hpp>
#include <cudf/utilities/export.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/span.hpp>

#include <cuda/stream>

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace CUDF_EXPORT cudf {
namespace ast::jit {

/// Aggregate expressions lowered by Row IR.
enum class aggregation_kind {
  ALL,
  ANY,
  BIT_AND,
  BIT_OR,
  BIT_XOR,
  COUNT,
  COUNT_DISTINCT,
  APPROX_COUNT_DISTINCT,
  VARIANCE,
  STDDEV,
  COVARIANCE,
  CORRELATION,
  MIN_BY,
  MAX_BY,
  M2,
  MAX,
  MEAN,
  MIN,
  MURMURHASH,
  SUM,
  XXHASH,
  DEVICE_UDAF,
  HOST_UDAF,
};

/// Handling of signed-integer and decimal sum overflow in the result type.
enum class overflow_policy {
  WRAP,     ///< Keep the wrapped sum (the default).
  NULLIFY,  ///< Return null if the sum overflows.
  ERROR     ///< Throw std::overflow_error if the sum overflows.
};

struct aggregation_options {
  /// Null policy for count, count_distinct, and hash aggregates.
  null_policy null_handling = null_policy::EXCLUDE;
  uint64_t seed             = 0;  ///< Initial seed for each row hash.
  int32_t ddof              = 1;  ///< Degrees of freedom for variance, stddev and covariance.
  overflow_policy overflow  = overflow_policy::WRAP;  ///< Sum overflow handling.
  int32_t precision =
    12;  ///< HyperLogLog precision bits, in [4,18]; sketch has 2^precision registers.
};

/// A device UDAF uses the existing reduction callback ABI. Its merge must be associative
/// and commutative; callbacks must not synchronize or retain row-local pointers.
/// Fragment descriptors and their bytes must remain alive throughout evaluation.
struct udaf {
  std::string initialize;
  std::string update;
  std::string merge;
  std::string finalize;
  std::string filter;
  std::vector<data_type> state_types;
  std::vector<data_type> input_types;
  std::vector<data_type> filter_input_types;
  data_type output_type{};
  null_aware is_null_aware = null_aware::NO;
  lto_fragments fragments{};
};

/// A batched host callback. Columns contain contiguous groups described by offsets.
/// Return one row per group using the supplied stream and output resource.
struct host_udaf {
  std::string symbol;
  std::function<std::unique_ptr<column>(
    std::span<column_view const>, device_span<size_type const>, cuda::stream_ref, memory_resources)>
    function;
  data_type output_type{};
  std::vector<data_type> input_types;
};

/// Base of Row IR aggregation expressions;
/// ordinary AST evaluators cannot evaluate an aggregation without a partition context.
class aggregation_expression : public expression {
 public:
  aggregation_expression(aggregation_kind kind,
                         std::vector<std::reference_wrapper<expression const>> arguments,
                         aggregation_options options = {});
  [[nodiscard]] aggregation_kind kind() const { return kind_; }
  [[nodiscard]] auto const& arguments() const { return arguments_; }
  [[nodiscard]] aggregation_options const& options() const { return options_; }
  [[nodiscard]] expression const* predicate() const { return predicate_; }
  [[nodiscard]] udaf const* device_function() const { return device_.get(); }
  [[nodiscard]] host_udaf const* host_function() const { return host_.get(); }
  [[nodiscard]] auto const& filter_arguments() const { return filter_arguments_; }

  size_type accept(ast::detail::expression_parser&) const override;
  std::reference_wrapper<expression const> accept(
    ast::detail::expression_transformer&) const override;
  std::unique_ptr<cudf::detail::row_ir::node> accept(
    cudf::detail::row_ir::ast_converter&) const override;
  bool may_evaluate_null(table_view const&, table_view const&, cuda::stream_ref) const override;

 protected:
  expression const* predicate_{};
  std::shared_ptr<udaf const> device_;
  std::shared_ptr<host_udaf const> host_;
  std::vector<std::reference_wrapper<expression const>> filter_arguments_;

 private:
  aggregation_kind kind_;
  std::vector<std::reference_wrapper<expression const>> arguments_;
  aggregation_options options_;
};

/// Applies a predicate before evaluating an aggregate's arguments. Null predicates exclude rows.
struct aggregation_filter final : aggregation_expression {
  aggregation_filter(aggregation_expression const&, expression const& predicate);
};

/// Describes the all aggregate.
struct all final : aggregation_expression {
  explicit all(expression const& value, aggregation_options options = {})
    : aggregation_expression(aggregation_kind::ALL, {value}, options)
  {
  }
};

/// Describes the any aggregate.
struct any final : aggregation_expression {
  explicit any(expression const& value, aggregation_options options = {})
    : aggregation_expression(aggregation_kind::ANY, {value}, options)
  {
  }
};

/// Bitwise AND over non-null integer values; empty/all-null inputs return null.
struct bit_and final : aggregation_expression {
  explicit bit_and(expression const& value)
    : aggregation_expression(aggregation_kind::BIT_AND, {value})
  {
  }
};

/// Bitwise OR over non-null integer values; empty/all-null inputs return null.
struct bit_or final : aggregation_expression {
  explicit bit_or(expression const& value)
    : aggregation_expression(aggregation_kind::BIT_OR, {value})
  {
  }
};

/// Bitwise XOR over non-null integer values; duplicates contribute repeatedly.
struct bit_xor final : aggregation_expression {
  explicit bit_xor(expression const& value)
    : aggregation_expression(aggregation_kind::BIT_XOR, {value})
  {
  }
};

/// Describes the count_distinct aggregate.
struct count_distinct final : aggregation_expression {
  explicit count_distinct(expression const& value, aggregation_options options = {})
    : aggregation_expression(aggregation_kind::COUNT_DISTINCT, {value}, options)
  {
  }
};

/// HyperLogLog++ distinct estimate (INT64). Nulls follow null_handling; NaNs compare equal.
struct approx_count_distinct final : aggregation_expression {
  explicit approx_count_distinct(expression const& value, aggregation_options options = {})
    : aggregation_expression(aggregation_kind::APPROX_COUNT_DISTINCT, {value}, options)
  {
  }
};

/// Describes the m2 aggregate.
struct m2 final : aggregation_expression {
  explicit m2(expression const& value, aggregation_options options = {})
    : aggregation_expression(aggregation_kind::M2, {value}, options)
  {
  }
};

/// Variance; ddof=1 computes sample variance and ddof=0 population variance.
struct variance final : aggregation_expression {
  explicit variance(expression const& value, int32_t ddof = 1)
    : aggregation_expression(aggregation_kind::VARIANCE, {value}, {.ddof = ddof})
  {
  }
};

/// Standard deviation with the same degrees-of-freedom convention as variance.
struct stddev final : aggregation_expression {
  explicit stddev(expression const& value, int32_t ddof = 1)
    : aggregation_expression(aggregation_kind::STDDEV, {value}, {.ddof = ddof})
  {
  }
};

/// Covariance over rows where both arguments are valid.
struct covariance final : aggregation_expression {
  covariance(expression const& x, expression const& y, int32_t ddof = 1)
    : aggregation_expression(aggregation_kind::COVARIANCE, {x, y}, {.ddof = ddof})
  {
  }
};

/// Pearson correlation over rows where both arguments are valid.
struct correlation final : aggregation_expression {
  correlation(expression const& x, expression const& y)
    : aggregation_expression(aggregation_kind::CORRELATION, {x, y})
  {
  }
};

/// Value at the minimum non-null ordering value; ties select the first input row.
struct min_by final : aggregation_expression {
  min_by(expression const& value, expression const& order)
    : aggregation_expression(aggregation_kind::MIN_BY, {value, order})
  {
  }
};

/// Value at the maximum non-null ordering value; ties select the first input row.
struct max_by final : aggregation_expression {
  max_by(expression const& value, expression const& order)
    : aggregation_expression(aggregation_kind::MAX_BY, {value, order})
  {
  }
};

/// Describes the max aggregate.
struct max final : aggregation_expression {
  explicit max(expression const& value, aggregation_options options = {})
    : aggregation_expression(aggregation_kind::MAX, {value}, options)
  {
  }
};

/// Describes the mean aggregate.
struct mean final : aggregation_expression {
  explicit mean(expression const& value, aggregation_options options = {})
    : aggregation_expression(aggregation_kind::MEAN, {value}, options)
  {
  }
};

/// Describes the min aggregate.
struct min final : aggregation_expression {
  explicit min(expression const& value, aggregation_options options = {})
    : aggregation_expression(aggregation_kind::MIN, {value}, options)
  {
  }
};

/// Describes the sum aggregate.
struct sum final : aggregation_expression {
  explicit sum(expression const& value, aggregation_options options = {})
    : aggregation_expression(aggregation_kind::SUM, {value}, options)
  {
  }
  sum(expression const& value, overflow_policy policy)
    : sum(value, aggregation_options{.overflow = policy})
  {
  }
};

/// Describes the murmurhash aggregate.
struct murmurhash final : aggregation_expression {
  explicit murmurhash(expression const& value, aggregation_options options = {})
    : aggregation_expression(aggregation_kind::MURMURHASH, {value}, options)
  {
  }
};

/// Describes the xxhash aggregate.
struct xxhash final : aggregation_expression {
  explicit xxhash(expression const& value, aggregation_options options = {})
    : aggregation_expression(aggregation_kind::XXHASH, {value}, options)
  {
  }
};

/// Counts rows, valid values, or all values according to the selected null policy.
struct count final : aggregation_expression {
  count() : aggregation_expression(aggregation_kind::COUNT, {}) {}
  explicit count(expression const& value, null_policy policy = null_policy::EXCLUDE)
    : aggregation_expression(aggregation_kind::COUNT, {value}, {.null_handling = policy})
  {
  }
};

/// Adds a call of a device UDAF. Argument declarations must match the reduction ABI.
#if __has_cpp_attribute(gnu::no_dangling)
[[gnu::no_dangling]]
#endif
expression const& call(ast::tree&,
                       udaf function,
                       std::vector<std::reference_wrapper<expression const>> arguments,
                       std::vector<std::reference_wrapper<expression const>> filter_arguments = {});
/// Adds a batched host aggregation and an intentional materialization boundary.
#if __has_cpp_attribute(gnu::no_dangling)
[[gnu::no_dangling]]
#endif
expression const& call(ast::tree&,
                       host_udaf function,
                       std::vector<std::reference_wrapper<expression const>> arguments);

}  // namespace ast::jit
}  // namespace CUDF_EXPORT cudf
