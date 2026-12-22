/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cudf/ast/expressions.hpp>
#include <cudf/ast/jit/udf.hpp>
#include <cudf/detail/row_ir/opcode.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>

#include <cuda/stream>

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace cudf::ast::jit::detail {

struct operation : public ast::expression {
  /**
   * @brief Construct a new operation object with a target scale (for rescale and precision check
   * operations).
   * @param op The opcode for this operation
   * @param args The arguments for this operation
   * @param error_policy The error policy for this operation (only applicable for fallible
   * operations)
   * @param target_scale The target scale for this operation (only applicable for rescale and
   * precision check operations)
   * @param expression_id Caller identifier reported on evaluation failure
   */
  operation(cudf::detail::row_ir::opcode op,
            std::vector<std::reference_wrapper<expression const>> args,
            cudf::error_policy error_policy      = cudf::error_policy::PROPAGATE,
            std::optional<int32_t> target_scale  = std::nullopt,
            std::optional<int32_t> expression_id = std::nullopt)
    : expression{expression_id},
      op_{op},
      args_{std::move(args)},
      error_policy_{error_policy},
      target_scale_{target_scale}
  {
  }

  operation(operation const&)            = default;  //< Copy constructor
  operation(operation&&)                 = default;  //< Move constructor
  operation& operator=(operation const&) = default;  //< Copy assignment
  operation& operator=(operation&&)      = default;  //< Move assignment
  ~operation() override                  = default;  //< Destructor

  /**
   * @brief Get the opcode.
   *
   * @return The opcode
   */
  [[nodiscard]] cudf::detail::row_ir::opcode get_opcode() const { return op_; }

  /**
   * @brief Get the operands.
   *
   * @return Span of operands
   */
  [[nodiscard]] std::span<std::reference_wrapper<expression const> const> get_arguments() const
  {
    return args_;
  }

  /**
   * @brief Get the target scale for rescale and precision check operations.
   *
   * @return The target scale if applicable, std::nullopt otherwise
   */
  [[nodiscard]] std::optional<int32_t> get_target_scale() const { return target_scale_; }

  /**
   * @brief Whether this operation should nullify the output on error (e.g. overflow, divide by
   * zero)
   *
   * @return The error policy for this operation
   */
  [[nodiscard]] cudf::error_policy get_error_policy() const { return error_policy_; }

  /**
   * @copydoc expression::accept
   */
  cudf::size_type accept(cudf::ast::detail::expression_parser& visitor) const override;

  /**
   * @copydoc expression::accept
   */
  std::reference_wrapper<expression const> accept(
    cudf::ast::detail::expression_transformer& visitor) const override;

  [[nodiscard]] bool may_evaluate_null(table_view const& left,
                                       table_view const& right,
                                       cuda::stream_ref stream) const override;

  /**
   * @copydoc expression::accept
   */
  [[nodiscard]] std::unique_ptr<cudf::detail::row_ir::node> accept(
    cudf::detail::row_ir::ast_converter& visitor) const override;

 private:
  cudf::detail::row_ir::opcode op_;
  std::vector<std::reference_wrapper<expression const>> args_;
  cudf::error_policy error_policy_     = cudf::error_policy::PROPAGATE;
  std::optional<int32_t> target_scale_ = std::nullopt;
};

/**
 * @brief A call of a consumer-supplied device function, created by `cudf::ast::jit::call`.
 */
struct udf_call : public ast::expression {
  /**
   * @brief Construct a new udf_call object.
   * @param function The device function to call
   * @param args The arguments for this call
   * @param error_policy How a row whose call fails is handled
   * @param expression_id Caller identifier reported on evaluation failure
   */
  udf_call(ast::jit::udf function,
           std::vector<std::reference_wrapper<expression const>> args,
           cudf::error_policy error_policy,
           std::optional<int32_t> expression_id = std::nullopt)
    : expression{expression_id},
      function_{std::move(function)},
      args_{std::move(args)},
      error_policy_{error_policy}
  {
  }

  udf_call(udf_call const&)            = default;  //< Copy constructor
  udf_call(udf_call&&)                 = default;  //< Move constructor
  udf_call& operator=(udf_call const&) = default;  //< Copy assignment
  udf_call& operator=(udf_call&&)      = default;  //< Move assignment
  ~udf_call() override                 = default;  //< Destructor

  /**
   * @brief Get the device function this expression calls.
   *
   * @return The device function
   */
  [[nodiscard]] ast::jit::udf const& get_function() const { return function_; }

  /**
   * @brief Get the type of the value the function writes.
   *
   * @return The output type
   */
  [[nodiscard]] data_type get_output_type() const { return function_.output_type; }

  /**
   * @brief Get the arguments.
   *
   * @return Span of arguments
   */
  [[nodiscard]] std::span<std::reference_wrapper<expression const> const> get_arguments() const
  {
    return args_;
  }

  /**
   * @brief How a row whose call fails is handled.
   *
   * @return The error policy for this call
   */
  [[nodiscard]] cudf::error_policy get_error_policy() const { return error_policy_; }

  /**
   * @copydoc expression::accept
   */
  cudf::size_type accept(cudf::ast::detail::expression_parser& visitor) const override;

  /**
   * @copydoc expression::accept
   */
  std::reference_wrapper<expression const> accept(
    cudf::ast::detail::expression_transformer& visitor) const override;

  [[nodiscard]] bool may_evaluate_null(table_view const& left,
                                       table_view const& right,
                                       cuda::stream_ref stream) const override;

  /**
   * @copydoc expression::accept
   */
  [[nodiscard]] std::unique_ptr<cudf::detail::row_ir::node> accept(
    cudf::detail::row_ir::ast_converter& visitor) const override;

 private:
  ast::jit::udf function_;
  std::vector<std::reference_wrapper<expression const>> args_;
  cudf::error_policy error_policy_ = cudf::error_policy::PROPAGATE;
};

class host_call final : public expression {
 public:
  host_call(host_udf function, std::vector<std::reference_wrapper<expression const>> arguments)
    : function_(std::move(function)), arguments_(std::move(arguments))
  {
  }
  [[nodiscard]] host_udf const& function() const { return function_; }
  [[nodiscard]] auto const& arguments() const { return arguments_; }
  size_type accept(ast::detail::expression_parser&) const override;
  std::reference_wrapper<expression const> accept(
    ast::detail::expression_transformer&) const override;
  std::unique_ptr<cudf::detail::row_ir::node> accept(
    cudf::detail::row_ir::ast_converter&) const override;
  bool may_evaluate_null(table_view const&, table_view const&, cuda::stream_ref) const override;

 private:
  host_udf function_;
  std::vector<std::reference_wrapper<expression const>> arguments_;
};

}  // namespace cudf::ast::jit::detail
