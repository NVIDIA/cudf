/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cudf/ast/expressions.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/export.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cuda/stream>

#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <vector>

/** @file
 * @brief Calls of consumer-supplied device functions from JIT expressions.
 */
namespace CUDF_EXPORT cudf {
namespace ast {
/**
 * @addtogroup expressions
 * @{
 */
namespace jit {

/**
 * @brief Declaration of a consumer-supplied device function.
 *
 * The function must have the following signature:
 * @code{.cpp}
 * extern "C" __device__ cudf::errc symbol(R* out, A... in);
 * @endcode
 *
 * Arguments are passed by value, including an empty argument list. When `is_null_aware` is YES,
 * both R and each A are wrapped in `cuda::std::optional`: the function receives nulls and may
 * produce nulls. Otherwise a null argument skips the call and produces null.
 *
 * The symbol must not conflict with a C-linkage function already declared by the generated
 * kernel or its headers, such as `transform` or `round`. Such conflicts cause JIT compilation
 * to fail with a conflicting declaration. Use a distinct symbol name, for example with a
 * consumer-specific prefix.
 *
 * STRING inputs and outputs use `cudf::string_view`. Returned views must refer to device memory
 * that remains valid while cuDF copies the strings into the output column. Views into input
 * strings are allowed.
 *
 * Decimal inputs retain their scales. For decimal outputs, only the representation is used;
 * the scale of the decimal value written by the function is ignored. Users must pass the
 * required output scale as an explicit argument and rescale the output representation as needed
 * to match the scale declared in `output_type`.
 *
 * Supply the modules defining the function when evaluating the expression or constructing a
 * transform program. Modules may define any number of functions and reference other modules.
 * Their signatures must match this declaration; a mismatch has undefined behavior. All calls to
 * a given symbol in a JIT kernel must declare the same output type, input types, and
 * `is_null_aware`, or evaluation throws `std::invalid_argument`. Decimal scales may differ,
 * since the device types do not carry them.
 *
 * Functions must be row-local, without warp collectives, shared memory, or synchronization.
 *
 * Pure functions return equal results for equal arguments and have no required side effects.
 * Equal pure calls may share one evaluation. Set `is_pure` to false for functions that read a
 * clock, mutable state, or otherwise require separate evaluations: separate calls of impure
 * functions are never merged. A call expression is evaluated once per row however often the
 * tree refers to it, so all references to it see the same result.
 *
 * Functions return SUCCESS, a libcudf error, or a user error in
 * [errc::USER_RESERVED_BEGIN, errc::USER_RESERVED_END). User codes are preserved by
 * `evaluation_error`. Returning an ABI-invalid status is undefined behavior.
 */
struct udf {
  std::string symbol;                         ///< Unmangled device function name
  bool is_pure                       = true;  ///< Whether equal calls may share an evaluation
  data_type output_type              = {};    ///< Type written through the output pointer
  std::vector<data_type> input_types = {};    ///< Argument types, in order
  null_aware is_null_aware           = null_aware::NO;  ///< Whether the ABI uses optional values

  /**
   * @brief Compares the symbol, signature, null handling, and purity of two UDF declarations.
   * @param other The declaration to compare
   * @return Whether both declarations are equal
   */
  bool operator==(udf const& other) const = default;
};

/// An intentional materialization boundary. Invoked once per AST node per Row IR evaluation.
/// The callback must return an owned column of the declared type and argument row count,
/// using the supplied stream and output memory resource. Distinct calls are never merged.
struct host_udf {
  std::string symbol;
  std::function<std::unique_ptr<column>(
    std::span<column_view const>, cuda::stream_ref, memory_resources)>
    function;
  data_type output_type{};
  std::vector<data_type> input_types;
};

/**
 * @brief Add a call of a consumer device function to a JIT expression tree.
 *
 * Calls fuse with surrounding operators. Under PROPAGATE, failures raise `evaluation_error`;
 * under NULLIFY, failing rows produce null.
 *
 * @param tree Expression tree receiving the call
 * @param function Declaration of the function to call
 * @param args Arguments matching the declared input types
 * @param error_policy How failing rows are handled
 * @param expression_id Caller identifier reported on evaluation failure
 * @return The created expression
 */
// The returned expression belongs to tree, independently of argument temporaries.
#if __has_cpp_attribute(gnu::no_dangling)
[[gnu::no_dangling]]
#endif
expression const& call(ast::tree& tree,
                       ast::jit::udf function,
                       std::vector<std::reference_wrapper<expression const>> args,
                       cudf::error_policy error_policy      = cudf::error_policy::PROPAGATE,
                       std::optional<int32_t> expression_id = std::nullopt);
/// Adds a host transform callback to the expression tree.
#if __has_cpp_attribute(gnu::no_dangling)
[[gnu::no_dangling]]
#endif
expression const& call(ast::tree&,
                       host_udf function,
                       std::vector<std::reference_wrapper<expression const>> arguments);

}  // namespace jit
/** @} */
}  // namespace ast
}  // namespace CUDF_EXPORT cudf
