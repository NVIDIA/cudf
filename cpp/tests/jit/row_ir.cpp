/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "jit/row_ir.hpp"

#include "cudf_test/column_wrapper.hpp"

#include <cudf_test/debug_utilities.hpp>
#include <cudf_test/testing_main.hpp>
#include <cudf_test/type_lists.hpp>

#include <cudf/ast/jit/udf.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/detail/row_ir.hpp>
#include <cudf/transform.hpp>
#include <cudf/udf.hpp>
#include <cudf/utilities/evaluation_error.hpp>

#include <cuda/buffer>
#include <cuda/iterator>

#include <algorithm>
#include <array>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <vector>

namespace row_ir = cudf::detail::row_ir;

TEST(EvaluationStatusTest, PackingAndPriority)
{
  using namespace cudf::detail;
  using cudf::errc;
  using cudf::size_type;
  static_assert(sizeof(packed_evaluation_status) == sizeof(uint64_t));
  static_assert(sizeof(errc) == sizeof(int32_t));
  auto pack = [](errc code, size_type row, uint16_t op) {
    return evaluation_status::make(evaluation_status::make_error(code, op), row);
  };
  auto const last_user = static_cast<errc>(static_cast<int32_t>(errc::USER_RESERVED_END) - 1);
  for (auto code :
       {errc::DIVISION_BY_ZERO, errc::ARITHMETIC_OVERFLOW, errc::USER_RESERVED_BEGIN, last_user}) {
    for (auto row : {size_type{-1}, size_type{0}, std::numeric_limits<size_type>::max() - 1}) {
      for (auto op : {uint16_t{0}, uint16_t{65535}}) {
        auto const status = evaluation_status::unpack(pack(code, row, op));
        EXPECT_EQ(status.error_code, code);
        EXPECT_EQ(status.row_index, row);
        EXPECT_EQ(status.op_index, op);
      }
    }
  }
  std::array ordered{pack(errc::DIVISION_BY_ZERO, 0, 0),
                     pack(errc::ARITHMETIC_OVERFLOW, 0, 0),
                     pack(errc::USER_RESERVED_BEGIN, 0, 0),
                     pack(errc::DIVISION_BY_ZERO, 0, 1),
                     pack(errc::DIVISION_BY_ZERO, 1, 0),
                     pack(errc::DIVISION_BY_ZERO, -1, 0),
                     evaluation_status::success};
  for (size_t i = 1; i < ordered.size(); ++i) {
    EXPECT_LT(ordered[i - 1], ordered[i]);
  }
  EXPECT_EQ(pack(errc::SUCCESS, 42, 3), evaluation_status::success);
  auto const success = evaluation_status::unpack(evaluation_status::success);
  EXPECT_EQ(success.error_code, errc::SUCCESS);
  EXPECT_EQ(success.row_index, -1);
  EXPECT_EQ(success.op_index, 0);
  auto const plain =
    evaluation_status::unpack(evaluation_status::make(errc::ARITHMETIC_OVERFLOW, 42));
  EXPECT_EQ(plain.row_index, 42);
  EXPECT_EQ(plain.op_index, 0);
  cudf::evaluation_error const error{errc::DIVISION_BY_ZERO, "division failed"};
  EXPECT_FALSE(error.row_index().has_value());
  EXPECT_FALSE(error.op_name().has_value());
  EXPECT_FALSE(error.op().has_value());
  EXPECT_FALSE(error.expression_id().has_value());
}

TEST(RowIRCompilationTest, NullableUdfTypesAndErrors)
{
  std::vector<cudf::type_id> types(cudf::test::all_type_ids.begin(),
                                   cudf::test::all_type_ids.end());
  types.push_back(cudf::type_id::STRING);
  // Lowering needs only metadata; the mask marks these empty views as nullable.
  cuda::device_buffer<cudf::bitmask_type> mask{
    cudf::get_default_stream(), cudf::get_current_device_resource_ref(), 1, cuda::no_init};
  std::vector<cudf::column_view> columns;
  std::vector<std::reference_wrapper<cudf::ast::expression const>> expressions;
  cudf::ast::tree tree;
  for (auto const type : types) {
    columns.emplace_back(cudf::data_type{type}, 0, nullptr, mask.data(), 0);
    expressions.emplace_back(
      tree.push(cudf::ast::column_reference{static_cast<cudf::size_type>(expressions.size())}));
  }
  auto const integer_index =
    std::distance(types.begin(), std::find(types.begin(), types.end(), cudf::type_id::INT32));
  auto const& integer = expressions[integer_index].get();
  for (auto op : {cudf::ast::jit::op::ADD_OVERFLOW, cudf::ast::jit::op::DIV_OVERFLOW}) {
    for (auto policy : {cudf::error_policy::PROPAGATE, cudf::error_policy::NULLIFY}) {
      expressions.emplace_back(cudf::ast::jit::operation(tree, op, {integer, integer}, policy));
    }
  }
  cudf::table_view table{columns};
  auto const args = row_ir::lower_transform(row_ir::target::CUDA,
                                            expressions,
                                            {},
                                            table,
                                            {},
                                            "nullable_udf",
                                            cudf::get_default_stream(),
                                            cudf::get_current_device_resource_ref());
  EXPECT_EQ(args.is_null_aware, cudf::null_aware::YES);
  EXPECT_EQ(args.inputs.size(), types.size());
  ASSERT_EQ(args.outputs.size(), types.size() + 4);
  for (std::size_t i = 0; i < types.size(); ++i) {
    EXPECT_EQ(args.outputs[i].type.id(), types[i]);
  }
  EXPECT_EQ(args.error_operator_map.size(), 2);
  for (auto const& output : args.outputs) {
    EXPECT_EQ(output.nullability, cudf::output_nullability::PRESERVE);
  }
  auto const source   = std::string{R"CUDA(#include <cudf/detail/row_ir/includes.hpp>
#pragma nv_hdrstop
)CUDA"} + args.udf;
  auto const fragment = cudf::compile_cuda_to_lto_ir(source.c_str(), {}, {}, {});
  EXPECT_EQ(fragment.view().type, cudf::lto_binary_type::LTO_IR);
  EXPECT_FALSE(fragment.view().data.empty());
}

struct RowIRCudaCodeGenTest : public ::testing::Test {
  std::unique_ptr<cudf::column> f32 =
    cudf::test::fixed_width_column_wrapper<float>({1.0f, 2.0f, 3.0f}).release();
  std::unique_ptr<cudf::column> f64 =
    cudf::test::fixed_width_column_wrapper<double>({1.0, 2.0, 3.0}).release();
  std::unique_ptr<cudf::column> d32 =
    cudf::test::fixed_point_column_wrapper<int32_t>({1, 2, 3}, numeric::scale_type{2}).release();
  std::unique_ptr<cudf::column> i32 =
    cudf::test::fixed_width_column_wrapper<int32_t>({1, 2, 3}).release();
  std::unique_ptr<cudf::column> b8 =
    cudf::test::fixed_width_column_wrapper<bool>({true, false, true}).release();
  cudf::table_view table = cudf::table_view({*f32, *f64, *d32, *i32});
};

TEST_F(RowIRCudaCodeGenTest, GetInput)
{
  row_ir::target_info target_info{row_ir::target::CUDA};

  {
    row_ir::instance_context ctx{cudf::get_default_stream(),
                                 cudf::get_current_device_resource_ref()};
    [[maybe_unused]] auto in0 = ctx.add_input(*i32);
    row_ir::code_sink sink;
    row_ir::node get_input_0{row_ir::input_reference{0}};
    get_input_0.instantiate(ctx);
    get_input_0.emit_code(ctx, target_info, sink);

    auto expected_code = "int32_t tmp_0 = in_0;\n";

    EXPECT_EQ(sink.get_code(), expected_code);
  }

  {
    row_ir::instance_context ctx{cudf::get_default_stream(),
                                 cudf::get_current_device_resource_ref()};
    row_ir::code_sink sink;
    [[maybe_unused]] auto in0 = ctx.add_input(*i32);
    [[maybe_unused]] auto in1 = ctx.add_input(*f32);
    row_ir::node get_input_1{row_ir::input_reference{1}};
    get_input_1.instantiate(ctx);
    get_input_1.emit_code(ctx, target_info, sink);

    auto expected_null_code = "float tmp_0 = in_1;\n";

    EXPECT_EQ(sink.get_code(), expected_null_code);
  }
}

TEST_F(RowIRCudaCodeGenTest, SetOutput)
{
  row_ir::target_info target_info{row_ir::target::CUDA};

  {
    row_ir::instance_context ctx{cudf::get_default_stream(),
                                 cudf::get_current_device_resource_ref()};

    [[maybe_unused]] auto in0  = ctx.add_input(*i32);
    [[maybe_unused]] auto in1  = ctx.add_input(*f32);
    [[maybe_unused]] auto out0 = ctx.add_output();
    [[maybe_unused]] auto out1 = ctx.add_output();
    row_ir::code_sink sink;
    row_ir::node set_output_0{row_ir::output_reference{0},
                              row_ir::node{row_ir::input_reference{0}}};
    set_output_0.instantiate(ctx);
    set_output_0.emit_code(ctx, target_info, sink);

    auto expected_code =
      R"***(int32_t tmp_0 = in_0;
int32_t tmp_1 = tmp_0;
*out_0 = tmp_1;
)***";

    EXPECT_EQ(sink.get_code(), expected_code);
  }

  {
    row_ir::instance_context ctx{cudf::get_default_stream(),
                                 cudf::get_current_device_resource_ref()};
    row_ir::code_sink sink;
    [[maybe_unused]] auto in0  = ctx.add_input(*i32);
    [[maybe_unused]] auto in1  = ctx.add_input(*f32);
    [[maybe_unused]] auto out0 = ctx.add_output();
    [[maybe_unused]] auto out1 = ctx.add_output();
    row_ir::node set_output_1{row_ir::output_reference{1},
                              row_ir::node{row_ir::input_reference{1}}};
    set_output_1.instantiate(ctx);
    set_output_1.emit_code(ctx, target_info, sink);

    auto expected_code =
      R"***(float tmp_0 = in_1;
float tmp_1 = tmp_0;
*out_1 = tmp_1;
)***";

    EXPECT_EQ(sink.get_code(), expected_code);
  }
}

TEST_F(RowIRCudaCodeGenTest, UnaryOperation)
{
  row_ir::target_info target_info{row_ir::target::CUDA};

  {
    row_ir::instance_context ctx{cudf::get_default_stream(),
                                 cudf::get_current_device_resource_ref()};
    [[maybe_unused]] auto in0 = ctx.add_input(*i32);
    [[maybe_unused]] auto in1 = ctx.add_input(*f32);

    row_ir::code_sink sink;
    row_ir::node op{row_ir::opcode::IDENTITY,
                    std::nullopt,
                    cudf::error_policy::PROPAGATE,
                    row_ir::node{row_ir::input_reference{0}}};
    op.instantiate(ctx);
    op.emit_code(ctx, target_info, sink);

    auto expected_code =
      R"***(int32_t tmp_0 = in_0;
int32_t tmp_1 = cudf::detail::row_ir::evaluate<cudf::detail::row_ir::opcode::IDENTITY, cudf::error_policy::PROPAGATE>(tmp_0);
)***";

    EXPECT_EQ(sink.get_code(), expected_code);
  }

  {
    row_ir::instance_context ctx{cudf::get_default_stream(),
                                 cudf::get_current_device_resource_ref()};
    [[maybe_unused]] auto in0 = ctx.add_input(*i32);
    [[maybe_unused]] auto in1 = ctx.add_input(*d32);
    row_ir::code_sink sink;
    row_ir::node op{row_ir::opcode::IDENTITY,
                    std::nullopt,
                    cudf::error_policy::PROPAGATE,
                    row_ir::node{row_ir::input_reference{1}}};
    op.instantiate(ctx);
    op.emit_code(ctx, target_info, sink);

    auto expected_null_code =
      R"***(numeric::decimal32 tmp_0 = in_1;
numeric::decimal32 tmp_1 = cudf::detail::row_ir::evaluate<cudf::detail::row_ir::opcode::IDENTITY, cudf::error_policy::PROPAGATE>(tmp_0);
)***";

    EXPECT_EQ(sink.get_code(), expected_null_code);
  }
}

TEST_F(RowIRCudaCodeGenTest, BinaryOperation)
{
  row_ir::target_info target_info{row_ir::target::CUDA};

  {
    row_ir::instance_context ctx{cudf::get_default_stream(),
                                 cudf::get_current_device_resource_ref()};
    [[maybe_unused]] auto in0 = ctx.add_input(*i32);
    [[maybe_unused]] auto in1 = ctx.add_input(*d32);
    row_ir::code_sink sink;
    row_ir::node op{row_ir::opcode::ADD,
                    std::nullopt,
                    cudf::error_policy::PROPAGATE,
                    row_ir::node{row_ir::input_reference{0}},
                    row_ir::node{row_ir::input_reference{0}}};
    op.instantiate(ctx);
    op.emit_code(ctx, target_info, sink);

    auto expected_code =
      R"***(int32_t tmp_0 = in_0;
int32_t tmp_1 = cudf::detail::row_ir::evaluate<cudf::detail::row_ir::opcode::ADD, cudf::error_policy::PROPAGATE>(tmp_0, tmp_0);
)***";

    EXPECT_EQ(sink.get_code(), expected_code);
  }

  {
    row_ir::instance_context ctx{cudf::get_default_stream(),
                                 cudf::get_current_device_resource_ref()};
    [[maybe_unused]] auto in0 = ctx.add_input(*i32);
    [[maybe_unused]] auto in1 = ctx.add_input(*d32);
    row_ir::code_sink sink;
    row_ir::node op{row_ir::opcode::ADD,
                    std::nullopt,
                    cudf::error_policy::PROPAGATE,
                    row_ir::node{row_ir::input_reference{1}},
                    row_ir::node{row_ir::input_reference{1}}};
    op.instantiate(ctx);
    op.emit_code(ctx, target_info, sink);

    auto expected_null_code =
      R"***(numeric::decimal32 tmp_0 = in_1;
numeric::decimal32 tmp_1 = cudf::detail::row_ir::evaluate<cudf::detail::row_ir::opcode::ADD, cudf::error_policy::PROPAGATE>(tmp_0, tmp_0);
)***";

    EXPECT_EQ(sink.get_code(), expected_null_code);
  }
}

TEST_F(RowIRCudaCodeGenTest, BinaryOperationOverflow)
{
  row_ir::target_info target_info{row_ir::target::CUDA};

  {
    row_ir::instance_context ctx{cudf::get_default_stream(),
                                 cudf::get_current_device_resource_ref()};
    [[maybe_unused]] auto in0 = ctx.add_input(*i32);
    [[maybe_unused]] auto in1 = ctx.add_input(*d32);
    row_ir::code_sink sink;
    row_ir::node op{row_ir::opcode::ADD_OVERFLOW,
                    std::nullopt,
                    cudf::error_policy::PROPAGATE,
                    row_ir::node{row_ir::input_reference{0}},
                    row_ir::node{row_ir::input_reference{0}}};
    op.instantiate(ctx);
    op.emit_code(ctx, target_info, sink);

    auto expected_code =
      R"***(int32_t tmp_0 = in_0;
CUDF_ROW_IR_PROPAGATE_ERROR(int32_t, tmp_1, 0, cudf::detail::row_ir::evaluate<cudf::detail::row_ir::opcode::ADD_OVERFLOW, cudf::error_policy::PROPAGATE>(tmp_0, tmp_0));
)***";

    EXPECT_EQ(sink.get_code(), expected_code);
  }

  {
    row_ir::instance_context ctx{cudf::get_default_stream(),
                                 cudf::get_current_device_resource_ref()};
    ctx.set_has_nulls(true);  // needed for error_policy::NULLIFY
    [[maybe_unused]] auto in0 = ctx.add_input(*i32);
    [[maybe_unused]] auto in1 = ctx.add_input(*d32);
    row_ir::code_sink sink;
    row_ir::node op{row_ir::opcode::ADD_OVERFLOW,
                    std::nullopt,
                    cudf::error_policy::NULLIFY,
                    row_ir::node{row_ir::input_reference{0}},
                    row_ir::node{row_ir::input_reference{0}}};
    op.instantiate(ctx);
    op.emit_code(ctx, target_info, sink);

    auto expected_code =
      R"***(cuda::std::optional<int32_t> tmp_0 = in_0;
cuda::std::optional<int32_t> tmp_1 = cudf::detail::row_ir::evaluate<cudf::detail::row_ir::opcode::ADD_OVERFLOW, cudf::error_policy::NULLIFY>(tmp_0, tmp_0);
)***";

    EXPECT_EQ(sink.get_code(), expected_code);
  }
}

TEST_F(RowIRCudaCodeGenTest, VectorLengthOperation)
{
  row_ir::target_info target_info{row_ir::target::CUDA};

  auto length_operation = [&](int32_t input0, int32_t input1, int32_t output) {
    // This function generates the IR for the vector length operation:
    // length(v) = sqrt(x^2 + y^2)
    // where v = (x, y) and v is a 2D vector.
    auto x2 = row_ir::node(row_ir::opcode::MUL,
                           std::nullopt,
                           cudf::error_policy::PROPAGATE,
                           row_ir::node{row_ir::input_reference{input0}},
                           row_ir::node{row_ir::input_reference{input0}});

    auto y2 = row_ir::node(row_ir::opcode::MUL,
                           std::nullopt,
                           cudf::error_policy::PROPAGATE,
                           row_ir::node{row_ir::input_reference{input1}},
                           row_ir::node{row_ir::input_reference{input1}});

    auto sum = row_ir::node(row_ir::opcode::ADD,
                            std::nullopt,
                            cudf::error_policy::PROPAGATE,
                            std::move(x2),
                            std::move(y2));

    auto length = row_ir::node(
      row_ir::opcode::SQRT, std::nullopt, cudf::error_policy::PROPAGATE, std::move(sum));

    return row_ir::node(row_ir::output_reference{0}, std::move(length));
  };

  {
    row_ir::instance_context ctx{cudf::get_default_stream(),
                                 cudf::get_current_device_resource_ref()};
    [[maybe_unused]] auto in0  = ctx.add_input(*f64);
    [[maybe_unused]] auto in1  = ctx.add_input(*f64);
    [[maybe_unused]] auto out0 = ctx.add_output();
    row_ir::code_sink sink;

    auto expr_ir = length_operation(0, 1, 0);
    expr_ir.instantiate(ctx);
    expr_ir.emit_code(ctx, target_info, sink);

    auto expected_code =
      R"***(double tmp_0 = in_0;
double tmp_1 = cudf::detail::row_ir::evaluate<cudf::detail::row_ir::opcode::MUL, cudf::error_policy::PROPAGATE>(tmp_0, tmp_0);
double tmp_2 = in_1;
double tmp_3 = cudf::detail::row_ir::evaluate<cudf::detail::row_ir::opcode::MUL, cudf::error_policy::PROPAGATE>(tmp_2, tmp_2);
double tmp_4 = cudf::detail::row_ir::evaluate<cudf::detail::row_ir::opcode::ADD, cudf::error_policy::PROPAGATE>(tmp_1, tmp_3);
double tmp_5 = cudf::detail::row_ir::evaluate<cudf::detail::row_ir::opcode::SQRT, cudf::error_policy::PROPAGATE>(tmp_4);
double tmp_6 = tmp_5;
*out_0 = tmp_6;
)***";

    EXPECT_EQ(sink.get_code(), expected_code);
  }
}

TEST_F(RowIRCudaCodeGenTest, AstConversionBasic)
{
  cudf::ast::tree ast_tree;
  auto forty_two = cudf::numeric_scalar(42);
  auto& column_ref =
    ast_tree.push(cudf::ast::column_reference{0, cudf::ast::table_reference::LEFT});
  auto& forty_two_literal = ast_tree.push(cudf::ast::literal{forty_two});
  auto& add_op            = ast_tree.push(
    cudf::ast::operation{cudf::ast::ast_operator::ADD, forty_two_literal, column_ref});

  auto column = cudf::test::fixed_width_column_wrapper<int32_t>({69, 69, 69, 69, 69, 69}).release();

  auto expected_iter = cuda::constant_iterator{69 + 42};
  auto expected =
    cudf::test::fixed_width_column_wrapper<int32_t>(expected_iter, expected_iter + column->size());

  std::array<std::reference_wrapper<cudf::ast::expression const>, 1> output_expressions{add_op};
  auto transform_args = row_ir::lower_transform(row_ir::target::CUDA,
                                                output_expressions,
                                                {},
                                                cudf::table_view{{*column}},
                                                cudf::table_view{},
                                                "expression",
                                                cudf::get_default_stream(),
                                                cudf::get_current_device_resource_ref());

  EXPECT_EQ(transform_args.udf_expression, "expression");
  EXPECT_EQ(transform_args.row_size, column->size());
  ASSERT_EQ(transform_args.scalar_columns.size(), 1);
  ASSERT_EQ(transform_args.scalar_columns[0]->view().size(), 1);
  EXPECT_EQ(transform_args.source_type, cudf::udf_source_type::CUDA);
  EXPECT_EQ(transform_args.is_null_aware, cudf::null_aware::NO);
  EXPECT_EQ(transform_args.outputs.size(), 1);
  EXPECT_EQ(transform_args.outputs[0].nullability, cudf::output_nullability::ALL_VALID);
  EXPECT_EQ(transform_args.outputs[0].type, cudf::data_type{cudf::type_id::INT32});
  ASSERT_EQ(transform_args.inputs.size(), 2);

  /// The first input should be a scalar value of 42
  ASSERT_TRUE(std::holds_alternative<cudf::scalar_column_view>(transform_args.inputs[0]));
  EXPECT_EQ(std::get<cudf::scalar_column_view>(transform_args.inputs[0]).type(),
            cudf::data_type{cudf::type_id::INT32});
  EXPECT_EQ(std::get<cudf::scalar_column_view>(transform_args.inputs[0]).null_count(), 0);

  /// The input column should be the second column in the transform args
  ASSERT_TRUE(std::holds_alternative<cudf::column_view>(transform_args.inputs[1]));
  ASSERT_EQ(std::get<cudf::column_view>(transform_args.inputs[1]).size(), column->size());
  EXPECT_EQ(std::get<cudf::column_view>(transform_args.inputs[1]).type(), column->type());
  EXPECT_EQ(std::get<cudf::column_view>(transform_args.inputs[1]).null_count(),
            column->null_count());

  auto expected_udf =
    R"***(__device__ cudf::errc expression(int32_t* out_0, int32_t in_0, int32_t in_1)
{
int32_t tmp_0 = in_0;
int32_t tmp_1 = in_1;
int32_t tmp_2 = cudf::detail::row_ir::evaluate<cudf::detail::row_ir::opcode::ADD, cudf::error_policy::PROPAGATE>(tmp_0, tmp_1);
int32_t tmp_3 = tmp_2;
*out_0 = tmp_3;
return cudf::errc::SUCCESS;
})***";

  EXPECT_EQ(transform_args.udf, expected_udf);

  auto result = cudf::transform(transform_args.udf,
                                transform_args.source_type,
                                transform_args.is_null_aware,
                                transform_args.user_data,
                                transform_args.inputs,
                                transform_args.outputs,
                                std::move(transform_args.string_offsets),
                                transform_args.row_size);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result->get_column(0).view());
}

TEST_F(RowIRCudaCodeGenTest, FilterPredicate)
{
  row_ir::target_info target_info{row_ir::target::CUDA};

  {
    row_ir::instance_context ctx{cudf::get_default_stream(),
                                 cudf::get_current_device_resource_ref()};
    [[maybe_unused]] auto in0 = ctx.add_input(*b8);
    row_ir::code_sink sink;
    row_ir::node filter_predicate(row_ir::opcode::PREDICATE,
                                  std::nullopt,
                                  cudf::error_policy::PROPAGATE,
                                  row_ir::node{row_ir::input_reference{0}});
    filter_predicate.instantiate(ctx);
    filter_predicate.emit_code(ctx, target_info, sink);

    auto expected_code = R"***(bool tmp_0 = in_0;
bool tmp_1 = cudf::detail::row_ir::evaluate<cudf::detail::row_ir::opcode::PREDICATE, cudf::error_policy::PROPAGATE>(tmp_0);
)***";

    EXPECT_EQ(sink.get_code(), expected_code);
  }

  {
    row_ir::instance_context ctx{cudf::get_default_stream(),
                                 cudf::get_current_device_resource_ref()};
    [[maybe_unused]] auto in0 = ctx.add_input(*b8);
    row_ir::code_sink sink;
    row_ir::node filter_predicate(row_ir::opcode::PREDICATE,
                                  std::nullopt,
                                  cudf::error_policy::PROPAGATE,
                                  row_ir::node{row_ir::input_reference{0}});
    ctx.set_has_nulls(true);
    filter_predicate.instantiate(ctx);
    filter_predicate.emit_code(ctx, target_info, sink);

    auto expected_code = R"***(cuda::std::optional<bool> tmp_0 = in_0;
cuda::std::optional<bool> tmp_1 = cudf::detail::row_ir::evaluate<cudf::detail::row_ir::opcode::PREDICATE, cudf::error_policy::PROPAGATE>(tmp_0);
)***";

    EXPECT_EQ(sink.get_code(), expected_code);
  }
}

TEST_F(RowIRCudaCodeGenTest, CrossOutputCSE)
{
  auto ref = cudf::ast::column_reference{3};
  auto sum = cudf::ast::operation{cudf::ast::ast_operator::ADD, ref, ref};
  auto mul = cudf::ast::operation{cudf::ast::ast_operator::MUL, sum, ref};
  auto sub = cudf::ast::operation{cudf::ast::ast_operator::SUB, sum, ref};
  std::array<std::reference_wrapper<cudf::ast::expression const>, 2> expressions{mul, sub};

  row_ir::ast_converter converter{
    cudf::get_default_stream(), cudf::get_current_device_resource_ref(), table, {}};
  auto const& [code, null_aware, nullability] =
    converter.generate_code(row_ir::target::CUDA, expressions, "compute_operation");

  auto expected_code =
    R"***(__device__ cudf::errc compute_operation(int32_t* out_0, int32_t* out_1, int32_t in_0)
{
int32_t tmp_0 = in_0;
int32_t tmp_1 = cudf::detail::row_ir::evaluate<cudf::detail::row_ir::opcode::ADD, cudf::error_policy::PROPAGATE>(tmp_0, tmp_0);
int32_t tmp_2 = cudf::detail::row_ir::evaluate<cudf::detail::row_ir::opcode::MUL, cudf::error_policy::PROPAGATE>(tmp_1, tmp_0);
int32_t tmp_3 = tmp_2;
*out_0 = tmp_3;
int32_t tmp_4 = cudf::detail::row_ir::evaluate<cudf::detail::row_ir::opcode::SUB, cudf::error_policy::PROPAGATE>(tmp_1, tmp_0);
int32_t tmp_5 = tmp_4;
*out_1 = tmp_5;
return cudf::errc::SUCCESS;
})***";

  EXPECT_EQ(code, expected_code);
  EXPECT_EQ(null_aware, cudf::null_aware::NO);
  EXPECT_EQ(nullability.size(), 2);
}

TEST_F(RowIRCudaCodeGenTest, ExpressionIdsPreserveCSE)
{
  using namespace cudf::ast;
  using enum jit::op;
  using enum cudf::error_policy;
  auto generate = [&](int32_t first_id, int32_t second_id) {
    tree tree;
    column_reference ref{3};
    auto divide = [&](int32_t id) -> expression const& {
      return jit::operation(tree, DIV_OVERFLOW, {ref, ref}, PROPAGATE, std::nullopt, id);
    };
    std::reference_wrapper<expression const> expressions[]{divide(first_id), divide(second_id)};
    return row_ir::lower_transform(row_ir::target::CUDA,
                                   expressions,
                                   {},
                                   table,
                                   {},
                                   "compute_operation",
                                   cudf::get_default_stream(),
                                   cudf::get_current_device_resource_ref());
  };
  auto original  = generate(17, 23);
  auto relabeled = generate(41, 53);
  ASSERT_EQ(original.error_operator_map.size(), 1);
  ASSERT_EQ(relabeled.error_operator_map.size(), 1);
  EXPECT_EQ(original.error_operator_map[0].expression_id, 17);
  EXPECT_EQ(relabeled.error_operator_map[0].expression_id, 41);
  EXPECT_EQ(std::get<row_ir::opcode>(original.error_operator_map[0].op),
            row_ir::opcode::DIV_OVERFLOW);
  EXPECT_EQ(original.udf, relabeled.udf);
}

TEST_F(RowIRCudaCodeGenTest, UdfCallCSE)
{
  // An LTO callee is declared before the generated function, which keeps its own name. Equal calls
  // of a pure callee share one evaluation; separate calls of an impure one are never merged, but
  // one call referred to twice is evaluated once.
  auto ref      = cudf::ast::column_reference{3};
  auto code_for = [&](bool is_pure, bool one_call) {
    auto const function = cudf::ast::jit::udf{
      "f", is_pure, cudf::data_type{cudf::type_id::INT32}, {cudf::data_type{cudf::type_id::INT32}}};
    auto tree = cudf::ast::tree{};
    auto& one = cudf::ast::jit::call(tree, function, {ref});
    auto& two = one_call ? one : cudf::ast::jit::call(tree, function, {ref});
    auto& sum = tree.push(cudf::ast::operation{cudf::ast::ast_operator::ADD, one, two});
    std::array<std::reference_wrapper<cudf::ast::expression const>, 1> expressions{sum};
    row_ir::ast_converter converter{
      cudf::get_default_stream(), cudf::get_current_device_resource_ref(), table, {}};
    auto [code, null_aware, nullability] =
      converter.generate_code(row_ir::target::CUDA, expressions, "compute_operation");
    return code;
  };

  auto expected_pure = R"***(extern "C" __device__ cudf::errc f(int32_t* out, int32_t in_0);
__device__ cudf::errc compute_operation(int32_t* out_0, int32_t in_0)
{
int32_t tmp_0 = in_0;
CUDF_ROW_IR_PROPAGATE_ERROR(int32_t, tmp_1, 0, cudf::detail::row_ir::invoke_udf<false, false, cudf::error_policy::PROPAGATE, &::f, int32_t>(tmp_0));
int32_t tmp_2 = cudf::detail::row_ir::evaluate<cudf::detail::row_ir::opcode::ADD, cudf::error_policy::PROPAGATE>(tmp_1, tmp_1);
int32_t tmp_3 = tmp_2;
*out_0 = tmp_3;
return cudf::errc::SUCCESS;
})***";

  auto expected_impure = R"***(extern "C" __device__ cudf::errc f(int32_t* out, int32_t in_0);
__device__ cudf::errc compute_operation(int32_t* out_0, int32_t in_0)
{
int32_t tmp_0 = in_0;
CUDF_ROW_IR_PROPAGATE_ERROR(int32_t, tmp_1, 0, cudf::detail::row_ir::invoke_udf<false, false, cudf::error_policy::PROPAGATE, &::f, int32_t>(tmp_0));
CUDF_ROW_IR_PROPAGATE_ERROR(int32_t, tmp_2, 1, cudf::detail::row_ir::invoke_udf<false, false, cudf::error_policy::PROPAGATE, &::f, int32_t>(tmp_0));
int32_t tmp_3 = cudf::detail::row_ir::evaluate<cudf::detail::row_ir::opcode::ADD, cudf::error_policy::PROPAGATE>(tmp_1, tmp_2);
int32_t tmp_4 = tmp_3;
*out_0 = tmp_4;
return cudf::errc::SUCCESS;
})***";

  EXPECT_EQ(code_for(true, false), expected_pure);
  EXPECT_EQ(code_for(false, false), expected_impure);
  EXPECT_EQ(code_for(false, true), expected_pure);
}

CUDF_TEST_PROGRAM_MAIN()
