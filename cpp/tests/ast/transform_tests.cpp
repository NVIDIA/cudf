/*
 * SPDX-FileCopyrightText: Copyright (c) 2020-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/iterator_utilities.hpp>
#include <cudf_test/table_utilities.hpp>
#include <cudf_test/testing_main.hpp>
#include <cudf_test/type_lists.hpp>

#include <cudf/ast/expressions.hpp>
#include <cudf/binaryop.hpp>
#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/detail/iterator.cuh>
#include <cudf/filling.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/transform.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/traits.hpp>

#include <cuda/iterator>
#include <cuda/stream>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <functional>
#include <limits>
#include <random>
#include <span>
#include <string>
#include <vector>

// NOTE: each test in this file is exercised through the AST interpreter, the JIT executor, and
// a transform program to preserve behavioural compatibility across the execution interfaces.

template <typename T>
using column_wrapper = cudf::test::fixed_width_column_wrapper<T>;

constexpr cudf::test::debug_output_level verbosity{cudf::test::debug_output_level::ALL_ERRORS};

template <typename T>
struct TransformTest : public cudf::test::BaseFixture {};

struct executor_ast {
  static std::unique_ptr<cudf::column> compute_column(
    cudf::table_view const& table,
    cudf::ast::expression const& expr,
    cuda::stream_ref stream           = cudf::get_default_stream(),
    rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref())
  {
    return cudf::compute_column(table, expr, stream, mr);
  }
};

struct executor_jit {
  static std::unique_ptr<cudf::column> compute_column(
    cudf::table_view const& table,
    cudf::ast::expression const& expr,
    cuda::stream_ref stream           = cudf::get_default_stream(),
    rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref())
  {
    return cudf::compute_column_jit(table, expr, {}, stream, mr);
  }
};

struct executor_transform_program {
  static std::unique_ptr<cudf::column> compute_column(
    cudf::table_view const& table,
    cudf::ast::expression const& expr,
    cuda::stream_ref stream           = cudf::get_default_stream(),
    rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref())
  {
    std::reference_wrapper<cudf::ast::expression const> expressions[] = {expr};
    cudf::transform_program program{table, expressions, {}, stream, mr};
    return std::move(program.run(table, stream, mr)->release().front());
  }
};

using Executors = cudf::test::Types<executor_ast, executor_jit, executor_transform_program>;

TYPED_TEST_SUITE(TransformTest, Executors);

struct TransformProgramTest : public cudf::test::BaseFixture {};

TEST_F(TransformProgramTest, ReusesAstWithCompatibleTable)
{
  auto construction_input = column_wrapper<int32_t>{3, 20, 1, 50};
  auto construction_table = cudf::table_view{{construction_input}};
  auto column_ref         = cudf::ast::column_reference{0};
  auto literal_value      = cudf::numeric_scalar<int32_t>{2};
  auto literal            = cudf::ast::literal{literal_value};
  auto expression         = cudf::ast::operation{cudf::ast::ast_operator::ADD, column_ref, literal};
  std::reference_wrapper<cudf::ast::expression const> expressions[] = {expression};

  auto program = cudf::transform_program{construction_table, expressions};

  auto construction_expected = column_wrapper<int32_t>{5, 22, 3, 52};
  auto construction_result   = std::move(program.run(construction_table)->release().front());
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(construction_expected, construction_result->view(), verbosity);

  auto input    = column_wrapper<int32_t>{10, 20, 30};
  auto table    = cudf::table_view{{input}};
  auto expected = column_wrapper<int32_t>{12, 22, 32};
  auto result   = std::move(program.run(table)->release().front());

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result->view(), verbosity);
}

TEST_F(TransformProgramTest, OwnsScalarColumnViewLiterals)
{
  auto program = []() {
    auto construction_input = column_wrapper<int32_t>{3, 20, 1, 50};
    auto construction_table = cudf::table_view{{construction_input}};
    auto literal_column     = column_wrapper<int32_t>{2};
    auto column_ref         = cudf::ast::column_reference{0};
    auto literal            = cudf::ast::literal{cudf::scalar_column_view{literal_column}};
    auto expression = cudf::ast::operation{cudf::ast::ast_operator::ADD, column_ref, literal};
    std::reference_wrapper<cudf::ast::expression const> expressions[] = {expression};

    return std::make_unique<cudf::transform_program>(construction_table, expressions);
  }();

  auto input    = column_wrapper<int32_t>{10, 20, 30};
  auto table    = cudf::table_view{{input}};
  auto expected = column_wrapper<int32_t>{12, 22, 32};
  auto result   = std::move(program->run(table)->release().front());

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result->view(), verbosity);
}

TEST_F(TransformProgramTest, OwnsStringScalarColumnViewLiterals)
{
  auto program = []() {
    auto construction_input = cudf::test::strings_column_wrapper{"a", "ccc"};
    auto construction_table = cudf::table_view{{construction_input}};
    auto literal_column     = cudf::test::strings_column_wrapper{"ccc"};
    auto column_ref         = cudf::ast::column_reference{0};
    auto literal            = cudf::ast::literal{cudf::scalar_column_view{literal_column}};
    auto expression = cudf::ast::operation{cudf::ast::ast_operator::LESS, column_ref, literal};
    std::reference_wrapper<cudf::ast::expression const> expressions[] = {expression};

    return std::make_unique<cudf::transform_program>(construction_table, expressions);
  }();

  auto input    = cudf::test::strings_column_wrapper{"a", "ccc", "dddd"};
  auto table    = cudf::table_view{{input}};
  auto expected = column_wrapper<bool>{true, false, false};
  auto result   = std::move(program->run(table)->release().front());

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result->view(), verbosity);
}

TEST_F(TransformProgramTest, OwnsMixedLiteralRepresentationsInInputOrder)
{
  for (bool scalar_first : {false, true}) {
    SCOPED_TRACE(scalar_first ? "scalar first" : "column first");
    auto program = [scalar_first]() {
      auto construction_input = column_wrapper<int32_t>{0};
      auto construction_table = cudf::table_view{{construction_input}};
      auto scalar_value       = cudf::numeric_scalar<int32_t>{7};
      auto literal_column     = column_wrapper<int32_t>{2};
      auto scalar_literal     = cudf::ast::literal{scalar_value};
      auto column_literal     = cudf::ast::literal{cudf::scalar_column_view{literal_column}};
      auto column_ref         = cudf::ast::column_reference{0};
      auto difference         = cudf::ast::operation{cudf::ast::ast_operator::SUB,
                                             scalar_first ? scalar_literal : column_literal,
                                             scalar_first ? column_literal : scalar_literal};
      auto expression = cudf::ast::operation{cudf::ast::ast_operator::ADD, column_ref, difference};
      std::reference_wrapper<cudf::ast::expression const> expressions[] = {expression};
      return std::make_unique<cudf::transform_program>(construction_table, expressions);
    }();

    for (int32_t base : {10, 30}) {
      SCOPED_TRACE(base);
      auto input    = column_wrapper<int32_t>{base, base + 10};
      auto table    = cudf::table_view{{input}};
      auto offset   = scalar_first ? 5 : -5;
      auto expected = column_wrapper<int32_t>{base + offset, base + 10 + offset};
      auto result   = std::move(program->run(table)->release().front());
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result->view(), verbosity);
    }
  }
}

TEST_F(TransformProgramTest, RejectsIncompatibleTable)
{
  auto construction_input = column_wrapper<int32_t>{3, 20, 1, 50};
  auto construction_table = cudf::table_view{{construction_input}};
  auto column_ref         = cudf::ast::column_reference{0};
  std::reference_wrapper<cudf::ast::expression const> expressions[] = {column_ref};

  auto program = cudf::transform_program{construction_table, expressions};

  auto input = column_wrapper<int64_t>{10, 20, 30};
  auto table = cudf::table_view{{input}};

  EXPECT_THROW((void)program.run(table), std::invalid_argument);

  auto nullable_input = column_wrapper<int32_t>{{10, 20, 30}, {1, 1, 1}};
  auto nullable_table = cudf::table_view{{nullable_input}};
  EXPECT_THROW((void)program.run(nullable_table), std::invalid_argument);
}

TYPED_TEST(TransformTest, ColumnReference)
{
  using Executor = TypeParam;

  auto c_0   = column_wrapper<int32_t>{3, 20, 1, 50};
  auto c_1   = column_wrapper<int32_t>{10, 7, 20, 0};
  auto table = cudf::table_view{{c_0, c_1}};

  auto col_ref_0 = cudf::ast::column_reference(0);

  auto const& expected = c_0;
  auto result          = Executor::compute_column(table, col_ref_0);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result->view(), verbosity);
}

TYPED_TEST(TransformTest, BasicAdditionDoubleCast)
{
  using Executor = TypeParam;

  auto c_0 = column_wrapper<double>{3, 20, 1, 50};
  std::vector<__int128_t> data1{10, 7, 20, 0};
  auto c_1 = cudf::test::fixed_point_column_wrapper<__int128_t>(
    data1.begin(), data1.end(), numeric::scale_type{0});
  auto table      = cudf::table_view{{c_0, c_1}};
  auto col_ref_0  = cudf::ast::column_reference(0);
  auto col_ref_1  = cudf::ast::column_reference(1);
  auto cast       = cudf::ast::operation(cudf::ast::ast_operator::CAST_TO_FLOAT64, col_ref_1);
  auto expression = cudf::ast::operation(cudf::ast::ast_operator::ADD, col_ref_0, cast);
  auto expected   = column_wrapper<double>{13, 27, 21, 50};
  auto result     = Executor::compute_column(table, expression);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result->view(), verbosity);
}

TYPED_TEST(TransformTest, Literal)
{
  using Executor = TypeParam;

  auto c_0   = column_wrapper<int32_t>{3, 20, 1, 50};
  auto c_1   = column_wrapper<int32_t>{10, 7, 20, 0};
  auto table = cudf::table_view{{c_0, c_1}};

  auto literal_value = cudf::numeric_scalar<int32_t>(42);
  auto literal       = cudf::ast::literal(literal_value);

  auto expected = column_wrapper<int32_t>{42, 42, 42, 42};
  auto result   = Executor::compute_column(table, literal);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result->view(), verbosity);
}

TYPED_TEST(TransformTest, NullLiteral)
{
  using Executor = TypeParam;

  auto c_0   = column_wrapper<int32_t>{0, 0, 0, 0};
  auto table = cudf::table_view{{c_0}};

  auto literal_value = cudf::numeric_scalar<int32_t>(-123);
  literal_value.set_valid_async(false);
  auto literal = cudf::ast::literal(literal_value);

  auto expression = cudf::ast::operation(cudf::ast::ast_operator::IDENTITY, literal);

  auto result   = Executor::compute_column(table, expression);
  auto expected = column_wrapper<int32_t>({-123, -123, -123, -123}, {0, 0, 0, 0});

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result->view(), verbosity);
}

TYPED_TEST(TransformTest, IsNull)
{
  using Executor = TypeParam;

  auto c_0   = column_wrapper<int32_t>{{0, 1, 2, 0}, {0, 1, 1, 0}};
  auto table = cudf::table_view{{c_0}};

  // result of IS_NULL on literal, will be a column of table size, with all values set to
  // !literal.is_valid(). The table values are irrelevant.
  auto literal_value = cudf::numeric_scalar<int32_t>(-123);
  auto literal       = cudf::ast::literal(literal_value);
  auto expression    = cudf::ast::operation(cudf::ast::ast_operator::IS_NULL, literal);

  auto result    = Executor::compute_column(table, expression);
  auto expected1 = column_wrapper<bool>({0, 0, 0, 0});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected1, result->view(), verbosity);

  literal_value.set_valid_async(false);
  result         = Executor::compute_column(table, expression);
  auto expected2 = column_wrapper<bool>({1, 1, 1, 1}, cudf::test::iterators::no_nulls());
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(expected2, result->view(), verbosity);

  auto col_ref_0   = cudf::ast::column_reference(0);
  auto expression2 = cudf::ast::operation(cudf::ast::ast_operator::IS_NULL, col_ref_0);
  result           = Executor::compute_column(table, expression2);
  auto expected3   = column_wrapper<bool>({1, 0, 0, 1}, cudf::test::iterators::no_nulls());
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(expected3, result->view(), verbosity);
}

TYPED_TEST(TransformTest, BasicAddition)
{
  using Executor = TypeParam;

  auto c_0   = column_wrapper<int32_t>{3, 20, 1, 50};
  auto c_1   = column_wrapper<int32_t>{10, 7, 20, 0};
  auto table = cudf::table_view{{c_0, c_1}};

  auto col_ref_0  = cudf::ast::column_reference(0);
  auto col_ref_1  = cudf::ast::column_reference(1);
  auto expression = cudf::ast::operation(cudf::ast::ast_operator::ADD, col_ref_0, col_ref_1);

  auto expected = column_wrapper<int32_t>{13, 27, 21, 50};
  auto result   = Executor::compute_column(table, expression);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result->view(), verbosity);
}

TYPED_TEST(TransformTest, FloatingPointRoundingBoundaries)
{
  auto check = []<typename T>() {
    auto const eps = std::numeric_limits<T>::epsilon();
    for (bool has_nulls : {false, true}) {
      auto a          = has_nulls ? column_wrapper<T>{{1 + eps, 1 + eps}, {true, false}}
                                  : column_wrapper<T>{1 + eps, 1 + eps};
      auto b          = column_wrapper<T>{1 - eps, 1 - eps};
      auto c          = column_wrapper<T>{1, 1};
      auto table      = cudf::table_view{{a, b, c}};
      auto a_ref      = cudf::ast::column_reference{0};
      auto b_ref      = cudf::ast::column_reference{1};
      auto c_ref      = cudf::ast::column_reference{2};
      auto product    = cudf::ast::operation{cudf::ast::ast_operator::MUL, a_ref, b_ref};
      auto difference = cudf::ast::operation{cudf::ast::ast_operator::SUB, product, c_ref};
      auto result     = TypeParam::compute_column(table, difference);
      auto expected =
        has_nulls ? column_wrapper<T>{{0, 0}, {true, false}} : column_wrapper<T>{0, 0};
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result->view(), verbosity);

      auto reverse_difference = cudf::ast::operation{cudf::ast::ast_operator::SUB, c_ref, product};
      result                  = TypeParam::compute_column(table, reverse_difference);
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result->view(), verbosity);
    }
  };
  check.template operator()<float>();
  check.template operator()<double>();
}

TYPED_TEST(TransformTest, BasicAdditionEmptyTable)
{
  using Executor = TypeParam;

  auto c_0   = column_wrapper<int32_t>{};
  auto c_1   = column_wrapper<int32_t>{};
  auto table = cudf::table_view{{c_0, c_1}};

  auto col_ref_0  = cudf::ast::column_reference(0);
  auto col_ref_1  = cudf::ast::column_reference(1);
  auto expression = cudf::ast::operation(cudf::ast::ast_operator::ADD, col_ref_0, col_ref_1);

  auto expected = column_wrapper<int32_t>{};
  auto result   = Executor::compute_column(table, expression);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result->view(), verbosity);
}

TYPED_TEST(TransformTest, BasicAdditionCast)
{
  using Executor = TypeParam;

  auto c_0   = column_wrapper<int64_t>{3, 20, 1, 50};
  auto c_1   = column_wrapper<int8_t>{10, 7, 20, 0};
  auto table = cudf::table_view{{c_0, c_1}};

  auto col_ref_0  = cudf::ast::column_reference(0);
  auto col_ref_1  = cudf::ast::column_reference(1);
  auto cast       = cudf::ast::operation(cudf::ast::ast_operator::CAST_TO_INT64, col_ref_1);
  auto expression = cudf::ast::operation(cudf::ast::ast_operator::ADD, col_ref_0, cast);

  auto expected = column_wrapper<int64_t>{13, 27, 21, 50};
  auto result   = Executor::compute_column(table, expression);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result->view(), verbosity);
}

TYPED_TEST(TransformTest, BasicEquality)
{
  using Executor = TypeParam;

  auto c_0   = column_wrapper<int32_t>{3, 20, 1, 50};
  auto c_1   = column_wrapper<int32_t>{3, 7, 1, 0};
  auto table = cudf::table_view{{c_0, c_1}};

  auto col_ref_0  = cudf::ast::column_reference(0);
  auto col_ref_1  = cudf::ast::column_reference(1);
  auto expression = cudf::ast::operation(cudf::ast::ast_operator::EQUAL, col_ref_0, col_ref_1);

  auto expected = column_wrapper<bool>{true, false, true, false};
  auto result   = Executor::compute_column(table, expression);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result->view(), verbosity);
}

TYPED_TEST(TransformTest, ScalarBroadcast)
{
  using Executor = TypeParam;

  auto c_0 = column_wrapper<int32_t>{{3, 20, 1, 50, 60}, {0, 0, 1, 0, 1}};
  auto c_1 = column_wrapper<int32_t>{{3, 20, 1, 50, 60}, {0, 0, 0, 0, 0}};
  auto c_2 = column_wrapper<int32_t>{{3, 20, 1, 50, 60}, {1, 1, 1, 1, 1}};
  auto c_3 = column_wrapper<int32_t>{3, 20, 1, 50, 60};

  auto t0 = cudf::table_view{{c_0}};

  auto col_ref_0 = cudf::ast::column_reference(0);
  auto scalar    = cudf::numeric_scalar<int32_t>(42);
  auto literal   = cudf::ast::literal(scalar);

  auto expected = column_wrapper<int32_t>{{42, 42, 42, 42, 42}};

  auto result = Executor::compute_column(t0, literal);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result->view(), verbosity);

  auto t1 = cudf::table_view{{c_1}};
  result  = Executor::compute_column(t1, literal);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result->view(), verbosity);

  auto t2 = cudf::table_view{{c_2}};
  result  = Executor::compute_column(t2, literal);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result->view(), verbosity);

  auto t3 = cudf::table_view{{c_3}};
  result  = Executor::compute_column(t3, literal);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result->view(), verbosity);
}

TYPED_TEST(TransformTest, BasicAdditionLarge)
{
  using Executor = TypeParam;

  auto zero = cudf::numeric_scalar<int32_t>(0);
  auto two  = cudf::numeric_scalar<int32_t>(2);

  auto col   = cudf::sequence(2000, zero);
  auto table = cudf::table_view{{col->view(), col->view()}};

  auto col_ref    = cudf::ast::column_reference(0);
  auto expression = cudf::ast::operation(cudf::ast::ast_operator::ADD, col_ref, col_ref);

  auto expected = cudf::sequence(2000, zero, two);
  auto result   = Executor::compute_column(table, expression);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected->view(), result->view(), verbosity);
}

TYPED_TEST(TransformTest, LessComparator)
{
  using Executor = TypeParam;

  auto c_0   = column_wrapper<int32_t>{3, 20, 1, 50};
  auto c_1   = column_wrapper<int32_t>{10, 7, 20, 0};
  auto table = cudf::table_view{{c_0, c_1}};

  auto col_ref_0  = cudf::ast::column_reference(0);
  auto col_ref_1  = cudf::ast::column_reference(1);
  auto expression = cudf::ast::operation(cudf::ast::ast_operator::LESS, col_ref_0, col_ref_1);

  auto expected = column_wrapper<bool>{true, false, true, false};
  auto result   = Executor::compute_column(table, expression);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result->view(), verbosity);
}

TYPED_TEST(TransformTest, LessComparatorLarge)
{
  auto zero   = cudf::numeric_scalar<int32_t>(0);
  auto two    = cudf::numeric_scalar<int32_t>(2);
  auto five_h = cudf::numeric_scalar<int32_t>(500);

  using Executor = TypeParam;
  auto c_0       = cudf::sequence(2000, zero, two);
  auto c_1       = cudf::sequence(2000, five_h);
  auto table     = cudf::table_view{{c_0->view(), c_1->view()}};

  auto col_ref_0  = cudf::ast::column_reference(0);
  auto col_ref_1  = cudf::ast::column_reference(1);
  auto expression = cudf::ast::operation(cudf::ast::ast_operator::LESS, col_ref_0, col_ref_1);

  auto c        = cudf::detail::make_counting_transform_iterator(0, [](auto i) { return i < 500; });
  auto expected = column_wrapper<bool>(c, c + 2000);
  auto result   = Executor::compute_column(table, expression);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result->view(), verbosity);
}

TYPED_TEST(TransformTest, MultiLevelTreeArithmetic)
{
  using Executor = TypeParam;

  auto c_0   = column_wrapper<int32_t>{3, 20, 1, 50};
  auto c_1   = column_wrapper<int32_t>{10, 7, 20, 0};
  auto c_2   = column_wrapper<int32_t>{-3, 66, 2, -99};
  auto table = cudf::table_view{{c_0, c_1, c_2}};

  auto col_ref_0 = cudf::ast::column_reference(0);
  auto col_ref_1 = cudf::ast::column_reference(1);
  auto col_ref_2 = cudf::ast::column_reference(2);

  auto expression_left_subtree =
    cudf::ast::operation(cudf::ast::ast_operator::ADD, col_ref_0, col_ref_1);

  auto expression_right_subtree =
    cudf::ast::operation(cudf::ast::ast_operator::SUB, col_ref_2, col_ref_0);

  auto expression_tree = cudf::ast::operation(
    cudf::ast::ast_operator::ADD, expression_left_subtree, expression_right_subtree);

  auto result   = Executor::compute_column(table, expression_tree);
  auto expected = column_wrapper<int32_t>{7, 73, 22, -99};

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result->view(), verbosity);
}

TYPED_TEST(TransformTest, MultiLevelTreeArithmeticLarge)
{
  auto zero = cudf::numeric_scalar<int32_t>(0);
  auto one  = cudf::numeric_scalar<int32_t>(1);
  auto two  = cudf::numeric_scalar<int32_t>(2);

  using Executor = TypeParam;
  auto c_0       = cudf::sequence(2000, zero);
  auto c_1       = cudf::sequence(2000, one);
  auto c_2       = cudf::sequence(2000, zero, two);
  auto table     = cudf::table_view{{c_0->view(), c_1->view(), c_2->view()}};

  auto col_ref_0 = cudf::ast::column_reference(0);
  auto col_ref_1 = cudf::ast::column_reference(1);
  auto col_ref_2 = cudf::ast::column_reference(2);

  auto expr_left_subtree = cudf::ast::operation(cudf::ast::ast_operator::MUL, col_ref_0, col_ref_1);
  auto expr_right_subtree =
    cudf::ast::operation(cudf::ast::ast_operator::ADD, col_ref_2, col_ref_0);
  auto expr_tree =
    cudf::ast::operation(cudf::ast::ast_operator::SUB, expr_left_subtree, expr_right_subtree);

  auto result = Executor::compute_column(table, expr_tree);
  auto calc   = [](auto i) { return (i * (i + 1)) - (i + (i * 2)); };
  auto d      = cudf::detail::make_counting_transform_iterator(0, [&](auto i) { return calc(i); });
  auto expected = column_wrapper<int32_t>(d, d + 2000);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result->view(), verbosity);
}

TYPED_TEST(TransformTest, ImbalancedTreeArithmetic)
{
  using Executor = TypeParam;

  auto c_0   = column_wrapper<double>{0.15, 0.37, 4.2, 21.3};
  auto c_1   = column_wrapper<double>{0.0, -42.0, 1.0, 98.6};
  auto c_2   = column_wrapper<double>{0.6, std::numeric_limits<double>::infinity(), 0.999, 1.0};
  auto table = cudf::table_view{{c_0, c_1, c_2}};

  auto col_ref_0 = cudf::ast::column_reference(0);
  auto col_ref_1 = cudf::ast::column_reference(1);
  auto col_ref_2 = cudf::ast::column_reference(2);

  auto expression_right_subtree =
    cudf::ast::operation(cudf::ast::ast_operator::MUL, col_ref_0, col_ref_1);

  auto expression_tree =
    cudf::ast::operation(cudf::ast::ast_operator::SUB, col_ref_2, expression_right_subtree);

  auto result = Executor::compute_column(table, expression_tree);
  auto expected =
    column_wrapper<double>{0.6, std::numeric_limits<double>::infinity(), -3.201, -2099.18};

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result->view(), verbosity);
}

TYPED_TEST(TransformTest, ImbalancedTreeArithmeticDeep)
{
  using Executor = TypeParam;

  auto c_0   = column_wrapper<int64_t>{4, 5, 6};
  auto table = cudf::table_view{{c_0}};

  auto col_ref_0 = cudf::ast::column_reference(0);

  // expression: (c0 < c0) == (c0 < (c0 + c0))
  //              {false, false, false} == (c0 < {8, 10, 12})
  //              {false, false, false} == {true, true, true}
  //              {false, false, false}
  auto expression_left_subtree =
    cudf::ast::operation(cudf::ast::ast_operator::LESS, col_ref_0, col_ref_0);
  auto expression_right_inner_subtree =
    cudf::ast::operation(cudf::ast::ast_operator::ADD, col_ref_0, col_ref_0);
  auto expression_right_subtree =
    cudf::ast::operation(cudf::ast::ast_operator::LESS, col_ref_0, expression_right_inner_subtree);

  auto expression_tree = cudf::ast::operation(
    cudf::ast::ast_operator::EQUAL, expression_left_subtree, expression_right_subtree);

  auto result   = Executor::compute_column(table, expression_tree);
  auto expected = column_wrapper<bool>{false, false, false};

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result->view(), verbosity);
}

// TODO: This fails on CI nightlies for CUDA 12.2, driver 535, V100
TYPED_TEST(TransformTest, DISABLED_DeeplyNestedArithmeticLogicalExpression)
{
  using Executor = TypeParam;

  if constexpr (std::is_same_v<Executor, executor_jit>) {
    int driver_version{0};
    auto const err = cudaDriverGetVersion(&driver_version);
    if (err != cudaSuccess or driver_version < 12090) {
      std::cout << "Skipping executor_jit test, driver earlier than 12.9" << std::endl;
      GTEST_SKIP();
    }
  }

  // Test logic for deeply nested arithmetic and logical expressions.
  constexpr int64_t left_depth_level  = 100;
  constexpr int64_t right_depth_level = 75;

  cudf::ast::tree tree;

  auto generate_ast_expr = [&](int64_t depth_level,
                               cudf::ast::column_reference const& col_ref,
                               cudf::ast::ast_operator root_operator,
                               cudf::ast::ast_operator arithmetic_operator,
                               bool nested_left_tree) -> cudf::ast::expression const& {
    auto op = arithmetic_operator;
    tree.push(cudf::ast::operation{op, col_ref, col_ref});

    for (int64_t i = 0; i < depth_level - 1; i++) {
      if (i == depth_level - 2) {
        op = root_operator;
      } else {
        op = arithmetic_operator;
      }
      if (nested_left_tree) {
        tree.push(cudf::ast::operation{op, tree.back(), col_ref});
      } else {
        tree.push(cudf::ast::operation{op, col_ref, tree.back()});
      }
    }

    return tree.back();
  };

  auto c_0   = column_wrapper<int64_t>{0, 0, 0};
  auto c_1   = column_wrapper<int32_t>{0, 0, 0};
  auto table = cudf::table_view{{c_0, c_1}};

  auto const& col_ref_0 = tree.push(cudf::ast::column_reference(0));
  auto const& col_ref_1 = tree.push(cudf::ast::column_reference(1));

  auto const& left_expression  = generate_ast_expr(left_depth_level,
                                                  col_ref_0,
                                                  cudf::ast::ast_operator::LESS,
                                                  cudf::ast::ast_operator::ADD,
                                                  false);
  auto const& right_expression = generate_ast_expr(right_depth_level,
                                                   col_ref_1,
                                                   cudf::ast::ast_operator::EQUAL,
                                                   cudf::ast::ast_operator::SUB,
                                                   true);

  auto const& expression = tree.push(
    cudf::ast::operation(cudf::ast::ast_operator::LOGICAL_OR, left_expression, right_expression));

  // Expression:
  // OR(<(+(+(+(+($0, $0), $0), $0), $0), $0), ==($1, -($1, -($1, -($1, -($1, $1))))))
  // ...
  // OR(<($L, $0), ==($1, $R))
  // true
  //
  // Breakdown:
  // - Left Operand ($L): (+(+(+(+($0, $0), $0), $0), $0), $0)
  // - Right Operand ($R): -($1, -($1, -($1, -($1, $1))))
  // Explanation:
  // If all $1 values and $R values are zeros, the result is true because of the equality check
  // combined with the OR operator in OR(<($L, $0), ==($1, $R)).

  auto result   = Executor::compute_column(table, expression);
  auto expected = column_wrapper<bool>{true, true, true};

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result->view(), verbosity);
}

TYPED_TEST(TransformTest, MultiLevelTreeComparator)
{
  using Executor = TypeParam;

  auto c_0   = column_wrapper<int32_t>{3, 20, 1, 50};
  auto c_1   = column_wrapper<int32_t>{10, 7, 20, 0};
  auto c_2   = column_wrapper<int32_t>{-3, 66, 2, -99};
  auto table = cudf::table_view{{c_0, c_1, c_2}};

  auto col_ref_0 = cudf::ast::column_reference(0);
  auto col_ref_1 = cudf::ast::column_reference(1);
  auto col_ref_2 = cudf::ast::column_reference(2);

  auto expression_left_subtree =
    cudf::ast::operation(cudf::ast::ast_operator::GREATER_EQUAL, col_ref_0, col_ref_1);

  auto expression_right_subtree =
    cudf::ast::operation(cudf::ast::ast_operator::GREATER, col_ref_2, col_ref_0);

  auto expression_tree = cudf::ast::operation(
    cudf::ast::ast_operator::LOGICAL_AND, expression_left_subtree, expression_right_subtree);

  auto result   = Executor::compute_column(table, expression_tree);
  auto expected = column_wrapper<bool>{false, true, false, false};

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result->view(), verbosity);
}

TYPED_TEST(TransformTest, MultiTypeOperationFailure)
{
  using Executor = TypeParam;

  auto c_0   = column_wrapper<int32_t>{3, 20, 1, 50};
  auto c_1   = column_wrapper<double>{0.15, 0.77, 4.2, 21.3};
  auto table = cudf::table_view{{c_0, c_1}};

  auto col_ref_0 = cudf::ast::column_reference(0);
  auto col_ref_1 = cudf::ast::column_reference(1);

  auto expression_0_plus_1 =
    cudf::ast::operation(cudf::ast::ast_operator::ADD, col_ref_0, col_ref_1);
  auto expression_1_plus_0 =
    cudf::ast::operation(cudf::ast::ast_operator::ADD, col_ref_1, col_ref_0);

  // Operations on different types are not allowed
  EXPECT_THROW(Executor::compute_column(table, expression_0_plus_1), cudf::logic_error);
  EXPECT_THROW(Executor::compute_column(table, expression_1_plus_0), cudf::logic_error);
}

TYPED_TEST(TransformTest, ColumnReferenceExceed)
{
  using Executor = TypeParam;

  auto c_0   = column_wrapper<int32_t>{3, 20, 1, 50};
  auto c_1   = column_wrapper<int32_t>{10, 7, 20, 0};
  auto table = cudf::table_view{{c_0, c_1}};

  auto col_ref_0 = cudf::ast::column_reference(2);

  EXPECT_THROW(Executor::compute_column(table, col_ref_0), std::out_of_range);
}

TYPED_TEST(TransformTest, LiteralComparison)
{
  using Executor = TypeParam;

  auto c_0   = column_wrapper<int32_t>{3, 20, 1, 50};
  auto table = cudf::table_view{{c_0}};

  auto col_ref_0     = cudf::ast::column_reference(0);
  auto literal_value = cudf::numeric_scalar<int32_t>(41);
  auto literal       = cudf::ast::literal(literal_value);

  auto expression = cudf::ast::operation(cudf::ast::ast_operator::GREATER, col_ref_0, literal);

  auto result   = Executor::compute_column(table, expression);
  auto expected = column_wrapper<bool>{false, false, false, true};

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result->view(), verbosity);
}

TYPED_TEST(TransformTest, UnaryNot)
{
  using Executor = TypeParam;

  auto c_0   = column_wrapper<int32_t>{3, 0, 1, 50};
  auto table = cudf::table_view{{c_0}};

  auto col_ref_0 = cudf::ast::column_reference(0);

  auto expression = cudf::ast::operation(cudf::ast::ast_operator::NOT, col_ref_0);

  auto result   = Executor::compute_column(table, expression);
  auto expected = column_wrapper<bool>{false, true, false, false};

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result->view(), verbosity);
}

TYPED_TEST(TransformTest, UnaryTrigonometry)
{
  using Executor = TypeParam;

  auto c_0   = column_wrapper<double>{0.0, M_PI / 4, M_PI / 3};
  auto table = cudf::table_view{{c_0}};

  auto col_ref_0 = cudf::ast::column_reference(0);

  auto expected_sin   = column_wrapper<double>{0.0, std::sqrt(2) / 2, std::sqrt(3.0) / 2.0};
  auto expression_sin = cudf::ast::operation(cudf::ast::ast_operator::SIN, col_ref_0);
  auto result_sin     = Executor::compute_column(table, expression_sin);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(expected_sin, result_sin->view(), verbosity);

  auto expected_cos   = column_wrapper<double>{1.0, std::sqrt(2) / 2, 0.5};
  auto expression_cos = cudf::ast::operation(cudf::ast::ast_operator::COS, col_ref_0);
  auto result_cos     = Executor::compute_column(table, expression_cos);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(expected_cos, result_cos->view(), verbosity);

  auto expected_tan   = column_wrapper<double>{0.0, 1.0, std::sqrt(3.0)};
  auto expression_tan = cudf::ast::operation(cudf::ast::ast_operator::TAN, col_ref_0);
  auto result_tan     = Executor::compute_column(table, expression_tan);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(expected_tan, result_tan->view(), verbosity);
}

TYPED_TEST(TransformTest, ArityCheckFailure)
{
  auto col_ref_0 = cudf::ast::column_reference(0);
  EXPECT_THROW(cudf::ast::operation(cudf::ast::ast_operator::ADD, col_ref_0),
               std::invalid_argument);
  EXPECT_THROW(cudf::ast::operation(cudf::ast::ast_operator::ABS, col_ref_0, col_ref_0),
               std::invalid_argument);
}

TYPED_TEST(TransformTest, StringComparison)
{
  using Executor = TypeParam;

  auto c_0   = cudf::test::strings_column_wrapper({"a", "bb", "ccc", "dddd"});
  auto c_1   = cudf::test::strings_column_wrapper({"aa", "b", "cccc", "ddd"});
  auto table = cudf::table_view{{c_0, c_1}};

  auto col_ref_0  = cudf::ast::column_reference(0);
  auto col_ref_1  = cudf::ast::column_reference(1);
  auto expression = cudf::ast::operation(cudf::ast::ast_operator::LESS, col_ref_0, col_ref_1);

  auto expected = column_wrapper<bool>{true, false, true, false};
  auto result   = Executor::compute_column(table, expression);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result->view(), verbosity);
}

TYPED_TEST(TransformTest, StringScalarComparison)
{
  using Executor = TypeParam;

  auto c_0   = cudf::test::strings_column_wrapper({"1", "12", "", "23"}, {true, true, false, true});
  auto table = cudf::table_view{{c_0}};

  auto literal_value = cudf::string_scalar("2");
  auto literal       = cudf::ast::literal(literal_value);

  auto col_ref_0  = cudf::ast::column_reference(0);
  auto expression = cudf::ast::operation(cudf::ast::ast_operator::LESS, col_ref_0, literal);

  auto expected = column_wrapper<bool>{{true, true, true, false}, {true, true, false, true}};
  auto result   = Executor::compute_column(table, expression);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result->view(), verbosity);

  // compare with null literal
  literal_value.set_valid_async(false);
  auto expected2 = column_wrapper<bool>{{false, false, false, false}, {false, false, false, false}};
  auto result2   = Executor::compute_column(table, expression);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result->view(), verbosity);
}

TYPED_TEST(TransformTest, NumericScalarComparison)
{
  using Executor = TypeParam;

  auto c_0   = column_wrapper<int32_t>{1, 12, 123, 23};
  auto table = cudf::table_view{{c_0}};

  auto literal_value = cudf::numeric_scalar<int32_t>(2);
  auto literal       = cudf::ast::literal(literal_value);

  auto col_ref_0  = cudf::ast::column_reference(0);
  auto expression = cudf::ast::operation(cudf::ast::ast_operator::LESS, col_ref_0, literal);

  auto expected = column_wrapper<bool>{true, false, false, false};
  auto result   = Executor::compute_column(table, expression);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result->view(), verbosity);
}

TYPED_TEST(TransformTest, CopyColumn)
{
  using Executor = TypeParam;

  auto c_0   = column_wrapper<int32_t>{3, 0, 1, 50};
  auto table = cudf::table_view{{c_0}};

  auto col_ref_0  = cudf::ast::column_reference(0);
  auto expression = cudf::ast::operation(cudf::ast::ast_operator::IDENTITY, col_ref_0);

  auto result   = Executor::compute_column(table, expression);
  auto expected = column_wrapper<int32_t>{3, 0, 1, 50};

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result->view(), verbosity);
}

TYPED_TEST(TransformTest, CopyLiteral)
{
  using Executor = TypeParam;

  auto c_0   = column_wrapper<int32_t>{0, 0, 0, 0};
  auto table = cudf::table_view{{c_0}};

  auto literal_value = cudf::numeric_scalar<int32_t>(-123);
  auto literal       = cudf::ast::literal(literal_value);

  auto expression = cudf::ast::operation(cudf::ast::ast_operator::IDENTITY, literal);

  auto result   = Executor::compute_column(table, expression);
  auto expected = column_wrapper<int32_t>{-123, -123, -123, -123};

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result->view(), verbosity);
}

TYPED_TEST(TransformTest, TrueDiv)
{
  using Executor = TypeParam;

  auto c_0   = column_wrapper<int32_t>{3, 0, 1, 50};
  auto table = cudf::table_view{{c_0}};

  auto col_ref_0     = cudf::ast::column_reference(0);
  auto literal_value = cudf::numeric_scalar<int32_t>(2);
  auto literal       = cudf::ast::literal(literal_value);

  auto expression = cudf::ast::operation(cudf::ast::ast_operator::TRUE_DIV, col_ref_0, literal);

  auto result   = Executor::compute_column(table, expression);
  auto expected = column_wrapper<double>{1.5, 0.0, 0.5, 25.0};

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result->view(), verbosity);
}

TYPED_TEST(TransformTest, FloorDiv)
{
  using Executor = TypeParam;

  auto c_0   = column_wrapper<double>{3.0, 0.0, 1.0, 50.0};
  auto table = cudf::table_view{{c_0}};

  auto col_ref_0     = cudf::ast::column_reference(0);
  auto literal_value = cudf::numeric_scalar<double>(2.0);
  auto literal       = cudf::ast::literal(literal_value);

  auto expression = cudf::ast::operation(cudf::ast::ast_operator::FLOOR_DIV, col_ref_0, literal);

  auto result   = Executor::compute_column(table, expression);
  auto expected = column_wrapper<double>{1.0, 0.0, 0.0, 25.0};

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result->view(), verbosity);
}

TYPED_TEST(TransformTest, Mod)
{
  using Executor = TypeParam;

  auto c_0   = column_wrapper<double>{3.0, 0.0, -1.0, -50.0};
  auto table = cudf::table_view{{c_0}};

  auto col_ref_0     = cudf::ast::column_reference(0);
  auto literal_value = cudf::numeric_scalar<double>(2.0);
  auto literal       = cudf::ast::literal(literal_value);

  auto expression = cudf::ast::operation(cudf::ast::ast_operator::MOD, col_ref_0, literal);

  auto result   = Executor::compute_column(table, expression);
  auto expected = column_wrapper<double>{1.0, 0.0, -1.0, 0.0};

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result->view(), verbosity);
}

TYPED_TEST(TransformTest, PyMod)
{
  using Executor = TypeParam;

  auto c_0   = column_wrapper<double>{3.0, 0.0, -1.0, -50.0};
  auto table = cudf::table_view{{c_0}};

  auto col_ref_0     = cudf::ast::column_reference(0);
  auto literal_value = cudf::numeric_scalar<double>(2.0);
  auto literal       = cudf::ast::literal(literal_value);

  auto expression = cudf::ast::operation(cudf::ast::ast_operator::PYMOD, col_ref_0, literal);

  auto result   = Executor::compute_column(table, expression);
  auto expected = column_wrapper<double>{1.0, 0.0, 1.0, 0.0};

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result->view(), verbosity);
}

TYPED_TEST(TransformTest, PyModFloatingEdgeCases)
{
  using Executor = TypeParam;

  auto const inf = std::numeric_limits<double>::infinity();
  auto c_0       = column_wrapper<double>{1.0, -1.0, 1.0, -1.0, -1e-20, 1e-20};
  auto c_1       = column_wrapper<double>{inf, inf, -1e18, -1e18, 1.0, -1.0};
  auto table     = cudf::table_view{{c_0, c_1}};

  auto col_ref_0  = cudf::ast::column_reference(0);
  auto col_ref_1  = cudf::ast::column_reference(1);
  auto expression = cudf::ast::operation(cudf::ast::ast_operator::PYMOD, col_ref_0, col_ref_1);

  auto result   = Executor::compute_column(table, expression);
  auto expected = column_wrapper<double>{1.0, inf, -1e18, -1.0, 1.0, -1.0};

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result->view(), verbosity);
}

TYPED_TEST(TransformTest, BasicEqualityNullEqualNoNulls)
{
  using Executor = TypeParam;

  auto c_0   = column_wrapper<int32_t>{3, 20, 1, 50};
  auto c_1   = column_wrapper<int32_t>{3, 7, 1, 0};
  auto table = cudf::table_view{{c_0, c_1}};

  auto col_ref_0  = cudf::ast::column_reference(0);
  auto col_ref_1  = cudf::ast::column_reference(1);
  auto expression = cudf::ast::operation(cudf::ast::ast_operator::NULL_EQUAL, col_ref_0, col_ref_1);

  auto expected = column_wrapper<bool>{true, false, true, false};
  auto result   = Executor::compute_column(table, expression);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result->view(), verbosity);
}

TYPED_TEST(TransformTest, BasicEqualityNormalEqualWithNulls)
{
  using Executor = TypeParam;

  auto c_0   = column_wrapper<int32_t>{{3, 20, 1, 50}, {1, 1, 0, 0}};
  auto c_1   = column_wrapper<int32_t>{{3, 7, 1, 0}, {1, 1, 0, 0}};
  auto table = cudf::table_view{{c_0, c_1}};

  auto col_ref_0  = cudf::ast::column_reference(0);
  auto col_ref_1  = cudf::ast::column_reference(1);
  auto expression = cudf::ast::operation(cudf::ast::ast_operator::EQUAL, col_ref_0, col_ref_1);

  auto expected = column_wrapper<bool>{{true, false, true, true}, {1, 1, 0, 0}};
  auto result   = Executor::compute_column(table, expression);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result->view(), verbosity);
}

TYPED_TEST(TransformTest, BasicEqualityNulls)
{
  using Executor = TypeParam;

  auto c_0   = column_wrapper<int32_t>{{3, 20, 1, 2, 50}, {1, 1, 0, 1, 0}};
  auto c_1   = column_wrapper<int32_t>{{3, 7, 1, 2, 0}, {1, 1, 1, 0, 0}};
  auto table = cudf::table_view{{c_0, c_1}};

  auto col_ref_0  = cudf::ast::column_reference(0);
  auto col_ref_1  = cudf::ast::column_reference(1);
  auto expression = cudf::ast::operation(cudf::ast::ast_operator::NULL_EQUAL, col_ref_0, col_ref_1);

  auto expected = column_wrapper<bool>{{true, false, false, false, true}, {1, 1, 1, 1, 1}};
  auto result   = Executor::compute_column(table, expression);

  // uses EQUIVALENT because null masks are not generated when not needed in JIT. as is the case
  // with NULL_EQUAL.
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(expected, result->view(), verbosity);
}

TYPED_TEST(TransformTest, UnaryNotNulls)
{
  using Executor = TypeParam;

  auto c_0   = column_wrapper<int32_t>{{3, 0, 0, 50}, {0, 0, 1, 1}};
  auto table = cudf::table_view{{c_0}};

  auto col_ref_0 = cudf::ast::column_reference(0);

  auto expression = cudf::ast::operation(cudf::ast::ast_operator::NOT, col_ref_0);

  auto result   = Executor::compute_column(table, expression);
  auto expected = column_wrapper<bool>{{false, true, true, false}, {0, 0, 1, 1}};

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result->view(), verbosity);
}

TYPED_TEST(TransformTest, BasicAdditionNulls)
{
  using Executor = TypeParam;

  auto c_0   = column_wrapper<int32_t>{{3, 20, 1, 50}, {0, 0, 1, 1}};
  auto c_1   = column_wrapper<int32_t>{{10, 7, 20, 0}, {0, 1, 0, 1}};
  auto table = cudf::table_view{{c_0, c_1}};

  auto col_ref_0  = cudf::ast::column_reference(0);
  auto col_ref_1  = cudf::ast::column_reference(1);
  auto expression = cudf::ast::operation(cudf::ast::ast_operator::ADD, col_ref_0, col_ref_1);

  auto expected = column_wrapper<int32_t>{{0, 0, 0, 50}, {0, 0, 0, 1}};
  auto result   = Executor::compute_column(table, expression);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result->view(), verbosity);
}

TYPED_TEST(TransformTest, BasicAdditionLargeNulls)
{
  using Executor = TypeParam;

  auto N = 2000;
  auto a = cuda::counting_iterator<int32_t>{0};

  auto validities = std::vector<int32_t>(N);
  std::fill(validities.begin(), validities.begin() + N / 2, 0);
  std::fill(validities.begin() + (N / 2), validities.end(), 0);

  std::random_device rd;
  std::mt19937 gen(rd());
  std::shuffle(validities.begin(), validities.end(), gen);

  auto col   = column_wrapper<int32_t>(a, a + N, validities.begin());
  auto table = cudf::table_view{{col}};

  auto col_ref    = cudf::ast::column_reference(0);
  auto expression = cudf::ast::operation(cudf::ast::ast_operator::ADD, col_ref, col_ref);

  auto b        = cudf::detail::make_counting_transform_iterator(0, [](auto i) { return i * 2; });
  auto expected = column_wrapper<int32_t>(b, b + N, validities.begin());
  auto result   = Executor::compute_column(table, expression);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result->view(), verbosity);
}

TYPED_TEST(TransformTest, NullLogicalAnd)
{
  using Executor = TypeParam;

  auto c_0   = column_wrapper<bool>{{false, false, true, true, false, false, true, true},
                                    {1, 1, 1, 1, 1, 0, 0, 0}};
  auto c_1   = column_wrapper<bool>{{false, true, false, true, true, true, false, true},
                                    {1, 1, 1, 1, 0, 1, 1, 0}};
  auto table = cudf::table_view{{c_0, c_1}};

  auto col_ref_0 = cudf::ast::column_reference(0);
  auto col_ref_1 = cudf::ast::column_reference(1);
  auto expression =
    cudf::ast::operation(cudf::ast::ast_operator::NULL_LOGICAL_AND, col_ref_0, col_ref_1);

  auto expected = column_wrapper<bool>{{false, false, false, true, false, false, false, true},
                                       {1, 1, 1, 1, 1, 0, 1, 0}};
  auto result   = Executor::compute_column(table, expression);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result->view(), verbosity);
}

// Exercise multiple grid-stride iterations and every partial-warp tail.
TYPED_TEST(TransformTest, NullLogicalAndLargeNonNullableInputs)
{
  using Executor                         = TypeParam;
  constexpr cudf::size_type aligned_size = 1'048'576;
  auto const values                      = cuda::make_constant_iterator<int64_t>(1);
  auto const expected_values             = cuda::make_constant_iterator<bool>(true);
  auto c0                                = cudf::ast::column_reference{0};
  auto c1                                = cudf::ast::column_reference{1};
  auto z0            = cudf::ast::operation{cudf::ast::ast_operator::IS_NULL, c0};
  auto z1            = cudf::ast::operation{cudf::ast::ast_operator::IS_NULL, c1};
  auto n0            = cudf::ast::operation{cudf::ast::ast_operator::NOT, z0};
  auto n1            = cudf::ast::operation{cudf::ast::ast_operator::NOT, z1};
  auto expression    = cudf::ast::operation{cudf::ast::ast_operator::NULL_LOGICAL_AND, n0, n1};
  auto run_test_case = [&](cudf::size_type tail, auto&& compute) {
    auto const size = aligned_size + tail;
    SCOPED_TRACE(size);
    auto input    = column_wrapper<int64_t>(values, values + size);
    auto table    = cudf::table_view{{input, input}};
    auto result   = compute(table);
    auto expected = column_wrapper<bool>(expected_values, expected_values + size);
    EXPECT_EQ(result->null_count(), 0);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(expected, result->view(), verbosity);
  };

  if constexpr (std::is_same_v<Executor, executor_transform_program>) {
    auto construction_input = column_wrapper<int64_t>(values, values + aligned_size);
    auto construction_table = cudf::table_view{{construction_input, construction_input}};
    std::reference_wrapper<cudf::ast::expression const> expressions[] = {expression};
    auto program = cudf::transform_program{construction_table, expressions};

    // Retaining the compiled program isolates the partial-warp coverage from recompilation.
    for (cudf::size_type tail = 0; tail < 32; ++tail) {
      run_test_case(
        tail, [&](auto const& table) { return std::move(program.run(table)->release().front()); });
    }
  } else {
    auto const compute = [&](auto const& table) {
      return Executor::compute_column(table, expression);
    };
    if constexpr (std::is_same_v<Executor, executor_jit>) {
      // Transform-program execution above exercises every active-lane count with the same kernel.
      for (auto const tail : std::array<cudf::size_type, 3>{0, 1, 31}) {
        run_test_case(tail, compute);
      }
    } else {
      for (cudf::size_type tail = 0; tail < 32; ++tail) {
        run_test_case(tail, compute);
      }
    }
  }
}

TYPED_TEST(TransformTest, NullLogicalOr)
{
  using Executor = TypeParam;

  auto c_0   = column_wrapper<bool>{{false, false, true, true, false, false, true, true},
                                    {1, 1, 1, 1, 1, 0, 1, 0}};
  auto c_1   = column_wrapper<bool>{{false, true, false, true, true, true, false, true},
                                    {1, 1, 1, 1, 0, 1, 0, 0}};
  auto table = cudf::table_view{{c_0, c_1}};

  auto col_ref_0 = cudf::ast::column_reference(0);
  auto col_ref_1 = cudf::ast::column_reference(1);
  auto expression =
    cudf::ast::operation(cudf::ast::ast_operator::NULL_LOGICAL_OR, col_ref_0, col_ref_1);

  auto expected = column_wrapper<bool>{{false, true, true, true, false, true, true, true},
                                       {1, 1, 1, 1, 0, 1, 1, 0}};
  auto result   = Executor::compute_column(table, expression);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result->view(), verbosity);
}

TYPED_TEST(TransformTest, ScalarOnly)
{
  using Executor = TypeParam;

  auto column = column_wrapper<int>{1, 2, 3, 4, 5};
  auto table  = cudf::table_view{{column}};

  cudf::ast::tree tree{};

  auto first_value  = cudf::numeric_scalar(0);
  auto second_value = cudf::numeric_scalar(1);
  auto first        = cudf::ast::literal(first_value);
  auto second       = cudf::ast::literal(second_value);

  auto const& neq =
    tree.push(cudf::ast::operation{cudf::ast::ast_operator::NOT_EQUAL, first, second});

  auto result = Executor::compute_column(table, neq);

  auto expected = column_wrapper<bool>{true, true, true, true, true};

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result->view());
}

TYPED_TEST(TransformTest, ComplexScalarOnly)
{
  using Executor = TypeParam;

  auto column = column_wrapper<int>{1, 2, 3, 4, 5};
  auto table  = cudf::table_view{{column}};

  cudf::ast::tree tree{};

  auto first_value  = cudf::string_scalar("first");
  auto second_value = cudf::string_scalar("second");
  auto first        = cudf::ast::literal(first_value);
  auto second       = cudf::ast::literal(second_value);

  auto const& neq =
    tree.push(cudf::ast::operation{cudf::ast::ast_operator::NOT_EQUAL, first, second});

  auto result = Executor::compute_column(table, neq);

  auto expected = column_wrapper<bool>{true, true, true, true, true};

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result->view());
}

template <typename T>
struct DecimalComparisonTest : public cudf::test::BaseFixture {};

using DecimalComparisonParams = cudf::test::CrossProduct<Executors, cudf::test::FixedPointTypes>;

TYPED_TEST_SUITE(DecimalComparisonTest, DecimalComparisonParams);

TYPED_TEST(DecimalComparisonTest, DecimalComparison)
{
  using Executor  = cudf::test::GetType<TypeParam, 0>;
  using decimalXX = cudf::test::GetType<TypeParam, 1>;
  using RepType   = cudf::device_storage_type_t<decimalXX>;

  auto const scale = numeric::scale_type{-4};
  auto c_a         = cudf::test::fixed_point_column_wrapper<RepType>({1, 2, 3, 4}, scale);
  auto table       = cudf::table_view{{c_a}};

  auto literal_value = cudf::fixed_point_scalar<decimalXX>(2, scale, true);
  auto literal       = cudf::ast::literal(literal_value);
  auto col_ref       = cudf::ast::column_reference(0);
  auto expression    = cudf::ast::operation(cudf::ast::ast_operator::EQUAL, col_ref, literal);
  auto result        = Executor::compute_column(table, expression);

  auto expected = column_wrapper<bool>({false, true, false, false});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result->view(), verbosity);
}

TYPED_TEST(TransformTest, FloorDivIntegerEqualComparison)
{
  using Executor = TypeParam;

  auto col   = column_wrapper<int64_t>{300'964, 300'972, 500'000, 26};
  auto table = cudf::table_view{{col}};

  auto col_ref       = cudf::ast::column_reference(0);
  auto divisor_value = cudf::numeric_scalar<int64_t>(100'000);
  auto divisor       = cudf::ast::literal(divisor_value);
  auto floor_div     = cudf::ast::operation(cudf::ast::ast_operator::FLOOR_DIV, col_ref, divisor);

  auto zero_value = cudf::numeric_scalar<int64_t>(0);
  auto zero       = cudf::ast::literal(zero_value);
  auto eq_expr    = cudf::ast::operation(cudf::ast::ast_operator::EQUAL, floor_div, zero);

  auto result   = Executor::compute_column(table, eq_expr);
  auto expected = column_wrapper<bool>{false, false, false, true};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result->view(), verbosity);
}

TYPED_TEST(TransformTest, TrueDivIntegerEqualComparison)
{
  using Executor = TypeParam;

  auto col   = column_wrapper<int64_t>{10, 8, 7, 4};
  auto table = cudf::table_view{{col}};

  auto col_ref       = cudf::ast::column_reference(0);
  auto divisor_value = cudf::numeric_scalar<int64_t>(4);
  auto divisor       = cudf::ast::literal(divisor_value);
  auto true_div      = cudf::ast::operation(cudf::ast::ast_operator::TRUE_DIV, col_ref, divisor);

  auto two_value = cudf::numeric_scalar<double>(2.0);
  auto two       = cudf::ast::literal(two_value);
  auto eq_expr   = cudf::ast::operation(cudf::ast::ast_operator::EQUAL, true_div, two);

  auto result   = Executor::compute_column(table, eq_expr);
  auto expected = column_wrapper<bool>{false, true, false, false};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result->view(), verbosity);
}

TYPED_TEST(TransformTest, FloorDivIntegerNegativeOperands)
{
  using Executor = TypeParam;

  auto col   = column_wrapper<int64_t>{-7, 7, -6, 6};
  auto table = cudf::table_view{{col}};

  auto col_ref           = cudf::ast::column_reference(0);
  auto divisor_value_pos = cudf::numeric_scalar<int64_t>(2);
  auto divisor_pos       = cudf::ast::literal(divisor_value_pos);
  auto floor_div_pos =
    cudf::ast::operation(cudf::ast::ast_operator::FLOOR_DIV, col_ref, divisor_pos);
  auto result_pos   = Executor::compute_column(table, floor_div_pos);
  auto expected_pos = column_wrapper<int64_t>{-4, 3, -3, 3};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected_pos, result_pos->view(), verbosity);

  auto divisor_value_neg = cudf::numeric_scalar<int64_t>(-2);
  auto divisor_neg       = cudf::ast::literal(divisor_value_neg);
  auto floor_div_neg =
    cudf::ast::operation(cudf::ast::ast_operator::FLOOR_DIV, col_ref, divisor_neg);
  auto result_neg   = Executor::compute_column(table, floor_div_neg);
  auto expected_neg = column_wrapper<int64_t>{3, -4, 3, -3};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected_neg, result_neg->view(), verbosity);
}

TYPED_TEST(TransformTest, PowIntegerEqualComparison)
{
  using Executor = TypeParam;

  auto col   = column_wrapper<int64_t>{2, 3, 4, 2};
  auto table = cudf::table_view{{col}};

  auto col_ref    = cudf::ast::column_reference(0);
  auto exp_value  = cudf::numeric_scalar<int64_t>(2);
  auto exp_scalar = cudf::ast::literal(exp_value);
  auto pow_expr   = cudf::ast::operation(cudf::ast::ast_operator::POW, col_ref, exp_scalar);

  auto sixteen_value = cudf::numeric_scalar<int64_t>(16);
  auto sixteen       = cudf::ast::literal(sixteen_value);
  auto eq_expr       = cudf::ast::operation(cudf::ast::ast_operator::EQUAL, pow_expr, sixteen);

  auto result   = Executor::compute_column(table, eq_expr);
  auto expected = column_wrapper<bool>{false, false, true, false};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result->view(), verbosity);
}

TYPED_TEST(TransformTest, PowIntegerZeroExponent)
{
  using Executor = TypeParam;

  auto col   = column_wrapper<int64_t>{2, 3, 4, 5};
  auto table = cudf::table_view{{col}};

  auto col_ref    = cudf::ast::column_reference(0);
  auto exp_value  = cudf::numeric_scalar<int64_t>(0);
  auto exp_scalar = cudf::ast::literal(exp_value);
  auto pow_expr   = cudf::ast::operation(cudf::ast::ast_operator::POW, col_ref, exp_scalar);

  auto result   = Executor::compute_column(table, pow_expr);
  auto expected = column_wrapper<int64_t>{1, 1, 1, 1};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result->view(), verbosity);
}

TYPED_TEST(TransformTest, PowIntegerZeroBase)
{
  using Executor = TypeParam;

  auto col   = column_wrapper<int64_t>{0, 0, 0, 0};
  auto table = cudf::table_view{{col}};

  auto col_ref    = cudf::ast::column_reference(0);
  auto exp_value  = cudf::numeric_scalar<int64_t>(3);
  auto exp_scalar = cudf::ast::literal(exp_value);
  auto pow_expr   = cudf::ast::operation(cudf::ast::ast_operator::POW, col_ref, exp_scalar);

  auto result   = Executor::compute_column(table, pow_expr);
  auto expected = column_wrapper<int64_t>{0, 0, 0, 0};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result->view(), verbosity);
}

TYPED_TEST(TransformTest, PowIntegerNegativeExponent)
{
  using Executor = TypeParam;

  auto col   = column_wrapper<int64_t>{2, 3, 4, 5};
  auto table = cudf::table_view{{col}};

  auto col_ref    = cudf::ast::column_reference(0);
  auto exp_value  = cudf::numeric_scalar<int64_t>(-1);
  auto exp_scalar = cudf::ast::literal(exp_value);
  auto pow_expr   = cudf::ast::operation(cudf::ast::ast_operator::POW, col_ref, exp_scalar);

  auto result   = Executor::compute_column(table, pow_expr);
  auto expected = column_wrapper<int64_t>{0, 0, 0, 0};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result->view(), verbosity);
}

template <typename T>
struct DecimalTests : public cudf::test::BaseFixture {};

// decimal128 intermediates exceed the 8-byte IntermediateDataType limit, so
// only test decimal32 and decimal64 here.
using DecimalArithmeticParams =
  cudf::test::CrossProduct<Executors, cudf::test::Types<numeric::decimal32, numeric::decimal64>>;
TYPED_TEST_SUITE(DecimalTests, DecimalArithmeticParams);

// Regression test for https://github.com/NVIDIA/cudf/issues/21980
// Nested decimal expressions lose scale in intermediate return types,
// causing "non-matching operand types" at parse time.
TYPED_TEST(DecimalTests, NestedDecimalArithmetic)
{
  using Executor  = cudf::test::GetType<TypeParam, 0>;
  using decimalXX = cudf::test::GetType<TypeParam, 1>;
  using RepType   = cudf::device_storage_type_t<decimalXX>;

  auto const scale = numeric::scale_type{-2};

  // col0 = {10.00, 20.00, 30.00, 40.00}  (rep values: 1000, 2000, 3000, 4000)
  // col1 = {0.05,  0.10,  0.15,  0.20}   (rep values: 5, 10, 15, 20)
  auto c_0   = cudf::test::fixed_point_column_wrapper<RepType>({1000, 2000, 3000, 4000}, scale);
  auto c_1   = cudf::test::fixed_point_column_wrapper<RepType>({5, 10, 15, 20}, scale);
  auto table = cudf::table_view{{c_0, c_1}};

  // AST: col0 * (literal - col1)
  // literal = 1.00 (rep=100, scale=-2)
  // SUB result scale = min(-2, -2) = -2
  // MUL result scale = -2 + -2 = -4
  auto literal_value = cudf::fixed_point_scalar<decimalXX>(RepType{100}, scale, true);
  auto literal       = cudf::ast::literal(literal_value);
  auto col_ref_0     = cudf::ast::column_reference(0);
  auto col_ref_1     = cudf::ast::column_reference(1);

  cudf::ast::tree tree{};
  auto const& sub_expr =
    tree.push(cudf::ast::operation(cudf::ast::ast_operator::SUB, literal, col_ref_1));
  auto const& mul_expr =
    tree.push(cudf::ast::operation(cudf::ast::ast_operator::MUL, col_ref_0, sub_expr));

  auto result = Executor::compute_column(table, mul_expr);

  // Expected: col0 * (1.00 - col1)
  // Row 0: 10.00 * (1.00 - 0.05) = 10.00 * 0.95 = 9.5000  => rep 95000 at scale -4
  // Row 1: 20.00 * (1.00 - 0.10) = 20.00 * 0.90 = 18.0000 => rep 180000 at scale -4
  // Row 2: 30.00 * (1.00 - 0.15) = 30.00 * 0.85 = 25.5000 => rep 255000 at scale -4
  // Row 3: 40.00 * (1.00 - 0.20) = 40.00 * 0.80 = 32.0000 => rep 320000 at scale -4
  auto const expected_scale = numeric::scale_type{-4};
  auto expected             = cudf::test::fixed_point_column_wrapper<RepType>(
    {RepType{95000}, RepType{180000}, RepType{255000}, RepType{320000}}, expected_scale);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result->view(), verbosity);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result->view(), verbosity);
}

TYPED_TEST(DecimalTests, DecimalDivide)
{
  using Executor  = cudf::test::GetType<TypeParam, 0>;
  using decimalXX = cudf::test::GetType<TypeParam, 1>;
  using RepType   = cudf::device_storage_type_t<decimalXX>;

  auto const scale = numeric::scale_type{-2};

  // col0 = {10.00, 20.00, 30.00, 40.00}  (rep values: 1000, 2000, 3000, 4000)
  // col1 = {0.05,  0.10,  0.15,  0.20}   (rep values: 5, 10, 15, 20)
  auto c_0   = cudf::test::fixed_point_column_wrapper<RepType>({1000, 2000, 3000, 4000}, scale);
  auto c_1   = cudf::test::fixed_point_column_wrapper<RepType>({5, 10, 15, 20}, scale);
  auto table = cudf::table_view{{c_0, c_1}};

  // AST: col0 / (literal + col1)
  // literal = 10.00 (rep=1000, scale=-2)
  // ADD result scale = min(-2, -2) = -2
  // DIV result scale = -2 - -2 = 0
  auto literal_value = cudf::fixed_point_scalar<decimalXX>(RepType{1000}, scale, true);  // 10
  auto literal       = cudf::ast::literal(literal_value);
  auto col_ref_0     = cudf::ast::column_reference(0);
  auto col_ref_1     = cudf::ast::column_reference(1);

  cudf::ast::tree tree{};
  auto const& add_expr =
    tree.push(cudf::ast::operation(cudf::ast::ast_operator::ADD, literal, col_ref_1));
  auto const& div_expr =
    tree.push(cudf::ast::operation(cudf::ast::ast_operator::DIV, col_ref_0, add_expr));

  auto result = Executor::compute_column(table, div_expr);

  // Expected: col0 * (10.00 + col1)
  // Row 0: 10.00 / (10.00 + 0.05) = 10.00 / 10.05 = 0 at scale 0
  // Row 1: 20.00 / (10.00 + 0.10) = 20.00 / 10.10 = 1 at scale 0
  // Row 2: 30.00 / (10.00 + 0.15) = 30.00 / 10.15 = 2 at scale 0
  // Row 3: 40.00 / (10.00 + 0.20) = 40.00 / 10.20 = 3 at scale 0
  auto const expected_scale = numeric::scale_type{0};
  auto expected             = cudf::test::fixed_point_column_wrapper<RepType>(
    {RepType{0}, RepType{1}, RepType{2}, RepType{3}}, expected_scale);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result->view(), verbosity);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result->view(), verbosity);
}

TYPED_TEST(DecimalTests, DecimalComparator)
{
  using Executor  = cudf::test::GetType<TypeParam, 0>;
  using decimalXX = cudf::test::GetType<TypeParam, 1>;
  using RepType   = cudf::device_storage_type_t<decimalXX>;

  auto const scale = numeric::scale_type{-2};

  // col0 = {10.00, 20.00, 30.00, 40.00}  (rep values: 1000, 2000, 3000, 4000)
  // col1 = {0.05,  0.10,  0.15,  0.20}   (rep values: 5, 10, 15, 20)
  auto c_0   = cudf::test::fixed_point_column_wrapper<RepType>({1000, 2000, 3000, 4000}, scale);
  auto c_1   = cudf::test::fixed_point_column_wrapper<RepType>({5, 10, 15, 20}, scale);
  auto table = cudf::table_view{{c_0, c_1}};

  auto value0    = cudf::fixed_point_scalar<decimalXX>(RepType{1000}, scale, true);  // 10
  auto literal0  = cudf::ast::literal(value0);
  auto col_ref_0 = cudf::ast::column_reference(0);
  auto value1    = cudf::fixed_point_scalar<decimalXX>(RepType{20}, scale, true);  // 0.2
  auto literal1  = cudf::ast::literal(value1);
  auto col_ref_1 = cudf::ast::column_reference(1);

  {
    cudf::ast::tree tree{};
    auto const& expr =
      tree.push(cudf::ast::operation(cudf::ast::ast_operator::LESS, literal0, col_ref_0));
    auto expected = cudf::test::fixed_width_column_wrapper<bool>({0, 1, 1, 1});
    auto result   = Executor::compute_column(table, expr);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result->view());
  }
  {
    cudf::ast::tree tree{};
    auto const& expr =
      tree.push(cudf::ast::operation(cudf::ast::ast_operator::GREATER, literal1, col_ref_1));
    auto expected = cudf::test::fixed_width_column_wrapper<bool>({1, 1, 1, 0});
    auto result   = Executor::compute_column(table, expr);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result->view());
  }
}

TYPED_TEST(DecimalTests, DecimalDifferentScales)
{
  using Executor  = cudf::test::GetType<TypeParam, 0>;
  using decimalXX = cudf::test::GetType<TypeParam, 1>;
  using RepType   = cudf::device_storage_type_t<decimalXX>;

  auto scale1 = numeric::scale_type{0};
  auto scale2 = numeric::scale_type{-2};

  auto value0   = cudf::fixed_point_scalar<decimalXX>(RepType{10}, scale1, true);
  auto literal0 = cudf::ast::literal(value0);
  auto c_0 = cudf::test::fixed_point_column_wrapper<RepType>({500, 1000, 2000, 3000, 4000}, scale2);
  auto table     = cudf::table_view({c_0});
  auto col_ref_0 = cudf::ast::column_reference(0);

  {
    cudf::ast::tree tree{};
    auto const& expr =
      tree.push(cudf::ast::operation(cudf::ast::ast_operator::EQUAL, col_ref_0, literal0));
    auto expected = cudf::test::fixed_width_column_wrapper<bool>({0, 1, 0, 0, 0});
    auto result   = Executor::compute_column(table, expr);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result->view());
  }
  {
    cudf::ast::tree tree{};
    auto const& expr =
      tree.push(cudf::ast::operation(cudf::ast::ast_operator::DIV, col_ref_0, literal0));
    auto expected =
      cudf::test::fixed_point_column_wrapper<RepType>({50, 100, 200, 300, 400}, scale2);
    auto result = Executor::compute_column(table, expr);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result->view());
  }
  {
    cudf::ast::tree tree{};
    auto const& expr =
      tree.push(cudf::ast::operation(cudf::ast::ast_operator::SUB, col_ref_0, literal0));
    auto expected =
      cudf::test::fixed_point_column_wrapper<RepType>({-500, 0, 1000, 2000, 3000}, scale2);
    auto result = Executor::compute_column(table, expr);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result->view());
  }
}

TYPED_TEST(DecimalTests, LessConsumesMulOfDecimals)
{
  using Executor  = cudf::test::GetType<TypeParam, 0>;
  using decimalXX = cudf::test::GetType<TypeParam, 1>;
  using RepType   = cudf::device_storage_type_t<decimalXX>;

  auto const scale = numeric::scale_type{-2};
  // Values at scale=-2:  col_a in {1, 2, 5, 10, 25, 50}.00,
  // col_thresh = 0.20, col_avg = 25.00.  Expected: col_a < 5.00 → [1,1,0,0,0,0].
  auto col_a =
    cudf::test::fixed_point_column_wrapper<RepType>({100, 200, 500, 1000, 2500, 5000}, scale);
  auto col_thresh =
    cudf::test::fixed_point_column_wrapper<RepType>({20, 20, 20, 20, 20, 20}, scale);
  auto col_avg =
    cudf::test::fixed_point_column_wrapper<RepType>({2500, 2500, 2500, 2500, 2500, 2500}, scale);
  auto table = cudf::table_view{{col_a, col_thresh, col_avg}};

  // Path 1: single fused AST -- col_a < (col_thresh * col_avg)
  auto ra     = cudf::ast::column_reference(0);
  auto rt     = cudf::ast::column_reference(1);
  auto rv     = cudf::ast::column_reference(2);
  auto mul    = cudf::ast::operation(cudf::ast::ast_operator::MUL, rt, rv);
  auto lt     = cudf::ast::operation(cudf::ast::ast_operator::LESS, ra, mul);
  auto result = Executor::compute_column(table, lt);

  // Path 2: chained binary_operation, no AST intermediate
  auto decimal_type = cudf::data_type{cudf::type_to_id<decimalXX>(), numeric::scale_type{-4}};
  auto tmp = cudf::binary_operation(col_thresh, col_avg, cudf::binary_operator::MUL, decimal_type);
  auto ref_result = cudf::binary_operation(
    col_a, tmp->view(), cudf::binary_operator::LESS, cudf::data_type{cudf::type_id::BOOL8});

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), ref_result->view());
}

TYPED_TEST(TransformTest, NullPropagatesViaSmallTypeIntermediate)
{
  using Executor = TypeParam;

  auto a     = cudf::test::fixed_width_column_wrapper<int32_t>{{1, 2, 3, 4}, {1, 0, 1, 1}};
  auto b     = cudf::test::fixed_width_column_wrapper<int32_t>{{10, 10, 10, 10}, {1, 1, 1, 1}};
  auto c     = cudf::test::fixed_width_column_wrapper<int32_t>{{5, 5, 5, 5}, {1, 1, 0, 1}};
  auto table = cudf::table_view{{a, b, c}};

  auto ra  = cudf::ast::column_reference(0);
  auto rb  = cudf::ast::column_reference(1);
  auto rc  = cudf::ast::column_reference(2);
  auto mul = cudf::ast::operation(cudf::ast::ast_operator::MUL, ra, rb);
  auto add = cudf::ast::operation(cudf::ast::ast_operator::ADD, mul, rc);

  // row 0: 1*10+5  = 15 (valid)
  // row 1: null*10 = null → null+5 = null
  // row 2: 3*10    = 30  → 30+null = null
  // row 3: 4*10+5  = 45 (valid)
  auto expected = column_wrapper<int32_t>{{15, 0, 0, 45}, {1, 0, 0, 1}};
  auto result   = Executor::compute_column(table, add);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result->view(), verbosity);
}

TYPED_TEST(DecimalTests, LessConsumesMulOfDecimalsWithNulls)
{
  using Executor  = cudf::test::GetType<TypeParam, 0>;
  using decimalXX = cudf::test::GetType<TypeParam, 1>;
  using RepType   = cudf::device_storage_type_t<decimalXX>;

  auto const scale = numeric::scale_type{-2};
  // col_a  at scale=-2: {1.00, null, 5.00, 10.00}
  // thresh at scale=-2: {0.20, 0.20, null, 0.20}
  // avg    at scale=-2: {25.00, 25.00, 25.00, 25.00} (no nulls)
  auto col_a =
    cudf::test::fixed_point_column_wrapper<RepType>({100, 200, 500, 1000}, {1, 0, 1, 1}, scale);
  auto col_thresh =
    cudf::test::fixed_point_column_wrapper<RepType>({20, 20, 20, 20}, {1, 1, 0, 1}, scale);
  auto col_avg = cudf::test::fixed_point_column_wrapper<RepType>({2500, 2500, 2500, 2500}, scale);
  auto table   = cudf::table_view{{col_a, col_thresh, col_avg}};

  auto ra  = cudf::ast::column_reference(0);
  auto rt  = cudf::ast::column_reference(1);
  auto rv  = cudf::ast::column_reference(2);
  auto mul = cudf::ast::operation(cudf::ast::ast_operator::MUL, rt, rv);
  auto lt  = cudf::ast::operation(cudf::ast::ast_operator::LESS, ra, mul);

  // row 0: 1.00 < (0.20*25.00 = 5.00) → true
  // row 1: col_a=null                  → null
  // row 2: col_thresh=null → MUL=null  → null
  // row 3: 10.00 < 5.00                → false
  auto expected = cudf::test::fixed_width_column_wrapper<bool>({1, 0, 0, 0}, {1, 0, 0, 1});
  auto result   = Executor::compute_column(table, lt);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result->view(), verbosity);
}

TYPED_TEST(TransformTest, OperatorParityNumericCasts)
{
  using Executor = TypeParam;

  auto integers = column_wrapper<int32_t>{{0, 1, 2, 3}, {1, 0, 1, 1}};
  auto floats   = column_wrapper<float>{{0.0f, 1.0f, 2.75f, 3.5f}, {1, 0, 1, 1}};
  auto bools    = column_wrapper<bool>{{false, true, true, false}, {1, 0, 1, 1}};
  auto decimals = cudf::test::fixed_point_column_wrapper<int32_t>(
    {0, 100, 275, 350}, {1, 0, 1, 1}, numeric::scale_type{-2});
  auto ref = cudf::ast::column_reference{0};

  constexpr auto casts =
    std::array{std::pair{cudf::ast::ast_operator::CAST_TO_BOOL8, cudf::type_id::BOOL8},
               std::pair{cudf::ast::ast_operator::CAST_TO_INT8, cudf::type_id::INT8},
               std::pair{cudf::ast::ast_operator::CAST_TO_INT16, cudf::type_id::INT16},
               std::pair{cudf::ast::ast_operator::CAST_TO_INT32, cudf::type_id::INT32},
               std::pair{cudf::ast::ast_operator::CAST_TO_INT64, cudf::type_id::INT64},
               std::pair{cudf::ast::ast_operator::CAST_TO_UINT8, cudf::type_id::UINT8},
               std::pair{cudf::ast::ast_operator::CAST_TO_UINT16, cudf::type_id::UINT16},
               std::pair{cudf::ast::ast_operator::CAST_TO_UINT32, cudf::type_id::UINT32},
               std::pair{cudf::ast::ast_operator::CAST_TO_UINT64, cudf::type_id::UINT64},
               std::pair{cudf::ast::ast_operator::CAST_TO_FLOAT32, cudf::type_id::FLOAT32},
               std::pair{cudf::ast::ast_operator::CAST_TO_FLOAT64, cudf::type_id::FLOAT64}};

  for (auto const& input : {cudf::column_view{integers},
                            cudf::column_view{floats},
                            cudf::column_view{bools},
                            cudf::column_view{decimals}}) {
    auto table = cudf::table_view{{input}};
    for (auto const& [op, type_id] : casts) {
      auto expression = cudf::ast::operation{op, ref};
      auto expected   = cudf::cast(input, cudf::data_type{type_id});
      auto result     = Executor::compute_column(table, expression);
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected->view(), result->view(), verbosity);
    }
  }
}

TYPED_TEST(TransformTest, NumericToDecimalCasts)
{
  using Executor = TypeParam;
  auto const ref = cudf::ast::column_reference{0};
  auto const casts =
    std::array{std::pair{cudf::ast::ast_operator::CAST_TO_DECIMAL32, cudf::type_id::DECIMAL32},
               std::pair{cudf::ast::ast_operator::CAST_TO_DECIMAL64, cudf::type_id::DECIMAL64}};

  for (auto const nullable : {false, true}) {
    auto values = nullable ? column_wrapper<double>{{0.0, 12.75, -12.75, 127.0}, {1, 1, 1, 0}}
                           : column_wrapper<double>{0.0, 12.75, -12.75, 127.0};
    for (auto const source : {cudf::type_id::BOOL8,
                              cudf::type_id::INT8,
                              cudf::type_id::INT16,
                              cudf::type_id::INT32,
                              cudf::type_id::INT64,
                              cudf::type_id::UINT8,
                              cudf::type_id::UINT16,
                              cudf::type_id::UINT32,
                              cudf::type_id::UINT64,
                              cudf::type_id::FLOAT32,
                              cudf::type_id::FLOAT64}) {
      // Keep unsigned conversions within their representable range.
      auto nonnegative = nullable ? column_wrapper<double>{{0.0, 12.75, 23.5, 127.0}, {1, 1, 1, 0}}
                                  : column_wrapper<double>{0.0, 12.75, 23.5, 127.0};
      auto const unsigned_input = cudf::is_unsigned(cudf::data_type{source});
      auto input =
        cudf::cast(unsigned_input ? cudf::column_view{nonnegative} : cudf::column_view{values},
                   cudf::data_type{source});
      for (auto const& [op, target] : casts) {
        auto expression = cudf::ast::operation{op, ref};
        auto expected   = cudf::cast(input->view(), cudf::data_type{target, 0});
        auto result     = Executor::compute_column(cudf::table_view{{input->view()}}, expression);
        CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected->view(), result->view(), verbosity);

        // Exercise decimal intermediates, including null propagation and signed values.
        auto rescale = cudf::ast::operation{
          cudf::ast::ast_operator::RESCALE, expression, numeric::scale_type{-2}};
        auto back      = cudf::ast::operation{cudf::ast::ast_operator::CAST_TO_FLOAT64, rescale};
        auto roundtrip = cudf::cast(expected->view(), cudf::data_type{cudf::type_id::FLOAT64});
        auto actual    = Executor::compute_column(cudf::table_view{{input->view()}}, back);
        CUDF_TEST_EXPECT_COLUMNS_EQUAL(roundtrip->view(), actual->view(), verbosity);
      }
    }
  }
}

TYPED_TEST(TransformTest, DecimalToNumericCasts)
{
  using Executor = TypeParam;
  auto const ref = cudf::ast::column_reference{0};
  auto const casts =
    std::array{std::pair{cudf::ast::ast_operator::CAST_TO_INT64, cudf::type_id::INT64},
               std::pair{cudf::ast::ast_operator::CAST_TO_FLOAT32, cudf::type_id::FLOAT32},
               std::pair{cudf::ast::ast_operator::CAST_TO_FLOAT64, cudf::type_id::FLOAT64}};
  for (auto const nullable : {false, true}) {
    for (auto const scale : {-2, 0, 2}) {
      auto values = nullable ? cudf::test::fixed_point_column_wrapper<int64_t>(
                                 {1275, -1275, 0, 4567}, {1, 1, 1, 0}, numeric::scale_type{scale})
                             : cudf::test::fixed_point_column_wrapper<int64_t>(
                                 {1275, -1275, 0, 4567}, numeric::scale_type{scale});
      for (auto const source : {cudf::type_id::DECIMAL32, cudf::type_id::DECIMAL64}) {
        auto input = cudf::cast(values, cudf::data_type{source, scale});
        for (auto const& [op, target] : casts) {
          auto expression = cudf::ast::operation{op, ref};
          auto expected   = cudf::cast(input->view(), cudf::data_type{target});
          auto actual     = Executor::compute_column(cudf::table_view{{input->view()}}, expression);
          CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected->view(), actual->view(), verbosity);
        }
      }
    }
  }
}

TYPED_TEST(TransformTest, OperatorParityDecimalCastsAndRescale)
{
  using Executor = TypeParam;
  constexpr auto casts =
    std::array{std::pair{cudf::ast::ast_operator::CAST_TO_DECIMAL32, cudf::type_id::DECIMAL32},
               std::pair{cudf::ast::ast_operator::CAST_TO_DECIMAL64, cudf::type_id::DECIMAL64},
               std::pair{cudf::ast::ast_operator::CAST_TO_DECIMAL128, cudf::type_id::DECIMAL128}};
  auto ref = cudf::ast::column_reference{0};

  for (bool const nullable : {false, true}) {
    auto input = nullable ? cudf::test::fixed_point_column_wrapper<int32_t>(
                              {127, -459, 780}, {1, 1, 0}, numeric::scale_type{-2})
                          : cudf::test::fixed_point_column_wrapper<int32_t>(
                              {127, -459, 780}, numeric::scale_type{-2});
    auto table = cudf::table_view{{input}};
    for (auto const& [op, type_id] : casts) {
      auto expression = cudf::ast::operation{op, ref};
      if constexpr (std::is_same_v<Executor, executor_ast>) {
        if (type_id == cudf::type_id::DECIMAL128) {
          auto equal = cudf::ast::operation{cudf::ast::ast_operator::EQUAL, expression, expression};
          EXPECT_THROW(Executor::compute_column(table, expression), cudf::data_type_error);
          EXPECT_THROW(Executor::compute_column(table, equal), cudf::data_type_error);
          continue;
        }
      }
      auto expected = cudf::cast(input, cudf::data_type{type_id, -2});
      auto result   = Executor::compute_column(table, expression);
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected->view(), result->view(), verbosity);
    }

    for (auto const scale :
         {numeric::scale_type{-3}, numeric::scale_type{-1}, numeric::scale_type{1}}) {
      auto rescale = cudf::ast::operation{cudf::ast::ast_operator::RESCALE, ref, scale};
      EXPECT_EQ(rescale.get_target_scale(), scale);
      auto expected =
        cudf::cast(input, cudf::data_type{cudf::type_id::DECIMAL32, static_cast<int32_t>(scale)});
      auto result = Executor::compute_column(table, rescale);
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected->view(), result->view(), verbosity);

      // Compare the intermediate rescale against materialized values at the target scale.
      auto comparison_table = cudf::table_view{{input, expected->view()}};
      auto expected_ref     = cudf::ast::column_reference{1};
      auto equal = cudf::ast::operation{cudf::ast::ast_operator::EQUAL, rescale, expected_ref};
      auto equal_expected = nullable ? column_wrapper<bool>{{true, true, true}, {1, 1, 0}}
                                     : column_wrapper<bool>{true, true, true};
      auto equal_result   = Executor::compute_column(comparison_table, equal);
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(equal_expected, equal_result->view(), verbosity);
    }
  }
}

TEST_F(TransformProgramTest, RescaleMetadataValidation)
{
  auto ref = cudf::ast::column_reference{0};
  EXPECT_THROW((cudf::ast::operation{cudf::ast::ast_operator::RESCALE, ref}),
               std::invalid_argument);
  EXPECT_THROW(
    (cudf::ast::operation{cudf::ast::ast_operator::CAST_TO_INT32, ref, numeric::scale_type{-2}}),
    std::invalid_argument);
  EXPECT_THROW((cudf::ast::operation{
                 cudf::ast::ast_operator::CAST_TO_DECIMAL32, ref, numeric::scale_type{-2}}),
               std::invalid_argument);
}

TYPED_TEST(TransformTest, NonDefaultStream)
{
  // This test ensures that the algorithm is stream safe when a nondefault
  // custom stream is passed. See #21920.

  using Executor = TypeParam;

  int device{};
  CUDF_CUDA_TRY(cudaGetDevice(&device));
  cuda::stream stream{cuda::device_ref{device}};

  auto c_0   = column_wrapper<int32_t>{3, 20, 1, 50};
  auto c_1   = column_wrapper<int32_t>{10, 7, 20, 0};
  auto table = cudf::table_view{{c_0, c_1}};

  auto col_ref_0  = cudf::ast::column_reference(0);
  auto col_ref_1  = cudf::ast::column_reference(1);
  auto expression = cudf::ast::operation(cudf::ast::ast_operator::ADD, col_ref_0, col_ref_1);

  auto expected = column_wrapper<int32_t>{13, 27, 21, 50};
  auto result   = Executor::compute_column(table, expression, stream);
  stream.sync();

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result->view(), verbosity);
}

TYPED_TEST(TransformTest, Decimal128Unsupported)
{
  using Executor = TypeParam;

  // column = {2000.00, 2000.00}  (rep 200000 @ scale -2)
  auto const scale = numeric::scale_type{-2};
  auto const col   = cudf::test::fixed_point_column_wrapper<__int128>{{200000, 200000}, scale};
  auto table       = cudf::table_view{{col}};

  // literal = 0.5 @ scale -2  (rep 50)
  auto half = numeric::decimal128{numeric::scaled_integer<numeric::decimal128::rep>{50, scale}};
  auto lit  = cudf::fixed_point_scalar<numeric::decimal128>(half, true);

  auto lr = cudf::ast::literal(lit);
  auto cr = cudf::ast::column_reference(0);

  auto ast = cudf::ast::operation(cudf::ast::ast_operator::MUL, lr, cr);
  if constexpr (std::is_same_v<Executor, executor_ast>) {
    EXPECT_THROW(Executor::compute_column(table, ast), cudf::data_type_error);
  } else {
    auto result = Executor::compute_column(table, ast);
    // Expected: 0.5 * 2000.00 = 1000.00  => rep 10000000 @ scale -4
    EXPECT_EQ(result->type().id(), cudf::type_id::DECIMAL128);
    EXPECT_EQ(result->type().scale(), numeric::scale_type{-4});
    auto expected = cudf::test::fixed_point_column_wrapper<__int128>{{10000000, 10000000},
                                                                     numeric::scale_type{-4}};
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*result, expected);
  }
}

TYPED_TEST(TransformTest, Decimal128IdentityOutput)
{
  using Executor = TypeParam;

  auto const input   = column_wrapper<int32_t>{0, 0};
  auto const table   = cudf::table_view{{input}};
  auto const scale   = numeric::scale_type{-2};
  auto literal_value = cudf::fixed_point_scalar<numeric::decimal128>(12345, scale, true);
  auto literal       = cudf::ast::literal(literal_value);
  auto expression    = cudf::ast::operation(cudf::ast::ast_operator::IDENTITY, literal);

  if constexpr (std::is_same_v<Executor, executor_ast>) {
    EXPECT_THROW(Executor::compute_column(table, expression), cudf::data_type_error);
  } else {
    auto result   = Executor::compute_column(table, expression);
    auto expected = cudf::test::fixed_point_column_wrapper<__int128>({12345, 12345}, scale);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result->view(), verbosity);
  }
}

struct ComputeTableJitTest : public cudf::test::BaseFixture {};

TEST_F(ComputeTableJitTest, CommonSubexpression)
{
  auto c0    = column_wrapper<int32_t>{1, 2, 3, 4};
  auto c1    = column_wrapper<int32_t>{10, 20, 30, 40};
  auto c2    = column_wrapper<int32_t>{2, 3, 4, 5};
  auto table = cudf::table_view{{c0, c1, c2}};

  auto ref0 = cudf::ast::column_reference{0};
  auto ref1 = cudf::ast::column_reference{1};
  auto ref2 = cudf::ast::column_reference{2};
  auto sum  = cudf::ast::operation{cudf::ast::ast_operator::ADD, ref0, ref1};
  auto mul  = cudf::ast::operation{cudf::ast::ast_operator::MUL, sum, ref2};
  auto sub  = cudf::ast::operation{cudf::ast::ast_operator::SUB, sum, ref2};

  std::array<std::reference_wrapper<cudf::ast::expression const>, 3> expressions{mul, sub, sum};
  auto result = cudf::compute_table_jit(table, expressions);

  auto expected_mul = column_wrapper<int32_t>{22, 66, 132, 220};
  auto expected_sub = column_wrapper<int32_t>{9, 19, 29, 39};
  auto expected_sum = column_wrapper<int32_t>{11, 22, 33, 44};
  auto expected     = cudf::table_view{{expected_mul, expected_sub, expected_sum}};

  CUDF_TEST_EXPECT_TABLES_EQUAL(expected, result->view());
}

TEST_F(ComputeTableJitTest, PerOutputNullability)
{
  auto c0    = column_wrapper<int32_t>{{1, 0, 3, 0}, {1, 0, 1, 0}};
  auto c1    = column_wrapper<int32_t>{10, 20, 30, 40};
  auto table = cudf::table_view{{c0, c1}};

  auto ref0    = cudf::ast::column_reference{0};
  auto ref1    = cudf::ast::column_reference{1};
  auto is_null = cudf::ast::operation{cudf::ast::ast_operator::IS_NULL, ref0};
  auto sum     = cudf::ast::operation{cudf::ast::ast_operator::ADD, ref0, ref1};

  std::array<std::reference_wrapper<cudf::ast::expression const>, 2> expressions{is_null, sum};
  auto result = cudf::compute_table_jit(table, expressions);

  auto expected_is_null = column_wrapper<bool>{false, true, false, true};
  auto expected_sum     = column_wrapper<int32_t>{{11, 0, 33, 0}, {1, 0, 1, 0}};
  auto expected         = cudf::table_view{{expected_is_null, expected_sum}};

  CUDF_TEST_EXPECT_TABLES_EQUAL(expected, result->view());
  EXPECT_FALSE(result->view().column(0).nullable());
  EXPECT_TRUE(result->view().column(1).nullable());
}

TEST_F(ComputeTableJitTest, IndependentNullMasks)
{
  auto c0    = column_wrapper<int32_t>{{1, 2, 3, 4}, {1, 0, 1, 0}};
  auto c1    = column_wrapper<int32_t>{{10, 20, 30, 40}, {1, 1, 0, 0}};
  auto table = cudf::table_view{{c0, c1}};

  auto ref0 = cudf::ast::column_reference{0};
  auto ref1 = cudf::ast::column_reference{1};
  auto out0 = cudf::ast::operation{cudf::ast::ast_operator::IDENTITY, ref0};
  auto out1 = cudf::ast::operation{cudf::ast::ast_operator::IDENTITY, ref1};

  std::array<std::reference_wrapper<cudf::ast::expression const>, 2> expressions{out0, out1};
  auto result = cudf::compute_table_jit(table, expressions);

  auto expected0 = column_wrapper<int32_t>{{1, 2, 3, 4}, {1, 0, 1, 0}};
  auto expected1 = column_wrapper<int32_t>{{10, 20, 30, 40}, {1, 1, 0, 0}};
  auto expected  = cudf::table_view{{expected0, expected1}};

  CUDF_TEST_EXPECT_TABLES_EQUAL(expected, result->view());
}

TEST_F(ComputeTableJitTest, UnrelatedInputNulls)
{
  auto nullable_input = column_wrapper<int32_t>{{1, 2, 3, 4}, {1, 0, 1, 0}};
  auto valid_input    = column_wrapper<int32_t>{10, 20, 30, 40};
  auto table          = cudf::table_view{{nullable_input, valid_input}};

  auto nullable_ref = cudf::ast::column_reference{0};
  auto valid_ref    = cudf::ast::column_reference{1};
  auto nullable_out = cudf::ast::operation{cudf::ast::ast_operator::IDENTITY, nullable_ref};
  auto valid_out    = cudf::ast::operation{cudf::ast::ast_operator::IDENTITY, valid_ref};

  std::array<std::reference_wrapper<cudf::ast::expression const>, 2> expressions{nullable_out,
                                                                                 valid_out};
  auto result = cudf::compute_table_jit(table, expressions);

  auto expected_nullable = column_wrapper<int32_t>{{1, 2, 3, 4}, {1, 0, 1, 0}};
  auto expected_valid    = column_wrapper<int32_t>{10, 20, 30, 40};

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected_nullable, result->view().column(0));
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(expected_valid, result->view().column(1));
  EXPECT_EQ(result->view().column(1).null_count(), 0);
}

TEST_F(ComputeTableJitTest, EmptyExpressions)
{
  auto input       = column_wrapper<int32_t>{1, 2, 3};
  auto table       = cudf::table_view{{input}};
  auto expressions = std::span<std::reference_wrapper<cudf::ast::expression const> const>{};

  EXPECT_THROW(cudf::compute_table_jit(table, expressions), cudf::logic_error);
}

TYPED_TEST(TransformTest, NanSemanticsComparisons)
{
  using Executor     = TypeParam;
  auto constexpr NaN = std::numeric_limits<double>::quiet_NaN();
  using bools        = column_wrapper<bool>;
  using op_t         = cudf::ast::ast_operator;

  auto c_0   = column_wrapper<double>{1.0, NaN, NaN, 2.0, NaN, 3.0};
  auto c_1   = column_wrapper<double>{NaN, NaN, 1.0, 2.0, 5.0, NaN};
  auto table = cudf::table_view{{c_0, c_1}};

  auto col_ref_0 = cudf::ast::column_reference(0);
  auto col_ref_1 = cudf::ast::column_reference(1);

  struct test_case {
    op_t op;
    bools unordered;
    bools ordered;
  };
  // With TOTALLY_ORDERED, NaNs are equal to each other and greater than every other value
  std::vector<test_case> cases;
  cases.push_back({op_t::EQUAL, bools{0, 0, 0, 1, 0, 0}, bools{0, 1, 0, 1, 0, 0}});
  cases.push_back({op_t::NOT_EQUAL, bools{1, 1, 1, 0, 1, 1}, bools{1, 0, 1, 0, 1, 1}});
  cases.push_back({op_t::LESS, bools{0, 0, 0, 0, 0, 0}, bools{1, 0, 0, 0, 0, 1}});
  cases.push_back({op_t::GREATER, bools{0, 0, 0, 0, 0, 0}, bools{0, 0, 1, 0, 1, 0}});
  cases.push_back({op_t::LESS_EQUAL, bools{0, 0, 0, 1, 0, 0}, bools{1, 1, 0, 1, 0, 1}});
  cases.push_back({op_t::GREATER_EQUAL, bools{0, 0, 0, 1, 0, 0}, bools{0, 1, 1, 1, 1, 0}});
  cases.push_back({op_t::NULL_EQUAL, bools{0, 0, 0, 1, 0, 0}, bools{0, 1, 0, 1, 0, 0}});

  for (auto const& tc : cases) {
    SCOPED_TRACE("operator " + std::to_string(static_cast<int>(tc.op)));
    auto expression = cudf::ast::operation(tc.op, col_ref_0, col_ref_1);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(
      tc.unordered, Executor::compute_column(table, expression)->view(), verbosity);
    expression.set_nan_semantics(cudf::nan_semantics::UNORDERED);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(
      tc.unordered, Executor::compute_column(table, expression)->view(), verbosity);
    expression.set_nan_semantics(cudf::nan_semantics::TOTALLY_ORDERED);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(
      tc.ordered, Executor::compute_column(table, expression)->view(), verbosity);
  }
}

TYPED_TEST(TransformTest, NanSemanticsNullsAndLiterals)
{
  using Executor     = TypeParam;
  auto constexpr NaN = std::numeric_limits<float>::quiet_NaN();
  using bools        = column_wrapper<bool>;

  auto c_0   = column_wrapper<float>{{NaN, 0.0f, 1.0f, NaN, NaN}, {1, 0, 1, 1, 1}};
  auto c_1   = column_wrapper<float>{{NaN, 0.0f, NaN, 0.0f, 2.0f}, {1, 0, 1, 0, 1}};
  auto table = cudf::table_view{{c_0, c_1}};

  auto col_ref_0 = cudf::ast::column_reference(0);
  auto col_ref_1 = cudf::ast::column_reference(1);

  // NULL_EQUAL: nulls are equal to each other, and with TOTALLY_ORDERED so are NaNs. The
  // interpreter returns a nullable column with no nulls, so only the values are compared.
  auto null_equal = cudf::ast::operation(cudf::ast::ast_operator::NULL_EQUAL, col_ref_0, col_ref_1);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
    bools{0, 1, 0, 0, 0}, Executor::compute_column(table, null_equal)->view(), verbosity);
  null_equal.set_nan_semantics(cudf::nan_semantics::TOTALLY_ORDERED);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
    bools{1, 1, 0, 0, 0}, Executor::compute_column(table, null_equal)->view(), verbosity);

  // EQUAL propagates nulls; comparing with a NaN literal matches NaN rows only with TOTALLY_ORDERED
  auto nan_scalar  = cudf::numeric_scalar<float>(NaN);
  auto nan_literal = cudf::ast::literal(nan_scalar);
  auto equal_nan   = cudf::ast::operation(cudf::ast::ast_operator::EQUAL, col_ref_0, nan_literal);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(bools{{0, 0, 0, 0, 0}, {1, 0, 1, 1, 1}},
                                 Executor::compute_column(table, equal_nan)->view(),
                                 verbosity);
  equal_nan.set_nan_semantics(cudf::nan_semantics::TOTALLY_ORDERED);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(bools{{1, 0, 0, 1, 1}, {1, 0, 1, 1, 1}},
                                 Executor::compute_column(table, equal_nan)->view(),
                                 verbosity);
}

TYPED_TEST(TransformTest, NanSemanticsFromRootExpression)
{
  using Executor     = TypeParam;
  auto constexpr NaN = std::numeric_limits<double>::quiet_NaN();
  using bools        = column_wrapper<bool>;

  auto c_0   = column_wrapper<double>{NaN, 1.0, NaN};
  auto c_1   = column_wrapper<double>{NaN, 2.0, 0.0};
  auto table = cudf::table_view{{c_0, c_1}};

  auto col_ref_0 = cudf::ast::column_reference(0);
  auto col_ref_1 = cudf::ast::column_reference(1);

  // (c_0 == c_0) AND (c_0 >= c_1): the setting of the root applies to both comparisons
  auto self_equal = cudf::ast::operation(cudf::ast::ast_operator::EQUAL, col_ref_0, col_ref_0);
  auto greater_equal =
    cudf::ast::operation(cudf::ast::ast_operator::GREATER_EQUAL, col_ref_0, col_ref_1);
  auto root = cudf::ast::operation(cudf::ast::ast_operator::LOGICAL_AND, self_equal, greater_equal);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(
    bools{0, 0, 0}, Executor::compute_column(table, root)->view(), verbosity);

  // The settings of sub-expressions are ignored
  self_equal.set_nan_semantics(cudf::nan_semantics::TOTALLY_ORDERED);
  greater_equal.set_nan_semantics(cudf::nan_semantics::TOTALLY_ORDERED);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(
    bools{0, 0, 0}, Executor::compute_column(table, root)->view(), verbosity);

  root.set_nan_semantics(cudf::nan_semantics::TOTALLY_ORDERED);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(
    bools{1, 0, 1}, Executor::compute_column(table, root)->view(), verbosity);
}

TYPED_TEST(TransformTest, NanSemanticsConstructor)
{
  using Executor     = TypeParam;
  auto constexpr NaN = std::numeric_limits<double>::quiet_NaN();
  using bools        = column_wrapper<bool>;

  auto c_0   = column_wrapper<double>{NaN, 1.0, NaN};
  auto c_1   = column_wrapper<double>{NaN, 2.0, 0.0};
  auto table = cudf::table_view{{c_0, c_1}};

  // An operation pushed to a tree can only be referenced as const, so the setting is passed to the
  // constructor
  auto tree                 = cudf::ast::tree{};
  auto const& c0            = tree.push(cudf::ast::column_reference(0));
  auto const& c1            = tree.push(cudf::ast::column_reference(1));
  auto const& ordered_equal = tree.push(cudf::ast::operation(
    cudf::ast::ast_operator::EQUAL, c0, c1, std::nullopt, cudf::nan_semantics::TOTALLY_ORDERED));
  auto const& ordered_not_equal =
    tree.push(cudf::ast::operation(cudf::ast::ast_operator::NOT,
                                   ordered_equal,
                                   std::nullopt,
                                   cudf::nan_semantics::TOTALLY_ORDERED));
  EXPECT_EQ(ordered_equal.get_nan_semantics(), cudf::nan_semantics::TOTALLY_ORDERED);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(
    bools{1, 0, 0}, Executor::compute_column(table, ordered_equal)->view(), verbosity);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(
    bools{0, 1, 1}, Executor::compute_column(table, ordered_not_equal)->view(), verbosity);

  auto const& unordered_equal =
    tree.push(cudf::ast::operation(cudf::ast::ast_operator::EQUAL, c0, c1));
  EXPECT_EQ(unordered_equal.get_nan_semantics(), cudf::nan_semantics::DEFAULT);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(
    bools{0, 0, 0}, Executor::compute_column(table, unordered_equal)->view(), verbosity);
}

struct TransformNanSemanticsTest : public cudf::test::BaseFixture {};

TEST_F(TransformNanSemanticsTest, PredicateForwardsToSource)
{
  auto col_ref_0 = cudf::ast::column_reference(0);
  auto col_ref_1 = cudf::ast::column_reference(1);
  auto equal     = cudf::ast::operation(cudf::ast::ast_operator::EQUAL, col_ref_0, col_ref_1);
  auto predicate = cudf::ast::detail::predicate(equal);
  EXPECT_EQ(predicate.get_nan_semantics(), cudf::nan_semantics::DEFAULT);

  // A setting made on the source after the predicate is constructed is reported
  equal.set_nan_semantics(cudf::nan_semantics::TOTALLY_ORDERED);
  EXPECT_EQ(predicate.get_nan_semantics(), cudf::nan_semantics::TOTALLY_ORDERED);

  // A setting made on the predicate itself is ignored
  predicate.set_nan_semantics(cudf::nan_semantics::UNORDERED);
  EXPECT_EQ(predicate.get_nan_semantics(), cudf::nan_semantics::TOTALLY_ORDERED);
}

CUDF_TEST_PROGRAM_MAIN()
