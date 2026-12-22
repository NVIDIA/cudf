/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "jit/row_ir.hpp"

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/cudf_gtest.hpp>

#include <cudf/ast/expressions.hpp>
#include <cudf/ast/jit/aggregation.hpp>
#include <cudf/ast/jit/udf.hpp>
#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/detail/utilities/buffer_factories.hpp>
#include <cudf/groupby.hpp>
#include <cudf/reduction.hpp>
#include <cudf/reduction/approx_distinct_count.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/sorting.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/transform.hpp>

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

namespace aj           = cudf::ast::jit;
using expression_roots = std::vector<std::reference_wrapper<cudf::ast::expression const>>;
template <typename T>
using column_values = cudf::test::fixed_width_column_wrapper<T>;

std::unique_ptr<cudf::table> run_aggregate(
  cudf::table_view input,
  expression_roots const& roots,
  std::optional<cudf::device_span<cudf::size_type const>> offsets = std::nullopt)
{
  return cudf::detail::row_ir::ast_converter::aggregate(
    roots, {}, input, offsets, cudf::get_default_stream(), cudf::get_current_device_resource_ref());
}

struct RowIRAggregationTest : cudf::test::BaseFixture {};

TEST_F(RowIRAggregationTest, WholeInput)
{
  column_values<int32_t> input{1, 2, 3, 4};
  cudf::table_view table{{input}};
  cudf::ast::tree tree;
  auto const& x = tree.emplace<cudf::ast::column_reference>(0);
  expression_roots roots{tree.emplace<aj::sum>(x),
                         tree.emplace<aj::count>(x),
                         tree.emplace<aj::mean>(x),
                         tree.emplace<aj::min>(x),
                         tree.emplace<aj::max>(x),
                         tree.emplace<aj::m2>(x),
                         tree.emplace<aj::all>(x),
                         tree.emplace<aj::any>(x)};
  auto result = run_aggregate(table, roots);
  ASSERT_EQ(result->num_rows(), 1);
  ASSERT_EQ(result->num_columns(), 8);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->get_column(0), (column_values<int64_t>{10}));
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->get_column(1), (column_values<int32_t>{4}));
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->get_column(2), (column_values<double>{2.5}));
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->get_column(3), (column_values<int32_t>{1}));
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->get_column(4), (column_values<int32_t>{4}));
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->get_column(5), (column_values<double>{5}));
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->get_column(6), (column_values<bool>{true}));
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->get_column(7), (column_values<bool>{true}));
}

TEST_F(RowIRAggregationTest, SegmentedNullsAndEmptySegments)
{
  column_values<int32_t> input{{1, 2, 3, 4}, {true, false, true, true}};
  cudf::table_view table{{input}};
  cudf::ast::tree tree;
  auto const& x = tree.emplace<cudf::ast::column_reference>(0);
  expression_roots roots{
    tree.emplace<aj::sum>(x), tree.emplace<aj::count>(x), tree.emplace<aj::mean>(x)};
  auto offsets = cudf::detail::make_device_buffer(
    std::vector<int32_t>{0, 0, 2, 4, 4}, cudf::get_default_stream(), mr());
  auto result = run_aggregate(table, roots, offsets);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
    result->get_column(0), (column_values<int64_t>{{0, 1, 7, 0}, {false, true, true, false}}));
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->get_column(1), (column_values<int32_t>{0, 1, 2, 0}));
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
    result->get_column(2),
    (column_values<double>{{0.0, 1.0, 3.5, 0.0}, {false, true, true, false}}));
}

TEST_F(RowIRAggregationTest, GroupedRowsUseExistingGroupbyOffsets)
{
  column_values<double> input{10, 20, 30, 40};
  column_values<int64_t> second{10, 20, 30, 40};
  column_values<int32_t> key{2, 1, 2, 1};
  cudf::table_view table{{input, second}}, keys{{key}};
  cudf::ast::tree tree;
  auto const& x = tree.emplace<cudf::ast::column_reference>(0);
  auto const& y = tree.emplace<cudf::ast::column_reference>(1);
  expression_roots roots{tree.emplace<aj::sum>(x),
                         tree.emplace<aj::mean>(x),
                         tree.emplace<aj::variance>(x),
                         tree.emplace<aj::stddev>(x),
                         tree.emplace<aj::covariance>(x, y),
                         tree.emplace<aj::correlation>(x, y),
                         tree.emplace<aj::min_by>(x, y),
                         tree.emplace<aj::max_by>(x, y),
                         tree.emplace<aj::count_distinct>(y),
                         tree.emplace<aj::sum>(y, aj::overflow_policy::ERROR)};
  cudf::groupby::groupby grouping{keys};
  auto groups  = grouping.get_groups(table);
  auto offsets = cudf::detail::make_device_buffer(groups.offsets, cudf::get_default_stream(), mr());
  auto result  = run_aggregate(groups.values->view(), roots, offsets);
  cudf::column_view starts{cudf::data_type{cudf::type_id::INT32},
                           static_cast<int32_t>(groups.offsets.size() - 1),
                           offsets.data(),
                           nullptr,
                           0};
  auto distinct = cudf::gather(groups.keys->view(), starts, cudf::out_of_bounds_policy::DONT_CHECK);
  std::vector<cudf::column_view> columns{distinct->view().column(0)};
  for (auto c : result->view())
    columns.push_back(c);
  auto ordered = cudf::sort(cudf::table_view{columns});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(ordered->get_column(0), (column_values<int32_t>{1, 2}));
  std::array<std::array<double, 2>, 8> expected{{{60, 40},
                                                 {30, 20},
                                                 {200, 200},
                                                 {std::sqrt(200.0), std::sqrt(200.0)},
                                                 {200, 200},
                                                 {1, 1},
                                                 {20, 10},
                                                 {40, 30}}};
  for (size_t i = 0; i < expected.size(); ++i) {
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
      ordered->get_column(i + 1), (column_values<double>(expected[i].begin(), expected[i].end())));
  }
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(ordered->get_column(9), (column_values<int32_t>{2, 2}));
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(ordered->get_column(10), (column_values<int64_t>{60, 40}));
}

TEST_F(RowIRAggregationTest, HostBoundaryRunsOncePerLowering)
{
  column_values<int32_t> input{1, 2, 3};
  cudf::table_view table{{input}};
  int calls = 0;
  cudf::ast::tree tree;
  auto const& x = tree.emplace<cudf::ast::column_reference>(0);
  aj::host_udf callback{.symbol = "copy",
                        .function =
                          [&](auto columns, auto stream, auto resource) {
                            ++calls;
                            return std::make_unique<cudf::column>(columns[0], stream, resource);
                          },
                        .output_type = cudf::data_type{cudf::type_id::INT32},
                        .input_types = {cudf::data_type{cudf::type_id::INT32}}};
  auto const& materialized = aj::call(tree, callback, {x});
  expression_roots roots{tree.emplace<aj::sum>(materialized),
                         tree.emplace<aj::count>(materialized)};
  auto first = run_aggregate(table, roots);
  EXPECT_EQ(calls, 1);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(first->get_column(0), (column_values<int64_t>{6}));
  column_values<int32_t> other{4, 5};
  auto second = run_aggregate(cudf::table_view{{other}}, roots);
  EXPECT_EQ(calls, 2);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(second->get_column(0), (column_values<int64_t>{9}));
}

TEST_F(RowIRAggregationTest, BatchedHostUdaf)
{
  column_values<int32_t> input{1, 2, 3, 4};
  cudf::table_view table{{input}};
  int calls = 0;
  cudf::ast::tree tree;
  auto const& x = tree.emplace<cudf::ast::column_reference>(0);
  aj::host_udaf callback{.symbol = "native_segmented_sum",
                         .function =
                           [&](auto columns, auto offsets, auto stream, auto resource) {
                             ++calls;
                             EXPECT_EQ(offsets.size(), std::size_t{4});
                             return cudf::segmented_reduce(
                               columns[0],
                               offsets,
                               *cudf::make_sum_aggregation<cudf::segmented_reduce_aggregation>(),
                               cudf::data_type{cudf::type_id::INT64},
                               cudf::null_policy::EXCLUDE,
                               stream,
                               resource);
                           },
                         .output_type = cudf::data_type{cudf::type_id::INT64},
                         .input_types = {cudf::data_type{cudf::type_id::INT32}}};
  expression_roots roots{aj::call(tree, callback, {x})};
  auto offsets = cudf::detail::make_device_buffer(
    std::vector<int32_t>{0, 0, 2, 4}, cudf::get_default_stream(), mr());
  auto result = run_aggregate(table, roots, offsets);
  EXPECT_EQ(calls, 1);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->get_column(0),
                                      (column_values<int64_t>{{0, 3, 7}, {false, true, true}}));
}

TEST_F(RowIRAggregationTest, NativeCountDistinctAndCheckedSum)
{
  column_values<int32_t> input{{1, 2, 2, 3, 0}, {true, true, true, true, false}};
  cudf::table_view table{{input}};
  cudf::ast::tree tree;
  auto const& x = tree.emplace<cudf::ast::column_reference>(0);
  expression_roots roots{tree.emplace<aj::count_distinct>(x),
                         tree.emplace<aj::sum>(x, aj::overflow_policy::NULLIFY)};
  auto result = run_aggregate(table, roots);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->get_column(0), (column_values<int32_t>{3}));
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->get_column(1), (column_values<int64_t>{8}));
}

TEST_F(RowIRAggregationTest, ZeroOutputsKeepCardinality)
{
  cudf::table_view input{std::vector<cudf::column_view>{}, 5};
  EXPECT_EQ(run_aggregate(input, {})->num_rows(), 1);
  auto offsets = cudf::detail::make_device_buffer(
    std::vector<int32_t>{0, 0, 2, 5}, cudf::get_default_stream(), mr());
  EXPECT_EQ(run_aggregate(input, {}, offsets)->num_rows(), 3);
}

TEST_F(RowIRAggregationTest, NativeOffsetsStartAfterZero)
{
  column_values<int32_t> input{99, 2, 1, 2, 88};
  cudf::table_view table{{input}};
  cudf::ast::tree tree;
  auto const& x = tree.emplace<cudf::ast::column_reference>(0);
  expression_roots roots{tree.emplace<aj::count_distinct>(x)};
  auto offsets = cudf::detail::make_device_buffer(
    std::vector<int32_t>{1, 1, 4}, cudf::get_default_stream(), mr());
  auto result = run_aggregate(table, roots, offsets);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->get_column(0), (column_values<int32_t>{0, 2}));
}

TEST_F(RowIRAggregationTest, DeviceUdafUsesReductionAbi)
{
  column_values<int32_t> input{{1, 2, 3, 4}, {true, false, true, true}};
  cudf::table_view table{{input}};
  auto fragment = cudf::compile_cuda_to_lto_ir(R"CUDA(
#include <cudf/udf_includes.hpp>
#pragma nv_hdrstop
extern "C" __device__ cudf::errc expt_test_init(int64_t* state) {*state=0;return cudf::errc::SUCCESS;}
extern "C" __device__ cudf::errc expt_test_update(int64_t* state,int32_t value) {*state+=value*value;return cudf::errc::SUCCESS;}
extern "C" __device__ cudf::errc expt_test_merge(int64_t* state,int64_t value) {*state+=value;return cudf::errc::SUCCESS;}
extern "C" __device__ cudf::errc expt_test_finalize(int64_t* out,int64_t state) {*out=state;return cudf::errc::SUCCESS;}
extern "C" __device__ cudf::errc expt_test_filter(bool* selected,int32_t value) {*selected=value>1;return cudf::errc::SUCCESS;}
)CUDA");
  auto module   = fragment.view();
  aj::udaf function{.initialize  = "expt_test_init",
                    .update      = "expt_test_update",
                    .merge       = "expt_test_merge",
                    .finalize    = "expt_test_finalize",
                    .state_types = {cudf::data_type{cudf::type_id::INT64}},
                    .input_types = {cudf::data_type{cudf::type_id::INT32}},
                    .output_type = cudf::data_type{cudf::type_id::INT64},
                    .fragments   = {&module, 1}};
  cudf::ast::tree tree;
  auto const& x = tree.emplace<cudf::ast::column_reference>(0);
  expression_roots roots{aj::call(tree, function, {x})};
  auto result = run_aggregate(table, roots);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->get_column(0), (column_values<int64_t>{26}));
  auto offsets = cudf::detail::make_device_buffer(
    std::vector<int32_t>{0, 0, 2, 4}, cudf::get_default_stream(), mr());
  result = run_aggregate(table, roots, offsets);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->get_column(0), (column_values<int64_t>{0, 1, 25}));
  function.filter             = "expt_test_filter";
  function.filter_input_types = {cudf::data_type{cudf::type_id::INT32}};
  expression_roots filtered{aj::call(tree, function, {x}, {x})};
  auto selected = run_aggregate(table, filtered, offsets);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(selected->get_column(0), (column_values<int64_t>{0, 0, 25}));
}

TEST_F(RowIRAggregationTest, HashAggregatesAreMultisets)
{
  column_values<int32_t> input{{1, 2, 2, 99}, {true, true, true, false}};
  column_values<int32_t> reversed{{2, 2, 1, 88}, {true, true, true, false}};
  cudf::table_view table{{input}};
  cudf::ast::tree tree;
  auto const& x = tree.emplace<cudf::ast::column_reference>(0);
  expression_roots roots{tree.emplace<aj::murmurhash>(x), tree.emplace<aj::xxhash>(x)};
  auto a = run_aggregate(table, roots), b = run_aggregate(cudf::table_view{{reversed}}, roots);
  for (int i = 0; i < 2; ++i)
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(a->get_column(i), b->get_column(i));
  column_values<int32_t> empty{};
  auto identity = run_aggregate(cudf::table_view{{empty}}, roots);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(identity->get_column(0), (column_values<uint32_t>{0}));
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(identity->get_column(1), (column_values<uint64_t>{0}));
}

TEST_F(RowIRAggregationTest, FilteredOperatorAndNativeInvocations)
{
  column_values<int32_t> numerators{8, 9, 10};
  column_values<int32_t> denominators{2, 0, 2};
  column_values<bool> selected{true, false, true};
  cudf::table_view input{{numerators, denominators, selected}};
  cudf::ast::tree tree;
  auto const& x         = tree.emplace<cudf::ast::column_reference>(0);
  auto const& y         = tree.emplace<cudf::ast::column_reference>(1);
  auto const& predicate = tree.emplace<cudf::ast::column_reference>(2);
  auto const& divided   = aj::operation(tree, aj::op::DIV_OVERFLOW, {x, y});
  auto const& sum       = tree.emplace<aj::sum>(divided);
  auto const& distinct  = tree.emplace<aj::count_distinct>(divided);
  expression_roots roots{tree.emplace<aj::aggregation_filter>(sum, predicate),
                         tree.emplace<aj::aggregation_filter>(distinct, predicate)};
  auto result = run_aggregate(input, roots);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->get_column(0), (column_values<int64_t>{9}));
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->get_column(1), (column_values<int32_t>{2}));
}

TEST_F(RowIRAggregationTest, BooleanNullsAndEmptyIdentity)
{
  column_values<int32_t> input{{0, 1, 9}, {true, true, false}};
  cudf::table_view table{{input}};
  cudf::ast::tree tree;
  auto const& x = tree.emplace<cudf::ast::column_reference>(0);
  expression_roots roots{tree.emplace<aj::all>(x),
                         tree.emplace<aj::any>(x),
                         tree.emplace<aj::count>(),
                         tree.emplace<aj::count>(x, cudf::null_policy::INCLUDE)};
  auto result = run_aggregate(table, roots);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->get_column(0), (column_values<bool>{false}));
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->get_column(1), (column_values<bool>{true}));
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->get_column(2), (column_values<int32_t>{3}));
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->get_column(3), (column_values<int32_t>{3}));
}
TEST_F(RowIRAggregationTest, StringExtrema)
{
  cudf::test::strings_column_wrapper input{"third", "first", "second"};
  cudf::table_view table{{input}};
  cudf::ast::tree tree;
  auto const& x = tree.emplace<cudf::ast::column_reference>(0);
  expression_roots roots{tree.emplace<aj::min>(x), tree.emplace<aj::max>(x)};
  auto result = run_aggregate(table, roots);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->get_column(0),
                                      (cudf::test::strings_column_wrapper{"first"}));
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->get_column(1),
                                      (cudf::test::strings_column_wrapper{"third"}));
}

TEST_F(RowIRAggregationTest, DecimalAggregationRetainsScale)
{
  cudf::test::fixed_point_column_wrapper<int64_t> input{{125, 250, 375}, numeric::scale_type{-2}};
  cudf::ast::tree tree;
  auto const& x = tree.emplace<cudf::ast::column_reference>(0);
  expression_roots roots{tree.emplace<aj::sum>(x), tree.emplace<aj::mean>(x)};
  auto result = run_aggregate(cudf::table_view{{input}}, roots);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
    result->get_column(0),
    (cudf::test::fixed_point_column_wrapper<int64_t>{{750}, numeric::scale_type{-2}}));
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
    result->get_column(1),
    (cudf::test::fixed_point_column_wrapper<int64_t>{{250}, numeric::scale_type{-2}}));
}

TEST_F(RowIRAggregationTest, NullOnlyAndZeroSegmentIdentities)
{
  column_values<int32_t> input{{1, 2}, {false, false}};
  cudf::table_view table{{input}};
  cudf::ast::tree tree;
  auto const& x = tree.emplace<cudf::ast::column_reference>(0);
  expression_roots roots{tree.emplace<aj::count_distinct>(x),
                         tree.emplace<aj::count_distinct>(
                           x, aj::aggregation_options{.null_handling = cudf::null_policy::INCLUDE}),
                         tree.emplace<aj::count>(x),
                         tree.emplace<aj::sum>(x)};
  auto result = run_aggregate(table, roots);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->get_column(0), (column_values<int32_t>{0}));
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->get_column(1), (column_values<int32_t>{1}));
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->get_column(2), (column_values<int32_t>{0}));
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->get_column(3),
                                      (column_values<int64_t>{{0}, {false}}));
  auto groups = cudf::detail::make_device_buffer(
    std::vector<int32_t>{0, 0, 2, 2}, cudf::get_default_stream(), mr());
  auto segmented = run_aggregate(table, roots, groups);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(segmented->get_column(0), (column_values<int32_t>{0, 0, 0}));
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(segmented->get_column(1), (column_values<int32_t>{0, 1, 0}));
  auto offsets =
    cudf::detail::make_device_buffer(std::vector<int32_t>{1}, cudf::get_default_stream(), mr());
  auto empty = run_aggregate(table, roots, offsets);
  EXPECT_EQ(empty->num_rows(), 0);
  EXPECT_EQ(empty->num_columns(), 4);
}

TEST_F(RowIRAggregationTest, RowExpressionsBroadcastScalarAggregates)
{
  column_values<double> input{10, 20, 30, 40};
  cudf::table_view table{{input}};
  cudf::ast::tree tree;
  auto const& x        = tree.emplace<cudf::ast::column_reference>(0);
  auto const& mean     = tree.emplace<aj::mean>(x);
  auto const& centered = tree.emplace<cudf::ast::operation>(cudf::ast::ast_operator::SUB, x, mean);
  expression_roots roots{centered};
  auto result = cudf::detail::row_ir::ast_converter::evaluate(
    roots, {}, table, std::nullopt, cudf::get_default_stream(), mr());
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->get_column(0),
                                      (column_values<double>{-15, -5, 5, 15}));
  auto offsets = cudf::detail::make_device_buffer(
    std::vector<int32_t>{1, 1, 3}, cudf::get_default_stream(), mr());
  auto segmented = cudf::detail::row_ir::ast_converter::evaluate(
    roots, {}, table, offsets, cudf::get_default_stream(), mr());
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
    segmented->get_column(0), (column_values<double>{{0, -5, 5, 0}, {false, true, true, false}}));
}

TEST_F(RowIRAggregationTest, RejectsInvalidInputsAndHostResults)
{
  column_values<int32_t> input{1, 2};
  cudf::table_view table{{input}};
  cudf::ast::tree tree;
  auto const& x   = tree.emplace<cudf::ast::column_reference>(0);
  auto const& sum = tree.emplace<aj::sum>(x);
  auto offsets =
    cudf::detail::make_device_buffer(std::vector<int32_t>{0, 3}, cudf::get_default_stream(), mr());
  EXPECT_THROW(run_aggregate(table, {sum}, offsets), std::invalid_argument);
  EXPECT_THROW(run_aggregate(table, {x}), std::invalid_argument);
  aj::host_udf callback{
    .symbol      = "bad_result",
    .function    = [](auto, auto, auto) { return cudf::make_empty_column(cudf::type_id::INT32); },
    .output_type = cudf::data_type{cudf::type_id::INT32},
    .input_types = {cudf::data_type{cudf::type_id::INT32}}};
  auto const& bad = aj::call(tree, callback, {x});
  EXPECT_THROW(run_aggregate(table, {tree.emplace<aj::sum>(bad)}), std::invalid_argument);
}

TEST_F(RowIRAggregationTest, ProjectionFailuresKeepOperatorContext)
{
  column_values<int32_t> numerator{8, 9};
  column_values<int32_t> denominator{2, 0};
  cudf::ast::tree tree;
  auto const& x       = tree.emplace<cudf::ast::column_reference>(0);
  auto const& y       = tree.emplace<cudf::ast::column_reference>(1);
  auto const& divided = aj::operation(
    tree, aj::op::DIV_OVERFLOW, {x, y}, cudf::error_policy::PROPAGATE, std::nullopt, 31);
  expression_roots roots{tree.emplace<aj::sum>(divided)};
  try {
    auto result = run_aggregate(cudf::table_view{{numerator, denominator}}, roots);
    FAIL() << "Division by zero must propagate from the projection";
  } catch (cudf::evaluation_error const& error) {
    EXPECT_EQ(error.row_index(), 1);
    EXPECT_EQ(error.op(), aj::op::DIV_OVERFLOW);
    EXPECT_EQ(error.expression_id(), 31);
  }
}

TEST_F(RowIRAggregationTest, SegmentedDistinctNullsNaNsAndUnsortedDuplicates)
{
  auto nan = std::numeric_limits<double>::quiet_NaN();
  column_values<double> input{{2.0, 1.0, 2.0, nan, nan, 9.0, -0.0, +0.0},
                              {true, true, true, true, true, false, true, true}};
  cudf::ast::tree tree;
  auto const& x = tree.emplace<cudf::ast::column_reference>(0);
  expression_roots roots{
    tree.emplace<aj::count_distinct>(x),
    tree.emplace<aj::count_distinct>(
      x, aj::aggregation_options{.null_handling = cudf::null_policy::INCLUDE})};
  auto offsets = cudf::detail::make_device_buffer(
    std::vector<int32_t>{0, 0, 8}, cudf::get_default_stream(), mr());
  auto result = run_aggregate(cudf::table_view{{input}}, roots, offsets);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->get_column(0), (column_values<int32_t>{0, 4}));
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->get_column(1), (column_values<int32_t>{0, 5}));
}

TEST_F(RowIRAggregationTest, StatisticsUsePairwiseCompleteRows)
{
  column_values<double> x{{1, 2, 3, 4, 7, 9}, {true, true, false, true, true, true}};
  column_values<int32_t> y{{2, 4, 999, 8, 14, 18}, {true, false, true, true, true, true}};
  cudf::table_view input{{x, y}};
  cudf::ast::tree tree;
  auto const& a = tree.emplace<cudf::ast::column_reference>(0);
  auto const& b = tree.emplace<cudf::ast::column_reference>(1);
  expression_roots roots{tree.emplace<aj::variance>(a),
                         tree.emplace<aj::stddev>(a),
                         tree.emplace<aj::covariance>(a, b),
                         tree.emplace<aj::covariance>(a, b, 0),
                         tree.emplace<aj::correlation>(a, b)};
  auto result = run_aggregate(input, roots);
  std::array<double, 5> expected{11.3, std::sqrt(11.3), 24.5, 18.375, 1.0};
  for (size_t i = 0; i < expected.size(); ++i) {
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->get_column(i),
                                        (column_values<double>{expected[i]}));
  }
  auto offsets = cudf::detail::make_device_buffer(
    std::vector<int32_t>{0, 0, 1, 4, 6}, cudf::get_default_stream(), mr());
  result = run_aggregate(input, roots, offsets);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
    result->get_column(0), (column_values<double>{{0, 0, 2, 2}, {false, false, true, true}}));
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
    result->get_column(1),
    (column_values<double>{{0.0, 0.0, std::sqrt(2.0), std::sqrt(2.0)},
                           {false, false, true, true}}));
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
    result->get_column(2), (column_values<double>{{0, 0, 0, 4}, {false, false, false, true}}));
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
    result->get_column(3), (column_values<double>{{0, 0, 0, 2}, {false, true, true, true}}));
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
    result->get_column(4), (column_values<double>{{0, 0, 0, 1}, {false, false, false, true}}));
  auto zero =
    cudf::detail::make_device_buffer(std::vector<int32_t>{0}, cudf::get_default_stream(), mr());
  EXPECT_EQ(run_aggregate(input, roots, zero)->num_rows(), 0);
}

TEST_F(RowIRAggregationTest, PopulationVarianceAndConstantCorrelation)
{
  column_values<double> x{2, 4, 6};
  column_values<double> constant{5, 5, 5};
  column_values<int32_t> negative{-4, -8, -12};
  cudf::ast::tree tree;
  auto const& a = tree.emplace<cudf::ast::column_reference>(0);
  auto const& b = tree.emplace<cudf::ast::column_reference>(1);
  auto const& c = tree.emplace<cudf::ast::column_reference>(2);
  auto result   = run_aggregate(cudf::table_view{{x, constant, negative}},
                                {tree.emplace<aj::variance>(a, 0),
                                 tree.emplace<aj::stddev>(a, 0),
                                 tree.emplace<aj::correlation>(a, b),
                                 tree.emplace<aj::covariance>(a, c),
                                 tree.emplace<aj::correlation>(a, c)});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->get_column(0), (column_values<double>{8.0 / 3}));
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->get_column(1),
                                      (column_values<double>{std::sqrt(8.0 / 3)}));
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
    result->get_column(2), (column_values<double>{std::numeric_limits<double>::quiet_NaN()}));
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->get_column(3), (column_values<double>{-8}));
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->get_column(4), (column_values<double>{-1}));
}

TEST_F(RowIRAggregationTest, StatisticsMergeAcrossBlocks)
{
  std::vector<double> x(8192), y(x.size());
  std::vector<bool> valid_x(x.size()), valid_y(x.size());
  long double mean_x = 0, mean_y = 0, cross = 0;
  size_t count = 0;
  for (size_t i = 0; i < x.size(); ++i) {
    x[i]       = 1e6 + static_cast<double>(i % 17);
    y[i]       = 3 * x[i] + 7;
    valid_x[i] = i % 7 != 0;
    valid_y[i] = i % 11 != 0;
    if (valid_x[i] && valid_y[i]) {
      mean_x += x[i];
      mean_y += y[i];
      ++count;
    }
  }
  mean_x /= count;
  mean_y /= count;
  for (size_t i = 0; i < x.size(); ++i)
    if (valid_x[i] && valid_y[i]) cross += (x[i] - mean_x) * (y[i] - mean_y);
  column_values<double> a(x.begin(), x.end(), valid_x.begin());
  column_values<double> b(y.begin(), y.end(), valid_y.begin());
  cudf::ast::tree tree;
  auto const& lhs = tree.emplace<cudf::ast::column_reference>(0);
  auto const& rhs = tree.emplace<cudf::ast::column_reference>(1);
  auto result     = run_aggregate(
    cudf::table_view{{a, b}},
    {tree.emplace<aj::covariance>(lhs, rhs), tree.emplace<aj::correlation>(lhs, rhs)});
  for (int i = 0; i < 2; ++i) {
    auto scalar = cudf::get_element(result->view().column(i), 0);
    EXPECT_NEAR(static_cast<cudf::numeric_scalar<double> const&>(*scalar).value(),
                i == 0 ? static_cast<double>(cross / (count - 1)) : 1.0,
                1e-7);
  }
}

TEST_F(RowIRAggregationTest, AssociatedValuesPreserveNullsAndFirstTies)
{
  cudf::test::strings_column_wrapper values{{"first", "second", "ignored", "last", "unused"},
                                            {true, true, false, true, true}};
  column_values<int32_t> orders{{5, 5, 0, 9, -100}, {true, true, true, true, false}};
  cudf::ast::tree tree;
  auto const& value = tree.emplace<cudf::ast::column_reference>(0);
  auto const& order = tree.emplace<cudf::ast::column_reference>(1);
  expression_roots roots{tree.emplace<aj::min_by>(value, order),
                         tree.emplace<aj::max_by>(value, order)};
  auto result = run_aggregate(cudf::table_view{{values, orders}}, roots);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->get_column(0),
                                      (cudf::test::strings_column_wrapper({""}, {false})));
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->get_column(1),
                                      (cudf::test::strings_column_wrapper{"last"}));
  auto offsets = cudf::detail::make_device_buffer(
    std::vector<int32_t>{0, 0, 2, 4, 5}, cudf::get_default_stream(), mr());
  result = run_aggregate(cudf::table_view{{values, orders}}, roots, offsets);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
    result->get_column(0),
    (cudf::test::strings_column_wrapper{{"", "first", "", ""}, {false, true, false, false}}));
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
    result->get_column(1),
    (cudf::test::strings_column_wrapper{{"", "first", "last", ""}, {false, true, true, false}}));
}

TEST_F(RowIRAggregationTest, SumOverflowPoliciesUsePromotedResultType)
{
  auto max = std::numeric_limits<int64_t>::max();
  column_values<int64_t> values{max, int64_t{1}, -max, int64_t{-2}};
  cudf::ast::tree tree;
  auto const& x       = tree.emplace<cudf::ast::column_reference>(0);
  auto const& wrap    = tree.emplace<aj::sum>(x);
  auto const& nullify = tree.emplace<aj::sum>(x, aj::overflow_policy::NULLIFY);
  auto const& error   = tree.emplace<aj::sum>(x, aj::overflow_policy::ERROR);
  auto offsets        = cudf::detail::make_device_buffer(
    std::vector<int32_t>{0, 0, 2, 4}, cudf::get_default_stream(), mr());
  auto result = run_aggregate(cudf::table_view{{values}}, {wrap, nullify}, offsets);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
    result->get_column(0),
    (column_values<int64_t>{
      {int64_t{0}, std::numeric_limits<int64_t>::min(), std::numeric_limits<int64_t>::max()},
      {false, true, true}}));
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->get_column(1),
                                      (column_values<int64_t>{{0, 0, 0}, {false, false, false}}));
  EXPECT_THROW(run_aggregate(cudf::table_view{{values}}, {error}, offsets), std::overflow_error);
  result = run_aggregate(cudf::table_view{{values}}, {nullify, error});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->get_column(0), (column_values<int64_t>{-1}));
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->get_column(1), (column_values<int64_t>{-1}));
  column_values<int32_t> narrow{std::numeric_limits<int32_t>::max(), 1};
  result = run_aggregate(cudf::table_view{{narrow}}, {nullify, error});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
    result->get_column(0),
    (column_values<int64_t>{static_cast<int64_t>(std::numeric_limits<int32_t>::max()) + 1}));
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->get_column(1), result->get_column(0));
}

TEST_F(RowIRAggregationTest, ApproxDistinctHasBoundedStateAndIgnoresDuplicates)
{
  std::vector<int32_t> values(50000);
  for (size_t i = 0; i < values.size(); ++i)
    values[i] = i % 10000;
  column_values<int32_t> repeated(values.begin(), values.end());
  column_values<int32_t> unique(values.begin(), values.begin() + 10000);
  cudf::ast::tree tree;
  auto const& x        = tree.emplace<cudf::ast::column_reference>(0);
  auto const& estimate = tree.emplace<aj::approx_count_distinct>(x);
  auto result          = run_aggregate(cudf::table_view{{repeated}}, {estimate});
  auto expected        = run_aggregate(cudf::table_view{{unique}}, {estimate});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->get_column(0), expected->get_column(0));
  auto scalar = cudf::get_element(result->view().column(0), 0);
  EXPECT_NEAR(static_cast<cudf::numeric_scalar<int64_t> const&>(*scalar).value(), 10000, 500);
  auto const& precise =
    tree.emplace<aj::approx_count_distinct>(x, aj::aggregation_options{.precision = 14});
  result = run_aggregate(cudf::table_view{{repeated}}, {precise});
  scalar = cudf::get_element(result->view().column(0), 0);
  EXPECT_NEAR(static_cast<cudf::numeric_scalar<int64_t> const&>(*scalar).value(), 10000, 500);
  auto const& invalid =
    tree.emplace<aj::approx_count_distinct>(x, aj::aggregation_options{.precision = 3});
  EXPECT_THROW(run_aggregate(cudf::table_view{{repeated}}, {invalid}), std::invalid_argument);
}

TEST_F(RowIRAggregationTest, ApproxDistinctMatchesNativeNullAndFloatingHandling)
{
  double nan       = std::numeric_limits<double>::quiet_NaN();
  double other_nan = std::bit_cast<double>(uint64_t{0x7ff8000000000042});
  column_values<double> repeated{{nan, other_nan, -0.0, +0.0, 7.0, 7.0, 0.0},
                                 {true, true, true, true, true, true, false}};
  column_values<double> canonical{{nan, 0.0, 7.0, 0.0}, {true, true, true, false}};
  cudf::ast::tree tree;
  auto const& x = tree.emplace<cudf::ast::column_reference>(0);
  expression_roots roots{
    tree.emplace<aj::approx_count_distinct>(x),
    tree.emplace<aj::approx_count_distinct>(
      x, aj::aggregation_options{.null_handling = cudf::null_policy::INCLUDE})};
  for (auto const& input : {cudf::column_view{repeated}, cudf::column_view{canonical}}) {
    auto actual = run_aggregate(cudf::table_view{{input}}, roots);
    for (int i = 0; i < 2; ++i) {
      cudf::approx_distinct_count native{
        cudf::table_view{{input}},
        12,
        i == 0 ? cudf::null_policy::EXCLUDE : cudf::null_policy::INCLUDE,
        cudf::nan_policy::NAN_IS_VALID};
      CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
        actual->get_column(i), (column_values<int64_t>{static_cast<int64_t>(native.estimate())}));
    }
  }
  column_values<double> segments{{1.0, 1.0, 0.0, 0.0}, {true, true, false, false}};
  auto offsets = cudf::detail::make_device_buffer(
    std::vector<int32_t>{0, 0, 2, 4}, cudf::get_default_stream(), mr());
  auto result = run_aggregate(cudf::table_view{{segments}}, roots, offsets);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->get_column(0), (column_values<int64_t>{0, 1, 0}));
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->get_column(1), (column_values<int64_t>{0, 1, 1}));
  auto zero =
    cudf::detail::make_device_buffer(std::vector<int32_t>{0}, cudf::get_default_stream(), mr());
  EXPECT_EQ(run_aggregate(cudf::table_view{{segments}}, roots, zero)->num_rows(), 0);
  cudf::test::strings_column_wrapper strings{"a", "a", "b"};
  cudf::test::strings_column_wrapper strings_unique{"a", "b"};
  result        = run_aggregate(cudf::table_view{{strings}}, roots);
  auto expected = run_aggregate(cudf::table_view{{strings_unique}}, roots);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->get_column(0), expected->get_column(0));
}

TEST_F(RowIRAggregationTest, CheckedDecimalSumRetainsScale)
{
  auto max = std::numeric_limits<int64_t>::max();
  cudf::test::fixed_point_column_wrapper<int64_t> input{{max, int64_t{1}}, numeric::scale_type{-2}};
  cudf::ast::tree tree;
  auto const& x       = tree.emplace<cudf::ast::column_reference>(0);
  auto const& nullify = tree.emplace<aj::sum>(x, aj::overflow_policy::NULLIFY);
  auto const& error   = tree.emplace<aj::sum>(x, aj::overflow_policy::ERROR);
  auto result         = run_aggregate(cudf::table_view{{input}}, {nullify});
  EXPECT_EQ(result->view().column(0).type(), (cudf::data_type{cudf::type_id::DECIMAL64, -2}));
  EXPECT_EQ(result->view().column(0).null_count(), 1);
  EXPECT_THROW(run_aggregate(cudf::table_view{{input}}, {error}), std::overflow_error);
}

TEST_F(RowIRAggregationTest, BitwiseAggregationsSkipNullsAndPreserveWidth)
{
  using u64 = uint64_t;
  auto high = u64{1} << 63;
  column_values<u64> values{{high | 0xf0, high | 0x0f, high | 0x0f, u64{0}},
                            {true, true, true, false}};
  cudf::ast::tree tree;
  auto const& x = tree.emplace<cudf::ast::column_reference>(0);
  expression_roots roots{
    tree.emplace<aj::bit_and>(x), tree.emplace<aj::bit_or>(x), tree.emplace<aj::bit_xor>(x)};
  auto result = run_aggregate(cudf::table_view{{values}}, roots);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->get_column(0), (column_values<u64>{high}));
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->get_column(1), (column_values<u64>{high | 0xff}));
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->get_column(2), (column_values<u64>{high | 0xf0}));
  auto offsets = cudf::detail::make_device_buffer(
    std::vector<int32_t>{0, 0, 1, 3, 4}, cudf::get_default_stream(), mr());
  result = run_aggregate(cudf::table_view{{values}}, roots, offsets);
  for (int i = 0; i < 3; ++i) {
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
      result->get_column(i),
      (column_values<u64>{{u64{0}, high | 0xf0, i == 2 ? u64{0} : high | 0x0f, u64{0}},
                          {false, true, true, false}}));
  }
  column_values<int8_t> signed_values{-1, -2};
  result = run_aggregate(cudf::table_view{{signed_values}}, roots);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->get_column(0), (column_values<int8_t>{-2}));
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->get_column(1), (column_values<int8_t>{-1}));
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->get_column(2), (column_values<int8_t>{1}));
  column_values<double> floating{1.0, 2.0};
  for (auto const& root : roots) {
    EXPECT_THROW(run_aggregate(cudf::table_view{{floating}}, {root}), std::invalid_argument);
  }
}
