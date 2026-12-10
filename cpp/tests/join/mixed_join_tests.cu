/*
 * SPDX-FileCopyrightText: Copyright (c) 2021-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/debug_utilities.hpp>
#include <cudf_test/testing_main.hpp>
#include <cudf_test/type_lists.hpp>

#include <cudf/ast/expressions.hpp>
#include <cudf/ast/jit/udf.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/detail/utilities/vector_factories.hpp>
#include <cudf/errc.hpp>
#include <cudf/join/conditional_join.hpp>
#include <cudf/join/hash_join.hpp>
#include <cudf/join/join.hpp>
#include <cudf/join/mixed_join.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/transform.hpp>
#include <cudf/udf.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/evaluation_error.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <rmm/exec_policy.hpp>

#include <cuda/iterator>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/host_vector.h>
#include <thrust/sort.h>

#include <cudf_test_fragments.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <numeric>
#include <optional>
#include <random>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {
using PairJoinReturn   = std::pair<std::unique_ptr<rmm::device_uvector<cudf::size_type>>,
                                   std::unique_ptr<rmm::device_uvector<cudf::size_type>>>;
using SingleJoinReturn = std::unique_ptr<rmm::device_uvector<cudf::size_type>>;
using NullMaskVector   = std::vector<bool>;

template <typename T>
using ColumnVector = std::vector<std::vector<T>>;

template <typename T>
using NullableColumnVector = std::vector<std::pair<std::vector<T>, NullMaskVector>>;

// Common column references.
auto const col_ref_left_0  = cudf::ast::column_reference(0, cudf::ast::table_reference::LEFT);
auto const col_ref_right_0 = cudf::ast::column_reference(0, cudf::ast::table_reference::RIGHT);

// Common expressions.
auto left_zero_eq_right_zero =
  cudf::ast::operation(cudf::ast::ast_operator::EQUAL, col_ref_left_0, col_ref_right_0);

// Helper to generate JIT predicate for simple column comparison
template <typename T>
std::string make_jit_comparison(
  int num_left_cols, int num_right_cols, int left_col_idx, int right_col_idx, std::string const& op)
{
  auto type_str = cudf::type_to_name(cudf::data_type{cudf::type_to_id<T>()});
  std::stringstream ss;
  ss << "__device__ void predicate(bool* output";
  for (int i = 0; i < num_left_cols; ++i)
    ss << ", " << type_str << " left_col" << i;
  for (int i = 0; i < num_right_cols; ++i)
    ss << ", " << type_str << " right_col" << i;
  ss << ") {\n";
  ss << "  *output = left_col" << left_col_idx << " " << op << " right_col" << right_col_idx
     << ";\n";
  ss << "}\n";
  return ss.str();
}

// Generate a single pair of left/right non-nullable columns of random data
// suitable for testing a join against a reference join implementation.
template <typename T>
std::pair<std::vector<T>, std::vector<T>> gen_random_repeated_columns(
  unsigned int N_left            = 10000,
  unsigned int num_repeats_left  = 10,
  unsigned int N_right           = 10000,
  unsigned int num_repeats_right = 10)
{
  // Generate columns of num_repeats repeats of the integer range [0, num_unique),
  // then merge a shuffled version and compare to hash join.
  unsigned int num_unique_left  = N_left / num_repeats_left;
  unsigned int num_unique_right = N_right / num_repeats_right;

  std::vector<T> left(N_left);
  std::vector<T> right(N_right);

  for (unsigned int i = 0; i < num_repeats_left; ++i) {
    std::iota(std::next(left.begin(), num_unique_left * i),
              std::next(left.begin(), num_unique_left * (i + 1)),
              0);
  }
  for (unsigned int i = 0; i < num_repeats_right; ++i) {
    std::iota(std::next(right.begin(), num_unique_right * i),
              std::next(right.begin(), num_unique_right * (i + 1)),
              0);
  }

  std::random_device rd;
  std::mt19937 gen(rd());
  std::shuffle(left.begin(), left.end(), gen);
  std::shuffle(right.begin(), right.end(), gen);
  return std::pair(std::move(left), std::move(right));
}

// Generate a single pair of left/right nullable columns of random data
// suitable for testing a join against a reference join implementation.
template <typename T>
std::pair<std::pair<std::vector<T>, std::vector<bool>>,
          std::pair<std::vector<T>, std::vector<bool>>>
gen_random_nullable_repeated_columns(unsigned int N = 10000, unsigned int num_repeats = 10)
{
  auto [left, right] = gen_random_repeated_columns<T>(N, num_repeats);

  std::vector<bool> left_nulls(N);
  std::vector<bool> right_nulls(N);

  // Seed with a real random value, if available
  std::random_device rd;
  std::mt19937 gen(rd());
  std::uniform_real_distribution<> uniform_dist(0, 1);

  std::generate(left_nulls.begin(), left_nulls.end(), [&uniform_dist, &gen]() {
    return uniform_dist(gen) > 0.5;
  });
  std::generate(right_nulls.begin(), right_nulls.end(), [&uniform_dist, &gen]() {
    return uniform_dist(gen) > 0.5;
  });

  return std::pair(std::pair(std::move(left), std::move(left_nulls)),
                   std::pair(std::move(right), std::move(right_nulls)));
}

}  // namespace

/**
 * Fixture for all mixed hash + conditional joins.
 */
template <typename T>
struct MixedJoinTest : public cudf::test::BaseFixture {
  /**
   * Convenience utility for parsing initializer lists of input data into
   * suitable inputs for tables.
   */
  template <typename U>
  std::tuple<std::vector<cudf::test::fixed_width_column_wrapper<T>>,
             std::vector<cudf::test::fixed_width_column_wrapper<T>>,
             std::vector<cudf::column_view>,
             std::vector<cudf::column_view>,
             cudf::table_view,
             cudf::table_view,
             cudf::table_view,
             cudf::table_view>
  parse_input(std::vector<U> left_data,
              std::vector<U> right_data,
              std::vector<cudf::size_type> equality_columns,
              std::vector<cudf::size_type> conditional_columns)
  {
    auto wrapper_generator = [](U& v) {
      if constexpr (std::is_same_v<U, std::vector<T>>) {
        return cudf::test::fixed_width_column_wrapper<T>(v.begin(), v.end());
      } else if constexpr (std::is_same_v<U, std::pair<std::vector<T>, std::vector<bool>>>) {
        return cudf::test::fixed_width_column_wrapper<T>(
          v.first.begin(), v.first.end(), v.second.begin());
      }
      throw std::runtime_error("Invalid input to parse_input.");
      return cudf::test::fixed_width_column_wrapper<T>();
    };

    // Note that we need to maintain the column wrappers otherwise the
    // resulting column views will be referencing potentially invalid memory.
    std::vector<cudf::test::fixed_width_column_wrapper<T>> left_wrappers;
    std::vector<cudf::column_view> left_columns;
    for (auto v : left_data) {
      left_wrappers.push_back(wrapper_generator(v));
      left_columns.push_back(left_wrappers.back());
    }

    std::vector<cudf::test::fixed_width_column_wrapper<T>> right_wrappers;
    std::vector<cudf::column_view> right_columns;
    for (auto v : right_data) {
      right_wrappers.push_back(wrapper_generator(v));
      right_columns.push_back(right_wrappers.back());
    }

    auto left  = cudf::table_view(left_columns);
    auto right = cudf::table_view(right_columns);

    return std::make_tuple(std::move(left_wrappers),
                           std::move(right_wrappers),
                           std::move(left_columns),
                           std::move(right_columns),
                           left.select(equality_columns),
                           right.select(equality_columns),
                           left.select(conditional_columns),
                           right.select(conditional_columns));
  }

  /**
   * Compare two join results, sorting both before comparison since order is not guaranteed.
   */
  void compare_join_results(PairJoinReturn const& expected_result,
                            PairJoinReturn const& actual_result)
  {
    auto device_results_to_host = [](PairJoinReturn const& result) {
      // Create column views from device_uvectors
      auto left_view  = cudf::column_view(cudf::data_type{cudf::type_to_id<cudf::size_type>()},
                                         result.first->size(),
                                         result.first->data(),
                                         nullptr,
                                         0);
      auto right_view = cudf::column_view(cudf::data_type{cudf::type_to_id<cudf::size_type>()},
                                          result.second->size(),
                                          result.second->data(),
                                          nullptr,
                                          0);
      auto left_host  = cudf::test::to_host<cudf::size_type>(left_view).first;
      auto right_host = cudf::test::to_host<cudf::size_type>(right_view).first;
      return std::make_pair(left_host, right_host);
    };

    auto [expected_left, expected_right] = device_results_to_host(expected_result);
    auto [actual_left, actual_right]     = device_results_to_host(actual_result);

    // Create pairs for sorting
    std::vector<std::pair<cudf::size_type, cudf::size_type>> expected_pairs;
    std::vector<std::pair<cudf::size_type, cudf::size_type>> actual_pairs;

    for (size_t i = 0; i < expected_left.size(); ++i) {
      expected_pairs.emplace_back(expected_left[i], expected_right[i]);
    }
    for (size_t i = 0; i < actual_left.size(); ++i) {
      actual_pairs.emplace_back(actual_left[i], actual_right[i]);
    }

    // Sort both results since order is not guaranteed
    std::sort(expected_pairs.begin(), expected_pairs.end());
    std::sort(actual_pairs.begin(), actual_pairs.end());

    EXPECT_EQ(expected_pairs.size(), actual_pairs.size());
    EXPECT_TRUE(std::equal(expected_pairs.begin(), expected_pairs.end(), actual_pairs.begin()));
  }
};

/**
 * Fixture for join types that return both left and right indices (inner, left,
 * and full joins).
 */
template <typename T>
struct MixedJoinPairReturnTest : public MixedJoinTest<T> {
  /*
   * Perform a join of tables constructed from two input data sets according to
   * verify that the outputs match the expected outputs (up to order).
   */
  virtual void _test(cudf::table_view left_equality,
                     cudf::table_view right_equality,
                     cudf::table_view left_conditional,
                     cudf::table_view right_conditional,
                     cudf::ast::operation predicate,
                     std::vector<cudf::size_type> expected_counts,
                     std::vector<std::pair<cudf::size_type, cudf::size_type>> expected_outputs,
                     cudf::null_equality compare_nulls = cudf::null_equality::EQUAL,
                     std::string const& jit_predicate  = "")
  {
    auto [result_size, actual_counts] = this->join_size(
      left_equality, right_equality, left_conditional, right_conditional, predicate, compare_nulls);
    EXPECT_TRUE(result_size == expected_outputs.size());

    auto const expected_total =
      std::accumulate(expected_counts.begin(), expected_counts.end(), std::size_t{0});
    EXPECT_EQ(expected_total, result_size);
    auto const actual_total = thrust::reduce(rmm::exec_policy_nosync(cudf::get_default_stream()),
                                             actual_counts->begin(),
                                             actual_counts->end(),
                                             std::size_t{0});
    EXPECT_EQ(actual_total, result_size);

    auto result = this->join(left_equality,
                             right_equality,
                             left_conditional,
                             right_conditional,
                             predicate,
                             compare_nulls,
                             jit_predicate);
    std::vector<std::pair<cudf::size_type, cudf::size_type>> result_pairs;
    for (size_t i = 0; i < result.first->size(); ++i) {
      // Note: Not trying to be terribly efficient here since these tests are
      // small, otherwise a batch copy to host before constructing the tuples
      // would be important.
      result_pairs.push_back({result.first->element(i, cudf::get_default_stream()),
                              result.second->element(i, cudf::get_default_stream())});
    }
    std::sort(result_pairs.begin(), result_pairs.end());
    std::sort(expected_outputs.begin(), expected_outputs.end());

    EXPECT_TRUE(std::equal(expected_outputs.begin(), expected_outputs.end(), result_pairs.begin()));
  }

  /*
   * Perform a join of tables constructed from two input data sets according to
   * the provided predicate and verify that the outputs match the expected
   * outputs (up to order).
   */
  void test(ColumnVector<T> left_data,
            ColumnVector<T> right_data,
            std::vector<cudf::size_type> equality_columns,
            std::vector<cudf::size_type> conditional_columns,
            cudf::ast::operation predicate,
            std::vector<cudf::size_type> expected_counts,
            std::vector<std::pair<cudf::size_type, cudf::size_type>> expected_outputs,
            std::string const& jit_predicate = "")
  {
    // Note that we need to maintain the column wrappers otherwise the
    // resulting column views will be referencing potentially invalid memory.
    auto [left_wrappers,
          right_wrappers,
          left_columns,
          right_columns,
          left_equality,
          right_equality,
          left_conditional,
          right_conditional] =
      this->parse_input(left_data, right_data, equality_columns, conditional_columns);
    this->_test(left_equality,
                right_equality,
                left_conditional,
                right_conditional,
                predicate,
                expected_counts,
                expected_outputs,
                cudf::null_equality::EQUAL,
                jit_predicate);
  }

  /*
   * Perform a join of tables constructed from two input data sets according to
   * the provided predicate and verify that the outputs match the expected
   * outputs (up to order).
   */
  void test_nulls(NullableColumnVector<T> left_data,
                  NullableColumnVector<T> right_data,
                  std::vector<cudf::size_type> equality_columns,
                  std::vector<cudf::size_type> conditional_columns,
                  cudf::ast::operation predicate,
                  std::vector<cudf::size_type> expected_counts,
                  std::vector<std::pair<cudf::size_type, cudf::size_type>> expected_outputs,
                  cudf::null_equality compare_nulls = cudf::null_equality::EQUAL,
                  std::string const& jit_predicate  = "")
  {
    // Note that we need to maintain the column wrappers otherwise the
    // resulting column views will be referencing potentially invalid memory.
    auto [left_wrappers,
          right_wrappers,
          left_columns,
          right_columns,
          left_equality,
          right_equality,
          left_conditional,
          right_conditional] =
      this->parse_input(left_data, right_data, equality_columns, conditional_columns);
    this->_test(left_equality,
                right_equality,
                left_conditional,
                right_conditional,
                predicate,
                expected_counts,
                expected_outputs,
                compare_nulls,
                jit_predicate);
  }

  /**
   * This method must be implemented by subclasses for specific types of joins.
   * It should be a simply forwarding of arguments to the appropriate cudf
   * mixed join API.
   */
  virtual PairJoinReturn join(cudf::table_view left_equality,
                              cudf::table_view right_equality,
                              cudf::table_view left_conditional,
                              cudf::table_view right_conditional,
                              cudf::ast::operation predicate,
                              cudf::null_equality compare_nulls = cudf::null_equality::EQUAL,
                              std::string const& jit_predicate  = "") = 0;

  /**
   * This method must be implemented by subclasses for specific types of joins.
   * It should be a simply forwarding of arguments to the appropriate cudf
   * mixed join size computation API.
   */
  virtual std::pair<std::size_t, std::unique_ptr<cuda::device_buffer<cudf::size_type>>> join_size(
    cudf::table_view left_equality,
    cudf::table_view right_equality,
    cudf::table_view left_conditional,
    cudf::table_view right_conditional,
    cudf::ast::operation predicate,
    cudf::null_equality compare_nulls = cudf::null_equality::EQUAL) = 0;
};

/**
 * Tests of mixed inner joins.
 */
template <typename T>
struct MixedInnerJoinTest : public MixedJoinPairReturnTest<T> {
  PairJoinReturn join(cudf::table_view left_equality,
                      cudf::table_view right_equality,
                      cudf::table_view left_conditional,
                      cudf::table_view right_conditional,
                      cudf::ast::operation predicate,
                      cudf::null_equality compare_nulls = cudf::null_equality::EQUAL,
                      std::string const& jit_predicate  = "") override
  {
    // Test both approaches and verify they produce the same results
    auto mixed_result = cudf::mixed_inner_join(
      left_equality, right_equality, left_conditional, right_conditional, predicate, compare_nulls);

    // Alternative approach: hash_join + filter_join_indices
    // Skip hash_join approach for empty tables (hash_join doesn't support empty tables)
    if (left_equality.num_rows() > 0 && right_equality.num_rows() > 0) {
      cudf::hash_join hash_joiner(right_equality, compare_nulls);
      auto hash_join_result = hash_joiner.inner_join(left_equality);

      // Verify AST filter_join_indices
      auto ast_filter_result = cudf::filter_join_indices(
        left_conditional,
        right_conditional,
        cudf::device_span<cudf::size_type const>(*hash_join_result.first),
        cudf::device_span<cudf::size_type const>(*hash_join_result.second),
        predicate,
        cudf::join_kind::INNER_JOIN);
      this->compare_join_results(mixed_result, ast_filter_result);

      // Verify filter_join_indices_output_size matches the materialized output size.
      auto const filter_output_size_result = cudf::filter_join_indices_output_size(
        left_conditional,
        right_conditional,
        cudf::device_span<cudf::size_type const>(*hash_join_result.first),
        cudf::device_span<cudf::size_type const>(*hash_join_result.second),
        predicate,
        cudf::join_kind::INNER_JOIN);
      EXPECT_EQ(filter_output_size_result.first, ast_filter_result.first->size());

      // Verify JIT filter_join_indices if provided
      if (!jit_predicate.empty()) {
        auto jit_filter_result = cudf::filter_join_indices_jit(
          left_conditional,
          right_conditional,
          cudf::device_span<cudf::size_type const>(*hash_join_result.first),
          cudf::device_span<cudf::size_type const>(*hash_join_result.second),
          jit_predicate,
          cudf::join_kind::INNER_JOIN);
        this->compare_join_results(mixed_result, jit_filter_result);
      }

      // Verify AST-based JIT filter_join_indices
      auto jit_ast_filter_result = cudf::filter_join_indices_jit(
        left_conditional,
        right_conditional,
        cudf::device_span<cudf::size_type const>(*hash_join_result.first),
        cudf::device_span<cudf::size_type const>(*hash_join_result.second),
        predicate,
        cudf::join_kind::INNER_JOIN);
      this->compare_join_results(mixed_result, jit_ast_filter_result);
    }

    return mixed_result;
  }

  std::pair<std::size_t, std::unique_ptr<cuda::device_buffer<cudf::size_type>>> join_size(
    cudf::table_view left_equality,
    cudf::table_view right_equality,
    cudf::table_view left_conditional,
    cudf::table_view right_conditional,
    cudf::ast::operation predicate,
    cudf::null_equality compare_nulls = cudf::null_equality::EQUAL) override
  {
    return cudf::mixed_inner_join_size(
      left_equality, right_equality, left_conditional, right_conditional, predicate, compare_nulls);
  }
};

TYPED_TEST_SUITE(MixedInnerJoinTest, cudf::test::IntegralTypesNotBool);

TYPED_TEST(MixedInnerJoinTest, Empty)
{
  this->test({}, {}, {}, {}, left_zero_eq_right_zero, {}, {});
}

TYPED_TEST(MixedInnerJoinTest, BasicEquality)
{
  // Conditional table has 2 columns each. The AST predicate compares column 0.
  auto jit_pred = make_jit_comparison<TypeParam>(2, 2, 0, 0, "==");
  this->test({{0, 1, 2}, {3, 4, 5}, {10, 20, 30}},
             {{0, 1, 3}, {5, 4, 5}, {30, 40, 50}},
             {0},
             {1, 2},
             left_zero_eq_right_zero,
             {0, 1, 0},
             {{1, 1}},
             jit_pred);
}

TYPED_TEST(MixedInnerJoinTest, BasicNullEqualityEqual)
{
  this->test_nulls({{{0, 1, 2}, {1, 1, 0}}, {{3, 4, 5}, {1, 1, 1}}, {{10, 20, 30}, {1, 1, 1}}},
                   {{{0, 1, 3}, {1, 1, 0}}, {{5, 4, 5}, {1, 1, 1}}, {{30, 40, 30}, {1, 1, 1}}},
                   {0},
                   {1, 2},
                   left_zero_eq_right_zero,
                   {0, 1, 1},
                   {{1, 1}, {2, 2}},
                   cudf::null_equality::EQUAL);
};

TYPED_TEST(MixedInnerJoinTest, BasicNullEqualityUnequal)
{
  this->test_nulls({{{0, 1, 2}, {1, 1, 0}}, {{3, 4, 5}, {1, 1, 1}}, {{10, 20, 30}, {1, 1, 1}}},
                   {{{0, 1, 3}, {1, 1, 0}}, {{5, 4, 5}, {1, 1, 1}}, {{30, 40, 30}, {1, 1, 1}}},
                   {0},
                   {1, 2},
                   left_zero_eq_right_zero,
                   {0, 1, 0},
                   {{1, 1}},
                   cudf::null_equality::UNEQUAL);
};

TYPED_TEST(MixedInnerJoinTest, AsymmetricEquality)
{
  auto jit_pred = make_jit_comparison<TypeParam>(2, 2, 0, 0, "==");
  this->test({{0, 2, 1}, {3, 5, 4}, {10, 30, 20}},
             {{0, 1, 3}, {5, 4, 5}, {30, 40, 50}},
             {0},
             {1, 2},
             left_zero_eq_right_zero,
             {0, 0, 1},
             {{2, 1}},
             jit_pred);
}

TYPED_TEST(MixedInnerJoinTest, AsymmetricLeftLargerEquality)
{
  auto jit_pred = make_jit_comparison<TypeParam>(2, 2, 0, 0, "==");
  this->test({{0, 2, 1, 4}, {3, 5, 4, 10}, {10, 30, 20, 100}},
             {{0, 1, 3}, {5, 4, 5}, {30, 40, 50}},
             {0},
             {1, 2},
             left_zero_eq_right_zero,
             {0, 0, 1, 0},
             {{2, 1}},
             jit_pred);
}

TYPED_TEST(MixedInnerJoinTest, AsymmetricLeftLargerGreater)
{
  auto col_ref_left_1  = cudf::ast::column_reference(1, cudf::ast::table_reference::LEFT);
  auto col_ref_right_1 = cudf::ast::column_reference(1, cudf::ast::table_reference::RIGHT);
  auto condition =
    cudf::ast::operation(cudf::ast::ast_operator::GREATER, col_ref_left_1, col_ref_right_1);
  // Conditional tables have 2 columns each. Predicate compares column 1.
  auto jit_pred = make_jit_comparison<TypeParam>(2, 2, 1, 1, ">");
  this->test({{2, 3, 9, 0, 1, 7, 4, 6, 5, 8}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 0}},
             {{6, 5, 9, 8, 10, 32}, {0, 1, 2, 3, 4, 5}, {7, 8, 9, 0, 1, 2}},
             {0},
             {0, 1},
             condition,
             {0, 0, 1, 0, 0, 0, 0, 1, 1, 0},
             {{2, 2}, {7, 0}, {8, 1}},
             jit_pred);
}

TYPED_TEST(MixedInnerJoinTest, AsymmetricRightLargerEquality)
{
  auto jit_pred = make_jit_comparison<TypeParam>(2, 2, 0, 0, "==");
  this->test({{0, 1, 3}, {5, 4, 5}, {30, 40, 50}},
             {{0, 2, 1, 4}, {3, 5, 4, 10}, {10, 30, 20, 100}},
             {0},
             {1, 2},
             left_zero_eq_right_zero,
             {0, 0, 1, 0},
             {{1, 2}},
             jit_pred);
}

TYPED_TEST(MixedInnerJoinTest, BasicInequality)
{
  auto const col_ref_left_1  = cudf::ast::column_reference(0, cudf::ast::table_reference::LEFT);
  auto const col_ref_right_1 = cudf::ast::column_reference(0, cudf::ast::table_reference::RIGHT);
  auto const col_ref_left_2  = cudf::ast::column_reference(1, cudf::ast::table_reference::LEFT);
  auto const col_ref_right_2 = cudf::ast::column_reference(1, cudf::ast::table_reference::RIGHT);

  auto scalar_1        = cudf::numeric_scalar<TypeParam>(35);
  auto const literal_1 = cudf::ast::literal(scalar_1);

  auto const op1 =
    cudf::ast::operation(cudf::ast::ast_operator::LESS, col_ref_left_1, col_ref_right_1);
  auto const op2 = cudf::ast::operation(cudf::ast::ast_operator::LESS, literal_1, col_ref_right_2);

  auto const predicate = cudf::ast::operation(cudf::ast::ast_operator::LOGICAL_AND, op1, op2);

  this->test({{0, 1, 2, 4}, {3, 4, 5, 6}, {10, 20, 30, 40}},
             {{0, 1, 3, 4}, {5, 4, 5, 7}, {30, 40, 50, 60}},
             {0},
             {1, 2},
             predicate,
             {0, 0, 0, 1},
             {{3, 3}});
}

// This test is designed to prevent https://github.com/NVIDIA/spark-rapids/issues/13416 from
// happening again, where the block atomic counter was improperly set, causing illegal memory access
// when the input data is large enough that multiple blocks are needed for the kernel.
struct MixedInnerJoinTestInt32 : public MixedInnerJoinTest<int32_t> {};
TEST_F(MixedInnerJoinTestInt32, LargeDataMultiBlockCoordination)
{
  using TypeParam = int32_t;
  using T         = TypeParam;

  // These sizes are large enough to ensure the kernel launches with multiple blocks
  constexpr int left_size  = 5000;
  constexpr int right_size = 20;

  std::vector<T> left_col0(left_size);
  std::vector<T> left_col1(left_size);

  for (int i = 0; i < left_size; ++i) {
    left_col0[i] = static_cast<T>(i % 10);
    left_col1[i] = static_cast<T>(i % 20);
  }

  std::vector<T> right_col0(right_size);
  std::vector<T> right_col1(right_size);
  for (int i = 0; i < right_size; ++i) {
    right_col0[i] = static_cast<T>(i % 10);
    right_col1[i] = static_cast<T>(i);
  }

  auto const col_ref_left  = cudf::ast::column_reference(0, cudf::ast::table_reference::LEFT);
  auto const col_ref_right = cudf::ast::column_reference(0, cudf::ast::table_reference::RIGHT);
  auto condition =
    cudf::ast::operation(cudf::ast::ast_operator::GREATER_EQUAL, col_ref_left, col_ref_right);

  ColumnVector<T> left_data                        = {left_col0, left_col1};
  ColumnVector<T> right_data                       = {right_col0, right_col1};
  std::vector<cudf::size_type> equality_columns    = {0};
  std::vector<cudf::size_type> conditional_columns = {1};

  auto [left_wrappers,
        right_wrappers,
        left_columns,
        right_columns,
        left_equality,
        right_equality,
        left_conditional,
        right_conditional] =
    this->parse_input(left_data, right_data, equality_columns, conditional_columns);

  auto expected_size_pair =
    this->join_size(left_equality, right_equality, left_conditional, right_conditional, condition);
  auto expected_size = expected_size_pair.first;

  auto result =
    this->join(left_equality, right_equality, left_conditional, right_conditional, condition);

  EXPECT_EQ(result.first->size(), expected_size);
  EXPECT_EQ(result.second->size(), expected_size);
  EXPECT_GT(expected_size, 0);

  auto to_sorted_pairs = [](PairJoinReturn const& join_result) {
    auto const left_indices =
      cudf::detail::make_std_vector(*join_result.first, cudf::get_default_stream());
    auto const right_indices =
      cudf::detail::make_std_vector(*join_result.second, cudf::get_default_stream());
    std::vector<std::pair<cudf::size_type, cudf::size_type>> result_pairs;
    result_pairs.reserve(left_indices.size());
    for (size_t i = 0; i < left_indices.size(); ++i) {
      result_pairs.emplace_back(left_indices[i], right_indices[i]);
    }
    std::sort(result_pairs.begin(), result_pairs.end());
    return result_pairs;
  };

  auto result2 =
    this->join(left_equality, right_equality, left_conditional, right_conditional, condition);
  auto result3 =
    this->join(left_equality, right_equality, left_conditional, right_conditional, condition);

  EXPECT_EQ(result.first->size(), result2.first->size());
  EXPECT_EQ(result.first->size(), result3.first->size());
  ASSERT_EQ(result.first->size(), result.second->size());
  ASSERT_EQ(result2.first->size(), result2.second->size());
  ASSERT_EQ(result3.first->size(), result3.second->size());

  auto pairs1 = to_sorted_pairs(result);
  auto pairs2 = to_sorted_pairs(result2);
  auto pairs3 = to_sorted_pairs(result3);

  EXPECT_TRUE(pairs1 == pairs2);
  EXPECT_TRUE(pairs1 == pairs3);

  for (auto const& [left_idx, right_idx] : pairs1) {
    EXPECT_GE(left_idx, 0);
    EXPECT_LT(left_idx, left_size);
    EXPECT_GE(right_idx, 0);
    EXPECT_LT(right_idx, right_size);
  }
}

TYPED_TEST(MixedInnerJoinTest, SizeBasedInnerJoinRegression)
{
  // Regression test for bug where mixed_inner_join with size data would fail
  // with RMM out-of-bounds error due to accessing uninitialized matches_per_row
  using T = TypeParam;

  auto const col_ref_left_1  = cudf::ast::column_reference(1, cudf::ast::table_reference::LEFT);
  auto const col_ref_right_1 = cudf::ast::column_reference(1, cudf::ast::table_reference::RIGHT);
  auto condition =
    cudf::ast::operation(cudf::ast::ast_operator::GREATER, col_ref_left_1, col_ref_right_1);

  cudf::test::fixed_width_column_wrapper<T> left_col0{0, 1, 2, 3, 4};
  cudf::test::fixed_width_column_wrapper<T> left_col1{5, 6, 7, 8, 9};

  cudf::test::fixed_width_column_wrapper<T> right_col0{0, 1, 2};
  cudf::test::fixed_width_column_wrapper<T> right_col1{1, 2, 3};

  cudf::table_view left_table{{left_col0, left_col1}};
  cudf::table_view right_table{{right_col0, right_col1}};

  cudf::table_view left_equality{{left_col0}};
  cudf::table_view right_equality{{right_col0}};

  auto [output_size, matches_per_row] =
    cudf::mixed_inner_join_size(left_equality, right_equality, left_table, right_table, condition);

  cudf::device_span<cudf::size_type const> matches_span{matches_per_row->data(),
                                                        matches_per_row->size()};
  auto size_data = std::make_pair(output_size, matches_span);

  auto [left_indices, right_indices] = cudf::mixed_inner_join(left_equality,
                                                              right_equality,
                                                              left_table,
                                                              right_table,
                                                              condition,
                                                              cudf::null_equality::EQUAL,
                                                              size_data);

  auto [left_indices_no_size, right_indices_no_size] =
    cudf::mixed_inner_join(left_equality, right_equality, left_table, right_table, condition);

  EXPECT_EQ(left_indices->size(), left_indices_no_size->size());
  EXPECT_EQ(right_indices->size(), right_indices_no_size->size());
  EXPECT_EQ(left_indices->size(), output_size);
}

using MixedInnerJoinTest2 = MixedInnerJoinTest<int32_t>;
TEST_F(MixedInnerJoinTest2, UnaryRightTableColumnReference)
{
  using TypeParam            = int32_t;
  auto const col_ref_left_1  = cudf::ast::column_reference(1, cudf::ast::table_reference::LEFT);
  auto const col_ref_right_1 = cudf::ast::column_reference(1, cudf::ast::table_reference::RIGHT);
  auto const right_double_1 =
    cudf::ast::operation{cudf::ast::ast_operator::CAST_TO_FLOAT64, col_ref_right_1};
  auto const predicate =
    cudf::ast::operation(cudf::ast::ast_operator::LESS_EQUAL, right_double_1, col_ref_left_1);

  // Create column wrappers for left table
  auto left_col0 =
    cudf::test::fixed_width_column_wrapper<TypeParam>({2, 3, 9, 0, 1, 7, 4, 6, 5, 8});
  auto left_col1 = cudf::test::fixed_width_column_wrapper<double>({1, 2, 3, 4, 5, 6, 7, 8, 9, 0});
  std::vector<cudf::column_view> left_columns{left_col0, left_col1};

  // Create column wrappers for right table
  auto right_col0 = cudf::test::fixed_width_column_wrapper<TypeParam>({6, 5, 9, 8, 10, 32});
  auto right_col1 = cudf::test::fixed_width_column_wrapper<TypeParam>({0, 1, 2, 3, 4, 5});
  auto right_col2 = cudf::test::fixed_width_column_wrapper<TypeParam>({7, 8, 9, 0, 1, 2});
  std::vector<cudf::column_view> right_columns{right_col0, right_col1, right_col2};

  // Create table views
  auto left  = cudf::table_view(left_columns);
  auto right = cudf::table_view(right_columns);

  // Select equality and conditional columns
  auto left_equality     = left.select({0});
  auto right_equality    = right.select({0});
  auto left_conditional  = left.select({0, 1});
  auto right_conditional = right.select({0, 1});

  // Expected counts and outputs
  std::vector<cudf::size_type> expected_counts{0, 0, 1, 0, 0, 0, 0, 1, 1, 0};
  std::vector<std::pair<cudf::size_type, cudf::size_type>> expected_outputs{{2, 2}, {7, 0}, {8, 1}};

  // Perform the test
  this->_test(left_equality,
              right_equality,
              left_conditional,
              right_conditional,
              predicate,
              expected_counts,
              expected_outputs);
}

TEST_F(MixedInnerJoinTest2, FloatingPointConditionalComparison)
{
  // Test with double conditional columns and >= predicate.
  // Equality columns are int32_t, conditional columns are double.
  auto const col_ref_left_1  = cudf::ast::column_reference(0, cudf::ast::table_reference::LEFT);
  auto const col_ref_right_1 = cudf::ast::column_reference(0, cudf::ast::table_reference::RIGHT);
  auto const predicate =
    cudf::ast::operation(cudf::ast::ast_operator::GREATER_EQUAL, col_ref_left_1, col_ref_right_1);

  std::string jit_pred = R"(
    __device__ void predicate(bool* output, double left_col0, double right_col0) {
      *output = left_col0 >= right_col0;
    }
  )";

  auto left_col0  = cudf::test::fixed_width_column_wrapper<int32_t>{1, 2, 3};
  auto left_col1  = cudf::test::fixed_width_column_wrapper<double>{1.5, 2.7, 3.1};
  auto right_col0 = cudf::test::fixed_width_column_wrapper<int32_t>{1, 2, 3};
  auto right_col1 = cudf::test::fixed_width_column_wrapper<double>{1.2, 2.8, 3.0};

  auto left_equality     = cudf::table_view{{left_col0}};
  auto right_equality    = cudf::table_view{{right_col0}};
  auto left_conditional  = cudf::table_view{{left_col1}};
  auto right_conditional = cudf::table_view{{right_col1}};

  // left_col1 >= right_col1: 1.5>=1.2 (T), 2.7>=2.8 (F), 3.1>=3.0 (T)
  this->_test(left_equality,
              right_equality,
              left_conditional,
              right_conditional,
              predicate,
              {1, 0, 1},
              {{0, 0}, {2, 2}},
              cudf::null_equality::EQUAL,
              jit_pred);
}

TEST_F(MixedInnerJoinTest2, MultiColumnAndPredicate)
{
  // Test compound predicate: (left.col0 > right.col0) AND (left.col1 > right.col1)
  auto const col_ref_left_0  = cudf::ast::column_reference(0, cudf::ast::table_reference::LEFT);
  auto const col_ref_right_0 = cudf::ast::column_reference(0, cudf::ast::table_reference::RIGHT);
  auto const col_ref_left_1  = cudf::ast::column_reference(1, cudf::ast::table_reference::LEFT);
  auto const col_ref_right_1 = cudf::ast::column_reference(1, cudf::ast::table_reference::RIGHT);

  auto const cmp0 =
    cudf::ast::operation(cudf::ast::ast_operator::GREATER, col_ref_left_0, col_ref_right_0);
  auto const cmp1 =
    cudf::ast::operation(cudf::ast::ast_operator::GREATER, col_ref_left_1, col_ref_right_1);
  auto const predicate = cudf::ast::operation(cudf::ast::ast_operator::LOGICAL_AND, cmp0, cmp1);

  std::string jit_pred = R"(
    __device__ void predicate(bool* output, int32_t left_col0, int32_t left_col1,
                              int32_t right_col0, int32_t right_col1) {
      *output = (left_col0 > right_col0) && (left_col1 > right_col1);
    }
  )";

  // Equality col: {1,2,3,4} matched to {1,2,3,4}
  // Conditional col0: {10,20,30,40} vs {15,15,25,35}
  // Conditional col1: {100,200,300,400} vs {150,150,250,350}
  // Both conditions pass only for indices 1 (20>15,200>150) and 2 (30>25,300>250)
  auto left_eq_col  = cudf::test::fixed_width_column_wrapper<int32_t>{1, 2, 3, 4};
  auto right_eq_col = cudf::test::fixed_width_column_wrapper<int32_t>{1, 2, 3, 4};

  auto left_cond_col0  = cudf::test::fixed_width_column_wrapper<int32_t>{10, 20, 30, 40};
  auto left_cond_col1  = cudf::test::fixed_width_column_wrapper<int32_t>{100, 200, 300, 400};
  auto right_cond_col0 = cudf::test::fixed_width_column_wrapper<int32_t>{15, 15, 25, 35};
  auto right_cond_col1 = cudf::test::fixed_width_column_wrapper<int32_t>{150, 150, 250, 350};

  auto left_equality     = cudf::table_view{{left_eq_col}};
  auto right_equality    = cudf::table_view{{right_eq_col}};
  auto left_conditional  = cudf::table_view{{left_cond_col0, left_cond_col1}};
  auto right_conditional = cudf::table_view{{right_cond_col0, right_cond_col1}};

  this->_test(left_equality,
              right_equality,
              left_conditional,
              right_conditional,
              predicate,
              {0, 1, 1, 1},
              {{1, 1}, {2, 2}, {3, 3}},
              cudf::null_equality::EQUAL,
              jit_pred);
}

TEST_F(MixedInnerJoinTest2, AllFilteredOut)
{
  // Test where predicate filters out all results (left.col1 > right.col1, but all right > left)
  auto const col_ref_left_1  = cudf::ast::column_reference(1, cudf::ast::table_reference::LEFT);
  auto const col_ref_right_1 = cudf::ast::column_reference(1, cudf::ast::table_reference::RIGHT);
  auto const predicate =
    cudf::ast::operation(cudf::ast::ast_operator::GREATER, col_ref_left_1, col_ref_right_1);

  auto jit_pred = make_jit_comparison<int32_t>(2, 2, 1, 1, ">");

  this->test({{0, 1, 2}, {0, 1, 2}, {10, 20, 30}},
             {{0, 1, 2}, {0, 1, 2}, {50, 60, 70}},
             {0},
             {1, 2},
             predicate,
             {0, 0, 0},
             {},
             jit_pred);
}

TEST_F(MixedInnerJoinTest2, InvalidJoinKind)
{
  auto left_col    = cudf::test::fixed_width_column_wrapper<int32_t>{1};
  auto right_col   = cudf::test::fixed_width_column_wrapper<int32_t>{1};
  auto left_table  = cudf::table_view{{left_col}};
  auto right_table = cudf::table_view{{right_col}};

  auto left_indices  = cudf::test::fixed_width_column_wrapper<cudf::size_type>{0};
  auto right_indices = cudf::test::fixed_width_column_wrapper<cudf::size_type>{0};
  auto left_span     = cudf::device_span<cudf::size_type const>(
    left_indices.operator cudf::column_view().data<cudf::size_type>(), 1);
  auto right_span = cudf::device_span<cudf::size_type const>(
    right_indices.operator cudf::column_view().data<cudf::size_type>(), 1);

  std::string predicate_code = R"(
    __device__ void predicate(bool* output, int32_t left_val, int32_t right_val) {
      *output = left_val > right_val;
    }
  )";

  EXPECT_THROW(cudf::filter_join_indices_jit(left_table,
                                             right_table,
                                             left_span,
                                             right_span,
                                             predicate_code,
                                             cudf::join_kind::LEFT_SEMI_JOIN),
               std::invalid_argument);
}

TEST_F(MixedInnerJoinTest2, UnsupportedColumnType)
{
  auto int_col    = cudf::test::fixed_width_column_wrapper<int32_t>{1};
  auto struct_col = cudf::test::structs_column_wrapper{int_col};
  auto valid_col  = cudf::test::fixed_width_column_wrapper<int32_t>{1};

  auto struct_table = cudf::table_view{{struct_col}};
  auto valid_table  = cudf::table_view{{valid_col}};

  auto indices = cudf::test::fixed_width_column_wrapper<cudf::size_type>{0};
  auto span    = cudf::device_span<cudf::size_type const>(
    indices.operator cudf::column_view().data<cudf::size_type>(), 1);

  auto const col_ref_l = cudf::ast::column_reference(0, cudf::ast::table_reference::LEFT);
  auto const col_ref_r = cudf::ast::column_reference(0, cudf::ast::table_reference::RIGHT);
  auto const pred      = cudf::ast::operation(cudf::ast::ast_operator::EQUAL, col_ref_l, col_ref_r);

  std::string jit_pred = R"(
    __device__ void predicate(bool* output, int32_t left_col0, int32_t right_col0) {
      *output = left_col0 == right_col0;
    }
  )";

  // JIT filter (string predicate) — struct in left table
  EXPECT_THROW(cudf::filter_join_indices_jit(
                 struct_table, valid_table, span, span, jit_pred, cudf::join_kind::INNER_JOIN),
               std::invalid_argument);

  // JIT filter (string predicate) — struct in right table
  EXPECT_THROW(cudf::filter_join_indices_jit(
                 valid_table, struct_table, span, span, jit_pred, cudf::join_kind::INNER_JOIN),
               std::invalid_argument);

  // JIT filter (AST predicate) — struct in left table
  EXPECT_THROW(cudf::filter_join_indices_jit(
                 struct_table, valid_table, span, span, pred, cudf::join_kind::INNER_JOIN),
               std::invalid_argument);

  // JIT filter (AST predicate) — struct in right table
  EXPECT_THROW(cudf::filter_join_indices_jit(
                 valid_table, struct_table, span, span, pred, cudf::join_kind::INNER_JOIN),
               std::invalid_argument);

  // JIT filter (string predicate) — struct extra input
  auto const extra_inputs = std::vector<cudf::transform_input>{cudf::column_view{struct_col}};
  EXPECT_THROW(cudf::filter_join_indices_jit(valid_table,
                                             valid_table,
                                             span,
                                             span,
                                             jit_pred,
                                             cudf::join_kind::INNER_JOIN,
                                             cudf::udf_source_type::CUDA,
                                             cudf::null_aware::NO,
                                             std::nullopt,
                                             extra_inputs),
               std::invalid_argument);
}

TEST_F(MixedInnerJoinTest2, JitOnlyPredicate)
{
  // Test a predicate that cannot be expressed with AST: popcount-based matching.
  // Match pairs where XOR of values has at most 1 bit set.
  auto left_eq_col  = cudf::test::fixed_width_column_wrapper<int32_t>{0, 1, 2, 3};
  auto right_eq_col = cudf::test::fixed_width_column_wrapper<int32_t>{0, 1, 2, 3};
  auto left_cond  = cudf::test::fixed_width_column_wrapper<int32_t>{0b0001, 0b0011, 0b0111, 0b1111};
  auto right_cond = cudf::test::fixed_width_column_wrapper<int32_t>{0b0000, 0b0111, 0b0001, 0b0000};

  auto left_equality     = cudf::table_view{{left_eq_col}};
  auto right_equality    = cudf::table_view{{right_eq_col}};
  auto left_conditional  = cudf::table_view{{left_cond}};
  auto right_conditional = cudf::table_view{{right_cond}};

  cudf::hash_join hash_joiner(right_equality, cudf::null_equality::EQUAL);
  auto hash_result = hash_joiner.inner_join(left_equality);

  std::string jit_pred = R"(
    __device__ void predicate(bool* output, int32_t left_val, int32_t right_val) {
      *output = __popc(left_val ^ right_val) <= 1;
    }
  )";

  auto result =
    cudf::filter_join_indices_jit(left_conditional,
                                  right_conditional,
                                  cudf::device_span<cudf::size_type const>(*hash_result.first),
                                  cudf::device_span<cudf::size_type const>(*hash_result.second),
                                  jit_pred,
                                  cudf::join_kind::INNER_JOIN);

  // XOR popcount per equality-matched pair:
  //   (0,0): 0b0001^0b0000 = popcount 1 → PASS
  //   (1,1): 0b0011^0b0111 = popcount 1 → PASS
  //   (2,2): 0b0111^0b0001 = popcount 2 → FAIL
  //   (3,3): 0b1111^0b0000 = popcount 4 → FAIL
  auto left_view  = cudf::column_view(cudf::data_type{cudf::type_to_id<cudf::size_type>()},
                                     result.first->size(),
                                     result.first->data(),
                                     nullptr,
                                     0);
  auto right_view = cudf::column_view(cudf::data_type{cudf::type_to_id<cudf::size_type>()},
                                      result.second->size(),
                                      result.second->data(),
                                      nullptr,
                                      0);
  auto left_host  = cudf::test::to_host<cudf::size_type>(left_view).first;
  auto right_host = cudf::test::to_host<cudf::size_type>(right_view).first;

  std::vector<std::pair<cudf::size_type, cudf::size_type>> actual_pairs;
  for (size_t i = 0; i < left_host.size(); ++i) {
    actual_pairs.emplace_back(left_host[i], right_host[i]);
  }
  std::sort(actual_pairs.begin(), actual_pairs.end());

  std::vector<std::pair<cudf::size_type, cudf::size_type>> expected_pairs{{0, 0}, {1, 1}};
  EXPECT_EQ(actual_pairs, expected_pairs);
}

TEST_F(MixedInnerJoinTest2, UdfCallPredicate)
{
  // The popcount predicate of JitOnlyPredicate as an AST expression: the device function it calls,
  // compiled ahead of time to LTO-IR, is linked into the join filter kernel with the comparison
  // around it.
  auto left_eq_col  = cudf::test::fixed_width_column_wrapper<int32_t>{0, 1, 2, 3};
  auto right_eq_col = cudf::test::fixed_width_column_wrapper<int32_t>{0, 1, 2, 3};
  auto left_cond  = cudf::test::fixed_width_column_wrapper<int32_t>{0b0001, 0b0011, 0b0111, 0b1111};
  auto right_cond = cudf::test::fixed_width_column_wrapper<int32_t>{0b0000, 0b0111, 0b0001, 0b0000};

  auto left_equality     = cudf::table_view{{left_eq_col}};
  auto right_equality    = cudf::table_view{{right_eq_col}};
  auto left_conditional  = cudf::table_view{{left_cond}};
  auto right_conditional = cudf::table_view{{right_cond}};

  cudf::hash_join hash_joiner(right_equality, cudf::null_equality::EQUAL);
  auto hash_result = hash_joiner.inner_join(left_equality);

  // transform/fragments/ast_udf_callees.cu
  auto const fragments    = std::array{cudf::lto_fragment{
    cudf::lto_binary_type::FATBIN, cudf_test_fragments::get(cudf_test_fragments::ast_udf_callees)}};
  auto const type         = cudf::data_type{cudf::type_id::INT32};
  auto const xor_popcount = cudf::ast::jit::udf{"lto_xor_popcount", true, type, {type, type}};

  auto tree       = cudf::ast::tree{};
  auto left_ref   = cudf::ast::column_reference(0, cudf::ast::table_reference::LEFT);
  auto right_ref  = cudf::ast::column_reference(0, cudf::ast::table_reference::RIGHT);
  auto one        = cudf::numeric_scalar<int32_t>(1);
  auto& one_value = tree.push(cudf::ast::literal(one));
  auto& popcount  = cudf::ast::jit::call(tree, xor_popcount, {left_ref, right_ref});
  auto& predicate =
    tree.push(cudf::ast::operation(cudf::ast::ast_operator::LESS_EQUAL, popcount, one_value));

  auto result =
    cudf::filter_join_indices_jit(left_conditional,
                                  right_conditional,
                                  cudf::device_span<cudf::size_type const>(*hash_result.first),
                                  cudf::device_span<cudf::size_type const>(*hash_result.second),
                                  predicate,
                                  cudf::join_kind::INNER_JOIN,
                                  fragments,
                                  cudf::get_default_stream(),
                                  cudf::get_current_device_resource_ref());

  auto left_view  = cudf::column_view(cudf::data_type{cudf::type_to_id<cudf::size_type>()},
                                     result.first->size(),
                                     result.first->data(),
                                     nullptr,
                                     0);
  auto right_view = cudf::column_view(cudf::data_type{cudf::type_to_id<cudf::size_type>()},
                                      result.second->size(),
                                      result.second->data(),
                                      nullptr,
                                      0);
  auto left_host  = cudf::test::to_host<cudf::size_type>(left_view).first;
  auto right_host = cudf::test::to_host<cudf::size_type>(right_view).first;

  std::vector<std::pair<cudf::size_type, cudf::size_type>> actual_pairs;
  for (size_t i = 0; i < left_host.size(); ++i) {
    actual_pairs.emplace_back(left_host[i], right_host[i]);
  }
  std::sort(actual_pairs.begin(), actual_pairs.end());

  std::vector<std::pair<cudf::size_type, cudf::size_type>> expected_pairs{{0, 0}, {1, 1}};
  EXPECT_EQ(actual_pairs, expected_pairs);
}

TEST_F(MixedInnerJoinTest2, NullAwareLogicalOperators)
{
  // Test NULL_LOGICAL_AND operator which triggers has_nulls=true in code generator.
  // This replicates the behavior of Velox's innerJoinWithMixedFilterPrecomputation test.
  auto const col_ref_left_1  = cudf::ast::column_reference(0, cudf::ast::table_reference::LEFT);
  auto const col_ref_right_1 = cudf::ast::column_reference(0, cudf::ast::table_reference::RIGHT);

  auto scalar_5  = cudf::numeric_scalar<int32_t>(5);
  auto literal_5 = cudf::ast::literal(scalar_5);

  // left.col1 > 5
  auto left_cmp = cudf::ast::operation(cudf::ast::ast_operator::GREATER, col_ref_left_1, literal_5);
  // right.col1 > 5
  auto right_cmp =
    cudf::ast::operation(cudf::ast::ast_operator::GREATER, col_ref_right_1, literal_5);
  // (left.col1 > 5) NULL_LOGICAL_AND (right.col1 > 5)
  auto predicate =
    cudf::ast::operation(cudf::ast::ast_operator::NULL_LOGICAL_AND, left_cmp, right_cmp);

  // Data where both conditions must be true
  // Left: [0,1,2,3,4], [3,6,8,4,10]  -> rows 1,2,4 have col1 > 5
  // Right: [0,1,2,3,4], [1,7,9,2,6]  -> rows 1,2,4 have col1 > 5
  // Matches on key: all 5 rows
  // Filter passes: rows 1, 2, 4 (where both cols > 5)
  this->test({{0, 1, 2, 3, 4}, {3, 6, 8, 4, 10}},
             {{0, 1, 2, 3, 4}, {1, 7, 9, 2, 6}},
             {0},
             {1},
             predicate,
             {0, 1, 1, 0, 1},
             {{1, 1}, {2, 2}, {4, 4}});
}

/**
 * Tests of mixed left joins.
 */
template <typename T>
struct MixedLeftJoinTest : public MixedJoinPairReturnTest<T> {
  PairJoinReturn join(cudf::table_view left_equality,
                      cudf::table_view right_equality,
                      cudf::table_view left_conditional,
                      cudf::table_view right_conditional,
                      cudf::ast::operation predicate,
                      cudf::null_equality compare_nulls = cudf::null_equality::EQUAL,
                      std::string const& jit_predicate  = "") override
  {
    // Test both approaches and verify they produce the same results
    auto mixed_result = cudf::mixed_left_join(
      left_equality, right_equality, left_conditional, right_conditional, predicate, compare_nulls);

    // Alternative approach: hash_join + filter_join_indices
    // Skip hash_join approach for empty right table (hash_join doesn't support empty build tables)
    if (right_equality.num_rows() > 0) {
      cudf::hash_join hash_joiner(right_equality, compare_nulls);
      auto hash_join_result = hash_joiner.left_join(left_equality);

      // Verify AST filter_join_indices
      auto ast_filter_result = cudf::filter_join_indices(
        left_conditional,
        right_conditional,
        cudf::device_span<cudf::size_type const>(*hash_join_result.first),
        cudf::device_span<cudf::size_type const>(*hash_join_result.second),
        predicate,
        cudf::join_kind::LEFT_JOIN);
      this->compare_join_results(mixed_result, ast_filter_result);

      // Verify filter_join_indices_output_size matches the materialized output size.
      auto const filter_output_size_result = cudf::filter_join_indices_output_size(
        left_conditional,
        right_conditional,
        cudf::device_span<cudf::size_type const>(*hash_join_result.first),
        cudf::device_span<cudf::size_type const>(*hash_join_result.second),
        predicate,
        cudf::join_kind::LEFT_JOIN);
      EXPECT_EQ(filter_output_size_result.first, ast_filter_result.first->size());

      // Verify JIT filter_join_indices if provided
      if (!jit_predicate.empty()) {
        auto jit_filter_result = cudf::filter_join_indices_jit(
          left_conditional,
          right_conditional,
          cudf::device_span<cudf::size_type const>(*hash_join_result.first),
          cudf::device_span<cudf::size_type const>(*hash_join_result.second),
          jit_predicate,
          cudf::join_kind::LEFT_JOIN);
        this->compare_join_results(mixed_result, jit_filter_result);
      }

      // Verify AST-based JIT filter_join_indices
      auto jit_ast_filter_result = cudf::filter_join_indices_jit(
        left_conditional,
        right_conditional,
        cudf::device_span<cudf::size_type const>(*hash_join_result.first),
        cudf::device_span<cudf::size_type const>(*hash_join_result.second),
        predicate,
        cudf::join_kind::LEFT_JOIN);
      this->compare_join_results(mixed_result, jit_ast_filter_result);
    }

    return mixed_result;
  }

  std::pair<std::size_t, std::unique_ptr<cuda::device_buffer<cudf::size_type>>> join_size(
    cudf::table_view left_equality,
    cudf::table_view right_equality,
    cudf::table_view left_conditional,
    cudf::table_view right_conditional,
    cudf::ast::operation predicate,
    cudf::null_equality compare_nulls = cudf::null_equality::EQUAL) override
  {
    return cudf::mixed_left_join_size(
      left_equality, right_equality, left_conditional, right_conditional, predicate, compare_nulls);
  }
};

TYPED_TEST_SUITE(MixedLeftJoinTest, cudf::test::IntegralTypesNotBool);

TYPED_TEST(MixedLeftJoinTest, Basic)
{
  // Conditional table has 2 columns each. The AST predicate compares column 0.
  auto jit_pred = make_jit_comparison<TypeParam>(2, 2, 0, 0, "==");
  this->test({{0, 1, 2}, {3, 4, 5}, {10, 20, 30}},
             {{0, 1, 3}, {5, 4, 5}, {30, 40, 50}},
             {0},
             {1, 2},
             left_zero_eq_right_zero,
             {1, 1, 1},
             {{0, cudf::JoinNoMatch}, {1, 1}, {2, cudf::JoinNoMatch}},
             jit_pred);
}

TYPED_TEST(MixedLeftJoinTest, Basic2)
{
  auto const col_ref_left_1  = cudf::ast::column_reference(0, cudf::ast::table_reference::LEFT);
  auto const col_ref_right_1 = cudf::ast::column_reference(0, cudf::ast::table_reference::RIGHT);
  auto const col_ref_left_2  = cudf::ast::column_reference(1, cudf::ast::table_reference::LEFT);
  auto const col_ref_right_2 = cudf::ast::column_reference(1, cudf::ast::table_reference::RIGHT);

  auto scalar_1        = cudf::numeric_scalar<TypeParam>(35);
  auto const literal_1 = cudf::ast::literal(scalar_1);

  auto const op1 =
    cudf::ast::operation(cudf::ast::ast_operator::LESS, col_ref_left_1, col_ref_right_1);
  auto const op2 = cudf::ast::operation(cudf::ast::ast_operator::LESS, literal_1, col_ref_right_2);

  auto const predicate = cudf::ast::operation(cudf::ast::ast_operator::LOGICAL_AND, op1, op2);

  this->test({{0, 1, 2, 4}, {3, 4, 5, 6}, {10, 20, 30, 40}},
             {{0, 1, 3, 4}, {5, 4, 5, 7}, {30, 40, 50, 60}},
             {0},
             {1, 2},
             predicate,
             {1, 1, 1, 1},
             {{0, cudf::JoinNoMatch}, {1, cudf::JoinNoMatch}, {2, cudf::JoinNoMatch}, {3, 3}});
}

TYPED_TEST(MixedLeftJoinTest, SizeBasedLeftJoinRegression)
{
  // Regression test for bug where mixed_left_join with size data would fail
  // with RMM out-of-bounds error due to accessing uninitialized matches_per_row
  using T = TypeParam;

  auto const col_ref_left_1  = cudf::ast::column_reference(1, cudf::ast::table_reference::LEFT);
  auto const col_ref_right_1 = cudf::ast::column_reference(1, cudf::ast::table_reference::RIGHT);
  auto condition =
    cudf::ast::operation(cudf::ast::ast_operator::GREATER, col_ref_left_1, col_ref_right_1);

  cudf::test::fixed_width_column_wrapper<T> left_col0{0, 1, 2, 3, 4};
  cudf::test::fixed_width_column_wrapper<T> left_col1{5, 6, 7, 8, 9};

  cudf::test::fixed_width_column_wrapper<T> right_col0{0, 1, 2};
  cudf::test::fixed_width_column_wrapper<T> right_col1{1, 2, 3};

  cudf::table_view left_table{{left_col0, left_col1}};
  cudf::table_view right_table{{right_col0, right_col1}};

  cudf::table_view left_equality{{left_col0}};
  cudf::table_view right_equality{{right_col0}};

  auto [output_size, matches_per_row] =
    cudf::mixed_left_join_size(left_equality, right_equality, left_table, right_table, condition);

  cudf::device_span<cudf::size_type const> matches_span{matches_per_row->data(),
                                                        matches_per_row->size()};
  auto size_data = std::make_pair(output_size, matches_span);

  auto [left_indices, right_indices] = cudf::mixed_left_join(left_equality,
                                                             right_equality,
                                                             left_table,
                                                             right_table,
                                                             condition,
                                                             cudf::null_equality::EQUAL,
                                                             size_data);

  auto [left_indices_no_size, right_indices_no_size] =
    cudf::mixed_left_join(left_equality, right_equality, left_table, right_table, condition);

  EXPECT_EQ(left_indices->size(), left_indices_no_size->size());
  EXPECT_EQ(right_indices->size(), right_indices_no_size->size());
  EXPECT_EQ(left_indices->size(), output_size);
}

using MixedLeftJoinTest_int32 = MixedLeftJoinTest<int32_t>;
TEST_F(MixedLeftJoinTest_int32, ReinsertFilteredRows)
{
  // Use int32_t specifically - this type works well with AST MOD operations
  auto const col_ref_left_conditional =
    cudf::ast::column_reference(0, cudf::ast::table_reference::LEFT);
  auto const col_ref_right_conditional =
    cudf::ast::column_reference(0, cudf::ast::table_reference::RIGHT);
  auto scalar_1  = cudf::numeric_scalar<int32_t>(1);
  auto scalar_2  = cudf::numeric_scalar<int32_t>(2);
  auto literal_2 = cudf::ast::literal(scalar_2);
  auto literal_1 = cudf::ast::literal(scalar_1);

  // (A.c2 + B.c2)
  auto add_expr = cudf::ast::operation(
    cudf::ast::ast_operator::ADD, col_ref_left_conditional, col_ref_right_conditional);

  // (A.c2 + B.c2) % 2
  auto mod_expr = cudf::ast::operation(cudf::ast::ast_operator::MOD, add_expr, literal_2);

  // (A.c2 + B.c2) % 2 == 1
  auto predicate = cudf::ast::operation(cudf::ast::ast_operator::EQUAL, mod_expr, literal_1);

  this->test({{0, 1, 2, 3, 4, 5, 6}, {0, 1, 2, 3, 4, 5, 6}},
             {{0, 1, 2, 3, 4, 0, 1}, {111, 113, 115, 117, 119, 121, 123}},
             {0},
             {1},
             predicate,
             {2, 1, 1, 1, 1, 1, 1},
             {{0, 0},
              {0, 5},
              {1, cudf::JoinNoMatch},
              {2, 2},
              {3, cudf::JoinNoMatch},
              {4, 4},
              {5, cudf::JoinNoMatch},
              {6, cudf::JoinNoMatch}});
}

TEST_F(MixedLeftJoinTest_int32, NullableFilter)
{
  // Replicates Velox's leftJoinWithNullableFilter test
  // Tests that NULL filter results are treated as FALSE
  // Filter: c1 + u_c0 > 0 (c1 is nullable, so expression can be NULL)

  // AST column references into conditional table
  // conditional_columns = {0, 1} selects columns 0 and 1 from both tables
  // Left conditional table: [c0, c1] → index 1 is c1
  // Right conditional table: [u_c0, dummy] → index 0 is u_c0
  auto const col_ref_left_c1    = cudf::ast::column_reference(1, cudf::ast::table_reference::LEFT);
  auto const col_ref_right_u_c0 = cudf::ast::column_reference(0, cudf::ast::table_reference::RIGHT);

  auto scalar_0  = cudf::numeric_scalar<int32_t>(0);
  auto literal_0 = cudf::ast::literal(scalar_0);

  // c1 + u_c0
  auto add_expr =
    cudf::ast::operation(cudf::ast::ast_operator::ADD, col_ref_left_c1, col_ref_right_u_c0);
  // c1 + u_c0 > 0
  auto predicate = cudf::ast::operation(cudf::ast::ast_operator::GREATER, add_expr, literal_0);

  // Left table: c0 (equality key), c1 (nullable filter column)
  // Right table: u_c0 (equality key), dummy (for consistent structure)
  this->test_nulls(
    {{{1, 2, 3, 4, 5}, {1, 1, 1, 1, 1}},      // c0 - equality column (all valid)
     {{10, 0, 30, 0, 50}, {1, 0, 1, 0, 1}}},  // c1 - filter column (nulls at indices 1,3)
    {{{1, 2, 3, 4, 5}, {1, 1, 1, 1, 1}},      // u_c0 - equality column (all valid)
     {{0, 0, 0, 0, 0}, {1, 1, 1, 1, 1}}},     // dummy - padding column
    {0},                                      // equality columns (c0 and u_c0)
    {0, 1},  // conditional columns (both columns for AST references)
    predicate,
    {1, 1, 1, 1, 1},  // expected counts: one output per probe row
    {{0, 0}, {1, cudf::JoinNoMatch}, {2, 2}, {3, cudf::JoinNoMatch}, {4, 4}});
}

TEST_F(MixedLeftJoinTest_int32, NullableColumnsWithArithmeticFilter)
{
  // Test nullable columns with non-null-aware arithmetic filter (ADD + GREATER).
  // This replicates the behavior of Velox's leftJoinWithNullableFilter test.
  // Rows with NULL in conditional column should have filter treated as false.

  auto const col_ref_left_1  = cudf::ast::column_reference(0, cudf::ast::table_reference::LEFT);
  auto const col_ref_right_1 = cudf::ast::column_reference(0, cudf::ast::table_reference::RIGHT);
  auto scalar_0              = cudf::numeric_scalar<int32_t>(0);
  auto literal_0             = cudf::ast::literal(scalar_0);

  // left.col1 + right.col1
  auto add_expr =
    cudf::ast::operation(cudf::ast::ast_operator::ADD, col_ref_left_1, col_ref_right_1);
  // (left.col1 + right.col1) > 0
  auto predicate = cudf::ast::operation(cudf::ast::ast_operator::GREATER, add_expr, literal_0);

  // Left table: key col0, nullable conditional col1
  // col0: [1, 2, 3, 4, 5]
  // col1: [10, NULL, 30, NULL, 50]  (nulls at positions 1 and 3)
  //
  // Right table: key col0, non-nullable conditional col1
  // col0: [1, 2, 3]
  // col1: [1, 2, 3]
  //
  // Expected: Left join - all left rows appear
  // - Row 0 (key=1): matches right row 0, filter: 10+1=11>0 TRUE  -> (0,0)
  // - Row 1 (key=2): matches right row 1, filter: NULL+2=NULL FALSE -> (1, JoinNoMatch)
  // - Row 2 (key=3): matches right row 2, filter: 30+3=33>0 TRUE -> (2,2)
  // - Row 3 (key=4): no match -> (3, JoinNoMatch)
  // - Row 4 (key=5): no match -> (4, JoinNoMatch)

  this->test_nulls(
    {{{1, 2, 3, 4, 5}, {1, 1, 1, 1, 1}},
     {{10, 0, 30, 0, 50}, {1, 0, 1, 0, 1}}},           // Left: col0, col1 (0=null)
    {{{1, 2, 3}, {1, 1, 1}}, {{1, 2, 3}, {1, 1, 1}}},  // Right: col0, col1
    {0},                                               // Equality column
    {1},                                               // Conditional column
    predicate,
    {1, 1, 1, 1, 1},  // Expected counts
    {{0, 0}, {1, cudf::JoinNoMatch}, {2, 2}, {3, cudf::JoinNoMatch}, {4, cudf::JoinNoMatch}},
    cudf::null_equality::EQUAL);
}

/**
 * Tests of mixed full joins.
 */
template <typename T>
struct MixedFullJoinTest : public MixedJoinPairReturnTest<T> {
  PairJoinReturn join(cudf::table_view left_equality,
                      cudf::table_view right_equality,
                      cudf::table_view left_conditional,
                      cudf::table_view right_conditional,
                      cudf::ast::operation predicate,
                      cudf::null_equality compare_nulls = cudf::null_equality::EQUAL,
                      std::string const& jit_predicate  = "") override
  {
    return cudf::mixed_full_join(
      left_equality, right_equality, left_conditional, right_conditional, predicate, compare_nulls);
  }

  std::pair<std::size_t, std::unique_ptr<cuda::device_buffer<cudf::size_type>>> join_size(
    cudf::table_view left_equality,
    cudf::table_view right_equality,
    cudf::table_view left_conditional,
    cudf::table_view right_conditional,
    cudf::ast::operation predicate,
    cudf::null_equality compare_nulls = cudf::null_equality::EQUAL) override
  {
    // Full joins don't actually support size calculations, and there's no easy way to spoof it.
    CUDF_FAIL("Size calculation not supported for full joins.");
  }

  /*
   * Override method to remove size calculation testing since it's not possible for full joins.
   */
  void _test(cudf::table_view left_equality,
             cudf::table_view right_equality,
             cudf::table_view left_conditional,
             cudf::table_view right_conditional,
             cudf::ast::operation predicate,
             std::vector<cudf::size_type> expected_counts,
             std::vector<std::pair<cudf::size_type, cudf::size_type>> expected_outputs,
             cudf::null_equality compare_nulls = cudf::null_equality::EQUAL,
             std::string const& jit_predicate  = "") override
  {
    auto result = this->join(left_equality,
                             right_equality,
                             left_conditional,
                             right_conditional,
                             predicate,
                             compare_nulls,
                             jit_predicate);
    std::vector<std::pair<cudf::size_type, cudf::size_type>> result_pairs;
    for (size_t i = 0; i < result.first->size(); ++i) {
      result_pairs.push_back({result.first->element(i, cudf::get_default_stream()),
                              result.second->element(i, cudf::get_default_stream())});
    }
    std::sort(result_pairs.begin(), result_pairs.end());
    std::sort(expected_outputs.begin(), expected_outputs.end());

    EXPECT_TRUE(std::equal(expected_outputs.begin(), expected_outputs.end(), result_pairs.begin()));
  }
};

TYPED_TEST_SUITE(MixedFullJoinTest, cudf::test::IntegralTypesNotBool);

TYPED_TEST(MixedFullJoinTest, Basic)
{
  // Conditional table has 2 columns each. The AST predicate compares column 0.
  auto jit_pred = make_jit_comparison<TypeParam>(2, 2, 0, 0, "==");
  this->test({{0, 1, 2}, {3, 4, 5}, {10, 20, 30}},
             {{0, 1, 3}, {5, 4, 5}, {30, 40, 50}},
             {0},
             {1, 2},
             left_zero_eq_right_zero,
             {1, 1, 1},
             {{0, cudf::JoinNoMatch},
              {1, 1},
              {2, cudf::JoinNoMatch},
              {cudf::JoinNoMatch, 0},
              {cudf::JoinNoMatch, 2}},
             jit_pred);
}

TYPED_TEST(MixedFullJoinTest, Basic2)
{
  auto const col_ref_left_1  = cudf::ast::column_reference(0, cudf::ast::table_reference::LEFT);
  auto const col_ref_right_1 = cudf::ast::column_reference(0, cudf::ast::table_reference::RIGHT);
  auto const col_ref_left_2  = cudf::ast::column_reference(1, cudf::ast::table_reference::LEFT);
  auto const col_ref_right_2 = cudf::ast::column_reference(1, cudf::ast::table_reference::RIGHT);

  auto scalar_1        = cudf::numeric_scalar<TypeParam>(35);
  auto const literal_1 = cudf::ast::literal(scalar_1);

  auto const op1 =
    cudf::ast::operation(cudf::ast::ast_operator::LESS, col_ref_left_1, col_ref_right_1);
  auto const op2 = cudf::ast::operation(cudf::ast::ast_operator::LESS, literal_1, col_ref_right_2);

  auto const predicate = cudf::ast::operation(cudf::ast::ast_operator::LOGICAL_AND, op1, op2);

  this->test({{0, 1, 2, 4}, {3, 4, 5, 6}, {10, 20, 30, 40}},
             {{0, 1, 3, 4}, {5, 4, 5, 7}, {30, 40, 50, 60}},
             {0},
             {1, 2},
             predicate,
             {1, 1, 1, 1},
             {{0, cudf::JoinNoMatch},
              {1, cudf::JoinNoMatch},
              {2, cudf::JoinNoMatch},
              {3, 3},
              {cudf::JoinNoMatch, 0},
              {cudf::JoinNoMatch, 1},
              {cudf::JoinNoMatch, 2}});
}

TYPED_TEST(MixedFullJoinTest, MultiMatchUnmatchedDedup)
{
  auto const predicate =
    cudf::ast::operation(cudf::ast::ast_operator::GREATER, col_ref_left_0, col_ref_right_0);
  this->test({{5, 5, 7}, {10, 1, 10}},
             {{5, 5, 9}, {2, 20, 0}},
             {0},
             {1},
             predicate,
             {},
             {{0, 0},
              {1, cudf::JoinNoMatch},
              {2, cudf::JoinNoMatch},
              {cudf::JoinNoMatch, 1},
              {cudf::JoinNoMatch, 2}},
             make_jit_comparison<TypeParam>(1, 1, 0, 0, ">"));
}

using MixedFullJoinTest_int32 = MixedFullJoinTest<int32_t>;
TEST_F(MixedFullJoinTest_int32, NullableColumnsWithModuloFilter)
{
  // Test full join with nullable columns and modulo filter.
  // This replicates the behavior of Velox's fullJoinWithFilters test.

  auto const col_ref_left_1  = cudf::ast::column_reference(0, cudf::ast::table_reference::LEFT);
  auto const col_ref_right_1 = cudf::ast::column_reference(0, cudf::ast::table_reference::RIGHT);
  auto scalar_1              = cudf::numeric_scalar<int32_t>(1);
  auto scalar_2              = cudf::numeric_scalar<int32_t>(2);
  auto literal_1             = cudf::ast::literal(scalar_1);
  auto literal_2             = cudf::ast::literal(scalar_2);

  // (left.col1 + right.col1)
  auto add_expr =
    cudf::ast::operation(cudf::ast::ast_operator::ADD, col_ref_left_1, col_ref_right_1);
  // (left.col1 + right.col1) % 2
  auto mod_expr = cudf::ast::operation(cudf::ast::ast_operator::MOD, add_expr, literal_2);
  // (left.col1 + right.col1) % 2 == 1
  auto predicate = cudf::ast::operation(cudf::ast::ast_operator::EQUAL, mod_expr, literal_1);

  // Left table: key col0, nullable conditional col1
  // col0: [0, 1, 2, 3]
  // col1: [10, NULL, 12, 13]  (null at position 1)
  //
  // Right table: key col0, nullable conditional col1
  // col0: [0, 1, 2]
  // col1: [20, 21, NULL]  (null at position 2)
  //
  // Full join with filter (left.col1 + right.col1) % 2 == 1:
  // - (0,0): 10+20=30, 30%2=0 != 1 -> FAIL, both appear unmatched
  // - (1,1): NULL+21=NULL -> FAIL, both appear unmatched
  // - (2,2): 12+NULL=NULL -> FAIL, both appear unmatched
  // - (3,_): no match, left appears unmatched

  this->test_nulls(
    {{{0, 1, 2, 3}, {1, 1, 1, 1}}, {{10, 0, 12, 13}, {1, 0, 1, 1}}},  // Left: col0, col1
    {{{0, 1, 2}, {1, 1, 1}}, {{20, 21, 0}, {1, 1, 0}}},               // Right: col0, col1
    {0},                                                              // Equality column
    {1},                                                              // Conditional column
    predicate,
    {2, 2, 2, 1},  // Expected counts (each unmatched pair counted separately)
    {{0, cudf::JoinNoMatch},
     {cudf::JoinNoMatch, 0},
     {1, cudf::JoinNoMatch},
     {cudf::JoinNoMatch, 1},
     {2, cudf::JoinNoMatch},
     {cudf::JoinNoMatch, 2},
     {3, cudf::JoinNoMatch}},
    cudf::null_equality::EQUAL);
}

template <typename T>
struct MixedJoinSingleReturnTest : public MixedJoinTest<T> {
  /*
   * Perform a join of tables constructed from two input data sets according to
   * verify that the outputs match the expected outputs (up to order).
   */
  virtual void _test(cudf::table_view left_equality,
                     cudf::table_view right_equality,
                     cudf::table_view left_conditional,
                     cudf::table_view right_conditional,
                     cudf::ast::operation predicate,
                     std::vector<cudf::size_type> expected_outputs,
                     cudf::null_equality compare_nulls = cudf::null_equality::EQUAL)
  {
    auto result = this->join(
      left_equality, right_equality, left_conditional, right_conditional, predicate, compare_nulls);
    std::vector<cudf::size_type> resulting_indices;
    for (size_t i = 0; i < result->size(); ++i) {
      // Note: Not trying to be terribly efficient here since these tests are
      // small, otherwise a batch copy to host before constructing the tuples
      // would be important.
      resulting_indices.push_back(result->element(i, cudf::get_default_stream()));
    }
    std::sort(resulting_indices.begin(), resulting_indices.end());
    std::sort(expected_outputs.begin(), expected_outputs.end());
    EXPECT_TRUE(
      std::equal(resulting_indices.begin(), resulting_indices.end(), expected_outputs.begin()));
  }

  /*
   * Perform a join of tables constructed from two input data sets according to
   * the provided predicate and verify that the outputs match the expected
   * outputs (up to order).
   */
  void test(ColumnVector<T> left_data,
            ColumnVector<T> right_data,
            std::vector<cudf::size_type> equality_columns,
            std::vector<cudf::size_type> conditional_columns,
            cudf::ast::operation predicate,
            std::vector<cudf::size_type> expected_outputs)
  {
    // Note that we need to maintain the column wrappers otherwise the
    // resulting column views will be referencing potentially invalid memory.
    auto [left_wrappers,
          right_wrappers,
          left_columns,
          right_columns,
          left_equality,
          right_equality,
          left_conditional,
          right_conditional] =
      this->parse_input(left_data, right_data, equality_columns, conditional_columns);
    this->_test(left_equality,
                right_equality,
                left_conditional,
                right_conditional,
                predicate,
                expected_outputs);
  }

  /*
   * Perform a join of tables constructed from two input data sets according to
   * the provided predicate and verify that the outputs match the expected
   * outputs (up to order).
   */
  void test_nulls(NullableColumnVector<T> left_data,
                  NullableColumnVector<T> right_data,
                  std::vector<cudf::size_type> equality_columns,
                  std::vector<cudf::size_type> conditional_columns,
                  cudf::ast::operation predicate,
                  std::vector<cudf::size_type> expected_outputs,
                  cudf::null_equality compare_nulls = cudf::null_equality::EQUAL)
  {
    // Note that we need to maintain the column wrappers otherwise the
    // resulting column views will be referencing potentially invalid memory.
    auto [left_wrappers,
          right_wrappers,
          left_columns,
          right_columns,
          left_equality,
          right_equality,
          left_conditional,
          right_conditional] =
      this->parse_input(left_data, right_data, equality_columns, conditional_columns);
    this->_test(left_equality,
                right_equality,
                left_conditional,
                right_conditional,
                predicate,
                expected_outputs,
                compare_nulls);
  }

  /**
   * This method must be implemented by subclasses for specific types of joins.
   * It should be a simply forwarding of arguments to the appropriate cudf
   * mixed join API.
   */
  virtual SingleJoinReturn join(cudf::table_view left_equality,
                                cudf::table_view right_equality,
                                cudf::table_view left_conditional,
                                cudf::table_view right_conditional,
                                cudf::ast::operation predicate,
                                cudf::null_equality compare_nulls = cudf::null_equality::EQUAL) = 0;
};

/**
 * Tests of mixed left semi joins.
 */
template <typename T>
struct MixedLeftSemiJoinTest : public MixedJoinSingleReturnTest<T> {
  SingleJoinReturn join(cudf::table_view left_equality,
                        cudf::table_view right_equality,
                        cudf::table_view left_conditional,
                        cudf::table_view right_conditional,
                        cudf::ast::operation predicate,
                        cudf::null_equality compare_nulls = cudf::null_equality::EQUAL) override
  {
    return cudf::mixed_left_semi_join(
      left_equality, right_equality, left_conditional, right_conditional, predicate, compare_nulls);
  }
};

TYPED_TEST_SUITE(MixedLeftSemiJoinTest, cudf::test::IntegralTypesNotBool);

TYPED_TEST(MixedLeftSemiJoinTest, BasicEquality)
{
  this->test({{0, 1, 2}, {3, 4, 5}, {10, 20, 30}},
             {{0, 1, 3}, {5, 4, 5}, {30, 40, 50}},
             {0},
             {1, 2},
             left_zero_eq_right_zero,
             {1});
}

TYPED_TEST(MixedLeftSemiJoinTest, MixedLeftSemiJoinGatherMap)
{
  auto const col_ref_left_1  = cudf::ast::column_reference(0, cudf::ast::table_reference::LEFT);
  auto const col_ref_right_1 = cudf::ast::column_reference(0, cudf::ast::table_reference::RIGHT);
  auto left_one_greater_right_one =
    cudf::ast::operation(cudf::ast::ast_operator::GREATER, col_ref_left_1, col_ref_right_1);

  this->test({{2, 3, 9, 0, 1, 7, 4, 6, 5, 8}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 0}},
             {{6, 5, 9, 8, 10, 32}, {0, 1, 2, 3, 4, 5}, {7, 8, 9, 0, 1, 2}},
             {0},
             {1},
             left_one_greater_right_one,
             {2, 7, 8});
}

TYPED_TEST(MixedLeftSemiJoinTest, MixedLeftSemiJoinGatherMapLarge)
{
  using T1 = double;

  // Number of rows in each column
  auto constexpr N = 10000;

  // Generate column data for left and right tables
  auto const [left_col0, right_col0] = gen_random_nullable_repeated_columns<T1>(N, 200);
  auto const [left_col1, right_col1] = gen_random_nullable_repeated_columns<T1>(N, 100);

  // Setup data and nulls for the left table
  std::vector<std::pair<std::vector<T1>, std::vector<bool>>> lefts = {
    {left_col0.first, left_col0.second}, {left_col1.first, left_col1.second}};
  std::vector<cudf::test::fixed_width_column_wrapper<T1>> left_wrappers;
  std::vector<cudf::column_view> left_columns;
  for (auto [data, valids] : lefts) {
    left_wrappers.emplace_back(
      cudf::test::fixed_width_column_wrapper<T1>(data.begin(), data.end(), valids.begin()));
    left_columns.emplace_back(left_wrappers.back());
  };

  // Setup data and nulls for the right table
  std::vector<std::pair<std::vector<T1>, std::vector<bool>>> rights = {
    {right_col0.first, right_col0.second}, {right_col1.first, right_col1.second}};
  std::vector<cudf::test::fixed_width_column_wrapper<T1>> right_wrappers;
  std::vector<cudf::column_view> right_columns;
  for (auto [data, valids] : rights) {
    right_wrappers.emplace_back(
      cudf::test::fixed_width_column_wrapper<T1>(data.begin(), data.end(), valids.begin()));
    right_columns.emplace_back(right_wrappers.back());
  };

  // Left and right table views.
  auto const left_table  = cudf::table_view{left_columns};
  auto const right_table = cudf::table_view{right_columns};

  // Using the zeroth column for equality.
  auto const left_equality  = left_table.select({0});
  auto const right_equality = right_table.select({0});

  // Column references for equality column.
  auto const col_ref_left_0  = cudf::ast::column_reference(0, cudf::ast::table_reference::LEFT);
  auto const col_ref_right_0 = cudf::ast::column_reference(0, cudf::ast::table_reference::RIGHT);
  auto left_zero_eq_right_zero =
    cudf::ast::operation(cudf::ast::ast_operator::EQUAL, col_ref_left_0, col_ref_right_0);

  // Mixed semi join with zeroth column equality
  {
    // Expected left_semi_join result
    auto const expected_mixed_semi_join =
      cudf::conditional_left_semi_join(left_table, right_table, left_zero_eq_right_zero);

    // Actual mixed_left_semi_join result
    auto const mixed_semi_join = cudf::mixed_left_semi_join(left_equality,
                                                            right_equality,
                                                            left_table,
                                                            right_table,
                                                            left_zero_eq_right_zero,
                                                            cudf::null_equality::UNEQUAL);

    // Copy data back to host for comparisons
    auto expected_indices = cudf::detail::make_std_vector_async<int32_t>(
      cudf::device_span<int32_t>(*expected_mixed_semi_join), cudf::get_default_stream());
    auto result_indices = cudf::detail::make_std_vector<int32_t>(
      cudf::device_span<int32_t>(*mixed_semi_join), cudf::get_default_stream());

    // Sort the indices for 1-1 comparison
    std::sort(expected_indices.begin(), expected_indices.end());
    std::sort(result_indices.begin(), result_indices.end());

    // Expected and actual vectors must match.
    EXPECT_EQ(expected_mixed_semi_join->size(), mixed_semi_join->size());
    EXPECT_TRUE(
      std::equal(expected_indices.begin(), expected_indices.end(), result_indices.begin()));
  }

  // Mixed semi join with zeroth column equality and first column GREATER conditional
  {
    // Column references for conditional column.
    auto const col_ref_left_1  = cudf::ast::column_reference(1, cudf::ast::table_reference::LEFT);
    auto const col_ref_right_1 = cudf::ast::column_reference(1, cudf::ast::table_reference::RIGHT);
    auto left_one_gt_right_one =
      cudf::ast::operation(cudf::ast::ast_operator::GREATER, col_ref_left_1, col_ref_right_1);

    // Expected left_semi_join result
    auto const expected_mixed_semi_join = cudf::conditional_left_semi_join(
      left_table,
      right_table,
      cudf::ast::operation(
        cudf::ast::ast_operator::LOGICAL_AND, left_zero_eq_right_zero, left_one_gt_right_one));

    // Actual left_semi_join result
    auto const mixed_semi_join = cudf::mixed_left_semi_join(left_equality,
                                                            right_equality,
                                                            left_table,
                                                            right_table,
                                                            left_one_gt_right_one,
                                                            cudf::null_equality::UNEQUAL);

    // Copy data back to host for comparisons
    auto expected_indices = cudf::detail::make_std_vector_async<int32_t>(
      cudf::device_span<int32_t>(*expected_mixed_semi_join), cudf::get_default_stream());
    auto result_indices = cudf::detail::make_std_vector<int32_t>(
      cudf::device_span<int32_t>(*mixed_semi_join), cudf::get_default_stream());

    // Sort the indices for 1-1 comparison
    std::sort(expected_indices.begin(), expected_indices.end());
    std::sort(result_indices.begin(), result_indices.end());

    // Expected and actual vectors must match.
    EXPECT_EQ(expected_mixed_semi_join->size(), mixed_semi_join->size());
    EXPECT_TRUE(
      std::equal(expected_indices.begin(), expected_indices.end(), result_indices.begin()));
  }
}

TYPED_TEST(MixedLeftSemiJoinTest, BasicEqualityDuplicates)
{
  this->test({{0, 1, 2, 1}, {3, 4, 5, 6}, {10, 20, 30, 40}},
             {{0, 1, 3, 1}, {5, 4, 5, 6}, {30, 40, 50, 40}},
             {0},
             {1, 2},
             left_zero_eq_right_zero,
             {1, 3});
}

TYPED_TEST(MixedLeftSemiJoinTest, BasicNullEqualityEqual)
{
  this->test_nulls({{{0, 1, 2}, {1, 1, 0}}, {{3, 4, 5}, {1, 1, 1}}, {{10, 20, 30}, {1, 1, 1}}},
                   {{{0, 1, 3}, {1, 1, 0}}, {{5, 4, 5}, {1, 1, 1}}, {{30, 40, 30}, {1, 1, 1}}},
                   {0},
                   {1, 2},
                   left_zero_eq_right_zero,
                   {1, 2},
                   cudf::null_equality::EQUAL);
};

TYPED_TEST(MixedLeftSemiJoinTest, BasicNullEqualityUnequal)
{
  this->test_nulls({{{0, 1, 2}, {1, 1, 0}}, {{3, 4, 5}, {1, 1, 1}}, {{10, 20, 30}, {1, 1, 1}}},
                   {{{0, 1, 3}, {1, 1, 0}}, {{5, 4, 5}, {1, 1, 1}}, {{30, 40, 30}, {1, 1, 1}}},
                   {0},
                   {1, 2},
                   left_zero_eq_right_zero,
                   {1},
                   cudf::null_equality::UNEQUAL);
};

struct MixedLeftSemiAndAntiJoinTest : public cudf::test::BaseFixture {};

TEST_F(MixedLeftSemiAndAntiJoinTest, NullableConditionalWithNonNullableEqualityKeys)
{
  auto const left_conditional  = cudf::ast::column_reference(1, cudf::ast::table_reference::LEFT);
  auto const right_conditional = cudf::ast::column_reference(1, cudf::ast::table_reference::RIGHT);
  auto const not_equal =
    cudf::ast::operation(cudf::ast::ast_operator::NOT_EQUAL, left_conditional, right_conditional);
  auto const right_is_null =
    cudf::ast::operation(cudf::ast::ast_operator::IS_NULL, right_conditional);

  auto constexpr num_rows = cudf::size_type{30};
  std::vector<int32_t> equality_keys(num_rows);

  for (auto const null_first : {false, true}) {
    std::vector<int32_t> conditional_values(num_rows);
    std::vector<bool> conditional_validity(num_rows);
    std::vector<cudf::size_type> non_null_indices;
    std::vector<cudf::size_type> null_indices;
    std::vector<cudf::size_type> all_indices(num_rows);
    std::iota(all_indices.begin(), all_indices.end(), 0);

    for (cudf::size_type i = 0; i < num_rows; ++i) {
      auto const residue = i % 3;
      equality_keys[i]   = i / 3;
      if (null_first) {
        conditional_values[i]   = residue == 0 ? 0 : residue - 1;
        conditional_validity[i] = residue != 0;
      } else {
        conditional_values[i]   = residue == 2 ? 0 : residue;
        conditional_validity[i] = residue != 2;
      }
      (conditional_validity[i] ? non_null_indices : null_indices).push_back(i);
    }

    cudf::test::fixed_width_column_wrapper<int32_t> left_keys(equality_keys.begin(),
                                                              equality_keys.end());
    cudf::test::fixed_width_column_wrapper<int32_t> right_keys(equality_keys.begin(),
                                                               equality_keys.end());
    cudf::test::fixed_width_column_wrapper<int32_t> left_conditionals(
      conditional_values.begin(), conditional_values.end(), conditional_validity.begin());
    cudf::test::fixed_width_column_wrapper<int32_t> right_conditionals(
      conditional_values.begin(), conditional_values.end(), conditional_validity.begin());

    auto const left_table  = cudf::table_view{{left_keys, left_conditionals}};
    auto const right_table = cudf::table_view{{right_keys, right_conditionals}};

    auto const expect_indices = [](SingleJoinReturn const& result,
                                   std::vector<cudf::size_type> const& expected_indices) {
      std::vector<cudf::size_type> actual_indices;
      actual_indices.reserve(result->size());
      for (std::size_t i = 0; i < result->size(); ++i) {
        actual_indices.push_back(result->element(i, cudf::get_default_stream()));
      }
      std::sort(actual_indices.begin(), actual_indices.end());
      EXPECT_EQ(actual_indices, expected_indices);
    };

    for (auto const compare_nulls : {cudf::null_equality::EQUAL, cudf::null_equality::UNEQUAL}) {
      SCOPED_TRACE(null_first ? "null-first order" : "null-last order");
      SCOPED_TRACE(compare_nulls == cudf::null_equality::EQUAL ? "nulls equal" : "nulls unequal");

      {
        SCOPED_TRACE("NOT_EQUAL left semi");
        auto const result = cudf::mixed_left_semi_join(left_table.select({0}),
                                                       right_table.select({0}),
                                                       left_table,
                                                       right_table,
                                                       not_equal,
                                                       compare_nulls);
        expect_indices(result, non_null_indices);
      }
      {
        SCOPED_TRACE("NOT_EQUAL left anti");
        auto const result = cudf::mixed_left_anti_join(left_table.select({0}),
                                                       right_table.select({0}),
                                                       left_table,
                                                       right_table,
                                                       not_equal,
                                                       compare_nulls);
        expect_indices(result, null_indices);
      }
      {
        SCOPED_TRACE("IS_NULL left semi");
        auto const result = cudf::mixed_left_semi_join(left_table.select({0}),
                                                       right_table.select({0}),
                                                       left_table,
                                                       right_table,
                                                       right_is_null,
                                                       compare_nulls);
        expect_indices(result, all_indices);
      }
      {
        SCOPED_TRACE("IS_NULL left anti");
        auto const result = cudf::mixed_left_anti_join(left_table.select({0}),
                                                       right_table.select({0}),
                                                       left_table,
                                                       right_table,
                                                       right_is_null,
                                                       compare_nulls);
        expect_indices(result, {});
      }
    }
  }
}

TYPED_TEST(MixedLeftSemiJoinTest, AsymmetricEquality)
{
  this->test({{0, 2, 1}, {3, 5, 4}, {10, 30, 20}},
             {{0, 1, 3}, {5, 4, 5}, {30, 40, 50}},
             {0},
             {1, 2},
             left_zero_eq_right_zero,
             {2});
}

TYPED_TEST(MixedLeftSemiJoinTest, AsymmetricLeftLargerEquality)
{
  this->test({{0, 2, 1, 4}, {3, 5, 4, 10}, {10, 30, 20, 100}},
             {{0, 1, 3}, {5, 4, 5}, {30, 40, 50}},
             {0},
             {1, 2},
             left_zero_eq_right_zero,
             {2});
}

/**
 * Tests of mixed left semi joins.
 */
template <typename T>
struct MixedLeftAntiJoinTest : public MixedJoinSingleReturnTest<T> {
  SingleJoinReturn join(cudf::table_view left_equality,
                        cudf::table_view right_equality,
                        cudf::table_view left_conditional,
                        cudf::table_view right_conditional,
                        cudf::ast::operation predicate,
                        cudf::null_equality compare_nulls = cudf::null_equality::EQUAL) override
  {
    return cudf::mixed_left_anti_join(
      left_equality, right_equality, left_conditional, right_conditional, predicate, compare_nulls);
  }
};

TYPED_TEST_SUITE(MixedLeftAntiJoinTest, cudf::test::IntegralTypesNotBool);

TYPED_TEST(MixedLeftAntiJoinTest, BasicEquality)
{
  this->test({{0, 1, 2}, {3, 4, 5}, {10, 20, 30}},
             {{0, 1, 3}, {5, 4, 5}, {30, 40, 50}},
             {0},
             {1, 2},
             left_zero_eq_right_zero,
             {0, 2});
}

TYPED_TEST(MixedLeftAntiJoinTest, BasicNullEqualityEqual)
{
  this->test_nulls({{{0, 1, 2}, {1, 1, 0}}, {{3, 4, 5}, {1, 1, 1}}, {{10, 20, 30}, {1, 1, 1}}},
                   {{{0, 1, 3}, {1, 1, 0}}, {{5, 4, 5}, {1, 1, 1}}, {{30, 40, 30}, {1, 1, 1}}},
                   {0},
                   {1, 2},
                   left_zero_eq_right_zero,
                   {0},
                   cudf::null_equality::EQUAL);
};

TYPED_TEST(MixedLeftAntiJoinTest, BasicNullEqualityUnequal)
{
  this->test_nulls({{{0, 1, 2}, {1, 1, 0}}, {{3, 4, 5}, {1, 1, 1}}, {{10, 20, 30}, {1, 1, 1}}},
                   {{{0, 1, 3}, {1, 1, 0}}, {{5, 4, 5}, {1, 1, 1}}, {{30, 40, 30}, {1, 1, 1}}},
                   {0},
                   {1, 2},
                   left_zero_eq_right_zero,
                   {0, 2},
                   cudf::null_equality::UNEQUAL);
};

TYPED_TEST(MixedLeftAntiJoinTest, AsymmetricEquality)
{
  this->test({{0, 2, 1}, {3, 5, 4}, {10, 30, 20}},
             {{0, 1, 3}, {5, 4, 5}, {30, 40, 50}},
             {0},
             {1, 2},
             left_zero_eq_right_zero,
             {0, 1});
}

TYPED_TEST(MixedLeftAntiJoinTest, AsymmetricLeftLargerEquality)
{
  this->test({{0, 2, 1, 4}, {3, 5, 4, 10}, {10, 30, 20, 100}},
             {{0, 1, 3}, {5, 4, 5}, {30, 40, 50}},
             {0},
             {1, 2},
             left_zero_eq_right_zero,
             {0, 1, 3});
}

TYPED_TEST(MixedLeftAntiJoinTest, MixedLeftAntiJoinGatherMap)
{
  auto const col_ref_left_1  = cudf::ast::column_reference(0, cudf::ast::table_reference::LEFT);
  auto const col_ref_right_1 = cudf::ast::column_reference(0, cudf::ast::table_reference::RIGHT);
  auto left_one_greater_right_one =
    cudf::ast::operation(cudf::ast::ast_operator::GREATER, col_ref_left_1, col_ref_right_1);

  this->test({{2, 3, 9, 0, 1, 7, 4, 6, 5, 8}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 0}},
             {{6, 5, 9, 8, 10, 32}, {0, 1, 2, 3, 4, 5}, {7, 8, 9, 0, 1, 2}},
             {0},
             {1},
             left_one_greater_right_one,
             {0, 1, 3, 4, 5, 6, 9});
}

struct MixedLeftSemiAntiJoinLargeTest : public cudf::test::BaseFixture {};

TEST_F(MixedLeftSemiAntiJoinLargeTest, MoreRowsThanResidentThreads)
{
  // The semi/anti join probe kernel launches no more blocks than can be resident on the device
  // and loops over the remaining rows. Use a left table larger than any GPU's resident thread
  // count so that each thread processes several rows.
  auto constexpr num_left  = 1 << 20;
  auto constexpr num_keys  = 1000;
  auto constexpr num_right = num_keys / 2;

  // left row i: key = i % num_keys, value = i (null for every 7th row when nullable)
  // right row k: key = k, value = k * num_keys
  // A left row matches when its key is in the right table and its value is greater than the
  // value of the right row with that key.
  std::vector<int32_t> left_key_data(num_left);
  std::vector<int32_t> left_value_data(num_left);
  std::vector<int32_t> right_value_data(num_right);
  for (int32_t i = 0; i < num_left; ++i) {
    left_key_data[i]   = i % num_keys;
    left_value_data[i] = i;
  }
  for (int32_t k = 0; k < num_right; ++k) {
    right_value_data[k] = k * num_keys;
  }
  auto const left_keys =
    cudf::test::fixed_width_column_wrapper<int32_t>(left_key_data.begin(), left_key_data.end());
  auto const right_keys = cudf::test::fixed_width_column_wrapper<int32_t>(
    cuda::counting_iterator<int32_t>(0), cuda::counting_iterator<int32_t>(num_right));
  auto const right_values = cudf::test::fixed_width_column_wrapper<int32_t>(
    right_value_data.begin(), right_value_data.end());

  auto const left_value_ref  = cudf::ast::column_reference(0, cudf::ast::table_reference::LEFT);
  auto const right_value_ref = cudf::ast::column_reference(0, cudf::ast::table_reference::RIGHT);
  auto const predicate =
    cudf::ast::operation(cudf::ast::ast_operator::GREATER, left_value_ref, right_value_ref);

  // Covers both the nullable and non-nullable kernel instantiations
  for (bool const nullable : {false, true}) {
    auto const is_valid = [nullable](int32_t i) { return !nullable || i % 7 != 0; };
    std::vector<bool> left_validity(num_left);
    for (int32_t i = 0; i < num_left; ++i) {
      left_validity[i] = is_valid(i);
    }
    auto const left_values = cudf::test::fixed_width_column_wrapper<int32_t>(
      left_value_data.begin(), left_value_data.end(), left_validity.begin());

    std::vector<cudf::size_type> expected_semi;
    std::vector<cudf::size_type> expected_anti;
    for (int32_t i = 0; i < num_left; ++i) {
      auto const key     = i % num_keys;
      auto const matches = key < num_right && is_valid(i) && i > key * num_keys;
      (matches ? expected_semi : expected_anti).push_back(i);
    }

    auto const left_equality      = cudf::table_view{{left_keys}};
    auto const right_equality     = cudf::table_view{{right_keys}};
    auto const left_conditional   = cudf::table_view{{left_values}};
    auto const right_conditional  = cudf::table_view{{right_values}};
    auto const sorted_host_result = [](auto const& result) {
      auto indices = cudf::detail::make_std_vector<cudf::size_type>(
        cudf::device_span<cudf::size_type const>(*result), cudf::get_default_stream());
      std::sort(indices.begin(), indices.end());
      return indices;
    };

    auto const semi = cudf::mixed_left_semi_join(left_equality,
                                                 right_equality,
                                                 left_conditional,
                                                 right_conditional,
                                                 predicate,
                                                 cudf::null_equality::UNEQUAL);
    EXPECT_EQ(sorted_host_result(semi), expected_semi) << "nullable=" << nullable;

    auto const anti = cudf::mixed_left_anti_join(left_equality,
                                                 right_equality,
                                                 left_conditional,
                                                 right_conditional,
                                                 predicate,
                                                 cudf::null_equality::UNEQUAL);
    EXPECT_EQ(sorted_host_result(anti), expected_anti) << "nullable=" << nullable;
  }
}

struct FilteredFullJoinTest : public cudf::test::BaseFixture {
  using index_pair = std::pair<cudf::size_type, cudf::size_type>;

  static std::vector<index_pair> to_pairs(PairJoinReturn const& result)
  {
    auto to_host = [](auto const& indices) {
      return cudf::test::to_host<cudf::size_type>(
               cudf::column_view{cudf::data_type{cudf::type_id::INT32},
                                 static_cast<cudf::size_type>(indices->size()),
                                 indices->data(),
                                 nullptr,
                                 0})
        .first;
    };
    auto left  = to_host(result.first);
    auto right = to_host(result.second);
    std::vector<index_pair> pairs;
    for (std::size_t i = 0; i < left.size(); ++i) {
      pairs.emplace_back(left[i], right[i]);
    }
    std::sort(pairs.begin(), pairs.end());
    return pairs;
  }

  void test(std::vector<int> const& left_keys,
            std::vector<int> const& left_values,
            std::vector<int> const& right_keys,
            std::vector<int> const& right_values,
            std::vector<bool> left_valid  = {},
            std::vector<bool> right_valid = {})
  {
    if (left_valid.empty()) { left_valid.resize(left_values.size(), true); }
    if (right_valid.empty()) { right_valid.resize(right_values.size(), true); }
    cudf::test::fixed_width_column_wrapper<int> lk(left_keys.begin(), left_keys.end());
    cudf::test::fixed_width_column_wrapper<int> rk(right_keys.begin(), right_keys.end());
    cudf::test::fixed_width_column_wrapper<int> lv(
      left_values.begin(), left_values.end(), left_valid.begin());
    cudf::test::fixed_width_column_wrapper<int> rv(
      right_values.begin(), right_values.end(), right_valid.begin());
    cudf::table_view left{{lv}};
    cudf::table_view right{{rv}};
    auto const predicate =
      cudf::ast::operation{cudf::ast::ast_operator::GREATER, col_ref_left_0, col_ref_right_0};
    auto maps                = cudf::full_join(cudf::table_view{{lk}}, cudf::table_view{{rk}});
    auto const original_maps = to_pairs(maps);
    auto const li            = cudf::device_span<cudf::size_type const>{*maps.first};
    auto const ri            = cudf::device_span<cudf::size_type const>{*maps.second};
    auto constexpr kind      = cudf::join_kind::FULL_JOIN;

    // Independent host oracle tracks matches by row identity, including duplicate keys.
    std::vector<index_pair> expected;
    std::vector<bool> right_matched(right_values.size(), false);
    std::vector<cudf::size_type> expected_counts(left_values.size() + right_values.size(), 0);
    for (cudf::size_type l = 0; l < static_cast<cudf::size_type>(left_values.size()); ++l) {
      bool matched = false;
      for (cudf::size_type r = 0; r < static_cast<cudf::size_type>(right_values.size()); ++r) {
        if (left_keys[l] == right_keys[r] && left_valid[l] && right_valid[r] &&
            left_values[l] > right_values[r]) {
          expected.emplace_back(l, r);
          ++expected_counts[l];
          matched          = true;
          right_matched[r] = true;
        }
      }
      if (!matched) {
        expected.emplace_back(l, cudf::JoinNoMatch);
        expected_counts[l] = 1;
      }
    }
    for (cudf::size_type r = 0; r < static_cast<cudf::size_type>(right_values.size()); ++r) {
      if (!right_matched[r]) {
        expected.emplace_back(cudf::JoinNoMatch, r);
        expected_counts[left_values.size() + r] = 1;
      }
    }
    std::sort(expected.begin(), expected.end());

    // The conditional FULL join evaluates the equality and comparison together, independently
    // of filter_join_indices and its output-size implementation.
    auto const left_value_ref  = cudf::ast::column_reference(1, cudf::ast::table_reference::LEFT);
    auto const right_value_ref = cudf::ast::column_reference(1, cudf::ast::table_reference::RIGHT);
    auto const greater =
      cudf::ast::operation{cudf::ast::ast_operator::GREATER, left_value_ref, right_value_ref};
    auto const condition =
      cudf::ast::operation{cudf::ast::ast_operator::LOGICAL_AND, left_zero_eq_right_zero, greater};
    EXPECT_EQ(to_pairs(cudf::conditional_full_join(
                cudf::table_view{{lk, lv}}, cudf::table_view{{rk, rv}}, condition)),
              expected);

    auto ast_result = cudf::filter_join_indices(left, right, li, ri, predicate, kind);
    EXPECT_EQ(to_pairs(ast_result), expected);

    auto left_maps     = cudf::left_join(cudf::table_view{{lk}}, cudf::table_view{{rk}});
    auto filtered_left = cudf::filter_join_indices(
      left, right, *left_maps.first, *left_maps.second, predicate, cudf::join_kind::LEFT_JOIN);
    std::vector<cudf::device_span<cudf::size_type const>> left_partials{*filtered_left.first};
    std::vector<cudf::device_span<cudf::size_type const>> right_partials{*filtered_left.second};
    auto explicit_composition = cudf::hash_join::finalize_partitioned_full_join(
      left_partials, right_partials, left.num_rows(), right.num_rows());
    EXPECT_EQ(to_pairs(ast_result), to_pairs(explicit_composition));
    auto [size, counts] =
      cudf::filter_join_indices_output_size(left, right, li, ri, predicate, kind);
    EXPECT_EQ(size,
              std::accumulate(expected_counts.begin(), expected_counts.end(), std::size_t{0}));
    auto host_counts = cudf::test::to_host<cudf::size_type>(
                         cudf::column_view{cudf::data_type{cudf::type_id::INT32},
                                           static_cast<cudf::size_type>(counts->size()),
                                           counts->data(),
                                           nullptr,
                                           0})
                         .first;
    EXPECT_EQ(host_counts, expected_counts);
    EXPECT_EQ(std::accumulate(host_counts.begin(), host_counts.end(), std::size_t{0}), size);
    EXPECT_EQ(to_pairs(cudf::filter_join_indices(left, right, li, ri, predicate, kind, size)),
              expected);
    EXPECT_EQ(to_pairs(cudf::filter_join_indices_jit(left, right, li, ri, predicate, kind)),
              expected);
    if (std::all_of(left_valid.begin(), left_valid.end(), [](bool v) { return v; }) &&
        std::all_of(right_valid.begin(), right_valid.end(), [](bool v) { return v; })) {
      EXPECT_EQ(to_pairs(cudf::filter_join_indices_jit(
                  left, right, li, ri, make_jit_comparison<int>(1, 1, 0, 0, ">"), kind)),
                expected);
    }
    EXPECT_EQ(to_pairs(maps), original_maps);
    maps = {};
    EXPECT_EQ(to_pairs(ast_result), expected);
  }
};

TEST_F(FilteredFullJoinTest, DuplicateRightMixedMatches) { test({1}, {10}, {1, 1}, {5, 15}); }
TEST_F(FilteredFullJoinTest, DuplicateRightAllFail) { test({1}, {1}, {1, 1}, {5, 15}); }
TEST_F(FilteredFullJoinTest, DuplicateLeftMixedMatches) { test({1, 1}, {5, 15}, {1}, {10}); }
TEST_F(FilteredFullJoinTest, DuplicateRightNull)
{
  test({1}, {10}, {1, 1}, {5, 15}, {}, {true, false});
}
TEST_F(FilteredFullJoinTest, DuplicateLeftNull)
{
  test({1, 1}, {15, 15}, {1}, {10}, {true, false});
}
TEST_F(FilteredFullJoinTest, ManyToManyAllPass) { test({1, 1}, {10, 10}, {1, 1}, {5, 5}); }
TEST_F(FilteredFullJoinTest, UnmatchedBothSides)
{
  test({1, 1, 2}, {10, 20, 30}, {1, 1, 3}, {5, 15, 25});
}
TEST_F(FilteredFullJoinTest, EmptyLeft) { test({}, {}, {1, 1}, {5, 15}); }
TEST_F(FilteredFullJoinTest, EmptyRight) { test({1, 1}, {5, 15}, {}, {}); }
TEST_F(FilteredFullJoinTest, BothEmpty) { test({}, {}, {}, {}); }

TEST_F(FilteredFullJoinTest, EmptyMapsWithNonemptyTables)
{
  cudf::test::fixed_width_column_wrapper<int> values{1, 2};
  cudf::table_view table{{values}};
  cudf::device_span<cudf::size_type const> empty;
  auto const predicate =
    cudf::ast::operation{cudf::ast::ast_operator::GREATER, col_ref_left_0, col_ref_right_0};
  auto constexpr kind = cudf::join_kind::FULL_JOIN;
  EXPECT_TRUE(
    to_pairs(cudf::filter_join_indices(table, table, empty, empty, predicate, kind)).empty());
  auto [size, counts] =
    cudf::filter_join_indices_output_size(table, table, empty, empty, predicate, kind);
  EXPECT_EQ(size, 0);
  EXPECT_EQ(counts->size(), 0);
  EXPECT_TRUE(
    to_pairs(cudf::filter_join_indices(table, table, empty, empty, predicate, kind, size)).empty());
  EXPECT_TRUE(
    to_pairs(cudf::filter_join_indices_jit(table, table, empty, empty, predicate, kind)).empty());
  EXPECT_TRUE(
    to_pairs(cudf::filter_join_indices_jit(
               table, table, empty, empty, make_jit_comparison<int>(1, 1, 0, 0, ">"), kind))
      .empty());
}

TEST_F(FilteredFullJoinTest, ManyToManyMixedMatches)
{
  test({1, 1, 1, 2, 3}, {1, 10, 20, 30, 40}, {1, 1, 1, 2, 4}, {5, 15, 25, 35, 45});
}

struct FilterJoinJitErrorTest : public FilteredFullJoinTest,
                                public ::testing::WithParamInterface<cudf::join_kind> {};

TEST_P(FilterJoinJitErrorTest, UdfErrorHandling)
{
  // The same fallible predicate reads an overflow limit from user_data at the left row in CUDA and
  // from a per-pair extra input column in the fragment (join/fragments/join_overflow_filter.cu).
  auto const udf = R"(
__device__ cudf::errc predicate(
  void* user_data, cudf::size_type left_row, cudf::size_type right_row, bool* output, int a, int b)
{
  if (a < static_cast<int const*>(user_data)[left_row]) { return cudf::errc::ARITHMETIC_OVERFLOW; }
  if (b == 0) { return cudf::errc::DIVISION_BY_ZERO; }
  *output = a >= b;
  return cudf::errc::SUCCESS;
}
)";

  cudf::test::fixed_width_column_wrapper<int> limits{0, 0, 0, 3};
  cudf::column_view const limits_view = limits;
  void* const user_data               = const_cast<int*>(limits_view.data<int>());
  std::vector<cudf::transform_input> const extra_inputs{limits_view};

  cudf::test::fixed_width_column_wrapper<int> left{1, -1, 3, 4};
  cudf::test::fixed_width_column_wrapper<int> right{1, 1, 0, 2};
  cudf::test::fixed_width_column_wrapper<int> valid_left{1, 2, 3, 4};
  cudf::test::fixed_width_column_wrapper<int> valid_right{1, 1, 2, 2};
  cudf::test::fixed_width_column_wrapper<cudf::size_type> indices{0, 1, 2, 3};
  cudf::column_view const index_view = indices;
  cudf::device_span<cudf::size_type const> const maps{index_view.data<cudf::size_type>(), 4};

  // Pairs (3, 2) and (1, 1) fail first and last; the lowest failing left row is reported.
  cudf::test::fixed_width_column_wrapper<cudf::size_type> reordered_left_indices{3, 2, 0, 1};
  cudf::test::fixed_width_column_wrapper<cudf::size_type> reordered_right_indices{2, 3, 0, 1};
  cudf::column_view const reordered_left_view  = reordered_left_indices;
  cudf::column_view const reordered_right_view = reordered_right_indices;
  cudf::device_span<cudf::size_type const> const reordered_left_maps{
    reordered_left_view.data<cudf::size_type>(), 4};
  cudf::device_span<cudf::size_type const> const reordered_right_maps{
    reordered_right_view.data<cudf::size_type>(), 4};

  // Null inputs and unmatched pairs must not execute the fallible predicate.
  cudf::test::fixed_width_column_wrapper<int> nullable_left{{1, -1, 3, 4},
                                                            {true, false, true, true}};
  cudf::test::fixed_width_column_wrapper<cudf::size_type> skipped_indices{
    0, 1, cudf::JoinNoMatch, 3};
  cudf::column_view const skipped_view = skipped_indices;
  cudf::device_span<cudf::size_type const> const skipped_maps{skipped_view.data<cudf::size_type>(),
                                                              4};
  std::vector<index_pair> expected{{0, 0}, {3, 3}};
  if (GetParam() != cudf::join_kind::INNER_JOIN) {
    expected.emplace_back(1, cudf::JoinNoMatch);
    expected.emplace_back(2, cudf::JoinNoMatch);
  }
  if (GetParam() == cudf::join_kind::FULL_JOIN) {
    expected.emplace_back(cudf::JoinNoMatch, 1);
    expected.emplace_back(cudf::JoinNoMatch, 2);
  }
  std::sort(expected.begin(), expected.end());

  for (bool lto : {false, true}) {
    auto const run = [&](cudf::table_view const& left_table,
                         cudf::table_view const& right_table,
                         cudf::device_span<cudf::size_type const> left_map,
                         cudf::device_span<cudf::size_type const> right_map) {
      if (lto) {
        return cudf::filter_join_indices_jit_lto(
          left_table,
          right_table,
          left_map,
          right_map,
          cudf_test_fragments::get(cudf_test_fragments::join_overflow_filter),
          GetParam(),
          cudf::lto_binary_type::FATBIN,
          cudf::null_aware::NO,
          std::nullopt,
          extra_inputs);
      }
      return cudf::filter_join_indices_jit(left_table,
                                           right_table,
                                           left_map,
                                           right_map,
                                           udf,
                                           GetParam(),
                                           cudf::udf_source_type::CUDA,
                                           cudf::null_aware::NO,
                                           user_data);
    };

    try {
      run(cudf::table_view{{left}},
          cudf::table_view{{right}},
          reordered_left_maps,
          reordered_right_maps);
      FAIL() << "Expected predicate evaluation to fail";
    } catch (cudf::evaluation_error const& error) {
      EXPECT_EQ(error.error_code(), cudf::errc::ARITHMETIC_OVERFLOW);
      EXPECT_EQ(error.row_index(), 1);
    }

    EXPECT_EQ(
      to_pairs(run(cudf::table_view{{valid_left}}, cudf::table_view{{valid_right}}, maps, maps)),
      (std::vector<index_pair>{{0, 0}, {1, 1}, {2, 2}, {3, 3}}));
    EXPECT_EQ(to_pairs(run(
                cudf::table_view{{nullable_left}}, cudf::table_view{{right}}, skipped_maps, maps)),
              expected);
    // The extra column is read at the pair index: only pair 3 (left row 1) reads the limit of 3.
    if (lto) {
      try {
        run(cudf::table_view{{valid_left}},
            cudf::table_view{{valid_right}},
            reordered_left_maps,
            reordered_right_maps);
        FAIL() << "Expected predicate evaluation to fail";
      } catch (cudf::evaluation_error const& error) {
        EXPECT_EQ(error.error_code(), cudf::errc::ARITHMETIC_OVERFLOW);
        EXPECT_EQ(error.row_index(), 1);
      }
    }
  }
}

TEST_P(FilterJoinJitErrorTest, NullAwareUdf)
{
  // Null inputs reach the predicate, and a null output rejects the pair. The fragment is
  // join/fragments/join_null_aware_filter.cu.
  auto const udf = R"(
__device__ void predicate(cuda::std::optional<bool>* output,
                          cuda::std::optional<int> a,
                          cuda::std::optional<int> b,
                          cuda::std::optional<int> offset)
{
  if (!b.has_value()) {
    *output = cuda::std::nullopt;
    return;
  }
  *output = !a.has_value() || *a + *offset >= *b;
}
)";
  cudf::test::fixed_width_column_wrapper<int> offset{1};
  std::vector<cudf::transform_input> const extra_inputs{cudf::scalar_column_view{offset}};

  cudf::test::fixed_width_column_wrapper<int> left{{1, 0, 3, 4}, {true, false, true, true}};
  cudf::test::fixed_width_column_wrapper<int> right{{1, 1, 5, 0}, {true, true, true, false}};
  cudf::test::fixed_width_column_wrapper<cudf::size_type> indices{0, 1, 2, 3};
  cudf::column_view const index_view = indices;
  cudf::device_span<cudf::size_type const> const maps{index_view.data<cudf::size_type>(), 4};
  std::vector<index_pair> expected{{0, 0}, {1, 1}};
  if (GetParam() != cudf::join_kind::INNER_JOIN) {
    expected.emplace_back(2, cudf::JoinNoMatch);
    expected.emplace_back(3, cudf::JoinNoMatch);
  }
  if (GetParam() == cudf::join_kind::FULL_JOIN) {
    expected.emplace_back(cudf::JoinNoMatch, 2);
    expected.emplace_back(cudf::JoinNoMatch, 3);
  }
  std::sort(expected.begin(), expected.end());
  EXPECT_EQ(to_pairs(cudf::filter_join_indices_jit(cudf::table_view{{left}},
                                                   cudf::table_view{{right}},
                                                   maps,
                                                   maps,
                                                   udf,
                                                   GetParam(),
                                                   cudf::udf_source_type::CUDA,
                                                   cudf::null_aware::YES,
                                                   std::nullopt,
                                                   extra_inputs)),
            expected);
  EXPECT_EQ(to_pairs(cudf::filter_join_indices_jit_lto(
              cudf::table_view{{left}},
              cudf::table_view{{right}},
              maps,
              maps,
              cudf_test_fragments::get(cudf_test_fragments::join_null_aware_filter),
              GetParam(),
              cudf::lto_binary_type::FATBIN,
              cudf::null_aware::YES,
              std::nullopt,
              extra_inputs)),
            expected);
}

TEST_P(FilterJoinJitErrorTest, AstErrorHandling)
{
  cudf::ast::tree tree;
  auto const& division = cudf::ast::jit::operation(tree,
                                                   cudf::ast::jit::op::DIV_OVERFLOW,
                                                   {col_ref_left_0, col_ref_right_0},
                                                   cudf::error_policy::PROPAGATE,
                                                   std::nullopt,
                                                   91);
  auto const predicate =
    cudf::ast::operation{cudf::ast::ast_operator::EQUAL, division, col_ref_left_0};
  cudf::test::fixed_width_column_wrapper<cudf::size_type> indices{0, 1, 2, 3};
  cudf::column_view const index_view = indices;
  cudf::device_span<cudf::size_type const> const maps{index_view.data<cudf::size_type>(), 4};
  cudf::test::fixed_width_column_wrapper<int> right{1, 1, 0, 1};
  cudf::test::fixed_width_column_wrapper<int> valid_right{1, 1, 1, 1};

  // Exercise generated predicates with and without input nulls.
  for (bool nullable : {false, true}) {
    std::vector<bool> validity{true, !nullable, true, true};
    cudf::test::fixed_width_column_wrapper<int> left{{1, 2, 3, 4}, validity.begin()};
    try {
      cudf::filter_join_indices_jit(
        cudf::table_view{{left}}, cudf::table_view{{right}}, maps, maps, predicate, GetParam());
      FAIL() << "Expected predicate evaluation to fail";
    } catch (cudf::evaluation_error const& error) {
      EXPECT_EQ(error.error_code(), cudf::errc::DIVISION_BY_ZERO);
      EXPECT_EQ(error.row_index(), 2);
      EXPECT_EQ(error.expression_id(), 91);
      EXPECT_STREQ(
        error.what(),
        "Join filter evaluation failed at left row 2 at operator `"
        "cudf::ast::jit::op::DIV_OVERFLOW` (expression ID: 91) with error `DIVISION_BY_ZERO` (1)");
      EXPECT_EQ(error.op_name(), "DIV_OVERFLOW");
      EXPECT_EQ(error.op(), cudf::ast::jit::op::DIV_OVERFLOW);
    }
    std::vector<index_pair> expected{{0, 0}, {2, 2}, {3, 3}};
    if (!nullable) {
      expected.emplace_back(1, 1);
    } else {
      if (GetParam() != cudf::join_kind::INNER_JOIN) {
        expected.emplace_back(1, cudf::JoinNoMatch);
      }
      if (GetParam() == cudf::join_kind::FULL_JOIN) { expected.emplace_back(cudf::JoinNoMatch, 1); }
    }
    std::sort(expected.begin(), expected.end());
    EXPECT_EQ(to_pairs(cudf::filter_join_indices_jit(cudf::table_view{{left}},
                                                     cudf::table_view{{valid_right}},
                                                     maps,
                                                     maps,
                                                     predicate,
                                                     GetParam())),
              expected);
  }

  cudf::test::fixed_width_column_wrapper<int> null_dividend{{1, 2, 3, 4},
                                                            {true, true, false, true}};
  std::vector<index_pair> expected{{0, 0}, {1, 1}, {3, 3}};
  if (GetParam() != cudf::join_kind::INNER_JOIN) { expected.emplace_back(2, cudf::JoinNoMatch); }
  if (GetParam() == cudf::join_kind::FULL_JOIN) { expected.emplace_back(cudf::JoinNoMatch, 2); }
  std::sort(expected.begin(), expected.end());
  EXPECT_EQ(to_pairs(cudf::filter_join_indices_jit(cudf::table_view{{null_dividend}},
                                                   cudf::table_view{{right}},
                                                   maps,
                                                   maps,
                                                   predicate,
                                                   GetParam())),
            expected);
}

INSTANTIATE_TEST_SUITE_P(JoinKinds,
                         FilterJoinJitErrorTest,
                         ::testing::Values(cudf::join_kind::INNER_JOIN,
                                           cudf::join_kind::LEFT_JOIN,
                                           cudf::join_kind::FULL_JOIN));

namespace {
/// Returns the (left, right) index pairs of a join result, sorted
std::vector<std::pair<cudf::size_type, cudf::size_type>> sorted_index_pairs(
  std::pair<std::unique_ptr<rmm::device_uvector<cudf::size_type>>,
            std::unique_ptr<rmm::device_uvector<cudf::size_type>>> const& result)
{
  auto const stream = cudf::get_default_stream();
  auto const left   = cudf::detail::make_std_vector(*result.first, stream);
  auto const right  = cudf::detail::make_std_vector(*result.second, stream);
  std::vector<std::pair<cudf::size_type, cudf::size_type>> pairs;
  for (std::size_t i = 0; i < left.size(); ++i) {
    pairs.emplace_back(left[i], right[i]);
  }
  std::sort(pairs.begin(), pairs.end());
  return pairs;
}
}  // namespace

struct MixedJoinNanSemanticsTest : public cudf::test::BaseFixture {};

TEST_F(MixedJoinNanSemanticsTest, InnerJoinLessEqual)
{
  auto constexpr NaN = std::numeric_limits<double>::quiet_NaN();
  auto left_keys     = cudf::test::fixed_width_column_wrapper<int32_t>{0, 0, 0};
  auto right_keys    = cudf::test::fixed_width_column_wrapper<int32_t>{0, 0};
  auto left_col      = cudf::test::fixed_width_column_wrapper<double>{NaN, 1.0, 2.0};
  auto right_col     = cudf::test::fixed_width_column_wrapper<double>{NaN, 3.0};
  auto left_eq       = cudf::table_view{{left_keys}};
  auto right_eq      = cudf::table_view{{right_keys}};
  auto left_cond     = cudf::table_view{{left_col}};
  auto right_cond    = cudf::table_view{{right_col}};

  auto left_ref  = cudf::ast::column_reference(0, cudf::ast::table_reference::LEFT);
  auto right_ref = cudf::ast::column_reference(0, cudf::ast::table_reference::RIGHT);
  auto predicate = cudf::ast::operation(cudf::ast::ast_operator::LESS_EQUAL, left_ref, right_ref);

  using pairs = std::vector<std::pair<cudf::size_type, cudf::size_type>>;
  EXPECT_EQ(
    sorted_index_pairs(cudf::mixed_inner_join(left_eq, right_eq, left_cond, right_cond, predicate)),
    (pairs{{1, 1}, {2, 1}}));

  // With TOTALLY_ORDERED, NaN equals NaN and every other value is less than NaN
  predicate.set_nan_semantics(cudf::nan_semantics::TOTALLY_ORDERED);
  EXPECT_EQ(
    sorted_index_pairs(cudf::mixed_inner_join(left_eq, right_eq, left_cond, right_cond, predicate)),
    (pairs{{0, 0}, {1, 0}, {1, 1}, {2, 0}, {2, 1}}));
}

CUDF_TEST_PROGRAM_MAIN()
