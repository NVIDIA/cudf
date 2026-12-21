/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/cudf_gtest.hpp>
#include <cudf_test/default_stream.hpp>

#include <cudf/column/column_factories.hpp>
#include <cudf/column/scalar_column_view.hpp>
#include <cudf/copying.hpp>
#include <cudf/detail/utilities/buffer_factories.hpp>
#include <cudf/dictionary/encode.hpp>
#include <cudf/reduction.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/udf.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/wrappers/timestamps.hpp>

#include <rmm/cuda_device.hpp>

#include <cuda_runtime_api.h>

#include <cudf_reduce_test_embed.hpp>

#include <algorithm>
#include <cstdint>
#include <format>
#include <iterator>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

template <typename T>
using wrapper = cudf::test::fixed_width_column_wrapper<T>;
using cudf::data_type;
using cudf::type_id;

data_type const state_types[]{data_type{type_id::INT64}, data_type{type_id::INT64}};

data_type const output_types[]{state_types[0], state_types[1], data_type{type_id::FLOAT64}};

cudf::lto_fragments lto_fragments()
{
  static cudf::lto_fragment const fragments[]{
    {cudf::lto_binary_type::FATBIN, cudf_reduce_test_embed::get(cudf_reduce_test_embed::fragment)}};
  return fragments;
}

cudf::reduce_udf sum_count_avg_udf(std::string_view update)
{
  return {.fragments     = lto_fragments(),
          .init          = "sum_count_avg_init",
          .update        = update,
          .merge         = "sum_count_avg_merge",
          .finalize      = "sum_count_avg_finalize",
          .is_null_aware = cudf::null_aware::YES};
}

void expect_sum_count_avg(cudf::table_view result,
                          std::span<int64_t const> sums,
                          std::span<int64_t const> counts)
{
  ASSERT_EQ(result.num_columns(), std::size(output_types));
  ASSERT_EQ(sums.size(), counts.size());
  ASSERT_EQ(result.num_rows(), counts.size());
  std::vector<bool> valid(counts.size());
  std::vector<bool> count_valid(counts.size(), true);
  std::vector<double> averages(counts.size());
  for (size_t i = 0; i < counts.size(); ++i) {
    valid[i]    = counts[i] != 0;
    averages[i] = valid[i] ? static_cast<double>(sums[i]) / counts[i] : 0.0;
  }
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result.column(0),
                                 (wrapper<int64_t>(sums.begin(), sums.end(), valid.begin())));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(
    result.column(1), (wrapper<int64_t>(counts.begin(), counts.end(), count_valid.begin())));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(
    result.column(2), (wrapper<double>(averages.begin(), averages.end(), valid.begin())));
}

void expect_sum_count_avg(cudf::table_view result, int64_t sum, int64_t count)
{
  expect_sum_count_avg(result, std::span{&sum, size_t{1}}, std::span{&count, size_t{1}});
}

}  // namespace

struct ReduceUdf : cudf::test::BaseFixture {
  void SetUp() override { CUDF_CUDA_TRY(cudaSetDevice(rmm::get_current_cuda_device().value())); }
};

TEST_F(ReduceUdf, EmptyStateAndOutputs)
{
  cudf::reduce_udf udf{.fragments     = lto_fragments(),
                       .init          = "empty_init",
                       .update        = "empty_update",
                       .merge         = "empty_merge",
                       .finalize      = "empty_finalize",
                       .is_null_aware = cudf::null_aware::NO};
  for (int32_t rows : {0, 100'003}) {
    SCOPED_TRACE(rows);
    std::vector<int32_t> values(rows, 1);
    wrapper<int32_t> input(values.begin(), values.end());
    cudf::reduce_input inputs[]{input};
    auto result = cudf::reduce(udf, inputs, {}, {});
    EXPECT_EQ(result->num_columns(), 0);
    EXPECT_EQ(result->num_rows(), 1);

    std::vector<int32_t> const boundaries[]{{0}, {0, 0, rows}};
    for (auto const& segment_offsets : boundaries) {
      auto offsets =
        cudf::detail::make_device_buffer(segment_offsets, cudf::get_default_stream(), mr());
      auto segmented = cudf::segmented_reduce(udf, inputs, offsets, {}, {}, rows);
      EXPECT_EQ(segmented->num_columns(), 0);
      EXPECT_EQ(segmented->num_rows(), segment_offsets.size() - 1);
    }
  }
  udf.update   = "empty_update_no_input";
  udf.finalize = "empty_finalize_error";
  try {
    auto result = cudf::reduce(udf, {}, {}, {});
    FAIL() << "Finalization errors must propagate even without state or outputs";
  } catch (cudf::evaluation_error const& error) {
    EXPECT_EQ(error.error_code(), cudf::errc::DIVISION_BY_ZERO);
  }
}

TEST_F(ReduceUdf, ScalarOnly)
{
  wrapper<int32_t> value{7};
  cudf::reduce_input inputs[]{cudf::scalar_column_view{value}};
  auto udf = sum_count_avg_udf("sum_update");

  auto result = cudf::reduce(udf, inputs, state_types, output_types);
  expect_sum_count_avg(*result, 0, 0);

  // A filter column determines the row count when update inputs are all broadcast.
  wrapper<bool> keep{true, false, true};
  cudf::reduce_input filter_inputs[]{keep};
  auto filtered   = udf;
  filtered.filter = "boolean_filter";
  result          = cudf::reduce(filtered, inputs, state_types, output_types, filter_inputs);
  expect_sum_count_avg(*result, 14, 2);
}

TEST_F(ReduceUdf, WideOptionalState)
{
  // 8, 24 and 48 optional int64 fields use 128- and 64-thread blocks and the scratch reduction.
  cudf::data_type outputs[]{cudf::data_type{type_id::INT64}};
  for (int32_t fields : {8, 24, 48}) {
    SCOPED_TRACE(fields);
    auto symbol = [&](std::string_view callback) {
      return std::format("wide{}_{}", fields, callback);
    };
    auto init = symbol("init"), update = symbol("update"), merge = symbol("merge"),
         finalize = symbol("finalize");
    std::vector<cudf::data_type> states(fields, cudf::data_type{type_id::INT64});
    cudf::reduce_udf udf{.fragments     = lto_fragments(),
                         .init          = init,
                         .update        = update,
                         .merge         = merge,
                         .finalize      = finalize,
                         .is_null_aware = cudf::null_aware::YES};
    int64_t const sum_weights = fields * (fields + 1) / 2;

    for (int32_t rows : {0, 257, 100'003}) {
      SCOPED_TRACE(rows);
      std::vector<int32_t> values(rows, 1);
      wrapper<int32_t> input(values.begin(), values.end());
      cudf::reduce_input inputs[]{input};
      auto result = cudf::reduce(udf, inputs, states, outputs);
      ASSERT_EQ(result->num_columns(), 1);
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->get_column(0),
                                     (wrapper<int64_t>{{rows * sum_weights}, {true}}));
    }
  }
}

TEST_F(ReduceUdf, FloatAndTimestampState)
{
  // Enough rows to merge partial states, which passes each state by value.
  constexpr int32_t rows = 100'003;

  std::vector<double> halves(rows, 0.5);
  wrapper<double> doubles(halves.begin(), halves.end());
  cudf::reduce_input double_inputs[]{doubles};
  data_type double_types[]{data_type{type_id::FLOAT64}};
  cudf::reduce_udf double_sum{.fragments = lto_fragments(),
                              .init      = "double_sum_init",
                              .update    = "double_sum_update",
                              .merge     = "double_sum_merge",
                              .finalize  = "double_sum_finalize"};
  auto result = cudf::reduce(double_sum, double_inputs, double_types, double_types);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->get_column(0), wrapper<double>{rows * 0.5});

  // Negative timestamps check that the signed comparison survives the physical type.
  std::vector<int64_t> ticks(rows);
  for (int32_t i = 0; i < rows; ++i) {
    ticks[i] = -1000 - i;
  }
  ticks.back() = -10;
  cudf::test::fixed_width_column_wrapper<cudf::timestamp_ms, int64_t> timestamps(ticks.begin(),
                                                                                 ticks.end());
  cudf::reduce_input timestamp_inputs[]{timestamps};
  data_type timestamp_types[]{data_type{type_id::TIMESTAMP_MILLISECONDS}};
  cudf::reduce_udf timestamp_max{.fragments = lto_fragments(),
                                 .init      = "timestamp_max_init",
                                 .update    = "timestamp_max_update",
                                 .merge     = "timestamp_max_merge",
                                 .finalize  = "timestamp_max_finalize"};
  result = cudf::reduce(timestamp_max, timestamp_inputs, timestamp_types, timestamp_types);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(
    result->get_column(0),
    (cudf::test::fixed_width_column_wrapper<cudf::timestamp_ms, int64_t>{-10}));
}

TEST_F(ReduceUdf, NullHandling)
{
  wrapper<int32_t> values{{10, 99, 5, 15}, {true, false, true, true}};
  wrapper<int32_t> all_null{{10, 20}, {false, false}};

  struct test_case {
    cudf::column_view input;
    int64_t expected_sum;
    int64_t expected_count;
  };

  test_case const cases[]{{values, 30, 3}, {all_null, 0, 0}};

  for (auto& test : cases) {
    cudf::reduce_input inputs[]{test.input};
    wrapper<int64_t> expected_raw_sum{test.expected_sum};
    auto udf    = sum_count_avg_udf("sum_update");
    auto result = cudf::reduce(udf, inputs, state_types, output_types);

    expect_sum_count_avg(*result, test.expected_sum, test.expected_count);

    // Value-only callbacks skip null rows and preserve their zero identity.
    data_type types[]{state_types[0]};
    cudf::reduce_udf raw{.fragments     = lto_fragments(),
                         .init          = "plain_sum_init",
                         .update        = "plain_sum_update",
                         .merge         = "plain_sum_merge",
                         .finalize      = "plain_sum_finalize",
                         .is_null_aware = cudf::null_aware::NO};
    result = cudf::reduce(raw, inputs, types, types);

    ASSERT_EQ(result->num_columns(), std::size(types));
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->get_column(0), expected_raw_sum);
    EXPECT_FALSE(result->get_column(0).nullable());
  }
}

TEST_F(ReduceUdf, FusedOutput)
{
  // SELECT SUM(amount), COUNT(amount), AVG(amount), SUM(amount) >= 100 FROM input;
  wrapper<int32_t> amount{20, 40, 60};

  wrapper<bool> expected_qualifies{{true}, {true}};

  cudf::reduce_input inputs[]{amount};
  data_type outputs[]{output_types[0], output_types[1], output_types[2], data_type{type_id::BOOL8}};

  auto udf = sum_count_avg_udf("sum_update");

  udf.finalize = "fused_finalize";

  auto result = cudf::reduce(udf, inputs, state_types, outputs);

  ASSERT_EQ(result->num_columns(), std::size(outputs));
  expect_sum_count_avg(result->view().select({0, 1, 2}), 120, 3);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->get_column(std::size(output_types)), expected_qualifies);

  EXPECT_NE(result->get_column(0).view().head(), result->get_column(1).view().head());
  EXPECT_NE(result->get_column(0).view().null_mask(), result->get_column(1).view().null_mask());
  auto columns = result->release();
  auto sum     = std::move(columns[0]);
  columns.clear();
  result.reset();
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*sum, (wrapper<int64_t>{{120}, {true}}));
}

TEST_F(ReduceUdf, FilterPushDownReduction)
{
  wrapper<int32_t> values{10, -99, 20, -99, 30};
  wrapper<bool> keep{{true, false, true, true, true}, {true, true, true, false, true}};

  constexpr int64_t expected_sum   = 60;
  constexpr int64_t expected_count = 3;

  auto packed = cudf::detail::make_device_buffer(
    std::vector<cudf::bitmask_type>{0b10101}, cudf::get_default_stream(), mr());
  cudf::reduce_input inputs[]{values};

  auto udf = sum_count_avg_udf("nonnegative_sum_update");

  // Without a selection, negative input values trigger an error in nonnegative_sum_update.
  EXPECT_THROW(cudf::reduce(udf, inputs, state_types, output_types), cudf::evaluation_error);

  // A BOOL8 column supplies the selection; a null predicate excludes its row.
  cudf::reduce_input boolean_inputs[]{keep};
  auto boolean_udf   = sum_count_avg_udf("nonnegative_sum_update");
  boolean_udf.filter = "boolean_filter";

  auto result = cudf::reduce(boolean_udf, inputs, state_types, output_types, boolean_inputs);
  expect_sum_count_avg(*result, expected_sum, expected_count);

  // A packed mask has no column type; the filter reads its words through user_data.
  cudf::reduce_input mask_inputs[]{cudf::row_index{}, cudf::user_data{packed.data()}};
  auto mask_udf   = sum_count_avg_udf("nonnegative_sum_update");
  mask_udf.filter = "mask_filter";

  result = cudf::reduce(mask_udf, inputs, state_types, output_types, mask_inputs);
  expect_sum_count_avg(*result, expected_sum, expected_count);

  data_type raw_types[]{state_types[0]};
  cudf::reduce_udf raw{.fragments     = lto_fragments(),
                       .init          = "plain_sum_init",
                       .update        = "plain_sum_update",
                       .merge         = "plain_sum_merge",
                       .finalize      = "plain_sum_finalize",
                       .filter        = "raw_mask_filter",
                       .is_null_aware = cudf::null_aware::NO};
  result = cudf::reduce(raw, inputs, raw_types, raw_types, mask_inputs);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->get_column(0), (wrapper<int64_t>{expected_sum}));
}

TEST_F(ReduceUdf, ErrorHandling)
{
  struct error_case {
    std::string_view cudf::reduce_udf::* callback;
    std::string_view symbol;
    cudf::errc expected_error;
  };

  error_case cases[]{
    {&cudf::reduce_udf::init, "error_init", cudf::errc::ARITHMETIC_OVERFLOW},
    {&cudf::reduce_udf::filter, "error_filter", cudf::errc::ARITHMETIC_OVERFLOW},
    {&cudf::reduce_udf::update, "nonnegative_sum_update", cudf::errc::ARITHMETIC_OVERFLOW},
    {&cudf::reduce_udf::merge, "error_merge", cudf::errc::DIVISION_BY_ZERO},
    {&cudf::reduce_udf::finalize, "error_finalize", cudf::errc::DIVISION_BY_ZERO}};

  std::vector<int32_t> values(100'003, -1);  // Large enough to invoke merge callbacks.
  wrapper<int32_t> input(values.begin(), values.end());

  cudf::reduce_input inputs[]{input};

  for (auto& test : cases) {
    SCOPED_TRACE(test.symbol);
    auto udf           = sum_count_avg_udf("sum_update");
    udf.*test.callback = test.symbol;
    try {
      cudf::reduce(udf, inputs, state_types, output_types);
      FAIL() << "Expected a callback error";
    } catch (cudf::evaluation_error const& error) {
      EXPECT_EQ(error.error_code(), test.expected_error);
      if (test.callback == &cudf::reduce_udf::filter ||
          test.callback == &cudf::reduce_udf::update) {
        EXPECT_EQ(error.row_index(), 0);
      } else {
        EXPECT_FALSE(error.row_index().has_value());
      }
    }
  }

  auto udf     = sum_count_avg_udf("nonnegative_sum_update");
  udf.finalize = "error_finalize";
  for (int32_t rows : {257, 100'003}) {
    for (int32_t failing_row : {1, rows - 1}) {
      SCOPED_TRACE(rows);
      SCOPED_TRACE(failing_row);
      values.assign(rows, 1);
      values[failing_row] = -1;
      wrapper<int32_t> input(values.begin(), values.end());
      cudf::reduce_input inputs[]{input};
      try {
        cudf::reduce(udf, inputs, state_types, output_types);
        FAIL() << "Errors from every thread must survive block and grid reductions";
      } catch (cudf::evaluation_error const& error) {
        EXPECT_EQ(error.error_code(), cudf::errc::ARITHMETIC_OVERFLOW);
        EXPECT_EQ(error.row_index(), failing_row);
      }
    }
  }
}

TEST_F(ReduceUdf, Assertions)
{
  wrapper<int32_t> values{1, 2, 3};
  wrapper<int32_t> shorter{1, 2};

  cudf::reduce_input inputs[]{values};
  cudf::reduce_input mismatched[]{values, shorter};
  wrapper<bool> shorter_mask{true, false};
  cudf::reduce_input shorter_filter[]{shorter_mask};
  auto udf = sum_count_avg_udf("sum_update");

  // Input columns must have matching row counts.
  EXPECT_THROW(cudf::reduce(udf, mismatched, state_types, output_types), std::invalid_argument);
  // A misspelled callback symbol fails to link.
  EXPECT_THROW(cudf::reduce(sum_count_avg_udf("missing_update"), inputs, state_types, output_types),
               std::exception);
  // Supplying filter inputs requires an explicit predicate, even when lengths match.
  EXPECT_THROW(cudf::reduce(udf, inputs, state_types, output_types, inputs), std::invalid_argument);
  auto filtered   = udf;
  filtered.filter = "boolean_filter";
  EXPECT_THROW(cudf::reduce(filtered, inputs, state_types, output_types, shorter_filter),
               std::invalid_argument);
  cudf::reduce_input segment_inputs[]{values, cudf::segment_index{}};
  EXPECT_THROW(cudf::reduce(udf, segment_inputs, state_types, output_types), std::invalid_argument);
  auto segmented   = sum_count_avg_udf("filtered_product_update");
  segmented.update = "sum_update";
  EXPECT_THROW(
    cudf::segmented_reduce(segmented, inputs, {}, state_types, output_types, std::nullopt),
    std::invalid_argument);
  auto offsets =
    cudf::detail::make_device_buffer(std::vector<int32_t>{0, 3}, cudf::get_default_stream(), mr());
  EXPECT_THROW(cudf::segmented_reduce(segmented, inputs, offsets, state_types, output_types, -1),
               std::invalid_argument);
}

TEST_F(ReduceUdf, UnsupportedTypes)
{
  wrapper<int32_t> values{1, 2, 3};
  cudf::reduce_input inputs[]{values};
  // Inputs must be fixed-width, dictionary or string columns.
  cudf::test::lists_column_wrapper<int32_t> lists{{1, 2}, {3}};
  cudf::reduce_input list_inputs[]{lists};
  EXPECT_THROW(
    cudf::reduce(sum_count_avg_udf("sum_update"), list_inputs, state_types, output_types),
    std::invalid_argument);

  for (auto type : {type_id::EMPTY, type_id::DICTIONARY32, type_id::LIST, type_id::STRUCT}) {
    SCOPED_TRACE(static_cast<int32_t>(type));
    data_type unsupported[]{data_type{type}};
    auto udf = sum_count_avg_udf("sum_update");

    // Scalar reductions reject state types other than fixed-width types and strings.
    EXPECT_THROW(cudf::reduce(udf, inputs, unsupported, output_types), std::invalid_argument);

    // Scalar reductions apply the same restriction to output types.
    EXPECT_THROW(cudf::reduce(udf, inputs, state_types, unsupported), std::invalid_argument);
    auto segmented = sum_count_avg_udf("filtered_product_update");
    auto offsets   = cudf::detail::make_device_buffer(
      std::vector<int32_t>{0, 3}, cudf::get_default_stream(), mr());
    EXPECT_THROW(
      cudf::segmented_reduce(segmented, inputs, offsets, unsupported, output_types, std::nullopt),
      std::invalid_argument);
    EXPECT_THROW(
      cudf::segmented_reduce(segmented, inputs, offsets, state_types, unsupported, std::nullopt),
      std::invalid_argument);
  }
}

TEST_F(ReduceUdf, MultiInput)
{
  // SELECT SUM((amount - discount) * rate), COUNT(...), AVG(...) FROM input;
  wrapper<int32_t> amount{20, 50, 100};
  wrapper<int32_t> discount{{5, 20, 50}, {true, false, true}};
  wrapper<int32_t> rate{3};

  cudf::reduce_input inputs[]{amount, discount, cudf::scalar_column_view{rate}};

  auto udf = sum_count_avg_udf("discount_update");

  auto result = cudf::reduce(udf, inputs, state_types, output_types);

  expect_sum_count_avg(*result, 195, 2);
}

TEST_F(ReduceUdf, DictionaryInput)
{
  wrapper<int32_t> values{{10, 99, 10, 20, -5}, {true, false, true, true, true}};

  auto dictionary = cudf::dictionary::encode(values);

  cudf::reduce_input inputs[]{dictionary->view()};

  auto udf = sum_count_avg_udf("sum_update");

  auto result = cudf::reduce(udf, inputs, state_types, output_types);

  expect_sum_count_avg(*result, 35, 4);

  cudf::reduce_input sliced_inputs[]{cudf::slice(dictionary->view(), {1, 5}).front()};
  expect_sum_count_avg(*cudf::reduce(udf, sliced_inputs, state_types, output_types), 25, 3);

  wrapper<int32_t> empty{};
  wrapper<int32_t> all_null{{1, 2}, {false, false}};
  for (cudf::column_view input : {cudf::column_view{empty}, cudf::column_view{all_null}}) {
    auto encoded = cudf::dictionary::encode(input);
    cudf::reduce_input empty_inputs[]{encoded->view()};
    expect_sum_count_avg(*cudf::reduce(udf, empty_inputs, state_types, output_types), 0, 0);
  }

  auto childless = cudf::make_empty_column(type_id::DICTIONARY32);
  wrapper<int32_t> keys{1};
  cudf::column_view indices_only{
    data_type{type_id::DICTIONARY32}, 0, nullptr, nullptr, 0, 0, {empty}};
  auto filtered   = udf;
  filtered.filter = "boolean_filter";
  cudf::reduce_input scalar_inputs[]{cudf::scalar_column_view{keys}};
  for (auto invalid : {childless->view(), indices_only}) {
    cudf::reduce_input invalid_inputs[]{invalid};
    EXPECT_THROW(cudf::reduce(udf, invalid_inputs, state_types, output_types),
                 std::invalid_argument);
    EXPECT_THROW(cudf::reduce(filtered, scalar_inputs, state_types, output_types, invalid_inputs),
                 std::invalid_argument);
  }
}

TEST_F(ReduceUdf, StringReduction)
{
  // SELECT SUM(OCTET_LENGTH(value)), COUNT(value), AVG(OCTET_LENGTH(value)) FROM input;
  cudf::test::strings_column_wrapper strings{{"", "abc", "ignored", "GPU", "\xc3\xa9"},
                                             {true, true, false, true, true}};

  auto dictionary = cudf::dictionary::encode(strings);
  auto udf        = sum_count_avg_udf("string_length_update");

  for (auto input : {cudf::column_view{strings}, dictionary->view()}) {
    cudf::reduce_input inputs[]{input};

    auto result = cudf::reduce(udf, inputs, state_types, output_types);

    expect_sum_count_avg(*result, 8, 4);
  }
}

TEST_F(ReduceUdf, StringStateAndOutput)
{
  // SELECT MAX(value), OCTET_LENGTH(MAX(value)) FROM input;
  std::vector<std::string> large_values(100'003, "abc");
  large_values.back() = "zebra";

  struct test_case {
    std::vector<std::string> values;
    std::vector<bool> valid;
    std::string expected_max;
    bool expected_valid;
  };

  test_case cases[]{{{"a", "\xc3\xa9", "", "ignored"}, {true, true, true, false}, "\xc3\xa9", true},
                    {{""}, {true}, "", true},
                    {{"ignored"}, {false}, "", false},
                    {{}, {}, "", false},
                    {std::move(large_values), std::vector<bool>(100'003, true), "zebra", true}};

  data_type states[]{data_type{type_id::STRING}};
  data_type outputs[]{states[0], data_type{type_id::INT32}};

  for (auto nulls : {cudf::null_aware::YES, cudf::null_aware::NO}) {
    SCOPED_TRACE(nulls == cudf::null_aware::YES ? "optional" : "value-only");
    bool na = nulls == cudf::null_aware::NO;
    cudf::reduce_udf udf{.fragments     = lto_fragments(),
                         .init          = na ? "raw_string_max_init" : "string_max_init",
                         .update        = na ? "raw_string_max_update" : "string_max_update",
                         .merge         = na ? "raw_string_max_merge" : "string_max_merge",
                         .finalize      = na ? "raw_string_max_finalize" : "string_max_finalize",
                         .is_null_aware = nulls};

    for (auto& test : cases) {
      SCOPED_TRACE(test.values.size());
      auto input = cudf::test::strings_column_wrapper(
                     test.values.begin(), test.values.end(), test.valid.begin())
                     .release();
      auto valid           = test.expected_valid || nulls == cudf::null_aware::NO;
      auto expected_max    = na ? cudf::test::strings_column_wrapper{test.expected_max}
                                : cudf::test::strings_column_wrapper({test.expected_max}, {valid});
      auto length          = static_cast<int32_t>(test.expected_max.size());
      auto expected_length = na ? wrapper<int32_t>{length} : wrapper<int32_t>{{length}, {valid}};
      cudf::reduce_input inputs[]{input->view()};

      auto stream = cudf::test::get_default_stream();
      auto result = cudf::reduce(udf, inputs, states, outputs, {}, stream);
      ASSERT_EQ(result->num_columns(), std::size(outputs));
      if (!test.expected_max.empty()) {
        EXPECT_NE(result->get_column(0).view().head(), input->view().head());
      }
      stream.sync();
      input.reset();  // The result must own its characters after the input is destroyed.
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->get_column(0), expected_max);
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->get_column(1), expected_length);
    }
  }
}

TEST_F(ReduceUdf, UserDataInput)
{
  wrapper<int32_t> values{2, 4, 6};
  auto weights = cudf::detail::make_device_buffer(
    std::vector<int64_t>{3, 10, 20, 30}, cudf::get_default_stream(), mr());

  cudf::reduce_input inputs[]{cudf::row_index{}, values, cudf::user_data{weights.data()}};

  auto udf = sum_count_avg_udf("user_data_update");

  auto result = cudf::reduce(udf, inputs, state_types, output_types);
  expect_sum_count_avg(*result, 96, 3);

  auto mask = cudf::detail::make_device_buffer(
    std::vector<cudf::bitmask_type>{0b101}, cudf::get_default_stream(), mr());
  cudf::reduce_input filter_inputs[]{cudf::row_index{}, cudf::user_data{mask.data()}};
  auto filtered   = udf;
  filtered.filter = "mask_filter";
  result          = cudf::reduce(filtered, inputs, state_types, output_types, filter_inputs);
  expect_sum_count_avg(*result, 64, 2);
}

TEST_F(ReduceUdf, ConditionalUpdatesAcrossInputSizes)
{
  // Large inputs require merging partial aggregates.
  constexpr int32_t large_rows = 100'003;
  std::vector<int32_t> prices(large_rows, 10);
  std::vector<int32_t> quantities(large_rows, 2);
  std::vector<bool> enabled(large_rows, true);
  enabled.back() = false;

  struct test_case {
    wrapper<int32_t> price;
    wrapper<int32_t> quantity;
    wrapper<bool> active;
    int64_t expected_sum;
    int64_t expected_count;
  };
  test_case cases[]{
    {{10, 20, 30, 40, 50}, {2, 0, 3, -1, 2}, {true, true, false, true, true}, 120, 2},
    {{}, {}, {}, 0, 0},
    {{{10, 10, 10}, {false, false, false}}, {2, 2, 2}, {true, true, true}, 0, 0},
    {wrapper<int32_t>(prices.begin(), prices.end()),
     wrapper<int32_t>(quantities.begin(), quantities.end()),
     wrapper<bool>(enabled.begin(), enabled.end()),
     int64_t{20} * (large_rows - 1),
     large_rows - 1}};

  auto udf = sum_count_avg_udf("filtered_product_update");
  for (auto& test : cases) {
    SCOPED_TRACE(cudf::column_view{test.price}.size());
    cudf::reduce_input inputs[]{test.price, test.quantity, test.active};
    auto result = cudf::reduce(udf, inputs, state_types, output_types);
    expect_sum_count_avg(*result, test.expected_sum, test.expected_count);
  }
}

TEST_F(ReduceUdf, SegmentBoundaries)
{
  wrapper<int32_t> values{1, 2, 3, 4};
  cudf::reduce_input const inputs[]{values};
  auto udf = sum_count_avg_udf("sum_update");
  struct boundary_case {
    std::vector<int32_t> offsets;
    int64_t sum;
    int64_t count;
  };
  boundary_case const cases[]{{{0}, 0, 0}, {{1, 1}, 0, 0}, {{1, 3}, 5, 2}};
  for (auto const& test : cases) {
    SCOPED_TRACE(test.offsets.size());
    auto offsets = cudf::detail::make_device_buffer(test.offsets, cudf::get_default_stream(), mr());
    auto result =
      cudf::segmented_reduce(udf, inputs, offsets, state_types, output_types, std::nullopt);
    ASSERT_EQ(result->num_rows(), test.offsets.size() - 1);
    if (test.offsets.size() == 1) {
      ASSERT_EQ(result->num_columns(), std::size(output_types));
      for (cudf::size_type col = 0; col < result->num_columns(); ++col) {
        EXPECT_EQ(result->get_column(col).size(), 0);
        EXPECT_EQ(result->get_column(col).type(), output_types[col]);
      }
    } else {
      expect_sum_count_avg(*result, test.sum, test.count);
    }
  }

  cudf::reduce_udf index_sum{.fragments = lto_fragments(),
                             .init      = "plain_sum_init",
                             .update    = "plain_sum_update",
                             .merge     = "plain_sum_merge",
                             .finalize  = "plain_sum_finalize"};
  cudf::reduce_input segment_inputs[]{cudf::segment_index{}};
  data_type index_types[]{data_type{type_id::INT64}};
  auto index_offsets = cudf::detail::make_device_buffer(
    std::vector<int32_t>{0, 0, 1, 3, 6}, cudf::get_default_stream(), mr());
  for (auto hint : {std::optional<cudf::size_type>{}, {3}}) {
    auto result = cudf::segmented_reduce(
      index_sum, segment_inputs, index_offsets, index_types, index_types, hint);
    ASSERT_EQ(result->num_columns(), 1);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->get_column(0), (wrapper<int64_t>{0, 1, 4, 9}));
  }
}

TEST_F(ReduceUdf, SegmentedFilter)
{
  wrapper<int32_t> values{10, -99, 20, 30, -99, 40};
  constexpr int64_t expected_sums[]{0, 0, 20, 40};
  constexpr int64_t expected_counts[]{0, 0, 1, 1};
  auto packed = cudf::detail::make_device_buffer(
    std::vector<cudf::bitmask_type>{0b100101}, cudf::get_default_stream(), mr());
  auto offsets = cudf::detail::make_device_buffer(
    std::vector<int32_t>{0, 0, 2, 4, 6}, cudf::get_default_stream(), mr());
  cudf::reduce_input const inputs[]{values};
  cudf::reduce_input const filter_inputs[]{
    cudf::row_index{}, cudf::user_data{packed.data()}, cudf::segment_index{}};
  auto udf   = sum_count_avg_udf("nonnegative_sum_update");
  udf.filter = "segment_mask_filter";
  for (auto hint : {std::optional<cudf::size_type>{}, {2}}) {
    auto result =
      cudf::segmented_reduce(udf, inputs, offsets, state_types, output_types, hint, filter_inputs);
    expect_sum_count_avg(*result, expected_sums, expected_counts);
  }
}

TEST_F(ReduceUdf, SegmentedErrorHandling)
{
  auto udf = sum_count_avg_udf("checked_segment_update");
  for (int32_t rows : {3, 100'003}) {
    SCOPED_TRACE(rows);
    std::vector<int32_t> values(rows, 1);
    values.back() = -1;
    wrapper<int32_t> input(values.begin(), values.end());
    cudf::reduce_input const inputs[]{input, cudf::segment_index{}};
    auto offsets = cudf::detail::make_device_buffer(
      std::vector<int32_t>{0, 0, 1, rows}, cudf::get_default_stream(), mr());
    // Exercise unknown lengths, the small-group path, and a split long segment.
    for (auto hint : {std::optional<cudf::size_type>{}, {rows - 1}}) {
      SCOPED_TRACE(hint.value_or(-1));
      try {
        auto result = cudf::segmented_reduce(udf, inputs, offsets, state_types, output_types, hint);
        FAIL() << "A failure in the third segment must propagate across reduction phases";
      } catch (cudf::evaluation_error const& error) {
        EXPECT_EQ(error.error_code(), cudf::errc::ARITHMETIC_OVERFLOW);
        EXPECT_EQ(error.row_index(), rows - 1);
      }
    }
  }
}

TEST_F(ReduceUdf, SegmentedStringStateAndOutput)
{
  // Include empty, null, UTF-8, and empty-string groups, then a group requiring partial merges.
  constexpr char const* expected_max[]{"", "b", "\xc3\xa9", "", "z"};
  constexpr bool expected_valid[]{false, true, true, true, true};
  constexpr int32_t expected_lengths[]{0, 1, 2, 0, 1};
  data_type const states[]{data_type{type_id::STRING}};
  data_type const outputs[]{states[0], data_type{type_id::INT32}};
  cudf::reduce_udf const udf{.fragments     = lto_fragments(),
                             .init          = "string_max_init",
                             .update        = "string_max_update",
                             .merge         = "string_max_merge",
                             .finalize      = "string_max_finalize",
                             .is_null_aware = cudf::null_aware::YES};

  auto empty_offsets =
    cudf::detail::make_device_buffer(std::vector<int32_t>{0}, cudf::get_default_stream(), mr());
  auto empty = cudf::segmented_reduce(udf, {}, empty_offsets, states, outputs, 0);
  ASSERT_EQ(empty->num_columns(), std::size(outputs));
  EXPECT_EQ(empty->num_rows(), 0);
  for (cudf::size_type col = 0; col < empty->num_columns(); ++col) {
    EXPECT_EQ(empty->get_column(col).size(), 0);
    EXPECT_EQ(empty->get_column(col).type(), outputs[col]);
  }

  for (int32_t last_segment_size : {1, 100'000}) {
    SCOPED_TRACE(last_segment_size);
    std::vector<int32_t> const boundaries{0, 0, 2, 4, 5, 5 + last_segment_size};
    std::vector<std::string> values(boundaries.back(), "a");
    std::vector<bool> valid(values.size(), true);
    values[0]     = "b";
    values[1]     = "aa";
    values[2]     = "ignored";
    valid[2]      = false;
    values[3]     = "\xc3\xa9";
    values[4]     = "";
    values.back() = "z";
    cudf::test::strings_column_wrapper input(values.begin(), values.end(), valid.begin());
    cudf::reduce_input const inputs[]{input};
    auto offsets = cudf::detail::make_device_buffer(boundaries, cudf::get_default_stream(), mr());

    for (auto hint : {std::optional<cudf::size_type>{}, {std::max(2, last_segment_size)}}) {
      SCOPED_TRACE(hint.value_or(-1));
      auto result = cudf::segmented_reduce(udf, inputs, offsets, states, outputs, hint);
      ASSERT_EQ(result->num_columns(), std::size(outputs));
      cudf::test::strings_column_wrapper expected(
        std::begin(expected_max), std::end(expected_max), std::begin(expected_valid));
      wrapper<int32_t> lengths(
        std::begin(expected_lengths), std::end(expected_lengths), std::begin(expected_valid));
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->get_column(0), expected);
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->get_column(1), lengths);

      cudf::reduce_udf raw{.fragments = lto_fragments(),
                           .init      = "raw_string_max_init",
                           .update    = "raw_string_max_update",
                           .merge     = "raw_string_max_merge",
                           .finalize  = "raw_string_max_finalize"};
      result = cudf::segmented_reduce(raw, inputs, offsets, states, outputs, hint);
      ASSERT_EQ(result->num_columns(), std::size(outputs));
      cudf::test::strings_column_wrapper expected_raw(std::begin(expected_max),
                                                      std::end(expected_max));
      wrapper<int32_t> raw_lengths(std::begin(expected_lengths), std::end(expected_lengths));
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->get_column(0), expected_raw);
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->get_column(1), raw_lengths);
    }
  }
}

TEST_F(ReduceUdf, SmallSegmented)
{
  std::vector<int32_t> many_boundaries{0};
  for (int32_t segment = 0; segment < 65; ++segment) {
    many_boundaries.push_back(many_boundaries.back() + segment % 3);
  }
  for (auto const& boundaries : {std::vector<int32_t>{0, 0, 1, 3, 6, 11, 44}, many_boundaries}) {
    std::vector<int32_t> values(boundaries.back(), 2);
    std::vector<int64_t> expected_sums, expected_counts;
    for (size_t segment = 0; segment + 1 < boundaries.size(); ++segment) {
      auto count = boundaries[segment + 1] - boundaries[segment];
      expected_sums.push_back(2 * count);
      expected_counts.push_back(count);
    }
    wrapper<int32_t> input(values.begin(), values.end());
    cudf::reduce_input const inputs[]{input};
    auto offsets = cudf::detail::make_device_buffer(boundaries, cudf::get_default_stream(), mr());
    auto udf     = sum_count_avg_udf("sum_update");
    for (auto hint : {std::optional<cudf::size_type>{}, {33}}) {
      auto result = cudf::segmented_reduce(udf, inputs, offsets, state_types, output_types, hint);
      expect_sum_count_avg(*result, expected_sums, expected_counts);
    }
  }
}

TEST_F(ReduceUdf, LargeSegmented)
{
  std::vector<int32_t> boundaries{0, 3, 100'003, 100'003, 250'003};
  std::vector<int32_t> values(boundaries.back(), 1);

  constexpr int64_t expected_sums[]{3, 100'000, 0, 150'000};
  constexpr int64_t expected_counts[]{3, 100'000, 0, 150'000};

  wrapper<int32_t> input(values.begin(), values.end());

  cudf::reduce_input const inputs[]{input};
  auto offsets = cudf::detail::make_device_buffer(boundaries, cudf::get_default_stream(), mr());

  auto udf = sum_count_avg_udf("sum_update");
  for (auto hint : {std::optional<cudf::size_type>{}, {150'000}}) {
    auto result = cudf::segmented_reduce(udf, inputs, offsets, state_types, output_types, hint);
    expect_sum_count_avg(*result, expected_sums, expected_counts);
  }
}

TEST_F(ReduceUdf, SegmentedTpchQ6Sales)
{
  // Apply the same query to each group, including an empty group and a fully filtered group.
  wrapper<int32_t> price{{10, 20, 30, 40, 50, 60}, {true, false, true, true, true, true}};
  wrapper<int32_t> quantity{{2, 1, 0, 2, -1, 3}, {true, true, true, true, false, true}};
  wrapper<bool> active{{true, true, true, true, true, true}, {true, true, true, false, true, true}};
  std::vector<int32_t> const boundaries{0, 0, 2, 4, 6};
  constexpr int64_t expected_sums[]{0, 20, 0, 180};
  constexpr int64_t expected_counts[]{0, 1, 0, 1};

  cudf::reduce_input const inputs[]{price, quantity, active};

  auto offsets = cudf::detail::make_device_buffer(boundaries, cudf::get_default_stream(), mr());

  for (auto hint : {std::optional<cudf::size_type>{}, {2}}) {
    auto result = cudf::segmented_reduce(sum_count_avg_udf("filtered_product_update"),
                                         inputs,
                                         offsets,
                                         state_types,
                                         output_types,
                                         hint);

    expect_sum_count_avg(*result, expected_sums, expected_counts);
  }
}
