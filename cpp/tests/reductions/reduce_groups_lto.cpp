/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/cudf_gtest.hpp>
#include <cudf_test/default_stream.hpp>
#include <cudf_test/table_utilities.hpp>

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/column/scalar_column_view.hpp>
#include <cudf/copying.hpp>
#include <cudf/detail/utilities/buffer_factories.hpp>
#include <cudf/dictionary/encode.hpp>
#include <cudf/reduction.hpp>
#include <cudf/sorting.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/udf.hpp>
#include <cudf/utilities/error.hpp>

#include <rmm/cuda_device.hpp>

#include <cuda/stream>
#include <cuda_runtime_api.h>

#include <cudf_reduce_test_embed.hpp>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

namespace {

template <typename T>
using wrapper = cudf::test::fixed_width_column_wrapper<T>;
using cudf::data_type;
using cudf::size_type;
using cudf::type_id;

data_type const state_types[]{data_type{type_id::INT64}, data_type{type_id::INT64}};
data_type const output_types[]{state_types[0], state_types[1], data_type{type_id::FLOAT64}};

cudf::lto_fragments lto_fragments()
{
  static cudf::lto_fragment const fragments[]{
    {cudf::lto_binary_type::FATBIN, cudf_reduce_test_embed::get(cudf_reduce_test_embed::fragment)}};

  return fragments;
}

cudf::reduce_udf sum_count_avg(std::string_view update = "sum_update")
{
  return {.fragments     = lto_fragments(),
          .init          = "sum_count_avg_init",
          .update        = update,
          .merge         = "sum_count_avg_merge",
          .finalize      = "sum_count_avg_finalize",
          .is_null_aware = cudf::null_aware::YES};
}

}  // namespace

struct KeyedReduceUdf : cudf::test::BaseFixture {
  void SetUp() override { CUDF_CUDA_TRY(cudaSetDevice(rmm::get_current_cuda_device().value())); }

  cuda::stream_ref stream() const { return cudf::test::get_default_stream(); }

  using group_result = std::pair<std::unique_ptr<cudf::table>, std::unique_ptr<cudf::table>>;

  group_result reduce(cudf::reduce_udf const& udf,
                      std::span<cudf::reduce_input const> inputs,
                      cudf::column_view keys,
                      size_type num_groups,
                      std::span<cudf::reduce_input const> filter_inputs = {},
                      std::span<data_type const> states                 = state_types,
                      std::span<data_type const> outputs                = output_types)
  {
    __int128_t const min_keys[]{0};
    __int128_t const max_keys[]{std::max(0, num_groups - 1)};

    return cudf::reduce_groups(udf,
                               inputs,
                               cudf::table_view{{keys}},
                               min_keys,
                               max_keys,
                               states,
                               outputs,
                               filter_inputs,
                               stream(),
                               mr());
  }

  // Expected keys and values are listed in ascending key order.
  void expect_result(group_result const& actual,
                     cudf::table_view expected_keys,
                     cudf::table_view expected_values)
  {
    auto const& [keys, values] = actual;
    ASSERT_EQ(keys->num_rows(), values->num_rows());

    auto order = cudf::sorted_order(*keys, {}, {}, stream(), mr());
    auto sorted_keys =
      cudf::gather(*keys, order->view(), cudf::out_of_bounds_policy::DONT_CHECK, stream(), mr());
    auto sorted_values =
      cudf::gather(*values, order->view(), cudf::out_of_bounds_policy::DONT_CHECK, stream(), mr());

    CUDF_TEST_EXPECT_TABLES_EQUAL(expected_keys, *sorted_keys);
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(expected_values, *sorted_values);
  }
};

// Four groups fit in thread-local states. Eight groups use tile partitioning.
TEST_F(KeyedReduceUdf, SumCountAndAverageThreadLocal)
{
  wrapper<size_type> keys{0, 1, 2, 3, 0, 1, 2, 3};
  wrapper<int32_t> values{1, 2, 3, 4, 3, 6, 9, 12};
  cudf::reduce_input const inputs[]{values};

  auto result = reduce(sum_count_avg(), inputs, keys, 4);

  wrapper<size_type> expected_keys{0, 1, 2, 3};
  wrapper<int64_t> sums{4, 8, 12, 16};
  wrapper<int64_t> counts{2, 2, 2, 2};
  wrapper<double> averages{2, 4, 6, 8};

  expect_result(
    result, cudf::table_view{{expected_keys}}, cudf::table_view{{sums, counts, averages}});
}

TEST_F(KeyedReduceUdf, SumCountAndAverageTilePartitioned)
{
  wrapper<size_type> keys{0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7};
  wrapper<int32_t> values{1, 2, 3, 4, 5, 6, 7, 8, 3, 6, 9, 12, 15, 18, 21, 24};
  cudf::reduce_input const inputs[]{values};

  auto result = reduce(sum_count_avg(), inputs, keys, 8);

  wrapper<size_type> expected_keys{0, 1, 2, 3, 4, 5, 6, 7};
  wrapper<int64_t> sums{4, 8, 12, 16, 20, 24, 28, 32};
  wrapper<int64_t> counts{2, 2, 2, 2, 2, 2, 2, 2};
  wrapper<double> averages{2, 4, 6, 8, 10, 12, 14, 16};

  expect_result(
    result, cudf::table_view{{expected_keys}}, cudf::table_view{{sums, counts, averages}});
}

TEST_F(KeyedReduceUdf, BroadcastScalar)
{
  wrapper<size_type> keys{1, 0, 1, 1};
  wrapper<int32_t> scalar{7};
  cudf::reduce_input const inputs[]{cudf::scalar_column_view{scalar}};

  auto result = reduce(sum_count_avg(), inputs, keys, 2);

  wrapper<size_type> expected_keys{0, 1};
  wrapper<int64_t> sums{7, 21};
  wrapper<int64_t> counts{1, 3};
  wrapper<double> averages{7, 7};

  expect_result(
    result, cudf::table_view{{expected_keys}}, cudf::table_view{{sums, counts, averages}});
}

TEST_F(KeyedReduceUdf, ValueOnlySumSkipsNulls)
{
  wrapper<size_type> keys{1, 0, 1, 0};
  wrapper<int32_t> values{{4, 99, 9, 88}, {true, false, true, false}};
  cudf::reduce_input const inputs[]{values};

  data_type const sum_type[]{data_type{type_id::INT64}};
  cudf::reduce_udf const udf{.fragments = lto_fragments(),
                             .init      = "plain_sum_init",
                             .update    = "plain_sum_update",
                             .merge     = "plain_sum_merge",
                             .finalize  = "plain_sum_finalize"};

  auto result = reduce(udf, inputs, keys, 2, {}, sum_type, sum_type);

  // Key 0 contains only nulls and returns the sum identity.
  wrapper<size_type> expected_keys{0, 1};
  wrapper<int64_t> sums{0, 13};

  expect_result(result, cudf::table_view{{expected_keys}}, cudf::table_view{{sums}});
  ASSERT_EQ(result.second->num_columns(), 1);
  EXPECT_FALSE(result.second->get_column(0).nullable());
}

TEST_F(KeyedReduceUdf, EmptyInput)
{
  wrapper<int32_t> values{};
  cudf::reduce_input const inputs[]{values};

  wrapper<size_type> keys{};

  auto result = reduce(sum_count_avg(), inputs, keys, 0);

  wrapper<int64_t> sums{}, counts{};
  wrapper<double> averages{};

  expect_result(result, cudf::table_view{{keys}}, cudf::table_view{{sums, counts, averages}});
}

TEST_F(KeyedReduceUdf, FilteredAndNullRows)
{
  wrapper<int32_t> values{{10, -1, 20, -1, 123, 40}, {true, true, true, true, false, true}};
  wrapper<size_type> keys{0, 1, 0, 1, 0, 2};

  // Keep original rows 0, 2, 4, and 5. Row 4 is null.
  auto mask =
    cudf::detail::make_device_buffer(std::vector<cudf::bitmask_type>{0b11'0101}, stream(), mr());

  cudf::reduce_input const inputs[]{values};
  cudf::reduce_input const filters[]{cudf::row_index{}, cudf::user_data{mask.data()}};

  auto udf   = sum_count_avg("nonnegative_sum_update");
  udf.filter = "mask_filter";

  auto result = reduce(udf, inputs, keys, 3, filters);

  // Key 1 has no selected rows, so its sum and mean are null.
  wrapper<size_type> expected_keys{0, 1, 2};
  wrapper<int64_t> sums{{30, 0, 40}, {true, false, true}};
  wrapper<int64_t> counts{2, 0, 1};
  wrapper<double> averages{{15, 0, 40}, {true, false, true}};

  expect_result(
    result, cudf::table_view{{expected_keys}}, cudf::table_view{{sums, counts, averages}});
}

TEST_F(KeyedReduceUdf, FallbackForLargeKeyRange)
{
  // 257 groups exceed the tiled limit. Key 0 has 4097 rows, and every other key has one.
  constexpr size_type groups        = 257;
  constexpr size_type key_zero_rows = 4097;
  std::vector<size_type> key_values(groups);
  std::iota(key_values.begin(), key_values.end(), 0);
  key_values.resize(groups + key_zero_rows - 1, 0);
  wrapper<size_type> keys(key_values.begin(), key_values.end());
  wrapper<int32_t> values(key_values.begin(), key_values.end());
  cudf::reduce_input const inputs[]{values};

  // Every value equals its key. Only key 0 has multiple rows, so sums and means equal the keys.
  std::vector<int64_t> counts(groups, 1);
  counts[0] = key_zero_rows;
  std::vector<int64_t> sums(groups);
  std::iota(sums.begin(), sums.end(), 0);

  auto result = reduce(sum_count_avg(), inputs, keys, groups);

  wrapper<size_type> expected_keys(sums.begin(), sums.end());
  wrapper<int64_t> expected_sums(sums.begin(), sums.end());
  wrapper<int64_t> expected_counts(counts.begin(), counts.end());
  wrapper<double> expected_averages(sums.begin(), sums.end());

  expect_result(result,
                cudf::table_view{{expected_keys}},
                cudf::table_view{{expected_sums, expected_counts, expected_averages}});
}

TEST_F(KeyedReduceUdf, CallbackErrorCodesAndRowNumbers)
{
  constexpr size_type rows = 4097;
  // Only the last input row fails the update. Its key differs from every other row's key.
  std::vector<size_type> key_values(rows, 1);
  key_values.back() = 0;
  wrapper<size_type> keys(key_values.begin(), key_values.end());

  std::vector<int32_t> values(rows, 1);
  values.back() = -1;
  wrapper<int32_t> input(values.begin(), values.end());
  cudf::reduce_input const inputs[]{input};

  struct error_case {
    std::string_view cudf::reduce_udf::* callback;
    std::string_view symbol;
    cudf::errc code;
    std::optional<size_type> row;
  };

  error_case const cases[]{
    {&cudf::reduce_udf::init, "error_init", cudf::errc::ARITHMETIC_OVERFLOW, std::nullopt},
    {&cudf::reduce_udf::filter, "error_filter", cudf::errc::ARITHMETIC_OVERFLOW, 0},
    {&cudf::reduce_udf::update,
     "nonnegative_sum_update",
     cudf::errc::ARITHMETIC_OVERFLOW,
     rows - 1},
    {&cudf::reduce_udf::merge, "error_merge", cudf::errc::DIVISION_BY_ZERO, std::nullopt},
    {&cudf::reduce_udf::finalize, "error_finalize", cudf::errc::DIVISION_BY_ZERO, std::nullopt}};

  for (auto const& test : cases) {
    SCOPED_TRACE(test.symbol);
    auto udf           = sum_count_avg();
    udf.*test.callback = test.symbol;

    try {
      reduce(udf, inputs, keys, 2);
      FAIL() << "Expected a callback error";
    } catch (cudf::evaluation_error const& error) {
      EXPECT_EQ(error.error_code(), test.code);
      EXPECT_EQ(error.row_index(), test.row);
    }
  }
}

TEST_F(KeyedReduceUdf, FallbackForWideState)
{
  constexpr size_type rows = 4097;
  std::vector<size_type> key_values(rows, 0);
  key_values.back() = 1;
  wrapper<size_type> keys(key_values.begin(), key_values.end());

  std::vector<int32_t> values(rows, 1);
  wrapper<int32_t> input(values.begin(), values.end());
  cudf::reduce_input const inputs[]{input};

  cudf::reduce_udf const udf{.fragments     = lto_fragments(),
                             .init          = "wide48_init",
                             .update        = "wide48_update",
                             .merge         = "wide48_merge",
                             .finalize      = "wide48_finalize",
                             .is_null_aware = cudf::null_aware::YES};
  std::vector<data_type> states(48, data_type{type_id::INT64});
  data_type const outputs[]{states[0]};

  auto result = reduce(udf, inputs, keys, 2, {}, states, outputs);

  // Each input 1 contributes the sum of the 48 state weights (1 through 48).
  constexpr int64_t weights = 48 * 49 / 2;
  wrapper<size_type> expected_keys{0, 1};
  wrapper<int64_t> sums{(rows - 1) * weights, weights};

  expect_result(result, cudf::table_view{{expected_keys}}, cudf::table_view{{sums}});
}

TEST_F(KeyedReduceUdf, MaxOfDictionaryStrings)
{
  cudf::test::strings_column_wrapper values{{"a", "z", "", "ignored"}, {true, true, true, false}};
  auto dictionary = cudf::dictionary::encode(values);
  cudf::reduce_input const inputs[]{dictionary->view()};

  // Key 0 has {"z", ""}, key 2 has {"a"}, and key 4 has {null}. Keys 1 and 3 are absent.
  wrapper<size_type> keys{2, 0, 0, 4};

  cudf::reduce_udf const udf{.fragments     = lto_fragments(),
                             .init          = "string_max_init",
                             .update        = "string_max_update",
                             .merge         = "string_max_merge",
                             .finalize      = "string_max_finalize",
                             .is_null_aware = cudf::null_aware::YES};
  data_type const states[]{data_type{type_id::STRING}};
  data_type const outputs[]{states[0], data_type{type_id::INT32}};

  auto result = reduce(udf, inputs, keys, 5, {}, states, outputs);

  wrapper<size_type> expected_keys{0, 2, 4};
  cudf::test::strings_column_wrapper maxima{{"z", "a", ""}, {true, true, false}};
  wrapper<int32_t> lengths{{1, 1, 0}, {true, true, false}};

  expect_result(result, cudf::table_view{{expected_keys}}, cudf::table_view{{maxima, lengths}});
}

TEST_F(KeyedReduceUdf, DenseKeyTuples)
{
  // All four combinations occur, with the input rows in reverse key order.
  constexpr auto maximum = std::numeric_limits<uint64_t>::max();
  wrapper<uint64_t> first{maximum, maximum, maximum - 1, maximum - 1};
  wrapper<bool> second{true, false, true, false};
  wrapper<int32_t> values{4, 3, 2, 1};

  __int128_t const min_keys[]{maximum - 1, 0};
  __int128_t const max_keys[]{maximum, 1};
  cudf::reduce_input const inputs[]{values};

  auto const stream = cudf::test::get_default_stream();
  auto result       = cudf::reduce_groups(sum_count_avg(),
                                    inputs,
                                    cudf::table_view{{first, second}},
                                    min_keys,
                                    max_keys,
                                    state_types,
                                    output_types,
                                          {},
                                    stream,
                                    mr());

  wrapper<uint64_t> expected_first{maximum - 1, maximum - 1, maximum, maximum};
  wrapper<bool> expected_second{false, true, false, true};
  wrapper<int64_t> sums{1, 2, 3, 4};
  wrapper<int64_t> counts{1, 1, 1, 1};
  wrapper<double> averages{1, 2, 3, 4};

  expect_result(result,
                cudf::table_view{{expected_first, expected_second}},
                cudf::table_view{{sums, counts, averages}});
}
