/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/cudf_gtest.hpp>
#include <cudf_test/default_stream.hpp>
#include <cudf_test/table_utilities.hpp>

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/column/scalar_column_view.hpp>
#include <cudf/detail/utilities/buffer_factories.hpp>
#include <cudf/dictionary/encode.hpp>
#include <cudf/reduction.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/udf.hpp>
#include <cudf/utilities/error.hpp>

#include <rmm/cuda_device.hpp>

#include <cuda/stream>
#include <cuda_runtime_api.h>

#include <cudf_reduce_test_embed.hpp>

#include <cstdint>
#include <iterator>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <string_view>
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

void expect_sum_count_avg(cudf::table_view result,
                          cudf::column_view sums,
                          cudf::column_view counts,
                          cudf::column_view averages)
{
  CUDF_TEST_EXPECT_TABLES_EQUIVALENT((cudf::table_view{{sums, counts, averages}}), result);
}

}  // namespace

struct SegmentedReduceUdf : cudf::test::BaseFixture {
  void SetUp() override { CUDF_CUDA_TRY(cudaSetDevice(rmm::get_current_cuda_device().value())); }

  cuda::stream_ref stream() const { return cudf::test::get_default_stream(); }

  std::unique_ptr<cudf::table> reduce(cudf::reduce_udf const& udf,
                                      std::span<cudf::reduce_input const> inputs,
                                      std::span<size_type const> offsets,
                                      std::span<size_type const> row_indices,
                                      std::span<cudf::reduce_input const> filter_inputs = {},
                                      std::span<data_type const> states         = state_types,
                                      std::span<data_type const> outputs        = output_types,
                                      std::optional<size_type> max_segment_size = std::nullopt)
  {
    auto device_offsets = cudf::detail::make_device_buffer(offsets, stream(), mr());
    auto device_rows    = cudf::detail::make_device_buffer(row_indices, stream(), mr());

    return cudf::segmented_reduce(udf,
                                  inputs,
                                  device_offsets,
                                  device_rows,
                                  states,
                                  outputs,
                                  filter_inputs,
                                  max_segment_size,
                                  stream(),
                                  mr());
  }
};

TEST_F(SegmentedReduceUdf, SumCountAndAverage)
{
  wrapper<int32_t> values{2, 4, 6, 10, 20};
  cudf::reduce_input const inputs[]{values};

  size_type const offsets[]{0, 3, 5};
  size_type const rows[]{0, 1, 2, 3, 4};

  auto result = reduce(sum_count_avg(), inputs, offsets, rows);

  expect_sum_count_avg(
    *result, wrapper<int64_t>{12, 30}, wrapper<int64_t>{3, 2}, wrapper<double>{4, 15});
}

TEST_F(SegmentedReduceUdf, BroadcastScalar)
{
  wrapper<int32_t> scalar{7};
  cudf::reduce_input const inputs[]{cudf::scalar_column_view{scalar}};

  size_type const offsets[]{0, 1, 4};
  size_type const rows[]{0, 1, 2, 3};

  auto result = reduce(sum_count_avg(), inputs, offsets, rows);

  expect_sum_count_avg(
    *result, wrapper<int64_t>{7, 21}, wrapper<int64_t>{1, 3}, wrapper<double>{7, 7});
}

TEST_F(SegmentedReduceUdf, ValueOnlySumSkipsNulls)
{
  wrapper<int32_t> values{{4, 99, 9, 88}, {true, false, false, false}};
  cudf::reduce_input const inputs[]{values};

  size_type const offsets[]{0, 2, 4};
  size_type const rows[]{0, 1, 2, 3};

  data_type const sum_type[]{data_type{type_id::INT64}};
  cudf::reduce_udf const udf{.fragments = lto_fragments(),
                             .init      = "plain_sum_init",
                             .update    = "plain_sum_update",
                             .merge     = "plain_sum_merge",
                             .finalize  = "plain_sum_finalize"};

  auto result = reduce(udf, inputs, offsets, rows, {}, sum_type, sum_type);

  // The second segment contains only nulls and returns the sum identity.
  CUDF_TEST_EXPECT_TABLES_EQUAL((cudf::table_view{{wrapper<int64_t>{4, 0}}}), *result);
}

TEST_F(SegmentedReduceUdf, EmptyInput)
{
  wrapper<int32_t> values{};
  cudf::reduce_input const inputs[]{values};

  size_type const offsets[]{0};

  auto result = reduce(sum_count_avg(), inputs, offsets, {});
  ASSERT_EQ(result->num_columns(), std::size(output_types));
  EXPECT_EQ(result->num_rows(), 0);
  for (size_type col = 0; col < result->num_columns(); ++col) {
    EXPECT_EQ(result->get_column(col).type(), output_types[col]);
  }
}

TEST_F(SegmentedReduceUdf, FilterUsesOriginalRows)
{
  wrapper<int32_t> values{{10, -1, 20, -1, 123, 40}, {true, true, true, true, false, true}};
  // Segments visit rows {2, 4, 0}, {1, 3}, and {5}.
  size_type const offsets[]{0, 3, 5, 6};
  size_type const row_indices[]{2, 4, 0, 1, 3, 5};

  // Keep original rows 0, 2, 4, and 5. Row 4 is null.
  auto mask =
    cudf::detail::make_device_buffer(std::vector<cudf::bitmask_type>{0b11'0101}, stream(), mr());

  cudf::reduce_input const inputs[]{values};
  cudf::reduce_input const filters[]{cudf::row_index{}, cudf::user_data{mask.data()}};

  auto udf   = sum_count_avg("nonnegative_sum_update");
  udf.filter = "mask_filter";

  auto result = reduce(udf, inputs, offsets, row_indices, filters);

  // The middle segment has no selected rows, so its sum and mean are null.
  expect_sum_count_avg(*result,
                       wrapper<int64_t>{{30, 0, 40}, {true, false, true}},
                       wrapper<int64_t>{2, 0, 1},
                       wrapper<double>{{15, 0, 40}, {true, false, true}});
}

TEST_F(SegmentedReduceUdf, ShortMediumAndLongSegments)
{
  // These lengths exercise the thread, warp, and chunked reduction paths.
  size_type const offsets[]{0, 1, 1 + 65, 1 + 65 + 4097};
  std::vector<size_type> row_indices(offsets[3]);
  std::iota(row_indices.begin(), row_indices.end(), 0);

  std::vector<int32_t> ones(row_indices.size(), 1);
  wrapper<int32_t> values(ones.begin(), ones.end());
  cudf::reduce_input const inputs[]{values};

  auto result = reduce(sum_count_avg(), inputs, offsets, row_indices);

  wrapper<int64_t> lengths{1, 65, 4097};
  expect_sum_count_avg(*result, lengths, lengths, wrapper<double>{1, 1, 1});
}

TEST_F(SegmentedReduceUdf, CallbackErrorCodesAndRowNumbers)
{
  constexpr size_type rows = 4097;
  // The last input row is the first row visited. The error must still report rows - 1.
  size_type const offsets[]{0, 1, rows};
  std::vector<size_type> row_indices(rows);
  row_indices.front() = rows - 1;
  std::iota(row_indices.begin() + 1, row_indices.end(), 0);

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
      reduce(udf, inputs, offsets, row_indices);
      FAIL() << "Expected a callback error";
    } catch (cudf::evaluation_error const& error) {
      EXPECT_EQ(error.error_code(), test.code);
      EXPECT_EQ(error.row_index(), test.row);
    }
  }
}

TEST_F(SegmentedReduceUdf, WideStateMergesAcrossChunks)
{
  constexpr size_type rows = 4097;
  size_type const offsets[]{0, rows - 1, rows};
  std::vector<size_type> row_indices(rows);
  std::iota(row_indices.begin(), row_indices.end(), 0);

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

  auto result = reduce(udf, inputs, offsets, row_indices, {}, states, outputs);

  // Each input 1 contributes the sum of the 48 state weights (1 through 48).
  constexpr int64_t weights = 48 * 49 / 2;
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->get_column(0),
                                 (wrapper<int64_t>{{(rows - 1) * weights, weights}, {true, true}}));
}

TEST_F(SegmentedReduceUdf, MaxOfDictionaryStrings)
{
  cudf::test::strings_column_wrapper values{{"a", "z", "", "ignored"}, {true, true, true, false}};
  auto dictionary = cudf::dictionary::encode(values);
  cudf::reduce_input const inputs[]{dictionary->view()};

  // The decoded segments are {"z", ""}, {"a"}, and {null}.
  size_type const offsets[]{0, 2, 3, 4};
  size_type const row_indices[]{1, 2, 0, 3};

  cudf::reduce_udf const udf{.fragments     = lto_fragments(),
                             .init          = "string_max_init",
                             .update        = "string_max_update",
                             .merge         = "string_max_merge",
                             .finalize      = "string_max_finalize",
                             .is_null_aware = cudf::null_aware::YES};
  data_type const states[]{data_type{type_id::STRING}};
  data_type const outputs[]{states[0], data_type{type_id::INT32}};

  auto result = reduce(udf, inputs, offsets, row_indices, {}, states, outputs);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(
    result->get_column(0),
    (cudf::test::strings_column_wrapper{{"z", "a", ""}, {true, true, false}}));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->get_column(1),
                                 (wrapper<int32_t>{{1, 1, 0}, {true, true, false}}));
}

TEST_F(SegmentedReduceUdf, RowMapCanRepeatAndOmitRows)
{
  wrapper<int32_t> values{1, 2, 3, 4, 5};
  cudf::reduce_input const inputs[]{values};

  size_type const offsets[]{1, 4, 4, 6};
  size_type const row_indices[]{4, 3, 0, 3, 2, 1, 0};

  // The segments see values {4, 1, 4}, {}, and {3, 2}.
  auto result =
    reduce(sum_count_avg(), inputs, offsets, row_indices, {}, state_types, output_types, 3);

  expect_sum_count_avg(*result,
                       wrapper<int64_t>{{9, 0, 5}, {true, false, true}},
                       wrapper<int64_t>{3, 0, 2},
                       wrapper<double>{{3.0, 0.0, 2.5}, {true, false, true}});
}
