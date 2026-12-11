/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "large_strings_fixture.hpp"

#include <cudf_test/column_utilities.hpp>

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/strings/repeat_strings.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/utilities/default_stream.hpp>

#include <vector>

struct RepeatTest : public cudf::test::StringsLargeTest {};

TEST_F(RepeatTest, ScalarRepeatTimes)
{
  // Each output row is 64KB and the total output is ~2.1GB.
  // The strings_count * repeat_times (2,147,516,416) exceeds the size_type maximum.
  constexpr cudf::size_type num_rows     = 32768;
  constexpr cudf::size_type repeat_times = 65537;

  auto const input = cudf::make_column_from_scalar(cudf::string_scalar("a"), num_rows);
  auto const sv    = cudf::strings_column_view(input->view());

  auto const result = cudf::strings::repeat_strings(sv, repeat_times);

  // the column repeat_times API processes one row per thread and is used as the reference
  auto const counts =
    cudf::make_column_from_scalar(cudf::numeric_scalar<int32_t>(repeat_times), num_rows);
  auto const expected = cudf::strings::repeat_strings(sv, counts->view());
  EXPECT_EQ(cudf::strings_column_view(expected->view()).chars_size(cudf::get_default_stream()),
            static_cast<int64_t>(num_rows) * repeat_times);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected->view(), result->view());
}

TEST_F(RepeatTest, ScalarRepeatTimesLargeRow)
{
  // A single 1GB output row where repeat_times is large enough that
  // a 32-bit repetition index would overflow when stepping past the end of the row
  constexpr cudf::size_type repeat_times = 1'073'741'825;

  auto const str   = cudf::string_scalar("a");
  auto const input = cudf::make_column_from_scalar(str, 1);

  auto const result =
    cudf::strings::repeat_strings(cudf::strings_column_view(input->view()), repeat_times);

  // the string_scalar repeat API processes one byte per thread and is used as the reference
  auto const expected =
    cudf::make_column_from_scalar(*cudf::strings::repeat_string(str, repeat_times), 1);
  auto const stream        = cudf::get_default_stream();
  auto const result_sv     = cudf::strings_column_view(result->view());
  auto const expected_sv   = cudf::strings_column_view(expected->view());
  auto const result_size   = result_sv.chars_size(stream);
  auto const expected_size = expected_sv.chars_size(stream);
  EXPECT_EQ(expected_size, static_cast<int64_t>(repeat_times));
  EXPECT_EQ(result_size, expected_size);
  EXPECT_EQ(result->size(), 1);
  EXPECT_EQ(result->null_count(), 0);

  // Comparing a single large row as strings is done serially by one thread
  // so compare the chars data as a fixed-width column instead.
  // The chars are compared in slices to limit the comparison's temporary memory.
  auto const chars_type     = cudf::data_type{cudf::type_id::INT8};
  auto const result_chars   = cudf::column_view(chars_type,
                                              static_cast<cudf::size_type>(result_size),
                                              result_sv.chars_begin(stream),
                                              nullptr,
                                              0);
  auto const expected_chars = cudf::column_view(chars_type,
                                                static_cast<cudf::size_type>(expected_size),
                                                expected_sv.chars_begin(stream),
                                                nullptr,
                                                0);

  constexpr cudf::size_type slice_size = 128 * 1024 * 1024;
  std::vector<cudf::size_type> splits;
  for (auto split = slice_size; split < expected_chars.size(); split += slice_size) {
    splits.push_back(split);
  }
  auto const expected_slices = cudf::split(expected_chars, splits);
  auto const result_slices   = cudf::split(result_chars, splits);
  for (std::size_t i = 0; i < expected_slices.size(); ++i) {
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected_slices[i], result_slices[i]);
  }
}
