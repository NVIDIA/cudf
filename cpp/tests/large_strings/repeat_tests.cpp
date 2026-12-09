/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "large_strings_fixture.hpp"

#include <cudf_test/column_utilities.hpp>

#include <cudf/column/column_factories.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/strings/repeat_strings.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/utilities/default_stream.hpp>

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
