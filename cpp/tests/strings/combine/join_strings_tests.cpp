/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/default_stream.hpp>
#include <cudf_test/iterator_utilities.hpp>

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/strings/combine.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <rmm/mr/statistics_resource_adaptor.hpp>

#include <cuda/iterator>

struct JoinStringsTest : public cudf::test::BaseFixture {};

TEST_F(JoinStringsTest, Join)
{
  std::vector<char const*> h_strings{"eee", "bb", nullptr, "zzzz", "", "aaa", "ééé"};
  cudf::test::strings_column_wrapper strings(
    h_strings.begin(), h_strings.end(), cuda::transform_iterator(h_strings.begin(), [](auto str) {
      return str != nullptr;
    }));
  auto view1 = cudf::strings_column_view(strings);

  {
    auto results = cudf::strings::join_strings(view1);

    cudf::test::strings_column_wrapper expected{"eeebbzzzzaaaééé"};
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
  }
  {
    auto results = cudf::strings::join_strings(view1, cudf::string_scalar("+"));

    cudf::test::strings_column_wrapper expected{"eee+bb+zzzz++aaa+ééé"};
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
  }
  {
    auto results =
      cudf::strings::join_strings(view1, cudf::string_scalar("+"), cudf::string_scalar("___"));

    cudf::test::strings_column_wrapper expected{"eee+bb+___+zzzz++aaa+ééé"};
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
  }
}

TEST_F(JoinStringsTest, JoinWithNulls)
{
  auto const sep   = cudf::string_scalar("|");
  auto const narep = cudf::string_scalar("-");
  {
    auto input = cudf::test::strings_column_wrapper({"x", ""}, {true, false});
    auto view  = cudf::strings_column_view(input);

    auto results = cudf::strings::join_strings(view, sep);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, cudf::test::strings_column_wrapper({"x"}));
    results = cudf::strings::join_strings(view, cudf::string_scalar("<>"));
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, cudf::test::strings_column_wrapper({"x"}));
    EXPECT_EQ(results->release().data->size(), 1);
    results = cudf::strings::join_strings(view, sep, narep);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, cudf::test::strings_column_wrapper({"x|-"}));
  }
  {
    auto input = cudf::test::strings_column_wrapper({"x", "y", ""}, {true, true, false});
    auto view  = cudf::strings_column_view(input);

    auto results = cudf::strings::join_strings(view, sep);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, cudf::test::strings_column_wrapper({"x|y"}));
    results = cudf::strings::join_strings(view, sep, narep);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, cudf::test::strings_column_wrapper({"x|y|-"}));
  }
  {
    auto input = cudf::test::strings_column_wrapper({"x", "", ""}, {true, false, false});
    auto view  = cudf::strings_column_view(input);

    auto results = cudf::strings::join_strings(view, sep);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, cudf::test::strings_column_wrapper({"x"}));
    EXPECT_EQ(results->release().data->size(), 1);
    results = cudf::strings::join_strings(view, sep, narep);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, cudf::test::strings_column_wrapper({"x|-|-"}));
  }
  {
    auto input = cudf::test::strings_column_wrapper({"", "", "z"}, {false, false, true});
    auto view  = cudf::strings_column_view(input);

    auto results = cudf::strings::join_strings(view, sep);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, cudf::test::strings_column_wrapper({"z"}));
    results = cudf::strings::join_strings(view, sep, narep);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, cudf::test::strings_column_wrapper({"-|-|z"}));
  }
  {
    auto input =
      cudf::test::strings_column_wrapper({"", "x", "", "z", ""}, {false, true, false, true, false});
    auto view = cudf::strings_column_view(input);

    auto results = cudf::strings::join_strings(view, sep);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, cudf::test::strings_column_wrapper({"x|z"}));
    results = cudf::strings::join_strings(view, sep, narep);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, cudf::test::strings_column_wrapper({"-|x|-|z|-"}));
  }
  {
    auto input =
      cudf::test::strings_column_wrapper({"w", "x", "", "y", "z"}, {true, true, false, true, true});
    auto sliced = cudf::slice(input, {1, 3}).front();
    auto view   = cudf::strings_column_view(sliced);

    auto results = cudf::strings::join_strings(view, sep);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, cudf::test::strings_column_wrapper({"x"}));
    results = cudf::strings::join_strings(view, sep, narep);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, cudf::test::strings_column_wrapper({"x|-"}));
  }
}

TEST_F(JoinStringsTest, JoinLongStringsWithNulls)
{
  // long strings exercise the string-gather code path
  std::string data(200, '0');
  auto input =
    cudf::test::strings_column_wrapper({data, data, data, data}, {true, false, true, false});

  auto results =
    cudf::strings::join_strings(cudf::strings_column_view(input), cudf::string_scalar("+"));

  auto expected_data = data + "+" + data;
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, cudf::test::strings_column_wrapper({expected_data}));
  EXPECT_EQ(results->release().data->size(), expected_data.size());
}

TEST_F(JoinStringsTest, JoinLongStrings)
{
  std::string data(200, '0');
  cudf::test::strings_column_wrapper input({data, data, data, data});

  auto results =
    cudf::strings::join_strings(cudf::strings_column_view(input), cudf::string_scalar("+"));

  auto expected_data = data + "+" + data + "+" + data + "+" + data;
  cudf::test::strings_column_wrapper expected({expected_data});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
}

TEST_F(JoinStringsTest, JoinZeroSizeStringsColumn)
{
  auto const zero_size_strings_column = cudf::make_empty_column(cudf::type_id::STRING)->view();

  auto strings_view = cudf::strings_column_view(zero_size_strings_column);
  auto results      = cudf::strings::join_strings(strings_view);
  cudf::test::expect_column_empty(results->view());
}

TEST_F(JoinStringsTest, JoinAllNullStringsColumn)
{
  cudf::test::strings_column_wrapper strings({"", "", ""}, {false, false, false});

  auto results = cudf::strings::join_strings(cudf::strings_column_view(strings));
  cudf::test::strings_column_wrapper expected1({""}, {false});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected1);

  results = cudf::strings::join_strings(
    cudf::strings_column_view(strings), cudf::string_scalar(""), cudf::string_scalar("3"));
  cudf::test::strings_column_wrapper expected2({"333"});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected2);

  results = cudf::strings::join_strings(
    cudf::strings_column_view(strings), cudf::string_scalar("-"), cudf::string_scalar("*"));
  cudf::test::strings_column_wrapper expected3({"*-*-*"});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected3);
}

TEST_F(JoinStringsTest, JoinSlicedWidthHeuristic)
{
  constexpr cudf::size_type slice_rows = 32;
  auto const wide_row                  = std::string(slice_rows * 200, 'x');
  auto const stream                    = cudf::test::get_default_stream();
  auto const output_mr                 = cudf::get_current_device_resource_ref();
  auto const sep                       = cudf::string_scalar{",", true, stream};
  auto const narep                     = cudf::string_scalar{"", false, stream};

  auto check_slice = [&](cudf::strings_column_view const& sliced) {
    auto const materialized = cudf::column(sliced.parent(), stream);
    auto const mat_sv       = cudf::strings_column_view(materialized.view());
    auto sliced_temp_mr     = rmm::mr::statistics_resource_adaptor(output_mr);
    auto mat_temp_mr        = rmm::mr::statistics_resource_adaptor(output_mr);
    auto const s_res        = cudf::strings::join_strings(
      sliced, sep, narep, stream, cudf::memory_resources{output_mr, sliced_temp_mr});
    auto const m_res = cudf::strings::join_strings(
      mat_sv, sep, narep, stream, cudf::memory_resources{output_mr, mat_temp_mr});
    stream.sync();
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(s_res->view(), m_res->view());
    EXPECT_EQ(sliced_temp_mr.get_bytes_counter().total, mat_temp_mr.get_bytes_counter().total);
  };

  std::vector<std::string> front_rows(slice_rows, "ab-é");
  front_rows.push_back(wide_row);
  auto const front_col = cudf::test::strings_column_wrapper(
    front_rows.begin(), front_rows.end(), cudf::test::iterators::null_at(3));
  check_slice(cudf::strings_column_view(cudf::slice(front_col, {0, slice_rows}).front()));

  std::vector<std::string> tail_rows{wide_row};
  tail_rows.insert(tail_rows.end(), slice_rows, "ab-é");
  auto const tail_col = cudf::test::strings_column_wrapper(
    tail_rows.begin(), tail_rows.end(), cudf::test::iterators::null_at(4));
  check_slice(cudf::strings_column_view(cudf::slice(tail_col, {1, 1 + slice_rows}).front()));
}
