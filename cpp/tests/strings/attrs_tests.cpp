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
#include <cudf/strings/attributes.hpp>
#include <cudf/strings/detail/utilities.hpp>
#include <cudf/strings/strings_column_view.hpp>

#include <cuda/iterator>

#include <vector>

struct StringsAttributesTest : public cudf::test::BaseFixture {};

TEST_F(StringsAttributesTest, CodePoints)
{
  std::vector<char const*> h_strings{"eee", "bb", nullptr, "", "aa", "bbb", "ééé"};
  cudf::test::strings_column_wrapper strings(
    h_strings.begin(), h_strings.end(), cuda::transform_iterator(h_strings.begin(), [](auto str) {
      return str != nullptr;
    }));
  auto strings_view = cudf::strings_column_view(strings);

  {
    auto results = cudf::strings::code_points(strings_view);

    cudf::test::fixed_width_column_wrapper<int32_t> expected{
      101, 101, 101, 98, 98, 97, 97, 98, 98, 98, 50089, 50089, 50089};
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
  }
}

TEST_F(StringsAttributesTest, ZeroSizeStringsColumn)
{
  auto const zero_size_strings_column = cudf::make_empty_column(cudf::type_id::STRING)->view();

  auto strings_view = cudf::strings_column_view(zero_size_strings_column);
  cudf::column_view expected_column(cudf::data_type{cudf::type_id::INT32}, 0, nullptr, nullptr, 0);

  auto results = cudf::strings::count_bytes(strings_view);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(results->view(), expected_column);
  results = cudf::strings::count_characters(strings_view);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(results->view(), expected_column);
  results = cudf::strings::code_points(strings_view);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(results->view(), expected_column);
}

TEST_F(StringsAttributesTest, StringsLengths)
{
  std::vector<char const*> h_strings{
    "eee", "bb", nullptr, "", "aa", "ééé", "something a bit longer than 32 bytes"};
  cudf::test::strings_column_wrapper strings(
    h_strings.begin(), h_strings.end(), cuda::transform_iterator(h_strings.begin(), [](auto str) {
      return str != nullptr;
    }));
  auto strings_view = cudf::strings_column_view(strings);

  {
    auto results = cudf::strings::count_characters(strings_view);
    std::vector<int32_t> h_expected{3, 2, 0, 0, 2, 3, 36};
    cudf::test::fixed_width_column_wrapper<int32_t> expected(
      h_expected.begin(),
      h_expected.end(),
      cuda::transform_iterator(h_strings.begin(), [](auto str) { return str != nullptr; }));
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
  }
  {
    auto results = cudf::strings::count_bytes(strings_view);
    std::vector<int32_t> h_expected{3, 2, 0, 0, 2, 6, 36};
    cudf::test::fixed_width_column_wrapper<int32_t> expected(
      h_expected.begin(),
      h_expected.end(),
      cuda::transform_iterator(h_strings.begin(), [](auto str) { return str != nullptr; }));

    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
  }
}

TEST_F(StringsAttributesTest, StringsLengthsLong)
{
  std::vector<std::string> h_strings(
    40000, "something a bit longer than 32 bytes ééé ééé ééé ééé ééé ééé ééé");
  cudf::test::strings_column_wrapper strings(h_strings.begin(), h_strings.end());
  auto strings_view = cudf::strings_column_view(strings);

  auto results = cudf::strings::count_characters(strings_view);
  std::vector<int32_t> h_expected(h_strings.size(), 64);
  cudf::test::fixed_width_column_wrapper<int32_t> expected(h_expected.begin(), h_expected.end());
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
}

TEST_F(StringsAttributesTest, CountCharactersSlicedWidthHeuristic)
{
  auto const stream = cudf::test::get_default_stream();
  {
    auto const sample = cudf::test::strings_column_wrapper({"prefix", "éé", "", "", "suffix"},
                                                           {true, true, false, true, true});
    auto const slices = cudf::slice(sample, {0, 2, 1, 4, 2, 3});
    using cudf::strings::detail::get_strings_column_sizes;
    EXPECT_EQ(get_strings_column_sizes(slices[0], stream).avg_bytes, 5);
    EXPECT_EQ(get_strings_column_sizes(slices[1], stream).avg_bytes, 2);
    EXPECT_EQ(get_strings_column_sizes(slices[2], stream).avg_bytes, 0);
  }

  constexpr cudf::size_type slice_rows = 32;
  auto const wide_row                  = std::string(slice_rows * 200, 'x');

  std::vector<std::string> front_rows(slice_rows, "abécd");
  front_rows.push_back(wide_row);
  auto const front_col = cudf::test::strings_column_wrapper(
    front_rows.begin(), front_rows.end(), cudf::test::iterators::null_at(3));

  std::vector<std::string> tail_rows{wide_row};
  tail_rows.insert(tail_rows.end(), slice_rows, "abécd");
  auto const tail_col = cudf::test::strings_column_wrapper(
    tail_rows.begin(), tail_rows.end(), cudf::test::iterators::null_at(4));

  for (auto const& sliced : {cudf::slice(front_col, {0, slice_rows}).front(),
                             cudf::slice(tail_col, {1, 1 + slice_rows}).front()}) {
    auto const mat = cudf::column(sliced);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(
      cudf::strings::count_characters(cudf::strings_column_view(sliced))->view(),
      cudf::strings::count_characters(cudf::strings_column_view(mat.view()))->view());
  }
}
