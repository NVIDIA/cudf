/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "special_chars.h"

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/iterator_utilities.hpp>
#include <cudf_test/table_utilities.hpp>

#include <cudf/copying.hpp>
#include <cudf/detail/utilities/buffer_factories.hpp>
#include <cudf/detail/utilities/vector_factories.hpp>
#include <cudf/lists/count_elements.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/strings/contains.hpp>
#include <cudf/strings/extract.hpp>
#include <cudf/strings/findall.hpp>
#include <cudf/strings/regex/regex_program.hpp>
#include <cudf/strings/replace_re.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cuda/iterator>
#include <thrust/host_vector.h>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <memory>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <type_traits>
#include <vector>

struct StringsContainsTests : public cudf::test::BaseFixture {};

TEST_F(StringsContainsTests, ContainsTest)
{
  std::vector<char const*> h_strings{"5",
                                     "hej",
                                     "\t \n",
                                     "12345",
                                     "\\",
                                     "d",
                                     "c:\\Tools",
                                     "+27",
                                     "1c2",
                                     "1C2",
                                     "0:00:0",
                                     "0:0:00",
                                     "00:0:0",
                                     "00:00:0",
                                     "00:0:00",
                                     "0:00:00",
                                     "00:00:00",
                                     "Hello world !",
                                     "Hello world!   ",
                                     "Hello worldcup  !",
                                     "0123456789",
                                     "1C2",
                                     "Xaa",
                                     "abcdefghxxx",
                                     "ABCDEFGH",
                                     "abcdefgh",
                                     "abc def",
                                     "abc\ndef",
                                     "aa\r\nbb\r\ncc\r\n\r\n",
                                     "abcabc",
                                     nullptr,
                                     ""};

  cudf::test::strings_column_wrapper strings(
    h_strings.begin(), h_strings.end(), cuda::transform_iterator(h_strings.begin(), [](auto str) {
      return str != nullptr;
    }));
  auto strings_view = cudf::strings_column_view(strings);

  std::vector<std::string> patterns{"\\d",
                                    "\\w+",
                                    "\\s",
                                    "\\S",
                                    "^.*\\\\.*$",
                                    "[1-5]+",
                                    "[a-h]+",
                                    "[A-H]+",
                                    "[a-h]*",
                                    "\n",
                                    "b.\\s*\n",
                                    ".*c",
                                    R"(\d\d:\d\d:\d\d)",
                                    R"(\d\d?:\d\d?:\d\d?)",
                                    "[Hh]ello [Ww]orld",
                                    "\\bworld\\b",
                                    ".*"};

  std::vector<bool> h_expecteds_std{
    // strings.size x patterns.size
    true,  false, false, true,  false, false, false, true,  true,  true,  true,  true,  true,
    true,  true,  true,  true,  false, false, false, true,  true,  false, false, false, false,
    false, false, false, false, false, false, true,  true,  false, true,  false, true,  true,
    true,  true,  true,  true,  true,  true,  true,  true,  true,  true,  true,  true,  true,
    true,  true,  true,  true,  true,  true,  true,  true,  true,  true,  false, false, false,
    false, true,  false, false, false, false, false, false, false, false, false, false, false,
    false, false, false, true,  true,  true,  false, false, false, false, false, false, true,
    true,  true,  false, false, false, true,  true,  false, true,  true,  true,  true,  true,
    true,  true,  true,  true,  true,  true,  true,  true,  true,  true,  true,  true,  true,
    true,  true,  true,  true,  true,  true,  true,  true,  true,  false, false, false, false,
    false, false, true,  false, true,  false, false, false, false, false, false, false, false,
    false, false, false, false, false, false, false, false, false, false, false, false, false,
    false, false, false, false, true,  false, false, true,  false, false, false, true,  true,
    true,  false, false, false, false, false, false, false, false, false, false, true,  true,
    false, false, false, false, false, false, false, false, false, false, false, true,  false,
    false, false, true,  true,  false, true,  false, false, false, false, false, false, false,
    false, true,  true,  true,  false, false, true,  true,  false, true,  true,  true,  true,
    true,  false, false, false, false, false, false, false, false, false, false, false, true,
    false, false, false, false, false, false, false, true,  true,  true,  false, true,  false,
    false, true,  false, false, false, false, false, false, false, true,  true,  true,  true,
    true,  true,  true,  true,  true,  true,  true,  true,  true,  true,  true,  true,  true,
    true,  true,  true,  true,  true,  true,  true,  true,  true,  true,  true,  true,  true,
    false, true,  false, false, true,  false, false, false, false, false, false, false, false,
    false, false, false, false, false, false, false, false, false, false, false, false, false,
    false, false, false, true,  true,  false, false, false, false, false, false, false, false,
    false, false, false, false, false, false, false, false, false, false, false, false, false,
    false, false, false, false, false, false, false, false, false, true,  true,  false, false,
    false, false, false, false, false, false, false, true,  false, true,  false, false, false,
    false, false, false, false, false, false, false, true,  false, false, false, true,  false,
    true,  true,  true,  true,  true,  false, false, false, false, false, false, false, false,
    false, false, false, false, false, false, false, false, false, false, true,  false, false,
    false, false, false, false, false, false, false, false, false, false, false, false, false,
    false, false, false, false, false, false, false, false, false, false, true,  true,  true,
    true,  true,  true,  true,  false, false, false, false, false, false, false, false, false,
    false, false, false, false, false, false, false, false, false, false, false, false, false,
    false, false, false, false, false, false, false, false, false, false, true,  true,  true,
    false, false, false, false, false, false, false, false, false, false, false, false, false,
    false, false, false, false, false, false, false, false, false, false, false, false, false,
    false, false, false, true,  true,  false, false, false, false, false, false, false, false,
    false, false, false, false, false, true,  true,  true,  true,  true,  true,  true,  true,
    true,  true,  true,  true,  true,  true,  true,  true,  true,  true,  true,  true,  true,
    true,  true,  true,  true,  true,  true,  true,  true,  true,  false, true};

  thrust::host_vector<bool> h_expecteds(h_expecteds_std);

  for (int idx = 0; idx < static_cast<int>(patterns.size()); ++idx) {
    std::string ptn  = patterns[idx];
    bool* h_expected = h_expecteds.data() + (idx * h_strings.size());
    cudf::test::fixed_width_column_wrapper<bool> expected(
      h_expected,
      h_expected + h_strings.size(),
      cuda::transform_iterator(h_strings.begin(), [](auto str) { return str != nullptr; }));
    auto prog    = cudf::strings::regex_program::create(ptn);
    auto results = cudf::strings::contains_re(strings_view, *prog);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
  }
}

TEST_F(StringsContainsTests, MatchesTest)
{
  std::vector<char const*> h_strings{
    "The quick brown @fox jumps", "ovér the", "lazy @dog", "1234", "00:0:00", nullptr, ""};
  cudf::test::strings_column_wrapper strings(
    h_strings.begin(), h_strings.end(), cuda::transform_iterator(h_strings.begin(), [](auto str) {
      return str != nullptr;
    }));

  auto strings_view = cudf::strings_column_view(strings);
  {
    auto const pattern = std::string("lazy");
    cudf::test::fixed_width_column_wrapper<bool> expected(
      {false, false, true, false, false, false, false},
      cuda::transform_iterator(h_strings.begin(), [](auto str) { return str != nullptr; }));
    auto prog    = cudf::strings::regex_program::create(pattern);
    auto results = cudf::strings::matches_re(strings_view, *prog);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
  }
  {
    auto const pattern = std::string("\\d+");
    cudf::test::fixed_width_column_wrapper<bool> expected(
      {false, false, false, true, true, false, false},
      cuda::transform_iterator(h_strings.begin(), [](auto str) { return str != nullptr; }));
    auto prog    = cudf::strings::regex_program::create(pattern);
    auto results = cudf::strings::matches_re(strings_view, *prog);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
  }
  {
    auto const pattern = std::string("@\\w+");
    cudf::test::fixed_width_column_wrapper<bool> expected(
      {false, false, false, false, false, false, false},
      cuda::transform_iterator(h_strings.begin(), [](auto str) { return str != nullptr; }));
    auto prog    = cudf::strings::regex_program::create(pattern);
    auto results = cudf::strings::matches_re(strings_view, *prog);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
  }
  {
    auto const pattern = std::string(".*");
    cudf::test::fixed_width_column_wrapper<bool> expected(
      {true, true, true, true, true, false, true},
      cuda::transform_iterator(h_strings.begin(), [](auto str) { return str != nullptr; }));
    auto prog    = cudf::strings::regex_program::create(pattern);
    auto results = cudf::strings::matches_re(strings_view, *prog);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
  }
}

TEST_F(StringsContainsTests, MatchesIPV4Test)
{
  cudf::test::strings_column_wrapper strings({"5.79.97.178",
                                              "1.2.3.4",
                                              "5",
                                              "5.79",
                                              "5.79.97",
                                              "5.79.97.178.100",
                                              "224.0.0.0",
                                              "239.255.255.255",
                                              "5.79.97.178",
                                              "127.0.0.1"});
  auto strings_view = cudf::strings_column_view(strings);
  {  // is_ip: 58 instructions
    std::string pattern =
      "^(?:(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\\.){3}(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)"
      "$";
    cudf::test::fixed_width_column_wrapper<bool> expected(
      {true, true, false, false, false, false, true, true, true, true});
    auto prog    = cudf::strings::regex_program::create(pattern);
    auto results = cudf::strings::matches_re(strings_view, *prog);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(results->view(), expected);
  }
  {  // is_loopback: 72 instructions
    std::string pattern =
      "^127\\.([0-9]|[1-9][0-9]|1([0-9][0-9])|2([0-4][0-9]|5[0-5]))"
      "\\.([0-9]|[1-9][0-9]|1([0-9][0-9])|2([0-4][0-9]|5[0-5]))"
      "\\.([0-9]|[1-9][0-9]|1([0-9][0-9])|2([0-4][0-9]|5[0-5]))$";
    cudf::test::fixed_width_column_wrapper<bool> expected(
      {false, false, false, false, false, false, false, false, false, true});
    auto prog    = cudf::strings::regex_program::create(pattern);
    auto results = cudf::strings::matches_re(strings_view, *prog);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(results->view(), expected);
  }
  {  // is_multicast: 79 instructions
    std::string pattern =
      "^(2(2[4-9]|3[0-9]))\\.([0-9]|[1-9][0-9]|1([0-9][0-9])|2([0-4][0-9]|5[0-5]))"
      "\\.([0-9]|[1-9][0-9]|1([0-9][0-9])|2([0-4][0-9]|5[0-5]))"
      "\\.([0-9]|[1-9][0-9]|1([0-9][0-9])|2([0-4][0-9]|5[0-5]))$";
    cudf::test::fixed_width_column_wrapper<bool> expected(
      {false, false, false, false, false, false, true, true, false, false});
    auto prog    = cudf::strings::regex_program::create(pattern);
    auto results = cudf::strings::matches_re(strings_view, *prog);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(results->view(), expected);
  }
}

TEST_F(StringsContainsTests, OctalTest)
{
  cudf::test::strings_column_wrapper strings({"A3", "B", "CDA3EY", "", "99", "\a\t\r"});
  auto strings_view = cudf::strings_column_view(strings);
  auto expected     = cudf::test::fixed_width_column_wrapper<bool>({1, 0, 1, 0, 0, 0});

  auto pattern = std::string("\\101");
  auto prog    = cudf::strings::regex_program::create(pattern);
  auto results = cudf::strings::contains_re(strings_view, *prog);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);

  pattern = std::string("\\1013");
  prog    = cudf::strings::regex_program::create(pattern);
  results = cudf::strings::contains_re(strings_view, *prog);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);

  pattern = std::string("D*\\101\\063");
  prog    = cudf::strings::regex_program::create(pattern);
  results = cudf::strings::contains_re(strings_view, *prog);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);

  pattern  = std::string("\\719");
  expected = cudf::test::fixed_width_column_wrapper<bool>({0, 0, 0, 0, 1, 0});
  prog     = cudf::strings::regex_program::create(pattern);
  results  = cudf::strings::contains_re(strings_view, *prog);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);

  pattern  = std::string(R"([\7][\11][\15])");
  expected = cudf::test::fixed_width_column_wrapper<bool>({0, 0, 0, 0, 0, 1});
  prog     = cudf::strings::regex_program::create(pattern);
  results  = cudf::strings::contains_re(strings_view, *prog);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
}

TEST_F(StringsContainsTests, HexTest)
{
  std::vector<char> ascii_chars(  // all possible matchable chars
    {cuda::counting_iterator<char>{0}, cuda::counting_iterator<char>{127}});
  auto const count = static_cast<cudf::size_type>(ascii_chars.size());
  std::vector<cudf::size_type> offsets({cuda::counting_iterator<cudf::size_type>{0},
                                        cuda::counting_iterator<cudf::size_type>{0} + count + 1});
  auto d_chars = cudf::detail::make_device_buffer(
    ascii_chars, cudf::get_default_stream(), cudf::get_current_device_resource_ref());
  auto d_offsets = std::make_unique<cudf::column>(
    cudf::detail::make_device_buffer(
      offsets, cudf::get_default_stream(), cudf::get_current_device_resource_ref()),
    cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED),
    0);
  auto input = cudf::make_strings_column(count,
                                         std::move(d_offsets),
                                         std::move(d_chars),
                                         0,
                                         cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

  auto strings_view = cudf::strings_column_view(input->view());
  for (auto ch : ascii_chars) {
    std::stringstream str;
    str << "\\x" << std::setfill('0') << std::setw(2) << std::hex << static_cast<int32_t>(ch);
    std::string pattern = str.str();

    // only one element in the input should match ch
    auto true_dat = cudf::detail::make_counting_transform_iterator(
      0, [ch](auto idx) { return ch == static_cast<char>(idx); });
    cudf::test::fixed_width_column_wrapper<bool> expected(true_dat, true_dat + count);
    auto prog    = cudf::strings::regex_program::create(pattern);
    auto results = cudf::strings::contains_re(strings_view, *prog);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);

    // also test hex character appearing in character class brackets
    pattern = "[" + pattern + "]";
    prog    = cudf::strings::regex_program::create(pattern);
    results = cudf::strings::contains_re(strings_view, *prog);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
  }
}

TEST_F(StringsContainsTests, EmbeddedNullCharacter)
{
  std::vector<std::string> data(10);
  std::generate(data.begin(), data.end(), [n = 0]() mutable {
    char first          = static_cast<char>('A' + n++);
    std::array raw_data = {first, '\0', 'B'};
    return std::string{raw_data.data(), 3};
  });
  cudf::test::strings_column_wrapper input(data.begin(), data.end());
  auto strings_view = cudf::strings_column_view(input);

  auto pattern  = std::string("A");
  auto expected = cudf::test::fixed_width_column_wrapper<bool>({1, 0, 0, 0, 0, 0, 0, 0, 0, 0});
  auto prog     = cudf::strings::regex_program::create(pattern);
  auto results  = cudf::strings::contains_re(strings_view, *prog);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);

  pattern  = std::string("B");
  expected = cudf::test::fixed_width_column_wrapper<bool>({1, 1, 1, 1, 1, 1, 1, 1, 1, 1});
  prog     = cudf::strings::regex_program::create(pattern);
  results  = cudf::strings::contains_re(strings_view, *prog);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);

  pattern  = std::string("J\\0B");
  expected = cudf::test::fixed_width_column_wrapper<bool>({0, 0, 0, 0, 0, 0, 0, 0, 0, 1});
  prog     = cudf::strings::regex_program::create(pattern);
  results  = cudf::strings::contains_re(strings_view, *prog);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);

  pattern  = std::string("[G-J][\\0]B");
  expected = cudf::test::fixed_width_column_wrapper<bool>({0, 0, 0, 0, 0, 0, 1, 1, 1, 1});
  prog     = cudf::strings::regex_program::create(pattern);
  results  = cudf::strings::contains_re(strings_view, *prog);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);

  pattern  = std::string("[A-D][\\x00]B");
  expected = cudf::test::fixed_width_column_wrapper<bool>({1, 1, 1, 1, 0, 0, 0, 0, 0, 0});
  prog     = cudf::strings::regex_program::create(pattern);
  results  = cudf::strings::contains_re(strings_view, *prog);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
}

TEST_F(StringsContainsTests, Errors)
{
  EXPECT_THROW(cudf::strings::regex_program::create("(3?)+"), cudf::logic_error);
  EXPECT_THROW(cudf::strings::regex_program::create("(?:3?)+"), cudf::logic_error);
  EXPECT_THROW(cudf::strings::regex_program::create("(3|)+"), cudf::logic_error);
  EXPECT_THROW(cudf::strings::regex_program::create("(?:|3)*"), cudf::logic_error);
  EXPECT_THROW(cudf::strings::regex_program::create("(^a?)*"), cudf::logic_error);
  EXPECT_THROW(cudf::strings::regex_program::create("(?:\\ba?)+"), cudf::logic_error);
  EXPECT_THROW(cudf::strings::regex_program::create("(a|$)*"), cudf::logic_error);
  EXPECT_THROW(cudf::strings::regex_program::create("3?+"), cudf::logic_error);
  EXPECT_THROW(cudf::strings::regex_program::create("{3}a"), cudf::logic_error);

  EXPECT_THROW(cudf::strings::regex_program::create("aaaa{1234,5678}"), cudf::logic_error);
  EXPECT_THROW(cudf::strings::regex_program::create("aaaa{123,5678}"), cudf::logic_error);

  EXPECT_THROW(cudf::strings::regex_program::create("[a-C]"), cudf::logic_error);

  // unmatched right parenthesis
  EXPECT_THROW(cudf::strings::regex_program::create(")"), cudf::logic_error);
  EXPECT_THROW(cudf::strings::regex_program::create("a)*"), cudf::logic_error);
  EXPECT_THROW(cudf::strings::regex_program::create(")a{2}"), cudf::logic_error);
  EXPECT_THROW(cudf::strings::regex_program::create(")(a){2}"), cudf::logic_error);
  EXPECT_THROW(cudf::strings::regex_program::create("(a)){2}"), cudf::logic_error);
  EXPECT_THROW(cudf::strings::regex_program::create("a)b{2}"), cudf::logic_error);
  EXPECT_THROW(cudf::strings::regex_program::create("(?i))a{2}"), cudf::logic_error);

  // unterminated character class
  EXPECT_THROW(cudf::strings::regex_program::create("["), cudf::logic_error);
  EXPECT_THROW(cudf::strings::regex_program::create("[a"), cudf::logic_error);
  EXPECT_THROW(cudf::strings::regex_program::create("[a-"), cudf::logic_error);
  EXPECT_THROW(cudf::strings::regex_program::create("[\\"), cudf::logic_error);
  EXPECT_THROW(cudf::strings::regex_program::create("a[\\"), cudf::logic_error);

  // incomplete or invalid hex escape
  EXPECT_THROW(cudf::strings::regex_program::create("\\x"), cudf::logic_error);
  EXPECT_THROW(cudf::strings::regex_program::create("\\x4"), cudf::logic_error);
  EXPECT_THROW(cudf::strings::regex_program::create("\\xZZ"), cudf::logic_error);
  EXPECT_THROW(cudf::strings::regex_program::create("[\\x]"), cudf::logic_error);
  EXPECT_THROW(cudf::strings::regex_program::create("[\\x4"), cudf::logic_error);
}

TEST_F(StringsContainsTests, BraceLiterals)
{
  // a '{' not followed by a valid count is a literal character
  auto input = cudf::test::strings_column_wrapper({"a{é}", "a{1é}", "aé", "a{1", "a"});
  auto sv    = cudf::strings_column_view(input);

  auto prog     = cudf::strings::regex_program::create("a{é}");
  auto results  = cudf::strings::contains_re(sv, *prog);
  auto expected = cudf::test::fixed_width_column_wrapper<bool>({1, 0, 0, 0, 0});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);

  prog     = cudf::strings::regex_program::create("a{1é}");
  results  = cudf::strings::contains_re(sv, *prog);
  expected = cudf::test::fixed_width_column_wrapper<bool>({0, 1, 0, 0, 0});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);

  prog     = cudf::strings::regex_program::create("a{1");
  results  = cudf::strings::contains_re(sv, *prog);
  expected = cudf::test::fixed_width_column_wrapper<bool>({0, 1, 0, 1, 0});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
}

TEST_F(StringsContainsTests, EmptyInput)
{
  auto const input = cudf::test::strings_column_wrapper();
  auto const sv    = cudf::strings_column_view(input);
  auto const prog  = cudf::strings::regex_program::create("\\d+");

  auto expected_bool = cudf::test::fixed_width_column_wrapper<bool>{};
  auto results       = cudf::strings::contains_re(sv, *prog);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected_bool);
  results = cudf::strings::matches_re(sv, *prog);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected_bool);

  auto expected_count = cudf::test::fixed_width_column_wrapper<cudf::size_type>{};
  results             = cudf::strings::count_re(sv, *prog);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected_count);
}

TEST_F(StringsContainsTests, CountTest)
{
  std::vector<char const*> h_strings{
    "The quick brown @fox jumps ovér the", "lazy @dog lazy", "1:2:3:4", "00:0:00", nullptr, ""};
  cudf::test::strings_column_wrapper strings(
    h_strings.begin(), h_strings.end(), cudf::test::iterators::nulls_from_nullptrs(h_strings));

  auto strings_view = cudf::strings_column_view(strings);
  {
    auto pattern = std::string("[tT]he");
    cudf::test::fixed_width_column_wrapper<int32_t> expected(
      {2, 0, 0, 0, 0, 0}, cudf::test::iterators::nulls_from_nullptrs(h_strings));
    auto prog    = cudf::strings::regex_program::create(pattern);
    auto results = cudf::strings::count_re(strings_view, *prog);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
  }
  {
    auto pattern = std::string("@\\w+");
    cudf::test::fixed_width_column_wrapper<int32_t> expected(
      {1, 1, 0, 0, 0, 0}, cudf::test::iterators::nulls_from_nullptrs(h_strings));
    auto prog    = cudf::strings::regex_program::create(pattern);
    auto results = cudf::strings::count_re(strings_view, *prog);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
  }
  {
    auto pattern = std::string("\\d+:\\d+");
    cudf::test::fixed_width_column_wrapper<int32_t> expected(
      {0, 0, 2, 1, 0, 0}, cudf::test::iterators::nulls_from_nullptrs(h_strings));
    auto prog    = cudf::strings::regex_program::create(pattern);
    auto results = cudf::strings::count_re(strings_view, *prog);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
  }
  {
    auto pattern = std::string("o");
    cudf::test::fixed_width_column_wrapper<int32_t> expected(
      {3, 1, 0, 0, 0, 0}, cudf::test::iterators::nulls_from_nullptrs(h_strings));
    auto prog    = cudf::strings::regex_program::create(pattern);
    auto results = cudf::strings::count_re(strings_view, *prog);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
  }
  {
    auto pattern = std::string("\\blazy\\b");
    cudf::test::fixed_width_column_wrapper<int32_t> expected(
      {0, 2, 0, 0, 0, 0}, cudf::test::iterators::nulls_from_nullptrs(h_strings));
    auto prog    = cudf::strings::regex_program::create(pattern);
    auto results = cudf::strings::count_re(strings_view, *prog);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
  }
}

TEST_F(StringsContainsTests, CountEmptyMatching)
{
  auto input    = cudf::test::strings_column_wrapper({"hello", "world", "", "abc"});
  auto sv       = cudf::strings_column_view(input);
  auto patterns = std::vector<std::string>{"a*", "X?", "b{0,}", "()", "(?:)", "[A-Z]*"};
  auto expected = cudf::test::fixed_width_column_wrapper<int32_t>({6, 6, 1, 4});
  for (auto pattern : patterns) {
    auto prog    = cudf::strings::regex_program::create(pattern);
    auto results = cudf::strings::count_re(sv, *prog);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
  }
  // "\\b", "\\B",
  expected     = cudf::test::fixed_width_column_wrapper<int32_t>({1, 1, 1, 1});
  auto prog    = cudf::strings::regex_program::create("^");
  auto results = cudf::strings::count_re(sv, *prog);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
  prog    = cudf::strings::regex_program::create("$");
  results = cudf::strings::count_re(sv, *prog);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);

  expected = cudf::test::fixed_width_column_wrapper<int32_t>({0, 0, 1, 0});
  prog     = cudf::strings::regex_program::create("^$");
  results  = cudf::strings::count_re(sv, *prog);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);

  expected = cudf::test::fixed_width_column_wrapper<int32_t>({2, 2, 0, 2});
  prog     = cudf::strings::regex_program::create("\\b");
  results  = cudf::strings::count_re(sv, *prog);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);

  expected = cudf::test::fixed_width_column_wrapper<int32_t>({4, 4, 1, 2});
  prog     = cudf::strings::regex_program::create("\\B");
  results  = cudf::strings::count_re(sv, *prog);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
}

TEST_F(StringsContainsTests, FixedQuantifier)
{
  auto input = cudf::test::strings_column_wrapper({"a", "aa", "aaa", "aaaa", "aaaaa", "aaaaaa"});
  auto sv    = cudf::strings_column_view(input);

  {
    // exact match
    auto pattern = std::string("a{3}");
    cudf::test::fixed_width_column_wrapper<int32_t> expected({0, 0, 1, 1, 1, 2});
    auto prog    = cudf::strings::regex_program::create(pattern);
    auto results = cudf::strings::count_re(sv, *prog);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
  }
  {
    // range match (greedy quantifier)
    auto pattern = std::string("a{3,5}");
    cudf::test::fixed_width_column_wrapper<int32_t> expected({0, 0, 1, 1, 1, 1});
    auto prog    = cudf::strings::regex_program::create(pattern);
    auto results = cudf::strings::count_re(sv, *prog);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
  }
  {
    // minimum match (greedy quantifier)
    auto pattern = std::string("a{2,}");
    cudf::test::fixed_width_column_wrapper<int32_t> expected({0, 1, 1, 1, 1, 1});
    auto prog    = cudf::strings::regex_program::create(pattern);
    auto results = cudf::strings::count_re(sv, *prog);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
  }
  {
    // range match (lazy quantifier)
    auto pattern = std::string("a{2,4}?");
    cudf::test::fixed_width_column_wrapper<int32_t> expected({0, 1, 1, 2, 2, 3});
    auto prog    = cudf::strings::regex_program::create(pattern);
    auto results = cudf::strings::count_re(sv, *prog);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
  }
  {
    // minimum match (lazy quantifier)
    auto pattern = std::string("a{1,}?");
    cudf::test::fixed_width_column_wrapper<int32_t> expected({1, 2, 3, 4, 5, 6});
    auto prog    = cudf::strings::regex_program::create(pattern);
    auto results = cudf::strings::count_re(sv, *prog);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
  }
  {
    // zero match
    auto pattern = std::string("aaaa{0}");
    cudf::test::fixed_width_column_wrapper<int32_t> expected({0, 0, 1, 1, 1, 2});
    auto prog    = cudf::strings::regex_program::create(pattern);
    auto results = cudf::strings::count_re(sv, *prog);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
  }
  {
    // poorly formed
    auto pattern = std::string("aaaa{n,m}");
    cudf::test::fixed_width_column_wrapper<int32_t> expected({0, 0, 0, 0, 0, 0});
    auto prog    = cudf::strings::regex_program::create(pattern);
    auto results = cudf::strings::count_re(sv, *prog);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
  }
}

TEST_F(StringsContainsTests, ZeroRangeQuantifier)
{
  EXPECT_NO_THROW(cudf::strings::regex_program::create("a{0}"));
  EXPECT_NO_THROW(cudf::strings::regex_program::create("a{0,1}"));
  EXPECT_NO_THROW(cudf::strings::regex_program::create("a{0,}"));
  EXPECT_NO_THROW(cudf::strings::regex_program::create("(ab){0}"));
  EXPECT_NO_THROW(cudf::strings::regex_program::create("(ab){0,1}"));
  EXPECT_NO_THROW(cudf::strings::regex_program::create("(ab){0,}"));

  auto input = cudf::test::strings_column_wrapper({"a", "", "abc", "XYAZ", "ABC", "ZYXA"});
  auto sv    = cudf::strings_column_view(input);

  auto pattern = std::string("A{0,}");  // should match everyting
  auto prog    = cudf::strings::regex_program::create(pattern);

  {
    auto expected = cudf::test::fixed_width_column_wrapper<bool>({1, 1, 1, 1, 1, 1});
    auto results  = cudf::strings::contains_re(sv, *prog);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
  }
  {
    auto expected = cudf::test::fixed_width_column_wrapper<cudf::size_type>({2, 1, 4, 5, 4, 5});
    auto results  = cudf::strings::count_re(sv, *prog);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
  }

  pattern = std::string("(?:ab){0,3}");
  prog    = cudf::strings::regex_program::create(pattern);

  {
    auto expected = cudf::test::fixed_width_column_wrapper<bool>({1, 1, 1, 1, 1, 1});
    auto results  = cudf::strings::contains_re(sv, *prog);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
  }
  {
    auto expected = cudf::test::fixed_width_column_wrapper<cudf::size_type>({2, 1, 3, 5, 4, 5});
    auto results  = cudf::strings::count_re(sv, *prog);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
  }
}

TEST_F(StringsContainsTests, NestedQuantifier)
{
  auto input   = cudf::test::strings_column_wrapper({"TEST12 1111 2222 3333 4444 5555",
                                                     "0000 AAAA 9999 BBBB 8888",
                                                     "7777 6666 4444 3333",
                                                     "12345 3333 4444 1111 ABCD"});
  auto sv      = cudf::strings_column_view(input);
  auto pattern = std::string(R"((\d{4}\s){4})");
  cudf::test::fixed_width_column_wrapper<bool> expected({true, false, false, true});
  auto prog    = cudf::strings::regex_program::create(pattern);
  auto results = cudf::strings::contains_re(sv, *prog);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
}

TEST_F(StringsContainsTests, DeeplyNestedNoStackOverflow)
{
  // A pattern with very deep group nesting but only a single character-consuming
  // position.  It passes the Glushkov state cap (1 position) yet forces the
  // compiler's ε-closure traversal to walk a very long ε-chain.
  int32_t const depth = 100000;
  std::string pattern;
  pattern.reserve(static_cast<size_t>(depth) * 3 + 1 + static_cast<size_t>(depth));
  for (int32_t i = 0; i < depth; ++i) {
    pattern += "(?:";
  }
  pattern += "a";
  for (int32_t i = 0; i < depth; ++i) {
    pattern += ")";
  }

  auto input = cudf::test::strings_column_wrapper({"a", "b", "aaa", ""});
  auto sv    = cudf::strings_column_view(input);

  // The pattern matches any row containing 'a'.
  cudf::test::fixed_width_column_wrapper<bool> expected({true, false, true, false});
  auto prog    = cudf::strings::regex_program::create(pattern);
  auto results = cudf::strings::contains_re(sv, *prog);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
}

TEST_F(StringsContainsTests, QuantifierErrors)
{
  EXPECT_THROW(cudf::strings::regex_program::create("^+"), cudf::logic_error);
  EXPECT_THROW(cudf::strings::regex_program::create("$+"), cudf::logic_error);
  EXPECT_THROW(cudf::strings::regex_program::create("(^)+"), cudf::logic_error);
  EXPECT_THROW(cudf::strings::regex_program::create("($)+"), cudf::logic_error);
  EXPECT_THROW(cudf::strings::regex_program::create("\\A+"), cudf::logic_error);
  EXPECT_THROW(cudf::strings::regex_program::create("\\Z+"), cudf::logic_error);
  EXPECT_THROW(cudf::strings::regex_program::create("(\\A)+"), cudf::logic_error);
  EXPECT_THROW(cudf::strings::regex_program::create("(\\Z)+"), cudf::logic_error);

  EXPECT_THROW(cudf::strings::regex_program::create("(^($))+"), cudf::logic_error);
  EXPECT_NO_THROW(cudf::strings::regex_program::create("(^a($))+"));
  EXPECT_NO_THROW(cudf::strings::regex_program::create("(^(a$))+"));
}

TEST_F(StringsContainsTests, OverlappedClasses)
{
  auto input = cudf::test::strings_column_wrapper({"abcdefg", "defghí", "", "éééééé", "ghijkl"});
  auto sv    = cudf::strings_column_view(input);

  {
    auto pattern = std::string("[e-gb-da-c]");
    cudf::test::fixed_width_column_wrapper<int32_t> expected({7, 4, 0, 0, 1});
    auto prog    = cudf::strings::regex_program::create(pattern);
    auto results = cudf::strings::count_re(sv, *prog);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
  }
  {
    auto pattern = std::string("[á-éê-ú]");
    cudf::test::fixed_width_column_wrapper<int32_t> expected({0, 1, 0, 6, 0});
    auto prog    = cudf::strings::regex_program::create(pattern);
    auto results = cudf::strings::count_re(sv, *prog);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
  }
}

TEST_F(StringsContainsTests, NegatedClasses)
{
  auto input = cudf::test::strings_column_wrapper({"abcdefg", "def\tghí", "", "éeé\néeé", "ABC"});
  auto sv    = cudf::strings_column_view(input);

  {
    auto pattern = std::string("[^a-f]");
    cudf::test::fixed_width_column_wrapper<int32_t> expected({1, 4, 0, 5, 3});
    auto prog    = cudf::strings::regex_program::create(pattern);
    auto results = cudf::strings::count_re(sv, *prog);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
  }
  {
    auto pattern = std::string("[^a-eá-é]");
    cudf::test::fixed_width_column_wrapper<int32_t> expected({2, 5, 0, 1, 3});
    auto prog    = cudf::strings::regex_program::create(pattern);
    auto results = cudf::strings::count_re(sv, *prog);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
  }
}

TEST_F(StringsContainsTests, IncompleteClassesRange)
{
  auto input = cudf::test::strings_column_wrapper({"abc-def", "---", "", "ghijkl", "-wxyz-"});
  auto sv    = cudf::strings_column_view(input);

  {
    auto expected = cudf::test::fixed_width_column_wrapper<bool>({1, 0, 0, 1, 1});
    auto prog     = cudf::strings::regex_program::create("[a-z]");
    auto results  = cudf::strings::contains_re(sv, *prog);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);

    expected = cudf::test::fixed_width_column_wrapper<bool>({1, 1, 0, 1, 1});
    prog     = cudf::strings::regex_program::create("[a-m-z]");  // same as [a-mz-]
    results  = cudf::strings::contains_re(sv, *prog);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);

    expected = cudf::test::fixed_width_column_wrapper<bool>({1, 1, 0, 0, 1});
    prog     = cudf::strings::regex_program::create("[a-f-q-z]");  // same as [a-fq-z-]
    results  = cudf::strings::contains_re(sv, *prog);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);

    expected = cudf::test::fixed_width_column_wrapper<bool>({1, 1, 0, 1, 1});
    prog     = cudf::strings::regex_program::create("[g-g-z]");  // same as [gz-]
    results  = cudf::strings::contains_re(sv, *prog);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
  }
  {
    cudf::test::fixed_width_column_wrapper<bool> expected({1, 1, 0, 1, 1});
    auto prog    = cudf::strings::regex_program::create("[g-]");
    auto results = cudf::strings::contains_re(sv, *prog);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);

    prog    = cudf::strings::regex_program::create("[-k]");
    results = cudf::strings::contains_re(sv, *prog);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
  }
  {
    cudf::test::fixed_width_column_wrapper<bool> expected({1, 1, 0, 0, 1});
    auto prog    = cudf::strings::regex_program::create("[-]");
    auto results = cudf::strings::contains_re(sv, *prog);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
    prog    = cudf::strings::regex_program::create("[+--]");
    results = cudf::strings::contains_re(sv, *prog);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);

    prog    = cudf::strings::regex_program::create("[a-c-]");
    results = cudf::strings::contains_re(sv, *prog);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
    prog    = cudf::strings::regex_program::create("[-d-f]");
    results = cudf::strings::contains_re(sv, *prog);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
  }
}

TEST_F(StringsContainsTests, MultiLine)
{
  auto input = cudf::test::strings_column_wrapper(
    {"abé\nfff\nabé", "fff\nabé\nlll", "abé", "", "abé\n", "abe\nabé\n"});
  auto view = cudf::strings_column_view(input);

  auto pattern = std::string("^abé$");
  auto prog    = cudf::strings::regex_program::create(pattern);
  auto prog_ml =
    cudf::strings::regex_program::create(pattern, cudf::strings::regex_flags::MULTILINE);

  auto expected_contains = cudf::test::fixed_width_column_wrapper<bool>({1, 1, 1, 0, 1, 1});
  auto results           = cudf::strings::contains_re(view, *prog_ml);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*results, expected_contains);
  expected_contains = cudf::test::fixed_width_column_wrapper<bool>({0, 0, 1, 0, 1, 0});
  results           = cudf::strings::contains_re(view, *prog);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*results, expected_contains);

  auto expected_matches = cudf::test::fixed_width_column_wrapper<bool>({1, 0, 1, 0, 1, 0});
  results               = cudf::strings::matches_re(view, *prog_ml);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*results, expected_matches);
  expected_matches = cudf::test::fixed_width_column_wrapper<bool>({0, 0, 1, 0, 1, 0});
  results          = cudf::strings::matches_re(view, *prog);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*results, expected_matches);

  auto expected_count = cudf::test::fixed_width_column_wrapper<int32_t>({2, 1, 1, 0, 1, 1});
  results             = cudf::strings::count_re(view, *prog_ml);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*results, expected_count);
  expected_count = cudf::test::fixed_width_column_wrapper<int32_t>({0, 0, 1, 0, 1, 0});
  results        = cudf::strings::count_re(view, *prog);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*results, expected_count);
}

TEST_F(StringsContainsTests, SpecialNewLines)
{
  auto input = cudf::test::strings_column_wrapper({"zzé" LINE_SEPARATOR "qqq" NEXT_LINE "zzé",
                                                   "qqq\rzzé" LINE_SEPARATOR "lll",
                                                   "zzé",
                                                   "",
                                                   "zzé" PARAGRAPH_SEPARATOR,
                                                   "abc\nzzé" NEXT_LINE});
  auto view  = cudf::strings_column_view(input);

  auto pattern = std::string("^zzé$");
  auto prog =
    cudf::strings::regex_program::create(pattern, cudf::strings::regex_flags::EXT_NEWLINE);
  auto ml_flags = static_cast<cudf::strings::regex_flags>(cudf::strings::regex_flags::EXT_NEWLINE |
                                                          cudf::strings::regex_flags::MULTILINE);
  auto prog_ml  = cudf::strings::regex_program::create(pattern, ml_flags);

  auto expected = cudf::test::fixed_width_column_wrapper<bool>({0, 0, 1, 0, 1, 0});
  auto results  = cudf::strings::contains_re(view, *prog);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
  expected = cudf::test::fixed_width_column_wrapper<bool>({1, 1, 1, 0, 1, 1});
  results  = cudf::strings::contains_re(view, *prog_ml);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);

  expected = cudf::test::fixed_width_column_wrapper<bool>({0, 0, 1, 0, 1, 0});
  results  = cudf::strings::matches_re(view, *prog);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
  expected = cudf::test::fixed_width_column_wrapper<bool>({1, 0, 1, 0, 1, 0});
  results  = cudf::strings::matches_re(view, *prog_ml);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);

  auto counts = cudf::test::fixed_width_column_wrapper<int32_t>({0, 0, 1, 0, 1, 0});
  results     = cudf::strings::count_re(view, *prog);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, counts);
  counts  = cudf::test::fixed_width_column_wrapper<int32_t>({2, 1, 1, 0, 1, 1});
  results = cudf::strings::count_re(view, *prog_ml);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, counts);

  pattern  = std::string("q.*l");
  prog     = cudf::strings::regex_program::create(pattern);
  expected = cudf::test::fixed_width_column_wrapper<bool>({0, 1, 0, 0, 0, 0});
  results  = cudf::strings::contains_re(view, *prog);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
  // inst ANY will stop matching on first 'newline' and so should not match anything here
  prog     = cudf::strings::regex_program::create(pattern, cudf::strings::regex_flags::EXT_NEWLINE);
  expected = cudf::test::fixed_width_column_wrapper<bool>({0, 0, 0, 0, 0, 0});
  results  = cudf::strings::contains_re(view, *prog);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
  // including the DOTALL flag accepts the newline characters
  auto dot_flags = static_cast<cudf::strings::regex_flags>(cudf::strings::regex_flags::EXT_NEWLINE |
                                                           cudf::strings::regex_flags::DOTALL);
  prog           = cudf::strings::regex_program::create(pattern, dot_flags);
  expected       = cudf::test::fixed_width_column_wrapper<bool>({0, 1, 0, 0, 0, 0});
  results        = cudf::strings::contains_re(view, *prog);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
}

TEST_F(StringsContainsTests, EndOfString)
{
  auto input = cudf::test::strings_column_wrapper(
    {"abé\nfff\nabé", "fff\nabé\nlll", "abé", "", "abé\n", "abe\nabé\n"});
  auto view = cudf::strings_column_view(input);

  auto pattern = std::string("\\Aabé\\Z");
  auto prog    = cudf::strings::regex_program::create(pattern);
  auto prog_ml =
    cudf::strings::regex_program::create(pattern, cudf::strings::regex_flags::MULTILINE);

  auto results  = cudf::strings::contains_re(view, *prog);
  auto expected = cudf::test::fixed_width_column_wrapper<bool>({0, 0, 1, 0, 0, 0});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*results, expected);
  results = cudf::strings::contains_re(view, *prog_ml);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*results, expected);

  results = cudf::strings::matches_re(view, *prog);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*results, expected);
  results = cudf::strings::matches_re(view, *prog_ml);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*results, expected);

  results             = cudf::strings::count_re(view, *prog);
  auto expected_count = cudf::test::fixed_width_column_wrapper<int32_t>({0, 0, 1, 0, 0, 0});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*results, expected_count);
  results = cudf::strings::count_re(view, *prog_ml);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*results, expected_count);

  // \z is an alias of \Z
  pattern  = std::string("abé\\z");
  prog     = cudf::strings::regex_program::create(pattern);
  prog_ml  = cudf::strings::regex_program::create(pattern, cudf::strings::regex_flags::MULTILINE);
  expected = cudf::test::fixed_width_column_wrapper<bool>({1, 0, 1, 0, 0, 0});
  results  = cudf::strings::contains_re(view, *prog);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*results, expected);
  results = cudf::strings::contains_re(view, *prog_ml);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*results, expected);

  pattern  = std::string("abé$");
  prog     = cudf::strings::regex_program::create(pattern);
  expected = cudf::test::fixed_width_column_wrapper<bool>({1, 0, 1, 0, 1, 1});
  results  = cudf::strings::contains_re(view, *prog);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*results, expected);
  prog_ml  = cudf::strings::regex_program::create(pattern, cudf::strings::regex_flags::MULTILINE);
  expected = cudf::test::fixed_width_column_wrapper<bool>({1, 1, 1, 0, 1, 1});
  results  = cudf::strings::contains_re(view, *prog_ml);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*results, expected);
}

TEST_F(StringsContainsTests, DotAll)
{
  auto input = cudf::test::strings_column_wrapper({"abc\nfa\nef", "fff\nabbc\nfff", "abcdef", ""});
  auto view  = cudf::strings_column_view(input);

  auto pattern = std::string("a.*f");
  auto prog    = cudf::strings::regex_program::create(pattern);
  auto prog_dotall =
    cudf::strings::regex_program::create(pattern, cudf::strings::regex_flags::DOTALL);

  auto expected_contains = cudf::test::fixed_width_column_wrapper<bool>({1, 1, 1, 0});
  auto results           = cudf::strings::contains_re(view, *prog_dotall);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*results, expected_contains);
  expected_contains = cudf::test::fixed_width_column_wrapper<bool>({0, 0, 1, 0});
  results           = cudf::strings::contains_re(view, *prog);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*results, expected_contains);

  auto expected_matches = cudf::test::fixed_width_column_wrapper<bool>({1, 0, 1, 0});
  results               = cudf::strings::matches_re(view, *prog_dotall);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*results, expected_matches);
  expected_matches = cudf::test::fixed_width_column_wrapper<bool>({0, 0, 1, 0});
  results          = cudf::strings::matches_re(view, *prog);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*results, expected_matches);

  pattern     = std::string("a.*?f");
  prog        = cudf::strings::regex_program::create(pattern);
  prog_dotall = cudf::strings::regex_program::create(pattern, cudf::strings::regex_flags::DOTALL);

  auto expected_count = cudf::test::fixed_width_column_wrapper<int32_t>({2, 1, 1, 0});
  results             = cudf::strings::count_re(view, *prog_dotall);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*results, expected_count);
  expected_count = cudf::test::fixed_width_column_wrapper<int32_t>({0, 0, 1, 0});
  results        = cudf::strings::count_re(view, *prog);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*results, expected_count);

  auto both_flags = static_cast<cudf::strings::regex_flags>(cudf::strings::regex_flags::DOTALL |
                                                            cudf::strings::regex_flags::MULTILINE);
  expected_count  = cudf::test::fixed_width_column_wrapper<int32_t>({2, 1, 1, 0});
  auto prog_both  = cudf::strings::regex_program::create(pattern, both_flags);
  results         = cudf::strings::count_re(view, *prog_both);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*results, expected_count);
}

TEST_F(StringsContainsTests, ASCII)
{
  auto input = cudf::test::strings_column_wrapper({"ab_c \t\f\r 12", "áé 　❽❽", "aZ ❽4", "XYZ　8"});
  auto view  = cudf::strings_column_view(input);

  std::array patterns = {R"(\w+[\s]+\d+)",
                         R"([^\W]+\s+[^\D]+)",
                         R"([\w]+[^\S]+[\d]+)",
                         R"([\w]+\s+[\d]+)",
                         R"(\w+\s+\d+)"};

  for (auto ptn : patterns) {
    auto expected_contains = cudf::test::fixed_width_column_wrapper<bool>({1, 0, 0, 0});
    auto prog    = cudf::strings::regex_program::create(ptn, cudf::strings::regex_flags::ASCII);
    auto results = cudf::strings::contains_re(view, *prog);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*results, expected_contains);

    expected_contains = cudf::test::fixed_width_column_wrapper<bool>({1, 1, 1, 1});
    prog              = cudf::strings::regex_program::create(ptn);
    results           = cudf::strings::contains_re(view, *prog);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*results, expected_contains);
  }
}

TEST_F(StringsContainsTests, CountASCII)
{
  auto input =
    cudf::test::strings_column_wrapper({"ab_c \t\f\r 12", "á_é 　❽❽", "aZ ❽4", "XYZ　8"});
  auto view = cudf::strings_column_view(input);

  auto prog     = cudf::strings::regex_program::create(R"(\w)", cudf::strings::regex_flags::ASCII);
  auto results  = cudf::strings::count_re(view, *prog);
  auto expected = cudf::test::fixed_width_column_wrapper<cudf::size_type>({6, 1, 3, 4});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*results, expected);
  prog     = cudf::strings::regex_program::create(R"(\W)", cudf::strings::regex_flags::ASCII);
  results  = cudf::strings::count_re(view, *prog);
  expected = cudf::test::fixed_width_column_wrapper<cudf::size_type>({5, 6, 2, 1});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*results, expected);
  prog     = cudf::strings::regex_program::create(R"(\d)", cudf::strings::regex_flags::ASCII);
  results  = cudf::strings::count_re(view, *prog);
  expected = cudf::test::fixed_width_column_wrapper<cudf::size_type>({2, 0, 1, 1});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*results, expected);
  prog     = cudf::strings::regex_program::create(R"(\D)", cudf::strings::regex_flags::ASCII);
  results  = cudf::strings::count_re(view, *prog);
  expected = cudf::test::fixed_width_column_wrapper<cudf::size_type>({9, 7, 4, 4});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*results, expected);
  prog     = cudf::strings::regex_program::create(R"(\s)", cudf::strings::regex_flags::ASCII);
  results  = cudf::strings::count_re(view, *prog);
  expected = cudf::test::fixed_width_column_wrapper<cudf::size_type>({5, 1, 1, 0});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*results, expected);
  prog     = cudf::strings::regex_program::create(R"(\S)", cudf::strings::regex_flags::ASCII);
  results  = cudf::strings::count_re(view, *prog);
  expected = cudf::test::fixed_width_column_wrapper<cudf::size_type>({6, 6, 4, 5});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*results, expected);
}

TEST_F(StringsContainsTests, SpaceASCII)
{
  // \s with ASCII matches only [\t\n\x0B\f\r ] and not other control or non-ASCII spaces
  auto input = cudf::test::strings_column_wrapper(
    {"\t\n\v\f\r ", "\x08\x0e\x1c\x1f", "a b", "", "é\u00a0\u3000"});
  auto view = cudf::strings_column_view(input);

  auto const ascii   = cudf::strings::regex_flags::ASCII;
  auto expected_s    = cudf::test::fixed_width_column_wrapper<cudf::size_type>({6, 0, 1, 0, 0});
  auto expected_nots = cudf::test::fixed_width_column_wrapper<cudf::size_type>({0, 4, 2, 0, 3});
  for (auto ptn : {R"(\s)", R"([\s])", R"([^\S])"}) {
    auto prog    = cudf::strings::regex_program::create(ptn, ascii);
    auto results = cudf::strings::count_re(view, *prog);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*results, expected_s);
  }
  for (auto ptn : {R"(\S)", R"([\S])", R"([^\s])"}) {
    auto prog    = cudf::strings::regex_program::create(ptn, ascii);
    auto results = cudf::strings::count_re(view, *prog);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*results, expected_nots);
  }
}

TEST_F(StringsContainsTests, WordBoundaryASCII)
{
  auto input = cudf::test::strings_column_wrapper(
    {"café", "café au lait", "naïve", "éa", "aé", "é", "a é", "日本"});
  auto view = cudf::strings_column_view(input);

  auto const ascii = cudf::strings::regex_flags::ASCII;

  auto prog     = cudf::strings::regex_program::create(R"(\bcaf\b)", ascii);
  auto results  = cudf::strings::contains_re(view, *prog);
  auto expected = cudf::test::fixed_width_column_wrapper<bool>({1, 1, 0, 0, 0, 0, 0, 0});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*results, expected);
  prog     = cudf::strings::regex_program::create(R"(\bcaf\b)");
  results  = cudf::strings::contains_re(view, *prog);
  expected = cudf::test::fixed_width_column_wrapper<bool>({0, 0, 0, 0, 0, 0, 0, 0});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*results, expected);

  prog     = cudf::strings::regex_program::create(R"(a\b)", ascii);
  results  = cudf::strings::contains_re(view, *prog);
  expected = cudf::test::fixed_width_column_wrapper<bool>({0, 0, 1, 1, 1, 0, 1, 0});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*results, expected);
  prog     = cudf::strings::regex_program::create(R"(a\b)");
  results  = cudf::strings::contains_re(view, *prog);
  expected = cudf::test::fixed_width_column_wrapper<bool>({0, 0, 0, 1, 0, 0, 1, 0});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*results, expected);

  prog     = cudf::strings::regex_program::create(R"(\Bé)", ascii);
  results  = cudf::strings::contains_re(view, *prog);
  expected = cudf::test::fixed_width_column_wrapper<bool>({0, 0, 0, 1, 0, 1, 1, 0});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*results, expected);
  prog     = cudf::strings::regex_program::create(R"(\Bé)");
  results  = cudf::strings::contains_re(view, *prog);
  expected = cudf::test::fixed_width_column_wrapper<bool>({1, 1, 0, 0, 1, 0, 0, 0});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*results, expected);

  prog        = cudf::strings::regex_program::create(R"(\b)", ascii);
  auto counts = cudf::strings::count_re(view, *prog);
  auto expected_count =
    cudf::test::fixed_width_column_wrapper<cudf::size_type>({2, 6, 4, 2, 2, 0, 2, 0});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*counts, expected_count);
}

TEST_F(StringsContainsTests, IgnoreCase)
{
  auto input = cudf::test::strings_column_wrapper({"abc", "ABC", "aBc", "123áéſ", "ÁÉS123"});
  auto view  = cudf::strings_column_view(input);

  auto expected = cudf::test::fixed_width_column_wrapper<bool>({1, 1, 1, 0, 0});
  auto prog = cudf::strings::regex_program::create("abc", cudf::strings::regex_flags::IGNORECASE);
  auto results = cudf::strings::contains_re(view, *prog);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*results, expected);

  expected = cudf::test::fixed_width_column_wrapper<bool>({1, 1, 1, 0, 0});
  prog     = cudf::strings::regex_program::create("[a-c]", cudf::strings::regex_flags::IGNORECASE);
  results  = cudf::strings::contains_re(view, *prog);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*results, expected);

  expected = cudf::test::fixed_width_column_wrapper<bool>({0, 0, 0, 1, 1});
  prog     = cudf::strings::regex_program::create("áéſ", cudf::strings::regex_flags::IGNORECASE);
  results  = cudf::strings::contains_re(view, *prog);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*results, expected);

  expected = cudf::test::fixed_width_column_wrapper<bool>({0, 0, 0, 1, 1});
  prog     = cudf::strings::regex_program::create("[á-é]", cudf::strings::regex_flags::IGNORECASE);
  results  = cudf::strings::contains_re(view, *prog);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*results, expected);
}

TEST_F(StringsContainsTests, IgnoreCaseClass)
{
  // U+03A2 is an unassigned code point between the upper case Greek letters
  auto input = cudf::test::strings_column_wrapper(
    {"k", "K", "à", "À", "ÿ", "Ÿ", "Ā", "÷", "σ", "Σ", "x", "\u03a2"});
  auto view = cudf::strings_column_view(input);

  // single character in a class
  auto prog    = cudf::strings::regex_program::create("(?i)[k]");
  auto results = cudf::strings::contains_re(view, *prog);
  auto expected =
    cudf::test::fixed_width_column_wrapper<bool>({1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*results, expected);
  prog    = cudf::strings::regex_program::create("[k]", cudf::strings::regex_flags::IGNORECASE);
  results = cudf::strings::contains_re(view, *prog);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*results, expected);

  prog     = cudf::strings::regex_program::create("(?i)[^k]");
  results  = cudf::strings::contains_re(view, *prog);
  expected = cudf::test::fixed_width_column_wrapper<bool>({0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*results, expected);

  // each character in a range is case-swapped individually:
  // the opposite case of [à-ÿ] includes Ÿ (U+0178) but not the characters between À and Ÿ
  prog     = cudf::strings::regex_program::create("(?i)[à-ÿ]");
  results  = cudf::strings::contains_re(view, *prog);
  expected = cudf::test::fixed_width_column_wrapper<bool>({0, 0, 1, 1, 1, 1, 0, 1, 0, 0, 0, 0});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*results, expected);

  prog     = cudf::strings::regex_program::create("(?i)[α-ω]");
  results  = cudf::strings::contains_re(view, *prog);
  expected = cudf::test::fixed_width_column_wrapper<bool>({0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*results, expected);
}

TEST_F(StringsContainsTests, InlineFlags)
{
  auto input = cudf::test::strings_column_wrapper(
    {"abc", "ABC", "aBc", "Abc", "aBC", "xyz\nABC", "abc\ndef", "a\nf", ""});
  auto view = cudf::strings_column_view(input);

  // inline flags at the start of the pattern should match the equivalent regex_flags
  using flags_t = cudf::strings::regex_flags;
  std::vector<std::tuple<std::string, std::string, flags_t>> const tests{
    {"(?i)abc", "abc", flags_t::IGNORECASE},
    {"(?i)[a-c]+$", "[a-c]+$", flags_t::IGNORECASE},
    {"(?m)^ABC$", "^ABC$", flags_t::MULTILINE},
    {"(?m)^ABC", "^ABC", flags_t::MULTILINE},
    {"(?s)a.*f", "a.*f", flags_t::DOTALL},
    {"(?im)^abc$", "^abc$", static_cast<flags_t>(flags_t::IGNORECASE | flags_t::MULTILINE)},
    {"(?i)(?s)a.*F", "a.*F", static_cast<flags_t>(flags_t::IGNORECASE | flags_t::DOTALL)},
    {"(?i)abc", "(?i)abc", flags_t::IGNORECASE},
    {"(?s)", "", flags_t::DOTALL},
    {"(?i)(?m)", "", static_cast<flags_t>(flags_t::IGNORECASE | flags_t::MULTILINE)},
  };
  for (auto const& [inline_ptn, ptn, flags] : tests) {
    auto prog_inline = cudf::strings::regex_program::create(inline_ptn);
    auto prog        = cudf::strings::regex_program::create(ptn, flags);
    auto results     = cudf::strings::contains_re(view, *prog_inline);
    auto expected    = cudf::strings::contains_re(view, *prog);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, *expected);
    results  = cudf::strings::matches_re(view, *prog_inline);
    expected = cudf::strings::matches_re(view, *prog);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, *expected);
    results  = cudf::strings::count_re(view, *prog_inline);
    expected = cudf::strings::count_re(view, *prog);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, *expected);
  }

  // inline flags in the middle of the pattern apply to the remainder of the enclosing group
  auto prog     = cudf::strings::regex_program::create("a(?i)bc");
  auto results  = cudf::strings::contains_re(view, *prog);
  auto expected = cudf::test::fixed_width_column_wrapper<bool>({1, 0, 1, 0, 1, 0, 1, 0, 0});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*results, expected);

  prog     = cudf::strings::regex_program::create("(a(?i)b)c");
  results  = cudf::strings::contains_re(view, *prog);
  expected = cudf::test::fixed_width_column_wrapper<bool>({1, 0, 1, 0, 0, 0, 1, 0, 0});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*results, expected);

  prog     = cudf::strings::regex_program::create("(?i:a)bc");
  results  = cudf::strings::contains_re(view, *prog);
  expected = cudf::test::fixed_width_column_wrapper<bool>({1, 0, 0, 1, 0, 0, 1, 0, 0});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*results, expected);

  prog     = cudf::strings::regex_program::create("(?:x|a(?i)B)c");
  results  = cudf::strings::contains_re(view, *prog);
  expected = cudf::test::fixed_width_column_wrapper<bool>({1, 0, 1, 0, 0, 0, 1, 0, 0});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*results, expected);

  prog    = cudf::strings::regex_program::create("ABC|(?i)abc");
  results = cudf::strings::count_re(view, *prog);
  auto expected_count =
    cudf::test::fixed_width_column_wrapper<int32_t>({1, 1, 1, 1, 1, 1, 1, 0, 0});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*results, expected_count);

  prog     = cudf::strings::regex_program::create("c(?m)$");
  results  = cudf::strings::contains_re(view, *prog);
  expected = cudf::test::fixed_width_column_wrapper<bool>({1, 0, 1, 1, 0, 0, 1, 0, 0});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*results, expected);

  prog     = cudf::strings::regex_program::create("a(?s:.)f");
  results  = cudf::strings::contains_re(view, *prog);
  expected = cudf::test::fixed_width_column_wrapper<bool>({0, 0, 0, 0, 0, 0, 0, 1, 0});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*results, expected);

  // flags after a '-' are turned off for the remainder of the enclosing group
  prog     = cudf::strings::regex_program::create("(?i)a(?-i)bc");
  results  = cudf::strings::contains_re(view, *prog);
  expected = cudf::test::fixed_width_column_wrapper<bool>({1, 0, 0, 1, 0, 0, 1, 0, 0});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*results, expected);

  prog     = cudf::strings::regex_program::create("(?i)ab(?-i:c)");
  results  = cudf::strings::contains_re(view, *prog);
  expected = cudf::test::fixed_width_column_wrapper<bool>({1, 0, 1, 1, 0, 0, 1, 0, 0});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*results, expected);

  // turning off a flag given to regex_program::create
  prog     = cudf::strings::regex_program::create("a(?-i)bc", flags_t::IGNORECASE);
  results  = cudf::strings::contains_re(view, *prog);
  expected = cudf::test::fixed_width_column_wrapper<bool>({1, 0, 0, 1, 0, 0, 1, 0, 0});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*results, expected);

  // the flag is restored at the end of the enclosing group
  prog     = cudf::strings::regex_program::create("(a(?-i)b)c", flags_t::IGNORECASE);
  results  = cudf::strings::contains_re(view, *prog);
  expected = cudf::test::fixed_width_column_wrapper<bool>({1, 0, 0, 1, 0, 0, 1, 0, 0});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*results, expected);
  prog    = cudf::strings::regex_program::create("(?:a(?-i)b)C", flags_t::IGNORECASE);
  results = cudf::strings::contains_re(view, *prog);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*results, expected);

  prog     = cudf::strings::regex_program::create("a(?-s).f", flags_t::DOTALL);
  results  = cudf::strings::contains_re(view, *prog);
  expected = cudf::test::fixed_width_column_wrapper<bool>({0, 0, 0, 0, 0, 0, 0, 0, 0});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*results, expected);

  prog     = cudf::strings::regex_program::create("(?m-i)^ABC$", flags_t::IGNORECASE);
  results  = cudf::strings::contains_re(view, *prog);
  expected = cudf::test::fixed_width_column_wrapper<bool>({0, 1, 0, 0, 0, 1, 0, 0, 0});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*results, expected);

  prog     = cudf::strings::regex_program::create("(?m)C$(?-m)", flags_t::DEFAULT);
  results  = cudf::strings::contains_re(view, *prog);
  expected = cudf::test::fixed_width_column_wrapper<bool>({0, 1, 0, 0, 1, 1, 0, 0, 0});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*results, expected);

  prog     = cudf::strings::regex_program::create("(?-m)^ABC$", flags_t::MULTILINE);
  results  = cudf::strings::contains_re(view, *prog);
  expected = cudf::test::fixed_width_column_wrapper<bool>({0, 1, 0, 0, 0, 0, 0, 0, 0});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*results, expected);

  // many consecutive flag-only groups should not exhaust the host stack
  std::string pattern;
  for (int32_t i = 0; i < 100000; ++i) {
    pattern += "(?i)";
  }
  pattern += "abc";
  prog     = cudf::strings::regex_program::create(pattern);
  results  = cudf::strings::contains_re(view, *prog);
  expected = cudf::test::fixed_width_column_wrapper<bool>({1, 1, 1, 1, 1, 1, 1, 0, 0});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*results, expected);

  // unsupported inline flags
  EXPECT_THROW(cudf::strings::regex_program::create("(?x)abc"), cudf::logic_error);
  EXPECT_THROW(cudf::strings::regex_program::create("(?-)abc"), cudf::logic_error);
  EXPECT_THROW(cudf::strings::regex_program::create("(?i-)abc"), cudf::logic_error);
  EXPECT_THROW(cudf::strings::regex_program::create("(?-i-s)abc"), cudf::logic_error);
  EXPECT_THROW(cudf::strings::regex_program::create("(?--i)abc"), cudf::logic_error);
  EXPECT_THROW(cudf::strings::regex_program::create("(?-i:abc"), cudf::logic_error);
  EXPECT_THROW(cudf::strings::regex_program::create("(?)abc"), cudf::logic_error);
  EXPECT_THROW(cudf::strings::regex_program::create("(?i)*abc"), cudf::logic_error);
  EXPECT_THROW(cudf::strings::regex_program::create("a(?i)*"), cudf::logic_error);
  EXPECT_THROW(cudf::strings::regex_program::create("a(?i)(?s)+b"), cudf::logic_error);
  EXPECT_THROW(cudf::strings::regex_program::create("a(?m){2}"), cudf::logic_error);
}

TEST_F(StringsContainsTests, MediumRegex)
{
  // This results in 95 regex instructions and falls in the 'medium' range.
  std::string medium_regex =
    "hello @abc @def world The quick brown @fox jumps over the lazy @dog hello "
    "http://www.world.com";
  auto prog = cudf::strings::regex_program::create(medium_regex);

  std::vector<char const*> h_strings{
    "hello @abc @def world The quick brown @fox jumps over the lazy @dog hello "
    "http://www.world.com thats all",
    "1234567890123456789012345678901234567890123456789012345678901234567890123456789012345678901234"
    "5678901234567890",
    "abcdefghijklmnopqrstuvwxyzabcdefghijklmnopqrstuvwxyzabcdefghijklmnopqrstuvwxyzabcdefghijklmnop"
    "qrstuvwxyzabcdefghijklmnopqrstuvwxyzabcdefghijklmnopqrstuvwxyz"};
  cudf::test::strings_column_wrapper strings(h_strings.begin(), h_strings.end());

  auto strings_view = cudf::strings_column_view(strings);
  {
    auto results = cudf::strings::contains_re(strings_view, *prog);
    cudf::test::fixed_width_column_wrapper<bool> expected({true, false, false});
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*results, expected);
  }
  {
    auto results = cudf::strings::matches_re(strings_view, *prog);
    cudf::test::fixed_width_column_wrapper<bool> expected({true, false, false});
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*results, expected);
  }
  {
    auto results = cudf::strings::count_re(strings_view, *prog);
    cudf::test::fixed_width_column_wrapper<int32_t> expected({1, 0, 0});
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*results, expected);
  }
}

TEST_F(StringsContainsTests, LargeRegex)
{
  // This results in 115 regex instructions and falls in the 'large' range.
  std::string large_regex =
    "hello @abc @def world The quick brown @fox jumps over the lazy @dog hello "
    "http://www.world.com I'm here @home zzzz";
  auto prog = cudf::strings::regex_program::create(large_regex);

  std::vector<char const*> h_strings{
    "hello @abc @def world The quick brown @fox jumps over the lazy @dog hello "
    "http://www.world.com I'm here @home zzzz",
    "1234567890123456789012345678901234567890123456789012345678901234567890123456789012345678901234"
    "5678901234567890",
    "abcdefghijklmnopqrstuvwxyzabcdefghijklmnopqrstuvwxyzabcdefghijklmnopqrstuvwxyzabcdefghijklmnop"
    "qrstuvwxyzabcdefghijklmnopqrstuvwxyzabcdefghijklmnopqrstuvwxyz"};
  cudf::test::strings_column_wrapper strings(h_strings.begin(), h_strings.end());

  auto strings_view = cudf::strings_column_view(strings);
  {
    auto results = cudf::strings::contains_re(strings_view, *prog);
    cudf::test::fixed_width_column_wrapper<bool> expected({true, false, false});
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*results, expected);
  }
  {
    auto results = cudf::strings::matches_re(strings_view, *prog);
    cudf::test::fixed_width_column_wrapper<bool> expected({true, false, false});
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*results, expected);
  }
  {
    auto results = cudf::strings::count_re(strings_view, *prog);
    cudf::test::fixed_width_column_wrapper<int32_t> expected({1, 0, 0});
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*results, expected);
  }
}

TEST_F(StringsContainsTests, ExtraLargeRegex)
{
  // This results in 321 regex instructions which is above the 'large' range.
  std::string data(320, '0');
  cudf::test::strings_column_wrapper strings({data, data, data, data, data, "00"});
  auto prog = cudf::strings::regex_program::create(data);

  auto strings_view = cudf::strings_column_view(strings);
  {
    auto results = cudf::strings::contains_re(strings_view, *prog);
    cudf::test::fixed_width_column_wrapper<bool> expected({true, true, true, true, true, false});
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
  }
  {
    auto results = cudf::strings::matches_re(strings_view, *prog);
    cudf::test::fixed_width_column_wrapper<bool> expected({true, true, true, true, true, false});
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
  }
  {
    auto results = cudf::strings::count_re(strings_view, *prog);
    cudf::test::fixed_width_column_wrapper<int32_t> expected({1, 1, 1, 1, 1, 0});
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
  }
}

TEST_F(StringsContainsTests, InstructionCountBoundaries)
{
  cudf::test::strings_column_wrapper strings({"é", "a", "", "éé", ""}, {1, 1, 1, 1, 0});
  auto const strings_view = cudf::strings_column_view(strings);
  cudf::test::fixed_width_column_wrapper<bool> expected_matches({1, 0, 0, 1, 0}, {1, 1, 1, 1, 0});
  cudf::test::fixed_width_column_wrapper<int32_t> expected_counts({1, 0, 0, 2, 0}, {1, 1, 1, 1, 0});

  auto make_pattern = [](int instructions) {
    auto const length = instructions - 3;
    return "(?:.{999}){" + std::to_string(length / 999) + "}.{" + std::to_string(length % 999) +
           "}|é";
  };

  // largest supported program
  {
    auto const prog = cudf::strings::regex_program::create(make_pattern(32767));
    ASSERT_EQ(prog->instructions_count(), 32767);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*cudf::strings::contains_re(strings_view, *prog),
                                   expected_matches);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*cudf::strings::matches_re(strings_view, *prog),
                                   expected_matches);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*cudf::strings::count_re(strings_view, *prog), expected_counts);
  }
  // anything larger is rejected at compile time instead of faulting on the device
  for (auto const instructions : {32768, 65535, 65536, 65537}) {
    SCOPED_TRACE(instructions);
    EXPECT_THROW(cudf::strings::regex_program::create(make_pattern(instructions)),
                 cudf::logic_error);
  }
  // nested counted quantifiers are rejected before expanding them
  for (auto const pattern : {"(?:(?:a{999}){999}){999}",
                             "(?:(?:a{0,999}){0,999}){999}",
                             "(?:(?:a{200}){200}){200}",
                             "((((a){99}){99}){99}){99}"}) {
    SCOPED_TRACE(pattern);
    EXPECT_THROW(cudf::strings::regex_program::create(pattern), cudf::logic_error);
  }
  // nested counted quantifiers within the limit are supported
  EXPECT_EQ(cudf::strings::regex_program::create("(?:(?:a{180}){180})")->instructions_count(),
            32401);
  // a group repeated zero times is removed before its contents are expanded
  EXPECT_EQ(cudf::strings::regex_program::create("(?:(?:a{200}){200}){0}b")->instructions_count(),
            2);
  // deeply nested non-capturing groups do not count toward the limit
  std::string group;
  for (int i = 0; i < 16; ++i) {
    group += "(?:";
  }
  group += "a" + std::string(16, ')');
  EXPECT_EQ(
    cudf::strings::regex_program::create("(?:" + group + "{999}){32}")->instructions_count(),
    31969);
  // capture groups are included in the limit
  std::string capture_group;
  for (int i = 0; i < 16; ++i) {
    capture_group += "(";
  }
  capture_group += "a" + std::string(16, ')');
  EXPECT_THROW(cudf::strings::regex_program::create("(?:" + capture_group + "{999}){32}"),
               cudf::logic_error);
  // groups emptied by an inner zero repeat are not expanded
  EXPECT_EQ(cudf::strings::regex_program::create("(?:(?:(?:(?:a){0}){999}){999}){999}b")
              ->instructions_count(),
            2);
  // unless they contain capture groups, which are still copied
  EXPECT_THROW(cudf::strings::regex_program::create("((((?:a){0}){999}){999}){999}b"),
               cudf::logic_error);
  auto const prog = cudf::strings::regex_program::create("((a{0})){2}(b)");
  cudf::test::strings_column_wrapper input({"xb", "x"});
  auto const results = cudf::strings::extract(cudf::strings_column_view(input), *prog);
  cudf::test::strings_column_wrapper empty({"", ""}, {1, 0});
  cudf::test::strings_column_wrapper last({"b", ""}, {1, 0});
  CUDF_TEST_EXPECT_TABLES_EQUAL(results->view(), cudf::table_view({empty, empty, empty, last}));
}

TEST_F(StringsContainsTests, CrlfLineAnchorExtNewline)
{
  // JDK/Spark treat \r\n as a SINGLE line terminator: '$' matches before the \r and
  // never between the \r and \n. Expected values verified against OpenJDK 17
  // java.util.regex (default == EXT non-multiline; Pattern.MULTILINE == EXT|MULTILINE).
  auto input = cudf::test::strings_column_wrapper(
    {"abc\r\n", "abc\n", "abc\r", "abc", "a\r\nb", "abc\r\n\r\n", "", "abc" NEXT_LINE});
  auto view = cudf::strings_column_view(input);

  auto prog =
    cudf::strings::regex_program::create("^abc$", cudf::strings::regex_flags::EXT_NEWLINE);
  auto both    = static_cast<cudf::strings::regex_flags>(cudf::strings::regex_flags::EXT_NEWLINE |
                                                      cudf::strings::regex_flags::MULTILINE);
  auto prog_ml = cudf::strings::regex_program::create("^abc$", both);

  // Java: ^abc$ EXT(non-ml) = {1,1,1,1,0,0,0,1}
  auto expected = cudf::test::fixed_width_column_wrapper<bool>({1, 1, 1, 1, 0, 0, 0, 1});
  auto results  = cudf::strings::contains_re(view, *prog);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);

  // Java: ^abc$ EXT|MULTILINE = {1,1,1,1,0,1,0,1}
  expected = cudf::test::fixed_width_column_wrapper<bool>({1, 1, 1, 1, 0, 1, 0, 1});
  results  = cudf::strings::contains_re(view, *prog_ml);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
}

TEST_F(StringsContainsTests, CrlfBolAnchorExtNewline)
{
  // Symmetric ^ side: with \r\n as one terminator, multiline ^ matches AFTER the \n,
  // never between the \r and \n. So "^\n" must never match (a \n is never a line start).
  // Verified against OpenJDK 17: contains "(?m)^\n" = false for all of these.
  auto input = cudf::test::strings_column_wrapper({"abc\r\nDEF", "a\r\nb", "ab\rc", "x\ny"});
  auto view  = cudf::strings_column_view(input);
  auto both  = static_cast<cudf::strings::regex_flags>(cudf::strings::regex_flags::EXT_NEWLINE |
                                                      cudf::strings::regex_flags::MULTILINE);
  auto prog  = cudf::strings::regex_program::create("^\n", both);

  auto expected = cudf::test::fixed_width_column_wrapper<bool>({0, 0, 0, 0});
  auto results  = cudf::strings::contains_re(view, *prog);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
}

TEST_F(StringsContainsTests, CrlfEdgeCasesExtNewline)
{
  // Comprehensive \r\n / mixed-terminator coverage across contains/matches/count,
  // both EXT_NEWLINE and EXT_NEWLINE|MULTILINE. All expecteds verified vs OpenJDK 17.
  // Each row bundles every expected outcome for one input, so adding an input or a
  // new regex touches a single row or column instead of 8 parallel arrays.
  struct edge_case {
    char const* s;
    bool abc_anchored_en;     // contains "^abc$"   EXT
    bool abc_anchored_ml;     // contains "^abc$"   EXT|MULTILINE
    bool abc_dollar_matches;  // matches_re "abc$"  EXT  (anchored at start of string)
    int az_dollar_count_en;   // count_re "[a-z]+$" EXT
    int az_dollar_count_ml;   // count_re "[a-z]+$" EXT|MULTILINE
    int az_start_count_ml;    // count_re "^[a-z]+" EXT|MULTILINE
    bool cr_dollar_ml;        // contains "\r$"     EXT|MULTILINE  (never inside \r\n)
    bool start_nl_ml;         // contains "^\n"     EXT|MULTILINE  (^ never lands between \r\n)
    bool alt_a_or_b_en;       // contains "(a$|b)"  EXT            (#14856 alternation)
  };
  // clang-format off
  constexpr static edge_case cases[] = {
    // Column: CRLF, lone CR, lone LF, no-term, mid-CRLF, double-CRLF, empty, NEL,
    //         mixed, CRLF-only, leading-CRLF, reversed \n\r, \r\r, \n\n.
    //                  abc^$ abc^$ abc$    [a-z]+$ [a-z]+$ ^[a-z]+ \r$  ^\n  (a$|b)
    //                  EXT   MLX   matches EXT     MLX     MLX     MLX  MLX  EXT
    {"abc\r\n",         1,    1,    1,      1,      1,      1,      0,   0,   1},
    {"abc\n",           1,    1,    1,      1,      1,      1,      0,   0,   1},
    {"abc\r",           1,    1,    1,      1,      1,      1,      1,   0,   1},
    {"abc",             1,    1,    1,      1,      1,      1,      0,   0,   1},
    {"a\r\nb",          0,    0,    0,      1,      2,      2,      0,   0,   1},
    {"abc\r\n\r\n",     0,    1,    0,      0,      1,      1,      0,   0,   1},
    {"",                0,    0,    0,      0,      0,      0,      0,   0,   0},
    {"abc" NEXT_LINE,   1,    1,    1,      1,      1,      1,      0,   0,   1},
    {"a\nb\r\nc",       0,    0,    0,      1,      3,      3,      0,   0,   1},
    {"\r\n",            0,    0,    0,      0,      0,      0,      0,   0,   0},
    {"\r\nabc",         0,    1,    0,      1,      1,      1,      0,   0,   1},
    {"x\n\r",           0,    0,    0,      0,      1,      1,      1,   0,   0},
    {"a\r\rb",          0,    0,    0,      1,      2,      2,      1,   0,   1},
    {"a\n\nb",          0,    0,    0,      1,      2,      2,      0,   1,   1},
  };
  // clang-format on

  auto strings_view = std::span(cases) | std::views::transform(&edge_case::s);
  auto input        = cudf::test::strings_column_wrapper(strings_view.begin(), strings_view.end());
  auto view         = cudf::strings_column_view(input);
  auto const EXT    = cudf::strings::regex_flags::EXT_NEWLINE;
  auto const MLX = static_cast<cudf::strings::regex_flags>(cudf::strings::regex_flags::EXT_NEWLINE |
                                                           cudf::strings::regex_flags::MULTILINE);

  auto to_col = [](auto edge_case::* m) {
    auto v  = std::span(cases) | std::views::transform(m);
    using T = std::remove_cvref_t<decltype(*v.begin())>;
    return cudf::test::fixed_width_column_wrapper<T>(v.begin(), v.end());
  };

  {  // contains ^abc$  (non-multiline / multiline)
    auto p  = cudf::strings::regex_program::create("^abc$", EXT);
    auto pm = cudf::strings::regex_program::create("^abc$", MLX);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*cudf::strings::contains_re(view, *p),
                                   to_col(&edge_case::abc_anchored_en));
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*cudf::strings::contains_re(view, *pm),
                                   to_col(&edge_case::abc_anchored_ml));
  }
  {  // matches_re abc$  (match at start of string)
    auto p = cudf::strings::regex_program::create("abc$", EXT);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*cudf::strings::matches_re(view, *p),
                                   to_col(&edge_case::abc_dollar_matches));
  }
  {  // count_re [a-z]+$  (non-multiline / multiline)
    auto p  = cudf::strings::regex_program::create("[a-z]+$", EXT);
    auto pm = cudf::strings::regex_program::create("[a-z]+$", MLX);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*cudf::strings::count_re(view, *p),
                                   to_col(&edge_case::az_dollar_count_en));
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*cudf::strings::count_re(view, *pm),
                                   to_col(&edge_case::az_dollar_count_ml));
  }
  {  // count_re ^[a-z]+  (multiline line-starts)
    auto pm = cudf::strings::regex_program::create("^[a-z]+", MLX);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*cudf::strings::count_re(view, *pm),
                                   to_col(&edge_case::az_start_count_ml));
  }
  {  // CRLF-coupling discriminators: \r$ never matches inside \r\n; ^\n likewise
    auto pe = cudf::strings::regex_program::create("\\r$", MLX);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*cudf::strings::contains_re(view, *pe),
                                   to_col(&edge_case::cr_dollar_ml));
    auto pb = cudf::strings::regex_program::create("^\n", MLX);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*cudf::strings::contains_re(view, *pb),
                                   to_col(&edge_case::start_nl_ml));
  }
  {  // alternation containing $ (the #14856 construct) works natively, no transpiler
    auto p = cudf::strings::regex_program::create("(a$|b)", EXT);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*cudf::strings::contains_re(view, *p),
                                   to_col(&edge_case::alt_a_or_b_en));
  }
}

TEST_F(StringsContainsTests, CrlfDefaultLfOnlyNoExtNewline)
{
  // Regression guard for the default (non-EXT_NEWLINE) path: WITHOUT EXT_NEWLINE only \n is a
  // line terminator -- \r, \r\n, and NEL are ordinary characters. The CRLF-coupling change must
  // NOT touch this path. Oracle here is cuDF's own "only \n" rule, NOT the JDK (which treats all
  // terminators); so e.g. ^abc$ matches "abc\n"/"abc" but not "abc\r\n"/"abc\r"/"abc"+NEL.
  auto input = cudf::test::strings_column_wrapper({"abc\r\n",
                                                   "abc\n",
                                                   "abc\r",
                                                   "abc",
                                                   "a\r\nb",
                                                   "abc\r\n\r\n",
                                                   "",
                                                   "abc" NEXT_LINE,
                                                   "a\nb\r\nc",
                                                   "\r\n",
                                                   "\r\nabc",
                                                   "x\n\r",
                                                   "a\r\rb",
                                                   "a\n\nb"});
  auto view  = cudf::strings_column_view(input);

  auto prog = cudf::strings::regex_program::create("^abc$");  // default flags: no EXT_NEWLINE
  auto expected =
    cudf::test::fixed_width_column_wrapper<bool>({0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*cudf::strings::contains_re(view, *prog), expected);
}

TEST_F(StringsContainsTests, AlternationNullableBranch)
{
  // "a(bc|de|fg|)h" has an explicit empty branch that makes 'h' directly reachable after 'a'.
  auto input = cudf::test::strings_column_wrapper(
    {"ah", "abch", "adeh", "afghh", "abcde", "a", "h", "", "abcdefgh", "xabchx"});
  auto sv = cudf::strings_column_view(input);

  auto prog = cudf::strings::regex_program::create("a(bc|de|fg|)h");
  {
    auto results = cudf::strings::contains_re(sv, *prog);
    cudf::test::fixed_width_column_wrapper<bool> expected({1, 1, 1, 1, 0, 0, 0, 0, 0, 1});
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
  }
  {
    auto results = cudf::strings::count_re(sv, *prog);
    cudf::test::fixed_width_column_wrapper<int32_t> expected({1, 1, 1, 1, 0, 0, 0, 0, 0, 1});
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
  }
}

TEST_F(StringsContainsTests, BoundedRepetitionGap)
{
  // "ab{0,4}cv" — 'b' may repeat 0–4 times; five or more b's yield no match.
  auto input = cudf::test::strings_column_wrapper(
    {"acv", "abcv", "abbcv", "abbbcv", "abbbbcv", "abbbbbcv", "av", "acvx", "xacvx", ""});
  auto sv = cudf::strings_column_view(input);

  auto prog    = cudf::strings::regex_program::create("ab{0,4}cv");
  auto results = cudf::strings::contains_re(sv, *prog);
  cudf::test::fixed_width_column_wrapper<bool> expected({1, 1, 1, 1, 1, 0, 0, 1, 1, 0});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
}

TEST_F(StringsContainsTests, ExtNewlineDotAny)
{
  // DEFAULT mode excludes only \n from '.'.
  // EXT_NEWLINE additionally excludes \r, U+0085 (NEL), U+2028 (LS), and U+2029 (PS).
  auto input = cudf::test::strings_column_wrapper({"axb",
                                                   "a\nb",
                                                   "a\rb",
                                                   "a\xc2\x85"
                                                   "b",  // U+0085 NEL between 'a' and 'b'
                                                   "a\xe2\x80\xa8"
                                                   "b",  // U+2028 LINE SEPARATOR
                                                   "a\xe2\x80\xa9"
                                                   "b",  // U+2029 PARAGRAPH SEPARATOR
                                                   "abc",
                                                   ""});
  auto sv    = cudf::strings_column_view(input);

  // DEFAULT: only \n excluded — \r and extended newlines are matched by '.'
  {
    auto prog    = cudf::strings::regex_program::create("a.b");
    auto results = cudf::strings::contains_re(sv, *prog);
    cudf::test::fixed_width_column_wrapper<bool> expected({1, 0, 1, 1, 1, 1, 0, 0});
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
  }
  // EXT_NEWLINE: \r and all extended newlines also excluded
  {
    auto prog =
      cudf::strings::regex_program::create("a.b", cudf::strings::regex_flags::EXT_NEWLINE);
    auto results = cudf::strings::contains_re(sv, *prog);
    cudf::test::fixed_width_column_wrapper<bool> expected({1, 0, 0, 0, 0, 0, 0, 0});
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
  }
  // A string composed entirely of extended newlines yields no '.+' match under EXT_NEWLINE
  {
    auto input2 = cudf::test::strings_column_wrapper(
      {"hello",
       "\xc2\x85\xe2\x80\xa8\xe2\x80\xa9",  // only extended newlines
       "a\xc2\x85"
       "b",
       ""});
    auto sv2  = cudf::strings_column_view(input2);
    auto prog = cudf::strings::regex_program::create(".+", cudf::strings::regex_flags::EXT_NEWLINE);
    auto results = cudf::strings::contains_re(sv2, *prog);
    cudf::test::fixed_width_column_wrapper<bool> expected2({1, 0, 1, 0});
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected2);
  }
}

TEST_F(StringsContainsTests, AlternationPriorityCount)
{
  // Leftmost-first (first-alternative-wins): the shorter first branch is consumed, leaving
  // subsequent characters available for the next match.
  {
    // "a|aa": "a" wins, so "aaaa" counts as 4 individual matches, not 2 "aa" matches.
    auto input   = cudf::test::strings_column_wrapper({"aaaa", "aaaaaa", "aaab", "a", "b", ""});
    auto sv      = cudf::strings_column_view(input);
    auto prog    = cudf::strings::regex_program::create("a|aa");
    auto results = cudf::strings::count_re(sv, *prog);
    cudf::test::fixed_width_column_wrapper<int32_t> expected({4, 6, 3, 1, 0, 0});
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
  }
  {
    // "foo|foobar": "foo" wins when both alternatives start at the same position.
    auto input   = cudf::test::strings_column_wrapper({"foo", "foobar", "foofoo", "bar", ""});
    auto sv      = cudf::strings_column_view(input);
    auto prog    = cudf::strings::regex_program::create("foo|foobar");
    auto results = cudf::strings::count_re(sv, *prog);
    cudf::test::fixed_width_column_wrapper<int32_t> expected({1, 1, 2, 0, 0});
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
  }
}

TEST_F(StringsContainsTests, LazyQuantifiers)
{
  // Lazy star/plus in non-DOTALL mode: prefer the shortest match.
  auto input = cudf::test::strings_column_wrapper(
    {"ab", "abc", "xdefx", "xghix", "jkl", "abc xdefx xghix jkl"});
  auto sv = cudf::strings_column_view(input);

  {
    auto prog    = cudf::strings::regex_program::create("x.*?x");
    auto results = cudf::strings::contains_re(sv, *prog);
    cudf::test::fixed_width_column_wrapper<bool> expected({0, 0, 1, 1, 0, 1});
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
  }
  {
    auto prog    = cudf::strings::regex_program::create("x.+?x");
    auto results = cudf::strings::contains_re(sv, *prog);
    cudf::test::fixed_width_column_wrapper<bool> expected({0, 0, 1, 1, 0, 1});
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
  }
}

TEST_F(StringsContainsTests, WhitespaceControlCharacters)
{
  // \x1c-\x1f (file/group/record/unit separators) are classified as whitespace
  // by cudf's codepoint flags table and should match \s.
  auto input =
    cudf::test::strings_column_wrapper({"a\x1c"
                                        "b",
                                        "a\x1d"
                                        "b",
                                        "a\x1e"
                                        "b",
                                        "a\x1f"
                                        "b",
                                        "a b",
                                        "ab"});
  auto sv      = cudf::strings_column_view(input);
  auto prog    = cudf::strings::regex_program::create("a\\sb");
  auto results = cudf::strings::contains_re(sv, *prog);
  cudf::test::fixed_width_column_wrapper<bool> expected({1, 1, 1, 1, 1, 0});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
}

TEST_F(StringsContainsTests, SlicedWithNulls)
{
  // rows 0 and 7 are outside the slice and would match if the offset were ignored
  auto const input = cudf::test::strings_column_wrapper(
    {"a1 outside", "", "b22 c333", "", "", "d4", "no digits", "e5 outside"},
    cudf::test::iterators::nulls_at({1, 4}));
  auto const sliced = cudf::slice(input, {1, 7}).front();
  auto const sv     = cudf::strings_column_view(sliced);
  auto const nulls  = cudf::test::iterators::nulls_at({0, 3});

  auto prog              = cudf::strings::regex_program::create("\\d+");
  auto results           = cudf::strings::contains_re(sv, *prog);
  auto expected_contains = cudf::test::fixed_width_column_wrapper<bool>({0, 1, 0, 0, 1, 0}, nulls);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected_contains);

  results = cudf::strings::count_re(sv, *prog);
  auto expected_count =
    cudf::test::fixed_width_column_wrapper<cudf::size_type>({0, 2, 0, 0, 1, 0}, nulls);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected_count);

  prog                  = cudf::strings::regex_program::create("[a-d]\\d+");
  results               = cudf::strings::matches_re(sv, *prog);
  auto expected_matches = cudf::test::fixed_width_column_wrapper<bool>({0, 1, 0, 0, 1, 0}, nulls);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected_matches);
}

TEST_F(StringsContainsTests, CountLateMatchAfterLongPrefix)
{
  // Every 'a' is a candidate start for these patterns that fails only at the 'c'. Finding the
  // start of the match must not rescan the prefix once for each candidate. The second pattern
  // keeps many candidate starts live at once.
  auto const prefix = std::string(10000, 'a');
  auto input        = cudf::test::strings_column_wrapper(
    {prefix + "c", prefix + "b", prefix + "c" + prefix + "b", "c" + prefix, prefix});
  auto sv       = cudf::strings_column_view(input);
  auto expected = cudf::test::fixed_width_column_wrapper<cudf::size_type>({1, 1, 2, 1, 0});
  for (auto const& pattern : {"(a+b|c)", "(a[ab]{40}a+b|c)"}) {
    SCOPED_TRACE(pattern);
    auto prog    = cudf::strings::regex_program::create(pattern);
    auto results = cudf::strings::count_re(sv, *prog);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
  }
}

TEST_F(StringsContainsTests, CountMatchesFindall)
{
  // count_re uses the Glushkov engine for these patterns while findall uses the Thompson
  // engine, so the number of matches found by each must agree. The inputs have many
  // overlapping candidate starts that fail at different points. The long rows make the
  // Glushkov start search switch to its cohort scan. Each search resumes at the end of the
  // previous match, so a wrong position in the multibyte rows would change the count.
  auto const as = std::string(60, 'a');
  std::string es;
  for (int i = 0; i < 60; ++i) {
    es += "\u00e9";
  }
  auto input = cudf::test::strings_column_wrapper({"aaab",
                                                   "aaabaaab",
                                                   "abaabaaab",
                                                   "aaaaaaaaaaaab",
                                                   as + "c" + as + "b",
                                                   as + "bc" + as,
                                                   "abcabcabd abcabd ababcabd",
                                                   "xaxbxaxaxbb",
                                                   "aaaaaaaaaaaaaaaaaaaaaaaab aaaaaaaaaab",
                                                   es + "c" + es + "b",
                                                   "\u00e9" + es + "bc\u00e9b",
                                                   "",
                                                   "c"});
  auto sv    = cudf::strings_column_view(input);

  auto const patterns = std::vector<std::string>{"(a+b|c)",
                                                 "((?:aa)+b|c)",
                                                 "(a.{17}b|c)",
                                                 "(a.{17}a+b|c)",
                                                 "(\u00e9+b|c)",
                                                 "(\u00e9.{9}b|c)",
                                                 "(a.{2}b)",
                                                 "(abcabd)",
                                                 "(ab|b)",
                                                 "(xa|xb|axb)",
                                                 "(a[ab]*b)",
                                                 "(a{2,5}b)",
                                                 "(a+c|a+b)"};
  for (auto const& pattern : patterns) {
    SCOPED_TRACE(pattern);
    auto prog     = cudf::strings::regex_program::create(pattern);
    auto results  = cudf::strings::count_re(sv, *prog);
    auto matches  = cudf::strings::findall(sv, *prog);
    auto expected = cudf::lists::count_elements(cudf::lists_column_view(matches->view()));
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*results, *expected);
  }
}

namespace {
// Sets LIBCUDF_DISABLE_GLUSHKOV for its lifetime and then restores the original value
struct disable_glushkov_guard {
  static constexpr auto name = "LIBCUDF_DISABLE_GLUSHKOV";
  std::optional<std::string> original;
  disable_glushkov_guard()
  {
    if (auto const* value = std::getenv(name); value != nullptr) { original = value; }
    setenv(name, "1", 1);
  }
  disable_glushkov_guard(disable_glushkov_guard const&)            = delete;
  disable_glushkov_guard& operator=(disable_glushkov_guard const&) = delete;
  ~disable_glushkov_guard()
  {
    if (original.has_value()) {
      setenv(name, original->c_str(), 1);
    } else {
      unsetenv(name);
    }
  }
};

// Creates a program for the Thompson engine
std::unique_ptr<cudf::strings::regex_program> create_thompson_program(
  std::string const& pattern, cudf::strings::regex_flags flags)
{
  disable_glushkov_guard guard;
  return cudf::strings::regex_program::create(pattern, flags);
}
}  // namespace

TEST_F(StringsContainsTests, AnchorsMatchThompson)
{
  // Patterns with ^ before the first character and $ at the end run on the Glushkov engine.
  // Each result is compared with the Thompson engine, which is selected by setting
  // LIBCUDF_DISABLE_GLUSHKOV while the program is created (see create_thompson_program).
  if (std::getenv(disable_glushkov_guard::name) != nullptr) {
    GTEST_SKIP() << "LIBCUDF_DISABLE_GLUSHKOV is set so there is no Glushkov program to compare";
  }
  auto input = cudf::test::strings_column_wrapper({"abc",
                                                   "xabc",
                                                   "abcx",
                                                   "abc\n",
                                                   "abc\r\n",
                                                   "x\nabc",
                                                   "abc\nabc",
                                                   "abc\r\nabc\r\n",
                                                   "abc\rabc\r",
                                                   "",
                                                   "aaa",
                                                   "aab\n",
                                                   "b",
                                                   "ba\nb",
                                                   "\n",
                                                   "say \"hi\"",
                                                   "a b \"c\"\n",
                                                   "GET ERROR \"x\"",
                                                   "z\nGET ERROR \"y\"\n",
                                                   "\u00e9 abc",
                                                   "abc \u00e9",
                                                   "123\n456",
                                                   "123\r\n456\r\n",
                                                   "ab\nc"});
  auto sv    = cudf::strings_column_view(input);

  auto const patterns = std::vector<std::string>{"^abc",
                                                 "abc$",
                                                 "^abc$",
                                                 "^a+",
                                                 "a+$",
                                                 "b$",
                                                 "(\\w+)\"$",
                                                 "(\\w+) (\\w+)$",
                                                 "^\\S+ ERROR .*\"$",
                                                 "^a|b$",
                                                 "a$|b",
                                                 "^(ab|a)c",
                                                 "(?:^a|^b)\\w",
                                                 "\\d+$",
                                                 "^\\d+",
                                                 "[a-z]+\\s*$",
                                                 "\\Aab",
                                                 "bc\\Z",
                                                 "^.+$",
                                                 "\u00e9|c$"};
  auto const flags    = std::vector<cudf::strings::regex_flags>{
    cudf::strings::regex_flags::DEFAULT,
    cudf::strings::regex_flags::MULTILINE,
    cudf::strings::regex_flags::EXT_NEWLINE,
    static_cast<cudf::strings::regex_flags>(cudf::strings::regex_flags::MULTILINE |
                                            cudf::strings::regex_flags::EXT_NEWLINE)};
  auto const repl = cudf::string_scalar("#");

  for (auto const& pattern : patterns) {
    for (auto const f : flags) {
      SCOPED_TRACE(pattern + " flags=" + std::to_string(static_cast<int>(f)));
      auto const gk_prog = cudf::strings::regex_program::create(pattern, f);
      auto const th_prog = create_thompson_program(pattern, f);
      // the working-memory estimate is 0 only for a program that uses the Glushkov engine
      EXPECT_EQ(gk_prog->compute_working_memory_size(1), 0);
      EXPECT_GT(th_prog->compute_working_memory_size(1), 0);

      CUDF_TEST_EXPECT_COLUMNS_EQUAL(*cudf::strings::contains_re(sv, *gk_prog),
                                     *cudf::strings::contains_re(sv, *th_prog));
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(*cudf::strings::matches_re(sv, *gk_prog),
                                     *cudf::strings::matches_re(sv, *th_prog));
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(*cudf::strings::count_re(sv, *gk_prog),
                                     *cudf::strings::count_re(sv, *th_prog));
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(*cudf::strings::find_re(sv, *gk_prog),
                                     *cudf::strings::find_re(sv, *th_prog));
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(*cudf::strings::replace_re(sv, *gk_prog, repl),
                                     *cudf::strings::replace_re(sv, *th_prog, repl));
    }
  }
}
