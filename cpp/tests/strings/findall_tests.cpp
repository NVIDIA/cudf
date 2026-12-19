/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "special_chars.h"

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/iterator_utilities.hpp>

#include <cudf/copying.hpp>
#include <cudf/strings/findall.hpp>
#include <cudf/strings/regex/regex_program.hpp>
#include <cudf/strings/strings_column_view.hpp>

#include <cuda/iterator>

struct StringsFindallTests : public cudf::test::BaseFixture {};

TEST_F(StringsFindallTests, FindallTest)
{
  std::array valids{true, true, true, true, true, false, true, true};
  cudf::test::strings_column_wrapper input(
    {"3-A", "4-May 5-Day 6-Hay", "12-Dec-2021-Jan", "Feb-March", "4 ABC", "", "", "25-9000-Hal"},
    valids.data());
  auto sv = cudf::strings_column_view(input);

  auto pattern = std::string("\\d+-\\w+");

  using LCW = cudf::test::lists_column_wrapper<cudf::string_view>;
  LCW expected(
    {{"3-A"}, {"4-May", "5-Day", "6-Hay"}, {"12-Dec", "2021-Jan"}, {}, {}, {}, {}, {"25-9000"}},
    valids.data());
  auto prog    = cudf::strings::regex_program::create(pattern);
  auto results = cudf::strings::findall(sv, *prog);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(results->view(), expected);
}

TEST_F(StringsFindallTests, Multiline)
{
  cudf::test::strings_column_wrapper input({"abc\nfff\nabc", "fff\nabc\nlll", "abc", "", "abc\n"});
  auto view = cudf::strings_column_view(input);

  auto pattern = std::string("^abc$");
  using LCW    = cudf::test::lists_column_wrapper<cudf::string_view>;
  LCW expected({{"abc", "abc"}, {"abc"}, {"abc"}, {}, {"abc"}});
  auto prog = cudf::strings::regex_program::create(pattern, cudf::strings::regex_flags::MULTILINE);
  auto results = cudf::strings::findall(view, *prog);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(results->view(), expected);
}

TEST_F(StringsFindallTests, DotAll)
{
  cudf::test::strings_column_wrapper input({"abc\nfa\nef", "fff\nabbc\nfff", "abcdéf", ""});
  auto view = cudf::strings_column_view(input);

  auto pattern = std::string("b.*f");
  using LCW    = cudf::test::lists_column_wrapper<cudf::string_view>;
  LCW expected({{"bc\nfa\nef"}, {"bbc\nfff"}, {"bcdéf"}, {}});
  auto prog    = cudf::strings::regex_program::create(pattern, cudf::strings::regex_flags::DOTALL);
  auto results = cudf::strings::findall(view, *prog);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(results->view(), expected);
}

TEST_F(StringsFindallTests, SpecialNewLines)
{
  auto input = cudf::test::strings_column_wrapper({"zzé" PARAGRAPH_SEPARATOR "qqq\nzzé",
                                                   "qqq\nzzé" PARAGRAPH_SEPARATOR "lll",
                                                   "zzé",
                                                   "",
                                                   "zzé\r",
                                                   "zzé" LINE_SEPARATOR "zzé" NEXT_LINE});
  auto view  = cudf::strings_column_view(input);

  auto prog =
    cudf::strings::regex_program::create("^zzé$", cudf::strings::regex_flags::EXT_NEWLINE);
  auto results = cudf::strings::findall(view, *prog);
  using LCW    = cudf::test::lists_column_wrapper<cudf::string_view>;
  LCW expected({{}, {}, {"zzé"}, {}, {"zzé"}, {}});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(results->view(), expected);

  auto both_flags = static_cast<cudf::strings::regex_flags>(
    cudf::strings::regex_flags::EXT_NEWLINE | cudf::strings::regex_flags::MULTILINE);
  auto prog_ml = cudf::strings::regex_program::create("^zzé$", both_flags);
  results      = cudf::strings::findall(view, *prog_ml);
  LCW expected_ml({{"zzé", "zzé"}, {"zzé"}, {"zzé"}, {}, {"zzé"}, {"zzé", "zzé"}});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(results->view(), expected_ml);
}

TEST_F(StringsFindallTests, MediumRegex)
{
  // This results in 15 regex instructions and falls in the 'medium' range.
  std::string medium_regex = R"(\w+ \w+ \d+)";
  auto prog                = cudf::strings::regex_program::create(medium_regex);

  cudf::test::strings_column_wrapper input({"first words 1234 and just numbers 9876", "neither"});
  auto strings_view = cudf::strings_column_view(input);
  auto results      = cudf::strings::findall(strings_view, *prog);

  using LCW = cudf::test::lists_column_wrapper<cudf::string_view>;
  LCW expected({{"first words 1234", "just numbers 9876"}, {}});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(results->view(), expected);
}

TEST_F(StringsFindallTests, LargeRegex)
{
  // This results in 115 regex instructions and falls in the 'large' range.
  std::string large_regex =
    "hello @abc @def world The quick brown @fox jumps over the lazy @dog hello "
    "http://www.world.com I'm here @home zzzz";
  auto prog = cudf::strings::regex_program::create(large_regex);

  cudf::test::strings_column_wrapper input(
    {"hello @abc @def world The quick brown @fox jumps over the lazy @dog hello "
     "http://www.world.com I'm here @home zzzz",
     "12345678901234567890123456789012345678901234567890123456789012345678901234567890123456789012"
     "34"
     "5678901234567890",
     "abcdefghijklmnopqrstuvwxyzabcdefghijklmnopqrstuvwxyzabcdefghijklmnopqrstuvwxyzabcdefghijklmn"
     "op"
     "qrstuvwxyzabcdefghijklmnopqrstuvwxyzabcdefghijklmnopqrstuvwxyz"});

  auto strings_view = cudf::strings_column_view(input);
  auto results      = cudf::strings::findall(strings_view, *prog);

  using LCW = cudf::test::lists_column_wrapper<cudf::string_view>;
  LCW expected({{large_regex.c_str()}, {}, {}});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(results->view(), expected);
}

TEST_F(StringsFindallTests, AlternationPriority)
{
  // the first alternative that leads to a match wins even when a later one is longer
  using LCW  = cudf::test::lists_column_wrapper<cudf::string_view>;
  auto check = [](std::string const& pattern,
                  cudf::test::strings_column_wrapper const& input,
                  LCW const& expected) {
    auto const prog    = cudf::strings::regex_program::create(pattern);
    auto const results = cudf::strings::findall(cudf::strings_column_view(input), *prog);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(results->view(), expected);
  };

  check("(?:a|ab)b", {"abb", "ab"}, LCW({{"ab"}, {"ab"}}));
  check("(?:\\d|\\d\\d)\\d", {"123", "12"}, LCW({{"12"}, {"12"}}));
  check("(?:aa|aaa)a", {"aaaa", "aaa"}, LCW({{"aaa"}, {"aaa"}}));
  check("(?:foo|foobar)bar", {"foobarbar", "foobar"}, LCW({{"foobar"}, {"foobar"}}));
  check("(?:a|ab)(?:c|bcd)", {"abcd", "abc"}, LCW({{"abcd"}, {"abc"}}));
  check("(?:é|éè)è", {"éèè", "éè"}, LCW({{"éè"}, {"éè"}}));
  // different non-ASCII literals do not overlap
  check("(?:é|éè)ü", {"éèü", "éü"}, LCW({{"éèü"}, {"éü"}}));
  check("(?:é|è)+", {"éèx", "xè"}, LCW({{"éè"}, {"è"}}));
  // the first alternative is a prefix of the second but nothing follows the group
  check("(?:a|ab)", {"abb", "ab"}, LCW({{"a"}, {"a"}}));
  check("foo|foobar", {"foobar", "fo"}, LCW({{"foo"}, {}}));
}

TEST_F(StringsFindallTests, FindTest)
{
  auto const valids = cudf::test::iterators::null_at(5);
  cudf::test::strings_column_wrapper input(
    {"3A", "May4", "Jan2021", "March", "A9BC", "", "", "abcdef ghijklm 12345"}, valids);
  auto sv = cudf::strings_column_view(input);

  auto pattern = std::string("\\d+");

  auto prog    = cudf::strings::regex_program::create(pattern);
  auto results = cudf::strings::find_re(sv, *prog);
  auto expected =
    cudf::test::fixed_width_column_wrapper<cudf::size_type>({0, 3, 3, -1, 1, 0, -1, 15}, valids);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(results->view(), expected);
}

TEST_F(StringsFindallTests, FindBytesTest)
{
  auto const valids = cudf::test::iterators::null_at(5);
  cudf::test::strings_column_wrapper input(
    {"3A", "Mäy4", "Jän2021", "Märch", "Ä9BC", "", "", "äbcdéf ghijklm 12345"}, valids);
  auto sv = cudf::strings_column_view(input);

  auto prog    = cudf::strings::regex_program::create("\\d+");
  auto results = cudf::strings::find_re_bytes(sv, *prog);
  auto expected =
    cudf::test::fixed_width_column_wrapper<cudf::size_type>({0, 4, 4, -1, 2, 0, -1, 17}, valids);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(results->view(), expected);

  // character positions for comparison
  results = cudf::strings::find_re(sv, *prog);
  expected =
    cudf::test::fixed_width_column_wrapper<cudf::size_type>({0, 3, 3, -1, 1, 0, -1, 15}, valids);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(results->view(), expected);

  // a match beginning with a multi-byte character
  prog    = cudf::strings::regex_program::create("é[a-z]");
  results = cudf::strings::find_re_bytes(sv, *prog);
  expected =
    cudf::test::fixed_width_column_wrapper<cudf::size_type>({-1, -1, -1, -1, -1, 0, -1, 5}, valids);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(results->view(), expected);

  // a zero-width match at the end of each string: its byte length
  prog    = cudf::strings::regex_program::create("$");
  results = cudf::strings::find_re_bytes(sv, *prog);
  expected =
    cudf::test::fixed_width_column_wrapper<cudf::size_type>({2, 5, 8, 6, 5, 0, 0, 22}, valids);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(results->view(), expected);
}

TEST_F(StringsFindallTests, NoMatches)
{
  cudf::test::strings_column_wrapper input({"abc\nfff\nabc", "fff\nabc\nlll", "abc", "", "abc\n"});
  auto sv = cudf::strings_column_view(input);

  auto pattern = std::string("^zzz$");
  using LCW    = cudf::test::lists_column_wrapper<cudf::string_view>;
  LCW expected({{}, {}, {}, {}, {}});
  auto prog    = cudf::strings::regex_program::create(pattern);
  auto results = cudf::strings::findall(sv, *prog);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(results->view(), expected);
}

TEST_F(StringsFindallTests, EmptyTest)
{
  std::string pattern = R"(\w+)";

  auto prog = cudf::strings::regex_program::create(pattern);

  cudf::test::strings_column_wrapper input;
  auto sv = cudf::strings_column_view(input);
  {
    auto results = cudf::strings::findall(sv, *prog);
    using LCW    = cudf::test::lists_column_wrapper<cudf::string_view>;
    LCW expected;
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(results->view(), expected);
  }
  {
    auto results  = cudf::strings::find_re(sv, *prog);
    auto expected = cudf::test::fixed_width_column_wrapper<cudf::size_type>{};
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(results->view(), expected);
  }
}

TEST_F(StringsFindallTests, OneCaptureGroup)
{
  std::array valids{true, true, true, true, true, false, true, true};
  cudf::test::strings_column_wrapper input(
    {"3-A", "4-May 5-Day 6-Hay", "12-Dec-2021-Jan", "Feb-March", "4 ABC", "", "", "25-9000-Hal"},
    valids.data());
  auto sv = cudf::strings_column_view(input);

  auto pattern = std::string("(\\d+)-\\w+");

  using LCW = cudf::test::lists_column_wrapper<cudf::string_view>;
  LCW expected({{"3"}, {"4", "5", "6"}, {"12", "2021"}, {}, {}, {}, {}, {"25"}}, valids.data());
  auto prog    = cudf::strings::regex_program::create(pattern);
  auto results = cudf::strings::findall(sv, *prog);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(results->view(), expected);

  expected =
    LCW({{"3-A"}, {"4-May", "5-Day", "6-Hay"}, {"12-Dec", "2021-Jan"}, {}, {}, {}, {}, {"25-9000"}},
        valids.data());
  prog = cudf::strings::regex_program::create(
    pattern, cudf::strings::regex_flags::DEFAULT, cudf::strings::capture_groups::NON_CAPTURE);
  results = cudf::strings::findall(sv, *prog);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(results->view(), expected);
}

TEST_F(StringsFindallTests, AlternationPriorityFirstWins)
{
  // Leftmost-first (first-alternative-wins): "foo" is found instead of "foobar" when both
  // alternatives start at the same position.
  auto input =
    cudf::test::strings_column_wrapper({"foo", "foobar", "foobarbaz", "bar", "xfoobar", ""});
  auto sv   = cudf::strings_column_view(input);
  auto prog = cudf::strings::regex_program::create(
    "foo|foobar", cudf::strings::regex_flags::DEFAULT, cudf::strings::capture_groups::NON_CAPTURE);
  auto results = cudf::strings::findall(sv, *prog);

  using LCW = cudf::test::lists_column_wrapper<cudf::string_view>;
  LCW expected({{"foo"}, {"foo"}, {"foo"}, {}, {"foo"}, {}});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(results->view(), expected);
}

TEST_F(StringsFindallTests, EmptyAlternative)
{
  // an empty alternative matches the empty string with the priority of its position
  auto input = cudf::test::strings_column_wrapper({"xab", "xb", "ab", "b", "xa", "x", ""});
  auto sv    = cudf::strings_column_view(input);
  using LCW  = cudf::test::lists_column_wrapper<cudf::string_view>;

  auto prog    = cudf::strings::regex_program::create("a|");
  auto results = cudf::strings::findall(sv, *prog);
  auto expected =
    LCW({{"", "a", "", ""}, {"", "", ""}, {"a", "", ""}, {"", ""}, {"", "a", ""}, {"", ""}, {""}});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(results->view(), expected);

  prog    = cudf::strings::regex_program::create("x|");
  results = cudf::strings::findall(sv, *prog);
  expected =
    LCW({{"x", "", "", ""}, {"x", "", ""}, {"", "", ""}, {"", ""}, {"x", "", ""}, {"x", ""}, {""}});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(results->view(), expected);

  // the operand before the group must not be used as an alternative
  prog     = cudf::strings::regex_program::create("x(?:a|)");
  results  = cudf::strings::findall(sv, *prog);
  expected = LCW({{"xa"}, {"x"}, {}, {}, {"xa"}, {"x"}, {}});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(results->view(), expected);

  prog     = cudf::strings::regex_program::create("x(?:|a)b");
  results  = cudf::strings::findall(sv, *prog);
  expected = LCW({{"xab"}, {"xb"}, {}, {}, {}, {}, {}});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(results->view(), expected);

  prog     = cudf::strings::regex_program::create("x(?:a||b)");
  results  = cudf::strings::findall(sv, *prog);
  expected = LCW({{"xa"}, {"x"}, {}, {}, {"xa"}, {"x"}, {}});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(results->view(), expected);

  // leading empty alternative
  prog    = cudf::strings::regex_program::create("|a");
  results = cudf::strings::findall(sv, *prog);
  expected =
    LCW({{"", "", "", ""}, {"", "", ""}, {"", "", ""}, {"", ""}, {"", "", ""}, {"", ""}, {""}});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(results->view(), expected);

  prog               = cudf::strings::regex_program::create("|");
  auto results_empty = cudf::strings::findall(sv, *prog);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(results_empty->view(), expected);

  // many converging empty alternatives should not take exponential time to compile
  std::string pattern("|");
  for (int i = 0; i < 1000; ++i) {
    pattern += "(?:|)";
  }
  prog          = cudf::strings::regex_program::create(pattern);
  results_empty = cudf::strings::findall(sv, *prog);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(results_empty->view(), expected);

  // empty capture group alternative
  prog     = cudf::strings::regex_program::create("x(a|)");
  results  = cudf::strings::findall(sv, *prog);
  expected = LCW({{"a"}, {""}, {}, {}, {"a"}, {""}, {}});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(results->view(), expected);
}

TEST_F(StringsFindallTests, EmptyMatch)
{
  auto input = cudf::test::strings_column_wrapper({" ", "hello world", "é\r\ny"});
  auto sv    = cudf::strings_column_view(input);
  using LCW  = cudf::test::lists_column_wrapper<cudf::string_view>;

  auto expected = LCW({{}, {}, {}});
  auto prog     = cudf::strings::regex_program::create("^$", cudf::strings::regex_flags::MULTILINE);
  auto results  = cudf::strings::findall(sv, *prog);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(results->view(), expected);

  expected = LCW({{}, {"", "", "", ""}, {"", "", "", ""}});
  prog     = cudf::strings::regex_program::create("\\b");
  results  = cudf::strings::findall(sv, *prog);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(results->view(), expected);

  expected = LCW({{}, {"", "", "", ""}, {"", "", "", ""}});
  prog     = cudf::strings::regex_program::create("(\\b)");
  results  = cudf::strings::findall(sv, *prog);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(results->view(), expected);

  // all-empty strings means the chars buffer has no allocation
  auto empties = cudf::test::strings_column_wrapper({"", ""});
  expected     = LCW({{""}, {""}});
  prog         = cudf::strings::regex_program::create("a*");
  results      = cudf::strings::findall(cudf::strings_column_view(empties), *prog);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(results->view(), expected);
}

TEST_F(StringsFindallTests, Errors)
{
  auto input   = cudf::test::strings_column_wrapper({"1 One", "2 Two", "3 Three 4 Four", ""});
  auto sv      = cudf::strings_column_view(input);
  auto pattern = std::string("(\\d+)-(\\w+)");
  auto prog    = cudf::strings::regex_program::create(pattern);
  EXPECT_THROW(cudf::strings::findall(sv, *prog), cudf::logic_error);
}

TEST_F(StringsFindallTests, SlicedWithNulls)
{
  // rows 0 and 7 are outside the slice and would match if the offset were ignored
  auto const input = cudf::test::strings_column_wrapper(
    {"a1 outside", "", "b22 c333", "", "", "d4", "no digits", "e5 outside"},
    cudf::test::iterators::nulls_at({1, 4}));
  auto const sliced = cudf::slice(input, {1, 7}).front();
  auto const sv     = cudf::strings_column_view(sliced);
  auto const nulls  = cudf::test::iterators::nulls_at({0, 3});

  auto const prog = cudf::strings::regex_program::create("\\d+");

  auto results = cudf::strings::findall(sv, *prog);
  using LCW    = cudf::test::lists_column_wrapper<cudf::string_view>;
  LCW expected_findall({{}, {"22", "333"}, {}, {}, {"4"}, {}}, nulls);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected_findall);

  results = cudf::strings::find_re(sv, *prog);
  auto expected_find =
    cudf::test::fixed_width_column_wrapper<cudf::size_type>({0, 1, -1, 0, 1, -1}, nulls);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected_find);
}
