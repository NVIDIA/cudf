/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/default_stream.hpp>
#include <cudf_test/iterator_utilities.hpp>
#include <cudf_test/table_utilities.hpp>

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/strings/regex/regex_program.hpp>
#include <cudf/strings/split/partition.hpp>
#include <cudf/strings/split/split.hpp>
#include <cudf/strings/split/split_re.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/table/table.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <rmm/mr/statistics_resource_adaptor.hpp>

#include <cuda/iterator>

#include <vector>

struct StringsSplitTest : public cudf::test::BaseFixture {};

TEST_F(StringsSplitTest, WideExplicitDelimiter)
{
  // Wide rows exercise global position selection rather than the per-row fast path.
  auto const left  = std::string(300, 'a');
  auto const right = std::string(300, 'b');
  std::vector<std::string> const rows{left + "é" + right, "", "", left + "éé" + right};
  auto const input =
    cudf::test::strings_column_wrapper(rows.begin(), rows.end(), cudf::test::iterators::null_at(1));
  auto const view      = cudf::strings_column_view{input};
  auto const delimiter = cudf::string_scalar{"é"};

  auto const first =
    cudf::test::strings_column_wrapper({left, "", "", left}, {true, false, true, true});
  auto const last =
    cudf::test::strings_column_wrapper({right, "", "", "é" + right}, {true, false, false, true});
  auto const split = cudf::strings::split(view, delimiter, 1);
  CUDF_TEST_EXPECT_TABLES_EQUAL(split->view(), cudf::table_view({first, last}));

  auto const reverse_first =
    cudf::test::strings_column_wrapper({left, "", "", left + "é"}, {true, false, true, true});
  auto const reverse_last =
    cudf::test::strings_column_wrapper({right, "", "", right}, {true, false, false, true});
  auto const reverse = cudf::strings::rsplit(view, delimiter, 1);
  CUDF_TEST_EXPECT_TABLES_EQUAL(reverse->view(), cudf::table_view({reverse_first, reverse_last}));

  using LCW = cudf::test::lists_column_wrapper<cudf::string_view>;
  LCW const expected_record({{left, right}, {}, {""}, {left, "é" + right}},
                            cudf::test::iterators::null_at(1));
  auto const record = cudf::strings::split_record(view, delimiter, 1);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(record->view(), expected_record);

  LCW const expected_reverse({{left, right}, {}, {""}, {left + "é", right}},
                             cudf::test::iterators::null_at(1));
  auto const reverse_record = cudf::strings::rsplit_record(view, delimiter, 1);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(reverse_record->view(), expected_reverse);

  auto const expected_part =
    cudf::test::strings_column_wrapper({right, "", "", ""}, {true, false, false, true});
  auto const part = cudf::strings::split_part(view, delimiter, 1);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(part->view(), expected_part);
}

TEST_F(StringsSplitTest, Split)
{
  std::vector<char const*> h_strings{
    "Héllo thesé", nullptr, "are some", "tést String", "", "no-delimiter"};
  cudf::test::strings_column_wrapper strings(
    h_strings.begin(), h_strings.end(), cuda::transform_iterator(h_strings.begin(), [](auto str) {
      return str != nullptr;
    }));
  cudf::strings_column_view strings_view(strings);

  std::vector<char const*> h_expected1{"Héllo", nullptr, "are", "tést", "", "no-delimiter"};
  cudf::test::strings_column_wrapper expected1(
    h_expected1.begin(),
    h_expected1.end(),
    cuda::transform_iterator(h_expected1.begin(), [](auto str) { return str != nullptr; }));
  std::vector<char const*> h_expected2{"thesé", nullptr, "some", "String", nullptr, nullptr};
  cudf::test::strings_column_wrapper expected2(
    h_expected2.begin(),
    h_expected2.end(),
    cuda::transform_iterator(h_expected2.begin(), [](auto str) { return str != nullptr; }));
  std::vector<std::unique_ptr<cudf::column>> expected_columns;
  expected_columns.push_back(expected1.release());
  expected_columns.push_back(expected2.release());
  auto expected = std::make_unique<cudf::table>(std::move(expected_columns));

  auto results = cudf::strings::split(strings_view, cudf::string_scalar(" "));
  EXPECT_TRUE(results->num_columns() == 2);
  CUDF_TEST_EXPECT_TABLES_EQUAL(*results, *expected);
}

TEST_F(StringsSplitTest, SplitWithMax)
{
  cudf::test::strings_column_wrapper strings(
    {"Héllo::thesé::world", "are::some", "tést::String:", ":last::one", ":::", "x::::y"});
  cudf::strings_column_view strings_view(strings);

  cudf::test::strings_column_wrapper expected1({"Héllo", "are", "tést", ":last", "", "x"});
  cudf::test::strings_column_wrapper expected2(
    {"thesé::world", "some", "String:", "one", ":", "::y"});
  std::vector<std::unique_ptr<cudf::column>> expected_columns;
  expected_columns.push_back(expected1.release());
  expected_columns.push_back(expected2.release());
  auto expected = std::make_unique<cudf::table>(std::move(expected_columns));

  auto results = cudf::strings::split(strings_view, cudf::string_scalar("::"), 1);
  EXPECT_TRUE(results->num_columns() == 2);
  CUDF_TEST_EXPECT_TABLES_EQUAL(*results, *expected);
}

TEST_F(StringsSplitTest, SplitWhitespace)
{
  auto const input = cudf::test::strings_column_wrapper(
    {"Héllo thesé", "", "are\tsome", "tést\nString", "  ", " a  b ", "", " 123 "},
    {1, 0, 1, 1, 1, 1, 1, 1});
  auto const sv = cudf::strings_column_view(input);

  auto expected1 = cudf::test::strings_column_wrapper(
    {"Héllo", "", "are", "tést", "", "a", "", "123"}, {1, 0, 1, 1, 0, 1, 0, 1});
  auto expected2 = cudf::test::strings_column_wrapper(
    {"thesé", "", "some", "String", "", "b", "", ""}, {1, 0, 1, 1, 0, 1, 0, 0});
  std::vector<std::unique_ptr<cudf::column>> expected_columns;
  expected_columns.push_back(expected1.release());
  expected_columns.push_back(expected2.release());
  auto expected = std::make_unique<cudf::table>(std::move(expected_columns));

  auto const results = cudf::strings::split(sv);
  EXPECT_TRUE(results->num_columns() == 2);
  CUDF_TEST_EXPECT_TABLES_EQUAL(*results, *expected);
}

TEST_F(StringsSplitTest, SplitWhitespaceWithMax)
{
  auto const input = cudf::test::strings_column_wrapper(
    {"a bc d", "a  bc  d", " ab cd e", "ab cd e ", " ab cd e ", " abc ", "", " "});
  auto const sv = cudf::strings_column_view(input);

  auto expected1 = cudf::test::strings_column_wrapper({"a", "a", "ab", "ab", "ab", "abc", "", ""},
                                                      {1, 1, 1, 1, 1, 1, 0, 0});
  auto expected2 = cudf::test::strings_column_wrapper(
    {"bc d", "bc  d", "cd e", "cd e ", "cd e ", "", "", ""}, {1, 1, 1, 1, 1, 0, 0, 0});
  std::vector<std::unique_ptr<cudf::column>> expected_columns;
  expected_columns.push_back(expected1.release());
  expected_columns.push_back(expected2.release());
  auto expected = std::make_unique<cudf::table>(std::move(expected_columns));

  auto const results = cudf::strings::split(sv, cudf::string_scalar(""), 1);
  EXPECT_TRUE(results->num_columns() == 2);
  CUDF_TEST_EXPECT_TABLES_EQUAL(*results, *expected);
}

TEST_F(StringsSplitTest, RSplit)
{
  std::vector<char const*> h_strings{
    "héllo", nullptr, "a_bc_déf", "a__bc", "_ab_cd", "ab_cd_", "", " a b ", " a  bbb   c"};
  cudf::test::strings_column_wrapper strings(
    h_strings.begin(), h_strings.end(), cuda::transform_iterator(h_strings.begin(), [](auto str) {
      return str != nullptr;
    }));
  cudf::strings_column_view strings_view(strings);

  std::vector<char const*> h_expected1{
    "héllo", nullptr, "a", "a", "", "ab", "", " a b ", " a  bbb   c"};
  cudf::test::strings_column_wrapper expected1(
    h_expected1.begin(),
    h_expected1.end(),
    cuda::transform_iterator(h_expected1.begin(), [](auto str) { return str != nullptr; }));
  std::vector<char const*> h_expected2{
    nullptr, nullptr, "bc", "", "ab", "cd", nullptr, nullptr, nullptr};
  cudf::test::strings_column_wrapper expected2(
    h_expected2.begin(),
    h_expected2.end(),
    cuda::transform_iterator(h_expected2.begin(), [](auto str) { return str != nullptr; }));
  std::vector<char const*> h_expected3{
    nullptr, nullptr, "déf", "bc", "cd", "", nullptr, nullptr, nullptr};
  cudf::test::strings_column_wrapper expected3(
    h_expected3.begin(),
    h_expected3.end(),
    cuda::transform_iterator(h_expected3.begin(), [](auto str) { return str != nullptr; }));
  std::vector<std::unique_ptr<cudf::column>> expected_columns;
  expected_columns.push_back(expected1.release());
  expected_columns.push_back(expected2.release());
  expected_columns.push_back(expected3.release());
  auto expected = std::make_unique<cudf::table>(std::move(expected_columns));

  auto results = cudf::strings::rsplit(strings_view, cudf::string_scalar("_"));
  EXPECT_TRUE(results->num_columns() == 3);
  CUDF_TEST_EXPECT_TABLES_EQUAL(*results, *expected);
}

TEST_F(StringsSplitTest, RSplitWithMax)
{
  cudf::test::strings_column_wrapper strings(
    {"Héllo::thesé::world", "are::some", "tést::String:", ":last::one", ":::", "x::::y"});
  cudf::strings_column_view strings_view(strings);

  cudf::test::strings_column_wrapper expected1(
    {"Héllo::thesé", "are", "tést", ":last", ":", "x::"});
  cudf::test::strings_column_wrapper expected2({"world", "some", "String:", "one", "", "y"});
  std::vector<std::unique_ptr<cudf::column>> expected_columns;
  expected_columns.push_back(expected1.release());
  expected_columns.push_back(expected2.release());
  auto expected = std::make_unique<cudf::table>(std::move(expected_columns));

  auto results = cudf::strings::rsplit(strings_view, cudf::string_scalar("::"), 1);
  EXPECT_TRUE(results->num_columns() == 2);
  CUDF_TEST_EXPECT_TABLES_EQUAL(*results, *expected);
}

TEST_F(StringsSplitTest, RSplitWhitespace)
{
  std::vector<char const*> h_strings{"héllo", nullptr, "a_bc_déf", "", " a\tb ", " a\r bbb   c"};
  cudf::test::strings_column_wrapper strings(
    h_strings.begin(), h_strings.end(), cuda::transform_iterator(h_strings.begin(), [](auto str) {
      return str != nullptr;
    }));

  cudf::strings_column_view strings_view(strings);
  std::vector<char const*> h_expected1{"héllo", nullptr, "a_bc_déf", nullptr, "a", "a"};
  cudf::test::strings_column_wrapper expected1(
    h_expected1.begin(),
    h_expected1.end(),
    cuda::transform_iterator(h_expected1.begin(), [](auto str) { return str != nullptr; }));
  std::vector<char const*> h_expected2{nullptr, nullptr, nullptr, nullptr, "b", "bbb"};
  cudf::test::strings_column_wrapper expected2(
    h_expected2.begin(),
    h_expected2.end(),
    cuda::transform_iterator(h_expected2.begin(), [](auto str) { return str != nullptr; }));
  std::vector<char const*> h_expected3{nullptr, nullptr, nullptr, nullptr, nullptr, "c"};
  cudf::test::strings_column_wrapper expected3(
    h_expected3.begin(),
    h_expected3.end(),
    cuda::transform_iterator(h_expected3.begin(), [](auto str) { return str != nullptr; }));
  std::vector<std::unique_ptr<cudf::column>> expected_columns;
  expected_columns.push_back(expected1.release());
  expected_columns.push_back(expected2.release());
  expected_columns.push_back(expected3.release());
  auto expected = std::make_unique<cudf::table>(std::move(expected_columns));

  auto results = cudf::strings::rsplit(strings_view);
  EXPECT_TRUE(results->num_columns() == 3);
  CUDF_TEST_EXPECT_TABLES_EQUAL(*results, *expected);
}

TEST_F(StringsSplitTest, RSplitWhitespaceWithMax)
{
  auto const input = cudf::test::strings_column_wrapper(
    {"a bc d", "a  bc  d", " ab cd e", "ab cd e ", " ab cd e ", " abc ", "", " "});
  auto const sv = cudf::strings_column_view(input);

  auto expected1 = cudf::test::strings_column_wrapper(
    {"a bc", "a  bc", " ab cd", "ab cd", " ab cd", "abc", "", ""}, {1, 1, 1, 1, 1, 1, 0, 0});
  auto expected2 = cudf::test::strings_column_wrapper({"d", "d", "e", "e", "e", "", "", ""},
                                                      {1, 1, 1, 1, 1, 0, 0, 0});
  std::vector<std::unique_ptr<cudf::column>> expected_columns;
  expected_columns.push_back(expected1.release());
  expected_columns.push_back(expected2.release());
  auto expected = std::make_unique<cudf::table>(std::move(expected_columns));

  auto const results = cudf::strings::rsplit(sv, cudf::string_scalar(""), 1);
  EXPECT_TRUE(results->num_columns() == 2);
  CUDF_TEST_EXPECT_TABLES_EQUAL(*results, *expected);
}

TEST_F(StringsSplitTest, SplitWhitespaceCapNotReached)
{
  // maxsplit=2 (max_tokens=3): "a  b  " and " a " have only 2 and 1 natural tokens respectively
  // and must not retain trailing whitespace; "a  b  c  d" hits the cap and retains "c  d".
  auto const input = cudf::test::strings_column_wrapper({"a  b  ", " a ", "a  b  c  d"});
  auto const sv    = cudf::strings_column_view(input);

  auto const split_result = cudf::strings::split(sv, cudf::string_scalar(""), 2);
  auto c0                 = cudf::test::strings_column_wrapper({"a", "a", "a"});
  auto c1                 = cudf::test::strings_column_wrapper({"b", "", "b"}, {true, false, true});
  auto c2 = cudf::test::strings_column_wrapper({"", "", "c  d"}, {false, false, true});
  std::vector<std::unique_ptr<cudf::column>> split_cols;
  split_cols.push_back(c0.release());
  split_cols.push_back(c1.release());
  split_cols.push_back(c2.release());
  CUDF_TEST_EXPECT_TABLES_EQUIVALENT(*split_result,
                                     *std::make_unique<cudf::table>(std::move(split_cols)));

  // Same for rsplit: " a  b  " and " a " must not retain leading whitespace on the first slot.
  auto const rinput = cudf::test::strings_column_wrapper({"  b  a", " a ", "d  c  b  a"});
  auto const rsv    = cudf::strings_column_view(rinput);

  auto const rsplit_result = cudf::strings::rsplit(rsv, cudf::string_scalar(""), 2);
  // "  b  a"  → token_count=2, cap not reached → col0="b", col1="a",   col2=null
  // " a "     → token_count=1, cap not reached → col0="a", col1=null,  col2=null
  // "d  c  b  a" → token_count=3, cap reached  → col0="d  c", col1="b", col2="a"
  auto r0 = cudf::test::strings_column_wrapper({"b", "a", "d  c"});
  auto r1 = cudf::test::strings_column_wrapper({"a", "", "b"}, {true, false, true});
  auto r2 = cudf::test::strings_column_wrapper({"", "", "a"}, {false, false, true});
  std::vector<std::unique_ptr<cudf::column>> rsplit_cols;
  rsplit_cols.push_back(r0.release());
  rsplit_cols.push_back(r1.release());
  rsplit_cols.push_back(r2.release());
  CUDF_TEST_EXPECT_TABLES_EQUIVALENT(*rsplit_result,
                                     *std::make_unique<cudf::table>(std::move(rsplit_cols)));
}

TEST_F(StringsSplitTest, SplitRecord)
{
  auto const validity = cudf::test::iterators::null_at(1);
  auto const input    = cudf::test::strings_column_wrapper(
    {" Héllo thesé", "", "are some  ", "tést String", "", " 123 "}, validity);
  auto const sv = cudf::strings_column_view(input);

  auto const result = cudf::strings::split_record(sv, cudf::string_scalar(" "));
  using LCW         = cudf::test::lists_column_wrapper<cudf::string_view>;
  LCW expected({{"", "Héllo", "thesé"},
                {},
                {"are", "some", "", ""},
                {"tést", "String"},
                {""},
                {"", "123", ""}},
               validity);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
}

TEST_F(StringsSplitTest, SplitRecordWithMaxSplit)
{
  auto const validity = cudf::test::iterators::null_at(1);
  auto const input    = cudf::test::strings_column_wrapper(
    {" Héllo thesé", "", "are some  ", "tést String", "", " 123 "}, validity);
  auto const sv = cudf::strings_column_view(input);

  auto const result = cudf::strings::split_record(sv, cudf::string_scalar(" "), 1);

  using LCW = cudf::test::lists_column_wrapper<cudf::string_view>;
  LCW expected({{"", "Héllo thesé"}, {}, {"are", "some  "}, {"tést", "String"}, {""}, {"", "123 "}},
               validity);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
}

TEST_F(StringsSplitTest, SplitRecordWhitespace)
{
  auto const validity = cudf::test::iterators::null_at(1);
  auto const input    = cudf::test::strings_column_wrapper(
    {"   Héllo thesé", "", "are\tsome  ", "tést\nString", "  ", "", " 123 "}, validity);
  auto const sv = cudf::strings_column_view(input);

  auto result = cudf::strings::split_record(sv);

  using LCW = cudf::test::lists_column_wrapper<cudf::string_view>;
  LCW expected({{"Héllo", "thesé"}, {}, {"are", "some"}, {"tést", "String"}, {}, {}, {"123"}},
               validity);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
}

TEST_F(StringsSplitTest, SplitRecordWhitespaceWithMaxSplit)
{
  auto const validity = cudf::test::iterators::null_at(1);
  auto const input    = cudf::test::strings_column_wrapper(
    {"   Héllo thesé  ", "", "are\tsome  ", "tést\nString", "  ", "", " 123 "}, validity);
  auto const sv = cudf::strings_column_view(input);

  auto const result = cudf::strings::split_record(sv, cudf::string_scalar(""), 1);
  using LCW         = cudf::test::lists_column_wrapper<cudf::string_view>;
  LCW expected({{"Héllo", "thesé  "}, {}, {"are", "some  "}, {"tést", "String"}, {}, {}, {"123"}},
               validity);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
}

TEST_F(StringsSplitTest, SplitAllEmpty)
{
  auto input     = cudf::test::strings_column_wrapper({"", "", "", ""});
  auto sv        = cudf::strings_column_view(input);
  auto empty     = cudf::string_scalar("");
  auto delimiter = cudf::string_scalar("s");

  auto result = cudf::strings::split(sv, delimiter);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view().column(0), input);
  result = cudf::strings::rsplit(sv, delimiter);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view().column(0), input);

  // whitespace hits a special case where nothing matches returns an all-null column
  auto expected = cudf::test::strings_column_wrapper({"", "", "", ""}, {0, 0, 0, 0});
  result        = cudf::strings::split(sv, empty);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->view().column(0), expected);
  result = cudf::strings::rsplit(sv, empty);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->view().column(0), expected);
}

TEST_F(StringsSplitTest, SplitRecordAllEmpty)
{
  auto input     = cudf::test::strings_column_wrapper({"", "", "", ""});
  auto sv        = cudf::strings_column_view(input);
  auto empty     = cudf::string_scalar("");
  auto delimiter = cudf::string_scalar("s");

  using LCW = cudf::test::lists_column_wrapper<cudf::string_view>;
  LCW expected({{""}, {""}, {""}, {""}});
  LCW expected_empty({{}, {}, {}, {}});

  auto result = cudf::strings::split_record(sv, delimiter);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
  result = cudf::strings::split_record(sv, empty);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected_empty);

  result = cudf::strings::rsplit_record(sv, delimiter);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
  result = cudf::strings::rsplit_record(sv, empty);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected_empty);
}

TEST_F(StringsSplitTest, MultiByteDelimiters)
{
  // Overlapping delimiters
  auto input =
    cudf::test::strings_column_wrapper({"u::", "w:::x", "y::::z", "::a", ":::b", ":::c:::"});
  auto view = cudf::strings_column_view(input);
  using LCW = cudf::test::lists_column_wrapper<cudf::string_view>;
  {
    auto result = cudf::strings::split_record(view, cudf::string_scalar("::"));
    auto expected_left =
      LCW({{"u", ""}, {"w", ":x"}, {"y", "", "z"}, {"", "a"}, {"", ":b"}, {"", ":c", ":"}});
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected_left);
    result = cudf::strings::rsplit_record(view, cudf::string_scalar("::"));
    auto expected_right =
      LCW({{"u", ""}, {"w:", "x"}, {"y", "", "z"}, {"", "a"}, {":", "b"}, {":", "c:", ""}});
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected_right);
  }
  {
    auto result = cudf::strings::split(view, cudf::string_scalar("::"));

    auto c0 = cudf::test::strings_column_wrapper({"u", "w", "y", "", "", ""});
    auto c1 = cudf::test::strings_column_wrapper({"", ":x", "", "a", ":b", ":c"});
    auto c2 = cudf::test::strings_column_wrapper({"", "", "z", "", "", ":"},
                                                 {false, false, true, false, false, true});
    std::vector<std::unique_ptr<cudf::column>> expected_columns;
    expected_columns.push_back(c0.release());
    expected_columns.push_back(c1.release());
    expected_columns.push_back(c2.release());
    auto expected_left = std::make_unique<cudf::table>(std::move(expected_columns));
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(*result, *expected_left);

    result = cudf::strings::rsplit(view, cudf::string_scalar("::"));

    c0 = cudf::test::strings_column_wrapper({"u", "w:", "y", "", ":", ":"});
    c1 = cudf::test::strings_column_wrapper({"", "x", "", "a", "b", "c:"});
    c2 = cudf::test::strings_column_wrapper({"", "", "z", "", "", ""},
                                            {false, false, true, false, false, true});
    expected_columns.push_back(c0.release());
    expected_columns.push_back(c1.release());
    expected_columns.push_back(c2.release());
    auto expected_right = std::make_unique<cudf::table>(std::move(expected_columns));
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(*result, *expected_right);
  }

  // Delimiters that span across adjacent strings
  input = cudf::test::strings_column_wrapper({"{a=1}:{b=2}:", "{c=3}", ":{}:{}"});
  view  = cudf::strings_column_view(input);
  {
    auto result   = cudf::strings::split_record(view, cudf::string_scalar("}:{"));
    auto expected = LCW({{"{a=1", "b=2}:"}, {"{c=3}"}, {":{", "}"}});
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
    result = cudf::strings::rsplit_record(view, cudf::string_scalar("}:{"));
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
  }
  {
    auto result = cudf::strings::split(view, cudf::string_scalar("}:{"));

    auto c0 = cudf::test::strings_column_wrapper({"{a=1", "{c=3}", ":{"});
    auto c1 = cudf::test::strings_column_wrapper({"b=2}:", "", "}"}, {true, false, true});
    std::vector<std::unique_ptr<cudf::column>> expected_columns;
    expected_columns.push_back(c0.release());
    expected_columns.push_back(c1.release());
    auto expected = std::make_unique<cudf::table>(std::move(expected_columns));
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(*result, *expected);

    result = cudf::strings::rsplit(view, cudf::string_scalar("}:{"));
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(*result, *expected);
  }

  // Delimiter longer than some string rows — those rows are returned as-is
  input = cudf::test::strings_column_wrapper({"a", "ab::cd", "b", "ef::gh::ij", "c"});
  view  = cudf::strings_column_view(input);
  {
    auto result   = cudf::strings::split_record(view, cudf::string_scalar("::"));
    auto expected = LCW{{"a"}, {"ab", "cd"}, {"b"}, {"ef", "gh", "ij"}, {"c"}};
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
    result = cudf::strings::rsplit_record(view, cudf::string_scalar("::"));
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
  }
  {
    auto result = cudf::strings::split(view, cudf::string_scalar("::"));
    auto c0     = cudf::test::strings_column_wrapper({"a", "ab", "b", "ef", "c"});
    auto c1     = cudf::test::strings_column_wrapper({"", "cd", "", "gh", ""},
                                                     {false, true, false, true, false});
    auto c2     = cudf::test::strings_column_wrapper({"", "", "", "ij", ""},
                                                     {false, false, false, true, false});
    std::vector<std::unique_ptr<cudf::column>> expected_columns;
    expected_columns.push_back(c0.release());
    expected_columns.push_back(c1.release());
    expected_columns.push_back(c2.release());
    auto expected = std::make_unique<cudf::table>(std::move(expected_columns));
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(*result, *expected);

    result = cudf::strings::rsplit(view, cudf::string_scalar("::"));
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(*result, *expected);
  }
}

TEST_F(StringsSplitTest, SplitRegex)
{
  std::vector<char const*> h_strings{" Héllo thesé", nullptr, "are some  ", "tést String", ""};
  auto validity =
    cuda::transform_iterator(h_strings.begin(), [](auto str) { return str != nullptr; });
  cudf::test::strings_column_wrapper input(h_strings.begin(), h_strings.end(), validity);
  auto sv = cudf::strings_column_view(input);

  {
    auto pattern = std::string("\\s+");

    cudf::test::strings_column_wrapper col0({"", "", "are", "tést", ""}, validity);
    cudf::test::strings_column_wrapper col1({"Héllo", "", "some", "String", ""},
                                            {true, false, true, true, false});
    cudf::test::strings_column_wrapper col2({"thesé", "", "", "", ""},
                                            {true, false, true, false, false});
    auto expected = cudf::table_view({col0, col1, col2});
    auto prog     = cudf::strings::regex_program::create(pattern);
    auto result   = cudf::strings::split_re(sv, *prog);
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(result->view(), expected);

    // rsplit == split when using default parameters
    result = cudf::strings::rsplit_re(sv, *prog);
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(result->view(), expected);
  }

  {
    auto pattern = std::string("[eé]");

    cudf::test::strings_column_wrapper col0({" H", "", "ar", "t", ""}, validity);
    cudf::test::strings_column_wrapper col1({"llo th", "", " som", "st String", ""},
                                            {true, false, true, true, false});
    cudf::test::strings_column_wrapper col2({"s", "", "  ", "", ""},
                                            {true, false, true, false, false});
    cudf::test::strings_column_wrapper col3({"", "", "", "", ""},
                                            {true, false, false, false, false});
    auto expected = cudf::table_view({col0, col1, col2, col3});
    auto prog     = cudf::strings::regex_program::create(pattern);
    auto result   = cudf::strings::split_re(sv, *prog);
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(result->view(), expected);

    // rsplit == split when using default parameters
    result = cudf::strings::rsplit_re(sv, *prog);
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(result->view(), expected);
  }
}

TEST_F(StringsSplitTest, SplitRecordRegex)
{
  std::vector<char const*> h_strings{" Héllo thesé", nullptr, "are some  ", "tést String", ""};
  auto validity =
    cuda::transform_iterator(h_strings.begin(), [](auto str) { return str != nullptr; });
  cudf::test::strings_column_wrapper input(h_strings.begin(), h_strings.end(), validity);
  auto sv = cudf::strings_column_view(input);

  using LCW = cudf::test::lists_column_wrapper<cudf::string_view>;
  {
    auto pattern = std::string("\\s+");

    LCW expected({{"", "Héllo", "thesé"}, {}, {"are", "some", ""}, {"tést", "String"}, {""}},
                 validity);
    auto prog   = cudf::strings::regex_program::create(pattern);
    auto result = cudf::strings::split_record_re(sv, *prog);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->view(), expected);

    // rsplit == split when using default parameters
    result = cudf::strings::rsplit_record_re(sv, *prog);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->view(), expected);
  }

  {
    auto pattern = std::string("[eé]");

    LCW expected({{" H", "llo th", "s", ""}, {}, {"ar", " som", "  "}, {"t", "st String"}, {""}},
                 validity);
    auto prog   = cudf::strings::regex_program::create(pattern);
    auto result = cudf::strings::split_record_re(sv, *prog);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->view(), expected);

    // rsplit == split when using default parameters
    result = cudf::strings::rsplit_record_re(sv, *prog);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->view(), expected);
  }
}

TEST_F(StringsSplitTest, SplitRecordRegexOutputResource)
{
  auto input  = cudf::test::strings_column_wrapper({"a_b-c", "", "d_e", "f"});
  auto sv     = cudf::strings_column_view(input);
  auto prog   = cudf::strings::regex_program::create("[_-]");
  auto stream = cudf::test::get_default_stream();

  for (auto split_fn : {cudf::strings::split_record_re, cudf::strings::rsplit_record_re}) {
    auto output_mr = rmm::mr::statistics_resource_adaptor(cudf::get_current_device_resource_ref());
    auto result    = split_fn(sv, *prog, -1, stream, output_mr);
    stream.sync();
    EXPECT_EQ(result->alloc_size(), static_cast<std::size_t>(output_mr.get_bytes_counter().value));
  }
}

TEST_F(StringsSplitTest, SplitRegexLiteralFastPath)
{
  auto input =
    cudf::test::strings_column_wrapper({"a::b::c", "", "::d::", "e", ""}, {1, 0, 1, 1, 1});
  auto const sv    = cudf::strings_column_view(input);
  auto const prog  = cudf::strings::regex_program::create("::");
  auto const delim = cudf::string_scalar("::");

  // split_re with literal pattern == split
  CUDF_TEST_EXPECT_TABLES_EQUAL(cudf::strings::split_re(sv, *prog)->view(),
                                cudf::strings::split(sv, delim)->view());

  // rsplit_re with literal pattern == rsplit
  CUDF_TEST_EXPECT_TABLES_EQUAL(cudf::strings::rsplit_re(sv, *prog)->view(),
                                cudf::strings::rsplit(sv, delim)->view());

  // split_re with maxsplit
  CUDF_TEST_EXPECT_TABLES_EQUAL(cudf::strings::split_re(sv, *prog, 1)->view(),
                                cudf::strings::split(sv, delim, 1)->view());

  // rsplit_re with maxsplit
  CUDF_TEST_EXPECT_TABLES_EQUAL(cudf::strings::rsplit_re(sv, *prog, 1)->view(),
                                cudf::strings::rsplit(sv, delim, 1)->view());

  // split_record_re with literal pattern == split_record
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(cudf::strings::split_record_re(sv, *prog)->view(),
                                 cudf::strings::split_record(sv, delim)->view());

  // rsplit_record_re with literal pattern == rsplit_record
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(cudf::strings::rsplit_record_re(sv, *prog)->view(),
                                 cudf::strings::rsplit_record(sv, delim)->view());

  // split_record_re with maxsplit
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(cudf::strings::split_record_re(sv, *prog, 1)->view(),
                                 cudf::strings::split_record(sv, delim, 1)->view());

  // rsplit_record_re with maxsplit
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(cudf::strings::rsplit_record_re(sv, *prog, 1)->view(),
                                 cudf::strings::rsplit_record(sv, delim, 1)->view());
}

TEST_F(StringsSplitTest, SplitRecordRegexLazyQuantifier)
{
  auto const input = cudf::test::strings_column_wrapper({"\rbaab\r\ra"});
  auto const sv    = cudf::strings_column_view(input);
  using LCW        = cudf::test::lists_column_wrapper<cudf::string_view>;

  {
    LCW expected({{"\rbaa", "\ra"}});
    auto const prog =
      cudf::strings::regex_program::create("[^ \v\n\t\r\f]\\r+?\\n*",
                                           cudf::strings::regex_flags::EXT_NEWLINE,
                                           cudf::strings::capture_groups::NON_CAPTURE);
    auto const result = cudf::strings::split_record_re(sv, *prog);

    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
  }

  {
    LCW expected({{"\rbaa", "a"}});
    auto const prog =
      cudf::strings::regex_program::create("[^ \v\n\t\r\f]\\r+\\n*",
                                           cudf::strings::regex_flags::EXT_NEWLINE,
                                           cudf::strings::capture_groups::NON_CAPTURE);
    auto const result = cudf::strings::split_record_re(sv, *prog);

    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
  }
}

TEST_F(StringsSplitTest, SplitRegexWithMaxSplit)
{
  std::vector<char const*> h_strings{" Héllo\tthesé", nullptr, "are\nsome  ", "tést\rString", ""};
  auto validity =
    cuda::transform_iterator(h_strings.begin(), [](auto str) { return str != nullptr; });
  cudf::test::strings_column_wrapper input(h_strings.begin(), h_strings.end(), validity);
  auto sv = cudf::strings_column_view(input);
  {
    auto pattern = std::string("\\s+");

    cudf::test::strings_column_wrapper col0({"", "", "are", "tést", ""},
                                            {true, false, true, true, true});
    cudf::test::strings_column_wrapper col1({"Héllo\tthesé", "", "some  ", "String", ""},
                                            {true, false, true, true, false});
    auto expected = cudf::table_view({col0, col1});
    auto prog     = cudf::strings::regex_program::create(pattern);
    auto result   = cudf::strings::split_re(sv, *prog, 1);
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(result->view(), expected);

    // split everything is the same output as maxsplit==2 for the test input column here
    result         = cudf::strings::split_re(sv, *prog, 2);
    auto expected2 = cudf::strings::split_re(sv, *prog);
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(result->view(), expected2->view());
    result = cudf::strings::split_re(sv, *prog, 3);
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(result->view(), expected2->view());
  }
  {
    auto pattern = std::string("\\s");

    using LCW = cudf::test::lists_column_wrapper<cudf::string_view>;
    LCW expected1({{"", "Héllo\tthesé"}, {}, {"are", "some  "}, {"tést", "String"}, {""}},
                  validity);
    auto prog   = cudf::strings::regex_program::create(pattern);
    auto result = cudf::strings::split_record_re(sv, *prog, 1);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->view(), expected1);

    result = cudf::strings::split_record_re(sv, *prog, 2);
    LCW expected2({{"", "Héllo", "thesé"}, {}, {"are", "some", " "}, {"tést", "String"}, {""}},
                  validity);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->view(), expected2);

    // split everything is the same output as maxsplit==3 for the test input column here
    result         = cudf::strings::split_record_re(sv, *prog, 3);
    auto expected0 = cudf::strings::split_record_re(sv, *prog);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->view(), expected0->view());
    result = cudf::strings::split_record_re(sv, *prog, 3);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->view(), expected0->view());
  }
}

TEST_F(StringsSplitTest, SplitRegexWordBoundary)
{
  cudf::test::strings_column_wrapper input({"a", "ab", "-+", "e\né"});
  auto sv = cudf::strings_column_view(input);
  {
    auto pattern = std::string("\\b");

    cudf::test::strings_column_wrapper col0({"", "", "-+", ""});
    cudf::test::strings_column_wrapper col1({"a", "ab", "", "e"}, {true, true, false, true});
    cudf::test::strings_column_wrapper col2({"", "", "", "\n"}, {true, true, false, true});
    cudf::test::strings_column_wrapper col3({"", "", "", "é"}, {false, false, false, true});
    cudf::test::strings_column_wrapper col4({"", "", "", ""}, {false, false, false, true});
    auto expected = cudf::table_view({col0, col1, col2, col3, col4});
    auto prog     = cudf::strings::regex_program::create(pattern);
    auto result   = cudf::strings::split_re(sv, *prog);
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(result->view(), expected);
  }
  {
    auto pattern = std::string("\\B");

    using LCW = cudf::test::lists_column_wrapper<cudf::string_view>;
    LCW expected({{"a"}, {"a", "b"}, {"", "-", "+", ""}, {"e\né"}});
    auto prog   = cudf::strings::regex_program::create(pattern);
    auto result = cudf::strings::split_record_re(sv, *prog);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->view(), expected);
  }
}

TEST_F(StringsSplitTest, SplitRegexAllEmpty)
{
  auto input = cudf::test::strings_column_wrapper({"", "", "", ""});
  auto sv    = cudf::strings_column_view(input);
  auto prog  = cudf::strings::regex_program::create("[ _]");

  auto result = cudf::strings::split_re(sv, *prog);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view().column(0), input);
  result = cudf::strings::rsplit_re(sv, *prog);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view().column(0), input);

  auto rec_result = cudf::strings::split_record_re(sv, *prog);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->view().column(0), input);
  rec_result = cudf::strings::rsplit_record_re(sv, *prog);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->view().column(0), input);
}

TEST_F(StringsSplitTest, SplitRegexEmptyPattern)
{
  auto input = cudf::test::strings_column_wrapper({"bab", "", "日a", ""}, {1, 1, 1, 0});
  auto sv    = cudf::strings_column_view(input);

  using LCW = cudf::test::lists_column_wrapper<cudf::string_view>;
  // an empty pattern matches before and after each character
  for (auto const pattern : {"", "(?:)"}) {
    auto prog = cudf::strings::regex_program::create(pattern);

    LCW expected({{"", "b", "a", "b", ""}, {"", ""}, {"", "日", "a", ""}, {}},
                 cudf::test::iterators::null_at(3));
    auto results = cudf::strings::split_record_re(sv, *prog);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(results->view(), expected);
    results = cudf::strings::rsplit_record_re(sv, *prog);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(results->view(), expected);

    auto col0           = cudf::test::strings_column_wrapper({"", "", "", ""}, {1, 1, 1, 0});
    auto col1           = cudf::test::strings_column_wrapper({"b", "", "日", ""}, {1, 1, 1, 0});
    auto col2           = cudf::test::strings_column_wrapper({"a", "", "a", ""}, {1, 0, 1, 0});
    auto col3           = cudf::test::strings_column_wrapper({"b", "", "", ""}, {1, 0, 1, 0});
    auto col4           = cudf::test::strings_column_wrapper({"", "", "", ""}, {1, 0, 0, 0});
    auto expected_table = cudf::table_view({col0, col1, col2, col3, col4});
    auto table_results  = cudf::strings::split_re(sv, *prog);
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(table_results->view(), expected_table);
    table_results = cudf::strings::rsplit_re(sv, *prog);
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(table_results->view(), expected_table);

    // maxsplit limits the number of empty matches used
    expected = LCW({{"", "bab"}, {"", ""}, {"", "日a"}, {}}, cudf::test::iterators::null_at(3));
    results  = cudf::strings::split_record_re(sv, *prog, 1);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(results->view(), expected);
    expected = LCW({{"bab", ""}, {"", ""}, {"日a", ""}, {}}, cudf::test::iterators::null_at(3));
    results  = cudf::strings::rsplit_record_re(sv, *prog, 1);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(results->view(), expected);
  }
}

TEST_F(StringsSplitTest, RSplitRecord)
{
  std::vector<char const*> h_strings{
    "héllo", nullptr, "a_bc_déf", "a__bc", "_ab_cd", "ab_cd_", "", " a b ", " a  bbb   c"};
  auto validity =
    cuda::transform_iterator(h_strings.begin(), [](auto str) { return str != nullptr; });
  cudf::test::strings_column_wrapper strings(h_strings.begin(), h_strings.end(), validity);

  using LCW = cudf::test::lists_column_wrapper<cudf::string_view>;
  LCW expected({{"héllo"},
                {},
                {"a", "bc", "déf"},
                {"a", "", "bc"},
                {"", "ab", "cd"},
                {"ab", "cd", ""},
                {""},
                {" a b "},
                {" a  bbb   c"}},
               validity);
  auto result =
    cudf::strings::rsplit_record(cudf::strings_column_view(strings), cudf::string_scalar("_"));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
}

TEST_F(StringsSplitTest, RSplitRecordWithMaxSplit)
{
  std::vector<char const*> h_strings{"héllo",
                                     nullptr,
                                     "a_bc_déf",
                                     "___a__bc",
                                     "_ab_cd_",
                                     "ab_cd_",
                                     "",
                                     " a b ___",
                                     "___ a  bbb   c"};
  auto validity =
    cuda::transform_iterator(h_strings.begin(), [](auto str) { return str != nullptr; });
  cudf::test::strings_column_wrapper strings(h_strings.begin(), h_strings.end(), validity);

  using LCW = cudf::test::lists_column_wrapper<cudf::string_view>;
  LCW expected({{"héllo"},
                {},
                {"a", "bc", "déf"},
                {"___a", "", "bc"},
                {"_ab", "cd", ""},
                {"ab", "cd", ""},
                {""},
                {" a b _", "", ""},
                {"_", "", " a  bbb   c"}},
               validity);

  auto result =
    cudf::strings::rsplit_record(cudf::strings_column_view(strings), cudf::string_scalar("_"), 2);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
}

TEST_F(StringsSplitTest, RSplitRecordWhitespace)
{
  std::vector<char const*> h_strings{"héllo", nullptr, "a_bc_déf", "", " a\tb ", " a\r bbb   c"};
  auto validity =
    cuda::transform_iterator(h_strings.begin(), [](auto str) { return str != nullptr; });
  cudf::test::strings_column_wrapper strings(h_strings.begin(), h_strings.end(), validity);

  using LCW = cudf::test::lists_column_wrapper<cudf::string_view>;
  LCW expected({{"héllo"}, {}, {"a_bc_déf"}, {}, {"a", "b"}, {"a", "bbb", "c"}}, validity);

  auto result = cudf::strings::rsplit_record(cudf::strings_column_view(strings));

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
}

TEST_F(StringsSplitTest, RSplitRecordWhitespaceWithMaxSplit)
{
  std::vector<char const*> h_strings{
    "  héllo Asher ", nullptr, "   a_bc_déf   ", "", " a\tb ", " a\r bbb   c"};
  auto validity =
    cuda::transform_iterator(h_strings.begin(), [](auto str) { return str != nullptr; });
  cudf::test::strings_column_wrapper strings(h_strings.begin(), h_strings.end(), validity);

  using LCW = cudf::test::lists_column_wrapper<cudf::string_view>;
  LCW expected({{"  héllo", "Asher"}, {}, {"a_bc_déf"}, {}, {" a", "b"}, {" a\r bbb", "c"}},
               validity);

  auto result =
    cudf::strings::rsplit_record(cudf::strings_column_view(strings), cudf::string_scalar(""), 1);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
}

TEST_F(StringsSplitTest, RSplitRegexWithMaxSplit)
{
  std::vector<char const*> h_strings{" Héllo\tthesé", nullptr, "are some\n ", "tést\rString", ""};
  auto validity =
    cuda::transform_iterator(h_strings.begin(), [](auto str) { return str != nullptr; });
  cudf::test::strings_column_wrapper input(h_strings.begin(), h_strings.end(), validity);
  auto sv = cudf::strings_column_view(input);

  auto pattern = std::string("\\s+");
  auto prog    = cudf::strings::regex_program::create(pattern);

  {
    cudf::test::strings_column_wrapper col0({" Héllo", "", "are some", "tést", ""}, validity);
    cudf::test::strings_column_wrapper col1({"thesé", "", "", "String", ""},
                                            {true, false, true, true, false});
    auto expected = cudf::table_view({col0, col1});
    auto result   = cudf::strings::rsplit_re(sv, *prog, 1);
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(result->view(), expected);
  }
  {
    using LCW = cudf::test::lists_column_wrapper<cudf::string_view>;
    LCW expected({{" Héllo", "thesé"}, {}, {"are some", ""}, {"tést", "String"}, {""}}, validity);
    auto result = cudf::strings::rsplit_record_re(sv, *prog, 1);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->view(), expected);

    // split everything is the same output as any maxsplit > 2 for the test input column here
    result         = cudf::strings::rsplit_record_re(sv, *prog, 3);
    auto expected0 = cudf::strings::rsplit_record_re(sv, *prog);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->view(), expected0->view());
    result = cudf::strings::rsplit_record_re(sv, *prog, 3);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->view(), expected0->view());
  }
}

TEST_F(StringsSplitTest, SplitZeroSizeStringsColumns)
{
  auto const zero_size_strings_column = cudf::make_empty_column(cudf::type_id::STRING)->view();

  auto prog    = cudf::strings::regex_program::create("\\s");
  auto results = cudf::strings::split(zero_size_strings_column);
  EXPECT_TRUE(results->num_columns() == 1);
  EXPECT_TRUE(results->num_rows() == 0);
  results = cudf::strings::rsplit(zero_size_strings_column);
  EXPECT_TRUE(results->num_columns() == 1);
  EXPECT_TRUE(results->num_rows() == 0);
  results = cudf::strings::split_re(zero_size_strings_column, *prog);
  EXPECT_TRUE(results->num_columns() == 1);
  EXPECT_TRUE(results->num_rows() == 0);
  results = cudf::strings::rsplit_re(zero_size_strings_column, *prog);
  EXPECT_TRUE(results->num_columns() == 1);
  EXPECT_TRUE(results->num_rows() == 0);

  auto target      = cudf::string_scalar(" ");
  auto list_result = cudf::strings::split_record(zero_size_strings_column);
  EXPECT_TRUE(list_result->size() == 0);
  list_result = cudf::strings::rsplit_record(zero_size_strings_column);
  EXPECT_TRUE(list_result->size() == 0);
  list_result = cudf::strings::split_record(zero_size_strings_column, target);
  EXPECT_TRUE(list_result->size() == 0);
  list_result = cudf::strings::rsplit_record(zero_size_strings_column, target);
  EXPECT_TRUE(list_result->size() == 0);
  list_result = cudf::strings::split_record_re(zero_size_strings_column, *prog);
  EXPECT_TRUE(list_result->size() == 0);
  list_result = cudf::strings::rsplit_record_re(zero_size_strings_column, *prog);
  EXPECT_TRUE(list_result->size() == 0);

  auto part_result = cudf::strings::split_part(zero_size_strings_column);
  EXPECT_TRUE(part_result->size() == 0);
  part_result = cudf::strings::split_part(zero_size_strings_column, target, 1);
  EXPECT_TRUE(part_result->size() == 0);
}

// This test specifically for https://github.com/rapidsai/custrings/issues/119
TEST_F(StringsSplitTest, AllNullsCase)
{
  cudf::test::strings_column_wrapper input({"", "", ""}, {false, false, false});
  auto sv   = cudf::strings_column_view(input);
  auto prog = cudf::strings::regex_program::create("-");

  auto results = cudf::strings::split(sv);
  EXPECT_TRUE(results->num_columns() == 1);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(results->get_column(0).view(), input);
  results = cudf::strings::split(sv, cudf::string_scalar("-"));
  EXPECT_TRUE(results->num_columns() == 1);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(results->get_column(0).view(), input);
  results = cudf::strings::rsplit(sv);
  EXPECT_TRUE(results->num_columns() == 1);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(results->get_column(0).view(), input);
  results = cudf::strings::rsplit(sv, cudf::string_scalar("-"));
  EXPECT_TRUE(results->num_columns() == 1);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(results->get_column(0).view(), input);
  results = cudf::strings::split_re(sv, *prog);
  EXPECT_TRUE(results->num_columns() == 1);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(results->get_column(0).view(), input);
  results = cudf::strings::rsplit_re(sv, *prog);
  EXPECT_TRUE(results->num_columns() == 1);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(results->get_column(0).view(), input);

  auto target      = cudf::string_scalar(" ");
  auto list_result = cudf::strings::split_record(sv);
  using LCW        = cudf::test::lists_column_wrapper<cudf::string_view>;
  LCW expected({{}, {}, {}}, cudf::test::iterators::all_nulls());
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(list_result->view(), expected);
  list_result = cudf::strings::rsplit_record(sv);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(list_result->view(), expected);
  list_result = cudf::strings::split_record(sv, target);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(list_result->view(), expected);
  list_result = cudf::strings::rsplit_record(sv, target);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(list_result->view(), expected);
  list_result = cudf::strings::split_record_re(sv, *prog);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(list_result->view(), expected);
  list_result = cudf::strings::rsplit_record_re(sv, *prog);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(list_result->view(), expected);

  auto part_result = cudf::strings::split_part(sv, cudf::string_scalar("-"), 0);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(part_result->view(), input);
  part_result = cudf::strings::split_part(sv, cudf::string_scalar("-"), 1);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(part_result->view(), input);
}

TEST_F(StringsSplitTest, SplitWhitespaceCapNotReachedWideStrings)
{
  auto const pad = std::string(200, 'x');
  using LCW      = cudf::test::lists_column_wrapper<cudf::string_view>;

  {
    auto const h_input =
      std::vector<std::string>({"a  " + pad + "  ", " " + pad + " ", "a  " + pad + "  b  c"});
    auto const input = cudf::test::strings_column_wrapper(h_input.begin(), h_input.end());
    auto const sv    = cudf::strings_column_view(input);

    auto const result = cudf::strings::split_record(sv, cudf::string_scalar(""), 2);
    LCW expected{{"a", pad}, {pad}, {"a", pad, "b  c"}};
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
  }

  {
    auto const h_input =
      std::vector<std::string>({"  " + pad + "  a", " " + pad + " ", "c  b  " + pad + "  a"});
    auto const input = cudf::test::strings_column_wrapper(h_input.begin(), h_input.end());
    auto const sv    = cudf::strings_column_view(input);

    auto const result = cudf::strings::rsplit_record(sv, cudf::string_scalar(""), 2);
    LCW expected{{pad, "a"}, {pad}, {"c  b", pad, "a"}};
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
  }
}

TEST_F(StringsSplitTest, SplitPart)
{
  cudf::test::strings_column_wrapper input({"a-b-c", "é-bb-c", "a-bé-ccc", "", "", "xx-yy zz"},
                                           {true, true, true, false, true, true});
  auto sv        = cudf::strings_column_view(input);
  auto delimiter = cudf::string_scalar("-");

  auto result   = cudf::strings::split_part(sv, delimiter, 0);
  auto expected = cudf::test::strings_column_wrapper({"a", "é", "a", "", "", "xx"},
                                                     {true, true, true, false, true, true});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->view(), expected);

  result   = cudf::strings::split_part(sv, delimiter, 1);
  expected = cudf::test::strings_column_wrapper({"b", "bb", "bé", "", "", "yy zz"},
                                                {true, true, true, false, false, true});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->view(), expected);

  result   = cudf::strings::split_part(sv, delimiter, 2);
  expected = cudf::test::strings_column_wrapper({"c", "c", "ccc", "", "", ""},
                                                {true, true, true, false, false, false});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->view(), expected);

  result   = cudf::strings::split_part(sv, delimiter, 3);
  expected = cudf::test::strings_column_wrapper({"", "", "", "", "", ""},
                                                {false, false, false, false, false, false});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->view(), expected);

  result   = cudf::strings::split_part(sv, cudf::string_scalar("-bé-"), 1);
  expected = cudf::test::strings_column_wrapper({"", "", "ccc", "", "", ""},
                                                {false, false, true, false, false, false});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->view(), expected);
}

TEST_F(StringsSplitTest, SplitPartWhitespace)
{
  cudf::test::strings_column_wrapper input({"a b  c", "é  bb c", " a bé ccc ", "", "", "xx yy-zz"},
                                           {true, true, true, false, true, true});
  auto sv        = cudf::strings_column_view(input);
  auto delimiter = cudf::string_scalar("");

  auto result   = cudf::strings::split_part(sv, delimiter, 0);
  auto expected = cudf::test::strings_column_wrapper({"a", "é", "a", "", "", "xx"},
                                                     {true, true, true, false, false, true});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->view(), expected);

  result   = cudf::strings::split_part(sv, delimiter, 1);
  expected = cudf::test::strings_column_wrapper({"b", "bb", "bé", "", "", "yy-zz"},
                                                {true, true, true, false, false, true});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->view(), expected);

  result   = cudf::strings::split_part(sv, delimiter, 2);
  expected = cudf::test::strings_column_wrapper({"c", "c", "ccc", "", "", ""},
                                                {true, true, true, false, false, false});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->view(), expected);

  result   = cudf::strings::split_part(sv, delimiter, 3);
  expected = cudf::test::strings_column_wrapper({"", "", "", "", "", ""},
                                                {false, false, false, false, false, false});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->view(), expected);
}

TEST_F(StringsSplitTest, Partition)
{
  std::vector<char const*> h_strings{
    "héllo", nullptr, "a_bc_déf", "a__bc", "_ab_cd", "ab_cd_", "", " a b "};
  std::vector<char const*> h_expecteds{
    "héllo", nullptr, "a", "a", "", "ab",    "",       " a b ", "",      nullptr, "_", "_",
    "_",     "_",     "",  "",  "", nullptr, "bc_déf", "_bc",   "ab_cd", "cd_",   "",  ""};

  cudf::test::strings_column_wrapper strings(
    h_strings.begin(), h_strings.end(), cuda::transform_iterator(h_strings.begin(), [](auto str) {
      return str != nullptr;
    }));
  cudf::strings_column_view strings_view(strings);
  auto results = cudf::strings::partition(strings_view, cudf::string_scalar("_"));
  EXPECT_TRUE(results->num_columns() == 3);

  auto exp_itr = h_expecteds.begin();
  cudf::test::strings_column_wrapper expected1(
    exp_itr, exp_itr + h_strings.size(), cuda::transform_iterator(h_strings.begin(), [](auto str) {
      return str != nullptr;
    }));
  exp_itr += h_strings.size();
  cudf::test::strings_column_wrapper expected2(
    exp_itr, exp_itr + h_strings.size(), cuda::transform_iterator(h_strings.begin(), [](auto str) {
      return str != nullptr;
    }));
  exp_itr += h_strings.size();
  cudf::test::strings_column_wrapper expected3(
    exp_itr, exp_itr + h_strings.size(), cuda::transform_iterator(h_strings.begin(), [](auto str) {
      return str != nullptr;
    }));
  std::vector<std::unique_ptr<cudf::column>> expected_columns;
  expected_columns.push_back(expected1.release());
  expected_columns.push_back(expected2.release());
  expected_columns.push_back(expected3.release());
  auto expected = std::make_unique<cudf::table>(std::move(expected_columns));

  CUDF_TEST_EXPECT_TABLES_EQUAL(*results, *expected);
}

TEST_F(StringsSplitTest, PartitionWhitespace)
{
  std::vector<char const*> h_strings{
    "héllo", nullptr, "a bc déf", "a  bc", " ab cd", "ab cd ", "", "a_b"};
  std::vector<char const*> h_expecteds{"héllo", nullptr, "a",      "a",   "",      "ab",  "", "a_b",
                                       "",      nullptr, " ",      " ",   " ",     " ",   "", "",
                                       "",      nullptr, "bc déf", " bc", "ab cd", "cd ", "", ""};

  cudf::test::strings_column_wrapper strings(
    h_strings.begin(), h_strings.end(), cuda::transform_iterator(h_strings.begin(), [](auto str) {
      return str != nullptr;
    }));
  cudf::strings_column_view strings_view(strings);
  auto results = cudf::strings::partition(strings_view);
  EXPECT_TRUE(results->num_columns() == 3);

  auto exp_itr = h_expecteds.begin();
  cudf::test::strings_column_wrapper expected1(
    exp_itr, exp_itr + h_strings.size(), cuda::transform_iterator(h_strings.begin(), [](auto str) {
      return str != nullptr;
    }));
  exp_itr += h_strings.size();
  cudf::test::strings_column_wrapper expected2(
    exp_itr, exp_itr + h_strings.size(), cuda::transform_iterator(h_strings.begin(), [](auto str) {
      return str != nullptr;
    }));
  exp_itr += h_strings.size();
  cudf::test::strings_column_wrapper expected3(
    exp_itr, exp_itr + h_strings.size(), cuda::transform_iterator(h_strings.begin(), [](auto str) {
      return str != nullptr;
    }));
  std::vector<std::unique_ptr<cudf::column>> expected_columns;
  expected_columns.push_back(expected1.release());
  expected_columns.push_back(expected2.release());
  expected_columns.push_back(expected3.release());
  auto expected = std::make_unique<cudf::table>(std::move(expected_columns));

  CUDF_TEST_EXPECT_TABLES_EQUAL(*results, *expected);
}

TEST_F(StringsSplitTest, RPartition)
{
  std::vector<char const*> h_strings{
    "héllo", nullptr, "a_bc_déf", "a__bc", "_ab_cd", "ab_cd_", "", " a b "};
  std::vector<char const*> h_expecteds{"",      nullptr, "a_bc", "a_", "_ab", "ab_cd", "", "",
                                       "",      nullptr, "_",    "_",  "_",   "_",     "", "",
                                       "héllo", nullptr, "déf",  "bc", "cd",  "",      "", " a b "};

  cudf::test::strings_column_wrapper strings(
    h_strings.begin(), h_strings.end(), cuda::transform_iterator(h_strings.begin(), [](auto str) {
      return str != nullptr;
    }));
  cudf::strings_column_view strings_view(strings);
  auto results = cudf::strings::rpartition(strings_view, cudf::string_scalar("_"));
  EXPECT_TRUE(results->num_columns() == 3);

  auto exp_itr = h_expecteds.begin();
  cudf::test::strings_column_wrapper expected1(
    exp_itr, exp_itr + h_strings.size(), cuda::transform_iterator(h_strings.begin(), [](auto str) {
      return str != nullptr;
    }));
  exp_itr += h_strings.size();
  cudf::test::strings_column_wrapper expected2(
    exp_itr, exp_itr + h_strings.size(), cuda::transform_iterator(h_strings.begin(), [](auto str) {
      return str != nullptr;
    }));
  exp_itr += h_strings.size();
  cudf::test::strings_column_wrapper expected3(
    exp_itr, exp_itr + h_strings.size(), cuda::transform_iterator(h_strings.begin(), [](auto str) {
      return str != nullptr;
    }));
  std::vector<std::unique_ptr<cudf::column>> expected_columns;
  expected_columns.push_back(expected1.release());
  expected_columns.push_back(expected2.release());
  expected_columns.push_back(expected3.release());
  auto expected = std::make_unique<cudf::table>(std::move(expected_columns));

  CUDF_TEST_EXPECT_TABLES_EQUAL(*results, *expected);
}

TEST_F(StringsSplitTest, RPartitionWhitespace)
{
  std::vector<char const*> h_strings{
    "héllo", nullptr, "a bc déf", "a  bc", " ab cd", "ab cd ", "", "a_b"};
  std::vector<char const*> h_expecteds{"",      nullptr, "a bc", "a ", " ab", "ab cd", "", "",
                                       "",      nullptr, " ",    " ",  " ",   " ",     "", "",
                                       "héllo", nullptr, "déf",  "bc", "cd",  "",      "", "a_b"};

  cudf::test::strings_column_wrapper strings(
    h_strings.begin(), h_strings.end(), cuda::transform_iterator(h_strings.begin(), [](auto str) {
      return str != nullptr;
    }));
  cudf::strings_column_view strings_view(strings);
  auto results = cudf::strings::rpartition(strings_view);
  EXPECT_TRUE(results->num_columns() == 3);

  auto exp_itr = h_expecteds.begin();
  cudf::test::strings_column_wrapper expected1(
    exp_itr, exp_itr + h_strings.size(), cuda::transform_iterator(h_strings.begin(), [](auto str) {
      return str != nullptr;
    }));
  exp_itr += h_strings.size();
  cudf::test::strings_column_wrapper expected2(
    exp_itr, exp_itr + h_strings.size(), cuda::transform_iterator(h_strings.begin(), [](auto str) {
      return str != nullptr;
    }));
  exp_itr += h_strings.size();
  cudf::test::strings_column_wrapper expected3(
    exp_itr, exp_itr + h_strings.size(), cuda::transform_iterator(h_strings.begin(), [](auto str) {
      return str != nullptr;
    }));
  std::vector<std::unique_ptr<cudf::column>> expected_columns;
  expected_columns.push_back(expected1.release());
  expected_columns.push_back(expected2.release());
  expected_columns.push_back(expected3.release());
  auto expected = std::make_unique<cudf::table>(std::move(expected_columns));

  CUDF_TEST_EXPECT_TABLES_EQUAL(*results, *expected);
}

TEST_F(StringsSplitTest, PartitionZeroSizeStringsColumns)
{
  auto const zero_size_strings_column = cudf::make_empty_column(cudf::type_id::STRING)->view();

  auto results = cudf::strings::partition(zero_size_strings_column);
  EXPECT_TRUE(results->num_columns() == 0);
  results = cudf::strings::rpartition(zero_size_strings_column);
  EXPECT_TRUE(results->num_columns() == 0);
}

TEST_F(StringsSplitTest, InvalidParameter)
{
  cudf::test::strings_column_wrapper input({"string left intentionally blank"});
  auto strings_view = cudf::strings_column_view(input);
  EXPECT_THROW(cudf::strings::split(strings_view, cudf::string_scalar("", false)),
               cudf::logic_error);
  EXPECT_THROW(cudf::strings::rsplit(strings_view, cudf::string_scalar("", false)),
               cudf::logic_error);
  EXPECT_THROW(cudf::strings::split_record(strings_view, cudf::string_scalar("", false)),
               cudf::logic_error);
  EXPECT_THROW(cudf::strings::rsplit_record(strings_view, cudf::string_scalar("", false)),
               cudf::logic_error);
  EXPECT_THROW(cudf::strings::partition(strings_view, cudf::string_scalar("", false)),
               cudf::logic_error);
  EXPECT_THROW(cudf::strings::rpartition(strings_view, cudf::string_scalar("", false)),
               cudf::logic_error);
  EXPECT_THROW(cudf::strings::split_part(strings_view, cudf::string_scalar("", false), 0),
               std::invalid_argument);
  EXPECT_THROW(cudf::strings::split_part(strings_view, cudf::string_scalar(" "), -1),
               std::invalid_argument);
}

TEST_F(StringsSplitTest, SplitRegexSlicedWithNulls)
{
  // rows 0 and 7 are outside the slice and would split if the offset were ignored
  auto const input = cudf::test::strings_column_wrapper(
    {"q r outside", "", "a b c", "", "", "d", "e f", "s t outside"},
    cudf::test::iterators::nulls_at({1, 4}));
  auto const sliced = cudf::slice(input, {1, 7}).front();
  auto const sv     = cudf::strings_column_view(sliced);
  auto const nulls  = cudf::test::iterators::nulls_at({0, 3});

  auto const prog = cudf::strings::regex_program::create("\\s+");

  {
    auto results = cudf::strings::split_re(sv, *prog, 1);
    auto col0    = cudf::test::strings_column_wrapper({"", "a", "", "", "d", "e"}, nulls);
    auto col1    = cudf::test::strings_column_wrapper({"", "b c", "", "", "", "f"},
                                                   cudf::test::iterators::nulls_at({0, 2, 3, 4}));
    CUDF_TEST_EXPECT_TABLES_EQUAL(*results, cudf::table_view({col0, col1}));
  }
  {
    auto results = cudf::strings::rsplit_re(sv, *prog, 1);
    auto col0    = cudf::test::strings_column_wrapper({"", "a b", "", "", "d", "e"}, nulls);
    auto col1    = cudf::test::strings_column_wrapper({"", "c", "", "", "", "f"},
                                                   cudf::test::iterators::nulls_at({0, 2, 3, 4}));
    CUDF_TEST_EXPECT_TABLES_EQUAL(*results, cudf::table_view({col0, col1}));
  }

  using LCW = cudf::test::lists_column_wrapper<cudf::string_view>;
  {
    auto results = cudf::strings::split_record_re(sv, *prog);
    LCW expected({{}, {"a", "b", "c"}, {""}, {}, {"d"}, {"e", "f"}}, nulls);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
  }
  {
    auto results = cudf::strings::rsplit_record_re(sv, *prog, 1);
    LCW expected({{}, {"a b", "c"}, {""}, {}, {"d"}, {"e", "f"}}, nulls);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
  }
}

TEST_F(StringsSplitTest, SlicedWideExplicitDelimiter)
{
  // Wide sliced rows exercise global position selection with first_offset > 0.
  auto const pad_a = std::string(130, 'a') + "é";
  auto const pad_b = std::string(130, 'b') + "ü";
  std::vector<std::string> const rows{
    "prefix::drop:",
    ":x::" + pad_a + "::" + pad_b + "::c",
    "",
    "",
    pad_a + ":::" + pad_b,
    pad_b + ":",
    ":suffix::drop",
  };
  auto const input =
    cudf::test::strings_column_wrapper(rows.begin(), rows.end(), cudf::test::iterators::null_at(2));
  auto const sliced    = cudf::slice(input, {1, 6}).front();
  auto const sv        = cudf::strings_column_view(sliced);
  auto const delimiter = cudf::string_scalar{"::"};
  auto const row_null  = cudf::test::iterators::null_at(1);

  {
    auto const col0 = cudf::test::strings_column_wrapper({":x", "", "", pad_a, pad_b + ":"},
                                                         {true, false, true, true, true});
    auto const col1 = cudf::test::strings_column_wrapper(
      {pad_a + "::" + pad_b + "::c", "", "", ":" + pad_b, ""}, {true, false, false, true, false});
    auto const result = cudf::strings::split(sv, delimiter, 1);
    CUDF_TEST_EXPECT_TABLES_EQUAL(result->view(), cudf::table_view({col0, col1}));
  }
  {
    auto const col0 = cudf::test::strings_column_wrapper(
      {":x::" + pad_a + "::" + pad_b, "", "", pad_a + ":", pad_b + ":"},
      {true, false, true, true, true});
    auto const col1   = cudf::test::strings_column_wrapper({"c", "", "", pad_b, ""},
                                                           {true, false, false, true, false});
    auto const result = cudf::strings::rsplit(sv, delimiter, 1);
    CUDF_TEST_EXPECT_TABLES_EQUAL(result->view(), cudf::table_view({col0, col1}));
  }

  using LCW = cudf::test::lists_column_wrapper<cudf::string_view>;
  {
    LCW const expected(
      {{":x", pad_a + "::" + pad_b + "::c"}, {}, {""}, {pad_a, ":" + pad_b}, {pad_b + ":"}},
      row_null);
    auto const result = cudf::strings::split_record(sv, delimiter, 1);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
  }
  {
    LCW const expected(
      {{":x::" + pad_a + "::" + pad_b, "c"}, {}, {""}, {pad_a + ":", pad_b}, {pad_b + ":"}},
      row_null);
    auto const result = cudf::strings::rsplit_record(sv, delimiter, 1);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
  }
  {
    auto const expected0 = cudf::test::strings_column_wrapper({":x", "", "", pad_a, pad_b + ":"},
                                                              {true, false, true, true, true});
    auto const part0     = cudf::strings::split_part(sv, delimiter, 0);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(part0->view(), expected0);

    auto const expected1 = cudf::test::strings_column_wrapper({pad_a, "", "", ":" + pad_b, ""},
                                                              {true, false, false, true, false});
    auto const part1     = cudf::strings::split_part(sv, delimiter, 1);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(part1->view(), expected1);
  }
}

TEST_F(StringsSplitTest, SlicedWideWhitespace)
{
  auto const pad_a = std::string(130, 'a') + "é";
  auto const pad_b = std::string(130, 'b') + "ü";
  std::vector<std::string> const rows{
    "prefix   drop ",
    "  " + pad_a + "\t " + pad_b + "  c ",
    "",
    "   ",
    " " + pad_a + " ",
    pad_b,
    " suffix\tdrop",
  };
  auto const input =
    cudf::test::strings_column_wrapper(rows.begin(), rows.end(), cudf::test::iterators::null_at(2));
  auto const sliced   = cudf::slice(input, {1, 6}).front();
  auto const sv       = cudf::strings_column_view(sliced);
  auto const delim    = cudf::string_scalar{""};
  auto const row_null = cudf::test::iterators::null_at(1);

  {
    auto const col0   = cudf::test::strings_column_wrapper({pad_a, "", "", pad_a, pad_b},
                                                           {true, false, false, true, true});
    auto const col1   = cudf::test::strings_column_wrapper({pad_b + "  c ", "", "", "", ""},
                                                           {true, false, false, false, false});
    auto const result = cudf::strings::split(sv, delim, 1);
    CUDF_TEST_EXPECT_TABLES_EQUAL(result->view(), cudf::table_view({col0, col1}));
  }
  {
    auto const col0 = cudf::test::strings_column_wrapper(
      {"  " + pad_a + "\t " + pad_b, "", "", pad_a, pad_b}, {true, false, false, true, true});
    auto const col1 =
      cudf::test::strings_column_wrapper({"c", "", "", "", ""}, {true, false, false, false, false});
    auto const result = cudf::strings::rsplit(sv, delim, 1);
    CUDF_TEST_EXPECT_TABLES_EQUAL(result->view(), cudf::table_view({col0, col1}));
  }

  using LCW = cudf::test::lists_column_wrapper<cudf::string_view>;
  {
    LCW const expected({{pad_a, pad_b + "  c "}, {}, {}, {pad_a}, {pad_b}}, row_null);
    auto const result = cudf::strings::split_record(sv, delim, 1);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
  }
  {
    LCW const expected({{"  " + pad_a + "\t " + pad_b, "c"}, {}, {}, {pad_a}, {pad_b}}, row_null);
    auto const result = cudf::strings::rsplit_record(sv, delim, 1);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
  }
  {
    auto const expected0 = cudf::test::strings_column_wrapper({pad_a, "", "", pad_a, pad_b},
                                                              {true, false, false, true, true});
    auto const part0     = cudf::strings::split_part(sv, delim, 0);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(part0->view(), expected0);

    auto const expected1 = cudf::test::strings_column_wrapper({pad_b, "", "", "", ""},
                                                              {true, false, false, false, false});
    auto const part1     = cudf::strings::split_part(sv, delim, 1);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(part1->view(), expected1);
  }
}

TEST_F(StringsSplitTest, SplitPartSlicedEmptyStrings)
{
  auto const input  = cudf::test::strings_column_wrapper({"prefix::a b", "", "", "suffix::c d"});
  auto const sliced = cudf::slice(input, {1, 3}).front();
  auto const sv     = cudf::strings_column_view(sliced);

  {
    auto const expected0 = cudf::test::strings_column_wrapper({"", ""});
    auto const part0     = cudf::strings::split_part(sv, cudf::string_scalar{"::"}, 0);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(part0->view(), expected0);

    auto const expected1 = cudf::test::strings_column_wrapper({"", ""}, {false, false});
    auto const part1     = cudf::strings::split_part(sv, cudf::string_scalar{"::"}, 1);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(part1->view(), expected1);
  }
  {
    auto const expected0 = cudf::test::strings_column_wrapper({"", ""}, {false, false});
    auto const part0     = cudf::strings::split_part(sv, cudf::string_scalar{""}, 0);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(part0->view(), expected0);
  }
}
