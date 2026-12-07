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
#include <cudf/strings/contains.hpp>
#include <cudf/strings/extract.hpp>
#include <cudf/strings/findall.hpp>
#include <cudf/strings/regex/regex_program.hpp>
#include <cudf/strings/replace_re.hpp>
#include <cudf/strings/split/partition.hpp>
#include <cudf/strings/split/split.hpp>
#include <cudf/strings/split/split_re.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/table/table.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <rmm/mr/statistics_resource_adaptor.hpp>

#include <cuda/iterator>

#include <limits>
#include <vector>

struct StringsRegexSplitTest : public cudf::test::BaseFixture,
                               public ::testing::WithParamInterface<cudf::strings::regex_backend> {
};

INSTANTIATE_TEST_SUITE_P(Backends,
                         StringsRegexSplitTest,
                         ::testing::Values(cudf::strings::regex_backend::INTERPRETER,
                                           cudf::strings::regex_backend::EXPERIMENTAL_JIT));

TEST_P(StringsRegexSplitTest, SplitRegex)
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
    auto prog     = cudf::strings::regex_program::create(pattern, GetParam());
    auto result   = cudf::strings::split_re(sv, *prog);
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(result->view(), expected);

    // rsplit == split when using default parameters
    auto rprog = cudf::strings::regex_program::create(pattern, GetParam());
    result     = cudf::strings::rsplit_re(sv, *rprog);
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
    auto prog     = cudf::strings::regex_program::create(pattern, GetParam());
    auto result   = cudf::strings::split_re(sv, *prog);
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(result->view(), expected);

    // rsplit == split when using default parameters
    auto rprog = cudf::strings::regex_program::create(pattern, GetParam());
    result     = cudf::strings::rsplit_re(sv, *rprog);
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(result->view(), expected);
  }
}

TEST_P(StringsRegexSplitTest, SplitRecordRegex)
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
    auto prog   = cudf::strings::regex_program::create(pattern, GetParam());
    auto result = cudf::strings::split_record_re(sv, *prog);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->view(), expected);

    // rsplit == split when using default parameters
    auto rprog = cudf::strings::regex_program::create(pattern, GetParam());
    result     = cudf::strings::rsplit_record_re(sv, *rprog);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->view(), expected);
  }

  {
    auto pattern = std::string("[eé]");

    LCW expected({{" H", "llo th", "s", ""}, {}, {"ar", " som", "  "}, {"t", "st String"}, {""}},
                 validity);
    auto prog   = cudf::strings::regex_program::create(pattern, GetParam());
    auto result = cudf::strings::split_record_re(sv, *prog);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->view(), expected);

    // rsplit == split when using default parameters
    auto rprog = cudf::strings::regex_program::create(pattern, GetParam());
    result     = cudf::strings::rsplit_record_re(sv, *rprog);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->view(), expected);
  }
}

TEST_P(StringsRegexSplitTest, SplitRecordRegexOutputResource)
{
  auto input     = cudf::test::strings_column_wrapper({"a_b-c", "", "d_e", "f"});
  auto sv        = cudf::strings_column_view(input);
  auto prog      = cudf::strings::regex_program::create("[_-]", GetParam());
  auto stream    = cudf::test::get_default_stream();
  auto output_mr = rmm::mr::statistics_resource_adaptor(cudf::get_current_device_resource_ref());
  auto result    = cudf::strings::split_record_re(sv, *prog, -1, stream, output_mr);
  stream.sync();
  EXPECT_EQ(result->alloc_size(), static_cast<std::size_t>(output_mr.get_bytes_counter().value));
}

TEST_P(StringsRegexSplitTest, RSplitRecordRegexOutputResource)
{
  auto input     = cudf::test::strings_column_wrapper({"a_b-c", "", "d_e", "f"});
  auto sv        = cudf::strings_column_view(input);
  auto prog      = cudf::strings::regex_program::create("[_-]", GetParam());
  auto stream    = cudf::test::get_default_stream();
  auto output_mr = rmm::mr::statistics_resource_adaptor(cudf::get_current_device_resource_ref());
  auto result    = cudf::strings::rsplit_record_re(sv, *prog, -1, stream, output_mr);
  stream.sync();
  EXPECT_EQ(result->alloc_size(), static_cast<std::size_t>(output_mr.get_bytes_counter().value));
}

TEST_P(StringsRegexSplitTest, SplitRegexLiteralFastPath)
{
  auto input =
    cudf::test::strings_column_wrapper({"a::b::c", "", "::d::", "e", ""}, {1, 0, 1, 1, 1});
  auto const sv    = cudf::strings_column_view(input);
  auto const delim = cudf::string_scalar("::");

  auto split_prog = cudf::strings::regex_program::create("::", GetParam());
  // split_re with literal pattern == split
  CUDF_TEST_EXPECT_TABLES_EQUAL(cudf::strings::split_re(sv, *split_prog)->view(),
                                cudf::strings::split(sv, delim)->view());

  auto reverse_split_prog = cudf::strings::regex_program::create("::", GetParam());
  // rsplit_re with literal pattern == rsplit
  CUDF_TEST_EXPECT_TABLES_EQUAL(cudf::strings::rsplit_re(sv, *reverse_split_prog)->view(),
                                cudf::strings::rsplit(sv, delim)->view());

  // split_re with maxsplit
  split_prog = cudf::strings::regex_program::create("::", GetParam());
  CUDF_TEST_EXPECT_TABLES_EQUAL(cudf::strings::split_re(sv, *split_prog, 1)->view(),
                                cudf::strings::split(sv, delim, 1)->view());

  // rsplit_re with maxsplit
  reverse_split_prog = cudf::strings::regex_program::create("::", GetParam());
  CUDF_TEST_EXPECT_TABLES_EQUAL(cudf::strings::rsplit_re(sv, *reverse_split_prog, 1)->view(),
                                cudf::strings::rsplit(sv, delim, 1)->view());

  auto split_record_prog = cudf::strings::regex_program::create("::", GetParam());
  // split_record_re with literal pattern == split_record
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(cudf::strings::split_record_re(sv, *split_record_prog)->view(),
                                 cudf::strings::split_record(sv, delim)->view());

  auto reverse_split_record_prog = cudf::strings::regex_program::create("::", GetParam());
  // rsplit_record_re with literal pattern == rsplit_record
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(
    cudf::strings::rsplit_record_re(sv, *reverse_split_record_prog)->view(),
    cudf::strings::rsplit_record(sv, delim)->view());

  // split_record_re with maxsplit
  split_record_prog = cudf::strings::regex_program::create("::", GetParam());
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(cudf::strings::split_record_re(sv, *split_record_prog, 1)->view(),
                                 cudf::strings::split_record(sv, delim, 1)->view());

  // rsplit_record_re with maxsplit
  reverse_split_record_prog = cudf::strings::regex_program::create("::", GetParam());
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(
    cudf::strings::rsplit_record_re(sv, *reverse_split_record_prog, 1)->view(),
    cudf::strings::rsplit_record(sv, delim, 1)->view());
}

TEST_P(StringsRegexSplitTest, SplitRecordRegexLazyQuantifier)
{
  auto const input = cudf::test::strings_column_wrapper({"\rbaab\r\ra"});
  auto const sv    = cudf::strings_column_view(input);
  using LCW        = cudf::test::lists_column_wrapper<cudf::string_view>;

  {
    LCW expected({{"\rbaa", "\ra"}});
    auto prog   = cudf::strings::regex_program::create("[^ \v\n\t\r\f]\\r+?\\n*",
                                                     GetParam(),
                                                     cudf::strings::regex_flags::EXT_NEWLINE,
                                                     cudf::strings::capture_groups::NON_CAPTURE);
    auto result = cudf::strings::split_record_re(sv, *prog);

    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
  }

  {
    LCW expected({{"\rbaa", "a"}});
    auto prog   = cudf::strings::regex_program::create("[^ \v\n\t\r\f]\\r+\\n*",
                                                     GetParam(),
                                                     cudf::strings::regex_flags::EXT_NEWLINE,
                                                     cudf::strings::capture_groups::NON_CAPTURE);
    auto result = cudf::strings::split_record_re(sv, *prog);

    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
  }
}

TEST_P(StringsRegexSplitTest, SplitRegexWithMaxSplit)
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
    auto prog     = cudf::strings::regex_program::create(pattern, GetParam());
    auto result   = cudf::strings::split_re(sv, *prog, 1);
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(result->view(), expected);

    // split everything is the same output as maxsplit==2 for the test input column here
    prog              = cudf::strings::regex_program::create(pattern, GetParam());
    result            = cudf::strings::split_re(sv, *prog, 2);
    auto default_prog = cudf::strings::regex_program::create(pattern, GetParam());
    auto expected2    = cudf::strings::split_re(sv, *default_prog);
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(result->view(), expected2->view());
    prog   = cudf::strings::regex_program::create(pattern, GetParam());
    result = cudf::strings::split_re(sv, *prog, 3);
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(result->view(), expected2->view());
  }
  {
    auto pattern = std::string("\\s");

    using LCW = cudf::test::lists_column_wrapper<cudf::string_view>;
    LCW expected1({{"", "Héllo\tthesé"}, {}, {"are", "some  "}, {"tést", "String"}, {""}},
                  validity);
    auto prog   = cudf::strings::regex_program::create(pattern, GetParam());
    auto result = cudf::strings::split_record_re(sv, *prog, 1);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->view(), expected1);

    prog   = cudf::strings::regex_program::create(pattern, GetParam());
    result = cudf::strings::split_record_re(sv, *prog, 2);
    LCW expected2({{"", "Héllo", "thesé"}, {}, {"are", "some", " "}, {"tést", "String"}, {""}},
                  validity);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->view(), expected2);

    // split everything is the same output as maxsplit==3 for the test input column here
    prog              = cudf::strings::regex_program::create(pattern, GetParam());
    result            = cudf::strings::split_record_re(sv, *prog, 3);
    auto default_prog = cudf::strings::regex_program::create(pattern, GetParam());
    auto expected0    = cudf::strings::split_record_re(sv, *default_prog);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->view(), expected0->view());
    result = cudf::strings::split_record_re(sv, *prog, 3);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->view(), expected0->view());
  }
}

TEST_P(StringsRegexSplitTest, SplitRegexWordBoundary)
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
    auto prog     = cudf::strings::regex_program::create(pattern, GetParam());
    auto result   = cudf::strings::split_re(sv, *prog);
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(result->view(), expected);
  }
  {
    auto pattern = std::string("\\B");

    using LCW = cudf::test::lists_column_wrapper<cudf::string_view>;
    LCW expected({{"a"}, {"a", "b"}, {"", "-", "+", ""}, {"e\né"}});
    auto prog   = cudf::strings::regex_program::create(pattern, GetParam());
    auto result = cudf::strings::split_record_re(sv, *prog);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->view(), expected);
  }
}

TEST_P(StringsRegexSplitTest, SplitRegexAllEmpty)
{
  auto input = cudf::test::strings_column_wrapper({"", "", "", ""});
  auto sv    = cudf::strings_column_view(input);
  auto prog  = cudf::strings::regex_program::create("[ _]", GetParam());

  auto result = cudf::strings::split_re(sv, *prog);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view().column(0), input);
  auto rprog = cudf::strings::regex_program::create("[ _]", GetParam());
  result     = cudf::strings::rsplit_re(sv, *rprog);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view().column(0), input);

  auto record_prog = cudf::strings::regex_program::create("[ _]", GetParam());
  auto rec_result  = cudf::strings::split_record_re(sv, *record_prog);
  using LCW        = cudf::test::lists_column_wrapper<cudf::string_view>;
  LCW expected_record({{""}, {""}, {""}, {""}});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(rec_result->view(), expected_record);
  auto rrecord_prog = cudf::strings::regex_program::create("[ _]", GetParam());
  rec_result        = cudf::strings::rsplit_record_re(sv, *rrecord_prog);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(rec_result->view(), expected_record);
}

TEST_P(StringsRegexSplitTest, RSplitRegexWithMaxSplit)
{
  std::vector<char const*> h_strings{" Héllo\tthesé", nullptr, "are some\n ", "tést\rString", ""};
  auto validity =
    cuda::transform_iterator(h_strings.begin(), [](auto str) { return str != nullptr; });
  cudf::test::strings_column_wrapper input(h_strings.begin(), h_strings.end(), validity);
  auto sv = cudf::strings_column_view(input);

  auto pattern = std::string("\\s+");
  auto prog    = cudf::strings::regex_program::create(pattern, GetParam());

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
    auto record_prog = cudf::strings::regex_program::create(pattern, GetParam());
    auto result      = cudf::strings::rsplit_record_re(sv, *record_prog, 1);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->view(), expected);

    // split everything is the same output as any maxsplit > 2 for the test input column here
    record_prog       = cudf::strings::regex_program::create(pattern, GetParam());
    result            = cudf::strings::rsplit_record_re(sv, *record_prog, 3);
    auto default_prog = cudf::strings::regex_program::create(pattern, GetParam());
    auto expected0    = cudf::strings::rsplit_record_re(sv, *default_prog);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->view(), expected0->view());
    result = cudf::strings::rsplit_record_re(sv, *record_prog, 3);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->view(), expected0->view());

    auto maxsplit = std::numeric_limits<cudf::size_type>::max();
    record_prog   = cudf::strings::regex_program::create(pattern, GetParam());
    result        = cudf::strings::rsplit_record_re(sv, *record_prog, maxsplit);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->view(), expected0->view());
  }
}

TEST_P(StringsRegexSplitTest, SplitZeroSizeStringsColumns)
{
  auto const zero_size_strings_column = cudf::make_empty_column(cudf::type_id::STRING)->view();

  auto prog    = cudf::strings::regex_program::create("\\s", GetParam());
  auto results = cudf::strings::split(zero_size_strings_column);
  EXPECT_TRUE(results->num_columns() == 1);
  EXPECT_TRUE(results->num_rows() == 0);
  results = cudf::strings::rsplit(zero_size_strings_column);
  EXPECT_TRUE(results->num_columns() == 1);
  EXPECT_TRUE(results->num_rows() == 0);
  results = cudf::strings::split_re(zero_size_strings_column, *prog);
  EXPECT_TRUE(results->num_columns() == 1);
  EXPECT_TRUE(results->num_rows() == 0);
  auto rprog = cudf::strings::regex_program::create("\\s", GetParam());
  results    = cudf::strings::rsplit_re(zero_size_strings_column, *rprog);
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
  auto record_prog = cudf::strings::regex_program::create("\\s", GetParam());
  list_result      = cudf::strings::split_record_re(zero_size_strings_column, *record_prog);
  EXPECT_TRUE(list_result->size() == 0);
  auto rrecord_prog = cudf::strings::regex_program::create("\\s", GetParam());
  list_result       = cudf::strings::rsplit_record_re(zero_size_strings_column, *rrecord_prog);
  EXPECT_TRUE(list_result->size() == 0);

  auto part_result = cudf::strings::split_part(zero_size_strings_column);
  EXPECT_TRUE(part_result->size() == 0);
  part_result = cudf::strings::split_part(zero_size_strings_column, target, 1);
  EXPECT_TRUE(part_result->size() == 0);
}

// This test specifically for https://github.com/rapidsai/custrings/issues/119
TEST_P(StringsRegexSplitTest, AllNullsCase)
{
  cudf::test::strings_column_wrapper input({"", "", ""}, {false, false, false});
  auto sv   = cudf::strings_column_view(input);
  auto prog = cudf::strings::regex_program::create("-", GetParam());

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
  auto rprog = cudf::strings::regex_program::create("-", GetParam());
  results    = cudf::strings::rsplit_re(sv, *rprog);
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
  auto record_prog = cudf::strings::regex_program::create("-", GetParam());
  list_result      = cudf::strings::split_record_re(sv, *record_prog);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(list_result->view(), expected);
  auto rrecord_prog = cudf::strings::regex_program::create("-", GetParam());
  list_result       = cudf::strings::rsplit_record_re(sv, *rrecord_prog);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(list_result->view(), expected);

  auto part_result = cudf::strings::split_part(sv, cudf::string_scalar("-"), 0);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(part_result->view(), input);
  part_result = cudf::strings::split_part(sv, cudf::string_scalar("-"), 1);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(part_result->view(), input);
}

TEST_P(StringsRegexSplitTest, InvalidParameter)
{
  cudf::test::strings_column_wrapper input({"string left intentionally blank"});
  auto strings_view = cudf::strings_column_view(input);
  auto prog         = cudf::strings::regex_program::create("", GetParam());
  EXPECT_THROW(cudf::strings::split(strings_view, cudf::string_scalar("", false)),
               cudf::logic_error);
  EXPECT_THROW(cudf::strings::rsplit(strings_view, cudf::string_scalar("", false)),
               cudf::logic_error);
  EXPECT_THROW(cudf::strings::split_record(strings_view, cudf::string_scalar("", false)),
               cudf::logic_error);
  EXPECT_THROW(cudf::strings::rsplit_record(strings_view, cudf::string_scalar("", false)),
               cudf::logic_error);
  EXPECT_THROW(cudf::strings::split_re(strings_view, *prog), cudf::logic_error);
  prog = cudf::strings::regex_program::create("", GetParam());
  EXPECT_THROW(cudf::strings::split_record_re(strings_view, *prog), cudf::logic_error);
  prog = cudf::strings::regex_program::create("", GetParam());
  EXPECT_THROW(cudf::strings::rsplit_re(strings_view, *prog), cudf::logic_error);
  prog = cudf::strings::regex_program::create("", GetParam());
  EXPECT_THROW(cudf::strings::rsplit_record_re(strings_view, *prog), cudf::logic_error);
  EXPECT_THROW(cudf::strings::partition(strings_view, cudf::string_scalar("", false)),
               cudf::logic_error);
  EXPECT_THROW(cudf::strings::rpartition(strings_view, cudf::string_scalar("", false)),
               cudf::logic_error);
  EXPECT_THROW(cudf::strings::split_part(strings_view, cudf::string_scalar("", false), 0),
               std::invalid_argument);
  EXPECT_THROW(cudf::strings::split_part(strings_view, cudf::string_scalar(" "), -1),
               std::invalid_argument);
}

TEST_P(StringsRegexSplitTest, SplitRegexSlicedWithNulls)
{
  // rows 0 and 7 are outside the slice and would split if the offset were ignored
  auto const input = cudf::test::strings_column_wrapper(
    {"q r outside", "", "a b c", "", "", "d", "e f", "s t outside"},
    cudf::test::iterators::nulls_at({1, 4}));
  auto const sliced = cudf::slice(input, {1, 7}).front();
  auto const sv     = cudf::strings_column_view(sliced);
  auto const nulls  = cudf::test::iterators::nulls_at({0, 3});

  auto const prog = cudf::strings::regex_program::create("\\s+", GetParam());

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
