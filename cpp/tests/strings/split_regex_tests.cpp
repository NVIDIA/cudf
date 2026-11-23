/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "regex_test_utilities.hpp"

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/default_stream.hpp>
#include <cudf_test/iterator_utilities.hpp>
#include <cudf_test/table_utilities.hpp>

#include <cudf/column/column_factories.hpp>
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

#include <limits>
#include <vector>

template <typename RegexBackend>
struct StringsRegexSplitTest : public cudf::test::BaseFixture {};

TYPED_TEST_SUITE(StringsRegexSplitTest, cudf::test::regex_backends);

TYPED_TEST(StringsRegexSplitTest, SplitRegex)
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
    auto prog     = TypeParam::create_split(pattern);
    auto result   = TypeParam::split_re(sv, *prog);
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(result->view(), expected);

    // rsplit == split when using default parameters
    auto rprog = TypeParam::create_rsplit(pattern);
    result     = TypeParam::rsplit_re(sv, *rprog);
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
    auto prog     = TypeParam::create_split(pattern);
    auto result   = TypeParam::split_re(sv, *prog);
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(result->view(), expected);

    // rsplit == split when using default parameters
    auto rprog = TypeParam::create_rsplit(pattern);
    result     = TypeParam::rsplit_re(sv, *rprog);
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(result->view(), expected);
  }
}

TYPED_TEST(StringsRegexSplitTest, SplitRecordRegex)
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
    auto prog   = TypeParam::create_split_record(pattern);
    auto result = TypeParam::split_record_re(sv, *prog);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->view(), expected);

    // rsplit == split when using default parameters
    auto rprog = TypeParam::create_rsplit_record(pattern);
    result     = TypeParam::rsplit_record_re(sv, *rprog);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->view(), expected);
  }

  {
    auto pattern = std::string("[eé]");

    LCW expected({{" H", "llo th", "s", ""}, {}, {"ar", " som", "  "}, {"t", "st String"}, {""}},
                 validity);
    auto prog   = TypeParam::create_split_record(pattern);
    auto result = TypeParam::split_record_re(sv, *prog);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->view(), expected);

    // rsplit == split when using default parameters
    auto rprog = TypeParam::create_rsplit_record(pattern);
    result     = TypeParam::rsplit_record_re(sv, *rprog);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->view(), expected);
  }
}

TYPED_TEST(StringsRegexSplitTest, SplitRecordRegexOutputResource)
{
  auto input     = cudf::test::strings_column_wrapper({"a_b-c", "", "d_e", "f"});
  auto sv        = cudf::strings_column_view(input);
  auto prog      = TypeParam::create_split_record("[_-]");
  auto stream    = cudf::test::get_default_stream();
  auto output_mr = rmm::mr::statistics_resource_adaptor(cudf::get_current_device_resource_ref());
  auto result    = TypeParam::split_record_re(sv, *prog, -1, stream, output_mr);
  stream.sync();
  EXPECT_EQ(result->alloc_size(), static_cast<std::size_t>(output_mr.get_bytes_counter().value));
}

TYPED_TEST(StringsRegexSplitTest, RSplitRecordRegexOutputResource)
{
  auto input     = cudf::test::strings_column_wrapper({"a_b-c", "", "d_e", "f"});
  auto sv        = cudf::strings_column_view(input);
  auto prog      = TypeParam::create_rsplit_record("[_-]");
  auto stream    = cudf::test::get_default_stream();
  auto output_mr = rmm::mr::statistics_resource_adaptor(cudf::get_current_device_resource_ref());
  auto result    = TypeParam::rsplit_record_re(sv, *prog, -1, stream, output_mr);
  stream.sync();
  EXPECT_EQ(result->alloc_size(), static_cast<std::size_t>(output_mr.get_bytes_counter().value));
}

TYPED_TEST(StringsRegexSplitTest, SplitRegexLiteralFastPath)
{
  auto input =
    cudf::test::strings_column_wrapper({"a::b::c", "", "::d::", "e", ""}, {1, 0, 1, 1, 1});
  auto const sv    = cudf::strings_column_view(input);
  auto const delim = cudf::string_scalar("::");

  auto split_prog = TypeParam::create_split("::");
  // split_re with literal pattern == split
  CUDF_TEST_EXPECT_TABLES_EQUAL(TypeParam::split_re(sv, *split_prog)->view(),
                                cudf::strings::split(sv, delim)->view());

  auto reverse_split_prog = TypeParam::create_rsplit("::");
  // rsplit_re with literal pattern == rsplit
  CUDF_TEST_EXPECT_TABLES_EQUAL(TypeParam::rsplit_re(sv, *reverse_split_prog)->view(),
                                cudf::strings::rsplit(sv, delim)->view());

  // split_re with maxsplit
  split_prog = TypeParam::create_split("::", {.maxsplit = 1});
  CUDF_TEST_EXPECT_TABLES_EQUAL(TypeParam::split_re(sv, *split_prog, 1)->view(),
                                cudf::strings::split(sv, delim, 1)->view());

  // rsplit_re with maxsplit
  reverse_split_prog = TypeParam::create_rsplit("::", {.maxsplit = 1});
  CUDF_TEST_EXPECT_TABLES_EQUAL(TypeParam::rsplit_re(sv, *reverse_split_prog, 1)->view(),
                                cudf::strings::rsplit(sv, delim, 1)->view());

  auto split_record_prog = TypeParam::create_split_record("::");
  // split_record_re with literal pattern == split_record
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(TypeParam::split_record_re(sv, *split_record_prog)->view(),
                                 cudf::strings::split_record(sv, delim)->view());

  auto reverse_split_record_prog = TypeParam::create_rsplit_record("::");
  // rsplit_record_re with literal pattern == rsplit_record
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(
    TypeParam::rsplit_record_re(sv, *reverse_split_record_prog)->view(),
    cudf::strings::rsplit_record(sv, delim)->view());

  // split_record_re with maxsplit
  split_record_prog = TypeParam::create_split_record("::", {.maxsplit = 1});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(TypeParam::split_record_re(sv, *split_record_prog, 1)->view(),
                                 cudf::strings::split_record(sv, delim, 1)->view());

  // rsplit_record_re with maxsplit
  reverse_split_record_prog = TypeParam::create_rsplit_record("::", {.maxsplit = 1});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(
    TypeParam::rsplit_record_re(sv, *reverse_split_record_prog, 1)->view(),
    cudf::strings::rsplit_record(sv, delim, 1)->view());
}

TYPED_TEST(StringsRegexSplitTest, SplitRecordRegexLazyQuantifier)
{
  auto const input = cudf::test::strings_column_wrapper({"\rbaab\r\ra"});
  auto const sv    = cudf::strings_column_view(input);
  using LCW        = cudf::test::lists_column_wrapper<cudf::string_view>;

  {
    LCW expected({{"\rbaa", "\ra"}});
    auto prog   = TypeParam::create_split_record("[^ \v\n\t\r\f]\\r+?\\n*",
                                               cudf::strings::regex_flags::EXT_NEWLINE,
                                               cudf::strings::capture_groups::NON_CAPTURE);
    auto result = TypeParam::split_record_re(sv, *prog);

    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
  }

  {
    LCW expected({{"\rbaa", "a"}});
    auto prog   = TypeParam::create_split_record("[^ \v\n\t\r\f]\\r+\\n*",
                                               cudf::strings::regex_flags::EXT_NEWLINE,
                                               cudf::strings::capture_groups::NON_CAPTURE);
    auto result = TypeParam::split_record_re(sv, *prog);

    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view(), expected);
  }
}

TYPED_TEST(StringsRegexSplitTest, SplitRegexWithMaxSplit)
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
    auto prog     = TypeParam::create_split(pattern, {.maxsplit = 1});
    auto result   = TypeParam::split_re(sv, *prog, 1);
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(result->view(), expected);

    // split everything is the same output as maxsplit==2 for the test input column here
    prog              = TypeParam::create_split(pattern, {.maxsplit = 2});
    result            = TypeParam::split_re(sv, *prog, 2);
    auto default_prog = TypeParam::create_split(pattern);
    auto expected2    = TypeParam::split_re(sv, *default_prog);
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(result->view(), expected2->view());
    prog   = TypeParam::create_split(pattern, {.maxsplit = 3});
    result = TypeParam::split_re(sv, *prog, 3);
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(result->view(), expected2->view());
  }
  {
    auto pattern = std::string("\\s");

    using LCW = cudf::test::lists_column_wrapper<cudf::string_view>;
    LCW expected1({{"", "Héllo\tthesé"}, {}, {"are", "some  "}, {"tést", "String"}, {""}},
                  validity);
    auto prog   = TypeParam::create_split_record(pattern, {.maxsplit = 1});
    auto result = TypeParam::split_record_re(sv, *prog, 1);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->view(), expected1);

    prog   = TypeParam::create_split_record(pattern, {.maxsplit = 2});
    result = TypeParam::split_record_re(sv, *prog, 2);
    LCW expected2({{"", "Héllo", "thesé"}, {}, {"are", "some", " "}, {"tést", "String"}, {""}},
                  validity);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->view(), expected2);

    // split everything is the same output as maxsplit==3 for the test input column here
    prog              = TypeParam::create_split_record(pattern, {.maxsplit = 3});
    result            = TypeParam::split_record_re(sv, *prog, 3);
    auto default_prog = TypeParam::create_split_record(pattern);
    auto expected0    = TypeParam::split_record_re(sv, *default_prog);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->view(), expected0->view());
    result = TypeParam::split_record_re(sv, *prog, 3);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->view(), expected0->view());
  }
}

TYPED_TEST(StringsRegexSplitTest, SplitRegexWordBoundary)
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
    auto prog     = TypeParam::create_split(pattern);
    auto result   = TypeParam::split_re(sv, *prog);
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(result->view(), expected);
  }
  {
    auto pattern = std::string("\\B");

    using LCW = cudf::test::lists_column_wrapper<cudf::string_view>;
    LCW expected({{"a"}, {"a", "b"}, {"", "-", "+", ""}, {"e\né"}});
    auto prog   = TypeParam::create_split_record(pattern);
    auto result = TypeParam::split_record_re(sv, *prog);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->view(), expected);
  }
}

TYPED_TEST(StringsRegexSplitTest, SplitRegexAllEmpty)
{
  auto input = cudf::test::strings_column_wrapper({"", "", "", ""});
  auto sv    = cudf::strings_column_view(input);
  auto prog  = TypeParam::create_split("[ _]");

  auto result = TypeParam::split_re(sv, *prog);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view().column(0), input);
  auto rprog = TypeParam::create_rsplit("[ _]");
  result     = TypeParam::rsplit_re(sv, *rprog);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->view().column(0), input);

  auto record_prog = TypeParam::create_split_record("[ _]");
  auto rec_result  = TypeParam::split_record_re(sv, *record_prog);
  using LCW        = cudf::test::lists_column_wrapper<cudf::string_view>;
  LCW expected_record({{""}, {""}, {""}, {""}});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(rec_result->view(), expected_record);
  auto rrecord_prog = TypeParam::create_rsplit_record("[ _]");
  rec_result        = TypeParam::rsplit_record_re(sv, *rrecord_prog);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(rec_result->view(), expected_record);
}

TYPED_TEST(StringsRegexSplitTest, RSplitRegexWithMaxSplit)
{
  std::vector<char const*> h_strings{" Héllo\tthesé", nullptr, "are some\n ", "tést\rString", ""};
  auto validity =
    cuda::transform_iterator(h_strings.begin(), [](auto str) { return str != nullptr; });
  cudf::test::strings_column_wrapper input(h_strings.begin(), h_strings.end(), validity);
  auto sv = cudf::strings_column_view(input);

  auto pattern = std::string("\\s+");
  auto prog    = TypeParam::create_rsplit(pattern, {.maxsplit = 1});

  {
    cudf::test::strings_column_wrapper col0({" Héllo", "", "are some", "tést", ""}, validity);
    cudf::test::strings_column_wrapper col1({"thesé", "", "", "String", ""},
                                            {true, false, true, true, false});
    auto expected = cudf::table_view({col0, col1});
    auto result   = TypeParam::rsplit_re(sv, *prog, 1);
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(result->view(), expected);
  }
  {
    using LCW = cudf::test::lists_column_wrapper<cudf::string_view>;
    LCW expected({{" Héllo", "thesé"}, {}, {"are some", ""}, {"tést", "String"}, {""}}, validity);
    auto record_prog = TypeParam::create_rsplit_record(pattern, {.maxsplit = 1});
    auto result      = TypeParam::rsplit_record_re(sv, *record_prog, 1);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->view(), expected);

    // split everything is the same output as any maxsplit > 2 for the test input column here
    record_prog       = TypeParam::create_rsplit_record(pattern, {.maxsplit = 3});
    result            = TypeParam::rsplit_record_re(sv, *record_prog, 3);
    auto default_prog = TypeParam::create_rsplit_record(pattern);
    auto expected0    = TypeParam::rsplit_record_re(sv, *default_prog);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->view(), expected0->view());
    result = TypeParam::rsplit_record_re(sv, *record_prog, 3);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->view(), expected0->view());

    auto maxsplit = std::numeric_limits<cudf::size_type>::max();
    record_prog   = TypeParam::create_rsplit_record(pattern, {.maxsplit = maxsplit});
    result        = TypeParam::rsplit_record_re(sv, *record_prog, maxsplit);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result->view(), expected0->view());
  }
}

TYPED_TEST(StringsRegexSplitTest, SplitZeroSizeStringsColumns)
{
  auto const zero_size_strings_column = cudf::make_empty_column(cudf::type_id::STRING)->view();

  auto prog    = TypeParam::create_split("\\s");
  auto results = cudf::strings::split(zero_size_strings_column);
  EXPECT_TRUE(results->num_columns() == 1);
  EXPECT_TRUE(results->num_rows() == 0);
  results = cudf::strings::rsplit(zero_size_strings_column);
  EXPECT_TRUE(results->num_columns() == 1);
  EXPECT_TRUE(results->num_rows() == 0);
  results = TypeParam::split_re(zero_size_strings_column, *prog);
  EXPECT_TRUE(results->num_columns() == 1);
  EXPECT_TRUE(results->num_rows() == 0);
  auto rprog = TypeParam::create_rsplit("\\s");
  results    = TypeParam::rsplit_re(zero_size_strings_column, *rprog);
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
  auto record_prog = TypeParam::create_split_record("\\s");
  list_result      = TypeParam::split_record_re(zero_size_strings_column, *record_prog);
  EXPECT_TRUE(list_result->size() == 0);
  auto rrecord_prog = TypeParam::create_rsplit_record("\\s");
  list_result       = TypeParam::rsplit_record_re(zero_size_strings_column, *rrecord_prog);
  EXPECT_TRUE(list_result->size() == 0);

  auto part_result = cudf::strings::split_part(zero_size_strings_column);
  EXPECT_TRUE(part_result->size() == 0);
  part_result = cudf::strings::split_part(zero_size_strings_column, target, 1);
  EXPECT_TRUE(part_result->size() == 0);
}

// This test specifically for https://github.com/rapidsai/custrings/issues/119
TYPED_TEST(StringsRegexSplitTest, AllNullsCase)
{
  cudf::test::strings_column_wrapper input({"", "", ""}, {false, false, false});
  auto sv   = cudf::strings_column_view(input);
  auto prog = TypeParam::create_split("-");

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
  results = TypeParam::split_re(sv, *prog);
  EXPECT_TRUE(results->num_columns() == 1);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(results->get_column(0).view(), input);
  auto rprog = TypeParam::create_rsplit("-");
  results    = TypeParam::rsplit_re(sv, *rprog);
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
  auto record_prog = TypeParam::create_split_record("-");
  list_result      = TypeParam::split_record_re(sv, *record_prog);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(list_result->view(), expected);
  auto rrecord_prog = TypeParam::create_rsplit_record("-");
  list_result       = TypeParam::rsplit_record_re(sv, *rrecord_prog);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(list_result->view(), expected);

  auto part_result = cudf::strings::split_part(sv, cudf::string_scalar("-"), 0);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(part_result->view(), input);
  part_result = cudf::strings::split_part(sv, cudf::string_scalar("-"), 1);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(part_result->view(), input);
}

TYPED_TEST(StringsRegexSplitTest, InvalidParameter)
{
  cudf::test::strings_column_wrapper input({"string left intentionally blank"});
  auto strings_view = cudf::strings_column_view(input);
  auto prog         = TypeParam::create_split("");
  EXPECT_THROW(cudf::strings::split(strings_view, cudf::string_scalar("", false)),
               cudf::logic_error);
  EXPECT_THROW(cudf::strings::rsplit(strings_view, cudf::string_scalar("", false)),
               cudf::logic_error);
  EXPECT_THROW(cudf::strings::split_record(strings_view, cudf::string_scalar("", false)),
               cudf::logic_error);
  EXPECT_THROW(cudf::strings::rsplit_record(strings_view, cudf::string_scalar("", false)),
               cudf::logic_error);
  EXPECT_THROW(TypeParam::split_re(strings_view, *prog), cudf::logic_error);
  prog = TypeParam::create_split_record("");
  EXPECT_THROW(TypeParam::split_record_re(strings_view, *prog), cudf::logic_error);
  prog = TypeParam::create_rsplit("");
  EXPECT_THROW(TypeParam::rsplit_re(strings_view, *prog), cudf::logic_error);
  prog = TypeParam::create_rsplit_record("");
  EXPECT_THROW(TypeParam::rsplit_record_re(strings_view, *prog), cudf::logic_error);
  EXPECT_THROW(cudf::strings::partition(strings_view, cudf::string_scalar("", false)),
               cudf::logic_error);
  EXPECT_THROW(cudf::strings::rpartition(strings_view, cudf::string_scalar("", false)),
               cudf::logic_error);
  EXPECT_THROW(cudf::strings::split_part(strings_view, cudf::string_scalar("", false), 0),
               std::invalid_argument);
  EXPECT_THROW(cudf::strings::split_part(strings_view, cudf::string_scalar(" "), -1),
               std::invalid_argument);
}
