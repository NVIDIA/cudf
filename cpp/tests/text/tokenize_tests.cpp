/*
 * SPDX-FileCopyrightText: Copyright (c) 2020-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/iterator_utilities.hpp>

#include <cudf/column/column.hpp>
#include <cudf/copying.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/strings/strings_column_view.hpp>

#include <nvtext/tokenize.hpp>

#include <cuda/iterator>

#include <vector>

struct TextTokenizeTest : public cudf::test::BaseFixture {};

TEST_F(TextTokenizeTest, Tokenize)
{
  std::vector<char const*> h_strings{"the fox jumped over the dog",
                                     "the dog chased  the cat",
                                     " the cat chased the mouse ",
                                     nullptr,
                                     "",
                                     "the mousé ate the cheese"};
  cudf::test::strings_column_wrapper strings(
    h_strings.begin(), h_strings.end(), cuda::transform_iterator(h_strings.begin(), [](auto str) {
      return str != nullptr;
    }));

  cudf::strings_column_view strings_view(strings);

  cudf::test::strings_column_wrapper expected{
    "the", "fox", "jumped", "over", "the",   "dog", "the",   "dog", "chased", "the",   "cat",
    "the", "cat", "chased", "the",  "mouse", "the", "mousé", "ate", "the",    "cheese"};

  auto results = nvtext::tokenize(strings_view, cudf::string_scalar(" "));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
  results = nvtext::tokenize(strings_view);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);

  cudf::test::fixed_width_column_wrapper<int32_t> expected_counts{6, 5, 5, 0, 0, 5};
  results = nvtext::count_tokens(strings_view, cudf::string_scalar(": #"));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected_counts);
  results = nvtext::count_tokens(strings_view);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected_counts);
}

TEST_F(TextTokenizeTest, TokenizeMulti)
{
  std::vector<char const*> h_strings{"the fox jumped over the dog",
                                     "the dog chased  the cat",
                                     "the cat chased the mouse ",
                                     nullptr,
                                     "",
                                     "the over ",
                                     "the mousé ate the cheese"};
  cudf::test::strings_column_wrapper strings(
    h_strings.begin(), h_strings.end(), cuda::transform_iterator(h_strings.begin(), [](auto str) {
      return str != nullptr;
    }));
  cudf::strings_column_view strings_view(strings);

  cudf::test::strings_column_wrapper delimiters{"the ", "over "};
  cudf::strings_column_view delimiters_view(delimiters);

  auto results = nvtext::tokenize(strings_view, delimiters_view);

  cudf::test::strings_column_wrapper expected{
    "fox jumped ", "dog", "dog chased  ", "cat", "cat chased ", "mouse ", "mousé ate ", "cheese"};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
  cudf::test::fixed_width_column_wrapper<int32_t> expected_counts{2, 2, 2, 0, 0, 0, 2};
  results = nvtext::count_tokens(strings_view, delimiters_view);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected_counts);
}

TEST_F(TextTokenizeTest, TokenizeErrorTest)
{
  cudf::test::strings_column_wrapper strings{"this column intentionally left blank"};
  cudf::strings_column_view strings_view(strings);

  {
    cudf::test::strings_column_wrapper delimiters;  // empty delimiters
    cudf::strings_column_view delimiters_view(delimiters);
    EXPECT_THROW(nvtext::tokenize(strings_view, delimiters_view), cudf::logic_error);
    EXPECT_THROW(nvtext::count_tokens(strings_view, delimiters_view), cudf::logic_error);
  }
  {
    cudf::test::strings_column_wrapper delimiters({"", ""}, {false, false});  // null delimiters
    cudf::strings_column_view delimiters_view(delimiters);
    EXPECT_THROW(nvtext::tokenize(strings_view, delimiters_view), cudf::logic_error);
    EXPECT_THROW(nvtext::count_tokens(strings_view, delimiters_view), cudf::logic_error);
  }
}

TEST_F(TextTokenizeTest, CharacterTokenize)
{
  cudf::test::strings_column_wrapper input({"the mousé ate", "the cheese", ""});

  using LCW = cudf::test::lists_column_wrapper<cudf::string_view>;
  LCW expected{{"t", "h", "e", " ", "m", "o", "u", "s", "é", " ", "a", "t", "e"},
               {"t", "h", "e", " ", "c", "h", "e", "e", "s", "e"},
               {}};

  auto results = nvtext::character_tokenize(cudf::strings_column_view(input));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
}

TEST_F(TextTokenizeTest, TokenizeEmptyTest)
{
  auto input = cudf::make_empty_column(cudf::data_type{cudf::type_id::STRING});
  auto view  = cudf::strings_column_view(input->view());
  cudf::test::strings_column_wrapper all_empty_wrapper({"", "", ""});
  auto all_empty = cudf::strings_column_view(all_empty_wrapper);
  cudf::test::strings_column_wrapper all_null_wrapper({"", "", ""}, {false, false, false});
  auto all_null = cudf::strings_column_view(all_null_wrapper);
  cudf::test::fixed_width_column_wrapper<cudf::size_type> expected({0, 0, 0});

  auto results = nvtext::tokenize(view);
  EXPECT_EQ(results->size(), 0);
  results = nvtext::tokenize(all_empty);
  EXPECT_EQ(results->size(), 0);
  results = nvtext::tokenize(all_null);
  EXPECT_EQ(results->size(), 0);
  results = nvtext::count_tokens(view);
  EXPECT_EQ(results->size(), 0);
  results = nvtext::count_tokens(all_empty);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
  results = nvtext::count_tokens(cudf::strings_column_view(all_null));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
  results = nvtext::character_tokenize(view);
  EXPECT_EQ(results->size(), 0);
  results = nvtext::character_tokenize(all_empty);
  EXPECT_EQ(results->size(), 0);
  auto const delimiter = cudf::string_scalar{""};
  results              = nvtext::tokenize_with_vocabulary(view, all_empty, delimiter);
  EXPECT_EQ(results->size(), 0);
  results = nvtext::tokenize_with_vocabulary(all_null, all_empty, delimiter);
  EXPECT_EQ(results->size(), results->null_count());
}

TEST_F(TextTokenizeTest, Detokenize)
{
  cudf::test::strings_column_wrapper strings{
    "the", "fox", "jumped", "over",   "the", "dog",   "the", "dog",   "chased", "the",
    "cat", "the", "cat",    "chased", "the", "mouse", "the", "mousé", "ate",    "cheese"};

  {
    cudf::test::fixed_width_column_wrapper<int32_t> rows{0, 0, 0, 0, 0, 0, 1, 1, 1, 1,
                                                         1, 2, 2, 2, 2, 2, 3, 3, 3, 3};
    auto results = nvtext::detokenize(cudf::strings_column_view(strings), rows);
    cudf::test::strings_column_wrapper expected{"the fox jumped over the dog",
                                                "the dog chased the cat",
                                                "the cat chased the mouse",
                                                "the mousé ate cheese"};
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
  }
  {
    cudf::test::fixed_width_column_wrapper<int16_t> rows{0, 0, 0, 0, 0, 0, 1, 1, 1, 1,
                                                         1, 2, 2, 2, 2, 2, 3, 3, 3, 0};
    auto results =
      nvtext::detokenize(cudf::strings_column_view(strings), rows, cudf::string_scalar("_"));
    cudf::test::strings_column_wrapper expected{"the_fox_jumped_over_the_dog_cheese",
                                                "the_dog_chased_the_cat",
                                                "the_cat_chased_the_mouse",
                                                "the_mousé_ate"};
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
  }
}

TEST_F(TextTokenizeTest, DetokenizeErrors)
{
  cudf::test::strings_column_wrapper strings{"this column intentionally left blank"};
  cudf::strings_column_view strings_view(strings);

  cudf::test::fixed_width_column_wrapper<int32_t> one({0});
  cudf::test::fixed_width_column_wrapper<int32_t> none;

  EXPECT_THROW(nvtext::detokenize(strings_view, none), cudf::logic_error);
  EXPECT_THROW(nvtext::detokenize(strings_view, one, cudf::string_scalar("", false)),
               cudf::logic_error);
}

TEST_F(TextTokenizeTest, Vocabulary)
{
  cudf::test::strings_column_wrapper vocabulary(  // leaving out 'cat' on purpose
    {"ate", "chased", "cheese", "dog", "fox", "jumped", "mouse", "mousé", "over", "the"});
  auto vocab = nvtext::load_vocabulary(cudf::strings_column_view(vocabulary));

  auto validity = cudf::test::iterators::null_at(5);
  auto input    = cudf::test::strings_column_wrapper({" the fox jumped over the dog ",
                                                      " the dog chased the cat",
                                                      "",
                                                      "the cat chased the mouse ",
                                                      "the mousé  ate  cheese",
                                                      "",
                                                      "dog"},
                                                  validity);

  auto input_view = cudf::strings_column_view(input);
  auto delimiter  = cudf::string_scalar(" ");
  auto default_id = -7;  // should be the token for the missing 'cat'
  auto results    = nvtext::tokenize_with_vocabulary(input_view, *vocab, delimiter, default_id);

  using LCW = cudf::test::lists_column_wrapper<cudf::size_type>;
  // clang-format off
  LCW expected({{ 9, 4, 5, 8, 9, 3},
                { 9, 3, 1, 9,-7},
                {},
                { 9,-7, 1, 9, 6},
                { 9, 7, 0, 2},
                {}, {3}},
                validity);
  // clang-format on
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);

  auto sliced          = cudf::slice(input, {1, 4}).front();
  auto sliced_expected = cudf::slice(expected, {1, 4}).front();

  input_view = cudf::strings_column_view(sliced);

  results = nvtext::tokenize_with_vocabulary(input_view, *vocab, delimiter, default_id);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(results->view(), sliced_expected);
}

TEST_F(TextTokenizeTest, VocabularyLongStrings)
{
  cudf::test::strings_column_wrapper vocabulary(
    {"ate", "chased", "cheese", "dog", "fox", "jumped", "mouse", "mousé", "over", "the"});
  auto vocab = nvtext::load_vocabulary(cudf::strings_column_view(vocabulary));

  std::vector<std::string> h_strings(
    4,
    "the fox jumped chased the dog cheese mouse at the over there dog mouse cat plus the horse "
    "jumped  over  the mousé  house with the dog  ");
  cudf::test::strings_column_wrapper input(h_strings.begin(), h_strings.end());
  auto input_view = cudf::strings_column_view(input);
  auto delimiter  = cudf::string_scalar(" ");
  auto default_id = -1;
  auto results    = nvtext::tokenize_with_vocabulary(input_view, *vocab, delimiter, default_id);

  using LCW = cudf::test::lists_column_wrapper<cudf::size_type>;
  // clang-format off
  LCW expected({{ 9, 4, 5, 1, 9, 3, 2, 6, -1, 9, 8, -1, 3, 6, -1, -1, 9, -1, 5, 8, 9, 7, -1, -1, 9, 3},
                { 9, 4, 5, 1, 9, 3, 2, 6, -1, 9, 8, -1, 3, 6, -1, -1, 9, -1, 5, 8, 9, 7, -1, -1, 9, 3},
                { 9, 4, 5, 1, 9, 3, 2, 6, -1, 9, 8, -1, 3, 6, -1, -1, 9, -1, 5, 8, 9, 7, -1, -1, 9, 3},
                { 9, 4, 5, 1, 9, 3, 2, 6, -1, 9, 8, -1, 3, 6, -1, -1, 9, -1, 5, 8, 9, 7, -1, -1, 9, 3}});
  // clang-format on
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);

  auto sliced          = cudf::slice(input, {1, 3}).front();
  auto sliced_expected = cudf::slice(expected, {1, 3}).front();

  input_view = cudf::strings_column_view(sliced);

  results = nvtext::tokenize_with_vocabulary(input_view, *vocab, delimiter, default_id);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(results->view(), sliced_expected);
}

TEST_F(TextTokenizeTest, VocabularyLongStringsSingleCharacter)
{
  // Keep the average byte length above the warp-per-string threshold.
  std::string const warp_tok1(31, 'a');
  std::string const warp_tok2 = std::string(32, 'a') + "é";
  std::string const long_token(2048, 'b');
  std::vector<std::string> vocabulary_strings{
    "a", "é", "b", "dog", "cat", warp_tok1, warp_tok2, long_token};
  cudf::test::strings_column_wrapper vocabulary(vocabulary_strings.begin(),
                                                vocabulary_strings.end());
  auto vocab = nvtext::load_vocabulary(cudf::strings_column_view(vocabulary));

  std::vector<std::string> input_strings{"a",
                                         "é",
                                         "a é b",
                                         "é b",
                                         "a ",
                                         " a",
                                         " ",
                                         "   ",
                                         "",
                                         "",
                                         "dog ",
                                         "  cat",
                                         warp_tok1 + " b",
                                         warp_tok2,
                                         long_token};
  auto validity = cudf::test::iterators::null_at(9);
  cudf::test::strings_column_wrapper input(input_strings.begin(), input_strings.end(), validity);

  using LCW = cudf::test::lists_column_wrapper<cudf::size_type>;
  LCW expected({{0}, {1}, {0, 1, 2}, {1, 2}, {0}, {0}, {}, {}, {}, {}, {3}, {4}, {5, 2}, {6}, {7}},
               validity);

  auto results = nvtext::tokenize_with_vocabulary(
    cudf::strings_column_view(input), *vocab, cudf::string_scalar(" "));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);

  results = nvtext::tokenize_with_vocabulary(
    cudf::strings_column_view(input), *vocab, cudf::string_scalar(""));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
}

TEST_F(TextTokenizeTest, VocabularyLongStringsSliced)
{
  std::string const long_token(1536, 'b');
  std::vector<std::string> vocabulary_strings{"a", "é", "b", "cat", "dog", long_token};
  cudf::test::strings_column_wrapper vocabulary(vocabulary_strings.begin(),
                                                vocabulary_strings.end());
  auto vocab = nvtext::load_vocabulary(cudf::strings_column_view(vocabulary));

  using LCW        = cudf::test::lists_column_wrapper<cudf::size_type>;
  auto const space = cudf::string_scalar(" ");

  {
    // Non-zero slice offset exceeding the length of the first sliced row ("é").
    auto validity = cudf::test::iterators::null_at(12);
    cudf::test::strings_column_wrapper input({"p0",
                                              "p1",
                                              "p2",
                                              "p3",
                                              "p4",
                                              "p5",
                                              "é",
                                              "a é b",
                                              "cat ",
                                              "  a x",
                                              " ",
                                              "",
                                              "",
                                              long_token,
                                              "tail"},
                                             validity);
    auto const sliced = cudf::slice(input, {6, 14}).front();
    auto results =
      nvtext::tokenize_with_vocabulary(cudf::strings_column_view(sliced), *vocab, space);
    LCW expected({{1}, {0, 1, 2}, {3}, {0, -1}, {}, {}, {}, {5}},
                 cudf::test::iterators::null_at(6));
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);

    auto const front_shifted = cudf::slice(input, {1, 14}).front();
    results =
      nvtext::tokenize_with_vocabulary(cudf::strings_column_view(front_shifted), *vocab, space);
    LCW expected_shifted(
      {{-1}, {-1}, {-1}, {-1}, {-1}, {1}, {0, 1, 2}, {3}, {0, -1}, {}, {}, {}, {5}},
      cudf::test::iterators::null_at(11));
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected_shifted);
  }

  {
    // Multi-byte UTF-8 delimiter on a sliced wide column.
    cudf::test::strings_column_wrapper input({"prefix", "aébéa", "é", "aé", long_token});
    auto const sliced = cudf::slice(input, {1, 5}).front();
    auto results      = nvtext::tokenize_with_vocabulary(
      cudf::strings_column_view(sliced), *vocab, cudf::string_scalar("é"));
    LCW expected({{0, 2, 0}, {}, {0}, {5}});
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
  }

  {
    // Zero-byte slice taken from a wide parent column.
    auto validity = cudf::test::iterators::null_at(2);
    cudf::test::strings_column_wrapper input({long_token, "", "", ""}, validity);
    auto const sliced = cudf::slice(input, {1, 4}).front();
    auto results =
      nvtext::tokenize_with_vocabulary(cudf::strings_column_view(sliced), *vocab, space);
    LCW expected({{}, {}, {}}, cudf::test::iterators::null_at(1));
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
  }

  {
    // Wide column containing only delimiters (total_count == 0).
    auto validity = cudf::test::iterators::null_at(3);
    cudf::test::strings_column_wrapper input({std::string(200, ' '), std::string(200, ' '), "", ""},
                                             validity);
    auto results =
      nvtext::tokenize_with_vocabulary(cudf::strings_column_view(input), *vocab, space);
    LCW expected({{}, {}, {}, {}}, validity);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);
  }

  {
    // Interior (with and without delimiters) and trailing null rows retaining non-empty bytes.
    auto col = cudf::test::strings_column_wrapper(
                 {"a é b", "hello world", "dog", "HIDDEN", "cat", long_token})
                 .release();
    auto mask = cudf::create_null_mask(col->size(), cudf::mask_state::ALL_VALID);
    cudf::set_null_mask(mask.data(), 1, 2, false);
    cudf::set_null_mask(mask.data(), 3, 4, false);
    col->set_null_mask(std::move(mask), 2);

    auto results =
      nvtext::tokenize_with_vocabulary(cudf::strings_column_view(col->view()), *vocab, space);
    LCW expected({{0, 1, 2}, {}, {4}, {}, {3}, {5}}, cudf::test::iterators::nulls_at({1, 3}));
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected);

    auto trailing = cudf::test::strings_column_wrapper({"a é b", long_token, "hidden"}).release();
    auto trailing_mask = cudf::create_null_mask(trailing->size(), cudf::mask_state::ALL_VALID);
    cudf::set_null_mask(trailing_mask.data(), 2, 3, false);
    trailing->set_null_mask(std::move(trailing_mask), 1);

    results =
      nvtext::tokenize_with_vocabulary(cudf::strings_column_view(trailing->view()), *vocab, space);
    LCW expected_trailing({{0, 1, 2}, {5}, {}}, cudf::test::iterators::null_at(2));
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*results, expected_trailing);
  }
}

TEST_F(TextTokenizeTest, TokenizeErrors)
{
  cudf::test::strings_column_wrapper empty{};
  cudf::strings_column_view view(empty);
  EXPECT_THROW(nvtext::load_vocabulary(view), cudf::logic_error);

  cudf::test::strings_column_wrapper vocab_nulls({""}, {false});
  cudf::strings_column_view nulls(vocab_nulls);
  EXPECT_THROW(nvtext::load_vocabulary(nulls), cudf::logic_error);

  cudf::test::strings_column_wrapper some{"hello"};
  auto vocab = nvtext::load_vocabulary(cudf::strings_column_view(some));
  EXPECT_THROW(nvtext::tokenize_with_vocabulary(view, *vocab, cudf::string_scalar("", false)),
               cudf::logic_error);
}
