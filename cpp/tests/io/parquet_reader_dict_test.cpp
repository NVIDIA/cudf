/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "parquet_common.hpp"

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/cudf_gtest.hpp>

#include <cudf/ast/expressions.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/dictionary/dictionary_column_view.hpp>
#include <cudf/dictionary/encode.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/reduction/distinct_count.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/transform.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/bit.hpp>

#include <rmm/device_buffer.hpp>

#include <algorithm>
#include <array>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace {

constexpr cudf::size_type num_rows              = 5000;
constexpr cudf::size_type cardinality           = num_rows / 10;
constexpr cudf::size_type row_group_size        = 1000;
constexpr unsigned int seed                     = 0xcece;
constexpr unsigned int list_strings_seed        = seed ^ 0xA5701DUL;
constexpr cudf::size_type max_elements_per_list = 8;
constexpr double null_probability               = 0.1;

// Per-distinct-value prefixes deliberately mixing ASCII with multi-byte UTF-8 (accented Latin,
// Greek, CJK, and an emoji) so the transcode/fallback paths are exercised on non-ASCII keys. The
// numeric suffix in `make_value_string` keeps every distinct value a distinct string, preserving
// the intended cardinality.
std::array<char const*, 6> const utf8_prefixes{
  "str", "café", "naïve", "Ωμέγα", "日本語", "🚀rocket"};

// Map a dictionary value to a UTF-8 string. Distinct values map to distinct
// strings via the numeric suffix.
std::string make_value_string(int value)
{
  return std::string{utf8_prefixes[value % utf8_prefixes.size()]} + "_" + std::to_string(value);
}

cudf::test::strings_column_wrapper make_low_cardinality_strings(unsigned int col_seed = seed)
{
  std::mt19937 engine(col_seed);
  std::uniform_int_distribution<int> value_dist(0, cardinality - 1);
  std::bernoulli_distribution null_dist(null_probability);

  std::vector<std::string> strings(num_rows);
  std::vector<bool> valids(num_rows);
  for (cudf::size_type i = 0; i < num_rows; ++i) {
    strings[i] = make_value_string(value_dist(engine));
    valids[i]  = not null_dist(engine);
  }

  return cudf::test::strings_column_wrapper(strings.begin(), strings.end(), valids.begin());
}

std::unique_ptr<cudf::column> make_low_cardinality_lists_of_strings()
{
  std::mt19937 engine(list_strings_seed);
  std::uniform_int_distribution<int> value_dist(0, cardinality - 1);
  std::uniform_int_distribution<int> len_dist(0, max_elements_per_list);

  std::vector<cudf::size_type> offsets;
  offsets.reserve(num_rows + 1);
  offsets.push_back(0);
  std::vector<std::string> child_strings;
  for (cudf::size_type row = 0; row < num_rows; ++row) {
    auto const len = len_dist(engine);
    for (int e = 0; e < len; ++e) {
      child_strings.push_back(make_value_string(value_dist(engine)));
    }
    offsets.push_back(offsets.back() + static_cast<cudf::size_type>(len));
  }

  auto child = cudf::test::strings_column_wrapper(child_strings.begin(), child_strings.end());
  auto offsets_col =
    cudf::test::fixed_width_column_wrapper<int32_t>(offsets.begin(), offsets.end()).release();

  return cudf::make_lists_column(num_rows,
                                 std::move(offsets_col),
                                 child.release(),
                                 0,
                                 cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
}

void write_parquet(cudf::table_view const& input,
                   std::string const& filepath,
                   std::vector<std::string> const& column_names = {})
{
  auto metadata = cudf::io::table_input_metadata{input};
  for (std::size_t i = 0; i < column_names.size(); ++i) {
    metadata.column_metadata[i].set_name(column_names[i]);
  }
  // Produce row groups consisting of `row_group_size` rows, with a single (non-chunked) write. Row
  // groups are built from whole page fragments, so `max_page_fragment_size` must also be lowered to
  // `row_group_size`
  // -- otherwise the default 5000-row fragment would force row groups to snap to multiples of 5000
  // instead of the requested size.
  auto const options =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, input)
      .metadata(std::move(metadata))
      .dictionary_policy(cudf::io::dictionary_policy::ALWAYS)
      .compression(cudf::io::compression_type::NONE)
      .stats_level(cudf::io::statistics_freq::STATISTICS_COLUMN)
      .row_group_size_rows(row_group_size)
      .max_page_fragment_size(row_group_size)
      .build();
  cudf::io::write_parquet(options);
}

cudf::io::table_with_metadata read_parquet_as_dict(std::string const& filepath)
{
  auto const read_opts = cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
                           .dict32_encoded_columns({})
                           .build();
  return cudf::io::read_parquet(read_opts);
}

// A simple INT32 iota column, used as a non-string / filter key column alongside the strings.
cudf::test::fixed_width_column_wrapper<int32_t> make_int_key_column()
{
  std::vector<int32_t> keys(num_rows);
  std::iota(keys.begin(), keys.end(), 0);
  return cudf::test::fixed_width_column_wrapper<int32_t>(keys.begin(), keys.end());
}

// Build a string column whose first half is low-cardinality (a small dictionary that fits the
// writer's dictionary budget) and whose second half is all-distinct (a dictionary too large for
// the budget). cuDF chooses dictionary use per column-chunk, so under an ADAPTIVE policy with a
// small `max_dictionary_size` the resulting column carries a mix of dictionary-encoded and
// PLAIN-encoded chunks -- which makes it ineligible for the direct transcode fast path.
cudf::test::strings_column_wrapper make_mixed_encoding_strings()
{
  std::vector<std::string> strings(num_rows);
  for (cudf::size_type i = 0; i < num_rows; ++i) {
    bool const low_cardinality_region = i < num_rows / 2;
    int const value                   = low_cardinality_region ? (i % 16) : i;
    strings[i]                        = make_value_string(value);
  }
  return cudf::test::strings_column_wrapper(strings.begin(), strings.end());
}

// Like `write_parquet`, but with an ADAPTIVE dictionary policy and a caller-supplied dictionary
// budget so the writer falls back to PLAIN encoding for row groups whose dictionary exceeds it.
void write_parquet_adaptive(cudf::table_view const& input,
                            std::string const& filepath,
                            size_t max_dict_size)
{
  auto const options =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, input)
      .dictionary_policy(cudf::io::dictionary_policy::ADAPTIVE)
      .max_dictionary_size(max_dict_size)
      .compression(cudf::io::compression_type::NONE)
      .stats_level(cudf::io::statistics_freq::STATISTICS_COLUMN)
      .row_group_size_rows(row_group_size)
      .max_page_fragment_size(row_group_size)
      .build();
  cudf::io::write_parquet(options);
}

// Build a  flat, low-cardinality string column in which one entire row group is all-null while
// every other row group is normal low-cardinality data. The column is returned as a DICTIONARY32
// column when `dict32_encoded_columns` selects all columns.
cudf::test::strings_column_wrapper make_strings_with_null_row_group()
{
  std::mt19937 engine(seed);
  std::uniform_int_distribution<int> value_dist(0, cardinality - 1);

  auto const null_row_group = 2;  // every row in this row group is null
  std::vector<std::string> strings(num_rows);
  std::vector<bool> valids(num_rows);
  for (cudf::size_type i = 0; i < num_rows; ++i) {
    strings[i] = make_value_string(value_dist(engine));
    valids[i]  = (i / row_group_size) != null_row_group;
  }
  return cudf::test::strings_column_wrapper(strings.begin(), strings.end(), valids.begin());
}

}  // namespace

struct ParquetReaderDictTest : public cudf::test::BaseFixture {};

TEST_F(ParquetReaderDictTest, BinaryOutputExcludesDictionaryTranscode)
{
  cudf::test::strings_column_wrapper strings{"A", "é", "A", "é"};
  auto const filepath = temp_env->get_temp_filepath("dictionary_binary.parquet");
  write_parquet(cudf::table_view{{strings}}, filepath);

  auto schema = cudf::io::reader_column_schema{};
  schema.set_convert_binary_to_strings(false);
  cudf::test::lists_column_wrapper<uint8_t> expected{{65}, {0xc3, 0xa9}, {65}, {0xc3, 0xa9}};
  for (bool dictionary : {false, true}) {
    SCOPED_TRACE(::testing::Message() << "dictionary=" << dictionary);
    auto options = cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
                     .set_column_schema({schema})
                     .build();
    if (dictionary) { options.set_dict32_encoded_columns({}); }
    auto const result = cudf::io::read_parquet(options);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result.tbl->view().column(0));
  }
}

// A flat string column that is fully dictionary-encoded in every row group should be returned
// as a DICTIONARY32 column when `dict32_encoded_columns` selects all columns, and the decoded keys
// should match the original input.
TEST_F(ParquetReaderDictTest, FlatStringDictTranscode)
{
  auto const short_strings = make_low_cardinality_strings();
  // Repeated text fills multiple windows, binary values contain false prefixes, and the
  // last group has entries larger than an entire window.
  std::vector<std::string> entries;
  for (auto const& prefix : {std::string(40, 't'), std::string("binary\0\0", 8)}) {
    for (int i = 0; i < row_group_size; ++i) {
      entries.push_back(prefix + std::to_string(i % (row_group_size / 2)));
    }
  }
  auto const mixed        = cudf::test::strings_column_wrapper(entries.begin(), entries.end());
  auto const long_strings = cudf::test::strings_column_wrapper{
    std::string(70'000, 'a'), std::string(32'769, 'b'), std::string(16'529, 'c')};
  auto const input_col =
    cudf::concatenate(std::vector<cudf::column_view>{short_strings, mixed, long_strings});
  auto const input_view = input_col->view();

  auto const input_tbl = cudf::table_view{{input_view}};
  auto const filepath  = temp_env->get_temp_filepath("FlatStringDictTranscode.parquet");
  write_parquet(input_tbl, filepath);

  auto const dict_input      = cudf::dictionary::encode(input_view);
  auto const dict_input_view = cudf::dictionary_column_view(dict_input->view());
  auto const decoded_input   = cudf::dictionary::decode(dict_input_view);

  auto const read_table = read_parquet_as_dict(filepath).tbl;
  ASSERT_EQ(read_table->num_rows(), input_view.size());
  ASSERT_EQ(read_table->num_columns(), 1);

  auto const read_col = read_table->view().column(0);
  ASSERT_EQ(read_col.type().id(), cudf::type_id::DICTIONARY32)
    << "Expected the reader to produce a DICTIONARY32 column when dict32_encoded_columns selects "
       "all columns";

  cudf::dictionary_column_view dict_read_view(read_col);
  auto const decoded_read = cudf::dictionary::decode(dict_read_view);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(input_view, decoded_read->view());
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(decoded_input->view(), decoded_read->view());
}

// When the option is not set, the reader should still produce a plain STRING column, regardless
// of whether the source file is fully dictionary-encoded.
TEST_F(ParquetReaderDictTest, FlatStringNoTranscodeByDefault)
{
  auto input_col = make_low_cardinality_strings();

  auto const input_tbl = cudf::table_view{{input_col}};
  auto const filepath  = temp_env->get_temp_filepath("FlatStringNoTranscodeByDefault.parquet");
  write_parquet(input_tbl, filepath);

  auto const read_opts =
    cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath}).build();
  auto const read_table = cudf::io::read_parquet(read_opts).tbl;

  ASSERT_EQ(read_table->num_columns(), 1);
  auto const read_col = read_table->view().column(0);
  ASSERT_EQ(read_col.type().id(), cudf::type_id::STRING);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(input_col, read_col);
}

// List<string> is not eligible for Parquet-dictionary → DICTIONARY32 transcode (flat string columns
// only). With `dict32_encoded_columns` selecting all columns, the reader still round-trips as
// LIST<STRING>.
TEST_F(ParquetReaderDictTest, ListOfStringsDictEncodedWithTryOutputDictOption)
{
  auto list_col = make_low_cardinality_lists_of_strings();

  auto const input_tbl = cudf::table_view{{list_col->view()}};
  auto const filepath =
    temp_env->get_temp_filepath("ListOfStringsDictEncodedWithTryOutputDictOption.parquet");
  write_parquet(input_tbl, filepath);

  auto const read_table = read_parquet_as_dict(filepath).tbl;
  ASSERT_EQ(read_table->num_rows(), input_tbl.num_rows());
  ASSERT_EQ(read_table->num_columns(), 1);

  auto const read_col = read_table->view().column(0);
  ASSERT_EQ(read_col.type().id(), cudf::type_id::LIST)
    << "List<string> must remain LIST when dict32_encoded_columns selects all columns (transcode "
       "is flat-only)";
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(list_col->view(), read_col);
}

// Edge case: empty input. A zero-row flat STRING column must round-trip through the transcode
// path without error and reproduce the empty input (whether it comes back as STRING or as an
// empty DICTIONARY32 via the best-effort fallback encode).
TEST_F(ParquetReaderDictTest, EmptyFlatStringDictTranscode)
{
  std::vector<std::string> const empty;
  auto const input_col = cudf::test::strings_column_wrapper(empty.begin(), empty.end());

  auto const input_tbl = cudf::table_view{{input_col}};
  auto const filepath  = temp_env->get_temp_filepath("EmptyFlatStringDictTranscode.parquet");

  // Write directly: the chunked row-group loop in `write_parquet` would skip a zero-row table.
  auto const write_opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, input_tbl)
      .dictionary_policy(cudf::io::dictionary_policy::ALWAYS)
      .compression(cudf::io::compression_type::NONE)
      .stats_level(cudf::io::statistics_freq::STATISTICS_COLUMN)
      .build();
  cudf::io::write_parquet(write_opts);

  auto const read_table = read_parquet_as_dict(filepath).tbl;
  ASSERT_EQ(read_table->num_rows(), 0);
  ASSERT_EQ(read_table->num_columns(), 1);

  auto const read_col = read_table->view().column(0);
  if (read_col.type().id() == cudf::type_id::DICTIONARY32) {
    // An empty DICTIONARY32 has no keys, so `cudf::dictionary::decode` returns a type-EMPTY empty
    // column (there is no key type to recover) rather than an empty STRING. Just confirm the
    // round-trip stays empty.
    auto const decoded = cudf::dictionary::decode(cudf::dictionary_column_view(read_col));
    EXPECT_EQ(decoded->size(), 0);
  } else {
    ASSERT_EQ(read_col.type().id(), cudf::type_id::STRING);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(input_col, read_col);
  }
}

// Edge case: sliced input. Writing a sliced (non-zero offset, reduced size) flat STRING column
// must transcode correctly -- the reader's DICTIONARY32 output must decode back to exactly the
// sliced rows (including nulls), not the underlying full column.
TEST_F(ParquetReaderDictTest, SlicedFlatStringDictTranscode)
{
  auto const full_col = make_low_cardinality_strings();

  // Interior slice so the view carries a non-zero offset and a reduced size, spanning multiple
  // row groups to also exercise the per-row-group key concatenation / index remapping path.
  auto const slice_start = row_group_size + 7;
  auto const slice_end   = num_rows - 13;
  auto const sliced =
    cudf::slice(static_cast<cudf::column_view>(full_col), {slice_start, slice_end}).front();

  auto const input_tbl = cudf::table_view{{sliced}};
  auto const filepath  = temp_env->get_temp_filepath("SlicedFlatStringDictTranscode.parquet");
  write_parquet(input_tbl, filepath);

  auto const read_table = read_parquet_as_dict(filepath).tbl;
  ASSERT_EQ(read_table->num_rows(), slice_end - slice_start);
  ASSERT_EQ(read_table->num_columns(), 1);

  auto const read_col = read_table->view().column(0);
  ASSERT_EQ(read_col.type().id(), cudf::type_id::DICTIONARY32)
    << "Expected a DICTIONARY32 column for a fully dict-encoded sliced string input";

  auto const decoded_read = cudf::dictionary::decode(cudf::dictionary_column_view(read_col));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(sliced, decoded_read->view());
}

namespace {

// A low-cardinality string column whose rows dropped by `predicate` (false or null) take values
// that no surviving row has. Under a filter, the direct transcode fast path keeps every Parquet
// dictionary entry of the surviving row groups as a key, while the post-filter fallback encode
// keeps only the surviving values, so the two paths are told apart by the key count.
cudf::test::strings_column_wrapper make_carried_strings(cudf::column_view const& predicate,
                                                        unsigned int col_seed = seed + 1)
{
  auto const [kept, kept_mask] = cudf::test::to_host<bool>(predicate);

  std::mt19937 engine(col_seed);
  std::uniform_int_distribution<int> value_dist(0, cardinality - 1);
  std::bernoulli_distribution null_dist(null_probability);

  std::vector<std::string> strings(num_rows);
  std::vector<bool> valids(num_rows);
  for (cudf::size_type i = 0; i < num_rows; ++i) {
    bool const is_kept = kept[i] and (kept_mask.empty() or cudf::bit_is_set(kept_mask.data(), i));
    strings[i]         = make_value_string(value_dist(engine) + (is_kept ? 0 : cardinality));
    valids[i]          = not null_dist(engine);
  }

  return cudf::test::strings_column_wrapper(strings.begin(), strings.end(), valids.begin());
}

void expect_dictionary_of(cudf::column_view const& expected, cudf::column_view const& read)
{
  ASSERT_EQ(read.type().id(), cudf::type_id::DICTIONARY32);
  auto const decoded = cudf::dictionary::decode(cudf::dictionary_column_view(read));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, decoded->view());
}

// Checks that a `make_carried_strings` column took the direct transcode fast path.
void expect_fast_path_keys(cudf::column_view const& expected, cudf::column_view const& read)
{
  auto const num_keys = cudf::dictionary_column_view(read).keys_size();
  auto const num_surviving_values =
    cudf::distinct_count(expected, cudf::null_policy::EXCLUDE, cudf::nan_policy::NAN_IS_VALID);
  EXPECT_GT(num_keys, num_surviving_values)
    << "Expected the Parquet dictionary entries of dropped rows among the keys";
}

void expect_dictionary_if(bool is_dictionary,
                          cudf::column_view const& expected,
                          cudf::column_view const& read)
{
  if (is_dictionary) {
    expect_dictionary_of(expected, read);
  } else {
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, read);
  }
}

}  // namespace

// Parametrized over selecting all string columns (`true`) or only the first one (`false`).
struct ParquetReaderDictSelectionTest : public ParquetReaderDictTest,
                                        public ::testing::WithParamInterface<bool> {};

INSTANTIATE_TEST_SUITE_P(AllOrSubset,
                         ParquetReaderDictSelectionTest,
                         ::testing::Bool(),
                         [](auto const& info) { return info.param ? "AllColumns" : "Subset"; });

// A filter combined with `dict32_encoded_columns` and prepended index columns. The filter
// references only the key column, so the string column still takes the direct transcode fast path
// and the filter is applied to its DICTIONARY32 column. The key column is projected through
// unchanged.
TEST_P(ParquetReaderDictSelectionTest, FilterWithOutputDictColumns)
{
  auto const select_all = GetParam();

  // Filter: key column (col 0) >= num_rows / 2.
  auto literal_value = cudf::numeric_scalar<int32_t>(num_rows / 2);
  auto literal       = cudf::ast::literal(literal_value);
  auto col_ref       = cudf::ast::column_reference(0);
  auto filter_expr = cudf::ast::operation(cudf::ast::ast_operator::GREATER_EQUAL, col_ref, literal);

  auto key_col         = make_int_key_column();
  auto const predicate = cudf::compute_column(cudf::table_view{{key_col}}, filter_expr);
  auto str_col         = make_carried_strings(predicate->view());
  auto other_col       = make_low_cardinality_strings(seed ^ 0xBE'EF01u);

  auto const input_tbl = cudf::table_view{{key_col, str_col, other_col}};
  auto const filepath  = temp_env->get_temp_filepath("FilterWithOutputDictColumns.parquet");
  write_parquet(input_tbl, filepath, {"key", "str", "other"});

  auto const expected = cudf::apply_retention_mask(input_tbl, predicate->view());
  ASSERT_LT(expected->num_rows(), num_rows) << "filter must remove some rows to be meaningful";

  auto const read_opts = cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
                           .dict32_encoded_columns(select_all ? std::vector<std::string>{}
                                                              : std::vector<std::string>{"str"})
                           .filter(filter_expr)
                           .prepend_source_index_column(true)
                           .prepend_row_index_column(true)
                           .build();
  auto const read_table = cudf::io::read_parquet(read_opts).tbl;
  ASSERT_EQ(read_table->num_columns(), 5);
  ASSERT_EQ(read_table->num_rows(), expected->num_rows());

  // Key column: unchanged INT32.
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected->view().column(0), read_table->view().column(2));

  // String column: DICTIONARY32 via the direct transcode fast path; decodes to the surviving rows.
  auto const read_str = read_table->view().column(3);
  expect_dictionary_of(expected->view().column(1), read_str);
  expect_fast_path_keys(expected->view().column(1), read_str);

  expect_dictionary_if(select_all, expected->view().column(2), read_table->view().column(4));
}

// A filter on one string column: that column is materialized as STRING for the filter and encoded
// after it, while the unreferenced string column takes the direct transcode fast path.
TEST_F(ParquetReaderDictTest, FilterOnStringColumnWithOutputDictColumns)
{
  auto literal_value = cudf::string_scalar(make_value_string(1));
  auto literal       = cudf::ast::literal(literal_value);
  auto col_ref       = cudf::ast::column_reference(1);
  auto filter_expr   = cudf::ast::operation(cudf::ast::ast_operator::NOT_EQUAL, col_ref, literal);

  auto key_col      = make_int_key_column();
  auto filtered_col = make_low_cardinality_strings();
  auto const predicate =
    cudf::compute_column(cudf::table_view{{key_col, filtered_col}}, filter_expr);
  auto carried_col = make_carried_strings(predicate->view());

  auto const input_tbl = cudf::table_view{{key_col, filtered_col, carried_col}};
  auto const filepath =
    temp_env->get_temp_filepath("FilterOnStringColumnWithOutputDictColumns.parquet");
  write_parquet(input_tbl, filepath);

  auto const expected = cudf::apply_retention_mask(input_tbl, predicate->view());
  ASSERT_LT(expected->num_rows(), num_rows) << "filter must remove some rows to be meaningful";

  auto const read_opts = cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
                           .dict32_encoded_columns({})
                           .filter(filter_expr)
                           .build();
  auto const read_table = cudf::io::read_parquet(read_opts).tbl;
  ASSERT_EQ(read_table->num_columns(), 3);
  ASSERT_EQ(read_table->num_rows(), expected->num_rows());

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected->view().column(0), read_table->view().column(0));
  expect_dictionary_of(expected->view().column(1), read_table->view().column(1));
  expect_dictionary_of(expected->view().column(2), read_table->view().column(2));
  expect_fast_path_keys(expected->view().column(2), read_table->view().column(2));
}

// Non-happy test (Fast path ineligible): a column whose chunks mix dictionary and PLAIN data pages.
// cuDF decides dictionary use per column-chunk, so a small dictionary budget over mixed-cardinality
// data yields some dictionary-encoded row groups and some PLAIN-encoded ones. The PLAIN pages
// disqualify the column from the fast path; `dict32_encoded_columns` still produces a correct
// DICTIONARY32 via the fallback encode.
TEST_F(ParquetReaderDictTest, MixedDictAndPlainPagesFallback)
{
  auto input_col = make_mixed_encoding_strings();

  auto const input_tbl = cudf::table_view{{input_col}};
  auto const filepath  = temp_env->get_temp_filepath("MixedDictAndPlainPagesFallback.parquet");
  write_parquet_adaptive(input_tbl, filepath, /*max_dict_size=*/4 * 1024);

  auto const read_table = read_parquet_as_dict(filepath).tbl;
  ASSERT_EQ(read_table->num_rows(), num_rows);
  ASSERT_EQ(read_table->num_columns(), 1);

  auto const read_col = read_table->view().column(0);
  ASSERT_EQ(read_col.type().id(), cudf::type_id::DICTIONARY32)
    << "dict32_encoded_columns must still yield DICTIONARY32 via the fallback encode";
  auto const decoded = cudf::dictionary::decode(cudf::dictionary_column_view(read_col));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(input_col, decoded->view());
}

// Non-happy test (Fast path ineligible): `skip_rows` / `num_rows`. Custom row bounds force the fast
// path off; the fallback still emits a DICTIONARY32 that must decode to exactly the requested row
// window.
TEST_F(ParquetReaderDictTest, SkipRowsNumRowsDictTranscode)
{
  auto input_col = make_low_cardinality_strings();

  auto const input_tbl = cudf::table_view{{input_col}};
  auto const filepath  = temp_env->get_temp_filepath("SkipRowsNumRowsDictTranscode.parquet");
  write_parquet(input_tbl, filepath);

  cudf::size_type const skip = row_group_size + 25;
  cudf::size_type const rows = 2 * row_group_size + 40;

  auto const read_opts = cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
                           .dict32_encoded_columns({})
                           .skip_rows(skip)
                           .num_rows(rows)
                           .build();
  auto const read_table = cudf::io::read_parquet(read_opts).tbl;
  ASSERT_EQ(read_table->num_columns(), 1);
  ASSERT_EQ(read_table->num_rows(), rows);

  auto const read_col = read_table->view().column(0);
  ASSERT_EQ(read_col.type().id(), cudf::type_id::DICTIONARY32);
  auto const decoded = cudf::dictionary::decode(cudf::dictionary_column_view(read_col));

  auto const expected =
    cudf::slice(static_cast<cudf::column_view>(input_col), {skip, skip + rows}).front();
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, decoded->view());
}

// Non-happy test (Fast path ineligible): `chunked_parquet_reader`. A chunked read sets an
// output-chunk byte limit, which disables the fast path. Each chunk must come back as DICTIONARY32
// via the fallback; reassembling the decoded chunks must reproduce the original column.
TEST_P(ParquetReaderDictSelectionTest, ChunkedReadDictTranscode)
{
  auto const select_all = GetParam();

  auto col_a = make_low_cardinality_strings();
  auto col_b = make_low_cardinality_strings(seed ^ 0xBE'EF01u);

  auto const input_tbl = cudf::table_view{{col_a, col_b}};
  auto const filepath  = temp_env->get_temp_filepath("ChunkedReadDictTranscode.parquet");
  write_parquet(input_tbl, filepath, {"a", "b"});

  auto const read_opts = cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
                           .dict32_encoded_columns(select_all ? std::vector<std::string>{}
                                                              : std::vector<std::string>{"a"})
                           .build();
  // Small byte limit so the read is split across multiple output chunks.
  auto reader = cudf::io::chunked_parquet_reader(/*chunk_read_limit=*/16 * 1024, read_opts);

  std::vector<std::unique_ptr<cudf::column>> decoded_a_chunks;
  std::vector<cudf::io::table_with_metadata> chunks;
  while (reader.has_next()) {
    auto chunk = reader.read_chunk();
    ASSERT_EQ(chunk.tbl->num_columns(), 2);
    if (chunk.tbl->num_rows() == 0) { continue; }
    auto const read_a = chunk.tbl->view().column(0);
    ASSERT_EQ(read_a.type().id(), cudf::type_id::DICTIONARY32);
    decoded_a_chunks.push_back(cudf::dictionary::decode(cudf::dictionary_column_view(read_a)));
    chunks.push_back(std::move(chunk));
  }
  EXPECT_GT(chunks.size(), 1) << "byte limit should split the read into multiple chunks";

  std::vector<cudf::column_view> a_views;
  std::vector<cudf::column_view> b_views;
  for (std::size_t i = 0; i < chunks.size(); ++i) {
    a_views.push_back(decoded_a_chunks[i]->view());
    b_views.push_back(chunks[i].tbl->view().column(1));
  }
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(col_a, cudf::concatenate(a_views)->view());
  expect_dictionary_if(select_all, col_b, cudf::concatenate(b_views)->view());
}

// Non-happy test (Fast path ineligible): a multi-column table mixing eligible and ineligible
// columns. Only the flat string column is transcoded to DICTIONARY32; the LIST<STRING> column stays
// LIST (flat-only transcode) and the INT32 column is untouched (non-string). This also exercises
// the output-buffer indexing when an eligible column is preceded/followed by columns of differing
// nesting.
TEST_F(ParquetReaderDictTest, MultiColumnMixedEligibility)
{
  auto str_col  = make_low_cardinality_strings();           // eligible  -> DICTIONARY32
  auto list_col = make_low_cardinality_lists_of_strings();  // ineligible -> LIST<STRING>
  auto key_col  = make_int_key_column();                    // non-string -> INT32

  auto const input_tbl = cudf::table_view{{str_col, list_col->view(), key_col}};
  auto const filepath  = temp_env->get_temp_filepath("MultiColumnMixedEligibility.parquet");
  write_parquet(input_tbl, filepath);

  auto const read_table = read_parquet_as_dict(filepath).tbl;
  ASSERT_EQ(read_table->num_rows(), num_rows);
  ASSERT_EQ(read_table->num_columns(), 3);

  // Flat string column: transcoded to DICTIONARY32.
  auto const read_str = read_table->view().column(0);
  ASSERT_EQ(read_str.type().id(), cudf::type_id::DICTIONARY32);
  auto const decoded_str = cudf::dictionary::decode(cudf::dictionary_column_view(read_str));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(str_col, decoded_str->view());

  // List<string> column: not eligible, remains LIST<STRING>.
  auto const read_list = read_table->view().column(1);
  ASSERT_EQ(read_list.type().id(), cudf::type_id::LIST)
    << "List<string> must remain LIST when dict32_encoded_columns selects all columns (transcode "
       "is flat-only)";
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(list_col->view(), read_list);

  // Non-string column: unchanged INT32.
  auto const read_key = read_table->view().column(2);
  ASSERT_EQ(read_key.type().id(), cudf::type_id::INT32);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(key_col, read_key);
}

// Test to check if keys across multiple row groups are unique.
TEST_F(ParquetReaderDictTest, MultiRowGroupKeysAreUnique)
{
  auto input_col = make_low_cardinality_strings();

  auto const input_tbl = cudf::table_view{{input_col}};
  auto const filepath  = temp_env->get_temp_filepath("MultiRowGroupKeysAreUnique.parquet");
  write_parquet(input_tbl, filepath);

  auto const read_table = read_parquet_as_dict(filepath).tbl;
  ASSERT_EQ(read_table->num_columns(), 1);
  auto const read_col = read_table->view().column(0);
  ASSERT_EQ(read_col.type().id(), cudf::type_id::DICTIONARY32);

  cudf::dictionary_column_view const dict_view(read_col);
  auto const keys = dict_view.keys();

  // Keys must be unique and no larger than the source cardinality; a stacked-but-not-deduplicated
  // dictionary would carry up to (number of row groups) times more keys.
  auto const num_distinct =
    cudf::distinct_count(keys, cudf::null_policy::INCLUDE, cudf::nan_policy::NAN_IS_VALID);
  EXPECT_EQ(num_distinct, keys.size());
  EXPECT_LE(keys.size(), cardinality);

  // Check if the decoded column is equal to the original input.
  auto const decoded = cudf::dictionary::decode(dict_view);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(input_col, decoded->view());
}

// Test to check if keys across multiple string columns are unique.
TEST_F(ParquetReaderDictTest, MultiStringColumnsDictTranscode)
{
  auto col_a = make_low_cardinality_strings();  // default seed
  auto col_b = make_low_cardinality_strings(seed ^ 0xBE'EF01u);

  auto const input_tbl = cudf::table_view{{col_a, col_b}};
  auto const filepath  = temp_env->get_temp_filepath("MultiStringColumnsDictTranscode.parquet");
  write_parquet(input_tbl, filepath);  // row_group_size rows/group -> multiple row groups

  auto const read_table = read_parquet_as_dict(filepath).tbl;
  ASSERT_EQ(read_table->num_rows(), num_rows);
  ASSERT_EQ(read_table->num_columns(), 2);

  auto const read_a = read_table->view().column(0);
  auto const read_b = read_table->view().column(1);
  ASSERT_EQ(read_a.type().id(), cudf::type_id::DICTIONARY32);
  ASSERT_EQ(read_b.type().id(), cudf::type_id::DICTIONARY32);

  // Keys must be deduplicated in both columns -- the strided multi-column branch must produce
  // unique keys (no larger than the cardinality) just like the contiguous single-column path.
  for (auto const& read_col : {read_a, read_b}) {
    auto const keys = cudf::dictionary_column_view(read_col).keys();
    auto const num_distinct =
      cudf::distinct_count(keys, cudf::null_policy::INCLUDE, cudf::nan_policy::NAN_IS_VALID);
    EXPECT_EQ(num_distinct, keys.size());
    EXPECT_LE(keys.size(), cardinality);
  }

  auto const decoded_a = cudf::dictionary::decode(cudf::dictionary_column_view(read_a));
  auto const decoded_b = cudf::dictionary::decode(cudf::dictionary_column_view(read_b));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(col_a, decoded_a->view());
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(col_b, decoded_b->view());
}

// An otherwise-eligible flat string column with one entirely-null row group. That row group has no
// dictionary entries, so its chunk contributes rows but zero keys.The reader must return a
// DICTIONARY32 column with deduplicated keys that decodes back to the original input.
TEST_F(ParquetReaderDictTest, NullRowGroupDictTranscode)
{
  auto input_col = make_strings_with_null_row_group();

  auto const input_tbl = cudf::table_view{{input_col}};
  auto const filepath  = temp_env->get_temp_filepath("NullRowGroupDictTranscode.parquet");
  write_parquet(input_tbl, filepath);  // row_group_size rows/group -> one group is fully null

  auto const read_table = read_parquet_as_dict(filepath).tbl;
  ASSERT_EQ(read_table->num_rows(), num_rows);
  ASSERT_EQ(read_table->num_columns(), 1);

  auto const read_col = read_table->view().column(0);
  ASSERT_EQ(read_col.type().id(), cudf::type_id::DICTIONARY32);

  cudf::dictionary_column_view const dict_view(read_col);
  auto const keys = dict_view.keys();

  // The all-null row group adds no keys; keys stay deduplicated across the surviving row groups.
  auto const num_distinct =
    cudf::distinct_count(keys, cudf::null_policy::INCLUDE, cudf::nan_policy::NAN_IS_VALID);
  EXPECT_EQ(num_distinct, keys.size());
  EXPECT_LE(keys.size(), cardinality);

  auto const decoded = cudf::dictionary::decode(dict_view);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(input_col, decoded->view());
}

TEST_F(ParquetReaderDictTest, Dict32EncodedColumnsSelectsSubset)
{
  auto key_col = make_int_key_column();
  auto col_a   = make_low_cardinality_strings();
  auto col_b   = make_low_cardinality_strings(seed ^ 0xBE'EF01u);

  auto const input_tbl = cudf::table_view{{key_col, col_a, col_b}};
  auto const filepath  = temp_env->get_temp_filepath("Dict32EncodedColumnsSelectsSubset.parquet");
  write_parquet(input_tbl, filepath, {"key", "a", "b"});

  auto const read_opts = cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
                           .dict32_encoded_columns({"b"})
                           .build();
  auto const read_table = cudf::io::read_parquet(read_opts).tbl;
  ASSERT_EQ(read_table->num_columns(), 3);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(key_col, read_table->view().column(0));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(col_a, read_table->view().column(1));

  auto const read_b = read_table->view().column(2);
  ASSERT_EQ(read_b.type().id(), cudf::type_id::DICTIONARY32);
  auto const keys = cudf::dictionary_column_view(read_b).keys();
  EXPECT_EQ(cudf::distinct_count(keys, cudf::null_policy::INCLUDE, cudf::nan_policy::NAN_IS_VALID),
            keys.size());
  auto const decoded_b = cudf::dictionary::decode(cudf::dictionary_column_view(read_b));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(col_b, decoded_b->view());
}

TEST_F(ParquetReaderDictTest, Dict32EncodedColumnsIgnoresMissingNames)
{
  auto list_col = make_low_cardinality_lists_of_strings();
  auto str_col  = make_low_cardinality_strings();

  auto const input_tbl = cudf::table_view{{list_col->view(), str_col}};
  auto const filepath =
    temp_env->get_temp_filepath("Dict32EncodedColumnsIgnoresMissingNames.parquet");
  write_parquet(input_tbl, filepath, {"list", "str"});

  auto const read_opts = cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
                           .dict32_encoded_columns({"missing", "list.element"})
                           .build();
  auto const read_table = cudf::io::read_parquet(read_opts).tbl;
  ASSERT_EQ(read_table->num_columns(), 2);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(list_col->view(), read_table->view().column(0));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(str_col, read_table->view().column(1));
}

TEST_F(ParquetReaderDictTest, Dict32EncodedColumnsNonStringNamesThrow)
{
  auto key_col  = make_int_key_column();
  auto list_col = make_low_cardinality_lists_of_strings();

  auto const input_tbl = cudf::table_view{{key_col, list_col->view()}};
  auto const filepath =
    temp_env->get_temp_filepath("Dict32EncodedColumnsNonStringNamesThrow.parquet");
  write_parquet(input_tbl, filepath, {"key", "list"});

  for (auto const& non_string_name : {"key", "list"}) {
    auto const read_opts =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
        .dict32_encoded_columns({non_string_name})
        .build();
    EXPECT_THROW(std::ignore = cudf::io::read_parquet(read_opts), cudf::data_type_error);
  }
}

TEST_F(ParquetReaderDictTest, Dict32EncodedColumnsMissingNamesThrowWithoutIgnoreMissingColumns)
{
  auto key_col  = make_int_key_column();
  auto list_col = make_low_cardinality_lists_of_strings();
  auto str_col  = make_low_cardinality_strings();

  auto const input_tbl = cudf::table_view{{key_col, list_col->view(), str_col}};
  auto const filepath =
    temp_env->get_temp_filepath("Dict32EncodedColumnsMissingNamesThrow.parquet");
  write_parquet(input_tbl, filepath, {"key", "list", "str"});

  for (auto const& missing_name : {"missing", "list.element"}) {
    auto const read_opts =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
        .dict32_encoded_columns({missing_name})
        .ignore_missing_columns(false)
        .build();
    EXPECT_THROW(std::ignore = cudf::io::read_parquet(read_opts), std::invalid_argument);
  }
}

TEST_F(ParquetReaderDictTest, Dict32EncodedColumnsUnselectedNamesThrowWithoutIgnoreMissingColumns)
{
  auto key_col   = make_int_key_column();
  auto str_col   = make_low_cardinality_strings();
  auto other_col = make_low_cardinality_strings(seed ^ 0xBE'EF01u);

  auto const input_tbl = cudf::table_view{{key_col, str_col, other_col}};
  auto const filepath =
    temp_env->get_temp_filepath("Dict32EncodedColumnsUnselectedNamesThrow.parquet");
  write_parquet(input_tbl, filepath, {"key", "str", "other"});

  auto literal_value = cudf::numeric_scalar<int32_t>(0);
  auto literal       = cudf::ast::literal(literal_value);
  auto key_ref       = cudf::ast::column_name_reference("key");
  auto filter_expr = cudf::ast::operation(cudf::ast::ast_operator::GREATER_EQUAL, key_ref, literal);

  for (auto const& unselected_name : {"other", "key"}) {
    auto const read_opts =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
        .column_names({"str"})
        .filter(filter_expr)
        .dict32_encoded_columns({unselected_name})
        .ignore_missing_columns(false)
        .build();
    EXPECT_THROW(std::ignore = cudf::io::read_parquet(read_opts), std::invalid_argument);
  }
}

TEST_F(ParquetReaderDictTest, Dict32EncodedColumnsCaseMatching)
{
  // Two STRING columns whose names differ only in case
  auto lower = cudf::test::strings_column_wrapper{"x", "y", "x", "y"};
  auto upper = cudf::test::strings_column_wrapper{"P", "Q", "P", "Q"};

  auto const input    = cudf::table_view{{lower, upper}};
  auto const filepath = temp_env->get_temp_filepath("Dict32EncodedColumnsCaseMatching.parquet");
  write_parquet(input, filepath, {"a", "A"});

  auto const make_options = [&](bool case_sensitive, std::vector<std::string> dict32) {
    return cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
      .case_sensitive_names(case_sensitive)
      .dict32_encoded_columns(std::move(dict32))
      .build();
  };

  for (bool case_sensitive : {true, false}) {
    SCOPED_TRACE(::testing::Message() << "case_sensitive=" << case_sensitive);

    // "A" matches `A`, or is ambiguous and throws when case-insensitive
    if (case_sensitive) {
      auto const tbl = cudf::io::read_parquet(make_options(case_sensitive, {"A"})).tbl;
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(lower, tbl->view().column(0));
      expect_dictionary_of(upper, tbl->view().column(1));
    } else {
      EXPECT_THROW(std::ignore = cudf::io::read_parquet(make_options(case_sensitive, {"A"})),
                   std::invalid_argument);
    }
  }

  // Columns {A, a}: "a" matches the second selected column
  auto options = make_options(true, {"a"});
  options.set_column_indices({1, 0});
  auto const tbl = cudf::io::read_parquet(options).tbl;
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(upper, tbl->view().column(0));
  expect_dictionary_of(lower, tbl->view().column(1));
}

TEST_F(ParquetReaderDictTest, Dict32EncodedColumnsCaseMatchingMixedTypes)
{
  // An INT32 `a` and a STRING `A`: "A" matches the only string column `A`, and throws if only `a`
  // is selected
  auto lower = cudf::test::fixed_width_column_wrapper<int32_t>{1, 2, 3, 4};
  auto upper = cudf::test::strings_column_wrapper{"P", "Q", "P", "Q"};

  auto const filepath =
    temp_env->get_temp_filepath("Dict32EncodedColumnsCaseMatchingMixedTypes.parquet");
  write_parquet(cudf::table_view{{lower, upper}}, filepath, {"a", "A"});

  auto const make_options = [&](bool case_sensitive) {
    return cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
      .case_sensitive_names(case_sensitive)
      .dict32_encoded_columns({"A"})
      .build();
  };

  for (bool case_sensitive : {true, false}) {
    SCOPED_TRACE(::testing::Message() << "case_sensitive=" << case_sensitive);

    // All columns
    expect_dictionary_of(
      upper, cudf::io::read_parquet(make_options(case_sensitive)).tbl->view().column(1));

    // Column "A" by name, which a case-insensitive selection resolves to `a`
    {
      auto options = make_options(case_sensitive);
      options.set_column_names({"A"});
      if (case_sensitive) {
        expect_dictionary_of(upper, cudf::io::read_parquet(options).tbl->view().column(0));
      } else {
        EXPECT_THROW(std::ignore = cudf::io::read_parquet(options), cudf::data_type_error);
      }
    }
  }
}

TEST_F(ParquetReaderDictTest, Dict32EncodedColumnsCaseMatchingBinary)
{
  // `A` is read as binary, so a case-insensitive "a" only matches the STRING `a`
  auto upper = cudf::test::strings_column_wrapper{"P", "Q", "P", "Q"};
  auto lower = cudf::test::strings_column_wrapper{"x", "y", "x", "y"};

  auto const filepath =
    temp_env->get_temp_filepath("Dict32EncodedColumnsCaseMatchingBinary.parquet");
  write_parquet(cudf::table_view{{upper, lower}}, filepath, {"A", "a"});

  auto binary = cudf::io::reader_column_schema{};
  binary.set_convert_binary_to_strings(false);
  auto const options = cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
                         .set_column_schema({binary, cudf::io::reader_column_schema{}})
                         .case_sensitive_names(false)
                         .dict32_encoded_columns({"a"})
                         .build();
  auto const tbl = cudf::io::read_parquet(options).tbl;
  EXPECT_EQ(tbl->view().column(0).type().id(), cudf::type_id::LIST);
  expect_dictionary_of(lower, tbl->view().column(1));
}
