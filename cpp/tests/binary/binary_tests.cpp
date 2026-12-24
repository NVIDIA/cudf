/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/debug_utilities.hpp>
#include <cudf_test/table_utilities.hpp>
#include <cudf_test/testing_main.hpp>

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/contiguous_split.hpp>
#include <cudf/copying.hpp>
#include <cudf/groupby.hpp>
#include <cudf/hashing.hpp>
#include <cudf/join/hash_join.hpp>
#include <cudf/join/join.hpp>
#include <cudf/merge.hpp>
#include <cudf/reduction/distinct_count.hpp>
#include <cudf/reshape.hpp>
#include <cudf/search.hpp>
#include <cudf/sorting.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/utilities/span.hpp>

#include <span>
#include <string>
#include <vector>

namespace {

using binary_wrapper  = cudf::test::binary_column_wrapper;
using strings_wrapper = cudf::test::strings_column_wrapper;
using index_wrapper   = cudf::test::fixed_width_column_wrapper<cudf::size_type>;

std::string bytes(std::initializer_list<unsigned char> b)
{
  return std::string(b.begin(), b.end());
}

// Non-UTF-8 sequences, embedded zero bytes, high-bit bytes, prefixes and duplicates
std::vector<std::string> sample_values()
{
  return {bytes({0xFF, 0x00}),
          bytes({0x00}),
          bytes({}),
          bytes({0x80}),
          bytes({0x7F, 0xFF}),
          bytes({0x00, 0x00}),
          bytes({0xFF}),
          bytes({0x80}),
          bytes({0x41, 0x42, 0x43}),
          bytes({0x41, 0x42}),
          bytes({0xC3, 0x28}),  // invalid UTF-8
          bytes({0x00})};
}

std::vector<bool> sample_validity() { return {1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0}; }

}  // namespace

struct BinaryColumnTest : public cudf::test::BaseFixture {};

TEST_F(BinaryColumnTest, Factory)
{
  auto const values = std::vector<std::string>{bytes({0x00, 0xFF}), bytes({}), bytes({0x41})};
  auto col          = binary_wrapper(values.begin(), values.end());
  auto const view   = cudf::column_view(col);
  EXPECT_EQ(view.type().id(), cudf::type_id::BINARY);
  EXPECT_EQ(view.size(), 3);
  EXPECT_EQ(view.num_children(), 1);
  EXPECT_EQ(cudf::make_empty_column(cudf::type_id::BINARY)->type().id(), cudf::type_id::BINARY);
}

TEST_F(BinaryColumnTest, DebugString)
{
  auto col = binary_wrapper({bytes({0x00, 0xFF}), bytes({0x01}), bytes({}), bytes({0x41})},
                            {true, false, true, true});
  EXPECT_EQ(cudf::test::to_string(col, ","), "00ff,NULL,,41");
  auto const sliced = cudf::slice(col, {1, 4}).front();
  EXPECT_EQ(cudf::test::to_string(sliced, ","), "NULL,,41");
}

TEST_F(BinaryColumnTest, CopyConstructor)
{
  auto const values   = sample_values();
  auto const validity = sample_validity();
  auto col            = binary_wrapper(values.begin(), values.end(), validity.begin());
  auto const copy     = cudf::column(col);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(col, copy.view());

  // a sliced view
  auto const sliced  = cudf::slice(col, {3, 9}).front();
  auto const copy2   = cudf::column(sliced);
  auto const expect2 = binary_wrapper(values.begin() + 3, values.begin() + 9, validity.begin() + 3);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expect2, copy2.view());
}

TEST_F(BinaryColumnTest, Gather)
{
  auto const values   = sample_values();
  auto const validity = sample_validity();
  auto col            = binary_wrapper(values.begin(), values.end(), validity.begin());
  auto map            = index_wrapper{8, 3, 0, 11, 2};

  auto result = cudf::gather(cudf::table_view{{col}}, map);
  auto expect = binary_wrapper({values[8], values[3], values[0], values[11], values[2]},
                               {true, false, true, false, true});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expect, result->get_column(0).view());

  // out of bounds rows become null
  auto oob_map = index_wrapper{1, 99};
  result = cudf::gather(cudf::table_view{{col}}, oob_map, cudf::out_of_bounds_policy::NULLIFY);
  expect = binary_wrapper({values[1], ""}, {true, false});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expect, result->get_column(0).view());
}

TEST_F(BinaryColumnTest, Scatter)
{
  auto target = binary_wrapper({bytes({0x01}), bytes({0x02}), bytes({0x03}), bytes({0x04})});
  auto source = binary_wrapper({bytes({0xFF, 0x00}), bytes({})}, {true, false});
  auto map    = index_wrapper{2, 0};

  auto result = cudf::scatter(cudf::table_view{{source}}, map, cudf::table_view{{target}});
  auto expect = binary_wrapper({"", bytes({0x02}), bytes({0xFF, 0x00}), bytes({0x04})},
                               {false, true, true, true});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expect, result->get_column(0).view());
}

TEST_F(BinaryColumnTest, CopyIfElse)
{
  auto lhs =
    binary_wrapper({bytes({0x01}), bytes({0x02, 0x00}), bytes({0x03})}, {true, true, false});
  auto rhs  = binary_wrapper({bytes({0xF1}), bytes({0xF2}), bytes({})});
  auto mask = cudf::test::fixed_width_column_wrapper<bool>{false, true, true};

  auto result = cudf::copy_if_else(lhs, rhs, mask);
  auto expect = binary_wrapper({bytes({0xF1}), bytes({0x02, 0x00}), ""}, {true, true, false});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expect, *result);
}

TEST_F(BinaryColumnTest, Concatenate)
{
  auto a = binary_wrapper({bytes({0x00}), bytes({0xFF, 0xFE})}, {true, false});
  auto b = binary_wrapper({bytes({}), bytes({0x80})});

  auto result = cudf::concatenate(std::vector<cudf::column_view>{a, b});
  auto expect =
    binary_wrapper({bytes({0x00}), "", bytes({}), bytes({0x80})}, {true, false, true, true});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expect, *result);

  auto empty = cudf::make_empty_column(cudf::type_id::BINARY);
  result     = cudf::concatenate(std::vector<cudf::column_view>{*empty, *empty});
  EXPECT_EQ(result->type().id(), cudf::type_id::BINARY);
  EXPECT_EQ(result->size(), 0);

  // BINARY and STRING are different types
  auto s = strings_wrapper({"a"});
  EXPECT_THROW(cudf::concatenate(std::vector<cudf::column_view>{a, s}), cudf::data_type_error);
}

TEST_F(BinaryColumnTest, InterleaveColumns)
{
  auto a = binary_wrapper({bytes({0x00}), bytes({0x01})});
  auto b = binary_wrapper({bytes({0xFF}), bytes({})}, {true, false});

  auto result = cudf::interleave_columns(cudf::table_view{{a, b}});
  auto expect =
    binary_wrapper({bytes({0x00}), bytes({0xFF}), bytes({0x01}), ""}, {true, true, true, false});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expect, *result);
}

TEST_F(BinaryColumnTest, ContiguousSplitAndPack)
{
  auto const values   = sample_values();
  auto const validity = sample_validity();
  auto col            = binary_wrapper(values.begin(), values.end(), validity.begin());
  auto ints = cudf::test::fixed_width_column_wrapper<int32_t>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
  auto const input = cudf::table_view{{ints, col}};

  auto const splits   = std::vector<cudf::size_type>{0, 5, 12};
  auto const result   = cudf::contiguous_split(input, std::span<cudf::size_type const>(splits));
  auto const expected = cudf::split(input, splits);
  ASSERT_EQ(result.size(), expected.size());
  for (std::size_t i = 0; i < result.size(); ++i) {
    CUDF_TEST_EXPECT_TABLES_EQUAL(expected[i], result[i].table);
  }

  auto const packed   = cudf::pack(input);
  auto const unpacked = cudf::unpack(packed);
  CUDF_TEST_EXPECT_TABLES_EQUAL(input, unpacked);
}

struct BinaryRowOperatorTest : public cudf::test::BaseFixture {};

TEST_F(BinaryRowOperatorTest, SortedOrderMatchesStrings)
{
  auto const values   = sample_values();
  auto const validity = sample_validity();
  auto strings        = strings_wrapper(values.begin(), values.end(), validity.begin());
  auto binary         = binary_wrapper(values.begin(), values.end(), validity.begin());
  auto ints = cudf::test::fixed_width_column_wrapper<int32_t>{1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0};

  for (auto order : {cudf::order::ASCENDING, cudf::order::DESCENDING}) {
    for (auto nulls : {cudf::null_order::BEFORE, cudf::null_order::AFTER}) {
      // single column
      auto expect = cudf::stable_sorted_order(cudf::table_view{{strings}}, {order}, {nulls});
      auto result = cudf::stable_sorted_order(cudf::table_view{{binary}}, {order}, {nulls});
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(*expect, *result);
      // multi column (uses the lexicographic row comparator)
      expect = cudf::stable_sorted_order(
        cudf::table_view{{ints, strings}}, {order, order}, {nulls, nulls});
      result =
        cudf::stable_sorted_order(cudf::table_view{{ints, binary}}, {order, order}, {nulls, nulls});
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(*expect, *result);
    }
  }
}

TEST_F(BinaryRowOperatorTest, SortIsUnsignedBytewise)
{
  auto binary =
    binary_wrapper({bytes({0xFF}), bytes({0x01}), bytes({0x80}), bytes({}), bytes({0x01, 0x00})});
  auto result = cudf::sort(cudf::table_view{{binary}});
  auto expect =
    binary_wrapper({bytes({}), bytes({0x01}), bytes({0x01, 0x00}), bytes({0x80}), bytes({0xFF})});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expect, result->get_column(0).view());
}

TEST_F(BinaryRowOperatorTest, StructWithBinaryChild)
{
  auto const values = sample_values();
  auto ints_s = cudf::test::fixed_width_column_wrapper<int32_t>{1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0};
  auto ints_b = cudf::test::fixed_width_column_wrapper<int32_t>{1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0};
  auto strings  = strings_wrapper(values.begin(), values.end());
  auto binary   = binary_wrapper(values.begin(), values.end());
  auto s_struct = cudf::test::structs_column_wrapper{{ints_s, strings}};
  auto b_struct = cudf::test::structs_column_wrapper{{ints_b, binary}};

  auto expect = cudf::stable_sorted_order(cudf::table_view{{s_struct}});
  auto result = cudf::stable_sorted_order(cudf::table_view{{b_struct}});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*expect, *result);
}

TEST_F(BinaryRowOperatorTest, HashMatchesStrings)
{
  auto const values   = sample_values();
  auto const validity = sample_validity();
  auto strings        = strings_wrapper(values.begin(), values.end(), validity.begin());
  auto binary         = binary_wrapper(values.begin(), values.end(), validity.begin());

  auto expect = cudf::hashing::murmurhash3_x86_32(cudf::table_view{{strings}});
  auto result = cudf::hashing::murmurhash3_x86_32(cudf::table_view{{binary}});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*expect, *result);
}

TEST_F(BinaryRowOperatorTest, Distinct)
{
  auto const values = sample_values();
  auto binary       = binary_wrapper(values.begin(), values.end());

  // duplicates: {0x80} x2 and {0x00} x2  -> 12 - 2 = 10 distinct rows
  EXPECT_EQ(cudf::distinct_count(cudf::table_view{{binary}}), 10);

  auto result = cudf::distinct(cudf::table_view{{binary}}, {0});
  auto sorted = cudf::sort(result->view());
  auto expect = binary_wrapper({bytes({}),
                                bytes({0x00}),
                                bytes({0x00, 0x00}),
                                bytes({0x41, 0x42}),
                                bytes({0x41, 0x42, 0x43}),
                                bytes({0x7F, 0xFF}),
                                bytes({0x80}),
                                bytes({0xC3, 0x28}),
                                bytes({0xFF}),
                                bytes({0xFF, 0x00})});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expect, sorted->get_column(0).view());
}

TEST_F(BinaryRowOperatorTest, ContainsTwoTable)
{
  auto const values = sample_values();
  auto haystack     = binary_wrapper(values.begin(), values.end());
  auto needles      = binary_wrapper({bytes({0x80}), bytes({0x01}), bytes({0xC3, 0x28})});

  auto result = cudf::contains(haystack, needles);
  auto expect = cudf::test::fixed_width_column_wrapper<bool>{true, false, true};
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(expect, *result);
}

TEST_F(BinaryRowOperatorTest, Merge)
{
  auto a = binary_wrapper({bytes({0x00}), bytes({0x7F}), bytes({0xFF})});
  auto b = binary_wrapper({bytes({}), bytes({0x7F, 0x00}), bytes({0x80})});
  auto result =
    cudf::merge({cudf::table_view{{a}}, cudf::table_view{{b}}}, {0}, {cudf::order::ASCENDING});
  auto expect = binary_wrapper(
    {bytes({}), bytes({0x00}), bytes({0x7F}), bytes({0x7F, 0x00}), bytes({0x80}), bytes({0xFF})});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expect, result->get_column(0).view());
}

TEST_F(BinaryRowOperatorTest, LowerBound)
{
  auto haystack = binary_wrapper({bytes({}), bytes({0x01}), bytes({0x80}), bytes({0xFF})});
  auto needles  = binary_wrapper({bytes({0x80}), bytes({0x00}), bytes({0xFF, 0x00})});
  auto result   = cudf::lower_bound(cudf::table_view{{haystack}},
                                  cudf::table_view{{needles}},
                                    {cudf::order::ASCENDING},
                                    {cudf::null_order::BEFORE});
  auto expect   = index_wrapper{2, 1, 4};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expect, *result);
}

TEST_F(BinaryRowOperatorTest, GroupbyKeys)
{
  auto keys = binary_wrapper(
    {bytes({0xFF}), bytes({0x00}), bytes({0xFF}), bytes({}), bytes({0x00}), bytes({0xFF})});
  auto values = cudf::test::fixed_width_column_wrapper<int32_t>{1, 2, 3, 4, 5, 6};

  std::vector<cudf::groupby::aggregation_request> requests(1);
  requests[0].values = values;
  requests[0].aggregations.push_back(cudf::make_sum_aggregation<cudf::groupby_aggregation>());
  cudf::groupby::groupby gb(cudf::table_view{{keys}}, cudf::null_policy::EXCLUDE, cudf::sorted::NO);
  auto [result_keys, results] = gb.aggregate(requests);

  auto const result = cudf::sort_by_key(
    cudf::table_view{{result_keys->get_column(0).view(), results[0].results[0]->view()}},
    cudf::table_view{{result_keys->get_column(0).view()}});
  auto expect_keys = binary_wrapper({bytes({}), bytes({0x00}), bytes({0xFF})});
  auto expect_sums = cudf::test::fixed_width_column_wrapper<int64_t>{4, 7, 10};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expect_keys, result->get_column(0).view());
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(expect_sums, result->get_column(1).view());
}

TEST_F(BinaryRowOperatorTest, HashJoinMatchesStrings)
{
  auto const values = sample_values();
  auto s_left       = strings_wrapper(values.begin(), values.end());
  auto b_left       = binary_wrapper(values.begin(), values.end());
  auto right_values = std::vector<std::string>{bytes({0x80}), bytes({0x00}), bytes({0x99})};
  auto s_right      = strings_wrapper(right_values.begin(), right_values.end());
  auto b_right      = binary_wrapper(right_values.begin(), right_values.end());

  auto join = [](cudf::column_view left, cudf::column_view right) {
    cudf::hash_join hj(
      cudf::table_view{{right}}, cudf::nullable_join::NO, cudf::null_equality::EQUAL, 0.5);
    auto [l, r] = hj.inner_join(cudf::table_view{{left}});
    auto l_view = cudf::column_view(cudf::device_span<cudf::size_type const>(l->data(), l->size()));
    auto r_view = cudf::column_view(cudf::device_span<cudf::size_type const>(r->data(), r->size()));
    return cudf::sort(cudf::table_view{{l_view, r_view}});
  };
  auto expect = join(s_left, s_right);
  auto result = join(b_left, b_right);
  CUDF_TEST_EXPECT_TABLES_EQUAL(*expect, *result);
  EXPECT_EQ(result->num_rows(), 4);  // {0x80} x2, {0x00} x2
}

CUDF_TEST_PROGRAM_MAIN()
