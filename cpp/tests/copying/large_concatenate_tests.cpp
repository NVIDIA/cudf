/*
 * SPDX-FileCopyrightText: Copyright (c) 2020-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_wrapper.hpp>

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/detail/iterator.cuh>
#include <cudf/filling.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/strings/utilities.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cuda/buffer>

#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using StringColumnTest = cudf::test::BaseFixture;

TEST_F(StringColumnTest, ConcatenateTooLarge)
{
  if (cudf::strings::is_large_strings_enabled()) { return; }

  std::string big_str(1000000, 'a');  // 1 million bytes x 5 = 5 million bytes
  cudf::test::strings_column_wrapper input{big_str, big_str, big_str, big_str, big_str};
  std::vector<cudf::column_view> input_cols;
  // 5 millions bytes x 500 = 2.5GB > std::numeric_limits<size_type>::max()
  for (int i = 0; i < 500; ++i) {
    input_cols.push_back(input);
  }
  EXPECT_THROW(cudf::concatenate(input_cols), std::overflow_error);
}

struct OverflowTest : public cudf::test::BaseFixture {};

TEST_F(OverflowTest, OverflowTest)
{
  // should concatenate up to size_type::max rows.
  {
    // 5 x size + size_last adds to size_type::max
    constexpr auto size = static_cast<cudf::size_type>(static_cast<uint32_t>(250) * 1024 * 1024);
    constexpr auto size_last = static_cast<cudf::size_type>(836763647);

    auto many_chars = cudf::make_fixed_width_column(cudf::data_type{cudf::type_id::INT8}, size);
    auto many_chars_last =
      cudf::make_fixed_width_column(cudf::data_type{cudf::type_id::INT8}, size_last);

    cudf::table_view tbl({*many_chars});
    cudf::table_view tbl_last({*many_chars_last});
    std::vector<cudf::table_view> table_views_to_concat({tbl, tbl, tbl, tbl, tbl, tbl_last});
    std::unique_ptr<cudf::table> concatenated_tables = cudf::concatenate(table_views_to_concat);
    EXPECT_NO_THROW(cudf::get_default_stream().sync());
    ASSERT_EQ(concatenated_tables->num_rows(), std::numeric_limits<cudf::size_type>::max());
  }

  // primitive column
  {
    constexpr auto size = static_cast<cudf::size_type>(static_cast<uint32_t>(1024) * 1024 * 1024);

    // try and concatenate 6 char columns of size 1 billion each
    auto many_chars = cudf::make_fixed_width_column(cudf::data_type{cudf::type_id::INT8}, size);

    cudf::table_view tbl({*many_chars});
    EXPECT_THROW(cudf::concatenate(std::vector<cudf::table_view>({tbl, tbl, tbl, tbl, tbl, tbl})),
                 std::overflow_error);
  }

  // string column, overflow on chars
  if (!cudf::strings::is_large_strings_enabled()) {
    constexpr auto size = static_cast<cudf::size_type>(static_cast<uint32_t>(1024) * 1024 * 1024);

    // try and concatenate 6 string columns of with 1 billion chars in each
    auto offsets    = cudf::test::fixed_width_column_wrapper<int32_t>{0, size};
    auto many_chars = cuda::device_buffer<char>(
      cudf::get_default_stream(), cudf::get_current_device_resource_ref(), size, cuda::no_init);
    auto col = cudf::make_strings_column(1,
                                         offsets.release(),
                                         std::move(many_chars),
                                         0,
                                         cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

    cudf::table_view tbl({*col});
    EXPECT_THROW(cudf::concatenate(std::vector<cudf::table_view>({tbl, tbl, tbl, tbl, tbl, tbl})),
                 std::overflow_error);
  }

  // string column, overflow on offsets (rows)
  {
    constexpr auto size = static_cast<cudf::size_type>(static_cast<uint32_t>(1024) * 1024 * 1024);

    // try and concatenate 6 string columns 1 billion rows each
    auto many_offsets =
      cudf::make_fixed_width_column(cudf::data_type{cudf::type_id::INT32}, size + 1);
    auto chars = cuda::device_buffer<char>(
      cudf::get_default_stream(), cudf::get_current_device_resource_ref(), 3, cuda::no_init);
    auto col = cudf::make_strings_column(size,
                                         std::move(many_offsets),
                                         std::move(chars),
                                         0,
                                         cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

    cudf::table_view tbl({*col});
    EXPECT_THROW(cudf::concatenate(std::vector<cudf::table_view>({tbl, tbl, tbl, tbl, tbl, tbl})),
                 std::overflow_error);
  }

  // list<struct>, structs too long
  {
    constexpr auto inner_size =
      static_cast<cudf::size_type>(static_cast<uint32_t>(512) * 1024 * 1024);

    // struct
    std::vector<std::unique_ptr<cudf::column>> children;
    children.push_back(
      cudf::make_fixed_width_column(cudf::data_type{cudf::type_id::INT8}, inner_size));
    children.push_back(
      cudf::make_fixed_width_column(cudf::data_type{cudf::type_id::INT8}, inner_size));
    auto struct_col = cudf::make_structs_column(
      inner_size, std::move(children), 0, cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

    // list
    auto offsets = cudf::test::fixed_width_column_wrapper<int32_t>{0, inner_size};
    auto col     = cudf::make_lists_column(1,
                                       offsets.release(),
                                       std::move(struct_col),
                                       0,
                                       cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

    cudf::table_view tbl({*col});
    auto tables =
      std::vector<cudf::table_view>({tbl, tbl, tbl, tbl, tbl, tbl, tbl, tbl, tbl, tbl, tbl, tbl});
    EXPECT_THROW(cudf::concatenate(tables), std::overflow_error);
  }

  // struct<int, list>, list child too long
  {
    constexpr auto inner_size =
      static_cast<cudf::size_type>(static_cast<uint32_t>(512) * 1024 * 1024);
    constexpr cudf::size_type size = 3;

    // list
    auto offsets = cudf::test::fixed_width_column_wrapper<int32_t>{0, 0, 0, inner_size};
    auto many_chars =
      cudf::make_fixed_width_column(cudf::data_type{cudf::type_id::INT8}, inner_size);
    auto list_col =
      cudf::make_lists_column(3,
                              offsets.release(),
                              std::move(many_chars),
                              0,
                              cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

    // struct
    std::vector<std::unique_ptr<cudf::column>> children;
    children.push_back(cudf::make_fixed_width_column(cudf::data_type{cudf::type_id::INT32}, size));
    children.push_back(std::move(list_col));
    auto col = cudf::make_structs_column(
      size, std::move(children), 0, cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

    cudf::table_view tbl({*col});
    auto tables =
      std::vector<cudf::table_view>({tbl, tbl, tbl, tbl, tbl, tbl, tbl, tbl, tbl, tbl, tbl, tbl});
    EXPECT_THROW(cudf::concatenate(tables), std::overflow_error);
  }
}

TEST_F(OverflowTest, Presliced)
{
  // primitive column
  {
    constexpr auto size = static_cast<cudf::size_type>(static_cast<uint32_t>(1024) * 1024 * 1024);

    // try and concatenate 4 char columns of size ~1/2 billion each
    auto many_chars = cudf::make_fixed_width_column(cudf::data_type{cudf::type_id::INT8}, size);
    auto sliced     = cudf::split(*many_chars, {511 * 1024 * 1024});

    // 511 * 1024 * 1024, should succeed
    cudf::table_view a({sliced[0]});
    cudf::concatenate(std::vector<cudf::table_view>({a, a, a, a}));

    // 513 * 1024 * 1024, should fail
    cudf::table_view b({sliced[1]});
    EXPECT_THROW(cudf::concatenate(std::vector<cudf::table_view>({b, b, b, b})),
                 std::overflow_error);
  }

  // struct<int8> column
  {
    constexpr auto size = static_cast<cudf::size_type>(static_cast<uint32_t>(1024) * 1024 * 1024);

    // try and concatenate 4 char columns of size ~1/2 billion each
    std::vector<std::unique_ptr<cudf::column>> children;
    children.push_back(cudf::make_fixed_width_column(cudf::data_type{cudf::type_id::INT8}, size));
    auto struct_col = cudf::make_structs_column(
      size, std::move(children), 0, cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

    auto sliced = cudf::split(*struct_col, {511 * 1024 * 1024});

    // 511 * 1024 * 1024, should succeed
    cudf::table_view a({sliced[0]});
    cudf::concatenate(std::vector<cudf::table_view>({a, a, a, a}));

    // 513 * 1024 * 1024, should fail
    cudf::table_view b({sliced[1]});
    EXPECT_THROW(cudf::concatenate(std::vector<cudf::table_view>({b, b, b, b})),
                 std::overflow_error);
  }

  // strings, overflow on chars
  if (!cudf::strings::is_large_strings_enabled()) {
    constexpr cudf::size_type total_chars_size = 1024 * 1024 * 1024;
    constexpr cudf::size_type string_size      = 64;
    constexpr cudf::size_type num_rows         = total_chars_size / string_size;

    // try and concatenate 4 string columns of with ~1/2 billion chars in each
    auto offset_gen = cudf::detail::make_counting_transform_iterator(
      0, [](cudf::size_type index) { return index * string_size; });
    cudf::test::fixed_width_column_wrapper<int> offsets(offset_gen, offset_gen + num_rows + 1);
    auto many_chars = cuda::device_buffer<char>(cudf::get_default_stream(),
                                                cudf::get_current_device_resource_ref(),
                                                total_chars_size,
                                                cuda::no_init);
    auto col        = cudf::make_strings_column(num_rows,
                                         offsets.release(),
                                         std::move(many_chars),
                                         0,
                                         cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

    auto sliced = cudf::split(*col, {(num_rows / 2) - 1});

    // (num_rows / 2) - 1 should succeed
    cudf::table_view a({sliced[0]});
    cudf::concatenate(std::vector<cudf::table_view>({a, a, a, a}));

    // (num_rows / 2) + 1 should fail
    cudf::table_view b({sliced[1]});
    EXPECT_THROW(cudf::concatenate(std::vector<cudf::table_view>({b, b, b, b})),
                 std::overflow_error);
  }

  // strings, overflow on offsets
  {
    constexpr cudf::size_type total_chars_size = 1024 * 1024 * 1024;
    constexpr cudf::size_type string_size      = 1;
    constexpr cudf::size_type num_rows         = total_chars_size / string_size;

    // try and concatenate 4 string columns of with ~1/2 billion chars in each
    auto offsets    = cudf::sequence(num_rows + 1,
                                  cudf::numeric_scalar<cudf::size_type>(0),
                                  cudf::numeric_scalar<cudf::size_type>(string_size));
    auto many_chars = cuda::device_buffer<char>(cudf::get_default_stream(),
                                                cudf::get_current_device_resource_ref(),
                                                total_chars_size,
                                                cuda::no_init);
    auto col        = cudf::make_strings_column(num_rows,
                                         std::move(offsets),
                                         std::move(many_chars),
                                         0,
                                         cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

    // should pass (with 2 rows to spare)
    // leaving this disabled as it typically runs out of memory on a T4
    /*
    {
      auto sliced = cudf::split(*col, {(num_rows / 2) + 1});
      cudf::table_view b({sliced[1]});
      cudf::concatenate(std::vector<cudf::table_view>({b, b, b, b}));
    }
    */

    // should fail by 1 row (2,147,483,647 rows which is fine, but that requires 2,147,483,648
    // offsets, which is not)
    {
      auto a = cudf::split(*col, {(num_rows / 2)});
      cudf::table_view ta({a[1]});

      auto b = cudf::split(*col, {(num_rows / 2) + 1});
      cudf::table_view tb({b[1]});

      EXPECT_THROW(cudf::concatenate(std::vector<cudf::table_view>({ta, ta, ta, tb})),
                   std::overflow_error);
    }
  }

  // list<struct>, structs too long
  {
    constexpr auto inner_size =
      static_cast<cudf::size_type>(static_cast<uint32_t>(1024) * 1024 * 1024);

    // struct
    std::vector<std::unique_ptr<cudf::column>> children;
    children.push_back(
      cudf::make_fixed_width_column(cudf::data_type{cudf::type_id::INT8}, inner_size));
    children.push_back(
      cudf::make_fixed_width_column(cudf::data_type{cudf::type_id::INT8}, inner_size));
    auto struct_col = cudf::make_structs_column(
      inner_size, std::move(children), 0, cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

    // list
    constexpr cudf::size_type list_size = inner_size / 4;
    auto offsets                        = cudf::test::fixed_width_column_wrapper<int>{
      0, list_size, list_size * 2, list_size * 3, inner_size};
    auto col = cudf::make_lists_column(4,
                                       offsets.release(),
                                       std::move(struct_col),
                                       0,
                                       cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

    auto sliced = cudf::split(*col, {2});
    cudf::table_view tbl({sliced[1]});
    auto tables = std::vector<cudf::table_view>({tbl, tbl, tbl, tbl});
    EXPECT_THROW(cudf::concatenate(tables), std::overflow_error);
  }

  // list<struct>, overflow on offsets
  {
    constexpr cudf::size_type inner_size = 1024 * 1024 * 1024;
    constexpr cudf::size_type list_size  = 1;
    constexpr cudf::size_type num_rows   = inner_size / list_size;

    // struct
    std::vector<std::unique_ptr<cudf::column>> children;
    children.push_back(
      cudf::make_fixed_width_column(cudf::data_type{cudf::type_id::INT8}, inner_size));
    children.push_back(
      cudf::make_fixed_width_column(cudf::data_type{cudf::type_id::INT8}, inner_size));
    auto struct_col = cudf::make_structs_column(
      inner_size, std::move(children), 0, cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

    // try and concatenate 4 struct columns of with ~1/2 billion elements in each
    auto offsets = cudf::sequence(num_rows + 1,
                                  cudf::numeric_scalar<cudf::size_type>(0),
                                  cudf::numeric_scalar<cudf::size_type>(list_size));

    auto col = cudf::make_lists_column(num_rows,
                                       std::move(offsets),
                                       std::move(struct_col),
                                       0,
                                       cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

    // should pass (with 2 rows to spare)
    // leaving this disabled as it typically runs out of memory on a T4
    /*
    {
      auto sliced = cudf::split(*col, {(num_rows / 2) + 1});
      cudf::table_view b({sliced[1]});
      cudf::concatenate(std::vector<cudf::table_view>({b, b, b, b}));
    }
    */

    // should fail by 1 row (2,147,483,647 rows which is fine, but that requires 2,147,483,648
    // offsets, which is not)
    {
      auto a = cudf::split(*col, {(num_rows / 2)});
      cudf::table_view ta({a[1]});

      auto b = cudf::split(*col, {(num_rows / 2) + 1});
      cudf::table_view tb({b[1]});

      EXPECT_THROW(cudf::concatenate(std::vector<cudf::table_view>({ta, ta, ta, tb})),
                   std::overflow_error);
    }
  }

  // struct<int8, list>, list child elements too long
  {
    constexpr auto inner_size =
      static_cast<cudf::size_type>(static_cast<uint32_t>(1024) * 1024 * 1024);
    constexpr cudf::size_type num_rows  = 4;
    constexpr cudf::size_type list_size = inner_size / num_rows;

    // list
    auto offsets = cudf::test::fixed_width_column_wrapper<int32_t>{
      0, list_size, (list_size * 2) - 1, list_size * 3, inner_size};
    auto many_chars =
      cudf::make_fixed_width_column(cudf::data_type{cudf::type_id::INT8}, inner_size);
    auto list_col =
      cudf::make_lists_column(num_rows,
                              offsets.release(),
                              std::move(many_chars),
                              0,
                              cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

    // struct
    std::vector<std::unique_ptr<cudf::column>> children;
    children.push_back(
      cudf::make_fixed_width_column(cudf::data_type{cudf::type_id::INT8}, num_rows));
    children.push_back(std::move(list_col));
    auto struct_col = cudf::make_structs_column(
      num_rows, std::move(children), 0, cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

    auto sliced = cudf::split(*struct_col, {2});

    cudf::table_view a({sliced[0]});
    cudf::concatenate(std::vector<cudf::table_view>({a, a, a, a}));

    cudf::table_view b({sliced[1]});
    EXPECT_THROW(cudf::concatenate(std::vector<cudf::table_view>({b, b, b, b})),
                 std::overflow_error);
  }
}

TEST_F(OverflowTest, BigColumnsSmallSlices)
{
  // test : many small slices of large columns. the idea is to make sure
  // that we are respecting the offset/sizes of the slices and not attempting to
  // concatenate the entire large initial columns

  // primitive column
  {
    constexpr auto size = static_cast<cudf::size_type>(static_cast<uint32_t>(1024) * 1024 * 1024);

    auto many_chars = cudf::make_fixed_width_column(cudf::data_type{cudf::type_id::INT8}, size);
    auto sliced     = cudf::slice(*many_chars, {16, 32});

    // 192 total rows
    cudf::table_view a({sliced[0]});
    cudf::concatenate(std::vector<cudf::table_view>({a, a, a, a, a, a, a, a, a, a, a, a}));
  }

  // strings column
  {
    constexpr auto inner_size =
      static_cast<cudf::size_type>(static_cast<uint32_t>(1024) * 1024 * 1024);
    constexpr cudf::size_type num_rows    = 1024;
    constexpr cudf::size_type string_size = inner_size / num_rows;

    auto offsets    = cudf::sequence(num_rows + 1,
                                  cudf::numeric_scalar<cudf::size_type>(0),
                                  cudf::numeric_scalar<cudf::size_type>(string_size));
    auto many_chars = cuda::device_buffer<char>(cudf::get_default_stream(),
                                                cudf::get_current_device_resource_ref(),
                                                inner_size,
                                                cuda::no_init);
    auto col        = cudf::make_strings_column(num_rows,
                                         std::move(offsets),
                                         std::move(many_chars),
                                         0,
                                         cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

    auto sliced = cudf::slice(*col, {16, 32});

    // 192 outer rows
    // 201,326,592 inner rows
    cudf::table_view a({sliced[0]});
    cudf::concatenate(std::vector<cudf::table_view>({a, a, a, a, a, a, a, a, a, a, a, a}));
  }

  // list<int8> column
  {
    constexpr auto inner_size =
      static_cast<cudf::size_type>(static_cast<uint32_t>(1024) * 1024 * 1024);
    constexpr cudf::size_type num_rows  = 1024;
    constexpr cudf::size_type list_size = inner_size / num_rows;

    auto offsets = cudf::sequence(num_rows + 1,
                                  cudf::numeric_scalar<cudf::size_type>(0),
                                  cudf::numeric_scalar<cudf::size_type>(list_size));
    auto many_chars =
      cudf::make_fixed_width_column(cudf::data_type{cudf::type_id::INT8}, inner_size);
    auto col = cudf::make_lists_column(num_rows,
                                       std::move(offsets),
                                       std::move(many_chars),
                                       0,
                                       cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

    auto sliced = cudf::slice(*col, {16, 32});

    // 192 outer rows
    // 201,326,592 inner rows
    cudf::table_view a({sliced[0]});
    cudf::concatenate(std::vector<cudf::table_view>({a, a, a, a, a, a, a, a, a, a, a, a}));
  }

  // struct<int8, list>
  {
    constexpr auto inner_size =
      static_cast<cudf::size_type>(static_cast<uint32_t>(1024) * 1024 * 1024);
    constexpr cudf::size_type num_rows  = 1024;
    constexpr cudf::size_type list_size = inner_size / num_rows;

    auto offsets = cudf::sequence(num_rows + 1,
                                  cudf::numeric_scalar<cudf::size_type>(0),
                                  cudf::numeric_scalar<cudf::size_type>(list_size));
    auto many_chars =
      cudf::make_fixed_width_column(cudf::data_type{cudf::type_id::INT8}, inner_size);
    auto list_col =
      cudf::make_lists_column(num_rows,
                              std::move(offsets),
                              std::move(many_chars),
                              0,
                              cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

    // struct
    std::vector<std::unique_ptr<cudf::column>> children;
    children.push_back(
      cudf::make_fixed_width_column(cudf::data_type{cudf::type_id::INT8}, num_rows));
    children.push_back(std::move(list_col));
    auto struct_col = cudf::make_structs_column(
      num_rows, std::move(children), 0, cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

    auto sliced = cudf::slice(*struct_col, {16, 32});

    // 192 outer rows
    // 201,326,592 inner rows
    cudf::table_view a({sliced[0]});
    cudf::concatenate(std::vector<cudf::table_view>({a, a, a, a, a, a, a, a, a, a, a, a}));
  }
}
