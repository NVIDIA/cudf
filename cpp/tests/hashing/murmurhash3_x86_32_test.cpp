/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/table_utilities.hpp>
#include <cudf_test/testing_main.hpp>
#include <cudf_test/type_list_utilities.hpp>
#include <cudf_test/type_lists.hpp>

#include <cudf/column/column_factories.hpp>
#include <cudf/context.hpp>
#include <cudf/copying.hpp>
#include <cudf/dictionary/dictionary_factories.hpp>
#include <cudf/dictionary/encode.hpp>
#include <cudf/hashing.hpp>
#include <cudf/hashing/detail/hashing.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <bit>
#include <type_traits>

constexpr cudf::test::debug_output_level verbosity{cudf::test::debug_output_level::ALL_ERRORS};

class MurmurHashTest : public cudf::test::BaseFixtureWithParam<cudf::use_jit> {};

class HashJitTest : public cudf::test::BaseFixture {};

TEST_F(HashJitTest, NullListChildPayloads)
{
  auto const check_type = []<typename T>() {
    auto const make_list = [](T payload) {
      // Keep the physical payloads distinct beneath the null child elements.
      cudf::test::fixed_width_column_wrapper<T> values{{payload, T{7}, payload},
                                                       {false, true, false}};
      return cudf::make_lists_column(
        1,
        cudf::test::fixed_width_column_wrapper<int32_t>{0, 3}.release(),
        values.release(),
        0,
        cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
    };
    auto const first  = make_list(T{11});
    auto const second = make_list(T{99});
    cudf::test::fixed_width_column_wrapper<int32_t> const indices{0};
    auto const first_dictionary  = cudf::make_dictionary_column(first->view(), indices);
    auto const second_dictionary = cudf::make_dictionary_column(second->view(), indices);

    auto const check = [](cudf::column_view lhs, cudf::column_view rhs) {
      auto const left         = cudf::table_view{{lhs}};
      auto const right        = cudf::table_view{{rhs}};
      auto const check_column = [&](auto hash) {
        auto const a = hash(left, 42, cudf::use_jit::YES);
        auto const b = hash(right, 42, cudf::use_jit::YES);
        CUDF_TEST_EXPECT_COLUMNS_EQUAL(a->view(), b->view());
      };
      check_column([](auto... args) { return cudf::hashing::xxhash_64(args...); });
      check_column([](auto... args) { return cudf::hashing::murmurhash3_x86_32(args...); });
      check_column([](auto... args) { return cudf::hashing::spark_murmurhash3_x86_32(args...); });
      auto const a = cudf::hashing::murmurhash3_x64_128(left, 42, cudf::use_jit::YES);
      auto const b = cudf::hashing::murmurhash3_x64_128(right, 42, cudf::use_jit::YES);
      CUDF_TEST_EXPECT_TABLES_EQUAL(a->view(), b->view());
    };
    check(first->view(), second->view());
    check(first_dictionary->view(), second_dictionary->view());
  };
  check_type.template operator()<int32_t>();
  check_type.template operator()<int64_t>();
}

TEST_P(MurmurHashTest, NonCanonicalBool)
{
  // BOOL8 is documented as "0 == false, else true", so any non-zero byte must hash as true.
  // `fixed_width_column_wrapper<bool>` normalizes on construction, so build the column from raw
  // bytes to get values the wrapper cannot express.
  auto const stream = cudf::get_default_stream();
  std::vector<uint8_t> const raw{0, 1, 2, 255};
  auto data = rmm::device_buffer{raw.data(), raw.size(), stream};
  auto const col =
    std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::BOOL8},
                                   static_cast<cudf::size_type>(raw.size()),
                                   std::move(data),
                                   cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED),
                                   0);

  auto const input  = cudf::table_view({col->view()});
  auto const output = cudf::hashing::murmurhash3_x86_32(input, cudf::DEFAULT_HASH_SEED, GetParam());
  auto const host   = cudf::test::to_host<uint32_t>(output->view()).first;

  ASSERT_EQ(raw.size(), host.size());
  ASSERT_GT(host.size(), 3);
  EXPECT_EQ(host[1], host[2]) << "byte 2 must hash the same as byte 1";
  EXPECT_EQ(host[1], host[3]) << "byte 255 must hash the same as byte 1";
  EXPECT_NE(host[0], host[1]) << "false and true must differ";

  // All row-hashing algorithms must interpret the raw bytes as the same logical bool values.
  cudf::test::fixed_width_column_wrapper<bool> const canonical{false, true, true, true};
  auto const reference = cudf::table_view({canonical});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(
    output->view(),
    cudf::hashing::murmurhash3_x86_32(reference, cudf::DEFAULT_HASH_SEED, GetParam())->view());
  CUDF_TEST_EXPECT_TABLES_EQUAL(
    cudf::hashing::murmurhash3_x64_128(input, cudf::DEFAULT_HASH_SEED, GetParam())->view(),
    cudf::hashing::murmurhash3_x64_128(reference, cudf::DEFAULT_HASH_SEED, GetParam())->view());
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(
    cudf::hashing::xxhash_32(input, cudf::DEFAULT_HASH_SEED, GetParam())->view(),
    cudf::hashing::xxhash_32(reference, cudf::DEFAULT_HASH_SEED, GetParam())->view());
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(
    cudf::hashing::xxhash_64(input, cudf::DEFAULT_HASH_SEED, GetParam())->view(),
    cudf::hashing::xxhash_64(reference, cudf::DEFAULT_HASH_SEED, GetParam())->view());
}

TEST_P(MurmurHashTest, MultiValue)
{
  cudf::test::strings_column_wrapper const strings_col(
    {"",
     "The quick brown fox",
     "jumps over the lazy dog.",
     "All work and no play makes Jack a dull boy",
     R"(!"#$%&'()*+,-./0123456789:;<=>?@[\]^_`{|}~)"});

  using limits = std::numeric_limits<int32_t>;
  cudf::test::fixed_width_column_wrapper<int32_t> const ints_col(
    {0, 100, -100, limits::min(), limits::max()});

  cudf::test::fixed_width_column_wrapper<bool> const bools_col({0, 1, 1, 1, 0});

  using ts = cudf::timestamp_s;
  cudf::test::fixed_width_column_wrapper<ts, ts::duration> const secs_col(
    {ts::duration::zero(),
     static_cast<ts::duration>(100),
     static_cast<ts::duration>(-100),
     ts::duration::min(),
     ts::duration::max()});

  auto const input  = cudf::table_view({strings_col, ints_col, bools_col, secs_col});
  auto const output = cudf::hashing::murmurhash3_x86_32(input, cudf::DEFAULT_HASH_SEED, GetParam());

  // Reference MurmurHash3 x86_32 hashes of each field, combined in column order.
  // Reference values: each field hashed with Python `mmh3.hash(bytes, 0, signed=False)` over its
  // little-endian storage bytes, then folded left to right with cudf's `hash_combine`.
  cudf::test::fixed_width_column_wrapper<uint32_t> const expected{
    2672053335u, 2034548305u, 1118886796u, 3154173071u, 1263010015u};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, output->view());
}

TEST_P(MurmurHashTest, MultiValueNulls)
{
  // Nulls with different values should be equal
  cudf::test::strings_column_wrapper const strings_col1(
    {"",
     "The quick brown fox",
     "jumps over the lazy dog.",
     "All work and no play makes Jack a dull boy",
     R"(!"#$%&'()*+,-./0123456789:;<=>?@[\]^_`{|}~)"},
    {false, true, true, false, true});
  cudf::test::strings_column_wrapper const strings_col2(
    {"different but null",
     "The quick brown fox",
     "jumps over the lazy dog.",
     "I am Jack's complete lack of null value",
     R"(!"#$%&'()*+,-./0123456789:;<=>?@[\]^_`{|}~)"},
    {false, true, true, false, true});

  // Nulls with different values should be equal
  using limits = std::numeric_limits<int32_t>;
  cudf::test::fixed_width_column_wrapper<int32_t> const ints_col1(
    {0, 100, -100, limits::min(), limits::max()}, {true, false, false, true, true});
  cudf::test::fixed_width_column_wrapper<int32_t> const ints_col2(
    {0, -200, 200, limits::min(), limits::max()}, {true, false, false, true, true});

  // Nulls with different values should be equal. Use canonical bool values here; the differing
  // values are hidden by the null masks. `NonCanonicalBool` covers hasher canonicalization.
  cudf::test::fixed_width_column_wrapper<bool> const bools_col1({0, 1, 0, 1, 1},
                                                                {true, true, false, false, true});
  cudf::test::fixed_width_column_wrapper<bool> const bools_col2({0, 1, 1, 0, 1},
                                                                {true, true, false, false, true});

  // Nulls with different values should be equal
  using ts = cudf::timestamp_s;
  cudf::test::fixed_width_column_wrapper<ts, ts::duration> const secs_col1(
    {ts::duration::zero(),
     static_cast<ts::duration>(100),
     static_cast<ts::duration>(-100),
     ts::duration::min(),
     ts::duration::max()},
    {true, false, false, true, true});
  cudf::test::fixed_width_column_wrapper<ts, ts::duration> const secs_col2(
    {ts::duration::zero(),
     static_cast<ts::duration>(-200),
     static_cast<ts::duration>(200),
     ts::duration::min(),
     ts::duration::max()},
    {true, false, false, true, true});

  auto const input1 = cudf::table_view({strings_col1, ints_col1, bools_col1, secs_col1});
  auto const input2 = cudf::table_view({strings_col2, ints_col2, bools_col2, secs_col2});

  auto const output1 =
    cudf::hashing::murmurhash3_x86_32(input1, cudf::DEFAULT_HASH_SEED, GetParam());
  auto const output2 =
    cudf::hashing::murmurhash3_x86_32(input2, cudf::DEFAULT_HASH_SEED, GetParam());

  EXPECT_EQ(input1.num_rows(), output1->size());
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(output1->view(), output2->view());
}

TEST_P(MurmurHashTest, BasicList)
{
  using LCW = cudf::test::lists_column_wrapper<uint64_t>;
  using ICW = cudf::test::fixed_width_column_wrapper<uint32_t>;

  auto const col = LCW{{}, {}, {1}, {1, 1}, {1}, {1, 2}, {2, 2}, {2}, {2}, {2, 1}, {2, 2}, {2, 2}};
  auto const input = cudf::table_view({col});

  auto const output = cudf::hashing::murmurhash3_x86_32(input, cudf::DEFAULT_HASH_SEED, GetParam());
  auto const expect = ICW{3248124823u,
                          3248124823u,
                          1004521430u,
                          1508072170u,
                          1004521430u,
                          3926647866u,
                          616744158u,
                          2401729030u,
                          2401729030u,
                          2980709038u,
                          616744158u,
                          616744158u};

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expect, output->view(), verbosity);

  auto const expect_seeded = ICW{3248124823u,
                                 3248124823u,
                                 3217320641u,
                                 2844201578u,
                                 3217320641u,
                                 3748008630u,
                                 3397385561u,
                                 3869469325u,
                                 3869469325u,
                                 836697381u,
                                 3397385561u,
                                 3397385561u};

  auto const seeded_output = cudf::hashing::murmurhash3_x86_32(input, 15, GetParam());
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expect_seeded, seeded_output->view(), verbosity);
}

TEST_P(MurmurHashTest, NullableList)
{
  using LCW = cudf::test::lists_column_wrapper<uint64_t>;
  using ICW = cudf::test::fixed_width_column_wrapper<uint32_t>;

  auto const valids =
    std::vector<bool>{true, true, true, true, true, true, true, false, true, true, false};
  auto const col =
    LCW{{{}, {}, {1}, {1}, {2, 2}, {2}, {2}, {}, {2, 2}, {2, 2}, {}}, valids.begin()};
  auto expect = ICW{3912350204u,
                    3912350204u,
                    1608859631u,
                    1608859631u,
                    435283192u,
                    3506305375u,
                    3506305375u,
                    3912350141u,
                    435283192u,
                    435283192u,
                    3912350141u};

  auto const output =
    cudf::hashing::murmurhash3_x86_32(cudf::table_view({col}), cudf::DEFAULT_HASH_SEED, GetParam());
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expect, output->view(), verbosity);

  auto const expect_seeded = ICW{3912350204u,
                                 3912350204u,
                                 2678848247u,
                                 2678848247u,
                                 2235667558u,
                                 373403129u,
                                 373403129u,
                                 3912350141u,
                                 2235667558u,
                                 2235667558u,
                                 3912350141u};

  auto const seeded_output =
    cudf::hashing::murmurhash3_x86_32(cudf::table_view({col}), 31, GetParam());
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expect_seeded, seeded_output->view(), verbosity);
}

TEST_P(MurmurHashTest, ListOfStruct)
{
  auto col1 = cudf::test::fixed_width_column_wrapper<int32_t>{
    {-1, -1, 0, 2, 2, 2, 1, 2, 0, 2, 0, 2, 0, 2, 0, 0, 1, 2},
    {true,
     true,
     true,
     true,
     true,
     false,
     true,
     true,
     true,
     true,
     true,
     true,
     true,
     true,
     true,
     true,
     false,
     false}};
  auto col2 = cudf::test::strings_column_wrapper{
    {"x", "x", "a", "a", "b", "b", "a", "b", "a", "b", "a", "c", "a", "c", "a", "c", "b", "b"},
    {true,
     true,
     true,
     true,
     true,
     false,
     true,
     true,
     true,
     true,
     true,
     true,
     true,
     true,
     false,
     false,
     true,
     true}};
  auto struct_col = cudf::test::structs_column_wrapper{{col1, col2},
                                                       {false,
                                                        false,
                                                        false,
                                                        false,
                                                        false,
                                                        true,
                                                        true,
                                                        true,
                                                        true,
                                                        true,
                                                        true,
                                                        true,
                                                        true,
                                                        true,
                                                        true,
                                                        true,
                                                        true,
                                                        true}};

  auto offsets = cudf::test::fixed_width_column_wrapper<int32_t>{
    0, 0, 0, 0, 0, 2, 3, 4, 5, 6, 8, 10, 12, 14, 15, 16, 17, 18};

  auto list_nullmask = std::vector<bool>{true,
                                         true,
                                         false,
                                         false,
                                         true,
                                         true,
                                         true,
                                         true,
                                         true,
                                         true,
                                         true,
                                         true,
                                         true,
                                         true,
                                         true,
                                         true,
                                         true};
  auto [null_mask, null_count] =
    cudf::test::detail::make_null_mask(list_nullmask.begin(), list_nullmask.end());
  auto list_column = cudf::make_lists_column(
    17, offsets.release(), struct_col.release(), null_count, std::move(null_mask));

  auto expect = cudf::test::fixed_width_column_wrapper<uint32_t>{3876952264u,
                                                                 3876952264u,
                                                                 3876956377u,
                                                                 3876956377u,
                                                                 249032782u,
                                                                 816478621u,
                                                                 816478621u,
                                                                 816478621u,
                                                                 816458092u,
                                                                 1889870927u,
                                                                 1034306752u,
                                                                 1190276260u,
                                                                 1190276260u,
                                                                 2709265927u,
                                                                 2709265927u,
                                                                 441177952u,
                                                                 441177952u};

  auto const output = cudf::hashing::murmurhash3_x86_32(
    cudf::table_view({*list_column}), cudf::DEFAULT_HASH_SEED, GetParam());
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expect, output->view(), verbosity);

  auto expect_seeded = cudf::test::fixed_width_column_wrapper<uint32_t>{3876952264u,
                                                                        3876952264u,
                                                                        3876956377u,
                                                                        3876956377u,
                                                                        249032782u,
                                                                        816478621u,
                                                                        816478621u,
                                                                        816478621u,
                                                                        816458092u,
                                                                        2345768357u,
                                                                        1324751236u,
                                                                        4220906854u,
                                                                        4220906854u,
                                                                        422565830u,
                                                                        422565830u,
                                                                        2621843520u,
                                                                        2621843520u};

  auto const seeded_output =
    cudf::hashing::murmurhash3_x86_32(cudf::table_view({*list_column}), 619, GetParam());
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expect_seeded, seeded_output->view(), verbosity);
}

TEST_P(MurmurHashTest, ListOfEmptyStruct)
{
  // []
  // []
  // Null
  // Null
  // [Null, Null]
  // [Null, Null]
  // [Null, Null]
  // [Null]
  // [Null]
  // [{}]
  // [{}]
  // [{}, {}]
  // [{}, {}]

  auto struct_validity = std::vector<bool>{
    false, false, false, false, false, false, false, false, true, true, true, true, true, true};
  auto [null_mask, null_count] =
    cudf::test::detail::make_null_mask(struct_validity.begin(), struct_validity.end());
  auto struct_col = cudf::make_structs_column(14, {}, null_count, std::move(null_mask));

  auto offsets =
    cudf::test::fixed_width_column_wrapper<int32_t>{0, 0, 0, 0, 0, 2, 4, 6, 7, 8, 9, 10, 12, 14};
  auto list_nullmask = std::vector<bool>{
    true, true, false, false, true, true, true, true, true, true, true, true, true};
  std::tie(null_mask, null_count) =
    cudf::test::detail::make_null_mask(list_nullmask.begin(), list_nullmask.end());
  auto list_column = cudf::make_lists_column(
    13, offsets.release(), std::move(struct_col), null_count, std::move(null_mask));

  auto expect = cudf::test::fixed_width_column_wrapper<uint32_t>{3912350204u,
                                                                 3912350204u,
                                                                 3912350141u,
                                                                 3912350141u,
                                                                 1299973244u,
                                                                 1299973244u,
                                                                 1299973244u,
                                                                 3936197802u,
                                                                 3936197802u,
                                                                 3936197803u,
                                                                 3936197803u,
                                                                 1299973283u,
                                                                 1299973283u};

  auto output = cudf::hashing::murmurhash3_x86_32(
    cudf::table_view({*list_column}), cudf::DEFAULT_HASH_SEED, GetParam());
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expect, output->view(), verbosity);
}

TEST_P(MurmurHashTest, EmptyDeepList)
{
  // List<List<int>>, where all lists are empty
  // []
  // []
  // Null
  // Null

  // Internal empty list
  auto list1 = cudf::test::lists_column_wrapper<int>{};

  auto offsets       = cudf::test::fixed_width_column_wrapper<int32_t>{0, 0, 0, 0, 0};
  auto list_nullmask = std::vector<bool>{true, true, false, false};
  auto [null_mask, null_count] =
    cudf::test::detail::make_null_mask(list_nullmask.begin(), list_nullmask.end());
  auto list_column = cudf::make_lists_column(
    4, offsets.release(), list1.release(), null_count, std::move(null_mask));

  auto expect = cudf::test::fixed_width_column_wrapper<uint32_t>{
    3912350204u, 3912350204u, 3912350141u, 3912350141u};

  auto output = cudf::hashing::murmurhash3_x86_32(
    cudf::table_view({*list_column}), cudf::DEFAULT_HASH_SEED, GetParam());
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expect, output->view(), verbosity);
}

using HashExecutions = cudf::test::Types<std::integral_constant<cudf::use_jit, cudf::use_jit::NO>,
                                         std::integral_constant<cudf::use_jit, cudf::use_jit::YES>>;

template <typename T>
class MurmurHashTestTyped : public cudf::test::BaseFixture {};

using MurmurHashParams = cudf::test::CrossProduct<cudf::test::FixedWidthTypes, HashExecutions>;

TYPED_TEST_SUITE(MurmurHashTestTyped, MurmurHashParams);

TYPED_TEST(MurmurHashTestTyped, Equality)
{
  using T            = cudf::test::GetType<TypeParam, 0>;
  constexpr auto jit = cudf::test::GetType<TypeParam, 1>::value;
  cudf::test::fixed_width_column_wrapper<T, int32_t> const col{0, 127, 1, 2, 8};
  auto const input = cudf::table_view({col});

  // Hash of same input should be equal
  auto const output1 = cudf::hashing::murmurhash3_x86_32(input, cudf::DEFAULT_HASH_SEED, jit);
  auto const output2 = cudf::hashing::murmurhash3_x86_32(input, cudf::DEFAULT_HASH_SEED, jit);

  EXPECT_EQ(input.num_rows(), output1->size());
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(output1->view(), output2->view());
}

TYPED_TEST(MurmurHashTestTyped, EqualityNulls)
{
  using T            = cudf::test::GetType<TypeParam, 0>;
  constexpr auto jit = cudf::test::GetType<TypeParam, 1>::value;

  // Nulls with different values should be equal
  cudf::test::fixed_width_column_wrapper<T, int32_t> const col1({0, 127, 1, 2, 8}, {0, 1, 1, 1, 1});
  cudf::test::fixed_width_column_wrapper<T, int32_t> const col2({1, 127, 1, 2, 8}, {0, 1, 1, 1, 1});

  auto const input1 = cudf::table_view({col1});
  auto const input2 = cudf::table_view({col2});

  auto const output1 = cudf::hashing::murmurhash3_x86_32(input1, cudf::DEFAULT_HASH_SEED, jit);
  auto const output2 = cudf::hashing::murmurhash3_x86_32(input2, cudf::DEFAULT_HASH_SEED, jit);

  EXPECT_EQ(input1.num_rows(), output1->size());
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(output1->view(), output2->view());
}

template <typename T>
class MurmurHashTestFloatTyped : public cudf::test::BaseFixture {};

using MurmurHashFloatParams =
  cudf::test::CrossProduct<cudf::test::FloatingPointTypes, HashExecutions>;

TYPED_TEST_SUITE(MurmurHashTestFloatTyped, MurmurHashFloatParams);

TYPED_TEST(MurmurHashTestFloatTyped, TestExtremes)
{
  using T            = cudf::test::GetType<TypeParam, 0>;
  constexpr auto jit = cudf::test::GetType<TypeParam, 1>::value;
  T min              = std::numeric_limits<T>::min();
  T max              = std::numeric_limits<T>::max();
  T nan              = std::numeric_limits<T>::quiet_NaN();
  T inf              = std::numeric_limits<T>::infinity();

  cudf::test::fixed_width_column_wrapper<T> const col(
    {T(0.0), T(100.0), T(-100.0), min, max, nan, inf, -inf});
  cudf::test::fixed_width_column_wrapper<T> const col_neg_zero(
    {T(-0.0), T(100.0), T(-100.0), min, max, nan, inf, -inf});
  cudf::test::fixed_width_column_wrapper<T> const col_neg_nan(
    {T(0.0), T(100.0), T(-100.0), min, max, -nan, inf, -inf});

  auto const table_col          = cudf::table_view({col});
  auto const table_col_neg_zero = cudf::table_view({col_neg_zero});
  auto const table_col_neg_nan  = cudf::table_view({col_neg_nan});

  auto const hash_col = cudf::hashing::murmurhash3_x86_32(table_col, cudf::DEFAULT_HASH_SEED, jit);
  auto const hash_col_neg_zero =
    cudf::hashing::murmurhash3_x86_32(table_col_neg_zero, cudf::DEFAULT_HASH_SEED, jit);
  auto const hash_col_neg_nan =
    cudf::hashing::murmurhash3_x86_32(table_col_neg_nan, cudf::DEFAULT_HASH_SEED, jit);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*hash_col, *hash_col_neg_zero, verbosity);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*hash_col, *hash_col_neg_nan, verbosity);
}

TEST_P(MurmurHashTest, ZeroColumns)
{
  auto const input  = cudf::table_view{std::vector<cudf::column_view>{}, 5};
  auto const output = cudf::hashing::murmurhash3_x86_32(input, 42, GetParam());
  cudf::test::fixed_width_column_wrapper<uint32_t> const expected({42, 42, 42, 42, 42});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(output->view(), expected);
}

INSTANTIATE_TEST_SUITE_P(Execution,
                         MurmurHashTest,
                         ::testing::Values(cudf::use_jit::NO, cudf::use_jit::YES),
                         [](auto const& info) {
                           return info.param == cudf::use_jit::YES ? "Jit" : "Aot";
                         });

CUDF_TEST_PROGRAM_MAIN()
