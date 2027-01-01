/*
 * SPDX-FileCopyrightText: Copyright (c) 2027, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "join/jit/hash_join.hpp"

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/default_stream.hpp>
#include <cudf_test/memory_resource_utilities.hpp>
#include <cudf_test/testing_main.hpp>
#include <cudf_test/type_lists.hpp>

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/column/scalar_column_view.hpp>
#include <cudf/copying.hpp>
#include <cudf/detail/utilities/cuda_memcpy.hpp>
#include <cudf/detail/utilities/vector_factories.hpp>
#include <cudf/dictionary/encode.hpp>
#include <cudf/join/hash_join_jit.hpp>
#include <cudf/join/join.hpp>
#include <cudf/utilities/evaluation_error.hpp>

#include <cudf_hash_join_test_embed.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

template <typename T>
using wrapper   = cudf::test::fixed_width_column_wrapper<T>;
using pair_type = std::pair<cudf::size_type, cudf::size_type>;

cudf::join_udf callbacks(std::string_view predicate = {})
{
  static cudf::lto_fragment const fragments[]{
    {cudf::lto_binary_type::FATBIN,
     cudf_hash_join_test_embed::get(cudf_hash_join_test_embed::udfs)}};
  return {.fragments = fragments, .predicate = predicate};
}

auto host_pairs(auto const& result, cuda::stream_ref stream = cudf::get_default_stream())
{
  auto left  = cudf::detail::make_pinned_vector(*result.first, stream);
  auto right = cudf::detail::make_pinned_vector(*result.second, stream);
  std::vector<pair_type> pairs;
  for (size_t i = 0; i < left.size(); ++i) {
    pairs.emplace_back(left[i], right[i]);
  }
  std::ranges::sort(pairs);
  return pairs;
}

}  // namespace

struct JitHashJoin : cudf::test::BaseFixtureWithParam<int32_t> {
  auto join(bool outer,
            cudf::join_input const& left,
            cudf::join_input const& right,
            cudf::join_udf const& udf          = {},
            std::span<__int128_t const> bounds = std::array<__int128_t, 2>{0, 16})
  {
    if (GetParam() == 2) {
      return cudf::detail::block_local_join_jit(
        outer, udf, left, right, bounds, cudf::get_default_stream(), mr());
    }
    if (GetParam() == 1) {
      return outer ? cudf::direct_left_join_jit(udf, left, right, bounds)
                   : cudf::direct_inner_join_jit(udf, left, right, bounds);
    }
    return outer ? cudf::left_join_jit(udf, left, right) : cudf::inner_join_jit(udf, left, right);
  }
};

TEST_P(JitHashJoin, DuplicatesAndEmptyInputs)
{
  for (int32_t build_size : {0, 1, 31, 32, 33, 255, 256, 257, 1024}) {
    for (int32_t probe_size : {0, 1, 257}) {
      SCOPED_TRACE(testing::Message{} << build_size << ", " << probe_size);
      std::vector<int32_t> build(build_size), probe(probe_size);
      for (int32_t i = 0; i < build_size; ++i) {
        build[i] = i % 17;
      }
      for (int32_t i = 0; i < probe_size; ++i) {
        probe[i] = i % 19;
      }
      wrapper<int32_t> left(probe.begin(), probe.end()), right(build.begin(), build.end());
      cudf::table_view left_keys{{left}}, right_keys{{right}};
      for (bool outer : {false, true}) {
        auto native = outer ? cudf::left_join(left_keys, right_keys, cudf::null_equality::EQUAL)
                            : cudf::inner_join(left_keys, right_keys, cudf::null_equality::EQUAL);
        EXPECT_EQ(host_pairs(join(outer, {left_keys}, {right_keys})), host_pairs(native));
      }
    }
  }
}

TEST_P(JitHashJoin, FusedFiltersAndLeftNonmatches)
{
  wrapper<int32_t> left_key{1, 1, 2, 3, 4}, right_key{1, 1, 2, 4};
  wrapper<int32_t> left_value{3, -1, 10, 5, 8}, right_value{4, -2, 7, 9};
  cudf::udf_input left_args[]{left_value}, right_args[]{right_value};
  auto udf         = callbacks("join_less");
  udf.left_filter  = "join_positive";
  udf.right_filter = "join_positive";
  cudf::join_input left{cudf::table_view{{left_key}}, left_args, left_args};
  cudf::join_input right{cudf::table_view{{right_key}}, right_args, right_args};
  EXPECT_EQ(host_pairs(join(false, left, right, udf)), (std::vector<pair_type>{{0, 0}, {4, 3}}));
  EXPECT_EQ(
    host_pairs(join(true, left, right, udf)),
    (std::vector<pair_type>{{0, 0}, {2, cudf::JoinNoMatch}, {3, cudf::JoinNoMatch}, {4, 3}}));
}

TEST_P(JitHashJoin, SelectionMasksPreserveIndicesAndSuppressErrors)
{
  wrapper<int32_t> keys{1, 1, 1, 1};
  wrapper<int32_t> values{1, -1, 3, -1};
  cudf::udf_input inputs[]{values};
  auto stream                   = cudf::get_default_stream();
  cudf::bitmask_type const mask = 0b0101;
  cuda::device_buffer<cudf::bitmask_type> selection{
    stream, cudf::get_current_device_resource_ref(), 1, cuda::no_init};
  cudf::detail::cuda_memcpy<cudf::bitmask_type>(
    selection, cudf::host_span<cudf::bitmask_type const>{&mask, 1}, stream);
  auto udf        = callbacks();
  udf.left_filter = udf.right_filter = "join_filter_error";
  cudf::join_input side{cudf::table_view{{keys}}, {}, inputs, selection};
  EXPECT_EQ(host_pairs(join(true, side, side, udf)),
            (std::vector<pair_type>{{0, 0}, {0, 2}, {2, 0}, {2, 2}}));
}

TEST_P(JitHashJoin, NullablePredicate)
{
  wrapper<int32_t> keys{1, 1, 1};
  wrapper<int32_t> left{1, 2, 3}, right{{2, 4, 5}, {true, false, true}};
  cudf::udf_input left_inputs[]{left}, right_inputs[]{right};
  auto expected = std::vector<pair_type>{{0, 0}, {0, 2}, {1, 2}, {2, 2}};
  auto udf      = callbacks("join_less");
  EXPECT_EQ(host_pairs(join(false,
                            {cudf::table_view{{keys}}, left_inputs},
                            {cudf::table_view{{keys}}, right_inputs},
                            udf)),
            expected);
  udf.predicate     = "join_optional_less";
  udf.is_null_aware = cudf::null_aware::YES;
  EXPECT_EQ(host_pairs(join(false,
                            {cudf::table_view{{keys}}, left_inputs},
                            {cudf::table_view{{keys}}, right_inputs},
                            udf)),
            expected);
}

TEST_P(JitHashJoin, MultipleKeysAndSlices)
{
  wrapper<int32_t> first{9, 1, 1, 2, 2, 9}, second{9, -1, 1, -1, 1, 9};
  auto first_slice  = cudf::slice(first, {1, 5})[0];
  auto second_slice = cudf::slice(second, {1, 5})[0];
  cudf::table_view left_keys{{first_slice, second_slice}}, right_keys{{first_slice, second_slice}};
  __int128_t const bounds[]{1, 2, -1, 1};
  EXPECT_EQ(host_pairs(join(true, {left_keys}, {right_keys}, {}, bounds)),
            (std::vector<pair_type>{{0, 0}, {1, 1}, {2, 2}, {3, 3}}));
}

TEST_P(JitHashJoin, ErrorsIdentifyOriginalRows)
{
  wrapper<int32_t> keys{1, 1, 1}, values{1, -1, -1};
  cudf::udf_input inputs[]{values};
  auto udf = callbacks("join_pair_error");
  try {
    auto result =
      join(false, {cudf::table_view{{keys}}, inputs}, {cudf::table_view{{keys}}, inputs}, udf);
    FAIL() << "Expected an evaluation error";
  } catch (cudf::evaluation_error const& error) {
    EXPECT_EQ(error.error_code(), cudf::errc::DIVISION_BY_ZERO);
    EXPECT_EQ(error.row_index(), 1);
  }
  for (bool left : {false, true}) {
    udf                                         = callbacks();
    (left ? udf.left_filter : udf.right_filter) = "join_filter_error";
    EXPECT_THROW(
      join(false,
           {cudf::table_view{{keys}},
            {},
            left ? std::span<cudf::udf_input const>{inputs} : std::span<cudf::udf_input const>{}},
           {cudf::table_view{{keys}},
            {},
            left ? std::span<cudf::udf_input const>{} : std::span<cudf::udf_input const>{inputs}},
           udf),
      cudf::evaluation_error);
  }
}

TEST_P(JitHashJoin, BroadcastContextAndLogicalIndices)
{
  wrapper<int32_t> keys{1, 1, 1}, limit{3};
  cudf::udf_input left[]{cudf::left_row_index{}};
  cudf::udf_input right[]{cudf::right_row_index{},
                          cudf::scalar_column_view{limit},
                          cudf::user_data{const_cast<void*>(cudf::column_view{limit}.head())}};
  EXPECT_EQ(host_pairs(join(false,
                            {cudf::table_view{{keys}}, left},
                            {cudf::table_view{{keys}}, right},
                            callbacks("join_context"))),
            (std::vector<pair_type>{{0, 0}, {0, 1}, {0, 2}, {1, 0}, {1, 1}, {2, 0}}));
}

TEST_P(JitHashJoin, SelectionTailAndEntirelyExcludedBuild)
{
  std::vector<int32_t> data(35, 1);
  wrapper<int32_t> keys(data.begin(), data.end());
  cudf::bitmask_type const left_bits[]{0, 0b11};
  cudf::bitmask_type const right_bits[]{0, ~cudf::bitmask_type{0b111}};
  auto stream = cudf::get_default_stream();
  cuda::device_buffer<cudf::bitmask_type> left_mask{stream, mr(), 2, cuda::no_init};
  cuda::device_buffer<cudf::bitmask_type> right_mask{stream, mr(), 2, cuda::no_init};
  cudf::detail::cuda_memcpy<cudf::bitmask_type>(
    left_mask, cudf::host_span<cudf::bitmask_type const>{left_bits, 2}, stream);
  cudf::detail::cuda_memcpy<cudf::bitmask_type>(
    right_mask, cudf::host_span<cudf::bitmask_type const>{right_bits, 2}, stream);
  EXPECT_EQ(host_pairs(join(true,
                            {cudf::table_view{{keys}}, {}, {}, left_mask},
                            {cudf::table_view{{keys}}, {}, {}, right_mask})),
            (std::vector<pair_type>{{32, cudf::JoinNoMatch}, {33, cudf::JoinNoMatch}}));
}

TEST_P(JitHashJoin, LargeDuplicateRange)
{
  std::vector<int32_t> build(1024, 1), probe(257, 1);
  wrapper<int32_t> left(probe.begin(), probe.end()), right(build.begin(), build.end());
  auto result = join(false, {cudf::table_view{{left}}}, {cudf::table_view{{right}}});
  EXPECT_EQ(result.first->size(), build.size() * probe.size());
  EXPECT_EQ(host_pairs(result),
            host_pairs(cudf::inner_join(
              cudf::table_view{{left}}, cudf::table_view{{right}}, cudf::null_equality::EQUAL)));
}

INSTANTIATE_TEST_SUITE_P(Backends, JitHashJoin, testing::Values(0, 1, 2));

struct JitHashJoinTypes : cudf::test::BaseFixture {};

TEST_F(JitHashJoinTypes, StringsAndNullKeys)
{
  cudf::test::strings_column_wrapper left{{"x", "é", "", "n", "a", "é", "x"},
                                          {true, true, true, false, true, true, true}};
  cudf::test::strings_column_wrapper right{{"x", "é", "", "n", "z"},
                                           {true, true, true, false, true}};
  auto left_slice = cudf::slice(left, {1, 6})[0];
  cudf::table_view left_keys{{left_slice}}, right_keys{{right}};
  auto empty = cudf::make_empty_column(cudf::type_id::STRING);
  EXPECT_EQ(
    host_pairs(cudf::left_join_jit({}, {left_keys}, {cudf::table_view{{empty->view()}}})).size(),
    5);
  EXPECT_TRUE(
    cudf::inner_join_jit({}, {cudf::table_view{{empty->view()}}}, {left_keys}).first->empty());
  for (auto nulls : {cudf::null_equality::EQUAL, cudf::null_equality::UNEQUAL}) {
    EXPECT_EQ(host_pairs(cudf::inner_join_jit({}, {left_keys}, {right_keys}, nulls)),
              host_pairs(cudf::inner_join(left_keys, right_keys, nulls)));
    EXPECT_EQ(host_pairs(cudf::left_join_jit({}, {left_keys}, {right_keys}, nulls)),
              host_pairs(cudf::left_join(left_keys, right_keys, nulls)));
  }
}

TEST_F(JitHashJoinTypes, NaNsAndSignedZero)
{
  auto nan = std::numeric_limits<double>::quiet_NaN();
  wrapper<double> left{nan, 0., -0., 1.}, right{-0., nan, 3.};
  cudf::table_view left_keys{{left}}, right_keys{{right}};
  EXPECT_EQ(host_pairs(cudf::left_join_jit({}, {left_keys}, {right_keys})),
            host_pairs(cudf::left_join(left_keys, right_keys, cudf::null_equality::EQUAL)));
}

TEST_F(JitHashJoinTypes, UnsignedBounds)
{
  auto maximum = std::numeric_limits<uint64_t>::max();
  wrapper<uint64_t> left{{maximum, maximum - 1, uint64_t{0}}}, right{{maximum - 1, maximum}};
  __int128_t const bounds[]{static_cast<__int128_t>(maximum) - 1, static_cast<__int128_t>(maximum)};
  auto expected = std::vector<pair_type>{{0, 1}, {1, 0}, {2, cudf::JoinNoMatch}};
  EXPECT_EQ(host_pairs(cudf::direct_left_join_jit(
              {}, {cudf::table_view{{left}}}, {cudf::table_view{{right}}}, bounds)),
            expected);
  EXPECT_EQ(
    host_pairs(cudf::left_join_jit({}, {cudf::table_view{{left}}}, {cudf::table_view{{right}}})),
    expected);
}

TEST_F(JitHashJoinTypes, InvalidSpecifications)
{
  wrapper<int32_t> keys{1, 2, 3};
  wrapper<int64_t> other{1, 2, 3};
  cudf::join_input side{cudf::table_view{{keys}}};
  EXPECT_THROW((void)cudf::inner_join_jit({}, side, {cudf::table_view{{other}}}),
               std::invalid_argument);
  EXPECT_THROW((void)cudf::inner_join_jit({}, {}, side), std::invalid_argument);
  auto dictionary = cudf::dictionary::encode(keys);
  EXPECT_THROW(
    (void)cudf::inner_join_jit(
      {}, {cudf::table_view{{dictionary->view()}}}, {cudf::table_view{{dictionary->view()}}}),
    std::invalid_argument);
  __int128_t const reversed[]{3, 1}, huge[]{0, std::numeric_limits<int32_t>::max()};
  EXPECT_THROW((void)cudf::direct_inner_join_jit({}, side, side, {}), std::invalid_argument);
  EXPECT_THROW((void)cudf::direct_inner_join_jit({}, side, side, reversed), std::invalid_argument);
  EXPECT_THROW((void)cudf::direct_inner_join_jit({}, side, side, huge), std::overflow_error);
  EXPECT_THROW(
    (void)cudf::detail::block_local_join_jit(
      false, {}, side, side, std::array<__int128_t, 2>{0, 256}, cudf::get_default_stream(), mr()),
    std::invalid_argument);
  wrapper<int32_t> shorter{1};
  cudf::udf_input bad_column[]{shorter}, bad_index[]{cudf::right_row_index{}};
  EXPECT_THROW((void)cudf::inner_join_jit(callbacks("join_less"), {side.keys, bad_column}, side),
               std::invalid_argument);
  EXPECT_THROW((void)cudf::inner_join_jit(callbacks("join_context"), {side.keys, bad_index}, side),
               std::invalid_argument);
  EXPECT_THROW((void)cudf::inner_join_jit({.predicate = "missing"}, side, side),
               std::invalid_argument);
  EXPECT_THROW((void)cudf::inner_join_jit({}, {side.keys, bad_column}, side),
               std::invalid_argument);
}

template <typename T>
struct JitHashJoinInteger : cudf::test::BaseFixture {};
using integer_types =
  cudf::test::Types<int8_t, int16_t, int32_t, int64_t, uint8_t, uint16_t, uint32_t, uint64_t>;
TYPED_TEST_SUITE(JitHashJoinInteger, integer_types);

TYPED_TEST(JitHashJoinInteger, NativeAndDirect)
{
  using T = TypeParam;
  wrapper<T> left{{T{1}, T{2}, T{3}}}, right{{T{2}, T{1}}};
  cudf::join_input left_side{cudf::table_view{{left}}}, right_side{cudf::table_view{{right}}};
  __int128_t const bounds[]{1, 3};
  auto expected = std::vector<pair_type>{{0, 1}, {1, 0}, {2, cudf::JoinNoMatch}};
  EXPECT_EQ(host_pairs(cudf::left_join_jit({}, left_side, right_side)), expected);
  EXPECT_EQ(host_pairs(cudf::direct_left_join_jit({}, left_side, right_side, bounds)), expected);
}

TEST_F(JitHashJoinTypes, BooleanAndDecimalKeys)
{
  wrapper<bool> boolean{true, false, true};
  __int128_t const bounds[]{0, 1};
  cudf::join_input side{cudf::table_view{{boolean}}};
  EXPECT_EQ(host_pairs(cudf::inner_join_jit({}, side, side)),
            host_pairs(cudf::direct_inner_join_jit({}, side, side, bounds)));
  using numeric::scale_type;
  cudf::test::fixed_point_column_wrapper<int64_t> left{{100, 200, 100}, scale_type{-2}};
  cudf::test::fixed_point_column_wrapper<int64_t> right{{200, 300}, scale_type{-2}};
  EXPECT_EQ(
    host_pairs(cudf::left_join_jit({}, {cudf::table_view{{left}}}, {cudf::table_view{{right}}})),
    (std::vector<pair_type>{{0, cudf::JoinNoMatch}, {1, 0}, {2, cudf::JoinNoMatch}}));
  cudf::test::fixed_point_column_wrapper<int64_t> other_scale{{200, 300}, scale_type{-3}};
  EXPECT_THROW(
    (void)cudf::left_join_jit({}, {cudf::table_view{{left}}}, {cudf::table_view{{other_scale}}}),
    std::invalid_argument);
}

TEST_F(JitHashJoinTypes, ExplicitResourcesAndNondefaultStream)
{
  cudaStream_t handle;
  CUDF_CUDA_TRY(cudaStreamCreateWithFlags(&handle, cudaStreamNonBlocking));
  auto stream = cuda::stream::from_native_handle(handle);
  wrapper<int32_t> keys{1, 2, 1};
  CUDF_CUDA_TRY(cudaStreamSynchronize(cudf::get_default_stream().get()));
  cudf::test::memory_resource_test_harness harness{mr(),
                                                   cudf::test::temporary_memory_checks::POISON};
  for (int32_t backend : {0, 1, 2}) {
    auto scope = harness.fail_on_current_device_resource_use();
    cudf::join_input side{cudf::table_view{{keys}}};
    __int128_t const bounds[]{0, 2};
    auto result =
      backend == 0 ? cudf::inner_join_jit(
                       {}, side, side, cudf::null_equality::EQUAL, stream, harness.resources())
      : backend == 1
        ? cudf::direct_inner_join_jit({}, side, side, bounds, stream, harness.resources())
        : cudf::detail::block_local_join_jit(
            false, {}, side, side, bounds, stream, harness.resources());
    EXPECT_EQ(host_pairs(result, stream),
              (std::vector<pair_type>{{0, 0}, {0, 2}, {1, 1}, {2, 0}, {2, 2}}));
    harness.expect_output_allocations_live(stream);
    harness.expect_temporary_allocations_released(stream);
  }
  harness.expect_no_live_allocations(stream);
}

CUDF_TEST_PROGRAM_MAIN()
