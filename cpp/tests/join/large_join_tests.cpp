/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <tests/join/streaming_hash_join_test_utils.hpp>

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/byte_literals.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/default_stream.hpp>
#include <cudf_test/large_memory.hpp>
#include <cudf_test/testing_main.hpp>

#include <cudf/filling.hpp>
#include <cudf/join/distinct_hash_join.hpp>
#include <cudf/join/filtered_join.hpp>
#include <cudf/join/streaming_hash_join.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

namespace {

using cudf::size_type;
using streaming_hash_join_test::join_match;
using streaming_hash_join_test::max_rows_at_default_load_factor;
using streaming_hash_join_test::to_sorted_host_matches;

using DistinctJoinTest      = cudf::test::BaseFixture;
using FilteredJoinTest      = cudf::test::BaseFixture;
using StreamingHashJoinTest = cudf::test::BaseFixture;

TEST_F(DistinctJoinTest, DistinctLargeExtentOverflowPrevention)
{
  using namespace cudf::test::literals;
  CUDF_TEST_REQUIRE_DEVICE_MEMORY_OR_SKIP(24_GiB);
  // Test that validates size_t extent can handle hash table sizes that would
  // overflow int32_t extent when load_factor < 1.0

  // Use a table size that when divided by low load factor would exceed INT32_MAX
  // if using int32_t extent, but should work fine with size_t extent
  constexpr cudf::size_type table_size = 10000000;  // 10M rows
  constexpr double load_factor         = 0.004;     // Hash table extent would be ~2.5B

  // Validate our test assumptions
  constexpr auto expected_hash_size = static_cast<size_t>(table_size / load_factor);
  static_assert(expected_hash_size > std::numeric_limits<cudf::size_type>::max(),
                "Hash table size should be significant");

  auto const init = cudf::numeric_scalar<cudf::size_type>{0};
  auto build_col  = cudf::sequence(table_size, init, cudf::numeric_scalar<cudf::size_type>{1});

  auto right_table = cudf::table_view{{build_col->view()}};
  cudf::table empty_probe_table{};

  // This should succeed with size_t extent - would have failed with int32_t extent
  // in scenarios approaching the overflow boundary
  EXPECT_NO_THROW({
    auto distinct_join = cudf::distinct_hash_join(
      right_table, cudf::null_equality::EQUAL, load_factor, cudf::get_default_stream());
    auto result = distinct_join.inner_join(empty_probe_table);
  });
}

TEST_F(FilteredJoinTest, AntiSemiJoinLargeExtentOverflowPrevention)
{
  using namespace cudf::test::literals;
  CUDF_TEST_REQUIRE_DEVICE_MEMORY_OR_SKIP(24_GiB);
  // Test validates size_t extent can handle bucket storage sizes that would
  // overflow int32_t extent when compute_bucket_storage_size() uses low load factors
  constexpr cudf::size_type table_size = 10000000;  // 10M rows
  constexpr double load_factor         = 0.004;     // Hash table extent would be ~2.5B

  // Compile-time validation
  constexpr auto expected_bucket_size = static_cast<size_t>(table_size / load_factor);
  static_assert(expected_bucket_size > std::numeric_limits<cudf::size_type>::max(),
                "Bucket storage size should be significant");

  // Create test tables and validate semi join operations succeed
  auto const init = cudf::numeric_scalar<cudf::size_type>{0};
  auto right_col  = cudf::sequence(table_size, init, cudf::numeric_scalar<cudf::size_type>{1});

  auto right_table = cudf::table_view{{right_col->view()}};
  cudf::table empty_left_table{};

  // Test with load factors that would cause overflow in int32_t extent
  EXPECT_NO_THROW({
    cudf::filtered_join obj(
      right_table, cudf::null_equality::EQUAL, load_factor, cudf::get_default_stream());
    auto result = obj.semi_join(
      empty_left_table, cudf::get_default_stream(), cudf::get_current_device_resource_ref());
    result = obj.anti_join(
      empty_left_table, cudf::get_default_stream(), cudf::get_current_device_resource_ref());
  });
}

TEST_F(StreamingHashJoinTest, LargestSlotTable)
{
  using namespace cudf::test::literals;
  CUDF_TEST_REQUIRE_DEVICE_MEMORY_OR_SKIP(20_GiB);

  auto const stream = cudf::test::get_default_stream();
  std::vector<int32_t> keys(1000);
  std::iota(keys.begin(), keys.end(), 0);
  cudf::test::fixed_width_column_wrapper<int32_t> right(keys.begin(), keys.end());
  cudf::table_view const right_view{{right}};

  cudf::streaming_hash_join joiner{right_view,
                                   std::vector<size_type>{0},
                                   max_rows_at_default_load_factor,
                                   /*max_num_batches=*/1,
                                   cudf::nullable_join::NO,
                                   cudf::null_equality::EQUAL};
  joiner.insert(right_view, stream);

  auto [left_indices, right_indices] = joiner.inner_join(right_view, {}, stream);
  auto& [batch_indices, row_indices] = right_indices;
  auto const actual = to_sorted_host_matches(*left_indices, *batch_indices, *row_indices, stream);
  std::vector<join_match> expected;
  for (size_type row = 0; row < right_view.num_rows(); ++row) {
    expected.emplace_back(row, 0, row);
  }
  EXPECT_EQ(actual, expected);
}

}  // namespace

CUDF_TEST_PROGRAM_MAIN()
