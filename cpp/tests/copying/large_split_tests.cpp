/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <tests/copying/split_test_utils.hpp>

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/byte_literals.hpp>
#include <cudf_test/column_utilities.hpp>
#include <cudf_test/large_memory.hpp>
#include <cudf_test/testing_main.hpp>

#include <cudf/column/column_factories.hpp>
#include <cudf/contiguous_split.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/span.hpp>

#include <cuda/buffer>

#include <cstddef>
#include <cstdint>
#include <limits>

using ContiguousSplitUntypedTest = cudf::test::BaseFixture;

TEST_F(ContiguousSplitUntypedTest, VeryLargeColumnTest)
{
  using namespace cudf::test::literals;
  CUDF_TEST_REQUIRE_DEVICE_MEMORY_OR_SKIP(16_GiB);
  // tests an edge case where buf.elements * buf.element_size overflows an INT32.
  auto col = cudf::make_fixed_width_column(
    cudf::data_type{cudf::type_id::INT64}, 400 * 1024 * 1024, cudf::mask_state::UNALLOCATED);
  auto result = cudf::contiguous_split(cudf::table_view{{*col}}, {});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*col, result[0].table.column(0));
}

TEST_F(ContiguousSplitUntypedTest, VeryLargeColumnTestChunked)
{
  using namespace cudf::test::literals;
  CUDF_TEST_REQUIRE_DEVICE_MEMORY_OR_SKIP(16_GiB);
  // tests an edge case where buf.elements * buf.element_size overflows an INT32.
  auto col = cudf::make_fixed_width_column(
    cudf::data_type{cudf::type_id::INT64}, 400 * 1024 * 1024, cudf::mask_state::UNALLOCATED);
  auto result = cudf::test::do_chunked_pack(cudf::table_view{{*col}});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*col, result[0].table.column(0));
}

// See https://github.com/NVIDIA/cudf/issues/20876 for more info.
TEST_F(ContiguousSplitUntypedTest, ChunkedPackNextReturnValueOver2GB)
{
  using namespace cudf::test::literals;
  CUDF_TEST_REQUIRE_DEVICE_MEMORY_OR_SKIP(8_GiB);
  auto const mr = cudf::get_current_device_resource_ref();

  // 270M INT64 elements = 270 * 1024 * 1024 * 8 = 2,264,924,160 bytes > INT32_MAX
  constexpr cudf::size_type num_rows = 270 * 1024 * 1024;
  auto const col                     = cudf::make_fixed_width_column(
    cudf::data_type{cudf::type_id::INT64}, num_rows, cudf::mask_state::UNALLOCATED);

  auto const expected_total_size = static_cast<std::size_t>(num_rows) * sizeof(int64_t);
  EXPECT_GT(expected_total_size, static_cast<std::size_t>(std::numeric_limits<int32_t>::max()));

  auto const tv = cudf::table_view{{*col}};

  // Bounce buffer large enough to hold all data in a single next() call.
  // The bug only manifests when a single next() call returns >2GB.
  auto const bounce_size = expected_total_size + (1024 * 1024);

  auto chunked_packer = cudf::chunked_pack::create(tv, bounce_size, cudf::get_default_stream());

  EXPECT_EQ(chunked_packer->get_total_contiguous_size(), expected_total_size);
  EXPECT_TRUE(chunked_packer->has_next());

  cuda::device_buffer<std::byte> bounce_buff(
    cudf::get_default_stream(), mr, bounce_size, cuda::no_init);
  auto const bounce_span =
    cudf::device_span<uint8_t>(reinterpret_cast<uint8_t*>(bounce_buff.data()), bounce_buff.size());

  auto const bytes_copied = chunked_packer->next(bounce_span);
  EXPECT_EQ(bytes_copied, expected_total_size);
  EXPECT_FALSE(chunked_packer->has_next());
}

CUDF_TEST_PROGRAM_MAIN()
