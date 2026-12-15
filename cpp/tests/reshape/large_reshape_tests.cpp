/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/testing_main.hpp>

#include <cudf/reshape.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/span.hpp>

#include <cuda/buffer>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

TEST(TableToDeviceArrayTest, FlatSizeExceedsSizeTypeLimit)
{
  auto stream      = cudf::get_default_stream();
  auto size_limit  = static_cast<size_t>(std::numeric_limits<cudf::size_type>::max());
  auto num_rows    = size_limit * 0.6;
  auto num_cols    = 2;
  auto flat_size   = num_rows * num_cols;
  auto total_bytes = flat_size * sizeof(int8_t);

  std::vector<int8_t> data(num_rows, 1);
  auto col = cudf::test::fixed_width_column_wrapper<int8_t>(data.begin(), data.end());

  cudf::table_view input_table({col, col});

  cuda::device_buffer<std::byte> output(
    stream, cudf::get_current_device_resource_ref(), total_bytes, cuda::no_init);

  EXPECT_NO_THROW(
    cudf::table_to_array(input_table,
                         cudf::device_span<cuda::std::byte>(
                           reinterpret_cast<cuda::std::byte*>(output.data()), total_bytes),
                         stream));
}

CUDF_TEST_PROGRAM_MAIN()
