/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "feather_test_utils.hpp"

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/default_stream.hpp>
#include <cudf_test/testing_main.hpp>

#include <cudf/io/feather.hpp>
#include <cudf/table/table.hpp>

struct FeatherStreamTest : cudf::test::BaseFixture {};

TEST_F(FeatherStreamTest, Read)
{
  auto const input   = cudf::test::feather::make_boolean_file();
  auto const options = cudf::io::feather_reader_options::builder(
                         cudf::io::source_info(cudf::host_span<uint8_t const>{input}))
                         .build();
  auto const result = cudf::io::read_feather(options, cudf::test::get_default_stream());
  EXPECT_EQ(result.tbl->num_rows(), 40);
}

CUDF_TEST_PROGRAM_MAIN()
