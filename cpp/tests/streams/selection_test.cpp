/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/cudf_gtest.hpp>
#include <cudf_test/default_stream.hpp>
#include <cudf_test/testing_main.hpp>

#include <cudf/detail/utilities/vector_factories.hpp>
#include <cudf/selection.hpp>

#include <rmm/device_uvector.hpp>

#include <vector>

class SelectionTest : public cudf::test::BaseFixture {};

TEST_F(SelectionTest, InvokesPublicApisOnDefaultStream)
{
  auto const stream = cudf::test::get_default_stream();

  cudf::test::fixed_width_column_wrapper<int32_t> col_a{{1, 2, 3, 4}};
  cudf::test::fixed_width_column_wrapper<int64_t> col_b{{10, 20, 30, 40}};
  auto const src = cudf::table_view{{col_a, col_b}};

  auto map = rmm::device_uvector<cudf::size_type>(3, stream);
  EXPECT_EQ(map.size(), 3u);
  auto parent = std::make_unique<cudf::selection>(4);

  auto rows     = std::make_unique<cudf::selection>(4);
  auto mask     = cudf::test::fixed_width_column_wrapper<bool>{{true, false, true, true}};
  auto filtered = cudf::select_if(rows->view(), mask, stream);

  auto offsets = cudf::detail::make_zeroed_device_uvector_async<cudf::size_type>(
    parent->size() + 1, stream, cudf::get_current_device_resource_ref());
  auto child =
    cudf::select_ranges(parent->view(),
                        cudf::device_span<cudf::size_type const>{offsets.data(), offsets.size()},
                        stream);

  auto composed = cudf::compose(child->view(), filtered->view(), stream);

  auto bindings = std::vector<cudf::column_binding>{{0, 0}, {0, 1}};
  auto selected = cudf::selected_table(
    std::vector<cudf::table_view>{src}, std::move(bindings), std::move(composed));
  auto result = cudf::gather(selected.view(), stream);
  EXPECT_NE(result, nullptr);
}

CUDF_TEST_PROGRAM_MAIN()
