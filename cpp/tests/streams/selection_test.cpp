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
#include <cudf/join/hash_join.hpp>
#include <cudf/selection.hpp>

#include <span>
#include <vector>

class SelectionTest : public cudf::test::BaseFixture {};

namespace {
// The single-axis fact view of a chain state: the axis the next join probes with.
cudf::selection_view fact_view(cudf::selection_view const& chain_state)
{
  return cudf::selection_view{
    chain_state.num_rows, std::span<cudf::row_map_view const>{chain_state.maps.data(), 1}, {}};
}
}  // namespace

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

TEST_F(SelectionTest, InvokesJoinChainApisOnDefaultStream)
{
  auto const stream = cudf::test::get_default_stream();

  cudf::test::fixed_width_column_wrapper<int32_t> fact_col{{1, 2, 3}};
  cudf::test::fixed_width_column_wrapper<int32_t> dim_col{{2, 9, 3}};
  auto const fact = cudf::table_view{{fact_col}};
  auto const dim  = cudf::table_view{{dim_col}};

  auto joiner    = cudf::hash_join(dim, cudf::null_equality::EQUAL, stream);
  auto selection = std::make_unique<cudf::selection>(fact.num_rows());

  auto chain = cudf::join_chain{};
  chain.advance(cudf::chain_join_type::INNER,
                joiner.probe_selected_chain(fact, selection->view(), stream),
                stream,
                cudf::get_current_device_resource_ref());
  chain.advance(cudf::chain_join_type::LEFT_OUTER,
                joiner.left_join_selected(fact, fact_view(chain.view()), stream),
                stream,
                cudf::get_current_device_resource_ref());
  // fact {1,2,3} vs dim {2,9,3}: fact rows 1,2 match once; row 0 misses and drops. The
  // INNER link reshapes the fact axis to EXPLICIT and the LEFT_OUTER keeps all 2 rows;
  // the final state is fact axis + 2 dim axes.
  EXPECT_EQ(chain.view().maps.size(), std::size_t{3});
  EXPECT_EQ(chain.view().num_rows, 2);

  auto right = joiner.right_join_selected(fact, fact_view(chain.view()), stream);
  EXPECT_GT(right.num_rows, 0);
  auto full = joiner.full_join_selected(fact, fact_view(chain.view()), stream);
  EXPECT_GT(full.num_rows, 0);
}

CUDF_TEST_PROGRAM_MAIN()
