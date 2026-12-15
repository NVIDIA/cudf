/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/cudf_gtest.hpp>
#include <cudf_test/memory_resource_utilities.hpp>
#include <cudf_test/table_utilities.hpp>
#include <cudf_test/testing_main.hpp>

#include <cudf/copying.hpp>
#include <cudf/detail/utilities/cuda.hpp>
#include <cudf/detail/utilities/cuda_memcpy.hpp>
#include <cudf/selection.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <rmm/cuda_stream.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>

#include <cuda/buffer>
#include <cuda/stream_ref>

#include <vector>

// Every test maps to a row of the DESIGN §6 correctness matrix; the row is named in a
// trailing comment on each TEST_F.

// A real stream, not the default: the CUDA 13 batched-memcpy path rejects the
// legacy and per-thread default streams (driver error on cudaMemcpyBatchAsync),
// and gather_bitmask's pageable H2D runs through whichever stream we pass.
static rmm::cuda_stream test_stream_value{};
auto const test_stream = cuda::stream_ref{test_stream_value.value()};

namespace {

template <typename T>
cuda::device_buffer<T> to_device(std::vector<T> const& host)
{
  auto dev = cuda::device_buffer<T>(
    test_stream, cudf::get_current_device_resource_ref(), host.size(), cuda::no_init);
  if (not host.empty()) {
    cudf::detail::cuda_memcpy_async<T>(
      cudf::device_span<T>{dev.data(), dev.size()}, cudf::host_span<T const>{host}, test_stream);
    // The host source is a temporary here; the copy must finish before it dies.
    cudf::detail::sync_stream(test_stream);
  }
  return dev;
}

template <typename T>
std::vector<T> to_host(cudf::device_span<T const> dev)
{
  auto host = std::vector<T>(dev.size());
  if (not host.empty()) {
    cudf::detail::cuda_memcpy_async<T>(cudf::host_span<T>{host}, dev, test_stream);
    cudf::detail::sync_stream(test_stream);
  }
  return host;
}

// Explicit selection from host data; `absent_rows` indexes the rows whose presence
// bit is clear (their map values are placeholders).
std::unique_ptr<cudf::selection> explicit_selection(
  std::vector<cudf::size_type> const& host_map,
  std::vector<cudf::size_type> const& absent_rows = {})
{
  auto map = to_device(host_map);
  auto presence =
    cuda::device_buffer<cudf::bitmask_type>(test_stream, cudf::get_current_device_resource_ref());
  if (not absent_rows.empty()) {
    auto const num_rows = static_cast<cudf::size_type>(host_map.size());
    auto words = std::vector<cudf::bitmask_type>((num_rows + 31) / 32, ~cudf::bitmask_type{0});
    for (auto const row : absent_rows) {
      words[row / 32] &= ~(cudf::bitmask_type{1} << (row % 32));
    }
    presence = to_device(words);
  }
  return std::make_unique<cudf::selection>(std::move(map), std::move(presence));
}

cudf::selected_table make_selected(cudf::table_view const& source,
                                   std::unique_ptr<cudf::selection> rows)
{
  auto bindings = std::vector<cudf::column_binding>{};
  for (cudf::size_type c = 0; c < source.num_columns(); ++c) {
    bindings.push_back(cudf::column_binding{0, c});
  }
  return cudf::selected_table(
    std::vector<cudf::table_view>{source}, std::move(bindings), std::move(rows));
}

}  // namespace

class RowSelectionTest : public cudf::test::BaseFixture {};

TEST_F(RowSelectionTest, IdentityEncodingRoundTrip)  // §6: encodings (IDENTITY)
{
  cudf::test::fixed_width_column_wrapper<int32_t> col_a{{3, 1, 4, 1, 5}};
  cudf::test::fixed_width_column_wrapper<int64_t> col_b{{10, 20, 30, 40, 50}};
  auto const src = cudf::table_view{{col_a, col_b}};

  auto selected = make_selected(src, std::make_unique<cudf::selection>(src.num_rows()));
  auto result   = cudf::gather(selected.view(), test_stream);

  cudf::test::fixed_width_column_wrapper<int32_t> expected_a{{3, 1, 4, 1, 5}};
  cudf::test::fixed_width_column_wrapper<int64_t> expected_b{{10, 20, 30, 40, 50}};
  auto const expected = cudf::table_view{{expected_a, expected_b}};
  CUDF_TEST_EXPECT_TABLES_EQUAL(result->view(), expected);
}

TEST_F(RowSelectionTest, ExplicitEncodingRoundTrip)  // §6: encodings (EXPLICIT)
{
  cudf::test::fixed_width_column_wrapper<int32_t> col{{3, 1, 4}};
  auto const src = cudf::table_view{{col}};

  auto selected = make_selected(src, explicit_selection({2, 0, 1}));
  auto result   = cudf::gather(selected.view(), test_stream);

  cudf::test::fixed_width_column_wrapper<int32_t> expected{{4, 3, 1}};
  auto const expected_table = cudf::table_view{{expected}};
  CUDF_TEST_EXPECT_TABLES_EQUAL(result->view(), expected_table);
}

TEST_F(RowSelectionTest, StridedEncodingRoundTrip)  // §6: encodings (STRIDED)
{
  cudf::test::fixed_width_column_wrapper<int32_t> col{{0, 1, 2, 3, 4, 5}};
  auto const src = cudf::table_view{{col}};

  auto selected = make_selected(src, std::make_unique<cudf::selection>(1, 2, 3));
  auto result   = cudf::gather(selected.view(), test_stream);

  cudf::test::fixed_width_column_wrapper<int32_t> expected{{1, 3, 5}};
  auto const expected_table = cudf::table_view{{expected}};
  CUDF_TEST_EXPECT_TABLES_EQUAL(result->view(), expected_table);
}

TEST_F(RowSelectionTest, SlicedSourceRowsAreViewRelative)  // §6: encodings (sliced sources)
{
  cudf::test::fixed_width_column_wrapper<int32_t> col{{0, 1, 2, 3, 4, 5}};
  auto const full   = cudf::table_view{{col}};
  auto const sliced = cudf::slice(full, {2, 5}).front();

  auto selected = make_selected(sliced, explicit_selection({2, 0}));
  auto result   = cudf::gather(selected.view(), test_stream);

  cudf::test::fixed_width_column_wrapper<int32_t> expected{{4, 2}};
  auto const expected_table = cudf::table_view{{expected}};
  CUDF_TEST_EXPECT_TABLES_EQUAL(result->view(), expected_table);
}

TEST_F(RowSelectionTest,
       AbsentRowGathersAsNullNotNegativeWrap)  // §6: absence encoding + negative_index_policy
{
  // Last source row holds a sentinel value: a `-1` absence would wrap to it under
  // negative_index_policy::ALLOWED and materialize 99 instead of a null.
  cudf::test::fixed_width_column_wrapper<int32_t> col{{10, 20, 30, 40, 99}};
  auto const src = cudf::table_view{{col}};

  auto selected = make_selected(src, explicit_selection({0, 1, 2, 0, 4}, {3}));
  auto result   = cudf::gather(selected.view(), test_stream);

  cudf::test::fixed_width_column_wrapper<int32_t> expected{{10, 20, 30, 0, 99}, {1, 1, 1, 0, 1}};
  auto const expected_table = cudf::table_view{{expected}};
  CUDF_TEST_EXPECT_TABLES_EQUAL(result->view(), expected_table);
}

TEST_F(RowSelectionTest,
       NullSourceValueAndAbsentRowBothNullButDistinct)  // §6: null vs absent
{
  cudf::test::fixed_width_column_wrapper<int32_t> col{{5, 0, 7}, {1, 0, 1}};
  auto const src = cudf::table_view{{col}};

  // A present row gathering a null source value and an absent row produce the same
  // output nulls, but only the absent row records a clear presence bit.
  auto from_null_value = explicit_selection({1, 2});
  ASSERT_TRUE(from_null_value->view().maps[0].presence.empty());
  auto selected = make_selected(src, std::move(from_null_value));
  auto result   = cudf::gather(selected.view(), test_stream);

  cudf::test::fixed_width_column_wrapper<int32_t> expected{{0, 7}, {0, 1}};
  auto const expected_table = cudf::table_view{{expected}};
  CUDF_TEST_EXPECT_TABLES_EQUAL(result->view(), expected_table);

  auto absent       = explicit_selection({1, 2}, {0});
  auto absence_bits = to_host<cudf::bitmask_type>(absent->view().maps[0].presence);
  EXPECT_EQ(absence_bits, (std::vector<cudf::bitmask_type>{0xFFFFFFFEu}));
  auto selected_absent = make_selected(src, std::move(absent));
  auto result_absent   = cudf::gather(selected_absent.view(), test_stream);
  CUDF_TEST_EXPECT_TABLES_EQUAL(result_absent->view(), expected_table);
}

TEST_F(RowSelectionTest, EmptySelectionGathersEmptyTable)  // §6: empty
{
  cudf::test::fixed_width_column_wrapper<int32_t> col{{1, 2, 3}};
  auto const src = cudf::table_view{{col}};

  auto selected = make_selected(src, std::make_unique<cudf::selection>(0));
  auto result   = cudf::gather(selected.view(), test_stream);
  EXPECT_EQ(result->num_rows(), 0);
  EXPECT_EQ(result->num_columns(), 1);
}

TEST_F(RowSelectionTest,
       AllFailPredicateYieldsZeroRowsNotSyntheticNull)  // §6: OUTER semantics
{
  // Parent 0 owns child rows [0,2), parent 1 owns none; a predicate rejecting every
  // child row must compact to zero rows, never one synthetic null row.
  cudf::test::fixed_width_column_wrapper<int32_t> child_col{{11, 22}};
  auto const child_src = cudf::table_view{{child_col}};

  auto offsets = to_device<cudf::size_type>({0, 2, 2});
  auto parent  = std::make_unique<cudf::selection>(2);
  auto child =
    cudf::select_ranges(parent->view(),
                        cudf::device_span<cudf::size_type const>{offsets.data(), offsets.size()},
                        test_stream);
  ASSERT_EQ(child->size(), 2);

  cudf::test::fixed_width_column_wrapper<bool> mask{{false, false}};
  auto filtered = cudf::select_if(child->view(), mask, test_stream);
  ASSERT_EQ(filtered->size(), 0);

  auto selected = make_selected(child_src, std::move(filtered));
  auto result   = cudf::gather(selected.view(), test_stream);
  EXPECT_EQ(result->num_rows(), 0);
  EXPECT_EQ(result->num_columns(), 1);
}

TEST_F(RowSelectionTest,
       PartiallyFailingPredicatePreservesRunPositions)  // §6: OUTER semantics (positions)
{
  // Parents own child ranges {0-2}, {}, {3-4}; survivors keep source order and the
  // run structure {0,2,2,3} so per-run positions are preserved after filtering.
  cudf::test::fixed_width_column_wrapper<int32_t> child_col{{11, 22, 33, 44, 55}};
  auto const child_src = cudf::table_view{{child_col}};

  auto offsets = to_device<cudf::size_type>({0, 3, 3, 5});
  auto parent  = std::make_unique<cudf::selection>(3);
  auto child =
    cudf::select_ranges(parent->view(),
                        cudf::device_span<cudf::size_type const>{offsets.data(), offsets.size()},
                        test_stream);
  ASSERT_EQ(child->size(), 5);

  cudf::test::fixed_width_column_wrapper<bool> mask{{true, false, true, true, false}};
  auto filtered = cudf::select_if(child->view(), mask, test_stream);
  ASSERT_EQ(filtered->size(), 3);
  EXPECT_EQ(to_host<cudf::size_type>(filtered->view().maps[0].map),
            (std::vector<cudf::size_type>{0, 2, 3}));
  EXPECT_EQ(to_host<cudf::size_type>(filtered->view().segments),
            (std::vector<cudf::size_type>{0, 2, 2, 3}));

  auto selected = make_selected(child_src, std::move(filtered));
  auto result   = cudf::gather(selected.view(), test_stream);

  cudf::test::fixed_width_column_wrapper<int32_t> expected{{11, 33, 44}};
  auto const expected_table = cudf::table_view{{expected}};
  CUDF_TEST_EXPECT_TABLES_EQUAL(result->view(), expected_table);
}

TEST_F(RowSelectionTest,
       SlicedNullableMaskFiltersByOffsetBits)  // §6: select_if predicate validity offset
{
  // The mask is sliced so its validity bits live at (i + offset()); reading the buffer at
  // bare i misreads pre-slice entries and silently ignores the null inside the slice.
  cudf::test::fixed_width_column_wrapper<int32_t> col{{10, 20, 30, 40, 50}};
  auto const src = cudf::table_view{{col}};

  cudf::test::fixed_width_column_wrapper<bool> mask{
    {false, true, false, true, true, false, true, false}, {1, 1, 1, 1, 1, 1, 0, 1}};
  auto const sliced = cudf::slice(cudf::column_view{mask}, {2, 7}).front();
  ASSERT_EQ(sliced.size(), 5);
  ASSERT_NE(sliced.offset(), 0);
  ASSERT_TRUE(sliced.nullable());

  auto parent   = std::make_unique<cudf::selection>(5);
  auto filtered = cudf::select_if(parent->view(), sliced, test_stream);
  ASSERT_EQ(filtered->size(), 2);

  auto selected = make_selected(src, std::move(filtered));
  auto result   = cudf::gather(selected.view(), test_stream);

  cudf::test::fixed_width_column_wrapper<int32_t> expected{{20, 30}};
  auto const expected_table = cudf::table_view{{expected}};
  CUDF_TEST_EXPECT_TABLES_EQUAL(result->view(), expected_table);
}

TEST_F(RowSelectionTest,
       DuplicateMapEntriesPreserveMultiplicity)  // §6: repeated list elements
{
  cudf::test::fixed_width_column_wrapper<int32_t> col{{7, 8, 9}};
  auto const src = cudf::table_view{{col}};

  auto selected = make_selected(src, explicit_selection({1, 1, 0}));
  auto result   = cudf::gather(selected.view(), test_stream);

  cudf::test::fixed_width_column_wrapper<int32_t> expected{{8, 8, 7}};
  auto const expected_table = cudf::table_view{{expected}};
  CUDF_TEST_EXPECT_TABLES_EQUAL(result->view(), expected_table);
}

TEST_F(RowSelectionTest, EmptyInputYieldsEmptyOutput)  // §6: empty input
{
  auto rows     = std::make_unique<cudf::selection>(0);
  auto mask     = cudf::test::fixed_width_column_wrapper<bool>{};
  auto filtered = cudf::select_if(rows->view(), mask, test_stream);
  EXPECT_EQ(filtered->size(), 0);

  auto offsets = to_device<cudf::size_type>({0});
  auto child =
    cudf::select_ranges(rows->view(),
                        cudf::device_span<cudf::size_type const>{offsets.data(), offsets.size()},
                        test_stream);
  EXPECT_EQ(child->size(), 0);
}

TEST_F(RowSelectionTest, ZeroColumnOutputPreservesRowCount)  // §6: zero-column outputs
{
  cudf::test::fixed_width_column_wrapper<int32_t> col{{1, 2, 3}};
  auto const src = cudf::table_view{{col}};

  auto selected = cudf::selected_table(std::vector<cudf::table_view>{src},
                                       std::vector<cudf::column_binding>{},
                                       std::make_unique<cudf::selection>(3));
  auto result   = cudf::gather(selected.view(), test_stream);
  EXPECT_EQ(result->num_columns(), 0);
  EXPECT_EQ(result->num_rows(), 3);
}

TEST_F(RowSelectionTest, GatherBoundaryShapes)  // §6: warp/boundary shapes
{
  for (auto const num_rows : {7, 32, 33, 64, 65, 5000}) {
    auto values   = std::vector<int32_t>(num_rows);
    auto host_map = std::vector<cudf::size_type>(num_rows);
    for (cudf::size_type i = 0; i < num_rows; ++i) {
      values[i]   = static_cast<int32_t>(i) * 3;
      host_map[i] = (i * 7 + 3) % num_rows;
    }
    cudf::test::fixed_width_column_wrapper<int32_t> col(values.begin(), values.end());
    auto const src = cudf::table_view{{col}};

    auto selected = make_selected(src, explicit_selection(host_map));
    auto result   = cudf::gather(selected.view(), test_stream);

    auto expected_values = std::vector<int32_t>(num_rows);
    for (cudf::size_type j = 0; j < num_rows; ++j) {
      expected_values[j] = values[host_map[j]];
    }
    cudf::test::fixed_width_column_wrapper<int32_t> expected_col(expected_values.begin(),
                                                                 expected_values.end());
    auto const expected = cudf::table_view{{expected_col}};
    CUDF_TEST_EXPECT_TABLES_EQUAL(result->view(), expected);
  }
}

// Round-2 allocation pins: a zero-copy gather axis must not materialize a resolved map, so the
// temporary resource stays untouched and the output holds only the gathered column. Each pin
// also asserts the gathered values, so the pin doubles as a content check.

// Explicit axes whose presence is empty resolve to their own map span (the resolved row of
// output i is map[i], and the DONT_CHECK bounds policy already applies), so `resolve_rows`
// must not run.
TEST_F(RowSelectionTest, GatherExplicitNoPresenceSkipsResolveTemps)
{
  cudf::test::fixed_width_column_wrapper<int32_t> col{{7, 8, 9, 10, 11}};
  auto const src = cudf::table_view{{col}};
  auto resources = cudf::test::memory_resource_test_harness{};
  auto selected  = make_selected(src, explicit_selection({4, 0, 2, 4}));

  auto result = cudf::gather(selected.view(), test_stream, resources.resources());
  resources.expect_output_allocations_live(test_stream);
  EXPECT_EQ(resources.temporary_mr().get_bytes_counter().total, 0);
  resources.expect_temporary_allocations_released(test_stream);

  cudf::test::fixed_width_column_wrapper<int32_t> expected{{11, 7, 9, 11}};
  auto const expected_table = cudf::table_view{{expected}};
  CUDF_TEST_EXPECT_TABLES_EQUAL(result->view(), expected_table);
}

// An IDENTITY axis whose row count differs from the source's resolves to the counting
// sequence, so `resolve_rows` must not run either (the equal-count case is the alias path).
TEST_F(RowSelectionTest, GatherIdentitySubrangeSkipsResolveTemps)
{
  cudf::test::fixed_width_column_wrapper<int32_t> col{{1, 2, 3, 4, 5}};
  auto const src = cudf::table_view{{col}};
  auto resources = cudf::test::memory_resource_test_harness{};

  auto rows     = std::make_unique<cudf::selection>(3);
  auto selected = make_selected(src, std::move(rows));
  auto result   = cudf::gather(selected.view(), test_stream, resources.resources());
  resources.expect_output_allocations_live(test_stream);
  EXPECT_EQ(resources.temporary_mr().get_bytes_counter().total, 0);
  resources.expect_temporary_allocations_released(test_stream);

  cudf::test::fixed_width_column_wrapper<int32_t> expected{{1, 2, 3}};
  auto const expected_table = cudf::table_view{{expected}};
  CUDF_TEST_EXPECT_TABLES_EQUAL(result->view(), expected_table);
}

CUDF_TEST_PROGRAM_MAIN()
