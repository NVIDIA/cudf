/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/cudf_gtest.hpp>
#include <cudf_test/table_utilities.hpp>

#include <cudf/detail/utilities/cuda.hpp>
#include <cudf/detail/utilities/cuda_memcpy.hpp>
#include <cudf/selection.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <rmm/cuda_stream.hpp>
#include <rmm/device_uvector.hpp>

#include <cuda/buffer>
#include <cuda/stream_ref>

#include <algorithm>
#include <cstdint>
#include <numeric>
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

class ComposeTest : public cudf::test::BaseFixture {};

TEST_F(ComposeTest, ComposeIdentityBothLevels)  // §6: compose (identity chains)
{
  cudf::test::fixed_width_column_wrapper<int32_t> col{{4, 5, 6}};
  auto const src = cudf::table_view{{col}};

  auto level1   = std::make_unique<cudf::selection>(3);
  auto level2   = std::make_unique<cudf::selection>(3);
  auto composed = cudf::compose(level2->view(), level1->view(), test_stream);
  ASSERT_EQ(composed->size(), 3);

  auto selected = make_selected(src, std::move(composed));
  auto result   = cudf::gather(selected.view(), test_stream);

  cudf::test::fixed_width_column_wrapper<int32_t> expected{{4, 5, 6}};
  auto const expected_table = cudf::table_view{{expected}};
  CUDF_TEST_EXPECT_TABLES_EQUAL(result->view(), expected_table);
}

TEST_F(ComposeTest, ComposeResolvesThroughBothMaps)  // §6: compose (explicit chains)
{
  cudf::test::fixed_width_column_wrapper<int32_t> col{{0, 10, 20}};
  auto const src = cudf::table_view{{col}};

  auto level1   = explicit_selection({2, 0, 1});
  auto level2   = explicit_selection({1, 0, 2});
  auto composed = cudf::compose(level2->view(), level1->view(), test_stream);
  ASSERT_EQ(composed->size(), 3);
  EXPECT_EQ(to_host<cudf::size_type>(composed->view().maps[0].map),
            (std::vector<cudf::size_type>{0, 2, 1}));

  auto selected = make_selected(src, std::move(composed));
  auto result   = cudf::gather(selected.view(), test_stream);

  cudf::test::fixed_width_column_wrapper<int32_t> expected{{0, 20, 10}};
  auto const expected_table = cudf::table_view{{expected}};
  CUDF_TEST_EXPECT_TABLES_EQUAL(result->view(), expected_table);
}

TEST_F(ComposeTest, ComposeStridedAndExplicitMix)  // §6: encodings through compose
{
  cudf::test::fixed_width_column_wrapper<int32_t> col{{0, 1, 2, 3, 4, 5}};
  auto const src = cudf::table_view{{col}};

  auto level1   = std::make_unique<cudf::selection>(1, 2, 3);  // rows 1, 3, 5
  auto level2   = explicit_selection({2, 0});
  auto composed = cudf::compose(level2->view(), level1->view(), test_stream);
  ASSERT_EQ(composed->size(), 2);
  EXPECT_EQ(to_host<cudf::size_type>(composed->view().maps[0].map),
            (std::vector<cudf::size_type>{5, 1}));

  auto selected = make_selected(src, std::move(composed));
  auto result   = cudf::gather(selected.view(), test_stream);

  cudf::test::fixed_width_column_wrapper<int32_t> expected{{5, 1}};
  auto const expected_table = cudf::table_view{{expected}};
  CUDF_TEST_EXPECT_TABLES_EQUAL(result->view(), expected_table);
}

TEST_F(ComposeTest,
       ComposeConjoinsAbsenceFromBothLevels)  // §6: ancestry guards conjoined
{
  cudf::test::fixed_width_column_wrapper<int32_t> col{{7, 8, 9}};
  auto const src = cudf::table_view{{col}};

  auto level1   = explicit_selection({0, 0, 2}, {1});  // level1 row 1 absent
  auto level2   = explicit_selection({0, 1, 2}, {2});  // level2 row 2 absent
  auto composed = cudf::compose(level2->view(), level1->view(), test_stream);
  ASSERT_EQ(composed->size(), 3);

  // Present only where BOTH levels are present: bit pattern 0b001.
  auto const bits = to_host<cudf::bitmask_type>(composed->view().maps[0].presence);
  ASSERT_EQ(bits.size(), 1u);
  EXPECT_EQ(bits[0] & 0x7u, 0x1u);

  auto selected = make_selected(src, std::move(composed));
  auto result   = cudf::gather(selected.view(), test_stream);

  cudf::test::fixed_width_column_wrapper<int32_t> expected{{7, 0, 0}, {1, 0, 0}};
  auto const expected_table = cudf::table_view{{expected}};
  CUDF_TEST_EXPECT_TABLES_EQUAL(result->view(), expected_table);
}

TEST_F(ComposeTest,
       ComposeDepthThreeFlattensToSourceSpace)  // §6: compose depth 3 (flatten)
{
  cudf::test::fixed_width_column_wrapper<int32_t> col{{0, 10, 20, 30, 40, 50}};
  auto const src = cudf::table_view{{col}};

  auto level1       = explicit_selection({1, 3});
  auto level2       = explicit_selection({1, 0});
  auto level3       = explicit_selection({0, 1});
  auto composed_12  = cudf::compose(level3->view(), level2->view(), test_stream);
  auto composed_123 = cudf::compose(composed_12->view(), level1->view(), test_stream);
  ASSERT_EQ(composed_123->size(), 2);
  EXPECT_EQ(to_host<cudf::size_type>(composed_123->view().maps[0].map),
            (std::vector<cudf::size_type>{3, 1}));

  auto selected = make_selected(src, std::move(composed_123));
  auto result   = cudf::gather(selected.view(), test_stream);

  // Stock path: two materializations then a third gather over the same indices.
  cudf::test::fixed_width_column_wrapper<int32_t> expected{{30, 10}};
  auto const expected_table = cudf::table_view{{expected}};
  CUDF_TEST_EXPECT_TABLES_EQUAL(result->view(), expected_table);
}

TEST_F(ComposeTest,
       ComposePositionEqualityAcrossComposedLevels)  // §6: position (posexplode) equality
{
  cudf::test::fixed_width_column_wrapper<int32_t> col{{0, 1, 2, 3}};
  auto const src = cudf::table_view{{col}};

  auto level1  = std::make_unique<cudf::selection>(4);
  auto offsets = to_device<cudf::size_type>({0, 2, 2, 3, 3});
  auto level2 =
    cudf::select_ranges(level1->view(),
                        cudf::device_span<cudf::size_type const>{offsets.data(), offsets.size()},
                        test_stream);
  ASSERT_EQ(level2->size(), 3);

  auto composed = cudf::compose(level2->view(), level1->view(), test_stream);
  ASSERT_EQ(composed->size(), 3);

  // Run structure follows the outer level (including its trailing empty run); per-run
  // positions j - segments[run] must equal the stock posexplode positions [0, 1, 0].
  auto const segments = to_host<cudf::size_type>(composed->view().segments);
  EXPECT_EQ(segments, (std::vector<cudf::size_type>{0, 2, 2, 3, 3}));
  auto positions = std::vector<cudf::size_type>{};
  for (cudf::size_type j = 0; j < composed->size(); ++j) {
    auto const run = static_cast<cudf::size_type>(
                       std::upper_bound(segments.begin(), segments.end(), j) - segments.begin()) -
                     1;
    positions.push_back(j - segments[run]);
  }
  EXPECT_EQ(positions, (std::vector<cudf::size_type>{0, 1, 0}));

  auto selected = make_selected(src, std::move(composed));
  auto result   = cudf::gather(selected.view(), test_stream);

  cudf::test::fixed_width_column_wrapper<int32_t> expected{{0, 1, 2}};
  auto const expected_table = cudf::table_view{{expected}};
  CUDF_TEST_EXPECT_TABLES_EQUAL(result->view(), expected_table);
}

TEST_F(ComposeTest, ComposeChunkBoundariesInsideLongRun)  // §6: chunk-splitting in long runs
{
  // One 3'000-row run whose absence bits sit on bit/word boundaries (31, 32, 63, 64);
  // the compose kernel spans many 128-thread blocks.
  constexpr cudf::size_type k_rows = 3000;
  auto host_map                    = std::vector<cudf::size_type>(k_rows);
  std::iota(host_map.begin(), host_map.end(), 0);
  auto level1 = std::make_unique<cudf::selection>(k_rows);
  auto level2 = explicit_selection(host_map, {31, 32, 63, 64});

  auto composed = cudf::compose(level2->view(), level1->view(), test_stream);
  ASSERT_EQ(composed->size(), k_rows);

  auto const bits = to_host<cudf::bitmask_type>(composed->view().maps[0].presence);
  ASSERT_EQ(bits.size(), (static_cast<size_t>(k_rows) + 31) / 32);
  EXPECT_EQ(bits[0], 0x7FFFFFFFu);  // row 31 absent, 0-30 present
  EXPECT_EQ(bits[1], 0x7FFFFFFEu);  // rows 32, 63 absent
  EXPECT_EQ(bits[2], 0xFFFFFFFEu);  // row 64 absent
  EXPECT_EQ(bits[50], 0xFFFFFFFFu);
  EXPECT_EQ(bits.back(), 0x00FFFFFFu);  // 3000 = 93*32 + 24

  // Map values are unspecified at absent rows; assert the present ones.
  auto const composed_map = to_host<cudf::size_type>(composed->view().maps[0].map);
  for (cudf::size_type j = 0; j < k_rows; ++j) {
    if (j == 31 || j == 32 || j == 63 || j == 64) { continue; }
    ASSERT_EQ(composed_map[j], j);
  }

  auto values = std::vector<int32_t>(k_rows);
  std::iota(values.begin(), values.end(), 0);
  cudf::test::fixed_width_column_wrapper<int32_t> col(values.begin(), values.end());
  auto const src = cudf::table_view{{col}};

  auto selected = make_selected(src, std::move(composed));
  auto result   = cudf::gather(selected.view(), test_stream);

  auto validity = std::vector<int32_t>(k_rows, 1);
  validity[31] = validity[32] = validity[63] = validity[64] = 0;
  cudf::test::fixed_width_column_wrapper<int32_t> expected(
    values.begin(), values.end(), validity.begin());
  auto const expected_table = cudf::table_view{{expected}};
  CUDF_TEST_EXPECT_TABLES_EQUAL(result->view(), expected_table);
}

TEST_F(ComposeTest,
       ComposeDepthFourRemainsFlattened)  // §6: composition depth <= 3 then flatten
{
  // Each compose materializes an explicit map over the innermost source space, so a
  // 4-level chain cannot accumulate depth: the result is already the flattened form.
  cudf::test::fixed_width_column_wrapper<int32_t> col{{0, 10, 20, 30}};
  auto const src = cudf::table_view{{col}};

  auto s1    = explicit_selection({3, 1});     // level1 over the source
  auto s2    = explicit_selection({1, 0, 1});  // level2 over level1's outputs
  auto s3    = explicit_selection({2, 0});     // level3 over level2's outputs
  auto s4    = explicit_selection({1, 0, 1});  // level4 over level3's outputs
  auto c43   = cudf::compose(s4->view(), s3->view(), test_stream);
  auto c432  = cudf::compose(c43->view(), s2->view(), test_stream);
  auto c4321 = cudf::compose(c432->view(), s1->view(), test_stream);
  ASSERT_EQ(c4321->size(), 3);
  EXPECT_EQ(c4321->view().maps[0].kind, cudf::row_map_kind::EXPLICIT);
  EXPECT_EQ(to_host<cudf::size_type>(c4321->view().maps[0].map),
            (std::vector<cudf::size_type>{1, 1, 1}));

  auto selected = make_selected(src, std::move(c4321));
  auto result   = cudf::gather(selected.view(), test_stream);

  // Stock oracle: materialize each level then gather, yielding the same rows.
  cudf::test::fixed_width_column_wrapper<int32_t> expected{{10, 10, 10}};
  auto const expected_table = cudf::table_view{{expected}};
  CUDF_TEST_EXPECT_TABLES_EQUAL(result->view(), expected_table);
}

TEST_F(ComposeTest, ComposeWarpBoundaryShapes)  // §6: warp/boundary shapes
{
  for (auto const num_rows : {1, 7, 31, 32, 33, 64, 65, 5000}) {
    auto values = std::vector<int32_t>(num_rows);
    std::iota(values.begin(), values.end(), 0);
    auto host_map = std::vector<cudf::size_type>(num_rows);
    for (cudf::size_type i = 0; i < num_rows; ++i) {
      host_map[i] = (i * 5 + 1) % num_rows;
    }
    cudf::test::fixed_width_column_wrapper<int32_t> col(values.begin(), values.end());
    auto const src = cudf::table_view{{col}};

    auto level1   = std::make_unique<cudf::selection>(num_rows);
    auto level2   = explicit_selection(host_map);
    auto composed = cudf::compose(level2->view(), level1->view(), test_stream);
    ASSERT_EQ(composed->size(), num_rows);

    auto selected = make_selected(src, std::move(composed));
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
