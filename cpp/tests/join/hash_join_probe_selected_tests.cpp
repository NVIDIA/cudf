/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/cudf_gtest.hpp>
#include <cudf_test/table_utilities.hpp>

#include <cudf/detail/utilities/cuda_memcpy.hpp>
#include <cudf/join/hash_join.hpp>
#include <cudf/join/join.hpp>
#include <cudf/selection.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <rmm/cuda_stream.hpp>
#include <rmm/device_uvector.hpp>

#include <cuda/buffer>
#include <cuda/stream_ref>

#include <algorithm>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

// Every test maps to a row of the DESIGN §6 correctness matrix; the row is named in a
// trailing comment on each TEST_F.

// A real stream, not the default: the CUDA 13 batched-memcpy path rejects the
// legacy and per-thread default streams (driver error on cudaMemcpyBatchAsync),
// and gather_bitmask's pageable H2D runs through whichever stream we pass.
static rmm::cuda_stream test_stream_value{};
auto const test_stream = cuda::stream_ref{test_stream_value.value()};

namespace {

using maybe_index = std::optional<cudf::size_type>;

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

std::vector<cudf::size_type> to_host(cuda::device_buffer<cudf::size_type> const& dev)
{
  auto host = std::vector<cudf::size_type>(dev.size());
  if (not host.empty()) {
    cudf::detail::cuda_memcpy_async<cudf::size_type>(
      cudf::host_span<cudf::size_type>{host},
      cudf::device_span<cudf::size_type const>{dev.data(), dev.size()},
      test_stream);
    cudf::detail::sync_stream(test_stream);
  }
  return host;
}

// Explicit selection from host data; `absent_rows` indexes the rows whose presence bit is
// clear (their map values are placeholders).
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

// Compares probe_selected against the stock inner_join oracle on the full left keys: every
// stock pair whose left row is a present selection position must appear in the probe output,
// with the left index kept in source-row space and pairs duplicated once per selecting
// position (multiplicity preserved). Both sides are compared as sorted host pair lists, so
// join output order is irrelevant and no intermediate gather is involved.
void expect_probe_equals_oracle(cudf::hash_join const& joiner,
                                cudf::table_view const& left_keys,
                                cudf::table_view const& right_keys,
                                std::unique_ptr<cudf::selection> const& selection,
                                std::vector<maybe_index> const& selection_rows,
                                cudf::null_equality compare_nulls)
{
  auto [full_l, full_r] = cudf::inner_join(left_keys, right_keys, compare_nulls, test_stream);
  auto stock_l          = to_host(*full_l);
  auto stock_r          = to_host(*full_r);
  ASSERT_EQ(stock_l.size(), stock_r.size());

  std::map<cudf::size_type, std::vector<cudf::size_type>> positions_by_source;
  for (std::size_t p = 0; p < selection_rows.size(); ++p) {
    if (selection_rows[p].has_value()) {
      positions_by_source[*selection_rows[p]].push_back(static_cast<cudf::size_type>(p));
    }
  }

  std::vector<std::pair<cudf::size_type, cudf::size_type>> expected;
  for (std::size_t i = 0; i < stock_l.size(); ++i) {
    auto const positions = positions_by_source.find(stock_l[i]);
    if (positions != positions_by_source.end()) {
      for (std::size_t rep = 0; rep < positions->second.size(); ++rep) {
        expected.emplace_back(stock_l[i], stock_r[i]);
      }
    }
  }
  std::sort(expected.begin(), expected.end());

  auto result  = joiner.probe_selected(left_keys, selection->view(), test_stream);
  auto probe_l = to_host(*result.first);
  auto probe_r = to_host(*result.second);
  ASSERT_EQ(probe_l.size(), probe_r.size());
  ASSERT_EQ(probe_l.size(), expected.size());

  std::vector<std::pair<cudf::size_type, cudf::size_type>> actual;
  actual.reserve(probe_l.size());
  for (std::size_t i = 0; i < probe_l.size(); ++i) {
    actual.emplace_back(probe_l[i], probe_r[i]);
  }
  std::sort(actual.begin(), actual.end());
  EXPECT_EQ(actual, expected);
}

class ProbeSelectedTest : public cudf::test::BaseFixture {};

TEST_F(ProbeSelectedTest, IdentityEncodingAllHits)  // §6: encodings (IDENTITY) × all-hit rows
{
  auto const stream = test_stream;
  cudf::test::fixed_width_column_wrapper<int32_t> left_col{{3, 1, 4, 1, 5}};
  cudf::test::fixed_width_column_wrapper<int32_t> right_col{{1, 5, 7}};
  auto const left_keys  = cudf::table_view{{left_col}};
  auto const right_keys = cudf::table_view{{right_col}};

  auto joiner    = cudf::hash_join(right_keys, cudf::null_equality::EQUAL, stream);
  auto selection = std::make_unique<cudf::selection>(left_keys.num_rows());

  auto result = joiner.probe_selected(left_keys, selection->view(), stream);
  EXPECT_EQ(result.first->size(), std::size_t{3});
  EXPECT_EQ(to_host(*result.first), (std::vector<cudf::size_type>{1, 3, 4}));
  EXPECT_EQ(to_host(*result.second), (std::vector<cudf::size_type>{0, 0, 1}));

  expect_probe_equals_oracle(joiner,
                             left_keys,
                             right_keys,
                             selection,
                             {{0}, {1}, {2}, {3}, {4}},
                             cudf::null_equality::EQUAL);
}

TEST_F(ProbeSelectedTest, ExplicitEncodingSubsetHits)  // §6: encodings (EXPLICIT); source-row space
{
  auto const stream = test_stream;
  cudf::test::fixed_width_column_wrapper<int32_t> left_col{{3, 1, 4, 1, 5}};
  cudf::test::fixed_width_column_wrapper<int32_t> right_col{{1, 5, 7}};
  auto const left_keys  = cudf::table_view{{left_col}};
  auto const right_keys = cudf::table_view{{right_col}};

  auto joiner    = cudf::hash_join(right_keys, cudf::null_equality::EQUAL, stream);
  auto selection = explicit_selection({4, 0, 2});

  auto result = joiner.probe_selected(left_keys, selection->view(), stream);
  // The single hit is source row 4 (key 5); a selection-position output would be {0}.
  EXPECT_EQ(result.first->size(), std::size_t{1});
  EXPECT_EQ(to_host(*result.first), (std::vector<cudf::size_type>{4}));
  EXPECT_EQ(to_host(*result.second), (std::vector<cudf::size_type>{1}));

  expect_probe_equals_oracle(
    joiner, left_keys, right_keys, selection, {{4}, {0}, {2}}, cudf::null_equality::EQUAL);
}

TEST_F(ProbeSelectedTest, StridedEncodingSubsetHits)  // §6: encodings (STRIDED)
{
  auto const stream = test_stream;
  cudf::test::fixed_width_column_wrapper<int32_t> left_col{{3, 1, 4, 1, 5}};
  cudf::test::fixed_width_column_wrapper<int32_t> right_col{{1, 5, 7}};
  auto const left_keys  = cudf::table_view{{left_col}};
  auto const right_keys = cudf::table_view{{right_col}};

  auto joiner    = cudf::hash_join(right_keys, cudf::null_equality::EQUAL, stream);
  auto selection = std::make_unique<cudf::selection>(1, 2, 2);

  auto result = joiner.probe_selected(left_keys, selection->view(), stream);
  // Source rows 1 and 3 (key 1) each match build row 0.
  EXPECT_EQ(result.first->size(), std::size_t{2});
  EXPECT_EQ(to_host(*result.first), (std::vector<cudf::size_type>{1, 3}));
  EXPECT_EQ(to_host(*result.second), (std::vector<cudf::size_type>{0, 0}));

  expect_probe_equals_oracle(
    joiner, left_keys, right_keys, selection, {{1}, {3}}, cudf::null_equality::EQUAL);
}

TEST_F(ProbeSelectedTest, SlicedSourceProbe)  // §6: sliced probe maps
{
  auto const stream = test_stream;
  cudf::test::fixed_width_column_wrapper<int32_t> source_col{{10, 11, 12, 13, 14, 15}};
  auto const source      = cudf::table_view{{source_col}};
  auto const sliced      = cudf::slice(source.column(0), {2, 5})[0];
  auto const sliced_keys = cudf::table_view{{sliced}};
  cudf::test::fixed_width_column_wrapper<int32_t> right_col{{13, 99}};
  auto const right_keys = cudf::table_view{{right_col}};

  auto joiner    = cudf::hash_join(right_keys, cudf::null_equality::EQUAL, stream);
  auto selection = explicit_selection({1, 0, 2});

  auto result = joiner.probe_selected(sliced_keys, selection->view(), stream);
  // Key 13 is source row 1 of the slice; index space is slice-relative source rows.
  EXPECT_EQ(result.first->size(), std::size_t{1});
  EXPECT_EQ(to_host(*result.first), (std::vector<cudf::size_type>{1}));
  EXPECT_EQ(to_host(*result.second), (std::vector<cudf::size_type>{0}));

  expect_probe_equals_oracle(
    joiner, sliced_keys, right_keys, selection, {{1}, {0}, {2}}, cudf::null_equality::EQUAL);
}

TEST_F(ProbeSelectedTest, AbsentRowsNeverEmitted)  // §6: absent rows, would-match rows dropped
{
  auto const stream = test_stream;
  cudf::test::fixed_width_column_wrapper<int32_t> left_col{{3, 1, 4, 1, 5}};
  cudf::test::fixed_width_column_wrapper<int32_t> right_col{{1, 5, 7}};
  auto const left_keys  = cudf::table_view{{left_col}};
  auto const right_keys = cudf::table_view{{right_col}};

  auto joiner = cudf::hash_join(right_keys, cudf::null_equality::EQUAL, stream);
  // Source rows 1 and 3 (key 1) would match, but their presence bits are clear.
  auto selection = explicit_selection({0, 1, 2, 3, 4}, {1, 3});

  auto result = joiner.probe_selected(left_keys, selection->view(), stream);
  EXPECT_EQ(result.first->size(), std::size_t{1});
  EXPECT_EQ(to_host(*result.first), (std::vector<cudf::size_type>{4}));

  expect_probe_equals_oracle(joiner,
                             left_keys,
                             right_keys,
                             selection,
                             {{0}, std::nullopt, {2}, std::nullopt, {4}},
                             cudf::null_equality::EQUAL);
}

TEST_F(ProbeSelectedTest, AllAbsentSelection)  // §6: all-absent selection
{
  auto const stream = test_stream;
  cudf::test::fixed_width_column_wrapper<int32_t> left_col{{3, 1, 4}};
  cudf::test::fixed_width_column_wrapper<int32_t> right_col{{1, 5, 7}};
  auto const left_keys  = cudf::table_view{{left_col}};
  auto const right_keys = cudf::table_view{{right_col}};

  auto joiner    = cudf::hash_join(right_keys, cudf::null_equality::EQUAL, stream);
  auto selection = explicit_selection({0, 1, 2}, {0, 1, 2});

  auto result = joiner.probe_selected(left_keys, selection->view(), stream);
  EXPECT_EQ(result.first->size(), std::size_t{0});
  EXPECT_EQ(result.second->size(), std::size_t{0});

  expect_probe_equals_oracle(joiner,
                             left_keys,
                             right_keys,
                             selection,
                             {std::nullopt, std::nullopt, std::nullopt},
                             cudf::null_equality::EQUAL);
}

TEST_F(ProbeSelectedTest, ZeroMatchSelection)  // §6: zero-match selection
{
  auto const stream = test_stream;
  cudf::test::fixed_width_column_wrapper<int32_t> left_col{{3, 1, 4}};
  cudf::test::fixed_width_column_wrapper<int32_t> right_col{{7, 8}};
  auto const left_keys  = cudf::table_view{{left_col}};
  auto const right_keys = cudf::table_view{{right_col}};

  auto joiner    = cudf::hash_join(right_keys, cudf::null_equality::EQUAL, stream);
  auto selection = explicit_selection({0, 1, 2});

  auto result = joiner.probe_selected(left_keys, selection->view(), stream);
  EXPECT_EQ(result.first->size(), std::size_t{0});
  EXPECT_EQ(result.second->size(), std::size_t{0});

  expect_probe_equals_oracle(
    joiner, left_keys, right_keys, selection, {{0}, {1}, {2}}, cudf::null_equality::EQUAL);
}

TEST_F(ProbeSelectedTest, EmptyProbeSelection)  // §6: empty probe selection
{
  auto const stream = test_stream;
  cudf::test::fixed_width_column_wrapper<int32_t> left_col{{3, 1, 4}};
  cudf::test::fixed_width_column_wrapper<int32_t> right_col{{1, 5, 7}};
  auto const left_keys  = cudf::table_view{{left_col}};
  auto const right_keys = cudf::table_view{{right_col}};

  auto joiner    = cudf::hash_join(right_keys, cudf::null_equality::EQUAL, stream);
  auto selection = explicit_selection({});

  auto result = joiner.probe_selected(left_keys, selection->view(), stream);
  EXPECT_EQ(result.first->size(), std::size_t{0});
  EXPECT_EQ(result.second->size(), std::size_t{0});

  expect_probe_equals_oracle(
    joiner, left_keys, right_keys, selection, {}, cudf::null_equality::EQUAL);
}

TEST_F(ProbeSelectedTest, EmptyBuildSide)  // §6: empty build side
{
  auto const stream = test_stream;
  cudf::test::fixed_width_column_wrapper<int32_t> left_col{{3, 1, 4}};
  cudf::test::fixed_width_column_wrapper<int32_t> right_col{};
  auto const left_keys  = cudf::table_view{{left_col}};
  auto const right_keys = cudf::table_view{{right_col}};

  auto joiner    = cudf::hash_join(right_keys, cudf::null_equality::EQUAL, stream);
  auto selection = explicit_selection({2, 0});

  auto result = joiner.probe_selected(left_keys, selection->view(), stream);
  EXPECT_EQ(result.first->size(), std::size_t{0});
  EXPECT_EQ(result.second->size(), std::size_t{0});

  expect_probe_equals_oracle(
    joiner, left_keys, right_keys, selection, {{2}, {0}}, cudf::null_equality::EQUAL);
}

TEST_F(ProbeSelectedTest,
       DuplicateSelectionRowsAndBuildKeys)  // §6: duplicate matches, multiplicity
{
  auto const stream = test_stream;
  cudf::test::fixed_width_column_wrapper<int32_t> left_col{{7, 7, 2}};
  cudf::test::fixed_width_column_wrapper<int32_t> right_col{{2, 2, 9}};
  auto const left_keys  = cudf::table_view{{left_col}};
  auto const right_keys = cudf::table_view{{right_col}};

  auto joiner    = cudf::hash_join(right_keys, cudf::null_equality::EQUAL, stream);
  auto selection = explicit_selection({2, 0, 2});

  auto result = joiner.probe_selected(left_keys, selection->view(), stream);
  // Source row 2 appears twice in the selection and matches both build duplicates: multiplicity
  // is preserved, never de-duplicated. Build-row order within a group is unspecified, so the
  // right indices are compared sorted.
  EXPECT_EQ(result.first->size(), std::size_t{4});
  EXPECT_EQ(to_host(*result.first), (std::vector<cudf::size_type>{2, 2, 2, 2}));
  auto right_indices = to_host(*result.second);
  std::sort(right_indices.begin(), right_indices.end());
  EXPECT_EQ(right_indices, (std::vector<cudf::size_type>{0, 0, 1, 1}));

  expect_probe_equals_oracle(
    joiner, left_keys, right_keys, selection, {{2}, {0}, {2}}, cudf::null_equality::EQUAL);
}

TEST_F(ProbeSelectedTest, SequentialProbesOnOneHandle)  // §6: build-once/probe-many
{
  auto const stream = test_stream;
  cudf::test::fixed_width_column_wrapper<int32_t> left_col{{3, 1, 4, 1, 5}};
  cudf::test::fixed_width_column_wrapper<int32_t> right_col{{1, 5, 7}};
  auto const left_keys  = cudf::table_view{{left_col}};
  auto const right_keys = cudf::table_view{{right_col}};

  auto joiner = cudf::hash_join(right_keys, cudf::null_equality::EQUAL, stream);

  auto identity = std::make_unique<cudf::selection>(left_keys.num_rows());
  EXPECT_EQ(joiner.probe_selected(left_keys, identity->view(), stream).first->size(),
            std::size_t{3});

  auto reordered = explicit_selection({4, 0, 2});
  EXPECT_EQ(joiner.probe_selected(left_keys, reordered->view(), stream).first->size(),
            std::size_t{1});

  auto strided = std::make_unique<cudf::selection>(1, 2, 2);
  EXPECT_EQ(joiner.probe_selected(left_keys, strided->view(), stream).first->size(),
            std::size_t{2});
}

TEST_F(ProbeSelectedTest, StructAndNullKeysEqual)  // §6: nested keys, null == null matches
{
  auto const stream = test_stream;
  auto left_a =
    cudf::test::fixed_width_column_wrapper<int32_t>{{1, 1, 2}, {true, false, true}, test_stream};
  auto left_b =
    cudf::test::strings_column_wrapper{{"x", "x", "y"}, {true, false, true}, test_stream};
  auto left_struct     = cudf::test::structs_column_wrapper{{left_a, left_b}, {}, test_stream};
  auto const left_keys = cudf::table_view{{left_struct}};

  auto right_a =
    cudf::test::fixed_width_column_wrapper<int32_t>{{1, 1}, {true, false}, test_stream};
  auto right_b      = cudf::test::strings_column_wrapper{{"x", "x"}, {true, false}, test_stream};
  auto right_struct = cudf::test::structs_column_wrapper{{right_a, right_b}, {}, test_stream};
  auto const right_keys = cudf::table_view{{right_struct}};

  auto joiner =
    cudf::hash_join(right_keys, cudf::nullable_join::YES, cudf::null_equality::EQUAL, 0.5, stream);
  auto selection = std::make_unique<cudf::selection>(left_keys.num_rows());

  auto result = joiner.probe_selected(left_keys, selection->view(), stream);
  EXPECT_EQ(result.first->size(), std::size_t{2});

  expect_probe_equals_oracle(
    joiner, left_keys, right_keys, selection, {{0}, {1}, {2}}, cudf::null_equality::EQUAL);
}

TEST_F(ProbeSelectedTest, NullKeysUnequalMatchNothing)  // §6: null keys under UNEQUAL
{
  auto const stream = test_stream;
  auto left_a =
    cudf::test::fixed_width_column_wrapper<int32_t>{{1, 1, 2}, {true, false, true}, test_stream};
  auto left_b =
    cudf::test::strings_column_wrapper{{"x", "x", "y"}, {true, false, true}, test_stream};
  auto left_struct     = cudf::test::structs_column_wrapper{{left_a, left_b}, {}, test_stream};
  auto const left_keys = cudf::table_view{{left_struct}};

  auto right_a =
    cudf::test::fixed_width_column_wrapper<int32_t>{{1, 1}, {true, false}, test_stream};
  auto right_b      = cudf::test::strings_column_wrapper{{"x", "x"}, {true, false}, test_stream};
  auto right_struct = cudf::test::structs_column_wrapper{{right_a, right_b}, {}, test_stream};
  auto const right_keys = cudf::table_view{{right_struct}};

  auto joiner = cudf::hash_join(
    right_keys, cudf::nullable_join::YES, cudf::null_equality::UNEQUAL, 0.5, stream);
  auto selection = std::make_unique<cudf::selection>(left_keys.num_rows());

  auto result = joiner.probe_selected(left_keys, selection->view(), stream);
  EXPECT_EQ(result.first->size(), std::size_t{1});

  expect_probe_equals_oracle(
    joiner, left_keys, right_keys, selection, {{0}, {1}, {2}}, cudf::null_equality::UNEQUAL);
}

TEST_F(ProbeSelectedTest, OutOfBoundsPresentRowsMatchNothing)  // §6: OOB resolved rows absent
{
  auto const stream = test_stream;
  cudf::test::fixed_width_column_wrapper<int32_t> left_col{{3, 1}};
  cudf::test::fixed_width_column_wrapper<int32_t> right_col{{1, 5}};
  auto const left_keys  = cudf::table_view{{left_col}};
  auto const right_keys = cudf::table_view{{right_col}};

  auto joiner = cudf::hash_join(
    right_keys, cudf::nullable_join::YES, cudf::null_equality::UNEQUAL, 0.5, stream);
  // Position 0 resolves out of bounds (and would index valid_rows OOB under UNEQUAL) and must
  // be absent; position 1 resolves to source row 1 (key 1) and matches build row 0.
  auto selection = explicit_selection({9, 1});

  auto result = joiner.probe_selected(left_keys, selection->view(), stream);
  EXPECT_EQ(result.first->size(), std::size_t{1});
  EXPECT_EQ(to_host(*result.first), (std::vector<cudf::size_type>{1}));
  EXPECT_EQ(to_host(*result.second), (std::vector<cudf::size_type>{0}));

  expect_probe_equals_oracle(
    joiner, left_keys, right_keys, selection, {std::nullopt, {1}}, cudf::null_equality::UNEQUAL);
}

TEST_F(ProbeSelectedTest, MismatchedKeyColumnsThrow)  // §6: probe validation contract
{
  auto const stream = test_stream;
  cudf::test::fixed_width_column_wrapper<int32_t> left_a{{3, 1, 4}};
  cudf::test::fixed_width_column_wrapper<int32_t> left_b{{30, 10, 40}};
  auto const left_keys = cudf::table_view{{left_a, left_b}};
  cudf::test::fixed_width_column_wrapper<int32_t> right_col{{1, 5, 7}};
  auto const right_keys = cudf::table_view{{right_col}};

  auto joiner    = cudf::hash_join(right_keys, cudf::null_equality::EQUAL, stream);
  auto selection = explicit_selection({0, 1, 2});

  EXPECT_THROW(static_cast<void>(joiner.probe_selected(left_keys, selection->view(), stream)),
               std::invalid_argument);
}

TEST_F(ProbeSelectedTest, MultiAxisSelectionThrows)  // §6: single-axis contract
{
  auto const stream = test_stream;
  cudf::test::fixed_width_column_wrapper<int32_t> left_col{{3, 1, 4}};
  auto const left_keys = cudf::table_view{{left_col}};
  cudf::test::fixed_width_column_wrapper<int32_t> right_col{{1, 5, 7}};
  auto const right_keys = cudf::table_view{{right_col}};

  auto joiner = cudf::hash_join(right_keys, cudf::null_equality::EQUAL, stream);

  auto map  = to_device(std::vector<cudf::size_type>{0, 1});
  auto axes = std::vector<cudf::row_map_view>{
    {cudf::row_map_kind::EXPLICIT,
     0,
     1,
     cudf::device_span<cudf::size_type const>{map.data(), map.size()},
     {},
     false},
    {cudf::row_map_kind::EXPLICIT,
     0,
     1,
     cudf::device_span<cudf::size_type const>{map.data(), map.size()},
     {},
     false}};
  auto const multi =
    cudf::selection_view{2, std::span<cudf::row_map_view const>{axes.data(), axes.size()}, {}};

  EXPECT_THROW(static_cast<void>(joiner.probe_selected(left_keys, multi, stream)),
               cudf::logic_error);
}

}  // namespace
