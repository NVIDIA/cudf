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
#include <set>
#include <utility>
#include <vector>

// Chain-link oracle tests: every link's output maps must equal the corresponding stock join's
// maps restricted to the selection, expressed in selection-position space per the chain
// algebra (PLAN Design §per-join-type).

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

std::vector<cudf::size_type> read_axis(cuda::device_buffer<cudf::size_type> const& dev,
                                       cudf::size_type count)
{
  auto host = std::vector<cudf::size_type>(count);
  if (count != 0) {
    cudf::detail::cuda_memcpy_async<cudf::size_type>(
      cudf::host_span<cudf::size_type>{host},
      cudf::device_span<cudf::size_type const>{dev.data(), static_cast<std::size_t>(count)},
      test_stream);
    cudf::detail::sync_stream(test_stream);
  }
  return host;
}

// Reads the axis presence words; nullptr presence means all-present.
std::vector<bool> read_presence(cuda::device_buffer<cudf::bitmask_type> const* presence,
                                cudf::size_type num_rows)
{
  if (presence == nullptr) { return std::vector<bool>(static_cast<std::size_t>(num_rows), true); }
  auto words = std::vector<cudf::bitmask_type>(presence->size());
  if (not words.empty()) {
    cudf::detail::cuda_memcpy_async<cudf::bitmask_type>(
      cudf::host_span<cudf::bitmask_type>{words},
      cudf::device_span<cudf::bitmask_type const>{presence->data(), presence->size()},
      test_stream);
    cudf::detail::sync_stream(test_stream);
  }
  auto bits = std::vector<bool>(static_cast<std::size_t>(num_rows), false);
  for (std::size_t row = 0; row < bits.size(); ++row) {
    bits[row] = (words[row / 32] >> (row % 32)) & 1;
  }
  return bits;
}

using out_rows = std::vector<std::pair<maybe_index, maybe_index>>;  // (selection pos, build row)

// Stock-join oracle for a chain link: pairs the link's (positions, right_map) rows against the
// stock join's (left, right) maps restricted to the selection, per-join-type.
out_rows oracle_inner(cudf::table_view const& left_keys,
                      cudf::table_view const& right_keys,
                      std::vector<maybe_index> const& selection_rows,
                      cudf::null_equality compare_nulls)
{
  auto [stock_l, stock_r] = cudf::inner_join(left_keys, right_keys, compare_nulls, test_stream);
  auto stock_lh           = to_host(*stock_l);
  auto stock_rh           = to_host(*stock_r);
  std::map<cudf::size_type, std::vector<cudf::size_type>> positions_by_source;
  for (std::size_t p = 0; p < selection_rows.size(); ++p) {
    if (selection_rows[p].has_value()) {
      positions_by_source[*selection_rows[p]].push_back(static_cast<cudf::size_type>(p));
    }
  }
  out_rows expected;
  for (std::size_t i = 0; i < stock_lh.size(); ++i) {
    auto const positions = positions_by_source.find(stock_lh[i]);
    if (positions != positions_by_source.end()) {
      for (auto const pos : positions->second) {
        expected.emplace_back(pos, stock_rh[i]);
      }
    }
  }
  return expected;
}

// Left-outer oracle: one output row per selection row in selection order; unmatched rows carry
// absent build rows (the SQL NULL fill at the boundary).
out_rows oracle_left(cudf::table_view const& left_keys,
                     cudf::table_view const& right_keys,
                     std::vector<maybe_index> const& selection_rows,
                     cudf::null_equality compare_nulls)
{
  auto [stock_l, stock_r] = cudf::left_join(left_keys, right_keys, compare_nulls, test_stream);
  auto stock_lh           = to_host(*stock_l);
  auto stock_rh           = to_host(*stock_r);
  std::map<cudf::size_type, std::vector<cudf::size_type>> matches_by_source;
  for (std::size_t i = 0; i < stock_lh.size(); ++i) {
    if (stock_rh[i] == cudf::JoinNoMatch) { continue; }
    matches_by_source[stock_lh[i]].push_back(stock_rh[i]);
  }
  out_rows expected;
  for (std::size_t p = 0; p < selection_rows.size(); ++p) {
    if (not selection_rows[p].has_value()) { continue; }
    auto const found = matches_by_source.find(*selection_rows[p]);
    if (found == matches_by_source.end()) {
      expected.emplace_back(p, std::nullopt);
    } else {
      for (auto const b : found->second) {
        expected.emplace_back(p, b);
      }
    }
  }
  return expected;
}

// Right-outer oracle: matched rows (one per match, in selection order), then unmatched build
// rows in build-row order with absent positions.
out_rows oracle_right(cudf::table_view const& left_keys,
                      cudf::table_view const& right_keys,
                      std::vector<maybe_index> const& selection_rows,
                      cudf::null_equality compare_nulls)
{
  auto [stock_l, stock_r] = cudf::left_join(left_keys, right_keys, compare_nulls, test_stream);
  auto stock_lh           = to_host(*stock_l);
  auto stock_rh           = to_host(*stock_r);
  std::map<cudf::size_type, std::vector<cudf::size_type>> positions_by_source;
  for (std::size_t p = 0; p < selection_rows.size(); ++p) {
    if (selection_rows[p].has_value()) {
      positions_by_source[*selection_rows[p]].push_back(static_cast<cudf::size_type>(p));
    }
  }
  out_rows expected;
  std::set<cudf::size_type> matched_build;
  for (std::size_t i = 0; i < stock_lh.size(); ++i) {
    if (stock_rh[i] == cudf::JoinNoMatch) { continue; }
    auto const positions = positions_by_source.find(stock_lh[i]);
    if (positions == positions_by_source.end()) { continue; }
    for (auto const pos : positions->second) {
      expected.emplace_back(pos, stock_rh[i]);
      matched_build.insert(stock_rh[i]);
    }
  }
  for (cudf::size_type build = 0; build < static_cast<cudf::size_type>(right_keys.num_rows());
       ++build) {
    if (matched_build.count(build) == 0) { expected.emplace_back(std::nullopt, build); }
  }
  return expected;
}

// Full-outer oracle: matched rows (one per match, in selection order), then unmatched
// selection rows, then unmatched build rows — stock full-join population order.
out_rows oracle_full(cudf::table_view const& left_keys,
                     cudf::table_view const& right_keys,
                     std::vector<maybe_index> const& selection_rows,
                     cudf::null_equality compare_nulls)
{
  auto [stock_l, stock_r] = cudf::full_join(left_keys, right_keys, compare_nulls, test_stream);
  auto stock_lh           = to_host(*stock_l);
  auto stock_rh           = to_host(*stock_r);
  std::map<cudf::size_type, std::vector<cudf::size_type>> positions_by_source;
  for (std::size_t p = 0; p < selection_rows.size(); ++p) {
    if (selection_rows[p].has_value()) {
      positions_by_source[*selection_rows[p]].push_back(static_cast<cudf::size_type>(p));
    }
  }
  // Matched population: one row per stock pair whose left row maps to a present selection
  // position; then unmatched selection rows (right absent); then unmatched build rows.
  out_rows matched;
  std::map<cudf::size_type, bool> matched_source;
  for (std::size_t i = 0; i < stock_lh.size(); ++i) {
    auto const positions = positions_by_source.find(stock_lh[i]);
    if (positions == positions_by_source.end()) { continue; }
    if (stock_rh[i] == cudf::JoinNoMatch) { continue; }
    for (auto const pos : positions->second) {
      matched.emplace_back(pos, stock_rh[i]);
    }
    matched_source[stock_lh[i]] = true;
  }
  // Stock full-join order: for each left row in scan order, its matches (or its single
  // unmatched row), then the unmatched build tail. The chain link emits per selection row,
  // so the unmatched-selection rows appear at their per-row slots.
  std::map<cudf::size_type, std::vector<cudf::size_type>> matches_by_source;
  for (std::size_t i = 0; i < stock_lh.size(); ++i) {
    if (stock_lh[i] != cudf::JoinNoMatch and stock_rh[i] != cudf::JoinNoMatch) {
      matches_by_source[stock_lh[i]].push_back(stock_rh[i]);
    }
  }
  std::set<cudf::size_type> matched_build;
  for (auto const& [src, rows] : matches_by_source) {
    for (auto const b : rows) {
      matched_build.insert(b);
    }
  }
  auto expected = out_rows{};
  for (std::size_t p = 0; p < selection_rows.size(); ++p) {
    if (not selection_rows[p].has_value()) { continue; }
    auto const found = matches_by_source.find(*selection_rows[p]);
    if (found == matches_by_source.end()) {
      expected.emplace_back(p, std::nullopt);
    } else {
      for (auto const b : found->second) {
        expected.emplace_back(p, b);
      }
    }
  }
  for (cudf::size_type build = 0; build < static_cast<cudf::size_type>(right_keys.num_rows());
       ++build) {
    if (matched_build.count(build) == 0) { expected.emplace_back(std::nullopt, build); }
  }
  return expected;
}

void expect_link_equals(cudf::selected_join_output const& result,
                        out_rows const& expected,
                        cudf::selection_view const& selection)
{
  // A null positions axis with positions_identity is the identity selection over num_rows.
  auto positions =
    result.positions != nullptr ? read_axis(*result.positions, result.num_rows) : [&] {
      std::vector<cudf::size_type> ids(result.num_rows);
      for (cudf::size_type i = 0; i < result.num_rows; ++i) {
        ids[i] = i;
      }
      return ids;
    }();
  auto right_map = read_axis(*result.right_map, result.num_rows);
  auto pos_bits  = read_presence(result.positions_presence.get(), result.num_rows);
  auto map_bits  = read_presence(result.right_map_presence.get(), result.num_rows);
  ASSERT_EQ(positions.size(), right_map.size());
  ASSERT_EQ(expected.size(), positions.size());

  // Presence bits are authoritative: a set bit means the value is meaningful and compared;
  // a clear bit means the value is unspecified (ignored here). Additionally count the set
  // bits and require them to match the expected population sizes, so a spurious presence
  // mark or an inverted mask cannot hide behind an ignored value.
  out_rows actual;
  std::size_t actual_pos_present{0};
  std::size_t actual_map_present{0};
  for (std::size_t i = 0; i < positions.size(); ++i) {
    ASSERT_TRUE(positions[i] != cudf::JoinNoMatch or not pos_bits[i])
      << "row " << i << ": sentinel positions value must carry a clear presence bit";
    ASSERT_TRUE(right_map[i] != cudf::JoinNoMatch or not map_bits[i])
      << "row " << i << ": sentinel right-map value must carry a clear presence bit";
    if (pos_bits[i]) {
      ++actual_pos_present;
      actual.emplace_back(maybe_index{positions[i]}, std::nullopt);
    } else {
      actual.emplace_back(std::nullopt, std::nullopt);
    }
    if (map_bits[i]) { ++actual_map_present; }
  }
  std::size_t expected_pos_present{0};
  std::size_t expected_map_present{0};
  for (auto const& [pos, bld] : expected) {
    if (pos.has_value()) { ++expected_pos_present; }
    if (bld.has_value()) { ++expected_map_present; }
  }
  ASSERT_EQ(actual_pos_present, expected_pos_present);
  ASSERT_EQ(actual_map_present, expected_map_present);
  // Now compare the actual values row-by-row where the expected row carries an index.
  for (std::size_t i = 0; i < expected.size(); ++i) {
    auto const [e_pos, e_bld] = expected[i];
    auto const [a_pos, a_bld] = actual[i];
    if (e_pos.has_value()) {
      ASSERT_TRUE(a_pos.has_value()) << "row " << i << ": positions absent, expected present";
      ASSERT_EQ(*a_pos, *e_pos) << "row " << i << ": positions value";
    }
  }
  // Right-map values: compare in output order only when both sides are in the same row
  // space (matched rows), by matching the expected rows' build values against the actual
  // rows whose right-map bit is set.
  std::vector<cudf::size_type> actual_builds;
  for (std::size_t i = 0; i < right_map.size(); ++i) {
    if (map_bits[i]) { actual_builds.push_back(right_map[i]); }
  }
  std::vector<cudf::size_type> expected_builds;
  for (auto const& [pos, bld] : expected) {
    if (bld.has_value()) { expected_builds.push_back(*bld); }
  }
  EXPECT_EQ(actual_builds, expected_builds);
}

// Helper shims used by the new chain-advance oracles (view-based axis reads).
std::vector<cudf::size_type> read_axis_from_view(cudf::row_map_view const& axis,
                                                 cudf::size_type num_rows)
{
  if (axis.kind == cudf::row_map_kind::IDENTITY) {
    std::vector<cudf::size_type> out(num_rows);
    for (cudf::size_type i = 0; i < num_rows; ++i) {
      out[i] = i;
    }
    return out;
  }
  auto dev = cuda::device_buffer<cudf::size_type>(
    test_stream, cudf::get_current_device_resource_ref(), axis.map.size(), cuda::no_init);
  auto host = std::vector<cudf::size_type>(axis.map.size());
  if (not host.empty()) {
    cudf::detail::cuda_memcpy_async<cudf::size_type>(
      cudf::host_span<cudf::size_type>{host},
      cudf::device_span<cudf::size_type const>{axis.map.data(), host.size()},
      test_stream);
    cudf::detail::sync_stream(test_stream);
  }
  return host;
}

std::vector<bool> read_bits_from_view(cudf::row_map_view const& axis, cudf::size_type num_rows)
{
  if (axis.presence.empty()) { return std::vector<bool>(num_rows, true); }
  auto dev = cuda::device_buffer<cudf::bitmask_type>(
    test_stream, cudf::get_current_device_resource_ref(), axis.presence.size(), cuda::no_init);
  auto words = std::vector<cudf::bitmask_type>(axis.presence.size());
  if (not words.empty()) {
    cudf::detail::cuda_memcpy_async<cudf::bitmask_type>(
      cudf::host_span<cudf::bitmask_type>{words},
      cudf::device_span<cudf::bitmask_type const>{axis.presence.data(), words.size()},
      test_stream);
    cudf::detail::sync_stream(test_stream);
  }
  auto bits = std::vector<bool>(num_rows, false);
  for (std::size_t row = 0; row < bits.size(); ++row) {
    bits[row] = (words[row / 32] >> (row % 32)) & 1;
  }
  return bits;
}

class ChainSelectedTest : public cudf::test::BaseFixture {};

// The single-axis fact view of a chain state: the axis the next join probes with.
cudf::selection_view fact_view(cudf::selection_view const& chain_state)
{
  return cudf::selection_view{
    chain_state.num_rows, std::span<cudf::row_map_view const>{chain_state.maps.data(), 1}, {}};
}

TEST_F(ChainSelectedTest, EmptySelectionAllLinks)
{
  auto const stream = test_stream;
  cudf::test::fixed_width_column_wrapper<int32_t> left_col{{3, 1, 4}};
  cudf::test::fixed_width_column_wrapper<int32_t> right_col{{1, 5}};
  auto const left_keys  = cudf::table_view{{left_col}};
  auto const right_keys = cudf::table_view{{right_col}};

  auto joiner    = cudf::hash_join(right_keys, cudf::null_equality::EQUAL, stream);
  auto selection = std::make_unique<cudf::selection>(0);

  auto inner = joiner.probe_selected_chain(left_keys, selection->view(), stream);
  EXPECT_EQ(inner.num_rows, 0);
  auto left = joiner.left_join_selected(left_keys, selection->view(), stream);
  EXPECT_EQ(left.num_rows, 0);
  auto right = joiner.right_join_selected(left_keys, selection->view(), stream);
  // Empty selection + non-empty build: the unmatched-build tail is the whole output.
  EXPECT_EQ(right.num_rows, right_keys.num_rows());
  auto full = joiner.full_join_selected(left_keys, selection->view(), stream);
  EXPECT_EQ(full.num_rows, right_keys.num_rows());
}

TEST_F(ChainSelectedTest, EmptyBuildAllLinks)
{
  auto const stream = test_stream;
  cudf::test::fixed_width_column_wrapper<int32_t> left_col{{3, 1, 4}};
  auto const left_keys = cudf::table_view{{left_col}};
  cudf::test::fixed_width_column_wrapper<int32_t> empty_right{};
  auto const right_keys = cudf::table_view{{empty_right}};

  auto joiner    = cudf::hash_join(right_keys, cudf::null_equality::EQUAL, stream);
  auto selection = explicit_selection({2, 0, 1});

  auto inner = joiner.probe_selected_chain(left_keys, selection->view(), stream);
  EXPECT_EQ(inner.num_rows, 0);
  auto left = joiner.left_join_selected(left_keys, selection->view(), stream);
  // One output row per selection row, all right-absent: 3 rows.
  EXPECT_EQ(left.num_rows, 3);
  auto map_bits = read_presence(left.right_map_presence.get(), left.num_rows);
  EXPECT_EQ(std::count(map_bits.begin(), map_bits.end(), true), 0);
  auto right = joiner.right_join_selected(left_keys, selection->view(), stream);
  EXPECT_EQ(right.num_rows, 0);
  auto full = joiner.full_join_selected(left_keys, selection->view(), stream);
  EXPECT_EQ(full.num_rows, 3);
}

TEST_F(ChainSelectedTest, LeftLinkDuplicateMatches)
{
  auto const stream = test_stream;
  // Build rows {1, 1, 5}: left rows 1 and 5 match 2x and 1x.
  cudf::test::fixed_width_column_wrapper<int32_t> left_col{{3, 1, 4, 1, 5}};
  cudf::test::fixed_width_column_wrapper<int32_t> right_col{{1, 5, 1}};
  auto const left_keys  = cudf::table_view{{left_col}};
  auto const right_keys = cudf::table_view{{right_col}};

  auto joiner    = cudf::hash_join(right_keys, cudf::null_equality::EQUAL, stream);
  auto selection = std::make_unique<cudf::selection>(left_keys.num_rows());

  auto result = joiner.left_join_selected(left_keys, selection->view(), stream);
  // max(count,1) per row over counts {0,2,0,2,1} = 1+2+1+2+1 = 7 output rows.
  EXPECT_EQ(result.num_rows, 7);
  expect_link_equals(
    result,
    oracle_left(left_keys, right_keys, {{0}, {1}, {2}, {3}, {4}}, cudf::null_equality::EQUAL),
    selection->view());
}

TEST_F(ChainSelectedTest, RightLinkDuplicateMatches)
{
  auto const stream = test_stream;
  cudf::test::fixed_width_column_wrapper<int32_t> left_col{{1, 4}};
  cudf::test::fixed_width_column_wrapper<int32_t> right_col{{1, 5, 1}};
  auto const left_keys  = cudf::table_view{{left_col}};
  auto const right_keys = cudf::table_view{{right_col}};

  auto joiner    = cudf::hash_join(right_keys, cudf::null_equality::EQUAL, stream);
  auto selection = std::make_unique<cudf::selection>(left_keys.num_rows());

  auto result = joiner.right_join_selected(left_keys, selection->view(), stream);
  expect_link_equals(result,
                     oracle_right(left_keys, right_keys, {{0}, {1}}, cudf::null_equality::EQUAL),
                     selection->view());
}

TEST_F(ChainSelectedTest, FullLinkDuplicateMatches)
{
  auto const stream = test_stream;
  cudf::test::fixed_width_column_wrapper<int32_t> left_col{{1, 4}};
  cudf::test::fixed_width_column_wrapper<int32_t> right_col{{1, 5, 1}};
  auto const left_keys  = cudf::table_view{{left_col}};
  auto const right_keys = cudf::table_view{{right_col}};

  auto joiner    = cudf::hash_join(right_keys, cudf::null_equality::EQUAL, stream);
  auto selection = std::make_unique<cudf::selection>(left_keys.num_rows());

  auto result = joiner.full_join_selected(left_keys, selection->view(), stream);
  expect_link_equals(result,
                     oracle_full(left_keys, right_keys, {{0}, {1}}, cudf::null_equality::EQUAL),
                     selection->view());
}

TEST_F(ChainSelectedTest, LeftLinkZeroMatchBuild)
{
  auto const stream = test_stream;
  cudf::test::fixed_width_column_wrapper<int32_t> left_col{{3, 1, 4}};
  cudf::test::fixed_width_column_wrapper<int32_t> right_col{{7, 9}};
  auto const left_keys  = cudf::table_view{{left_col}};
  auto const right_keys = cudf::table_view{{right_col}};

  auto joiner    = cudf::hash_join(right_keys, cudf::null_equality::EQUAL, stream);
  auto selection = std::make_unique<cudf::selection>(left_keys.num_rows());

  auto result = joiner.left_join_selected(left_keys, selection->view(), stream);
  EXPECT_EQ(result.num_rows, 3);
  auto map_bits = read_presence(result.right_map_presence.get(), result.num_rows);
  EXPECT_EQ(std::count(map_bits.begin(), map_bits.end(), true), 0);
  auto pos_bits = read_presence(result.positions_presence.get(), result.num_rows);
  EXPECT_EQ(std::count(pos_bits.begin(), pos_bits.end(), true), 3);
}

TEST_F(ChainSelectedTest, RightLinkZeroMatchBuild)
{
  auto const stream = test_stream;
  cudf::test::fixed_width_column_wrapper<int32_t> left_col{{3, 1, 4}};
  cudf::test::fixed_width_column_wrapper<int32_t> right_col{{7, 9}};
  auto const left_keys  = cudf::table_view{{left_col}};
  auto const right_keys = cudf::table_view{{right_col}};

  auto joiner    = cudf::hash_join(right_keys, cudf::null_equality::EQUAL, stream);
  auto selection = std::make_unique<cudf::selection>(left_keys.num_rows());

  auto result = joiner.right_join_selected(left_keys, selection->view(), stream);
  // Zero matches: the output is all 2 unmatched build rows.
  EXPECT_EQ(result.num_rows, 2);
  expect_link_equals(
    result,
    oracle_right(left_keys, right_keys, {{0}, {1}, {2}}, cudf::null_equality::EQUAL),
    selection->view());
}

TEST_F(ChainSelectedTest, FullLinkZeroMatchBuild)
{
  auto const stream = test_stream;
  cudf::test::fixed_width_column_wrapper<int32_t> left_col{{3, 1, 4}};
  cudf::test::fixed_width_column_wrapper<int32_t> right_col{{7, 9}};
  auto const left_keys  = cudf::table_view{{left_col}};
  auto const right_keys = cudf::table_view{{right_col}};

  auto joiner    = cudf::hash_join(right_keys, cudf::null_equality::EQUAL, stream);
  auto selection = std::make_unique<cudf::selection>(left_keys.num_rows());

  auto result = joiner.full_join_selected(left_keys, selection->view(), stream);
  expect_link_equals(
    result,
    oracle_full(left_keys, right_keys, {{0}, {1}, {2}}, cudf::null_equality::EQUAL),
    selection->view());
}

TEST_F(ChainSelectedTest, LeftLinkPartialAbsentSelection)
{
  auto const stream = test_stream;
  cudf::test::fixed_width_column_wrapper<int32_t> left_col{{3, 1, 4, 1}};
  cudf::test::fixed_width_column_wrapper<int32_t> right_col{{1, 5}};
  auto const left_keys  = cudf::table_view{{left_col}};
  auto const right_keys = cudf::table_view{{right_col}};

  auto joiner = cudf::hash_join(right_keys, cudf::null_equality::EQUAL, stream);
  // Selection over 4 rows with row 1 absent: positions {3, X, 2, 0}.
  auto selection = explicit_selection({3, 0, 2, 0}, {1});

  auto result = joiner.left_join_selected(left_keys, selection->view(), stream);
  // 3 present selection rows -> 3 output rows (row 1 emits nothing).
  EXPECT_EQ(result.num_rows, 3);
  expect_link_equals(
    result,
    oracle_left(left_keys, right_keys, {{3}, std::nullopt, {2}, {0}}, cudf::null_equality::EQUAL),
    selection->view());
}

TEST_F(ChainSelectedTest, LeftLinkAbsentRowNextToExactMatches)
{
  auto const stream = test_stream;
  // Pins the 1:1 fast path's load-bearing assumption: the count kernel must report zero
  // match_counts for absent selection rows. An absent row adjacent to a fully matched 1:1
  // region drops join_size below num_rows, routing the link through the duplicate path;
  // if the kernel ever reported a garbage nonzero count for the absent row, the output
  // here would gain a spurious extra row (and expect_link_equals would fail).
  cudf::test::fixed_width_column_wrapper<int32_t> left_col{{1, 3, 5, 7}};
  cudf::test::fixed_width_column_wrapper<int32_t> right_col{{1, 5, 7}};
  auto const left_keys  = cudf::table_view{{left_col}};
  auto const right_keys = cudf::table_view{{right_col}};

  auto joiner    = cudf::hash_join(right_keys, cudf::null_equality::EQUAL, stream);
  auto selection = explicit_selection({0, 1, 2, 3}, {1});  // row 1 (value 3) absent.

  auto result = joiner.left_join_selected(left_keys, selection->view(), stream);
  // Present rows {0,2,3} each match exactly one build row; the absent row 1 emits nothing.
  EXPECT_EQ(result.num_rows, 3);
  expect_link_equals(
    result,
    oracle_left(left_keys, right_keys, {{0}, std::nullopt, {2}, {3}}, cudf::null_equality::EQUAL),
    selection->view());
}

TEST_F(ChainSelectedTest, AllAbsentSelectionLeft)
{
  auto const stream = test_stream;
  cudf::test::fixed_width_column_wrapper<int32_t> left_col{{3, 1, 4}};
  cudf::test::fixed_width_column_wrapper<int32_t> right_col{{1, 5}};
  auto const left_keys  = cudf::table_view{{left_col}};
  auto const right_keys = cudf::table_view{{right_col}};

  auto joiner    = cudf::hash_join(right_keys, cudf::null_equality::EQUAL, stream);
  auto selection = explicit_selection({0, 1, 2}, {0, 1, 2});

  auto result = joiner.left_join_selected(left_keys, selection->view(), stream);
  EXPECT_EQ(result.num_rows, 0);
}

TEST_F(ChainSelectedTest, EmptyBuildAbsentSelectionLeftFull)
{
  auto const stream = test_stream;
  // Gate C1/DF-2: with an empty build, absent selection positions must emit NOTHING (not
  // even an unmatched row), and the surviving rows must carry explicit positions resolving
  // through the compaction. The absent row sits at position 0 so an identity claim would
  // map output row 0 to the absent position 0 — the exact F2 corruption.
  cudf::test::fixed_width_column_wrapper<int32_t> left_col{{3, 1, 4}};
  cudf::test::fixed_width_column_wrapper<int32_t> empty_col{};
  auto const left_keys   = cudf::table_view{{left_col}};
  auto const empty_build = cudf::table_view{{empty_col}};

  auto joiner    = cudf::hash_join(empty_build, cudf::null_equality::EQUAL, stream);
  auto selection = explicit_selection({2, 0, 1}, {0});  // position 0 absent.

  // Empty-build LEFT link: only the present positions {1, 2} survive, in order, as
  // unmatched rows (right map absent everywhere).
  auto left_result = joiner.left_join_selected(left_keys, selection->view(), stream);
  expect_link_equals(
    left_result,
    oracle_left(left_keys, empty_build, {std::nullopt, {1}, {2}}, cudf::null_equality::EQUAL),
    selection->view());

  // Advance on a live chain: the fact axis must resolve output rows to fact source rows
  // {1, 2} (the present positions), NOT {0, 1} (the identity corruption).
  auto chain = cudf::join_chain{};
  chain.advance(cudf::chain_join_type::LEFT_OUTER,
                std::move(left_result),
                stream,
                cudf::get_current_device_resource_ref());
  auto const view      = chain.view();
  auto const fact_axis = read_axis_from_view(view.maps[0], view.num_rows);
  EXPECT_EQ(fact_axis, (std::vector<cudf::size_type>{1, 2}));

  // Empty-build FULL link: same compaction, right map absent everywhere.
  auto full_result = joiner.full_join_selected(left_keys, selection->view(), stream);
  expect_link_equals(
    full_result,
    oracle_full(left_keys, empty_build, {std::nullopt, {1}, {2}}, cudf::null_equality::EQUAL),
    selection->view());
}

TEST_F(ChainSelectedTest, OuterNullKeysEqual)
{
  auto const stream = test_stream;
  cudf::test::fixed_width_column_wrapper<int32_t> left_col{{3, 1, 4}, {true, false, true}};
  cudf::test::fixed_width_column_wrapper<int32_t> right_col{{1, 5, 4}, {false, true, true}};
  auto const left_keys  = cudf::table_view{{left_col}};
  auto const right_keys = cudf::table_view{{right_col}};

  auto joiner = cudf::hash_join(right_keys, cudf::null_equality::EQUAL, stream);
  auto sel_left =
    explicit_selection({0, 1, 2});  // row 1 is null-keyed; matches right's null under EQUAL.
  auto result = joiner.full_join_selected(left_keys, sel_left->view(), stream);
  expect_link_equals(
    result,
    oracle_full(left_keys, right_keys, {{0}, {1}, {2}}, cudf::null_equality::EQUAL),
    sel_left->view());
}

TEST_F(ChainSelectedTest, OuterNullKeysUnequal)
{
  auto const stream = test_stream;
  cudf::test::fixed_width_column_wrapper<int32_t> left_col{{3, 1, 4}, {true, false, true}};
  cudf::test::fixed_width_column_wrapper<int32_t> right_col{{1, 5, 4}, {false, true, true}};
  auto const left_keys  = cudf::table_view{{left_col}};
  auto const right_keys = cudf::table_view{{right_col}};

  auto joiner   = cudf::hash_join(right_keys, cudf::null_equality::UNEQUAL, stream);
  auto sel_left = explicit_selection({0, 1, 2});
  auto result   = joiner.left_join_selected(left_keys, sel_left->view(), stream);
  expect_link_equals(
    result,
    oracle_left(left_keys, right_keys, {{0}, {1}, {2}}, cudf::null_equality::UNEQUAL),
    sel_left->view());
}

TEST_F(ChainSelectedTest, MultiWordPresenceRows)
{
  auto const stream = test_stream;
  // 100 rows: 50 matching, 50 not; crosses 4 presence words.
  std::vector<int32_t> left_data(100);
  std::vector<int32_t> right_data(50);
  for (int i = 0; i < 100; ++i) {
    left_data[i] = i < 50 ? i : i + 1000;
  }
  for (int i = 0; i < 50; ++i) {
    right_data[i] = i;
  }
  cudf::test::fixed_width_column_wrapper<int32_t> left_col(left_data.begin(), left_data.end());
  cudf::test::fixed_width_column_wrapper<int32_t> right_col(right_data.begin(), right_data.end());
  auto const left_keys  = cudf::table_view{{left_col}};
  auto const right_keys = cudf::table_view{{right_col}};

  auto joiner    = cudf::hash_join(right_keys, cudf::null_equality::EQUAL, stream);
  auto selection = std::make_unique<cudf::selection>(left_keys.num_rows());

  auto result = joiner.left_join_selected(left_keys, selection->view(), stream);
  EXPECT_EQ(result.num_rows, 100);
  auto map_bits = read_presence(result.right_map_presence.get(), result.num_rows);
  EXPECT_EQ(std::count(map_bits.begin(), map_bits.end(), true), 50);
}

TEST_F(ChainSelectedTest, ChainAdvanceValueOracleInnerThenLeft)
{
  auto const stream = test_stream;
  cudf::test::fixed_width_column_wrapper<int32_t> fact_col{{3, 1, 4, 1, 5}};
  cudf::test::fixed_width_column_wrapper<int32_t> dim_a_col{{1, 5, 7}};
  cudf::test::fixed_width_column_wrapper<int32_t> dim_b_col{{5, 9}};
  auto const fact  = cudf::table_view{{fact_col}};
  auto const dim_a = cudf::table_view{{dim_a_col}};
  auto const dim_b = cudf::table_view{{dim_b_col}};

  auto join_a    = cudf::hash_join(dim_a, cudf::null_equality::EQUAL, stream);
  auto join_b    = cudf::hash_join(dim_b, cudf::null_equality::EQUAL, stream);
  auto selection = std::make_unique<cudf::selection>(fact.num_rows());

  auto chain = cudf::join_chain{};
  chain.advance(cudf::chain_join_type::INNER,
                join_a.probe_selected_chain(fact, selection->view(), stream),
                stream,
                cudf::get_current_device_resource_ref());
  chain.advance(cudf::chain_join_type::LEFT_OUTER,
                join_b.left_join_selected(fact, fact_view(chain.view()), stream),
                stream,
                cudf::get_current_device_resource_ref());

  auto const view = chain.view();
  ASSERT_EQ(view.maps.size(), std::size_t{3});
  // INNER link: rows with fact value in {1,5} survive; fact axis = source rows of matches.
  // fact values {3,1,4,1,5}: matches on dim_a {1,5,7} -> rows 1,3,4 (values 1,1,5).
  auto fact_axis = read_axis_from_view(view.maps[0], view.num_rows);
  EXPECT_EQ(fact_axis, (std::vector<cudf::size_type>{1, 3, 4}));
  // dim_a axis: each output row's matched build row in dim_a.
  auto dim_a_axis = read_axis_from_view(view.maps[1], view.num_rows);
  EXPECT_EQ(dim_a_axis, (std::vector<cudf::size_type>{0, 0, 1}));
  // LEFT_OUTER dim_b: fact values 1,1,5 -> dim_b {5,9}: 1 misses (sentinel), 1 misses, 5 hits 0.
  auto dim_b_axis = read_axis_from_view(view.maps[2], view.num_rows);
  auto dim_b_bits = read_bits_from_view(view.maps[2], view.num_rows);
  EXPECT_EQ((std::vector<cudf::size_type>(dim_b_axis.begin(), dim_b_axis.end())),
            (std::vector<cudf::size_type>{cudf::JoinNoMatch, cudf::JoinNoMatch, 0}));
  EXPECT_EQ(dim_b_bits, (std::vector<bool>{false, false, true}));
}

TEST_F(ChainSelectedTest, ChainAdvanceSameRowCountStillReindexes)
{
  auto const stream = test_stream;
  // A reshaping link whose output row count EQUALS the chain's row count must STILL
  // reindex: an identity permutation would pass even if reindexing were skipped. Two links
  // with duplicate build keys make the chain 3 rows and then permute/duplicate them 3->3
  // with a NON-identity positions map.
  cudf::test::fixed_width_column_wrapper<int32_t> fact_col{{1, 2, 3}};
  cudf::test::fixed_width_column_wrapper<int32_t> dim_a_col{{1, 2, 3}};
  auto const fact  = cudf::table_view{{fact_col}};
  auto const dim_a = cudf::table_view{{dim_a_col}};

  auto join_a    = cudf::hash_join(dim_a, cudf::null_equality::EQUAL, stream);
  auto selection = std::make_unique<cudf::selection>(fact.num_rows());

  auto chain = cudf::join_chain{};
  // Link 1: each fact row matches its own dim_a row -> chain 3 rows, fact axis {0,1,2},
  // dim_a axis {0,1,2}.
  chain.advance(cudf::chain_join_type::INNER,
                join_a.probe_selected_chain(fact, selection->view(), stream),
                stream,
                cudf::get_current_device_resource_ref());
  // Link 2: probing the chain's fact axis (values 1,2,3) against build {2,2,2} — fact
  // values 2 match build row 0, value 1 and 3 miss. With the CSR group order the output
  // rows are the two matches for value 2 FIRST (positions map may be [1, 1] -> the same
  // chain row twice) followed by nothing: 2 output rows. To keep 3 rows and a
  // non-identity permutation, probe with distinct-value duplicates instead: dim_c {1,1,3}
  // gives fact 1 -> build {0,1} (two rows), fact 3 -> build 2 (one row) = 3 output rows,
  // positions [0, 0, 2] — same count, NOT identity.
  cudf::test::fixed_width_column_wrapper<int32_t> dim_c_col{{1, 1, 3}};
  auto const dim_c = cudf::table_view{{dim_c_col}};
  auto join_c      = cudf::hash_join(dim_c, cudf::null_equality::EQUAL, stream);
  auto link        = join_c.probe_selected_chain(fact, fact_view(chain.view()), stream);
  ASSERT_EQ(link.num_rows, 3);
  chain.advance(
    cudf::chain_join_type::INNER, std::move(link), stream, cudf::get_current_device_resource_ref());
  // The link's positions map is [0, 0, 2]: chain row 0 twice, then chain row 2. Reindexing
  // MUST rewrite both accumulated axes through it — the fact axis resolves to fact source
  // rows {0, 0, 2} and dim_a to the matched build rows {0, 0, 2}.
  auto const view       = chain.view();
  auto const fact_axis  = read_axis_from_view(view.maps[0], view.num_rows);
  auto const dim_a_axis = read_axis_from_view(view.maps[1], view.num_rows);
  EXPECT_EQ(view.num_rows, 3);
  EXPECT_EQ(fact_axis, (std::vector<cudf::size_type>{0, 0, 2}));
  EXPECT_EQ(dim_a_axis, (std::vector<cudf::size_type>{0, 0, 2}));
}

TEST_F(ChainSelectedTest, SeededChainNonIdentityFact)
{
  auto const stream = test_stream;
  cudf::test::fixed_width_column_wrapper<int32_t> fact_col{{3, 1, 4, 1, 5}};
  cudf::test::fixed_width_column_wrapper<int32_t> dim_col{{1, 5, 7}};
  auto const fact = cudf::table_view{{fact_col}};
  auto const dim  = cudf::table_view{{dim_col}};

  auto joiner = cudf::hash_join(dim, cudf::null_equality::EQUAL, stream);
  // Initial selection over fact rows {2, 1} (non-identity, non-sorted).
  auto seed = explicit_selection({2, 1});

  auto chain = cudf::join_chain(seed->view(), stream, cudf::get_current_device_resource_ref());
  chain.advance(cudf::chain_join_type::LEFT_OUTER,
                joiner.left_join_selected(fact, seed->view(), stream),
                stream,
                cudf::get_current_device_resource_ref());
  // Output rows 2 (1:1 left). Fact axis must resolve to fact source rows {2, 1}, NOT {0, 1}.
  auto const view = chain.view();
  ASSERT_EQ(view.maps.size(), std::size_t{2});
  auto fact_axis = read_axis_from_view(view.maps[0], view.num_rows);
  EXPECT_EQ(fact_axis, (std::vector<cudf::size_type>{2, 1}));
  auto dim_axis = read_axis_from_view(view.maps[1], view.num_rows);
  // fact rows 2,1 = values 4,1 -> dim {1,5,7}: row 0 (4) misses, row 1 (1) hits build 0.
  auto dim_bits = read_bits_from_view(view.maps[1], view.num_rows);
  EXPECT_EQ(dim_bits, (std::vector<bool>{false, true}));
}

TEST_F(ChainSelectedTest, SeededChainIdentityFactAdvances)
{
  auto const stream = test_stream;
  // DF-1: an identity seed installs an IDENTITY fact axis over the seed's row count; a
  // 1:1 LEFT_OUTER first link must advance it (identity output over the chain's rows),
  // not throw, and the dim axis must append.
  cudf::test::fixed_width_column_wrapper<int32_t> fact_col{{3, 1, 4}};
  cudf::test::fixed_width_column_wrapper<int32_t> dim_col{{1, 5, 7}};
  auto const fact = cudf::table_view{{fact_col}};
  auto const dim  = cudf::table_view{{dim_col}};

  auto joiner    = cudf::hash_join(dim, cudf::null_equality::EQUAL, stream);
  auto selection = std::make_unique<cudf::selection>(fact.num_rows());

  auto chain = cudf::join_chain(selection->view(), stream, cudf::get_current_device_resource_ref());
  EXPECT_EQ(chain.size(), 3);
  chain.advance(cudf::chain_join_type::LEFT_OUTER,
                joiner.left_join_selected(fact, selection->view(), stream),
                stream,
                cudf::get_current_device_resource_ref());
  // fact {3,1,4} vs dim {1,5,7}: only row 1 (value 1) matches build 0; rows 0,2 miss.
  auto const view      = chain.view();
  auto const fact_axis = read_axis_from_view(view.maps[0], view.num_rows);
  EXPECT_EQ(view.num_rows, 3);
  EXPECT_EQ(fact_axis, (std::vector<cudf::size_type>{0, 1, 2}));
  auto dim_bits = read_bits_from_view(view.maps[1], view.num_rows);
  EXPECT_EQ(dim_bits, (std::vector<bool>{false, true, false}));
}

TEST_F(ChainSelectedTest, IdentityFactChainThenInnerReindexesDims)
{
  auto const stream = test_stream;
  // DF-1 latent arm: after an identity seed -> 1:1 LEFT_OUTER, the dim axes live in the
  // chain's row space; a subsequent INNER link must reindex them (the adopt branch).
  cudf::test::fixed_width_column_wrapper<int32_t> fact_col{{3, 1, 4}};
  cudf::test::fixed_width_column_wrapper<int32_t> dim_a_col{{1, 5, 7}};
  cudf::test::fixed_width_column_wrapper<int32_t> dim_b_col{{1, 9}};
  auto const fact  = cudf::table_view{{fact_col}};
  auto const dim_a = cudf::table_view{{dim_a_col}};
  auto const dim_b = cudf::table_view{{dim_b_col}};

  auto join_a    = cudf::hash_join(dim_a, cudf::null_equality::EQUAL, stream);
  auto join_b    = cudf::hash_join(dim_b, cudf::null_equality::EQUAL, stream);
  auto selection = std::make_unique<cudf::selection>(fact.num_rows());

  auto chain = cudf::join_chain(selection->view(), stream, cudf::get_current_device_resource_ref());
  chain.advance(cudf::chain_join_type::LEFT_OUTER,
                join_a.left_join_selected(fact, selection->view(), stream),
                stream,
                cudf::get_current_device_resource_ref());
  // LEFT_OUTER kept 3 rows (fact axis identity); dim_a = {miss, build0, miss}.
  chain.advance(cudf::chain_join_type::INNER,
                join_b.probe_selected_chain(fact, fact_view(chain.view()), stream),
                stream,
                cudf::get_current_device_resource_ref());
  // INNER over fact {3,1,4} vs dim_b {1,9}: only fact row 1 matches (build 0). The chain
  // compacts to 1 row; the stale dim_a axis {miss, 0, miss} must reindex to {0}.
  auto const view      = chain.view();
  auto const fact_axis = read_axis_from_view(view.maps[0], view.num_rows);
  EXPECT_EQ(view.num_rows, 1);
  EXPECT_EQ(fact_axis, (std::vector<cudf::size_type>{1}));
  auto dim_a_axis = read_axis_from_view(view.maps[1], view.num_rows);
  EXPECT_EQ(dim_a_axis, (std::vector<cudf::size_type>{0}));
  // The surviving row's dim_a entry was PRESENT (build row 0), so the reindexed axis is
  // all-present and carries no presence buffer.
  EXPECT_TRUE(view.maps[1].presence.empty());
  auto dim_b_axis = read_axis_from_view(view.maps[2], view.num_rows);
  EXPECT_EQ(dim_b_axis, (std::vector<cudf::size_type>{0}));
}

TEST_F(ChainSelectedTest, FullOuterBoundaryGatherThreePopulations)
{
  auto const stream = test_stream;
  cudf::test::fixed_width_column_wrapper<int32_t> fact_col{{3, 1, 4}};
  cudf::test::fixed_width_column_wrapper<int32_t> dim_col{{1, 5, 7, 9}};
  cudf::test::fixed_width_column_wrapper<int32_t> dim_val_col{{10, 20, 30, 40}};
  auto const fact  = cudf::table_view{{fact_col}};
  auto const dim   = cudf::table_view{{dim_col}};
  auto const dim_v = cudf::table_view{{dim_val_col}};

  auto joiner    = cudf::hash_join(dim, cudf::null_equality::EQUAL, stream);
  auto selection = std::make_unique<cudf::selection>(fact.num_rows());

  auto chain = cudf::join_chain{};
  chain.advance(cudf::chain_join_type::FULL_OUTER,
                joiner.full_join_selected(fact, selection->view(), stream),
                stream,
                cudf::get_current_device_resource_ref());
  EXPECT_THROW(chain.advance(cudf::chain_join_type::INNER,
                             joiner.probe_selected_chain(fact, fact_view(chain.view()), stream),
                             stream,
                             cudf::get_current_device_resource_ref()),
               cudf::logic_error);

  // Materialize through the boundary gather and compare with stock full_join + gather.
  auto bindings       = std::vector<cudf::column_binding>{{0, 0}, {1, 0}};
  auto sources        = std::vector<cudf::table_view>{fact, dim_v};
  auto const selected = cudf::selected_table_view{std::span<cudf::table_view const>{sources},
                                                  std::span<cudf::column_binding const>{bindings},
                                                  chain.view()};
  auto gathered       = cudf::gather(selected, stream);
  // fact {3,1,4} vs dim {1,5,7,9}: 1 match + 2 unmatched fact rows + 3 unmatched dim rows.
  ASSERT_EQ(gathered->num_rows(), cudf::size_type{3 + 3});

  auto const fact_col_host = std::vector<int32_t>{3, 1, 4};
  auto [stock_l, stock_r]  = cudf::full_join(fact, dim, cudf::null_equality::EQUAL, test_stream);
  auto stock_lh            = to_host(*stock_l);
  auto stock_rh            = to_host(*stock_r);
  // The chain's boundary gather must produce, row-by-row in stock full_join order, the fact
  // value (NULL where stock's left index is the sentinel) and the dim VALUE column (NULL
  // where stock's right index is the sentinel).
  ASSERT_EQ(gathered->num_rows(), static_cast<cudf::size_type>(stock_lh.size()));
  auto expected_fact       = std::vector<int32_t>{};
  auto expected_fact_valid = std::vector<bool>{};
  auto expected_dimv       = std::vector<int32_t>{};
  auto expected_dimv_valid = std::vector<bool>{};
  auto dim_val_host        = std::vector<int32_t>{10, 20, 30, 40};
  for (std::size_t i = 0; i < stock_lh.size(); ++i) {
    auto const l = stock_lh[i];
    auto const r = stock_rh[i];
    if (l != cudf::JoinNoMatch) {
      expected_fact.push_back(fact_col_host[l]);
    } else {
      expected_fact.push_back(0);
    }
    expected_fact_valid.push_back(l != cudf::JoinNoMatch);
    if (r != cudf::JoinNoMatch) {
      expected_dimv.push_back(dim_val_host[r]);
    } else {
      expected_dimv.push_back(0);
    }
    expected_dimv_valid.push_back(r != cudf::JoinNoMatch);
  }
  auto expected_fact_col = cudf::test::fixed_width_column_wrapper<int32_t>(
    expected_fact.begin(), expected_fact.end(), expected_fact_valid.begin());
  auto expected_dimv_col = cudf::test::fixed_width_column_wrapper<int32_t>(
    expected_dimv.begin(), expected_dimv.end(), expected_dimv_valid.begin());
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(gathered->get_column(0).view(),
                                 expected_fact_col.release()->view());
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(gathered->get_column(1).view(),
                                 expected_dimv_col.release()->view());
}

}  // namespace

TEST_F(ChainSelectedTest, InnerLinkMatchesOracle)  // Test plan: happy path inner, multiplicity
{
  auto const stream = test_stream;
  cudf::test::fixed_width_column_wrapper<int32_t> left_col{{3, 1, 4, 1, 5}};
  cudf::test::fixed_width_column_wrapper<int32_t> right_col{{1, 5, 7}};
  auto const left_keys  = cudf::table_view{{left_col}};
  auto const right_keys = cudf::table_view{{right_col}};

  auto joiner    = cudf::hash_join(right_keys, cudf::null_equality::EQUAL, stream);
  auto selection = explicit_selection({2, 0, 1});

  auto result = joiner.probe_selected_chain(left_keys, selection->view(), stream);
  expect_link_equals(
    result,
    oracle_inner(left_keys, right_keys, {{2}, {0}, {1}}, cudf::null_equality::EQUAL),
    selection->view());
}

TEST_F(ChainSelectedTest, InnerLinkDuplicateMatches)  // Test plan: duplicate matches multiplicity
{
  auto const stream = test_stream;
  cudf::test::fixed_width_column_wrapper<int32_t> left_col{{3, 1, 4}};
  cudf::test::fixed_width_column_wrapper<int32_t> right_col{{1, 5, 1}};
  auto const left_keys  = cudf::table_view{{left_col}};
  auto const right_keys = cudf::table_view{{right_col}};

  auto joiner    = cudf::hash_join(right_keys, cudf::null_equality::EQUAL, stream);
  auto selection = std::make_unique<cudf::selection>(left_keys.num_rows());

  auto result = joiner.probe_selected_chain(left_keys, selection->view(), stream);
  expect_link_equals(
    result,
    oracle_inner(left_keys, right_keys, {{0}, {1}, {2}}, cudf::null_equality::EQUAL),
    selection->view());
}

TEST_F(ChainSelectedTest, LeftLinkNullFill)  // Test plan: LeftOuter NULL fill; absence sentinel
{
  auto const stream = test_stream;
  cudf::test::fixed_width_column_wrapper<int32_t> left_col{{3, 1, 4, 1}};
  cudf::test::fixed_width_column_wrapper<int32_t> right_col{{1, 5}};
  auto const left_keys  = cudf::table_view{{left_col}};
  auto const right_keys = cudf::table_view{{right_col}};

  auto joiner    = cudf::hash_join(right_keys, cudf::null_equality::EQUAL, stream);
  auto selection = explicit_selection({3, 0, 2});

  auto result = joiner.left_join_selected(left_keys, selection->view(), stream);
  expect_link_equals(
    result,
    oracle_left(left_keys, right_keys, {{3}, {0}, {2}}, cudf::null_equality::EQUAL),
    selection->view());
}

TEST_F(ChainSelectedTest, RightLinkUnmatchedTail)  // Test plan: RightOuter-as-last right-major
{
  auto const stream = test_stream;
  cudf::test::fixed_width_column_wrapper<int32_t> left_col{{3, 1, 4}};
  cudf::test::fixed_width_column_wrapper<int32_t> right_col{{1, 5, 7, 9}};
  auto const left_keys  = cudf::table_view{{left_col}};
  auto const right_keys = cudf::table_view{{right_col}};

  auto joiner    = cudf::hash_join(right_keys, cudf::null_equality::EQUAL, stream);
  auto selection = explicit_selection({2, 0, 1});

  auto result = joiner.right_join_selected(left_keys, selection->view(), stream);
  expect_link_equals(
    result,
    oracle_right(left_keys, right_keys, {{2}, {0}, {1}}, cudf::null_equality::EQUAL),
    selection->view());
}

TEST_F(ChainSelectedTest, FullLinkThreePopulations)  // Test plan: FullOuter boundary concat
{
  auto const stream = test_stream;
  cudf::test::fixed_width_column_wrapper<int32_t> left_col{{3, 1, 4}};
  cudf::test::fixed_width_column_wrapper<int32_t> right_col{{1, 5, 7, 9}};
  auto const left_keys  = cudf::table_view{{left_col}};
  auto const right_keys = cudf::table_view{{right_col}};

  auto joiner    = cudf::hash_join(right_keys, cudf::null_equality::EQUAL, stream);
  auto selection = explicit_selection({2, 0, 1});

  auto result = joiner.full_join_selected(left_keys, selection->view(), stream);
  expect_link_equals(
    result,
    oracle_full(left_keys, right_keys, {{2}, {0}, {1}}, cudf::null_equality::EQUAL),
    selection->view());
}

TEST_F(ChainSelectedTest, ChainAdvanceInnerThenLeft)  // Test plan: 2-join chain state algebra
{
  auto const stream = test_stream;
  cudf::test::fixed_width_column_wrapper<int32_t> fact_col{{3, 1, 4, 1, 5}};
  cudf::test::fixed_width_column_wrapper<int32_t> dim_a_col{{1, 5, 7}};
  cudf::test::fixed_width_column_wrapper<int32_t> dim_b_col{{5, 9}};
  auto const fact  = cudf::table_view{{fact_col}};
  auto const dim_a = cudf::table_view{{dim_a_col}};
  auto const dim_b = cudf::table_view{{dim_b_col}};

  auto join_a    = cudf::hash_join(dim_a, cudf::null_equality::EQUAL, stream);
  auto join_b    = cudf::hash_join(dim_b, cudf::null_equality::EQUAL, stream);
  auto selection = std::make_unique<cudf::selection>(fact.num_rows());

  auto chain = cudf::join_chain{};
  chain.advance(cudf::chain_join_type::INNER,
                join_a.probe_selected_chain(fact, selection->view(), stream),
                stream,
                cudf::get_current_device_resource_ref());
  chain.advance(cudf::chain_join_type::LEFT_OUTER,
                join_b.left_join_selected(fact, fact_view(chain.view()), stream),
                stream,
                cudf::get_current_device_resource_ref());
  // The final state has one axis per joined dim plus the fact axis, over the composed space.
  EXPECT_EQ(chain.view().maps.size(), std::size_t{3});
}

TEST_F(ChainSelectedTest, RightOuterMidChainThrows)  // Test plan: chain-final constraint
{
  auto const stream = test_stream;
  cudf::test::fixed_width_column_wrapper<int32_t> fact_col{{3, 1, 4}};
  cudf::test::fixed_width_column_wrapper<int32_t> dim_col{{1, 5}};
  auto const fact = cudf::table_view{{fact_col}};
  auto const dim  = cudf::table_view{{dim_col}};

  auto join_a    = cudf::hash_join(dim, cudf::null_equality::EQUAL, stream);
  auto join_b    = cudf::hash_join(dim, cudf::null_equality::EQUAL, stream);
  auto selection = std::make_unique<cudf::selection>(fact.num_rows());

  auto chain = cudf::join_chain{};
  chain.advance(cudf::chain_join_type::LEFT_OUTER,
                join_a.left_join_selected(fact, selection->view(), stream),
                stream,
                cudf::get_current_device_resource_ref());
  // A RIGHT_OUTER link is legal as the chain's last link.
  chain.advance(cudf::chain_join_type::RIGHT_OUTER,
                join_b.right_join_selected(fact, fact_view(chain.view()), stream),
                stream,
                cudf::get_current_device_resource_ref());
  // Any link after the chain-final RIGHT_OUTER must throw.
  auto link = join_a.left_join_selected(fact, fact_view(chain.view()), stream);
  EXPECT_THROW(chain.advance(cudf::chain_join_type::INNER,
                             std::move(link),
                             stream,
                             cudf::get_current_device_resource_ref()),
               cudf::logic_error);
}

TEST_F(ChainSelectedTest, SlicedSourceKeys)  // Test plan: sliced keys — offsets carry through
{
  auto const stream = test_stream;
  cudf::test::fixed_width_column_wrapper<int32_t> left_col{{9, 3, 1, 4, 1, 5}};
  cudf::test::fixed_width_column_wrapper<int32_t> right_col{{1, 5}};
  auto const full_left  = cudf::table_view{{left_col}};
  auto const right_keys = cudf::table_view{{right_col}};
  // A slice starting at offset 2 keeps rows {1, 4, 1, 5}; selection row 2 is source row 4.
  auto const sliced    = cudf::slice(full_left.column(0), {2, full_left.num_rows()})[0];
  auto const left_keys = cudf::table_view{{sliced}};

  auto joiner    = cudf::hash_join(right_keys, cudf::null_equality::EQUAL, stream);
  auto selection = explicit_selection({2, 0, 3});

  auto result = joiner.left_join_selected(left_keys, selection->view(), stream);
  expect_link_equals(
    result,
    oracle_left(left_keys, right_keys, {{2}, {0}, {3}}, cudf::null_equality::EQUAL),
    selection->view());
}

TEST_F(ChainSelectedTest, AllNullKeysEqual)  // Test plan: all-null keys, null_equality::EQUAL
{
  auto const stream = test_stream;
  cudf::test::fixed_width_column_wrapper<int32_t> left_col{{7, 7}, {false, false}};
  cudf::test::fixed_width_column_wrapper<int32_t> right_col{{8, 8}, {false, false}};
  auto const left_keys  = cudf::table_view{{left_col}};
  auto const right_keys = cudf::table_view{{right_col}};

  auto joiner    = cudf::hash_join(right_keys, cudf::null_equality::EQUAL, stream);
  auto selection = explicit_selection({0, 1});

  auto result = joiner.probe_selected_chain(left_keys, selection->view(), stream);
  // Under EQUAL every null-keyed left row matches every null-keyed right row: 2 x 2 = 4.
  expect_link_equals(result,
                     oracle_inner(left_keys, right_keys, {{0}, {1}}, cudf::null_equality::EQUAL),
                     selection->view());
}

TEST_F(ChainSelectedTest, AllNullKeysUnequal)  // Test plan: all-null keys, null_equality::UNEQUAL
{
  auto const stream = test_stream;
  cudf::test::fixed_width_column_wrapper<int32_t> left_col{{7, 7}, {false, false}};
  cudf::test::fixed_width_column_wrapper<int32_t> right_col{{8, 8}, {false, false}};
  auto const left_keys  = cudf::table_view{{left_col}};
  auto const right_keys = cudf::table_view{{right_col}};

  auto joiner          = cudf::hash_join(right_keys, cudf::null_equality::UNEQUAL, stream);
  auto left_selection  = explicit_selection({0, 1});
  auto right_selection = explicit_selection({0, 1});
  // NULL != NULL under UNEQUAL: nothing matches, so every left row is absent in the output.
  auto result = joiner.left_join_selected(left_keys, left_selection->view(), stream);
  expect_link_equals(result,
                     oracle_left(left_keys, right_keys, {{0}, {1}}, cudf::null_equality::UNEQUAL),
                     left_selection->view());
}

TEST_F(ChainSelectedTest, SentinelNotSqlNullThroughGather)
// Test plan: JoinNoMatch sentinel != SQL NULL through chain + gather
{
  auto const stream = test_stream;
  cudf::test::fixed_width_column_wrapper<int32_t> fact_col{{1, 4}};
  cudf::test::fixed_width_column_wrapper<int32_t> dim_col{{5}};
  auto const fact = cudf::table_view{{fact_col}};
  auto const dim  = cudf::table_view{{dim_col}};

  auto joiner    = cudf::hash_join(dim, cudf::null_equality::EQUAL, stream);
  auto selection = std::make_unique<cudf::selection>(fact.num_rows());

  auto chain = cudf::join_chain{};
  chain.advance(cudf::chain_join_type::LEFT_OUTER,
                joiner.left_join_selected(fact, selection->view(), stream),
                stream,
                cudf::get_current_device_resource_ref());
  // The absent dim rows hold the JoinNoMatch sentinel; the gathered dim VALUE must be SQL
  // NULL (null row in the output column), not the sentinel-1 value row 1 of dim would give.
  auto bindings       = std::vector<cudf::column_binding>{{0, 0}, {1, 0}};
  auto sources        = std::vector<cudf::table_view>{fact, dim};
  auto const selected = cudf::selected_table_view{std::span<cudf::table_view const>{sources},
                                                  std::span<cudf::column_binding const>{bindings},
                                                  chain.view()};
  auto gathered       = cudf::gather(selected, stream);
  // The fact axis stays IDENTITY (1:1 left link preserves the fact rows), so the gathered
  // fact column is a straight copy of the all-present source column — non-nullable, like a
  // stock gather. The sentinel property lives in the dim column: the unmatched rows must
  // read as SQL NULL, not as the sentinel-1 build value.
  auto expected_fact = cudf::test::fixed_width_column_wrapper<int32_t>{{1, 4}};
  auto expected_dim  = cudf::test::fixed_width_column_wrapper<int32_t>{{0, 0}, {false, false}};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(gathered->get_column(0).view(), expected_fact.release()->view());
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(gathered->get_column(1).view(), expected_dim.release()->view());
}

TEST_F(ChainSelectedTest, AdvanceRejectsMismatchedOutput)  // Test plan: malformed output expects
{
  auto const stream = test_stream;
  cudf::test::fixed_width_column_wrapper<int32_t> fact_col{{1, 2}};
  cudf::test::fixed_width_column_wrapper<int32_t> dim_col{{1}};
  auto const fact = cudf::table_view{{fact_col}};
  auto const dim  = cudf::table_view{{dim_col}};

  auto joiner    = cudf::hash_join(dim, cudf::null_equality::EQUAL, stream);
  auto selection = std::make_unique<cudf::selection>(fact.num_rows());

  auto chain = cudf::join_chain{};

  auto output      = cudf::selected_join_output{};
  output.num_rows  = 2;
  output.right_map = std::make_unique<cuda::device_buffer<cudf::size_type>>(
    test_stream, cudf::get_current_device_resource_ref(), 1, cuda::no_init);
  // A right map smaller than num_rows must throw.
  EXPECT_THROW(chain.advance(cudf::chain_join_type::INNER,
                             std::move(output),
                             stream,
                             cudf::get_current_device_resource_ref()),
               cudf::logic_error);

  auto no_positions      = cudf::selected_join_output{};
  no_positions.num_rows  = 2;
  no_positions.right_map = std::make_unique<cuda::device_buffer<cudf::size_type>>(
    test_stream, cudf::get_current_device_resource_ref(), 2, cuda::no_init);
  // A non-identity output without a positions axis must throw.
  EXPECT_THROW(chain.advance(cudf::chain_join_type::INNER,
                             std::move(no_positions),
                             stream,
                             cudf::get_current_device_resource_ref()),
               cudf::logic_error);

  // An identity link may seed a chain (it installs an IDENTITY fact axis over num_rows),
  // so the malformed case is a mid-chain identity link whose row count disagrees with the
  // chain: seed 1 row, then feed an identity output covering 2 rows.
  auto identity_output      = cudf::selected_join_output{};
  identity_output.num_rows  = 1;
  identity_output.right_map = std::make_unique<cuda::device_buffer<cudf::size_type>>(
    test_stream, cudf::get_current_device_resource_ref(), 1, cuda::no_init);
  identity_output.positions_identity = true;
  chain.advance(cudf::chain_join_type::LEFT_OUTER,
                std::move(identity_output),
                stream,
                cudf::get_current_device_resource_ref());

  auto mismatched_identity      = cudf::selected_join_output{};
  mismatched_identity.num_rows  = 2;
  mismatched_identity.right_map = std::make_unique<cuda::device_buffer<cudf::size_type>>(
    test_stream, cudf::get_current_device_resource_ref(), 2, cuda::no_init);
  mismatched_identity.positions_identity = true;
  // An identity join output must cover exactly the chain's current rows.
  EXPECT_THROW(chain.advance(cudf::chain_join_type::INNER,
                             std::move(mismatched_identity),
                             stream,
                             cudf::get_current_device_resource_ref()),
               cudf::logic_error);
}

TEST_F(ChainSelectedTest, FreshChainAcceptsOneToOneLeftOuter)  // Test plan: F1 fast-path start
{
  auto const stream = test_stream;
  // A fresh chain AND an identity-seeded chain must ACCEPT a 1:1 LEFT_OUTER first link,
  // with unmatched rows present (the F1 crash). The fact axis stays IDENTITY; the dim
  // axis appends with the sentinel + clear bit on the unmatched rows.
  cudf::test::fixed_width_column_wrapper<int32_t> fact_col{{3, 1, 4}};
  cudf::test::fixed_width_column_wrapper<int32_t> dim_col{{1, 5, 7}};
  auto const fact = cudf::table_view{{fact_col}};
  auto const dim  = cudf::table_view{{dim_col}};

  auto joiner    = cudf::hash_join(dim, cudf::null_equality::EQUAL, stream);
  auto selection = std::make_unique<cudf::selection>(fact.num_rows());

  auto fresh_chain = cudf::join_chain{};
  fresh_chain.advance(cudf::chain_join_type::LEFT_OUTER,
                      joiner.left_join_selected(fact, selection->view(), stream),
                      stream,
                      cudf::get_current_device_resource_ref());
  // fact {3,1,4} vs dim {1,5,7}: only row 1 matches (build 0); rows 0,2 unmatched.
  auto const fresh_view = fresh_chain.view();
  ASSERT_EQ(fresh_view.maps.size(), std::size_t{2});
  EXPECT_EQ(fresh_view.num_rows, 3);
  EXPECT_EQ(fresh_view.maps[0].kind, cudf::row_map_kind::IDENTITY);
  auto dim_bits = read_bits_from_view(fresh_view.maps[1], fresh_view.num_rows);
  EXPECT_EQ(dim_bits, (std::vector<bool>{false, true, false}));

  // Same link on an identity-seeded chain: also accepted, same dim outcome.
  auto seeded_chain =
    cudf::join_chain(selection->view(), stream, cudf::get_current_device_resource_ref());
  seeded_chain.advance(cudf::chain_join_type::LEFT_OUTER,
                       joiner.left_join_selected(fact, selection->view(), stream),
                       stream,
                       cudf::get_current_device_resource_ref());
  auto const seeded_view = seeded_chain.view();
  ASSERT_EQ(seeded_view.maps.size(), std::size_t{2});
  EXPECT_EQ(seeded_view.num_rows, 3);
  EXPECT_EQ(seeded_view.maps[0].kind, cudf::row_map_kind::IDENTITY);
  auto seeded_bits = read_bits_from_view(seeded_view.maps[1], seeded_view.num_rows);
  EXPECT_EQ(seeded_bits, (std::vector<bool>{false, true, false}));
}
