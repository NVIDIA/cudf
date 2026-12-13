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
      expected.emplace_back(p, found->second.front());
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
  auto positions = read_axis(*result.positions, result.num_rows);
  auto right_map = read_axis(*result.right_map, result.num_rows);
  auto pos_bits  = read_presence(result.positions_presence.get(), result.num_rows);
  auto map_bits  = read_presence(result.right_map_presence.get(), result.num_rows);
  ASSERT_EQ(positions.size(), right_map.size());
  ASSERT_EQ(expected.size(), positions.size());

  out_rows actual;
  for (std::size_t i = 0; i < positions.size(); ++i) {
    maybe_index pos = positions[i] == cudf::JoinNoMatch or not pos_bits[i]
                        ? std::nullopt
                        : maybe_index{positions[i]};
    maybe_index bld = right_map[i] == cudf::JoinNoMatch or not map_bits[i]
                        ? std::nullopt
                        : maybe_index{right_map[i]};
    actual.emplace_back(pos, bld);
  }
  EXPECT_EQ(actual, expected);
}

// The single-axis fact view of a chain state: the axis the next join probes with.
cudf::selection_view fact_view(cudf::selection_view const& chain_state)
{
  return cudf::selection_view{
    chain_state.num_rows, std::span<cudf::row_map_view const>{chain_state.maps.data(), 1}, {}};
}

}  // namespace

class ChainSelectedTest : public cudf::test::BaseFixture {};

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
  EXPECT_THROW(
    chain.advance(
      cudf::chain_join_type::INNER, link, stream, cudf::get_current_device_resource_ref()),
    cudf::logic_error);
}
