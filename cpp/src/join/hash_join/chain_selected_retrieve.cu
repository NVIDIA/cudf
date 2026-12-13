/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../../selection/row_selection.hpp"
#include "../join_common_utils.cuh"
#include "common.cuh"
#include "dispatch.cuh"
#include "hash_csr_kernels.cuh"

#include <cudf/detail/algorithms/copy_if.cuh>
#include <cudf/detail/cuco_helpers.hpp>
#include <cudf/detail/null_mask.hpp>
#include <cudf/detail/nvtx/ranges.hpp>
#include <cudf/detail/utilities/buffer_factories.hpp>
#include <cudf/detail/utilities/execution_env.hpp>
#include <cudf/selection.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/prefetch.hpp>

#include <cooperative_groups.h>
#include <cuda/atomic>
#include <cuda/buffer>
#include <cuda/iterator>
#include <cuda/std/algorithm.min.h>
#include <cuda/std/algorithm.upper_bound.h>
#include <thrust/copy.h>
#include <thrust/execution_policy.h>
#include <thrust/sequence.h>
#include <thrust/transform_reduce.h>

#include <memory>
#include <utility>

namespace cudf::detail {

namespace {

// Predicate: build row `idx` is unmatched iff its flag slot is zero (mirrors the stock
// full-join complement scan).
struct chain_unmatched_flag {
  size_type const* flags;
  __device__ bool operator()(size_type idx) const noexcept { return flags[idx] == 0; }
};

// Presence word count for a buffer of `num_rows` bits.
constexpr size_type presence_words(size_type num_rows)
{
  return cudf::detail::div_rounding_up_safe(num_rows, size_type{32});
}

// One output row per match: the probe row's selection position and the matched build row.
// Warp-window pattern from the stock retrieve kernel: correct on zero-count probe rows.
CUDF_KERNEL void chain_match_kernel(cuda::std::int64_t output_size,
                                    size_type num_probe_rows,
                                    cuda::std::int64_t outputs_per_warp,
                                    cuda::std::int64_t const* offsets,
                                    size_type const* probe_groups,
                                    csr_ref csr,
                                    size_type* out_positions,
                                    size_type* out_right_map)
{
  auto const warp = cooperative_groups::tiled_partition<cudf::detail::warp_size>(
    cooperative_groups::this_thread_block());
  auto const lane_id       = static_cast<thread_index_type>(warp.thread_rank());
  auto const warp_in_block = static_cast<thread_index_type>(threadIdx.x) / cudf::detail::warp_size;
  auto const global_warp =
    static_cast<cuda::std::int64_t>(blockIdx.x) * hash_csr_warps_per_block + warp_in_block;
  auto const range_begin = outputs_per_warp * global_warp;
  if (range_begin >= output_size) { return; }
  auto const range_end = cuda::std::min(range_begin + outputs_per_warp, output_size);

  size_type endpoint_probe{};
  if (lane_id < 2) {
    auto const endpoint = lane_id == 0 ? range_begin : range_end - 1;
    endpoint_probe      = static_cast<size_type>(
      cuda::std::upper_bound(offsets, offsets + num_probe_rows + 1, endpoint) - offsets - 1);
  }
  auto const first_probe = warp.shfl(endpoint_probe, 0);
  auto const last_probe  = warp.shfl(endpoint_probe, 1);

#pragma unroll
  for (thread_index_type item = 0; item < hash_csr_outputs_per_lane; ++item) {
    auto const output_index = range_begin + lane_id + item * cudf::detail::warp_size;
    if (output_index < range_end) {
      auto const probe_row =
        first_probe == last_probe
          ? first_probe
          : static_cast<size_type>(cuda::std::upper_bound(offsets + first_probe,
                                                          offsets + last_probe + 2,
                                                          output_index) -
                                   offsets - 1);
      auto const group            = probe_groups[probe_row];
      out_positions[output_index] = probe_row;
      out_right_map[output_index] =
        csr.values[csr.begin(group) + static_cast<size_type>(output_index - offsets[probe_row])];
    }
  }
}

// Marks `num_rows` bits present, starting at bit `base` of the presence buffer.
CUDF_KERNEL void chain_mark_head_kernel(size_type num_rows, bitmask_type* presence, size_type base)
{
  auto const stride = grid_1d::grid_stride();
  for (auto row = grid_1d::global_thread_id(); row < num_rows; row += stride) {
    auto const bit = base + static_cast<size_type>(row);
    cuda::atomic_ref<bitmask_type, cuda::thread_scope_device> ref{presence[bit / 32]};
    ref.fetch_or(bitmask_type{1} << (bit % 32), cuda::memory_order_relaxed);
  }
}

// Left-outer chain link: one output row per selection row, in selection order; the right map
// carries the row's first match, or a sentinel with a clear presence bit when unmatched.
CUDF_KERNEL void chain_left_kernel(size_type num_probe_rows,
                                   size_type const* probe_groups,
                                   size_type const* match_counts,
                                   csr_ref csr,
                                   size_type* out_positions,
                                   size_type* out_right_map,
                                   bitmask_type* right_map_presence)
{
  auto const stride = grid_1d::grid_stride();
  for (auto row = grid_1d::global_thread_id(); row < num_probe_rows; row += stride) {
    auto const index     = static_cast<size_type>(row);
    out_positions[index] = index;
    if (match_counts[index] == 0) {
      out_right_map[index] = JoinNoMatch;
      continue;
    }
    out_right_map[index] = csr.values[csr.begin(probe_groups[index])];
    cuda::atomic_ref<bitmask_type, cuda::thread_scope_device> ref{right_map_presence[index / 32]};
    ref.fetch_or(bitmask_type{1} << (index % 32), cuda::memory_order_relaxed);
  }
}

// Full-outer chain link, matching stock full-join row order: per selection row in selection
// order, all of its matches (or a single unmatched-selection row), then the unmatched build
// tail appended by the caller. Positions is present outside the tail; the right map is
// present exactly on matched rows.
CUDF_KERNEL void chain_full_kernel(size_type num_probe_rows,
                                   cuda::std::int64_t const* offsets,
                                   size_type const* probe_groups,
                                   size_type const* match_counts,
                                   csr_ref csr,
                                   size_type* out_positions,
                                   size_type* out_right_map,
                                   bitmask_type* right_map_presence)
{
  auto const stride = grid_1d::grid_stride();
  for (auto row = grid_1d::global_thread_id(); row < num_probe_rows; row += stride) {
    auto const index = static_cast<size_type>(row);
    auto const begin = offsets[index];
    auto const count = match_counts[index];
    auto const slot  = static_cast<size_type>(begin);
    if (count == 0) {
      out_positions[slot] = index;
      out_right_map[slot] = JoinNoMatch;
      continue;
    }
    for (size_type m = 0; m < count; ++m) {
      out_positions[slot + m] = index;
      out_right_map[slot + m] = csr.values[csr.begin(probe_groups[index]) + m];
      cuda::atomic_ref<bitmask_type, cuda::thread_scope_device> ref{
        right_map_presence[(slot + m) / 32]};
      ref.fetch_or(bitmask_type{1} << ((slot + m) % 32), cuda::memory_order_relaxed);
    }
  }
}

}  // namespace

// The build-side state a chain link's probe needs, captured from a `hash_join` member.
struct chain_probe_state {
  cudf::table_view right_table;
  std::shared_ptr<cudf::detail::row::equality::preprocessed_table> preprocessed_right;
  hash_table_ref hash_table;
  csr_ref csr;
  bool has_nulls;
  null_equality nulls_equal;
};

// Shared probe of the selection rows against the build table: per-row probe group, per-row
// match count, and the exclusive offsets over the counts.
std::tuple<cuda::device_buffer<size_type>,
           cuda::device_buffer<size_type>,
           cuda::device_buffer<cuda::std::int64_t>,
           std::size_t>
probe_selected_counts(chain_probe_state const& state,
                      cudf::table_view const& left_keys,
                      cudf::selection_view const& left_selection,
                      cuda::stream_ref stream,
                      cudf::memory_resources mr)
{
  auto const temp_mr     = mr.get_temporary_mr();
  auto const row_bitmask = cudf::detail::bitmask_and(left_keys, stream, temp_mr).first;
  auto const valid_rows =
    state.nulls_equal == null_equality::UNEQUAL ? row_bitmask.data() : nullptr;

  auto const selection = left_selection.maps.front();
  cuda::device_buffer<size_type> probe_groups(
    stream, temp_mr, static_cast<std::size_t>(left_selection.num_rows), cuda::no_init);
  cuda::device_buffer<size_type> match_counts(
    stream, temp_mr, static_cast<std::size_t>(left_selection.num_rows), cuda::no_init);

  {
    auto const preprocessed_left =
      cudf::detail::row::equality::preprocessed_table::create(left_keys, stream, temp_mr);
    auto probe_rows = [&](auto equality, auto hasher) {
      launch_hash_csr_probe_selected_count_kernel(left_selection.num_rows,
                                                  selection,
                                                  left_keys.num_rows(),
                                                  valid_rows,
                                                  probe_groups.data(),
                                                  match_counts.data(),
                                                  state.hash_table,
                                                  state.csr,
                                                  equality,
                                                  hasher,
                                                  stream);
    };
    dispatch_join_comparator(state.right_table,
                             left_keys,
                             state.preprocessed_right,
                             preprocessed_left,
                             state.has_nulls,
                             state.nulls_equal,
                             probe_rows);
  }

  auto [offsets, join_size] = hash_csr_match_offsets(match_counts, stream, mr);
  return {std::move(probe_groups), std::move(match_counts), std::move(offsets), join_size};
}

// Counts the probe rows with a nonzero match count.
size_type count_matched_rows(device_span<size_type const> match_counts,
                             cuda::stream_ref stream,
                             cudf::memory_resources mr)
{
  return thrust::transform_reduce(
    cudf::detail::exec_policy_nosync(stream, mr.as_temporary()),
    match_counts.begin(),
    match_counts.end(),
    cuda::proclaim_return_type<size_type>(
      [] __device__(size_type count) { return count > 0 ? size_type{1} : size_type{0}; }),
    size_type{0},
    cuda::std::plus<size_type>{});
}

// Marks every build row covered by `right_map` with a one, mirroring the stock
// full-join complement flag scan (int32 flags, one per build row).
cuda::device_buffer<size_type> chain_mark_right_matches(device_span<size_type const> right_map,
                                                        size_type right_rows,
                                                        cuda::stream_ref stream,
                                                        cudf::memory_resources mr)
{
  auto flags = cudf::detail::make_zeroed_device_buffer_async<size_type>(right_rows, stream, mr);
  thrust::scatter_if(cudf::detail::exec_policy_nosync(stream, mr.as_temporary()),
                     cuda::make_constant_iterator(size_type{1}),
                     cuda::make_constant_iterator(size_type{1}) + right_map.size(),
                     right_map.begin(),
                     right_map.begin(),
                     flags.begin(),
                     valid_range<size_type>{0, right_rows});
  return flags;
}

// Counts the zero-flagged build rows.
std::size_t chain_count_unmatched(device_span<size_type const> flags,
                                  cuda::stream_ref stream,
                                  cudf::memory_resources mr)
{
  return thrust::count(cudf::detail::exec_policy_nosync(stream, mr.as_temporary()),
                       flags.begin(),
                       flags.end(),
                       size_type{0});
}

selected_join_output make_chain_output(cuda::stream_ref stream,
                                       cudf::memory_resources mr,
                                       std::size_t size)
{
  auto const out_mr = mr.get_output_mr();
  auto result       = selected_join_output{};
  result.num_rows   = static_cast<size_type>(size);
  result.positions =
    std::make_unique<cuda::device_buffer<size_type>>(stream, out_mr, size, cuda::no_init);
  result.right_map =
    std::make_unique<cuda::device_buffer<size_type>>(stream, out_mr, size, cuda::no_init);
  if (size != 0) {
    cudf::prefetch::detail::prefetch(result.positions->data(), size * sizeof(size_type), stream);
    cudf::prefetch::detail::prefetch(result.right_map->data(), size * sizeof(size_type), stream);
  }
  return result;
}

template <typename Hasher>
selected_join_output hash_join<Hasher>::probe_selected_chain_impl(
  cudf::table_view const& left_keys,
  cudf::selection_view const& left_selection,
  cuda::stream_ref stream,
  cudf::memory_resources mr) const
{
  CUDF_FUNC_RANGE();
  validate_hash_join_probe(_right, left_keys, _has_nulls);
  validate_selection_view(left_selection);
  CUDF_EXPECTS(left_selection.maps.size() == 1,
               "probe_selected requires a single-axis selection over left_keys");

  if (left_selection.num_rows == 0 || _is_empty) { return make_chain_output(stream, mr, 0); }

  auto const [probe_groups, match_counts, offsets, join_size] = probe_selected_counts(
    {_right, _preprocessed_right, _impl->hash_table(), _impl->csr(), _has_nulls, _nulls_equal},
    left_keys,
    left_selection,
    stream,
    mr);

  auto result     = make_chain_output(stream, mr, join_size);
  result.num_rows = static_cast<size_type>(join_size);
  if (join_size == 0) { return result; }

  auto const min_blocks       = size_type{2} * cudf::detail::num_multiprocessors();
  auto const requested_blocks = cudf::detail::div_rounding_up_safe(
    static_cast<cuda::std::int64_t>(join_size),
    static_cast<cuda::std::int64_t>(hash_csr_block_size * hash_csr_outputs_per_lane));
  auto const num_blocks = static_cast<cuda::std::uint32_t>(
    cuda::std::max<cuda::std::int64_t>(requested_blocks, min_blocks));

  auto const num_warps = static_cast<cuda::std::int64_t>(num_blocks) * hash_csr_warps_per_block;
  auto const outputs_per_warp =
    cudf::detail::div_rounding_up_safe(static_cast<cuda::std::int64_t>(join_size), num_warps);
  chain_match_kernel<<<num_blocks, hash_csr_block_size, 0, stream.get()>>>(
    static_cast<cuda::std::int64_t>(join_size),
    left_selection.num_rows,
    outputs_per_warp,
    offsets.data(),
    probe_groups.data(),
    _impl->csr(),
    result.positions->data(),
    result.right_map->data());
  CUDF_CUDA_TRY(cudaGetLastError());
  return result;
}

template <typename Hasher>
selected_join_output hash_join<Hasher>::left_join_selected_impl(
  cudf::table_view const& left_keys,
  cudf::selection_view const& left_selection,
  cuda::stream_ref stream,
  cudf::memory_resources mr) const
{
  CUDF_FUNC_RANGE();
  validate_hash_join_probe(_right, left_keys, _has_nulls);
  validate_selection_view(left_selection);
  CUDF_EXPECTS(left_selection.maps.size() == 1,
               "probe_selected requires a single-axis selection over left_keys");

  if (left_selection.num_rows == 0 || _is_empty) { return make_chain_output(stream, mr, 0); }

  auto const [probe_groups, match_counts, offsets, join_size] = probe_selected_counts(
    {_right, _preprocessed_right, _impl->hash_table(), _impl->csr(), _has_nulls, _nulls_equal},
    left_keys,
    left_selection,
    stream,
    mr);

  auto const out_mr = mr.get_output_mr();
  auto result       = make_chain_output(stream, mr, left_selection.num_rows);
  result.num_rows   = left_selection.num_rows;
  auto presence     = cudf::detail::make_zeroed_device_buffer_async<bitmask_type>(
    presence_words(result.num_rows), stream, mr);
  auto const matched = count_matched_rows(match_counts, stream, mr);

  auto const left_config = cudf::detail::grid_1d{result.num_rows, hash_csr_block_size};
  chain_left_kernel<<<left_config.num_blocks, hash_csr_block_size, 0, stream.get()>>>(
    result.num_rows,
    probe_groups.data(),
    match_counts.data(),
    _impl->csr(),
    result.positions->data(),
    result.right_map->data(),
    presence.data());
  CUDF_CUDA_TRY(cudaGetLastError());

  if (matched < result.num_rows) {
    result.right_map_presence = std::make_unique<cuda::device_buffer<bitmask_type>>(
      stream, out_mr, presence.size(), cuda::no_init);
    thrust::copy(cudf::detail::exec_policy_nosync(stream, mr.as_temporary()),
                 presence.begin(),
                 presence.end(),
                 result.right_map_presence->begin());
  }
  return result;
}

template <typename Hasher>
selected_join_output hash_join<Hasher>::right_join_selected_impl(
  cudf::table_view const& left_keys,
  cudf::selection_view const& left_selection,
  cuda::stream_ref stream,
  cudf::memory_resources mr) const
{
  CUDF_FUNC_RANGE();
  validate_hash_join_probe(_right, left_keys, _has_nulls);
  validate_selection_view(left_selection);
  CUDF_EXPECTS(left_selection.maps.size() == 1,
               "probe_selected requires a single-axis selection over left_keys");

  if (left_selection.num_rows == 0) {
    // Every build row is unmatched; the link degenerates to the build tail alone.
    auto result     = make_chain_output(stream, mr, _right.num_rows());
    result.num_rows = _right.num_rows();
    if (_right.num_rows() != 0) {
      thrust::sequence(cudf::detail::exec_policy_nosync(stream, mr.as_temporary()),
                       result.right_map->begin(),
                       result.right_map->end(),
                       size_type{0});
    }
    return result;
  }
  if (_is_empty) { return make_chain_output(stream, mr, 0); }

  auto const [probe_groups, match_counts, offsets, join_size] = probe_selected_counts(
    {_right, _preprocessed_right, _impl->hash_table(), _impl->csr(), _has_nulls, _nulls_equal},
    left_keys,
    left_selection,
    stream,
    mr);

  // Size the exact output: matches plus the unmatched build rows.
  auto const temp_mr = mr.get_temporary_mr();
  auto matched       = selected_join_output{};
  matched.num_rows   = static_cast<size_type>(join_size);
  matched.positions =
    std::make_unique<cuda::device_buffer<size_type>>(stream, temp_mr, join_size, cuda::no_init);
  matched.right_map =
    std::make_unique<cuda::device_buffer<size_type>>(stream, temp_mr, join_size, cuda::no_init);
  auto matched_presence = cudf::detail::make_zeroed_device_buffer_async<bitmask_type>(
    presence_words(left_selection.num_rows), stream, mr.as_temporary());
  if (join_size != 0) {
    auto const min_blocks       = size_type{2} * cudf::detail::num_multiprocessors();
    auto const requested_blocks = cudf::detail::div_rounding_up_safe(
      static_cast<cuda::std::int64_t>(join_size),
      static_cast<cuda::std::int64_t>(hash_csr_block_size * hash_csr_outputs_per_lane));
    auto const num_blocks = static_cast<cuda::std::uint32_t>(
      cuda::std::max<cuda::std::int64_t>(requested_blocks, min_blocks));
    auto const num_warps = static_cast<cuda::std::int64_t>(num_blocks) * hash_csr_warps_per_block;
    auto const outputs_per_warp =
      cudf::detail::div_rounding_up_safe(static_cast<cuda::std::int64_t>(join_size), num_warps);
    chain_match_kernel<<<num_blocks, hash_csr_block_size, 0, stream.get()>>>(
      static_cast<cuda::std::int64_t>(join_size),
      left_selection.num_rows,
      outputs_per_warp,
      offsets.data(),
      probe_groups.data(),
      _impl->csr(),
      matched.positions->data(),
      matched.right_map->data());
    auto const mark_config =
      cudf::detail::grid_1d{static_cast<size_type>(join_size), hash_csr_block_size};
    chain_mark_head_kernel<<<mark_config.num_blocks, hash_csr_block_size, 0, stream.get()>>>(
      static_cast<size_type>(join_size), matched_presence.data(), 0);
    CUDF_CUDA_TRY(cudaGetLastError());
  }

  // The tail carries every build row the matches did not cover.
  std::array const right{device_span<size_type const>{matched.right_map->data(), join_size}};
  auto const flags     = join_size == 0
                           ? cuda::device_buffer<size_type>{stream, temp_mr}
                           : chain_mark_right_matches(right[0], _right.num_rows(), stream, mr);
  auto const unmatched = chain_count_unmatched(flags, stream, mr);

  auto result       = make_chain_output(stream, mr, join_size + unmatched);
  result.num_rows   = static_cast<size_type>(join_size + unmatched);
  auto const policy = cudf::detail::exec_policy_nosync(stream, mr);
  thrust::copy(
    policy, matched.positions->begin(), matched.positions->end(), result.positions->begin());
  thrust::copy(
    policy, matched.right_map->begin(), matched.right_map->end(), result.right_map->begin());
  // Unmatched build tail: positions absent (sentinel), right map ascending in build order.
  if (flags.empty()) {
    thrust::sequence(
      policy, result.right_map->begin() + join_size, result.right_map->end(), size_type{0});
    thrust::fill_n(policy, result.positions->begin() + join_size, unmatched, JoinNoMatch);
  } else {
    cudf::detail::copy_if_async(cuda::counting_iterator<size_type>{0},
                                cuda::counting_iterator<size_type>{_right.num_rows()},
                                result.right_map->begin() + join_size,
                                chain_unmatched_flag{flags.data()},
                                stream,
                                mr);
    thrust::fill_n(policy, result.positions->begin() + join_size, unmatched, JoinNoMatch);
  }

  if (unmatched != 0) {
    result.positions_presence = std::make_unique<cuda::device_buffer<bitmask_type>>(
      stream, mr.get_output_mr(), presence_words(result.num_rows), cuda::no_init);
    auto const tail_words =
      presence_words(result.num_rows) - presence_words(static_cast<size_type>(join_size));
    thrust::copy(cudf::detail::exec_policy_nosync(stream, mr.as_temporary()),
                 matched_presence.begin(),
                 matched_presence.begin() + presence_words(left_selection.num_rows),
                 result.positions_presence->begin());
    if (tail_words != 0) {
      thrust::fill_n(
        policy,
        result.positions_presence->begin() + presence_words(static_cast<size_type>(join_size)),
        tail_words,
        bitmask_type{0});
    }
  }
  return result;
}

template <typename Hasher>
selected_join_output hash_join<Hasher>::full_join_selected_impl(
  cudf::table_view const& left_keys,
  cudf::selection_view const& left_selection,
  cuda::stream_ref stream,
  cudf::memory_resources mr) const
{
  CUDF_FUNC_RANGE();
  validate_hash_join_probe(_right, left_keys, _has_nulls);
  validate_selection_view(left_selection);
  CUDF_EXPECTS(left_selection.maps.size() == 1,
               "probe_selected requires a single-axis selection over left_keys");

  if (left_selection.num_rows == 0) {
    // Every build row is unmatched; the link degenerates to the build tail alone.
    auto result     = make_chain_output(stream, mr, _right.num_rows());
    result.num_rows = _right.num_rows();
    if (_right.num_rows() != 0) {
      thrust::sequence(cudf::detail::exec_policy_nosync(stream, mr.as_temporary()),
                       result.right_map->begin(),
                       result.right_map->end(),
                       size_type{0});
    }
    return result;
  }
  if (_is_empty) {
    // No build rows: one unmatched-selection row per selection row.
    auto result     = make_chain_output(stream, mr, left_selection.num_rows);
    result.num_rows = left_selection.num_rows;
    thrust::sequence(cudf::detail::exec_policy_nosync(stream, mr.as_temporary()),
                     result.positions->begin(),
                     result.positions->end(),
                     size_type{0});
    thrust::fill_n(cudf::detail::exec_policy_nosync(stream, mr.as_temporary()),
                   result.right_map->begin(),
                   result.right_map->size(),
                   JoinNoMatch);
    result.right_map_presence = std::make_unique<cuda::device_buffer<bitmask_type>>(
      stream, mr.get_output_mr(), presence_words(result.num_rows), cuda::no_init);
    CUDF_CUDA_TRY(cudaMemsetAsync(result.right_map_presence->data(),
                                  0,
                                  result.right_map_presence->size() * sizeof(bitmask_type),
                                  stream.get()));
    return result;
  }

  auto const [probe_groups, match_counts, offsets, join_size] = probe_selected_counts(
    {_right, _preprocessed_right, _impl->hash_table(), _impl->csr(), _has_nulls, _nulls_equal},
    left_keys,
    left_selection,
    stream,
    mr);

  // Full-outer sizing mirrors the stock probe: every PRESENT selection row claims at least
  // one output slot; absent selection rows emit nothing.
  auto const temp_mr        = mr.get_temporary_mr();
  auto const selection_axis = left_selection.maps.front();
  auto clamped_counts       = cudf::detail::make_zeroed_device_buffer_async<size_type>(
    left_selection.num_rows, stream, mr.as_temporary());
  auto const policy = cudf::detail::exec_policy_nosync(stream, mr.as_temporary());
  thrust::transform(
    policy,
    cuda::counting_iterator<size_type>{0},
    cuda::counting_iterator<size_type>{left_selection.num_rows},
    clamped_counts.begin(),
    cuda::proclaim_return_type<size_type>(
      [match_counts = match_counts.data(), selection_axis] __device__(size_type row) {
        if (not row_is_present(selection_axis, row)) { return size_type{0}; }
        return cuda::std::max(match_counts[row], size_type{1});
      }));
  auto [full_offsets, full_size] = hash_csr_match_offsets(clamped_counts, stream, mr);

  auto result           = make_chain_output(stream, mr, full_size);
  result.num_rows       = static_cast<size_type>(full_size);
  auto matched_presence = cudf::detail::make_zeroed_device_buffer_async<bitmask_type>(
    presence_words(full_size), stream, mr.as_temporary());
  auto positions_presence = cudf::detail::make_zeroed_device_buffer_async<bitmask_type>(
    presence_words(full_size), stream, mr.as_temporary());

  auto const min_blocks       = size_type{2} * cudf::detail::num_multiprocessors();
  auto const requested_blocks = cudf::detail::div_rounding_up_safe(
    static_cast<cuda::std::int64_t>(full_size),
    static_cast<cuda::std::int64_t>(hash_csr_block_size * hash_csr_outputs_per_lane));
  auto const num_blocks = static_cast<cuda::std::uint32_t>(
    cuda::std::max<cuda::std::int64_t>(requested_blocks, min_blocks));
  chain_full_kernel<<<num_blocks, hash_csr_block_size, 0, stream.get()>>>(left_selection.num_rows,
                                                                          full_offsets.data(),
                                                                          probe_groups.data(),
                                                                          match_counts.data(),
                                                                          _impl->csr(),
                                                                          result.positions->data(),
                                                                          result.right_map->data(),
                                                                          matched_presence.data());
  auto const mark_config =
    cudf::detail::grid_1d{static_cast<size_type>(full_size), hash_csr_block_size};
  chain_mark_head_kernel<<<mark_config.num_blocks, hash_csr_block_size, 0, stream.get()>>>(
    static_cast<size_type>(full_size), positions_presence.data(), 0);
  CUDF_CUDA_TRY(cudaGetLastError());

  // Append the unmatched build tail after the per-selection-row populations. The head spans
  // every emitted population, so the flag scan covers the full head (sentinel slots fail the
  // valid-range check and never mark).
  auto const head_span =
    device_span<size_type const>{result.right_map->data(), static_cast<std::size_t>(full_size)};
  auto const flags     = full_size == 0
                           ? cuda::device_buffer<size_type>{stream, temp_mr}
                           : chain_mark_right_matches(head_span, _right.num_rows(), stream, mr);
  auto const unmatched = chain_count_unmatched(flags, stream, mr);

  auto tail_output = make_chain_output(stream, mr, full_size + unmatched);
  thrust::copy(
    policy, result.positions->begin(), result.positions->end(), tail_output.positions->begin());
  thrust::copy(
    policy, result.right_map->begin(), result.right_map->end(), tail_output.right_map->begin());
  auto const out_mr_tail = mr.get_output_mr();
  auto tail_positions    = std::make_unique<cuda::device_buffer<size_type>>(
    stream, out_mr_tail, full_size + unmatched, cuda::no_init);
  auto tail_right_map = std::make_unique<cuda::device_buffer<size_type>>(
    stream, out_mr_tail, full_size + unmatched, cuda::no_init);
  thrust::copy(policy, result.positions->begin(), result.positions->end(), tail_positions->begin());
  thrust::copy(policy, result.right_map->begin(), result.right_map->end(), tail_right_map->begin());
  // Unmatched build tail: positions absent (sentinel), right map ascending in build order —
  // the same rows stock full_join appends after its match population.
  if (flags.empty()) {
    thrust::sequence(
      policy, tail_right_map->begin() + full_size, tail_right_map->end(), size_type{0});
    thrust::fill_n(policy, tail_positions->begin() + full_size, unmatched, JoinNoMatch);
  } else {
    cudf::detail::copy_if_async(cuda::counting_iterator<size_type>{0},
                                cuda::counting_iterator<size_type>{_right.num_rows()},
                                tail_right_map->begin() + full_size,
                                chain_unmatched_flag{flags.data()},
                                stream,
                                mr);
    thrust::fill_n(policy, tail_positions->begin() + full_size, unmatched, JoinNoMatch);
  }
  result.num_rows  = static_cast<size_type>(full_size + static_cast<size_type>(unmatched));
  result.positions = std::move(tail_positions);
  result.right_map = std::move(tail_right_map);

  // Presence: positions is present on matched and unmatched-selection rows, absent on the
  // tail; right map is present exactly on matched rows.
  auto const out_mr = mr.get_output_mr();
  if (unmatched != 0) {
    result.positions_presence = std::make_unique<cuda::device_buffer<bitmask_type>>(
      stream, out_mr, presence_words(result.num_rows), cuda::no_init);
    thrust::copy(cudf::detail::exec_policy_nosync(stream, mr.as_temporary()),
                 positions_presence.begin(),
                 positions_presence.end(),
                 result.positions_presence->begin());
    auto const tail_words =
      presence_words(result.num_rows) - presence_words(static_cast<size_type>(full_size));
    if (tail_words != 0) {
      thrust::fill_n(
        policy,
        result.positions_presence->begin() + presence_words(static_cast<size_type>(full_size)),
        tail_words,
        bitmask_type{0});
    }
  }
  auto const absent_selection =
    (static_cast<std::size_t>(left_selection.num_rows) -
     static_cast<std::size_t>(count_matched_rows(match_counts, stream, mr)));
  if (absent_selection != 0) {
    // Right map is absent exactly on the unmatched-selection rows inside the head; the
    // matched rows and the build tail all carry real build rows. Start from the matched
    // marks, then set every tail row's bit.
    result.right_map_presence = std::make_unique<cuda::device_buffer<bitmask_type>>(
      stream, out_mr, presence_words(result.num_rows), cuda::no_init);
    thrust::copy(cudf::detail::exec_policy_nosync(stream, mr.as_temporary()),
                 matched_presence.begin(),
                 matched_presence.end(),
                 result.right_map_presence->begin());
    auto const tail_config = cudf::detail::grid_1d{
      static_cast<size_type>(result.num_rows - full_size), hash_csr_block_size};
    chain_mark_head_kernel<<<tail_config.num_blocks, hash_csr_block_size, 0, stream.get()>>>(
      static_cast<size_type>(result.num_rows - full_size),
      result.right_map_presence->data(),
      full_size);
    CUDF_CUDA_TRY(cudaGetLastError());
  }
  return result;
}

template cudf::selected_join_output hash_join<hash_join_hasher>::probe_selected_chain_impl(
  cudf::table_view const&,
  cudf::selection_view const&,
  cuda::stream_ref,
  cudf::memory_resources) const;

template cudf::selected_join_output hash_join<hash_join_hasher>::left_join_selected_impl(
  cudf::table_view const&,
  cudf::selection_view const&,
  cuda::stream_ref,
  cudf::memory_resources) const;

template cudf::selected_join_output hash_join<hash_join_hasher>::right_join_selected_impl(
  cudf::table_view const&,
  cudf::selection_view const&,
  cuda::stream_ref,
  cudf::memory_resources) const;

template cudf::selected_join_output hash_join<hash_join_hasher>::full_join_selected_impl(
  cudf::table_view const&,
  cudf::selection_view const&,
  cuda::stream_ref,
  cudf::memory_resources) const;

}  // namespace cudf::detail
