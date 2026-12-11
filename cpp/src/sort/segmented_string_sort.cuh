/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "string_sort_config.hpp"

#include <cudf/column/column_device_view.cuh>
#include <cudf/detail/device_scalar.hpp>
#include <cudf/detail/iterator.cuh>
#include <cudf/detail/utilities/cuda.cuh>
#include <cudf/detail/utilities/cuda_memcpy.hpp>
#include <cudf/detail/utilities/grid_1d.cuh>
#include <cudf/detail/utilities/integer_utils.hpp>
#include <cudf/strings/detail/utilities.hpp>
#include <cudf/strings/string_view.cuh>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>

#include <cooperative_groups.h>
#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <cub/device/device_segmented_sort.cuh>
#include <cuda/pipeline>
#include <cuda/std/bit>
#include <cuda/std/tuple>
#include <cuda/std/utility>
#include <thrust/copy.h>
#include <thrust/count.h>
#include <thrust/fill.h>
#include <thrust/functional.h>
#include <thrust/scan.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>
#include <thrust/transform_reduce.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <utility>

namespace cudf::detail {
namespace segmented_string_sort {

constexpr size_type comparison_chunk_size   = 512;
constexpr size_type radix_prefix_bytes      = sizeof(std::uint64_t);
constexpr size_type maximum_string_size     = std::numeric_limits<size_type>::max();
constexpr size_type invalid_index           = -1;
constexpr size_type shuffle_block_size      = 256;
constexpr size_type strings_per_shuffle_cta = 2048;
constexpr size_type shuffle_copy_bytes      = 2048;
constexpr size_type shuffle_pipeline_stages = 2;
// CUB's segmented sort gives each segment one CTA, so its time follows the largest segment.
// Device-wide radix sorts of the few runs at least this long run one after another and win while
// the largest run has at least large_run_min rows per such run.
constexpr size_type large_run_min      = 4096;
constexpr size_type maximum_large_runs = 8;
// Shorter tied runs finish with comparison sorts instead of another radix pass.
constexpr size_type radix_run_min = 512;

struct finish_counts {
  size_type segments{};
  size_type warp_segments{};
  size_type rows{};
  size_type chunks{};
  size_type merge_chunks{};
  size_type max_length{};
};

struct refinement_counts {
  size_type candidate_starts{};
  size_type candidate_ends{};
  size_type continuing_runs{};
  // Continuing runs of at least large_run_min rows; bounds are recorded until the arrays fill.
  size_type large_runs{};
  size_type large_begins[maximum_large_runs]{};
  size_type large_ends[maximum_large_runs]{};
};

/// Empties segments whose keys are all equal and those of at least excluded_rows rows, which are
/// sorted device-wide instead.
struct segment_end_excluding_large_runs {
  size_type const* begins;
  size_type const* ends;
  std::uint8_t const* varies;
  size_type excluded_rows;

  __device__ size_type operator()(size_type segment) const
  {
    return varies[segment] == 0 || ends[segment] - begins[segment] >= excluded_rows
             ? begins[segment]
             : ends[segment];
  }
};

struct remaining_bounds {
  size_type minimum{maximum_string_size};
  size_type maximum{};
};

struct combine_remaining_bounds {
  __host__ __device__ remaining_bounds operator()(remaining_bounds lhs, remaining_bounds rhs) const
  {
    return {lhs.minimum < rhs.minimum ? lhs.minimum : rhs.minimum,
            lhs.maximum > rhs.maximum ? lhs.maximum : rhs.maximum};
  }
};

struct remaining_length {
  std::uint8_t const* byte_counts;

  __device__ remaining_bounds operator()(size_type row) const
  {
    auto const remaining = static_cast<size_type>(byte_counts[row]);
    return {remaining, remaining};
  }
};

__device__ inline bool strings_equal_after(column_device_view strings,
                                           size_type lhs,
                                           size_type rhs,
                                           size_type known_prefix_bytes)
{
  auto const left  = strings.element<string_view>(lhs);
  auto const right = strings.element<string_view>(rhs);
  if (left.size_bytes() != right.size_bytes()) { return false; }
  for (auto byte = known_prefix_bytes; byte < left.size_bytes(); ++byte) {
    if (left.data()[byte] != right.data()[byte]) { return false; }
  }
  return true;
}

__device__ inline size_type find_run_slot(size_type position,
                                          size_type const* run_begins,
                                          size_type const* run_ends,
                                          size_type num_runs)
{
  auto low  = size_type{0};
  auto high = num_runs;
  while (low < high) {
    auto const middle = low + (high - low) / 2;
    if (run_ends[middle] <= position) {
      low = middle + 1;
    } else {
      high = middle;
    }
  }
  return low < num_runs && run_begins[low] <= position ? low : invalid_index;
}

__device__ inline bool find_containing_run(size_type position,
                                           size_type const* run_begins,
                                           size_type const* run_ends,
                                           size_type num_runs,
                                           size_type size,
                                           size_type& begin,
                                           size_type& end)
{
  if (num_runs == 0) {
    begin = 0;
    end   = size;
    return position < size;
  }
  auto const low = find_run_slot(position, run_begins, run_ends, num_runs);
  if (low == invalid_index) { return false; }
  begin = run_begins[low];
  end   = run_ends[low];
  return true;
}

/// The range [first, last) of sorted disjoint runs that overlap positions [begin, end).
__device__ inline cuda::std::pair<size_type, size_type> overlapping_runs(
  size_type const* run_begins,
  size_type const* run_ends,
  size_type num_runs,
  size_type begin,
  size_type end)
{
  auto low  = size_type{0};
  auto high = num_runs;
  while (low < high) {
    auto const middle = low + (high - low) / 2;
    if (run_ends[middle] <= begin) {
      low = middle + 1;
    } else {
      high = middle;
    }
  }
  auto const first = low;
  high             = num_runs;
  while (low < high) {
    auto const middle = low + (high - low) / 2;
    if (run_begins[middle] < end) {
      low = middle + 1;
    } else {
      high = middle;
    }
  }
  return {first, low};
}

CUDF_KERNEL void reduce_run_remaining_lengths(remaining_length get_remaining,
                                              size_type const* indices,
                                              size_type size,
                                              size_type const* begins,
                                              size_type const* ends,
                                              refinement_counts const* counts,
                                              remaining_bounds* bounds)
{
  auto const run_count           = counts->candidate_starts;
  constexpr size_type tile_items = 1024;
  auto const tile_begin          = static_cast<size_type>(blockIdx.x) * tile_items;
  auto const tile_end            = tile_begin + min(size - tile_begin, tile_items);
  __shared__ size_type first_run;
  __shared__ size_type last_run;
  if (threadIdx.x == 0) {
    cuda::std::tie(first_run, last_run) =
      overlapping_runs(begins, ends, run_count, tile_begin, tile_end);
  }
  __syncthreads();
  if (first_run == last_run) { return; }
  if (last_run - first_run == 1 && begins[first_run] <= tile_begin && ends[first_run] >= tile_end) {
    remaining_bounds local;
    for (auto position = int64_t{tile_begin} + threadIdx.x; position < tile_end;
         position += blockDim.x) {
      local = combine_remaining_bounds{}(local, get_remaining(indices[position]));
    }
    using block_reduce = cub::BlockReduce<remaining_bounds, 256>;
    __shared__ typename block_reduce::TempStorage scratch;
    auto const reduced = block_reduce(scratch).Reduce(local, combine_remaining_bounds{});
    if (threadIdx.x == 0) {
      atomicMin(&bounds[first_run].minimum, reduced.minimum);
      atomicMax(&bounds[first_run].maximum, reduced.maximum);
    }
    return;
  }
  // Tiles crossing run boundaries combine neighbouring lanes of the same run first. Runs are
  // contiguous, so each warp issues about one atomic pair per run it touches instead of per row.
  auto const lane = static_cast<int>(threadIdx.x % warp_size);
  for (auto base = int64_t{tile_begin}; base < tile_end; base += blockDim.x) {
    auto const position = base + threadIdx.x;
    auto const slot     = position < tile_end ? find_run_slot(static_cast<size_type>(position),
                                                          begins + first_run,
                                                          ends + first_run,
                                                          last_run - first_run)
                                              : invalid_index;
    auto local = slot == invalid_index ? remaining_bounds{} : get_remaining(indices[position]);
    auto const peers = __match_any_sync(0xffff'ffffu, slot);
    for (auto offset = 1; offset < warp_size; offset *= 2) {
      auto const other = remaining_bounds{__shfl_down_sync(0xffff'ffffu, local.minimum, offset),
                                          __shfl_down_sync(0xffff'ffffu, local.maximum, offset)};
      if (lane + offset < warp_size && ((peers >> (lane + offset)) & 1u)) {
        local = combine_remaining_bounds{}(local, other);
      }
    }
    if (slot != invalid_index && lane == cuda::std::countr_zero(peers)) {
      atomicMin(&bounds[first_run + slot].minimum, local.minimum);
      atomicMax(&bounds[first_run + slot].maximum, local.maximum);
    }
  }
}

constexpr int mark_block_size       = 256;
constexpr int mark_items_per_thread = 8;

/// Endpoint counts a mark CTA publishes for its successors: begins, ends, then a status.
struct endpoint_tile {
  static constexpr int end_shift    = 31;
  static constexpr int status_shift = 62;
  static constexpr auto count_mask  = (std::uint64_t{1} << end_shift) - 1;

  __device__ static std::uint64_t pack(size_type begins, size_type ends)
  {
    return static_cast<std::uint64_t>(begins) | (static_cast<std::uint64_t>(ends) << end_shift);
  }
  __device__ static size_type begins(std::uint64_t tile)
  {
    return static_cast<size_type>(tile & count_mask);
  }
  __device__ static size_type ends(std::uint64_t tile)
  {
    return static_cast<size_type>((tile >> end_shift) & count_mask);
  }
};

/**
 * @brief Lists tied-run begins and ends in position order.
 *
 * Each CTA finds its output offsets by decoupled look-back over its predecessors' published
 * endpoint counts, so begins and ends come out already paired without a sort or scan. Tile
 * statuses alternate meaning with @p round parity: the previous round leaves every tile
 * inclusive, which reads as not yet published in the next round, so tiles need no reset.
 */
CUDF_KERNEL void mark_tied_run_endpoints(std::uint64_t const* sorted_keys,
                                         size_type size,
                                         size_type const* previous_begins,
                                         size_type const* previous_ends,
                                         size_type previous_run_count,
                                         std::uint8_t const* previous_varies,
                                         std::uint64_t* tiles,
                                         int round,
                                         size_type* begins,
                                         size_type* ends,
                                         remaining_bounds* bounds,
                                         refinement_counts* counts)
{
  constexpr int block_warps = mark_block_size / warp_size;
  constexpr int tile_warps  = block_warps * mark_items_per_thread;
  __shared__ std::uint64_t warp_counts[tile_warps];
  __shared__ std::uint64_t block_offset;
  auto const lane = static_cast<int>(threadIdx.x % warp_size);
  auto const warp = static_cast<int>(threadIdx.x / warp_size);
  auto const tile_begin =
    static_cast<int64_t>(blockIdx.x) * mark_block_size * mark_items_per_thread;
  auto begin_mask = 0u;
  auto end_mask   = 0u;
  for (auto item = 0; item < mark_items_per_thread; ++item) {
    auto const row      = tile_begin + item * mark_block_size + threadIdx.x;
    auto const position = static_cast<size_type>(row);
    auto segment_begin  = size_type{};
    auto segment_end    = size_type{};
    auto begins_tie     = false;
    auto ends_tie       = false;
    if (row < size && find_containing_run(position,
                                          previous_begins,
                                          previous_ends,
                                          previous_run_count,
                                          size,
                                          segment_begin,
                                          segment_end)) {
      // The segmented sort leaves runs with one key unsorted, so their output keys are stale.
      if (previous_run_count > 0 &&
          previous_varies[find_run_slot(
            position, previous_begins, previous_ends, previous_run_count)] == 0) {
        begins_tie = position == segment_begin;
        ends_tie   = position + 1 == segment_end;
      } else {
        begins_tie =
          position + 1 < segment_end && sorted_keys[position] == sorted_keys[position + 1] &&
          (position == segment_begin || sorted_keys[position - 1] != sorted_keys[position]);
        ends_tie =
          position > segment_begin && sorted_keys[position - 1] == sorted_keys[position] &&
          (position + 1 == segment_end || sorted_keys[position] != sorted_keys[position + 1]);
      }
    }
    begin_mask |= static_cast<unsigned>(begins_tie) << item;
    end_mask |= static_cast<unsigned>(ends_tie) << item;
    auto const begin_bits = __ballot_sync(0xffff'ffffu, begins_tie);
    auto const end_bits   = __ballot_sync(0xffff'ffffu, ends_tie);
    if (lane == 0) {
      warp_counts[item * block_warps + warp] =
        endpoint_tile::pack(cuda::std::popcount(begin_bits), cuda::std::popcount(end_bits));
    }
  }
  __syncthreads();

  if (warp == 0) {
    // Each lane scans consecutive warp counts, in row order.
    constexpr int per_lane = tile_warps / warp_size;
    static_assert(per_lane * warp_size == tile_warps);
    std::uint64_t local[per_lane];
    auto total = std::uint64_t{};
    for (auto i = 0; i < per_lane; ++i) {
      local[i] = warp_counts[per_lane * lane + i];
      total += local[i];
    }
    for (auto offset = 1; offset < warp_size; offset *= 2) {
      auto const other = __shfl_up_sync(0xffff'ffffu, total, offset);
      if (lane >= offset) { total += other; }
    }
    auto running = total;
    for (auto i = per_lane - 1; i >= 0; --i) {
      running -= local[i];
      warp_counts[per_lane * lane + i] = running;
    }
    total = __shfl_sync(0xffff'ffffu, total, warp_size - 1);

    auto const odd       = static_cast<std::uint64_t>(round & 1);
    auto const partial   = (1 + 2 * odd) << endpoint_tile::status_shift;
    auto const inclusive = (2 * (1 - odd)) << endpoint_tile::status_shift;
    auto const status    = [&](std::uint64_t tile) { return tile & (std::uint64_t{3} << 62); };
    auto* published      = reinterpret_cast<std::uint64_t volatile*>(tiles);
    auto const tile      = static_cast<int>(blockIdx.x);
    auto exclusive       = std::uint64_t{};
    if (lane == 0) { published[tile] = total | (tile == 0 ? inclusive : partial); }
    for (auto window = tile; window > 0; window -= warp_size) {
      auto const predecessor = window - 1 - lane;
      auto value             = predecessor >= 0 ? published[predecessor] : inclusive;
      while (__any_sync(0xffff'ffffu, status(value) != partial && status(value) != inclusive)) {
        if (status(value) != partial && status(value) != inclusive) {
          value = published[predecessor];
        }
      }
      auto const done = __ballot_sync(0xffff'ffffu, status(value) == inclusive);
      auto const last = done != 0 ? cuda::std::countr_zero(done) : warp_size - 1;
      auto sum        = lane <= last ? value & ~(std::uint64_t{3} << 62) : std::uint64_t{};
      for (auto offset = warp_size / 2; offset > 0; offset /= 2) {
        sum += __shfl_xor_sync(0xffff'ffffu, sum, offset);
      }
      exclusive += sum;
      if (done != 0) { break; }
    }
    if (lane == 0) {
      if (tile > 0) { published[tile] = (exclusive + total) | inclusive; }
      block_offset = exclusive;
      if (tile + 1 == static_cast<int>(gridDim.x)) {
        counts->candidate_starts = endpoint_tile::begins(exclusive + total);
        counts->candidate_ends   = endpoint_tile::ends(exclusive + total);
      }
    }
  }
  __syncthreads();

  auto const below = (1u << lane) - 1;
  for (auto item = 0; item < mark_items_per_thread; ++item) {
    auto const begins_tie = ((begin_mask >> item) & 1u) != 0;
    auto const ends_tie   = ((end_mask >> item) & 1u) != 0;
    auto const begin_bits = __ballot_sync(0xffff'ffffu, begins_tie);
    auto const end_bits   = __ballot_sync(0xffff'ffffu, ends_tie);
    auto const position = static_cast<size_type>(tile_begin + item * mark_block_size + threadIdx.x);
    auto const base     = block_offset + warp_counts[item * block_warps + warp];
    if (begins_tie) {
      auto const rank = endpoint_tile::begins(base) + cuda::std::popcount(begin_bits & below);
      bounds[rank]    = remaining_bounds{};
      begins[rank]    = position;
    }
    if (ends_tie) {
      ends[endpoint_tile::ends(base) + cuda::std::popcount(end_bits & below)] = position + 1;
    }
  }
}

template <bool eliminate_exact_duplicates>
CUDF_KERNEL void classify_tied_runs(remaining_bounds const* bounds,
                                    column_device_view strings,
                                    size_type const* indices,
                                    size_type const* candidate_begins,
                                    size_type const* candidate_ends,
                                    size_type byte_offset,
                                    bool last_pass,
                                    size_type* continuing_begins,
                                    size_type* continuing_ends,
                                    size_type* final_begins,
                                    size_type* final_ends,
                                    size_type* final_prefix_bytes,
                                    refinement_counts* refinement,
                                    finish_counts* finish)
{
  // Exact-duplicate verification reads every row with a CTA per run; classification alone needs
  // one thread per run.
  auto const run = static_cast<size_type>(
    eliminate_exact_duplicates ? blockIdx.x : cudf::detail::grid_1d::global_thread_id());
  auto const leader = !eliminate_exact_duplicates || threadIdx.x == 0;
  if (run >= refinement->candidate_starts) { return; }
  auto const begin = candidate_begins[run];
  auto const end   = candidate_ends[run];

  auto const minimum_bytes = bounds[run].minimum;
  auto const maximum_bytes = bounds[run].maximum;
  using block_reduce       = cub::BlockReduce<size_type, 256>;
  __shared__ typename block_reduce::TempStorage reduction_storage;

  auto const full_chunk    = minimum_bytes >= radix_prefix_bytes;
  auto const proven_prefix = full_chunk ? byte_offset + radix_prefix_bytes : byte_offset;
  if (maximum_bytes <= radix_prefix_bytes && minimum_bytes == maximum_bytes) { return; }

  if (full_chunk && !last_pass && end - begin >= radix_run_min) {
    if (!leader) { return; }
    auto const slot         = atomicAdd(&refinement->continuing_runs, size_type{1});
    continuing_begins[slot] = begin;
    continuing_ends[slot]   = end;
    if (end - begin >= large_run_min) {
      auto const large = atomicAdd(&refinement->large_runs, size_type{1});
      if (large < maximum_large_runs) {
        refinement->large_begins[large] = begin;
        refinement->large_ends[large]   = end;
      }
    }
    return;
  }

  if constexpr (eliminate_exact_duplicates) {
    // Only terminal unresolved runs pay for exact verification. Comparing after the proven prefix
    // avoids rereading radix bytes without confusing a short value with a zero-padded longer one.
    auto mismatch = size_type{0};
    for (auto position = begin + static_cast<size_type>(threadIdx.x); position < end;
         position += static_cast<size_type>(blockDim.x)) {
      mismatch |= !strings_equal_after(strings, indices[begin], indices[position], proven_prefix);
    }
    __syncthreads();
    mismatch = block_reduce(reduction_storage).Reduce(mismatch, cuda::maximum<>{});
    if (threadIdx.x != 0 || mismatch == 0) { return; }
  }

  auto const slot          = atomicAdd(&finish->segments, size_type{1});
  auto const len           = end - begin;
  final_begins[slot]       = begin;
  final_ends[slot]         = end;
  final_prefix_bytes[slot] = proven_prefix;
  atomicAdd(&finish->rows, len);
  if (len <= warp_size) {
    atomicAdd(&finish->warp_segments, size_type{1});
  } else {
    auto const seg_chunks = (len + comparison_chunk_size - 1) / comparison_chunk_size;
    atomicAdd(&finish->chunks, seg_chunks);
    if (seg_chunks > 1) { atomicAdd(&finish->merge_chunks, seg_chunks); }
  }
  atomicMax(&finish->max_length, len);
}

/// Bits set in every and in any extracted key; bits outside their difference never reorder keys.
struct key_bit_range {
  unsigned long long all_set{~0ULL};
  unsigned long long any_set{};
};

/// Folds a thread's key bits into the pass-wide range; every thread of the CTA must call this.
__device__ inline void accumulate_key_bits(std::uint64_t all_set,
                                           std::uint64_t any_set,
                                           key_bit_range* range)
{
  using block_reduce = cub::BlockReduce<std::uint64_t, shuffle_block_size>;
  __shared__ typename block_reduce::TempStorage storage;
  all_set = block_reduce(storage).Reduce(all_set, cuda::std::bit_and<>{});
  __syncthreads();
  any_set = block_reduce(storage).Reduce(any_set, cuda::std::bit_or<>{});
  if (threadIdx.x == 0) {
    atomicAnd(&range->all_set, static_cast<unsigned long long>(all_set));
    atomicOr(&range->any_set, static_cast<unsigned long long>(any_set));
  }
}

// CUDA's block pipeline state is intentionally initialized cooperatively in shared memory.
#pragma nv_diag_suppress static_var_with_dynamic_init
template <typename Offset, size_type rows_per_block>
CUDF_KERNEL __launch_bounds__(shuffle_block_size) void make_first_keys(Offset const* offsets,
                                                                       char const* chars,
                                                                       size_type size,
                                                                       std::uint64_t* keys,
                                                                       std::uint8_t* byte_counts,
                                                                       key_bit_range* bit_range)
{
  __shared__ __align__(16) Offset shared_offsets[rows_per_block + 1];
  __shared__ __align__(16) char shared_chars[shuffle_copy_bytes * shuffle_pipeline_stages];
  __shared__
    cuda::pipeline_shared_state<cuda::thread_scope::thread_scope_block, shuffle_pipeline_stages>
      pipeline_state;

  auto const block       = cooperative_groups::this_thread_block();
  auto pipeline          = cuda::make_pipeline(block, &pipeline_state);
  auto const block_begin = static_cast<size_type>(blockIdx.x) * rows_per_block;
  auto const block_size  = min(rows_per_block, size - block_begin);
  for (auto index = static_cast<size_type>(threadIdx.x); index <= block_size;
       index += static_cast<size_type>(blockDim.x)) {
    shared_offsets[index] = offsets[block_begin + index];
  }
  block.sync();

  auto const chars_begin = static_cast<Offset>(shared_offsets[0] & ~Offset{15});
  auto const chars_end   = shared_offsets[block_size];
  // A large-offset column can span more than INT32_MAX bytes within one CTA even when each
  // individual string fits size_type. Keep window arithmetic in the offsets' representation.
  auto const char_count = chars_end - chars_begin;
  auto const iterations = max(size_type{1},
                              static_cast<size_type>(char_count / shuffle_copy_bytes +
                                                     (char_count % shuffle_copy_bytes != 0)));
  auto next_copy        = size_type{0};

  auto issue_copy = [&](size_type stage) {
    auto const copied = Offset{next_copy} * shuffle_copy_bytes;
    auto const bytes =
      static_cast<size_type>(min(Offset{shuffle_copy_bytes}, max(Offset{0}, char_count - copied)));
    pipeline.producer_acquire();
    if (bytes == shuffle_copy_bytes) {
      // An explicit alignment proof enables the source's sixteen-byte vector copies for full
      // stages. Tail copies cannot make the same guarantee.
      cuda::memcpy_async(block,
                         reinterpret_cast<int4*>(shared_chars + stage * shuffle_copy_bytes),
                         reinterpret_cast<int4 const*>(chars + chars_begin + copied),
                         cuda::aligned_size_t<16>{static_cast<std::size_t>(bytes)},
                         pipeline);
    } else {
      cuda::memcpy_async(block,
                         shared_chars + stage * shuffle_copy_bytes,
                         chars + chars_begin + copied,
                         static_cast<std::size_t>(bytes),
                         pipeline);
    }
    pipeline.producer_commit();
    ++next_copy;
  };
  issue_copy(0);

  auto local_row  = static_cast<size_type>(threadIdx.x);
  auto byte       = size_type{0};
  auto key        = std::uint64_t{0};
  auto all_set    = ~std::uint64_t{0};
  auto any_set    = std::uint64_t{0};
  auto skip_empty = [&] {
    while (local_row < block_size && shared_offsets[local_row] == shared_offsets[local_row + 1]) {
      keys[block_begin + local_row]        = 0;
      byte_counts[block_begin + local_row] = 0;
      all_set                              = 0;
      local_row += static_cast<size_type>(blockDim.x);
    }
  };
  skip_empty();

  for (auto iteration = size_type{0}; iteration < iterations; ++iteration) {
    auto const current_stage = iteration % shuffle_pipeline_stages;
    if (next_copy < iterations) { issue_copy(next_copy % shuffle_pipeline_stages); }
    pipeline.consumer_wait();
    auto const window_begin = Offset{iteration} * shuffle_copy_bytes;
    auto const window_end =
      window_begin + min(Offset{shuffle_copy_bytes}, char_count - window_begin);

    while (local_row < block_size) {
      auto const row_begin = shared_offsets[local_row] - chars_begin;
      auto const row_size =
        static_cast<size_type>(shared_offsets[local_row + 1] - shared_offsets[local_row]);
      auto const key_size = min(size_type{8}, row_size);
      if (row_begin + byte >= window_end) { break; }
      if (byte == 0 && key_size == radix_prefix_bytes && row_begin + key_size <= window_end) {
        auto const aligned_begin = row_begin & ~(radix_prefix_bytes - 1);
        auto const shift         = static_cast<unsigned int>((row_begin - aligned_begin) * 8);
        if (window_end - aligned_begin >= radix_prefix_bytes * (shift == 0 ? 1 : 2)) {
          auto const* words = reinterpret_cast<std::uint64_t const*>(
            shared_chars + current_stage * shuffle_copy_bytes + aligned_begin - window_begin);
          auto word = words[0] >> shift;
          if (shift != 0) { word |= words[1] << (64 - shift); }
          key  = cuda::std::byteswap(word);
          byte = key_size;
        }
      }
      while (byte < key_size && row_begin + byte < window_end) {
        key = (key << 8) |
              static_cast<unsigned char>(
                shared_chars[current_stage * shuffle_copy_bytes + row_begin + byte - window_begin]);
        ++byte;
      }
      if (byte != key_size) { break; }
      key                           = key << (8 * (8 - key_size));
      keys[block_begin + local_row] = key;
      all_set &= key;
      any_set |= key;
      byte_counts[block_begin + local_row] =
        static_cast<std::uint8_t>(min(row_size, radix_prefix_bytes + 1));
      local_row += static_cast<size_type>(blockDim.x);
      byte = 0;
      key  = 0;
      skip_empty();
    }
    pipeline.consumer_release();
  }
  accumulate_key_bits(all_set, any_set, bit_range);
}
#pragma nv_diag_default static_var_with_dynamic_init

template <typename Offset>
__device__ inline std::uint64_t load_prefix_word(char const* chars,
                                                 Offset start,
                                                 size_type rem_bytes,
                                                 Offset chars_limit)
{
  auto const key_size = min(radix_prefix_bytes, rem_bytes);
  if (key_size == 0) { return 0; }
  if (key_size == radix_prefix_bytes) {
    auto const aligned_start = start & ~Offset{radix_prefix_bytes - 1};
    auto const shift         = static_cast<unsigned int>((start - aligned_start) * 8);
    auto const* words        = reinterpret_cast<std::uint64_t const*>(chars + aligned_start);
    auto native_word         = words[0] >> shift;
    if (shift != 0) {
      // Reading a complete aligned word is safe only inside the chars allocation; a final
      // misaligned string may require tail-byte loads instead of overreading past chars_limit.
      if (chars_limit - aligned_start >= Offset{2 * radix_prefix_bytes}) {
        native_word |= words[1] << (64 - shift);
      } else {
        auto const loaded = radix_prefix_bytes - static_cast<size_type>(shift / 8);
        for (auto byte = loaded; byte < radix_prefix_bytes; ++byte) {
          native_word |= std::uint64_t{static_cast<unsigned char>(chars[start + byte])}
                         << (8 * byte);
        }
      }
    }
    return cuda::std::byteswap(native_word);
  }
  std::uint64_t key = 0;
  for (size_type byte = 0; byte < key_size; ++byte) {
    key = (key << 8) | static_cast<unsigned char>(chars[start + byte]);
  }
  return key << (8 * (radix_prefix_bytes - key_size));
}

template <typename Offset>
CUDF_KERNEL void make_subsequent_keys(Offset const* offsets,
                                      char const* chars,
                                      size_type strings_offset,
                                      size_type const* indices,
                                      size_type const* run_begins,
                                      size_type const* run_ends,
                                      size_type num_runs,
                                      std::uint64_t* keys,
                                      std::uint8_t* byte_counts,
                                      size_type valid_size,
                                      size_type col_size,
                                      size_type byte_offset,
                                      size_type rows_per_block,
                                      key_bit_range* bit_range,
                                      std::uint8_t* run_varies)
{
  auto const block_begin = static_cast<size_type>(blockIdx.x) * rows_per_block;
  auto const block_rows  = min(rows_per_block, valid_size - block_begin);
  auto const block_end   = block_begin + block_rows;
  auto const lane        = static_cast<size_type>(threadIdx.x);
  auto const threads     = static_cast<size_type>(blockDim.x);
  __shared__ size_type first_run;
  __shared__ size_type last_run;
  __shared__ __align__(16) size_type block_indices[strings_per_shuffle_cta];
  if (lane == 0) {
    cuda::std::tie(first_run, last_run) =
      overlapping_runs(run_begins, run_ends, num_runs, block_begin, block_end);
  }
  __syncthreads();
  if (num_runs > 0 && first_run == last_run) { return; }

  // The source amortizes each CTA over 2,048 rows. Shared index staging and a block-local run
  // interval avoid launching a CTA per 256 rows and searching every run for every input row.
  if (block_rows == rows_per_block) {
    auto const* input_vectors = reinterpret_cast<int4 const*>(indices + block_begin);
    auto* shared_vectors      = reinterpret_cast<int4*>(block_indices);
    for (auto index = lane; index < rows_per_block / 4; index += threads) {
      shared_vectors[index] = input_vectors[index];
    }
  } else {
    for (auto index = lane; index < block_rows; index += threads) {
      block_indices[index] = indices[block_begin + index];
    }
  }
  __syncthreads();

  auto const chars_limit = offsets[strings_offset + col_size];
  auto all_set           = ~std::uint64_t{0};
  auto any_set           = std::uint64_t{0};
  for (auto local_row = lane; local_row < block_rows; local_row += threads) {
    auto const position = block_begin + local_row;
    auto const slot =
      num_runs > 0 ? find_run_slot(
                       position, run_begins + first_run, run_ends + first_run, last_run - first_run)
                   : invalid_index;
    if (num_runs > 0 && slot == invalid_index) { continue; }
    auto const row       = block_indices[local_row];
    auto const row_begin = offsets[strings_offset + row];
    auto const row_end   = offsets[strings_offset + row + 1];
    auto const remaining = static_cast<size_type>(
      row_end - row_begin > byte_offset ? row_end - row_begin - byte_offset : Offset{0});
    byte_counts[row] = static_cast<std::uint8_t>(min(radix_prefix_bytes + 1, remaining));
    auto const key   = load_prefix_word(chars, row_begin + byte_offset, remaining, chars_limit);
    keys[position]   = key;
    // A run whose keys all match its first row's key is already sorted for this pass.
    if (num_runs > 0 && run_varies[first_run + slot] == 0) {
      auto const leader       = indices[run_begins[first_run + slot]];
      auto const leader_begin = offsets[strings_offset + leader];
      auto const leader_size  = offsets[strings_offset + leader + 1] - leader_begin;
      auto const leader_key   = load_prefix_word(
        chars,
        leader_begin + byte_offset,
        static_cast<size_type>(leader_size > byte_offset ? leader_size - byte_offset : Offset{0}),
        chars_limit);
      if (leader_key != key) { run_varies[first_run + slot] = 1; }
    }
    all_set &= key;
    any_set |= key;
  }
  accumulate_key_bits(all_set, any_set, bit_range);
}

/**
 * @brief Reduces into `shared_prefix` the fewest leading bytes any active row shares with the
 * first row of its run.
 *
 * Bytes before `byte_offset` are already known to match. Callers only skip passes when at least
 * two more words match, so once any CTA disproves that, the rest exit without reading strings.
 */
template <typename Offset>
CUDF_KERNEL void reduce_run_shared_prefix(Offset const* offsets,
                                          char const* chars,
                                          size_type const* indices,
                                          size_type const* run_begins,
                                          size_type const* run_ends,
                                          size_type num_runs,
                                          size_type valid_size,
                                          size_type col_size,
                                          size_type byte_offset,
                                          size_type* shared_prefix)
{
  auto const observed = *static_cast<size_type volatile*>(shared_prefix);
  if (__syncthreads_or(observed < byte_offset + 2 * radix_prefix_bytes)) { return; }
  auto const position = static_cast<size_type>(cudf::detail::grid_1d::global_thread_id());
  auto run_begin      = size_type{};
  auto run_end        = size_type{};
  auto shared         = maximum_string_size;
  if (position < valid_size &&
      find_containing_run(
        position, run_begins, run_ends, num_runs, valid_size, run_begin, run_end) &&
      position != run_begin) {
    auto const chars_limit = offsets[col_size];
    auto const lhs         = offsets[indices[run_begin]];
    auto const rhs         = offsets[indices[position]];
    auto const limit       = min(static_cast<size_type>(offsets[indices[run_begin] + 1] - lhs),
                           static_cast<size_type>(offsets[indices[position] + 1] - rhs));
    auto const cap         = min(limit, observed);
    auto byte              = byte_offset;
    for (; byte < cap; byte += radix_prefix_bytes) {
      auto const lhs_word = load_prefix_word(chars, lhs + byte, limit - byte, chars_limit);
      auto const rhs_word = load_prefix_word(chars, rhs + byte, limit - byte, chars_limit);
      if (lhs_word != rhs_word) {
        byte += cuda::std::countl_zero(lhs_word ^ rhs_word) / 8;
        break;
      }
    }
    shared = min(byte, limit);
  }
  using block_reduce = cub::BlockReduce<size_type, 256>;
  __shared__ typename block_reduce::TempStorage storage;
  auto const reduced = block_reduce(storage).Reduce(shared, cuda::minimum<>{});
  if (threadIdx.x == 0 && reduced < maximum_string_size) { atomicMin(shared_prefix, reduced); }
}

struct valid_row_predicate {
  __device__ bool operator()(size_type row) const { return not strings.is_null(row); }
  column_device_view strings;
};

struct null_row_predicate {
  __device__ bool operator()(size_type row) const { return strings.is_null(row); }
  column_device_view strings;
};

struct comparison_value {
  std::uint64_t sfx_key;
  size_type row;
  size_type bytes;
};

template <typename Offset>
__device__ comparison_value load_comparison_value(size_type row,
                                                  size_type known_prefix_bytes,
                                                  Offset chars_limit,
                                                  Offset const* offsets,
                                                  char const* chars)
{
  if (row == invalid_index) { return {0, row, 0}; }
  auto const begin = offsets[row];
  auto const bytes = static_cast<size_type>(offsets[row + 1] - begin) - known_prefix_bytes;
  return {load_prefix_word(chars, begin + known_prefix_bytes, bytes, chars_limit), row, bytes};
}

template <bool ascending, typename Offset>
__device__ inline bool tail_string_less(size_type lhs_row,
                                        Offset lhs_begin,
                                        size_type lhs_bytes,
                                        size_type rhs_row,
                                        Offset rhs_begin,
                                        size_type rhs_bytes,
                                        size_type known_prefix_bytes,
                                        char const* chars)
{
  if (lhs_bytes <= radix_prefix_bytes || rhs_bytes <= radix_prefix_bytes) {
    if (lhs_bytes != rhs_bytes) {
      return ascending ? lhs_bytes < rhs_bytes : rhs_bytes < lhs_bytes;
    }
    return lhs_row < rhs_row;
  }
  auto const skip   = known_prefix_bytes + radix_prefix_bytes;
  auto const l_tail = lhs_bytes - radix_prefix_bytes;
  auto const r_tail = rhs_bytes - radix_prefix_bytes;
  auto const common = min(l_tail, r_tail);
  auto const cmp    = string_view{chars + lhs_begin + skip, common}.compare(
    string_view{chars + rhs_begin + skip, common});
  if (cmp != 0) { return ascending ? cmp < 0 : cmp > 0; }
  if (l_tail != r_tail) { return ascending ? l_tail < r_tail : r_tail < l_tail; }
  return lhs_row < rhs_row;
}

template <bool ascending, typename Offset>
__device__ bool suffix_tie_less(size_type lhs_row,
                                size_type rhs_row,
                                size_type known_prefix_bytes,
                                Offset const* offsets,
                                char const* chars)
{
  auto const lhs_begin = offsets[lhs_row];
  auto const rhs_begin = offsets[rhs_row];
  auto const lhs_bytes =
    static_cast<size_type>(offsets[lhs_row + 1] - lhs_begin) - known_prefix_bytes;
  auto const rhs_bytes =
    static_cast<size_type>(offsets[rhs_row + 1] - rhs_begin) - known_prefix_bytes;
  return tail_string_less<ascending>(
    lhs_row, lhs_begin, lhs_bytes, rhs_row, rhs_begin, rhs_bytes, known_prefix_bytes, chars);
}

template <bool ascending, typename Offset>
__device__ bool stable_valid_string_less(comparison_value lhs,
                                         comparison_value rhs,
                                         size_type known_prefix_bytes,
                                         Offset const* offsets,
                                         char const* chars)
{
  if (lhs.sfx_key != rhs.sfx_key) {
    return ascending ? lhs.sfx_key < rhs.sfx_key : lhs.sfx_key > rhs.sfx_key;
  }
  if (lhs.bytes <= radix_prefix_bytes || rhs.bytes <= radix_prefix_bytes) {
    if (lhs.bytes != rhs.bytes) {
      return ascending ? lhs.bytes < rhs.bytes : rhs.bytes < lhs.bytes;
    }
    return lhs.row < rhs.row;
  }
  return tail_string_less<ascending>(lhs.row,
                                     offsets[lhs.row],
                                     lhs.bytes,
                                     rhs.row,
                                     offsets[rhs.row],
                                     rhs.bytes,
                                     known_prefix_bytes,
                                     chars);
}

template <bool ascending, typename Offset>
__device__ bool stable_string_less(comparison_value lhs,
                                   comparison_value rhs,
                                   size_type known_prefix_bytes,
                                   Offset const* offsets,
                                   char const* chars)
{
  if (lhs.row == invalid_index) { return false; }
  if (rhs.row == invalid_index) { return true; }
  return stable_valid_string_less<ascending>(lhs, rhs, known_prefix_bytes, offsets, chars);
}

/**
 * @brief Advances a segment's proven prefix past every 8-byte word its rows share.
 *
 * Bitonic comparisons that tie on the cached key reread the tail from global memory. When every
 * row of a segment caches the same key and continues past it, those bytes cannot order the rows,
 * so the cached key moves to the next word instead. `all_share` must be a group-wide vote.
 */
template <typename Offset, typename LeaderKey, typename AllShare>
__device__ inline comparison_value advance_shared_prefix(comparison_value value,
                                                         size_type& known_prefix_bytes,
                                                         Offset chars_limit,
                                                         Offset const* offsets,
                                                         char const* chars,
                                                         LeaderKey leader_key,
                                                         AllShare all_share)
{
  while (true) {
    auto const leader = leader_key(value.sfx_key);
    if (!all_share(value.row == invalid_index ||
                   (value.sfx_key == leader && value.bytes > radix_prefix_bytes))) {
      return value;
    }
    known_prefix_bytes += radix_prefix_bytes;
    value = load_comparison_value(value.row, known_prefix_bytes, chars_limit, offsets, chars);
  }
}

template <typename Offset>
__device__ inline comparison_value advance_shared_prefix_warp(comparison_value value,
                                                              size_type& known_prefix_bytes,
                                                              Offset chars_limit,
                                                              Offset const* offsets,
                                                              char const* chars)
{
  return advance_shared_prefix(
    value,
    known_prefix_bytes,
    chars_limit,
    offsets,
    chars,
    [](std::uint64_t key) { return __shfl_sync(0xffffffffu, key, 0); },
    [](bool share) { return __all_sync(0xffffffffu, share); });
}

template <typename Offset>
__device__ inline comparison_value advance_shared_prefix_cta(comparison_value value,
                                                             size_type& known_prefix_bytes,
                                                             Offset chars_limit,
                                                             Offset const* offsets,
                                                             char const* chars)
{
  __shared__ std::uint64_t leader;
  return advance_shared_prefix(
    value,
    known_prefix_bytes,
    chars_limit,
    offsets,
    chars,
    [&](std::uint64_t key) {
      if (threadIdx.x == 0) { leader = key; }
      __syncthreads();
      return leader;
    },
    [](bool share) { return __syncthreads_and(share) != 0; });
}

struct alignas(16) finish_chunk_descriptor {
  size_type seg_begin;
  size_type seg_end;
  size_type chunk_idx;
  size_type prefix_bytes;
};

__host__ __device__ constexpr size_type merge_passes_for_chunks(size_type chunk_count)
{
  size_type passes = 0;
  for (size_type width = 1; width < chunk_count; width <<= 1) {
    ++passes;
  }
  return passes;
}

CUDF_KERNEL void expand_finish_chunks(size_type const* final_begins,
                                      size_type const* final_ends,
                                      size_type const* final_prefix_bytes,
                                      size_type num_segments,
                                      size_type* chunk_cursor,
                                      size_type* merge_cursor,
                                      finish_chunk_descriptor* chunks,
                                      finish_chunk_descriptor* merge_chunks)
{
  auto const segment = cudf::detail::grid_1d::global_thread_id();
  if (segment >= num_segments) { return; }
  auto const seg_begin = final_begins[segment];
  auto const seg_end   = final_ends[segment];
  auto const seg_len   = seg_end - seg_begin;
  if (seg_len <= warp_size) { return; }
  auto const prefix      = final_prefix_bytes[segment];
  auto const chunk_count = (seg_len + comparison_chunk_size - 1) / comparison_chunk_size;
  auto const base_slot   = atomicAdd(chunk_cursor, chunk_count);
  auto const merge_base =
    (merge_chunks != chunks && chunk_count > 1) ? atomicAdd(merge_cursor, chunk_count) : base_slot;
  for (size_type c = 0; c < chunk_count; ++c) {
    auto const desc       = finish_chunk_descriptor{seg_begin, seg_end, c, prefix};
    chunks[base_slot + c] = desc;
    if (merge_chunks != chunks && chunk_count > 1) { merge_chunks[merge_base + c] = desc; }
  }
}

template <bool ascending, typename Offset>
__device__ inline comparison_value bitonic_step_warp(comparison_value my_val,
                                                     size_type sequence,
                                                     size_type stride,
                                                     size_type sort_limit,
                                                     size_type lane,
                                                     size_type known_prefix_bytes,
                                                     Offset const* offsets,
                                                     char const* chars)
{
  comparison_value const peer_val{__shfl_xor_sync(0xffffffffu, my_val.sfx_key, stride),
                                  __shfl_xor_sync(0xffffffffu, my_val.row, stride),
                                  __shfl_xor_sync(0xffffffffu, my_val.bytes, stride)};
  if (lane < sort_limit) {
    bool const want_min = ((lane & sequence) == 0) == ((lane & stride) == 0);
    bool const take_peer =
      want_min
        ? stable_string_less<ascending>(peer_val, my_val, known_prefix_bytes, offsets, chars)
        : stable_string_less<ascending>(my_val, peer_val, known_prefix_bytes, offsets, chars);
    if (take_peer) { my_val = peer_val; }
  }
  return my_val;
}

template <bool ascending, typename Offset>
CUDF_KERNEL __launch_bounds__(256) void bitonic_sort_warp_segments(
  size_type* indices,
  size_type const* final_begins,
  size_type const* final_ends,
  size_type const* final_prefix_bytes,
  size_type num_segments,
  size_type col_size,
  Offset const* offsets,
  char const* chars)
{
  auto const seg =
    static_cast<size_type>(blockIdx.x * (blockDim.x / warp_size) + threadIdx.x / warp_size);
  if (seg >= num_segments) { return; }
  auto const begin  = final_begins[seg];
  auto const length = final_ends[seg] - begin;
  if (length <= 1 || length > warp_size) { return; }

  auto const lane         = static_cast<size_type>(threadIdx.x & (warp_size - 1));
  auto known_prefix_bytes = final_prefix_bytes[seg];
  auto const chars_limit  = offsets[col_size];
  auto my_val = load_comparison_value(lane < length ? indices[begin + lane] : invalid_index,
                                      known_prefix_bytes,
                                      chars_limit,
                                      offsets,
                                      chars);
  my_val = advance_shared_prefix_warp(my_val, known_prefix_bytes, chars_limit, offsets, chars);
  for (size_type sequence = 2; (sequence >> 1) < length; sequence <<= 1) {
    for (size_type stride = sequence >> 1; stride > 0; stride >>= 1) {
      my_val = bitonic_step_warp<ascending>(
        my_val, sequence, stride, warp_size, lane, known_prefix_bytes, offsets, chars);
    }
  }
  if (lane < length) { indices[begin + lane] = my_val.row; }
}

template <bool ascending, typename Offset>
__device__ comparison_value bitonic_sort_cta(comparison_value my_val,
                                             comparison_value* smem_vals,
                                             size_type length,
                                             size_type lane,
                                             size_type known_prefix_bytes,
                                             Offset const* offsets,
                                             char const* chars)
{
  auto sort_size = comparison_chunk_size;
  if (length < comparison_chunk_size) {
    sort_size = length - 1;
    sort_size |= sort_size >> 1;
    sort_size |= sort_size >> 2;
    sort_size |= sort_size >> 4;
    sort_size |= sort_size >> 8;
    sort_size |= sort_size >> 16;
    ++sort_size;
  }
  for (size_type sequence = 2; sequence <= sort_size; sequence <<= 1) {
    for (size_type stride = sequence >> 1; stride >= warp_size; stride >>= 1) {
      smem_vals[lane] = my_val;
      __syncthreads();
      if (lane < sort_size) {
        auto const peer_val = smem_vals[lane ^ stride];
        bool const want_min = ((lane & sequence) == 0) == ((lane & stride) == 0);
        bool const take_peer =
          want_min
            ? stable_string_less<ascending>(peer_val, my_val, known_prefix_bytes, offsets, chars)
            : stable_string_less<ascending>(my_val, peer_val, known_prefix_bytes, offsets, chars);
        if (take_peer) { my_val = peer_val; }
      }
      __syncthreads();
    }
    for (size_type stride = min(sequence >> 1, warp_size >> 1); stride > 0; stride >>= 1) {
      my_val = bitonic_step_warp<ascending>(
        my_val, sequence, stride, sort_size, lane, known_prefix_bytes, offsets, chars);
    }
  }
  return my_val;
}

template <bool ascending, typename Offset>
CUDF_KERNEL __launch_bounds__(comparison_chunk_size, 2) void bitonic_sort_single_chunks(
  size_type* indices,
  size_type const* final_begins,
  size_type const* final_ends,
  size_type const* final_prefix_bytes,
  size_type col_size,
  Offset const* offsets,
  char const* chars)
{
  __shared__ comparison_value values[comparison_chunk_size];
  auto const seg          = static_cast<size_type>(blockIdx.x);
  auto const lane         = static_cast<size_type>(threadIdx.x);
  auto const begin        = final_begins[seg];
  auto const length       = final_ends[seg] - begin;
  auto known_prefix_bytes = final_prefix_bytes[seg];
  auto const chars_limit  = offsets[col_size];
  auto my_val = load_comparison_value(lane < length ? indices[begin + lane] : invalid_index,
                                      known_prefix_bytes,
                                      chars_limit,
                                      offsets,
                                      chars);
  my_val = advance_shared_prefix_cta(my_val, known_prefix_bytes, chars_limit, offsets, chars);
  my_val =
    bitonic_sort_cta<ascending>(my_val, values, length, lane, known_prefix_bytes, offsets, chars);
  if (lane < length) { indices[begin + lane] = my_val.row; }
}

template <bool ascending, typename Offset>
CUDF_KERNEL __launch_bounds__(comparison_chunk_size, 2) void bitonic_sort_finish_chunks(
  size_type* primary_indices,
  size_type* alternate_indices,
  std::uint64_t* primary_keys,
  std::uint64_t* alternate_keys,
  finish_chunk_descriptor const* chunks,
  size_type col_size,
  Offset const* offsets,
  char const* chars)
{
  __shared__ comparison_value values[comparison_chunk_size];
  auto const desc         = chunks[blockIdx.x];
  auto const lane         = static_cast<size_type>(threadIdx.x);
  auto const seg_len      = desc.seg_end - desc.seg_begin;
  auto const chunk_count  = (seg_len + comparison_chunk_size - 1) / comparison_chunk_size;
  auto const begin        = desc.seg_begin + desc.chunk_idx * comparison_chunk_size;
  auto const length       = min(comparison_chunk_size, desc.seg_end - begin);
  auto const chars_limit  = offsets[col_size];
  auto known_prefix_bytes = desc.prefix_bytes;
  auto my_val = load_comparison_value(lane < length ? primary_indices[begin + lane] : invalid_index,
                                      known_prefix_bytes,
                                      chars_limit,
                                      offsets,
                                      chars);
  // Merged chunks compare cached keys across chunks, so only lone chunks may advance the prefix.
  if (chunk_count == 1) {
    my_val = advance_shared_prefix_cta(my_val, known_prefix_bytes, chars_limit, offsets, chars);
  }
  my_val =
    bitonic_sort_cta<ascending>(my_val, values, length, lane, known_prefix_bytes, offsets, chars);
  if (lane < length) {
    auto const num_passes  = merge_passes_for_chunks(chunk_count);
    auto* dst_rows         = (num_passes & 1) ? alternate_indices : primary_indices;
    dst_rows[begin + lane] = my_val.row;
    if (num_passes > 0) {
      auto* dst_keys         = (num_passes & 1) ? alternate_keys : primary_keys;
      dst_keys[begin + lane] = my_val.sfx_key;
    }
  }
}

template <bool ascending, typename Offset>
__device__ inline bool key_row_less(std::uint64_t lhs_key,
                                    size_type lhs_row,
                                    std::uint64_t rhs_key,
                                    size_type rhs_row,
                                    size_type prefix_bytes,
                                    Offset const* offsets,
                                    char const* chars)
{
  if (lhs_key != rhs_key) { return ascending ? lhs_key < rhs_key : lhs_key > rhs_key; }
  return suffix_tie_less<ascending>(lhs_row, rhs_row, prefix_bytes, offsets, chars);
}

template <bool ascending, typename Offset>
__device__ size_type merge_path_keys(std::uint64_t const* left_keys,
                                     size_type const* left_rows,
                                     size_type left_count,
                                     std::uint64_t const* right_keys,
                                     size_type const* right_rows,
                                     size_type right_count,
                                     size_type diag,
                                     size_type prefix_bytes,
                                     Offset const* offsets,
                                     char const* chars)
{
  auto low  = diag < right_count ? size_type{0} : diag - right_count;
  auto high = min(diag, left_count);
  while (low < high) {
    auto const mid   = low + (high - low) / 2;
    auto const r_idx = diag - 1 - mid;
    if (key_row_less<ascending>(right_keys[r_idx],
                                right_rows[r_idx],
                                left_keys[mid],
                                left_rows[mid],
                                prefix_bytes,
                                offsets,
                                chars)) {
      high = mid;
    } else {
      low = mid + 1;
    }
  }
  return low;
}

template <bool ascending, typename Offset>
__device__ size_type warp_merge_path_keys(std::uint64_t const* left_keys,
                                          size_type const* left_rows,
                                          size_type left_count,
                                          std::uint64_t const* right_keys,
                                          size_type const* right_rows,
                                          size_type right_count,
                                          size_type diag,
                                          size_type prefix_bytes,
                                          size_type wlane,
                                          Offset const* offsets,
                                          char const* chars)
{
  auto low  = diag < right_count ? size_type{0} : diag - right_count;
  auto high = min(diag, left_count);
  while (high - low > warp_size) {
    auto const span       = high - low;
    auto const probe      = low + static_cast<size_type>((std::int64_t{span} * (wlane + 1)) / 33);
    auto const r_idx      = diag - 1 - probe;
    bool const r_lt_l     = key_row_less<ascending>(right_keys[r_idx],
                                                right_rows[r_idx],
                                                left_keys[probe],
                                                left_rows[probe],
                                                prefix_bytes,
                                                offsets,
                                                chars);
    auto const mask       = __ballot_sync(0xffffffffu, r_lt_l);
    auto const first_true = static_cast<size_type>(cuda::std::countr_zero(mask));
    high                  = first_true < warp_size
                              ? low + static_cast<size_type>((std::int64_t{span} * (first_true + 1)) / 33)
                              : high;
    low = first_true > 0 ? low + static_cast<size_type>((std::int64_t{span} * first_true) / 33) + 1
                         : low;
  }
  if (low < high) {
    auto const span = high - low;
    bool r_lt_l     = true;
    if (wlane < span) {
      auto const probe = low + wlane;
      auto const r_idx = diag - 1 - probe;
      r_lt_l           = key_row_less<ascending>(right_keys[r_idx],
                                       right_rows[r_idx],
                                       left_keys[probe],
                                       left_rows[probe],
                                       prefix_bytes,
                                       offsets,
                                       chars);
    }
    auto const mask = __ballot_sync(0xffffffffu, r_lt_l);
    low += static_cast<size_type>(cuda::std::countr_zero(mask));
  }
  return low;
}

template <bool ascending, typename Offset>
CUDF_KERNEL __launch_bounds__(comparison_chunk_size, 2) void merge_finish_tiles(
  size_type* primary_indices,
  size_type* alternate_indices,
  std::uint64_t* primary_keys,
  std::uint64_t* alternate_keys,
  finish_chunk_descriptor const* merge_chunks,
  size_type pass,
  Offset const* offsets,
  char const* chars)
{
  __shared__ std::uint64_t smem_keys[comparison_chunk_size];
  __shared__ size_type smem_rows[comparison_chunk_size];
  __shared__ size_type a_bounds[2];

  auto const desc         = merge_chunks[blockIdx.x];
  auto const seg_len      = desc.seg_end - desc.seg_begin;
  auto const chunk_count  = (seg_len + comparison_chunk_size - 1) / comparison_chunk_size;
  auto const total_passes = merge_passes_for_chunks(chunk_count);
  if (pass >= total_passes) { return; }

  auto const lane        = static_cast<size_type>(threadIdx.x);
  auto const rem_passes  = total_passes - pass;
  auto const* src_rows   = (rem_passes & 1) ? alternate_indices : primary_indices;
  auto* dst_rows         = (rem_passes & 1) ? primary_indices : alternate_indices;
  auto const* src_keys   = (rem_passes & 1) ? alternate_keys : primary_keys;
  auto* dst_keys         = (rem_passes & 1) ? primary_keys : alternate_keys;
  auto const tile_offset = desc.chunk_idx * comparison_chunk_size;
  auto const tile_len    = min(comparison_chunk_size, seg_len - tile_offset);
  auto const run_width   = std::int64_t{comparison_chunk_size} << pass;
  auto const pair_width  = 2 * run_width;
  auto const pair_offset =
    static_cast<size_type>((std::int64_t{tile_offset} / pair_width) * pair_width);
  auto const left_begin = desc.seg_begin + pair_offset;
  auto const middle =
    static_cast<size_type>(min(std::int64_t{desc.seg_end}, std::int64_t{left_begin} + run_width));
  auto const right_end =
    static_cast<size_type>(min(std::int64_t{desc.seg_end}, std::int64_t{left_begin} + pair_width));

  if (middle >= right_end) {
    if (lane < tile_len) {
      auto const pos = desc.seg_begin + tile_offset + lane;
      dst_rows[pos]  = src_rows[pos];
      if (rem_passes > 1) { dst_keys[pos] = src_keys[pos]; }
    }
    return;
  }

  auto const n_left  = middle - left_begin;
  auto const n_right = right_end - middle;
  auto const diag0   = tile_offset - pair_offset;
  auto const diag1   = diag0 + tile_len;
  if (lane < 2 * warp_size) {
    auto const wid   = lane / warp_size;
    auto const wlane = lane & (warp_size - 1);
    auto const bound = warp_merge_path_keys<ascending>(src_keys + left_begin,
                                                       src_rows + left_begin,
                                                       n_left,
                                                       src_keys + middle,
                                                       src_rows + middle,
                                                       n_right,
                                                       wid == 0 ? diag0 : diag1,
                                                       desc.prefix_bytes,
                                                       wlane,
                                                       offsets,
                                                       chars);
    if (wlane == 0) { a_bounds[wid] = bound; }
  }
  __syncthreads();

  auto const a0       = a_bounds[0];
  auto const a1       = a_bounds[1];
  auto const b0       = diag0 - a0;
  auto const local_na = a1 - a0;
  auto const local_nb = tile_len - local_na;
  if (lane < tile_len) {
    auto const gpos =
      lane < local_na ? (left_begin + a0 + lane) : (middle + b0 + (lane - local_na));
    smem_keys[lane] = src_keys[gpos];
    smem_rows[lane] = src_rows[gpos];
  }
  __syncthreads();

  if (lane < tile_len) {
    auto const local_a = merge_path_keys<ascending>(smem_keys,
                                                    smem_rows,
                                                    local_na,
                                                    smem_keys + local_na,
                                                    smem_rows + local_na,
                                                    local_nb,
                                                    lane,
                                                    desc.prefix_bytes,
                                                    offsets,
                                                    chars);
    auto const local_b = lane - local_a;
    bool const take_b =
      (local_a >= local_na) ||
      (local_b < local_nb && key_row_less<ascending>(smem_keys[local_na + local_b],
                                                     smem_rows[local_na + local_b],
                                                     smem_keys[local_a],
                                                     smem_rows[local_a],
                                                     desc.prefix_bytes,
                                                     offsets,
                                                     chars));
    auto const chosen_idx = take_b ? (local_na + local_b) : local_a;
    auto const out_pos    = desc.seg_begin + tile_offset + lane;
    dst_rows[out_pos]     = smem_rows[chosen_idx];
    if (rem_passes > 1) { dst_keys[out_pos] = smem_keys[chosen_idx]; }
  }
}

__device__ inline size_type find_interval_slot(size_type value,
                                               size_type const* offsets,
                                               size_type low,
                                               size_type high)
{
  while (low + 1 < high) {
    auto const middle = low + (high - low) / 2;
    if (offsets[middle] <= value) {
      low = middle;
    } else {
      high = middle;
    }
  }
  return low;
}

CUDF_KERNEL void gather_ordered_finish_segments(size_type const* sorted_perm,
                                                size_type const* ends_in,
                                                size_type const* prefixes_in,
                                                size_type const* ordered_begins,
                                                size_type num_segments,
                                                size_type* ordered_ends,
                                                size_type* ordered_prefixes,
                                                size_type* run_lengths)
{
  auto const r = cudf::detail::grid_1d::global_thread_id();
  if (r == 0) { run_lengths[num_segments] = 0; }
  if (r >= num_segments) { return; }
  auto const src = sorted_perm != nullptr ? sorted_perm[r] : r;
  auto const end = ends_in[src];
  auto const pfx = prefixes_in[src];
  if (ordered_ends != nullptr) { ordered_ends[r] = end; }
  if (ordered_prefixes != nullptr) { ordered_prefixes[r] = pfx; }
  run_lengths[r] = end - ordered_begins[r];
}

template <typename Offset>
CUDF_KERNEL void mark_rle_distinct_flat(size_type const* indices,
                                        size_type const* final_begins,
                                        size_type const* final_prefix_bytes,
                                        size_type const* run_flat_offsets,
                                        size_type num_segments,
                                        size_type total_finish_rows,
                                        size_type col_size,
                                        Offset const* offsets,
                                        char const* chars,
                                        size_type* flat_pre_rle_rows,
                                        size_type* distinct_flags)
{
  constexpr size_type tile_items = 1024;
  auto const tile_begin          = static_cast<size_type>(blockIdx.x) * tile_items;
  if (blockIdx.x == 0 && threadIdx.x == 0) { distinct_flags[total_finish_rows] = 0; }
  if (tile_begin >= total_finish_rows) { return; }
  auto const tile_end = tile_begin + min(total_finish_rows - tile_begin, tile_items);

  __shared__ size_type s_r_first;
  __shared__ size_type s_r_last;
  __shared__ size_type s_flat_begin;
  __shared__ size_type s_pos_begin;
  __shared__ size_type s_prefix_bytes;
  if (threadIdx.x == 0) {
    auto const rf = find_interval_slot(tile_begin, run_flat_offsets, 0, num_segments);
    auto const rl = find_interval_slot(tile_end - 1, run_flat_offsets, rf, num_segments);
    s_r_first     = rf;
    s_r_last      = rl;
    if (rf == rl) {
      s_flat_begin   = run_flat_offsets[rf];
      s_pos_begin    = final_begins[rf];
      s_prefix_bytes = final_prefix_bytes[rf];
    }
  }
  __syncthreads();

  auto const rf = s_r_first;
  auto const rl = s_r_last;
  for (auto flat_idx = tile_begin + static_cast<size_type>(threadIdx.x); flat_idx < tile_end;
       flat_idx += static_cast<size_type>(blockDim.x)) {
    size_type local_off;
    size_type pos;
    size_type known_prefix;
    if (rf == rl) {
      local_off    = flat_idx - s_flat_begin;
      pos          = s_pos_begin + local_off;
      known_prefix = s_prefix_bytes;
    } else {
      auto const r = find_interval_slot(flat_idx, run_flat_offsets, rf, rl + 1);
      local_off    = flat_idx - run_flat_offsets[r];
      pos          = final_begins[r] + local_off;
      known_prefix = final_prefix_bytes[r];
    }
    auto const row              = indices[pos];
    flat_pre_rle_rows[flat_idx] = row;
    if (local_off == 0) {
      distinct_flags[flat_idx] = 1;
      continue;
    }
    auto const prev_row  = indices[pos - 1];
    auto const lhs_begin = offsets[prev_row];
    auto const rhs_begin = offsets[row];
    auto const lhs_len   = static_cast<size_type>(offsets[prev_row + 1] - lhs_begin);
    auto const rhs_len   = static_cast<size_type>(offsets[row + 1] - rhs_begin);
    // Most distinct neighbours differ in their first unproven byte, which one load settles.
    bool equal =
      lhs_len == rhs_len && (lhs_len <= known_prefix ||
                             chars[lhs_begin + known_prefix] == chars[rhs_begin + known_prefix]);
    if (lhs_len - known_prefix > radix_prefix_bytes) {
      auto const chars_limit = offsets[col_size];
      for (auto byte = known_prefix; equal && byte < lhs_len; byte += radix_prefix_bytes) {
        equal = load_prefix_word(chars, lhs_begin + byte, lhs_len - byte, chars_limit) ==
                load_prefix_word(chars, rhs_begin + byte, lhs_len - byte, chars_limit);
      }
    } else {
      for (auto byte = known_prefix + 1; equal && byte < lhs_len; ++byte) {
        equal = chars[lhs_begin + byte] == chars[rhs_begin + byte];
      }
    }
    distinct_flags[flat_idx] = equal ? size_type{0} : size_type{1};
  }
}

CUDF_KERNEL void build_compact_segments_and_counts(size_type const* distinct_ranks,
                                                   size_type const* run_flat_offsets,
                                                   size_type num_segments,
                                                   size_type total_finish_rows,
                                                   size_type* compact_offsets,
                                                   finish_counts* compact_finish)
{
  auto const r = cudf::detail::grid_1d::global_thread_id();
  if (r == 0) {
    auto const total_compact      = distinct_ranks[total_finish_rows];
    compact_offsets[num_segments] = total_compact;
    compact_finish->segments      = num_segments;
    compact_finish->rows          = total_compact;
  }
  if (r >= num_segments) { return; }
  auto const c_begin = distinct_ranks[run_flat_offsets[r]];
  auto const c_end   = distinct_ranks[run_flat_offsets[r + 1]];
  compact_offsets[r] = c_begin;
  auto const len     = c_end - c_begin;
  if (len <= warp_size) {
    atomicAdd(&compact_finish->warp_segments, size_type{1});
  } else {
    auto const seg_chunks = (len + comparison_chunk_size - 1) / comparison_chunk_size;
    atomicAdd(&compact_finish->chunks, seg_chunks);
    if (seg_chunks > 1) { atomicAdd(&compact_finish->merge_chunks, seg_chunks); }
  }
  atomicMax(&compact_finish->max_length, len);
}

CUDF_KERNEL void compact_rle_distinct_flat_bitonic(size_type const* flat_pre_rle_rows,
                                                   size_type const* distinct_ranks,
                                                   size_type total_finish_rows,
                                                   size_type total_compact,
                                                   size_type* compact_rows,
                                                   size_type* compact_flat_start,
                                                   size_type* row_to_c)
{
  auto const flat_idx = cudf::detail::grid_1d::global_thread_id();
  if (flat_idx == 0) { compact_flat_start[total_compact] = total_finish_rows; }
  if (flat_idx >= total_finish_rows) { return; }
  auto const c = distinct_ranks[flat_idx];
  if (distinct_ranks[flat_idx + 1] == c) { return; }
  auto const row        = flat_pre_rle_rows[flat_idx];
  compact_rows[c]       = row;
  compact_flat_start[c] = flat_idx;
  row_to_c[row]         = c;
}

struct sorted_row_compact_id {
  size_type const* sorted_rows;
  size_type const* row_to_c;
  __device__ size_type operator()(size_type s) const { return row_to_c[sorted_rows[s]]; }
};

template <typename GetCompactId>
struct sorted_dup_length {
  GetCompactId get_c;
  size_type const* compact_flat_start;
  size_type total_compact;

  __device__ size_type operator()(size_type s) const
  {
    if (s >= total_compact) { return 0; }
    auto const c = get_c(s);
    return compact_flat_start[c + 1] - compact_flat_start[c];
  }
};

template <typename GetCompactId>
CUDF_KERNEL void expand_rle_sorted_flat(GetCompactId get_c,
                                        size_type const* sorted_dup_offsets,
                                        size_type total_compact,
                                        size_type const* compact_flat_start,
                                        size_type const* flat_pre_rle_rows,
                                        size_type const* run_flat_offsets,
                                        size_type const* final_begins,
                                        size_type num_segments,
                                        size_type total_finish_rows,
                                        size_type* indices_out)
{
  constexpr size_type tile_items = 1024;
  auto const tile_begin          = static_cast<size_type>(blockIdx.x) * tile_items;
  if (tile_begin >= total_finish_rows) { return; }
  auto const tile_end = tile_begin + min(total_finish_rows - tile_begin, tile_items);

  __shared__ size_type s_r_first;
  __shared__ size_type s_r_last;
  __shared__ size_type s_s_first;
  __shared__ size_type s_s_last;
  __shared__ size_type s_seg_flat_begin;
  __shared__ size_type s_seg_pos_begin;
  __shared__ size_type s_grp_dup_begin;
  __shared__ size_type s_grp_flat_src;
  if (threadIdx.x == 0) {
    auto const rf = find_interval_slot(tile_begin, run_flat_offsets, 0, num_segments);
    auto const rl = find_interval_slot(tile_end - 1, run_flat_offsets, rf, num_segments);
    auto const sf = find_interval_slot(tile_begin, sorted_dup_offsets, 0, total_compact);
    auto const sl = find_interval_slot(tile_end - 1, sorted_dup_offsets, sf, total_compact);
    s_r_first     = rf;
    s_r_last      = rl;
    s_s_first     = sf;
    s_s_last      = sl;
    if (rf == rl) {
      s_seg_flat_begin = run_flat_offsets[rf];
      s_seg_pos_begin  = final_begins[rf];
    }
    if (sf == sl) {
      s_grp_dup_begin = sorted_dup_offsets[sf];
      s_grp_flat_src  = compact_flat_start[get_c(sf)];
    }
  }
  __syncthreads();

  auto const rf = s_r_first;
  auto const rl = s_r_last;
  auto const sf = s_s_first;
  auto const sl = s_s_last;
  for (auto t = tile_begin + static_cast<size_type>(threadIdx.x); t < tile_end;
       t += static_cast<size_type>(blockDim.x)) {
    size_type out_pos;
    if (rf == rl) {
      out_pos = s_seg_pos_begin + (t - s_seg_flat_begin);
    } else {
      auto const r = find_interval_slot(t, run_flat_offsets, rf, rl + 1);
      out_pos      = final_begins[r] + (t - run_flat_offsets[r]);
    }

    size_type src_flat;
    if (sf == sl) {
      src_flat = s_grp_flat_src + (t - s_grp_dup_begin);
    } else {
      auto const s = find_interval_slot(t, sorted_dup_offsets, sf, sl + 1);
      auto const c = get_c(s);
      src_flat     = compact_flat_start[c] + (t - sorted_dup_offsets[s]);
    }
    indices_out[out_pos] = flat_pre_rle_rows[src_flat];
  }
}

template <typename EndIterator>
void segmented_key_sort(cub::DoubleBuffer<std::uint64_t>& keys,
                        cub::DoubleBuffer<size_type>& values,
                        size_type size,
                        size_type num_segments,
                        size_type const* segment_begins,
                        EndIterator segment_ends,
                        bool ascending,
                        rmm::device_buffer& temp_storage,
                        cuda::stream_ref stream)
{
  std::size_t temp_storage_bytes = 0;
  auto invoke                    = [&](void* temp_storage) {
    if (ascending) {
      return cub::DeviceSegmentedSort::StableSortPairs(temp_storage,
                                                       temp_storage_bytes,
                                                       keys,
                                                       values,
                                                       size,
                                                       num_segments,
                                                       segment_begins,
                                                       segment_ends,
                                                       stream.get());
    }
    return cub::DeviceSegmentedSort::StableSortPairsDescending(temp_storage,
                                                               temp_storage_bytes,
                                                               keys,
                                                               values,
                                                               size,
                                                               num_segments,
                                                               segment_begins,
                                                               segment_ends,
                                                               stream.get());
  };
  CUDF_CUDA_TRY(invoke(nullptr));
  if (temp_storage_bytes > temp_storage.size()) {
    temp_storage = rmm::device_buffer(temp_storage_bytes, stream, temp_storage.memory_resource());
  }
  CUDF_CUDA_TRY(invoke(temp_storage.data()));
}

inline void global_radix_sort(cub::DoubleBuffer<std::uint64_t>& keys,
                              cub::DoubleBuffer<size_type>& values,
                              size_type size,
                              int begin_bit,
                              int end_bit,
                              bool ascending,
                              rmm::device_buffer& temp_storage,
                              cuda::stream_ref stream)
{
  std::size_t temp_storage_bytes = 0;
  auto invoke                    = [&](void* storage) {
    if (ascending) {
      return cub::DeviceRadixSort::SortPairs(
        storage, temp_storage_bytes, keys, values, size, begin_bit, end_bit, stream.get());
    }
    return cub::DeviceRadixSort::SortPairsDescending(
      storage, temp_storage_bytes, keys, values, size, begin_bit, end_bit, stream.get());
  };
  CUDF_CUDA_TRY(invoke(nullptr));
  if (temp_storage_bytes > temp_storage.size()) {
    temp_storage = rmm::device_buffer(temp_storage_bytes, stream, temp_storage.memory_resource());
  }
  CUDF_CUDA_TRY(invoke(temp_storage.data()));
}

/**
 * @brief Radix passes covering the average valid string length, rounded down to whole 8-byte words.
 *
 * Null rows hold no bytes, so the sliced byte total divided by the valid row count is the average
 * length of the strings being sorted. The result is at least one pass and at most 255.
 */
[[nodiscard]] inline size_type average_length_precision(column_view const& offsets,
                                                        size_type offset,
                                                        size_type size,
                                                        size_type valid_size,
                                                        cuda::stream_ref stream)
{
  if (valid_size == 0) { return 1; }
  auto const bytes = cudf::strings::detail::get_offset_value(offsets, offset + size, stream) -
                     cudf::strings::detail::get_offset_value(offsets, offset, stream);
  auto const word_bytes = static_cast<int64_t>(valid_size) * radix_prefix_bytes;
  return static_cast<size_type>(std::clamp<int64_t>(bytes / word_bytes, int64_t{1}, int64_t{255}));
}

/**
 * @brief Sort string row indices using iterative big-endian prefix refinement.
 *
 * Global/segmented 8-byte prefix sorting and tied-run refinement narrow active prefixes, followed
 * by warp-register / CTA bitonic sorting with cached 8-byte suffix keys and iterative Merge-Path
 * tile merging for multi-chunk segments.
 */
inline void sorted_order(column_view const& input,
                         mutable_column_view& output,
                         bool ascending,
                         null_order null_precedence,
                         segmented_string_sort_config const& tuning,
                         cuda::stream_ref stream,
                         rmm::device_async_resource_ref temp_mr)
{
  auto const size = input.size();
  // A non-null strings column with no chars buffer contains only empty strings. The radix passes
  // need at least one valid row.
  auto const all_values_equal =
    not input.has_nulls() and strings_column_view{input}.chars_begin(stream) == nullptr;
  if (size < 2 or input.null_count() == size or all_values_equal) {
    thrust::sequence(rmm::exec_policy_nosync(stream, temp_mr),
                     output.begin<size_type>(),
                     output.end<size_type>(),
                     size_type{0});
    return;
  }

  auto const d_strings    = column_device_view::create(input, stream, temp_mr);
  auto const strings_view = strings_column_view{input};
  auto const offsets      = strings_view.offsets();
  auto const chars        = strings_view.chars_begin(stream);
  auto const exec         = rmm::exec_policy_nosync(stream, temp_mr);
  auto const valid_size   = size - input.null_count();
  auto const null_size    = size - valid_size;
  auto indices_a          = rmm::device_uvector<size_type>(valid_size, stream, temp_mr);
  auto indices_b          = rmm::device_uvector<size_type>(valid_size, stream, temp_mr);
  auto null_indices       = rmm::device_uvector<size_type>(null_size, stream, temp_mr);
  auto const rows         = cuda::counting_iterator<size_type>{0};
  if (null_size == 0) {
    thrust::sequence(exec, indices_a.begin(), indices_a.end(), 0);
  } else {
    thrust::copy_if(exec, rows, rows + size, indices_a.begin(), valid_row_predicate{*d_strings});
    thrust::copy_if(exec, rows, rows + size, null_indices.begin(), null_row_predicate{*d_strings});
  }

  auto const maximum_radix_passes =
    tuning.lexic_precision > 0
      ? static_cast<size_type>(tuning.lexic_precision)
      : average_length_precision(offsets, input.offset(), size, valid_size, stream);

  // Extraction already knows each length. A clipped byte-count sidecar avoids random offset
  // gathers after sorting; nine distinguishes a full nonterminal chunk from terminal lengths
  // zero through eight. The unused tail of the key allocation survives radix and bounds reuse.
  auto const sidecar_words =
    (static_cast<std::size_t>(size) + sizeof(std::uint64_t) - 1) / sizeof(std::uint64_t);
  auto keys_in = rmm::device_uvector<std::uint64_t>(
    static_cast<std::size_t>(valid_size) + sidecar_words, stream, temp_mr);
  auto keys_out     = rmm::device_uvector<std::uint64_t>(valid_size, stream, temp_mr);
  auto* byte_counts = reinterpret_cast<std::uint8_t*>(keys_in.data() + valid_size);

  // Continuing runs contain at least radix_run_min rows; cutoff runs never enter these arrays.
  // Keep at least one slot so small inputs still get valid run buffers.
  auto const maximum_continuing_runs = std::max(size_type{1}, valid_size / radix_run_min);
  auto begins_a   = rmm::device_uvector<size_type>(maximum_continuing_runs, stream, temp_mr);
  auto ends_a     = rmm::device_uvector<size_type>(maximum_continuing_runs, stream, temp_mr);
  auto begins_b   = rmm::device_uvector<size_type>(maximum_continuing_runs, stream, temp_mr);
  auto ends_b     = rmm::device_uvector<size_type>(maximum_continuing_runs, stream, temp_mr);
  auto run_varies = rmm::device_uvector<std::uint8_t>(maximum_continuing_runs, stream, temp_mr);

  auto const endpoint_capacity = valid_size / 2;
  auto run_endpoints = rmm::device_uvector<size_type>(2 * endpoint_capacity, stream, temp_mr);
  auto* run_begins   = run_endpoints.data();
  auto* run_ends     = endpoint_capacity > 0 ? run_begins + endpoint_capacity : run_begins;
  auto const mark_tiles =
    std::max(size_type{1},
             cudf::detail::div_rounding_up_safe(
               valid_size, size_type{mark_block_size * mark_items_per_thread}));
  auto endpoint_tiles = rmm::device_uvector<std::uint64_t>(mark_tiles, stream, temp_mr);
  CUDF_CUDA_TRY(cudaMemsetAsync(
    endpoint_tiles.data(), 0, endpoint_tiles.size() * sizeof(std::uint64_t), stream.get()));
  auto mark_round = 0;

  // Every recorded final segment contains at least two rows, so half the row count is a tight
  // upper bound.
  auto const maximum_finish_items = valid_size / 2;
  auto final_begins       = rmm::device_uvector<size_type>(maximum_finish_items, stream, temp_mr);
  auto final_ends         = rmm::device_uvector<size_type>(maximum_finish_items, stream, temp_mr);
  auto final_prefix_bytes = rmm::device_uvector<size_type>(maximum_finish_items, stream, temp_mr);
  auto counts = cudf::detail::device_scalar<finish_counts>(finish_counts{}, stream, temp_mr);
  // Each pass resets these before use; initial values would only add host round trips.
  auto refinement    = cudf::detail::device_scalar<refinement_counts>(stream, temp_mr);
  auto bit_range     = cudf::detail::device_scalar<key_bit_range>(stream, temp_mr);
  auto shared_prefix = cudf::detail::device_scalar<size_type>(stream, temp_mr);

  auto* current_indices = indices_a.data();
  auto* other_indices   = indices_b.data();
  auto* current_begins  = begins_a.data();
  auto* current_ends    = ends_a.data();
  auto* next_begins     = begins_b.data();
  auto* next_ends       = ends_b.data();
  auto const config     = cudf::detail::grid_1d{valid_size, 256};
  // Long key-extraction CTAs amortize staging and run searches, but when they cannot reach every
  // SM, one row per thread keeps the device busy instead.
  auto const key_rows_per_block =
    valid_size < strings_per_shuffle_cta * cudf::detail::num_multiprocessors()
      ? shuffle_block_size
      : strings_per_shuffle_cta;
  auto cub_temp_storage = rmm::device_buffer{0, stream, temp_mr};
  size_type num_segments{1};
  refinement_counts continuing{};
  auto byte_offset = size_type{0};

  for (size_type pass = 0; pass < maximum_radix_passes && num_segments > 0; ++pass) {
    auto const launch_keys = [&]<typename Offset>() {
      auto const* typed_offsets = offsets.head<Offset>() + input.offset();
      if (pass == 0 && null_size == 0) {
        auto const launch_first = [&]<size_type rows_per_block>() {
          make_first_keys<Offset, rows_per_block>
            <<<cudf::detail::div_rounding_up_safe(valid_size, rows_per_block),
               shuffle_block_size,
               0,
               stream.get()>>>(
              typed_offsets, chars, valid_size, keys_in.data(), byte_counts, bit_range.data());
        };
        if (key_rows_per_block == shuffle_block_size) {
          launch_first.template operator()<shuffle_block_size>();
        } else {
          launch_first.template operator()<strings_per_shuffle_cta>();
        }
      } else {
        make_subsequent_keys<Offset>
          <<<cudf::detail::div_rounding_up_safe(valid_size, key_rows_per_block),
             shuffle_block_size,
             0,
             stream.get()>>>(offsets.head<Offset>(),
                             chars,
                             input.offset(),
                             current_indices,
                             current_begins,
                             current_ends,
                             pass == 0 ? size_type{0} : num_segments,
                             keys_in.data(),
                             byte_counts,
                             valid_size,
                             size,
                             byte_offset,
                             key_rows_per_block,
                             bit_range.data(),
                             run_varies.data());
      }
    };
    bit_range.set_value_async(key_bit_range{}, stream);
    if (pass > 0) {
      CUDF_CUDA_TRY(cudaMemsetAsync(run_varies.data(), 0, num_segments, stream.get()));
    }
    if (offsets.type().id() == type_id::INT64) {
      launch_keys.template operator()<int64_t>();
    } else {
      launch_keys.template operator()<size_type>();
    }
    CUDF_CUDA_TRY(cudaGetLastError());
    // Keys sharing every bit cannot reorder rows, and device-wide sorts skip the constant leading
    // and trailing bits. Shared prefixes make both common enough to pay for this readback.
    auto const key_bits     = bit_range.value(stream);
    auto const varying_bits = key_bits.any_set ^ key_bits.all_set;
    auto const begin_bit    = varying_bits == 0 ? 0 : cuda::std::countr_zero(varying_bits);
    auto const end_bit      = 64 - cuda::std::countl_zero(varying_bits);
    if (varying_bits == 0 && pass + 2 < maximum_radix_passes) {
      // One equal key across every active row often begins a long shared stretch (duplicates,
      // shared suffixes). Measuring it once skips the passes that would each re-prove one word.
      // With two passes left, a short shared stretch is more likely than one worth the readback.
      // 0x7f7f7f7f exceeds every string length, so the memset stands in for "no bound yet".
      CUDF_CUDA_TRY(cudaMemsetAsync(shared_prefix.data(), 0x7f, sizeof(size_type), stream.get()));
      auto const launch_shared_prefix = [&]<typename Offset>() {
        reduce_run_shared_prefix<Offset>
          <<<config.num_blocks, config.num_threads_per_block, 0, stream.get()>>>(
            offsets.head<Offset>() + input.offset(),
            chars,
            current_indices,
            current_begins,
            current_ends,
            pass == 0 ? size_type{0} : num_segments,
            valid_size,
            size,
            byte_offset,
            shared_prefix.data());
      };
      if (offsets.type().id() == type_id::INT64) {
        launch_shared_prefix.template operator()<int64_t>();
      } else {
        launch_shared_prefix.template operator()<size_type>();
      }
      auto const shared_bytes = shared_prefix.value(stream);
      auto const next_offset  = shared_bytes / radix_prefix_bytes * radix_prefix_bytes;
      if (next_offset > byte_offset + radix_prefix_bytes) {
        if (pass == 0) {
          thrust::fill_n(exec, current_begins, 1, size_type{0});
          thrust::fill_n(exec, current_ends, 1, valid_size);
          continuing               = refinement_counts{};
          continuing.large_runs    = valid_size >= large_run_min ? 1 : 0;
          continuing.large_ends[0] = valid_size;
        }
        byte_offset = next_offset;
        continue;
      }
    }
    // Reusing both pairs lets CUB avoid row-sized fixed-output scratch. Only valid_size keys are
    // exposed, so the original-row byte-count sidecar at the tail of keys_in remains untouched.
    auto key_buffers   = cub::DoubleBuffer<std::uint64_t>{keys_in.data(), keys_out.data()};
    auto value_buffers = cub::DoubleBuffer<size_type>{current_indices, other_indices};
    if (varying_bits == 0) {
      // Every active key is equal, so the current order is already sorted.
    } else if (pass == 0) {
      global_radix_sort(key_buffers,
                        value_buffers,
                        valid_size,
                        begin_bit,
                        end_bit,
                        ascending,
                        cub_temp_storage,
                        stream);
    } else {
      CUDF_CUDA_TRY(cudf::detail::memcpy_async(
        other_indices, current_indices, sizeof(size_type) * valid_size, stream));
      // The source lets CUB choose its result buffer, avoiding fixed-output copies and row-sized
      // scratch. Both index buffers contain inactive rows because CUB only touches active runs.
      auto largest_run = size_type{0};
      for (size_type run = 0; run < std::min(continuing.large_runs, maximum_large_runs); ++run) {
        largest_run =
          std::max(largest_run, continuing.large_ends[run] - continuing.large_begins[run]);
      }
      auto const radix_runs = continuing.large_runs <= maximum_large_runs &&
                                  largest_run >= large_run_min * continuing.large_runs
                                ? continuing.large_runs
                                : size_type{0};
      if (radix_runs < num_segments) {
        auto const segment_ends = cudf::detail::make_counting_transform_iterator(
          size_type{0},
          segment_end_excluding_large_runs{current_begins,
                                           current_ends,
                                           run_varies.data(),
                                           radix_runs > 0 ? large_run_min : maximum_string_size});
        segmented_key_sort(key_buffers,
                           value_buffers,
                           valid_size,
                           num_segments,
                           current_begins,
                           segment_ends,
                           ascending,
                           cub_temp_storage,
                           stream);
      }
      for (size_type run = 0; run < radix_runs; ++run) {
        auto const begin = continuing.large_begins[run];
        auto const rows  = continuing.large_ends[run] - begin;
        auto run_keys =
          cub::DoubleBuffer<std::uint64_t>{keys_in.data() + begin, keys_out.data() + begin};
        auto run_values =
          cub::DoubleBuffer<size_type>{current_indices + begin, other_indices + begin};
        global_radix_sort(
          run_keys, run_values, rows, begin_bit, end_bit, ascending, cub_temp_storage, stream);
        if (run_keys.selector != key_buffers.selector) {
          CUDF_CUDA_TRY(cudf::detail::memcpy_async(key_buffers.Current() + begin,
                                                   run_keys.Current(),
                                                   sizeof(std::uint64_t) * rows,
                                                   stream));
          CUDF_CUDA_TRY(cudf::detail::memcpy_async(value_buffers.Current() + begin,
                                                   run_values.Current(),
                                                   sizeof(size_type) * rows,
                                                   stream));
        }
      }
    }
    auto* sorted_keys = key_buffers.Current();
    if (value_buffers.Current() != current_indices) { std::swap(current_indices, other_indices); }

    refinement.set_value_async(refinement_counts{}, stream);
    auto const previous_run_count = pass == 0 ? size_type{0} : num_segments;
    // A run can span the entire column. Tiling distributes its length proof across blocks instead
    // of making one classification block walk millions of rows. The unsorted key buffer is dead
    // until the next extraction, so its storage holds these two-word bounds without allocation.
    static_assert(sizeof(remaining_bounds) == sizeof(std::uint64_t));
    auto* bounds = reinterpret_cast<remaining_bounds*>(key_buffers.Alternate());
    mark_tied_run_endpoints<<<mark_tiles, mark_block_size, 0, stream.get()>>>(sorted_keys,
                                                                              valid_size,
                                                                              current_begins,
                                                                              current_ends,
                                                                              previous_run_count,
                                                                              run_varies.data(),
                                                                              endpoint_tiles.data(),
                                                                              mark_round++,
                                                                              run_begins,
                                                                              run_ends,
                                                                              bounds,
                                                                              refinement.data());
    CUDF_CUDA_TRY(cudaGetLastError());

    // Later kernels read the tied-run count on the device. Only duplicate verification, which
    // gives each run a CTA, needs it on the host before classification.
    auto observed        = refinement_counts{};
    auto candidate_count = valid_size;
    if (tuning.eliminate_exact_duplicates) {
      observed        = refinement.value(stream);
      candidate_count = observed.candidate_starts;
    }
    if (candidate_count > 0) {
      auto const bounds_config = cudf::detail::grid_1d{valid_size, 256, 4};
      reduce_run_remaining_lengths<<<bounds_config.num_blocks,
                                     bounds_config.num_threads_per_block,
                                     0,
                                     stream.get()>>>(remaining_length{byte_counts},
                                                     current_indices,
                                                     valid_size,
                                                     run_begins,
                                                     run_ends,
                                                     refinement.data(),
                                                     bounds);
      auto const last_pass             = pass + 1 == maximum_radix_passes;
      auto const launch_classification = [&]<bool eliminate_duplicates>() {
        // Every tied run holds at least two rows, so half the rows bound the run count.
        auto const blocks =
          eliminate_duplicates
            ? candidate_count
            : std::max(size_type{1},
                       cudf::detail::div_rounding_up_safe(endpoint_capacity, size_type{256}));
        classify_tied_runs<eliminate_duplicates>
          <<<blocks, 256, 0, stream.get()>>>(bounds,
                                             *d_strings,
                                             current_indices,
                                             run_begins,
                                             run_ends,
                                             byte_offset,
                                             last_pass,
                                             next_begins,
                                             next_ends,
                                             final_begins.data(),
                                             final_ends.data(),
                                             final_prefix_bytes.data(),
                                             refinement.data(),
                                             counts.data());
      };
      if (tuning.eliminate_exact_duplicates) {
        launch_classification.template operator()<true>();
      } else {
        launch_classification.template operator()<false>();
      }
      CUDF_CUDA_TRY(cudaGetLastError());
    }

    // No next-pass count is needed after the final pass or when no tied run was found.
    if (candidate_count > 0 && pass + 1 < maximum_radix_passes) {
      observed = refinement.value(stream);
    }
    CUDF_EXPECTS(observed.candidate_starts == observed.candidate_ends,
                 "Segmented string sort produced mismatched run endpoints");
    num_segments = observed.continuing_runs;
    continuing   = observed;
    if (num_segments > 1) {
      thrust::sort_by_key(exec, next_begins, next_begins + num_segments, next_ends);
    }
    std::swap(current_begins, next_begins);
    std::swap(current_ends, next_ends);
    byte_offset += radix_prefix_bytes;
  }

  // Transfer the finish launch metadata together after refinement.
  auto const finish = counts.value(stream);
  if (finish.segments > 0) {
    auto const execute_bitonic_merge_finish = [&](size_type* target_indices,
                                                  size_type const* seg_begins,
                                                  size_type const* seg_ends,
                                                  size_type const* seg_prefix_bytes,
                                                  finish_counts const& fcounts) {
      auto chunk_descriptors = rmm::device_uvector<finish_chunk_descriptor>(
        (fcounts.chunks > 0 && (fcounts.merge_chunks > 0 || fcounts.warp_segments > 0))
          ? fcounts.chunks
          : 0,
        stream,
        temp_mr);
      auto merge_descriptors = rmm::device_uvector<finish_chunk_descriptor>(
        (fcounts.merge_chunks > 0 && fcounts.merge_chunks < fcounts.chunks) ? fcounts.merge_chunks
                                                                            : 0,
        stream,
        temp_mr);
      auto* merge_desc_ptr =
        merge_descriptors.size() > 0 ? merge_descriptors.data() : chunk_descriptors.data();

      if (chunk_descriptors.size() > 0) {
        // Reuse run_endpoints[0..1] as atomic cursors for chunk & merge descriptor emission.
        CUDF_CUDA_TRY(
          cudaMemsetAsync(run_endpoints.data(), 0, 2 * sizeof(size_type), stream.get()));
        auto const chunk_config = cudf::detail::grid_1d{fcounts.segments, 256};
        expand_finish_chunks<<<chunk_config.num_blocks,
                               chunk_config.num_threads_per_block,
                               0,
                               stream.get()>>>(seg_begins,
                                               seg_ends,
                                               seg_prefix_bytes,
                                               fcounts.segments,
                                               run_endpoints.data(),
                                               run_endpoints.data() + 1,
                                               chunk_descriptors.data(),
                                               merge_desc_ptr);
      }

      auto const max_chunks =
        (fcounts.max_length + comparison_chunk_size - 1) / comparison_chunk_size;
      auto const num_merge_passes =
        fcounts.merge_chunks > 0 ? merge_passes_for_chunks(max_chunks) : size_type{0};

      auto const launch_all_finish = [&]<bool sort_ascending, typename Offset>() {
        auto const* typed_offsets = offsets.head<Offset>() + input.offset();
        if (fcounts.warp_segments > 0) {
          constexpr size_type warps_per_block = 256 / warp_size;
          auto const num_warp_blocks = (fcounts.segments + warps_per_block - 1) / warps_per_block;
          bitonic_sort_warp_segments<sort_ascending>
            <<<num_warp_blocks, 256, 0, stream.get()>>>(target_indices,
                                                        seg_begins,
                                                        seg_ends,
                                                        seg_prefix_bytes,
                                                        fcounts.segments,
                                                        size,
                                                        typed_offsets,
                                                        chars);
        }
        if (fcounts.chunks > 0) {
          if (chunk_descriptors.size() == 0) {
            bitonic_sort_single_chunks<sort_ascending>
              <<<fcounts.segments, comparison_chunk_size, 0, stream.get()>>>(
                target_indices, seg_begins, seg_ends, seg_prefix_bytes, size, typed_offsets, chars);
          } else {
            bitonic_sort_finish_chunks<sort_ascending>
              <<<fcounts.chunks, comparison_chunk_size, 0, stream.get()>>>(target_indices,
                                                                           other_indices,
                                                                           keys_in.data(),
                                                                           keys_out.data(),
                                                                           chunk_descriptors.data(),
                                                                           size,
                                                                           typed_offsets,
                                                                           chars);
            for (size_type pass = 0; pass < num_merge_passes; ++pass) {
              merge_finish_tiles<sort_ascending>
                <<<fcounts.merge_chunks, comparison_chunk_size, 0, stream.get()>>>(target_indices,
                                                                                   other_indices,
                                                                                   keys_in.data(),
                                                                                   keys_out.data(),
                                                                                   merge_desc_ptr,
                                                                                   pass,
                                                                                   typed_offsets,
                                                                                   chars);
            }
          }
        }
      };
      auto const dispatch_offset = [&]<typename Offset>() {
        if (ascending) {
          launch_all_finish.template operator()<true, Offset>();
        } else {
          launch_all_finish.template operator()<false, Offset>();
        }
      };
      if (offsets.type().id() == type_id::INT64) {
        dispatch_offset.template operator()<int64_t>();
      } else {
        dispatch_offset.template operator()<size_type>();
      }
      CUDF_CUDA_TRY(cudaGetLastError());
    };

    if (!tuning.rle_compact_finish) {
      execute_bitonic_merge_finish(
        current_indices, final_begins.data(), final_ends.data(), final_prefix_bytes.data(), finish);
    } else {
      auto run_lengths = rmm::device_uvector<size_type>(finish.segments + 1, stream, temp_mr);
      if (finish.segments > 1) {
        auto seg_perm_in  = rmm::device_uvector<size_type>(finish.segments, stream, temp_mr);
        auto seg_perm_out = rmm::device_uvector<size_type>(finish.segments, stream, temp_mr);
        auto ord_begins   = rmm::device_uvector<size_type>(finish.segments, stream, temp_mr);
        auto ord_ends     = rmm::device_uvector<size_type>(finish.segments, stream, temp_mr);
        auto ord_prefixes = rmm::device_uvector<size_type>(finish.segments, stream, temp_mr);
        thrust::sequence(exec, seg_perm_in.begin(), seg_perm_in.end(), size_type{0});
        std::size_t sort_bytes = 0;
        CUDF_CUDA_TRY(cub::DeviceRadixSort::SortPairs(nullptr,
                                                      sort_bytes,
                                                      final_begins.data(),
                                                      ord_begins.data(),
                                                      seg_perm_in.data(),
                                                      seg_perm_out.data(),
                                                      finish.segments,
                                                      0,
                                                      static_cast<int>(sizeof(size_type) * 8),
                                                      stream.get()));
        if (sort_bytes > cub_temp_storage.size()) {
          cub_temp_storage = rmm::device_buffer(sort_bytes, stream, temp_mr);
        }
        CUDF_CUDA_TRY(cub::DeviceRadixSort::SortPairs(cub_temp_storage.data(),
                                                      sort_bytes,
                                                      final_begins.data(),
                                                      ord_begins.data(),
                                                      seg_perm_in.data(),
                                                      seg_perm_out.data(),
                                                      finish.segments,
                                                      0,
                                                      static_cast<int>(sizeof(size_type) * 8),
                                                      stream.get()));
        auto const gather_cfg = cudf::detail::grid_1d{finish.segments, 256};
        gather_ordered_finish_segments<<<gather_cfg.num_blocks,
                                         gather_cfg.num_threads_per_block,
                                         0,
                                         stream.get()>>>(seg_perm_out.data(),
                                                         final_ends.data(),
                                                         final_prefix_bytes.data(),
                                                         ord_begins.data(),
                                                         finish.segments,
                                                         ord_ends.data(),
                                                         ord_prefixes.data(),
                                                         run_lengths.data());
        final_begins       = std::move(ord_begins);
        final_ends         = std::move(ord_ends);
        final_prefix_bytes = std::move(ord_prefixes);
      } else {
        gather_ordered_finish_segments<<<1, 1, 0, stream.get()>>>(nullptr,
                                                                  final_ends.data(),
                                                                  final_prefix_bytes.data(),
                                                                  final_begins.data(),
                                                                  finish.segments,
                                                                  nullptr,
                                                                  nullptr,
                                                                  run_lengths.data());
      }

      auto run_flat_offsets = rmm::device_uvector<size_type>(finish.segments + 1, stream, temp_mr);
      std::size_t off_scan_bytes = 0;
      CUDF_CUDA_TRY(cub::DeviceScan::ExclusiveSum(nullptr,
                                                  off_scan_bytes,
                                                  run_lengths.data(),
                                                  run_flat_offsets.data(),
                                                  finish.segments + 1,
                                                  stream.get()));
      if (off_scan_bytes > cub_temp_storage.size()) {
        cub_temp_storage = rmm::device_buffer(off_scan_bytes, stream, temp_mr);
      }
      CUDF_CUDA_TRY(cub::DeviceScan::ExclusiveSum(cub_temp_storage.data(),
                                                  off_scan_bytes,
                                                  run_lengths.data(),
                                                  run_flat_offsets.data(),
                                                  finish.segments + 1,
                                                  stream.get()));
      run_lengths = rmm::device_uvector<size_type>(0, stream, temp_mr);

      auto flat_pre_rle_rows  = rmm::device_uvector<size_type>(finish.rows, stream, temp_mr);
      auto distinct_ranks     = rmm::device_uvector<size_type>(finish.rows + 1, stream, temp_mr);
      auto const rle_tile_cfg = cudf::detail::grid_1d{finish.rows, 256, 4};
      auto const launch_mark  = [&]<typename Offset>() {
        auto const* typed_offsets = offsets.head<Offset>() + input.offset();
        mark_rle_distinct_flat<Offset>
          <<<rle_tile_cfg.num_blocks, rle_tile_cfg.num_threads_per_block, 0, stream.get()>>>(
            current_indices,
            final_begins.data(),
            final_prefix_bytes.data(),
            run_flat_offsets.data(),
            finish.segments,
            finish.rows,
            size,
            typed_offsets,
            chars,
            flat_pre_rle_rows.data(),
            distinct_ranks.data());
      };
      if (offsets.type().id() == type_id::INT64) {
        launch_mark.template operator()<int64_t>();
      } else {
        launch_mark.template operator()<size_type>();
      }

      std::size_t rank_scan_bytes = 0;
      CUDF_CUDA_TRY(cub::DeviceScan::ExclusiveSum(
        nullptr, rank_scan_bytes, distinct_ranks.data(), finish.rows + 1, stream.get()));
      if (rank_scan_bytes > cub_temp_storage.size()) {
        cub_temp_storage = rmm::device_buffer(rank_scan_bytes, stream, temp_mr);
      }
      CUDF_CUDA_TRY(cub::DeviceScan::ExclusiveSum(cub_temp_storage.data(),
                                                  rank_scan_bytes,
                                                  distinct_ranks.data(),
                                                  finish.rows + 1,
                                                  stream.get()));

      auto compact_offsets = rmm::device_uvector<size_type>(finish.segments + 1, stream, temp_mr);
      counts.set_value_async(finish_counts{}, stream);
      auto const seg_cfg = cudf::detail::grid_1d{finish.segments, 256};
      build_compact_segments_and_counts<<<seg_cfg.num_blocks,
                                          seg_cfg.num_threads_per_block,
                                          0,
                                          stream.get()>>>(distinct_ranks.data(),
                                                          run_flat_offsets.data(),
                                                          finish.segments,
                                                          finish.rows,
                                                          compact_offsets.data(),
                                                          counts.data());
      auto const compact_finish = counts.value(stream);
      auto const total_compact  = compact_finish.rows;

      if (total_compact == finish.segments) {
        // Every finish segment collapsed to one distinct string; post-radix order is final.
      } else if (total_compact == finish.rows) {
        // Zero adjacent duplicates across all finish segments; bypass RLE compaction and expansion.
        execute_bitonic_merge_finish(current_indices,
                                     final_begins.data(),
                                     final_ends.data(),
                                     final_prefix_bytes.data(),
                                     finish);
      } else {
        final_ends        = rmm::device_uvector<size_type>(0, stream, temp_mr);
        auto compact_rows = rmm::device_uvector<size_type>(total_compact, stream, temp_mr);
        auto compact_flat_start =
          rmm::device_uvector<size_type>(total_compact + 1, stream, temp_mr);
        auto row_to_c = rmm::device_uvector<size_type>(size, stream, temp_mr);

        auto const compact_grid = cudf::detail::grid_1d{finish.rows, 256};
        compact_rle_distinct_flat_bitonic<<<compact_grid.num_blocks,
                                            compact_grid.num_threads_per_block,
                                            0,
                                            stream.get()>>>(flat_pre_rle_rows.data(),
                                                            distinct_ranks.data(),
                                                            finish.rows,
                                                            total_compact,
                                                            compact_rows.data(),
                                                            compact_flat_start.data(),
                                                            row_to_c.data());
        distinct_ranks = rmm::device_uvector<size_type>(0, stream, temp_mr);

        execute_bitonic_merge_finish(compact_rows.data(),
                                     compact_offsets.data(),
                                     compact_offsets.data() + 1,
                                     final_prefix_bytes.data(),
                                     compact_finish);

        compact_offsets    = rmm::device_uvector<size_type>(0, stream, temp_mr);
        final_prefix_bytes = rmm::device_uvector<size_type>(0, stream, temp_mr);
        run_endpoints      = rmm::device_uvector<size_type>(0, stream, temp_mr);

        auto const get_c         = sorted_row_compact_id{compact_rows.data(), row_to_c.data()};
        auto* sorted_dup_offsets = reinterpret_cast<size_type*>(keys_in.data());
        auto const dup_iter      = cudf::detail::make_counting_transform_iterator(
          size_type{0}, sorted_dup_length{get_c, compact_flat_start.data(), total_compact});
        std::size_t dup_scan_bytes = 0;
        CUDF_CUDA_TRY(cub::DeviceScan::ExclusiveSum(
          nullptr, dup_scan_bytes, dup_iter, sorted_dup_offsets, total_compact + 1, stream.get()));
        if (dup_scan_bytes > cub_temp_storage.size()) {
          cub_temp_storage = rmm::device_buffer(dup_scan_bytes, stream, temp_mr);
        }
        CUDF_CUDA_TRY(cub::DeviceScan::ExclusiveSum(cub_temp_storage.data(),
                                                    dup_scan_bytes,
                                                    dup_iter,
                                                    sorted_dup_offsets,
                                                    total_compact + 1,
                                                    stream.get()));
        expand_rle_sorted_flat<<<rle_tile_cfg.num_blocks,
                                 rle_tile_cfg.num_threads_per_block,
                                 0,
                                 stream.get()>>>(get_c,
                                                 sorted_dup_offsets,
                                                 total_compact,
                                                 compact_flat_start.data(),
                                                 flat_pre_rle_rows.data(),
                                                 run_flat_offsets.data(),
                                                 final_begins.data(),
                                                 finish.segments,
                                                 finish.rows,
                                                 current_indices);
        CUDF_CUDA_TRY(cudaGetLastError());
      }
    }
  }

  {
    auto const nulls_first  = ascending == (null_precedence == null_order::BEFORE);
    auto const valid_offset = nulls_first ? null_size : size_type{0};
    auto const null_offset  = nulls_first ? size_type{0} : valid_size;
    CUDF_CUDA_TRY(cudf::detail::memcpy_async(output.begin<size_type>() + valid_offset,
                                             current_indices,
                                             sizeof(size_type) * valid_size,
                                             stream));
    if (null_size > 0) {
      CUDF_CUDA_TRY(cudf::detail::memcpy_async(output.begin<size_type>() + null_offset,
                                               null_indices.data(),
                                               sizeof(size_type) * null_size,
                                               stream));
    }
  }
}

}  // namespace segmented_string_sort
}  // namespace cudf::detail
