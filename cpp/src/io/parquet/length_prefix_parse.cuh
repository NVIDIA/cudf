/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cudf/detail/utilities/cuda.cuh>

#include <cooperative_groups.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/scan.h>
#include <cuda/barrier>
#include <cuda/std/algorithm>
#include <cuda/std/bit>
#include <cuda/std/limits>
#include <cuda/std/utility>

#include <cstdint>

namespace cudf::io::parquet::detail {

/// Lane zero follows the known prefix and the other lanes speculate from one candidate per slice.
/// Pointer doubling verifies the links; callers fall back to a sequential parse if a link fails.
namespace prefix_parser {

/// Number of bytes in a Parquet BYTE_ARRAY length prefix.
constexpr int32_t prefix_bytes = sizeof(int32_t);
/// Consecutive lanes read different shared-memory banks at this slice stride.
constexpr int32_t slice_bytes = 516;
/// One slice per lane in the shared window.
constexpr int32_t window_capacity = slice_bytes * cudf::detail::warp_size;
/// Padding for the final two-word prefix read and 16-byte alignment between windows.
constexpr int32_t window_padding = sizeof(int4);
/// Long entries yield too few prefixes per slice to justify scanning for candidates.
constexpr int32_t max_mean_length = 128;

__device__ constexpr bool prefer_speculation(int64_t bytes, int64_t entries)
{
  return entries > 0 and bytes <= entries * (prefix_bytes + max_mean_length);
}

static_assert((window_capacity + window_padding) % sizeof(int4) == 0,
              "Each warp's window must stay aligned for int4 loads");

/// A warp of the block
using warp_type =
  cooperative_groups::thread_block_tile<cudf::detail::warp_size, cooperative_groups::thread_block>;

/**
 * @brief Page-relative offset at which the window holding `cursor` starts: aligned so that
 * `data + start` is a multiple of 16 bytes. Negative for the first window of a misaligned page;
 * the bytes before the page are zero in the window.
 */
__device__ inline int32_t window_start(uint8_t const* data, int32_t cursor)
{
  return cursor - static_cast<int32_t>(reinterpret_cast<uintptr_t>(data + cursor) % sizeof(int4));
}

/// Copies the aligned page body to shared memory, zero-pads the head and copies the tail by byte.
template <int32_t Capacity = window_capacity>
__device__ inline int32_t load_window(
  warp_type const& warp, uint8_t const* data, int32_t data_size, int32_t start, uint8_t* window)
{
  constexpr int32_t alignment = sizeof(int4);
  auto const bytes            = static_cast<int32_t>(
    cuda::std::min<int64_t>(Capacity, static_cast<int64_t>(data_size) - start));
  auto const head = start < 0 ? cuda::std::min(alignment, bytes) : 0;
  auto const body = (bytes - head) & ~(alignment - 1);
  auto const bulk = body - body % (alignment * cudf::detail::warp_size);
  if (bulk > 0) {
    cooperative_groups::memcpy_async(
      warp, window + head, data + (start + head), cuda::aligned_size_t<alignment>(bulk));
  }
  auto const lane = static_cast<int32_t>(warp.thread_rank());
  // The collective's partial-warp path duplicates writes to its last vector.
  // Assign each remaining vector to exactly one lane.
  if (auto const i = head + bulk + lane * alignment; i < head + body) {
    *reinterpret_cast<int4*>(window + i) = *reinterpret_cast<int4 const*>(data + (start + i));
  }
  if (lane < head) { window[lane] = start + lane >= 0 ? data[start + lane] : 0; }
  if (auto const i = head + body + lane; i < bytes) { window[i] = data[start + i]; }
  // Unaligned prefix reads can load the partial final word and the word following it.
  if (lane < 2 * prefix_bytes) { window[bytes + lane] = 0; }
  cooperative_groups::wait(warp);
  return bytes;
}

/**
 * @brief Reads the little-endian length prefix at window byte offset `offset`.
 *
 * Two aligned word loads avoid four byte loads at an unaligned prefix. Window padding makes the
 * second word readable at the end.
 */
__device__ inline int32_t read_length_prefix(uint32_t const* window, int32_t offset)
{
  uint32_t const lo = window[offset >> 2];
  uint32_t const hi = window[(offset >> 2) + 1];
  return static_cast<int32_t>(__funnelshift_r(lo, hi, (offset & 3) * 8));
}

/**
 * @brief Returns a mask with bit b set when byte b of `word` is zero.
 *
 * `__vcmpeq4` yields 0xFF for each zero byte; bit 8b of that lands in bit b.
 */
__device__ inline uint32_t zero_byte_mask(uint32_t word)
{
  uint32_t const r = __vcmpeq4(word, 0u);
  return (r & 1u) | ((r >> 7) & 2u) | ((r >> 14) & 4u) | ((r >> 21) & 8u);
}

/**
 * @brief Finds the first candidate length prefix in a slice of the window.
 *
 * A candidate at offset p has zero bytes at p + 2 and p + 3 and a non-zero byte at p + 4 (bytes
 * past the window count as non-zero): a length below 64 KiB that ends a run of zero bytes. Text
 * has no zero bytes outside its length prefixes, so in text the first candidate of a slice is a
 * real prefix with few exceptions; the speculative parse verifies every candidate it uses.
 *
 * @param window The window as 32-bit words
 * @param lo First offset to consider, a multiple of 4
 * @param hi One past the last offset to consider
 * @param window_bytes Active window size in bytes
 * @return Offset of the first candidate with all 4 prefix bytes inside the window, or -1
 */
__device__ inline int32_t first_candidate_prefix(uint32_t const* window,
                                                 int32_t lo,
                                                 int32_t hi,
                                                 int32_t window_bytes)
{
  int32_t const limit = cuda::std::min(hi, window_bytes - (prefix_bytes - 1));
  if (lo >= limit) { return -1; }
  int32_t const first_word = lo >> 2;
  uint32_t zero_flags      = zero_byte_mask(window[first_word]);
  for (int32_t word = first_word; prefix_bytes * word - 2 < limit; ++word) {
    uint32_t const next_flags = zero_byte_mask(window[word + 1]);
    // Zero flags of the 8 bytes starting at byte prefix_bytes * word
    uint32_t const flags = zero_flags | (next_flags << 4);
    int32_t candidate    = -1;
    // A prefix starting at byte prefix_bytes * word + b has its bytes +2 and +3 at flags bits b + 2
    // and b + 3 and the byte after it at bit b + 4. Starts before the word were covered by the
    // previous iteration, unless this is the first word of the slice.
#pragma unroll
    for (int32_t b = -2; b <= 1; ++b) {
      if (b < 0 && word == first_word) { continue; }
      bool const zero_prefix_tail = ((flags >> (b + 2)) & 3u) == 3u;
      bool const data_follows =
        !((flags >> (b + 4)) & 1u) || prefix_bytes * word + b + prefix_bytes >= window_bytes;
      if (zero_prefix_tail && data_follows) {
        candidate = prefix_bytes * word + b;
        break;
      }
    }
    if (candidate >= 0 && candidate < limit) { return candidate; }
    zero_flags = next_flags;
  }
  return -1;
}

/// Follows candidate prefixes across slices and emits entries only when the chain from lane zero
/// verifies. Returns the entry count and next page-relative cursor, or zero entries on fallback.
template <int32_t SliceBytes = slice_bytes, typename Emit>
__device__ inline cuda::std::pair<int32_t, int32_t> parse_window(warp_type const& warp,
                                                                 uint32_t const* window,
                                                                 int32_t window_start,
                                                                 int32_t window_bytes,
                                                                 int32_t data_size,
                                                                 int32_t cursor_offset,
                                                                 int32_t* slice_starts,
                                                                 uint32_t limit,
                                                                 Emit emit)
{
  constexpr int32_t warp_size = cudf::detail::warp_size;
  static_assert(SliceBytes % prefix_bytes == 0 and (SliceBytes / prefix_bytes) % warp_size == 1,
                "Slice size must be 4 * (32 * n + 1) bytes");
  int32_t const lane        = warp.thread_rank();
  int32_t const slice_begin = lane * SliceBytes;
  int32_t const slice_end   = cuda::std::min(slice_begin + SliceBytes, window_bytes);
  int32_t start             = -1;
  if (lane == 0) {
    start = cursor_offset;
  } else if (slice_begin < window_bytes) {
    start = first_candidate_prefix(window, slice_begin, slice_end, window_bytes);
  }
  int32_t count     = 0;
  int32_t chain_end = start;
  bool invalid      = false;
  if (start >= 0) {
    int32_t offset = start;
    while (offset < slice_end) {
      if (offset + prefix_bytes > window_bytes) { break; }  // The next prefix is not in this window
      int32_t const length = read_length_prefix(window, offset);
      // The aligned window can start before the page. Its relative end must also fit in int32_t.
      auto const max_length = cuda::std::min(data_size - (window_start + offset),
                                             cuda::std::numeric_limits<int32_t>::max() - offset) -
                              prefix_bytes;
      if (static_cast<uint32_t>(length) > static_cast<uint32_t>(max_length)) {
        invalid = true;
        break;
      }
      offset += prefix_bytes + length;
      ++count;
    }
    chain_end = offset;
  }
  slice_starts[lane] = start;
  warp.sync();
  auto const terminal = start < 0 or chain_end > window_bytes - prefix_bytes;
  auto const next     = terminal ? warp_size : chain_end / SliceBytes;
  // The two terminal values distinguish a verified end from a broken link.
  auto successor =
    invalid or (!terminal and slice_starts[next] != chain_end) ? warp_size + 1 : next;
  warp.sync();  // The caller can reuse slice_starts after an invalid chain.
  uint32_t visited = 1u << lane;
#pragma unroll
  for (int32_t stride = 1; stride < warp_size; stride *= 2) {
    auto const source       = successor < warp_size ? successor : lane;
    auto const next_link    = warp.shfl(successor, source);
    auto const next_visited = warp.shfl(visited, source);
    if (successor < warp_size) {
      visited |= next_visited;
      successor = next_link;
    }
  }
  if (warp.shfl(successor, 0) != warp_size) { return {0, 0}; }
  auto const on_chain = warp.shfl(visited, 0);
  auto const mine     = ((on_chain >> lane) & 1u) ? count : 0;
  auto const inclusive =
    cooperative_groups::inclusive_scan(warp, mine, cooperative_groups::plus<int32_t>{});
  auto const first = inclusive - mine;
  auto const total = warp.shfl(inclusive, warp_size - 1);
  auto const n     = static_cast<int32_t>(cuda::std::min<uint32_t>(total, limit));
  auto offset      = start;
  for (int32_t i = first; i < cuda::std::min(inclusive, n); ++i) {
    auto const length = read_length_prefix(window, offset);
    emit(i, window_start + offset + prefix_bytes, length);
    offset += prefix_bytes + length;
  }
  auto const last_lane =
    n == total
      ? cuda::std::bit_width(on_chain) - 1
      : cuda::std::countr_zero(static_cast<uint32_t>(warp.ballot(first < n and inclusive >= n)));
  return {n, window_start + warp.shfl(offset, last_lane)};
}

}  // namespace prefix_parser
}  // namespace cudf::io::parquet::detail
