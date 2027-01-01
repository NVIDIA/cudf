/*
 * SPDX-FileCopyrightText: Copyright (c) 2026-2027, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cudf/types.hpp>

#include <cub/block/block_radix_sort.cuh>
#include <cuda/std/algorithm.min.h>
#include <cuda/std/optional>

#include <cstdint>

namespace cudf::detail {

// Builds a tile-local compressed sparse row (CSR) layout for cooperative reduction.
//
// Sorting segment IDs with their tile-relative row offsets gives each segment a contiguous range
// in `row_offsets`. The CSR stores each range's start in `begins` and its exclusive end in `ends`.
// Each assigned lane reduces its share of the range into a private state. The lanes then merge
// their states cooperatively, avoiding contention on a shared per-segment accumulator.
//
// `num_segments` must be in `[1, BlockSize]` because one thread initializes each segment's range.
// Both `begins` and `ends` must have at least `num_segments` entries, including for segments
// absent from this tile. The getter `segment_at(row)` must return an ID in `[0, num_segments)`.
//
// Both `sorted_segments` and `row_offsets` must hold `BlockSize * ItemsPerThread` entries.
// Add the 64-bit tile start to a row offset to get its original row index. Returns the number of
// input rows in the tile.
// The caller must synchronize before reading the ranges.
template <int32_t BlockSize,
          int32_t ItemsPerThread,
          typename SegmentAt,
          typename RowOffset,
          typename Offset>
__device__ int64_t sort_tile_by_segment(SegmentAt&& segment_at,
                                        int64_t thread_rank,
                                        int64_t tile_index,
                                        int64_t tile_size,
                                        int64_t num_rows,
                                        int32_t num_segments,
                                        uint32_t* __restrict__ sorted_segments,
                                        RowOffset* __restrict__ row_offsets,
                                        Offset* __restrict__ begins,
                                        Offset* __restrict__ ends)
{
  using radix_sort = cub::BlockRadixSort<uint32_t, BlockSize, ItemsPerThread, RowOffset>;

  __shared__ typename radix_sort::TempStorage storage;

  auto start       = tile_index * tile_size;
  auto tile_length = cuda::std::min(tile_size, num_rows - start);

  uint32_t local_segments[ItemsPerThread];
  RowOffset local_row_offsets[ItemsPerThread];

  // Adjacent threads load adjacent rows for coalesced reads. Padding uses the
  // num_segments sentinel so it sorts after every valid segment.
  for (int32_t item = 0; item < ItemsPerThread; ++item) {
    auto position        = item * BlockSize + thread_rank;
    auto segment         = position < tile_length ? segment_at(start + position) : num_segments;
    local_segments[item] = static_cast<uint32_t>(segment);
    local_row_offsets[item] =
      position < tile_length ? static_cast<RowOffset>(position) : RowOffset{0};
  }

  // Sort only the low bits needed to represent all segment IDs and the num_segments sentinel.
  // Striped output gives adjacent threads consecutive sorted positions for each item.
  radix_sort(storage).SortBlockedToStriped(
    local_segments, local_row_offsets, 0, 32 - __clz(num_segments));

  // Write each sorted segment ID and its tile-relative row offset at the same position.
  // The boundary scan below compares neighboring segment IDs in this order.
  for (int32_t item = 0; item < ItemsPerThread; ++item) {
    auto position             = item * BlockSize + thread_rank;
    sorted_segments[position] = local_segments[item];
    row_offsets[position]     = local_row_offsets[item];
  }

  // The boundary scan fills offsets only for segments present in this tile.
  // Start each segment with an empty range so absent segments have no rows.
  if (thread_rank < num_segments) {
    begins[thread_rank] = 0;
    ends[thread_rank]   = 0;
  }

  __syncthreads();

  // Equal IDs are consecutive after sorting. The first row of each run records
  // its start, and the last row records the exclusive end.
  for (auto position = thread_rank; position < tile_length; position += BlockSize) {
    auto segment = static_cast<int32_t>(sorted_segments[position]);
    if (segment < num_segments) {
      if ((position == 0) || (sorted_segments[position - 1] != sorted_segments[position])) {
        begins[segment] = static_cast<Offset>(position);
      }
      if ((position == tile_length - 1) ||
          (sorted_segments[position + 1] != sorted_segments[position])) {
        ends[segment] = static_cast<Offset>(position + 1);
      }
    }
  }

  return tile_length;
}

// Returns the segment that covers at least two thirds of the sorted tile, if one exists.
template <typename Offset>
__device__ cuda::std::optional<int32_t> find_dominant_segment(
  int64_t tile_length,
  int32_t num_segments,
  uint32_t const* __restrict__ sorted_segments,
  Offset const* __restrict__ begins,
  Offset const* __restrict__ ends)
{
  // A segment covering at least two thirds of the tile includes the sorted midpoint.
  auto middle = sorted_segments[tile_length >> 1];

  if (middle >= num_segments) { return cuda::std::nullopt; }

  auto segment_length = static_cast<int64_t>(ends[middle]) - static_cast<int64_t>(begins[middle]);

  if ((3 * segment_length) < (2 * tile_length)) { return cuda::std::nullopt; }

  return static_cast<int32_t>(middle);
}

}  // namespace cudf::detail
