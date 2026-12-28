/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "segment_chunk.hpp"
#include "segmented_reduction_schedule.hpp"

#include <cudf/detail/iterator.cuh>
#include <cudf/detail/utilities/cuda.cuh>
#include <cudf/detail/utilities/cuda_memcpy.hpp>
#include <cudf/detail/utilities/integer_utils.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/span.hpp>

#include <rmm/exec_policy.hpp>

#include <cuda/buffer>
#include <cuda/iterator>
#include <cuda/std/algorithm.min.h>
#include <cuda/std/algorithm.upper_bound.h>
#include <cuda/std/cstdint>
#include <cuda/stream>
#include <cuda_runtime_api.h>
#include <thrust/copy.h>
#include <thrust/count.h>
#include <thrust/gather.h>
#include <thrust/partition.h>
#include <thrust/scan.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>
#include <thrust/tabulate.h>

#include <cstddef>
#include <optional>

namespace cudf::detail {

/// The largest segment handled directly by a warp, and the size of a long-segment chunk.
inline constexpr size_type segment_chunk_rows = 1024;

/// Classifies segments by length. The row iterator supplies input row IDs for chunk ordering.
/// A counting iterator supplies row IDs for contiguous segments.
template <typename RowIterator>
segmented_reduction_schedule make_grouped_rows(RowIterator rows,
                                               device_span<size_type const> offsets,
                                               std::optional<size_type> max_segment_size,
                                               cuda::stream_ref stream,
                                               cudf::memory_resources mr)
{
  segmented_reduction_schedule grouped{stream, mr.get_output_mr()};
  auto const num_groups = static_cast<size_type>(offsets.size() - 1);
  if (num_groups == 0 || (max_segment_size && *max_segment_size <= warp_size)) { return grouped; }

  auto const policy     = rmm::exec_policy_nosync(stream, mr.get_temporary_mr());
  auto const group_ids  = cuda::counting_iterator<size_type>{0};
  auto const needs_warp = [offsets = offsets.begin()] __device__(size_type group) {
    return offsets[group + 1] - offsets[group] > warp_size;
  };
  // Only groups wider than a warp need compact IDs and warp work.
  auto const num_warp_groups =
    static_cast<size_type>(thrust::count_if(policy, group_ids, group_ids + num_groups, needs_warp));
  if (num_warp_groups == 0) { return grouped; }
  grouped.warp_groups = cuda::device_buffer<size_type>{
    stream, mr.get_output_mr(), static_cast<std::size_t>(num_warp_groups), cuda::no_init};
  thrust::copy_if(
    policy, group_ids, group_ids + num_groups, grouped.warp_groups.data(), needs_warp);
  if (max_segment_size && *max_segment_size <= segment_chunk_rows) { return grouped; }

  auto const long_groups =
    thrust::partition(policy,
                      grouped.warp_groups.data(),
                      grouped.warp_groups.data() + grouped.warp_groups.size(),
                      [offsets = offsets.begin()] __device__(size_type group) {
                        return offsets[group + 1] - offsets[group] <= segment_chunk_rows;
                      });
  auto const num_long_groups =
    static_cast<size_type>(grouped.warp_groups.data() + grouped.warp_groups.size() - long_groups);
  if (num_long_groups == 0) { return grouped; }

  auto const chunk_counts = cudf::detail::make_counting_transform_iterator(
    0, [offsets = offsets.begin(), long_groups] __device__(size_type index) -> size_type {
      auto const group = long_groups[index];
      return cudf::detail::div_rounding_up_safe(offsets[group + 1] - offsets[group],
                                                segment_chunk_rows);
    });
  grouped.group_chunks = cuda::device_buffer<size_type>{
    stream, mr.get_output_mr(), static_cast<std::size_t>(num_long_groups) + 1, cuda::no_init};
  CUDF_CUDA_TRY(cudaMemsetAsync(grouped.group_chunks.data(), 0, sizeof(size_type), stream.get()));
  thrust::inclusive_scan(
    policy, chunk_counts, chunk_counts + num_long_groups, grouped.group_chunks.data() + 1);
  size_type num_chunks;
  cudf::detail::cuda_memcpy<size_type>(
    host_span<size_type>{&num_chunks, 1},
    device_span<size_type const>{grouped.group_chunks.data() + num_long_groups, 1},
    stream);

  // Short groups leave gaps between chunks. Store both endpoints of each chunk.
  grouped.chunk_ranges = cuda::device_buffer<segment_chunk>{
    stream, mr.get_output_mr(), static_cast<std::size_t>(num_chunks), cuda::no_init};
  thrust::tabulate(
    policy,
    grouped.chunk_ranges.data(),
    grouped.chunk_ranges.data() + grouped.chunk_ranges.size(),
    [offsets = offsets.begin(),
     long_groups,
     group_chunks     = grouped.group_chunks.data(),
     group_chunks_end = grouped.group_chunks.data() +
                        grouped.group_chunks.size()] __device__(size_type chunk) -> segment_chunk {
      auto const index = static_cast<size_type>(
        cuda::std::upper_bound(group_chunks, group_chunks_end, chunk) - group_chunks - 1);
      auto const group = long_groups[index];
      auto const begin =
        static_cast<cuda::std::int64_t>(offsets[group]) +
        static_cast<cuda::std::int64_t>(chunk - group_chunks[index]) * segment_chunk_rows;
      auto const end = cuda::std::min(begin + segment_chunk_rows,
                                      static_cast<cuda::std::int64_t>(offsets[group + 1]));
      return {static_cast<size_type>(begin), static_cast<size_type>(end)};
    });

  // Reuse a first-stored-row scheduling hint for long chunks across all value columns.
  cuda::device_buffer<size_type> first_rows(
    stream, mr.get_temporary_mr(), num_chunks, cuda::no_init);
  auto const chunk_begins = cuda::transform_iterator{
    grouped.chunk_ranges.data(),
    [] __device__(segment_chunk const& range) -> size_type { return range.begin; }};
  thrust::gather(policy, chunk_begins, chunk_begins + num_chunks, rows, first_rows.data());
  grouped.chunk_order = cuda::device_buffer<size_type>{
    stream, mr.get_output_mr(), static_cast<std::size_t>(num_chunks), cuda::no_init};
  thrust::sequence(
    policy, grouped.chunk_order.data(), grouped.chunk_order.data() + grouped.chunk_order.size());
  thrust::sort_by_key(
    policy, first_rows.data(), first_rows.data() + first_rows.size(), grouped.chunk_order.data());
  return grouped;
}

}  // namespace cudf::detail
