/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "segment_chunk.hpp"

#include <cudf/types.hpp>

#include <cuda/buffer>
#include <cuda/memory_resource>
#include <cuda/stream>

namespace cudf::detail {

struct segmented_reduction_schedule {
  cuda::device_buffer<size_type> warp_groups;   ///< Segment IDs for warp work, then long segments.
  cuda::device_buffer<size_type> group_chunks;  ///< Partial-state offsets for long segments.
  cuda::device_buffer<segment_chunk> chunk_ranges;
  cuda::device_buffer<size_type> chunk_order;  ///< Chunk IDs in order of their first input row.

  segmented_reduction_schedule(cuda::stream_ref stream, cuda::mr::device_resource_ref mr)
    : warp_groups{stream, mr},
      group_chunks{stream, mr},
      chunk_ranges{stream, mr},
      chunk_order{stream, mr}
  {
  }

  size_type num_long_groups() const
  {
    return group_chunks.empty() ? 0 : static_cast<size_type>(group_chunks.size() - 1);
  }

  size_type num_direct_groups() const
  {
    return static_cast<size_type>(warp_groups.size()) - num_long_groups();
  }
};

}  // namespace cudf::detail
