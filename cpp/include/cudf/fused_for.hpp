/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cudf/packed_types.hpp>
#include <cudf/table/table.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/export.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cuda/stream>

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

/**
 * @file
 * @brief Fused frame-of-reference (FOR) packing of tables
 */

namespace CUDF_EXPORT cudf {
namespace experimental {

/**
 * @addtogroup copy_split
 * @{
 */

/**
 * @brief Sizes recorded in the metadata of a fused frame-of-reference payload.
 */
struct fused_for_info {
  std::size_t segment_count;  ///< Segment descriptors at the start of the device buffer
  std::size_t decoded_size;   ///< Size of the device buffer `decode_fused_for` returns
};

/**
 * @brief Controls fused FOR packing.
 */
struct fused_for_options {
  std::size_t tile_bytes{32 * 1024};  ///< Logical bytes per tile: a power of two, 1 KiB to 32 KiB
};

/**
 * @brief Split and pack a table while applying tiled frame-of-reference
 * narrowing to eligible top-level integral, fixed-point, timestamp, and
 * duration columns.
 *
 * The transform is fused into the copy that materializes each packed
 * partition. The offsets of top-level strings columns are narrowed the same
 * way, or stored as one step when the rows of a tile have one width. The
 * characters of a tile whose rows all have one width of 8, 16, 32, or 64 bytes
 * are narrowed as 64-bit lanes, each lane with its own reference and width.
 * Unsupported columns and tiles whose values cannot be narrowed are copied
 * raw. Each tile is represented by one segment descriptor.
 *
 * Each partition's device buffer begins with its segment descriptors, followed
 * by the encoded segments, so decoding needs no host copy of the descriptors.
 * The buffer keeps the allocation sized for the unencoded partition, so its
 * `capacity()`, the memory it holds, can exceed its `size()`.
 * Its metadata records the segment count and the decoded size, followed by the
 * packed metadata of the decoded table, under a format version that readers of
 * packed metadata such as `cudf::unpack` reject. Fused payloads are valid only
 * for the cuDF build that produced them.
 *
 * @param input Input table
 * @param splits Row indices at which to split `input`
 * @param options Tile size
 * @param stream CUDA stream used for all work
 * @param mr Device memory resources for the returned packed allocations and temporaries
 * @return One fused payload per partition, or none if `input` has neither columns nor rows
 */
std::vector<packed_columns> contiguous_split_fused_for(
  table_view const& input,
  std::span<size_type const> splits,
  fused_for_options const& options = {},
  cuda::stream_ref stream          = cudf::get_default_stream(),
  cudf::memory_resources mr        = cudf::get_current_device_resource_ref());

/**
 * @brief Pack a table with the same fused frame-of-reference transform.
 *
 * @param input Input table
 * @param options Tile size
 * @param stream CUDA stream used for all work
 * @param mr Device memory resources for the returned packed allocation and temporaries
 * @return One fused payload
 */
packed_columns pack_fused_for(table_view const& input,
                              fused_for_options const& options = {},
                              cuda::stream_ref stream          = cudf::get_default_stream(),
                              cudf::memory_resources mr = cudf::get_current_device_resource_ref());

/**
 * @brief Returns whether `metadata` is the metadata of a fused frame-of-reference payload.
 *
 * @param metadata Packed metadata of any format
 * @return Whether `metadata` holds a complete fused FOR header
 */
bool is_fused_for(std::span<std::uint8_t const> metadata);

/**
 * @brief Returns the sizes recorded in the metadata of a fused frame-of-reference payload.
 *
 * @throw cudf::logic_error if `metadata` is not fused FOR metadata or is truncated
 *
 * @param metadata Metadata of a payload produced by `contiguous_split_fused_for` or
 * `pack_fused_for`
 * @return The segment count and the decoded size
 */
fused_for_info get_fused_for_info(std::span<std::uint8_t const> metadata);

/**
 * @brief Reconstruct ordinary packed columns from a fused
 * frame-of-reference payload.
 *
 * Each segment is reconstructed once, directly into its final location in the
 * packed layout. Only the header and the size of the descriptor area are
 * checked: the segment descriptors are trusted, so a corrupt payload may
 * produce incorrect data or out-of-bounds device accesses instead of an error.
 *
 * @throw cudf::logic_error if `input` lacks metadata or a device buffer, its
 * metadata is not a complete fused FOR header, its device buffer cannot hold the
 * segment descriptors the header counts, or it has data but no segments
 *
 * @param input Payload produced by `contiguous_split_fused_for` or
 * `pack_fused_for`, whose device buffer must be ready on `stream`. The payload
 * is consumed and its device buffer is released on `stream` after the decode.
 * @param stream CUDA stream used for all work
 * @param mr Device memory resources for the reconstructed packed allocation
 * @return Ordinary packed columns containing the reconstructed values
 */
packed_columns decode_fused_for(
  packed_columns&& input,
  cuda::stream_ref stream   = cudf::get_default_stream(),
  cudf::memory_resources mr = cudf::get_current_device_resource_ref());

/** @} */
}  // namespace experimental
}  // namespace CUDF_EXPORT cudf
