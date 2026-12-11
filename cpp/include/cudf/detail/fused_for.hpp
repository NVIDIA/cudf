/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cudf/packed_types.hpp>
#include <cudf/table/table.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/export.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cuda/stream>

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace cudf::detail {

/**
 * @brief Physical representation of a segment's values.
 */
enum class fused_for_layout : std::uint8_t {
  raw,        ///< Values stored unchanged
  bitpacked,  ///< Offsets from a reference, each in the same exact bit width
  lanes,      ///< Rows of 64-bit lanes, each lane with its own reference and bit width
  linear      ///< Values that grow by one constant step, stored as that step
};

/**
 * @brief Describes one independently encoded segment of a fused
 * frame-of-reference payload.
 *
 * A raw segment stores `element_count` values of `logical_width` bytes
 * unchanged. A bitpacked segment stores `bit_width` bits per unsigned offset,
 * and each logical value is reconstructed as `reference + offset`, modulo the
 * logical width.
 *
 * A `fused_for_layout::lanes` segment holds `element_count` rows of
 * `lane_count` 64-bit lanes, such as the characters of a strings column whose
 * rows all have one width. Its wire bytes begin with one 64-bit reference per
 * lane and one bit width per lane, padded to 8 bytes, followed by one bitpacked
 * stream of offsets per lane, each padded to 8 bytes. A lane of width 64 is
 * stored raw. Its `logical_width` is 8, and its `bit_width` and `reference`
 * are zero.
 *
 * A `fused_for_layout::linear` segment reconstructs value `i` as
 * `reference + i * step`, modulo the logical width, where `step` is the one
 * 64-bit value its wire bytes hold. Its `bit_width` is zero.
 *
 * Every other segment has a zero `lane_count`. All offsets are byte offsets.
 */
struct alignas(8) fused_for_segment {
  std::uint64_t wire_offset;     ///< Byte offset of the segment in the device buffer
  std::uint64_t logical_offset;  ///< Byte offset of the segment in the reconstructed buffer
  std::uint64_t reference;       ///< Frame-of-reference base, stored as unsigned bits
  std::uint32_t element_count;   ///< Number of logical values in the segment
  std::uint8_t logical_width;    ///< Width in bytes of one reconstructed value
  std::uint8_t bit_width;        ///< Bits per offset of a bitpacked segment, else 0
  fused_for_layout layout;       ///< Physical representation of the values
  std::uint8_t lane_count{};     ///< Lanes per row of a `fused_for_layout::lanes` segment, or 0
};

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
  std::size_t tile_bytes{32 * 1024};  ///< Logical bytes per tile, a power of two from 1 to 32 KiB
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
 * raw. Each tile is represented by one `fused_for_segment` descriptor.
 *
 * Each partition's device buffer begins with its segment descriptors, followed
 * by the encoded segments, so decoding needs no host copy of the descriptors.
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
 * @return One fused payload per partition
 */
CUDF_EXPORT std::vector<packed_columns> contiguous_split_fused_for(
  table_view const& input,
  std::span<size_type const> splits,
  fused_for_options const& options,
  cuda::stream_ref stream,
  cudf::memory_resources mr);

/**
 * @brief Pack a table with the same fused frame-of-reference transform.
 *
 * @param input Input table
 * @param options Tile size
 * @param stream CUDA stream used for all work
 * @param mr Device memory resources for the returned packed allocation and temporaries
 * @return One fused payload
 */
CUDF_EXPORT packed_columns pack_fused_for(table_view const& input,
                                          fused_for_options const& options,
                                          cuda::stream_ref stream,
                                          cudf::memory_resources mr);

/**
 * @brief Returns whether `metadata` is the metadata of a fused frame-of-reference payload.
 *
 * @param metadata Packed metadata of any format
 * @return Whether `metadata` holds a complete fused FOR header
 */
CUDF_EXPORT bool is_fused_for(std::span<std::uint8_t const> metadata);

/**
 * @brief Returns the sizes recorded in the metadata of a fused frame-of-reference payload.
 *
 * @throw cudf::logic_error if `metadata` is not fused FOR metadata or is truncated
 *
 * @param metadata Metadata of a payload produced by `contiguous_split_fused_for` or
 * `pack_fused_for`
 * @return The segment count and the decoded size
 */
CUDF_EXPORT fused_for_info get_fused_for_info(std::span<std::uint8_t const> metadata);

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
 * metadata is not a complete fused FOR header, or its device buffer cannot hold
 * the segment descriptors the header counts
 *
 * @param input Payload produced by `contiguous_split_fused_for` or
 * `pack_fused_for`, whose device buffer must be ready on `stream`. The payload
 * is consumed and its device buffer is released on `stream` after the decode.
 * @param stream CUDA stream used for all work
 * @param mr Device memory resources for the reconstructed packed allocation
 * @return Ordinary packed columns containing the reconstructed values
 */
CUDF_EXPORT packed_columns decode_fused_for(packed_columns&& input,
                                            cuda::stream_ref stream,
                                            cudf::memory_resources mr);

}  // namespace cudf::detail
