/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>

namespace cudf::detail {

/**
 * @brief Physical representation of a segment's values.
 */
enum class fused_for_layout : std::uint8_t {
  raw,        ///< Values stored unchanged
  bitpacked,  ///< Offsets from one reference, all in one bit width
  lanes,      ///< Bitpacked per 64-bit lane: each lane of a row has its own reference and bit width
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
 * stream of offsets per lane, each padded to 8 bytes; a lane of width 64 holds
 * whole 64-bit offsets. The segment's `logical_width` is 8, and its
 * `bit_width` and `reference` are zero.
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

}  // namespace cudf::detail
