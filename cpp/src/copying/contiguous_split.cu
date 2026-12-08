/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "io/comp/compression.hpp"
#include "io/comp/decompression.hpp"
#include "io/comp/nvcomp_adapter.hpp"

#include <cudf/column/column_device_view.cuh>
#include <cudf/column/column_view.hpp>
#include <cudf/contiguous_split.hpp>
#include <cudf/detail/contiguous_split.hpp>
#include <cudf/detail/copy.hpp>
#include <cudf/detail/fused_for.hpp>
#include <cudf/detail/iterator.cuh>
#include <cudf/detail/null_mask.hpp>
#include <cudf/detail/nvtx/ranges.hpp>
#include <cudf/detail/offsets_iterator_factory.cuh>
#include <cudf/detail/utilities/assert.cuh>
#include <cudf/detail/utilities/batched_memcpy.hpp>
#include <cudf/detail/utilities/buffer_factories.hpp>
#include <cudf/detail/utilities/cuda.cuh>
#include <cudf/detail/utilities/cuda.hpp>
#include <cudf/detail/utilities/cuda_memcpy.hpp>
#include <cudf/detail/utilities/integer_utils.hpp>
#include <cudf/detail/utilities/vector_factories.hpp>
#include <cudf/dictionary/dictionary_column_view.hpp>
#include <cudf/io/detail/codec.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/structs/structs_column_view.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/utilities/bit.hpp>
#include <cudf/utilities/concepts.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <rmm/exec_policy.hpp>

#include <cub/agent/single_pass_scan_operators.cuh>
#include <cub/block/block_reduce.cuh>
#include <cub/thread/thread_operators.cuh>
#include <cuda/bit>
#include <cuda/buffer>
#include <cuda/cmath>
#include <cuda/devices>
#include <cuda/functional>
#include <cuda/iterator>
#include <cuda/std/algorithm.max.h>
#include <cuda/std/bit>
#include <cuda/std/execution>
#include <cuda/std/functional>
#include <cuda/std/limits>
#include <cuda/std/type_traits>
#include <cuda/std/utility>
#include <cuda/stream>
#include <thrust/binary_search.h>
#include <thrust/execution_policy.h>
#include <thrust/fill.h>
#include <thrust/for_each.h>
#include <thrust/reduce.h>
#include <thrust/scan.h>
#include <thrust/transform.h>

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>

namespace cudf {
namespace {

// Align all column size allocations to this boundary so that all output column buffers
// start at that alignment.
static constexpr std::size_t split_align = 64;

// The size that contiguous split uses internally as the GPU unit of work.
// The number of `desired_batch_size` batches equals the number of CUDA blocks
// that will be used for the main kernel launch (`copy_partitions`).
static constexpr std::size_t desired_batch_size = 1 * 1024 * 1024;

/**
 * @brief Struct which contains information on a source buffer.
 *
 * The definition of "buffer" used throughout this module is a component piece of a
 * cudf column. So for example, a fixed-width column with validity would have 2 associated
 * buffers : the data itself and the validity buffer.  contiguous_split operates by breaking
 * each column up into it's individual components and copying each one as a separate kernel
 * block.
 */
struct src_buf_info {
  src_buf_info() = default;

  src_buf_info(cudf::type_id _type,
               column_view const offsets,
               int _offset_stack_pos,
               int _parent_offsets_index,
               bool _is_validity,
               size_type _column_offset)
    : type(_type),
      offsets(detail::offsetalator_factory::make_input_iterator(offsets)),
      is_offsets{!offsets.is_empty()},
      offset_stack_pos(_offset_stack_pos),
      parent_offsets_index(_parent_offsets_index),
      is_validity(_is_validity),
      column_offset(_column_offset)
  {
  }

  src_buf_info(cudf::type_id _type,
               int _offset_stack_pos,
               int _parent_offsets_index,
               bool _is_validity,
               size_type _column_offset)
    : type(_type),
      offset_stack_pos(_offset_stack_pos),
      parent_offsets_index(_parent_offsets_index),
      is_validity(_is_validity),
      column_offset(_column_offset)
  {
  }

  cudf::type_id type{cudf::type_id::EMPTY};
  detail::input_offsetalator offsets{};
  bool is_offsets{false};             // offsets if I am an offset buffer
  int offset_stack_pos{0};            // position in the offset stack buffer
  int parent_offsets_index{-1};       // immediate parent that has offsets, or -1 if none
  bool is_validity{false};            // if I am a validity buffer
  size_type column_offset{0};         // offset in the case of a sliced column
  size_type full_copy_row_count{-1};  // rows I copy in full, or -1 if I follow the splits
};

/**
 * @brief Struct which contains information on a destination buffer.
 *
 * Similar to src_buf_info, dst_buf_info contains information on a destination buffer we
 * are going to copy to.  If we have N input buffers (which come from X columns), and
 * M partitions, then we have N*M destination buffers.
 */
struct dst_buf_info {
  // constant across all copy commands for this buffer
  std::size_t buf_size;      // total size of buffer, including padding
  std::size_t num_elements;  // # of elements to be copied
  int element_size;          // size of each element in bytes
  std::size_t num_rows;  // # of rows to be copied(which may be different from num_elements in the
                         // case of validity or offset buffers)

  int64_t src_element_index;  // element index to start reading from my associated source buffer
  std::size_t dst_offset;     // my offset into the per-partition allocation
  int64_t value_shift;        // amount to shift values down by (for offset buffers)
  int bit_shift;              // # of bits to shift right by (for validity buffers)
  size_type valid_count;      // validity count for this block of work
  bool is_offsets;            // whether or not this is an offsets buffer

  int src_buf_index;  // source buffer index
  int dst_buf_index;  // destination buffer index
};

struct compression_region_layout {
  std::size_t uncompressed_offset;
  std::size_t uncompressed_bytes;  ///< Packed buffer size, including trailing padding
  std::size_t data_bytes;  ///< Number of bytes, from the region start, that hold column data
  cudf::type_id type;
  cudf::experimental::pack_region_kind kind;
  std::vector<size_type> column_path;  ///< See `pack_region_info::column_path`
  uint8_t const* direct_source;
  dst_buf_info copy;  ///< Copies the region from its source columns into the payload layout
};

/**
 * @brief A range of copy batches or compression blocks whose output fits a bounded staging buffer.
 */
struct pack_window {
  std::size_t first_item;      ///< Index of the first copy batch or compression block
  std::size_t end_item;        ///< One past the index of the last item
  std::size_t payload_offset;  ///< Payload offset of the window's first byte
  std::size_t bytes;           ///< Staging bytes; for copy windows, also the payload bytes spanned
};

/**
 * @brief Copy a single buffer of column data, shifting values (for offset columns),
 * and validity (for validity buffers) as necessary.
 *
 * Copies a single partition of a source column buffer to a destination buffer. Shifts
 * element values by value_shift in the case of a buffer of offsets (value_shift will
 * only ever be > 0 in that case).  Shifts elements bitwise by bit_shift in the case of
 * a validity buffer (bit_shift will only ever be > 0 in that case).  This function assumes
 * value_shift and bit_shift will never be > 0 at the same time.
 *
 * This function expects:
 * - src may be a misaligned address
 * - dst must be an aligned address
 *
 * This function always does the ALU work related to value_shift and bit_shift because it is
 * entirely memory-bandwidth bound.
 *
 * @param dst Destination buffer
 * @param src Source buffer
 * @param t Thread index
 * @param dst_info Destination buffer info containing element count, sizes, shifts, and validity
 * @param stride Size of the kernel block
 */
template <int block_size, bool is_offsets, typename offset_type = int32_t>
__device__ void copy_buffer(uint8_t* __restrict__ dst,
                            uint8_t const* __restrict__ src,
                            int t,
                            dst_buf_info& dst_info,
                            uint32_t stride)
{
  size_type thread_valid_count = 0;
  size_type* valid_count       = dst_info.valid_count > 0 ? &dst_info.valid_count : nullptr;
  auto const value_shift       = dst_info.value_shift;
  auto const bit_shift         = dst_info.bit_shift;
  auto const num_elements      = dst_info.num_elements;
  auto const element_size      = dst_info.element_size;
  auto const num_rows          = dst_info.num_rows;

  src += (dst_info.src_element_index * element_size);

  // handle misalignment. read 16 bytes in 4 byte reads. write in a single 16 byte store.
  std::size_t const num_bytes = num_elements * element_size;
  // how many bytes we're misaligned from 4-byte alignment
  uint32_t const ofs = reinterpret_cast<uintptr_t>(src) % 4;
  std::size_t pos    = t * 16;
  stride *= 16;
  while (pos + 20 <= num_bytes) {
    // read from the nearest aligned address.
    uint32_t const* in32 = reinterpret_cast<uint32_t const*>((src + pos) - ofs);
    uint4 v              = uint4{in32[0], in32[1], in32[2], in32[3]};
    if constexpr (is_offsets) {
      if constexpr (sizeof(offset_type) == 8) {
        ulong2& lv = reinterpret_cast<ulong2&>(v);
        lv.x -= value_shift;
        lv.y -= value_shift;
      } else {
        v.x -= value_shift;
        v.y -= value_shift;
        v.z -= value_shift;
        v.w -= value_shift;
      }
    } else {
      if (ofs || bit_shift) {
        v.x = __funnelshift_r(v.x, v.y, ofs * 8 + bit_shift);
        v.y = __funnelshift_r(v.y, v.z, ofs * 8 + bit_shift);
        v.z = __funnelshift_r(v.z, v.w, ofs * 8 + bit_shift);
        v.w = __funnelshift_r(v.w, in32[4], ofs * 8 + bit_shift);
      }
    }
    reinterpret_cast<uint4*>(dst)[pos / 16] = v;
    if (valid_count) {
      thread_valid_count += (__popc(v.x) + __popc(v.y) + __popc(v.z) + __popc(v.w));
    }
    pos += stride;
  }

  // copy trailing bytes
  if (t == 0) {
    std::size_t remainder;
    if (num_bytes < 16) {
      remainder = num_bytes;
    } else {
      std::size_t const last_bracket = (num_bytes / 16) * 16;
      remainder                      = num_bytes - last_bracket;
      if (remainder < 4) {
        // we had less than 20 bytes for the last possible 16 byte copy, so copy 16 + the extra
        remainder += 16;
      }
    }

    // if we're performing a value shift (offsets)
    if constexpr (is_offsets) {
      std::size_t idx = (num_bytes - remainder) / sizeof(offset_type);
      while (remainder) {
        reinterpret_cast<offset_type*>(dst)[idx] =
          reinterpret_cast<offset_type const*>(src)[idx] - value_shift;
        idx++;
        remainder -= sizeof(offset_type);
      }
    }
    // if we're performing a bit shift (validity)
    else if (bit_shift) {
      // the # of bytes and alignment must be a multiple of 4.
      std::size_t idx = (num_bytes - remainder) / 4;
      uint32_t v      = remainder > 0 ? reinterpret_cast<uint32_t const*>(src)[idx] : 0;

      constexpr size_type rows_per_element = 32;
      auto const have_trailing_bits = ((num_elements * rows_per_element) - num_rows) < bit_shift;
      while (remainder) {
        // if we're at the very last word of a validity copy, we do not always need to read the next
        // word to get the final trailing bits.
        auto const read_trailing_bits = bit_shift > 0 && remainder == 4 && have_trailing_bits;
        uint32_t const next           = (read_trailing_bits || remainder > 4)
                                          ? (reinterpret_cast<uint32_t const*>(src)[idx + 1])
                                          : 0;

        uint32_t const val = (v >> bit_shift) | (next << (32 - bit_shift));
        if (valid_count) { thread_valid_count += __popc(val); }
        reinterpret_cast<uint32_t*>(dst)[idx] = val;
        v                                     = next;
        idx++;
        remainder -= 4;
      }
    } else {
      while (remainder) {
        std::size_t const idx = num_bytes - remainder--;
        uint32_t const val    = reinterpret_cast<uint8_t const*>(src)[idx];
        if (valid_count) { thread_valid_count += __popc(val); }
        reinterpret_cast<uint8_t*>(dst)[idx] = val;
      }
    }
  }

  if (valid_count) {
    if (num_bytes == 0) {
      if (!t) { *valid_count = 0; }
    } else {
      using BlockReduce = cub::BlockReduce<size_type, block_size>;
      __shared__ typename BlockReduce::TempStorage temp_storage;
      size_type block_valid_count{BlockReduce(temp_storage).Sum(thread_valid_count)};
      if (!t) {
        // we may have copied more bits than there are actual rows in the output.
        // so we need to subtract off the count of any bits that shouldn't have been
        // considered during the copy step.
        std::size_t const max_row    = (num_bytes * 8);
        std::size_t const slack_bits = max_row > num_rows ? max_row - num_rows : 0;
        auto const slack_mask        = cuda::bitmask<bitmask_type>(
          detail::size_in_bits<bitmask_type>() - slack_bits, slack_bits);
        if (slack_mask > 0) {
          uint32_t const last_word = reinterpret_cast<uint32_t*>(dst + (num_bytes - 4))[0];
          block_valid_count -= __popc(last_word & slack_mask);
        }
        *valid_count = block_valid_count;
      }
    }
  }
}

/**
 * @brief Kernel which copies data from multiple source buffers to multiple
 * destination buffers.
 *
 * When doing a contiguous_split on X columns comprising N total internal buffers
 * with M splits, we end up having to copy N*M source/destination buffer pairs.
 * These logical copies are further subdivided to distribute the amount of work
 * to be done as evenly as possible across the multiprocessors on the device.
 * This kernel is arranged such that each block copies 1 source/destination pair.
 *
 * @param index_to_buffer A function that given a `buf_index` returns the destination buffer
 * @param src_bufs Input source buffers
 * @param buf_info Information on the range of values to be copied for each destination buffer
 * @param dst_offset_base Offset subtracted from each `dst_offset`, used to write a window of the
 * output into a buffer that starts at that offset
 */
template <int block_size, typename IndexToDstBuf>
CUDF_KERNEL void copy_partitions(IndexToDstBuf index_to_buffer,
                                 uint8_t const** src_bufs,
                                 dst_buf_info* buf_info,
                                 std::size_t dst_offset_base)
{
  auto const buf_index     = blockIdx.x;
  auto const src_buf_index = buf_info[buf_index].src_buf_index;

  // copy, shifting offsets and validity bits as needed
  auto& dst            = buf_info[buf_index];
  auto* const dst_data = index_to_buffer(buf_index) + (dst.dst_offset - dst_offset_base);
  if (dst.is_offsets) {
    if (dst.element_size == 4) {
      copy_buffer<block_size, true, int32_t>(
        dst_data, src_bufs[src_buf_index], threadIdx.x, dst, blockDim.x);
    }
    // wide offsets (for long strings)
    else {
      copy_buffer<block_size, true, int64_t>(
        dst_data, src_bufs[src_buf_index], threadIdx.x, dst, blockDim.x);
    }
  } else {
    copy_buffer<block_size, false>(dst_data, src_bufs[src_buf_index], threadIdx.x, dst, blockDim.x);
  }
}

namespace fused_for_impl {

/// CUDA threads used by each fused encode or decode block.
constexpr size_type threads_per_block = 256;

/// Number of value bits represented by one byte.
constexpr std::size_t bits_per_byte = std::numeric_limits<std::uint8_t>::digits;

/// Number of bits written by each bitpacking store.
constexpr std::size_t packing_word_bits = std::numeric_limits<std::uint32_t>::digits;

/// Alignment of the descriptor area and every encoded segment in the wire buffer.
constexpr std::size_t wire_alignment = 16;

/// Serialized size of one fused-FOR segment descriptor.
constexpr std::size_t segment_descriptor_bytes = 32;

/// Smallest supported fused frame-of-reference tile.
constexpr std::size_t minimum_tile_bytes = 1024;

/// Largest supported fused frame-of-reference tile.
constexpr std::size_t maximum_tile_bytes = 32 * 1024;

/// A constant tile needs no offset bits; its reference reconstructs every value.
constexpr std::uint8_t constant_bit_width = 0;

/// Maximum padding introduced when aligning one wire segment.
constexpr std::size_t max_segment_padding = wire_alignment - 1;

/// Bytes of one lane of a fixed-width strings row.
constexpr std::int64_t lane_bytes = sizeof(std::uint64_t);

/// Most lanes per row that a lanes segment encodes. Lane counts are powers of two, so rows of 8,
/// 16, 32, or 64 bytes are eligible.
constexpr int max_lanes = 8;

/// Bit width of a lane whose values are stored raw.
constexpr std::uint8_t raw_lane_bits = std::numeric_limits<std::uint64_t>::digits;

/// Alignment of the lane header and of each lane's stream within a lanes segment.
constexpr std::size_t lane_alignment = sizeof(std::uint64_t);

static_assert(wire_alignment % lane_alignment == 0);
// Every thread of a block then handles the same lane of every row it touches.
static_assert(threads_per_block % max_lanes == 0 && cudf::detail::warp_size % max_lanes == 0);

static_assert(packing_word_bits == sizeof(std::uint32_t) * bits_per_byte);
static_assert(sizeof(detail::fused_for_segment) == segment_descriptor_bytes);

/**
 * @brief Storage representation used to dispatch one eligible numeric source buffer.
 *
 * Chrono and fixed-point types are normalized to the integral representation
 * with which cuDF stores their values. Unsupported source buffers use `raw`.
 */
enum class storage_type : std::uint8_t {
  raw,
  int16,
  uint16,
  int32,
  uint32,
  int64,
  uint64,
  string_chars  ///< Characters of a top-level strings column, encoded as lanes where rows allow
};

/**
 * @brief Fused-FOR metadata retained for one source buffer.
 */
struct source_info {
  storage_type storage;
  size_type row_offsets_source{-1};  ///< Source buffer of the offsets of `string_chars`, or -1
};

/**
 * @brief Encoding selected for one numeric tile.
 */
struct tile_encoding {
  std::uint8_t width;               ///< Bytes per offset, or bits per offset when bitpacked
  detail::fused_for_layout layout;  ///< Physical representation written to the descriptor

  [[nodiscard]] __device__ bool is_bitpacked() const
  {
    return layout == detail::fused_for_layout::bitpacked;
  }
};

/// Single-pass scan state that orders segments by tile, one entry per tile.
using segment_placement_state = cub::ScanTileState<std::uint64_t>;

/// Marks the value of a partition's first tile in the segment placement scan.
constexpr std::uint64_t partition_start_flag = std::uint64_t{1} << 63;

/**
 * @brief Sum of aligned segment bytes that restarts at each partition's first tile.
 *
 * A sum never reaches `partition_start_flag`, because a wire buffer is far smaller than 2^63 bytes.
 */
struct partition_sum {
  __device__ std::uint64_t operator()(std::uint64_t lhs, std::uint64_t rhs) const
  {
    return (rhs & partition_start_flag) != 0 ? rhs : lhs + rhs;
  }
};

/**
 * @brief Device state with which the tiles place their segments in the wire buffers.
 */
struct segment_placement {
  segment_placement_state state;       ///< Scan state, indexed by tile (block) index
  std::uint64_t const* segment_bases;  ///< Wire offset of each partition's first segment
  std::uint64_t* wire_sizes;           ///< Wire size of each partition, accumulated by its tiles
};

/**
 * @brief Places this block's segment after the segments of the earlier tiles of its partition.
 *
 * Segment offsets follow tile order, not the order in which blocks run, so packing the same input
 * twice writes the same wire bytes. Every thread of the block must call this.
 *
 * @param placement Scan state and per-partition offsets
 * @param partition Partition the tile belongs to
 * @param starts_partition Whether the tile is its partition's first
 * @param bytes Bytes the segment holds before alignment
 * @return Byte offset of the segment in the partition's wire buffer
 */
__device__ std::size_t place_segment(segment_placement const& placement,
                                     int partition,
                                     bool starts_partition,
                                     std::size_t bytes)
{
  using prefix_op =
    cub::TilePrefixCallbackOp<std::uint64_t, partition_sum, segment_placement_state>;
  __shared__ typename prefix_op::TempStorage prefix_storage;
  __shared__ std::size_t wire_offset;

  auto const aligned_bytes = cudf::detail::round_up_safe(bytes, wire_alignment);
  if (threadIdx.x < cudf::detail::warp_size) {
    auto state                    = placement.state;  // The scan writes through a mutable handle.
    std::uint64_t preceding_bytes = 0;
    if (starts_partition) {
      // A partition's first tile ends every look-back, so it publishes without waiting.
      if (threadIdx.x == 0) {
        state.SetInclusive(blockIdx.x, partition_start_flag | aligned_bytes);
      }
    } else {
      preceding_bytes =
        prefix_op(state, prefix_storage, partition_sum{}, blockIdx.x)(aligned_bytes) &
        ~partition_start_flag;
    }
    if (threadIdx.x == 0) {
      wire_offset = placement.segment_bases[partition] + preceding_bytes;
      atomicAdd(reinterpret_cast<unsigned long long*>(placement.wire_sizes + partition),
                static_cast<unsigned long long>(aligned_bytes));
    }
  }
  __syncthreads();
  return wire_offset;
}

/**
 * @brief Initializes the segment placement scan state before a pack kernel.
 */
CUDF_KERNEL void initialize_segment_placement(segment_placement_state state, int num_tiles)
{
  state.InitializeStatus(num_tiles);
}

/**
 * @brief Returns the smallest supported whole-byte width for unsigned FOR offsets.
 */
template <typename T>
__device__ std::uint8_t byte_aligned_width(T minimum, T maximum)
{
  using unsigned_type = cuda::std::make_unsigned_t<T>;
  auto const range    = static_cast<unsigned_type>(static_cast<unsigned_type>(maximum) -
                                                static_cast<unsigned_type>(minimum));
  if (range <= cuda::std::numeric_limits<std::uint8_t>::max()) { return sizeof(std::uint8_t); }
  if constexpr (sizeof(T) > sizeof(std::uint16_t)) {
    if (range <= cuda::std::numeric_limits<std::uint16_t>::max()) { return sizeof(std::uint16_t); }
  }
  if constexpr (sizeof(T) > sizeof(std::uint32_t)) {
    if (range <= cuda::std::numeric_limits<std::uint32_t>::max()) { return sizeof(std::uint32_t); }
  }
  return sizeof(T);
}

/**
 * @brief Returns the exact number of bits needed for unsigned FOR offsets.
 */
template <typename T>
__device__ std::uint8_t bit_width(T minimum, T maximum)
{
  using unsigned_type = cuda::std::make_unsigned_t<T>;
  auto const range    = static_cast<unsigned_type>(static_cast<unsigned_type>(maximum) -
                                                static_cast<unsigned_type>(minimum));
  if (range == 0) { return constant_bit_width; }
  if constexpr (sizeof(T) <= sizeof(unsigned int)) {
    return static_cast<std::uint8_t>(cuda::std::numeric_limits<unsigned int>::digits -
                                     __clz(static_cast<unsigned int>(range)));
  } else {
    return static_cast<std::uint8_t>(cuda::std::numeric_limits<unsigned long long>::digits -
                                     __clzll(static_cast<unsigned long long>(range)));
  }
}

/**
 * @brief Computes the minimum and maximum value in one shared-memory tile.
 */
template <typename T, int block_size>
__device__ cuda::std::pair<T, T> tile_bounds(T const* values, std::size_t count)
{
  T thread_min = cuda::std::numeric_limits<T>::max();
  T thread_max = cuda::std::numeric_limits<T>::lowest();
  for (std::size_t i = threadIdx.x; i < count; i += blockDim.x) {
    thread_min = cuda::std::min(thread_min, values[i]);
    thread_max = cuda::std::max(thread_max, values[i]);
  }

  using block_reduce = cub::BlockReduce<T, block_size>;
  __shared__ typename block_reduce::TempStorage min_storage;
  __shared__ typename block_reduce::TempStorage max_storage;
  auto const minimum = block_reduce(min_storage).Reduce(thread_min, cuda::minimum{});
  __syncthreads();
  auto const maximum = block_reduce(max_storage).Reduce(thread_max, cuda::maximum{});
  return {minimum, maximum};
}

/**
 * @brief Selects the physical offset width for one tile.
 */
template <typename T, bool bitpacked>
__device__ tile_encoding select_tile_encoding(T minimum, T maximum)
{
  if constexpr (bitpacked) {
    auto const bits       = bit_width(minimum, maximum);
    auto const use_packed = bits < sizeof(T) * bits_per_byte;
    return tile_encoding{
      use_packed ? bits : static_cast<std::uint8_t>(sizeof(T)),
      use_packed ? detail::fused_for_layout::bitpacked : detail::fused_for_layout::byte_aligned};
  } else {
    return tile_encoding{byte_aligned_width(minimum, maximum),
                         detail::fused_for_layout::byte_aligned};
  }
}

/**
 * @brief Returns the wire bytes required by one tile encoding.
 */
__device__ std::size_t encoded_size(std::size_t count, tile_encoding encoding)
{
  if (encoding.is_bitpacked()) {
    return cudf::detail::div_rounding_up_safe(count * static_cast<std::size_t>(encoding.width),
                                              bits_per_byte);
  }
  return count * static_cast<std::size_t>(encoding.width);
}

/**
 * @brief Zeroes the bytes between the end of a segment's values and the end of its aligned
 * wire reservation.
 *
 * The wire buffer is not initialized, so without this the alignment padding would carry whatever
 * the memory held before and two packs of the same input would differ.
 *
 * @param segment First byte of the segment in the wire buffer
 * @param written_bytes Bytes the tile writer stores at `segment`
 */
__device__ void zero_segment_padding(std::uint8_t* segment, std::size_t written_bytes)
{
  auto const end = cudf::detail::round_up_safe(written_bytes, wire_alignment);
  for (auto i = written_bytes + threadIdx.x; i < end; i += blockDim.x) {
    segment[i] = 0;
  }
}

/**
 * @brief Returns a mask whose least-significant `width` bits are set.
 */
__device__ std::uint64_t low_bits_mask(std::size_t width)
{
  return width == packing_word_bits
           ? static_cast<std::uint64_t>(cuda::std::numeric_limits<std::uint32_t>::max())
           : (std::uint64_t{1} << width) - 1;
}

/**
 * @brief Reads one offset that may span up to three 32-bit packing words.
 *
 * A bitpacked 64-bit value uses at most 63 bits. When it begins near the end
 * of a packing word, those bits occupy the current word and as many as two
 * following words.
 */
__device__ __forceinline__ std::uint64_t read_bitpacked_offset(std::uint32_t const* words,
                                                               std::size_t bit_position,
                                                               std::size_t width)
{
  auto const first_word_index  = bit_position / packing_word_bits;
  auto const bit_in_first_word = bit_position % packing_word_bits;
  auto offset         = static_cast<std::uint64_t>(words[first_word_index]) >> bit_in_first_word;
  auto assembled_bits = packing_word_bits - bit_in_first_word;

  if (width > assembled_bits) {
    auto const second_word_index = first_word_index + 1;
    offset |= static_cast<std::uint64_t>(words[second_word_index]) << assembled_bits;
    assembled_bits += packing_word_bits;
    if (width > assembled_bits) {
      auto const third_word_index = second_word_index + 1;
      offset |= static_cast<std::uint64_t>(words[third_word_index]) << assembled_bits;
    }
  }
  return offset & low_bits_mask(width);
}

/**
 * @brief Writes unsigned FOR offsets using their exact bit width.
 *
 * Stores are whole packing words. The aligned segment padding provides room
 * for the final partial word.
 *
 * @param destination First byte of the offsets
 * @param count Number of offsets
 * @param width Bits of each offset, at most 63
 * @param offset_at Returns offset `i`, whose bits above `width` are ignored
 */
template <typename OffsetAt>
__device__ void write_bitpacked_offsets(std::uint8_t* destination,
                                        std::size_t count,
                                        std::uint8_t width,
                                        OffsetAt offset_at)
{
  if (width == constant_bit_width) {
    // Every value equals the reference, so there are no offsets to materialize.
    return;
  }

  auto* const output    = reinterpret_cast<std::uint32_t*>(destination);
  auto const total_bits = count * static_cast<std::size_t>(width);
  auto const word_count = cudf::detail::div_rounding_up_safe(total_bits, packing_word_bits);

  for (std::size_t word = threadIdx.x; word < word_count; word += blockDim.x) {
    auto const first_bit   = word * packing_word_bits;
    auto element           = first_bit / width;
    auto source_bit        = first_bit % width;
    std::uint32_t packed   = 0;
    std::size_t target_bit = 0;
    while (target_bit < packing_word_bits && element < count) {
      auto const offset    = static_cast<std::uint64_t>(offset_at(element));
      auto const available = static_cast<std::size_t>(width) - source_bit;
      auto const take      = cuda::std::min(packing_word_bits - target_bit, available);
      packed |= static_cast<std::uint32_t>((offset >> source_bit) & low_bits_mask(take))
                << target_bit;
      target_bit += take;
      ++element;
      source_bit = 0;
    }
    output[word] = packed;
  }
}

/**
 * @brief Writes unsigned FOR offsets with one fixed whole-byte width.
 */
template <typename T, typename Offset>
__device__ void write_byte_aligned_offsets(std::uint8_t* destination,
                                           T const* values,
                                           std::size_t count,
                                           T base)
{
  using unsigned_type = cuda::std::make_unsigned_t<T>;
  auto* const output  = reinterpret_cast<Offset*>(destination);
  for (std::size_t i = threadIdx.x; i < count; i += blockDim.x) {
    auto const offset = static_cast<unsigned_type>(values[i]) - static_cast<unsigned_type>(base);
    output[i]         = static_cast<Offset>(offset);
  }
}

/**
 * @brief Writes one raw or byte-aligned FOR tile.
 */
template <typename T>
__device__ void write_byte_aligned_tile(
  std::uint8_t* destination, T const* values, std::size_t count, T base, std::uint8_t width)
{
  if (width == sizeof(T)) {
    for (std::size_t i = threadIdx.x; i < count; i += blockDim.x) {
      reinterpret_cast<T*>(destination)[i] = values[i];
    }
    return;
  }
  if (width == sizeof(std::uint8_t)) {
    write_byte_aligned_offsets<T, std::uint8_t>(destination, values, count, base);
    return;
  }
  if constexpr (sizeof(T) > sizeof(std::uint16_t)) {
    if (width == sizeof(std::uint16_t)) {
      write_byte_aligned_offsets<T, std::uint16_t>(destination, values, count, base);
      return;
    }
  }
  if constexpr (sizeof(T) > sizeof(std::uint32_t)) {
    if (width == sizeof(std::uint32_t)) {
      write_byte_aligned_offsets<T, std::uint32_t>(destination, values, count, base);
      return;
    }
  }
  CUDF_UNREACHABLE("Unsupported byte-aligned fused FOR width");
}

/**
 * @brief Stores a tile of values that grow by one constant step as its first value and the step.
 *
 * The offsets of a strings column whose rows have one width grow by that width. Every thread of
 * the block must call this.
 *
 * @param values The tile's values, in shared memory
 * @return Whether the tile was stored. If not, nothing was written or placed.
 */
template <typename T, int block_size>
__device__ bool encode_linear_tile(std::uint8_t* wire_buffer,
                                   segment_placement const& placement,
                                   detail::fused_for_segment* segments,
                                   int segment_index,
                                   T const* values,
                                   dst_buf_info const& destination)
{
  using unsigned_type = cuda::std::make_unsigned_t<T>;
  auto const count    = destination.num_elements;
  if (count < 2) { return false; }

  unsigned_type thread_min = cuda::std::numeric_limits<unsigned_type>::max();
  unsigned_type thread_max = 0;
  for (std::size_t i = threadIdx.x + 1; i < count; i += blockDim.x) {
    auto const step = static_cast<unsigned_type>(static_cast<unsigned_type>(values[i]) -
                                                 static_cast<unsigned_type>(values[i - 1]));
    thread_min      = cuda::std::min(thread_min, step);
    thread_max      = cuda::std::max(thread_max, step);
  }
  using block_reduce = cub::BlockReduce<unsigned_type, block_size>;
  __shared__ typename block_reduce::TempStorage min_storage;
  __shared__ typename block_reduce::TempStorage max_storage;
  __shared__ bool is_linear;
  __shared__ unsigned_type step;
  auto const minimum = block_reduce(min_storage).Reduce(thread_min, cuda::minimum{});
  __syncthreads();
  auto const maximum = block_reduce(max_storage).Reduce(thread_max, cuda::maximum{});
  if (threadIdx.x == 0) {
    is_linear = minimum == maximum;
    step      = minimum;
  }
  __syncthreads();
  if (!is_linear) { return false; }

  auto const wire_offset =
    place_segment(placement, destination.dst_buf_index, segment_index == 0, sizeof(std::uint64_t));
  if (threadIdx.x == 0) {
    segments[segment_index] =
      detail::fused_for_segment{wire_offset,
                                destination.dst_offset,
                                static_cast<std::uint64_t>(static_cast<unsigned_type>(values[0])),
                                static_cast<std::uint32_t>(count),
                                static_cast<std::uint8_t>(sizeof(T)),
                                0,
                                detail::fused_for_layout::linear};
    *reinterpret_cast<std::uint64_t*>(wire_buffer + wire_offset) = static_cast<std::uint64_t>(step);
  }
  zero_segment_padding(wire_buffer + wire_offset, sizeof(std::uint64_t));
  return true;
}

/**
 * @brief Copies, analyzes, describes, and encodes one numeric tile.
 */
template <typename T, int block_size, bool bitpacked>
__device__ void encode_tile(std::uint8_t* wire_buffer,
                            segment_placement const& placement,
                            detail::fused_for_segment* segments,
                            int segment_index,
                            T const* source,
                            dst_buf_info const& destination)
{
  extern __shared__ std::uint64_t shared_words[];
  auto* const values = reinterpret_cast<T*>(shared_words);
  auto const count   = destination.num_elements;
  // A partition's offsets start at zero, as in an ordinary packed strings column.
  auto const shift = destination.is_offsets ? static_cast<T>(destination.value_shift) : T{0};

  for (std::size_t i = threadIdx.x; i < count; i += blockDim.x) {
    values[i] = static_cast<T>(source[destination.src_element_index + i] - shift);
  }
  __syncthreads();

  if (destination.is_offsets &&
      encode_linear_tile<T, block_size>(
        wire_buffer, placement, segments, segment_index, values, destination)) {
    return;
  }

  auto const [minimum, maximum] = tile_bounds<T, block_size>(values, count);
  __shared__ T base;
  __shared__ tile_encoding encoding;
  if (threadIdx.x == 0) {
    base     = minimum;
    encoding = select_tile_encoding<T, bitpacked>(minimum, maximum);
  }
  __syncthreads();

  auto const wire_offset = place_segment(
    placement, destination.dst_buf_index, segment_index == 0, encoded_size(count, encoding));
  if (threadIdx.x == 0) {
    using unsigned_type = cuda::std::make_unsigned_t<T>;
    segments[segment_index] =
      detail::fused_for_segment{wire_offset,
                                destination.dst_offset,
                                static_cast<std::uint64_t>(static_cast<unsigned_type>(minimum)),
                                static_cast<std::uint32_t>(count),
                                static_cast<std::uint8_t>(sizeof(T)),
                                encoding.width,
                                encoding.layout};
  }
  __syncthreads();

  auto* const output = wire_buffer + wire_offset;
  // Bitpacked offsets are stored in whole packing words, which leave no unwritten byte.
  auto const written_bytes =
    encoding.is_bitpacked()
      ? cudf::detail::round_up_safe(encoded_size(count, encoding), sizeof(std::uint32_t))
      : encoded_size(count, encoding);
  zero_segment_padding(output, written_bytes);
  if constexpr (bitpacked) {
    if (encoding.is_bitpacked()) {
      using unsigned_type  = cuda::std::make_unsigned_t<T>;
      auto const reference = static_cast<unsigned_type>(base);
      write_bitpacked_offsets(output, count, encoding.width, [values, reference](std::size_t i) {
        return static_cast<unsigned_type>(static_cast<unsigned_type>(values[i]) - reference);
      });
      return;
    }
  }
  write_byte_aligned_tile(output, values, count, base, encoding.width);
}

/**
 * @brief Invokes the typed encoder selected by normalized source storage.
 */
template <typename T, int block_size, bool bitpacked>
__device__ void encode_typed_tile(std::uint8_t* wire_buffer,
                                  segment_placement const& placement,
                                  detail::fused_for_segment* segments,
                                  int segment_index,
                                  std::uint8_t const* source,
                                  dst_buf_info const& destination)
{
  encode_tile<T, block_size, bitpacked>(wire_buffer,
                                        placement,
                                        segments,
                                        segment_index,
                                        reinterpret_cast<T const*>(source),
                                        destination);
}

/**
 * @brief Exhaustively dispatches every supported fused-FOR storage type.
 */
template <int block_size, bool bitpacked>
__device__ void encode_supported_tile(storage_type storage,
                                      std::uint8_t* wire_buffer,
                                      segment_placement const& placement,
                                      detail::fused_for_segment* segments,
                                      int segment_index,
                                      std::uint8_t const* source,
                                      dst_buf_info const& destination)
{
  switch (storage) {
    case storage_type::int16:
      return encode_typed_tile<std::int16_t, block_size, bitpacked>(
        wire_buffer, placement, segments, segment_index, source, destination);
    case storage_type::uint16:
      return encode_typed_tile<std::uint16_t, block_size, bitpacked>(
        wire_buffer, placement, segments, segment_index, source, destination);
    case storage_type::int32:
      return encode_typed_tile<std::int32_t, block_size, bitpacked>(
        wire_buffer, placement, segments, segment_index, source, destination);
    case storage_type::uint32:
      return encode_typed_tile<std::uint32_t, block_size, bitpacked>(
        wire_buffer, placement, segments, segment_index, source, destination);
    case storage_type::int64:
      return encode_typed_tile<std::int64_t, block_size, bitpacked>(
        wire_buffer, placement, segments, segment_index, source, destination);
    case storage_type::uint64:
      return encode_typed_tile<std::uint64_t, block_size, bitpacked>(
        wire_buffer, placement, segments, segment_index, source, destination);
    case storage_type::raw:
    case storage_type::string_chars: CUDF_UNREACHABLE("Raw source passed to fused FOR encoder");
  }
  CUDF_UNREACHABLE("Invalid fused FOR storage type");
}

/**
 * @brief Copies one unsupported or non-narrowing source tile unchanged.
 */
template <int block_size>
__device__ void copy_raw_tile(std::uint8_t* wire_buffer,
                              segment_placement const& placement,
                              detail::fused_for_segment* segments,
                              int segment_index,
                              std::uint8_t const* source,
                              dst_buf_info* destination)
{
  auto const bytes =
    destination->num_elements * static_cast<std::size_t>(destination->element_size);
  auto const wire_offset =
    place_segment(placement, destination->dst_buf_index, segment_index == 0, bytes);
  if (threadIdx.x == 0) {
    constexpr auto raw_width = static_cast<std::uint8_t>(sizeof(std::uint8_t));
    segments[segment_index]  = detail::fused_for_segment{wire_offset,
                                                        destination->dst_offset,
                                                        0,
                                                        static_cast<std::uint32_t>(bytes),
                                                        raw_width,
                                                        raw_width,
                                                        detail::fused_for_layout::byte_aligned};
  }
  __syncthreads();

  zero_segment_padding(wire_buffer + wire_offset, bytes);
  auto copy = *destination;
  if (copy.is_offsets) {
    if (copy.element_size == sizeof(std::int32_t)) {
      copy_buffer<block_size, true, std::int32_t>(
        wire_buffer + wire_offset, source, threadIdx.x, copy, blockDim.x);
    } else if (copy.element_size == sizeof(std::int64_t)) {
      copy_buffer<block_size, true, std::int64_t>(
        wire_buffer + wire_offset, source, threadIdx.x, copy, blockDim.x);
    } else {
      CUDF_UNREACHABLE("Unsupported offset width in fused FOR raw copy");
    }
  } else {
    copy_buffer<block_size, false>(
      wire_buffer + wire_offset, source, threadIdx.x, copy, blockDim.x);
  }
  __syncthreads();
  if (threadIdx.x == 0) { destination->valid_count = copy.valid_count; }
}

/**
 * @brief Returns the bytes of a lanes segment's header: one reference and one bit width per lane.
 */
CUDF_HOST_DEVICE constexpr std::size_t lane_header_bytes(std::size_t lanes)
{
  return lanes * sizeof(std::uint64_t) + cudf::detail::round_up_safe(lanes, lane_alignment);
}

/**
 * @brief Returns the bytes of one lane's stream of `rows` offsets of `bits` bits each.
 */
CUDF_HOST_DEVICE constexpr std::size_t lane_stream_bytes(std::size_t rows, std::uint8_t bits)
{
  return cudf::detail::round_up_safe(cudf::detail::div_rounding_up_safe(rows * bits, bits_per_byte),
                                     lane_alignment);
}

/**
 * @brief Rounds a lane's bit width up to a whole number of bytes: 8, 16, 32, or 64.
 */
__device__ std::uint8_t whole_byte_bits(std::uint8_t bits)
{
  if (bits == constant_bit_width) { return bits; }
  for (std::uint8_t width = bits_per_byte; width < raw_lane_bits; width *= 2) {
    if (bits <= width) { return width; }
  }
  return raw_lane_bits;
}

/**
 * @brief Returns the lanes per row of a tile of strings characters, or zero when the tile is not
 * encoded as lanes.
 *
 * The tile is encoded as lanes when every row it covers has one width of a power of two 64-bit
 * lanes, at most `max_lanes` of them. The width is taken from the partition's first row and
 * then checked against every offset of the tile's rows: those offsets must start at the tile's
 * first byte and grow by exactly the width. The other rows of the column do not matter. Every
 * thread of the block must call this.
 *
 * @param tile The tile of characters
 * @param offsets_buffer The partition's buffer of the same column's offsets
 * @param offsets The column's offsets, 32- or 64-bit as `offsets_buffer.element_size` says
 */
__device__ int lanes_of_tile(dst_buf_info const& tile,
                             dst_buf_info const& offsets_buffer,
                             std::uint8_t const* offsets)
{
  __shared__ int lanes;
  __shared__ std::int64_t first_row;
  __shared__ std::int64_t tile_rows;
  __shared__ std::int64_t row_width;
  // The offset where row `row` of the partition starts, counted from the partition's first byte.
  auto const row_start = [&offsets_buffer, offsets](std::int64_t row) -> std::int64_t {
    auto const index = offsets_buffer.src_element_index + row;
    auto const value = offsets_buffer.element_size == sizeof(std::int32_t)
                         ? std::int64_t{reinterpret_cast<std::int32_t const*>(offsets)[index]}
                         : reinterpret_cast<std::int64_t const*>(offsets)[index];
    return value - offsets_buffer.value_shift;
  };

  if (threadIdx.x == 0) {
    lanes                 = 0;
    auto const rows       = static_cast<std::int64_t>(offsets_buffer.num_rows);
    auto const tile_bytes = static_cast<std::int64_t>(tile.num_elements);
    if (rows > 0 && tile_bytes > 0) {
      row_width           = row_start(1);
      auto const position = tile.src_element_index - offsets_buffer.value_shift;
      if (row_width >= lane_bytes && row_width <= max_lanes * lane_bytes &&
          cuda::std::has_single_bit(static_cast<std::uint64_t>(row_width)) &&
          position % row_width == 0 && tile_bytes % row_width == 0) {
        first_row = position / row_width;
        tile_rows = tile_bytes / row_width;
        if (first_row + tile_rows <= rows) { lanes = static_cast<int>(row_width / lane_bytes); }
      }
    }
  }
  __syncthreads();
  if (lanes == 0) { return 0; }

  bool rows_match = true;
  for (std::int64_t row = threadIdx.x; row <= tile_rows; row += blockDim.x) {
    rows_match = rows_match && row_start(first_row + row) == (first_row + row) * row_width;
  }
  return __syncthreads_and(rows_match) ? lanes : 0;
}

/**
 * @brief Encodes one tile of fixed-width rows as 64-bit lanes when that makes it smaller.
 *
 * Each lane has its own frame of reference: the smallest of its values read as signed integers,
 * and the bit width of its offsets from it, rounded up to whole bytes under the byte-aligned
 * layout. A lane whose offsets need 64 bits is stored raw. Every thread of the block must call
 * this.
 *
 * @param source The source characters buffer
 * @param tile The tile, whose bytes are `rows` rows of `lanes` lanes
 * @param lanes Lanes per row, from `lanes_of_tile`
 * @return Whether the tile was stored. If not, nothing was written or placed.
 */
template <bool bitpacked>
__device__ bool encode_lanes_tile(std::uint8_t* wire_buffer,
                                  segment_placement const& placement,
                                  detail::fused_for_segment* segments,
                                  int segment_index,
                                  std::uint8_t const* source,
                                  dst_buf_info const& tile,
                                  int lanes)
{
  extern __shared__ std::uint64_t shared_words[];
  std::uint64_t* const words = shared_words;
  auto const word_count      = tile.num_elements / sizeof(std::uint64_t);
  auto const rows            = word_count / static_cast<std::size_t>(lanes);

  auto const* const bytes = source + tile.src_element_index;
  if (reinterpret_cast<std::uintptr_t>(bytes) % alignof(std::uint64_t) == 0) {
    auto const* const aligned = reinterpret_cast<std::uint64_t const*>(bytes);
    for (std::size_t i = threadIdx.x; i < word_count; i += blockDim.x) {
      words[i] = aligned[i];
    }
  } else {
    // A sliced column's characters may start at any byte.
    for (std::size_t i = threadIdx.x; i < word_count; i += blockDim.x) {
      std::uint64_t word = 0;
      for (std::size_t b = 0; b < sizeof(std::uint64_t); ++b) {
        word |= std::uint64_t{bytes[i * sizeof(std::uint64_t) + b]} << (b * bits_per_byte);
      }
      words[i] = word;
    }
  }

  __shared__ long long lane_min[max_lanes];
  __shared__ long long lane_max[max_lanes];
  if (threadIdx.x < static_cast<unsigned int>(max_lanes)) {
    lane_min[threadIdx.x] = cuda::std::numeric_limits<long long>::max();
    lane_max[threadIdx.x] = cuda::std::numeric_limits<long long>::lowest();
  }
  __syncthreads();

  // The block size is a multiple of the lane count, so word `i` of every row a thread reads is lane
  // `threadIdx.x % lanes`, and the reads are contiguous across the warp.
  auto minimum = cuda::std::numeric_limits<long long>::max();
  auto maximum = cuda::std::numeric_limits<long long>::lowest();
  for (std::size_t i = threadIdx.x; i < word_count; i += blockDim.x) {
    auto const value = static_cast<long long>(words[i]);
    minimum          = cuda::std::min(minimum, value);
    maximum          = cuda::std::max(maximum, value);
  }
  // Threads a multiple of `lanes` apart hold the same lane. Reduce within the warp first, so the
  // block takes one shared atomic per warp and lane.
  for (int distance = cudf::detail::warp_size / 2; distance >= lanes; distance /= 2) {
    minimum = cuda::std::min(minimum, __shfl_down_sync(0xffff'ffffu, minimum, distance));
    maximum = cuda::std::max(maximum, __shfl_down_sync(0xffff'ffffu, maximum, distance));
  }
  if (threadIdx.x % cudf::detail::warp_size < static_cast<unsigned int>(lanes)) {
    atomicMin(&lane_min[threadIdx.x % lanes], minimum);
    atomicMax(&lane_max[threadIdx.x % lanes], maximum);
  }
  __syncthreads();

  __shared__ std::uint8_t lane_bits[max_lanes];
  __shared__ std::size_t stream_offsets[max_lanes];
  __shared__ std::size_t segment_bytes;
  if (threadIdx.x == 0) {
    auto offset = lane_header_bytes(lanes);
    for (int lane = 0; lane < lanes; ++lane) {
      auto bits = bit_width(static_cast<std::int64_t>(lane_min[lane]),
                            static_cast<std::int64_t>(lane_max[lane]));
      if constexpr (!bitpacked) { bits = whole_byte_bits(bits); }
      lane_bits[lane]      = bits;
      stream_offsets[lane] = offset;
      offset += lane_stream_bytes(rows, bits);
    }
    segment_bytes = offset;
  }
  __syncthreads();
  if (segment_bytes >= tile.num_elements) { return false; }

  auto const wire_offset =
    place_segment(placement, tile.dst_buf_index, segment_index == 0, segment_bytes);
  auto* const output = wire_buffer + wire_offset;
  if (threadIdx.x == 0) {
    segments[segment_index] = detail::fused_for_segment{wire_offset,
                                                        tile.dst_offset,
                                                        0,
                                                        static_cast<std::uint32_t>(rows),
                                                        static_cast<std::uint8_t>(lane_bytes),
                                                        0,
                                                        detail::fused_for_layout::lanes,
                                                        static_cast<std::uint8_t>(lanes)};
  }

  // Zero the whole reservation first: the streams are written in whole words, and the bytes
  // between the header, the streams, and the next segment must not keep stale memory.
  auto* const output_words = reinterpret_cast<std::uint64_t*>(output);
  auto const reserved_words =
    cudf::detail::round_up_safe(segment_bytes, wire_alignment) / sizeof(std::uint64_t);
  for (std::size_t i = threadIdx.x; i < reserved_words; i += blockDim.x) {
    output_words[i] = 0;
  }
  __syncthreads();

  if (threadIdx.x < static_cast<unsigned int>(lanes)) {
    output_words[threadIdx.x] = static_cast<std::uint64_t>(lane_min[threadIdx.x]);
    output[lanes * sizeof(std::uint64_t) + threadIdx.x] = lane_bits[threadIdx.x];
  }
  for (int lane = 0; lane < lanes; ++lane) {
    auto* const stream   = output + stream_offsets[lane];
    auto const reference = static_cast<std::uint64_t>(lane_min[lane]);
    if (lane_bits[lane] == raw_lane_bits) {
      // Offsets from the reference, like every other lane, in whole 64-bit words.
      auto* const raw = reinterpret_cast<std::uint64_t*>(stream);
      for (std::size_t row = threadIdx.x; row < rows; row += blockDim.x) {
        raw[row] = words[row * lanes + lane] - reference;
      }
    } else {
      write_bitpacked_offsets(
        stream, rows, lane_bits[lane], [words, lanes, lane, reference](std::size_t row) {
          return words[row * lanes + lane] - reference;
        });
    }
  }
  return true;
}

/**
 * @brief Fused contiguous-split kernel that either encodes or copies each tile.
 */
template <int block_size, bool bitpacked, typename IndexToDstBuf>
CUDF_KERNEL void copy_partitions_fused_for(IndexToDstBuf index_to_buffer,
                                           std::uint8_t const** src_bufs,
                                           source_info const* source_infos,
                                           dst_buf_info const* buffers,
                                           dst_buf_info* destinations,
                                           size_type const* batch_offsets,
                                           size_type num_src_bufs,
                                           segment_placement placement)
{
  auto const buffer_index = blockIdx.x;
  auto* destination       = destinations + buffer_index;
  auto const source_index = destination->src_buf_index;
  auto const source_info  = source_infos[source_index];
  auto* const wire_buffer = index_to_buffer(buffer_index);
  auto* const segments    = reinterpret_cast<detail::fused_for_segment*>(wire_buffer);
  auto const segment_index =
    buffer_index - batch_offsets[destination->dst_buf_index * num_src_bufs];

  if (source_info.storage == storage_type::string_chars) {
    auto const offsets_source = source_info.row_offsets_source;
    auto const& offsets_buffer =
      buffers[destination->dst_buf_index * num_src_bufs + offsets_source];
    auto const lanes = lanes_of_tile(*destination, offsets_buffer, src_bufs[offsets_source]);
    if (lanes > 0 && encode_lanes_tile<bitpacked>(wire_buffer,
                                                  placement,
                                                  segments,
                                                  segment_index,
                                                  src_bufs[source_index],
                                                  *destination,
                                                  lanes)) {
      return;
    }
  } else if (source_info.storage != storage_type::raw && destination->num_elements > 0) {
    encode_supported_tile<block_size, bitpacked>(source_info.storage,
                                                 wire_buffer,
                                                 placement,
                                                 segments,
                                                 segment_index,
                                                 src_bufs[source_index],
                                                 *destination);
    return;
  }

  copy_raw_tile<block_size>(
    wire_buffer, placement, segments, segment_index, src_bufs[source_index], destination);
}

/**
 * @brief Returns whether a descriptor width is one of the supported scalar widths.
 */
__device__ bool is_supported_width(std::size_t width)
{
  return width == sizeof(std::uint8_t) || width == sizeof(std::uint16_t) ||
         width == sizeof(std::uint32_t) || width == sizeof(std::uint64_t);
}

/**
 * @brief Returns the encoded byte count described by one segment.
 */
__device__ std::size_t segment_wire_size(detail::fused_for_segment const& segment)
{
  auto const count = static_cast<std::size_t>(segment.element_count);
  auto const width = static_cast<std::size_t>(segment.wire_width);
  return segment.is_bitpacked() ? cudf::detail::div_rounding_up_safe(count * width, bits_per_byte)
                                : count * width;
}

/**
 * @brief Validates the canonical shape and buffer bounds of one device descriptor.
 */
__device__ bool is_valid_segment(detail::fused_for_segment const& segment,
                                 std::size_t wire_size,
                                 std::size_t logical_size)
{
  auto const logical_width = static_cast<std::size_t>(segment.logical_width);
  auto const wire_width    = static_cast<std::size_t>(segment.wire_width);
  auto const in_bounds     = [&](std::size_t logical_bytes, std::size_t wire_bytes) {
    return segment.logical_offset <= logical_size &&
           logical_bytes <= logical_size - segment.logical_offset &&
           segment.wire_offset <= wire_size && wire_bytes <= wire_size - segment.wire_offset;
  };
  auto const count = static_cast<std::size_t>(segment.element_count);

  if (segment.layout == detail::fused_for_layout::lanes) {
    // The lane widths live in the wire header, which `decode_lanes_segment` checks.
    auto const lanes = static_cast<std::size_t>(segment.lane_count);
    return cuda::std::has_single_bit(lanes) && lanes <= static_cast<std::size_t>(max_lanes) &&
           segment.logical_width == lane_bytes && wire_width == 0 && segment.reference == 0 &&
           segment.logical_offset % sizeof(std::uint64_t) == 0 &&
           segment.wire_offset % sizeof(std::uint64_t) == 0 &&
           in_bounds(count * lanes * sizeof(std::uint64_t), lane_header_bytes(lanes));
  }
  if (segment.lane_count != 0 || !is_supported_width(logical_width)) { return false; }
  if (segment.layout == detail::fused_for_layout::linear) {
    return logical_width > sizeof(std::uint8_t) && wire_width == 0 &&
           segment.wire_offset % sizeof(std::uint64_t) == 0 &&
           in_bounds(count * logical_width, sizeof(std::uint64_t));
  }
  if (segment.layout != detail::fused_for_layout::byte_aligned && !segment.is_bitpacked()) {
    return false;
  }

  if (segment.is_bitpacked()) {
    if (logical_width == sizeof(std::uint8_t) || wire_width >= logical_width * bits_per_byte) {
      return false;
    }
  } else if (!is_supported_width(wire_width) || wire_width > logical_width) {
    return false;
  }

  return in_bounds(count * logical_width, segment_wire_size(segment));
}

/**
 * @brief Reconstructs byte-aligned offsets into logical-width values.
 */
template <typename Logical, typename Offset>
__device__ void decode_byte_aligned_values(std::uint8_t const* wire,
                                           std::uint8_t* logical,
                                           detail::fused_for_segment const& segment)
{
  auto const* offsets = reinterpret_cast<Offset const*>(wire + segment.wire_offset);
  auto* values        = reinterpret_cast<Logical*>(logical + segment.logical_offset);
  auto const base     = static_cast<Logical>(segment.reference);
  for (std::size_t i = threadIdx.x; i < segment.element_count; i += blockDim.x) {
    values[i] = base + static_cast<Logical>(offsets[i]);
  }
}

/**
 * @brief Reconstructs bitpacked offsets into logical-width values.
 */
template <typename Logical>
__device__ void decode_bitpacked_values(std::uint8_t const* wire,
                                        std::uint8_t* logical,
                                        detail::fused_for_segment const& segment)
{
  auto const* words = reinterpret_cast<std::uint32_t const*>(wire + segment.wire_offset);
  auto* values      = reinterpret_cast<Logical*>(logical + segment.logical_offset);
  auto const base   = static_cast<Logical>(segment.reference);
  auto const bits   = static_cast<std::size_t>(segment.wire_width);

  for (std::size_t i = threadIdx.x; i < segment.element_count; i += blockDim.x) {
    auto const offset =
      bits == constant_bit_width ? std::uint64_t{0} : read_bitpacked_offset(words, i * bits, bits);
    values[i] = base + static_cast<Logical>(offset);
  }
}

/**
 * @brief Dispatches the encoded offset width for one logical scalar type.
 */
template <typename Logical>
__device__ void decode_typed_segment(std::uint8_t const* wire,
                                     std::uint8_t* logical,
                                     detail::fused_for_segment const& segment)
{
  if (segment.is_bitpacked()) {
    decode_bitpacked_values<Logical>(wire, logical, segment);
    return;
  }

  switch (segment.wire_width) {
    case sizeof(std::uint8_t):
      return decode_byte_aligned_values<Logical, std::uint8_t>(wire, logical, segment);
    case sizeof(std::uint16_t):
      return decode_byte_aligned_values<Logical, std::uint16_t>(wire, logical, segment);
    case sizeof(std::uint32_t):
      return decode_byte_aligned_values<Logical, std::uint32_t>(wire, logical, segment);
  }
  CUDF_UNREACHABLE("Invalid byte-aligned fused FOR width");
}

/**
 * @brief Dispatches an encoded segment by its logical scalar width.
 */
__device__ void decode_encoded_segment(std::uint8_t const* wire,
                                       std::uint8_t* logical,
                                       detail::fused_for_segment const& segment)
{
  switch (segment.logical_width) {
    case sizeof(std::uint16_t): return decode_typed_segment<std::uint16_t>(wire, logical, segment);
    case sizeof(std::uint32_t): return decode_typed_segment<std::uint32_t>(wire, logical, segment);
    case sizeof(std::uint64_t): return decode_typed_segment<std::uint64_t>(wire, logical, segment);
  }
  CUDF_UNREACHABLE("Invalid logical width for encoded fused FOR segment");
}

/**
 * @brief Reconstructs the rows of a validated lanes segment, each row written whole.
 *
 * Checks the lane widths in the segment's wire header and that the streams they describe fit the
 * wire buffer. Every thread of the block must call this.
 */
__device__ void decode_lanes_segment(std::uint8_t const* wire,
                                     std::uint8_t* logical,
                                     detail::fused_for_segment const& segment,
                                     std::size_t wire_size)
{
  __shared__ std::uint64_t references[max_lanes];
  __shared__ std::uint8_t lane_bits[max_lanes];
  __shared__ std::size_t stream_offsets[max_lanes];
  __shared__ bool valid;
  auto const lanes  = static_cast<int>(segment.lane_count);
  auto const rows   = static_cast<std::size_t>(segment.element_count);
  auto const* input = wire + segment.wire_offset;
  if (threadIdx.x == 0) {
    auto offset = lane_header_bytes(lanes);
    valid       = true;
    for (int lane = 0; lane < lanes; ++lane) {
      references[lane]     = reinterpret_cast<std::uint64_t const*>(input)[lane];
      lane_bits[lane]      = input[lanes * sizeof(std::uint64_t) + lane];
      stream_offsets[lane] = offset;
      valid                = valid && lane_bits[lane] <= raw_lane_bits;
      offset += lane_stream_bytes(rows, lane_bits[lane]);
    }
    valid = valid && offset <= wire_size - segment.wire_offset;
  }
  __syncthreads();
  if (!valid) { CUDF_UNREACHABLE("Invalid fused FOR lanes segment"); }

  // As in the encoder, each thread handles one lane, and the writes are contiguous across the warp.
  auto* const values       = reinterpret_cast<std::uint64_t*>(logical + segment.logical_offset);
  auto const lane          = threadIdx.x % static_cast<unsigned int>(lanes);
  auto const* const stream = input + stream_offsets[lane];
  auto const bits          = static_cast<std::size_t>(lane_bits[lane]);
  auto const reference     = references[lane];
  // Lane counts are powers of two, so a shift finds the row.
  auto const lane_shift = cuda::std::countr_zero(static_cast<unsigned int>(lanes));
  for (std::size_t i = threadIdx.x; i < rows * lanes; i += blockDim.x) {
    auto const row       = i >> lane_shift;
    std::uint64_t offset = 0;
    if (bits == raw_lane_bits) {
      offset = reinterpret_cast<std::uint64_t const*>(stream)[row];
    } else if (bits != constant_bit_width) {
      offset =
        read_bitpacked_offset(reinterpret_cast<std::uint32_t const*>(stream), row * bits, bits);
    }
    values[i] = reference + offset;
  }
}

/**
 * @brief Reconstructs a validated linear segment: value `i` is `reference + i * step`.
 */
template <typename Logical>
__device__ void decode_linear_segment(std::uint8_t const* wire,
                                      std::uint8_t* logical,
                                      detail::fused_for_segment const& segment)
{
  auto const step =
    static_cast<Logical>(*reinterpret_cast<std::uint64_t const*>(wire + segment.wire_offset));
  auto const base = static_cast<Logical>(segment.reference);
  auto* values    = reinterpret_cast<Logical*>(logical + segment.logical_offset);
  for (std::size_t i = threadIdx.x; i < segment.element_count; i += blockDim.x) {
    values[i] = static_cast<Logical>(base + static_cast<Logical>(i) * step);
  }
}

/**
 * @brief Reconstructs one validated raw or encoded segment.
 */
__device__ void decode_segment(std::uint8_t const* wire,
                               std::uint8_t* logical,
                               detail::fused_for_segment const& segment,
                               std::size_t wire_size)
{
  if (segment.layout == detail::fused_for_layout::lanes) {
    decode_lanes_segment(wire, logical, segment, wire_size);
    return;
  }
  if (segment.layout == detail::fused_for_layout::linear) {
    switch (segment.logical_width) {
      case sizeof(std::uint16_t):
        return decode_linear_segment<std::uint16_t>(wire, logical, segment);
      case sizeof(std::uint32_t):
        return decode_linear_segment<std::uint32_t>(wire, logical, segment);
      case sizeof(std::uint64_t):
        return decode_linear_segment<std::uint64_t>(wire, logical, segment);
    }
    CUDF_UNREACHABLE("Invalid logical width for linear fused FOR segment");
  }
  auto const logical_bytes =
    static_cast<std::size_t>(segment.element_count) * segment.logical_width;
  if (!segment.is_encoded()) {
    for (std::size_t i = threadIdx.x; i < logical_bytes; i += blockDim.x) {
      logical[segment.logical_offset + i] = wire[segment.wire_offset + i];
    }
    return;
  }
  decode_encoded_segment(wire, logical, segment);
}

/**
 * @brief Decode blocks that one SM of the architecture being compiled holds at once.
 *
 * Raw segments copy bytes and need full occupancy to hide memory latency, so the decode kernel's
 * launch bounds ask for every thread an SM holds. That limit differs by architecture (Turing holds
 * 1024 threads, and several later architectures 1536), and asking for more fails to compile.
 */
constexpr int decode_blocks_per_sm()
{
#if defined(__CUDA_ARCH__)
  return cuda::device::current_arch_traits().max_threads_per_multiprocessor / threads_per_block;
#else
  return 1;  // Launch bounds apply only to device code.
#endif
}

/**
 * @brief Validates and reconstructs each fused-FOR segment independently.
 */
CUDF_KERNEL void __launch_bounds__(threads_per_block, decode_blocks_per_sm())
  decode_segments(std::uint8_t const* wire,
                  std::uint8_t* logical,
                  detail::fused_for_segment const* segments,
                  std::size_t wire_size,
                  std::size_t logical_size)
{
  auto const& segment = segments[blockIdx.x];
  if (!is_valid_segment(segment, wire_size, logical_size)) {
    CUDF_UNREACHABLE("Invalid fused FOR segment descriptor");
  }
  decode_segment(wire, logical, segment, wire_size);
}

}  // namespace fused_for_impl
// The block of functions below are all related:
//
// compute_offset_stack_size()
// setup_src_buf_data()
// count_src_bufs()
// setup_source_buf_info()
// build_output_columns()
//
// Critically, they all traverse the hierarchy of source columns and their children
// in a specific order to guarantee they produce various outputs in a consistent
// way.  For example, setup_src_buf_info() produces a series of information
// structs that must appear in the same order that setup_src_buf_data() produces
// buffers.
//
// So please be careful if you change the way in which these functions and
// functors traverse the hierarchy.

/**
 * @brief Returns whether or not the specified type is a column that contains offsets.
 */
bool is_offset_type(type_id id) { return (id == type_id::STRING or id == type_id::LIST); }

/**
 * @brief Compute total device memory stack size needed to process nested
 * offsets per-output buffer.
 *
 * When determining the range of rows to be copied for each output buffer
 * we have to recursively apply the stack of offsets from our parent columns
 * (lists or strings).  We want to do this computation on the gpu because offsets
 * are stored in device memory.  However we don't want to do recursion on the gpu, so
 * each destination buffer gets a "stack" of space to work with equal in size to
 * it's offset nesting depth.  This function computes the total size of all of those
 * stacks.
 *
 * This function is called recursively in the case of nested types.
 *
 * @param begin Beginning of input columns
 * @param end End of input columns
 * @param offset_depth Current offset nesting depth
 *
 * @returns Total offset stack size needed for this range of columns
 */
template <typename InputIter>
std::size_t compute_offset_stack_size(InputIter begin, InputIter end, int offset_depth = 0)
{
  return std::accumulate(begin, end, 0, [offset_depth](auto stack_size, column_view const& col) {
    auto const num_buffers = 1 + (col.nullable() ? 1 : 0);
    return stack_size + (offset_depth * num_buffers) +
           compute_offset_stack_size(
             col.child_begin(), col.child_end(), offset_depth + is_offset_type(col.type().id()));
  });
}

/**
 * @brief Retrieve all buffers for a range of source columns.
 *
 * Retrieve the individual buffers that make up a range of input columns.
 *
 * This function is called recursively in the case of nested types.
 *
 * @param begin Beginning of input columns
 * @param end End of input columns
 * @param out_buf Iterator into output buffer infos
 *
 * @returns next output buffer iterator
 */
template <typename InputIter, typename OutputIter>
OutputIter setup_src_buf_data(InputIter begin, InputIter end, OutputIter out_buf)
{
  std::for_each(begin, end, [&out_buf](column_view const& col) {
    if (col.nullable()) {
      *out_buf = reinterpret_cast<uint8_t const*>(col.null_mask());
      out_buf++;
    }
    // NOTE: we're always returning the base pointer here.  column-level offset is accounted
    // for later. Also, for some column types (string, list, struct) this pointer will be null
    // because there is no associated data with the root column.
    *out_buf = col.head<uint8_t>();
    out_buf++;

    out_buf = setup_src_buf_data(col.child_begin(), col.child_end(), out_buf);
  });
  return out_buf;
}

/**
 * @brief Count the total number of source buffers we will be copying
 * from.
 *
 * This count includes buffers for all input columns. For example a
 * fixed-width column with validity would be 2 buffers (data, validity).
 * A string column with validity would be 3 buffers (chars, offsets, validity).
 *
 * This function is called recursively in the case of nested types.
 *
 * @param begin Beginning of input columns
 * @param end End of input columns
 *
 * @returns total number of source buffers for this range of columns
 */
template <typename InputIter>
size_type count_src_bufs(InputIter begin, InputIter end)
{
  auto buf_iter = cuda::transform_iterator(begin, [](column_view const& col) {
    auto const children_counts = count_src_bufs(col.child_begin(), col.child_end());
    return 1 + (col.nullable() ? 1 : 0) + children_counts;
  });
  return std::accumulate(buf_iter, buf_iter + std::distance(begin, end), 0);
}

[[nodiscard]] cudf::experimental::pack_region_kind region_kind(src_buf_info const& source)
{
  using cudf::experimental::pack_region_kind;
  if (source.is_validity) { return pack_region_kind::validity; }
  if (source.is_offsets) { return pack_region_kind::offsets; }
  if (source.type == type_id::STRING) { return pack_region_kind::string_characters; }
  return pack_region_kind::data;
}

/**
 * @brief Appends the child path of the column owning each source buffer of `col`.
 *
 * Buffers are visited in the order `setup_source_buf_info()` lists them, and each is checked
 * against its entry in `sources`. Validity and offsets buffers belong to the column they describe.
 *
 * @param col Column to visit
 * @param path Child path of `col`
 * @param sources Source buffers of the table, as listed by `setup_source_buf_info()`
 * @param paths Output; receives one path per source buffer
 */
void append_source_column_paths(column_view const& col,
                                std::span<size_type const> path,
                                std::span<src_buf_info const> sources,
                                std::vector<std::vector<size_type>>& paths)
{
  auto const add_child = [&](size_type child_index) {
    std::vector<size_type> child_path(path.begin(), path.end());
    child_path.push_back(child_index);
    append_source_column_paths(col.child(child_index), child_path, sources, paths);
  };
  auto const add_buffer = [&](type_id type, bool is_validity = false) {
    CUDF_EXPECTS(paths.size() < sources.size() && sources[paths.size()].type == type &&
                   sources[paths.size()].is_validity == is_validity,
                 "Column paths do not match the source buffers");
    paths.emplace_back(path.begin(), path.end());
  };
  if (col.nullable()) { add_buffer(type_id::INT32, true); }
  add_buffer(col.type().id());
  switch (col.type().id()) {
    case type_id::STRING:
      if (col.num_children() > 0) { add_buffer(col.child(0).type().id()); }
      break;
    case type_id::LIST:
      add_buffer(type_id::INT32);
      add_child(lists_column_view::child_column_index);
      break;
    case type_id::STRUCT:
      for (size_type i = 0; i < col.num_children(); ++i) {
        add_child(i);
      }
      break;
    case type_id::DICTIONARY32:
      if (col.num_children() == 0) { break; }
      add_child(dictionary_column_view::indices_column_index);
      add_child(dictionary_column_view::keys_column_index);
      break;
    default: break;
  }
}

/**
 * @brief Computes source buffer information for the copy kernel.
 *
 * For each input column to be split we need to know several pieces of information
 * in the copy kernel.  This function traverses the input columns and prepares this
 * information for the gpu.
 *
 * This function is called recursively in the case of nested types.
 *
 * @param begin Beginning of input columns
 * @param end End of input columns
 * @param head Beginning of source buffer info array
 * @param current Current source buffer info to be written to
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param offset_stack_pos Integer representing our current offset nesting depth
 * (how many list or string levels deep we are)
 * @param parent_offset_index Index into src_buf_info output array indicating our nearest
 * containing list parent. -1 if we have no list parent
 * @param offset_depth Current offset nesting depth (how many list levels deep we are)
 *
 * @returns next src_buf_output after processing this range of input columns
 */
// setup source buf info
template <typename InputIter>
std::pair<src_buf_info*, size_type> setup_source_buf_info(InputIter begin,
                                                          InputIter end,
                                                          src_buf_info* head,
                                                          src_buf_info* current,
                                                          cuda::stream_ref stream,
                                                          int offset_stack_pos    = 0,
                                                          int parent_offset_index = -1,
                                                          int offset_depth        = 0);

/**
 * @brief Functor that builds source buffer information based on input columns.
 *
 * Called by setup_source_buf_info to build information for a single source column.  This function
 * will recursively call setup_source_buf_info in the case of nested types.
 */
struct buf_info_functor {
  src_buf_info* head;

  template <cudf::concepts::fixed_width T>
  std::pair<src_buf_info*, size_type> operator()(column_view const& col,
                                                 src_buf_info* current,
                                                 int offset_stack_pos,
                                                 int parent_offset_index,
                                                 int offset_depth,
                                                 cuda::stream_ref)
  {
    if (col.nullable()) {
      std::tie(current, offset_stack_pos) =
        add_null_buffer(col, current, offset_stack_pos, parent_offset_index, offset_depth);
    }

    // info for the data buffer
    *current =
      src_buf_info(col.type().id(), offset_stack_pos, parent_offset_index, false, col.offset());

    return {current + 1, offset_stack_pos + offset_depth};
  }

  // loud fail on unsupported types
  template <typename T>
  std::pair<src_buf_info*, size_type> operator()(
    column_view const&, src_buf_info*, int, int, int, cuda::stream_ref)
  {
    CUDF_FAIL("Unsupported type");
  }

 private:
  std::pair<src_buf_info*, size_type> add_null_buffer(column_view const& col,
                                                      src_buf_info* current,
                                                      int offset_stack_pos,
                                                      int parent_offset_index,
                                                      int offset_depth)
  {
    // info for the validity buffer
    *current =
      src_buf_info(type_id::INT32, offset_stack_pos, parent_offset_index, true, col.offset());

    return {current + 1, offset_stack_pos + offset_depth};
  }
};

template <>
std::pair<src_buf_info*, size_type> buf_info_functor::operator()<cudf::string_view>(
  column_view const& col,
  src_buf_info* current,
  int offset_stack_pos,
  int parent_offset_index,
  int offset_depth,
  cuda::stream_ref stream)
{
  if (col.nullable()) {
    std::tie(current, offset_stack_pos) =
      add_null_buffer(col, current, offset_stack_pos, parent_offset_index, offset_depth);
  }

  // the way strings are arranged, the strings column itself contains char data, but our child
  // offsets column actually contains our offsets. So our parent_offset_index is actually our child.

  // string columns don't necessarily have children if they are empty
  auto const has_offsets_child = col.num_children() > 0;

  // string columns contain the underlying chars data.
  *current = src_buf_info(type_id::STRING,
                          offset_stack_pos,
                          // if I have an offsets child, it's index will be my parent_offset_index
                          has_offsets_child ? ((current + 1) - head) : parent_offset_index,
                          false,
                          col.offset());

  // if I have offsets, I need to include that in the stack size
  offset_stack_pos += has_offsets_child ? offset_depth + 1 : offset_depth;
  current++;

  if (has_offsets_child) {
    CUDF_EXPECTS(col.num_children() == 1, "Encountered malformed string column");
    strings_column_view scv(col);

    // info for the offsets buffer
    auto offset_col = current;
    CUDF_EXPECTS(not scv.offsets().nullable(), "Encountered nullable string offsets column");
    *current = src_buf_info(scv.offsets().type().id(),
                            // note: offsets can be null in the case where the string column
                            // has been created with empty_like().
                            scv.offsets(),
                            offset_stack_pos,
                            parent_offset_index,
                            false,
                            col.offset());

    current++;
    offset_stack_pos += offset_depth;

    // since we are crossing an offset boundary, calculate our new depth and parent offset index.
    offset_depth++;
    parent_offset_index = offset_col - head;
  }

  return {current, offset_stack_pos};
}

template <>
std::pair<src_buf_info*, size_type> buf_info_functor::operator()<cudf::list_view>(
  column_view const& col,
  src_buf_info* current,
  int offset_stack_pos,
  int parent_offset_index,
  int offset_depth,
  cuda::stream_ref stream)
{
  lists_column_view lcv(col);

  if (col.nullable()) {
    std::tie(current, offset_stack_pos) =
      add_null_buffer(col, current, offset_stack_pos, parent_offset_index, offset_depth);
  }

  // list columns hold no actual data, but we need to keep a record
  // of it so we know it's size when we are constructing the output columns
  *current =
    src_buf_info(type_id::LIST, offset_stack_pos, parent_offset_index, false, col.offset());
  current++;
  offset_stack_pos += offset_depth;

  CUDF_EXPECTS(col.num_children() == 2, "Encountered malformed list column");

  // info for the offsets buffer
  auto offset_col = current;
  *current        = src_buf_info(type_id::INT32,
                          // note: offsets can be null in the case where the lists column
                          // has been created with empty_like().
                          lcv.offsets(),
                          offset_stack_pos,
                          parent_offset_index,
                          false,
                          col.offset());
  current++;
  offset_stack_pos += offset_depth;

  // since we are crossing an offset boundary, calculate our new depth and parent offset index.
  offset_depth++;
  parent_offset_index = offset_col - head;

  return setup_source_buf_info(col.child_begin() + 1,
                               col.child_end(),
                               head,
                               current,
                               stream,
                               offset_stack_pos,
                               parent_offset_index,
                               offset_depth);
}

template <>
std::pair<src_buf_info*, size_type> buf_info_functor::operator()<cudf::struct_view>(
  column_view const& col,
  src_buf_info* current,
  int offset_stack_pos,
  int parent_offset_index,
  int offset_depth,
  cuda::stream_ref stream)
{
  if (col.nullable()) {
    std::tie(current, offset_stack_pos) =
      add_null_buffer(col, current, offset_stack_pos, parent_offset_index, offset_depth);
  }

  // struct columns hold no actual data, but we need to keep a record
  // of it so we know it's size when we are constructing the output columns
  *current =
    src_buf_info(type_id::STRUCT, offset_stack_pos, parent_offset_index, false, col.offset());
  current++;
  offset_stack_pos += offset_depth;

  // recurse on children
  cudf::structs_column_view scv(col);
  std::vector<column_view> sliced_children;
  sliced_children.reserve(scv.num_children());
  std::transform(
    cuda::counting_iterator<cudf::size_type>{0},
    cuda::counting_iterator{scv.num_children()},
    std::back_inserter(sliced_children),
    [&scv, &stream](size_type child_index) { return scv.get_sliced_child(child_index, stream); });
  return setup_source_buf_info(sliced_children.begin(),
                               sliced_children.end(),
                               head,
                               current,
                               stream,
                               offset_stack_pos,
                               parent_offset_index,
                               offset_depth);
}

template <>
std::pair<src_buf_info*, size_type> buf_info_functor::operator()<cudf::dictionary32>(
  column_view const& col,
  src_buf_info* current,
  int offset_stack_pos,
  int parent_offset_index,
  int offset_depth,
  cuda::stream_ref stream)
{
  if (col.nullable()) {
    std::tie(current, offset_stack_pos) =
      add_null_buffer(col, current, offset_stack_pos, parent_offset_index, offset_depth);
  }

  // like structs, dictionary columns hold no data of their own
  *current =
    src_buf_info(type_id::DICTIONARY32, offset_stack_pos, parent_offset_index, false, col.offset());
  current++;
  offset_stack_pos += offset_depth;

  // an empty dictionary column may have no children at all
  if (col.is_empty() && col.num_children() == 0) { return {current, offset_stack_pos}; }
  CUDF_EXPECTS(col.num_children() == 2, "Encountered malformed dictionary column");

  // the indices child carries the parent's row range, but not its validity
  dictionary_column_view const dcv(col);
  std::vector<column_view> const indices{column_view{dcv.indices().type(),
                                                     col.size(),
                                                     dcv.indices().head(),
                                                     dcv.indices().null_mask(),
                                                     dcv.indices().null_count(),
                                                     col.offset()}};
  std::tie(current, offset_stack_pos) = setup_source_buf_info(indices.begin(),
                                                              indices.end(),
                                                              head,
                                                              current,
                                                              stream,
                                                              offset_stack_pos,
                                                              parent_offset_index,
                                                              offset_depth);

  // the keys child is not indexed by the split's row range: every partition gets all of the keys,
  // so it becomes the root of its own row range
  std::vector<column_view> const keys{dcv.keys()};
  auto const keys_begin               = current;
  std::tie(current, offset_stack_pos) = setup_source_buf_info(
    keys.begin(), keys.end(), head, current, stream, offset_stack_pos, -1, offset_depth);

  // mark the whole keys subtree, including any offsets or chars buffers under it
  std::for_each(keys_begin, current, [row_count = keys.front().size()](src_buf_info& info) {
    // only unmarked buffers belong to this level; a nested dictionary marked its own keys
    if (info.full_copy_row_count < 0) { info.full_copy_row_count = row_count; }
  });

  return {current, offset_stack_pos};
}

template <typename InputIter>
std::pair<src_buf_info*, size_type> setup_source_buf_info(InputIter begin,
                                                          InputIter end,
                                                          src_buf_info* head,
                                                          src_buf_info* current,
                                                          cuda::stream_ref stream,
                                                          int offset_stack_pos,
                                                          int parent_offset_index,
                                                          int offset_depth)
{
  std::for_each(begin, end, [&](column_view const& col) {
    std::tie(current, offset_stack_pos) = cudf::type_dispatcher(col.type(),
                                                                buf_info_functor{head},
                                                                col,
                                                                current,
                                                                offset_stack_pos,
                                                                parent_offset_index,
                                                                offset_depth,
                                                                stream);
  });
  return {current, offset_stack_pos};
}

/**
 * @brief Given a column, processed split buffers, and a metadata builder, populate
 * the metadata for this column in the builder, and return a tuple of:
 * column size, data offset, bitmask offset and null count.
 *
 * @param src column_view to create metadata from
 * @param current_info dst_buf_info pointer reference, pointing to this column's buffer info
 *                     This is a pointer reference because it is updated by this function as the
 *                     columns's validity and data buffers are visited
 * @param mb A metadata_builder instance to update with the column's packed metadata
 * @returns a std::tuple containing:
 *          column size, data offset, bitmask offset, and null count
 */
template <typename BufInfo>
std::tuple<std::size_t, int64_t, int64_t, size_type> build_output_column_metadata(
  column_view const& src, BufInfo& current_info, detail::metadata_builder& mb)
{
  auto [bitmask_offset, null_count] = [&]() {
    if (src.nullable()) {
      // offsets in the existing serialized_column metadata are int64_t
      // that's the reason for the casting in this code.
      int64_t const bitmask_offset =
        current_info->num_elements == 0
          ? -1  // this means that the bitmask buffer pointer should be nullptr
          : static_cast<int64_t>(current_info->dst_offset);

      size_type const null_count =
        current_info->num_elements == 0 ? 0 : (current_info->num_rows - current_info->valid_count);

      ++current_info;
      return std::pair(bitmask_offset, null_count);
    }
    return std::pair(static_cast<int64_t>(-1), 0);
  }();

  // size/data pointer for the column
  auto const col_size = [&]() -> std::size_t {
    // if I am a string column, I need to use the number of rows from my child offset column. the
    // number of rows in my dst_buf_info struct will be equal to the number of chars, which is
    // incorrect. this is a quirk of how cudf stores strings.
    if (src.type().id() == type_id::STRING) {
      // if I have no children (no offsets), then I must have a row count of 0
      if (src.num_children() == 0) { return 0; }

      // otherwise my actual number of rows will be the num_rows field of the next dst_buf_info
      // struct (our child offsets column)
      return (current_info + 1)->num_rows;
    }

    // otherwise the number of rows is the number of elements
    return static_cast<std::size_t>(current_info->num_elements);
  }();
  int64_t const data_offset =
    col_size == 0 || src.head() == nullptr ? -1 : static_cast<int64_t>(current_info->dst_offset);

  mb.add_column_info_to_meta(
    src.type(), col_size, null_count, data_offset, bitmask_offset, src.num_children());

  ++current_info;
  return {col_size, data_offset, bitmask_offset, null_count};
}

/**
 * @brief Given a set of input columns and processed split buffers, produce
 * output columns.
 *
 * After performing the split we are left with 1 large buffer per incoming split
 * partition.  We need to traverse this buffer and distribute the individual
 * subpieces that represent individual columns and children to produce the final
 * output columns.
 *
 * This function is called recursively in the case of nested types.
 *
 * @param begin Beginning of input columns
 * @param end End of input columns
 * @param info_begin Iterator of dst_buf_info structs containing information about each
 * copied buffer
 * @param out_begin Output iterator of column views
 * @param base_ptr Pointer to the base address of copied data for the working partition
 * @param mb Memory block for the output columns
 *
 * @returns new dst_buf_info iterator after processing this range of input columns
 */
template <typename InputIter, typename BufInfo, typename Output>
BufInfo build_output_columns(InputIter begin,
                             InputIter end,
                             BufInfo info_begin,
                             Output out_begin,
                             uint8_t const* const base_ptr,
                             detail::metadata_builder& mb)
{
  auto current_info = info_begin;
  std::transform(begin, end, out_begin, [&current_info, base_ptr, &mb](column_view const& src) {
    auto [col_size, data_offset, bitmask_offset, null_count] =
      build_output_column_metadata<BufInfo>(src, current_info, mb);

    auto const bitmask_ptr =
      base_ptr != nullptr && bitmask_offset != -1
        ? reinterpret_cast<bitmask_type const*>(base_ptr + static_cast<uint64_t>(bitmask_offset))
        : nullptr;

    // size/data pointer for the column
    uint8_t const* data_ptr = base_ptr != nullptr && data_offset != -1
                                ? base_ptr + static_cast<uint64_t>(data_offset)
                                : nullptr;

    // children
    auto children = std::vector<column_view>{};
    children.reserve(src.num_children());

    current_info = build_output_columns(
      src.child_begin(), src.child_end(), current_info, std::back_inserter(children), base_ptr, mb);

    return column_view{src.type(),
                       static_cast<cudf::size_type>(col_size),
                       data_ptr,
                       bitmask_ptr,
                       null_count,
                       0,
                       std::move(children)};
  });

  return current_info;
}

/**
 * @brief Given a set of input columns, processed split buffers, and a metadata_builder,
 * append column metadata using the builder.
 *
 * After performing the split we are left with 1 large buffer per incoming split
 * partition.  We need to traverse this buffer and distribute the individual
 * subpieces that represent individual columns and children to produce the final
 * output columns.
 *
 * This function is called recursively in the case of nested types.
 *
 * @param begin Beginning of input columns
 * @param end End of input columns
 * @param info_begin Iterator of dst_buf_info structs containing information about each
 * copied buffer
 * @param mb packed column metadata builder
 *
 * @returns new dst_buf_info iterator after processing this range of input columns
 */
template <typename InputIter, typename BufInfo>
BufInfo populate_metadata(InputIter begin,
                          InputIter end,
                          BufInfo info_begin,
                          detail::metadata_builder& mb)
{
  auto current_info = info_begin;
  std::for_each(begin, end, [&current_info, &mb](column_view const& src) {
    build_output_column_metadata<BufInfo>(src, current_info, mb);

    // children
    current_info = populate_metadata(src.child_begin(), src.child_end(), current_info, mb);
  });

  return current_info;
}

/**
 * @brief Validity buffers to recount, batched by bit offset and row count.
 */
struct recount_batch {
  std::vector<bitmask_type const*> masks;
  std::vector<dst_buf_info*> infos;
};
// Keyed by {bit_shift, num_rows}: where the copied rows start in the first mask word, and how many.
using recount_batches = std::map<std::pair<int, size_type>, recount_batch>;

/**
 * @brief Set valid counts of a single-partition copy, visiting buffers in `populate_metadata`
 * order.
 *
 * A column's null count describes its own rows, which differ from the copied rows for a child of
 * a sliced parent. Such buffers are added to `recounts`; the others take the column's null count.
 */
template <typename InputIter>
dst_buf_info* collect_valid_counts(InputIter begin,
                                   InputIter end,
                                   dst_buf_info* current_info,
                                   recount_batches& recounts)
{
  std::for_each(begin, end, [&](column_view const& src) {
    if (src.nullable()) {
      auto const row_start =
        current_info->src_element_index * detail::size_in_bits<bitmask_type>() +
        current_info->bit_shift;
      if (std::cmp_equal(row_start, src.offset()) &&
          std::cmp_equal(current_info->num_rows, src.size())) {
        current_info->valid_count = src.size() - src.null_count();
      } else if (current_info->num_elements > 0) {
        auto& batch =
          recounts[{current_info->bit_shift, static_cast<size_type>(current_info->num_rows)}];
        batch.masks.push_back(src.null_mask() + current_info->src_element_index);
        batch.infos.push_back(current_info);
      }
      ++current_info;
    }
    ++current_info;
    current_info = collect_valid_counts(src.child_begin(), src.child_end(), current_info, recounts);
  });
  return current_info;
}

/**
 * @brief Set the valid count of every validity buffer of a single-partition copy of `input`.
 */
void resolve_valid_counts(cudf::table_view const& input,
                          std::span<dst_buf_info> buf_info,
                          cuda::stream_ref stream,
                          rmm::device_async_resource_ref temp_mr)
{
  recount_batches batches;
  collect_valid_counts(input.begin(), input.end(), buf_info.data(), batches);
  for (auto const& [range, batch] : batches) {
    auto const [bit_shift, num_rows] = range;
    auto const null_counts           = cudf::batch_null_count(
      batch.masks, bit_shift, bit_shift + num_rows, stream, {temp_mr, temp_mr});
    for (std::size_t i = 0; i < batch.infos.size(); ++i) {
      batch.infos[i]->valid_count = num_rows - null_counts[i];
    }
  }
}

/**
 * @brief Functor that retrieves the size of a destination buffer
 */
struct buf_size_functor {
  dst_buf_info const* ci;
  std::size_t operator() __device__(int index) { return ci[index].buf_size; }
};

/**
 * @brief Functor that retrieves the split "key" for a given output
 * buffer index.
 *
 * The key is simply the partition index.
 */
struct split_key_functor {
  int const num_src_bufs;
  int operator() __device__(int buf_index) const { return buf_index / num_src_bufs; }
};

#if CUDART_VERSION < 13000
struct wide_split_key_functor {
  int const num_src_bufs;
  int operator() __device__(std::ptrdiff_t buf_index) const { return buf_index / num_src_bufs; }
};
#endif  // CUDART_VERSION < 13000

/**
 * @brief Writes values to the dst_offset field of the dst_buf_info struct
 */
struct set_dst_offset_fn {
  dst_buf_info* c;
  __device__ void operator()(size_type i, std::size_t value) const { c[i].dst_offset = value; }
};

/**
 * @brief Writes values to the valid_count field of the dst_buf_info struct
 */
struct set_valid_count_fn {
  dst_buf_info* c;
  __device__ void operator()(size_type i, size_type value) const { c[i].valid_count = value; }
};

/**
 * @brief Functor for computing size of data elements for a given cudf type.
 *
 * Note: columns types which themselves inherently have no data (strings, lists,
 * structs) return 0.
 */
struct size_of_helper {
  template <typename T>
  constexpr int CUDF_HOST_DEVICE operator()() const
  {
    return 0;
  }

  template <cudf::concepts::string_view T>
  constexpr int CUDF_HOST_DEVICE operator()() const
  {
    return sizeof(cudf::device_storage_type_t<int8_t>);
  }

  template <cudf::concepts::fixed_width T>
  constexpr int CUDF_HOST_DEVICE operator()() const noexcept
  {
    return sizeof(cudf::device_storage_type_t<T>);
  }
};

/**
 * @brief Returns the rows of its root column that a source buffer copies for the partition of
 * table rows `[begin, end)`, before the offsets of any parent columns are applied.
 *
 * @param src_info The source buffer
 * @param root_column_offset Offset of the outermost column whose rows the partition selects
 * @param begin First table row of the partition
 * @param end One past the last table row of the partition
 * @return The first row and one past the last row
 */
CUDF_HOST_DEVICE cuda::std::pair<int64_t, int64_t> root_rows(src_buf_info const& src_info,
                                                             int64_t root_column_offset,
                                                             int64_t begin,
                                                             int64_t end)
{
  // buffers under a dictionary's keys child are copied in full for every partition.
  auto const full_copy = src_info.full_copy_row_count >= 0;
  return {(full_copy ? 0 : begin) + root_column_offset,
          (full_copy ? src_info.full_copy_row_count : end) + root_column_offset};
}

/**
 * @brief Describes the destination buffer that copies rows `[row_start, row_end)` of a source
 * buffer, whose parent offsets, if any, are already applied to the rows.
 *
 * The destination offset is left at 0.
 *
 * @param src_info The source buffer
 * @param row_start First row to copy
 * @param row_end One past the last row to copy
 * @param value_shift Amount to subtract from each copied offset, 0 unless `src_info` holds offsets
 * @param src_buf_index Index of the source buffer
 * @param split_index Index of the partition
 * @return The destination buffer information
 */
CUDF_HOST_DEVICE dst_buf_info make_dst_buf_info(src_buf_info const& src_info,
                                                int64_t row_start,
                                                int64_t row_end,
                                                int64_t value_shift,
                                                int src_buf_index,
                                                int split_index)
{
  // final element indices and row count
  auto const src_element_index = src_info.is_validity ? row_start / 32 : row_start;
  std::size_t const num_rows   = row_end - row_start;
  // if I am a validity column, we may need to shift bits
  int const bit_shift = src_info.is_validity ? row_start % 32 : 0;
  // # of rows isn't necessarily the same as # of elements to be copied.
  auto const num_elements = [&]() {
    if (src_info.is_offsets && num_rows > 0) {
      return num_rows + 1;
    } else if (src_info.is_validity) {
      return (num_rows + 31) / 32;
    }
    return num_rows;
  }();
  int const element_size  = cudf::type_dispatcher(data_type{src_info.type}, size_of_helper{});
  std::size_t const bytes = num_elements * static_cast<std::size_t>(element_size);

  return dst_buf_info{cuda::round_up(bytes, split_align),
                      num_elements,
                      element_size,
                      num_rows,
                      src_element_index,
                      0,
                      value_shift,
                      bit_shift,
                      src_info.is_validity ? 1 : 0,
                      src_info.is_offsets,
                      src_buf_index,
                      split_index};
}

/**
 * @brief Describes batch `batch_index` of the copy of destination buffer `in`, when the copy is
 * split into batches of `batch_size` bytes.
 *
 * @param in The destination buffer
 * @param batch_index Index of the batch within the buffer
 * @param batch_size Bytes copied by each batch
 * @return The destination buffer information of the batch
 */
CUDF_HOST_DEVICE dst_buf_info make_batch_dst_buf_info(dst_buf_info const& in,
                                                      size_type batch_index,
                                                      std::size_t batch_size)
{
  // adjust info
  dst_buf_info out = in;

  std::size_t const elements_per_batch = out.element_size == 0 ? 0 : batch_size / out.element_size;
  out.num_elements                     = ((batch_index + 1) * elements_per_batch) > in.num_elements
                                           ? in.num_elements - (batch_index * elements_per_batch)
                                           : elements_per_batch;

  std::size_t const rows_per_batch =
    // if this is a validity buffer, each element is a bitmask_type, which
    // corresponds to 32 rows.
    out.valid_count > 0 ? elements_per_batch * cudf::detail::size_in_bits<bitmask_type>()
                        : elements_per_batch;
  out.num_rows = ((batch_index + 1) * rows_per_batch) > in.num_rows
                   ? in.num_rows - (batch_index * rows_per_batch)
                   : rows_per_batch;

  out.src_element_index = in.src_element_index + (batch_index * elements_per_batch);
  out.dst_offset        = in.dst_offset + (batch_index * batch_size);

  // out.bytes and out.buf_size are unneeded here because they are only used to
  // calculate real output buffer sizes. the data we are generating here is
  // purely intermediate for the purposes of doing more uniform copying of data
  // underneath the final structure of the output
  return out;
}

/**
 * @brief Functor for returning the number of batches an input buffer is being
 * subdivided into during the repartitioning step.
 *
 * Note: columns types which themselves inherently have no data (strings, lists,
 * structs) return 0.
 */
struct num_batches_func {
  cuda::device_buffer<cuda::std::pair<std::size_t, std::size_t>>::const_iterator const batches;
  __device__ std::size_t operator()(size_type i) const { return cuda::std::get<0>(batches[i]); }
};

/**
 * @brief Get the size in bytes of a batch described by `dst_buf_info`.
 */
struct batch_byte_size_function {
  size_type const num_batches;
  cuda::device_buffer<dst_buf_info>::const_iterator const infos;
  __device__ std::size_t operator()(size_type i) const
  {
    if (i == num_batches) { return 0; }
    auto const& buf = *(infos + i);
    std::size_t const bytes =
      static_cast<std::size_t>(buf.num_elements) * static_cast<std::size_t>(buf.element_size);
    return cuda::round_up(bytes, split_align);
  }
};

/**
 * @brief Get the input buffer index given the output buffer index.
 */
struct out_to_in_index_function {
  cuda::device_buffer<size_type>::const_iterator batch_offsets;
  int const num_bufs;
  __device__ int operator()(size_type i) const
  {
    return static_cast<size_type>(
             thrust::upper_bound(thrust::seq, batch_offsets, batch_offsets + num_bufs + 1, i) -
             batch_offsets) -
           1;
  }
};

// packed block of memory 1: split indices and src_buf_info structs
struct packed_split_indices_and_src_buf_info {
  packed_split_indices_and_src_buf_info(cudf::table_view const& input,
                                        std::span<size_type const> splits,
                                        std::size_t num_partitions,
                                        cudf::size_type num_src_bufs,
                                        cuda::stream_ref stream,
                                        rmm::device_async_resource_ref temp_mr)
    : indices_size(
        cudf::detail::round_up_safe((num_partitions + 1) * sizeof(int64_t), split_align)),
      src_buf_info_size(
        cudf::detail::round_up_safe(num_src_bufs * sizeof(src_buf_info), split_align)),
      // host-side
      h_indices_and_source_info{
        detail::make_host_vector<uint8_t>(indices_size + src_buf_info_size, stream)},
      d_indices_and_source_info{stream, temp_mr},
      h_indices{reinterpret_cast<int64_t*>(h_indices_and_source_info.data())},
      h_src_buf_info{
        reinterpret_cast<src_buf_info*>(h_indices_and_source_info.data() + indices_size)}
  {
    // compute splits -> indices.
    // these are row numbers per split
    h_indices[0]              = 0;
    h_indices[num_partitions] = input.column(0).size();
    std::copy(splits.begin(), splits.end(), std::next(h_indices));

    // setup source buf info
    setup_source_buf_info(input.begin(), input.end(), h_src_buf_info, h_src_buf_info, stream);

    offset_stack_partition_size = compute_offset_stack_size(input.begin(), input.end());
    offset_stack_size           = offset_stack_partition_size * num_partitions * sizeof(size_type);
    // device-side
    // gpu-only : stack space needed for nested list offset calculation
    d_indices_and_source_info = cuda::device_buffer<std::byte>{
      stream, temp_mr, indices_size + src_buf_info_size + offset_stack_size, cuda::no_init};
    d_indices      = reinterpret_cast<int64_t*>(d_indices_and_source_info.data());
    d_src_buf_info = reinterpret_cast<src_buf_info*>(
      reinterpret_cast<uint8_t*>(d_indices_and_source_info.data()) + indices_size);
    d_offset_stack =
      reinterpret_cast<size_type*>(reinterpret_cast<uint8_t*>(d_indices_and_source_info.data()) +
                                   indices_size + src_buf_info_size);

    detail::cuda_memcpy_async<uint8_t>(
      device_span<uint8_t>{reinterpret_cast<uint8_t*>(d_indices_and_source_info.data()),
                           h_indices_and_source_info.size()},
      h_indices_and_source_info,
      stream);
  }

  size_type const indices_size;
  std::size_t const src_buf_info_size;
  std::size_t offset_stack_size;

  detail::host_vector<uint8_t> h_indices_and_source_info;
  cuda::device_buffer<std::byte> d_indices_and_source_info;

  int64_t* const h_indices;
  src_buf_info* const h_src_buf_info;

  int offset_stack_partition_size;
  int64_t* d_indices;
  src_buf_info* d_src_buf_info;
  size_type* d_offset_stack;
};

// packed block of memory 2: partition buffer sizes and dst_buf_info structs
struct packed_partition_buf_size_and_dst_buf_info {
  packed_partition_buf_size_and_dst_buf_info(std::size_t num_partitions,
                                             std::size_t num_bufs,
                                             cuda::stream_ref stream,
                                             rmm::device_async_resource_ref temp_mr)
    : stream(stream),
      buf_sizes_size{
        cudf::detail::round_up_safe(num_partitions * sizeof(std::size_t), split_align)},
      dst_buf_info_size{cudf::detail::round_up_safe(num_bufs * sizeof(dst_buf_info), split_align)},
      // host-side
      h_buf_sizes_and_dst_info{
        detail::make_host_vector<uint8_t>(buf_sizes_size + dst_buf_info_size, stream)},
      h_buf_sizes{reinterpret_cast<std::size_t*>(h_buf_sizes_and_dst_info.data())},
      h_dst_buf_info{
        reinterpret_cast<dst_buf_info*>(h_buf_sizes_and_dst_info.data() + buf_sizes_size),
        num_bufs,
        h_buf_sizes_and_dst_info.get_allocator().is_device_accessible()},
      // device-side
      d_buf_sizes_and_dst_info(stream, temp_mr, h_buf_sizes_and_dst_info.size(), cuda::no_init),
      d_buf_sizes{reinterpret_cast<std::size_t*>(d_buf_sizes_and_dst_info.data())},
      // destination buffer info
      d_dst_buf_info{
        reinterpret_cast<dst_buf_info*>(d_buf_sizes_and_dst_info.data() + buf_sizes_size), num_bufs}
  {
  }

  void copy_to_host()
  {
    // DtoH buf sizes and col info back to the host
    detail::cuda_memcpy_async<uint8_t>(h_buf_sizes_and_dst_info, d_buf_sizes_and_dst_info, stream);
  }

  cuda::stream_ref const stream;

  // buffer sizes and destination info (used in batched copies)
  std::size_t const buf_sizes_size;
  std::size_t const dst_buf_info_size;

  detail::host_vector<uint8_t> h_buf_sizes_and_dst_info;
  std::size_t* const h_buf_sizes;
  host_span<dst_buf_info> const h_dst_buf_info;

  cuda::device_buffer<uint8_t> d_buf_sizes_and_dst_info;
  std::size_t* const d_buf_sizes;
  device_span<dst_buf_info> const d_dst_buf_info;
};

// Packed block of memory 3:
// Pointers to source and destination buffers (and stack space on the
// gpu for offset computation)
struct packed_src_and_dst_pointers {
  packed_src_and_dst_pointers(cudf::table_view const& input,
                              std::size_t num_partitions,
                              cudf::size_type num_src_bufs,
                              cuda::stream_ref stream,
                              rmm::device_async_resource_ref temp_mr)
    : stream(stream),
      src_bufs_size{cudf::detail::round_up_safe(num_src_bufs * sizeof(uint8_t*), split_align)},
      dst_bufs_size{cudf::detail::round_up_safe(num_partitions * sizeof(uint8_t*), split_align)},
      // host-side
      h_src_and_dst_buffers{
        detail::make_host_vector<uint8_t>(src_bufs_size + dst_bufs_size, stream)},
      h_src_bufs{reinterpret_cast<uint8_t const**>(h_src_and_dst_buffers.data())},
      h_dst_bufs{reinterpret_cast<uint8_t**>(h_src_and_dst_buffers.data() + src_bufs_size)},
      // device-side
      d_src_and_dst_buffers{stream, temp_mr, h_src_and_dst_buffers.size(), cuda::no_init},
      d_src_bufs{reinterpret_cast<uint8_t const**>(d_src_and_dst_buffers.data())},
      d_dst_bufs{reinterpret_cast<uint8_t**>(
        reinterpret_cast<uint8_t*>(d_src_and_dst_buffers.data()) + src_bufs_size)}
  {
    // setup src buffers
    setup_src_buf_data(input.begin(), input.end(), h_src_bufs);
  }

  void copy_to_device()
  {
    detail::cuda_memcpy_async<uint8_t>(
      device_span<uint8_t>{reinterpret_cast<uint8_t*>(d_src_and_dst_buffers.data()),
                           d_src_and_dst_buffers.size()},
      h_src_and_dst_buffers,
      stream);
  }

  cuda::stream_ref const stream;
  std::size_t const src_bufs_size;
  std::size_t const dst_bufs_size;

  detail::host_vector<uint8_t> h_src_and_dst_buffers;
  uint8_t const** const h_src_bufs;
  uint8_t** const h_dst_bufs;

  cuda::device_buffer<std::byte> d_src_and_dst_buffers;
  uint8_t const** const d_src_bufs;
  uint8_t** const d_dst_bufs;
};

/**
 * @brief Create an instance of `packed_src_and_dst_pointers` populating destination
 * partition buffers (if any) from `out_buffers`. In the chunked_pack case
 * `out_buffers` is empty, and the destination pointer is provided separately
 * to the `copy_partitions` kernel.
 *
 * @param input source table view
 * @param num_partitions the number of partitions (1 meaning no splits)
 * @param num_src_bufs number of buffers for the source columns including children
 * @param out_buffers the destination buffers per partition if in the non-chunked case
 * @param stream Optional CUDA stream on which to execute kernels
 * @param temp_mr A memory resource for temporary and scratch space
 *
 * @returns new unique pointer to packed_src_and_dst_pointers
 */
std::unique_ptr<packed_src_and_dst_pointers> setup_src_and_dst_pointers(
  cudf::table_view const& input,
  std::size_t num_partitions,
  cudf::size_type num_src_bufs,
  std::vector<rmm::device_buffer>& out_buffers,
  cuda::stream_ref stream,
  rmm::device_async_resource_ref temp_mr)
{
  auto src_and_dst_pointers = std::make_unique<packed_src_and_dst_pointers>(
    input, num_partitions, num_src_bufs, stream, temp_mr);

  std::transform(
    out_buffers.begin(), out_buffers.end(), src_and_dst_pointers->h_dst_bufs, [](auto& buf) {
      return static_cast<uint8_t*>(buf.data());
    });

  // copy the struct to device memory to access from the kernel
  src_and_dst_pointers->copy_to_device();

  return src_and_dst_pointers;
}

/**
 * @brief Create an instance of `packed_partition_buf_size_and_dst_buf_info` containing
 * the partition-level dst_buf_info structs for each partition and column buffer.
 *
 * @param input source table view
 * @param splits the numeric value (in rows) for each split, empty for 1 partition
 * @param num_partitions the number of partitions create (1 meaning no splits)
 * @param num_src_bufs number of buffers for the source columns including children
 * @param num_bufs num_src_bufs times the number of partitions
 * @param stream Optional CUDA stream on which to execute kernels
 * @param temp_mr A memory resource for temporary and scratch space
 *
 * @returns new unique pointer to `packed_partition_buf_size_and_dst_buf_info`
 */
std::unique_ptr<packed_partition_buf_size_and_dst_buf_info> compute_splits(
  cudf::table_view const& input,
  std::span<size_type const> splits,
  std::size_t num_partitions,
  cudf::size_type num_src_bufs,
  std::size_t num_bufs,
  cuda::stream_ref stream,
  rmm::device_async_resource_ref temp_mr)
{
  auto partition_buf_size_and_dst_buf_info =
    std::make_unique<packed_partition_buf_size_and_dst_buf_info>(
      num_partitions, num_bufs, stream, temp_mr);

  auto const d_dst_buf_info = partition_buf_size_and_dst_buf_info->d_dst_buf_info.data();
  auto const d_buf_sizes    = partition_buf_size_and_dst_buf_info->d_buf_sizes;

  auto const split_indices_and_src_buf_info = packed_split_indices_and_src_buf_info(
    input, splits, num_partitions, num_src_bufs, stream, temp_mr);

  auto const d_src_buf_info = split_indices_and_src_buf_info.d_src_buf_info;
  auto const offset_stack_partition_size =
    split_indices_and_src_buf_info.offset_stack_partition_size;
  auto const d_offset_stack = split_indices_and_src_buf_info.d_offset_stack;
  auto const d_indices      = split_indices_and_src_buf_info.d_indices;

  // compute sizes of each column in each partition, including alignment.
  thrust::transform(
    rmm::exec_policy_nosync(stream, temp_mr),
    cuda::counting_iterator<std::size_t>{0},
    cuda::counting_iterator<std::size_t>{num_bufs},
    d_dst_buf_info,
    cuda::proclaim_return_type<dst_buf_info>([d_src_buf_info,
                                              offset_stack_partition_size,
                                              d_offset_stack,
                                              d_indices,
                                              num_src_bufs] __device__(std::size_t t) {
      int const split_index   = t / num_src_bufs;
      int const src_buf_index = t % num_src_bufs;
      auto const& src_info    = d_src_buf_info[src_buf_index];

      // apply nested offsets (lists and string columns).
      //
      // We can't just use the incoming row indices to figure out where to read from in a
      // nested list situation.  We have to apply offsets every time we cross a boundary
      // (list or string).  This loop applies those offsets so that our incoming row_index_start
      // and row_index_end get transformed to our final values.
      //
      int const stack_pos = src_info.offset_stack_pos + (split_index * offset_stack_partition_size);
      size_type* offset_stack    = &d_offset_stack[stack_pos];
      int parent_offsets_index   = src_info.parent_offsets_index;
      int stack_size             = 0;
      int64_t root_column_offset = src_info.column_offset;
      while (parent_offsets_index >= 0) {
        offset_stack[stack_size++] = parent_offsets_index;
        root_column_offset         = d_src_buf_info[parent_offsets_index].column_offset;
        parent_offsets_index       = d_src_buf_info[parent_offsets_index].parent_offsets_index;
      }
      // make sure to include the -column- offset on the root column in our calculation.
      auto [row_start, row_end] =
        root_rows(src_info, root_column_offset, d_indices[split_index], d_indices[split_index + 1]);
      while (stack_size > 0) {
        stack_size--;
        auto& d_info = d_src_buf_info[offset_stack[stack_size]];
        // this case can happen when you have empty string or list columns constructed with
        // empty_like()
        if (d_info.is_offsets) {
          row_start = d_info.offsets[row_start];
          row_end   = d_info.offsets[row_end];
        }
      }

      // if I am an offsets column, all my values need to be shifted
      auto const value_shift = !src_info.is_offsets ? 0 : src_info.offsets[row_start];
      return make_dst_buf_info(
        src_info, row_start, row_end, value_shift, src_buf_index, split_index);
    }));

  // compute total size of each partition
  // key is the split index
  {
    auto const keys = cudf::detail::make_counting_transform_iterator(
      0, split_key_functor{static_cast<int>(num_src_bufs)});
    auto values =
      cudf::detail::make_counting_transform_iterator(0, buf_size_functor{d_dst_buf_info});

    thrust::reduce_by_key(rmm::exec_policy_nosync(stream, temp_mr),
                          keys,
                          keys + num_bufs,
                          values,
                          cuda::make_discard_iterator(),
                          d_buf_sizes);
  }

  // compute start offset for each output buffer for each split
  {
#if CUDART_VERSION < 13000
    // Work around a CUDA 12.9 ptxas scan-by-key miscompilation on SM120. Both the counting iterator
    // and the functor argument must use ptrdiff_t.
    // https://github.com/NVIDIA/cccl/issues/11167
    auto const keys =
      cuda::transform_iterator(cuda::counting_iterator<std::ptrdiff_t>{0},
                               wide_split_key_functor{static_cast<int>(num_src_bufs)});
#else
    auto const keys = cudf::detail::make_counting_transform_iterator(
      0, split_key_functor{static_cast<int>(num_src_bufs)});
#endif  // CUDART_VERSION < 13000
    auto values =
      cudf::detail::make_counting_transform_iterator(0, buf_size_functor{d_dst_buf_info});

    thrust::exclusive_scan_by_key(
      rmm::exec_policy_nosync(stream, temp_mr),
      keys,
      keys + num_bufs,
      values,
      cuda::make_tabulate_output_iterator(set_dst_offset_fn{d_dst_buf_info}),
      std::size_t{0});
  }

  partition_buf_size_and_dst_buf_info->copy_to_host();

  cudf::detail::sync_stream(stream);

  return partition_buf_size_and_dst_buf_info;
}

/**
 * @brief Compute the number of source buffers, number of buffers, and splits information.
 *
 * @param input source table view
 * @param splits the numeric value (in rows) for each split, empty for 1 partition
 * @param stream Optional CUDA stream on which to execute kernels
 * @param temp_mr A memory resource for temporary and scratch space
 * @return A tuple containing (num_src_bufs, num_bufs, partition_buf_size_and_dst_buf_info)
 */
std::tuple<size_type, std::size_t, std::unique_ptr<packed_partition_buf_size_and_dst_buf_info>>
compute_num_bufs_and_splits(cudf::table_view const& input,
                            std::span<size_type const> splits,
                            cuda::stream_ref stream,
                            rmm::device_async_resource_ref temp_mr)
{
  std::size_t const num_partitions = splits.size() + 1;
  auto num_src_bufs                = count_src_bufs(input.begin(), input.end());
  auto num_bufs                    = num_src_bufs * num_partitions;

  // First pass over the source tables to generate a `dst_buf_info` per split and column buffer
  // (`num_bufs`). After this, contiguous_split uses `dst_buf_info` to further subdivide the work
  // into 1MB batches in `compute_batches`
  auto partition_buf_size_and_dst_buf_info =
    compute_splits(input, splits, num_partitions, num_src_bufs, num_bufs, stream, temp_mr);

  return std::make_tuple(num_src_bufs, num_bufs, std::move(partition_buf_size_and_dst_buf_info));
}

/**
 * @brief Struct containing information about the actual batches we will send to the
 * `copy_partitions` kernel and the number of iterations we need to carry out this copy.
 *
 * For the non-chunked contiguous_split case, this contains the batched dst_buf_infos and the
 * number of iterations is going to be 1 since the non-chunked case is single pass.
 *
 * For the chunked_pack case, this also contains the batched dst_buf_infos for all
 * iterations in addition to helping keep the state about what batches have been copied so far
 * and what are the sizes (in bytes) of each iteration.
 */
struct chunk_iteration_state {
  chunk_iteration_state(cuda::device_buffer<dst_buf_info> _d_batched_dst_buf_info,
                        cuda::device_buffer<size_type> _d_batch_offsets,
                        std::vector<std::size_t>&& _h_num_buffs_per_iteration,
                        std::vector<std::size_t>&& _h_size_of_buffs_per_iteration,
                        std::size_t total_size)
    : num_iterations(_h_num_buffs_per_iteration.size()),
      current_iteration{0},
      starting_batch{0},
      d_batched_dst_buf_info(std::move(_d_batched_dst_buf_info)),
      d_batch_offsets(std::move(_d_batch_offsets)),
      h_num_buffs_per_iteration(std::move(_h_num_buffs_per_iteration)),
      h_size_of_buffs_per_iteration(std::move(_h_size_of_buffs_per_iteration)),
      total_size(total_size)
  {
  }

  static std::unique_ptr<chunk_iteration_state> create(
    cuda::device_buffer<cuda::std::pair<std::size_t, std::size_t>> const& batches,
    int num_bufs,
    dst_buf_info* d_orig_dst_buf_info,
    std::size_t const* const h_buf_sizes,
    std::size_t num_partitions,
    std::size_t user_buffer_size,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref temp_mr);

  /**
   * @brief As of the time of the call, return the starting 1MB batch index, and the
   * number of batches to copy.
   *
   * @return the current iteration's starting_batch and batch count as a pair
   */
  std::pair<std::size_t, std::size_t> get_current_starting_index_and_buff_count() const
  {
    CUDF_EXPECTS(current_iteration < num_iterations,
                 "current_iteration cannot exceed num_iterations");
    auto count_for_current = h_num_buffs_per_iteration[current_iteration];
    return {starting_batch, count_for_current};
  }

  /**
   * @brief Advance the iteration state if there are iterations left, updating the
   * starting batch and returning the amount of bytes were copied in the iteration
   * we just finished.
   * @throws cudf::logic_error If the state was at the last iteration before entering
   * this function.
   * @return size in bytes that were copied in the finished iteration
   */
  std::size_t advance_iteration()
  {
    CUDF_EXPECTS(current_iteration < num_iterations,
                 "current_iteration cannot exceed num_iterations");
    std::size_t bytes_copied = h_size_of_buffs_per_iteration[current_iteration];
    starting_batch += h_num_buffs_per_iteration[current_iteration];
    ++current_iteration;
    return bytes_copied;
  }

  /**
   * Returns true if there are iterations left.
   */
  bool has_more_copies() const { return current_iteration < num_iterations; }

  cuda::device_buffer<dst_buf_info> d_batched_dst_buf_info;  ///< dst_buf_info per 1MB batch
  cuda::device_buffer<size_type> const d_batch_offsets;  ///< Offset within a batch per dst_buf_info
  std::size_t const total_size;                          ///< The aggregate size of all iterations
  int const num_iterations;                              ///< The total number of iterations
  int current_iteration;  ///< Marks the current iteration being worked on

 private:
  std::size_t starting_batch;  ///< Starting batch index for the current iteration
  std::vector<std::size_t> const h_num_buffs_per_iteration;  ///< The count of batches per iteration
  std::vector<std::size_t> const
    h_size_of_buffs_per_iteration;  ///< The size in bytes per iteration
};

std::unique_ptr<chunk_iteration_state> chunk_iteration_state::create(
  cuda::device_buffer<cuda::std::pair<std::size_t, std::size_t>> const& batches,
  int num_bufs,
  dst_buf_info* d_orig_dst_buf_info,
  std::size_t const* const h_buf_sizes,
  std::size_t num_partitions,
  std::size_t user_buffer_size,
  cuda::stream_ref stream,
  rmm::device_async_resource_ref temp_mr)
{
  cuda::device_buffer<size_type> d_batch_offsets(stream, temp_mr, num_bufs + 1, cuda::no_init);

  auto const buf_count_iter = cudf::detail::make_counting_transform_iterator(
    0,
    cuda::proclaim_return_type<std::size_t>(
      [num_bufs, num_batches = num_batches_func{batches.begin()}] __device__(size_type i) {
        return i == num_bufs ? 0 : num_batches(i);
      }));

  thrust::exclusive_scan(rmm::exec_policy_nosync(stream, temp_mr),
                         buf_count_iter,
                         buf_count_iter + num_bufs + 1,
                         d_batch_offsets.begin(),
                         0);

  auto const num_batches_iter =
    cudf::detail::make_counting_transform_iterator(0, num_batches_func{batches.begin()});
  size_type const num_batches = thrust::reduce(
    rmm::exec_policy_nosync(stream, temp_mr), num_batches_iter, num_batches_iter + batches.size());

  auto out_to_in_index = out_to_in_index_function{d_batch_offsets.begin(), num_bufs};

  auto const iter = cuda::counting_iterator<cudf::size_type>{0};

  // load up the batches as d_dst_buf_info
  cuda::device_buffer<dst_buf_info> d_batched_dst_buf_info(
    stream, temp_mr, num_batches, cuda::no_init);

  thrust::for_each(rmm::exec_policy_nosync(stream, temp_mr),
                   iter,
                   iter + num_batches,
                   [d_orig_dst_buf_info,
                    d_batched_dst_buf_info = d_batched_dst_buf_info.data(),
                    batches                = batches.data(),
                    d_batch_offsets        = d_batch_offsets.begin(),
                    out_to_in_index] __device__(size_type i) {
                     size_type const in_buf_index = out_to_in_index(i);
                     d_batched_dst_buf_info[i] =
                       make_batch_dst_buf_info(d_orig_dst_buf_info[in_buf_index],
                                               i - d_batch_offsets[in_buf_index],
                                               cuda::std::get<1>(batches[in_buf_index]));
                   });

  /**
   * In the chunked case, this is the code that fixes up the offsets of each batch
   * and prepares each iteration. Given the batches computed before, it figures
   * out the number of batches that will fit in an iteration of `user_buffer_size`.
   *
   * Specifically, offsets for batches are reset to the 0th byte when a new iteration
   * of `user_buffer_size` bytes is needed.
   */
  if (user_buffer_size != 0) {
    // copy the batch offsets back to host
    auto const h_offsets = [&] {
      cuda::device_buffer<std::size_t> offsets(stream, temp_mr, num_batches + 1, cuda::no_init);
      auto const batch_byte_size_iter = cudf::detail::make_counting_transform_iterator(
        0, batch_byte_size_function{num_batches, d_batched_dst_buf_info.begin()});

      thrust::exclusive_scan(rmm::exec_policy_nosync(stream, temp_mr),
                             batch_byte_size_iter,
                             batch_byte_size_iter + offsets.size(),
                             offsets.begin());

      // the next part is working on the CPU, so we want to synchronize here
      return detail::make_host_vector(offsets, stream);
    }();

    std::vector<std::size_t> num_batches_per_iteration;
    std::vector<std::size_t> size_of_batches_per_iteration;
    auto accum_size_per_iteration =
      cudf::detail::make_empty_host_vector<std::size_t>(h_offsets.size(), stream);
    std::size_t accum_size = 0;
    {
      auto current_offset_it = h_offsets.begin();
      // figure out how many iterations we need, while fitting batches to iterations
      // with no more than user_buffer_size bytes worth of batches
      while (current_offset_it != h_offsets.end()) {
        // next_iteration_it points to the batch right above the boundary (the batch
        // that didn't fit).
        auto next_iteration_it =
          std::lower_bound(current_offset_it,
                           h_offsets.end(),
                           // We add the cumulative size + 1 because we want to find what would fit
                           // within a buffer of user_buffer_size (up to user_buffer_size).
                           // Since h_offsets is a prefix scan, we add the size we accumulated so
                           // far so we are looking for the next user_buffer_sized boundary.
                           user_buffer_size + accum_size + 1);

        // we subtract 1 from the number of batch here because next_iteration_it points
        // to the batch that didn't fit, so it's one off.
        auto batches_in_iter = std::distance(current_offset_it, next_iteration_it) - 1;

        // to get the amount of bytes in this iteration we get the prefix scan size
        // and subtract the cumulative size so far, leaving the bytes belonging to this
        // iteration
        auto iter_size_bytes = *(current_offset_it + batches_in_iter) - accum_size;
        accum_size += iter_size_bytes;

        num_batches_per_iteration.push_back(batches_in_iter);
        size_of_batches_per_iteration.push_back(iter_size_bytes);
        accum_size_per_iteration.push_back(accum_size);

        if (next_iteration_it == h_offsets.end()) { break; }

        current_offset_it += batches_in_iter;
      }
    }

    // apply changed offset
    {
      auto d_accum_size_per_iteration =
        cudf::detail::make_device_buffer_async(accum_size_per_iteration, stream, temp_mr);

      // we want to update the offset of batches for every iteration, except the first one (because
      // offsets in the first iteration are all 0 based)
      auto num_batches_in_first_iteration = num_batches_per_iteration[0];
      auto const iter                     = cuda::counting_iterator{num_batches_in_first_iteration};
      auto num_iterations                 = accum_size_per_iteration.size();
      thrust::for_each(
        rmm::exec_policy_nosync(stream, temp_mr),
        iter,
        iter + num_batches - num_batches_in_first_iteration,
        [num_iterations,
         d_batched_dst_buf_info     = d_batched_dst_buf_info.data(),
         d_accum_size_per_iteration = d_accum_size_per_iteration.data()] __device__(size_type i) {
          auto prior_iteration_size =
            thrust::upper_bound(thrust::seq,
                                d_accum_size_per_iteration,
                                d_accum_size_per_iteration + num_iterations,
                                d_batched_dst_buf_info[i].dst_offset) -
            1;
          d_batched_dst_buf_info[i].dst_offset -= *prior_iteration_size;
        });
    }
    cudf::detail::sync_stream(stream);
    return std::make_unique<chunk_iteration_state>(std::move(d_batched_dst_buf_info),
                                                   std::move(d_batch_offsets),
                                                   std::move(num_batches_per_iteration),
                                                   std::move(size_of_batches_per_iteration),
                                                   accum_size);

  } else {
    // we instantiate an "iteration state" for the regular single pass contiguous_split
    // consisting of 1 iteration with all of the batches and totalling `total_size` bytes.
    auto const total_size = std::reduce(h_buf_sizes, h_buf_sizes + num_partitions);

    // 1 iteration with the whole size
    return std::make_unique<chunk_iteration_state>(
      std::move(d_batched_dst_buf_info),
      std::move(d_batch_offsets),
      std::move(std::vector<std::size_t>{static_cast<std::size_t>(num_batches)}),
      std::move(std::vector<std::size_t>{total_size}),
      total_size);
  }
}

/**
 * @brief Create an instance of `chunk_iteration_state` containing 1MB batches of work
 * that are further grouped into chunks or iterations.
 *
 * This function handles both the `chunked_pack` case: when `user_buffer_size` is non-zero,
 * and the single-shot `contiguous_split` case.
 *
 * @param num_bufs num_src_bufs times the number of partitions
 * @param d_dst_buf_info dst_buf_info per partition produced in `compute_splits`
 * @param h_buf_sizes size in bytes of a partition (accessible from host)
 * @param num_partitions the number of partitions (1 meaning no splits)
 * @param user_buffer_size if non-zero, it is the size in bytes that 1MB batches should be
 *        grouped in, as different iterations.
 * @param stream Optional CUDA stream on which to execute kernels
 * @param temp_mr A memory resource for temporary and scratch space
 *
 * @returns new unique pointer to `chunk_iteration_state`
 */
std::unique_ptr<chunk_iteration_state> compute_batches(int num_bufs,
                                                       dst_buf_info* const d_dst_buf_info,
                                                       std::size_t const* const h_buf_sizes,
                                                       std::size_t num_partitions,
                                                       std::size_t user_buffer_size,
                                                       cuda::stream_ref stream,
                                                       rmm::device_async_resource_ref temp_mr)
{
  // Since we parallelize at one block per copy, performance is vulnerable to situations where we
  // have small numbers of copies to do (a combination of small numbers of splits and/or columns),
  // so we will take the actual set of outgoing source/destination buffers and further partition
  // them into much smaller batches in order to drive up the number of blocks and overall
  // occupancy.
  cuda::device_buffer<cuda::std::pair<std::size_t, std::size_t>> batches(
    stream, temp_mr, num_bufs, cuda::no_init);
  thrust::transform(
    rmm::exec_policy_nosync(stream, temp_mr),
    d_dst_buf_info,
    d_dst_buf_info + num_bufs,
    batches.begin(),
    cuda::proclaim_return_type<cuda::std::pair<std::size_t, std::size_t>>(
      [desired_batch_size = desired_batch_size] __device__(
        dst_buf_info const& buf) -> cuda::std::pair<std::size_t, std::size_t> {
        // Total bytes for this incoming partition
        std::size_t const bytes = buf.num_elements * static_cast<std::size_t>(buf.element_size);

        // This clause handles nested data types (e.g. list or string) that store no data in the row
        // columns, only in their children.
        if (bytes == 0) { return {1, 0}; }

        // The number of batches we want to subdivide this buffer into
        std::size_t const num_batches = cuda::std::max(
          std::size_t{1}, cuda::round_up(bytes, desired_batch_size) / desired_batch_size);

        // NOTE: leaving batch size as a separate parameter for future tuning
        // possibilities, even though in the current implementation it will be a
        // constant.
        return {num_batches, desired_batch_size};
      }));

  return chunk_iteration_state::create(batches,
                                       num_bufs,
                                       d_dst_buf_info,
                                       h_buf_sizes,
                                       num_partitions,
                                       user_buffer_size,
                                       stream,
                                       temp_mr);
}

void copy_data(int num_batches_to_copy,
               int starting_batch,
               uint8_t const** d_src_bufs,
               uint8_t** d_dst_bufs,
               device_span<dst_buf_info> d_dst_buf_info,
               uint8_t* user_buffer,
               std::size_t dst_offset_base,
               cuda::stream_ref stream)
{
  constexpr size_type block_size = 256;
  if (user_buffer != nullptr) {
    auto index_to_buffer = [user_buffer] __device__(unsigned int) { return user_buffer; };
    copy_partitions<block_size><<<num_batches_to_copy, block_size, 0, stream.get()>>>(
      index_to_buffer, d_src_bufs, d_dst_buf_info.data() + starting_batch, dst_offset_base);
    CUDF_CUDA_TRY(cudaGetLastError());
  } else {
    auto index_to_buffer = [d_dst_bufs,
                            dst_buf_info = d_dst_buf_info.data(),
                            user_buffer] __device__(unsigned int buf_index) {
      auto const dst_buf_index = dst_buf_info[buf_index].dst_buf_index;
      return d_dst_bufs[dst_buf_index];
    };
    copy_partitions<block_size><<<num_batches_to_copy, block_size, 0, stream.get()>>>(
      index_to_buffer, d_src_bufs, d_dst_buf_info.data() + starting_batch, dst_offset_base);
    CUDF_CUDA_TRY(cudaGetLastError());
  }
}

/**
 * @brief Function that checks an input table_view and splits for specific edge cases.
 *
 * It will return true if the input is "empty" (no rows or columns), which means
 * special handling has to happen in the calling code.
 *
 * @param input table_view of source table to be split
 * @param splits the splits specified by the user, or an empty span if no splits
 * @returns true if the input is empty, false otherwise
 */
bool check_inputs(cudf::table_view const& input, std::span<size_type const> splits)
{
  auto const num_rows = input.num_rows();
  if (input.num_columns() == 0 && num_rows == 0) { return true; }
  if (splits.size() > 0) {
    CUDF_EXPECTS(
      splits.back() <= num_rows, "splits can't exceed size of input columns", std::out_of_range);
  }
  size_type begin = 0;
  for (auto end : splits) {
    CUDF_EXPECTS(begin >= 0, "Starting index cannot be negative.", std::out_of_range);
    CUDF_EXPECTS(
      end >= begin, "End index cannot be smaller than the starting index.", std::invalid_argument);
    CUDF_EXPECTS(end <= num_rows, "Slice range out of bounds.", std::out_of_range);
    begin = end;
  }
  return num_rows == 0 || input.num_columns() == 0;
}

};  // anonymous namespace

namespace detail {

/**
 * @brief A helper struct containing the state of contiguous_split, whether the caller
 * is using the single-pass contiguous_split or chunked_pack.
 *
 * It exposes an iterator-like pattern where contiguous_split_state::has_next()
 * returns true when there is work to be done, and false otherwise.
 *
 * contiguous_split_state::contiguous_split() performs a single-pass contiguous_split
 * and is valid iff contiguous_split_state is instantiated with 0 for the user_buffer_size.
 *
 * contiguous_split_state::contiguous_split_chunk(device_span) is only valid when
 * user_buffer_size > 0. It should be called as long as has_next() returns true. The
 * device_span passed to contiguous_split_chunk must be allocated in stream `stream` by
 * the user.
 *
 * None of the methods are thread safe.
 */
struct contiguous_split_state {
  contiguous_split_state(cudf::table_view const& input,
                         std::size_t user_buffer_size,
                         cuda::stream_ref stream,
                         std::optional<rmm::device_async_resource_ref> mr,
                         rmm::device_async_resource_ref temp_mr)
    : contiguous_split_state(input, {}, user_buffer_size, stream, mr, temp_mr)
  {
  }

  contiguous_split_state(cudf::table_view const& input,
                         std::span<size_type const> splits,
                         cuda::stream_ref stream,
                         std::optional<rmm::device_async_resource_ref> mr,
                         rmm::device_async_resource_ref temp_mr)
    : contiguous_split_state(input, splits, 0, stream, mr, temp_mr)
  {
  }

  bool has_next() const { return !is_empty && chunk_iter_state->has_more_copies(); }

  std::size_t get_total_contiguous_size() const
  {
    return is_empty ? 0 : chunk_iter_state->total_size;
  }

  [[nodiscard]] cuda::stream_ref get_stream() const { return stream; }

  [[nodiscard]] std::vector<compression_region_layout> compute_compression_regions() const
  {
    if (is_empty || num_src_bufs == 0) { return {}; }

    // Recreate the source descriptors once while preparing the plan. Their ordering is the same
    // ordering used by the already-computed destination descriptors. pack_into() then reuses the
    // resulting region list without traversing the table again.
    std::vector<src_buf_info> source_info(num_src_bufs);
    setup_source_buf_info(
      input.begin(), input.end(), source_info.data(), source_info.data(), stream);

    std::vector<std::vector<size_type>> paths;
    paths.reserve(num_src_bufs);
    for (size_type i = 0; i < input.num_columns(); ++i) {
      append_source_column_paths(input.column(i), {&i, 1}, source_info, paths);
    }
    CUDF_EXPECTS(paths.size() == source_info.size(),
                 "Column paths do not match the source buffers");

    std::vector<compression_region_layout> regions;
    regions.reserve(num_bufs);
    for (auto const& destination_info : partition_buf_size_and_dst_buf_info->h_dst_buf_info) {
      if (destination_info.buf_size == 0) { continue; }
      auto const& source      = source_info[destination_info.src_buf_index];
      auto const source_bytes = destination_info.num_elements * destination_info.element_size;
      // Compression can borrow a source buffer only when contiguous_split would copy its bytes.
      // Sliced validity and offset buffers still require the normalization kernel.
      auto const can_use_source_directly =
        destination_info.src_element_index >= 0 && destination_info.value_shift == 0 &&
        destination_info.bit_shift == 0 && source_bytes <= destination_info.buf_size &&
        src_and_dst_pointers->h_src_bufs[destination_info.src_buf_index] != nullptr;
      auto const direct_source =
        can_use_source_directly
          ? src_and_dst_pointers->h_src_bufs[destination_info.src_buf_index] +
              destination_info.src_element_index * destination_info.element_size
          : nullptr;
      regions.emplace_back(destination_info.dst_offset,
                           destination_info.buf_size,
                           source_bytes,
                           source.type,
                           region_kind(source),
                           paths[destination_info.src_buf_index],
                           direct_source,
                           destination_info);
    }
    std::ranges::sort(regions, {}, &compression_region_layout::uncompressed_offset);
    return regions;
  }

  std::vector<packed_table> contiguous_split()
  {
    CUDF_EXPECTS(user_buffer_size == 0, "Cannot contiguous split with a user buffer");
    if (is_empty || input.num_columns() == 0) { return make_packed_tables(); }

    auto const num_batches_total =
      std::get<1>(chunk_iter_state->get_current_starting_index_and_buff_count());

    // perform the copy.
    copy_data(num_batches_total,
              0 /* starting at buffer for single-shot 0*/,
              src_and_dst_pointers->d_src_bufs,
              src_and_dst_pointers->d_dst_bufs,
              chunk_iter_state->d_batched_dst_buf_info,
              nullptr,
              0,
              stream);

    // these "orig" dst_buf_info pointers describe the prior-to-batching destination
    // buffers per partition
    auto d_orig_dst_buf_info = partition_buf_size_and_dst_buf_info->d_dst_buf_info;
    auto h_orig_dst_buf_info = partition_buf_size_and_dst_buf_info->h_dst_buf_info;

    // postprocess valid_counts: apply the valid counts computed by copy_data for each
    // batch back to the original dst_buf_infos
    auto const keys = cudf::detail::make_counting_transform_iterator(
      0, out_to_in_index_function{chunk_iter_state->d_batch_offsets.begin(), (int)num_bufs});

    auto values = cuda::transform_iterator(
      chunk_iter_state->d_batched_dst_buf_info.begin(),
      cuda::proclaim_return_type<size_type>(
        [] __device__(dst_buf_info const& info) { return info.valid_count; }));

    thrust::reduce_by_key(
      rmm::exec_policy_nosync(stream, temp_mr),
      keys,
      keys + num_batches_total,
      values,
      cuda::make_discard_iterator(),
      cuda::make_tabulate_output_iterator(set_valid_count_fn{d_orig_dst_buf_info.data()}));

    detail::cuda_memcpy<dst_buf_info>(h_orig_dst_buf_info, d_orig_dst_buf_info, stream);

    // not necessary for the non-chunked case, but it makes it so further calls to has_next
    // return false, just in case
    chunk_iter_state->advance_iteration();

    return make_packed_tables();
  }

  std::size_t contiguous_split_chunk(cudf::device_span<uint8_t> const& user_buffer)
  {
    CUDF_FUNC_RANGE();
    CUDF_EXPECTS(
      user_buffer.size() >= user_buffer_size,
      "Cannot use a device span smaller than the output buffer size configured at instantiation!");
    CUDF_EXPECTS(has_next(), "Cannot call contiguous_split_chunk with has_next() == false!");

    auto [starting_batch, num_batches_to_copy] =
      chunk_iter_state->get_current_starting_index_and_buff_count();

    // perform the copy.
    copy_data(num_batches_to_copy,
              starting_batch,
              src_and_dst_pointers->d_src_bufs,
              src_and_dst_pointers->d_dst_bufs,
              chunk_iter_state->d_batched_dst_buf_info,
              user_buffer.data(),
              0,
              stream);

    // We do not need to post-process null counts since the null count info is
    // taken from the source table in the contiguous_split_chunk case (no splits)
    return chunk_iter_state->advance_iteration();
  }

  void copy_into(cudf::device_span<uint8_t> user_buffer)
  {
    CUDF_EXPECTS(num_partitions == 1, "copy_into does not support partitioned input");
    CUDF_EXPECTS(user_buffer.size() >= get_total_contiguous_size(),
                 "The destination buffer is smaller than the prepared packed size");

    if (is_empty || input.num_columns() == 0) { return; }

    // Do not advance the iterator: a prepared plan is intentionally reusable.
    auto const num_batches =
      std::get<1>(chunk_iter_state->get_current_starting_index_and_buff_count());
    copy_window_into({0, num_batches, 0, get_total_contiguous_size()}, user_buffer.data());
  }

  /**
   * @brief Group the copy batches into windows whose output spans at most `max_bytes`.
   */
  [[nodiscard]] std::vector<pack_window> compute_pack_windows(std::size_t max_bytes) const
  {
    if (is_empty || input.num_columns() == 0) { return {}; }
    auto const batches =
      cudf::detail::make_pinned_vector(chunk_iter_state->d_batched_dst_buf_info, stream);
    std::vector<pack_window> windows;
    std::size_t end = 0;
    for (std::size_t i = 0; i < batches.size(); ++i) {
      auto const bytes =
        cudf::detail::round_up_safe(batches[i].num_elements * batches[i].element_size, split_align);
      if (bytes == 0) { continue; }
      auto const begin = batches[i].dst_offset;
      CUDF_EXPECTS(begin >= end, "Copy batches are not ordered by destination offset");
      CUDF_EXPECTS(bytes <= max_bytes, "The staging buffer is smaller than a copy batch");
      if (windows.empty() || begin + bytes - windows.back().payload_offset > max_bytes) {
        windows.emplace_back(i, i, begin, 0);
      }
      auto& window    = windows.back();
      window.end_item = i + 1;
      window.bytes    = begin + bytes - window.payload_offset;
      end             = begin + bytes;
    }
    return windows;
  }

  /**
   * @brief Run copies of this table's buffers whose destination offsets are relative to `buffer`.
   */
  void copy_batches_into(device_span<dst_buf_info> batches, uint8_t* buffer)
  {
    if (batches.empty()) { return; }
    copy_data(batches.size(),
              0,
              src_and_dst_pointers->d_src_bufs,
              src_and_dst_pointers->d_dst_bufs,
              batches,
              buffer,
              0,
              stream);
  }

  /**
   * @brief Pack the payload bytes covered by `window` into `buffer`, which holds `window.bytes`.
   */
  void copy_window_into(pack_window const& window, uint8_t* buffer)
  {
    copy_data(window.end_item - window.first_item,
              window.first_item,
              src_and_dst_pointers->d_src_bufs,
              src_and_dst_pointers->d_dst_bufs,
              chunk_iter_state->d_batched_dst_buf_info,
              buffer,
              window.payload_offset,
              stream);
  }

  std::unique_ptr<std::vector<uint8_t>> build_packed_column_metadata()
  {
    CUDF_EXPECTS(num_partitions == 1, "build_packed_column_metadata supported only without splits");

    if (input.num_columns() == 0) {
      // A truly empty (0, 0) table has no metadata.
      if (input.num_rows() == 0) { return std::unique_ptr<std::vector<uint8_t>>(); }
      // A zero-column, N-row has metadata-only output recording its row count.
      return std::make_unique<std::vector<uint8_t>>(cudf::pack_metadata(input, nullptr, 0));
    }

    if (is_empty) {
      // this is a bit ugly, but it was done to re-use make_empty_packed_table between the
      // regular contiguous_split and chunked_pack cases.
      auto empty_packed_tables = std::move(make_empty_packed_table().front());
      return std::move(empty_packed_tables.data.metadata);
    }

    // The copy descriptors keep their valid count flags; null counts are resolved on a copy.
    auto const& h_dst_buf_info = partition_buf_size_and_dst_buf_info->h_dst_buf_info;
    std::vector<dst_buf_info> buf_info(h_dst_buf_info.begin(), h_dst_buf_info.end());
    resolve_valid_counts(input, buf_info, stream, temp_mr);
    detail::metadata_builder mb{input.num_columns(), std::nullopt};

    populate_metadata(input.begin(), input.end(), buf_info.data(), mb);

    return std::make_unique<std::vector<uint8_t>>(std::move(mb.build()));
  }

 private:
  contiguous_split_state(cudf::table_view const& input,
                         std::span<size_type const> splits,
                         std::size_t user_buffer_size,
                         cuda::stream_ref stream,
                         std::optional<rmm::device_async_resource_ref> mr,
                         rmm::device_async_resource_ref temp_mr)
    : input(input),
      user_buffer_size(user_buffer_size),
      stream(stream),
      mr(mr),
      temp_mr(temp_mr),
      is_empty{check_inputs(input, splits)},
      num_partitions{splits.size() + 1}
  {
    // Per-partition row counts from the split boundaries (0, splits..., num_rows).
    // check_inputs has already validated that the splits are monotonic and in range.
    partition_row_counts.reserve(num_partitions);
    size_type begin = 0;
    for (auto const end : splits) {
      partition_row_counts.push_back(end - begin);
      begin = end;
    }
    partition_row_counts.push_back(input.num_rows() - begin);

    // if the table we are about to contig split is empty, we have special
    // handling where metadata is produced and a 0-byte contiguous buffer
    // is the result.
    if (is_empty) { return; }

    std::tie(num_src_bufs, num_bufs, partition_buf_size_and_dst_buf_info) =
      compute_num_bufs_and_splits(input, splits, stream, temp_mr);

    // Second pass: uses `dst_buf_info` to break down the work into 1MB batches.
    chunk_iter_state = compute_batches(num_bufs,
                                       partition_buf_size_and_dst_buf_info->d_dst_buf_info.data(),
                                       partition_buf_size_and_dst_buf_info->h_buf_sizes,
                                       num_partitions,
                                       user_buffer_size,
                                       stream,
                                       temp_mr);

    // allocate output partition buffers for contiguous_split; chunked_pack and prepared pack plans
    // pass no `mr` and write into caller-provided memory
    if (user_buffer_size == 0 && mr.has_value()) {
      out_buffers.reserve(num_partitions);
      auto h_buf_sizes = partition_buf_size_and_dst_buf_info->h_buf_sizes;
      std::transform(h_buf_sizes,
                     h_buf_sizes + num_partitions,
                     std::back_inserter(out_buffers),
                     [stream = stream, mr = mr.value_or(cudf::get_current_device_resource_ref())](
                       std::size_t bytes) { return rmm::device_buffer{bytes, stream, mr}; });
    }

    src_and_dst_pointers = std::move(setup_src_and_dst_pointers(
      input, num_partitions, num_src_bufs, out_buffers, stream, temp_mr));
  }

  std::vector<packed_table> make_packed_tables()
  {
    if (input.num_columns() == 0) {
      // A truly empty (0, 0) table produces no output.
      if (input.num_rows() == 0) { return std::vector<packed_table>(); }

      // A zero-column, N-row table contains no device data, so each partition is
      // represented as a metadata-only packed table that records its row count.
      std::vector<packed_table> result;
      result.reserve(num_partitions);
      std::transform(
        partition_row_counts.begin(),
        partition_row_counts.end(),
        std::back_inserter(result),
        [stream = stream,
         mr     = mr.value_or(cudf::get_current_device_resource_ref())](size_type partition_rows) {
          auto partition = cudf::table_view{std::vector<column_view>{}, partition_rows};
          return packed_table{partition,
                              packed_columns{std::make_unique<std::vector<uint8_t>>(
                                               cudf::pack_metadata(partition, nullptr, 0)),
                                             std::make_unique<rmm::device_buffer>(0, stream, mr)}};
        });
      return result;
    }
    if (is_empty) { return make_empty_packed_table(); }
    std::vector<packed_table> result;
    result.reserve(num_partitions);
    std::vector<column_view> cols;
    cols.reserve(input.num_columns());

    auto& h_dst_buf_info = partition_buf_size_and_dst_buf_info->h_dst_buf_info;
    auto& h_dst_bufs     = src_and_dst_pointers->h_dst_bufs;

    auto cur_dst_buf_info = h_dst_buf_info.data();
    detail::metadata_builder mb(input.num_columns(), std::nullopt);

    for (std::size_t idx = 0; idx < num_partitions; idx++) {
      // traverse the buffers and build the columns.
      cur_dst_buf_info = build_output_columns(input.begin(),
                                              input.end(),
                                              cur_dst_buf_info,
                                              std::back_inserter(cols),
                                              h_dst_bufs[idx],
                                              mb);

      // pack the columns
      result.emplace_back(packed_table{
        cudf::table_view{cols},
        packed_columns{std::make_unique<std::vector<uint8_t>>(mb.build()),
                       std::make_unique<rmm::device_buffer>(std::move(out_buffers[idx]))}});

      cols.clear();
      mb.clear();
    }

    return result;
  }

  std::vector<packed_table> make_empty_packed_table()
  {
    // sanitize the inputs (to handle corner cases like sliced tables)
    std::vector<cudf::column_view> empty_column_views;
    empty_column_views.reserve(input.num_columns());
    std::transform(input.begin(),
                   input.end(),
                   std::back_inserter(empty_column_views),
                   [](column_view const& col) { return cudf::empty_like(col)->view(); });

    table_view empty_inputs(empty_column_views);

    // build the empty results
    std::vector<packed_table> result;
    result.reserve(num_partitions);
    auto const iter = cuda::counting_iterator<std::size_t>{0};
    std::transform(
      iter,
      iter + num_partitions,
      std::back_inserter(result),
      [&empty_inputs, stream = stream, mr = mr.value_or(cudf::get_current_device_resource_ref())](
        int partition_index) {
        return packed_table{empty_inputs,
                            packed_columns{std::make_unique<std::vector<uint8_t>>(
                                             pack_metadata(empty_inputs, nullptr, 0)),
                                           std::make_unique<rmm::device_buffer>(0, stream, mr)}};
      });

    return result;
  }

  cudf::table_view const input;        ///< The input table_view to operate on
  std::size_t const user_buffer_size;  ///< The size of the user buffer for the chunked_pack case
  cuda::stream_ref const stream;
  std::optional<rmm::device_async_resource_ref> mr;  ///< The resource for any data returned

  // this resource defaults to `mr` for the contiguous_split case, but it can be useful for the
  // `chunked_pack` case to allocate scratch/temp memory in a pool
  rmm::device_async_resource_ref const temp_mr;  ///< The memory resource for scratch/temp space

  // whether the table was empty to begin with (0 rows or 0 columns) and should be metadata-only
  bool const is_empty;  ///< True if the source table has 0 rows or 0 columns

  // This can be 1 if `contiguous_split` is just packing and not splitting
  std::size_t const num_partitions;  ///< The number of partitions to produce

  // Per-partition row counts derived from `splits` and `input.num_rows()`.
  std::vector<size_type> partition_row_counts;

  size_type num_src_bufs{};  ///< Number of source buffers including children

  std::size_t num_bufs{};  ///< Number of source buffers including children * number of splits

  std::unique_ptr<packed_partition_buf_size_and_dst_buf_info>
    partition_buf_size_and_dst_buf_info;  ///< Per-partition buffer size and destination buffer info

  std::unique_ptr<packed_src_and_dst_pointers>
    src_and_dst_pointers;  ///< Src. and dst. pointers for `copy_partition`

  //
  // State around the chunked pattern
  //

  // chunked_pack will have 1 or more "chunks" to iterate on, defined in chunk_iter_state
  // contiguous_split will have a single "chunk" in chunk_iter_state, so no iteration.
  std::unique_ptr<chunk_iteration_state>
    chunk_iter_state;  ///< State object for chunk iteration state

  // Two API usages are allowed:
  //  - `chunked_pack`: for this mode, the user will provide a buffer that must be at least 1MB.
  //    The behavior is "chunked" in that it will contiguously copy up until the user specified
  //    `user_buffer_size` limit, exposing a next() call for the user to invoke. Note that in this
  //    mode, no partitioning occurs, hence the name "pack".
  //
  //  - `contiguous_split` (default): when the user doesn't provide their own buffer,
  //    `contiguous_split` will allocate a buffer per partition and will place contiguous results in
  //    each buffer.
  //
  std::vector<rmm::device_buffer>
    out_buffers;  ///< Buffers allocated for a regular `contiguous_split`
};

namespace fused_for {

using ::cudf::fused_for_impl::source_info;
using ::cudf::fused_for_impl::storage_type;

/**
 * @brief Maps a supported cuDF logical type to its integral storage representation.
 *
 * Unsupported and nested source buffers intentionally map to `raw`; they are
 * copied by the ordinary contiguous-split copy primitive.
 */
storage_type storage_for(type_id id)
{
  switch (id) {
    case type_id::INT16: return storage_type::int16;
    case type_id::UINT16: return storage_type::uint16;
    case type_id::INT32:
    case type_id::TIMESTAMP_DAYS:
    case type_id::DURATION_DAYS:
    case type_id::DECIMAL32: return storage_type::int32;
    case type_id::UINT32: return storage_type::uint32;
    case type_id::INT64:
    case type_id::TIMESTAMP_SECONDS:
    case type_id::TIMESTAMP_MILLISECONDS:
    case type_id::TIMESTAMP_MICROSECONDS:
    case type_id::TIMESTAMP_NANOSECONDS:
    case type_id::DURATION_SECONDS:
    case type_id::DURATION_MILLISECONDS:
    case type_id::DURATION_MICROSECONDS:
    case type_id::DURATION_NANOSECONDS:
    case type_id::DECIMAL64: return storage_type::int64;
    case type_id::UINT64: return storage_type::uint64;
    default: return storage_type::raw;
  }
}

/**
 * @brief Builds compact fused-only metadata in contiguous-split source-buffer order.
 *
 * Only data buffers of eligible top-level columns receive an encoded storage
 * type, and of a top-level strings column, its characters and offsets.
 * Validity buffers, other nested children, and unsupported columns remain raw.
 */
std::vector<source_info> make_source_infos(table_view const& input, size_type expected_source_count)
{
  std::vector<source_info> host_infos(static_cast<std::size_t>(expected_source_count),
                                      source_info{storage_type::raw});
  std::size_t next_source = 0;
  std::for_each(input.begin(), input.end(), [&](column_view const& column) {
    if (column.nullable()) { ++next_source; }
    auto const data_source = next_source++;
    if (column.num_children() == 0) {
      host_infos[data_source].storage = storage_for(column.type().id());
    } else if (column.type().id() == type_id::STRING) {
      // The offsets child directly follows the characters, as `setup_source_buf_info` lists them.
      auto const offsets_source = data_source + 1;
      host_infos[data_source] =
        source_info{storage_type::string_chars, static_cast<size_type>(offsets_source)};
      host_infos[offsets_source].storage =
        storage_for(strings_column_view{column}.offsets().type().id());
    }
    next_source += count_src_bufs(column.child_begin(), column.child_end());
  });
  CUDF_EXPECTS(next_source == host_infos.size(),
               "fused FOR source metadata does not match contiguous-split buffer order");
  return host_infos;
}

/**
 * @brief Converts metadata-only ordinary packed tables to fused payload wrappers.
 */
std::vector<fused_for_packed_columns> make_unencoded_results(
  std::vector<packed_table>&& packed_tables)
{
  std::vector<fused_for_packed_columns> result;
  result.reserve(packed_tables.size());
  std::transform(
    std::make_move_iterator(packed_tables.begin()),
    std::make_move_iterator(packed_tables.end()),
    std::back_inserter(result),
    [](packed_table&& table) {
      auto const logical_size = table.data.gpu_data->size();
      return fused_for_packed_columns{
        std::move(table.data.metadata), std::move(table.data.gpu_data), 0, logical_size};
    });
  return result;
}

struct segment_counts {
  std::vector<std::size_t> per_partition;
  std::size_t total;
};

/**
 * @brief Returns the number of tiles of a destination buffer and the logical bytes each covers.
 *
 * A buffer without bytes (such as a strings or struct parent) still takes one empty tile, so that
 * it receives one segment.
 */
CUDF_HOST_DEVICE cuda::std::pair<std::size_t, std::size_t> tiles_of(dst_buf_info const& buf,
                                                                    std::size_t tile_bytes)
{
  auto const bytes = buf.num_elements * static_cast<std::size_t>(buf.element_size);
  if (bytes == 0) { return {1, 0}; }
  return {cudf::detail::div_rounding_up_safe(bytes, tile_bytes), tile_bytes};
}

/**
 * @brief Creates one copy batch per fused FOR tile.
 *
 * Unlike `compute_batches`, which uses 1MB batches, each batch here covers at most `tile_bytes`
 * of one destination buffer, so that it becomes exactly one segment. Matches `count_segments`.
 */
std::unique_ptr<chunk_iteration_state> compute_tile_batches(int num_bufs,
                                                            dst_buf_info* const d_dst_buf_info,
                                                            std::size_t const* const h_buf_sizes,
                                                            std::size_t num_partitions,
                                                            std::size_t tile_bytes,
                                                            cuda::stream_ref stream,
                                                            rmm::device_async_resource_ref temp_mr)
{
  cuda::device_buffer<cuda::std::pair<std::size_t, std::size_t>> batches(
    stream, temp_mr, num_bufs, cuda::no_init);
  thrust::transform(
    rmm::exec_policy_nosync(stream, temp_mr),
    d_dst_buf_info,
    d_dst_buf_info + num_bufs,
    batches.begin(),
    cuda::proclaim_return_type<cuda::std::pair<std::size_t, std::size_t>>(
      [tile_bytes] __device__(dst_buf_info const& buf) { return tiles_of(buf, tile_bytes); }));

  return chunk_iteration_state::create(
    batches, num_bufs, d_dst_buf_info, h_buf_sizes, num_partitions, 0, stream, temp_mr);
}

/**
 * @brief Counts the tile descriptors produced for every partition.
 */
segment_counts count_segments(host_span<dst_buf_info const> destinations,
                              std::size_t num_partitions,
                              std::size_t num_source_buffers,
                              std::size_t tile_bytes)
{
  segment_counts result{std::vector<std::size_t>(num_partitions), 0};
  for (std::size_t partition = 0; partition < num_partitions; ++partition) {
    for (std::size_t source = 0; source < num_source_buffers; ++source) {
      auto const count =
        tiles_of(destinations[partition * num_source_buffers + source], tile_bytes).first;
      CUDF_EXPECTS(
        count <= std::numeric_limits<std::size_t>::max() - result.per_partition[partition],
        "fused FOR segment count overflow");
      result.per_partition[partition] += count;
    }
    CUDF_EXPECTS(
      result.per_partition[partition] <= std::numeric_limits<std::size_t>::max() - result.total,
      "fused FOR total segment count overflow");
    result.total += result.per_partition[partition];
  }
  return result;
}

struct wire_storage {
  std::vector<rmm::device_buffer> buffers;
  std::vector<std::uint64_t> initial_offsets;
};

/**
 * @brief Allocates descriptor and payload capacity for every wire partition.
 *
 * An encoded tile never exceeds its logical byte count. The only additional
 * capacity required beyond the logical allocation is descriptor storage and
 * at most `max_segment_padding` alignment bytes per segment.
 */
wire_storage allocate_wire_storage(std::vector<std::size_t> const& counts,
                                   std::size_t const* logical_sizes,
                                   cuda::stream_ref stream,
                                   rmm::device_async_resource_ref mr)
{
  wire_storage result;
  result.buffers.reserve(counts.size());
  result.initial_offsets.reserve(counts.size());

  for (std::size_t partition = 0; partition < counts.size(); ++partition) {
    auto const segment_count = counts[partition];
    CUDF_EXPECTS(
      segment_count <= std::numeric_limits<std::size_t>::max() / sizeof(detail::fused_for_segment),
      "fused FOR descriptor size overflow");
    auto const descriptor_size = cudf::detail::round_up_safe(
      segment_count * sizeof(detail::fused_for_segment), fused_for_impl::wire_alignment);
    auto const logical_size = logical_sizes[partition];
    CUDF_EXPECTS(descriptor_size <= std::numeric_limits<std::size_t>::max() - logical_size,
                 "fused FOR wire capacity overflow");
    auto const base_capacity = descriptor_size + logical_size;
    CUDF_EXPECTS(segment_count <= (std::numeric_limits<std::size_t>::max() - base_capacity) /
                                    fused_for_impl::max_segment_padding,
                 "fused FOR wire capacity overflow");

    result.buffers.emplace_back(
      base_capacity + segment_count * fused_for_impl::max_segment_padding, stream, mr);
    result.initial_offsets.push_back(descriptor_size);
  }
  return result;
}

/**
 * @brief Returns the bytes of device memory the segment placement state of `num_tiles` tiles needs.
 */
std::size_t segment_placement_state_bytes(size_type num_tiles)
{
  std::size_t bytes = 0;
  CUDF_CUDA_TRY(fused_for_impl::segment_placement_state::AllocationSize(num_tiles, bytes));
  return bytes;
}

/**
 * @brief Builds the segment placement state of `num_tiles` tiles in `storage` and initializes it on
 * `stream`.
 */
fused_for_impl::segment_placement_state make_segment_placement_state(size_type num_tiles,
                                                                     void* storage,
                                                                     std::size_t storage_bytes,
                                                                     cuda::stream_ref stream)
{
  fused_for_impl::segment_placement_state state;
  CUDF_CUDA_TRY(state.Init(num_tiles, storage, storage_bytes));
  if (num_tiles > 0) {
    constexpr int threads_per_block = 256;
    fused_for_impl::initialize_segment_placement<<<cuda::ceil_div(num_tiles, threads_per_block),
                                                   threads_per_block,
                                                   0,
                                                   stream.get()>>>(state, num_tiles);
    CUDF_CUDA_TRY(cudaGetLastError());
  }
  return state;
}

/**
 * @brief Device memory behind the segment placement of one pack kernel launch.
 */
struct segment_placement_storage {
  rmm::device_buffer scan_state;                ///< Storage of the placement scan state
  rmm::device_uvector<std::uint64_t> bases;     ///< Wire offset of each partition's first segment
  fused_for_impl::segment_placement placement;  ///< Kernel argument that refers to both
};

/**
 * @brief Allocates and initializes the state with which `num_tiles` tiles place their segments.
 *
 * @param num_tiles Tiles (blocks) of the pack kernel launch
 * @param segment_bases Wire offset of each partition's first segment
 * @param wire_sizes Per-partition wire sizes, starting at `segment_bases`, that the tiles grow
 */
segment_placement_storage make_segment_placement(size_type num_tiles,
                                                 std::vector<std::uint64_t> const& segment_bases,
                                                 rmm::device_uvector<std::uint64_t>& wire_sizes,
                                                 cuda::stream_ref stream,
                                                 rmm::device_async_resource_ref temp_mr)
{
  segment_placement_storage result{
    rmm::device_buffer(segment_placement_state_bytes(num_tiles), stream, temp_mr),
    detail::make_device_uvector_async(segment_bases, stream, temp_mr),
    {}};
  result.placement = fused_for_impl::segment_placement{
    make_segment_placement_state(
      num_tiles, result.scan_state.data(), result.scan_state.size(), stream),
    result.bases.data(),
    wire_sizes.data()};
  return result;
}

/**
 * @brief Device memory read and written by the fused copy kernel.
 */
struct pack_arguments {
  std::uint8_t const** src_bufs;    ///< Source buffer of each source buffer index
  std::uint8_t** dst_bufs;          ///< Wire buffer of each partition
  source_info const* source_infos;  ///< Fused metadata of each source buffer
  dst_buf_info const* buffers;      ///< Destination buffers, in partition and source buffer order
  dst_buf_info* tiles;              ///< One copy batch per tile, in partition and buffer order
  size_type const* batch_offsets;   ///< Index of the first tile of each destination buffer
  size_type num_source_buffers;     ///< Number of source buffers of one partition
  fused_for_impl::segment_placement placement;  ///< State with which tiles place their segments
};

/**
 * @brief Launches the fused copy kernel for one physical layout.
 */
template <bool bitpacked>
void launch_pack_kernel(size_type num_tiles,
                        std::size_t tile_bytes,
                        pack_arguments const& arguments,
                        cuda::stream_ref stream)
{
  auto index_to_buffer = [destinations = arguments.dst_bufs, infos = arguments.tiles] __device__(
                           unsigned int index) { return destinations[infos[index].dst_buf_index]; };
  fused_for_impl::copy_partitions_fused_for<fused_for_impl::threads_per_block, bitpacked>
    <<<num_tiles, fused_for_impl::threads_per_block, tile_bytes, stream.get()>>>(
      index_to_buffer,
      arguments.src_bufs,
      arguments.source_infos,
      arguments.buffers,
      arguments.tiles,
      arguments.batch_offsets,
      arguments.num_source_buffers,
      arguments.placement);
}

/**
 * @brief Dispatches the requested physical layout and checks the kernel launch.
 */
void launch_pack(fused_for_layout layout,
                 size_type num_tiles,
                 std::size_t tile_bytes,
                 pack_arguments const& arguments,
                 cuda::stream_ref stream)
{
  switch (layout) {
    case fused_for_layout::byte_aligned:
      launch_pack_kernel<false>(num_tiles, tile_bytes, arguments, stream);
      break;
    case fused_for_layout::bitpacked:
      launch_pack_kernel<true>(num_tiles, tile_bytes, arguments, stream);
      break;
    default: CUDF_FAIL("Unsupported fused FOR physical layout");
  }
  CUDF_CUDA_TRY(cudaGetLastError());
}

/**
 * @brief Reduces per-tile validity counts back to destination-buffer counts.
 */
void reduce_valid_counts(chunk_iteration_state const& batches,
                         size_type num_batches,
                         std::size_t num_buffers,
                         packed_partition_buf_size_and_dst_buf_info& partition_info,
                         cuda::stream_ref stream,
                         rmm::device_async_resource_ref mr)
{
  auto const keys = cudf::detail::make_counting_transform_iterator(
    0, out_to_in_index_function{batches.d_batch_offsets.begin(), static_cast<int>(num_buffers)});
  auto values = cuda::transform_iterator(
    batches.d_batched_dst_buf_info.begin(),
    cuda::proclaim_return_type<size_type>(
      [] __device__(dst_buf_info const& info) { return info.valid_count; }));
  thrust::reduce_by_key(
    rmm::exec_policy_nosync(stream, mr),
    keys,
    keys + num_batches,
    values,
    cuda::make_discard_iterator(),
    cuda::make_tabulate_output_iterator(set_valid_count_fn{partition_info.d_dst_buf_info.data()}));
}

/**
 * @brief Constructs the payload of one partition.
 *
 * @param input The packed table
 * @param buffers The partition's destination buffers, in source buffer order, with valid counts
 * @param wire_buffer The wire buffer the kernel wrote
 * @param wire_size Bytes the kernel wrote to `wire_buffer`
 * @param segment_count Number of segment descriptors at the start of `wire_buffer`
 * @param logical_size Size of the reconstructed packed allocation
 * @param stream CUDA stream used for device memory operations
 * @return The payload
 */
fused_for_packed_columns make_packed_result(table_view const& input,
                                            dst_buf_info const* buffers,
                                            rmm::device_buffer&& wire_buffer,
                                            std::size_t wire_size,
                                            std::size_t segment_count,
                                            std::size_t logical_size,
                                            cuda::stream_ref stream)
{
  detail::metadata_builder builder{input.num_columns(), std::nullopt};
  populate_metadata(input.begin(), input.end(), buffers, builder);

  CUDF_EXPECTS(wire_size <= wire_buffer.size(), "fused FOR wire output exceeded its allocation");
  wire_buffer.resize(wire_size, stream);
  return fused_for_packed_columns{std::make_unique<std::vector<std::uint8_t>>(builder.build()),
                                  std::make_unique<rmm::device_buffer>(std::move(wire_buffer)),
                                  segment_count,
                                  logical_size};
}

/**
 * @brief Copies final sizes to the host and constructs the packed results.
 */
std::vector<fused_for_packed_columns> finish_results(
  table_view const& input,
  packed_partition_buf_size_and_dst_buf_info& partition_info,
  std::vector<std::size_t> const& segment_counts,
  wire_storage&& storage,
  rmm::device_uvector<std::uint64_t> const& wire_offsets,
  cuda::stream_ref stream)
{
  auto const num_partitions = segment_counts.size();
  auto host_wire_offsets    = detail::make_host_vector<std::uint64_t>(num_partitions, stream);
  detail::cuda_memcpy_async<dst_buf_info>(
    partition_info.h_dst_buf_info, partition_info.d_dst_buf_info, stream);
  detail::cuda_memcpy_async<std::uint64_t>(host_wire_offsets, wire_offsets, stream);
  cudf::detail::sync_stream(stream);

  auto const buffers_per_partition = partition_info.h_dst_buf_info.size() / num_partitions;
  std::vector<fused_for_packed_columns> result;
  result.reserve(num_partitions);
  for (std::size_t partition = 0; partition < num_partitions; ++partition) {
    result.push_back(
      make_packed_result(input,
                         partition_info.h_dst_buf_info.data() + partition * buffers_per_partition,
                         std::move(storage.buffers[partition]),
                         host_wire_offsets[partition],
                         segment_counts[partition],
                         partition_info.h_buf_sizes[partition],
                         stream));
  }
  return result;
}

/**
 * @brief Returns the destination buffers of `input` packed as one partition, in source buffer
 * order and with their offsets in the packed allocation.
 *
 * A buffer that neither holds nor follows offsets copies its own column's rows, which the host
 * knows. Strings and lists need their offsets from the device, so a table with them is planned by
 * `compute_num_bufs_and_splits`.
 *
 * @param input The table to pack
 * @param sources The source buffers of `input`, as listed by `setup_source_buf_info`
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param temp_mr Memory resource for temporaries
 * @return One destination buffer per source buffer
 */
std::vector<dst_buf_info> single_partition_buffers(table_view const& input,
                                                   std::span<src_buf_info const> sources,
                                                   cuda::stream_ref stream,
                                                   rmm::device_async_resource_ref temp_mr)
{
  auto const needs_device_offsets = std::ranges::any_of(sources, [](src_buf_info const& source) {
    return source.is_offsets || source.parent_offsets_index >= 0;
  });
  if (needs_device_offsets) {
    auto const buffers = std::get<2>(compute_num_bufs_and_splits(input, {}, stream, temp_mr));
    return {buffers->h_dst_buf_info.begin(), buffers->h_dst_buf_info.end()};
  }

  std::vector<dst_buf_info> result;
  result.reserve(sources.size());
  std::size_t offset = 0;
  for (std::size_t index = 0; index < sources.size(); ++index) {
    auto const& source       = sources[index];
    auto const [first, last] = root_rows(source, source.column_offset, 0, input.num_rows());
    result.push_back(make_dst_buf_info(source, first, last, 0, static_cast<int>(index), 0));
    result.back().dst_offset = offset;
    offset += result.back().buf_size;
  }
  return result;
}

/**
 * @brief Cuts the destination buffers of one partition into tiles on the device, as
 * `chunk_iteration_state::create` cuts destination buffers into copy batches.
 *
 * @param buffers Destination buffer of each source buffer, in device memory
 * @param num_buffers Number of destination buffers
 * @param batch_offsets Index of the first tile of each buffer, and the tile count, in device memory
 * @param num_tiles Number of tiles
 * @param tile_bytes Logical bytes of each tile
 * @param tiles Device output, one copy batch per tile
 * @param stream CUDA stream used for the kernel
 * @param temp_mr Memory resource for the execution policy
 */
void cut_tiles(dst_buf_info const* buffers,
               int num_buffers,
               size_type const* batch_offsets,
               size_type num_tiles,
               std::size_t tile_bytes,
               dst_buf_info* tiles,
               cuda::stream_ref stream,
               rmm::device_async_resource_ref temp_mr)
{
  thrust::for_each(
    rmm::exec_policy_nosync(stream, temp_mr),
    cuda::counting_iterator<size_type>{0},
    cuda::counting_iterator<size_type>{num_tiles},
    [buffers,
     batch_offsets,
     tiles,
     tile_bytes,
     out_to_in_index =
       out_to_in_index_function{batch_offsets, num_buffers}] __device__(size_type tile) {
      auto const buffer_index = out_to_in_index(tile);
      auto const& buffer      = buffers[buffer_index];
      tiles[tile]             = make_batch_dst_buf_info(
        buffer, tile - batch_offsets[buffer_index], tiles_of(buffer, tile_bytes).second);
    });
}

/**
 * @brief The device memory of a single-partition pack, built on the host and uploaded with one
 * copy.
 *
 * As in main's packed blocks of memory, every section starts at a multiple of `split_align`. The
 * host block is pinned, so the upload and the read back of the wire size do not stage through
 * pageable memory. Only per-buffer information is uploaded; the tiles are cut on the device, as
 * `chunk_iteration_state::create` cuts copy batches, so the upload does not grow with the tile
 * count.
 */
class single_partition_plan {
 public:
  /**
   * @brief Uploads the kernel arguments of one partition and cuts its tiles on the device.
   *
   * @param buffers Destination buffer of each source buffer
   * @param batch_offsets Index of the first tile of each source buffer, and the tile count
   * @param tile_bytes Logical bytes of each tile
   * @param source_infos Fused metadata of each source buffer
   * @param src_bufs Base pointer of each source buffer
   * @param wire_buffer The partition's wire buffer
   * @param descriptor_bytes Bytes reserved for segment descriptors at the start of `wire_buffer`
   * @param stream CUDA stream used for the upload and the scan state initialization
   * @param temp_mr Memory resource for the device copy of the plan
   */
  single_partition_plan(std::span<dst_buf_info const> buffers,
                        std::span<size_type const> batch_offsets,
                        std::size_t tile_bytes,
                        std::span<source_info const> source_infos,
                        std::span<std::uint8_t const* const> src_bufs,
                        std::uint8_t* wire_buffer,
                        std::uint64_t descriptor_bytes,
                        cuda::stream_ref stream,
                        rmm::device_async_resource_ref temp_mr)
    : buffers_offset{reserve<dst_buf_info>(buffers.size())},
      src_bufs_offset{reserve<std::uint8_t const*>(src_bufs.size())},
      dst_bufs_offset{reserve<std::uint8_t*>(1)},
      wire_offset_offset{reserve<std::uint64_t>(1)},
      segment_base_offset{reserve<std::uint64_t>(1)},
      batch_offsets_offset{reserve<size_type>(batch_offsets.size())},
      source_infos_offset{reserve<source_info>(source_infos.size())},
      upload_size{size},
      num_tiles{batch_offsets.back()},
      tiles_offset{reserve<dst_buf_info>(static_cast<std::size_t>(num_tiles))},
      scan_state_offset{reserve<std::byte>(segment_placement_state_bytes(num_tiles))},
      num_source_buffers{static_cast<size_type>(source_infos.size())},
      host{detail::make_pinned_vector_async<std::uint8_t>(upload_size, stream)},
      device{stream, temp_mr, size, cuda::no_init}
  {
    write_section(buffers_offset, buffers);
    write_section(src_bufs_offset, src_bufs);
    write_section(dst_bufs_offset, std::span{&wire_buffer, 1});
    write_section(wire_offset_offset, std::span{&descriptor_bytes, 1});
    write_section(segment_base_offset, std::span{&descriptor_bytes, 1});
    write_section(batch_offsets_offset, batch_offsets);
    write_section(source_infos_offset, source_infos);
    detail::cuda_memcpy_async<std::uint8_t>(
      device_span<std::uint8_t>{device_data(), upload_size}, host, stream);

    // The tiles and the scan state follow the uploaded sections and are built on the device.
    cut_tiles(device_section<dst_buf_info>(buffers_offset),
              static_cast<int>(buffers.size()),
              device_section<size_type>(batch_offsets_offset),
              num_tiles,
              tile_bytes,
              device_section<dst_buf_info>(tiles_offset),
              stream,
              temp_mr);
    scan_state = make_segment_placement_state(
      num_tiles, device_data() + scan_state_offset, size - scan_state_offset, stream);
  }

  /**
   * @brief Returns the kernel arguments, which point into the uploaded plan.
   */
  [[nodiscard]] pack_arguments arguments()
  {
    return pack_arguments{
      device_section<std::uint8_t const*>(src_bufs_offset),
      device_section<std::uint8_t*>(dst_bufs_offset),
      device_section<source_info>(source_infos_offset),
      device_section<dst_buf_info>(buffers_offset),
      device_section<dst_buf_info>(tiles_offset),
      device_section<size_type>(batch_offsets_offset),
      num_source_buffers,
      fused_for_impl::segment_placement{scan_state,
                                        device_section<std::uint64_t>(segment_base_offset),
                                        device_section<std::uint64_t>(wire_offset_offset)}};
  }

  /**
   * @brief Waits for the work on `stream` and returns the bytes the kernel wrote to the wire
   * buffer.
   */
  [[nodiscard]] std::uint64_t wire_size(cuda::stream_ref stream)
  {
    auto const wire_offset =
      host_span<std::uint64_t>{reinterpret_cast<std::uint64_t*>(host.data() + wire_offset_offset),
                               1,
                               host.get_allocator().is_device_accessible()};
    detail::cuda_memcpy<std::uint64_t>(
      wire_offset,
      device_span<std::uint64_t const>{device_section<std::uint64_t>(wire_offset_offset), 1},
      stream);
    return wire_offset[0];
  }

 private:
  /// Reserves an aligned section for `count` values of `T` and returns its byte offset
  template <typename T>
  std::size_t reserve(std::size_t count)
  {
    auto const offset = size;
    size += cudf::detail::round_up_safe(count * sizeof(T), split_align);
    return offset;
  }

  template <typename T>
  void write_section(std::size_t offset, std::span<T> values)
  {
    std::memcpy(host.data() + offset, values.data(), values.size_bytes());
  }

  [[nodiscard]] std::uint8_t* device_data()
  {
    return reinterpret_cast<std::uint8_t*>(device.data());
  }

  template <typename T>
  [[nodiscard]] T* device_section(std::size_t offset)
  {
    return reinterpret_cast<T*>(device_data() + offset);
  }

  std::size_t size{0};
  std::size_t const buffers_offset;
  std::size_t const src_bufs_offset;
  std::size_t const dst_bufs_offset;
  std::size_t const wire_offset_offset;
  std::size_t const segment_base_offset;
  std::size_t const batch_offsets_offset;
  std::size_t const source_infos_offset;
  std::size_t const upload_size;  // Bytes of the sections built on the host
  size_type const num_tiles;
  std::size_t const tiles_offset;
  std::size_t const scan_state_offset;
  size_type const num_source_buffers;
  fused_for_impl::segment_placement_state scan_state;
  detail::host_vector<std::uint8_t> host;
  cuda::device_buffer<std::byte> device;
};

/**
 * @brief Packs `input` as one partition.
 *
 * The partition is planned on the host, so the pack needs one upload, the segment placement
 * initialization, one pack kernel, and one read back of the wire size, instead of the split
 * planning's device passes and read backs.
 *
 * @param input The table to pack, with at least one row and one column
 * @param stream CUDA stream used for all work
 * @param mr Device memory resources for the returned wire buffer and temporaries
 * @param options Tile size and physical layout
 * @return The payload
 */
fused_for_packed_columns pack_single_partition(table_view const& input,
                                               cuda::stream_ref stream,
                                               cudf::memory_resources mr,
                                               fused_for_options const& options)
{
  auto const temp_mr      = mr.get_temporary_mr();
  auto const num_src_bufs = count_src_bufs(input.begin(), input.end());
  std::vector<src_buf_info> sources(num_src_bufs);
  setup_source_buf_info(input.begin(), input.end(), sources.data(), sources.data(), stream);
  auto buffers            = single_partition_buffers(input, sources, stream, temp_mr);
  auto const logical_size = buffers.back().dst_offset + buffers.back().buf_size;

  // Tiles are cut from the buffers before their valid counts are resolved: a buffer's valid count
  // flags it as validity for the copy.
  auto const num_tiles = count_segments(buffers, 1, buffers.size(), options.tile_bytes).total;
  CUDF_EXPECTS(num_tiles <= static_cast<std::size_t>(std::numeric_limits<size_type>::max()),
               "fused FOR tile count overflow");
  std::vector<size_type> batch_offsets{0};
  batch_offsets.reserve(buffers.size() + 1);
  for (auto const& buffer : buffers) {
    batch_offsets.push_back(batch_offsets.back() +
                            static_cast<size_type>(tiles_of(buffer, options.tile_bytes).first));
  }

  std::vector<std::uint8_t const*> src_bufs(num_src_bufs);
  setup_src_buf_data(input.begin(), input.end(), src_bufs.data());
  auto storage = allocate_wire_storage(
    std::vector<std::size_t>{num_tiles}, &logical_size, stream, mr.get_output_mr());
  auto plan = single_partition_plan(buffers,
                                    batch_offsets,
                                    options.tile_bytes,
                                    make_source_infos(input, num_src_bufs),
                                    src_bufs,
                                    static_cast<std::uint8_t*>(storage.buffers.front().data()),
                                    storage.initial_offsets.front(),
                                    stream,
                                    temp_mr);
  launch_pack(options.layout,
              static_cast<size_type>(num_tiles),
              options.tile_bytes,
              plan.arguments(),
              stream);

  // Null counts are resolved while the kernel runs. Only children of sliced parents are recounted
  // on the device.
  resolve_valid_counts(input, buffers, stream, temp_mr);
  auto const wire_size = plan.wire_size(stream);
  return make_packed_result(input,
                            buffers.data(),
                            std::move(storage.buffers.front()),
                            wire_size,
                            num_tiles,
                            logical_size,
                            stream);
}

}  // namespace fused_for

std::vector<fused_for_packed_columns> contiguous_split_fused_for(table_view const& input,
                                                                 std::span<size_type const> splits,
                                                                 cuda::stream_ref stream,
                                                                 cudf::memory_resources mr,
                                                                 fused_for_options const& options)
{
  CUDF_FUNC_RANGE();

  CUDF_EXPECTS(options.tile_bytes >= fused_for_impl::minimum_tile_bytes &&
                 options.tile_bytes <= fused_for_impl::maximum_tile_bytes &&
                 std::has_single_bit(options.tile_bytes),
               "Fused FOR tile size must be a supported power of two");

  if (check_inputs(input, splits)) {
    return fused_for::make_unencoded_results(
      cudf::detail::contiguous_split(input, splits, stream, mr));
  }
  if (splits.empty()) {
    std::vector<fused_for_packed_columns> result;
    result.push_back(fused_for::pack_single_partition(input, stream, mr, options));
    return result;
  }

  auto const num_partitions = splits.size() + 1;
  auto const temp_mr        = mr.get_temporary_mr();
  size_type num_src_bufs;
  std::size_t num_bufs;
  std::unique_ptr<packed_partition_buf_size_and_dst_buf_info> partition_info;
  std::tie(num_src_bufs, num_bufs, partition_info) =
    compute_num_bufs_and_splits(input, splits, stream, temp_mr);

  auto batches = fused_for::compute_tile_batches(static_cast<int>(num_bufs),
                                                 partition_info->d_dst_buf_info.data(),
                                                 partition_info->h_buf_sizes,
                                                 num_partitions,
                                                 options.tile_bytes,
                                                 stream,
                                                 temp_mr);
  auto const [starting_batch, num_batches] = batches->get_current_starting_index_and_buff_count();
  CUDF_EXPECTS(starting_batch == 0, "fused FOR packing must use one iteration");

  auto const num_source_buffers = static_cast<std::size_t>(num_src_bufs);
  auto const counts             = fused_for::count_segments(
    partition_info->h_dst_buf_info, num_partitions, num_source_buffers, options.tile_bytes);
  CUDF_EXPECTS(counts.total == static_cast<std::size_t>(num_batches),
               "fused FOR host and device segment counts disagree");

  auto source_infos = detail::make_device_uvector_async(
    fused_for::make_source_infos(input, num_src_bufs), stream, temp_mr);
  auto storage = fused_for::allocate_wire_storage(
    counts.per_partition, partition_info->h_buf_sizes, stream, mr.get_output_mr());
  auto pointers = setup_src_and_dst_pointers(
    input, num_partitions, num_src_bufs, storage.buffers, stream, temp_mr);
  auto wire_offsets = detail::make_device_uvector_async(storage.initial_offsets, stream, temp_mr);
  auto placement    = fused_for::make_segment_placement(
    num_batches, storage.initial_offsets, wire_offsets, stream, temp_mr);

  fused_for::launch_pack(options.layout,
                         num_batches,
                         options.tile_bytes,
                         fused_for::pack_arguments{pointers->d_src_bufs,
                                                   pointers->d_dst_bufs,
                                                   source_infos.data(),
                                                   partition_info->d_dst_buf_info.data(),
                                                   batches->d_batched_dst_buf_info.data(),
                                                   batches->d_batch_offsets.data(),
                                                   num_src_bufs,
                                                   placement.placement},
                         stream);
  fused_for::reduce_valid_counts(*batches, num_batches, num_bufs, *partition_info, stream, temp_mr);

  return fused_for::finish_results(
    input, *partition_info, counts.per_partition, std::move(storage), wire_offsets, stream);
}

fused_for_packed_columns pack_fused_for(table_view const& input,
                                        cuda::stream_ref stream,
                                        cudf::memory_resources mr,
                                        fused_for_options const& options)
{
  auto result = contiguous_split_fused_for(input, {}, stream, mr, options);
  if (result.empty()) {
    return fused_for_packed_columns{
      std::make_unique<std::vector<std::uint8_t>>(),
      std::make_unique<rmm::device_buffer>(0, stream, mr.get_output_mr()),
      {},
      0};
  }
  return std::move(result.front());
}

packed_columns decode_fused_for(fused_for_packed_columns&& input,
                                cuda::stream_ref stream,
                                cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  CUDF_EXPECTS(input.metadata != nullptr, "fused FOR metadata is null");
  CUDF_EXPECTS(input.wire_data != nullptr, "fused FOR wire buffer is null");

  auto const wire_size = input.wire_data->size();
  CUDF_EXPECTS(
    input.segment_count <= std::numeric_limits<std::size_t>::max() / sizeof(fused_for_segment),
    "fused FOR descriptor size overflow");
  auto const descriptor_size = cudf::detail::round_up_safe(
    input.segment_count * sizeof(fused_for_segment), fused_for_impl::wire_alignment);
  CUDF_EXPECTS(descriptor_size <= wire_size, "fused FOR descriptors exceed the wire buffer");
  CUDF_EXPECTS(input.segment_count != 0 || (input.logical_data_size == 0 && wire_size == 0),
               "non-empty fused FOR output has no segments");

  auto output =
    std::make_unique<rmm::device_buffer>(input.logical_data_size, stream, mr.get_output_mr());

  // The caller guarantees that the wire payload is ready on `stream`. Take
  // ownership so the wire buffer is released on `stream` after the
  // asynchronous decode launched below, not whenever the caller drops `input`.
  auto const wire_data = std::move(input.wire_data);
  wire_data->set_stream(stream);

  if (input.segment_count != 0) {
    auto const* wire = static_cast<std::uint8_t const*>(wire_data->data());
    fused_for_impl::
      decode_segments<<<input.segment_count, fused_for_impl::threads_per_block, 0, stream.get()>>>(
        wire,
        static_cast<std::uint8_t*>(output->data()),
        reinterpret_cast<fused_for_segment const*>(wire),
        wire_size,
        input.logical_data_size);
    CUDF_CUDA_TRY(cudaGetLastError());
  }

  return packed_columns{std::move(input.metadata), std::move(output)};
}

std::vector<packed_table> contiguous_split(cudf::table_view const& input,
                                           std::span<size_type const> splits,
                                           cuda::stream_ref stream,
                                           cudf::memory_resources mr)
{
  // contiguous_split allocates its temporaries from the output resource, as it did before
  // `cudf::memory_resources`; using `mr.get_temporary_mr()` is left to a follow-up.
  auto temp_mr = mr.get_output_mr();
  auto state   = contiguous_split_state(input, splits, stream, mr.get_output_mr(), temp_mr);
  return state.contiguous_split();
}

};  // namespace detail

std::vector<packed_table> contiguous_split(cudf::table_view const& input,
                                           std::span<size_type const> splits,
                                           cuda::stream_ref stream,
                                           cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  return detail::contiguous_split(input, splits, stream, mr);
}

std::vector<packed_table> contiguous_split(cudf::table_view const& input,
                                           std::vector<size_type> const& splits,
                                           cuda::stream_ref stream,
                                           cudf::memory_resources mr)
{
  return cudf::contiguous_split(input, std::span<size_type const>{splits}, stream, mr);
}
std::vector<packed_table> contiguous_split(cudf::table_view const& input,
                                           std::initializer_list<size_type> splits,
                                           cuda::stream_ref stream,
                                           cudf::memory_resources mr)
{
  return cudf::contiguous_split(
    input, std::span<size_type const>{splits.begin(), splits.size()}, stream, mr);
}
chunked_pack::chunked_pack(cudf::table_view const& input,
                           std::size_t user_buffer_size,
                           cuda::stream_ref stream,
                           rmm::device_async_resource_ref temp_mr)
{
  CUDF_EXPECTS(user_buffer_size >= desired_batch_size,
               "The output buffer size must be at least 1MB in size");
  // We pass `std::nullopt` for the first `mr` in `contiguous_split_state` to indicate
  // that it does not allocate any user-bound data for the `chunked_pack` case.
  state = std::make_unique<detail::contiguous_split_state>(
    input, user_buffer_size, stream, std::nullopt, temp_mr);
}

// required for the unique_ptr to work with a incomplete type (contiguous_split_state)
chunked_pack::~chunked_pack() = default;

std::size_t chunked_pack::get_total_contiguous_size() const
{
  return state->get_total_contiguous_size();
}

bool chunked_pack::has_next() const { return state->has_next(); }

std::size_t chunked_pack::next(cudf::device_span<uint8_t> const& user_buffer)
{
  return state->contiguous_split_chunk(user_buffer);
}

std::unique_ptr<std::vector<uint8_t>> chunked_pack::build_metadata() const
{
  return state->build_packed_column_metadata();
}

std::unique_ptr<chunked_pack> chunked_pack::create(cudf::table_view const& input,
                                                   std::size_t user_buffer_size,
                                                   cuda::stream_ref stream,
                                                   rmm::device_async_resource_ref temp_mr)
{
  return std::make_unique<chunked_pack>(input, user_buffer_size, stream, temp_mr);
}

std::size_t packed_size(cudf::table_view const& input,
                        cuda::stream_ref stream,
                        rmm::device_async_resource_ref temp_mr)
{
  // Handle empty table cases
  if (input.num_columns() == 0 || input.num_rows() == 0) { return 0; }

  auto result = compute_num_bufs_and_splits(input, {}, stream, temp_mr);
  auto const& partition_buf_size_and_dst_buf_info = std::get<2>(result);

  // Return the total size for the single partition
  return partition_buf_size_and_dst_buf_info->h_buf_sizes[0];
}

namespace experimental {

namespace {

using io::detail::codec_exec_result;
using io::detail::codec_status;

[[nodiscard]] bool is_concrete_codec(pack_compression compression)
{
  return compression == pack_compression::none || compression == pack_compression::cascaded ||
         compression == pack_compression::zstd || compression == pack_compression::snappy ||
         compression == pack_compression::cascaded_symmetric;
}

[[nodiscard]] bool is_cascaded(pack_compression compression)
{
  return compression == pack_compression::cascaded ||
         compression == pack_compression::cascaded_symmetric;
}

[[nodiscard]] io::detail::nvcomp::cascaded_mode cascaded_mode_of(pack_compression compression)
{
  using io::detail::nvcomp::cascaded_mode;
  return compression == pack_compression::cascaded_symmetric ? cascaded_mode::SYMMETRIC
                                                             : cascaded_mode::ASYMMETRIC;
}

[[nodiscard]] io::compression_type to_io_compression(pack_compression compression)
{
  switch (compression) {
    case pack_compression::zstd: return io::compression_type::ZSTD;
    case pack_compression::snappy: return io::compression_type::SNAPPY;
    default: CUDF_FAIL("Codec is not provided by the cuIO codec API");
  }
}

// The integral type nvCOMP Cascaded interprets a buffer as.
[[nodiscard]] type_id cascaded_type(type_id type, bool is_validity)
{
  if (is_validity) { return type_id::UINT32; }
  switch (type) {
    case type_id::INT8:
    case type_id::UINT8:
    case type_id::INT16:
    case type_id::UINT16:
    case type_id::INT32:
    case type_id::UINT32:
    case type_id::INT64:
    case type_id::UINT64: return type;
    case type_id::TIMESTAMP_DAYS:
    case type_id::DURATION_DAYS:
    case type_id::DECIMAL32: return type_id::INT32;
    case type_id::FLOAT32: return type_id::UINT32;
    case type_id::TIMESTAMP_SECONDS:
    case type_id::TIMESTAMP_MILLISECONDS:
    case type_id::TIMESTAMP_MICROSECONDS:
    case type_id::TIMESTAMP_NANOSECONDS:
    case type_id::DURATION_SECONDS:
    case type_id::DURATION_MILLISECONDS:
    case type_id::DURATION_MICROSECONDS:
    case type_id::DURATION_NANOSECONDS:
    case type_id::DECIMAL64: return type_id::INT64;
    case type_id::FLOAT64: return type_id::UINT64;
    // Byte data, and types nvCOMP Cascaded cannot represent natively (128-bit values and
    // padding-only structural buffers), use lossless byte-wise compression.
    default: return type_id::UINT8;
  }
}

[[nodiscard]] cudaMemoryType memory_type(void const* ptr)
{
  cudaPointerAttributes attributes{};
  CUDF_CUDA_TRY(cudaPointerGetAttributes(&attributes, ptr));
  return attributes.type;
}

/// Runs `work`, synchronizing `stream` before an exception frees host data its copies still read.
template <std::invocable Work>
decltype(auto) sync_on_throw(cuda::stream_ref stream, Work&& work)
{
  try {
    return work();
  } catch (...) {
    // The pending exception takes precedence over a synchronization error.
    std::ignore = cudaStreamSynchronize(stream.get());
    throw;
  }
}

/**
 * @brief A contiguous range of blocks processed by a single batched codec call.
 *
 * Zstd and Snappy go through the cuIO codec API and Cascaded through the nvCOMP adapter. Cascaded
 * compresses all blocks of a call as one value type, so each Cascaded value type is its own batch.
 */
struct block_batch {
  pack_compression codec;
  type_id cascaded_type;
  std::size_t block_begin     = 0;
  std::size_t block_end       = 0;
  std::size_t max_block_bytes = 0;
  std::size_t total_bytes     = 0;
};

[[nodiscard]] std::size_t max_allowed_block_bytes(pack_compression codec)
{
  if (is_cascaded(codec)) { return io::detail::nvcomp::cascaded_compress_max_allowed_chunk_size(); }
  return io::detail::compress_max_allowed_chunk_size(to_io_compression(codec))
    .value_or(std::numeric_limits<std::size_t>::max());
}

[[nodiscard]] std::size_t block_alignment(pack_compression codec)
{
  if (is_cascaded(codec)) { return io::detail::nvcomp::cascaded_compress_required_alignment(); }
  return std::max(sizeof(uint64_t),
                  io::detail::compress_required_chunk_alignment(to_io_compression(codec)));
}

[[nodiscard]] std::size_t max_compressed_block_bytes(block_batch const& batch)
{
  if (is_cascaded(batch.codec)) {
    return io::detail::nvcomp::cascaded_compress_max_output_chunk_size(
      {batch.cascaded_type, cascaded_mode_of(batch.codec)}, batch.max_block_bytes);
  }
  return io::detail::max_compressed_size(to_io_compression(batch.codec), batch.max_block_bytes);
}

void copy_blocks(device_span<device_span<uint8_t const> const> inputs,
                 device_span<device_span<uint8_t> const> outputs,
                 cuda::stream_ref stream,
                 cudf::memory_resources mr)
{
  if (inputs.empty()) { return; }
  auto const sources = cuda::make_transform_iterator(
    inputs.begin(),
    cuda::proclaim_return_type<uint8_t const*>(
      [] __device__(device_span<uint8_t const> span) { return span.data(); }));
  auto const destinations = cuda::make_transform_iterator(
    outputs.begin(), cuda::proclaim_return_type<uint8_t*>([] __device__(device_span<uint8_t> span) {
      return span.data();
    }));
  auto const sizes = cuda::make_transform_iterator(
    inputs.begin(),
    cuda::proclaim_return_type<std::size_t>(
      [] __device__(device_span<uint8_t const> span) { return span.size(); }));
  cudf::detail::batched_memcpy_async(sources, destinations, sizes, inputs.size(), stream, mr);
}

/// CUB temporary storage that `batched_memcpy_async` allocates to copy `num_buffers` buffers.
[[nodiscard]] std::size_t batched_copy_temp_bytes(std::size_t num_buffers, cuda::stream_ref stream)
{
  std::size_t temp_bytes = 0;
  CUDF_CUDA_TRY(cub::DeviceMemcpy::Batched(nullptr,
                                           temp_bytes,
                                           static_cast<uint8_t const**>(nullptr),
                                           static_cast<uint8_t**>(nullptr),
                                           static_cast<std::size_t*>(nullptr),
                                           num_buffers,
                                           stream.get()));
  return temp_bytes;
}

struct buffer_copy {
  uint8_t const* source;
  uint8_t* destination;
  std::size_t size;
};

/// Copies every buffer with one kernel, where per-buffer memcpy calls cost microseconds each.
void copy_buffers(host_span<buffer_copy const> copies,
                  cuda::stream_ref stream,
                  cudf::memory_resources mr)
{
  if (copies.empty()) { return; }
  // The upload reads `copies` in stream order, and callers free it once this returns.
  auto const d_copies = cudf::detail::make_device_buffer(copies, stream, mr.get_temporary_mr());
  auto const sources  = cuda::make_transform_iterator(
    d_copies.begin(), cuda::proclaim_return_type<uint8_t const*>([] __device__(buffer_copy copy) {
      return copy.source;
    }));
  auto const destinations = cuda::make_transform_iterator(
    d_copies.begin(), cuda::proclaim_return_type<uint8_t*>([] __device__(buffer_copy copy) {
      return copy.destination;
    }));
  auto const sizes = cuda::make_transform_iterator(
    d_copies.begin(),
    cuda::proclaim_return_type<std::size_t>([] __device__(buffer_copy copy) { return copy.size; }));
  cudf::detail::batched_memcpy_async(sources, destinations, sizes, copies.size(), stream, mr);
}

void compress_batch(block_batch const& batch,
                    device_span<device_span<uint8_t const> const> inputs,
                    device_span<device_span<uint8_t> const> outputs,
                    device_span<codec_exec_result> results,
                    cuda::stream_ref stream,
                    cudf::memory_resources mr)
{
  if (is_cascaded(batch.codec)) {
    return io::detail::nvcomp::batched_cascaded_compress(
      {batch.cascaded_type, cascaded_mode_of(batch.codec)},
      inputs,
      outputs,
      results,
      batch.max_block_bytes,
      stream,
      mr);
  }
  io::detail::compress(to_io_compression(batch.codec), inputs, outputs, results, stream, mr);
}

void decompress_batch(pack_compression codec,
                      device_span<device_span<uint8_t const> const> inputs,
                      device_span<device_span<uint8_t> const> outputs,
                      device_span<codec_exec_result> results,
                      std::size_t max_block_bytes,
                      std::size_t total_bytes,
                      cuda::stream_ref stream,
                      cudf::memory_resources mr)
{
  if (codec == pack_compression::none) { return copy_blocks(inputs, outputs, stream, mr); }
  io::detail::decompress(
    to_io_compression(codec), inputs, outputs, results, max_block_bytes, total_bytes, stream, mr);
}

/// Blocks decompressed together: one codec and, for Cascaded, one value type, because a Cascaded
/// batch cannot mix value types.
struct decompression_task {
  pack_compression codec;
  type_id cascaded_type;
  std::vector<device_span<uint8_t const>> inputs;
  std::vector<device_span<uint8_t>> outputs;
  std::size_t max_block_bytes = 0;
  std::size_t total_bytes     = 0;
};

// A compressed payload starts with one uint64_t per block: the compressed size, or the raw size
// with raw_block_flag set for a block stored uncompressed.
constexpr uint64_t raw_block_flag             = uint64_t{1} << 63;
constexpr std::size_t max_raw_block_bytes     = 1024 * 1024;
constexpr std::size_t compression_block_bytes = 64 * 1024;
// Smaller regions stay uncompressed under `automatic`.
constexpr std::size_t automatic_min_region_bytes = 4 * 1024;
// `automatic` stores a block raw unless compressing it saves at least this many bytes.
constexpr std::size_t automatic_min_savings_bytes = 256;
// Block descriptors, results and sort storage that codec calls allocate beyond the codec's
// reported scratch, per block and once per call.
constexpr std::size_t codec_scratch_bytes_per_block = 256;
constexpr std::size_t codec_scratch_bytes_per_call  = 64 * 1024;

// Leads with a version, like legacy packed metadata, so the first field identifies the format.
struct compression_metadata_header {
  int32_t version;
  uint32_t num_regions;
  uint64_t num_blocks;
  uint64_t legacy_metadata_bytes;
  uint64_t uncompressed_payload_bytes;
};

struct compression_metadata_entry {
  uint64_t uncompressed_offset;
  uint64_t uncompressed_bytes;
  uint64_t data_bytes;   ///< Size of the leading data stored in blocks; the rest is padding
  uint64_t block_bytes;  ///< Uncompressed size of every block except possibly the last
  uint64_t block_begin;  ///< Index of the region's first block
  uint64_t num_blocks;
  int32_t type;
  uint32_t is_validity;
  int32_t compression;  ///< `none` when every block of the region is stored raw
  uint32_t reserved;
};

// Both are written with memcpy, so padding would copy uninitialized bytes into the metadata.
static_assert(std::has_unique_object_representations_v<compression_metadata_header>);
static_assert(std::has_unique_object_representations_v<compression_metadata_entry>);

// Shares the version sequence of legacy packed metadata and must not collide with it.
constexpr int32_t compression_metadata_version = 3;
static_assert(compression_metadata_version > cudf::detail::packed_metadata_version);

struct prepared_compression_region {
  compression_region_layout layout;
  uint8_t const* source;  ///< Null for a staged region
  pack_compression compression;
  type_id cascaded_type;
  bool allow_uncompressed_fallback;
  std::size_t block_bytes;
  std::size_t num_blocks;
  std::size_t block_begin = 0;
  std::size_t alignment   = sizeof(uint64_t);  ///< Alignment of compressed blocks in the payload
};

struct block_descriptor {
  uint8_t const* input;  ///< Null for a block staged into its window before compression
  std::size_t input_bytes;
  std::size_t output_bytes;  ///< Worst-case output size; equals `input_bytes` for raw blocks
  std::size_t region;
  bool is_raw;
  std::size_t window_offset = 0;  ///< Offset of the slot within its window's staging buffer
  std::size_t staged_offset = 0;  ///< Offset of the staged input within the window

  /// The block's input, given its window's staging buffer.
  [[nodiscard]] __host__ __device__ uint8_t const* input_in(uint8_t const* window) const
  {
    return input != nullptr ? input : window + staged_offset;
  }
};

/// The copy of block `block_index` of a staged region, which is split like the copy batches.
[[nodiscard]] dst_buf_info staging_copy(dst_buf_info const& region_copy,
                                        std::size_t block_index,
                                        std::size_t block_bytes,
                                        std::size_t dst_offset)
{
  auto copy                     = region_copy;
  auto const elements_per_block = block_bytes / copy.element_size;
  auto const rows_per_block     = copy.valid_count > 0
                                    ? elements_per_block * detail::size_in_bits<bitmask_type>()
                                    : elements_per_block;
  copy.num_elements =
    std::min(elements_per_block, region_copy.num_elements - block_index * elements_per_block);
  copy.num_rows          = (block_index + 1) * rows_per_block > region_copy.num_rows
                             ? region_copy.num_rows - block_index * rows_per_block
                             : rows_per_block;
  copy.src_element_index = region_copy.src_element_index + block_index * elements_per_block;
  copy.dst_offset        = dst_offset;
  copy.valid_count       = 0;  // Keeps the copy kernel from counting bits that nothing reads
  return copy;
}

template <typename T>
  requires std::is_trivially_copyable_v<T>
void append_bytes(std::vector<uint8_t>& output, std::span<T const> values)
{
  auto const begin = reinterpret_cast<uint8_t const*>(values.data());
  output.insert(output.end(), begin, begin + values.size_bytes());
}

template <typename T>
  requires std::is_trivially_copyable_v<T>
[[nodiscard]] T read_bytes(std::span<uint8_t const> input, std::size_t offset)
{
  CUDF_EXPECTS(offset <= input.size() && sizeof(T) <= input.size() - offset,
               "Compressed region metadata is truncated");
  T value;
  std::memcpy(&value, input.data() + offset, sizeof(T));
  return value;
}

template <typename T>
[[nodiscard]] std::vector<T> read_array(std::span<uint8_t const> input,
                                        std::size_t offset,
                                        std::size_t count)
{
  CUDF_EXPECTS(offset <= input.size() && count <= (input.size() - offset) / sizeof(T),
               "Compressed region metadata is truncated");
  std::vector<T> values(count);
  std::memcpy(values.data(), input.data() + offset, count * sizeof(T));
  return values;
}

[[nodiscard]] std::size_t compression_metadata_size(std::size_t legacy_bytes,
                                                    std::size_t num_regions,
                                                    std::size_t num_blocks)
{
  return sizeof(compression_metadata_header) + num_regions * sizeof(compression_metadata_entry) +
         num_blocks * sizeof(uint64_t) + legacy_bytes;
}

[[nodiscard]] std::vector<uint8_t> make_compression_metadata(
  std::span<uint8_t const> legacy_metadata,
  std::size_t uncompressed_payload_bytes,
  std::span<compression_metadata_entry const> entries,
  std::span<uint64_t const> block_offsets)
{
  CUDF_EXPECTS(entries.size() <= std::numeric_limits<uint32_t>::max(),
               "Too many compressed regions");
  std::vector<uint8_t> output;
  output.reserve(
    compression_metadata_size(legacy_metadata.size(), entries.size(), block_offsets.size()));
  compression_metadata_header const header{compression_metadata_version,
                                           static_cast<uint32_t>(entries.size()),
                                           block_offsets.size(),
                                           legacy_metadata.size(),
                                           uncompressed_payload_bytes};
  append_bytes(output, std::span{&header, 1});
  append_bytes(output, entries);
  append_bytes(output, block_offsets);
  append_bytes(output, legacy_metadata);
  return output;
}

struct compression_metadata {
  std::size_t uncompressed_payload_bytes;
  std::vector<compression_metadata_entry> entries;
  std::vector<uint64_t> block_offsets;
  std::span<uint8_t const> legacy_metadata;
};

[[nodiscard]] bool has_compression_metadata(std::span<uint8_t const> metadata)
{
  return metadata.size() >= sizeof(int32_t) &&
         read_bytes<int32_t>(metadata, 0) == compression_metadata_version;
}

[[nodiscard]] compression_metadata read_compression_metadata(std::span<uint8_t const> metadata)
{
  auto const header = read_bytes<compression_metadata_header>(metadata, 0);
  CUDF_EXPECTS(header.version == compression_metadata_version,
               "Packed metadata is not a supported compression metadata version");
  auto const entries_offset = sizeof(compression_metadata_header);
  auto const blocks_offset =
    entries_offset + header.num_regions * sizeof(compression_metadata_entry);
  CUDF_EXPECTS(blocks_offset <= metadata.size() &&
                 header.num_blocks <= (metadata.size() - blocks_offset) / sizeof(uint64_t),
               "Compressed-region metadata has invalid bounds");
  auto const legacy_offset = blocks_offset + header.num_blocks * sizeof(uint64_t);
  CUDF_EXPECTS(header.legacy_metadata_bytes == metadata.size() - legacy_offset,
               "Compressed-region metadata has invalid bounds");

  return {header.uncompressed_payload_bytes,
          read_array<compression_metadata_entry>(metadata, entries_offset, header.num_regions),
          read_array<uint64_t>(metadata, blocks_offset, header.num_blocks),
          metadata.subspan(legacy_offset, header.legacy_metadata_bytes)};
}

/// Supplies the packed column buffers that materialization allocates.
struct buffer_source {
  /// Returns the size of the buffer at `offset`, which must hold `required_bytes` of column data.
  std::function<std::size_t(int64_t offset, std::size_t required_bytes, bool is_validity)> size;
  /// Schedules filling `destination` with the buffer at `offset`.
  std::function<void(int64_t offset, device_span<uint8_t> destination)> fill;
};

using detail::packed_metadata_access;

std::unique_ptr<column> allocate_materialized_column(
  packed_metadata_view::column_view const& metadata,
  buffer_source const& source,
  cuda::stream_ref stream,
  cudf::memory_resources mr)
{
  auto null_mask = cudf::detail::create_null_mask(0, mask_state::UNALLOCATED, stream, mr);
  if (auto const offset = packed_metadata_access::null_mask_offset(metadata); offset != -1) {
    auto const bytes =
      source.size(offset, num_bitmask_words(metadata.num_rows()) * sizeof(bitmask_type), true);
    null_mask = cuda::device_buffer<bitmask_type>(
      stream,
      mr.get_output_mr(),
      cudf::detail::div_rounding_up_safe(
        std::max(bytes, bitmask_allocation_size_bytes(metadata.num_rows())), sizeof(bitmask_type)),
      cuda::no_init);
    source.fill(offset, {reinterpret_cast<uint8_t*>(null_mask.data()), bytes});
  } else {
    CUDF_EXPECTS(metadata.null_count() == 0, "Packed column with nulls has no validity buffer");
  }

  auto const data_offset = packed_metadata_access::data_offset(metadata);
  // Empty chars start where the offsets do, so they must not be filled from the offsets.
  auto const has_chars = metadata.type().id() != type_id::STRING ||
                         (metadata.num_children() > 0 &&
                          data_offset != packed_metadata_access::data_offset(metadata.child(0)));
  cuda::device_buffer<std::byte> data{stream, mr.get_output_mr()};
  if (data_offset != -1 && has_chars) {
    auto const required_bytes = is_fixed_width(metadata.type())
                                  ? metadata.num_rows() * size_of(metadata.type())
                                  : std::size_t{0};
    auto const bytes          = source.size(data_offset, required_bytes, false);
    data                      = cuda::device_buffer<std::byte>(
      stream,
      mr.get_output_mr(),
      bytes,
      cuda::no_init,
      cuda::std::execution::prop{
        cuda::allocation_alignment,
        is_fixed_width(metadata.type()) ? align_of(metadata.type()) : std::size_t{1}});
    source.fill(data_offset, {reinterpret_cast<uint8_t*>(data.data()), bytes});
  }

  std::vector<std::unique_ptr<column>> children;
  children.reserve(metadata.num_children());
  std::ranges::transform(std::views::iota(size_type{0}, metadata.num_children()),
                         std::back_inserter(children),
                         [&](size_type i) {
                           return allocate_materialized_column(
                             metadata.child(i), source, stream, mr);
                         });

  return std::make_unique<column>(metadata.type(),
                                  metadata.num_rows(),
                                  std::move(data),
                                  std::move(null_mask),
                                  metadata.null_count(),
                                  std::move(children));
}

void collect_buffer_offsets(packed_metadata_view::column_view const& metadata,
                            std::vector<int64_t>& offsets)
{
  for (auto const offset : {packed_metadata_access::null_mask_offset(metadata),
                            packed_metadata_access::data_offset(metadata)}) {
    if (offset != -1) { offsets.push_back(offset); }
  }
  for (size_type i = 0; i < metadata.num_children(); ++i) {
    collect_buffer_offsets(metadata.child(i), offsets);
  }
}

struct packed_buffer {
  std::size_t offset;
  pack_region_info info;
  std::optional<std::size_t> data_bytes;  ///< Unpadded size, unknown for string characters
};

/// Lists the buffers of `column` in payload order, matching the regions planning discovers.
void append_packed_buffers(packed_metadata_view::column_view const& column,
                           std::vector<size_type>& path,
                           pack_region_kind data_kind,
                           std::vector<packed_buffer>& buffers)
{
  auto const add =
    [&](int64_t offset, pack_region_kind kind, type_id type, std::optional<std::size_t> bytes) {
      if (offset == -1) { return; }
      buffers.emplace_back(offset, pack_region_info{0, path, kind, type, 0}, bytes);
    };
  auto const rows = static_cast<std::size_t>(column.num_rows());
  auto const type = column.type();
  add(packed_metadata_access::null_mask_offset(column),
      pack_region_kind::validity,
      type_id::INT32,
      cudf::detail::div_rounding_up_safe(rows, std::size_t{32}) * sizeof(bitmask_type));
  if (type.id() == type_id::STRING) {
    add(packed_metadata_access::data_offset(column),
        pack_region_kind::string_characters,
        type.id(),
        std::nullopt);
  } else {
    add(packed_metadata_access::data_offset(column),
        data_kind,
        type.id(),
        is_fixed_width(type) ? std::optional{rows * size_of(type)} : std::nullopt);
  }

  auto const has_offsets_child = type.id() == type_id::STRING || type.id() == type_id::LIST;
  for (size_type i = 0; i < column.num_children(); ++i) {
    // Offsets belong to the column they describe.
    if (has_offsets_child && i == 0) {
      append_packed_buffers(column.child(i), path, pack_region_kind::offsets, buffers);
      continue;
    }
    path.push_back(i);
    append_packed_buffers(column.child(i), path, pack_region_kind::data, buffers);
    path.pop_back();
  }
}

std::vector<packed_buffer> list_packed_buffers(packed_metadata_view const& metadata)
{
  std::vector<packed_buffer> buffers;
  for (size_type i = 0; i < metadata.num_columns(); ++i) {
    std::vector<size_type> path{i};
    append_packed_buffers(metadata.column(i), path, pack_region_kind::data, buffers);
  }
  return buffers;
}

/// Whether every buffer `metadata` describes lies within a payload of `payload_bytes` bytes.
[[nodiscard]] bool buffers_fit_in_payload(packed_metadata_view const& metadata,
                                          std::size_t payload_bytes)
{
  // String characters are followed by their offsets, so known sizes bound every buffer.
  return std::ranges::all_of(list_packed_buffers(metadata), [&](auto const& buffer) {
    return buffer.offset <= payload_bytes &&
           buffer.data_bytes.value_or(0) <= payload_bytes - buffer.offset;
  });
}

/**
 * @brief Provides device pointers into a packed payload.
 *
 * Device and pinned payloads are read in place. Only the byte ranges requested before `load()`
 * are copied from a pageable payload, so materializing a column subset transfers only its bytes and
 * their alignment padding.
 */
class byte_range_loader {
 public:
  explicit byte_range_loader(std::span<uint8_t const> payload)
    : _payload{payload},
      _memory_type{payload.empty() ? cudaMemoryTypeDevice : memory_type(payload.data())}
  {
  }

  void request(std::span<uint8_t const> bytes)
  {
    if (is_pageable() && !bytes.empty()) {
      // Staged bytes keep their alignment in the payload, which codecs such as Cascaded require.
      auto const offset = static_cast<std::size_t>(bytes.data() - _payload.data());
      _ranges.emplace_back(offset / split_align * split_align, offset + bytes.size(), 0);
    }
  }

  /// Size of the device staging buffer that `load()` allocates for the requested ranges.
  [[nodiscard]] std::size_t staging_bytes() const { return merged_ranges().second; }

  void load(cuda::stream_ref stream, cudf::memory_resources mr)
  {
    if (_ranges.empty()) { return; }
    auto [merged, staged_bytes] = merged_ranges();
    _staged                     = rmm::device_buffer(staged_bytes, stream, mr.get_temporary_mr());
    std::vector<void*> destinations;
    std::vector<void const*> sources;
    std::vector<std::size_t> sizes;
    for (auto const& item : merged) {
      destinations.push_back(static_cast<uint8_t*>(_staged.data()) + item.staged_offset);
      sources.push_back(_payload.data() + item.begin);
      sizes.push_back(item.end - item.begin);
    }
    CUDF_CUDA_TRY(cudf::detail::memcpy_batch_async(
      destinations.data(), sources.data(), sizes.data(), merged.size(), stream));
    _ranges = std::move(merged);
  }

  /// Whether `load()` copied any pageable bytes, which stay in use until the stream reaches them.
  [[nodiscard]] bool has_pending_host_reads() const { return !_ranges.empty(); }

  [[nodiscard]] bool is_pageable() const { return _memory_type == cudaMemoryTypeUnregistered; }

  [[nodiscard]] bool is_host_accessible() const
  {
    return is_pageable() || _memory_type == cudaMemoryTypeHost;
  }

  /// Translates a payload pointer whose bytes were requested to a device-accessible pointer.
  [[nodiscard]] uint8_t const* device_pointer(uint8_t const* data) const
  {
    if (!is_pageable()) { return data; }
    auto const offset = static_cast<std::size_t>(data - _payload.data());
    auto const item   = std::prev(std::ranges::upper_bound(_ranges, offset, {}, &range::begin));
    return static_cast<uint8_t const*>(_staged.data()) + item->staged_offset +
           (offset - item->begin);
  }

 private:
  struct range {
    std::size_t begin;
    std::size_t end;
    std::size_t staged_offset;
  };

  /// Merges the requested ranges and assigns their staging offsets, returning the staged size.
  [[nodiscard]] std::pair<std::vector<range>, std::size_t> merged_ranges() const
  {
    if (_ranges.empty()) { return {}; }
    auto sorted = _ranges;
    std::ranges::sort(sorted, {}, &range::begin);
    std::vector<range> merged{sorted.front()};
    for (auto const& next : sorted) {
      // Ranges separated by alignment padding, such as consecutive blocks, merge into one copy.
      if (next.begin <= merged.back().end + split_align) {
        merged.back().end = std::max(merged.back().end, next.end);
      } else {
        merged.push_back(next);
      }
    }
    std::size_t staged_bytes = 0;
    for (auto& item : merged) {
      item.staged_offset = staged_bytes;
      staged_bytes = cudf::detail::round_up_safe(staged_bytes + item.end - item.begin, split_align);
    }
    return {std::move(merged), staged_bytes};
  }

  std::span<uint8_t const> _payload;
  cudaMemoryType _memory_type;
  std::vector<range> _ranges;
  rmm::device_buffer _staged;
};

/// Materializes the selected top-level columns, or every column when `selection` is empty.
std::vector<std::unique_ptr<column>> materialize_columns(
  packed_metadata_view const& metadata,
  std::optional<std::span<size_type const>> selection,
  buffer_source const& source,
  cuda::stream_ref stream,
  cudf::memory_resources mr)
{
  auto const count =
    selection.has_value() ? selection->size() : static_cast<std::size_t>(metadata.num_columns());
  std::vector<std::unique_ptr<column>> columns;
  columns.reserve(count);
  for (std::size_t i = 0; i < count; ++i) {
    auto const index = selection.has_value() ? (*selection)[i] : static_cast<size_type>(i);
    columns.push_back(allocate_materialized_column(metadata.column(index), source, stream, mr));
  }
  return columns;
}

// Copies column buffers out of an uncompressed payload, syncing only when copies read host memory.
// Each buffer extends to the next buffer's offset, so no sizes are read back from the device.
std::unique_ptr<table> materialize_uncompressed(packed_data_view input,
                                                std::optional<std::span<size_type const>> selection,
                                                byte_range_loader& loader,
                                                cuda::stream_ref stream,
                                                cudf::memory_resources mr)
{
  if (input.metadata.empty()) {
    CUDF_EXPECTS(
      !selection.has_value() || selection->empty(), "column index out of range", std::out_of_range);
    return std::make_unique<table>();
  }
  auto const metadata = packed_metadata_view{input.metadata};
  std::vector<int64_t> offsets;
  for (size_type i = 0; i < metadata.num_columns(); ++i) {
    collect_buffer_offsets(metadata.column(i), offsets);
  }
  std::ranges::sort(offsets);
  offsets.erase(std::ranges::unique(offsets).begin(), offsets.end());
  CUDF_EXPECTS(offsets.empty() ||
                 (offsets.front() >= 0 && std::cmp_less(offsets.back(), input.payload.size())),
               "Packed column buffer lies outside the payload");

  std::vector<std::span<uint8_t const>> payload_ranges;
  std::vector<uint8_t*> destinations;
  buffer_source const source{
    [&](int64_t offset, std::size_t required_bytes, bool) {
      auto const next = std::ranges::upper_bound(offsets, offset);
      auto const end =
        next == offsets.end() ? input.payload.size() : static_cast<std::size_t>(*next);
      CUDF_EXPECTS(end - offset >= required_bytes,
                   "Packed column buffer is smaller than its column");
      // Known sizes exclude the alignment padding that precedes the next buffer.
      return required_bytes > 0 ? required_bytes : end - offset;
    },
    [&](int64_t offset, device_span<uint8_t> destination) {
      payload_ranges.push_back(input.payload.subspan(offset, destination.size()));
      loader.request(payload_ranges.back());
      destinations.push_back(destination.data());
    }};
  auto columns = materialize_columns(metadata, selection, source, stream, mr);
  sync_on_throw(stream, [&] {
    loader.load(stream, mr);
    auto copies =
      cudf::detail::make_pinned_vector_async<buffer_copy>(payload_ranges.size(), stream);
    for (std::size_t i = 0; i < payload_ranges.size(); ++i) {
      copies[i] = {
        loader.device_pointer(payload_ranges[i].data()), destinations[i], payload_ranges[i].size()};
    }
    copy_buffers(copies, stream, mr);
  });
  // Host sources are read when the stream reaches each copy, so they must outlive this call.
  if (loader.has_pending_host_reads()) { stream.sync(); }
  return std::make_unique<table>(std::move(columns), metadata.num_rows());
}

[[nodiscard]] pack_compression select_automatic_compression(compression_region_layout const& layout)
{
  // Values that symmetric Cascaded cannot encode would need asymmetric mode, which packs them
  // several times slower.
  auto const is_symmetric = io::detail::nvcomp::is_cascaded_symmetric_supported(
    cascaded_type(layout.type, layout.kind == pack_region_kind::validity));
  if (layout.uncompressed_bytes < automatic_min_region_bytes || !is_symmetric ||
      io::detail::nvcomp::is_cascaded_disabled().has_value()) {
    return pack_compression::none;
  }
  return pack_compression::cascaded_symmetric;
}

std::unique_ptr<detail::contiguous_split_state> make_split_state(cudf::table_view const& input,
                                                                 pack_options const& options,
                                                                 cuda::stream_ref stream,
                                                                 cudf::memory_resources mr)
{
  // Copy batches are at most desired_batch_size bytes, and each must fit in a staging window.
  CUDF_EXPECTS(options.staging_buffer_bytes >= desired_batch_size,
               "The staging buffer must hold at least 1 MiB",
               std::invalid_argument);
  // Whole-table layout with no output allocation; pack_into() writes to the caller's destination.
  // The plan owns this state, so it uses the output resource.
  return std::make_unique<detail::contiguous_split_state>(
    input, 0, stream, std::nullopt, mr.get_output_mr());
}

struct plan_input {
  plan_input(cudf::table_view const& input,
             pack_options const& options,
             cuda::stream_ref stream,
             cudf::memory_resources mr)
    : state{make_split_state(input, options, stream, mr)}
  {
    if (auto planned = state->build_packed_column_metadata(); planned != nullptr) {
      metadata = std::move(*planned);
    }
  }

  plan_input(cudf::packed_columns const& input,
             pack_options const& options,
             cuda::stream_ref stream,
             cudf::memory_resources mr)
  {
    CUDF_EXPECTS(input.metadata != nullptr && input.gpu_data != nullptr,
                 "Packed input must contain metadata and a device allocation",
                 std::invalid_argument);
    // Planning reads the buffers, including string offsets, before the layout can be compared.
    CUDF_EXPECTS(
      buffers_fit_in_payload(packed_metadata_view{*input.metadata}, input.gpu_data->size()),
      "Packed metadata does not describe the layout of the device allocation",
      std::invalid_argument);
    auto const table =
      cudf::detail::unpack(*input.metadata, static_cast<uint8_t const*>(input.gpu_data->data()));
    state        = make_split_state(table, options, stream, mr);
    auto planned = state->build_packed_column_metadata();
    // Like cudf::pack, a table without rows packs no buffers. This drops the dictionary keys that
    // contiguous_split copies into an empty partition.
    if (table.num_rows() == 0 && input.gpu_data->size() > 0) {
      if (planned != nullptr) { metadata = std::move(*planned); }
      return;
    }
    // Equal metadata means equal buffer offsets, so the planned layout matches the allocation.
    // An empty allocation has no layout to match, however its empty columns are described.
    CUDF_EXPECTS(
      state->get_total_contiguous_size() == input.gpu_data->size() &&
        (input.gpu_data->size() == 0 || (planned != nullptr && *planned == *input.metadata)),
      "Packed metadata does not describe the layout of the device allocation",
      std::invalid_argument);
    metadata      = *input.metadata;
    packed_source = {static_cast<uint8_t const*>(input.gpu_data->data()), input.gpu_data->size()};
  }

  std::unique_ptr<detail::contiguous_split_state> state;
  std::vector<uint8_t> metadata;
  cudf::device_span<uint8_t const> packed_source;  ///< Borrowed allocation of packed_columns input
};

/// Points each block's codec input at its source and its output at its staging slot.
void set_block_spans(device_span<block_descriptor const> blocks,
                     uint8_t* slots,
                     device_span<device_span<uint8_t const>> inputs,
                     device_span<device_span<uint8_t>> outputs,
                     device_span<codec_exec_result> results,
                     cuda::stream_ref stream,
                     rmm::device_async_resource_ref temp_mr)
{
  thrust::for_each_n(rmm::exec_policy_nosync(stream, temp_mr),
                     cuda::counting_iterator<std::size_t>{0},
                     blocks.size(),
                     [blocks, slots, inputs, outputs, results] __device__(std::size_t i) {
                       auto const& block = blocks[i];
                       inputs[i]         = {block.input_in(slots), block.input_bytes};
                       outputs[i]        = {slots + block.window_offset, block.output_bytes};
                       results[i]        = {0, codec_status::FAILURE};
                     });
}

/// Whether a block is stored uncompressed, because it is raw or compression failed or saved too
/// little in a region that allows the fallback.
[[nodiscard]] bool is_stored_raw(block_descriptor const& block,
                                 prepared_compression_region const& region,
                                 codec_exec_result const& result)
{
  if (block.is_raw) { return true; }
  auto const failed = result.status != codec_status::SUCCESS;
  CUDF_EXPECTS(!failed || region.allow_uncompressed_fallback, "Compression failed");
  return region.allow_uncompressed_fallback &&
         (failed || result.bytes_written >= block.input_bytes ||
          block.input_bytes - result.bytes_written < automatic_min_savings_bytes);
}

/// Describes each region in the compression metadata, given the block size table.
[[nodiscard]] std::vector<compression_metadata_entry> make_compression_entries(
  std::span<prepared_compression_region const> regions, std::span<uint64_t const> table)
{
  std::vector<compression_metadata_entry> entries;
  entries.reserve(regions.size());
  for (auto const& region : regions) {
    auto const all_raw =
      std::ranges::all_of(table.subspan(region.block_begin, region.num_blocks),
                          [](auto entry) { return (entry & raw_block_flag) != 0; });
    entries.emplace_back(
      region.layout.uncompressed_offset,
      region.layout.uncompressed_bytes,
      region.layout.data_bytes,
      region.block_bytes,
      region.block_begin,
      region.num_blocks,
      static_cast<int32_t>(region.layout.type),
      region.layout.kind == pack_region_kind::validity ? 1U : 0U,
      static_cast<int32_t>(all_raw ? pack_compression::none : region.compression),
      0U);
  }
  return entries;
}

}  // namespace

class pack_plan::impl {
 public:
  impl(plan_input&& source, pack_options const& options, cudf::memory_resources mr)
    : impl(std::move(source), options, {}, {}, std::move(mr))
  {
  }

  impl(plan_input&& source,
       pack_options const& options,
       std::vector<compression_region_layout> layouts,
       std::span<pack_region const> configured_regions,
       cudf::memory_resources mr)
    : input(std::move(source))
  {
    auto const uncompressed_bytes = input.state->get_total_contiguous_size();
    auto const may_compress       = configured_regions.empty()
                                      ? options.compression != pack_compression::none
                                      : std::ranges::any_of(configured_regions, [](auto const& region) {
                                    return region.codec != pack_compression::none;
                                  });
    // `automatic` may resolve every region to `none`, which then uses the uncompressed format.
    std::vector<pack_compression> codecs;
    if (uncompressed_bytes > 0 && may_compress) {
      if (layouts.empty()) { layouts = input.state->compute_compression_regions(); }
      codecs = resolve_codecs(layouts, configured_regions, options.compression);
    }

    auto destination_bytes = uncompressed_bytes;
    if (uncompressed_bytes > 0 &&
        std::ranges::none_of(codecs, [](auto codec) { return codec != pack_compression::none; })) {
      plan_copy_windows(options.staging_buffer_bytes);
    } else if (uncompressed_bytes > 0) {
      plan_regions(layouts, codecs, configured_regions, options);
      plan_compression_blocks();
      // The capacity bound: the block size table, then a worst-case slot per block.
      auto const table_bytes =
        cudf::detail::round_up_safe(blocks.size() * sizeof(uint64_t), split_align);
      destination_bytes = plan_compression_windows(table_bytes, options.staging_buffer_bytes, mr);
      d_blocks          = cudf::detail::make_device_buffer(blocks, input.state->get_stream(), mr);
    }

    auto const metadata_bytes =
      regions.empty()
        ? input.metadata.size()
        : compression_metadata_size(input.metadata.size(), regions.size(), blocks.size());
    storage_sizes = pack_sizes{metadata_bytes,
                               destination_bytes,
                               split_align,
                               uncompressed_bytes,
                               regions.empty() ? max_window_bytes : compressed_scratch_bytes()};
  }

  [[nodiscard]] pack_sizes const& sizes() const { return storage_sizes; }

  [[nodiscard]] pack_result pack(std::span<uint8_t> destination,
                                 bool to_host,
                                 cudf::memory_resources mr) const
  {
    return regions.empty() ? pack_uncompressed(destination, to_host, mr)
                           : pack_compressed(destination, to_host, mr);
  }

 private:
  plan_input input;
  pack_sizes storage_sizes;
  std::vector<prepared_compression_region> regions;
  std::vector<block_batch> batches;
  std::vector<block_descriptor> blocks;
  std::optional<cuda::device_buffer<block_descriptor>> d_blocks;
  std::vector<pack_window> windows;  ///< Block windows, or copy batch windows when uncompressed
  std::size_t max_window_bytes        = 0;
  std::size_t max_window_output_bytes = 0;  ///< Bound on a block window's compacted output
  std::size_t max_window_blocks       = 0;
  /// Copies of the staged blocks into their windows, and the first copy of each window
  std::unique_ptr<cuda::device_buffer<dst_buf_info>> staging_copies;
  std::vector<std::size_t> window_staging_copies;

  /// Copies the table into `destination`, one staged window at a time for host destinations.
  [[nodiscard]] pack_result pack_uncompressed(std::span<uint8_t> destination,
                                              bool to_host,
                                              cudf::memory_resources mr) const
  {
    auto& state = *input.state;
    if (to_host) {
      auto const stream = state.get_stream();
      cuda::device_buffer<uint8_t> staging(
        stream, mr.get_temporary_mr(), max_window_bytes, cuda::no_init);
      for (auto const& window : windows) {
        state.copy_window_into(window, staging.data());
        CUDF_CUDA_TRY(cudf::detail::memcpy_async(
          destination.data() + window.payload_offset, staging.data(), window.bytes, stream));
      }
    } else {
      state.copy_into({destination.data(), destination.size()});
    }
    return {input.metadata, storage_sizes.uncompressed_payload_bytes};
  }

  /// Compresses each window of blocks into staging memory and compacts it into `destination`,
  /// through a second staging buffer for host destinations.
  [[nodiscard]] pack_result pack_compressed(std::span<uint8_t> destination,
                                            bool to_host,
                                            cudf::memory_resources mr) const
  {
    auto& state        = *input.state;
    auto const stream  = state.get_stream();
    auto const temp_mr = mr.get_temporary_mr();

    auto const num_blocks  = blocks.size();
    auto const table_bytes = num_blocks * sizeof(uint64_t);
    auto const compacted_bytes =
      to_host ? max_window_output_bytes + max_window_blocks * split_align : 0;
    cuda::device_buffer<uint8_t> staging(
      stream, temp_mr, max_window_bytes + compacted_bytes, cuda::no_init);
    auto* const slots     = staging.data();
    auto* const compacted = slots + max_window_bytes;

    cuda::device_buffer<device_span<uint8_t const>> inputs(
      stream, temp_mr, num_blocks, cuda::no_init);
    cuda::device_buffer<device_span<uint8_t>> outputs(stream, temp_mr, num_blocks, cuda::no_init);
    cuda::device_buffer<codec_exec_result> results(stream, temp_mr, num_blocks, cuda::no_init);
    set_block_spans(*d_blocks, slots, inputs, outputs, results, stream, temp_mr);
    // Raw blocks are copied straight from their input during compaction.
    auto const compress_window = [&](std::size_t window_idx) {
      auto const& window      = windows[window_idx];
      auto const copies_begin = window_staging_copies[window_idx];
      auto const copies_end   = window_staging_copies[window_idx + 1];
      if (copies_end > copies_begin) {
        state.copy_batches_into(device_span<dst_buf_info>{*staging_copies}.subspan(
                                  copies_begin, copies_end - copies_begin),
                                slots);
      }
      for (auto const& batch : batches) {
        auto const begin = std::max(batch.block_begin, window.first_item);
        auto const end   = std::min(batch.block_end, window.end_item);
        if (begin >= end || batch.codec == pack_compression::none) { continue; }
        compress_batch(batch,
                       device_span{inputs}.subspan(begin, end - begin),
                       device_span{outputs}.subspan(begin, end - begin),
                       device_span{results}.subspan(begin, end - begin),
                       stream,
                       mr);
      }
    };

    auto table = cudf::detail::make_pinned_vector_async<uint64_t>(num_blocks, stream);
    std::ranges::fill(table, 0);
    std::vector<uint64_t> block_offsets(num_blocks, 0);
    auto payload_bytes = table_bytes;
    // The asynchronous uploads read these until the stream synchronizes on the next window's
    // results.
    auto const max_window_blocks =
      std::accumulate(windows.begin(), windows.end(), std::size_t{0}, [](auto max, auto const& w) {
        return std::max(max, w.end_item - w.first_item);
      });
    auto sources =
      cudf::detail::make_pinned_vector_async<uint8_t const*>(max_window_blocks, stream);
    auto targets = cudf::detail::make_pinned_vector_async<uint8_t*>(max_window_blocks, stream);
    auto copy_bytes =
      cudf::detail::make_pinned_vector_async<std::size_t>(max_window_blocks, stream);
    sync_on_throw(stream, [&] {
      for (std::size_t window_idx = 0; window_idx < windows.size(); ++window_idx) {
        auto const& window = windows[window_idx];
        compress_window(window_idx);
        auto const h_results = cudf::detail::make_pinned_vector(
          device_span<codec_exec_result const>{results}.subspan(
            window.first_item, window.end_item - window.first_item),
          stream);
        auto const window_begin  = payload_bytes;
        auto const window_blocks = window.end_item - window.first_item;
        for (auto block_idx = window.first_item; block_idx < window.end_item; ++block_idx) {
          auto const& block        = blocks[block_idx];
          auto const& region       = regions[block.region];
          auto const& result       = h_results[block_idx - window.first_item];
          auto const is_raw        = is_stored_raw(block, region, result);
          auto const bytes         = is_raw ? block.input_bytes : result.bytes_written;
          payload_bytes            = cudf::detail::round_up_safe(payload_bytes,
                                                      is_raw ? sizeof(uint64_t) : region.alignment);
          block_offsets[block_idx] = payload_bytes;
          table[block_idx]         = is_raw ? (raw_block_flag | bytes) : bytes;
          auto const i             = block_idx - window.first_item;
          sources[i]               = is_raw ? block.input_in(slots) : slots + block.window_offset;
          targets[i]               = to_host ? compacted + (payload_bytes - window_begin)
                                             : destination.data() + payload_bytes;
          copy_bytes[i]            = bytes;
          payload_bytes += bytes;
        }
        auto const d_sources = cudf::detail::make_device_uvector_async(
          host_span<uint8_t const* const>{sources}.subspan(0, window_blocks), stream, temp_mr);
        auto const d_targets = cudf::detail::make_device_uvector_async(
          host_span<uint8_t* const>{targets}.subspan(0, window_blocks), stream, temp_mr);
        auto const d_copy_bytes = cudf::detail::make_device_uvector_async(
          host_span<std::size_t const>{copy_bytes}.subspan(0, window_blocks), stream, temp_mr);
        cudf::detail::batched_memcpy_async(
          d_sources.begin(), d_targets.begin(), d_copy_bytes.begin(), window_blocks, stream, mr);
        if (to_host) {
          CUDF_CUDA_TRY(cudf::detail::memcpy_async(
            destination.data() + window_begin, compacted, payload_bytes - window_begin, stream));
        }
      }
    });
    if (to_host) {
      std::memcpy(destination.data(), table.data(), table_bytes);
    } else {
      cudf::detail::cuda_memcpy_async<uint64_t>(
        device_span{reinterpret_cast<uint64_t*>(destination.data()), num_blocks}, table, stream);
    }
    stream.sync();

    return {make_compression_metadata(input.metadata,
                                      storage_sizes.uncompressed_payload_bytes,
                                      make_compression_entries(regions, table),
                                      block_offsets),
            payload_bytes};
  }

  void plan_copy_windows(std::size_t window_budget)
  {
    // The destination kind is known only in pack_into(), so any uncompressed plan must be able to
    // stage host output, one window of copy batches at a time.
    windows = input.state->compute_pack_windows(window_budget);
    for (auto const& window : windows) {
      max_window_bytes = std::max(max_window_bytes, window.bytes);
    }
  }

  /// Resolves the codec of each region, selecting a concrete codec for `automatic`.
  [[nodiscard]] static std::vector<pack_compression> resolve_codecs(
    std::span<compression_region_layout const> layouts,
    std::span<pack_region const> configured_regions,
    pack_compression compression)
  {
    CUDF_EXPECTS(configured_regions.empty() || configured_regions.size() == layouts.size(),
                 "Region configuration does not match the prepared layout");
    std::vector<pack_compression> codecs(layouts.size());
    std::ranges::transform(
      std::views::iota(std::size_t{0}, layouts.size()), codecs.begin(), [&](auto index) {
        auto const codec =
          configured_regions.empty() ? compression : configured_regions[index].codec;
        auto const requested = codec == pack_compression::automatic
                                 ? select_automatic_compression(layouts[index])
                                 : codec;
        CUDF_EXPECTS(is_concrete_codec(requested),
                     "Unsupported pack compression codec",
                     std::invalid_argument);
        if (is_cascaded(requested)) {
          if (auto const reason = io::detail::nvcomp::is_cascaded_disabled()) {
            CUDF_FAIL("Cascaded compression is unavailable: " + *reason);
          }
        }
        auto const& layout = layouts[index];
        if (requested == pack_compression::cascaded_symmetric &&
            !io::detail::nvcomp::is_cascaded_symmetric_supported(
              cascaded_type(layout.type, layout.kind == pack_region_kind::validity))) {
          return pack_compression::none;
        }
        return requested;
      });
    return codecs;
  }

  void plan_regions(std::span<compression_region_layout const> layouts,
                    std::span<pack_compression const> codecs,
                    std::span<pack_region const> configured_regions,
                    pack_options const& options)
  {
    auto const uncompressed_bytes = input.state->get_total_contiguous_size();
    auto const window_budget      = options.staging_buffer_bytes;
    auto const raw_block_bytes =
      std::min(max_raw_block_bytes, window_budget) / split_align * split_align;

    auto const configured_codec = [&](std::size_t index) {
      return configured_regions.empty() ? options.compression : configured_regions[index].codec;
    };
    // Codecs read their input with aligned loads, so a misaligned source must be staged.
    auto const is_direct = [&](std::size_t index) {
      auto const source = reinterpret_cast<std::uintptr_t>(layouts[index].direct_source);
      return source != 0 && (codecs[index] == pack_compression::none ||
                             source % block_alignment(codecs[index]) == 0);
    };
    // A packed input is already in payload layout, so regions are compressed from it in place.
    // Other regions are staged one window at a time.
    auto const region_source = [&](std::size_t region_index) -> uint8_t const* {
      auto const& layout = layouts[region_index];
      if (!input.packed_source.empty()) {
        return input.packed_source.data() + layout.uncompressed_offset;
      }
      return is_direct(region_index) ? layout.direct_source : nullptr;
    };

    std::size_t uncompressed_end = 0;
    regions.reserve(layouts.size());
    for (std::size_t region_index = 0; region_index < layouts.size(); ++region_index) {
      auto const& layout = layouts[region_index];
      CUDF_EXPECTS(layout.uncompressed_offset == uncompressed_end,
                   "Prepared compression regions do not cover a contiguous payload");
      uncompressed_end = layout.uncompressed_offset + layout.uncompressed_bytes;

      auto const automatic = configured_codec(region_index) == pack_compression::automatic;
      auto const requested = codecs[region_index];

      auto block_bytes = raw_block_bytes;
      auto cascaded    = type_id::UINT8;
      if (requested != pack_compression::none) {
        // Region sizes are multiples of split_align, so every block is a whole number of values.
        // Half the staging buffer leaves room for a block's worst-case compressed size.
        block_bytes = std::max(
          split_align,
          std::min(
            {compression_block_bytes, max_allowed_block_bytes(requested), window_budget / 2}) /
            split_align * split_align);
        cascaded = cascaded_type(layout.type, layout.kind == pack_region_kind::validity);
      }
      regions.emplace_back(layout,
                           region_source(region_index),
                           requested,
                           cascaded,
                           automatic,
                           block_bytes,
                           cudf::detail::div_rounding_up_safe(layout.data_bytes, block_bytes));
    }
    CUDF_EXPECTS(uncompressed_end == uncompressed_bytes,
                 "Prepared compression regions do not cover the complete payload");
  }

  /// Groups regions into batches by codec and lays out their blocks batch by batch.
  void plan_compression_blocks()
  {
    // Blocks of all regions that share a codec, and for Cascaded its options, form one batch.
    std::vector<std::size_t> region_batch;
    for (auto const& region : regions) {
      auto const batch = std::ranges::find_if(batches, [&](auto const& item) {
        return item.codec == region.compression &&
               (!is_cascaded(item.codec) || item.cascaded_type == region.cascaded_type);
      });
      region_batch.push_back(batch - batches.begin());
      if (batch == batches.end()) {
        batches.emplace_back(region.compression, region.cascaded_type);
      }
      auto& target           = batches[region_batch.back()];
      target.max_block_bytes = std::max(target.max_block_bytes, region.block_bytes);
      target.total_bytes += region.layout.data_bytes;
    }
    for (std::size_t batch_idx = 0; batch_idx < batches.size(); ++batch_idx) {
      auto const is_raw     = batches[batch_idx].codec == pack_compression::none;
      auto const slot_bytes = is_raw ? 0 : max_compressed_block_bytes(batches[batch_idx]);
      auto const alignment  = is_raw ? sizeof(uint64_t) : block_alignment(batches[batch_idx].codec);
      CUDF_EXPECTS(split_align % alignment == 0,
                   "Codec alignment must divide the payload alignment");
      batches[batch_idx].block_begin = blocks.size();
      for (std::size_t region_idx = 0; region_idx < regions.size(); ++region_idx) {
        if (region_batch[region_idx] != batch_idx) { continue; }
        auto& region       = regions[region_idx];
        region.block_begin = blocks.size();
        region.alignment   = alignment;
        for (std::size_t offset = 0; offset < region.layout.data_bytes;
             offset += region.block_bytes) {
          auto const bytes = std::min(region.block_bytes, region.layout.data_bytes - offset);
          blocks.emplace_back(region.source != nullptr ? region.source + offset : nullptr,
                              bytes,
                              is_raw ? bytes : slot_bytes,
                              region_idx,
                              is_raw);
        }
      }
      batches[batch_idx].block_end = blocks.size();
    }
  }

  /**
   * @brief Groups blocks, starting at `payload_offset`, into staging windows of worst-case block
   * slots and staged inputs, and returns the destination capacity.
   */
  [[nodiscard]] std::size_t plan_compression_windows(std::size_t payload_offset,
                                                     std::size_t window_budget,
                                                     cudf::memory_resources mr)
  {
    // A slot also fits the raw block, which bounds output with uncompressed fallback. Starting and
    // advancing by multiples of `split_align` keeps the bound valid for any block alignment.
    auto destination_bytes = cudf::detail::round_up_safe(payload_offset, split_align);
    std::vector<dst_buf_info> copies;
    std::size_t window_output_bytes = 0;
    for (std::size_t block_idx = 0; block_idx < blocks.size(); ++block_idx) {
      auto& block = blocks[block_idx];
      auto const slot_bytes =
        cudf::detail::round_up_safe(std::max(block.output_bytes, block.input_bytes), split_align);
      // A raw block is staged into its slot, which no codec writes, and otherwise compacted
      // straight from its source, so it needs no slot.
      auto const is_staged     = block.input == nullptr;
      auto const working_bytes = !block.is_raw || is_staged ? slot_bytes : std::size_t{0};
      auto const staged_bytes  = is_staged && !block.is_raw
                                   ? cudf::detail::round_up_safe(block.input_bytes, split_align)
                                   : 0;
      CUDF_EXPECTS(slot_bytes + staged_bytes <= window_budget,
                   "The staging buffer is too small for the compression block size");
      // Host destinations also compact each window's output, raw blocks included, into staging.
      if (windows.empty() || windows.back().bytes + working_bytes + staged_bytes > window_budget ||
          window_output_bytes + slot_bytes > window_budget) {
        windows.emplace_back(block_idx, block_idx, destination_bytes, 0);
        window_staging_copies.push_back(copies.size());
        window_output_bytes = 0;
      }
      auto& window        = windows.back();
      block.window_offset = window.bytes;
      block.staged_offset = block.is_raw ? block.window_offset : block.window_offset + slot_bytes;
      if (is_staged) {
        auto const& region = regions[block.region];
        copies.push_back(staging_copy(region.layout.copy,
                                      block_idx - region.block_begin,
                                      region.block_bytes,
                                      block.staged_offset));
      }
      destination_bytes += slot_bytes;
      window.end_item = block_idx + 1;
      window.bytes += working_bytes + staged_bytes;
      window_output_bytes += slot_bytes;
      max_window_bytes        = std::max(max_window_bytes, window.bytes);
      max_window_output_bytes = std::max(max_window_output_bytes, window_output_bytes);
      max_window_blocks       = std::max(max_window_blocks, window.end_item - window.first_item);
    }
    window_staging_copies.push_back(copies.size());
    if (!copies.empty()) {
      staging_copies = std::make_unique<cuda::device_buffer<dst_buf_info>>(
        cudf::detail::make_device_buffer(copies, input.state->get_stream(), mr));
    }
    return destination_bytes;
  }

  /// Bounds the temporary allocations of `pack_compressed()` for a host destination, which also
  /// needs the compaction buffer.
  [[nodiscard]] std::size_t compressed_scratch_bytes() const
  {
    auto const stream = input.state->get_stream();
    auto const staging =
      max_window_bytes + max_window_output_bytes + max_window_blocks * split_align;
    auto const block_spans =
      blocks.size() * (sizeof(device_span<uint8_t const>) + sizeof(device_span<uint8_t>) +
                       sizeof(codec_exec_result));
    // Each window's codec calls and its compaction copy run one after another.
    std::size_t window_bytes = 0;
    for (auto const& window : windows) {
      for (auto const& batch : batches) {
        auto const begin = std::max(batch.block_begin, window.first_item);
        auto const end   = std::min(batch.block_end, window.end_item);
        if (begin >= end || batch.codec == pack_compression::none) { continue; }
        auto const num_blocks = end - begin;
        auto const total_bytes =
          std::transform_reduce(blocks.begin() + begin,
                                blocks.begin() + end,
                                std::size_t{0},
                                std::plus{},
                                [](auto const& block) { return block.input_bytes; });
        auto const codec_scratch =
          is_cascaded(batch.codec)
            ? 0
            : io::detail::get_compression_scratch_size(to_io_compression(batch.codec),
                                                       num_blocks,
                                                       batch.max_block_bytes,
                                                       total_bytes,
                                                       stream);
        window_bytes = std::max(window_bytes,
                                codec_scratch + num_blocks * codec_scratch_bytes_per_block +
                                  codec_scratch_bytes_per_call);
      }
      auto const num_blocks = window.end_item - window.first_item;
      window_bytes =
        std::max(window_bytes,
                 num_blocks * (sizeof(uint8_t const*) + sizeof(uint8_t*) + sizeof(std::size_t)) +
                   batched_copy_temp_bytes(num_blocks, stream));
    }
    return staging + block_spans + window_bytes;
  }
};

struct pack_plan_builder::impl {
  impl(plan_input&& input, pack_options options, cudf::memory_resources mr)
    : input(std::move(input)),
      options(std::move(options)),
      mr(std::move(mr)),
      layouts(this->input.state->compute_compression_regions())
  {
    regions.reserve(layouts.size());
    std::ranges::transform(std::views::iota(std::size_t{0}, layouts.size()),
                           std::back_inserter(regions),
                           [&](std::size_t i) {
                             auto const& layout = layouts[i];
                             return pack_region{pack_region_info{i,
                                                                 layout.column_path,
                                                                 layout.kind,
                                                                 layout.type,
                                                                 layout.uncompressed_bytes,
                                                                 layout.uncompressed_offset,
                                                                 layout.data_bytes},
                                                this->options.compression};
                           });
  }

  plan_input input;
  pack_options options;
  cudf::memory_resources mr;
  std::vector<compression_region_layout> layouts;
  std::vector<pack_region> regions;
};

pack_plan::pack_plan(std::unique_ptr<impl>&& implementation) : _impl(std::move(implementation)) {}

pack_plan::pack_plan(pack_plan&&) noexcept            = default;
pack_plan& pack_plan::operator=(pack_plan&&) noexcept = default;
pack_plan::~pack_plan()                               = default;

pack_plan_builder::pack_plan_builder(std::unique_ptr<impl>&& implementation)
  : _impl(std::move(implementation))
{
}

pack_plan_builder::pack_plan_builder(pack_plan_builder&&) noexcept            = default;
pack_plan_builder& pack_plan_builder::operator=(pack_plan_builder&&) noexcept = default;
pack_plan_builder::~pack_plan_builder()                                       = default;

std::span<pack_region> pack_plan_builder::regions()
{
  CUDF_EXPECTS(_impl != nullptr, "Cannot inspect a moved-from pack plan builder");
  return _impl->regions;
}

std::span<pack_region const> pack_plan_builder::regions() const
{
  CUDF_EXPECTS(_impl != nullptr, "Cannot inspect a moved-from pack plan builder");
  return _impl->regions;
}

pack_plan pack_plan_builder::build() &&
{
  CUDF_FUNC_RANGE();
  CUDF_EXPECTS(_impl != nullptr, "Cannot build a moved-from pack plan builder");
  auto const builder = std::move(_impl);
  return pack_plan{std::make_unique<pack_plan::impl>(std::move(builder->input),
                                                     builder->options,
                                                     std::move(builder->layouts),
                                                     builder->regions,
                                                     builder->mr)};
}

pack_sizes pack_plan::sizes() const
{
  CUDF_EXPECTS(_impl != nullptr, "Cannot inspect a moved-from pack plan");
  return _impl->sizes();
}

pack_plan_builder make_pack_plan_builder(cudf::table_view const& input,
                                         pack_options const& options,
                                         cuda::stream_ref stream,
                                         cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  return pack_plan_builder{
    std::make_unique<pack_plan_builder::impl>(plan_input{input, options, stream, mr}, options, mr)};
}

pack_plan_builder make_pack_plan_builder(cudf::packed_columns const& input,
                                         pack_options const& options,
                                         cuda::stream_ref stream,
                                         cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  return pack_plan_builder{
    std::make_unique<pack_plan_builder::impl>(plan_input{input, options, stream, mr}, options, mr)};
}

pack_plan prepare_pack(cudf::table_view const& input,
                       pack_options const& options,
                       cuda::stream_ref stream,
                       cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  return pack_plan{
    std::make_unique<pack_plan::impl>(plan_input{input, options, stream, mr}, options, mr)};
}

pack_result pack_into(pack_plan const& plan,
                      std::span<uint8_t> destination,
                      cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  CUDF_EXPECTS(plan._impl != nullptr, "Cannot execute a moved-from pack plan");
  auto const& impl  = *plan._impl;
  auto const& sizes = impl.sizes();
  CUDF_EXPECTS(destination.size() >= sizes.payload_bytes,
               "The destination buffer is smaller than the prepared packed size",
               std::invalid_argument);
  CUDF_EXPECTS(
    destination.empty() ||
      reinterpret_cast<std::uintptr_t>(destination.data()) % sizes.payload_alignment == 0,
    "The destination pointer does not satisfy the prepared payload alignment",
    std::invalid_argument);
  // Host destinations are written with DMA copies through bounded device staging memory, because
  // kernel stores to pinned memory are several times slower.
  auto const to_host = !destination.empty() && [&] {
    auto const type = memory_type(destination.data());
    return type == cudaMemoryTypeHost || type == cudaMemoryTypeUnregistered;
  }();
  return impl.pack(destination, to_host, mr);
}

table_view unpack_view(packed_data_view input)
{
  CUDF_FUNC_RANGE();
  CUDF_EXPECTS(!has_compression_metadata(input.metadata),
               "Compressed packed data cannot be exposed as a zero-copy table view",
               std::invalid_argument);
  if (input.metadata.empty()) { return table_view{}; }
  CUDF_EXPECTS(
    input.payload.empty() || memory_type(input.payload.data()) != cudaMemoryTypeUnregistered ||
      [] {
        int device = 0;
        int access = 0;
        CUDF_CUDA_TRY(cudaGetDevice(&device));
        CUDF_CUDA_TRY(cudaDeviceGetAttribute(&access, cudaDevAttrPageableMemoryAccess, device));
        return access != 0;
      }(),
    "A zero-copy view requires a device-accessible payload");
  auto const view = cudf::detail::unpack(input.metadata, input.payload.data());
  CUDF_EXPECTS(buffers_fit_in_payload(packed_metadata_view{input.metadata}, input.payload.size()),
               "Packed column buffer lies outside the payload");
  return view;
}

namespace {

/// Reads the compression metadata of `input` and validates its region directory.
[[nodiscard]] compression_metadata read_compressed_input(packed_data_view input)
{
  // Blocks are aligned relative to the payload start, as decoders require. Pageable payloads are
  // staged at aligned device offsets, so only payloads read in place must be aligned.
  CUDF_EXPECTS(input.payload.empty() ||
                 memory_type(input.payload.data()) == cudaMemoryTypeUnregistered ||
                 reinterpret_cast<std::uintptr_t>(input.payload.data()) % split_align == 0,
               "The compressed payload is not aligned to the packed payload alignment",
               std::invalid_argument);
  auto parsed = read_compression_metadata(input.metadata);
  CUDF_EXPECTS(!parsed.entries.empty(), "Compressed payload has no region directory");
  auto const num_blocks = parsed.block_offsets.size();
  CUDF_EXPECTS(num_blocks <= input.payload.size() / sizeof(uint64_t),
               "Compressed payload is truncated relative to its block table");

  std::size_t uncompressed_end = 0;
  for (auto const& entry : parsed.entries) {
    CUDF_EXPECTS(entry.uncompressed_bytes > 0, "Compressed region has an empty extent");
    CUDF_EXPECTS(entry.uncompressed_offset == uncompressed_end &&
                   entry.uncompressed_bytes <= parsed.uncompressed_payload_bytes - uncompressed_end,
                 "Compressed regions do not cover a valid contiguous output");
    uncompressed_end += entry.uncompressed_bytes;
    auto const compression = static_cast<pack_compression>(entry.compression);
    CUDF_EXPECTS(is_concrete_codec(compression), "Compressed region declares an unsupported codec");
    CUDF_EXPECTS(compression != pack_compression::cascaded_symmetric ||
                   io::detail::nvcomp::is_cascaded_symmetric_supported(
                     cascaded_type(static_cast<type_id>(entry.type), entry.is_validity != 0)),
                 "Compressed region declares symmetric Cascaded for values it cannot hold");
    // Whole blocks of values keep every decoder output aligned.
    auto const max_block_bytes = compression == pack_compression::none
                                   ? max_raw_block_bytes
                                   : max_allowed_block_bytes(compression);
    CUDF_EXPECTS(
      entry.data_bytes <= entry.uncompressed_bytes &&
        (entry.data_bytes == 0 || entry.block_bytes > 0) && entry.block_bytes % split_align == 0 &&
        entry.block_bytes <= max_block_bytes &&
        entry.num_blocks == (entry.data_bytes == 0 ? 0
                                                   : cudf::detail::div_rounding_up_safe(
                                                       entry.data_bytes, entry.block_bytes)) &&
        entry.block_begin <= num_blocks && entry.num_blocks <= num_blocks - entry.block_begin,
      "Compressed region has an invalid block directory");
  }
  CUDF_EXPECTS(uncompressed_end == parsed.uncompressed_payload_bytes,
               "Compressed regions do not cover the complete output");
  return parsed;
}

std::unique_ptr<table> materialize_selection(packed_data_view input,
                                             std::optional<std::span<size_type const>> selection,
                                             cuda::stream_ref stream,
                                             cudf::memory_resources mr)
{
  byte_range_loader loader{input.payload};
  if (!selection.has_value()) { loader.request(input.payload); }
  if (!has_compression_metadata(input.metadata)) {
    return materialize_uncompressed(input, selection, loader, stream, mr);
  }

  auto const parsed           = read_compressed_input(input);
  auto const num_blocks       = parsed.block_offsets.size();
  auto const payload_contains = [&](uint64_t offset, uint64_t bytes) {
    return offset <= input.payload.size() && bytes <= input.payload.size() - offset;
  };
  // Host payloads are read once the stream has written them, and pageable ones may be unaligned.
  std::vector<uint64_t> host_block_sizes;
  if (loader.is_host_accessible()) {
    stream.sync();
    host_block_sizes.resize(num_blocks);
    std::memcpy(host_block_sizes.data(), input.payload.data(), num_blocks * sizeof(uint64_t));
  }
  auto const device_block_sizes =
    loader.is_host_accessible()
      ? std::nullopt
      : std::optional{cudf::detail::make_pinned_vector(
          device_span{reinterpret_cast<uint64_t const*>(input.payload.data()), num_blocks},
          stream)};
  auto const block_sizes =
    device_block_sizes.has_value()
      ? std::span<uint64_t const>{device_block_sizes->data(), device_block_sizes->size()}
      : std::span<uint64_t const>{host_block_sizes};

  std::vector<decompression_task> tasks;
  auto const find_or_add_task = [&](pack_compression codec, type_id cascaded_type) -> auto& {
    auto iter = std::ranges::find_if(tasks, [&](auto const& item) {
      return item.codec == codec && item.cascaded_type == cascaded_type;
    });
    if (iter == tasks.end()) {
      iter = tasks.insert(tasks.end(), decompression_task{codec, cascaded_type});
    }
    return *iter;
  };
  auto submit_decompression = [&](compression_metadata_entry const& entry, void* destination) {
    auto const compression = static_cast<pack_compression>(entry.compression);
    auto const cascaded = is_cascaded(compression) ? cascaded_type(static_cast<type_id>(entry.type),
                                                                   entry.is_validity != 0)
                                                   : type_id::UINT8;
    auto* const output  = static_cast<uint8_t*>(destination);
    auto const block_end = entry.block_begin + entry.num_blocks;
    for (auto block_idx = entry.block_begin; block_idx < block_end; ++block_idx) {
      auto const offset   = (block_idx - entry.block_begin) * entry.block_bytes;
      auto const expected = std::min<std::size_t>(entry.block_bytes, entry.data_bytes - offset);
      auto const is_raw   = (block_sizes[block_idx] & raw_block_flag) != 0;
      auto const bytes    = block_sizes[block_idx] & ~raw_block_flag;
      CUDF_EXPECTS(
        (is_raw ? bytes == expected : compression != pack_compression::none && bytes > 0) &&
          payload_contains(parsed.block_offsets[block_idx], bytes),
        "Compressed block is missing or truncated");
      CUDF_EXPECTS(is_raw || parsed.block_offsets[block_idx] % block_alignment(compression) == 0,
                   "Compressed block is misaligned");
      auto& task       = is_raw ? find_or_add_task(pack_compression::none, type_id::UINT8)
                                : find_or_add_task(compression, cascaded);
      auto const block = input.payload.subspan(parsed.block_offsets[block_idx], bytes);
      loader.request(block);
      task.inputs.emplace_back(block.data(), block.size());
      task.outputs.emplace_back(output + offset, expected);
      task.max_block_bytes = std::max(task.max_block_bytes, expected);
      task.total_bytes += expected;
    }
  };

  auto const find_entry = [&](int64_t offset) {
    return std::ranges::lower_bound(parsed.entries,
                                    static_cast<uint64_t>(offset),
                                    {},
                                    &compression_metadata_entry::uncompressed_offset);
  };
  buffer_source const source{
    [&](int64_t offset, std::size_t required_bytes, bool is_validity) {
      CUDF_EXPECTS(offset >= 0, "Compressed column buffer has no packed offset");
      auto const entry = find_entry(offset);
      CUDF_EXPECTS(entry != parsed.entries.end() &&
                     std::cmp_equal(entry->uncompressed_offset, offset) &&
                     (entry->is_validity != 0) == is_validity,
                   "Compressed regions do not match the packed column schema at offset " +
                     std::to_string(offset));
      CUDF_EXPECTS(entry->data_bytes >= required_bytes,
                   "Compressed region holds less data than its column buffer");
      return static_cast<std::size_t>(entry->data_bytes);
    },
    [&](int64_t offset, device_span<uint8_t> destination) {
      submit_decompression(*find_entry(offset), destination.data());
    }};
  auto const metadata = packed_metadata_view{parsed.legacy_metadata};
  auto columns        = materialize_columns(metadata, selection, source, stream, mr);
  if (tasks.empty()) { return std::make_unique<table>(std::move(columns), metadata.num_rows()); }

  // Cascaded tasks go first so that their value-type groups form one contiguous range of blocks.
  auto const num_cascaded = static_cast<std::size_t>(
    std::ranges::distance(tasks.begin(), std::ranges::stable_partition(tasks, [](auto const& item) {
                                           return is_cascaded(item.codec);
                                         }).begin()));

  // Descriptors for all codecs go up in one copy and their results come back in one copy.
  std::vector<std::size_t> task_offsets{0};
  for (auto const& task : tasks) {
    task_offsets.push_back(task_offsets.back() + task.inputs.size());
  }
  auto inputs =
    cudf::detail::make_pinned_vector_async<device_span<uint8_t const>>(task_offsets.back(), stream);
  auto outputs =
    cudf::detail::make_pinned_vector_async<device_span<uint8_t>>(task_offsets.back(), stream);
  for (std::size_t i = 0; i < tasks.size(); ++i) {
    std::ranges::copy(tasks[i].inputs, inputs.begin() + task_offsets[i]);
    std::ranges::copy(tasks[i].outputs, outputs.begin() + task_offsets[i]);
  }
  auto const h_results = sync_on_throw(stream, [&] {
    loader.load(stream, mr);
    for (auto& block : inputs) {
      block = {loader.device_pointer(block.data()), block.size()};
    }
    auto const temp_mr   = mr.get_temporary_mr();
    auto const d_inputs  = cudf::detail::make_device_uvector_async(inputs, stream, temp_mr);
    auto const d_outputs = cudf::detail::make_device_uvector_async(outputs, stream, temp_mr);
    cuda::device_buffer<codec_exec_result> results(stream, temp_mr, inputs.size(), cuda::no_init);
    thrust::fill(rmm::exec_policy_nosync(stream, temp_mr),
                 results.begin(),
                 results.end(),
                 codec_exec_result{0, codec_status::FAILURE});

    auto const spans = [&](std::size_t begin, std::size_t end) {
      auto const count = end - begin;
      return std::tuple{device_span{d_inputs}.subspan(begin, count),
                        device_span{d_outputs}.subspan(begin, count),
                        device_span{results}.subspan(begin, count)};
    };
    if (num_cascaded > 0) {
      auto const [d_in, d_out, d_results] = spans(0, task_offsets[num_cascaded]);
      std::vector<io::detail::nvcomp::cascaded_format> formats;
      for (auto const& task : std::span{tasks}.first(num_cascaded)) {
        formats.push_back({task.cascaded_type, cascaded_mode_of(task.codec)});
      }
      io::detail::nvcomp::batched_cascaded_decompress(
        d_in, d_out, d_results, {task_offsets.data(), num_cascaded + 1}, formats, stream, mr);
    }
    for (auto i = num_cascaded; i < tasks.size(); ++i) {
      auto const [d_in, d_out, d_results] = spans(task_offsets[i], task_offsets[i + 1]);
      decompress_batch(tasks[i].codec,
                       d_in,
                       d_out,
                       d_results,
                       tasks[i].max_block_bytes,
                       tasks[i].total_bytes,
                       stream,
                       mr);
    }
    return cudf::detail::make_pinned_vector(device_span<codec_exec_result const>{results}, stream);
  });
  for (std::size_t i = 0; i < tasks.size(); ++i) {
    if (tasks[i].codec == pack_compression::none) { continue; }
    CUDF_EXPECTS(std::ranges::all_of(std::views::iota(task_offsets[i], task_offsets[i + 1]),
                                     [&](std::size_t k) {
                                       return h_results[k].status == codec_status::SUCCESS &&
                                              h_results[k].bytes_written == outputs[k].size();
                                     }),
                 "Decompression failed");
  }
  return std::make_unique<table>(std::move(columns), metadata.num_rows());
}

/// Bounds the temporary allocations of `materialize_selection()` without reading the payload.
std::size_t materialize_scratch(packed_data_view input,
                                std::optional<std::span<size_type const>> selection,
                                cuda::stream_ref stream)
{
  byte_range_loader loader{input.payload};
  if (!selection.has_value()) { loader.request(input.payload); }
  auto const parsed = has_compression_metadata(input.metadata)
                        ? std::optional{read_compressed_input(input)}
                        : std::nullopt;
  auto const legacy = parsed.has_value() ? parsed->legacy_metadata : input.metadata;
  if (legacy.empty()) { return 0; }
  auto const metadata = packed_metadata_view{legacy};

  // The buffers of each selected column, which materialization fills one by one.
  std::vector<int64_t> selected;
  auto const count =
    selection.has_value() ? selection->size() : static_cast<std::size_t>(metadata.num_columns());
  for (std::size_t i = 0; i < count; ++i) {
    collect_buffer_offsets(
      metadata.column(selection.has_value() ? (*selection)[i] : static_cast<size_type>(i)),
      selected);
  }
  // Requests a superset of the bytes that materialization stages from a pageable payload.
  auto const request = [&](std::size_t begin, std::size_t end) {
    begin = std::min(begin, input.payload.size());
    end   = std::clamp(end, begin, input.payload.size());
    loader.request(input.payload.subspan(begin, end - begin));
  };

  if (!parsed.has_value()) {
    std::vector<int64_t> offsets;
    for (size_type i = 0; i < metadata.num_columns(); ++i) {
      collect_buffer_offsets(metadata.column(i), offsets);
    }
    std::ranges::sort(offsets);
    for (auto const offset : selected) {
      auto const next = std::ranges::upper_bound(offsets, offset);
      request(offset, next == offsets.end() ? input.payload.size() : *next);
    }
    return loader.staging_bytes() + selected.size() * sizeof(buffer_copy) +
           batched_copy_temp_bytes(selected.size(), stream);
  }

  // Blocks of each codec that the selected buffers decompress. Any block may be stored raw, and
  // each block extends at most to the next one.
  struct codec_blocks {
    std::size_t count       = 0;
    std::size_t max_bytes   = 0;
    std::size_t total_bytes = 0;
  };
  std::map<pack_compression, codec_blocks> codecs;
  std::size_t num_blocks    = 0;
  auto const& block_offsets = parsed->block_offsets;
  for (auto const offset : selected) {
    auto const entry = std::ranges::lower_bound(parsed->entries,
                                                static_cast<uint64_t>(offset),
                                                {},
                                                &compression_metadata_entry::uncompressed_offset);
    if (entry == parsed->entries.end() || std::cmp_not_equal(entry->uncompressed_offset, offset)) {
      continue;
    }
    auto& blocks = codecs[static_cast<pack_compression>(entry->compression)];
    blocks.count += entry->num_blocks;
    blocks.max_bytes = std::max<std::size_t>(blocks.max_bytes, entry->block_bytes);
    blocks.total_bytes += entry->data_bytes;
    num_blocks += entry->num_blocks;
    for (auto block = entry->block_begin; block < entry->block_begin + entry->num_blocks; ++block) {
      request(block_offsets[block],
              block + 1 < block_offsets.size() ? block_offsets[block + 1] : input.payload.size());
    }
  }

  // Codec calls run one after another, and raw blocks are copied in one call.
  auto call_bytes = batched_copy_temp_bytes(num_blocks, stream);
  for (auto const& [codec, blocks] : codecs) {
    if (codec == pack_compression::none) { continue; }
    auto const codec_scratch =
      is_cascaded(codec)
        ? 0
        : io::detail::get_decompression_scratch_size(
            {to_io_compression(codec), blocks.count, blocks.max_bytes, blocks.total_bytes}, stream);
    call_bytes = std::max(
      call_bytes,
      codec_scratch + blocks.count * codec_scratch_bytes_per_block + codec_scratch_bytes_per_call);
  }
  auto const block_spans = num_blocks * (sizeof(device_span<uint8_t const>) +
                                         sizeof(device_span<uint8_t>) + sizeof(codec_exec_result));
  return loader.staging_bytes() + block_spans + call_bytes;
}

}  // namespace

std::unique_ptr<table> materialize(packed_data_view input,
                                   cuda::stream_ref stream,
                                   cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  return materialize_selection(input, std::nullopt, stream, mr);
}

std::unique_ptr<table> materialize(packed_data_view input,
                                   std::span<size_type const> column_indices,
                                   cuda::stream_ref stream,
                                   cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  return materialize_selection(input, column_indices, stream, mr);
}

std::size_t materialize_scratch_bytes(packed_data_view input, cuda::stream_ref stream)
{
  CUDF_FUNC_RANGE();
  return materialize_scratch(input, std::nullopt, stream);
}

std::size_t materialize_scratch_bytes(packed_data_view input,
                                      std::span<size_type const> column_indices,
                                      cuda::stream_ref stream)
{
  CUDF_FUNC_RANGE();
  return materialize_scratch(input, column_indices, stream);
}

std::vector<pack_region> get_packed_region_info(std::span<uint8_t const> metadata)
{
  CUDF_FUNC_RANGE();
  auto const parsed = has_compression_metadata(metadata)
                        ? std::optional{read_compression_metadata(metadata)}
                        : std::nullopt;
  auto const legacy = parsed.has_value() ? parsed->legacy_metadata : metadata;
  if (legacy.empty()) { return {}; }

  auto buffers = list_packed_buffers(packed_metadata_view{legacy});
  // An empty buffer shares its offset with the buffer after it, and the stable sort keeps it first.
  std::ranges::stable_sort(buffers, {}, &packed_buffer::offset);

  std::vector<pack_region> regions;
  regions.reserve(buffers.size());
  for (std::size_t i = 0; i < buffers.size(); ++i) {
    auto& buffer = buffers[i];
    // String characters always precede their offsets, so the last buffer has a known size.
    CUDF_EXPECTS(i + 1 < buffers.size() || parsed.has_value() || buffer.data_bytes.has_value(),
                 "Packed metadata is malformed");
    auto const end = i + 1 < buffers.size() ? buffers[i + 1].offset
                     : parsed.has_value()   ? parsed->uncompressed_payload_bytes
                                            : cudf::detail::round_up_safe(
                                              buffer.offset + *buffer.data_bytes, split_align);
    CUDF_EXPECTS(end >= buffer.offset, "Packed metadata is malformed");
    if (end == buffer.offset) { continue; }
    buffer.info.region_index        = regions.size();
    buffer.info.uncompressed_bytes  = end - buffer.offset;
    buffer.info.uncompressed_offset = buffer.offset;
    buffer.info.data_bytes          = buffer.data_bytes;
    regions.emplace_back(std::move(buffer.info), pack_compression::none);
  }
  if (!parsed.has_value()) { return regions; }

  CUDF_EXPECTS(regions.size() == parsed->entries.size(),
               "Compressed-region metadata does not match the column metadata");
  for (std::size_t i = 0; i < regions.size(); ++i) {
    auto const& entry = parsed->entries[i];
    auto& region      = regions[i];
    CUDF_EXPECTS(entry.uncompressed_offset == region.info().uncompressed_offset &&
                   entry.uncompressed_bytes == region.info().uncompressed_bytes,
                 "Compressed-region metadata does not match the column metadata");
    auto info       = region.info();
    info.data_bytes = entry.data_bytes;
    region = pack_region{std::move(info), static_cast<pack_compression>(entry.compression)};
  }
  return regions;
}

}  // namespace experimental

};  // namespace cudf
