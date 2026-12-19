/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf/column/column.hpp>
#include <cudf/column/column_device_view.cuh>
#include <cudf/column/column_factories.hpp>
#include <cudf/detail/copy.hpp>
#include <cudf/detail/null_mask.hpp>
#include <cudf/detail/nvtx/ranges.hpp>
#include <cudf/detail/offsets_iterator_factory.cuh>
#include <cudf/detail/sequence.hpp>
#include <cudf/detail/sizes_to_offsets_iterator.cuh>
#include <cudf/detail/utilities/cuda.cuh>
#include <cudf/detail/utilities/execution_env.hpp>
#include <cudf/detail/utilities/grid_1d.cuh>
#include <cudf/detail/utilities/integer_utils.hpp>
#include <cudf/hashing/detail/hashing.hpp>
#include <cudf/hashing/detail/murmurhash3_x64_128.cuh>
#include <cudf/hashing/detail/murmurhash3_x86_32.cuh>
#include <cudf/lists/lists_column_device_view.cuh>
#include <cudf/strings/detail/utf8.hpp>
#include <cudf/strings/string_view.cuh>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <nvtext/minhash.hpp>

#include <cooperative_groups.h>
#include <cuda/atomic>
#include <cuda/buffer>
#include <cuda/iterator>
#include <cuda/std/algorithm.max.h>
#include <cuda/std/algorithm.min.h>
#include <cuda/std/bit>
#include <cuda/std/iterator>
#include <cuda/std/limits>
#include <cuda/std/tuple>
#include <cuda/std/type_traits>
#include <cuda/std/utility>
#include <cuda/stream>
#include <thrust/binary_search.h>
#include <thrust/execution_policy.h>
#include <thrust/fill.h>

namespace nvtext {
namespace detail {
namespace {

constexpr cudf::thread_index_type block_size = 256;

// Number of character positions hashed by each block per iteration in minhash_fused_kernel
constexpr cudf::size_type seed_tile_bytes = block_size * 4;
// Maximum number of character positions of a row processed by a single block.
// Rows larger than this are processed by multiple blocks (must be a multiple of seed_tile_bytes).
constexpr cudf::size_type section_bytes = 16 * 1024;
// Number of a/b parameter values processed by each thread in minhash_fused_kernel.
// The parameters and minimum values are held in registers for the life of the kernel
// and so this value limits the occupancy.
template <typename hash_value_type>
constexpr cudf::size_type fused_params_per_thread = sizeof(hash_value_type) == 4 ? 16 : 8;
// Minimum blocks per SM for minhash_fused_kernel (limits the registers per thread)
template <typename hash_value_type>
constexpr int fused_min_blocks = sizeof(hash_value_type) == 4 ? 3 : 1;
// Number of a/b parameter values processed by each thread in minhash_ngrams_fused_kernel.
// The smaller value is used when it requires less work for the given number of parameters
// (see ngrams_use_small_params).
constexpr cudf::size_type ngrams_params_per_thread       = 8;
constexpr cudf::size_type ngrams_small_params_per_thread = 4;
// Minimum blocks per SM for minhash_ngrams_fused_kernel (limits the registers per thread)
template <typename hash_value_type>
constexpr int ngrams_min_blocks = sizeof(hash_value_type) == 4 ? 4 : 1;
// The above values were determined using the nvbench benchmark on an RTX A6000 and a GH200.
// Where the two differed, the GH200 value was chosen.
// Maximum number of extra bytes staged in shared memory beyond each seed tile
// to accommodate the substrings that start near the end of the tile
constexpr cudf::size_type max_halo_bytes = 4096;
// Maximum number of ngram windows of a row processed by a single block in
// minhash_ngrams_fused_kernel (must be a multiple of seed_tile_bytes)
constexpr cudf::size_type section_windows = 16 * 1024;
// Number of bytes of each tile of ngram windows staged in shared memory;
// windows extending beyond this are hashed from global memory
constexpr cudf::size_type ngrams_stage_bytes = 8 * 1024;
// Number of string offsets of each tile of ngram windows staged in shared memory;
// offsets beyond this are read from global memory
constexpr cudf::size_type ngrams_stage_offsets = seed_tile_bytes + 64;

/**
 * @brief Returns the number of bytes needed beyond a seed tile to include
 * all the bytes accessed when hashing `width` characters
 *
 * Each character is at most 4 bytes and the 4-byte reads used for counting characters
 * may extend a few bytes beyond the last byte. The result is capped at max_halo_bytes.
 */
CUDF_HOST_DEVICE constexpr cudf::size_type halo_size(cudf::size_type width)
{
  return width <= (max_halo_bytes - 16) / 4 ? 4 * width + 16 : max_halo_bytes;
}

/**
 * @brief Accessor for 4-byte little-endian words at any byte position of a string
 *
 * Bytes are read from a tile of the string staged in shared memory when possible
 * and from global memory otherwise. Bytes past the end of the string are returned as 0.
 * The `data()` function similarly returns a pointer to contiguous bytes for hashing.
 * The `pos` must be less than the string size so position arithmetic cannot overflow.
 *
 * @tparam fully_staged True if all the bytes accessed are known to be in shared memory
 */
template <bool fully_staged>
struct staged_string {
  uint32_t const* words;   // tile bytes staged in shared memory (zero-padded)
  cudf::size_type staged;  // number of bytes available in words relative to base
  char const* d_str;       // string data in global memory
  cudf::size_type base;    // byte position in d_str of the first staged byte
  cudf::size_type size;    // number of bytes in d_str

  __device__ inline uint32_t operator()(cudf::size_type pos) const
  {
    auto const rpos = pos - base;
    if (fully_staged || (rpos <= staged - 8)) {
      auto const idx = rpos / 4;
      return __funnelshift_r(words[idx], words[idx + 1], (rpos % 4) * 8);
    }
    // w holds the raw bytes at [pos, pos+4) with the byte at pos in the lowest 8 bits
    // (same layout as the funnel-shift above)
    uint32_t w = 0;
    for (auto i = 0; i < 4 && i < (size - pos); ++i) {
      w |= static_cast<uint32_t>(static_cast<uint8_t>(d_str[pos + i])) << (i * 8);
    }
    return w;
  }

  // returns a pointer to the `bytes` contiguous bytes starting at `pos`
  __device__ inline char const* data(cudf::size_type pos, cudf::size_type bytes) const
  {
    auto const rpos = pos - base;
    if (fully_staged || (bytes <= staged - rpos)) {
      return reinterpret_cast<char const*>(words) + rpos;
    }
    return d_str + pos;
  }
};

/**
 * @brief Computes the number of bytes for `width` characters starting at `pos`
 *
 * This is equivalent to `cudf::strings::detail::bytes_to_character_position`
 * for valid UTF-8 but processes 4 bytes at a time.
 *
 * Valid UTF-8 requires at most `4 * width` bytes for `width` characters plus one word
 * to locate the next character. The scan is limited to this so that invalid UTF-8
 * (e.g. long runs of continuation bytes) cannot read beyond the staged bytes.
 *
 * @return Number of bytes and the number of characters not found before the end of the string
 */
template <typename Accessor>
__device__ inline cuda::std::pair<cudf::size_type, cudf::size_type> bytes_for_width(
  Accessor const& str, cudf::size_type pos, cudf::size_type width)
{
  cudf::size_type count = 0;
  auto const remaining  = str.size - pos;
  // the scan stops when the bytes left reach this value
  auto const stop = static_cast<cudf::size_type>(
    cuda::std::max(int64_t{0}, remaining - 4 * static_cast<int64_t>(width) - 4));
  // iterating on the remaining bytes (rather than the position) avoids overflow near the max size
  for (auto left = remaining; left > stop; left -= 4) {
    auto const itr = str.size - left;
    auto const w   = str(itr);
    // high bit of each byte is set if the byte is not a UTF-8 continuation byte
    auto starts = (~w | (w << 1)) & 0x8080'8080u;
    if (left < 4) { starts &= (1u << (left * 8)) - 1u; }
    auto const n = cuda::std::popcount(starts);
    if (count + n > width) {
      // the character after the last one in the substring starts within this word
      for (auto i = count; i < width; ++i) {
        starts &= starts - 1;
      }
      return {itr + cuda::std::countr_zero(starts) / 8 - pos, 0};
    }
    count += n;
  }
  return {remaining - stop, width - count};
}

/**
 * @brief Computes the permutation formula used by datatrove
 *
 * `((hv * a + b) % mersenne_prime) & hash_max`
 *
 * The modulo of the Mersenne prime 2^61-1 is computed using shifts and adds
 * which is significantly faster than the generic 64-bit modulo.
 */
template <typename hash_value_type>
__device__ inline hash_value_type permute(hash_value_type hv, hash_value_type a, hash_value_type b)
{
  constexpr uint64_t mersenne_prime  = (1UL << 61) - 1;
  constexpr hash_value_type hash_max = cuda::std::numeric_limits<hash_value_type>::max();
  auto const x = static_cast<uint64_t>(static_cast<hash_value_type>(hv * a + b));
  // x % (2^61-1) == (x & (2^61-1)) + (x >> 61) with a single conditional subtract
  auto const r = (x & mersenne_prime) + (x >> 61);
  return static_cast<hash_value_type>((r >= mersenne_prime ? r - mersenne_prime : r) & hash_max);
}

/**
 * @brief Computes the hash of the `width` characters starting at `pos`
 *
 * Returns 0 if `pos` is not at the beginning of the string and there are fewer than
 * `width` characters remaining. The 0 value is reserved as a skip sentinel so a computed
 * hash of 0 is returned as 1.
 */
template <typename HashFunction, typename hash_value_type, typename Accessor>
__device__ inline hash_value_type hash_substring(Accessor const& str,
                                                 cudf::size_type pos,
                                                 cudf::size_type width,
                                                 hash_value_type seed)
{
  auto const [bytes, left] = bytes_for_width(str, pos, width);
  if ((pos != 0) && (left > 0)) { return 0; }  // true pos+width is past the end of the string
  auto const hasher = HashFunction(seed);
  auto const sv     = cudf::string_view(str.data(pos, bytes), bytes);
  hash_value_type hv;
  if constexpr (cuda::std::is_same_v<hash_value_type, uint32_t>) {
    hv = hasher(sv);
  } else {
    hv = cuda::std::get<0>(hasher(sv));
  }
  return cuda::std::max(hv, hash_value_type{1});
}

/**
 * @brief Returns the number of parameter groups used by each block in minhash_fused_kernel
 *
 * Each group is fused_params_per_thread parameters.
 */
template <typename hash_value_type, cudf::size_type ppt = fused_params_per_thread<hash_value_type>>
CUDF_HOST_DEVICE constexpr cudf::size_type max_param_groups(cudf::size_type param_count)
{
  return cuda::std::min(cudf::detail::div_rounding_up_safe(param_count, ppt),
                        static_cast<cudf::size_type>(block_size));
}

/**
 * @brief Returns the dynamic shared memory size in bytes used by the fused kernels
 *
 * @param max_groups Maximum number of parameter groups (see max_param_groups)
 * @param stage_bytes Number of bytes used for staging the input bytes
 */
template <typename hash_value_type, cudf::size_type ppt = fused_params_per_thread<hash_value_type>>
constexpr std::size_t fused_shmem_size(cudf::size_type max_groups, cudf::size_type stage_bytes)
{
  auto const hash_count = seed_tile_bytes + max_groups * ppt;
  return static_cast<std::size_t>(hash_count) * sizeof(hash_value_type) + stage_bytes;
}

/**
 * @brief Returns the number of permutes each thread computes per tile in fused_minhash_section
 *
 * Each thread computes all `ppt` slots of its parameter group (a partial last group
 * repeats the last parameter) for each of the hash values assigned to its hash lane.
 *
 * @param param_count Number of a/b parameters
 * @param ppt Number of parameters per thread
 */
constexpr int64_t permutes_per_thread(cudf::size_type param_count, cudf::size_type ppt)
{
  auto const chunk_size =
    cuda::std::min(param_count, static_cast<cudf::size_type>(block_size) * ppt);
  int64_t work = 0;
  for (cudf::size_type chunk = 0; chunk < param_count; chunk += chunk_size) {
    auto const chunk_count = cuda::std::min(param_count - chunk, chunk_size);
    auto const groups      = cudf::detail::div_rounding_up_safe(chunk_count, ppt);
    auto const lanes       = static_cast<cudf::size_type>(block_size) / groups;
    work += static_cast<int64_t>(ppt) * cudf::detail::div_rounding_up_safe(seed_tile_bytes, lanes);
  }
  return work;
}

/**
 * @brief Returns true if minhash_ngrams_fused_kernel should use
 * ngrams_small_params_per_thread for the given number of parameters
 *
 * Fewer parameters per thread wastes fewer slots in a partial last group but
 * leaves fewer hash lanes per block, so the choice minimizes the work per thread.
 * Ties use the smaller value since it also uses fewer registers.
 * Only a single chunk of parameters is considered for the smaller value since
 * each extra chunk also recomputes the hash values.
 */
constexpr bool ngrams_use_small_params(cudf::size_type param_count)
{
  return param_count <= static_cast<cudf::size_type>(block_size) * ngrams_small_params_per_thread &&
         permutes_per_thread(param_count, ngrams_small_params_per_thread) <=
           permutes_per_thread(param_count, ngrams_params_per_thread);
}
static_assert(ngrams_use_small_params(26) && !ngrams_use_small_params(260));

/**
 * @brief Computes the minhash values for one section of a row
 *
 * The positions [begin, end) of the row are processed in tiles of seed_tile_bytes.
 * For each tile, `hash_tile_fn(tile, tile_count, hash_tile)` must compute the hash values
 * of the positions [tile, tile + tile_count) into `hash_tile` (0 means skip the position).
 * It is called by all threads of the block and may synchronize the block.
 * Each thread then applies its fused_params_per_thread parameters to a subset of the
 * tile's hashes keeping a running minimum per parameter in registers.
 * The threads are arranged so that the threads in a warp read the same hash values.
 *
 * Once all tiles are processed, the minimums are reduced across the threads and
 * written to `d_output`. If `atomic_output` is true, atomic-min is used to combine
 * the results of multiple blocks for the same row and the output must be initialized
 * to the max hash value.
 *
 * If there are more than block_size * fused_params_per_thread parameters,
 * the parameters are processed in chunks with the hashes recomputed for each chunk.
 *
 * @param hash_tile_fn Computes the hash values for a tile of positions
 * @param begin First position processed by this block
 * @param end Last position (exclusive) processed by this block
 * @param parameter_a 1st set of parameters for the calculation result
 * @param parameter_b 2nd set of parameters for the calculation result
 * @param d_output Output values for this row
 * @param atomic_output True if multiple blocks process this row
 * @param hash_tile Shared memory for seed_tile_bytes hash values
 * @param block_mins Shared memory for max_param_groups * fused_params_per_thread values
 */
template <typename hash_value_type,
          cudf::size_type ppt = fused_params_per_thread<hash_value_type>,
          typename HashTileFn>
__device__ inline void fused_minhash_section(HashTileFn hash_tile_fn,
                                             cudf::size_type begin,
                                             cudf::size_type end,
                                             cudf::device_span<hash_value_type const> parameter_a,
                                             cudf::device_span<hash_value_type const> parameter_b,
                                             hash_value_type* d_output,
                                             bool atomic_output,
                                             hash_value_type* hash_tile,
                                             hash_value_type* block_mins)
{
  constexpr auto hash_max = cuda::std::numeric_limits<hash_value_type>::max();

  auto const block    = cooperative_groups::this_thread_block();
  auto const warp     = cooperative_groups::tiled_partition<cudf::detail::warp_size>(block);
  auto const lane_idx = static_cast<cudf::size_type>(block.thread_rank());

  auto const param_count = static_cast<cudf::size_type>(parameter_a.size());
  auto const max_groups  = max_param_groups<hash_value_type, ppt>(param_count);

  // iterating on the chunk index (rather than the position) avoids overflow
  auto const chunk_size = max_groups * ppt;
  auto const num_chunks = cudf::detail::div_rounding_up_safe(param_count, chunk_size);
  for (cudf::size_type chunk_idx = 0; chunk_idx < num_chunks; ++chunk_idx) {
    auto const chunk       = chunk_idx * chunk_size;
    auto const chunk_count = cuda::std::min(param_count - chunk, chunk_size);
    // each thread is assigned a group of parameters and a hash lane;
    // all the threads in a hash lane read the same hash values
    auto const groups    = cudf::detail::div_rounding_up_safe(chunk_count, ppt);
    auto const lanes     = static_cast<cudf::size_type>(block_size) / groups;
    auto const group_idx = lane_idx % groups;
    auto const hash_lane = lane_idx / groups;

    // the last group may be partial so the extra slots just repeat the last parameter
    hash_value_type pa[ppt];
    hash_value_type pb[ppt];
    hash_value_type mins[ppt];
#pragma unroll
    for (cudf::size_type k = 0; k < ppt; ++k) {
      auto const param_idx = chunk + cuda::std::min(group_idx * ppt + k, chunk_count - 1);
      pa[k]                = parameter_a[param_idx];
      pb[k]                = parameter_b[param_idx];
      mins[k]              = hash_max;
    }
    for (auto i = lane_idx; i < groups * ppt; i += block_size) {
      block_mins[i] = hash_max;
    }

    for (cudf::size_type tile_offset = 0; tile_offset < end - begin;
         tile_offset += seed_tile_bytes) {
      auto const tile       = begin + tile_offset;
      auto const tile_count = cuda::std::min(cudf::size_type{seed_tile_bytes}, end - tile);
      block.sync();  // protect the shared memory from the previous iteration
      hash_tile_fn(tile, tile_count, hash_tile);
      block.sync();

      // each thread accumulates the min values for its parameters
      if (hash_lane < lanes) {
        for (auto i = hash_lane; i < tile_count; i += lanes) {
          auto const hv = hash_tile[i];
          // 0 is used as a skip sentinel
          if (hv == 0) { continue; }
#pragma unroll
          for (cudf::size_type k = 0; k < ppt; ++k) {
            mins[k] = cuda::std::min(permute(hv, pa[k], pb[k]), mins[k]);
          }
        }
      }
    }
    block.sync();  // block_mins initialized before reducing into it

    // reduce the min values across the hash lanes:
    // if the groups divide the warp evenly then the warp lanes with the same group are
    // reduced with shuffles first and only the first lanes update the shared memory
    auto reducer = hash_lane < lanes;
    if (cudf::detail::warp_size % groups == 0) {
#pragma unroll
      for (cudf::size_type k = 0; k < ppt; ++k) {
        for (auto delta = cudf::detail::warp_size / 2; delta >= groups; delta /= 2) {
          mins[k] = cuda::std::min(mins[k], warp.shfl_xor(mins[k], delta));
        }
      }
      reducer = static_cast<cudf::size_type>(warp.thread_rank()) < groups;
    }
    if (reducer) {
#pragma unroll
      for (cudf::size_type k = 0; k < ppt; ++k) {
        cuda::atomic_ref<hash_value_type, cuda::thread_scope_block> ref{
          block_mins[group_idx * ppt + k]};
        ref.fetch_min(mins[k], cuda::std::memory_order_relaxed);
      }
    }
    block.sync();

    for (auto i = lane_idx; i < chunk_count; i += block_size) {
      if (atomic_output) {
        cuda::atomic_ref<hash_value_type, cuda::thread_scope_device> ref{d_output[chunk + i]};
        ref.fetch_min(block_mins[i], cuda::std::memory_order_relaxed);
      } else {
        d_output[chunk + i] = block_mins[i];
      }
    }
    block.sync();  // protect block_mins for the next chunk
  }
}

/**
 * @brief Identifies the row and the section of the row processed by each block
 *
 * Rows are processed by one or more blocks with each block processing one section.
 */
struct block_mapping {
  cudf::device_span<cudf::size_type const> block_offsets;  ///< first block of each row
  cudf::device_span<cudf::size_type const> block_rows;     ///< row of each block or empty
                                                           ///< if each row has one block

  struct block_section {
    cudf::size_type row_idx;      ///< row processed by this block
    cudf::size_type section_idx;  ///< section of the row processed by this block
    bool multi_block;             ///< true if the row is processed by more than one block
  };

  [[nodiscard]] __device__ inline block_section section() const
  {
    auto const block_idx = static_cast<cudf::size_type>(blockIdx.x);
    if (block_rows.empty()) { return {block_idx, 0, false}; }
    auto const row_idx = block_rows[block_idx];
    auto const first   = block_offsets[row_idx];
    return {row_idx, block_idx - first, (block_offsets[row_idx + 1] - first) > 1};
  }
};

/**
 * @brief Owns the device memory for a block_mapping
 */
struct block_mapping_data {
  cuda::device_buffer<cudf::size_type> block_offsets;
  cuda::device_buffer<cudf::size_type> block_rows;
  cudf::size_type num_blocks;

  [[nodiscard]] block_mapping mapping() const
  {
    return {cudf::device_span<cudf::size_type const>(block_offsets.data(), block_offsets.size()),
            cudf::device_span<cudf::size_type const>(block_rows.data(), block_rows.size())};
  }
};

/**
 * @brief Builds the block mapping from the number of sections in each row
 *
 * @param sections_itr Number of sections (blocks) for each row (size = num_rows + 1)
 * @param num_rows Number of rows
 * @param stream Stream used for allocation and kernel launches
 * @param mr Memory resources used for temporary allocations
 */
template <typename SectionsIterator>
block_mapping_data make_block_mapping(SectionsIterator sections_itr,
                                      cudf::size_type num_rows,
                                      cuda::stream_ref stream,
                                      cudf::memory_resources mr)
{
  auto const temp_mr = mr.get_temporary_mr();
  auto block_offsets =
    cuda::device_buffer<cudf::size_type>(stream, temp_mr, num_rows + 1, cuda::no_init);
  auto const total_blocks = cudf::detail::sizes_to_offsets(
    sections_itr, sections_itr + num_rows + 1, block_offsets.begin(), 0, stream, mr);
  CUDF_EXPECTS(total_blocks < static_cast<int64_t>(std::numeric_limits<cudf::size_type>::max()),
               "The input is too large for the minhash kernel",
               std::overflow_error);
  auto const num_blocks = static_cast<cudf::size_type>(total_blocks);

  // the row for each block is only needed if any row has more than one block
  auto const rows_size = num_blocks > num_rows ? num_blocks : 0;
  auto block_rows = cuda::device_buffer<cudf::size_type>(stream, temp_mr, rows_size, cuda::no_init);
  if (rows_size > 0) {
    // the row for block b is the number of rows whose last block is before b
    auto const blocks = cuda::counting_iterator<cudf::size_type>{0};
    thrust::upper_bound(cudf::detail::exec_policy_nosync(stream, mr),
                        block_offsets.begin() + 1,
                        block_offsets.end(),
                        blocks,
                        blocks + num_blocks,
                        block_rows.begin());
  }
  return {std::move(block_offsets), std::move(block_rows), num_blocks};
}

/**
 * @brief Computes the minhash values for a strings column
 *
 * Each block processes up to section_bytes character positions of a single row.
 * The mapping identifies the row and section for each block.
 *
 * The character positions are processed in tiles of seed_tile_bytes.
 * For each tile, the characters (plus a halo for the substrings that extend past the tile)
 * are staged in shared memory and the substring hashes are computed into shared memory.
 * The parameters are then applied to the hashes by fused_minhash_section.
 *
 * @tparam HashFunction The hash function to use for the substrings
 * @tparam hash_value_type The hash type (uint32_t or uint64_t)
 * @tparam fully_staged True if the halo includes all bytes for the `width` characters
 *
 * @param d_strings The input strings
 * @param mapping Identifies the row and section for each block
 * @param seed The seed used for the hash function
 * @param width Width in characters used for determining substrings to hash
 * @param parameter_a 1st set of parameters for the calculation result
 * @param parameter_b 2nd set of parameters for the calculation result
 * @param d_results Final results vector of calculated values
 */
template <typename HashFunction, typename hash_value_type, bool fully_staged>
CUDF_KERNEL void __launch_bounds__(block_size, fused_min_blocks<hash_value_type>)
  minhash_fused_kernel(cudf::column_device_view const d_strings,
                       block_mapping const mapping,
                       hash_value_type seed,
                       cudf::size_type width,
                       cudf::device_span<hash_value_type const> parameter_a,
                       cudf::device_span<hash_value_type const> parameter_b,
                       hash_value_type* d_results)
{
  constexpr auto ppt = fused_params_per_thread<hash_value_type>;

  auto const lane_idx = static_cast<cudf::size_type>(threadIdx.x);

  // locate the row and section for this block
  auto const [row_idx, section_idx, multi_block] = mapping.section();

  auto const param_count = static_cast<cudf::size_type>(parameter_a.size());
  auto const d_output    = d_results + (static_cast<int64_t>(row_idx) * param_count);

  auto const offsets = d_strings.child(cudf::strings_column_view::offsets_column_index);
  auto const offsets_itr =
    cudf::detail::input_offsetalator(offsets.head(), offsets.type(), d_strings.offset());
  auto const offset     = offsets_itr[row_idx];
  auto const size_bytes = d_strings.is_null(row_idx)
                            ? 0
                            : static_cast<cudf::size_type>(offsets_itr[row_idx + 1] - offset);
  if (size_bytes == 0) {
    for (cudf::thread_index_type i = lane_idx; i < param_count; i += block_size) {
      d_output[i] = 0;
    }
    return;
  }
  auto const d_str = d_strings.head<char>() + offset;

  // character positions processed by this block;
  // positions after (size_bytes - width) can only produce a 0 hash and so are skipped
  // (computed so that no intermediate value exceeds size_bytes to avoid overflow)
  auto const begin = section_idx * section_bytes;
  auto const limit = cuda::std::max(size_bytes - width + 1, 1);
  auto const end   = (limit - begin) > section_bytes ? begin + section_bytes : limit;

  // shared memory: hash values tile, block minimums, staged characters
  extern __shared__ __align__(16) char shmem[];
  auto const hash_tile    = reinterpret_cast<hash_value_type*>(shmem);
  auto const block_mins   = hash_tile + seed_tile_bytes;
  auto const max_groups   = max_param_groups<hash_value_type>(param_count);
  auto const staged_words = reinterpret_cast<uint32_t*>(block_mins + (max_groups * ppt));
  auto const staged_bytes = reinterpret_cast<char*>(staged_words);
  auto const stage_size   = seed_tile_bytes + halo_size(width);

  auto hash_tile_fn = [&](
                        cudf::size_type tile, cudf::size_type tile_count, hash_value_type* hashes) {
    for (auto i = lane_idx; i < stage_size; i += block_size) {
      staged_bytes[i] = i < (size_bytes - tile) ? d_str[tile + i] : 0;
    }
    __syncthreads();

    // compute the hashes for this tile
    auto const str = staged_string<fully_staged>{staged_words, stage_size, d_str, tile, size_bytes};
    for (auto i = lane_idx; i < tile_count; i += block_size) {
      hashes[i] = cudf::strings::detail::is_utf8_continuation_char(staged_bytes[i])
                    ? hash_value_type{0}
                    : hash_substring<HashFunction>(str, tile + i, width, seed);
    }
  };

  fused_minhash_section(hash_tile_fn,
                        begin,
                        end,
                        parameter_a,
                        parameter_b,
                        d_output,
                        multi_block,
                        hash_tile,
                        block_mins);
}

/**
 * @brief Computes the minhash values for a lists column of strings
 *
 * Each window of `ngrams` consecutive strings in a row is hashed as the contiguous
 * bytes from the start of the first string to the end of the last string.
 * A row with fewer than `ngrams` strings is hashed as a single window.
 *
 * Each block processes up to section_windows windows of a single row.
 * The mapping identifies the row and section for each block.
 *
 * The windows are processed in tiles of seed_tile_bytes windows.
 * For each tile, the bytes of the tile's windows are staged in shared memory
 * (up to ngrams_stage_bytes) and the window hashes are computed into shared memory.
 * Windows with bytes beyond the staged bytes are hashed from global memory.
 * The parameters are then applied to the hashes by fused_minhash_section.
 *
 * @tparam HashFunction The hash function to use for the windows
 * @tparam hash_value_type The hash type (uint32_t or uint64_t)
 *
 * @param d_input The input lists column
 * @param mapping Identifies the row and section for each block
 * @param seed The seed used for the hash function
 * @param ngrams Number of strings in each window
 * @param parameter_a 1st set of parameters for the calculation result
 * @param parameter_b 2nd set of parameters for the calculation result
 * @param d_results Final results vector of calculated values
 */
template <typename HashFunction, typename hash_value_type, cudf::size_type ppt>
CUDF_KERNEL void __launch_bounds__(block_size, ngrams_min_blocks<hash_value_type>)
  minhash_ngrams_fused_kernel(cudf::lists_column_device_view const d_input,
                              block_mapping const mapping,
                              hash_value_type seed,
                              cudf::size_type ngrams,
                              cudf::device_span<hash_value_type const> parameter_a,
                              cudf::device_span<hash_value_type const> parameter_b,
                              hash_value_type* d_results)
{
  auto const lane_idx = static_cast<cudf::size_type>(threadIdx.x);

  // locate the row and section for this block
  auto const [row_idx, section_idx, multi_block] = mapping.section();

  auto const param_count = static_cast<cudf::size_type>(parameter_a.size());
  auto const d_output    = d_results + (static_cast<int64_t>(row_idx) * param_count);

  auto const first_str = d_input.offset_at(row_idx);
  auto const size_row  = d_input.is_null(row_idx) ? 0 : d_input.offset_at(row_idx + 1) - first_str;
  if (size_row == 0) {
    for (cudf::thread_index_type i = lane_idx; i < param_count; i += block_size) {
      d_output[i] = 0;
    }
    return;
  }

  // the strings in the row are contiguous in the child chars
  auto const d_strings = d_input.child();
  auto const offsets   = d_strings.child(cudf::strings_column_view::offsets_column_index);
  auto const str_offsets =
    cudf::detail::input_offsetalator(offsets.head(), offsets.type(), d_strings.offset()) +
    first_str;
  auto const d_chars = d_strings.head<char>();

  // returns the index of the string after the last string of the window starting at idx
  auto const window_end = [size_row, ngrams](cudf::size_type idx) {
    return (size_row - idx) > ngrams ? idx + ngrams : size_row;
  };

  // windows processed by this block
  auto const num_windows = size_row > ngrams ? size_row - ngrams + 1 : 1;
  auto const begin       = section_idx * section_windows;
  auto const end = (num_windows - begin) > section_windows ? begin + section_windows : num_windows;

  // shared memory: hash values tile, block minimums, staged offsets, staged characters
  extern __shared__ __align__(16) char shmem[];
  auto const hash_tile      = reinterpret_cast<hash_value_type*>(shmem);
  auto const block_mins     = hash_tile + seed_tile_bytes;
  auto const max_groups     = max_param_groups<hash_value_type, ppt>(param_count);
  auto const staged_offsets = reinterpret_cast<int32_t*>(block_mins + (max_groups * ppt));
  // the staged bytes are aligned for 16-byte stores
  // (pointer arithmetic from shmem keeps the shared memory address space visible to the compiler)
  auto const vecs_offset = static_cast<cudf::size_type>(
    reinterpret_cast<char*>(staged_offsets + ngrams_stage_offsets) - shmem);
  auto const staged_bytes =
    shmem + ((vecs_offset + static_cast<cudf::size_type>(sizeof(uint4)) - 1) &
             ~static_cast<cudf::size_type>(sizeof(uint4) - 1));
  auto const staged_vecs = reinterpret_cast<uint4*>(staged_bytes);

  auto hash_tile_fn = [&](
                        cudf::size_type tile, cudf::size_type tile_count, hash_value_type* hashes) {
    // the bytes of the strings in this tile are [stage_begin, stage_end)
    auto const last_str    = window_end(tile + tile_count - 1);
    auto const stage_begin = str_offsets[tile];
    auto const stage_end   = str_offsets[last_str];

    // stage the string offsets relative to stage_begin;
    // the loads are issued before the stores so several loads are in flight per thread
    auto const num_offsets =
      (stage_end - stage_begin) <= static_cast<int64_t>(cuda::std::numeric_limits<int32_t>::max())
        ? cuda::std::min(last_str - tile + 1, cudf::size_type{ngrams_stage_offsets})
        : 0;
    constexpr cudf::size_type offsets_unroll = 4;
    for (auto base = lane_idx; base < num_offsets; base += block_size * offsets_unroll) {
      int64_t values[offsets_unroll];
#pragma unroll
      for (cudf::size_type j = 0; j < offsets_unroll; ++j) {
        auto const i = base + j * static_cast<cudf::size_type>(block_size);
        values[j]    = i < num_offsets ? str_offsets[tile + i] : 0;
      }
#pragma unroll
      for (cudf::size_type j = 0; j < offsets_unroll; ++j) {
        auto const i = base + j * static_cast<cudf::size_type>(block_size);
        if (i < num_offsets) { staged_offsets[i] = static_cast<int32_t>(values[j] - stage_begin); }
      }
    }

    // stage the bytes using aligned 16-byte loads where possible;
    // `shift` is the position of stage_begin within the first staged vector
    constexpr auto vec_size = static_cast<cudf::size_type>(sizeof(uint4));
    auto const shift =
      static_cast<cudf::size_type>(reinterpret_cast<uintptr_t>(d_chars + stage_begin) % vec_size);
    auto const staged = static_cast<cudf::size_type>(
      cuda::std::min(stage_end - stage_begin, static_cast<int64_t>(ngrams_stage_bytes - vec_size)));
    auto const src = d_chars + stage_begin - shift;
    // the first vector is not used if it would start before the chars data
    auto const use_vecs                    = stage_begin >= shift;
    auto const full_vecs                   = use_vecs ? (shift + staged) / vec_size : 0;
    auto const src_vecs                    = reinterpret_cast<uint4 const*>(src);
    constexpr cudf::size_type bytes_unroll = 2;
    for (auto base = lane_idx; base < full_vecs; base += block_size * bytes_unroll) {
      uint4 values[bytes_unroll];
#pragma unroll
      for (cudf::size_type j = 0; j < bytes_unroll; ++j) {
        auto const i = base + j * static_cast<cudf::size_type>(block_size);
        if (i < full_vecs) { values[j] = src_vecs[i]; }
      }
#pragma unroll
      for (cudf::size_type j = 0; j < bytes_unroll; ++j) {
        auto const i = base + j * static_cast<cudf::size_type>(block_size);
        if (i < full_vecs) { staged_vecs[i] = values[j]; }
      }
    }
    auto const tail = use_vecs ? full_vecs * vec_size : shift;
    for (auto i = tail + lane_idx; i < shift + staged; i += block_size) {
      staged_bytes[i] = src[i];
    }
    __syncthreads();

    // returns the position of string idx relative to stage_begin
    auto const str_pos = [&](cudf::size_type idx) -> int64_t {
      auto const i = idx - tile;
      return i < num_offsets ? staged_offsets[i] : str_offsets[idx] - stage_begin;
    };

    auto const hasher  = HashFunction(seed);
    auto const hash_fn = [&](char const* data, cudf::size_type size) {
      auto const sv = cudf::string_view(data, size);
      if constexpr (cuda::std::is_same_v<hash_value_type, uint32_t>) {
        return hasher(sv);
      } else {
        return cuda::std::get<0>(hasher(sv));
      }
    };
    for (auto i = lane_idx; i < tile_count; i += block_size) {
      auto const idx   = tile + i;
      auto const w_bgn = str_pos(idx);
      auto const w_end = str_pos(window_end(idx));
      auto const size  = static_cast<cudf::size_type>(w_end - w_bgn);
      // separate calls so the staged case reads shared memory directly
      auto const hv = w_end <= staged ? hash_fn(staged_bytes + shift + w_bgn, size)
                                      : hash_fn(d_chars + stage_begin + w_bgn, size);
      // 0 is reserved as the skip sentinel
      hashes[i] = cuda::std::max(hv, hash_value_type{1});
    }
  };

  fused_minhash_section<hash_value_type, ppt>(hash_tile_fn,
                                              begin,
                                              end,
                                              parameter_a,
                                              parameter_b,
                                              d_output,
                                              multi_block,
                                              hash_tile,
                                              block_mins);
}

template <typename HashFunction, typename hash_value_type = typename HashFunction::result_type>
std::unique_ptr<cudf::column> minhash_fn(cudf::strings_column_view const& input,
                                         hash_value_type seed,
                                         cudf::device_span<hash_value_type const> parameter_a,
                                         cudf::device_span<hash_value_type const> parameter_b,
                                         cudf::size_type width,
                                         cuda::stream_ref stream,
                                         cudf::memory_resources mr)
{
  CUDF_EXPECTS(width >= 2,
               "Parameter width should be an integer value of 2 or greater",
               std::invalid_argument);
  CUDF_EXPECTS(!parameter_a.empty(), "Parameters A and B cannot be empty", std::invalid_argument);
  CUDF_EXPECTS(parameter_a.size() == parameter_b.size(),
               "Parameters A and B should have the same number of elements",
               std::invalid_argument);
  CUDF_EXPECTS(
    (static_cast<std::size_t>(input.size()) * parameter_a.size()) <
      static_cast<std::size_t>(std::numeric_limits<cudf::size_type>::max()),
    "The number of parameters times the number of input rows exceeds the column size limit",
    std::overflow_error);

  auto const output_type = cudf::data_type{cudf::type_to_id<hash_value_type>()};
  if (input.is_empty()) { return cudf::make_empty_column(output_type); }

  auto const d_strings =
    cudf::column_device_view::create(input.parent(), stream, mr.as_temporary());

  auto results =
    cudf::make_numeric_column(output_type,
                              input.size() * static_cast<cudf::size_type>(parameter_a.size()),
                              cudf::mask_state::UNALLOCATED,
                              stream,
                              mr);
  auto d_results = results->mutable_view().data<hash_value_type>();

  // compute the first block (section) for each row
  auto const num_rows = input.size();
  auto sections_fn    = [d_strings = *d_strings,
                      num_rows] __device__(cudf::size_type idx) -> cudf::size_type {
    // the value for the last element (idx == num_rows) is ignored by the exclusive scan
    if (idx == num_rows || d_strings.is_null(idx)) { return 1; }
    auto const size = d_strings.element<cudf::string_view>(idx).size_bytes();
    return cuda::std::max(cudf::detail::div_rounding_up_safe(size, section_bytes), 1);
  };
  auto const sections_itr =
    cuda::transform_iterator(cuda::counting_iterator<cudf::size_type>{0}, sections_fn);
  auto const blocks     = make_block_mapping(sections_itr, num_rows, stream, mr);
  auto const num_blocks = blocks.num_blocks;
  auto const policy     = cudf::detail::exec_policy_nosync(stream, mr);

  // rows processed by multiple blocks use atomic-min and so require initializing to max
  if (num_blocks > num_rows) {
    thrust::fill(policy,
                 d_results,
                 d_results + results->size(),
                 cuda::std::numeric_limits<hash_value_type>::max());
  }

  // if the halo can hold all the bytes for `width` characters, the global memory
  // fallback in staged_string is not needed
  auto const fully_staged = width <= (max_halo_bytes - 16) / 4;
  auto const param_count  = static_cast<cudf::size_type>(parameter_a.size());
  auto const shmem_size   = fused_shmem_size<hash_value_type>(
    max_param_groups<hash_value_type>(param_count), seed_tile_bytes + halo_size(width));
  static_assert(
    fused_shmem_size<hash_value_type>(block_size, seed_tile_bytes + max_halo_bytes) <= 48 * 1024,
    "minhash_fused_kernel shared memory exceeds the default 48KB limit");
  auto fused_kernel = fully_staged ? minhash_fused_kernel<HashFunction, hash_value_type, true>
                                   : minhash_fused_kernel<HashFunction, hash_value_type, false>;
  fused_kernel<<<num_blocks, block_size, shmem_size, stream.get()>>>(
    *d_strings, blocks.mapping(), seed, width, parameter_a, parameter_b, d_results);
  CUDF_CUDA_TRY(cudaGetLastError());

  return results;
}

template <typename HashFunction, typename hash_value_type = typename HashFunction::result_type>
std::unique_ptr<cudf::column> minhash_ngrams_fn(
  cudf::lists_column_view const& input,
  cudf::size_type ngrams,
  hash_value_type seed,
  cudf::device_span<hash_value_type const> parameter_a,
  cudf::device_span<hash_value_type const> parameter_b,
  cuda::stream_ref stream,
  cudf::memory_resources mr)
{
  CUDF_EXPECTS(ngrams >= 2,
               "Parameter ngrams should be an integer value of 2 or greater",
               std::invalid_argument);
  CUDF_EXPECTS(!parameter_a.empty(), "Parameters A and B cannot be empty", std::invalid_argument);
  CUDF_EXPECTS(parameter_a.size() == parameter_b.size(),
               "Parameters A and B should have the same number of elements",
               std::invalid_argument);
  CUDF_EXPECTS(
    (static_cast<std::size_t>(input.size()) * parameter_a.size()) <
      static_cast<std::size_t>(std::numeric_limits<cudf::size_type>::max()),
    "The number of parameters times the number of input rows exceeds the column size limit",
    std::overflow_error);

  auto const output_type = cudf::data_type{cudf::type_to_id<hash_value_type>()};
  if (input.is_empty()) { return cudf::make_empty_column(output_type); }
  CUDF_EXPECTS(input.child().type().id() == cudf::type_id::STRING,
               "Input must be a lists column of strings",
               std::invalid_argument);

  auto const d_input = cudf::column_device_view::create(input.parent(), stream, mr.as_temporary());

  auto results =
    cudf::make_numeric_column(output_type,
                              input.size() * static_cast<cudf::size_type>(parameter_a.size()),
                              cudf::mask_state::UNALLOCATED,
                              stream,
                              mr);
  auto d_results = results->mutable_view().data<hash_value_type>();

  // compute the first block (section) for each row
  auto const num_rows = input.size();
  auto sections_fn    = [d_list = cudf::lists_column_device_view(*d_input),
                      num_rows,
                      ngrams] __device__(cudf::size_type idx) -> cudf::size_type {
    // the value for the last element (idx == num_rows) is ignored by the exclusive scan
    if (idx == num_rows || d_list.is_null(idx)) { return 1; }
    auto const size_row    = d_list.offset_at(idx + 1) - d_list.offset_at(idx);
    auto const num_windows = size_row > ngrams ? size_row - ngrams + 1 : 1;
    return cudf::detail::div_rounding_up_safe(num_windows, section_windows);
  };
  auto const sections_itr =
    cuda::transform_iterator(cuda::counting_iterator<cudf::size_type>{0}, sections_fn);
  auto const blocks     = make_block_mapping(sections_itr, num_rows, stream, mr);
  auto const num_blocks = blocks.num_blocks;

  // rows processed by multiple blocks use atomic-min and so require initializing to max
  if (num_blocks > num_rows) {
    thrust::fill(cudf::detail::exec_policy_nosync(stream, mr),
                 d_results,
                 d_results + results->size(),
                 cuda::std::numeric_limits<hash_value_type>::max());
  }

  auto const param_count = static_cast<cudf::size_type>(parameter_a.size());
  // includes padding for aligning the staged bytes
  constexpr auto ngrams_stage_shmem =
    ngrams_stage_offsets * static_cast<cudf::size_type>(sizeof(int32_t)) +
    static_cast<cudf::size_type>(sizeof(uint4)) + ngrams_stage_bytes;
  auto launch = [&]<cudf::size_type ppt>() {
    static_assert(
      fused_shmem_size<hash_value_type, ppt>(block_size, ngrams_stage_shmem) <= 48 * 1024,
      "minhash_ngrams_fused_kernel shared memory exceeds the default 48KB limit");
    auto const shmem_size = fused_shmem_size<hash_value_type, ppt>(
      max_param_groups<hash_value_type, ppt>(param_count), ngrams_stage_shmem);
    minhash_ngrams_fused_kernel<HashFunction, hash_value_type, ppt>
      <<<num_blocks, block_size, shmem_size, stream.get()>>>(
        cudf::lists_column_device_view(*d_input),
        blocks.mapping(),
        seed,
        ngrams,
        parameter_a,
        parameter_b,
        d_results);
  };
  if (ngrams_use_small_params(param_count)) {
    launch.template operator()<ngrams_small_params_per_thread>();
  } else {
    launch.template operator()<ngrams_params_per_thread>();
  }
  CUDF_CUDA_TRY(cudaGetLastError());

  return results;
}

/**
 * @brief Returns the memory resources for building the lists column before
 * `purge_nonempty_nulls` is applied
 *
 * If the input has nulls, the lists column is copied by `purge_nonempty_nulls`
 * and so the initial column (including the hashes child) is only temporary.
 */
cudf::memory_resources list_build_mr(cudf::column_view const& input, cudf::memory_resources mr)
{
  return input.has_nulls() ? mr.as_temporary() : mr;
}

std::unique_ptr<cudf::column> build_list_result(cudf::column_view const& input,
                                                std::unique_ptr<cudf::column>&& hashes,
                                                cudf::size_type seeds_size,
                                                cuda::stream_ref stream,
                                                cudf::memory_resources mr)
{
  // build the offsets for the output lists column
  auto const list_mr = list_build_mr(input, mr);
  auto const zero    = cudf::numeric_scalar<cudf::size_type>(0, true, stream, mr.as_temporary());
  auto const size =
    cudf::numeric_scalar<cudf::size_type>(seeds_size, true, stream, mr.as_temporary());
  auto offsets = cudf::detail::sequence(input.size() + 1, zero, size, stream, list_mr);
  hashes->set_null_mask(cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream, list_mr),
                        0);  // children have no nulls

  // build the lists column from the offsets and the hashes
  auto result = make_lists_column(input.size(),
                                  std::move(offsets),
                                  std::move(hashes),
                                  input.null_count(),
                                  cudf::detail::copy_bitmask(input, stream, list_mr));
  // expect this condition to be very rare
  if (input.has_nulls()) {
    result = cudf::detail::purge_nonempty_nulls(result->view(), stream, mr);
  }
  return result;
}
}  // namespace

std::unique_ptr<cudf::column> minhash(cudf::strings_column_view const& input,
                                      uint32_t seed,
                                      cudf::device_span<uint32_t const> parameter_a,
                                      cudf::device_span<uint32_t const> parameter_b,
                                      cudf::size_type width,
                                      cuda::stream_ref stream,
                                      cudf::memory_resources mr)
{
  using HashFunction = cudf::hashing::detail::MurmurHash3_x86_32<cudf::string_view>;
  auto hashes        = detail::minhash_fn<HashFunction>(
    input, seed, parameter_a, parameter_b, width, stream, list_build_mr(input.parent(), mr));
  return build_list_result(input.parent(), std::move(hashes), parameter_a.size(), stream, mr);
}

std::unique_ptr<cudf::column> minhash_ngrams(cudf::lists_column_view const& input,
                                             cudf::size_type ngrams,
                                             uint32_t seed,
                                             cudf::device_span<uint32_t const> parameter_a,
                                             cudf::device_span<uint32_t const> parameter_b,
                                             cuda::stream_ref stream,
                                             cudf::memory_resources mr)
{
  using HashFunction = cudf::hashing::detail::MurmurHash3_x86_32<cudf::string_view>;
  auto hashes        = detail::minhash_ngrams_fn<HashFunction>(
    input, ngrams, seed, parameter_a, parameter_b, stream, list_build_mr(input.parent(), mr));
  return build_list_result(input.parent(), std::move(hashes), parameter_a.size(), stream, mr);
}

std::unique_ptr<cudf::column> minhash64(cudf::strings_column_view const& input,
                                        uint64_t seed,
                                        cudf::device_span<uint64_t const> parameter_a,
                                        cudf::device_span<uint64_t const> parameter_b,
                                        cudf::size_type width,
                                        cuda::stream_ref stream,
                                        cudf::memory_resources mr)
{
  using HashFunction = cudf::hashing::detail::MurmurHash3_x64_128<cudf::string_view>;
  auto hashes        = detail::minhash_fn<HashFunction>(
    input, seed, parameter_a, parameter_b, width, stream, list_build_mr(input.parent(), mr));
  return build_list_result(input.parent(), std::move(hashes), parameter_a.size(), stream, mr);
}

std::unique_ptr<cudf::column> minhash64_ngrams(cudf::lists_column_view const& input,
                                               cudf::size_type ngrams,
                                               uint64_t seed,
                                               cudf::device_span<uint64_t const> parameter_a,
                                               cudf::device_span<uint64_t const> parameter_b,
                                               cuda::stream_ref stream,
                                               cudf::memory_resources mr)
{
  using HashFunction = cudf::hashing::detail::MurmurHash3_x64_128<cudf::string_view>;
  auto hashes        = detail::minhash_ngrams_fn<HashFunction>(
    input, ngrams, seed, parameter_a, parameter_b, stream, list_build_mr(input.parent(), mr));
  return build_list_result(input.parent(), std::move(hashes), parameter_a.size(), stream, mr);
}

}  // namespace detail

std::unique_ptr<cudf::column> minhash(cudf::strings_column_view const& input,
                                      uint32_t seed,
                                      cudf::device_span<uint32_t const> parameter_a,
                                      cudf::device_span<uint32_t const> parameter_b,
                                      cudf::size_type width,
                                      cuda::stream_ref stream,
                                      cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  return detail::minhash(input, seed, parameter_a, parameter_b, width, stream, mr);
}

std::unique_ptr<cudf::column> minhash_ngrams(cudf::lists_column_view const& input,
                                             cudf::size_type ngrams,
                                             uint32_t seed,
                                             cudf::device_span<uint32_t const> parameter_a,
                                             cudf::device_span<uint32_t const> parameter_b,
                                             cuda::stream_ref stream,
                                             cudf::memory_resources mr)

{
  CUDF_FUNC_RANGE();
  return detail::minhash_ngrams(input, ngrams, seed, parameter_a, parameter_b, stream, mr);
}

std::unique_ptr<cudf::column> minhash64(cudf::strings_column_view const& input,
                                        uint64_t seed,
                                        cudf::device_span<uint64_t const> parameter_a,
                                        cudf::device_span<uint64_t const> parameter_b,
                                        cudf::size_type width,
                                        cuda::stream_ref stream,
                                        cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  return detail::minhash64(input, seed, parameter_a, parameter_b, width, stream, mr);
}

std::unique_ptr<cudf::column> minhash64_ngrams(cudf::lists_column_view const& input,
                                               cudf::size_type ngrams,
                                               uint64_t seed,
                                               cudf::device_span<uint64_t const> parameter_a,
                                               cudf::device_span<uint64_t const> parameter_b,
                                               cuda::stream_ref stream,
                                               cudf::memory_resources mr)

{
  CUDF_FUNC_RANGE();
  return detail::minhash64_ngrams(input, ngrams, seed, parameter_a, parameter_b, stream, mr);
}

}  // namespace nvtext
