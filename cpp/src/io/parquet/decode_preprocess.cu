/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "delta_binary.cuh"
#include "io/utilities/column_buffer.hpp"
#include "page_decode.cuh"
#include "page_state_composed.cuh"
#include "reader_impl_chunking_utils.cuh"

#include <cudf/detail/nvtx/ranges.hpp>
#include <cudf/hashing/detail/default_hash.cuh>

#include <cooperative_groups.h>
#include <cuda/barrier>
#include <cuda/std/algorithm.min.h>
#include <cuda/std/bit>
#include <cuda/std/iterator>
#include <cuda/std/limits>

namespace cudf::io::parquet::detail {

namespace cg = cooperative_groups;

namespace {

// # of threads we're decoding with
constexpr int preprocess_block_size   = 512;
constexpr int level_decode_block_size = 128;

/**
 * @brief The page and chunk fields that `InitLevelSection`, `is_nullable` and `maybe_has_nulls`
 * read, referenced in global memory.
 *
 * Using this struct provides a way to access these data directly from global memory in kernels that
 * only use a small subset where the full load to shared memory in `setup_local_page_info` does not
 * pay for itself.
 */
struct flat_nz_map_page_view {
  // References rather than `page_decode_setup_state`, which holds copies of the page and chunk.
  struct {
    PageInfo const& page;
    ColumnChunkDesc const& col;
  } setup;
  page_decode_stream_state stream;
  // A malformed level section is reported by the decode kernel, which parses the same header.
  __device__ void set_error_code(decode_error) {}
};

/**
 * @brief Computes the nz map for each page, one block per page.
 *
 * Walks the page's already-decoded definition levels once, writing
 *  - the output column's null mask for the rows this page contributes
 *  - `nz_idx[rank] = input position of the rank-th valid value`
 *  - `nz_count`.
 * The matching decode kernel reads that map so it can skip walking levels.
 *
 * @param[in,out] pages All pages to be processed
 * @param[in] chunks All chunks to be processed
 * @param[in] page_mask Boolean vector indicating which pages need to be processed
 * @param[in] min_row Minimum row index to read
 * @param[in] num_rows Number of rows to read starting from min_row
 */
template <typename level_t>
CUDF_KERNEL void __launch_bounds__(level_decode_block_size)
  precompute_flat_nz_map_kernel(PageInfo* pages,
                                device_span<ColumnChunkDesc const> chunks,
                                cudf::device_span<bool const> page_mask,
                                size_t min_row,
                                size_t num_rows)
{
  constexpr int num_warps = level_decode_block_size / cudf::detail::warp_size;
  // What thread 0 works out from the page for the whole block.
  struct page_setup {
    int first_row;
    int value_limit;
    bitmask_type* valid_map;
    int valid_map_offset;
    bool walk;  // whether the levels need walking; otherwise thread 0 has set `nz_count`
  };
  __shared__ page_setup setup_g;
  __shared__ int warp_valid_counts[num_warps];
  auto const block   = cg::this_thread_block();
  int const page_idx = blockIdx.x;
  int const t        = block.thread_rank();
  PageInfo* const pp = &pages[page_idx];
  if (!pp->has_nz_map(nz_map_kind::DELTA_FLAT)) { return; }
  if (page_mask.size() > 0 and not page_mask[page_idx]) { return; }

  if (t == 0) {
    setup_g.walk     = false;
    auto const& page = *pp;
    auto const& col  = chunks[page.chunk_idx];
    // Pages outside the read keep `nz_count` unset, as the decode kernel skips them too.
    if ((page.flags & PAGEINFO_FLAGS_DICTIONARY) == 0 and
        page_has_rows_to_process(page, col.start_row, min_row, num_rows, false)) {
      // The same row range `setup_local_page_info` computes for a flat column.
      size_t const page_start_row = col.start_row + page.chunk_row;
      size_t const end_row        = min_row + num_rows;
      int const first_row         = page_start_row >= min_row ? 0 : min_row - page_start_row;
      int const page_rows         = cuda::std::min(static_cast<size_t>(page.num_rows - first_row),
                                           end_row - (page_start_row + first_row));
      // The per-page level buffers are slices of a shared allocation, and bounds preprocessing
      // sizes each buffer to only the values inside the requested row range, so for a sliced read
      // it holds fewer than the page contains; scanning past `num_decoded_level_values` reads the
      // next page's levels. A required page has no level streams at all, so zero is its normal
      // state and the whole page is in range.
      int const decoded_value_limit =
        page.num_decoded_level_values > 0
          ? cuda::std::min(page.num_input_values, page.num_decoded_level_values)
          : page.num_input_values;
      // `first_row` needs no clamp against `decoded_value_limit`: the level buffer is sized over
      // the pass's row range and a read's range is a subrange of it, so the rows asked for are
      // always within the levels decoded. The decode kernel places its output with the same value.
      int const value_limit = cuda::std::min(decoded_value_limit, first_row + page_rows);

      // Parse the start of the level sections to see whether the page can have nulls.
      flat_nz_map_page_view view{{page, col}};
      bool has_nulls = false;
      if (is_nullable(&view) and page.num_input_values > 0) {
        uint8_t const* cur       = page.page_data;
        uint8_t const* const end = cur + page.uncompressed_page_size;
        cur += InitLevelSection(&view, cur, end, level_type::REPETITION);
        InitLevelSection(&view, cur, end, level_type::DEFINITION);
        has_nulls = maybe_has_nulls(&view);
      }

      auto const* def = page.lvl_decode_buf[level_type::DEFINITION];
      if (not has_nulls) {
        // A page with no nulls has the identity rank map, which the decode kernels synthesize
        // from a null `nz_idx`.
        pp->nz_map->nz_count = value_limit;
      } else if (def == nullptr) {
        // An optional page that contributes no rows to this read gets no level buffer.
        pp->nz_map->nz_count = 0;
      } else {
        // The leaf's validity, offset to the page's first output row as `setup_local_page_info`
        // does for a flat column.
        size_t const output_offset = page_start_row >= min_row ? page_start_row - min_row : 0;
        bitmask_type* valid_map    = nullptr;
        if (col.column_data_base != nullptr) {
          valid_map = col.valid_map_base[col.max_nesting_depth - 1];
          if (valid_map != nullptr) { valid_map += output_offset >> 5; }
        }
        setup_g = {first_row, value_limit, valid_map, static_cast<int>(output_offset & 0x1f), true};
      }
    }
  }
  block.sync();
  if (not setup_g.walk) { return; }

  auto const* def = reinterpret_cast<level_t const*>(pp->lvl_decode_buf[level_type::DEFINITION]);
  // `store_validity` writes through a global `bitmask_type*` that the compiler cannot prove does
  // not alias `setup_g`, so these would reload from shared memory every iteration unless set here.
  int const first_row         = setup_g.first_row;
  int const value_limit       = setup_g.value_limit;
  auto* const valid_map       = setup_g.valid_map;
  auto const valid_map_offset = setup_g.valid_map_offset;

  auto* const nz_idx = pp->nz_map->nz_idx;
  int const lane     = t % cudf::detail::warp_size;
  int const warp_id  = t / cudf::detail::warp_size;
  int valid_count    = 0;

  // The last tile advances only by the values left, so `value_base` stops at `value_limit` and
  // cannot overflow when `value_limit` is near INT_MAX.
  for (int value_base = 0; value_base < value_limit;
       value_base += cuda::std::min(int{level_decode_block_size}, value_limit - value_base)) {
    int const value_pos   = value_base + t;
    int const is_valid    = value_pos < value_limit && def[value_pos] > 0;
    auto const valid_mask = ballot(is_valid);

    // Write the output column's null mask, which only requires the ballot. Queuing the write here
    // allows us to submit the write operation before the synchronizations below.
    {
      bool const in_output   = value_pos >= first_row && value_pos < value_limit;
      auto const output_mask = ballot(in_output);
      // `countr_zero` is `warp_size` on an empty mask, which is what rejects a warp with no lane
      // in range.
      int const write_start = cuda::std::countr_zero(output_mask);
      if (write_start < cudf::detail::warp_size && lane == 0 && valid_map != nullptr) {
        int const write_end = cuda::std::bit_width(output_mask);
        store_validity(valid_map_offset + value_base + (t - lane) + write_start - first_row,
                       valid_map,
                       valid_mask >> write_start,
                       write_end - write_start);
      }
    }

    // The ballot already carries every rank in the warp, so the block-wide exclusive sum is a
    // popcount plus a four-element scan, with no shuffle chain and no block scan temp storage.
    if (lane == 0) { warp_valid_counts[warp_id] = cuda::std::popcount(valid_mask); }
    block.sync();
    int warp_prefix       = 0;
    int block_valid_count = 0;
    for (int w = 0; w < num_warps; ++w) {
      if (w < warp_id) { warp_prefix += warp_valid_counts[w]; }
      block_valid_count += warp_valid_counts[w];
    }
    int const thread_valid_count =
      warp_prefix + cuda::std::popcount(valid_mask & ((1u << lane) - 1));

    if (is_valid) { nz_idx[valid_count + thread_valid_count] = value_pos; }
    valid_count += block_valid_count;
    // This sync ensures that a warp reaching iteration i+1 does not overwrite its
    // `warp_valid_counts` entry while another warp is still on iteration i, summing those entries
    // above.
    block.sync();
  }

  // The page's valid count.
  if (t == 0) { pp->nz_map->nz_count = valid_count; }
}

/**
 * @brief Computes the nz map for each page of a struct column, one block per page.
 *
 * Walks the page's already-decoded definition levels once, writing
 *  - the null mask of every nesting depth for the rows this page contributes; depth d is valid
 *    where the definition level is at least that depth's `max_def_level`
 *  - each depth's null count to `page_nz_map::level_null_counts`
 *  - `nz_idx[rank] = input position of the rank-th value that reaches the leaf`, and `nz_count`.
 * The column has no repetition levels, so each value is one row and the rank map indexes it as for
 * a flat column.
 *
 * @param[in,out] pages All pages to be processed
 * @param[in] chunks All chunks to be processed
 * @param[in] page_mask Boolean vector indicating which pages need to be processed
 * @param[in] min_row Minimum row index to read
 * @param[in] num_rows Number of rows to read starting from min_row
 */
template <typename level_t>
CUDF_KERNEL void __launch_bounds__(level_decode_block_size)
  precompute_struct_nz_map_kernel(PageInfo* pages,
                                  device_span<ColumnChunkDesc const> chunks,
                                  cudf::device_span<bool const> page_mask,
                                  size_t min_row,
                                  size_t num_rows)
{
  constexpr int num_warps = level_decode_block_size / cudf::detail::warp_size;
  __shared__ __align__(16) full_page_decode_state state_g;
  __shared__ int warp_valid_counts[num_warps];
  auto const block   = cg::this_thread_block();
  int const page_idx = blockIdx.x;
  int const t        = block.thread_rank();
  PageInfo* const pp = &pages[page_idx];
  if (!pp->has_nz_map(nz_map_kind::DELTA_STRUCT)) { return; }
  if (page_mask.size() > 0 and not page_mask[page_idx]) { return; }

  auto* const s = &state_g;
  if (!setup_local_page_info(
        s, pp, chunks, min_row, num_rows, all_types_filter{}, page_processing_stage::DECODE)) {
    return;
  }

  // The same value range as `precompute_flat_nz_map_kernel` walks.
  int const decoded_value_limit =
    pp->num_decoded_level_values > 0
      ? min(s->setup.page.num_input_values, pp->num_decoded_level_values)
      : s->setup.page.num_input_values;
  int const first_row   = s->setup.first_row;
  int const value_limit = min(decoded_value_limit, first_row + s->setup.num_rows);
  int const num_depths  = s->setup.col.max_nesting_depth;
  auto* const counts    = pp->nz_map->level_null_counts;

  // A page with no nulls keeps the identity map and leaves `counts` unwritten: the DELTA decode
  // kernels see the same `should_process_nulls` and leave every null count at zero.
  if (!should_process_nulls(s)) {
    if (t == 0) { pp->nz_map->nz_count = value_limit; }
    return;
  }

  // An optional page that contributes no rows to this read gets no level buffer.
  auto const* def = reinterpret_cast<level_t const*>(pp->lvl_decode_buf[level_type::DEFINITION]);
  if (def == nullptr) {
    if (t == 0) {
      pp->nz_map->nz_count = 0;
      for (int d = 0; d < num_depths; ++d) {
        counts[d] = 0;
      }
    }
    return;
  }

  auto* const nesting_info = s->nesting.nesting_info;
  auto* const nz_idx       = pp->nz_map->nz_idx;
  int const lane           = t % cudf::detail::warp_size;
  int const warp_id        = t / cudf::detail::warp_size;
  int valid_count          = 0;

  // The last tile advances only by the values left, so `value_base` stops at `value_limit` and
  // cannot overflow when `value_limit` is near INT_MAX.
  for (int value_base = 0; value_base < value_limit;
       value_base += cuda::std::min(int{level_decode_block_size}, value_limit - value_base)) {
    int const value_pos    = value_base + t;
    bool const in_page     = value_pos < value_limit;
    int const def_level    = in_page ? static_cast<int>(def[value_pos]) : -1;
    auto const output_mask = ballot(in_page && value_pos >= first_row);
    // `countr_zero` is `warp_size` on an empty mask, which is what rejects a warp with no lane in
    // range.
    int const write_start = cuda::std::countr_zero(output_mask);
    int const write_end   = cuda::std::bit_width(output_mask);

    // Write each depth's null mask and count its nulls.
    uint32_t valid_mask = 0;
    for (int d = 0; d < num_depths; ++d) {
      auto& ni   = nesting_info[d];
      valid_mask = ballot(def_level >= ni.max_def_level);
      if (write_start < cudf::detail::warp_size && lane == 0) {
        if (ni.valid_map != nullptr) {
          store_validity(ni.valid_map_offset + (value_base + (t - lane) + write_start - first_row),
                         ni.valid_map,
                         valid_mask >> write_start,
                         write_end - write_start);
        }
        // `atomicAdd` because lane 0 of every warp adds to the same count. `nesting_info` is in
        // shared memory, or in global memory when the column is too deep to cache.
        int const nulls = cuda::std::popcount(output_mask & ~valid_mask);
        if (nulls > 0) { atomicAdd(&ni.null_count, nulls); }
      }
    }

    // The last depth is the leaf, whose mask selects the values the rank map indexes.
    auto const leaf_mask = valid_mask;
    bool const is_valid  = (leaf_mask >> lane) & 1;
    if (lane == 0) { warp_valid_counts[warp_id] = cuda::std::popcount(leaf_mask); }
    block.sync();
    int warp_prefix       = 0;
    int block_valid_count = 0;
    for (int w = 0; w < num_warps; ++w) {
      if (w < warp_id) { warp_prefix += warp_valid_counts[w]; }
      block_valid_count += warp_valid_counts[w];
    }
    int const thread_valid_count =
      warp_prefix + cuda::std::popcount(leaf_mask & ((1u << lane) - 1));

    if (is_valid) { nz_idx[valid_count + thread_valid_count] = value_pos; }
    valid_count += block_valid_count;
    block.sync();
  }

  // The loop's trailing barrier orders every warp's null-count atomics before this read.
  if (t == 0) {
    pp->nz_map->nz_count = valid_count;
    for (int d = 0; d < num_depths; ++d) {
      counts[d] = nesting_info[d].null_count;
    }
  }
}

using unused_state_buf = page_state_buffers_s<0, 0, 0>;

/**
 * @brief Update output column sizes for every nesting level based on a batch
 * of incoming decoded definition and repetition level values.
 *
 * If bounds_set is true, computes skipped_values and skipped_leaf_values for the
 * page to indicate where we need to skip to based on min/max row.
 *
 * Operates at thread block level.
 *
 * @param s The local page info
 * @param target_value_count The target value count to process up to
 * @param rep Repetition level buffer
 * @param def Definition level buffer
 * @param bounds_set Boolean indicating whether min/max row bounds have been set
 * @param block The cooperative thread block
 */
template <typename level_t>
__device__ void update_page_sizes(auto* s,
                                  int target_value_count,
                                  level_t const* const rep,
                                  level_t const* const def,
                                  bool bounds_set,
                                  cg::thread_block const& block)
{
  // max nesting depth of the column
  int const max_depth          = s->setup.col.max_nesting_depth;
  int const t                  = block.thread_rank();
  constexpr int num_warps      = preprocess_block_size / cudf::detail::warp_size;
  constexpr int max_batch_size = num_warps * cudf::detail::warp_size;

  using block_reduce = cub::BlockReduce<int, preprocess_block_size>;
  using block_scan   = cub::BlockScan<int, preprocess_block_size>;
  __shared__ union {
    typename block_reduce::TempStorage reduce_storage;
    typename block_scan::TempStorage scan_storage;
  } temp_storage;

  // how many input level values we've processed in the page so far
  int value_count = s->progress.input_value_count;
  // how many rows we've processed in the page so far
  int row_count = s->progress.input_row_count;
  // how many leaf values we've processed in the page so far
  int leaf_count = s->progress.input_leaf_count;
  // whether or not we need to continue checking for the first row
  bool skipped_values_set = s->setup.page.skipped_values >= 0;

  while (value_count < target_value_count) {
    int const batch_size =
      cuda::std::min<int32_t>(max_batch_size, target_value_count - value_count);

    // start/end depth
    int start_depth, end_depth, d;
    get_nesting_bounds<level_t>(
      start_depth, end_depth, d, s, rep, def, value_count, value_count + batch_size, t);

    // is this thread within row bounds? in the non skip_rows/num_rows case this will always
    // be true.
    int in_row_bounds = 1;

    // if we are in the skip_rows/num_rows case, we need to check against these limits
    if (bounds_set) {
      // get absolute thread row index
      int const is_new_row = start_depth == 0;
      int thread_row_count, block_row_count;
      block_scan(temp_storage.scan_storage)
        .InclusiveSum(is_new_row, thread_row_count, block_row_count);
      block.sync();

      // get absolute thread leaf index
      int const is_new_leaf = (d >= s->nesting.nesting_info[max_depth - 1].max_def_level);
      int thread_leaf_count, block_leaf_count;
      block_scan(temp_storage.scan_storage)
        .InclusiveSum(is_new_leaf, thread_leaf_count, block_leaf_count);
      block.sync();

      // if this thread is in row bounds
      int const row_index = (thread_row_count + row_count) - 1;
      in_row_bounds       = (row_index >= s->progress.row_index_lower_bound) &&
                      (row_index < (s->setup.first_row + s->setup.num_rows));

      // if we have not set skipped values yet, see if we found the first in-bounds row
      if (!skipped_values_set) {
        int local_count, global_count;
        block_scan(temp_storage.scan_storage)
          .InclusiveSum(in_row_bounds, local_count, global_count);
        block.sync();

        // we found it
        if (global_count > 0) {
          // this is the thread that represents the first row.
          if (local_count == 1 && in_row_bounds) {
            s->setup.page.skipped_values = value_count + t;
            s->setup.page.skipped_leaf_values =
              leaf_count + (is_new_leaf ? thread_leaf_count - 1 : thread_leaf_count);
          }
          skipped_values_set = true;
        }
      }

      row_count += block_row_count;
      leaf_count += block_leaf_count;
    }

    // increment value counts across all nesting depths
    for (int s_idx = 0; s_idx < max_depth; s_idx++) {
      int const in_nesting_bounds = (s_idx >= start_depth && s_idx <= end_depth && in_row_bounds);
      int const count = block_reduce(temp_storage.reduce_storage).Sum(in_nesting_bounds);
      block.sync();
      if (!t) {
        PageNestingInfo* pni = &s->setup.page.nesting[s_idx];
        pni->batch_size += count;
      }
    }

    value_count += batch_size;
  }

  // update final outputs
  if (!t) {
    s->progress.input_value_count = value_count;

    // only used in the skip_rows/num_rows case
    s->progress.input_leaf_count = leaf_count;
    s->progress.input_row_count  = row_count;
  }

  block.sync();
}

/**
 * @brief Updates size information for a pruned page across all nesting levels
 *
 * @param[in,out] page The page to compute sizes for
 * @param[in] state The local page info
 * @param[in] has_repetition Whether the page has repetition
 * @param[in] is_base_pass Whether this is the base pass
 * @param[in] block The current thread block cooperative group
 */
__device__ void compute_page_sizes_for_pruned_pages(PageInfo* page,
                                                    auto* const state,
                                                    bool has_repetition,
                                                    bool is_base_pass,
                                                    cg::thread_block const& block)
{
  auto const max_depth = page->num_output_nesting_levels;
  // Return early if no repetition and max depth is 1
  if (not has_repetition and max_depth == 1) {
    if (!block.thread_rank()) {
      if (is_base_pass) { page->nesting[0].size = page->num_rows; }
      page->nesting[0].batch_size = state->setup.num_rows;
    }
    return;
  }

  // Use warp 0 to set nesting size information for all depths
  auto const warp = cg::tiled_partition<cudf::detail::warp_size>(block);
  if (warp.meta_group_rank() == 0) {
    auto list_depth = 0;
    // Find the depth of the first list
    if (has_repetition) {
      auto depth = 0;
      while (depth < max_depth) {
        auto const thread_depth = depth + warp.thread_rank();
        auto const is_list =
          thread_depth < max_depth and page->nesting[thread_depth].type == type_id::LIST;
        uint32_t const list_mask = warp.ballot(is_list);
        if (list_mask != 0) {
          auto const first_list_lane = cuda::std::countr_zero(list_mask);
          list_depth                 = warp.shfl(thread_depth, first_list_lane);
          break;
        }
        depth += warp.size();
      }
      // Zero out size information for all depths beyond the first list depth
      for (auto depth = list_depth + 1 + warp.thread_rank(); depth < max_depth;
           depth += warp.size()) {
        if (is_base_pass) { page->nesting[depth].size = 0; }
        page->nesting[depth].batch_size = 0;
      }
    }
    // Write size information for all depths up to the list depth
    for (auto depth = warp.thread_rank(); depth < list_depth; depth += warp.size()) {
      if (is_base_pass) { page->nesting[depth].size = page->num_rows; }
      page->nesting[depth].batch_size = state->setup.num_rows;
    }
    // Write size information at the list depth (zero if no list)
    if (warp.thread_rank() == 0) {
      if (is_base_pass) { page->nesting[list_depth].size = page->num_rows; }
      page->nesting[list_depth].batch_size = state->setup.num_rows;
    }
  }
}

/**
 * @brief Kernel for computing per-page column size information for all nesting levels.
 *
 * This function will write out the size field for each level of nesting.
 *
 * @param pages List of pages
 * @param chunks List of column chunks
 * @param min_row Row index to start reading at
 * @param num_rows Maximum number of rows to read. Pass as INT_MAX to guarantee reading all rows
 * @param is_base_pass Whether or not this is the base pass.  We first have to compute
 * the full size information of every page before we come through in a second (trim) pass
 * to determine what subset of rows in this page we should be reading
 * @param compute_string_sizes Whether or not we should be computing string sizes
 * (PageInfo::str_bytes) as part of the pass
 */
template <typename level_t>
CUDF_KERNEL void __launch_bounds__(preprocess_block_size)
  compute_page_sizes_kernel(PageInfo* pages,
                            device_span<ColumnChunkDesc const> chunks,
                            device_span<bool const> page_mask,
                            size_t min_row,
                            size_t num_rows,
                            bool is_base_pass)
{
  __shared__ __align__(16) full_page_decode_state state_g;

  auto* const s      = &state_g;
  auto const block   = cg::this_thread_block();
  int const page_idx = cg::this_grid().block_rank();
  int const t        = block.thread_rank();
  PageInfo* pp       = &pages[page_idx];

  // whether or not we have repetition levels (lists)
  bool has_repetition = chunks[pp->chunk_idx].max_level[level_type::REPETITION] > 0;

  // setup page info
  if (!setup_local_page_info(
        s, pp, chunks, min_row, num_rows, all_types_filter{}, page_processing_stage::PREPROCESS)) {
    return;
  }

  // Return early if this page is pruned
  if (not page_mask.empty() and not page_mask[page_idx]) {
    return compute_page_sizes_for_pruned_pages(pp, s, has_repetition, is_base_pass, block);
  }

  // - if this is a flat hierarchy (no lists), we don't need
  // to do the expensive work of traversing the level data to determine sizes.  we can just compute
  // it directly.
  if (!has_repetition) {
    int depth = 0;
    while (depth < s->setup.page.num_output_nesting_levels) {
      auto const thread_depth = depth + t;
      if (thread_depth < s->setup.page.num_output_nesting_levels) {
        if (is_base_pass) { pp->nesting[thread_depth].size = pp->num_input_values; }
        pp->nesting[thread_depth].batch_size = pp->num_input_values;
      }
      depth += block.size();
    }
    return;
  }

  // in the trim pass, for anything with lists, we only need to fully process bounding pages (those
  // at the beginning or the end of the row bounds)
  if (!is_base_pass &&
      !is_bounds_page(s->setup.page, s->setup.col.start_row, min_row, num_rows, has_repetition)) {
    int depth = 0;
    while (depth < s->setup.page.num_output_nesting_levels) {
      auto const thread_depth = depth + t;
      if (thread_depth < s->setup.page.num_output_nesting_levels) {
        // if we are not a bounding page (as checked above) then we are either
        // returning all rows/values from this page, or 0 of them
        pp->nesting[thread_depth].batch_size =
          (s->setup.num_rows == 0 &&
           !is_page_contained(s->setup.page, s->setup.col.start_row, min_row, num_rows))
            ? 0
            : pp->nesting[thread_depth].size;
      }
      depth += block.size();
    }
    return;
  }

  // zero sizes
  int depth = 0;
  while (depth < s->setup.page.num_output_nesting_levels) {
    auto const thread_depth = depth + t;
    if (thread_depth < s->setup.page.num_output_nesting_levels) {
      s->setup.page.nesting[thread_depth].batch_size = 0;
    }
    depth += blockDim.x;
  }

  auto* const rep          = reinterpret_cast<level_t*>(pp->lvl_decode_buf[level_type::REPETITION]);
  bool const process_nulls = should_process_nulls(s);
  level_t* const def       = !process_nulls
                               ? nullptr
                               : reinterpret_cast<level_t*>(pp->lvl_decode_buf[level_type::DEFINITION]);

  if (!t) {
    s->setup.page.skipped_values      = -1;
    s->setup.page.skipped_leaf_values = 0;
    s->progress.input_row_count       = 0;
    s->progress.input_value_count     = 0;

    // in the base pass, we're computing the number of rows, make sure we visit absolutely
    // everything
    if (is_base_pass) {
      s->setup.first_row                = 0;
      s->setup.num_rows                 = cuda::std::numeric_limits<int32_t>::max();
      s->progress.row_index_lower_bound = -1;
    }
  }

  block.sync();

  // update_page_sizes
  update_page_sizes<level_t>(s, s->setup.page.num_input_values, rep, def, !is_base_pass, block);

  // update output results:
  // - real number of rows for the whole page
  // - nesting sizes for the whole page
  // - skipped value information for trimmed pages
  // - string bytes
  if (is_base_pass) {
    // nesting level 0 is the root column, so the size is also the # of rows
    if (!t) { pp->num_rows = s->setup.page.nesting[0].batch_size; }

    // store off this batch size as the "full" size
    int depth = 0;
    while (depth < s->setup.page.num_output_nesting_levels) {
      auto const thread_depth = depth + t;
      if (thread_depth < s->setup.page.num_output_nesting_levels) {
        pp->nesting[thread_depth].size = pp->nesting[thread_depth].batch_size;
      }
      depth += block.size();
    }
  }

  if (!t) {
    pp->skipped_values      = s->setup.page.skipped_values;
    pp->skipped_leaf_values = s->setup.page.skipped_leaf_values;
  }
}

/**
 * @brief Kernel for preprocessing definition and repetition levels
 *
 * This kernel decodes definition and repetition levels for all pages in advance,
 * storing them in the pre-allocated level decode buffers. This allows other
 * kernels to skip RLE decoding and directly access the decoded levels.
 *
 * @param pages List of pages
 * @param chunks List of column chunks
 * @param page_mask Boolean vector indicating which pages need to be processed
 * @param min_row Minimum row index to read
 * @param num_rows Number of rows to read starting from min_row
 */
#pragma nv_diag_suppress static_var_with_dynamic_init
template <typename level_t, int level_decode_block_size>
CUDF_KERNEL void __launch_bounds__(level_decode_block_size)
  preprocess_levels_kernel(PageInfo* pages,
                           device_span<ColumnChunkDesc const> chunks,
                           cudf::device_span<bool const> page_mask,
                           size_t min_row,
                           size_t num_rows)
{
  __shared__ __align__(16) level_scan_state state_g;

  auto* const s      = &state_g;
  auto const block   = cg::this_thread_block();
  int const page_idx = blockIdx.x;
  int const t        = block.thread_rank();
  PageInfo* pp       = &pages[page_idx];

  // Return early if this page is pruned
  if (not page_mask.empty() and not page_mask[page_idx]) { return; }

  // setup page info - use all_types_filter since we need to preprocess levels for all page types
  if (!setup_local_page_info(
        s, pp, chunks, min_row, num_rows, all_types_filter{}, page_processing_stage::PREPROCESS)) {
    return;
  }

  // whether or not we have repetition levels (lists)
  bool const has_repetition = chunks[pp->chunk_idx].max_level[level_type::REPETITION] > 0;

  // Each page is decoded by two blocks where blockIdx.y maps to def/rep level
  int const stream_id = blockIdx.y;

  // The chunked-expand rle_stream does not need a shared-memory ring buffer of
  // run headers; it parses runs directly into per-chunk tables, so we
  // default-construct the decoder here.
  static constexpr int max_output_values = cuda::std::numeric_limits<int>::max();
  using decoder_stream_t = rle_stream_chunked<level_t, level_decode_block_size, max_output_values>;

  // Shared-memory staging scratch for the encoded level streams. Level streams
  // for a page are usually small (definition/repetition levels are dominated by
  // short RLE runs), and their serial run-header parse is latency-bound on
  // dependent global loads. Staging the bytes into shared memory once removes
  // that latency from fill_run_batch(). Streams larger than the per-stream
  // budget fall back to parsing from global with no behavior change.
  __shared__ __align__(16) uint8_t stage[decoder_stream_t::smem_stage_size];
  __shared__ cuda::barrier<cuda::thread_scope_block> copy_barrier;

  // Determine how many values need to be decoded
  size_t const num_to_decode =
    precompute_page_num_values_in_range(*pp, chunks[pp->chunk_idx], min_row, num_rows);
  if (num_to_decode == 0) { return; }

  // Skip if this block's stream is absent for this page.
  bool const process_nulls = should_process_nulls(s);
  if (stream_id == level_type::REPETITION && !has_repetition) { return; }
  if (stream_id == level_type::DEFINITION && !process_nulls) { return; }

  // Dispatch to the level stream this block owns.
  auto* const out = reinterpret_cast<level_t*>(pp->lvl_decode_buf[stream_id]);

  decoder_stream_t decoder{};
  cg::invoke_one(block, [&]() { init(&copy_barrier, block.size()); });
  block.sync();
  decoder.init(block,
               s->setup.col.level_bits[stream_id],
               s->stream.abs_lvl_start[stream_id],
               s->stream.abs_lvl_end[stream_id],
               out,
               num_to_decode,
               stage,
               &copy_barrier,
               decoder_stream_t::smem_stage_size);
  copy_barrier.arrive_and_wait();
  decoder.decode_next(t, num_to_decode);
}

}  // anonymous namespace

/**
 * @copydoc cudf::io::parquet::gpu::compute_page_sizes
 */
void compute_page_sizes(cudf::detail::hostdevice_span<PageInfo> pages,
                        cudf::detail::hostdevice_span<ColumnChunkDesc const> chunks,
                        cudf::device_span<bool const> page_mask,
                        size_t min_row,
                        size_t num_rows,
                        bool compute_num_rows,
                        int level_type_size,
                        cuda::stream_ref stream)
{
  CUDF_FUNC_RANGE();

  if (pages.size() == 0) { return; }

  dim3 dim_block(preprocess_block_size, 1);
  dim3 dim_grid(pages.size(), 1);  // 1 threadblock per page

  // computes:
  // PageNestingInfo::size for each level of nesting, for each page.
  // This computes the size for the entire page, not taking row bounds into account.
  // If uses_custom_row_bounds is set to true, we have to do a second pass later that "trims"
  // the starting and ending read values to account for these bounds.
  if (level_type_size == 1) {
    compute_page_sizes_kernel<uint8_t><<<dim_grid, dim_block, 0, stream.get()>>>(
      pages.device_ptr(), chunks, page_mask, min_row, num_rows, compute_num_rows);
    CUDF_CUDA_TRY(cudaGetLastError());
  } else {
    compute_page_sizes_kernel<uint16_t><<<dim_grid, dim_block, 0, stream.get()>>>(
      pages.device_ptr(), chunks, page_mask, min_row, num_rows, compute_num_rows);
    CUDF_CUDA_TRY(cudaGetLastError());
  }
}

/**
 * @copydoc cudf::io::parquet::detail::preprocess_levels
 */
void preprocess_levels(cudf::detail::hostdevice_span<PageInfo> pages,
                       cudf::detail::hostdevice_span<ColumnChunkDesc const> chunks,
                       cudf::device_span<bool const> page_mask,
                       size_t min_row,
                       size_t num_rows,
                       int level_type_size,
                       cuda::stream_ref stream)
{
  CUDF_FUNC_RANGE();

  if (pages.size() == 0) { return; }

  dim3 dim_block(level_decode_block_size, 1);
  dim3 dim_grid(pages.size(), 2);  // 2 threadblocks per page: one per level stream

  if (level_type_size == 1) {
    preprocess_levels_kernel<uint8_t, level_decode_block_size>
      <<<dim_grid, dim_block, 0, stream.get()>>>(
        pages.device_ptr(), chunks, page_mask, min_row, num_rows);
    CUDF_CUDA_TRY(cudaGetLastError());
  } else {
    preprocess_levels_kernel<uint16_t, level_decode_block_size>
      <<<dim_grid, dim_block, 0, stream.get()>>>(
        pages.device_ptr(), chunks, page_mask, min_row, num_rows);
    CUDF_CUDA_TRY(cudaGetLastError());
  }
}

void precompute_nz_map(cudf::detail::hostdevice_span<PageInfo> pages,
                       cudf::detail::hostdevice_span<ColumnChunkDesc const> chunks,
                       cudf::device_span<bool const> page_mask,
                       size_t min_row,
                       size_t num_rows,
                       int level_type_size,
                       bool has_flat_map,
                       bool has_struct_map,
                       cuda::stream_ref stream)
{
  if (pages.size() == 0) { return; }

  dim3 const grid(pages.size(), 1);
  dim3 const block(level_decode_block_size, 1);
  static_assert(level_decode_block_size % cudf::detail::warp_size == 0,
                "level_decode_block_size must be a multiple of the warp size");
  auto launch = [&](auto level_tag) {
    using level_t = decltype(level_tag);
    if (has_flat_map) {
      precompute_flat_nz_map_kernel<level_t><<<grid, block, 0, stream.get()>>>(
        pages.device_ptr(), chunks, page_mask, min_row, num_rows);
    }
    if (has_struct_map) {
      precompute_struct_nz_map_kernel<level_t><<<grid, block, 0, stream.get()>>>(
        pages.device_ptr(), chunks, page_mask, min_row, num_rows);
    }
  };
  if (level_type_size == 1) {
    launch(uint8_t{});
  } else {
    launch(uint16_t{});
  }
  CUDF_CUDA_TRY(cudaGetLastError());
}

}  // namespace cudf::io::parquet::detail
