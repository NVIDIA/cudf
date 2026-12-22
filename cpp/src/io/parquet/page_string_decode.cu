/*
 * SPDX-FileCopyrightText: Copyright (c) 2018-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "delta_binary.cuh"
#include "io/utilities/kernel_error.hpp"
#include "page_decode.cuh"
#include "page_state_composed.cuh"
#include "page_string_utils.cuh"

#include <cudf/detail/algorithms/reduce.cuh>
#include <cudf/detail/utilities/cuda.cuh>
#include <cudf/detail/utilities/execution_env.hpp>
#include <cudf/detail/utilities/integer_utils.hpp>
#include <cudf/detail/utilities/stream_pool.hpp>
#include <cudf/strings/detail/gather.cuh>
#include <cudf/utilities/memory_resource.hpp>

#include <cooperative_groups/reduce.h>
#include <cuda/buffer>
#include <cuda/cmath>
#include <cuda/functional>
#include <cuda/pipeline>
#include <cuda/std/algorithm.max.h>
#include <cuda/std/algorithm.min.h>
#include <cuda/std/cstring>
#include <cuda/std/utility>
#include <cuda/warp>
#include <thrust/transform_scan.h>

#include <bitset>
#include <climits>
#include <cstdint>

namespace cudf::io::parquet::detail {

namespace cg = cooperative_groups;

namespace {

constexpr int preprocess_block_size    = 512;
constexpr int delta_preproc_block_size = 64;
constexpr int delta_length_block_size  = 32;

/**
 * @brief Compute the start and end page value bounds for this page
 *
 * This uses definition and repetition level info to determine the number of valid and null
 * values for the page, taking into account skip_rows/num_rows (if set).
 *
 * @param s The local page info
 * @param min_row Row index to start reading at
 * @param num_rows Maximum number of rows to read
 * @param is_bounds_pg True if this page is clipped
 * @param has_repetition True if the schema is nested
 * @return pair containing start and end value indexes
 * @tparam level_t Type used to store decoded repetition and definition levels
 */
template <typename level_t>
__device__ cuda::std::pair<int, int> page_bounds(
  auto* const s, size_t min_row, size_t num_rows, bool is_bounds_pg, bool has_repetition)
{
  using block_reduce = cub::BlockReduce<int, preprocess_block_size>;
  using block_scan   = cub::BlockScan<int, preprocess_block_size>;
  __shared__ union {
    typename block_reduce::TempStorage reduce_storage;
    typename block_scan::TempStorage scan_storage;
  } temp_storage;

  auto const block = cg::this_thread_block();
  auto const t     = block.thread_rank();

  int const max_depth = s->setup.col.max_nesting_depth;
  int const max_def   = s->nesting.nesting_info[max_depth - 1].max_def_level;

  auto const pp               = &s->setup.page;
  int const actual_num_values = num_values_with_decoded_levels(*pp, s->setup.col);

  // can skip all this if we know there are no nulls
  if (max_def == 0 && !is_bounds_pg) {
    if (t == 0) {
      s->setup.page.num_valids = actual_num_values;
      s->setup.page.num_nulls  = 0;
    }
    return {0, actual_num_values};
  }

  int start_value = 0;
  int end_value   = actual_num_values;

  // get the level data
  bool const process_nulls = should_process_nulls(s);
  auto const def_decode    = reinterpret_cast<level_t*>(pp->lvl_decode_buf[level_type::DEFINITION]);
  auto const rep_decode    = reinterpret_cast<level_t*>(pp->lvl_decode_buf[level_type::REPETITION]);

  // if this is a bounds page, we need to do extra work to find the start and/or end value index
  if (is_bounds_pg) {
    __shared__ int skipped_values;
    __shared__ int skipped_leaf_values;
    __shared__ int last_input_value;
    __shared__ int end_val_idx;

    // need these for skip_rows case
    auto const page_start_row = s->setup.col.start_row + pp->chunk_row;
    auto const max_row        = min_row + num_rows;
    auto const begin_row      = page_start_row >= min_row ? 0 : min_row - page_start_row;
    auto const max_page_rows  = pp->num_rows - begin_row;
    auto const page_rows      = page_start_row + begin_row + max_page_rows <= max_row
                                  ? max_page_rows
                                  : max_row - (page_start_row + begin_row);
    auto end_row              = begin_row + page_rows;
    int row_fudge             = -1;

    // short circuit for no nulls
    if (max_def == 0 && !has_repetition) {
      if (t == 0) {
        pp->num_nulls  = 0;
        pp->num_valids = end_row - begin_row;
      }
      return {begin_row, end_row};
    }

    int row_count           = 0;
    int leaf_count          = 0;
    bool skipped_values_set = false;
    bool end_value_set      = false;

    // If page_start_row >= min_row, then skipped_values is 0 and we don't have to search for
    // start_value. If there's repetition then we've already calculated
    // skipped_values/skipped_leaf_values.
    // TODO(ets): If we hit this condition, and end_row > last row in page, then we can skip
    // more of the processing below.
    if (has_repetition or page_start_row >= min_row) {
      if (t == 0) {
        if (has_repetition) {
          skipped_values      = pp->skipped_values;
          skipped_leaf_values = pp->skipped_leaf_values;
        } else {
          skipped_values      = 0;
          skipped_leaf_values = 0;
        }
      }
      skipped_values_set = true;
      __syncthreads();
    }

    int processed = 0;
    while (processed < actual_num_values) {
      if (has_repetition && (processed == 0) && (rep_decode[0] != 0)) {
        // special case where page does not begin at a row boundary
        end_row++;  // need to finish off the previous row
        row_fudge = 0;
      }

      // get absolute thread row index
      int const idx_t = processed + t;
      int const is_new_row =
        idx_t < actual_num_values && (!has_repetition || rep_decode[idx_t] == 0);
      int thread_row_count, block_row_count;
      block_scan(temp_storage.scan_storage)
        .InclusiveSum(is_new_row, thread_row_count, block_row_count);
      __syncthreads();

      // get absolute thread leaf index
      int const is_new_leaf = process_nulls
                                ? idx_t < actual_num_values && (def_decode[idx_t] >= max_def)
                                : idx_t < actual_num_values;
      int thread_leaf_count, block_leaf_count;
      block_scan(temp_storage.scan_storage)
        .InclusiveSum(is_new_leaf, thread_leaf_count, block_leaf_count);
      __syncthreads();

      // if we have not set skipped values yet, see if we found the first in-bounds row
      if (!skipped_values_set && row_count + block_row_count > begin_row) {
        // if this thread is in row bounds
        int const row_index = thread_row_count + row_count - 1;
        int const in_row_bounds =
          idx_t < actual_num_values && (row_index >= begin_row) && (row_index < end_row);

        int local_count, global_count;
        block_scan(temp_storage.scan_storage)
          .InclusiveSum(in_row_bounds, local_count, global_count);
        __syncthreads();

        // we found it
        if (global_count > 0) {
          // this is the thread that represents the first row. need to test in_row_bounds for
          // the case where we only want one row and local_count == 1 for many threads.
          if (local_count == 1 && in_row_bounds) {
            skipped_values = idx_t;
            skipped_leaf_values =
              leaf_count + (is_new_leaf ? thread_leaf_count - 1 : thread_leaf_count);
          }
          skipped_values_set = true;
        }
      }

      // test if row_count will exceed end_row in this batch
      if (row_count + block_row_count >= end_row) {
        // if this thread exceeds row bounds. row_fudge change depending on whether we've faked
        // the end row to account for starting a page in the middle of a row.
        int const row_index          = thread_row_count + row_count + row_fudge;
        int const exceeds_row_bounds = row_index >= end_row;

        int local_count, global_count;
        block_scan(temp_storage.scan_storage)
          .InclusiveSum(exceeds_row_bounds, local_count, global_count);
        __syncthreads();

        // we found it
        if (global_count > 0) {
          // this is the thread that represents the end row.
          if (local_count == 1) {
            last_input_value = idx_t;
            end_val_idx = leaf_count + (is_new_leaf ? thread_leaf_count - 1 : thread_leaf_count);
          }
          end_value_set = true;
          break;
        }
      }

      row_count += block_row_count;
      leaf_count += block_leaf_count;
      processed += preprocess_block_size;
    }

    // Sync shared variables like end_val_idx, skipped_leaf_values, etc.
    __syncthreads();
    start_value = skipped_values_set ? skipped_leaf_values : 0;
    end_value   = end_value_set ? end_val_idx : leaf_count;

    if (t == 0) {
      int const v0                = skipped_values_set ? skipped_values : 0;
      int const vn                = end_value_set ? last_input_value : actual_num_values;
      int const total_values      = vn - v0;
      int const total_leaf_values = end_value - start_value;
      int const num_nulls         = total_values - total_leaf_values;
      pp->num_nulls               = num_nulls;
      pp->num_valids              = total_leaf_values;
    }
  }
  // already filtered out unwanted pages, so need to count all non-null values in this page
  else if (process_nulls) {
    int num_nulls = 0;
    int idx_t     = t;
    while (idx_t < actual_num_values) {
      if (def_decode[idx_t] < max_def) { num_nulls++; }
      idx_t += preprocess_block_size;
    }

    int const null_count = block_reduce(temp_storage.reduce_storage).Sum(num_nulls);
    __syncthreads();

    if (t == 0) {
      pp->num_nulls  = null_count;
      pp->num_valids = actual_num_values - null_count;
    }
    end_value -= null_count;
  } else {
    if (t == 0) {
      pp->num_nulls  = 0;
      pp->num_valids = actual_num_values;
    }
  }

  return {start_value, end_value};
}

/**
 * @brief Compute string size information for dictionary encoded strings.
 *
 * @param data Pointer to the start of the page data stream
 * @param dict_base Pointer to the start of the dictionary
 * @param dict_bits The number of bits used to in the dictionary bit packing
 * @param dict_size Size of the dictionary in bytes
 * @param data_size Size of the page data in bytes
 * @param start_value Do not count values that occur before this index
 * @param end_value Do not count values that occur after this index
 */
__device__ size_t totalDictEntriesSize(uint8_t const* data,
                                       uint8_t const* dict_base,
                                       int dict_bits,
                                       int dict_size,
                                       int data_size,
                                       int start_value,
                                       int end_value)
{
  int const t              = threadIdx.x;
  uint8_t const* ptr       = data;
  uint8_t const* const end = data + data_size;
  int const bytecnt        = (dict_bits + 7) >> 3;
  size_t l_str_len         = 0;  // partial sums across threads
  int pos                  = 0;  // current value index in the data stream
  int t0                   = 0;  // thread 0 for this batch

  int dict_run = 0;
  int dict_val = 0;

  while (pos < end_value && ptr <= end) {
    if (dict_run <= 1) {
      dict_run = (ptr < end) ? get_vlq32(ptr, end) : 0;
      if (!(dict_run & 1)) {
        // Repeated value
        if (ptr + bytecnt <= end) {
          int32_t run_val = ptr[0];
          if (bytecnt > 1) {
            run_val |= ptr[1] << 8;
            if (bytecnt > 2) {
              run_val |= ptr[2] << 16;
              if (bytecnt > 3) { run_val |= ptr[3] << 24; }
            }
          }
          dict_val = run_val & ((1 << dict_bits) - 1);
        }
        ptr += bytecnt;
      }
    }

    int batch_len;
    if (dict_run & 1) {
      // Literal batch: must output a multiple of 8, except for the last batch
      int batch_len_div8;
      batch_len      = max(min(preprocess_block_size, (int)(dict_run >> 1) * 8), 1);
      batch_len_div8 = (batch_len + 7) >> 3;
      dict_run -= batch_len_div8 * 2;
      ptr += batch_len_div8 * dict_bits;
    } else {
      batch_len = dict_run >> 1;
      dict_run  = 0;
    }

    int const is_literal = dict_run & 1;

    // calculate my thread id for this batch.  way to round-robin the work.
    int mytid = t - t0;
    if (mytid < 0) mytid += preprocess_block_size;

    // compute dictionary index.
    if (is_literal) {
      int dict_idx = 0;
      if (mytid < batch_len) {
        dict_idx         = dict_val;
        int32_t ofs      = (mytid - ((batch_len + 7) & ~7)) * dict_bits;
        uint8_t const* p = ptr + (ofs >> 3);
        ofs &= 7;
        if (p < end) {
          uint32_t c = 8 - ofs;
          dict_idx   = (*p++) >> ofs;
          if (c < dict_bits && p < end) {
            dict_idx |= (*p++) << c;
            c += 8;
            if (c < dict_bits && p < end) {
              dict_idx |= (*p++) << c;
              c += 8;
              if (c < dict_bits && p < end) { dict_idx |= (*p++) << c; }
            }
          }
          dict_idx &= (1 << dict_bits) - 1;
        }

        if (pos + mytid < end_value) {
          uint32_t const dict_pos = (dict_bits > 0) ? dict_idx * sizeof(string_index_pair) : 0;
          if (pos + mytid >= start_value && dict_pos < (uint32_t)dict_size) {
            auto const* src = reinterpret_cast<string_index_pair const*>(dict_base + dict_pos);
            l_str_len += src->second;
          }
        }
      }

      t0 += batch_len;
    } else {
      int const start_off =
        (pos < start_value && pos + batch_len > start_value) ? start_value - pos : 0;
      batch_len = min(batch_len, end_value - pos);
      if (mytid == 0) {
        uint32_t const dict_pos = (dict_bits > 0) ? dict_val * sizeof(string_index_pair) : 0;
        if (pos + batch_len > start_value && dict_pos < (uint32_t)dict_size) {
          auto const* src = reinterpret_cast<string_index_pair const*>(dict_base + dict_pos);
          l_str_len +=
            static_cast<size_t>(batch_len - start_off) * static_cast<size_t>(src->second);
        }
      }

      t0 += 1;
    }

    t0 = t0 % preprocess_block_size;
    pos += batch_len;
  }
  __syncthreads();

  using block_reduce = cub::BlockReduce<size_t, preprocess_block_size>;
  __shared__ typename block_reduce::TempStorage reduce_storage;
  size_t sum_l = block_reduce(reduce_storage).Sum(l_str_len);

  return sum_l;
}

/**
 * @brief Compute string size information for DELTA_BYTE_ARRAY encoded strings.
 *
 * This traverses the packed prefix and suffix lengths, summing them to obtain the total
 * number of bytes needed for the decoded string data. It also calculates an upper bound
 * for the largest string length to obtain an upper bound on temporary space needed if
 * rows will be skipped.
 *
 * Called with 64 threads.
 *
 * @param data Pointer to the start of the page data stream
 * @param end Pointer to the end of the page data stream
 * @param start_value Do not count values that occur before this index
 * @param end_value Do not count values that occur after this index
 * @return A pair of `size_t` values representing the total string size and temp buffer size
 * required for decoding
 */
__device__ cuda::std::pair<size_t, size_t> totalDeltaByteArraySize(uint8_t const* data,
                                                                   uint8_t const* end,
                                                                   int start_value,
                                                                   int end_value)
{
  using cudf::detail::warp_size;

  __shared__ __align__(16) delta_binary_decoder prefixes;
  __shared__ __align__(16) delta_binary_decoder suffixes;

  auto const block  = cg::this_thread_block();
  auto const warp   = cg::tiled_partition<cudf::detail::warp_size>(block);
  int const t       = block.thread_rank();
  int const lane_id = warp.thread_rank();

  if (t == 0) {
    auto const* suffix_start = prefixes.find_end_of_block(data, end);
    suffixes.init_binary_block(suffix_start, end);
  }
  block.sync();

  // two warps will traverse the prefixes and suffixes and sum them up
  auto const warp_id = warp.meta_group_rank();

  size_t total_bytes = 0;
  uleb128_t max_len  = 0;

  // traverse one decoder's values, accumulating into total_bytes/max_len. dispatched below on a
  // compile-time-constant decoder per warp rather than a runtime-selected `db` pointer: selecting
  // the object at runtime makes the compiler speculatively load both prefixes and suffixes on
  // every `db->` access, so the suffix warp reads prefix state (and vice versa) while the other
  // warp writes it, which compute-sanitizer racecheck reports as a cross-warp hazard.
  auto const traverse = [&](delta_binary_decoder& db) {
    // initialize with first value (stored in last_value), only if the page has values in range
    if (lane_id == 0 && start_value == 0 && start_value < end_value) {
      total_bytes = db.last_value;
    }

    uleb128_t lane_sum = 0;
    // The decode kernel copies every string before start_value into the temp buffer. The stream
    // stores the first value in the header (`db.last_value`), not a mini-block, so we must account
    // for that to ensure that we allocate temp buffer space inclusive of what is needed for the
    // first string.
    uleb128_t lane_max = lane_id == 0 ? static_cast<uleb128_t>(db.last_value) : 0;
    while (db.current_value_idx < end_value && db.current_value_idx < db.num_encoded_values(true)) {
      if (not db.advance_past_first_value(warp)) { break; }

      // decode one warp_size-wide pass at a time and read it back immediately: a whole
      // mini-block is only fully resident in the rolling buffer while it fits, but a single
      // pass always is
      uint32_t const num_pass = db.values_per_mb / warp_size;
      for (uint32_t p = 0; p < num_pass; p++) {
        db.calc_mini_block_pass(p, warp);

        // get per lane sum for this pass
        uint32_t const idx = db.current_value_idx + p * warp_size + lane_id;
        if (idx >= start_value && idx < end_value && idx < db.value_count) {
          lane_sum += db.value[rolling_index<delta_rolling_buf_size>(idx)];
        }
        // need lane_max over all values, not just in bounds
        if (idx < db.value_count) {
          lane_max = max(lane_max, db.value[rolling_index<delta_rolling_buf_size>(idx)]);
        }
      }

      warp.sync();
      if (lane_id == 0) { db.setup_next_mini_block(true); }
      warp.sync();
    }

    // get sum and max for warp (valid on all lanes; only lane 0 is consumed below).
    auto const warp_sum = cg::reduce(warp, lane_sum, cg::plus<uleb128_t>{});
    auto const warp_max = cg::reduce(warp, lane_max, cg::greater<uleb128_t>{});

    if (lane_id == 0) {
      total_bytes += warp_sum;
      max_len = warp_max;
    }
  };

  if (warp_id == 0) {
    traverse(prefixes);
  } else if (warp_id == 1) {
    traverse(suffixes);
  }
  block.sync();

  // now sum up total_bytes from the two warps
  auto const final_bytes =
    cudf::detail::single_lane_block_sum_reduce<delta_preproc_block_size, 0>(total_bytes);

  // Sum up prefix and suffix max lengths to get a max possible string length. Multiply that by
  // the largest number of strings a decode-loop iteration can stage, plus one to save the last
  // string.
  auto const temp_bytes =
    cudf::detail::single_lane_block_sum_reduce<delta_preproc_block_size, 0>(max_len) *
    (delta_max_batch_size + 1);

  return {final_bytes, temp_bytes};
}

/**
 * @brief Kernel for computing string page bounds information.
 *
 * This kernel traverses the repetition and definition level data to determine start and end values
 * for pages with string-like data. Also calculates the number of null and valid values in the
 * page. Does nothing if the page mask is neither `STRING` nor `DELTA_BYTE_ARRAY`. On exit the
 * `num_nulls`, `num_valids`, `start_val` and `end_val` fields of the `PageInfo` struct will be
 * populated.
 *
 * @param pages All pages to be decoded
 * @param chunks All chunks to be decoded
 * @param min_rows crop all rows below min_row
 * @param num_rows Maximum number of rows to read
 * @param all_rows If true, all rows will be read, regardless of `min_row` and `num_rows`
 * @tparam level_t Type used to store decoded repetition and definition levels
 */
template <typename level_t>
CUDF_KERNEL void __launch_bounds__(preprocess_block_size)
  compute_string_page_bounds_kernel(PageInfo* pages,
                                    device_span<ColumnChunkDesc const> chunks,
                                    device_span<bool const> page_mask,
                                    size_t min_row,
                                    size_t num_rows,
                                    bool all_rows)
{
  __shared__ __align__(16) full_page_decode_state state_g;
  using whole_valids_reduce = cub::BlockReduce<int, preprocess_block_size>;
  __shared__ typename whole_valids_reduce::TempStorage whole_valids_storage;

  auto* const s      = &state_g;
  int const page_idx = blockIdx.x;
  int const t        = threadIdx.x;
  PageInfo* const pp = &pages[page_idx];

  if (t == 0) {
    // don't clobber these if they're already computed from the index
    if (!pp->has_value_info) {
      pp->num_nulls  = 0;
      pp->num_valids = 0;
    }
    // reset str_bytes to 0 in case it's already been calculated (esp needed for chunked reads).
    pp->str_bytes      = 0;
    pp->num_valids_all = 0;
    pp->start_val      = 0;
    pp->end_val        = 0;
  }

  if (all_rows) {
    min_row  = chunks[pp->chunk_idx].start_row + pp->chunk_row;
    num_rows = pp->num_rows;
  }

  // whether or not we have repetition levels (lists)
  bool const has_repetition = chunks[pp->chunk_idx].max_level[level_type::REPETITION] > 0;

  // setup page info
  if (!setup_local_page_info(s,
                             pp,
                             chunks,
                             min_row,
                             num_rows,
                             mask_filter{STRINGS_MASK},
                             page_processing_stage::STRING_BOUNDS)) {
    return;
  }

  bool const is_bounds_pg =
    is_bounds_page(s->setup.page, s->setup.col.start_row, min_row, num_rows, has_repetition);

  // Zero out everything and return early if the page is pruned
  if (not page_mask.empty() and not page_mask[page_idx]) {
    if (t == 0) {
      pp->num_nulls  = 0;
      pp->num_valids = 0;
      pp->start_val  = 0;
      pp->end_val    = 0;
    }
    return;
  }

  // An indexed BYTE_ARRAY page carries its byte size. FLBA output is sized from the
  // non-null leaf count, so always count the actual values before allocating the output.
  if (pp->has_value_info && !is_bounds_pg && s->setup.col.physical_type == Type::BYTE_ARRAY) {
    if (t == 0 && is_page_contained(s->setup.page, s->setup.col.start_row, min_row, num_rows)) {
      pp->end_val = pp->num_valids;
    }
    return;
  }

  // find start/end value indices
  auto const [start_value, end_value] =
    page_bounds<level_t>(s, min_row, num_rows, is_bounds_pg, has_repetition);

  // need to save num_nulls and num_valids calculated in page_bounds in this page
  if (t == 0) {
    pp->num_nulls  = s->setup.page.num_nulls;
    pp->num_valids = s->setup.page.num_valids;
    pp->start_val  = start_value;
    pp->end_val    = end_value;
  }

  if (is_flba_fixed_width_page(*pp, s->setup.col)) {
    bool const process_nulls = should_process_nulls(s);
    if (!is_bounds_pg) {
      // page_bounds counted every value in the page
      if (t == 0) { pp->num_valids_all = pp->num_valids; }
    } else if (!process_nulls) {
      // every value in the page is non-null
      if (t == 0) { pp->num_valids_all = num_values_with_decoded_levels(*pp, s->setup.col); }
    } else {
      // count the non-null leaf values over all of the page's decoded levels. the level
      // buffers hold the whole page for these pages (see precompute_page_num_values_in_range).
      auto const* def_decode =
        reinterpret_cast<level_t*>(pp->lvl_decode_buf[level_type::DEFINITION]);
      int const max_depth       = s->setup.col.max_nesting_depth;
      int const leaf_max_def    = s->nesting.nesting_info[max_depth - 1].max_def_level;
      int const actual_num_vals = num_values_with_decoded_levels(*pp, s->setup.col);
      int local_valids          = 0;
      for (int64_t idx_t = t; idx_t < actual_num_vals; idx_t += preprocess_block_size) {
        if (def_decode[idx_t] >= leaf_max_def) { local_valids++; }
      }
      int const total_valids = whole_valids_reduce(whole_valids_storage).Sum(local_valids);
      if (t == 0) { pp->num_valids_all = total_valids; }
    }
  }
}

/**
 * @brief Stores the string data size of a page, or flags an error if it does not fit in
 * `PageInfo::str_bytes`.
 *
 * On overflow, `str_bytes` is set to zero so that no allocation is sized from a truncated value
 * before the error is checked on the host.
 */
__device__ void set_page_str_bytes(PageInfo* pp, size_t str_bytes, kernel_error::pointer error_code)
{
  using str_bytes_type = decltype(pp->str_bytes);
  if (not cuda::std::in_range<str_bytes_type>(str_bytes)) {
    set_error(static_cast<kernel_error::value_type>(decode_error::PAGE_STRING_SIZE_OVERFLOW),
              error_code);
    pp->str_bytes = 0;
    return;
  }
  pp->str_bytes = static_cast<str_bytes_type>(str_bytes);
}

/**
 * @brief Kernel for computing string page output size information for delta_byte_array encoding.
 *
 * This call ignores columns that are not DELTA_BYTE_ARRAY encoded. On exit the `str_bytes` field
 * of the `PageInfo` struct will be populated. Also fills in the `temp_string_size` field if rows
 * are to be skipped.
 *
 * @param pages All pages to be decoded
 * @param chunks All chunks to be decoded
 * @param page_mask Page mask indicating if this column needs to be decoded
 * @param min_rows crop all rows below min_row
 * @param num_rows Maximum number of rows to read
 * @param error_code Error code to set if a page's string data size overflows
 */
CUDF_KERNEL void __launch_bounds__(delta_preproc_block_size)
  compute_delta_page_string_sizes_kernel(PageInfo* pages,
                                         device_span<ColumnChunkDesc const> chunks,
                                         device_span<bool const> page_mask,
                                         size_t min_row,
                                         size_t num_rows,
                                         kernel_error::pointer error_code)
{
  __shared__ __align__(16) string_size_scan_state state_g;

  auto* const s      = &state_g;
  int const page_idx = blockIdx.x;
  int const t        = threadIdx.x;
  PageInfo* const pp = &pages[page_idx];

  // whether or not we have repetition levels (lists)
  bool const has_repetition = chunks[pp->chunk_idx].max_level[level_type::REPETITION] > 0;

  // setup page info
  if (!setup_local_page_info(s,
                             pp,
                             chunks,
                             min_row,
                             num_rows,
                             mask_filter{decode_kernel_mask::DELTA_BYTE_ARRAY},
                             page_processing_stage::STRING_BOUNDS)) {
    return;
  }
  // Return early if the page is pruned
  if (page_mask.size() > 0 && not page_mask[page_idx]) {
    pp->str_bytes = 0;
    return;
  }

  auto const start_value = pp->start_val;

  // if data size is known, can short circuit here
  if (chunks[pp->chunk_idx].physical_type == Type::FIXED_LEN_BYTE_ARRAY) {
    if (t == 0) {
      set_page_str_bytes(
        pp, static_cast<size_t>(pp->num_valids) * s->output_cvt.dtype_len_in, error_code);

      // only need temp space if we're skipping values
      if (start_value > 0) {
        // save enough for one decode batch plus some extra to save the last_string
        pp->temp_string_size = s->output_cvt.dtype_len_in * (delta_max_batch_size + 1);
      }
    }
  } else {
    bool const is_bounds_pg =
      is_bounds_page(s->setup.page, s->setup.col.start_row, min_row, num_rows, has_repetition);

    // if we have size info, then we only need to do this for bounds pages
    if (pp->has_value_info && !is_bounds_pg) {
      // check if we need to store values from the index
      if (t == 0 && is_page_contained(s->setup.page, s->setup.col.start_row, min_row, num_rows)) {
        pp->str_bytes = pp->str_bytes_from_index;
      }
      return;
    }

    // now process string info in the range [start_value, end_value)
    // set up for decoding strings...can be either plain or dictionary
    uint8_t const* data      = s->stream.data_start;
    uint8_t const* const end = s->stream.data_end;
    auto const end_value     = pp->end_val;

    auto const [len, temp_bytes] = totalDeltaByteArraySize(data, end, start_value, end_value);

    if (t == 0) {
      set_page_str_bytes(pp, len, error_code);

      // only need temp space if we're skipping values
      if (start_value > 0) { pp->temp_string_size = temp_bytes; }
    }
  }
}

/**
 * @brief Kernel for computing string page output size information for DELTA_LENGTH_BYTE_ARRAY
 * encoding.
 *
 * This call ignores columns that are not DELTA_LENGTH_BYTE_ARRAY encoded. On exit the `str_bytes`
 * field of the `PageInfo` struct will be populated.
 *
 * Currently this function only supports being called by a single warp.
 *
 * @param pages All pages to be decoded
 * @param chunks All chunks to be decoded
 * @param page_mask Page mask indicating if this column needs to be decoded
 * @param min_rows crop all rows below min_row
 * @param num_rows Maximum number of rows to read
 * @param error_code Error code to set if a page's string data size overflows
 */
CUDF_KERNEL void __launch_bounds__(delta_length_block_size)
  compute_delta_length_page_string_sizes_kernel(PageInfo* pages,
                                                device_span<ColumnChunkDesc const> chunks,
                                                device_span<bool const> page_mask,
                                                size_t min_row,
                                                size_t num_rows,
                                                kernel_error::pointer error_code)
{
  using cudf::detail::warp_size;
  __shared__ __align__(16) string_size_scan_state state_g;
  __shared__ __align__(16) delta_binary_decoder string_lengths;

  auto const warp    = cg::tiled_partition<cudf::detail::warp_size>(cg::this_thread_block());
  auto* const s      = &state_g;
  int const page_idx = blockIdx.x;
  int const t        = threadIdx.x;
  PageInfo* const pp = &pages[page_idx];

  // whether or not we have repetition levels (lists)
  bool const has_repetition = chunks[pp->chunk_idx].max_level[level_type::REPETITION] > 0;

  // setup page info
  if (!setup_local_page_info(s,
                             pp,
                             chunks,
                             min_row,
                             num_rows,
                             mask_filter{decode_kernel_mask::DELTA_LENGTH_BA},
                             page_processing_stage::STRING_BOUNDS)) {
    return;
  }

  // Return early if the page is pruned
  if (page_mask.size() > 0 && not page_mask[page_idx]) {
    pp->str_bytes = 0;
    return;
  }

  bool const is_bounds_pg =
    is_bounds_page(s->setup.page, s->setup.col.start_row, min_row, num_rows, has_repetition);

  // if we have size info, then we only need to do this for bounds pages
  if (pp->has_value_info && !is_bounds_pg) {
    // check if we need to store values from the index
    if (t == 0 && is_page_contained(s->setup.page, s->setup.col.start_row, min_row, num_rows)) {
      pp->str_bytes = pp->str_bytes_from_index;
    }
    return;
  }

  // for DELTA_LENGTH_BYTE_ARRAY, string size is page_data_size - size_of_delta_binary_block.
  // so all we need to do is skip the encoded string size info and then do pointer arithmetic,
  // if this isn't a bounds page.
  if (not is_bounds_pg) {
    if (t == 0) {
      auto const* string_start =
        string_lengths.find_end_of_block(s->stream.data_start, s->stream.data_end);
      set_page_str_bytes(pp, static_cast<size_t>(s->stream.data_end - string_start), error_code);
    }
  } else {
    // now process string info in the range [start_value, end_value)
    // set up for decoding strings...can be either plain or dictionary
    auto const start_value = pp->start_val;
    auto const end_value   = pp->end_val;

    if (t == 0) { string_lengths.init_binary_block(s->stream.data_start, s->stream.data_end); }
    warp.sync();

    size_t total_bytes = 0;

    // initialize with first value (unless there are no values)
    if (t == 0 && start_value == 0 && start_value < end_value) {
      total_bytes = string_lengths.value_at(0);
    }

    uleb128_t lane_sum = 0;
    while (string_lengths.current_value_idx < end_value &&
           string_lengths.current_value_idx < string_lengths.num_encoded_values(true)) {
      if (not string_lengths.advance_past_first_value(warp)) { break; }

      // decode one warp_size-wide pass at a time and read it back immediately: a whole
      // mini-block is only fully resident in the rolling buffer while it fits, but a single
      // pass always is
      uint32_t const num_pass = string_lengths.values_per_mb / warp_size;
      for (uint32_t p = 0; p < num_pass; p++) {
        string_lengths.calc_mini_block_pass(p, warp);

        // get per lane sum for this pass
        uint32_t const idx = string_lengths.current_value_idx + p * warp_size + t;
        if (idx >= start_value && idx < end_value && idx < string_lengths.value_count) {
          lane_sum += string_lengths.value[rolling_index<delta_rolling_buf_size>(idx)];
        }
      }

      warp.sync();
      if (t == 0) { string_lengths.setup_next_mini_block(true); }
      warp.sync();
    }

    // get sum for warp.
    // note: warp_sum will only be valid on lane 0.
    auto const warp_sum = cg::reduce(warp, lane_sum, cg::plus<uleb128_t>{});

    if (t == 0) {
      total_bytes += warp_sum;
      set_page_str_bytes(pp, total_bytes, error_code);
    }
  }
}

/**
 * @brief Kernel for computing string page output size information.
 *
 * This call ignores non-string columns. On exit the `str_bytes` field of the `PageInfo` struct will
 * be populated.
 *
 * @param pages All pages to be decoded
 * @param chunks All chunks to be decoded
 * @param page_mask Page mask indicating if this column needs to be decoded
 * @param page_string_offset_indices Per-page indices into the string offset buffer
 * @param min_rows crop all rows below min_row
 * @param num_rows Maximum number of rows to read
 * @param error_code Error code to set if a page's string data size overflows
 */
CUDF_KERNEL void __launch_bounds__(preprocess_block_size)
  compute_page_string_sizes_kernel(PageInfo* pages,
                                   device_span<ColumnChunkDesc const> chunks,
                                   device_span<bool const> page_mask,
                                   device_span<size_t const> page_string_offset_indices,
                                   size_t min_row,
                                   size_t num_rows,
                                   kernel_error::pointer error_code)
{
  __shared__ __align__(16) string_size_scan_state state_g;

  auto* const s      = &state_g;
  int const page_idx = blockIdx.x;
  int const t        = threadIdx.x;
  PageInfo* const pp = &pages[page_idx];

  // whether or not we have repetition levels (lists)
  bool const has_repetition = chunks[pp->chunk_idx].max_level[level_type::REPETITION] > 0;

  // setup page info
  if (!setup_local_page_info(s,
                             pp,
                             chunks,
                             min_row,
                             num_rows,
                             mask_filter{STRINGS_MASK_NON_DELTA},
                             page_processing_stage::STRING_BOUNDS)) {
    return;
  }

  // Return early if the page is pruned
  if (page_mask.size() > 0 && not page_mask[page_idx]) {
    pp->str_bytes = 0;
    return;
  }

  bool const is_bounds_pg =
    is_bounds_page(s->setup.page, s->setup.col.start_row, min_row, num_rows, has_repetition);

  auto const& col = s->setup.col;
  // Only BYTE_ARRAY has byte counts in the offset index.
  if (pp->has_value_info && !is_bounds_pg && col.physical_type == Type::BYTE_ARRAY) {
    if (t == 0 && is_page_contained(s->setup.page, col.start_row, min_row, num_rows)) {
      pp->str_bytes = pp->str_bytes_from_index;
    }
    return;
  }

  size_t str_bytes = 0;
  if (col.physical_type == Type::FIXED_LEN_BYTE_ARRAY) {
    // An adjacent list page can have no selected rows of its own. It can only contribute
    // values by continuing a selected row from the previous page. Indexed pages start on
    // row boundaries, and a continuation at or before min_row belongs to a skipped row.
    auto const page_start_row = col.start_row + pp->chunk_row;
    if (s->setup.num_rows == 0 && (pp->has_value_info || page_start_row <= min_row)) { return; }

    // Validate the entire fixed-width payload before allocating the output. Even a clipped
    // read needs the correct stream stride for BYTE_STREAM_SPLIT.
    if (is_flba_fixed_width_page(*pp, col)) {
      auto const expected_bytes =
        static_cast<size_t>(pp->num_valids_all) * s->output_cvt.dtype_len_in;
      auto const available = static_cast<size_t>(s->stream.dict_size);
      bool const split     = pp->encoding == Encoding::BYTE_STREAM_SPLIT;
      if (s->stream.dict_size < 0 ||
          (split ? expected_bytes != available : expected_bytes > available)) {
        if (t == 0) {
          auto const error = split ? decode_error::INVALID_BYTE_STREAM_SPLIT_SIZE
                                   : decode_error::STRING_DATA_OVERRUN;
          set_error(static_cast<kernel_error::value_type>(error), error_code);
        }
        return;
      }
    }
    str_bytes = static_cast<size_t>(pp->num_valids) * s->output_cvt.dtype_len_in;
  } else {
    // now process string info in the range [start_value, end_value)
    // set up for decoding strings...can be either plain or dictionary
    uint8_t const* data      = s->stream.data_start;
    uint8_t const* const end = s->stream.data_end;
    uint8_t const* dict_base = nullptr;
    int dict_size            = 0;
    auto const start_value   = pp->start_val;
    auto const end_value     = pp->end_val;

    switch (pp->encoding) {
      case Encoding::PLAIN_DICTIONARY:
      case Encoding::RLE_DICTIONARY:
        // RLE-packed dictionary indices, first byte indicates index length in bits
        if (col.str_dict_index) {
          // String dictionary: use index
          dict_base = reinterpret_cast<uint8_t const*>(col.str_dict_index);
          dict_size = col.dict_page->num_input_values * sizeof(string_index_pair);
        } else {
          dict_base = col.dict_page->page_data;
          dict_size = col.dict_page->uncompressed_page_size;
        }

        if (s->stream.dict_bits > 32 || (!dict_base && col.dict_page->num_input_values > 0)) {
          if (t == 0) {
            set_error(static_cast<kernel_error::value_type>(decode_error::INVALID_DICT_WIDTH),
                      error_code);
            pp->str_bytes        = 0;
            pp->temp_string_size = 0;
          }
          return;
        }

        str_bytes = totalDictEntriesSize(
          data, dict_base, s->stream.dict_bits, dict_size, (end - data), start_value, end_value);
        break;
      case Encoding::PLAIN:
        if (start_value >= end_value) {
          // No values, so no offsets are needed (the offset buffer may be empty)
          str_bytes = 0;
        } else {
          // Check if we have precomputed offsets available
          if (col.column_string_offset_base == nullptr || page_string_offset_indices.empty()) {
            CUDF_UNREACHABLE("string offsets should have been preprocessed already!");
          }
          // The span from str_offsets[start] to str_offsets[end] includes the length prefixes
          // of strings [start+1, end), but we only want the string data bytes.
          // So we need to subtract 4 bytes per string for those embedded length prefixes.
          uint32_t const* str_offsets =
            col.column_string_offset_base + page_string_offset_indices[page_idx];
          int const num_values = end_value - start_value;
          size_t const span    = str_offsets[end_value] - str_offsets[start_value];
          str_bytes            = span - sizeof(int32_t) * num_values;
        }
        break;
    }
  }

  if (t == 0) {
    set_page_str_bytes(pp, str_bytes, error_code);

    // only need temp space for delta
    pp->temp_string_size = 0;
  }
}

// Computes the per-page temporary scratch bytes required for DELTA_BYTE_ARRAY decoding:
// `page.temp_string_size` (skip scratch when `start_val > 0`) plus `page.str_bytes` when
// reconstructing strings to hash for `convert_strings_to_categories` (which allocates no output
// string buffer).
struct delta_page_temp_size {
  ColumnChunkDesc const* chunks;

  __device__ int64_t operator()(PageInfo const& page) const
  {
    auto const needs_cat_buf = page.kernel_mask == decode_kernel_mask::DELTA_BYTE_ARRAY and
                               (page.flags & PAGEINFO_FLAGS_DICTIONARY) == 0 and
                               chunks[page.chunk_idx].is_strings_to_cat;
    return static_cast<int64_t>(page.temp_string_size) +
           (needs_cat_buf ? static_cast<int64_t>(page.str_bytes) : int64_t{0});
  }
};

// Functor used to set the `temp_string_buf` pointer for each page. `data` points to a buffer
// to be used when skipping rows or reconstructing categorical strings in the delta_byte_array
// decoder. Given a page and an offset, set the page's `temp_string_buf` to be `data + offset`.
struct page_tform_functor {
  uint8_t* const data;
  delta_page_temp_size size_fn;

  __device__ PageInfo operator()(PageInfo& page, int64_t offset) const
  {
    if (size_fn(page) != 0) { page.temp_string_buf = data + offset; }
    return page;
  }
};

}  // anonymous namespace

/**
 * @copydoc cudf::io::parquet::detail::compute_page_string_sizes_pass1
 */
void compute_page_string_sizes_pass1(cudf::detail::hostdevice_span<PageInfo> pages,
                                     cudf::detail::hostdevice_span<ColumnChunkDesc const> chunks,
                                     cudf::device_span<bool const> page_mask,
                                     cudf::device_span<size_t const> page_string_offset_indices,
                                     size_t min_row,
                                     size_t num_rows,
                                     uint32_t kernel_mask,
                                     bool all_rows,
                                     int level_type_size,
                                     kernel_error::pointer error_code,
                                     cuda::stream_ref stream)
{
  dim3 const dim_block(preprocess_block_size, 1);
  dim3 const dim_grid(pages.size(), 1);  // 1 threadblock per page

  if (level_type_size == 1) {
    compute_string_page_bounds_kernel<uint8_t><<<dim_grid, dim_block, 0, stream.get()>>>(
      pages.device_ptr(), chunks, page_mask, min_row, num_rows, all_rows);
    CUDF_CUDA_TRY(cudaGetLastError());
  } else {
    compute_string_page_bounds_kernel<uint16_t><<<dim_grid, dim_block, 0, stream.get()>>>(
      pages.device_ptr(), chunks, page_mask, min_row, num_rows, all_rows);
    CUDF_CUDA_TRY(cudaGetLastError());
  }

  // kernel mask may contain other kernels we don't need to count
  int const count_mask = kernel_mask & STRINGS_MASK;
  int const nkernels   = std::bitset<32>(count_mask).count();
  auto const streams   = cudf::detail::fork_streams(stream, nkernels);

  int s_idx = 0;
  if (BitAnd(kernel_mask, decode_kernel_mask::DELTA_BYTE_ARRAY) != 0) {
    dim3 dim_delta(delta_preproc_block_size, 1);
    compute_delta_page_string_sizes_kernel<<<dim_grid, dim_delta, 0, streams[s_idx++].get()>>>(
      pages.device_ptr(), chunks, page_mask, min_row, num_rows, error_code);
    CUDF_CUDA_TRY(cudaGetLastError());
  }
  if (BitAnd(kernel_mask, decode_kernel_mask::DELTA_LENGTH_BA) != 0) {
    dim3 dim_delta(delta_length_block_size, 1);
    compute_delta_length_page_string_sizes_kernel<<<dim_grid,
                                                    dim_delta,
                                                    0,
                                                    streams[s_idx++].get()>>>(
      pages.device_ptr(), chunks, page_mask, min_row, num_rows, error_code);
    CUDF_CUDA_TRY(cudaGetLastError());
  }
  if (BitAnd(kernel_mask, STRINGS_MASK_NON_DELTA) != 0) {
    compute_page_string_sizes_kernel<<<dim_grid, dim_block, 0, streams[s_idx++].get()>>>(
      pages.device_ptr(),
      chunks,
      page_mask,
      page_string_offset_indices,
      min_row,
      num_rows,
      error_code);
    CUDF_CUDA_TRY(cudaGetLastError());
  }

  // synchronize the streams
  cudf::detail::join_streams(streams, stream);
}

/**
 * @copydoc cudf::io::parquet::detail::compute_page_string_sizes_pass2
 */
void compute_page_string_sizes_pass2(cudf::detail::hostdevice_span<PageInfo> pages,
                                     cudf::detail::hostdevice_span<ColumnChunkDesc const> chunks,
                                     cuda::device_buffer<uint8_t>& temp_string_buf,
                                     cuda::stream_ref stream,
                                     cudf::memory_resources mr)
{
  // sum up needed temp space for DELTA_BYTE_ARRAY (skip scratch + categorical string scratch)
  auto const page_sizes = delta_page_temp_size{chunks.device_ptr()};
  auto const total_size = cudf::detail::transform_reduce(pages.device_begin(),
                                                         pages.device_end(),
                                                         page_sizes,
                                                         int64_t{0},
                                                         cuda::std::plus<int64_t>{},
                                                         stream,
                                                         mr.as_temporary());

  if (total_size > 0) {
    // now do an exclusive scan over the temp sizes to get offsets for each
    // page's chunk of the temp buffer
    cuda::device_buffer<int64_t> page_string_offsets(
      stream, mr.get_temporary_mr(), pages.size(), cuda::no_init);
    thrust::transform_exclusive_scan(cudf::detail::exec_policy_nosync(stream, mr),
                                     pages.device_begin(),
                                     pages.device_end(),
                                     page_string_offsets.begin(),
                                     page_sizes,
                                     0L,
                                     cuda::std::plus<int64_t>{});

    // allocate the temp space
    temp_string_buf =
      cuda::device_buffer<uint8_t>(stream, mr.get_temporary_mr(), total_size, cuda::no_init);

    // now use the offsets array to set each page's temp_string_buf pointers
    thrust::transform(cudf::detail::exec_policy_nosync(stream, mr),
                      pages.device_begin(),
                      pages.device_end(),
                      page_string_offsets.begin(),
                      pages.device_begin(),
                      page_tform_functor{temp_string_buf.data(), page_sizes});
  }
}

namespace {

constexpr int32_t string_offset_warps        = 4;
constexpr int32_t string_offset_window_bytes = 1'024;
constexpr int32_t string_offset_block_size   = string_offset_warps * cudf::detail::warp_size;
using string_offset_warp = cg::thread_block_tile<cudf::detail::warp_size, cg::thread_block>;
// Size of the PLAIN BYTE_ARRAY length prefix that precedes each string.
constexpr uint32_t prefix_bytes = sizeof(int32_t);

// Metadata for a single variable-length string page
struct string_offset_page {
  uint8_t const* data;       // Pointer to the start of encoded strings (Length-prefixes + payload)
  uint32_t* offsets;         // Output buffer for string offsets
  int32_t bytes;             // Size of input encoded string data
  int32_t num_input_values;  // Full page's input-value count, including null entries.
  uint32_t num_values;       // Number of values in the string data
  bool active;               // Whether this page needs string-offset preprocessing
};

struct alignas(128) string_offset_window {
  // Load one extra word to be able to safely funnel-shift the last word in the window.
  uint32_t data[string_offset_window_bytes / sizeof(uint32_t) + 1];
};

/**
 * @brief Copy the next chunk of encoded strings into a warp's shared-memory window.
 *
 * All lanes must participate and finish reading the previous window before calling.
 *
 * @param page Metadata for the page to prefetch
 * @param warp The warp processing this page
 * @param next Offset of the next length prefix
 * @param window The window to prefetch into
 * @param[out] base Page-relative offset of the aligned window start; may be negative
 * @param[out] end Page-relative end of the copied data.
 */
__device__ void prefetch_string_data(string_offset_page const& page,
                                     string_offset_warp const& warp,
                                     uint32_t next,
                                     string_offset_window& window,
                                     int32_t& base,
                                     int32_t& end)
{
  int32_t const lane             = warp.thread_rank();
  constexpr int32_t alignment    = alignof(string_offset_window);
  constexpr int32_t word_bytes   = sizeof(uint32_t);
  constexpr int32_t copy_bytes   = sizeof(uint4);
  constexpr int32_t stride_bytes = cudf::detail::warp_size * copy_bytes;

  // Each lane owns its copies; the warp synchronizes after all copies complete.
  auto pipeline = cuda::make_pipeline();
  pipeline.producer_acquire();

  // NOTE: Changing the window size would require updating the assert and funnel-shift logic.
  static_assert(string_offset_window_bytes == 2 * stride_bytes);

  int32_t const misalignment = (reinterpret_cast<uintptr_t>(page.data) + next) & (alignment - 1);
  base                       = static_cast<int32_t>(next) - misalignment;

  // Fast path for a full window.
  if (base >= 0 && static_cast<uint32_t>(page.bytes) - base >= string_offset_window_bytes) {
    end             = base + string_offset_window_bytes;
    auto* dst       = window.data + lane * (copy_bytes / word_bytes);
    auto const* src = page.data + base + lane * copy_bytes;

    // Each lane copies two 16-byte chunks, 512 bytes apart.
    // async copy is Max 16 bytes per thread.
    // Using two separate memcpy_async calls instead of one to ensure all copies in a call from the
    // warp is one interleaved 512-byte chunk. Avoiding using cg::memcpy_async as it adds additional
    // unnecessary runtime instructions (i.e overhead)
    cuda::memcpy_async(
      static_cast<void*>(dst), src, cuda::aligned_size_t<copy_bytes>(copy_bytes), pipeline);
    cuda::memcpy_async(static_cast<void*>(dst + stride_bytes / word_bytes),
                       src + stride_bytes,
                       cuda::aligned_size_t<copy_bytes>(copy_bytes),
                       pipeline);
    pipeline.producer_commit();
    // The last word in the window is used for funnel-shift. Initialize it to 0.
    if (lane == 0) { window.data[string_offset_window_bytes / word_bytes] = 0; }
  } else {
    // Slow path for a partial window.
    int32_t const window_bytes = static_cast<int32_t>(
      cuda::std::min<int64_t>(string_offset_window_bytes, int64_t{page.bytes} - base));
    end = static_cast<int32_t>(int64_t{base} + window_bytes);

    // At an unaligned page start, leave the first alignment unit to the byte loads below.
    int32_t const copy_begin = base < 0 ? alignment : 0;
    int32_t const copy_end   = window_bytes & ~(copy_bytes - 1);

    for (int32_t offset = copy_begin + lane * copy_bytes; offset < copy_end;
         offset += stride_bytes) {
      auto const* src = page.data + base + offset;
      auto* dst       = window.data + offset / word_bytes;
      cuda::memcpy_async(
        static_cast<void*>(dst), src, cuda::aligned_size_t<copy_bytes>(copy_bytes), pipeline);
    }
    pipeline.producer_commit();

    auto const copy_word = [&](int32_t word_index) {
      uint32_t word = 0;
#pragma unroll
      for (int32_t byte = 0; byte < word_bytes; ++byte) {
        int64_t const index = int64_t{base} + word_index * word_bytes + byte;
        if (index >= 0 && index < page.bytes) {
          word |= uint32_t{page.data[index]} << (CHAR_BIT * byte);
        }
      }
      window.data[word_index] = word;
    };

    // Special handling of the head and tail of the window.
    int32_t const window_words = cudf::detail::div_rounding_up_safe(window_bytes, word_bytes);
    int32_t const head_words   = cuda::std::min(window_words, copy_begin / word_bytes);
    if (lane < head_words) { copy_word(lane); }

    // On small pages, the head may already cover the entire window.
    int32_t const tail_word = cuda::std::max(head_words, copy_end / word_bytes) + lane;
    if (tail_word < window_words) { copy_word(tail_word); }

    if (lane == 0) { window.data[window_words] = 0; }
  }
  // Drain the single committed batch before any lane reads the window.
  cuda::pipeline_consumer_wait_prior<0>(pipeline);
  pipeline.consumer_release();
  warp.sync();
}

/**
 * @brief Fill unwritten offsets, including the terminal offset used to recover string lengths.
 *
 * @param page Metadata for the page to fill
 * @param warp The warp processing this page
 * @param written The number of values written so far
 * @param next Byte position of the next length prefix to write.
 */
__device__ void fill_string_offset_tail(string_offset_page const& page,
                                        string_offset_warp const& warp,
                                        uint32_t written,
                                        uint32_t next)
{
  int32_t const lane = warp.thread_rank();
  warp.sync();
  for (uint64_t pos = uint64_t{written} + lane; pos <= page.num_values;
       pos += cudf::detail::warp_size) {
    page.offsets[pos] = next + prefix_bytes;
  }
}

/**
 * @brief Cooperatively scan length prefixes using one warp's shared-memory window.
 *
 * @param page Metadata for the page to read
 * @param warp The warp processing this page
 * @param window Shared-memory window to use
 * @param error_code Pointer to the error code to set if string data is corrupted
 */
__device__ void read_string_offsets_buffered(string_offset_page const& page,
                                             string_offset_warp const& warp,
                                             string_offset_window& window,
                                             kernel_error::pointer error_code)
{
  int32_t const lane = warp.thread_rank();
  // Prefixes are read from the window's 32-bit words with a two-word funnel shift.
  constexpr uint32_t word_bytes = sizeof(uint32_t);
  static_assert(prefix_bytes == word_bytes);

  uint32_t pos = 0, next = 0;
  if (page.bytes < int32_t{prefix_bytes} || page.num_values == 0) {
    fill_string_offset_tail(page, warp, pos, next);
    return;
  }
  int32_t base = 0, end = 0;
  prefetch_string_data(page, warp, next, window, base, end);

  bool scanning = true;
  while (scanning) {
    // A complete prefix inside this window is also inside the page. Keep page-end
    // and refill handling outside the common loop, using a window-relative cursor.

    // Window-relative index of the next prefix to read.
    uint32_t index = next - static_cast<uint32_t>(base);
    // Boundary of the current window.
    uint32_t const limit = static_cast<uint32_t>(end) - static_cast<uint32_t>(base) - prefix_bytes;
    // Remaining bytes in the page.
    uint32_t const remaining =
      static_cast<uint32_t>(page.bytes) - static_cast<uint32_t>(base) - prefix_bytes;
    // Add to a window-relative prefix index to get the page-relative payload offset.
    uint32_t const bias = static_cast<uint32_t>(base) + prefix_bytes;
    while (scanning && index <= limit && pos < page.num_values) {
      uint32_t const word = index / word_bytes;
      uint32_t const len =
        __funnelshift_r(window.data[word], window.data[word + 1], (index % word_bytes) * CHAR_BIT);
      // Remaining page bytes fit in INT32_MAX, so this also rejects negative lengths.
      if (len > remaining - index) {
        scanning = false;
        if (lane == 0) {
          set_error(static_cast<kernel_error::value_type>(decode_error::STRING_DATA_OVERRUN),
                    error_code);
        }
      } else {
        uint32_t const offset = bias + index;
        index += len + prefix_bytes;
        ++pos;
        if (lane == 0) { page.offsets[pos - 1] = offset; }
      }
    }

    next = static_cast<uint32_t>(base) + index;

    scanning =
      scanning && pos < page.num_values && next + prefix_bytes <= static_cast<uint32_t>(page.bytes);
    if (scanning) {
      warp.sync();  // All consumers finish before this warp reuses its window.
      prefetch_string_data(page, warp, next, window, base, end);
    }
  }
  fill_string_offset_tail(page, warp, pos, next);
}

/**
 * @brief Read long strings' length prefixes directly from global memory.
 *
 * @param page Metadata for the page to read
 * @param warp The warp processing this page
 * @param error_code Error code to set if string data is corrupted
 */
__device__ void read_string_offsets_sequential(string_offset_page const& page,
                                               string_offset_warp const& warp,
                                               kernel_error::pointer error_code)
{
  int32_t const lane = warp.thread_rank();
  uint32_t next = 0, written = page.num_values;
  if (lane == 0) {
    bool scanning = true;
    for (uint32_t pos = 0; scanning && pos < page.num_values; ++pos) {
      auto const string_offset = next + prefix_bytes;
      if (string_offset > static_cast<uint32_t>(page.bytes)) {
        written  = pos;
        scanning = false;
      } else {
        int32_t len;
        cuda::std::memcpy(&len, page.data + next, sizeof(len));
        if (len < 0 || static_cast<int64_t>(string_offset) + len > page.bytes) {
          written  = pos;
          scanning = false;
          set_error(static_cast<kernel_error::value_type>(decode_error::STRING_DATA_OVERRUN),
                    error_code);
        } else {
          page.offsets[pos] = string_offset;
          next              = string_offset + len;
        }
      }
    }
  }
  written = warp.shfl(written, 0);
  next    = warp.shfl(next, 0);

  fill_string_offset_tail(page, warp, written, next);
}

/**
 * @brief Precompute PLAIN string offsets, with one page per warp and string_offset_warps(4) warps
 * per CTA.
 *
 * Page setup uses CTA-wide barriers, so every thread sets up the pages collectively
 * before the independent warp scans start. Inactive pages and a partial final group
 * must still participate in all setup barriers.
 *
 * @param pages List of pages
 * @param chunks List of column chunks
 * @param page_string_offset_indices Device span of offsets, indexed per-page, into the column's
 * string offset buffer
 * @param page_mask Boolean vector indicating which pages need to be processed
 * @param min_row Minimum row index to read
 * @param num_rows Number of rows to read starting from min_row
 * @param error_code Error code to set if string data is corrupted
 */
CUDF_KERNEL void __launch_bounds__(string_offset_block_size)
  preprocess_string_offsets_kernel(device_span<PageInfo const> pages,
                                   device_span<ColumnChunkDesc const> chunks,
                                   device_span<size_t const> page_string_offset_indices,
                                   device_span<bool const> page_mask,
                                   size_t min_row,
                                   size_t num_rows,
                                   kernel_error::pointer error_code)
{
  constexpr uint32_t string_mask = BitOr(decode_kernel_mask::STRING,
                                         decode_kernel_mask::STRING_NESTED,
                                         decode_kernel_mask::STRING_LIST,
                                         decode_kernel_mask::STRING_STREAM_SPLIT,
                                         decode_kernel_mask::STRING_STREAM_SPLIT_NESTED,
                                         decode_kernel_mask::STRING_STREAM_SPLIT_LIST);
  __shared__ __align__(16) string_offset_scan_state state;
  __shared__ string_offset_page pages_to_process[string_offset_warps];
  __shared__ string_offset_window windows[string_offset_warps];

  auto const block = cg::this_thread_block();
  auto const warp  = cg::tiled_partition<cudf::detail::warp_size>(block);

  for (int32_t slot = 0; slot < string_offset_warps; ++slot) {
    uint32_t const page_idx = block.group_index().x * string_offset_warps + slot;
    cg::invoke_one(block, [&] { pages_to_process[slot] = {nullptr, nullptr, 0, 0, 0, false}; });
    if (page_idx < pages.size() && (page_mask.empty() || page_mask[page_idx])) {
      auto* const pp    = &pages[page_idx];
      auto const& chunk = chunks[pp->chunk_idx];
      if (chunk.physical_type != Type::FIXED_LEN_BYTE_ARRAY &&
          setup_local_page_info(&state,
                                pp,
                                chunks,
                                min_row,
                                num_rows,
                                mask_filter{string_mask},
                                page_processing_stage::STRING_BOUNDS)) {
        cg::invoke_one(block, [&] {
          // Nulls cannot be skipped yet. List pages count leaf values, including
          // continuations from the preceding page; flat pages include skipped rows.
          bool const is_list = chunk.max_level[level_type::REPETITION] != 0;
          size_t const count = is_list ? pp->nesting[chunk.max_nesting_depth - 1].batch_size
                                       : state.setup.num_rows + state.setup.first_row;
          if (count != 0) {
            pages_to_process[slot] = {
              state.stream.data_start,
              chunk.column_string_offset_base + page_string_offset_indices[page_idx],
              state.stream.dict_size,
              pp->num_input_values,
              static_cast<uint32_t>(count),
              true};
          }
        });
      }
    }
    // Finish consuming setup state before the next page can overwrite it.
    block.sync();
  }

  auto const page = pages_to_process[warp.meta_group_rank()];
  if (!page.active) { return; }

  constexpr int32_t max_avg_string_length_for_buffer = string_offset_window_bytes / 16;
  // Null-heavy pages can average less than one length prefix.
  auto const avg_string_length =
    page.bytes / page.num_input_values - static_cast<int32_t>(sizeof(int32_t));
  if (avg_string_length > max_avg_string_length_for_buffer) {
    read_string_offsets_sequential(page, warp, error_code);
  } else {
    read_string_offsets_buffered(page, warp, windows[warp.meta_group_rank()], error_code);
  }
}

}  // namespace

/**
 * @brief Launches the pre-processing kernel to fill string offsets for non-dictionary, non-FLBA
 * string columns
 *
 * @param pages List of pages
 * @param chunks List of column chunks
 * @param page_string_offset_indices Device span of offsets, indexed per-page, into the column's
 * string offset buffer
 * @param page_mask Boolean vector indicating which pages need to be processed
 * @param min_row Minimum row index to read
 * @param num_rows Number of rows to read starting from min_row
 * @param error_code Error code to set if string data is corrupted
 * @param stream CUDA stream to use
 */
void preprocess_string_offsets(cudf::detail::hostdevice_span<PageInfo> pages,
                               cudf::detail::hostdevice_span<ColumnChunkDesc const> chunks,
                               cudf::device_span<size_t const> page_string_offset_indices,
                               cudf::device_span<bool const> page_mask,
                               size_t min_row,
                               size_t num_rows,
                               kernel_error::pointer error_code,
                               cuda::stream_ref stream)
{
  if (pages.size() == 0) { return; }

  auto const num_blocks = cuda::ceil_div(pages.size(), size_t{string_offset_warps});
  preprocess_string_offsets_kernel<<<num_blocks, string_offset_block_size, 0, stream.get()>>>(
    pages, chunks, page_string_offset_indices, page_mask, min_row, num_rows, error_code);
  CUDF_CUDA_TRY(cudaGetLastError());
}

}  // namespace cudf::io::parquet::detail
