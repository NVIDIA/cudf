/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cudf/column/column.hpp>
#include <cudf/column/column_device_view.cuh>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/detail/offsets_iterator_factory.cuh>
#include <cudf/detail/utilities/cuda.cuh>
#include <cudf/detail/utilities/grid_1d.cuh>
#include <cudf/detail/utilities/integer_utils.hpp>
#include <cudf/strings/detail/strings_children.cuh>
#include <cudf/strings/detail/utilities.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/prefetch.hpp>

#include <cub/device/device_memcpy.cuh>
#include <cuda/buffer>
#include <cuda/functional>
#include <cuda/iterator>
#include <cuda/std/bit>
#include <cuda/std/execution>
#include <cuda/std/iterator>
#include <cuda/stream>
#include <thrust/binary_search.h>
#include <thrust/execution_policy.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <memory>

namespace cudf {
namespace strings {
namespace detail {

// Helper function for loading 16B from a potentially unaligned memory location to registers.
__forceinline__ __device__ uint4 load_uint4(char const* ptr)
{
  auto const offset       = reinterpret_cast<std::uintptr_t>(ptr) % 4;
  auto const* aligned_ptr = reinterpret_cast<unsigned int const*>(ptr - offset);
  auto const shift        = offset * 8;

  uint4 regs = {aligned_ptr[0], aligned_ptr[1], aligned_ptr[2], aligned_ptr[3]};
  uint tail  = 0;
  if (shift) tail = aligned_ptr[4];

  regs.x = __funnelshift_r(regs.x, regs.y, shift);
  regs.y = __funnelshift_r(regs.y, regs.z, shift);
  regs.z = __funnelshift_r(regs.z, regs.w, shift);
  regs.w = __funnelshift_r(regs.w, tail, shift);

  return regs;
}

/**
 * @brief Cooperatively copy one string with a full warp, using aligned 16-byte stores.
 *
 * The byte copies at either end keep unaligned loads within the input string. All warp lanes
 * participate, including when the string is too short for vectorized copies.
 *
 * @param in_start First character of the input string
 * @param out_chars Output character buffer
 * @param out_start First output byte for this string
 * @param out_end One past the last output byte for this string
 * @param alignment_offset Output buffer address modulo `sizeof(uint4)`
 * @param warp_lane Lane within the warp
 */
__forceinline__ __device__ void copy_string_warp(char const* in_start,
                                                 char* out_chars,
                                                 int64_t out_start,
                                                 int64_t out_end,
                                                 std::size_t alignment_offset,
                                                 std::size_t warp_lane)
{
  constexpr size_t out_datatype_size = sizeof(uint4);
  constexpr size_t in_datatype_size  = sizeof(uint);

  // Reserve four bytes at each end so load_uint4 cannot read beyond the input string.
  int64_t const out_start_aligned =
    (out_start + in_datatype_size + alignment_offset + out_datatype_size - 1) / out_datatype_size *
      out_datatype_size -
    alignment_offset;
  int64_t const out_end_aligned =
    (out_end - in_datatype_size + alignment_offset) / out_datatype_size * out_datatype_size -
    alignment_offset;

  for (int64_t ichar = out_start_aligned + warp_lane * out_datatype_size; ichar < out_end_aligned;
       ichar += cudf::detail::warp_size * out_datatype_size) {
    // The bounds already align out_chars + ichar; avoid converting back to a uint4 index.
    *cuda::std::bit_cast<uint4*>(out_chars + ichar) = load_uint4(in_start + (ichar - out_start));
  }

  if (out_end_aligned <= out_start_aligned) {
    for (auto ichar = out_start + warp_lane; ichar < out_end; ichar += cudf::detail::warp_size) {
      out_chars[ichar] = in_start[ichar - out_start];
    }
  } else {
    if (out_start + warp_lane < out_start_aligned) {
      out_chars[out_start + warp_lane] = in_start[warp_lane];
    }
    auto const ichar = out_end_aligned + warp_lane;
    if (ichar < out_end) { out_chars[ichar] = in_start[ichar - out_start]; }
  }
}

/**
 * @brief Copies each unchanged row from the input to the output
 *
 * Each row is copied by a group of `threads_per_row` consecutive threads.
 * Rows where `d_changed[idx]` is true are skipped: the caller writes those separately.
 * Null rows should have an output size of 0 and so copy nothing.
 *
 * @tparam threads_per_row Number of threads copying one row: a power of 2 no larger than a warp
 */
template <int threads_per_row>
CUDF_KERNEL void copy_unchanged_rows_kernel(char const* d_in_chars,
                                            cudf::detail::input_offsetalator d_in_offsets,
                                            bool const* d_changed,
                                            char* d_out_chars,
                                            cudf::detail::input_offsetalator d_out_offsets,
                                            size_type num_rows)
{
  auto const tid = cudf::detail::grid_1d::global_thread_id();
  auto const idx = static_cast<size_type>(tid / threads_per_row);
  if (idx >= num_rows || d_changed[idx]) { return; }
  auto const lane      = static_cast<int64_t>(tid % threads_per_row);
  auto const d_src     = d_in_chars + d_in_offsets[idx];
  auto const out_start = d_out_offsets[idx];
  auto const out_end   = d_out_offsets[idx + 1];
  if constexpr (threads_per_row == cudf::detail::warp_size) {
    // a full warp per row: use the vectorized warp copy
    auto const alignment_offset = cuda::std::bit_cast<std::uintptr_t>(d_out_chars) % sizeof(uint4);
    copy_string_warp(d_src, d_out_chars, out_start, out_end, alignment_offset, lane);
  } else {
    // the threads of a row copy consecutive bytes so their accesses are coalesced
    auto const d_dst = d_out_chars + out_start;
    auto const size  = out_end - out_start;
    for (auto i = lane; i < size; i += threads_per_row) {
      d_dst[i] = d_src[i];
    }
  }
}

/**
 * @brief Copies the unchanged rows from the input to the output
 *
 * This is for functions (e.g. replace) whose output row is the input row when nothing in
 * it changes. A sizing pass records which rows change, this copies the others, and the write
 * pass can then return immediately for the unchanged rows.
 *
 * The number of threads per row is chosen from the average row size so that each thread
 * copies about 8 bytes of an average row. Rows averaging 256 bytes or more are each copied
 * by a full warp using `copy_string_warp`.
 *
 * @param input Input strings column
 * @param d_changed Per row: true if the row is written by the caller and so is not copied
 * @param d_out_chars Output chars buffer
 * @param d_out_offsets Output offsets
 * @param avg_bytes Average number of bytes per output row
 * @param stream CUDA stream used for the kernel launch
 */
inline void copy_unchanged_rows(strings_column_view const& input,
                                bool const* d_changed,
                                char* d_out_chars,
                                cudf::detail::input_offsetalator d_out_offsets,
                                int64_t avg_bytes,
                                cuda::stream_ref stream)
{
  auto const num_rows        = input.size();
  auto const threads_per_row = static_cast<int>(
    std::min(cuda::std::bit_ceil(static_cast<uint64_t>(std::max(avg_bytes / 8, int64_t{1}))),
             static_cast<uint64_t>(cudf::detail::warp_size)));

  auto const d_in_chars = input.chars_begin(stream);
  auto const d_in_offsets =
    cudf::detail::offsetalator_factory::make_input_iterator(input.offsets(), input.offset());

  auto const launch = [&](auto kernel) {
    auto constexpr block_size = 256;
    auto const grid =
      cudf::detail::grid_1d{static_cast<thread_index_type>(num_rows) * threads_per_row, block_size};
    kernel<<<grid.num_blocks, block_size, 0, stream.get()>>>(
      d_in_chars, d_in_offsets, d_changed, d_out_chars, d_out_offsets, num_rows);
    CUDF_CUDA_TRY(cudaGetLastError());
  };
  switch (threads_per_row) {
    case 1: launch(copy_unchanged_rows_kernel<1>); break;
    case 2: launch(copy_unchanged_rows_kernel<2>); break;
    case 4: launch(copy_unchanged_rows_kernel<4>); break;
    case 8: launch(copy_unchanged_rows_kernel<8>); break;
    case 16: launch(copy_unchanged_rows_kernel<16>); break;
    default: launch(copy_unchanged_rows_kernel<32>); break;
  }
}

/**
 * @brief Gather characters from the input iterator, with string parallel strategy.
 *
 * This strategy assigns strings to warps so that each warp can cooperatively copy from the input
 * location of the string to the corresponding output location. Large datatype (uint4) is used for
 * stores. This strategy is best suited for large strings.
 *
 * @tparam StringIterator Iterator should produce `string_view` objects.
 * @tparam MapIterator Iterator for retrieving integer indices of the `StringIterator`.
 *
 * @param strings_begin Start of the iterator to retrieve `string_view` instances.
 * @param out_chars Output buffer for gathered characters.
 * @param out_offsets The offset values associated with the output buffer.
 * @param string_indices Start of index iterator.
 * @param total_out_strings Number of output strings to be gathered.
 */
template <typename StringIterator, typename MapIterator>
CUDF_KERNEL void gather_chars_fn_string_parallel(StringIterator strings_begin,
                                                 char* out_chars,
                                                 cudf::detail::input_offsetalator const out_offsets,
                                                 MapIterator string_indices,
                                                 size_type total_out_strings)
{
  auto const global_thread_id = cudf::detail::grid_1d::global_thread_id();
  auto const global_warp_id   = global_thread_id / cudf::detail::warp_size;
  auto const warp_lane        = global_thread_id % cudf::detail::warp_size;
  auto const nwarps           = cudf::detail::grid_1d::grid_stride() / cudf::detail::warp_size;

  auto const alignment_offset = cuda::std::bit_cast<std::uintptr_t>(out_chars) % sizeof(uint4);

  for (auto istring = global_warp_id; istring < total_out_strings; istring += nwarps) {
    auto const out_start = out_offsets[istring];
    auto const out_end   = out_offsets[istring + 1];

    // This check is necessary because string_indices[istring] may be out of bound.
    if (out_start == out_end) continue;

    copy_string_warp(strings_begin[string_indices[istring]].data(),
                     out_chars,
                     out_start,
                     out_end,
                     alignment_offset,
                     warp_lane);
  }
}

/**
 * @brief Gather characters from the input iterator, with char parallel strategy.
 *
 * This strategy assigns characters to threads, and uses binary search for getting the string
 * index. To improve the binary search performance, fixed number of strings per threadblock is
 * used. This strategy is best suited for small strings.
 *
 * @tparam StringIterator Iterator should produce `string_view` objects.
 * @tparam MapIterator Iterator for retrieving integer indices of the `StringIterator`.
 *
 * @param strings_begin Start of the iterator to retrieve `string_view` instances.
 * @param out_chars Output buffer for gathered characters.
 * @param out_offsets The offset values associated with the output buffer.
 * @param string_indices Start of index iterator.
 * @param total_out_strings Number of output strings to be gathered.
 */
template <int strings_per_threadblock, typename StringIterator, typename MapIterator>
CUDF_KERNEL void gather_chars_fn_char_parallel(StringIterator strings_begin,
                                               char* out_chars,
                                               cudf::detail::input_offsetalator const out_offsets,
                                               MapIterator string_indices,
                                               size_type total_out_strings)
{
  __shared__ int64_t out_offsets_threadblock[strings_per_threadblock + 1];

  // Current thread block will process output strings starting at `begin_out_string_idx`.
  size_type begin_out_string_idx = blockIdx.x * strings_per_threadblock;

  // Number of strings to be processed by the current threadblock.
  size_type strings_current_threadblock =
    min(strings_per_threadblock, total_out_strings - begin_out_string_idx);

  if (strings_current_threadblock <= 0) return;

  // Collectively load offsets of strings processed by the current thread block.
  for (size_type idx = threadIdx.x; idx <= strings_current_threadblock; idx += blockDim.x) {
    out_offsets_threadblock[idx] = out_offsets[idx + begin_out_string_idx];
  }
  __syncthreads();

  for (int64_t out_ibyte = threadIdx.x + out_offsets_threadblock[0];
       out_ibyte < out_offsets_threadblock[strings_current_threadblock];
       out_ibyte += blockDim.x) {
    // binary search for the string index corresponding to out_ibyte
    auto const string_idx_iter =
      cuda::std::prev(thrust::upper_bound(thrust::seq,
                                          out_offsets_threadblock,
                                          out_offsets_threadblock + strings_current_threadblock,
                                          out_ibyte));
    size_type string_idx = cuda::std::distance(out_offsets_threadblock, string_idx_iter);

    // calculate which character to load within the string
    auto const icharacter = out_ibyte - out_offsets_threadblock[string_idx];

    size_type in_string_idx = string_indices[begin_out_string_idx + string_idx];
    out_chars[out_ibyte]    = strings_begin[in_string_idx].data()[icharacter];
  }
}

/**
 * @brief Returns a new strings column using the specified indices to select
 * elements from the `strings` column.
 *
 * Caller must update the validity mask in the output column.
 *
 * ```
 * s1 = ["a", "b", "c", "d", "e", "f"]
 * map = [0, 2]
 * s2 = gather<true>( s1, map.begin(), map.end() )
 * s2 is ["a", "c"]
 * ```
 *
 * @tparam NullifyOutOfBounds If true, indices outside the column's range are nullified.
 * @tparam MapIterator Iterator for retrieving integer indices of the column.
 *
 * @param strings Strings instance for this operation.
 * @param begin Start of index iterator.
 * @param end End of index iterator.
 * @param stream CUDA stream used for device memory operations and kernel launches.
 * @param mr Memory resources used for temporary allocations and the returned column.
 * @return New strings column containing the gathered strings.
 */
template <bool NullifyOutOfBounds, typename MapIterator>
std::unique_ptr<cudf::column> gather(strings_column_view const& strings,
                                     MapIterator begin,
                                     MapIterator end,
                                     cuda::stream_ref stream,
                                     cudf::memory_resources mr)
{
  auto const output_mr = mr.get_output_mr();
  auto const temp_mr   = mr.get_temporary_mr();

  auto const output_count = std::distance(begin, end);
  if (output_count == 0) return make_empty_column(type_id::STRING);

  // build offsets column
  auto const d_strings    = column_device_view::create(strings.parent(), stream, mr.as_temporary());
  auto const d_in_offsets = cudf::detail::offsetalator_factory::make_input_iterator(
    strings.is_empty() ? make_empty_column(type_id::INT32)->view() : strings.offsets(),
    strings.offset());

  auto sizes_itr = cuda::transform_iterator(
    begin,
    cuda::proclaim_return_type<size_type>(
      [d_strings = *d_strings, d_in_offsets] __device__(size_type idx) {
        if (NullifyOutOfBounds && (idx < 0 || idx >= d_strings.size())) { return 0; }
        if (not d_strings.is_valid(idx)) { return 0; }
        return static_cast<size_type>(d_in_offsets[idx + 1] - d_in_offsets[idx]);
      }));

  auto [out_offsets_column, out_char_bytes] = cudf::strings::detail::make_offsets_child_column(
    sizes_itr, sizes_itr + output_count, stream, mr);

  // build out offset view
  auto const offsets_view =
    cudf::detail::offsetalator_factory::make_input_iterator(out_offsets_column->view());
  cudf::prefetch::detail::prefetch(strings.chars_begin(stream), strings.chars_size(stream), stream);

  // build output char column
  auto out_chars_data = cuda::device_buffer<char>(stream, output_mr, out_char_bytes, cuda::no_init);
  cudf::prefetch::detail::prefetch(out_chars_data.data(), out_chars_data.size(), stream);
  auto d_out_chars = out_chars_data.data();

  constexpr int warps_per_threadblock = 4;
  // String parallel strategy will be used if average string length is above this threshold.
  // Otherwise, char parallel strategy will be used.
  constexpr int64_t string_parallel_threshold = 32;

  int64_t const average_string_length = out_char_bytes / output_count;

  if (average_string_length > string_parallel_threshold) {
    constexpr int max_threadblocks = 65536;
    auto const grid_size =
      min(cudf::detail::div_rounding_up_safe(static_cast<int64_t>(output_count),
                                             static_cast<int64_t>(warps_per_threadblock)),
          static_cast<int64_t>(max_threadblocks));
    gather_chars_fn_string_parallel<<<grid_size,
                                      warps_per_threadblock * cudf::detail::warp_size,
                                      0,
                                      stream.get()>>>(
      d_strings->begin<string_view>(), d_out_chars, offsets_view, begin, output_count);
  } else {
    // Threshold is based on empirical data on H100.
    // If row count is above this threshold we use the cub::DeviceMemcpy::Batched API, otherwise we
    // use the custom cuDF kernel.
    constexpr int64_t cub_batch_copy_threshold = 1024 * 1024 * 0.5;

    if (output_count < cub_batch_copy_threshold) {
      constexpr int strings_per_threadblock = 32;
      auto const grid_size                  = cudf::detail::div_rounding_up_safe(
        static_cast<int64_t>(output_count), static_cast<int64_t>(strings_per_threadblock));
      gather_chars_fn_char_parallel<strings_per_threadblock>
        <<<grid_size, warps_per_threadblock * cudf::detail::warp_size, 0, stream.get()>>>(
          d_strings->begin<string_view>(), d_out_chars, offsets_view, begin, output_count);
    } else {
      // Iterator over the character column of input strings to gather
      auto in_chars_itr = cuda::transform_iterator(
        begin,
        cuda::proclaim_return_type<char const*>([d_strings = *d_strings] __device__(size_type idx) {
          if (NullifyOutOfBounds && (idx < 0 || idx >= d_strings.size())) {
            return static_cast<char const*>(nullptr);
          }
          if (not d_strings.is_valid(idx)) { return static_cast<char const*>(nullptr); }
          return d_strings.element<string_view>(idx).data();
        }));

      // Iterator over the output locations to write the output
      auto out_chars_itr = cudf::detail::make_counting_transform_iterator(
        0,
        cuda::proclaim_return_type<char*>(
          [d_strings = *d_strings, offsets_view, d_out_chars] __device__(size_type idx) {
            return d_out_chars + offsets_view[idx];
          }));

      auto env = cuda::std::execution::env{
        cuda::std::execution::prop{cuda::get_stream_t{}, stream},
        cuda::std::execution::prop{cuda::mr::get_memory_resource_t{}, temp_mr}};
      CUDF_CUDA_TRY(
        cub::DeviceMemcpy::Batched(in_chars_itr, out_chars_itr, sizes_itr, output_count, env));
    }
  }

  return make_strings_column(output_count,
                             std::move(out_offsets_column),
                             std::move(out_chars_data),
                             0,  // caller sets these
                             cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
}

/**
 * @brief Returns a new strings column using the specified indices to select
 * elements from the `strings` column.
 *
 * Caller must update the validity mask in the output column.
 *
 * ```
 * s1 = ["a", "b", "c", "d", "e", "f"]
 * map = [0, 2]
 * s2 = gather( s1, map.begin(), map.end(), true )
 * s2 is ["a", "c"]
 * ```
 *
 * @tparam MapIterator Iterator for retrieving integer indices of the column.
 *
 * @param strings Strings instance for this operation.
 * @param begin Start of index iterator.
 * @param end End of index iterator.
 * @param nullify_out_of_bounds If true, indices outside the column's range are nullified.
 * @param stream CUDA stream used for device memory operations and kernel launches.
 * @param mr Memory resources used for temporary allocations and the returned column.
 * @return New strings column containing the gathered strings.
 */
template <typename MapIterator>
std::unique_ptr<cudf::column> gather(strings_column_view const& strings,
                                     MapIterator begin,
                                     MapIterator end,
                                     bool nullify_out_of_bounds,
                                     cuda::stream_ref stream,
                                     cudf::memory_resources mr)
{
  if (nullify_out_of_bounds) return gather<true>(strings, begin, end, stream, mr);
  return gather<false>(strings, begin, end, stream, mr);
}

}  // namespace detail
}  // namespace strings
}  // namespace cudf
