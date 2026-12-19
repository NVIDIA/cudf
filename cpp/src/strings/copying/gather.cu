/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/detail/iterator.cuh>
#include <cudf/detail/offsets_iterator_factory.cuh>
#include <cudf/detail/utilities/cuda.cuh>
#include <cudf/detail/utilities/cuda_memcpy.hpp>
#include <cudf/detail/utilities/integer_utils.hpp>
#include <cudf/strings/detail/gather.cuh>
#include <cudf/strings/detail/gather.hpp>
#include <cudf/strings/detail/strings_children.cuh>
#include <cudf/strings/detail/utilities.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/pinned_memory.hpp>

#include <cuda/buffer>
#include <cuda/iterator>
#include <cuda/std/bit>
#include <cuda/std/cstddef>
#include <cuda/std/utility>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace cudf::strings::detail {
namespace {

struct gather_string_column {
  size_type const* input_offsets;
  char const* input_chars;
  size_type* output_offsets;
  char* output_chars;
};
namespace gather_strings_plan {
constexpr int threads_per_block = 256;
constexpr int lanes_per_row     = 4;
static_assert(threads_per_block % lanes_per_row == 0);
constexpr std::size_t rows_per_copy_block = threads_per_block / lanes_per_row;
constexpr std::size_t max_copy_blocks     = 65'535;

/** All warp lanes participate, including groups beyond the last row. */
__device__ inline void copy_group(gather_string_column col,
                                  cuda::std::size_t source_row,
                                  size_type destination,
                                  size_type rows)
{
  auto const lane = threadIdx.x % lanes_per_row;
  size_type begin = 0, length = 0, target = 0;
  if (source_row < static_cast<cuda::std::size_t>(rows)) {
    begin  = col.input_offsets[source_row];
    length = col.input_offsets[source_row + 1] - begin;
    target = col.output_offsets[destination];
  }
  // Balance individual strings without a separate size/skew sampling pass.
  auto long_rows   = __ballot_sync(0xffff'ffffu, lane == 0 && length > 128);
  auto medium_rows = __ballot_sync(0xffff'ffffu, lane == 0 && length > 8 && length <= 128);
  if (length <= 8) {
    for (size_type byte = lane; byte < length; byte += lanes_per_row) {
      col.output_chars[int64_t{target} + byte] = col.input_chars[int64_t{begin} + byte];
    }
  }
  // Two 16-lane groups copy medium strings; every lane also participates
  // when the last queue entry occupies only one half warp.
  auto const warp_lane = threadIdx.x % cudf::detail::warp_size;
  while (medium_rows) {
    auto const first = __ffs(medium_rows) - 1;
    medium_rows &= medium_rows - 1;
    bool const has_second = medium_rows != 0;
    auto const second     = has_second ? __ffs(medium_rows) - 1 : first;
    if (has_second) { medium_rows &= medium_rows - 1; }
    auto const owner  = warp_lane < 16 ? first : second;
    auto const source = __shfl_sync(0xffff'ffffu, begin, owner);
    auto const output = __shfl_sync(0xffff'ffffu, target, owner);
    auto count        = __shfl_sync(0xffff'ffffu, length, owner);
    if (warp_lane >= 16 && !has_second) { count = 0; }
    for (size_type byte = warp_lane % 16; byte < count; byte += 16) {
      col.output_chars[int64_t{output} + byte] = col.input_chars[int64_t{source} + byte];
    }
  }
  if (long_rows) {
    auto const alignment_offset =
      cuda::std::bit_cast<std::uintptr_t>(col.output_chars) % sizeof(uint4);
    while (long_rows) {
      auto const leader = __ffs(long_rows) - 1;
      auto const source = __shfl_sync(0xffff'ffffu, begin, leader);
      auto const output = __shfl_sync(0xffff'ffffu, target, leader);
      auto const count  = __shfl_sync(0xffff'ffffu, length, leader);
      copy_string_warp(col.input_chars + source,
                       col.output_chars,
                       output,
                       int64_t{output} + count,
                       alignment_offset,
                       warp_lane);
      long_rows &= long_rows - 1;
    }
  }
}

CUDF_KERNEL void copy_characters(gather_string_column const* columns,
                                 size_type const* gather_map,
                                 size_type rows)
{
  auto const col = columns[blockIdx.y];
  for (auto base = cuda::std::size_t{blockIdx.x} * rows_per_copy_block;
       base < static_cast<cuda::std::size_t>(rows);
       base += cuda::std::size_t{gridDim.x} * rows_per_copy_block) {
    auto const output_row = base + threadIdx.x / lanes_per_row;
    auto const in_bounds  = output_row < static_cast<cuda::std::size_t>(rows);
    auto const source     = in_bounds ? gather_map[output_row] : rows;
    auto const target     = in_bounds ? static_cast<size_type>(output_row) : 0;
    copy_group(col, source, target, rows);
  }
}

}  // namespace gather_strings_plan

CUDF_KERNEL void gather_string_sizes(gather_string_column const* columns,
                                     size_type num_columns,
                                     size_type num_rows,
                                     size_type* sizes)
{
  auto const column = cudf::detail::grid_1d::global_thread_id();
  if (column < num_columns) {
    sizes[column] = columns[column].input_offsets[num_rows] - columns[column].input_offsets[0];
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

}  // namespace

void copy_unchanged_rows(strings_column_view const& input,
                         bool const* d_changed,
                         char* d_out_chars,
                         column_view const& out_offsets,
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
  auto const d_out_offsets = cudf::detail::offsetalator_factory::make_input_iterator(out_offsets);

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

std::unique_ptr<table> gather_non_null_permutation(table_view const& input,
                                                   device_span<size_type const> gather_map,
                                                   cuda::stream_ref stream,
                                                   cudf::memory_resources mr)
{
  auto const rows    = input.num_rows();
  auto const columns = input.num_columns();
  CUDF_EXPECTS(gather_map.size() == static_cast<std::size_t>(rows),
               "Permutation size must match the input row count");
  constexpr size_type max_copy_columns = 65'535;
  CUDF_EXPECTS(columns <= max_copy_columns, "Input must have at most 65,535 columns");
  for (auto const& column : input) {
    CUDF_EXPECTS(column.type().id() == type_id::STRING, "Input columns must have STRING type");
    CUDF_EXPECTS(not column.has_nulls(), "Input columns must not contain nulls");
    // Empty STRING columns need not have an offsets child.
    if (rows != 0) {
      CUDF_EXPECTS(strings_column_view(column).offsets().type().id() == type_id::INT32,
                   "Input columns must use INT32 offsets");
    }
  }
  if (columns == 0) {
    return std::make_unique<table>(std::vector<std::unique_ptr<column>>{}, rows);
  }
  if (rows == 0) { return empty_like(input); }
  auto const temp_mr   = mr.get_temporary_mr();
  auto const output_mr = mr.get_output_mr();
  std::vector<gather_string_column> descriptors;
  std::vector<std::unique_ptr<column>> offsets;
  descriptors.reserve(columns);
  offsets.reserve(columns);

  // A complete permutation preserves each sliced column's total character count.
  // Read the input boundaries in one batch before allocating or scanning the output columns.
  for (auto const& column : input) {
    auto const strings = strings_column_view(column);
    descriptors.push_back({strings.offsets().data<size_type>() + column.offset(),
                           strings.chars_begin(stream),
                           nullptr,
                           nullptr});
  }
  // Small readbacks avoid a descriptor upload and sizing kernel. On CUDA 12, however,
  // memcpy_batch_async submits one runtime copy per boundary (CUDA 13 also falls back
  // on the legacy default stream), so its fixed cost grows with the number of boundaries.
  // Count transfers rather than columns: a zero-offset view, including a prefix slice,
  // only needs its last offset; a nonzero-offset slice needs both endpoints.
  auto const boundary_copies =
    columns +
    std::count_if(input.begin(), input.end(), [](auto const& c) { return c.offset() != 0; });
  // L4/CUDA 12.9 measurements with empty strings put the zero-offset crossover near
  // 5-6 columns: four copies were clearly faster, while six were approximately tied.
  // Keep a conservative limit of four boundary copies; this is a tuning choice,
  // not a hardware-independent crossover. Fully sliced inputs reach it at two columns.
  constexpr size_type max_direct_boundary_copies = 4;
  // Use uninitialized pinned storage to avoid the host-vector allocator's stream wait
  // for CPU initialization. The first half holds the final sizes (or last offsets),
  // and the second half holds first offsets for the direct-readback path.
  cuda::device_buffer<size_type> size_storage(
    stream, cudf::get_pinned_memory_resource(), std::size_t{2} * columns, cuda::no_init);
  auto char_sizes =
    host_span<size_type>{size_storage.data(), static_cast<std::size_t>(columns), true};
  if (boundary_copies <= max_direct_boundary_copies) {
    std::vector<void*> destinations;
    std::vector<void const*> sources;
    destinations.reserve(boundary_copies);
    sources.reserve(boundary_copies);
    for (size_type i = 0; i < columns; ++i) {
      destinations.push_back(size_storage.data() + i);
      sources.push_back(descriptors[i].input_offsets + rows);
      if (input.column(i).offset() != 0) {
        destinations.push_back(size_storage.data() + columns + i);
        sources.push_back(descriptors[i].input_offsets);
      }
    }
    std::vector<std::size_t> copy_sizes(sources.size(), sizeof(size_type));
    auto const copy_status = cudf::detail::memcpy_batch_async(
      destinations.data(), sources.data(), copy_sizes.data(), sources.size(), stream);
    // Drain a partially submitted batch before reporting an error or releasing destinations.
    cudf::detail::sync_stream(stream);
    CUDF_CUDA_TRY(copy_status);
    for (size_type i = 0; i < columns; ++i) {
      if (input.column(i).offset() != 0) { char_sizes[i] -= size_storage.data()[columns + i]; }
    }
  } else {
    // Pack all size differences on the device, keeping transfer submission count constant:
    // one descriptor H2D, one sizing kernel, and one contiguous D2H, followed by one wait.
    cuda::device_buffer<gather_string_column> device_columns(
      stream, temp_mr, columns, cuda::no_init);
    cuda::device_buffer<size_type> device_sizes(stream, temp_mr, columns, cuda::no_init);
    try {
      cudf::detail::cuda_memcpy_async<gather_string_column>(
        device_columns, host_span<gather_string_column const>{descriptors}, stream);
      gather_string_sizes<<<
        cudf::detail::grid_1d{columns, gather_strings_plan::threads_per_block}.num_blocks,
        gather_strings_plan::threads_per_block,
        0,
        stream.get()>>>(device_columns.data(), columns, rows, device_sizes.data());
      CUDF_CUDA_TRY(cudaPeekAtLastError());
      cudf::detail::cuda_memcpy<size_type>(char_sizes, device_sizes, stream);
    } catch (...) {
      // CUDA 13 can defer reading descriptors until the stream reaches its upload. If a later
      // operation throws, wait before unwinding so descriptors and the pinned readback buffer
      // remain alive until all queued copies complete.
      cudf::detail::sync_stream(stream);
      throw;
    }
  }

  // Let the offsets utility construct the scan iterator to avoid nested index arithmetic.
  auto const sizes = [&](size_type const* input_offsets) {
    return [map = gather_map.data(), input_offsets] __device__(size_type i) -> size_type {
      auto const row = map[i];
      return input_offsets[row + 1] - input_offsets[row];
    };
  };
  std::vector<cuda::device_buffer<char>> chars;
  std::vector<gather_string_column> copy_columns;
  chars.reserve(columns);
  copy_columns.reserve(columns);
  for (size_type i = 0; i < columns; ++i) {
    auto const size_at = sizes(descriptors[i].input_offsets);
    offsets.push_back(
      cudf::strings::detail::make_offsets_child_column(size_at, rows, char_sizes[i], stream, mr));
    if (offsets.back()->type().id() == type_id::INT64) {
      auto const pairs = cuda::transform_iterator(
        cuda::counting_iterator<size_type>{0},
        [map = gather_map.data(), column = descriptors[i]] __device__(
          size_type row) -> cuda::std::pair<char const*, size_type> {
          auto const source = map[row];
          auto const offset = column.input_offsets[source];
          return {column.input_chars + offset, column.input_offsets[source + 1] - offset};
        });
      chars.push_back(cudf::strings::detail::make_chars_buffer(
        offsets.back()->view(), char_sizes[i], pairs, rows, stream, mr));
    } else {
      chars.emplace_back(stream, output_mr, char_sizes[i], cuda::no_init);
      descriptors[i].output_offsets = offsets.back()->mutable_view().data<size_type>();
      descriptors[i].output_chars   = chars.back().data();
      if (char_sizes[i] != 0) { copy_columns.push_back(descriptors[i]); }
    }
  }

  if (!copy_columns.empty()) {
    cuda::device_buffer<gather_string_column> device_columns(
      stream, temp_mr, copy_columns.size(), cuda::no_init);
    // Complete this upload before releasing or reusing its pageable host source on every path.
    cudf::detail::cuda_memcpy<gather_string_column>(
      device_span<gather_string_column>{device_columns.data(), copy_columns.size()},
      host_span<gather_string_column const>{copy_columns.data(), copy_columns.size()},
      stream);
    auto const blocks = std::min<std::size_t>(
      gather_strings_plan::max_copy_blocks,
      cudf::detail::div_rounding_up_safe(static_cast<std::size_t>(rows),
                                         gather_strings_plan::rows_per_copy_block));
    gather_strings_plan::copy_characters<<<dim3(blocks, copy_columns.size()),
                                           gather_strings_plan::threads_per_block,
                                           0,
                                           stream.get()>>>(
      device_columns.data(), gather_map.data(), rows);
    CUDF_CUDA_TRY(cudaPeekAtLastError());
  }

  std::vector<std::unique_ptr<column>> output;
  output.reserve(columns);
  for (size_type i = 0; i < columns; ++i) {
    output.push_back(cudf::make_strings_column(
      rows,
      std::move(offsets[i]),
      std::move(chars[i]),
      0,
      cuda::device_buffer<bitmask_type>(stream, output_mr, 0, cuda::no_init)));
  }
  return std::make_unique<table>(std::move(output));
}

}  // namespace cudf::strings::detail
