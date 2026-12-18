/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "strings/regex/glushkov.cuh"
#include "strings/regex/regex.cuh"

#include <cudf/column/column_factories.hpp>
#include <cudf/detail/offsets_iterator_factory.cuh>
#include <cudf/detail/sizes_to_offsets_iterator.cuh>
#include <cudf/detail/utilities/cuda.cuh>
#include <cudf/detail/utilities/grid_1d.cuh>
#include <cudf/strings/detail/gather.hpp>
#include <cudf/strings/detail/strings_children.cuh>
#include <cudf/strings/detail/utilities.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cuda/buffer>
#include <cuda/stream>

#include <algorithm>
#include <ranges>
#include <stdexcept>

namespace cudf {
namespace strings {
namespace detail {

constexpr auto regex_launch_kernel_block_size = 256;

/**
 * @brief Requests the smallest shared memory carveout that does not reduce the
 * occupancy of the given regex kernel
 *
 * Each regex thread scans its own string so these kernels are sensitive to the L1 cache size.
 * By default, the driver may reserve much more shared memory than these kernels need.
 * Requesting a smaller carveout leaves more of the unified L1/shared storage for L1.
 *
 * The search below adds roughly 5us of host overhead per launch which is only noticeable
 * for very small inputs. The result could be cached per kernel and `shmem_size` if needed.
 *
 * The carveout is a process-wide attribute of the kernel and the search sets intermediate values
 * before the final one. A concurrent launch of the same kernel from another host thread may use
 * one of those values, and concurrent searches may cause each other to choose a larger or smaller
 * carveout than needed. The carveout is only a hint so this can only affect occupancy and never
 * correctness.
 *
 * @param kernel The kernel to be launched
 * @param shmem_size Dynamic shared memory size per block in bytes
 */
template <typename Kernel>
void set_regex_carveout(Kernel kernel, int32_t shmem_size)
{
  auto const blocks_per_sm = [&](int percent) {
    CUDF_CUDA_TRY(
      cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, percent));
    int blocks = 0;
    CUDF_CUDA_TRY(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &blocks, kernel, regex_launch_kernel_block_size, shmem_size));
    return blocks;
  };
  // binary search for the smallest carveout percentage that keeps the maximum occupancy
  auto const max_blocks = blocks_per_sm(100);
  if (max_blocks <= 0) { return; }
  auto const percents = std::views::iota(0, 100);
  auto const itr      = std::ranges::partition_point(
    percents, [&](int percent) { return blocks_per_sm(percent) < max_blocks; });
  auto const carveout = itr == percents.end() ? 100 : *itr;
  CUDF_CUDA_TRY(
    cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, carveout));
}

template <typename ForEachFunction, typename ProgDevice>
CUDF_KERNEL void for_each_kernel(ForEachFunction fn, ProgDevice const d_prog, size_type size)
{
  extern __shared__ u_char shmem[];
  if (threadIdx.x == 0) { d_prog.store(shmem); }
  __syncthreads();
  auto s_prog = ProgDevice::load(d_prog, shmem);

  auto const thread_idx = cudf::detail::grid_1d::global_thread_id();
  auto const stride     = s_prog.thread_count();
  if (thread_idx < stride) {
    for (auto idx = thread_idx; idx < size; idx += stride) {
      fn(idx, s_prog, thread_idx);
    }
  }
}

template <typename ForEachFunction, typename ProgDevice>
void launch_for_each_kernel(ForEachFunction fn,
                            ProgDevice& d_prog,
                            size_type size,
                            cuda::stream_ref stream,
                            cudf::memory_resources mr)
{
  auto [buffer_size, thread_count] = d_prog.compute_strided_working_memory(size);

  auto d_buffer =
    cuda::device_buffer<std::byte>(stream, mr.get_temporary_mr(), buffer_size, cuda::no_init);
  d_prog.set_working_memory(d_buffer.data(), thread_count);

  auto const shmem_size = d_prog.compute_shared_memory_size();
  set_regex_carveout(for_each_kernel<ForEachFunction, ProgDevice>, shmem_size);
  cudf::detail::grid_1d grid{thread_count, regex_launch_kernel_block_size};
  for_each_kernel<<<grid.num_blocks, grid.num_threads_per_block, shmem_size, stream.get()>>>(
    fn, d_prog, size);
  CUDF_CUDA_TRY(cudaGetLastError());
}

template <typename TransformFunction, typename ProgDevice, typename OutputType>
CUDF_KERNEL void transform_kernel(TransformFunction fn,
                                  ProgDevice const d_prog,
                                  OutputType* d_output,
                                  size_type size)
{
  extern __shared__ u_char shmem[];
  if (threadIdx.x == 0) { d_prog.store(shmem); }
  __syncthreads();
  auto s_prog = ProgDevice::load(d_prog, shmem);

  auto const thread_idx = cudf::detail::grid_1d::global_thread_id();
  auto const stride     = s_prog.thread_count();
  if (thread_idx < stride) {
    for (auto idx = thread_idx; idx < size; idx += stride) {
      d_output[idx] = fn(idx, s_prog, thread_idx);
    }
  }
}

template <typename TransformFunction, typename ProgDevice, typename OutputType>
void launch_transform_kernel(TransformFunction fn,
                             ProgDevice& d_prog,
                             OutputType* d_output,
                             size_type size,
                             cuda::stream_ref stream,
                             cudf::memory_resources mr)
{
  auto [buffer_size, thread_count] = d_prog.compute_strided_working_memory(size);

  auto d_buffer =
    cuda::device_buffer<std::byte>(stream, mr.get_temporary_mr(), buffer_size, cuda::no_init);
  d_prog.set_working_memory(d_buffer.data(), thread_count);

  auto const shmem_size = d_prog.compute_shared_memory_size();
  set_regex_carveout(transform_kernel<TransformFunction, ProgDevice, OutputType>, shmem_size);
  cudf::detail::grid_1d grid{thread_count, regex_launch_kernel_block_size};
  transform_kernel<<<grid.num_blocks, grid.num_threads_per_block, shmem_size, stream.get()>>>(
    fn, d_prog, d_output, size);
  CUDF_CUDA_TRY(cudaGetLastError());
}

template <typename SizeAndExecuteFunction, typename ProgDevice>
auto make_strings_children(SizeAndExecuteFunction size_and_exec_fn,
                           ProgDevice& d_prog,
                           size_type strings_count,
                           cuda::stream_ref stream,
                           cudf::memory_resources mr)
{
  auto output_sizes =
    cuda::device_buffer<size_type>(stream, mr.get_temporary_mr(), strings_count, cuda::no_init);
  size_and_exec_fn.d_sizes = output_sizes.data();

  auto [buffer_size, thread_count] = d_prog.compute_strided_working_memory(strings_count);

  auto d_buffer =
    cuda::device_buffer<std::byte>(stream, mr.get_temporary_mr(), buffer_size, cuda::no_init);
  d_prog.set_working_memory(d_buffer.data(), thread_count);
  auto const shmem_size = d_prog.compute_shared_memory_size();
  set_regex_carveout(for_each_kernel<SizeAndExecuteFunction, ProgDevice>, shmem_size);
  cudf::detail::grid_1d grid{thread_count, regex_launch_kernel_block_size};

  // Compute the output size for each row
  if (strings_count > 0) {
    for_each_kernel<<<grid.num_blocks, grid.num_threads_per_block, shmem_size, stream.get()>>>(
      size_and_exec_fn, d_prog, strings_count);
    CUDF_CUDA_TRY(cudaGetLastError());
  }
  // Convert the sizes to offsets
  auto [offsets, char_bytes] = cudf::strings::detail::make_offsets_child_column(
    output_sizes.begin(), output_sizes.end(), stream, mr);
  size_and_exec_fn.d_offsets =
    cudf::detail::offsetalator_factory::make_input_iterator(offsets->view());

  // Now build the chars column
  cuda::device_buffer<char> chars(stream, mr.get_output_mr(), char_bytes, cuda::no_init);
  if (char_bytes > 0) {
    size_and_exec_fn.d_chars = chars.data();
    for_each_kernel<<<grid.num_blocks, grid.num_threads_per_block, shmem_size, stream.get()>>>(
      size_and_exec_fn, d_prog, strings_count);
    CUDF_CUDA_TRY(cudaGetLastError());
  }

  return std::make_pair(std::move(offsets), std::move(chars));
}

/**
 * @brief Creates child offsets and chars data by applying the given functor
 * and copying the rows without a match directly from the input
 *
 * This is an alternative to make_strings_children for functors that leave rows without a
 * match unchanged (e.g. replace). The regex is run once over every row to compute the output
 * sizes. This pass also records which rows have at least one match. Rows without a match are copied
 * unchanged from the input by a separate copy kernel. Only the matched rows run the regex again to
 * write their output. The write pass is still launched over all rows (rather than a compacted list
 * of the matched rows) so each warp processes neighboring rows; rows without a match return
 * immediately.
 *
 * The only temporary memory added over make_strings_children is one flag per row.
 *
 * The functor must set `d_sizes[idx]` and `d_matched[idx]` for every row when `d_chars` is
 * null and must return immediately for rows where `d_matched[idx]` is false when `d_chars`
 * is set. Null rows must have a size of 0.
 *
 * @tparam SizeAndExecuteFunction Functor with `d_sizes`, `d_matched`, `d_chars` and
 *         `d_offsets` members
 * @tparam ProgDevice Regex program device type
 *
 * @param fn The functor which computes the size of each row and writes the matched rows
 * @param d_prog The device regex program
 * @param input The input strings column
 * @param stream Stream used for allocating/copying device memory and launching kernels
 * @param mr Memory resources used to allocate the returned column's device memory
 * @return Offsets child column and chars data for a strings column
 */
template <typename SizeAndExecuteFunction, typename ProgDevice>
auto make_strings_children_copy_unmatched(SizeAndExecuteFunction fn,
                                          ProgDevice& d_prog,
                                          strings_column_view const& input,
                                          cuda::stream_ref stream,
                                          cudf::memory_resources mr)
{
  auto const strings_count = input.size();

  auto sizes =
    cuda::device_buffer<size_type>(stream, mr.get_temporary_mr(), strings_count, cuda::no_init);
  auto matched =
    cuda::device_buffer<bool>(stream, mr.get_temporary_mr(), strings_count, cuda::no_init);
  fn.d_sizes   = sizes.data();
  fn.d_matched = matched.data();
  launch_for_each_kernel(fn, d_prog, strings_count, stream, mr);

  auto [offsets, char_bytes] =
    cudf::strings::detail::make_offsets_child_column(sizes.begin(), sizes.end(), stream, mr);
  auto chars = cuda::device_buffer<char>(stream, mr.get_output_mr(), char_bytes, cuda::no_init);
  if (char_bytes == 0) { return std::make_pair(std::move(offsets), std::move(chars)); }

  auto const d_out_offsets =
    cudf::detail::offsetalator_factory::make_input_iterator(offsets->view());

  // copy the rows without a match directly from the input
  copy_unchanged_rows(
    input, matched.data(), chars.data(), offsets->view(), char_bytes / strings_count, stream);

  // run the regex again on only the matched rows to write their output
  fn.d_chars   = chars.data();
  fn.d_offsets = d_out_offsets;
  launch_for_each_kernel(fn, d_prog, strings_count, stream, mr);
  return std::make_pair(std::move(offsets), std::move(chars));
}

}  // namespace detail
}  // namespace strings
}  // namespace cudf
