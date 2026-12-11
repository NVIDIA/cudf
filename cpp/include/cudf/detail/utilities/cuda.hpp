/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cudf/detail/nvtx/ranges.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/error.hpp>

#include <cuda/stream>

#include <algorithm>
#include <cstddef>

namespace CUDF_EXPORT cudf {
namespace detail {

/**
 * @brief Get the number of multiprocessors on the device
 */
cudf::size_type num_multiprocessors();

/**
 * @brief Returns the number of blocks of a kernel that can be resident on the current device at
 * once
 *
 * Launching more blocks than this gains nothing for a kernel that loops over its work with a
 * grid stride.
 *
 * @param kernel The kernel to be launched
 * @param block_size Number of threads per block
 * @param shmem_size Dynamic shared memory per block in bytes
 * @return The number of blocks; 0 if a single block cannot be resident
 */
template <typename Kernel>
thread_index_type max_resident_blocks(Kernel kernel, int block_size, std::size_t shmem_size = 0)
{
  int blocks_per_sm = 0;
  CUDF_CUDA_TRY(
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, kernel, block_size, shmem_size));
  return static_cast<thread_index_type>(blocks_per_sm) * num_multiprocessors();
}

/**
 * @brief Check if the current device has integrated memory.
 */
[[nodiscard]] bool has_integrated_memory();

/**
 * @brief Get the number of elements that can be processed per thread.
 *
 * @param[in] kernel The kernel for which the elements per thread needs to be assessed
 * @param[in] total_size Number of elements
 * @param[in] block_size Expected block size
 * @param[in] max_per_thread Maximum number of elements per thread
 *
 * @return cudf::size_type Elements per thread that can be processed for given specification.
 */
template <typename Kernel>
cudf::size_type elements_per_thread(Kernel kernel,
                                    cudf::size_type total_size,
                                    cudf::size_type block_size,
                                    cudf::size_type max_per_thread = 32)
{
  CUDF_FUNC_RANGE();

  auto const per_thread = total_size / (max_resident_blocks(kernel, block_size) * block_size);
  return static_cast<cudf::size_type>(std::clamp<thread_index_type>(per_thread, 1, max_per_thread));
}

/**
 * @brief Synchronize a CUDA stream.
 *
 * `cuda::stream_ref::sync()` uses the CUDA driver API, which requires the stream's CUDA context to
 * be current on the calling thread. Use the runtime API for host-facing synchronization points that
 * may be called from threads without a current CUDA context.
 */
inline void sync_stream(cuda::stream_ref stream)
{
  CUDF_CUDA_TRY(cudaStreamSynchronize(stream.get()));
}

}  // namespace detail
}  // namespace CUDF_EXPORT cudf
