/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cudf/detail/iterator.cuh>
#include <cudf/detail/nvtx/ranges.hpp>
#include <cudf/detail/utilities/buffer_factories.hpp>
#include <cudf/detail/utilities/execution_env.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cub/device/device_copy.cuh>
#include <cuda/functional>
#include <cuda/iterator>
#include <cuda/stream>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/transform.h>

namespace CUDF_EXPORT cudf {
namespace detail {

/**
 * @brief Helper to batched memset a host span of device spans to the provided value
 *
 * @param host_buffers Host span of device spans of data
 * @param value Value to memset all device spans to
 * @param stream Stream used for device memory operations and kernel launches
 * @param mr Memory resources used to allocate device scratch space
 *
 * @return The data in device spans all set to value
 */
template <typename T>
void batched_memset(cudf::host_span<cudf::device_span<T> const> host_buffers,
                    T const value,
                    cuda::stream_ref stream,
                    cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();

  // Copy buffer spans into device memory and then get sizes
  auto buffers = cudf::detail::make_device_buffer_async(host_buffers, stream, mr.as_temporary());

  // Vector of sizes of all buffer spans
  auto sizes = cuda::transform_iterator(
    buffers.begin(), cuda::proclaim_return_type<std::size_t>([] __device__(auto const& buffer) {
      return buffer.size();
    }));

  // Constant iterator to the value to memset
  auto iter_in = cuda::make_constant_iterator(cuda::make_constant_iterator(value));

  // Iterator to each device span pointer
  auto iter_out = cuda::transform_iterator(
    buffers.begin(),
    cuda::proclaim_return_type<T*>([] __device__(auto const& buffer) { return buffer.data(); }));

  auto const num_buffers = host_buffers.size();
  auto env               = cudf::detail::make_env(stream, mr);
  CUDF_CUDA_TRY(cub::DeviceCopy::Batched(iter_in, iter_out, sizes, num_buffers, env));
}

/**
 * @brief Helper to batched memset a host span of device spans using the current device resource
 *
 * @param host_buffers Host span of device spans of data
 * @param value Value to memset all device spans to
 * @param stream Stream used for device memory operations and kernel launches
 */
template <typename T>
void batched_memset(cudf::host_span<cudf::device_span<T> const> host_buffers,
                    T const value,
                    cuda::stream_ref stream)
{
  batched_memset(host_buffers, value, stream, cudf::get_current_device_resource_ref());
}

}  // namespace detail
}  // namespace CUDF_EXPORT cudf
