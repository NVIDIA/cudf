/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cudf/detail/utilities/cuda.hpp>
#include <cudf/logger.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/export.hpp>
#include <cudf/utilities/span.hpp>

#include <cuda/stream>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <exception>

namespace CUDF_EXPORT cudf {
namespace detail {

enum class host_memory_kind : uint8_t { PINNED, PAGEABLE };

void cuda_memcpy_async_impl(
  void* dst, void const* src, size_t size, host_memory_kind kind, cuda::stream_ref stream);

/**
 * @brief Wrapper around `cudaMemcpyBatchAsync`
 *
 * Uses `cudaMemcpyBatchAsync` on CUDA 13.0+ with `cudaMemcpySrcAccessOrderStream`, which defers
 * reading source buffers until the stream reaches each copy. Source buffers must therefore remain
 * valid until the stream executes the copies; for host memory, the caller must keep them alive
 * until @p stream is synchronized.
 *
 * A batch uses `cudaMemcpyFlagPreferOverlapWithCompute` when every copy is 128 KiB or less. If
 * any copy is larger, the batch uses `cudaMemcpyFlagDefault`.
 *
 * If @p count is zero, the call is a no-op returning `cudaSuccess` without dereferencing @p dsts,
 * @p srcs, or @p sizes.
 *
 * On the CUDA 13.0+ non-legacy batch path, entries with a null destination or source, or a zero
 * size, are filtered out and skipped; if every entry is invalid, the call is a no-op returning
 * `cudaSuccess`. The fallback path does not filter entries; a null source or destination surfaces
 * as the raw error from the corresponding `cudaMemcpyAsync` call.
 *
 * On failure, both paths make a best-effort call to `cudaStreamSynchronize` on @p stream before
 * returning so previously submitted copies on that stream complete before the caller unwinds and
 * frees host buffers, and clear the thread's sticky CUDA error via `cudaGetLastError()` while
 * returning the original copy error. If the drain itself fails (for example, on an invalid or
 * capturing stream), the secondary error is logged via `CUDF_LOG_ERROR`.
 *
 * @param dsts Host pointer to a list of destination pointers
 * @param srcs Host pointer to a list of source pointers
 * @param sizes Host pointer to a list of sizes
 * @param count Size of `dsts`, `srcs`, and `sizes` arrays
 * @param stream CUDA stream on which copies are enqueued
 * @return cudaError_t CUDA error code
 *
 * @note If @p stream is the legacy default stream (or on CUDA releases before 13.0), this function
 * falls back to `cudaMemcpyAsync` for each copy.
 */
[[nodiscard]] cudaError_t memcpy_batch_async(void* const* dsts,
                                             void const* const* srcs,
                                             std::size_t const* sizes,
                                             std::size_t count,
                                             cuda::stream_ref stream);

/**
 * @brief Asynchronously copies a single buffer, wrapping `memcpy_batch_async`.
 *
 * Carries the same source-lifetime requirement as `memcpy_batch_async`: the source buffer must
 * remain valid until the stream has executed the copy.
 *
 * Prefer `cudf::detail::cuda_memcpy_async` for host/device copies involving typed spans.
 * Use this function for device-to-device copies or when a raw `void*` interface is required.
 * The copy direction is inferred from the pointer types (`cudaMemcpyDefault`).
 *
 * @param dst Destination memory address
 * @param src Source memory address
 * @param count Size in bytes to copy
 * @param stream CUDA stream on which the copy is enqueued
 * @return cudaError_t CUDA error code
 */
[[nodiscard]] cudaError_t memcpy_async(void* dst,
                                       void const* src,
                                       size_t count,
                                       cuda::stream_ref stream);

/**
 * @brief Asynchronously copies data from host to device memory.
 *
 * Implementation may use different strategies depending on the size and type of host data.
 *
 * @param dst Destination device memory
 * @param src Source host memory
 * @param stream CUDA stream used for the copy
 */
template <typename T>
void cuda_memcpy_async(device_span<T> dst, host_span<T const> src, cuda::stream_ref stream)
{
  CUDF_EXPECTS(dst.size() == src.size(), "Mismatched sizes in cuda_memcpy_async");
  auto const is_pinned = src.is_device_accessible();
  cuda_memcpy_async_impl(dst.data(),
                         src.data(),
                         src.size_bytes(),
                         is_pinned ? host_memory_kind::PINNED : host_memory_kind::PAGEABLE,
                         stream);
}

/**
 * @brief Asynchronously copies data from device to host memory.
 *
 * Implementation may use different strategies depending on the size and type of host data.
 *
 * @param dst Destination host memory
 * @param src Source device memory
 * @param stream CUDA stream used for the copy
 */
template <typename T>
void cuda_memcpy_async(host_span<T> dst, device_span<T const> src, cuda::stream_ref stream)
{
  CUDF_EXPECTS(dst.size() == src.size(), "Mismatched sizes in cuda_memcpy_async");
  auto const is_pinned = dst.is_device_accessible();
  cuda_memcpy_async_impl(dst.data(),
                         src.data(),
                         src.size_bytes(),
                         is_pinned ? host_memory_kind::PINNED : host_memory_kind::PAGEABLE,
                         stream);
}

/**
 * @brief Synchronously copies data from host to device memory.
 *
 * Implementation may use different strategies depending on the size and type of host data.
 *
 * @param dst Destination device memory
 * @param src Source host memory
 * @param stream CUDA stream used for the copy
 */
template <typename T>
void cuda_memcpy(device_span<T> dst, host_span<T const> src, cuda::stream_ref stream)
{
  cuda_memcpy_async(dst, src, stream);
  cudf::detail::sync_stream(stream);
}

/**
 * @brief Synchronously copies data from device to host memory.
 *
 * Implementation may use different strategies depending on the size and type of host data.
 *
 * @param dst Destination host memory
 * @param src Source device memory
 * @param stream CUDA stream used for the copy
 */
template <typename T>
void cuda_memcpy(host_span<T> dst, device_span<T const> src, cuda::stream_ref stream)
{
  cuda_memcpy_async(dst, src, stream);
  cudf::detail::sync_stream(stream);
}

/**
 * @brief RAII guard that synchronizes a CUDA stream if the enclosing scope exits via an exception
 *
 * @par Where to construct
 * Construct in the same scope as any host buffer (pinned or pageable) passed to an async H2D or
 * D2H copy (`cuda_memcpy_async`, `memcpy_async`, or `memcpy_batch_async`) on `stream` whenever
 * throwing work (allocations, stream forks/joins, kernel launches) can run before `stream` is
 * synchronized. Omit when `stream.sync()` runs immediately after the copy with no throwing work in
 * between, since `memcpy_batch_async` already drains `stream` before returning an error.
 *
 * @par Declaration-order invariant
 * Declare immediately *after* the host buffers it protects and *before* enqueuing the copy.
 * Reverse-order destruction then drains `stream` during unwinding before those buffers are freed.
 *
 * @par Exception-only drain semantics
 * Normal scope exit is a zero-cost no-op (no manual disarm needed; works in both sync and async
 * functions). Calls `cudaStreamSynchronize` only when `std::uncaught_exceptions()` increased since
 * construction, without catching or swallowing the active exception. If synchronization fails, the
 * secondary CUDA error is cleared with `cudaGetLastError()` and logged via `CUDF_LOG_ERROR`
 * instead of throwing (which would call `std::terminate()`).
 */
class stream_sync_on_exception {
 public:
  /**
   * @brief Construct a guard for @p stream
   *
   * @param stream CUDA stream to synchronize if the scope exits via an exception
   */
  explicit stream_sync_on_exception(cuda::stream_ref stream) noexcept : _stream{stream} {}

  stream_sync_on_exception(stream_sync_on_exception const&)            = delete;
  stream_sync_on_exception& operator=(stream_sync_on_exception const&) = delete;
  stream_sync_on_exception(stream_sync_on_exception&&)                 = delete;
  stream_sync_on_exception& operator=(stream_sync_on_exception&&)      = delete;

  ~stream_sync_on_exception() noexcept
  {
    if (std::uncaught_exceptions() > _uncaught) {
      auto const status = cudaStreamSynchronize(_stream.get());
      if (status != cudaSuccess) {
        // Clear only when synchronizing fails: unlike drain_stream_on_error (which follows a failed
        // copy inside the library), a successful sync here produced no CUDA error, and calling
        // cudaGetLastError() unconditionally could silently discard an unrelated unchecked error in
        // the caller's thread-local CUDA error slot.
        static_cast<void>(cudaGetLastError());
        // Guard against first-use logger initialization throwing inside noexcept cleanup.
        try {
          CUDF_LOG_ERROR("Failed to synchronize stream during exception unwind: %s",
                         cudaGetErrorString(status));
        } catch (...) {
        }
      }
    }
  }

 private:
  cuda::stream_ref _stream;
  int _uncaught{std::uncaught_exceptions()};
};

}  // namespace detail
}  // namespace CUDF_EXPORT cudf
