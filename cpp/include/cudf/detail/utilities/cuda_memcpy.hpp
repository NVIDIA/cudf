/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cudf/detail/utilities/cuda.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/export.hpp>
#include <cudf/utilities/span.hpp>

#include <cuda/stream>
#include <cuda_runtime_api.h>

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <utility>

namespace CUDF_EXPORT cudf {
namespace detail {

enum class host_memory_kind : uint8_t { PINNED, PAGEABLE };

void cuda_memcpy_async_impl(
  void* dst, void const* src, size_t size, host_memory_kind kind, cuda::stream_ref stream);

/**
 * @brief Wrapper around `cudaMemcpyBatchAsync`
 *
 * Uses `cudaMemcpyBatchAsync` on CUDA 13.0+ non-legacy streams with
 * `cudaMemcpySrcAccessOrderStream`, which defers reading source buffers until the stream reaches
 * each copy. Both host endpoints (source and destination buffers) must remain valid and unmodified
 * until @p stream executes the copies. Copies within a batch must be independent (no overlapping or
 * dependent copies), as `cudaMemcpyBatchAsync` does not guarantee execution order within a batch.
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
 * On failure, both paths make a best-effort `cudaStreamSynchronize` on @p stream before returning
 * so previously submitted copies finish before the caller frees host buffers, then clear the
 * thread's sticky CUDA error via `cudaGetLastError()` while returning the original copy error. If
 * the drain itself fails (for example, on an invalid or capturing stream), completion is not
 * guaranteed and the secondary error is logged via `CUDF_LOG_ERROR` (swallowing logging failures).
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
 * @brief Asynchronously copy a single buffer via `memcpy_batch_async`
 *
 * Carries the same endpoint-lifetime, invalid-entry filtering, and error-path drain semantics as
 * `memcpy_batch_async`: both host endpoints (source and destination buffers) must remain valid and
 * unmodified until @p stream has executed the copy. If @p count is zero, returns `cudaSuccess`
 * without dereferencing @p dst or @p src.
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
 * @brief Synchronize @p stream during exception unwind, logging any failure without throwing
 *
 * Kept out of line so callers including `cuda_memcpy.hpp` do not pull in `<cudf/logger.hpp>`.
 * Draining is best-effort: on a failed `cudaStreamSynchronize`, clears the secondary CUDA error via
 * `cudaGetLastError()` and attempts to log via `CUDF_LOG_ERROR` (swallowing logging failures) so
 * the in-flight exception is never masked. A failed drain is not proof that pending work completed,
 * and calling this helper on a stream undergoing CUDA graph capture is invalid (synchronizing can
 * invalidate capture).
 *
 * @param stream CUDA stream to synchronize during exception unwind
 */
void drain_stream_on_unwind(cuda::stream_ref stream) noexcept;

/**
 * @brief Run @p work and synchronize @p stream if @p work exits via an exception
 *
 * Wraps async H2D or D2H copies (`cuda_memcpy_async`, `memcpy_async`, or `memcpy_batch_async`) on
 * @p stream together with subsequent throwing work up to the normal-path stream synchronization.
 * Omit when `CUDF_CUDA_TRY(memcpy_batch_async(...))` is immediately followed by `stream.sync()`
 * with no throwing work in between, provided the sync itself is not expected to unwind with pending
 * host buffers (since `memcpy_batch_async` already drains @p stream before returning an error).
 *
 * Both host endpoints (source and destination owning buffers, not merely pointer or span views)
 * must be declared *before* calling `sync_on_throw` and stay valid and unmodified through stream
 * completion, because objects declared inside @p work unwind before the catch handler drains
 * @p stream.
 *
 * `sync_on_throw` only drains @p stream itself: it does not drain unjoined forked child streams or
 * buffers owned inside inner helpers that unwind before reaching this catch handler.
 *
 * On normal return, this helper adds no synchronization and forwards @p work's return value (if
 * any). If @p work throws, `drain_stream_on_unwind` calls `cudaStreamSynchronize` before rethrowing
 * the original exception. A failed drain preserves the primary exception (clearing the secondary
 * CUDA error via `cudaGetLastError()`, attempting to log via `CUDF_LOG_ERROR`, and swallowing
 * logging failures), but is best-effort (not proof of completion) and is invalid on a stream
 * undergoing CUDA graph capture, where synchronizing can invalidate capture.
 *
 * @tparam Work Invocable callable type
 * @param stream CUDA stream to synchronize if @p work throws
 * @param work Callable performing async copy submission and subsequent work up to normal-path sync
 * @return Result returned by @p work (if non-void)
 */
template <std::invocable Work>
decltype(auto) sync_on_throw(cuda::stream_ref stream, Work&& work)
{
  try {
    return std::forward<Work>(work)();
  } catch (...) {
    drain_stream_on_unwind(stream);
    throw;
  }
}

}  // namespace detail
}  // namespace CUDF_EXPORT cudf
