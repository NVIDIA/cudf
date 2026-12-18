/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "nvcomp_adapter.hpp"

#include "nvcomp_adapter.cuh"

#include <cudf/detail/utilities/stream_pool.hpp>
#include <cudf/detail/utilities/vector_factories.hpp>
#include <cudf/io/config_utils.hpp>
#include <cudf/logger.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <rmm/cuda_device.hpp>

#include <cuda/buffer>

#include <io/utilities/hostdevice_vector.hpp>
#include <nvcomp/cascaded.h>
#include <nvcomp/deflate.h>
#include <nvcomp/gzip.h>
#include <nvcomp/lz4.h>
#include <nvcomp/snappy.h>
#include <nvcomp/zstd.h>

#include <algorithm>
#include <mutex>
#include <numeric>
#include <ranges>
#include <utility>
#include <vector>

#define CUDF_NVCOMP_HAS_GZIP_COMPRESSION (NVCOMP_VER >= MAKE_SEMANTIC_VERSION(5, 3, 0))

// nvCOMP 6.0 drops the `Async` suffix from the host-only
// `nvcompBatchedXXX(De)CompressGetTempSizeAsync` functions and gave them a stream parameter.
#if NVCOMP_VER >= MAKE_SEMANTIC_VERSION(6, 0, 0)
// Call sites spell `fn` without the `Async` suffix
#define NVCOMP_BATCHED_GET_TEMP_SIZE(fn, stream, ...) fn(__VA_ARGS__, stream)
#else
// ignore the `stream` parameter
#define NVCOMP_BATCHED_GET_TEMP_SIZE(fn, stream, ...) fn##Async(__VA_ARGS__)
#endif

namespace cudf::io::detail::nvcomp {
namespace {

[[nodiscard]] std::string nvcomp_status_to_string(nvcompStatus_t status)
{
#if NVCOMP_VER >= MAKE_SEMANTIC_VERSION(5, 2, 0)
  if (auto const* str = nvcompGetStatusString(status); str != nullptr) { return str; }
  return "nvcompStatus_t(" + std::to_string(static_cast<int>(status)) + ")";
#else
  switch (status) {
    case nvcompStatus_t::nvcompSuccess: return "nvcompSuccess";
    case nvcompStatus_t::nvcompErrorInvalidValue: return "nvcompErrorInvalidValue";
    case nvcompStatus_t::nvcompErrorNotSupported: return "nvcompErrorNotSupported";
    case nvcompStatus_t::nvcompErrorCannotDecompress: return "nvcompErrorCannotDecompress";
    case nvcompStatus_t::nvcompErrorBadChecksum: return "nvcompErrorBadChecksum";
    case nvcompStatus_t::nvcompErrorCannotVerifyChecksums:
      return "nvcompErrorCannotVerifyChecksums";
    case nvcompStatus_t::nvcompErrorOutputBufferTooSmall: return "nvcompErrorOutputBufferTooSmall";
    case nvcompStatus_t::nvcompErrorWrongHeaderLength: return "nvcompErrorWrongHeaderLength";
    case nvcompStatus_t::nvcompErrorAlignment: return "nvcompErrorAlignment";
    case nvcompStatus_t::nvcompErrorChunkSizeTooLarge: return "nvcompErrorChunkSizeTooLarge";
    case nvcompStatus_t::nvcompErrorCudaError: return "nvcompErrorCudaError";
    case nvcompStatus_t::nvcompErrorInternal: return "nvcompErrorInternal";
    case nvcompStatus_t::nvcompErrorCannotCompress: return "nvcompErrorCannotCompress";
    case nvcompStatus_t::nvcompErrorWrongInputLength: return "nvcompErrorWrongInputLength";
#if NVCOMP_VER >= MAKE_SEMANTIC_VERSION(5, 1, 0)
    case nvcompStatus_t::nvcompErrorBatchSizeTooLarge: return "nvcompErrorBatchSizeTooLarge";
#endif
  }
  return "nvcompStatus_t(" + std::to_string(static_cast<int>(status)) + ")";
#endif
}

[[nodiscard]] std::string compression_type_name(compression_type compression)
{
  switch (compression) {
    case compression_type::SNAPPY: return "Snappy";
    case compression_type::ZSTD: return "Zstandard";
    case compression_type::DEFLATE: return "Deflate";
    case compression_type::LZ4: return "LZ4";
    case compression_type::GZIP: return "GZIP";
  }
  return "compression_type(" + std::to_string(static_cast<int>(compression)) + ")";
}

[[nodiscard]] std::optional<bool> use_hw_decompression()
{
  auto const env = getenv("LIBCUDF_HW_DECOMPRESSION");
  if (env == nullptr) { return std::nullopt; }
  std::string val{env};
  std::ranges::transform(val, val.begin(), [](unsigned char c) { return std::toupper(c); });
  return val == "ON";
}

#define CHECK_NVCOMP_STATUS(status)                                   \
  do {                                                                \
    CUDF_EXPECTS(status == nvcompStatus_t::nvcompSuccess,             \
                 "nvCOMP error: " + nvcomp_status_to_string(status)); \
  } while (0)

#define UNSUPPORTED_COMPRESSION(compression)                                          \
  do {                                                                                \
    CUDF_FAIL("Unsupported compression type: " + compression_type_name(compression)); \
  } while (0)

// Dispatcher for nvcompBatched<format>DecompressGetTempSize
auto batched_decompress_get_temp_size(compression_type compression,
                                      size_t num_chunks,
                                      size_t max_uncompressed_chunk_bytes,
                                      size_t* temp_bytes,
                                      size_t max_total_uncompressed_bytes,
                                      [[maybe_unused]] cuda::stream_ref stream)
{
  switch (compression) {
    case compression_type::SNAPPY:
      return NVCOMP_BATCHED_GET_TEMP_SIZE(nvcompBatchedSnappyDecompressGetTempSize,
                                          stream.get(),
                                          num_chunks,
                                          max_uncompressed_chunk_bytes,
                                          nvcompBatchedSnappyDecompressDefaultOpts,
                                          temp_bytes,
                                          max_total_uncompressed_bytes);
    case compression_type::ZSTD:
      return NVCOMP_BATCHED_GET_TEMP_SIZE(nvcompBatchedZstdDecompressGetTempSize,
                                          stream.get(),
                                          num_chunks,
                                          max_uncompressed_chunk_bytes,
                                          nvcompBatchedZstdDecompressDefaultOpts,
                                          temp_bytes,
                                          max_total_uncompressed_bytes);
    case compression_type::LZ4:
      return NVCOMP_BATCHED_GET_TEMP_SIZE(nvcompBatchedLZ4DecompressGetTempSize,
                                          stream.get(),
                                          num_chunks,
                                          max_uncompressed_chunk_bytes,
                                          nvcompBatchedLZ4DecompressDefaultOpts,
                                          temp_bytes,
                                          max_total_uncompressed_bytes);
    case compression_type::DEFLATE:
      return NVCOMP_BATCHED_GET_TEMP_SIZE(nvcompBatchedDeflateDecompressGetTempSize,
                                          stream.get(),
                                          num_chunks,
                                          max_uncompressed_chunk_bytes,
                                          nvcompBatchedDeflateDecompressDefaultOpts,
                                          temp_bytes,
                                          max_total_uncompressed_bytes);
    case compression_type::GZIP:
      return NVCOMP_BATCHED_GET_TEMP_SIZE(nvcompBatchedGzipDecompressGetTempSize,
                                          stream.get(),
                                          num_chunks,
                                          max_uncompressed_chunk_bytes,
                                          nvcompBatchedGzipDecompressDefaultOpts,
                                          temp_bytes,
                                          max_total_uncompressed_bytes);
    default: UNSUPPORTED_COMPRESSION(compression);
  }
}

template <typename Opts>
[[nodiscard]] Opts with_backend(Opts opts, std::optional<bool> use_hw_decompression)
{
  opts.backend = use_hw_decompression.value_or(true) ? NVCOMP_DECOMPRESS_BACKEND_DEFAULT
                                                     : NVCOMP_DECOMPRESS_BACKEND_CUDA;
  return opts;
}

// Dispatcher for nvcompBatched<format>DecompressAsync
auto batched_decompress_async(compression_type compression,
                              std::optional<bool> use_hw_decompression,
                              void const* const* device_compressed_chunk_ptrs,
                              size_t const* device_compressed_chunk_bytes,
                              size_t const* device_uncompressed_buffer_bytes,
                              size_t* device_uncompressed_chunk_bytes,
                              size_t num_chunks,
                              void* device_temp_ptr,
                              size_t temp_bytes,
                              void* const* device_uncompressed_chunk_ptrs,
                              nvcompStatus_t* device_statuses,
                              cuda::stream_ref stream)
{
  switch (compression) {
    case compression_type::SNAPPY:
      return nvcompBatchedSnappyDecompressAsync(
        device_compressed_chunk_ptrs,
        device_compressed_chunk_bytes,
        device_uncompressed_buffer_bytes,
        device_uncompressed_chunk_bytes,
        num_chunks,
        device_temp_ptr,
        temp_bytes,
        device_uncompressed_chunk_ptrs,
        with_backend(nvcompBatchedSnappyDecompressDefaultOpts, use_hw_decompression),
        device_statuses,
        stream.get());
    case compression_type::ZSTD:
      return nvcompBatchedZstdDecompressAsync(
        device_compressed_chunk_ptrs,
        device_compressed_chunk_bytes,
        device_uncompressed_buffer_bytes,
        device_uncompressed_chunk_bytes,
        num_chunks,
        device_temp_ptr,
        temp_bytes,
        device_uncompressed_chunk_ptrs,
        with_backend(nvcompBatchedZstdDecompressDefaultOpts, use_hw_decompression),
        device_statuses,
        stream.get());
    case compression_type::DEFLATE:
      return nvcompBatchedDeflateDecompressAsync(
        device_compressed_chunk_ptrs,
        device_compressed_chunk_bytes,
        device_uncompressed_buffer_bytes,
        device_uncompressed_chunk_bytes,
        num_chunks,
        device_temp_ptr,
        temp_bytes,
        device_uncompressed_chunk_ptrs,
        with_backend(nvcompBatchedDeflateDecompressDefaultOpts, use_hw_decompression),
        device_statuses,
        stream.get());
    case compression_type::LZ4:
      return nvcompBatchedLZ4DecompressAsync(
        device_compressed_chunk_ptrs,
        device_compressed_chunk_bytes,
        device_uncompressed_buffer_bytes,
        device_uncompressed_chunk_bytes,
        num_chunks,
        device_temp_ptr,
        temp_bytes,
        device_uncompressed_chunk_ptrs,
        with_backend(nvcompBatchedLZ4DecompressDefaultOpts, use_hw_decompression),
        device_statuses,
        stream.get());
    case compression_type::GZIP:
      return nvcompBatchedGzipDecompressAsync(
        device_compressed_chunk_ptrs,
        device_compressed_chunk_bytes,
        device_uncompressed_buffer_bytes,
        device_uncompressed_chunk_bytes,
        num_chunks,
        device_temp_ptr,
        temp_bytes,
        device_uncompressed_chunk_ptrs,
        with_backend(nvcompBatchedGzipDecompressDefaultOpts, use_hw_decompression),
        device_statuses,
        stream.get());
    default: UNSUPPORTED_COMPRESSION(compression);
  }
}

// Wrapper for nvcompBatched<format>CompressGetTempSize
nvcompStatus_t batched_compress_get_temp_size(compression_type compression,
                                              size_t batch_size,
                                              size_t max_uncompressed_chunk_bytes,
                                              size_t* temp_size,
                                              size_t max_total_uncompressed_bytes,
                                              [[maybe_unused]] cuda::stream_ref stream)
{
  switch (compression) {
    case compression_type::SNAPPY:
      return NVCOMP_BATCHED_GET_TEMP_SIZE(nvcompBatchedSnappyCompressGetTempSize,
                                          stream.get(),
                                          batch_size,
                                          max_uncompressed_chunk_bytes,
                                          nvcompBatchedSnappyCompressDefaultOpts,
                                          temp_size,
                                          max_total_uncompressed_bytes);
    case compression_type::DEFLATE:
      return NVCOMP_BATCHED_GET_TEMP_SIZE(nvcompBatchedDeflateCompressGetTempSize,
                                          stream.get(),
                                          batch_size,
                                          max_uncompressed_chunk_bytes,
                                          nvcompBatchedDeflateCompressDefaultOpts,
                                          temp_size,
                                          max_total_uncompressed_bytes);
    case compression_type::ZSTD:
      return NVCOMP_BATCHED_GET_TEMP_SIZE(nvcompBatchedZstdCompressGetTempSize,
                                          stream.get(),
                                          batch_size,
                                          max_uncompressed_chunk_bytes,
                                          nvcompBatchedZstdCompressDefaultOpts,
                                          temp_size,
                                          max_total_uncompressed_bytes);
    case compression_type::LZ4:
      return NVCOMP_BATCHED_GET_TEMP_SIZE(nvcompBatchedLZ4CompressGetTempSize,
                                          stream.get(),
                                          batch_size,
                                          max_uncompressed_chunk_bytes,
                                          nvcompBatchedLZ4CompressDefaultOpts,
                                          temp_size,
                                          max_total_uncompressed_bytes);
#if CUDF_NVCOMP_HAS_GZIP_COMPRESSION
    case compression_type::GZIP:
      return NVCOMP_BATCHED_GET_TEMP_SIZE(nvcompBatchedGzipCompressGetTempSize,
                                          stream.get(),
                                          batch_size,
                                          max_uncompressed_chunk_bytes,
                                          nvcompBatchedGzipCompressDefaultOpts,
                                          temp_size,
                                          max_total_uncompressed_bytes);
#endif
    default: UNSUPPORTED_COMPRESSION(compression);
  }
}

// Dispatcher for nvcompBatched<format>CompressAsync
void batched_compress_async(compression_type compression,
                            void const* const* device_uncompressed_ptrs,
                            size_t const* device_uncompressed_bytes,
                            size_t max_uncompressed_chunk_bytes,
                            size_t batch_size,
                            void* device_temp_ptr,
                            size_t temp_bytes,
                            void* const* device_compressed_ptrs,
                            size_t* device_compressed_bytes,
                            nvcompStatus_t* device_nvcomp_statuses,
                            cuda::stream_ref stream)
{
  nvcompStatus_t nvcomp_status = nvcompStatus_t::nvcompSuccess;
  switch (compression) {
    case compression_type::SNAPPY:
      nvcomp_status = nvcompBatchedSnappyCompressAsync(device_uncompressed_ptrs,
                                                       device_uncompressed_bytes,
                                                       max_uncompressed_chunk_bytes,
                                                       batch_size,
                                                       device_temp_ptr,
                                                       temp_bytes,
                                                       device_compressed_ptrs,
                                                       device_compressed_bytes,
                                                       nvcompBatchedSnappyCompressDefaultOpts,
                                                       device_nvcomp_statuses,
                                                       stream.get());
      break;
    case compression_type::DEFLATE:
      nvcomp_status = nvcompBatchedDeflateCompressAsync(device_uncompressed_ptrs,
                                                        device_uncompressed_bytes,
                                                        max_uncompressed_chunk_bytes,
                                                        batch_size,
                                                        device_temp_ptr,
                                                        temp_bytes,
                                                        device_compressed_ptrs,
                                                        device_compressed_bytes,
                                                        nvcompBatchedDeflateCompressDefaultOpts,
                                                        device_nvcomp_statuses,
                                                        stream.get());
      break;
    case compression_type::ZSTD:
      nvcomp_status = nvcompBatchedZstdCompressAsync(device_uncompressed_ptrs,
                                                     device_uncompressed_bytes,
                                                     max_uncompressed_chunk_bytes,
                                                     batch_size,
                                                     device_temp_ptr,
                                                     temp_bytes,
                                                     device_compressed_ptrs,
                                                     device_compressed_bytes,
                                                     nvcompBatchedZstdCompressDefaultOpts,
                                                     device_nvcomp_statuses,
                                                     stream.get());
      break;
    case compression_type::LZ4:
      nvcomp_status = nvcompBatchedLZ4CompressAsync(device_uncompressed_ptrs,
                                                    device_uncompressed_bytes,
                                                    max_uncompressed_chunk_bytes,
                                                    batch_size,
                                                    device_temp_ptr,
                                                    temp_bytes,
                                                    device_compressed_ptrs,
                                                    device_compressed_bytes,
                                                    nvcompBatchedLZ4CompressDefaultOpts,
                                                    device_nvcomp_statuses,
                                                    stream.get());
      break;
#if CUDF_NVCOMP_HAS_GZIP_COMPRESSION
    case compression_type::GZIP:
      nvcomp_status = nvcompBatchedGzipCompressAsync(device_uncompressed_ptrs,
                                                     device_uncompressed_bytes,
                                                     max_uncompressed_chunk_bytes,
                                                     batch_size,
                                                     device_temp_ptr,
                                                     temp_bytes,
                                                     device_compressed_ptrs,
                                                     device_compressed_bytes,
                                                     nvcompBatchedGzipCompressDefaultOpts,
                                                     device_nvcomp_statuses,
                                                     stream.get());
      break;
#endif
    default: UNSUPPORTED_COMPRESSION(compression);
  }
  CHECK_NVCOMP_STATUS(nvcomp_status);
}

bool is_aligned(void const* ptr, std::uintptr_t alignment) noexcept
{
  return (reinterpret_cast<std::uintptr_t>(ptr) % alignment) == 0;
}

struct compress_sub_batch {
  size_t begin;
  size_t num_chunks;
  size_t max_chunk_size;
  size_t temp_size;
};

// GZIP and DEFLATE scratch is proportional to the number of chunks times the largest chunk, so a
// single launch over a whole file can need many times the input size. Splitting slows down
// compression, and an eighth of the device memory keeps the slowdown small on GPUs of all sizes.
// Fits consecutive sub-batches under the scratch cap, except for a chunk that exceeds
// the cap on its own.
std::vector<compress_sub_batch> plan_compress_sub_batches(compression_type compression,
                                                          host_span<size_t const> input_sizes,
                                                          cuda::stream_ref stream)
{
  auto const max_scratch_bytes = rmm::available_device_memory().second / 8;
  auto const num_chunks        = input_sizes.size();
  std::vector<compress_sub_batch> sub_batches;
  std::vector<size_t> max_sizes(num_chunks);
  std::vector<size_t> total_sizes(num_chunks);
  for (size_t begin = 0; begin < num_chunks;) {
    std::inclusive_scan(input_sizes.begin() + begin,
                        input_sizes.end(),
                        max_sizes.begin() + begin,
                        [](size_t lhs, size_t rhs) { return std::max(lhs, rhs); });
    std::inclusive_scan(
      input_sizes.begin() + begin, input_sizes.end(), total_sizes.begin() + begin);
    auto const temp_size = [&](size_t end) {
      return batched_compress_temp_size(
        compression, end - begin, max_sizes[end - 1], total_sizes[end - 1], stream);
    };

    // Querying the scratch size is slow for some codecs, so binary search for the largest fit
    auto end           = num_chunks;
    auto end_temp_size = temp_size(end);
    if (end_temp_size > max_scratch_bytes) {
      auto lo = begin + 1;
      auto hi = end - 1;
      while (lo < hi) {
        auto const mid = lo + (hi - lo + 1) / 2;
        if (temp_size(mid) <= max_scratch_bytes) {
          lo = mid;
        } else {
          hi = mid - 1;
        }
      }
      end           = lo;
      end_temp_size = temp_size(end);
    }
    sub_batches.push_back({begin, end - begin, max_sizes[end - 1], end_temp_size});
    begin = end;
  }
  return sub_batches;
}

std::optional<std::string> is_compression_disabled_impl(compression_type compression,
                                                        feature_status_parameters params)
{
  switch (compression) {
    case compression_type::GZIP:
#if CUDF_NVCOMP_HAS_GZIP_COMPRESSION
      if (not params.are_stable_integrations_enabled) {
        return "nvCOMP use is disabled through the `LIBCUDF_NVCOMP_POLICY` environment variable.";
      }
      return std::nullopt;
#else
      return "GZIP compression requires nvCOMP 5.3 or later";
#endif
    case compression_type::DEFLATE:
    case compression_type::LZ4:
    case compression_type::SNAPPY:
    case compression_type::ZSTD:
      if (not params.are_stable_integrations_enabled) {
        return "nvCOMP use is disabled through the `LIBCUDF_NVCOMP_POLICY` environment variable.";
      }
      return std::nullopt;
    default: return "Unsupported compression type";
  }
}

std::optional<std::string> is_decompression_disabled_impl(compression_type compression,
                                                          feature_status_parameters params)
{
  switch (compression) {
    case compression_type::GZIP: {
      if (not params.are_all_integrations_enabled) {
        return "GZIP decompression is experimental, you can enable it through "
               "`LIBCUDF_NVCOMP_POLICY` environment variable.";
      }
      return std::nullopt;
    }
    case compression_type::DEFLATE:
    case compression_type::LZ4:
    case compression_type::SNAPPY:
    case compression_type::ZSTD: {
      if (not params.are_stable_integrations_enabled) {
        return "nvCOMP use is disabled through the `LIBCUDF_NVCOMP_POLICY` environment variable.";
      }
      return std::nullopt;
    }
  }
  return "Unsupported compression type";
}

// Dispatcher for nvcompBatched<format>DecompressGetTempSizeSync
auto batched_decompress_get_temp_size_sync(compression_type compression,
                                           void const* const* device_compressed_chunk_ptrs,
                                           size_t const* device_compressed_chunk_bytes,
                                           size_t num_chunks,
                                           size_t max_uncompressed_chunk_bytes,
                                           size_t* temp_bytes,
                                           size_t max_total_uncompressed_bytes,
                                           nvcompStatus_t* device_statuses,
                                           cudaStream_t stream)
{
  switch (compression) {
    case compression_type::SNAPPY:
      return nvcompBatchedSnappyDecompressGetTempSizeSync(device_compressed_chunk_ptrs,
                                                          device_compressed_chunk_bytes,
                                                          num_chunks,
                                                          max_uncompressed_chunk_bytes,
                                                          temp_bytes,
                                                          max_total_uncompressed_bytes,
                                                          nvcompBatchedSnappyDecompressDefaultOpts,
                                                          device_statuses,
                                                          stream);
    case compression_type::ZSTD:
      return nvcompBatchedZstdDecompressGetTempSizeSync(device_compressed_chunk_ptrs,
                                                        device_compressed_chunk_bytes,
                                                        num_chunks,
                                                        max_uncompressed_chunk_bytes,
                                                        temp_bytes,
                                                        max_total_uncompressed_bytes,
                                                        nvcompBatchedZstdDecompressDefaultOpts,
                                                        device_statuses,
                                                        stream);
    case compression_type::LZ4:
      return nvcompBatchedLZ4DecompressGetTempSizeSync(device_compressed_chunk_ptrs,
                                                       device_compressed_chunk_bytes,
                                                       num_chunks,
                                                       max_uncompressed_chunk_bytes,
                                                       temp_bytes,
                                                       max_total_uncompressed_bytes,
                                                       nvcompBatchedLZ4DecompressDefaultOpts,
                                                       device_statuses,
                                                       stream);
    case compression_type::DEFLATE:
      return nvcompBatchedDeflateDecompressGetTempSizeSync(
        device_compressed_chunk_ptrs,
        device_compressed_chunk_bytes,
        num_chunks,
        max_uncompressed_chunk_bytes,
        temp_bytes,
        max_total_uncompressed_bytes,
        nvcompBatchedDeflateDecompressDefaultOpts,
        device_statuses,
        stream);
    case compression_type::GZIP:
      return nvcompBatchedGzipDecompressGetTempSizeSync(device_compressed_chunk_ptrs,
                                                        device_compressed_chunk_bytes,
                                                        num_chunks,
                                                        max_uncompressed_chunk_bytes,
                                                        temp_bytes,
                                                        max_total_uncompressed_bytes,
                                                        nvcompBatchedGzipDecompressDefaultOpts,
                                                        device_statuses,
                                                        stream);
    default: UNSUPPORTED_COMPRESSION(compression);
  }
}

// Overload for internal use that takes device pointers and sizes directly
size_t batched_decompress_temp_size_ex(compression_type compression,
                                       device_span<void const* const> input_data_ptrs,
                                       device_span<size_t const> input_data_sizes,
                                       size_t max_uncomp_chunk_size,
                                       size_t max_total_uncomp_size,
                                       cuda::stream_ref stream,
                                       cudf::memory_resources mr)
{
  if (is_batched_decompress_temp_size_ex_supported(compression)) {
    size_t temp_size = 0;
    auto d_statuses  = cuda::device_buffer<nvcompStatus_t>(
      stream, mr.get_temporary_mr(), input_data_ptrs.size(), cuda::no_init);
    nvcompStatus_t const nvcomp_status =
      batched_decompress_get_temp_size_sync(compression,
                                            input_data_ptrs.data(),
                                            input_data_sizes.data(),
                                            input_data_ptrs.size(),
                                            max_uncomp_chunk_size,
                                            &temp_size,
                                            max_total_uncomp_size,
                                            d_statuses.data(),
                                            stream.get());
    if (nvcomp_status == nvcompStatus_t::nvcompSuccess) {
      auto const h_statuses      = cudf::detail::make_host_vector(d_statuses, stream);
      auto const are_all_success = std::ranges::all_of(
        h_statuses, [](nvcompStatus_t status) { return status == nvcompStatus_t::nvcompSuccess; });
      if (are_all_success) { return temp_size; }
    }
    CUDF_LOG_WARN(
      "batched_decompress_get_temp_size_sync failed, falling back to batched_decompress_temp_size");
  }
  // Fallback to the original batched decompress temp size calculation
  return batched_decompress_temp_size(
    compression, input_data_ptrs.size(), max_uncomp_chunk_size, max_total_uncomp_size, stream);
}

}  // namespace

size_t batched_compress_temp_size(compression_type compression,
                                  size_t num_chunks,
                                  size_t max_uncomp_chunk_size,
                                  size_t max_total_uncomp_size,
                                  cuda::stream_ref stream)
{
  size_t temp_size                   = 0;
  nvcompStatus_t const nvcomp_status = batched_compress_get_temp_size(
    compression, num_chunks, max_uncomp_chunk_size, &temp_size, max_total_uncomp_size, stream);
  CHECK_NVCOMP_STATUS(nvcomp_status);
  return temp_size;
}

size_t batched_decompress_temp_size(compression_type compression,
                                    size_t num_chunks,
                                    size_t max_uncomp_chunk_size,
                                    size_t max_total_uncomp_size,
                                    cuda::stream_ref stream)
{
  size_t temp_size                   = 0;
  nvcompStatus_t const nvcomp_status = batched_decompress_get_temp_size(
    compression, num_chunks, max_uncomp_chunk_size, &temp_size, max_total_uncomp_size, stream);
  CHECK_NVCOMP_STATUS(nvcomp_status);
  return temp_size;
}

bool is_batched_decompress_temp_size_ex_supported(compression_type compression)
{
  return compression == compression_type::ZSTD;
}

size_t batched_decompress_temp_size_ex(compression_type compression,
                                       device_span<device_span<uint8_t const> const> inputs,
                                       size_t max_uncomp_chunk_size,
                                       size_t max_total_uncomp_size,
                                       cuda::stream_ref stream,
                                       cudf::memory_resources mr)
{
  auto const temp_mr = mr.get_temporary_mr();
  auto const [d_input_ptrs, d_input_sizes] =
    create_get_temp_size_args(inputs, stream, {temp_mr, temp_mr});

  return batched_decompress_temp_size_ex(compression,
                                         d_input_ptrs,
                                         d_input_sizes,
                                         max_uncomp_chunk_size,
                                         max_total_uncomp_size,
                                         stream,
                                         mr);
}

void batched_decompress(compression_type compression,
                        device_span<device_span<uint8_t const> const> inputs,
                        device_span<device_span<uint8_t> const> outputs,
                        device_span<codec_exec_result> results,
                        size_t max_uncomp_chunk_size,
                        size_t max_total_uncomp_size,
                        cuda::stream_ref stream,
                        cudf::memory_resources mr)
{
  auto const temp_mr = mr.get_temporary_mr();
  CUDF_EXPECTS(inputs.size() > 0, "inputs must be non-empty");
  CUDF_EXPECTS(inputs.size() == outputs.size(), "inputs and outputs must have the same size");
  CUDF_EXPECTS(inputs.size() == results.size(), "inputs and results must have the same size");
  CUDF_EXPECTS(max_total_uncomp_size > 0, "max_total_uncomp_size must be greater than 0");
  CUDF_EXPECTS(max_uncomp_chunk_size > 0, "max_uncomp_chunk_size must be greater than 0");

  auto const num_chunks = inputs.size();

  // cuDF inflate inputs converted to nvcomp inputs
  auto const nvcomp_args = create_batched_nvcomp_args(inputs, outputs, stream, {temp_mr, temp_mr});
  cuda::device_buffer<size_t> actual_uncompressed_data_sizes(
    stream, temp_mr, num_chunks, cuda::no_init);
  cuda::device_buffer<nvcompStatus_t> nvcomp_statuses(stream, temp_mr, num_chunks, cuda::no_init);

  // Temporary space required for decompression
  auto const temp_size = batched_decompress_temp_size_ex(compression,
                                                         nvcomp_args.input_data_ptrs,
                                                         nvcomp_args.input_data_sizes,
                                                         max_uncomp_chunk_size,
                                                         max_total_uncomp_size,
                                                         stream,
                                                         mr);
  cuda::device_buffer<std::byte> scratch(stream, temp_mr, temp_size, cuda::no_init);

  auto const nvcomp_status = batched_decompress_async(compression,
                                                      use_hw_decompression(),
                                                      nvcomp_args.input_data_ptrs.data(),
                                                      nvcomp_args.input_data_sizes.data(),
                                                      nvcomp_args.output_data_sizes.data(),
                                                      actual_uncompressed_data_sizes.data(),
                                                      num_chunks,
                                                      scratch.data(),
                                                      scratch.size(),
                                                      nvcomp_args.output_data_ptrs.data(),
                                                      nvcomp_statuses.data(),
                                                      stream.get());
  CHECK_NVCOMP_STATUS(nvcomp_status);

  update_compression_results(nvcomp_statuses, actual_uncompressed_data_sizes, results, stream, mr);
}

// Wrapper for nvcompBatched<format>CompressGetMaxOutputChunkSize
size_t compress_max_output_chunk_size(compression_type compression,
                                      size_t max_uncompressed_chunk_bytes)
{
  auto const capped_uncomp_bytes =
    std::min(compress_max_allowed_chunk_size(compression).value_or(max_uncompressed_chunk_bytes),
             max_uncompressed_chunk_bytes);

  size_t max_comp_chunk_size = 0;
  nvcompStatus_t status      = nvcompStatus_t::nvcompSuccess;
  switch (compression) {
    case compression_type::SNAPPY:
      status = nvcompBatchedSnappyCompressGetMaxOutputChunkSize(
        capped_uncomp_bytes, nvcompBatchedSnappyCompressDefaultOpts, &max_comp_chunk_size);
      break;
    case compression_type::DEFLATE:
      status = nvcompBatchedDeflateCompressGetMaxOutputChunkSize(
        capped_uncomp_bytes, nvcompBatchedDeflateCompressDefaultOpts, &max_comp_chunk_size);
      break;
    case compression_type::GZIP: {
#if CUDF_NVCOMP_HAS_GZIP_COMPRESSION
      status = nvcompBatchedGzipCompressGetMaxOutputChunkSize(
        capped_uncomp_bytes, nvcompBatchedGzipCompressDefaultOpts, &max_comp_chunk_size);
#else
      // nvcompBatchedGzipCompressGetMaxOutputChunkSize is not available before nvCOMP 5.3
      status = nvcompBatchedDeflateCompressGetMaxOutputChunkSize(
        capped_uncomp_bytes, nvcompBatchedDeflateCompressDefaultOpts, &max_comp_chunk_size);
      // GZIP adds 18 bytes for header and footer
      max_comp_chunk_size += 18;
#endif
      break;
    }
    case compression_type::ZSTD:
      status = nvcompBatchedZstdCompressGetMaxOutputChunkSize(
        capped_uncomp_bytes, nvcompBatchedZstdCompressDefaultOpts, &max_comp_chunk_size);
      break;
    case compression_type::LZ4:
      status = nvcompBatchedLZ4CompressGetMaxOutputChunkSize(
        capped_uncomp_bytes, nvcompBatchedLZ4CompressDefaultOpts, &max_comp_chunk_size);
      break;
    default: UNSUPPORTED_COMPRESSION(compression);
  }
  CHECK_NVCOMP_STATUS(status);
  return max_comp_chunk_size;
}

void batched_compress(compression_type compression,
                      device_span<device_span<uint8_t const> const> inputs,
                      device_span<device_span<uint8_t> const> outputs,
                      device_span<codec_exec_result> results,
                      cuda::stream_ref stream,
                      cudf::memory_resources mr)
{
  auto const temp_mr = mr.get_temporary_mr();
  CUDF_EXPECTS(inputs.size() > 0, "inputs must be non-empty");
  CUDF_EXPECTS(inputs.size() == outputs.size(), "inputs and outputs must have the same size");
  CUDF_EXPECTS(inputs.size() == results.size(), "inputs and results must have the same size");

  auto const num_chunks = inputs.size();

  auto nvcomp_args = create_batched_nvcomp_args(inputs, outputs, stream, {temp_mr, temp_mr});

  skip_unsupported_inputs(nvcomp_args.input_data_sizes,
                          results,
                          compress_max_allowed_chunk_size(compression),
                          stream,
                          mr);

  auto const compress_batches = [&](host_span<compress_sub_batch const> sub_batches) {
    auto const temp_size =
      std::ranges::max(sub_batches | std::views::transform(&compress_sub_batch::temp_size));

    cuda::device_buffer<std::byte> scratch(stream, temp_mr, temp_size, cuda::no_init);
    CUDF_EXPECTS(is_aligned(scratch.data(), 8), "Compression failed, misaligned scratch buffer");

    cuda::device_buffer<size_t> actual_compressed_data_sizes(
      stream, temp_mr, num_chunks, cuda::no_init);
    cuda::device_buffer<nvcompStatus_t> nvcomp_statuses(stream, temp_mr, num_chunks, cuda::no_init);

    for (auto const& sub_batch : sub_batches) {
      auto const begin = sub_batch.begin;
      batched_compress_async(compression,
                             nvcomp_args.input_data_ptrs.data() + begin,
                             nvcomp_args.input_data_sizes.data() + begin,
                             sub_batch.max_chunk_size,
                             sub_batch.num_chunks,
                             scratch.data(),
                             scratch.size(),
                             nvcomp_args.output_data_ptrs.data() + begin,
                             actual_compressed_data_sizes.data() + begin,
                             nvcomp_statuses.data() + begin,
                             stream.get());
    }

    update_compression_results(nvcomp_statuses, actual_compressed_data_sizes, results, stream, mr);
  };

  if (compression == compression_type::GZIP or compression == compression_type::DEFLATE) {
    auto const sub_batches = plan_compress_sub_batches(
      compression, cudf::detail::make_host_vector(nvcomp_args.input_data_sizes, stream), stream);
    compress_batches(sub_batches);
  } else {
    auto const [largest, total] =
      max_chunk_and_total_input_size(nvcomp_args.input_data_sizes, stream, mr);
    auto const batch = compress_sub_batch{
      0,
      num_chunks,
      largest,
      batched_compress_temp_size(compression, num_chunks, largest, total, stream)};
    compress_batches({&batch, 1});
  }
}

feature_status_parameters::feature_status_parameters()
  : feature_status_parameters(nvcomp_integration::is_all_enabled(),
                              nvcomp_integration::is_stable_enabled())
{
}

feature_status_parameters::feature_status_parameters(bool all_enabled, bool stable_enabled)
  : lib_major_version{NVCOMP_VER_MAJOR},
    lib_minor_version{NVCOMP_VER_MINOR},
    lib_patch_version{NVCOMP_VER_PATCH},
    are_all_integrations_enabled{all_enabled},
    are_stable_integrations_enabled{stable_enabled}
{
}

// Represents all parameters required to determine status of a compression/decompression feature
using feature_status_inputs = std::pair<compression_type, feature_status_parameters>;
struct hash_feature_status_inputs {
  size_t operator()(feature_status_inputs const& fsi) const
  {
    // Outside of unit tests, the same `feature_status_parameters` value will always be passed
    // within a run; for simplicity, only use `compression_type` for the hash
    return std::hash<compression_type>{}(fsi.first);
  }
};

// Hash map type that stores feature status for different combinations of input parameters
using feature_status_memo_map =
  std::unordered_map<feature_status_inputs, std::optional<std::string>, hash_feature_status_inputs>;

std::optional<std::string> is_compression_disabled(compression_type compression,
                                                   feature_status_parameters params)
{
  static feature_status_memo_map comp_status_reason;
  static std::mutex memo_map_mutex;

  std::unique_lock memo_map_lock{memo_map_mutex};
  if (auto mem_res_it = comp_status_reason.find(feature_status_inputs{compression, params});
      mem_res_it != comp_status_reason.end()) {
    return mem_res_it->second;
  }

  // The rest of the function will execute only once per run, the memoized result will be returned
  // in all subsequent calls with the same compression type
  auto const reason                         = is_compression_disabled_impl(compression, params);
  comp_status_reason[{compression, params}] = reason;
  memo_map_lock.unlock();

  if (reason.has_value()) {
    CUDF_LOG_INFO("nvCOMP is disabled for %s compression; reason: %s",
                  compression_type_name(compression),
                  reason.value());
  } else {
    CUDF_LOG_INFO("nvCOMP is enabled for %s compression", compression_type_name(compression));
  }

  return reason;
}

std::optional<std::string> is_decompression_disabled(compression_type compression,
                                                     feature_status_parameters params)
{
  static feature_status_memo_map decomp_status_reason;
  static std::mutex memo_map_mutex;

  std::unique_lock memo_map_lock{memo_map_mutex};
  if (auto mem_res_it = decomp_status_reason.find(feature_status_inputs{compression, params});
      mem_res_it != decomp_status_reason.end()) {
    return mem_res_it->second;
  }

  // The rest of the function will execute only once per run, the memoized result will be returned
  // in all subsequent calls with the same compression type
  auto const reason                           = is_decompression_disabled_impl(compression, params);
  decomp_status_reason[{compression, params}] = reason;
  memo_map_lock.unlock();

  if (reason.has_value()) {
    CUDF_LOG_INFO("nvCOMP is disabled for %s decompression; reason: %s",
                  compression_type_name(compression),
                  reason.value());
  } else {
    CUDF_LOG_INFO("nvCOMP is enabled for %s decompression", compression_type_name(compression));
  }

  return reason;
}
size_t compress_required_alignment(compression_type compression)
{
  nvcompAlignmentRequirements_t alignments{};
  nvcompStatus_t status;
  switch (compression) {
#if CUDF_NVCOMP_HAS_GZIP_COMPRESSION
    case compression_type::GZIP:
      status = nvcompBatchedGzipCompressGetRequiredAlignments(nvcompBatchedGzipCompressDefaultOpts,
                                                              &alignments);
      break;
#else
    case compression_type::GZIP:
#endif
    case compression_type::DEFLATE:
      status = nvcompBatchedDeflateCompressGetRequiredAlignments(
        nvcompBatchedDeflateCompressDefaultOpts, &alignments);
      break;
    case compression_type::SNAPPY:
      status = nvcompBatchedSnappyCompressGetRequiredAlignments(
        nvcompBatchedSnappyCompressDefaultOpts, &alignments);
      break;
    case compression_type::ZSTD:
      status = nvcompBatchedZstdCompressGetRequiredAlignments(nvcompBatchedZstdCompressDefaultOpts,
                                                              &alignments);
      break;
    case compression_type::LZ4:
      status = nvcompBatchedLZ4CompressGetRequiredAlignments(nvcompBatchedLZ4CompressDefaultOpts,
                                                             &alignments);
      break;
    default: UNSUPPORTED_COMPRESSION(compression);
  }
  CHECK_NVCOMP_STATUS(status);
  return std::max({alignments.input, alignments.output, alignments.temp});
}

size_t decompress_required_alignment(compression_type compression)
{
  nvcompAlignmentRequirements_t alignments{};
  nvcompStatus_t status;
  switch (compression) {
    case compression_type::GZIP:
    case compression_type::DEFLATE:
      status = nvcompBatchedDeflateDecompressGetRequiredAlignments(
        nvcompBatchedDeflateDecompressDefaultOpts, &alignments);
      break;
    case compression_type::SNAPPY:
      status = nvcompBatchedSnappyDecompressGetRequiredAlignments(
        nvcompBatchedSnappyDecompressDefaultOpts, &alignments);
      break;
    case compression_type::ZSTD:
      status = nvcompBatchedZstdDecompressGetRequiredAlignments(
        nvcompBatchedZstdDecompressDefaultOpts, &alignments);
      break;
    case compression_type::LZ4:
      status = nvcompBatchedLZ4DecompressGetRequiredAlignments(
        nvcompBatchedLZ4DecompressDefaultOpts, &alignments);
      break;
    default: UNSUPPORTED_COMPRESSION(compression);
  }
  CHECK_NVCOMP_STATUS(status);
  return std::max({alignments.input, alignments.output, alignments.temp});
}

std::optional<size_t> compress_max_allowed_chunk_size(compression_type compression)
{
  switch (compression) {
    case compression_type::DEFLATE: return nvcompDeflateCompressionMaxAllowedChunkSize;
#if CUDF_NVCOMP_HAS_GZIP_COMPRESSION
    case compression_type::GZIP: return nvcompGzipCompressionMaxAllowedChunkSize;
#else
    case compression_type::GZIP: return nvcompDeflateCompressionMaxAllowedChunkSize;
#endif
    case compression_type::SNAPPY: return nvcompSnappyCompressionMaxAllowedChunkSize;
    case compression_type::ZSTD: return nvcompZstdCompressionMaxAllowedChunkSize;
    case compression_type::LZ4: return nvcompLZ4CompressionMaxAllowedChunkSize;
    default: UNSUPPORTED_COMPRESSION(compression);
  }
}

void load_nvcomp_library()
{
  static std::once_flag nvcomp_initialized_flag;

  std::call_once(nvcomp_initialized_flag, []() {
    auto const stream = cudf::get_default_stream();
    auto const mr     = cudf::get_current_device_resource_ref();

    // Allocate dummy input buffer and output buffer
    auto const d_input             = cuda::device_buffer<uint8_t>(stream, mr, 1, cuda::no_init);
    auto const max_compressed_size = compress_max_output_chunk_size(compression_type::SNAPPY, 1);
    cuda::device_buffer<uint8_t> d_compressed(
      stream, cudf::get_current_device_resource_ref(), max_compressed_size, cuda::no_init);

    // Prepare parameters for compression
    cudf::detail::hostdevice_vector<device_span<uint8_t const>> hd_inputs(
      1, stream, cudf::get_current_device_resource_ref());
    hd_inputs[0] = d_input;
    hd_inputs.host_to_device_async(stream);
    cudf::detail::hostdevice_vector<device_span<uint8_t>> hd_outputs(
      1, stream, cudf::get_current_device_resource_ref());
    hd_outputs[0] = d_compressed;
    hd_outputs.host_to_device_async(stream);
    cudf::detail::hostdevice_vector<codec_exec_result> hd_results(
      1, stream, cudf::get_current_device_resource_ref());
    hd_results[0] = codec_exec_result{0, codec_status::FAILURE};
    hd_results.host_to_device_async(stream);

    // Perform compression - this will execute an nvCOMP kernel
    batched_compress(compression_type::SNAPPY, hd_inputs, hd_outputs, hd_results, stream, mr);
  });
}

namespace {

[[nodiscard]] nvcompCascadedCommonOpts_t cascaded_common_options(cascaded_format format)
{
  auto options    = nvcompBatchedCascadedCompressDefaultOpts.common_opts;
  auto& data_type = options.data_type;
  switch (format.value_type) {
    case type_id::INT8: data_type = NVCOMP_TYPE_CHAR; break;
    case type_id::UINT8: data_type = NVCOMP_TYPE_UCHAR; break;
    case type_id::INT16: data_type = NVCOMP_TYPE_SHORT; break;
    case type_id::UINT16: data_type = NVCOMP_TYPE_USHORT; break;
    case type_id::INT32: data_type = NVCOMP_TYPE_INT; break;
    case type_id::UINT32: data_type = NVCOMP_TYPE_UINT; break;
    case type_id::INT64: data_type = NVCOMP_TYPE_LONGLONG; break;
    case type_id::UINT64: data_type = NVCOMP_TYPE_ULONGLONG; break;
    default: CUDF_FAIL("Cascaded compression supports only integral value types");
  }
  if (format.mode == cascaded_mode::SYMMETRIC) {
    CUDF_EXPECTS(is_cascaded_symmetric_supported(format.value_type),
                 "Symmetric Cascaded supports only 32- and 64-bit integral value types");
    options.mode = NVCOMP_CASCADED_MODE_SYMMETRIC;
  } else {
    options.mode = NVCOMP_CASCADED_MODE_ASYMMETRIC;
  }
  return options;
}

[[nodiscard]] nvcompBatchedCascadedCompressOpts_t cascaded_compress_options(cascaded_format format)
{
  auto options        = nvcompBatchedCascadedCompressDefaultOpts;
  options.common_opts = cascaded_common_options(format);
  return options;
}

[[nodiscard]] nvcompBatchedCascadedDecompressOpts_t cascaded_decompress_options(
  cascaded_format format)
{
  auto options        = nvcompBatchedCascadedDecompressDefaultOpts;
  options.common_opts = cascaded_common_options(format);
  return options;
}

}  // namespace

bool is_cascaded_symmetric_supported(type_id value_type)
{
  return value_type == type_id::INT32 || value_type == type_id::UINT32 ||
         value_type == type_id::INT64 || value_type == type_id::UINT64;
}

std::optional<std::string> is_cascaded_disabled(feature_status_parameters params)
{
  static std::vector<std::pair<feature_status_parameters, std::optional<std::string>>> memo;
  static std::mutex memo_mutex;

  std::unique_lock memo_lock{memo_mutex};
  if (auto const it = std::ranges::find(memo, params, &decltype(memo)::value_type::first);
      it != memo.end()) {
    return it->second;
  }
  auto const reason = params.are_stable_integrations_enabled
                        ? std::nullopt
                        : std::optional<std::string>{
                            "nvCOMP use is disabled through the `LIBCUDF_NVCOMP_POLICY` "
                            "environment variable."};
  memo.emplace_back(params, reason);
  memo_lock.unlock();

  if (reason.has_value()) {
    CUDF_LOG_INFO("nvCOMP is disabled for Cascaded compression; reason: %s", reason.value());
  } else {
    CUDF_LOG_INFO("nvCOMP is enabled for Cascaded compression");
  }
  return reason;
}

size_t cascaded_compress_max_allowed_chunk_size()
{
  return nvcompCascadedCompressionMaxAllowedChunkSize;
}

size_t cascaded_compress_required_alignment() { return nvcompCascadedRequiredCompressionAlignment; }

size_t cascaded_compress_max_output_chunk_size(cascaded_format format, size_t max_uncomp_chunk_size)
{
  size_t max_comp_chunk_size = 0;
  auto const status          = nvcompBatchedCascadedCompressGetMaxOutputChunkSize(
    max_uncomp_chunk_size, cascaded_compress_options(format), &max_comp_chunk_size);
  CHECK_NVCOMP_STATUS(status);
  return max_comp_chunk_size;
}

void batched_cascaded_compress(cascaded_format format,
                               device_span<device_span<uint8_t const> const> inputs,
                               device_span<device_span<uint8_t> const> outputs,
                               device_span<codec_exec_result> results,
                               size_t max_uncomp_chunk_size,
                               cuda::stream_ref stream,
                               cudf::memory_resources mr)
{
  if (auto const reason = is_cascaded_disabled()) { CUDF_FAIL("Compression error: " + *reason); }
  auto const temp_mr = mr.get_temporary_mr();
  auto args          = create_batched_nvcomp_args(inputs, outputs, stream, {temp_mr, temp_mr});
  rmm::device_uvector<nvcompStatus_t> statuses(inputs.size(), stream, temp_mr);
  auto const status = nvcompBatchedCascadedCompressAsync(args.input_data_ptrs.data(),
                                                         args.input_data_sizes.data(),
                                                         max_uncomp_chunk_size,
                                                         inputs.size(),
                                                         nullptr,
                                                         0,
                                                         args.output_data_ptrs.data(),
                                                         args.output_data_sizes.data(),
                                                         cascaded_compress_options(format),
                                                         statuses.data(),
                                                         stream.get());
  CHECK_NVCOMP_STATUS(status);
  update_compression_results(statuses, args.output_data_sizes, results, stream, {temp_mr, temp_mr});
}

void batched_cascaded_decompress(device_span<device_span<uint8_t const> const> inputs,
                                 device_span<device_span<uint8_t> const> outputs,
                                 device_span<codec_exec_result> results,
                                 std::span<size_t const> group_offsets,
                                 std::span<cascaded_format const> group_formats,
                                 cuda::stream_ref stream,
                                 cudf::memory_resources mr)
{
  CUDF_EXPECTS(inputs.size() == outputs.size(), "inputs and outputs must have the same size");
  CUDF_EXPECTS(inputs.size() == results.size(), "inputs and results must have the same size");
  CUDF_EXPECTS(
    !group_offsets.empty() && group_offsets.front() == 0 && group_offsets.back() == inputs.size(),
    "group offsets must cover all chunks");
  CUDF_EXPECTS(group_formats.size() + 1 == group_offsets.size(),
               "every chunk group must have a format");
  if (inputs.empty()) { return; }
  if (auto const reason = is_cascaded_disabled()) { CUDF_FAIL("Decompression error: " + *reason); }

  auto const temp_mr = mr.get_temporary_mr();
  auto const args    = create_batched_nvcomp_args(inputs, outputs, stream, {temp_mr, temp_mr});
  rmm::device_uvector<size_t> actual_sizes(inputs.size(), stream, temp_mr);
  rmm::device_uvector<nvcompStatus_t> statuses(inputs.size(), stream, temp_mr);

  // Nothing is allocated on the forked streams; freeing memory on several streams slows later
  // allocations from a CUDA async memory pool.
  auto const streams = cudf::detail::fork_streams(stream, group_offsets.size() - 1);
  // Groups already launched must be joined before a failure throws and frees their arguments.
  auto status = nvcompStatus_t::nvcompSuccess;
  for (size_t i = 0; i < streams.size() && status == nvcompStatus_t::nvcompSuccess; ++i) {
    auto const begin = group_offsets[i];
    status           = nvcompBatchedCascadedDecompressAsync(args.input_data_ptrs.data() + begin,
                                                  args.input_data_sizes.data() + begin,
                                                  args.output_data_sizes.data() + begin,
                                                  actual_sizes.data() + begin,
                                                  group_offsets[i + 1] - begin,
                                                  nullptr,
                                                  0,
                                                  args.output_data_ptrs.data() + begin,
                                                  cascaded_decompress_options(group_formats[i]),
                                                  statuses.data() + begin,
                                                  streams[i].get());
  }
  cudf::detail::join_streams(streams, stream);
  CHECK_NVCOMP_STATUS(status);

  update_compression_results(statuses, actual_sizes, results, stream, {temp_mr, temp_mr});
}

}  // namespace cudf::io::detail::nvcomp
