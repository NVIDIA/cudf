/*
 * SPDX-FileCopyrightText: Copyright (c) 2018-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cudf/io/detail/codec.hpp>
#include <cudf/io/types.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/span.hpp>

namespace CUDF_EXPORT cudf {
namespace io::detail {

/**
 * @brief Without actually decompressing the compressed input buffer passed, return the size of
 * decompressed output. If the decompressed size cannot be extracted apriori, return zero.
 *
 * @param compression Type of compression of the input data
 * @param src         Compressed host buffer
 *
 * @return Size of decompressed output
 */
size_t get_uncompressed_size(compression_type compression, host_span<uint8_t const> src);

/**
 * @brief Struct to hold information about decompression.
 *
 * This struct contains details about the decompression process, including
 * the type of compression, the number of pages, the maximum size
 * of a decompressed page, and the total decompressed size.
 */
struct decompression_info {
  compression_type type;
  size_t num_pages;
  size_t max_page_decompressed_size;
  size_t total_decompressed_size;
};

/**
 * @brief Returns total scratch space required based on computed decompression_info data.
 */
[[nodiscard]] size_t get_decompression_scratch_size(decompression_info const& di,
                                                    cuda::stream_ref stream);

/**
 * @brief Computes the scratch space required for each element of `infos`.
 *
 * Equivalent to calling `get_decompression_scratch_size` on every element, but the engine
 * selection (environment policies, nvCOMP availability) is resolved once per compression type
 * instead of once per element. Elements with `num_pages == 0` get 0. Use this for per-page
 * computations.
 *
 * @param infos Decompression info for each element
 * @param sizes Output scratch size for each element; must have the same size as `infos`
 * @param stream CUDA stream used for nvCOMP scratch size queries
 */
void get_decompression_scratch_sizes(host_span<decompression_info const> infos,
                                     host_span<size_t> sizes,
                                     cuda::stream_ref stream);

/**
 * @brief Returns total scratch space required based on the compressed input data.
 *
 * Might launch a kernel. Should be used only if is_decompression_scratch_size_ex_supported returns
 * true.
 */
[[nodiscard]] size_t get_decompression_scratch_size_ex(
  compression_type compression,
  device_span<device_span<uint8_t const> const> inputs,
  size_t max_uncomp_chunk_size,
  size_t max_total_uncomp_size,
  cuda::stream_ref stream,
  cudf::memory_resources mr);

/**
 * @brief Checks if the decompression scratch size can be computed using the extended API of the
 * nvcomp library.
 */
[[nodiscard]] bool is_decompression_scratch_size_ex_supported(compression_type compression);

/**
 * @brief Computes the uncompressed sizes of Snappy-compressed input data.
 *
 * This function takes a collection of Snappy-compressed input data spans and computes
 * their respective uncompressed sizes. The results are stored in the provided output span.
 *
 * @param inputs Compressed device memory buffers
 * @param uncompressed_sizes Output device memory buffers to store the uncompressed sizes
 * @param stream CUDA stream to be used for device operations and synchronization.
 */
void get_snappy_uncompressed_size(device_span<device_span<uint8_t const> const> inputs,
                                  device_span<size_t> uncompressed_sizes,
                                  cuda::stream_ref stream);

/**
 * @brief Decompresses a batch of device buffers on the host and writes the results back to the
 * device.
 *
 * @param compression Compression type, must be supported by the host engine
 * @param inputs Compressed device memory buffers
 * @param outputs Device memory buffers to receive the decompressed data
 * @param results Device memory to store the status and size of each decompressed buffer
 * @param stream CUDA stream used for device operations and synchronization
 */
void host_decompress(compression_type compression,
                     device_span<device_span<uint8_t const> const> inputs,
                     device_span<device_span<uint8_t> const> outputs,
                     device_span<codec_exec_result> results,
                     cuda::stream_ref stream);

}  // namespace io::detail
}  // namespace CUDF_EXPORT cudf
