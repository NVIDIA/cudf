/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cudf/io/experimental/hybrid_scan.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/io/parquet_schema.hpp>
#include <cudf/io/text/byte_range_info.hpp>
#include <cudf/io/types.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/export.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cuda/stream>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <utility>
#include <vector>

/**
 * @file
 * @brief Multi-file variant of the experimental Hybrid Scan Parquet reader.
 */

namespace cudf::io::parquet::hybrid_scan::detail {
/**
 * @brief Internal experimental Parquet reader optimized for highly selective filters, called a
 *        Hybrid Scan operation.
 */
class hybrid_scan_reader_impl;
}  // namespace cudf::io::parquet::hybrid_scan::detail

namespace cudf::io::parquet::detail {
/**
 * @brief Internal parsed Parquet file metadata
 */
struct metadata;
}  // namespace cudf::io::parquet::detail

//! Using `byte_range_info` from cudf::io::text
using cudf::io::text::byte_range_info;

namespace CUDF_EXPORT cudf {
namespace io::parquet::experimental {
/**
 * @addtogroup io_readers
 * @{
 */

/**
 * @brief Parsed Parquet file metadata of one or more files, shareable by multi-file readers
 *
 * Parses each file's footer once and keeps the parsed metadata only: no reader options, no
 * validation across files and no per-reader state. Copies, slices, selections and combinations of
 * handles share the per-file metadata rather than copying it, and every `hybrid_scan_multifile`
 * constructed from them validates and interprets its own files with its own options.
 *
 * @code{.cpp}
 * // Parse all footers of a scan once
 * auto const metadata = parquet::experimental::hybrid_scan_multifile_metadata{footer_spans};
 *
 * // Readers over any files share the parsed metadata
 * auto reader_a = parquet::experimental::hybrid_scan_multifile{metadata.slice(0, 4), options};
 * auto reader_b = parquet::experimental::hybrid_scan_multifile{
 *   metadata.select(std::vector<std::size_t>{7, 2, 9}), options};
 * @endcode
 *
 * @note Thread safety: the per-file metadata is written only when its page index is set up
 * (`setup_page_indexes()` on any handle or reader sharing it), which updates it in place and is
 * visible to every handle and reader sharing the same file. Page index setup is not thread safe:
 * set up a file's page index before that file is used concurrently. Otherwise the metadata is
 * read-only, and concurrent use by any number of handles and readers is thread safe.
 */
class hybrid_scan_multifile_metadata {
 public:
  /**
   * @brief Parse the Parquet file metadata of one or more files from their footer bytes
   *
   * @param footer_bytes Span of Parquet file footer byte spans, one per source
   */
  explicit hybrid_scan_multifile_metadata(std::span<std::span<uint8_t const> const> footer_bytes);

  /**
   * @brief Take ownership of pre-populated Parquet file metadata of one or more files
   *
   * @param parquet_metadatas Pre-populated Parquet file metadata, one per source, as returned by
   *        `read_parquet_footers()` or a reader (i.e. already parsed and sanitized)
   */
  explicit hybrid_scan_multifile_metadata(std::vector<FileMetaData>&& parquet_metadatas);

  /**
   * @brief Combine the sources of several handles, in order, sharing their per-file metadata
   *
   * @param metadatas Handles to combine
   */
  explicit hybrid_scan_multifile_metadata(
    std::span<hybrid_scan_multifile_metadata const> metadatas);

  /**
   * @brief Get the number of sources (files)
   *
   * @return Number of sources
   */
  [[nodiscard]] std::size_t num_sources() const;

  /**
   * @brief Get the Parquet file metadata of a source without copying it
   *
   * @throws std::out_of_range if `source_index` is not less than `num_sources()`
   *
   * @param source_index Index of the source
   * @return Shared Parquet file metadata
   */
  [[nodiscard]] std::shared_ptr<FileMetaData const> parquet_metadata(
    std::size_t source_index) const;

  /**
   * @brief Get the Parquet file metadata of all sources without copying it
   *
   * @return Shared Parquet file metadata, one per source
   */
  [[nodiscard]] std::vector<std::shared_ptr<FileMetaData const>> parquet_metadatas() const;

  /**
   * @brief Get byte ranges of the page index for all sources
   *
   * @throws std::overflow_error if the page index byte ranges in any metadata overflow int64_t
   *
   * @return Byte range of the page index per source; empty once a source's page index is set up
   */
  [[nodiscard]] std::vector<byte_range_info> page_index_byte_ranges() const;

  /**
   * @brief Set up the page index of the given sources in place
   *
   * Sources with empty page index bytes are skipped. Not thread safe, see the class note.
   *
   * @throws std::invalid_argument if the number of byte spans differs from `num_sources()` or any
   * page index buffer is invalid
   *
   * @param page_index_bytes Span of page index byte spans, one per source
   */
  void setup_page_indexes(std::span<std::span<uint8_t const> const> page_index_bytes) const;

  /**
   * @brief Share a contiguous range of sources [begin, end)
   *
   * @throws std::out_of_range if `begin > end` or `end > num_sources()`
   *
   * @param begin Index of the first source
   * @param end Index past the last source
   * @return Handle sharing the selected sources
   */
  [[nodiscard]] hybrid_scan_multifile_metadata slice(std::size_t begin, std::size_t end) const;

  /**
   * @brief Share the given sources, in the given order
   *
   * @throws std::out_of_range if any index is not less than `num_sources()`
   *
   * @param source_indices Indices of the sources to share
   * @return Handle sharing the selected sources
   */
  [[nodiscard]] hybrid_scan_multifile_metadata select(
    std::span<std::size_t const> source_indices) const;

 private:
  explicit hybrid_scan_multifile_metadata(
    std::vector<std::shared_ptr<parquet::detail::metadata>>&& sources);

  std::vector<std::shared_ptr<parquet::detail::metadata>> _sources;
  friend class hybrid_scan_multifile;
};

/**
 * @brief Multi-file variant of the experimental Hybrid Scan Parquet reader
 *
 * Vectorizes `hybrid_scan_reader` APIs to support multiple Parquet sources. Inputs and outputs are
 * indexed by source order except for the row mask which is a single BOOL8 column spanning all rows
 * from all sources concatenated in source order, then row-group order within a source.
 *
 * @note Detailed usage documentation will be added once all APIs are in place. This reader will
 * eventually move to `hybrid_scan.hpp` and the existing single-file reader (`hybrid_scan_reader`)
 * will become its subclass. Only keeping this separate here for now to reduce noise.
 */
class hybrid_scan_multifile {
 public:
  /**
   * @brief Constructor for the multi-file experimental Parquet reader
   *
   * @throws std::invalid_argument if no sources are provided
   *
   * @param footer_bytes Host span of Parquet file footer byte spans, one per source
   * @param options Parquet reader options
   */
  explicit hybrid_scan_multifile(cudf::host_span<cudf::host_span<uint8_t const> const> footer_bytes,
                                 parquet_reader_options const& options);

  /**
   * @brief Constructor for the multi-file experimental Parquet reader
   *
   * @throws std::invalid_argument if no sources are provided
   *
   * @param parquet_metadata Host span of pre-populated Parquet file metadata, one per source
   * @param options Parquet reader options
   */
  explicit hybrid_scan_multifile(cudf::host_span<FileMetaData const> parquet_metadata,
                                 parquet_reader_options const& options);

  /**
   * @brief Constructor that takes ownership of pre-populated Parquet file metadata
   *
   * @throws std::invalid_argument if no sources are provided
   *
   * @param parquet_metadata Pre-populated Parquet file metadata, one per source
   * @param options Parquet reader options
   */
  explicit hybrid_scan_multifile(std::vector<FileMetaData>&& parquet_metadata,
                                 parquet_reader_options const& options);

  /**
   * @brief Constructor that shares pre-parsed Parquet file metadata
   *
   * The reader shares the per-file metadata of `metadata`, and validates and interprets it with
   * `options`. See `hybrid_scan_multifile_metadata` for thread safety.
   *
   * @throws std::invalid_argument if `metadata` has no sources
   *
   * @param metadata Shared, pre-parsed Parquet file metadata of all sources to read
   * @param options Parquet reader options
   */
  explicit hybrid_scan_multifile(hybrid_scan_multifile_metadata const& metadata,
                                 parquet_reader_options const& options);

  /**
   * @brief Destructor for the multi-file experimental Parquet reader
   */
  ~hybrid_scan_multifile();

  /**
   * @brief Get the Parquet file metadata of all sources without copying it
   *
   * The metadata contains the materialized page indexes once `setup_page_indexes()` has been
   * called.
   *
   * @return Shared Parquet file metadata, one per source
   */
  [[nodiscard]] std::vector<std::shared_ptr<FileMetaData const>> parquet_metadatas() const;

  /**
   * @brief Get byte ranges of the page index for all sources
   *
   * @throws std::overflow_error if the page index byte ranges in any metadata overflow int64_t
   *
   * @return Vector of page index byte ranges, one per source
   */
  [[nodiscard]] std::vector<byte_range_info> page_index_byte_ranges() const;

  /**
   * @brief Setup the per-source page index within each Parquet file metadata
   *
   * @throws std::invalid_argument if the number of byte spans differs from the number of sources or
   * any page index buffer or byte range in the metadata is invalid
   *
   * @param page_index_bytes Host span of Parquet page index buffer bytes, one per source
   */
  void setup_page_indexes(
    cudf::host_span<cudf::host_span<uint8_t const> const> page_index_bytes) const;

  /**
   * @brief Get all available per-source row group indices from the parquet files
   *
   * @param options Parquet reader options
   * @return Vector of vectors of row group indices, one per source
   */
  [[nodiscard]] std::vector<std::vector<size_type>> all_row_groups(
    parquet_reader_options const& options) const;

  /**
   * @brief Get the total number of top-level rows in the per-source row groups
   *
   * @param row_group_indices Span of vectors of input row group indices, one per source
   * @return Total number of top-level rows across all sources
   */
  [[nodiscard]] size_type total_rows_in_row_groups(
    cudf::host_span<std::vector<size_type> const> row_group_indices) const;

  /**
   * @brief Resets the current column selection
   *
   * Resets the current column selection state forcing column re-selection in subsequent filter,
   * byte range, setup chunking and materialization APIs. This is useful if the filter expression
   * has been cascaded (and-ed) to include new columns.
   */
  void reset_column_selection();

  /**
   * @brief Filter the row groups using the byte range specified by [`bytes_to_skip`,
   * `bytes_to_skip + bytes_to_read`)
   *
   * Filters the row groups such that only the row groups that start within the byte range are
   * selected. Note that the last selected row group may end beyond the byte range.
   *
   * @param row_group_indices Span of vectors of input row group indices, one per source
   * @param options Parquet reader options
   * @return Vector of vectors of filtered row group indices, one per source
   */
  [[nodiscard]] std::vector<std::vector<size_type>> filter_row_groups_with_byte_range(
    cudf::host_span<std::vector<size_type> const> row_group_indices,
    parquet_reader_options const& options) const;

  /**
   * @brief Filter the input row groups using column chunk statistics
   *
   * @param row_group_indices Span of vectors of input row group indices, one per source
   * @param options Parquet reader options
   * @param stream CUDA stream used for device memory operations and kernel launches
   * @param mr Memory resources used for temporary allocations
   * @return Vector of vectors of filtered row group indices, one per source
   */
  [[nodiscard]] std::vector<std::vector<size_type>> filter_row_groups_with_stats(
    cudf::host_span<std::vector<size_type> const> row_group_indices,
    parquet_reader_options const& options,
    cuda::stream_ref stream,
    cudf::memory_resources mr = cudf::get_current_device_resource_ref());

  /**
   * @brief Get byte ranges of bloom filters for row group pruning
   *
   * @note Each byte range spans a complete bloom filter, including its header. Use
   *       `cudf::io::parquet::fetch_bloom_filters_to_device` to fetch the header-stripped, 32-byte
   *       aligned bitsets that `filter_row_groups_with_bloom_filters` expects
   *
   * @param row_group_indices Span of vectors of input row group indices, one per source
   * @param options Parquet reader options
   * @return A pair of vectors containing bloom filter byte ranges and corresponding source indices
   */
  [[nodiscard]] std::pair<std::vector<byte_range_info>, std::vector<size_type>>
  bloom_filters_byte_ranges(std::span<std::vector<size_type> const> row_group_indices,
                            parquet_reader_options const& options);

  /**
   * @brief Filter the row groups using column chunk bloom filters
   *
   * @throws std::invalid_argument if a non-empty bitset is not 32-byte aligned or its size is not
   *         a multiple of 32 bytes
   *
   * @param bloom_filter_data Device spans of header-stripped bloom filter bitsets of column
   *                           chunks with an equality predicate, ordered to match the bloom filter
   *                           byte ranges returned by `bloom_filters_byte_ranges`
   * @param row_group_indices Input row group indices
   * @param options Parquet reader options
   * @param stream CUDA stream used for device memory operations and kernel launches
   * @param mr Memory resources used for temporary allocations
   * @return Vectors of filtered per-source row group indices, one per source
   */
  [[nodiscard]] std::vector<std::vector<size_type>> filter_row_groups_with_bloom_filters(
    std::span<cudf::device_span<uint8_t const> const> bloom_filter_data,
    std::span<std::vector<size_type> const> row_group_indices,
    parquet_reader_options const& options,
    cuda::stream_ref stream,
    cudf::memory_resources mr = cudf::get_current_device_resource_ref());

  /**
   * @brief Get byte ranges of column chunk dictionary pages for row group pruning
   *
   * @param row_group_indices Span of vectors of input row group indices, one per source
   * @param options Parquet reader options
   * @return Pair of flattened byte ranges to column chunk dictionary pages subject to the filter
   *         predicate and their corresponding source indices
   */
  [[nodiscard]] std::pair<std::vector<byte_range_info>, std::vector<size_type>>
  dictionary_pages_byte_ranges(cudf::host_span<std::vector<size_type> const> row_group_indices,
                               parquet_reader_options const& options);

  /**
   * @brief Filter the row groups using column chunk dictionary pages
   *
   * @param dictionary_page_data Device spans of dictionary page data of column chunks with an
   * (in)equality predicate, in the same order as the byte ranges returned by
   * `dictionary_pages_byte_ranges` including empty spans against empty byte ranges
   * @param row_group_indices Span of vectors of input row group indices, one per source
   * @param options Parquet reader options
   * @param stream CUDA stream used for device memory operations and kernel launches
   * @param mr Memory resources used for temporary allocations
   * @return Vector of vectors of filtered row group indices, one per source
   */
  [[nodiscard]] std::vector<std::vector<size_type>> filter_row_groups_with_dictionary_pages(
    cudf::host_span<cudf::device_span<uint8_t const> const> dictionary_page_data,
    cudf::host_span<std::vector<size_type> const> row_group_indices,
    parquet_reader_options const& options,
    cuda::stream_ref stream,
    cudf::memory_resources mr = cudf::get_current_device_resource_ref());

  /**
   * @brief Builds a boolean survival column of size equal to the total number of rows in the row
   * groups containing all `true` values
   *
   * @param row_group_indices Span of vectors of input row group indices, one per source
   * @param stream CUDA stream used for device memory operations and kernel launches
   * @param mr Memory resources used to allocate temporary and returned column device memory
   * @return An all-true boolean (survival) column spanning all selected rows across all sources
   */
  [[nodiscard]] std::unique_ptr<cudf::column> build_all_true_row_mask(
    cudf::host_span<std::vector<size_type> const> row_group_indices,
    cuda::stream_ref stream,
    cudf::memory_resources mr);

  /**
   * @brief Builds a boolean column indicating surviving rows using page-level statistics in the
   * page index
   *
   * @param row_group_indices Span of vectors of input row group indices, one per source
   * @param options Parquet reader options
   * @param stream CUDA stream used for device memory operations and kernel launches
   * @param mr Memory resources used to allocate temporary and returned column device memory
   * @return A boolean column spanning all selected rows across all sources and indicating which
   * filter column rows survive the statistics in the page index
   */
  [[nodiscard]] std::unique_ptr<cudf::column> build_row_mask_with_page_index_stats(
    cudf::host_span<std::vector<size_type> const> row_group_indices,
    parquet_reader_options const& options,
    cuda::stream_ref stream,
    cudf::memory_resources mr);

  /**
   * @brief Get byte ranges of column chunks of filter columns
   *
   * Byte ranges are flattened in source order. Within each source, byte ranges follow the selected
   * row group and column chunk order used by `row_group_indices` and `options`. The returned source
   * map has one source index per byte range and can be used to regroup byte ranges by datasource
   * before fetching.
   *
   * @param row_group_indices Span of vectors of input row group indices, one per source
   * @param options Parquet reader options
   * @return Pair of flattened byte ranges to column chunks of filter columns and their
   *         corresponding source indices
   */
  [[nodiscard]] std::pair<std::vector<byte_range_info>, std::vector<size_type>>
  filter_column_chunks_byte_ranges(cudf::host_span<std::vector<size_type> const> row_group_indices,
                                   parquet_reader_options const& options);

  /**
   * @brief Materializes filter columns and updates the input row mask to only the rows that exist
   * in the output table
   *
   * @param row_group_indices Span of vectors of input row group indices, one per source
   * @param column_chunk_data Flattened device spans of filter column chunk data returned in the
   * same order as `filter_column_chunks_byte_ranges`
   * @param[in,out] row_mask Mutable boolean column spanning all selected rows across all sources
   * indicating surviving rows (null or false rows are pruned)
   * @param mask_data_pages Whether to build and use a data page mask using the row mask
   * @param options Parquet reader options
   * @param stream CUDA stream used for device memory operations and kernel launches
   * @param mr Memory resources used to allocate temporary and output table device memory
   * @return Table of materialized filter columns and metadata
   */
  [[nodiscard]] table_with_metadata materialize_filter_columns(
    cudf::host_span<std::vector<size_type> const> row_group_indices,
    cudf::host_span<cudf::device_span<uint8_t const> const> column_chunk_data,
    cudf::mutable_column_view& row_mask,
    use_data_page_mask mask_data_pages,
    parquet_reader_options const& options,
    cuda::stream_ref stream,
    cudf::memory_resources mr);

  /**
   * @brief Get byte ranges of column chunks of payload columns
   *
   * Byte ranges are flattened in source order. Within each source, byte ranges follow the selected
   * row group and column chunk order used by `row_group_indices` and `options`. The returned source
   * map has one source index per byte range and can be used to regroup byte ranges by datasource
   * before fetching.
   *
   * @param row_group_indices Span of vectors of input row group indices, one per source
   * @param options Parquet reader options
   * @return Pair of flattened byte ranges to column chunks of payload columns and their
   *         corresponding source indices
   */
  [[nodiscard]] std::pair<std::vector<byte_range_info>, std::vector<size_type>>
  payload_column_chunks_byte_ranges(cudf::host_span<std::vector<size_type> const> row_group_indices,
                                    parquet_reader_options const& options);

  /**
   * @brief Get byte ranges of pages of payload columns
   *
   * Byte ranges are flattened in source, row group, column chunk, and page order. The returned
   * source map has one source index per byte range. Dictionary pages precede data pages within each
   * column chunk. Pruned pages are represented by empty byte ranges.
   *
   * @throws cudf::logic_error if any selected column chunk does not have a valid offset index
   *
   * @param row_group_indices Input row group indices, one vector per source
   * @param row_mask Boolean mask spanning the selected row groups
   * @param options Parquet reader options
   * @param stream CUDA stream used to compute the page mask
   * @param mr Memory resources used for temporary allocations
   * @return Pair of flattened payload page byte ranges and their corresponding source indices
   */
  [[nodiscard]] std::pair<std::vector<byte_range_info>, std::vector<size_type>>
  payload_pages_byte_ranges(cudf::host_span<std::vector<size_type> const> row_group_indices,
                            cudf::column_view const& row_mask,
                            parquet_reader_options const& options,
                            cuda::stream_ref stream,
                            cudf::memory_resources mr = cudf::get_current_device_resource_ref());

  /**
   * @brief Materialize payload columns and applies the row mask to the output table
   *
   * @param row_group_indices Span of vectors of input row group indices, one per source
   * @param column_chunk_data Flattened device spans of payload column chunk data returned in the
   *        same order as `payload_column_chunks_byte_ranges`
   * @param row_mask Boolean column spanning all selected rows across all sources and indicating
   *        which rows need to be read
   * @param mask_data_pages Whether to build and use a data page mask using the row mask
   * @param options Parquet reader options
   * @param stream CUDA stream used for device memory operations and kernel launches
   * @param mr Memory resources used to allocate temporary and output table device memory
   * @return Table of materialized payload columns and metadata
   */
  [[nodiscard]] table_with_metadata materialize_payload_columns(
    cudf::host_span<std::vector<size_type> const> row_group_indices,
    cudf::host_span<cudf::device_span<uint8_t const> const> column_chunk_data,
    cudf::column_view const& row_mask,
    use_data_page_mask mask_data_pages,
    parquet_reader_options const& options,
    cuda::stream_ref stream,
    cudf::memory_resources mr);

  /**
   * @brief Get byte ranges of column chunks of all (or selected) columns
   *
   * @param row_group_indices Span of vectors of input row group indices, one per source
   * @param options Parquet reader options
   * @return Pair of flattened byte ranges to column chunks of all (or selected) columns and their
   *         corresponding source indices
   */
  [[nodiscard]] std::pair<std::vector<byte_range_info>, std::vector<size_type>>
  all_column_chunks_byte_ranges(cudf::host_span<std::vector<size_type> const> row_group_indices,
                                parquet_reader_options const& options);

  /**
   * @brief Materializes all (or selected) columns and returns the final output table
   *
   * @param row_group_indices Span of vectors of input row group indices, one per source
   * @param column_chunk_data Flattened device spans of column chunk data returned in the same order
   *        as `all_column_chunks_byte_ranges`
   * @param options Parquet reader options
   * @param stream CUDA stream used for device memory operations and kernel launches
   * @param mr Memory resources used to allocate temporary and output table device memory
   * @return Table of all materialized columns and metadata
   */
  [[nodiscard]] table_with_metadata materialize_all_columns(
    cudf::host_span<std::vector<size_type> const> row_group_indices,
    cudf::host_span<cudf::device_span<uint8_t const> const> column_chunk_data,
    parquet_reader_options const& options,
    cuda::stream_ref stream,
    cudf::memory_resources mr);

  /**
   * @brief Setup chunking information for filter columns and preprocess the input data pages
   *
   * @param chunk_read_limit Limit on total number of bytes to be returned per table chunk. `0` if
   * there is no limit
   * @param pass_read_limit Limit on the memory used for reading and decompressing data. `0` if
   * there is no limit
   * @param row_group_indices Span of vectors of input row group indices, one per source
   * @param row_mask Boolean column spanning all selected rows across all sources
   * indicating surviving rows
   * @param mask_data_pages Whether to build and use a data page mask using the row mask
   * @param column_chunk_data Flattened device spans of filter column chunk data returned in the
   * same order as `filter_column_chunks_byte_ranges`
   * @param options Parquet reader options
   * @param stream CUDA stream used for device memory operations and kernel launches
   * @param mr Memory resources used to allocate temporary and output table chunk device memory
   */
  void setup_chunking_for_filter_columns(
    std::size_t chunk_read_limit,
    std::size_t pass_read_limit,
    cudf::host_span<std::vector<size_type> const> row_group_indices,
    cudf::column_view const& row_mask,
    use_data_page_mask mask_data_pages,
    cudf::host_span<cudf::device_span<uint8_t const> const> column_chunk_data,
    parquet_reader_options const& options,
    cuda::stream_ref stream,
    cudf::memory_resources mr);

  /**
   * @brief Materializes a chunk of filter columns and updates the corresponding range of input row
   * mask to only the rows that exist in the output table
   *
   * @param[in,out] row_mask Mutable boolean column spanning all selected rows across all sources
   * and indicating surviving rows from page pruning (null or false rows are pruned). The row mask
   * size must equal the total number of rows in the input row groups, and is empty only when there
   * are no such rows (yielding an empty output table)
   *
   * @return Table chunk of materialized filter columns and metadata
   */
  [[nodiscard]] table_with_metadata materialize_filter_columns_chunk(
    cudf::mutable_column_view& row_mask);

  /**
   * @brief Setup chunking information for payload columns and preprocess the input data pages
   *
   * @param chunk_read_limit Limit on total number of bytes to be returned per table chunk. `0` if
   * there is no limit
   * @param pass_read_limit Limit on the memory used for reading and decompressing data. `0` if
   * there is no limit
   * @param row_group_indices Span of vectors of input row group indices, one per source
   * @param row_mask Boolean column spanning all selected rows across all sources and indicating
   * which rows need to be read
   * @param mask_data_pages Whether to build and use a data page mask using the row mask
   * @param column_chunk_data Flattened device spans of payload column chunk data returned in the
   * same order as `payload_column_chunks_byte_ranges`
   * @param options Parquet reader options
   * @param stream CUDA stream used for device memory operations and kernel launches
   * @param mr Memory resources used to allocate temporary and output table chunk device memory
   */
  void setup_chunking_for_payload_columns(
    std::size_t chunk_read_limit,
    std::size_t pass_read_limit,
    cudf::host_span<std::vector<size_type> const> row_group_indices,
    cudf::column_view const& row_mask,
    use_data_page_mask mask_data_pages,
    cudf::host_span<cudf::device_span<uint8_t const> const> column_chunk_data,
    parquet_reader_options const& options,
    cuda::stream_ref stream,
    cudf::memory_resources mr);

  /**
   * @brief Setup chunking information for payload columns and preprocess the input data pages
   *
   * Input page data spans (including empty ones) must have the same shape as the byte ranges
   * returned by `payload_pages_byte_ranges`. The data page mask is inferred from the data spans.
   *
   * @param chunk_read_limit Maximum bytes returned per output table chunk, or zero
   * @param pass_read_limit Maximum read/decompression memory, or zero
   * @param row_group_indices Input row group indices, one vector per source
   * @param row_mask Boolean column spanning all selected rows across all sources and indicating
   * which rows need to be read
   * @param page_data Flattened device spans of payload page data in the same order as the byte
   * ranges from `payload_pages_byte_ranges`
   * @param options Parquet reader options
   * @param stream CUDA stream used for preprocessing
   * @param mr Memory resources used to allocate temporary and output table chunk device memory
   */
  void setup_chunking_for_payload_pages(
    std::size_t chunk_read_limit,
    std::size_t pass_read_limit,
    cudf::host_span<std::vector<size_type> const> row_group_indices,
    cudf::column_view const& row_mask,
    cudf::host_span<cudf::device_span<uint8_t const> const> page_data,
    parquet_reader_options const& options,
    cuda::stream_ref stream,
    cudf::memory_resources mr);

  /**
   * @brief Materializes a chunk of payload columns and applies the corresponding range of input row
   * mask to the output table chunk
   *
   * @param row_mask Boolean column spanning all selected rows across all sources and indicating
   * which rows need to be read
   *
   * @return Table chunk of materialized payload columns and metadata
   */
  [[nodiscard]] table_with_metadata materialize_payload_columns_chunk(
    cudf::column_view const& row_mask);

  /**
   * @brief Setup chunking information for all (or selected) columns and preprocess the input data
   * pages
   *
   * @param chunk_read_limit Limit on total number of bytes to be returned per table chunk. `0` if
   * there is no limit
   * @param pass_read_limit Limit on the memory used for reading and decompressing data. `0` if
   * there is no limit
   * @param row_group_indices Span of vectors of input row group indices, one per source
   * @param column_chunk_data Flattened device spans of column chunk data returned in the same order
   * as `all_column_chunks_byte_ranges`
   * @param options Parquet reader options
   * @param stream CUDA stream used for device memory operations and kernel launches
   * @param mr Memory resources used to allocate temporary and output table chunk device memory
   */
  void setup_chunking_for_all_columns(
    std::size_t chunk_read_limit,
    std::size_t pass_read_limit,
    cudf::host_span<std::vector<size_type> const> row_group_indices,
    cudf::host_span<cudf::device_span<uint8_t const> const> column_chunk_data,
    parquet_reader_options const& options,
    cuda::stream_ref stream,
    cudf::memory_resources mr);

  /**
   * @brief Materializes a chunk of all (or selected) columns and returns the output table chunk
   *
   * @return Table chunk of materialized all (or selected) columns and metadata
   */
  [[nodiscard]] table_with_metadata materialize_all_columns_chunk();

  /**
   * @brief Partition row groups into passes such that the amount of GPU memory required to read,
   * decompress and decode a pass of selected columns is bounded by the specified limit.
   *
   * Note that the `pass_read_limit` is a hint, not an absolute limit - if a single row group
   * cannot fit within the limit given, it will still constitute a pass. The compressed row group
   * size is estimated over the columns selected by @p columns_mode.
   *
   * @throws std::invalid_argument if no row group indices in the input
   *
   * @param columns_mode Columns selection to use for pass memory estimation
   * @param row_group_indices Span of input row group indices, one per source
   * @param pass_read_limit Memory limit to read and decompress pass column chunks, `0` if there is
   * no limit
   * @param options Parquet reader options
   * @return Vector of per-source row group indices, one per constructed pass
   */
  [[nodiscard]] std::vector<std::vector<std::vector<size_type>>> construct_row_group_passes(
    read_columns_mode columns_mode,
    std::span<std::vector<size_type> const> row_group_indices,
    std::size_t pass_read_limit,
    parquet_reader_options const& options);

  /**
   * @brief Check if there is any parquet data left to read for the current chunked setup
   *
   * @return Boolean indicating if there is any data left to read
   */
  [[nodiscard]] bool has_next_table_chunk();

 private:
  std::unique_ptr<hybrid_scan::detail::hybrid_scan_reader_impl> _impl;
};

/** @} */  // end of group

}  // namespace io::parquet::experimental
}  // namespace CUDF_EXPORT cudf
