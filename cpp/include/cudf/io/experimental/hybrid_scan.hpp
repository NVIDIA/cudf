/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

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
#include <optional>
#include <span>
#include <utility>
#include <vector>

/**
 * @file
 * @brief Experimental Hybrid Scan Parquet reader optimized for highly selective filters.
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
 * @brief Whether to compute and use a page mask using the row mask to skip decompression and
 * decoding of the masked pages
 */
enum class use_data_page_mask : bool {
  YES = true,  ///< Compute and use a data page mask
  NO  = false  ///< Do not compute or use a data page mask
};

/**
 * @brief Columns selection to use for pass memory estimation
 * row group passes
 */
enum class read_columns_mode : int8_t {
  FILTER_COLUMNS  = 0,  ///< Filter columns
  PAYLOAD_COLUMNS = 1,  ///< Payload columns
  ALL_COLUMNS     = 2   ///< All selected columns
};

/**
 * @brief Byte range of a column chunk's dictionary page, and whether it is exact
 *
 * An inexact range starts at the dictionary page, if present, and may extend past it. Trim it with
 * `dictionary_page_length`, or pass an empty span if the page is absent or incomplete.
 */
struct dictionary_byte_range {
  byte_range_info byte_range;  ///< Byte range to read from the file
  bool is_exact{true};         ///< True if `byte_range` is exactly the page, else is an upper bound
};

/**
 * @brief Get the length of the dictionary page at the start of the specified bytes, header included
 *
 * @param page_bytes Bytes read from the start of a dictionary page range
 * @return Length of the page, or `std::nullopt` if the bytes do not start with a whole dictionary
 *         page
 */
[[nodiscard]] std::optional<int64_t> dictionary_page_length(std::span<uint8_t const> page_bytes);

/**
 * @brief Parsed Parquet file metadata of one or more files, shareable by Hybrid Scan readers
 *
 * Parses each file's footer once and keeps the parsed metadata only: no reader options, no
 * validation across files and no per-reader state. Copies, slices, selections and combinations of
 * handles share the per-file metadata rather than copying it, and every `hybrid_scan_reader` or
 * `hybrid_scan_multifile` constructed from them validates and interprets its own files with its
 * own options.
 *
 * @code{.cpp}
 * // Parse all footers of a scan once
 * auto const metadata = parquet::experimental::hybrid_scan_metadata{footer_spans};
 *
 * // Readers over any files share the parsed metadata
 * auto reader_a = parquet::experimental::hybrid_scan_reader{metadata.slice(0, 1), options};
 * auto reader_b = parquet::experimental::hybrid_scan_multifile{
 *   metadata.select(std::vector<std::size_t>{7, 2, 9}), options};
 * @endcode
 *
 * @note Thread safety: the per-file metadata is written only when its page index is set up
 * (`setup_page_indexes()` on any handle, or page index setup on any reader sharing it), which
 * updates it in place and is visible to every handle and reader sharing the same file. Page index
 * setup is not thread safe: set up a file's page index before that file is used concurrently.
 * Otherwise the metadata is read-only, and concurrent use by any number of handles and readers is
 * thread safe.
 */
class hybrid_scan_metadata {
 public:
  /**
   * @brief Parse the Parquet file metadata of one file from its footer bytes
   *
   * @param footer_bytes Parquet file footer bytes
   */
  explicit hybrid_scan_metadata(std::span<uint8_t const> footer_bytes);

  /**
   * @brief Parse the Parquet file metadata of one or more files from their footer bytes
   *
   * @param footer_bytes Span of Parquet file footer byte spans, one per source
   */
  explicit hybrid_scan_metadata(std::span<std::span<uint8_t const> const> footer_bytes);

  /**
   * @brief Take ownership of pre-populated Parquet file metadata of one file
   *
   * @param parquet_metadata Pre-populated Parquet file metadata, as returned by
   *        `read_parquet_footers()` or a reader (i.e. already parsed and sanitized)
   */
  explicit hybrid_scan_metadata(FileMetaData&& parquet_metadata);

  /**
   * @brief Take ownership of pre-populated Parquet file metadata of one or more files
   *
   * @param parquet_metadatas Pre-populated Parquet file metadata, one per source, as returned by
   *        `read_parquet_footers()` or a reader (i.e. already parsed and sanitized)
   */
  explicit hybrid_scan_metadata(std::vector<FileMetaData>&& parquet_metadatas);

  /**
   * @brief Combine the sources of several handles, in order, sharing their per-file metadata
   *
   * @param metadatas Handles to combine
   */
  explicit hybrid_scan_metadata(std::span<hybrid_scan_metadata const> metadatas);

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
  [[nodiscard]] hybrid_scan_metadata slice(std::size_t begin, std::size_t end) const;

  /**
   * @brief Share the given sources, in the given order
   *
   * @throws std::out_of_range if any index is not less than `num_sources()`
   *
   * @param source_indices Indices of the sources to share
   * @return Handle sharing the selected sources
   */
  [[nodiscard]] hybrid_scan_metadata select(std::span<std::size_t const> source_indices) const;

 private:
  explicit hybrid_scan_metadata(std::vector<std::shared_ptr<parquet::detail::metadata>>&& sources);

  std::vector<std::shared_ptr<parquet::detail::metadata>> _sources;
  friend class hybrid_scan_reader;
  friend class hybrid_scan_multifile;
};

/**
 * @brief The experimental parquet reader class to optimally read parquet files subject to
 *        highly selective filters, called a Hybrid Scan operation
 *
 * This class is designed to best exploit reductive optimization techniques to speed up reading
 * Parquet files subject to highly selective filters. The parquet file contents are read in two
 * passes. In the first pass, only the `filter` columns (i.e. columns that appear in the filter
 * expression) are read allowing pruning of row groups and filter column data pages using the filter
 * expression. In the second pass, only the `payload` columns (i.e. columns that do not appear in
 * the filter expression) are optimally read by applying the surviving row mask from the first pass
 * to prune payload column data pages.
 *
 * The following code snippets demonstrate how to use the experimental parquet reader.
 *
 * Start with an instance of the experimental reader with a span of parquet file footer
 * bytes and parquet reader options.
 * @code{.cpp}
 * // Example filter expression `A < 100`
 * auto filter_expression = cudf::ast::operation(cudf::ast::ast_operator::LESS,
 *                                               column_name_reference{"A"},
 *                                               literal{100});
 *
 * using namespace cudf::io;
 *
 * // Input datasource
 * auto const datasource_ptr = datasource::create(parquet_filepath);
 * auto datasource           = std::ref(*datasource_ptr);
 *
 * // Parquet reader options
 * auto options = parquet_reader_options::builder().filter(filter_expression).build();
 *
 * // Fetch parquet file footer bytes from the file
 * auto const footer_buffer = parquet::fetch_footer_to_host(datasource);
 *
 * // Create the reader
 * auto reader =
 *   std::make_unique<parquet::experimental::hybrid_scan_reader>(*footer_buffer, options);
 * @endcode
 *
 * Metadata handling (OPTIONAL): Get a materialized parquet file footer metadata struct
 * (`FileMetaData`) from the reader to get insights into the parquet data as needed. Optionally,
 * set up the page index to materialize page level stats used for data page pruning.
 * @code{.cpp}
 * // Get Parquet file metadata from the reader
 * auto const metadata = reader->parquet_metadata();
 *
 * // Example metadata use: Calculate the number of rows in the file
 * auto nrows = std::accumulate(metadata->row_groups.begin(),
 *                              metadata->row_groups.end(),
 *                              size_type{0},
 *                              [](auto sum, auto const& rg) { return sum + rg.num_rows; });
 *
 * // Get the page index byte range from the reader
 * auto page_index_byte_range = reader->page_index_byte_range();
 *
 * // Fetch the page index bytes from the parquet file
 * auto const page_index_buffer =
 *   parquet::fetch_page_index_to_host(datasource, page_index_byte_range);
 *
 * // Set up the page index
 * reader->setup_page_index(*page_index_buffer);
 *
 * // The `FileMetaData` struct shared by `parquet_metadata()` now has populated page index
 * // structs. Page index may be set up at any time.
 * auto const metadata_with_page_index = reader->parquet_metadata();
 * @endcode
 *
 * Row group pruning (OPTIONAL): Start with either a list of custom or all row group indices in the
 * parquet file and optionally filter it using a byte range and/or the filter expression using
 * column chunk statistics, dictionaries and bloom filters. Byte ranges for column chunk dictionary
 * pages and bloom filters within parquet file may be obtained via the
 * `dictionary_pages_byte_ranges()` and `bloom_filters_byte_ranges()` functions respectively. The
 * dictionary page byte ranges may be read into device buffers and their device spans may be passed
 * to the row group filtration functions. Bloom filters must instead be fetched with
 * `cudf::io::parquet::fetch_bloom_filters_to_device`, which strips each bloom filter's header and
 * returns 32-byte aligned bitsets.
 * @code{.cpp}
 * // Start with a list of all parquet row group indices from the file footer
 * auto all_row_group_indices = reader->all_row_groups(options);
 *
 * // Span to track the indices of row groups currently at hand
 * auto current_row_group_indices = std::span<size_type const>(all_row_group_indices);
 *
 * // Optional: Prune row group indices to the ones that start within the byte range
 * auto byte_range_filtered_row_group_indices =
 *   reader->filter_row_groups_with_byte_range(current_row_group_indices, options);
 *
 * // Update current row group indices to byte range filtered row group indices
 * current_row_group_indices = byte_range_filtered_row_group_indices;
 *
 * // Optional: Prune row group indices subject to filter expression using row group statistics
 * auto stats_filtered_row_group_indices =
 *   reader->filter_row_groups_with_stats(current_row_group_indices, options, stream);
 *
 * // Update current row group indices to now track the stats-filtered row group indices
 * current_row_group_indices = stats_filtered_row_group_indices;
 *
 * // Get byte ranges of dictionary pages for the current row groups
 * auto dict_page_byte_ranges =
 *   reader->dictionary_pages_byte_ranges(current_row_group_indices, options);
 *
 * // Optional: Prune row groups if we have valid dictionary pages
 * auto dict_filtered_row_group_indices = std::vector<size_type>{};
 *
 * if (dict_page_byte_ranges.size()) {
 *   // Fetch dictionary page byte ranges into device buffers and create spans
 *   auto [dict_page_buffers, dict_page_data, dict_page_tasks] =
 *     parquet::fetch_byte_ranges_to_device_async(datasource,
 *                                                dict_page_byte_ranges,
 *                                                parquet::io_submission_policy::SERIALIZE,
 *                                                stream,
 *                                                mr);
 *   dict_page_tasks.get();
 *
 *   // Prune row groups using dictionaries
 *   dict_filtered_row_group_indices = reader->filter_row_groups_with_dictionary_pages(
 *     dict_page_data, current_row_group_indices, options, stream);
 *
 *   // Update current row group indices to dictionary page filtered row group indices
 *   current_row_group_indices = dict_filtered_row_group_indices;
 * }
 *
 * // Get byte ranges of bloom filters for the current row groups
 * auto bloom_filter_byte_ranges =
 *   reader->bloom_filters_byte_ranges(current_row_group_indices, options);
 *
 * // Optional: Prune row groups if we have valid bloom filters
 * auto bloom_filtered_row_group_indices = std::vector<size_type>{};
 *
 * if (bloom_filter_byte_ranges.size()) {
 *   // Fetch the header-stripped, 32-byte aligned bloom filter bitsets from the input file
 *   auto [bloom_filter_buffers, bloom_filter_data] =
 *     parquet::fetch_bloom_filters_to_device(datasource,
 *                                            bloom_filter_byte_ranges,
 *                                            parquet::io_submission_policy::SERIALIZE,
 *                                            stream,
 *                                            mr);
 *
 *   // Prune row groups using bloom filters
 *   bloom_filtered_row_group_indices = reader->filter_row_groups_with_bloom_filters(
 *     bloom_filter_data, current_row_group_indices, options, stream);
 *
 *   // Update current row group indices to bloom filtered row group indices
 *   current_row_group_indices = bloom_filtered_row_group_indices;
 * }
 * @endcode
 *
 * Build an initial row mask: Once the row groups are filtered, the next step is to build an initial
 * BOOL8 row mask column indicating which rows in the current span of row groups survive in the
 * final table. This row mask column may contain all `true` values built using the
 * `build_all_true_row_mask()` function or it may contain a `true` value for only the rows that
 * survive the page-level statistics from the page index subject to the same filter as row groups
 * (needs page index to be set up using the `setup_page_index()` function). The size of this row
 * mask column must be equal to the total number of rows in the current span of row groups.
 * @code{.cpp}
 * // If not already done, get the page index byte range
 * auto page_index_byte_range = reader->page_index_byte_range();
 *
 * // If not already done, fetch the page index bytes from the parquet file
 * auto const page_index_buffer =
 *   parquet::fetch_page_index_to_host(datasource, page_index_byte_range);
 *
 * // If not already done, set up the page index now
 * reader->setup_page_index(*page_index_buffer);
 *
 * // Build a row mask column containing all `true` values
 * auto row_mask = reader->build_all_true_row_mask(current_row_group_indices, stream, mr);
 *
 * // Alternatively, build a row mask column indicating only the rows that survive the page-level
 * // statistics in the page index
 * auto row_mask = reader->build_row_mask_with_page_index_stats(
 *   current_row_group_indices, options, stream, mr);
 * @endcode
 *
 * Materialize filter columns: Once we are done with pruning row groups and constructing the row
 * mask, the next step is to materialize filter columns into a table (first reader pass). This is
 * done using the `materialize_filter_columns()` function. This function requires a span of
 * device spans of column chunk data for the current list of row groups, and a mutable view
 * of the current row mask. The function optionally builds a mask for the current data pages using
 * the input row mask to skip decompression and decoding of the pruned pages based on the
 * `mask_data_pages` argument. The filter columns are then read into a table and filtered based on
 * the filter expression and the row mask is updated to only indicate the rows that survive in the
 * read table. The final table is returned. The byte ranges for the required column chunk data may
 * be obtained using the `filter_column_chunks_byte_ranges()` function and read into device buffers
 * with corresponding device spans.
 * @code{.cpp}
 * // Get byte ranges of column chunk byte ranges from the reader
 * auto const filter_col_byte_ranges =
 *   reader->filter_column_chunks_byte_ranges(current_row_group_indices, options);
 *
 * // Fetch column chunk data into device buffers and create spans
 * auto [filter_col_buffers, filter_col_data, filter_col_tasks] =
 *   parquet::fetch_byte_ranges_to_device_async(datasource,
 *                                              filter_col_byte_ranges,
 *                                              parquet::io_submission_policy::SERIALIZE,
 *                                              stream,
 *                                              mr);
 * filter_col_tasks.get();
 *
 * // Materialize the table with only the filter columns
 * auto [filter_table, filter_metadata] =
 *   reader->materialize_filter_columns(current_row_group_indices,
 *                                      filter_col_data,
 *                                      row_mask->mutable_view(),
 *                                      use_data_page_mask::YES,  // or NO
 *                                      options,
 *                                      stream);
 * @endcode
 *
 * Materialize payload columns: Once the filter columns are materialized, the final step is to
 * materialize the payload columns into another table (second reader pass). This is done using the
 * `materialize_payload_columns()` function which is identical to the `materialize_filter_columns()`
 * in terms of functionality except that it accepts an immutable view of the row mask and uses it to
 * filter the read output table before returning it. The byte ranges for the required column chunk
 * data may be obtained using the `payload_column_chunks_byte_ranges()` function and read into
 * device buffers with corresponding device spans.
 * @code{.cpp}
 * // Get column chunk byte ranges from the reader
 * auto const payload_col_byte_ranges =
 *   reader->payload_column_chunks_byte_ranges(current_row_group_indices, options);
 *
 * // Fetch column chunk data into device buffers and create spans
 * auto [payload_col_buffers, payload_col_data, payload_col_tasks] =
 *   parquet::fetch_byte_ranges_to_device_async(datasource,
 *                                               payload_col_byte_ranges,
 *                                               parquet::io_submission_policy::SERIALIZE,
 *                                               stream,
 *                                               mr);
 * payload_col_tasks.get();
 *
 * // Materialize the table with only the payload columns
 * auto [payload_table, payload_metadata] =
 *   reader->materialize_payload_columns(current_row_group_indices,
 *                                       payload_col_data,
 *                                       row_mask->view(),
 *                                       use_data_page_mask::YES, // or NO
 *                                       options,
 *                                       stream);
 * @endcode
 *
 * Once both reader passes are complete, the filter and payload column tables may be trivially
 * combined by releasing the columns from both tables and moving them into a new cudf table.
 *
 * @note The performance advantage of this reader is most prominent when the filter expression
 * is highly selective, i.e. when the data in filter columns are at least partially ordered and the
 * number of rows that survive the filter is small compared to the total number of rows in the
 * parquet file. Otherwise, the performance is identical to the `cudf::io::read_parquet()` function.
 */
class hybrid_scan_reader {
 public:
  /**
   * @brief Constructor for the experimental parquet reader class to optimally read Parquet files
   * subject to highly selective filters
   *
   * @param footer_bytes Host span of parquet file footer bytes
   * @param options Parquet reader options
   */
  explicit hybrid_scan_reader(std::span<uint8_t const> footer_bytes,
                              parquet_reader_options const& options);

  /**
   * @brief Constructor for the experimental parquet reader class to optimally read Parquet files
   * subject to highly selective filters
   *
   * @param parquet_metadata Pre-populated Parquet file metadata
   * @param options Parquet reader options
   */
  explicit hybrid_scan_reader(FileMetaData const& parquet_metadata,
                              parquet_reader_options const& options);

  /**
   * @brief Constructor that takes ownership of pre-populated Parquet file metadata
   *
   * @param parquet_metadata Pre-populated Parquet file metadata
   * @param options Parquet reader options
   */
  explicit hybrid_scan_reader(FileMetaData&& parquet_metadata,
                              parquet_reader_options const& options);

  /**
   * @brief Constructor that shares pre-parsed Parquet file metadata
   *
   * The reader shares the per-file metadata of `metadata`, and validates and interprets it with
   * `options`. Pass `metadata` by move to hand over its references instead of adding to them;
   * either way, the per-file metadata stays alive while this reader, any handle or any pointer
   * returned by `parquet_metadata(s)()` refers to it. See `hybrid_scan_metadata` for thread safety.
   *
   * @throws std::invalid_argument if `metadata` does not have exactly one source
   *
   * @param metadata Shared, pre-parsed Parquet file metadata of the file to read
   * @param options Parquet reader options
   */
  explicit hybrid_scan_reader(hybrid_scan_metadata metadata, parquet_reader_options const& options);

  /**
   * @brief Destructor for the experimental parquet reader class
   */
  ~hybrid_scan_reader();

  /**
   * @brief Get the Parquet file footer metadata without copying it
   *
   * Returns the materialized Parquet file footer metadata struct. The footer will contain the
   * materialized page index if called after `setup_page_index()`.
   *
   * @return Shared Parquet file footer metadata
   */
  [[nodiscard]] std::shared_ptr<FileMetaData const> parquet_metadata() const;

  /**
   * @brief Get the byte range of the page index in the Parquet file
   *
   * @throws std::overflow_error if the page index byte ranges in the metadata overflow int64_t
   *
   * @return Byte range of the page index
   */
  [[nodiscard]] byte_range_info page_index_byte_range() const;

  /**
   * @brief Setup the page index within the Parquet file metadata (`FileMetaData`)
   *
   * Materialize the `ColumnIndex` and `OffsetIndex` structs (collectively called the page index)
   * within the Parquet file metadata struct (returned by `parquet_metadata()`). The statistics
   * contained in page index can be used to prune data pages before decoding.
   *
   * @throws std::invalid_argument if the page index buffer or byte range in the metadata is invalid
   *
   * @param page_index_bytes Host span of Parquet page index buffer bytes
   */
  void setup_page_index(std::span<uint8_t const> page_index_bytes) const;

  /**
   * @brief Get all available row groups from the parquet file
   *
   * @param options Parquet reader options
   * @return Vector of row group indices
   */
  [[nodiscard]] std::vector<size_type> all_row_groups(parquet_reader_options const& options) const;

  /**
   * @brief Get the total number of top-level rows in the row groups
   *
   * @param row_group_indices Input row groups indices
   * @return Total number of top-level rows in the row groups
   */
  [[nodiscard]] std::size_t total_rows_in_row_groups(
    std::span<size_type const> row_group_indices) const;

  /**
   * @brief Resets the current column selection
   *
   * Resets the current column selection state forcing column re-selection in subsequent filter,
   * byte range, setup chunking and materialization APIs. This is useful if the filter expression
   * has been cascaded (and-ed) to include new columns
   */
  void reset_column_selection();

  /**
   * @brief Filter the row groups using the specified byte range specified by [`bytes_to_skip`,
   * `bytes_to_skip + bytes_to_read`)
   *
   * Filters the row groups such that only the row groups that start within the byte range are
   * selected. Note that the last selected row group may end beyond the byte range.
   *
   * @param row_group_indices Input row groups indices
   * @param options Parquet reader options
   * @return Filtered row group indices
   */
  [[nodiscard]] std::vector<size_type> filter_row_groups_with_byte_range(
    std::span<size_type const> row_group_indices, parquet_reader_options const& options) const;

  /**
   * @brief Filter the input row groups using column chunk statistics
   *
   * @param row_group_indices Input row groups indices
   * @param options Parquet reader options
   * @param stream CUDA stream used for device memory operations and kernel launches
   * @param mr Memory resources used for temporary allocations
   * @return Filtered row group indices
   */
  [[nodiscard]] std::vector<size_type> filter_row_groups_with_stats(
    std::span<size_type const> row_group_indices,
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
   * @param row_group_indices Input row groups indices
   * @param options Parquet reader options
   * @return Vector of byte ranges to column chunk bloom filters subject to the filter predicate
   */
  [[nodiscard]] std::vector<byte_range_info> bloom_filters_byte_ranges(
    std::span<size_type const> row_group_indices, parquet_reader_options const& options);

  /**
   * @brief Filter the row groups using column chunk bloom filters
   *
   * @throws std::invalid_argument if a non-empty bitset is not 32-byte aligned or its size is not
   *         a multiple of 32 bytes
   *
   * @param bloom_filter_data Device spans of header-stripped bloom filter bitsets of column chunks
   *                          with an equality predicate, ordered to match the bloom filter byte
   *                          ranges returned by `bloom_filters_byte_ranges`
   * @param row_group_indices Input row groups indices
   * @param options Parquet reader options
   * @param stream CUDA stream used for device memory operations and kernel launches
   * @param mr Memory resources used for temporary allocations
   * @return Filtered row group indices
   */
  [[nodiscard]] std::vector<size_type> filter_row_groups_with_bloom_filters(
    std::span<cudf::device_span<uint8_t const> const> bloom_filter_data,
    std::span<size_type const> row_group_indices,
    parquet_reader_options const& options,
    cuda::stream_ref stream,
    cudf::memory_resources mr = cudf::get_current_device_resource_ref());

  /**
   * @brief Get byte ranges of column chunk dictionary pages for row group pruning
   *
   * @param row_group_indices Input row groups indices
   * @param options Parquet reader options
   * @return Vector of byte ranges to column chunk dictionary pages subject to the filter predicate
   */
  [[nodiscard]] std::vector<byte_range_info> dictionary_pages_byte_ranges(
    std::span<size_type const> row_group_indices, parquet_reader_options const& options);

  /**
   * @brief Get dictionary page ranges for row group pruning, including upper-bound ranges
   *
   * Like `dictionary_pages_byte_ranges`, but also returns an upper-bound range for a column chunk
   * whose footer has neither a `dictionary_page_offset` nor an offset index. See
   * `dictionary_byte_range` for how to read these ranges.
   *
   * @param row_group_indices Input row groups indices
   * @param options Parquet reader options
   * @return Vector of dictionary page ranges subject to the filter predicate
   */
  [[nodiscard]] std::vector<dictionary_byte_range> dictionary_pages_byte_ranges_include_unbounded(
    std::span<size_type const> row_group_indices, parquet_reader_options const& options) const;

  /**
   * @brief Filter the row groups using column chunk dictionary pages
   *
   * @param dictionary_page_data Device spans of dictionary page data of column chunks with an
   * (in)equality predicate, in the same order as the byte ranges returned by
   * `dictionary_pages_byte_ranges` including empty spans against empty byte ranges
   * @param row_group_indices Input row groups indices
   * @param options Parquet reader options
   * @param stream CUDA stream used for device memory operations and kernel launches
   * @param mr Memory resources used for temporary allocations
   * @return Filtered row group indices
   */
  [[nodiscard]] std::vector<size_type> filter_row_groups_with_dictionary_pages(
    std::span<cudf::device_span<uint8_t const> const> dictionary_page_data,
    std::span<size_type const> row_group_indices,
    parquet_reader_options const& options,
    cuda::stream_ref stream,
    cudf::memory_resources mr = cudf::get_current_device_resource_ref());

  /**
   * @brief Builds a boolean (survival) column of size equal to the total number of rows in the row
   * groups containing all `true` values
   *
   * @param row_group_indices Input row groups indices
   * @param stream CUDA stream used for device memory operations and kernel launches
   * @param mr Memory resources used to allocate temporary and returned column device memory
   * @return An all-true boolean (survival) column of size equal to the total number of rows in the
   * row groups
   */
  [[nodiscard]] std::unique_ptr<cudf::column> build_all_true_row_mask(
    std::span<size_type const> row_group_indices,
    cuda::stream_ref stream,
    cudf::memory_resources mr);

  /**
   * @brief Builds a boolean column indicating surviving rows using page-level statistics in the
   * page index
   *
   * @param row_group_indices Input row groups indices
   * @param options Parquet reader options
   * @param stream CUDA stream used for device memory operations and kernel launches
   * @param mr Memory resources used to allocate temporary and returned column device memory
   * @return A boolean column indicating which filter column rows survive the statistics in the page
   * index
   */
  [[nodiscard]] std::unique_ptr<cudf::column> build_row_mask_with_page_index_stats(
    std::span<size_type const> row_group_indices,
    parquet_reader_options const& options,
    cuda::stream_ref stream,
    cudf::memory_resources mr);

  /**
   * @brief Get byte ranges of column chunks of filter columns
   *
   * @param row_group_indices Input row groups indices
   * @param options Parquet reader options
   * @return Vector of byte ranges to column chunks of filter columns
   */
  [[nodiscard]] std::vector<byte_range_info> filter_column_chunks_byte_ranges(
    std::span<size_type const> row_group_indices, parquet_reader_options const& options);

  /**
   * @brief Materializes filter columns and updates the input row mask to only the rows
   *        that exist in the output table
   *
   * @param row_group_indices Input row groups indices
   * @param column_chunk_data Device spans of column chunk data of filter columns
   * @param[in,out] row_mask Mutable boolean column indicating surviving rows
   * (null or false rows are pruned)
   * @param mask_data_pages Whether to build and use a data page mask using the row mask
   * @param options Parquet reader options
   * @param stream CUDA stream used for device memory operations and kernel launches
   * @param mr Memory resources used to allocate temporary and output table device memory
   * @return Table of materialized filter columns and metadata
   */
  [[nodiscard]] table_with_metadata materialize_filter_columns(
    std::span<size_type const> row_group_indices,
    std::span<cudf::device_span<uint8_t const> const> column_chunk_data,
    cudf::mutable_column_view& row_mask,
    use_data_page_mask mask_data_pages,
    parquet_reader_options const& options,
    cuda::stream_ref stream,
    cudf::memory_resources mr);

  /**
   * @brief Get byte ranges of column chunks of payload columns
   *
   * @param row_group_indices Input row groups indices
   * @param options Parquet reader options
   * @return Vector of byte ranges to column chunks of payload columns
   */
  [[nodiscard]] std::vector<byte_range_info> payload_column_chunks_byte_ranges(
    std::span<size_type const> row_group_indices, parquet_reader_options const& options);

  /**
   * @brief Get byte ranges of pages of payload columns
   *
   * Byte ranges are ordered by row group, column chunk, and page. Dictionary pages precede data
   * pages within each column chunk. Pruned pages are represented by empty byte ranges.
   *
   * @throws cudf::logic_error if any selected column chunk does not have a valid offset index
   *
   * @param row_group_indices Input row groups indices
   * @param row_mask Boolean column indicating which rows need to be read
   * @param options Parquet reader options
   * @param stream CUDA stream used for device memory operations and kernel launches
   * @param mr Memory resources used for temporary allocations
   * @return Vector of byte ranges to pages of payload columns
   */
  [[nodiscard]] std::vector<byte_range_info> payload_pages_byte_ranges(
    std::span<size_type const> row_group_indices,
    cudf::column_view const& row_mask,
    parquet_reader_options const& options,
    cuda::stream_ref stream,
    cudf::memory_resources mr = cudf::get_current_device_resource_ref());

  /**
   * @brief Materialize payload columns and applies the row mask to the output table
   *
   * @param row_group_indices Input row groups indices
   * @param column_chunk_data Device spans of column chunk data of payload columns
   * @param row_mask Boolean column indicating which rows need to be read
   * @param mask_data_pages Whether to build and use a data page mask using the row mask
   * @param options Parquet reader options
   * @param stream CUDA stream used for device memory operations and kernel launches
   * @param mr Memory resources used to allocate temporary and output table device memory
   * @return Table of materialized payload columns and metadata
   */
  [[nodiscard]] table_with_metadata materialize_payload_columns(
    std::span<size_type const> row_group_indices,
    std::span<cudf::device_span<uint8_t const> const> column_chunk_data,
    cudf::column_view const& row_mask,
    use_data_page_mask mask_data_pages,
    parquet_reader_options const& options,
    cuda::stream_ref stream,
    cudf::memory_resources mr);

  /**
   * @brief Get byte ranges of column chunks of all (or selected) columns
   *
   * @param row_group_indices Input row groups indices
   * @param options Parquet reader options
   * @return Vector of byte ranges to column chunks of all (or selected) columns
   */
  [[nodiscard]] std::vector<byte_range_info> all_column_chunks_byte_ranges(
    std::span<size_type const> row_group_indices, parquet_reader_options const& options);

  /**
   * @brief Materializes all (or selected) columns and returns the final output table
   *
   * @param row_group_indices Input row groups indices
   * @param column_chunk_data Device spans of column chunk data of all columns
   * @param options Parquet reader options
   * @param stream CUDA stream used for device memory operations and kernel launches
   * @param mr Memory resources used to allocate temporary and output table device memory
   * @return Table of all materialized columns and metadata
   */
  [[nodiscard]] table_with_metadata materialize_all_columns(
    std::span<size_type const> row_group_indices,
    std::span<cudf::device_span<uint8_t const> const> column_chunk_data,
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
   * @param row_group_indices Input row groups indices
   * @param row_mask Boolean column indicating surviving rows
   * @param mask_data_pages Whether to build and use a data page mask using the row mask
   * @param column_chunk_data Device spans of column chunk data of filter columns
   * @param options Parquet reader options
   * @param mr Memory resources used to allocate temporary and output table chunk device memory
   * @param stream CUDA stream used for device memory operations and kernel launches
   */
  void setup_chunking_for_filter_columns(
    std::size_t chunk_read_limit,
    std::size_t pass_read_limit,
    std::span<size_type const> row_group_indices,
    cudf::column_view const& row_mask,
    use_data_page_mask mask_data_pages,
    std::span<cudf::device_span<uint8_t const> const> column_chunk_data,
    parquet_reader_options const& options,
    cuda::stream_ref stream,
    cudf::memory_resources mr);

  /**
   * @brief Materializes a chunk of filter columns and updates the corresponding range of input row
   * mask to only the rows that exist in the output table
   *
   * @param[in,out] row_mask Mutable boolean column indicating surviving rows from page pruning
   * (null or false rows are pruned)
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
   * @param row_group_indices Input row groups indices
   * @param row_mask Boolean column indicating which rows need to be read
   * @param mask_data_pages Whether to build and use a data page mask using the row mask
   * @param column_chunk_data Device spans of column chunk data of payload columns
   * @param options Parquet reader options
   * @param stream CUDA stream used for device memory operations and kernel launches
   * @param mr Memory resources used to allocate temporary and output table chunk device memory
   */
  void setup_chunking_for_payload_columns(
    std::size_t chunk_read_limit,
    std::size_t pass_read_limit,
    std::span<size_type const> row_group_indices,
    cudf::column_view const& row_mask,
    use_data_page_mask mask_data_pages,
    std::span<cudf::device_span<uint8_t const> const> column_chunk_data,
    parquet_reader_options const& options,
    cuda::stream_ref stream,
    cudf::memory_resources mr);

  /**
   * @brief Setup chunking information for payload columns and preprocess the input data pages
   *
   * Input page data spans (including empty ones) must be in the same order as the byte ranges
   * from `payload_pages_byte_ranges`. The data page mask is inferred from the empty spans.
   * Table chunks are read with `materialize_payload_columns_chunk`.
   *
   * @param chunk_read_limit Limit on total number of bytes to be returned per table chunk. `0` if
   * there is no limit
   * @param pass_read_limit Limit on the memory used for reading and decompressing data. `0` if
   * there is no limit
   * @param row_group_indices Input row groups indices
   * @param row_mask Boolean column indicating which rows need to be read
   * @param page_data Device spans of page data of payload columns
   * @param options Parquet reader options
   * @param stream CUDA stream used for device memory operations and kernel launches
   * @param mr Memory resources used for temporary allocations and the output table chunks
   */
  void setup_chunking_for_payload_pages(std::size_t chunk_read_limit,
                                        std::size_t pass_read_limit,
                                        std::span<size_type const> row_group_indices,
                                        cudf::column_view const& row_mask,
                                        std::span<cudf::device_span<uint8_t const> const> page_data,
                                        parquet_reader_options const& options,
                                        cuda::stream_ref stream,
                                        cudf::memory_resources mr);

  /**
   * @brief Materializes a chunk of payload columns and applies the corresponding range of input row
   * mask to the output table chunk
   *
   * @param row_mask Boolean column indicating which rows need to be read
   *
   * @return Table chunk of materialized filter columns and metadata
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
   * @param row_group_indices Input row groups indices
   * @param column_chunk_data Device spans of column chunk data of all columns
   * @param options Parquet reader options
   * @param stream CUDA stream used for device memory operations and kernel launches
   * @param mr Memory resources used to allocate temporary and output table chunk device memory
   */
  void setup_chunking_for_all_columns(
    std::size_t chunk_read_limit,
    std::size_t pass_read_limit,
    std::span<size_type const> row_group_indices,
    std::span<cudf::device_span<uint8_t const> const> column_chunk_data,
    parquet_reader_options const& options,
    cuda::stream_ref stream,
    cudf::memory_resources mr);

  /**
   * @brief Materializes all (or selected) columns and returns the final output table
   *
   * @return Table of materialized all (or selected) columns and metadata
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
   * @param row_group_indices Input row group indices
   * @param pass_read_limit Memory limit to read and decompress pass column chunks, `0` if there is
   * no limit
   * @param options Parquet reader options
   * @return Vectors of row group indices, one per pass
   */
  [[nodiscard]] std::vector<std::vector<cudf::size_type>> construct_row_group_passes(
    read_columns_mode columns_mode,
    std::span<cudf::size_type const> row_group_indices,
    std::size_t pass_read_limit,
    parquet_reader_options const& options);

  /**
   * @brief Check if there is any parquet data left to read for the current setup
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
