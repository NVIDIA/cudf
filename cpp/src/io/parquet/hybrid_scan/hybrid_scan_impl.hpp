/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file hybrid_scan_impl.hpp
 * @brief cuDF-IO experimental Parquet reader class implementation header
 */

#pragma once

#include "hybrid_scan_helpers.hpp"
#include "io/parquet/parquet_gpu.hpp"
#include "io/parquet/reader_impl.hpp"

#include <cudf/io/detail/utils.hpp>
#include <cudf/io/experimental/hybrid_scan.hpp>
#include <cudf/io/types.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cuda/stream>
#include <thrust/host_vector.h>

#include <memory>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace cudf::io::parquet::hybrid_scan::detail {

using cudf::io::parquet::experimental::read_columns_mode;
using cudf::io::parquet::experimental::use_data_page_mask;

using cudf::io::parquet::detail::ColumnChunkDesc;
using cudf::io::parquet::detail::PageInfo;
using text::byte_range_info;

/**
 * @brief Row mask column view type for the columns selection `mode`
 *
 * Materializing filter columns updates the row mask in place so it requires a mutable view. Other
 * columns selections only read the row mask so they take an immutable view.
 *
 * @tparam mode Columns selection
 */
template <read_columns_mode mode>
using row_mask_view_t = std::conditional_t<mode == read_columns_mode::FILTER_COLUMNS,
                                           cudf::mutable_column_view,
                                           cudf::column_view>;

/**
 * @brief Implementation of the experimental Parquet reader optimized for Hybrid Scan operation
 */
class hybrid_scan_reader_impl : public parquet::detail::reader_impl {
 public:
  /**
   * @brief Constructor for the experimental parquet reader implementation
   *
   * @param footer_bytes Span of parquet file footer byte spans, one per source
   * @param options Parquet reader options
   */
  explicit hybrid_scan_reader_impl(std::span<std::span<uint8_t const> const> footer_bytes,
                                   parquet_reader_options const& options);

  /**
   * @brief Constructor for the experimental parquet reader implementation
   *
   * @param parquet_metadatas Span of pre-populated Parquet file metadata, one per source
   * @param options Parquet reader options
   */
  explicit hybrid_scan_reader_impl(std::span<FileMetaData const> parquet_metadatas,
                                   parquet_reader_options const& options);

  /**
   * @brief Constructor that takes ownership of pre-populated Parquet file metadata
   *
   * @param parquet_metadatas Pre-populated Parquet file metadata, one per source
   * @param options Parquet reader options
   */
  explicit hybrid_scan_reader_impl(std::vector<FileMetaData>&& parquet_metadatas,
                                   parquet_reader_options const& options);

  /**
   * @brief Constructor that takes shared ownership of pre-parsed Parquet metadata
   *
   * @param metadata Shared, pre-parsed Parquet file metadata. Must not be null.
   */
  explicit hybrid_scan_reader_impl(std::shared_ptr<aggregate_reader_metadata> metadata);

  /**
   * @copydoc cudf::io::parquet::experimental::hybrid_scan_multifile::parquet_metadatas
   */
  [[nodiscard]] std::vector<std::shared_ptr<FileMetaData const>> parquet_metadatas() const;

  /**
   * @copydoc cudf::io::parquet::experimental::hybrid_scan_multifile::page_index_byte_ranges
   */
  [[nodiscard]] std::vector<byte_range_info> page_index_byte_ranges() const;

  /**
   * @copydoc cudf::io::parquet::experimental::hybrid_scan_multifile::setup_page_indexes
   */
  void setup_page_indexes(std::span<std::span<uint8_t const> const> page_index_bytes) const;

  /**
   * @copydoc cudf::io::parquet::experimental::hybrid_scan_multifile::all_row_groups
   */
  [[nodiscard]] std::vector<std::vector<size_type>> all_row_groups(
    parquet_reader_options const& options) const;

  /**
   * @copydoc cudf::io::parquet::experimental::hybrid_scan_multifile::total_rows_in_row_groups
   */
  [[nodiscard]] std::size_t total_rows_in_row_groups(
    std::span<std::vector<size_type> const> row_group_indices) const;

  /**
   * @copydoc cudf::io::parquet::experimental::hybrid_scan_reader::reset_column_selection
   */
  void reset_column_selection();

  /**
   * @copydoc
   * cudf::io::parquet::experimental::hybrid_scan_multifile::filter_row_groups_with_byte_range
   */
  [[nodiscard]] std::vector<std::vector<cudf::size_type>> filter_row_groups_with_byte_range(
    std::span<std::vector<size_type> const> row_group_indices,
    parquet_reader_options const& options) const;

  /**
   * @copydoc cudf::io::parquet::experimental::hybrid_scan_multifile::filter_row_groups_with_stats
   */
  [[nodiscard]] std::vector<std::vector<size_type>> filter_row_groups_with_stats(
    std::span<std::vector<size_type> const> row_group_indices,
    parquet_reader_options const& options,
    cuda::stream_ref stream,
    cudf::memory_resources mr);

  /**
   * @copydoc cudf::io::parquet::experimental::hybrid_scan_multifile::bloom_filters_byte_ranges
   */
  [[nodiscard]] std::pair<std::vector<byte_range_info>, std::vector<size_type>>
  bloom_filters_byte_ranges(std::span<std::vector<size_type> const> row_group_indices,
                            parquet_reader_options const& options);

  /**
   * @copydoc cudf::io::parquet::experimental::hybrid_scan_multifile::dictionary_pages_byte_ranges
   *
   * @param include_unbounded Whether to also return an upper-bound range for a column chunk whose
   *        footer has neither a `dictionary_page_offset` nor an offset index
   */
  [[nodiscard]] std::pair<std::vector<dictionary_byte_range>, std::vector<cudf::size_type>>
  dictionary_pages_byte_ranges(std::span<std::vector<size_type> const> row_group_indices,
                               parquet_reader_options const& options,
                               bool include_unbounded = false);

  /**
   * @copydoc
   * cudf::io::parquet::experimental::hybrid_scan_reader::filter_row_groups_with_dictionary_pages
   */
  [[nodiscard]] std::vector<std::vector<size_type>> filter_row_groups_with_dictionary_pages(
    std::span<cudf::device_span<uint8_t const> const> dictionary_page_data,
    std::span<std::vector<size_type> const> row_group_indices,
    parquet_reader_options const& options,
    cuda::stream_ref stream,
    cudf::memory_resources mr);

  /**
   * @copydoc
   * cudf::io::parquet::experimental::hybrid_scan_reader::filter_row_groups_with_bloom_filters
   */
  [[nodiscard]] std::vector<std::vector<size_type>> filter_row_groups_with_bloom_filters(
    std::span<cudf::device_span<uint8_t const> const> bloom_filter_data,
    std::span<std::vector<size_type> const> row_group_indices,
    parquet_reader_options const& options,
    cuda::stream_ref stream,
    cudf::memory_resources mr);

  /**
   * @copydoc cudf::io::parquet::experimental::hybrid_scan_multifile::build_all_true_row_mask
   */
  [[nodiscard]] std::unique_ptr<cudf::column> build_all_true_row_mask(
    std::span<std::vector<size_type> const> row_group_indices,
    cuda::stream_ref stream,
    cudf::memory_resources mr);

  /**
   * @copydoc
   * cudf::io::parquet::experimental::hybrid_scan_multifile::build_row_mask_with_page_index_stats
   */
  [[nodiscard]] std::unique_ptr<cudf::column> build_row_mask_with_page_index_stats(
    std::span<std::vector<size_type> const> row_group_indices,
    parquet_reader_options const& options,
    cuda::stream_ref stream,
    cudf::memory_resources mr);

  /**
   * @brief Fetches byte ranges of column chunks of the columns to read
   *
   * @tparam mode Columns to read
   * @param row_group_indices Input row groups indices
   * @param options Parquet reader options
   * @return Pair of a vector of byte ranges to column chunks and a vector of their corresponding
   *         input source file indices
   */
  template <read_columns_mode mode>
  [[nodiscard]] std::pair<std::vector<byte_range_info>, std::vector<cudf::size_type>>
  column_chunks_byte_ranges(std::span<std::vector<size_type> const> row_group_indices,
                            parquet_reader_options const& options);

  /**
   * @copydoc cudf::io::parquet::experimental::hybrid_scan_multifile::payload_pages_byte_ranges
   */
  [[nodiscard]] std::pair<std::vector<byte_range_info>, std::vector<cudf::size_type>>
  sparse_payload_pages_byte_ranges(std::span<std::vector<size_type> const> row_group_indices,
                                   cudf::column_view const& row_mask,
                                   parquet_reader_options const& options,
                                   cuda::stream_ref stream,
                                   cudf::memory_resources mr);

  /**
   * @brief Materializes the specified columns
   *
   * @tparam mode Columns to materialize
   * @param row_group_indices Input row groups indices
   * @param column_chunk_data Device spans of column chunk data
   * @param row_mask Boolean column indicating surviving rows. Ignored for `ALL_COLUMNS`
   * @param mask_data_pages Whether to build and use a data page mask using the row mask.
   *        Ignored for `ALL_COLUMNS`
   * @param options Parquet reader options
   * @param stream CUDA stream used for device memory operations and kernel launches
   * @param mr Memory resources used to allocate temporary and returned table device memory
   * @return Table of materialized columns and metadata
   */
  template <read_columns_mode mode>
  [[nodiscard]] table_with_metadata materialize_table(
    std::span<std::vector<size_type> const> row_group_indices,
    std::span<cudf::device_span<uint8_t const> const> column_chunk_data,
    row_mask_view_t<mode> const& row_mask,
    use_data_page_mask mask_data_pages,
    parquet_reader_options const& options,
    cuda::stream_ref stream,
    cudf::memory_resources mr);

  /**
   * @brief Sets up chunked reading of the specified columns
   *
   * @tparam mode Columns to materialize
   * @param chunk_read_limit Limit on total number of bytes to be returned per read
   * @param pass_read_limit Limit on memory usage for decompressing and decoding data
   * @param row_group_indices Input row groups indices
   * @param column_chunk_data Device spans of column chunk data
   * @param row_mask Boolean column indicating surviving rows. Ignored for `ALL_COLUMNS`
   * @param mask_data_pages Whether to build and use a data page mask using the row mask.
   *        Ignored for `ALL_COLUMNS`
   * @param options Parquet reader options
   * @param stream CUDA stream used for device memory operations and kernel launches
   * @param mr Memory resources used to allocate temporary and returned table device memory
   */
  template <read_columns_mode mode>
  void setup_chunked_table_materialization(
    std::size_t chunk_read_limit,
    std::size_t pass_read_limit,
    std::span<std::vector<size_type> const> row_group_indices,
    std::span<cudf::device_span<uint8_t const> const> column_chunk_data,
    cudf::column_view const& row_mask,
    use_data_page_mask mask_data_pages,
    parquet_reader_options const& options,
    cuda::stream_ref stream,
    cudf::memory_resources mr);

  /**
   * @copydoc
   * cudf::io::parquet::experimental::hybrid_scan_multifile::setup_chunking_for_payload_pages
   */
  void setup_chunked_sparse_payload_materialization(
    std::size_t chunk_read_limit,
    std::size_t pass_read_limit,
    std::span<std::vector<size_type> const> row_group_indices,
    std::span<cudf::device_span<uint8_t const> const> page_data,
    cudf::column_view const& row_mask,
    parquet_reader_options const& options,
    cuda::stream_ref stream,
    cudf::memory_resources mr);

  /**
   * @brief Partition per-source row groups into read passes for the specified column selection
   *
   * @param columns_mode Columns selection to use for pass memory estimation
   * @param row_group_indices Span of vectors of input row group indices, one per source
   * @param total_row_groups Total number of row groups across all sources
   * @param pass_read_limit Memory limit to read and decompress pass column chunks
   * @param options Parquet reader options
   * @return A pair of per-pass row group indices and source index map. Source indices map is empty
   * for single source input
   */
  [[nodiscard]] std::pair<std::vector<std::vector<cudf::size_type>>, std::vector<cudf::size_type>>
  construct_row_group_passes(read_columns_mode columns_mode,
                             std::span<std::vector<size_type> const> row_group_indices,
                             std::size_t total_row_groups,
                             std::size_t pass_read_limit,
                             parquet_reader_options const& options);

  /**
   * @copydoc cudf::io::parquet::experimental::hybrid_scan_multifile::has_next_table_chunk
   */
  [[nodiscard]] bool has_next_table_chunk();

  /**
   * @brief Materializes the next table chunk
   *
   * @tparam mode Columns to materialize, as set up for chunking
   * @param row_mask Boolean column indicating surviving rows. Ignored for `ALL_COLUMNS`
   * @return Table chunk of materialized columns and metadata
   */
  template <read_columns_mode mode>
  [[nodiscard]] table_with_metadata materialize_table_chunk(row_mask_view_t<mode> const& row_mask);

  /**
   * @brief Recomputes the null count of the row mask after materializing filter columns
   *
   * @param row_mask Row mask column updated in place while materializing filter columns
   */
  void update_row_mask_null_count(cudf::mutable_column_view& row_mask) const;

 private:
  /**
   * @brief Populate the reader's `_options` config (and related members) from the user options.
   *
   * @param options Reader options
   */
  void initialize_reader_config(parquet_reader_options const& options);

  /**
   * @brief Initialize the necessary options related internal variables for use later on
   *
   * @param options Reader options
   * @param num_sources Number of input sources
   * @param stream CUDA stream used for device memory operations and kernel launches
   * @param mr Memory resources used to allocate temporary and returned column device memory
   */
  void initialize_options(parquet_reader_options const& options,
                          std::size_t num_sources,
                          cuda::stream_ref stream,
                          cudf::memory_resources mr);

  /**
   * @brief Normalize input filter such that all column names are converted to index references and
   * logical negations are pushed down to the leaves.
   *
   * @param options Reader options
   * @return Filter expression normalizer
   */
  [[nodiscard]] parquet_filter_normalizer build_normalized_expression(
    parquet_reader_options const& options);

  /**
   * @brief Set the page mask for the pass pages
   *
   * @param data_page_mask Input data page mask for the current pass
   */
  void set_pass_page_mask(std::span<bool const> data_page_mask);

  /**
   * @brief Set the page mask using sparse (page-level) data spans for the current pass
   *
   * @param page_data Span of device spans of sparse page data
   */
  void set_sparse_pass_page_mask(std::span<cudf::device_span<uint8_t const> const> page_data);

  /**
   * @brief Compute a data page mask from the decoded page headers.
   *
   * @param row_mask Boolean column indicating which rows need to be read
   */
  [[nodiscard]] thrust::host_vector<bool> compute_data_page_mask_with_page_headers(
    cudf::column_view const& row_mask);

  /**
   * @brief Mark output buffers nullable when page pruning synthesizes null rows
   */
  void mark_buffers_nullable_for_pruned_pages();

  /**
   * @brief Reset the output buffers and their template from the original selected-columns schema
   */
  void reset_output_buffers();

  /**
   * @brief Select the columns to be read based on the read mode
   *
   * @param columns_mode Columns to select
   * @param options Reader options
   */
  void select_columns(read_columns_mode columns_mode, parquet_reader_options const& options);

  /**
   * @brief Sets which output buffers of the read mode should be output as DICTIONARY32 columns.
   */
  void initialize_output_dict_column_indices(read_columns_mode columns_mode,
                                             parquet_reader_options const& options);

  /**
   * @brief Returns the names of the top-level columns in the file schema.
   */
  [[nodiscard]] std::vector<std::string> top_level_column_names() const;

  /**
   * @brief Get the byte ranges for the input column chunks
   *
   * @param row_group_indices The row groups indices to read
   * @return A pair of vectors containing the byte ranges and the source indices
   */
  [[nodiscard]] std::pair<std::vector<byte_range_info>, std::vector<cudf::size_type>>
  get_input_column_chunk_byte_ranges(
    std::span<std::vector<size_type> const> row_group_indices) const;

  /**
   * @brief Helper to prepare a normalized filter expression and output column data types
   *
   * @param options Parquet reader options
   * @return A pair of filter expression normalizer and output column data types
   */
  std::pair<parquet_filter_normalizer, std::vector<cudf::data_type>>
  prepare_filter_and_output_types(parquet_reader_options const& options);

  /**
   * @brief Validates inputs and sets up the reader to materialize columns
   *
   * Sets up an empty read if all rows are pruned
   *
   * @param mode Read mode indicating if the table is read all at once or chunk by chunk
   * @param columns_mode Columns to materialize
   * @param chunk_read_limit Limit on total number of bytes to be returned per read
   * @param pass_read_limit Limit on memory usage for decompressing and decoding data
   * @param row_group_indices Input row groups indices
   * @param column_chunk_data Device spans of column chunk or page data
   * @param row_mask Boolean column indicating surviving rows. Ignored for `ALL_COLUMNS`
   * @param mask_data_pages Whether to build and use a data page mask using the row mask.
   *        Ignored for `ALL_COLUMNS` and sparse page I/O
   * @param sparse_page_io Boolean indicating if page-level (sparse) I/O is enabled
   * @param options Parquet reader options
   * @param stream CUDA stream used for device memory operations and kernel launches
   * @param mr Memory resources used to allocate temporary and output column device memory
   */
  void prepare_materialization(read_mode mode,
                               read_columns_mode columns_mode,
                               std::size_t chunk_read_limit,
                               std::size_t pass_read_limit,
                               std::span<std::vector<size_type> const> row_group_indices,
                               std::span<cudf::device_span<uint8_t const> const> column_chunk_data,
                               cudf::column_view const& row_mask,
                               use_data_page_mask mask_data_pages,
                               bool sparse_page_io,
                               parquet_reader_options const& options,
                               cuda::stream_ref stream,
                               cudf::memory_resources mr);

  /**
   * @brief Perform the necessary data preprocessing for parsing file later on
   *
   * Only ever called once for filter and payload columns. This function prepares the input row
   * groups and computes the schedule of top level passes (see `pass_intermediate_data`) and the
   * schedule of subpasses (see `subpass_intermediate_data`).
   *
   * @param mode Value indicating if the data sources are read all at once or chunk by chunk
   * @param row_group_indices Row group indices to read
   * @param column_chunk_data Device spans containing column chunk data, or page data when sparse
   *        page I/O is enabled
   * @param row_mask Optional boolean column indicating surviving rows. `std::nullopt` indicates all
   * rows are surviving
   */
  void prepare_data(read_mode mode,
                    std::span<std::vector<size_type> const> row_group_indices,
                    std::span<cudf::device_span<uint8_t const> const> column_chunk_data,
                    std::optional<cudf::column_view> row_mask);

  /**row_mask
   * @brief Create descriptors for filter column chunks and decode dictionary page headers
   *
   * @param row_group_indices The row groups to read
   * @param dictionary_page_data Device buffers containing dictionary page data
   * @param dictionary_col_schemas Schema indices of output columns with (in)equality predicate
   * @param options Parquet reader options
   * @param stream CUDA stream
   * @param mr Memory resources used for temporary allocations
   *
   * @return A tuple of a boolean indicating if any of the chunks have compressed data, a host
   * device vector of column chunk descriptors, and a host device vector of decoded dictionary page
   * headers
   */
  std::tuple<bool,
             cudf::detail::hostdevice_vector<ColumnChunkDesc>,
             cudf::detail::hostdevice_vector<PageInfo>>
  prepare_dictionaries(std::span<std::vector<size_type> const> row_group_indices,
                       std::span<cudf::device_span<uint8_t const> const> dictionary_page_data,
                       std::span<int const> dictionary_col_schemas,
                       parquet_reader_options const& options,
                       cuda::stream_ref stream,
                       cudf::memory_resources mr);

  /**
   * @brief Prepares the select input row groups and associated chunk information
   *
   * @param mode Value indicating if the data sources are read all at once or chunk by chunk
   * @param row_group_indices Row group indices to read
   */
  void prepare_row_groups(read_mode mode,
                          std::span<std::vector<size_type> const> row_group_indices);

  /**
   * @brief Ratchet the pass/subpass/chunk process forward.
   *
   * @param mode Value indicating if the data sources are read all at once or chunk by chunk
   * @param column_chunk_data Device spans containing column chunk data, or page data when sparse
   *        page I/O is enabled
   * @param data_page_mask Input data page mask for the current pass
   * @param row_mask Optional boolean column indicating surviving rows. `std::nullopt` indicates all
   * rows are surviving
   */
  void handle_chunking(read_mode mode,
                       std::span<cudf::device_span<uint8_t const> const> column_chunk_data,
                       host_span<bool const> data_page_mask,
                       std::optional<cudf::column_view> row_mask);

  /**
   * @brief Setup step for the next input read pass.
   *
   * A 'pass' is defined as a subset of row groups read out of the globally
   * requested set of all row groups.
   *
   * @param column_chunk_data Device spans containing column chunk data, or page data when sparse
   *        page I/O is enabled
   * @param data_page_mask Input data page mask for the current pass
   * @param row_mask Optional boolean column indicating surviving rows. `std::nullopt` indicates all
   * rows are surviving
   */
  void setup_next_pass(std::span<cudf::device_span<uint8_t const> const> column_chunk_data,
                       std::span<bool const> data_page_mask,
                       std::optional<cudf::column_view> row_mask);

  /**
   * @brief Setup pointers to columns chunks to be processed for this pass.
   *
   * Does not decompress the chunk data.
   *
   * @param column_chunk_data Device spans of buffers containing column chunk data
   * @return boolean indicating if compressed chunks were found
   */
  bool setup_column_chunks(std::span<cudf::device_span<uint8_t const> const> column_chunk_data);

  /**
   * @brief Setup compressed column chunks data and decode page headers for the current pass.
   *
   * @param column_chunk_data Device spans of buffers containing column chunk data
   */
  void setup_compressed_data(std::span<cudf::device_span<uint8_t const> const> column_chunk_data);

  /**
   * @brief Setup sparse (page-level) data and decode page headers for the current pass.
   *
   * @param page_data Span of device spans of sparse page data
   */
  void setup_sparse_compressed_data(std::span<cudf::device_span<uint8_t const> const> page_data);

  /**
   * @brief Reset the internal state of the reader.
   */
  void reset_internal_state();

  /**
   * @brief Finalize the output table by adding empty columns for the non-selected columns in
   * schema.
   *
   * @tparam RowMaskView View type of the row mask column
   *
   * @param[in] columns_mode Columns to materialize
   * @param[in,out] out_metadata The output table metadata
   * @param[in,out] out_columns The columns for building the output table
   * @param[in,out] row_mask Boolean column indicating which rows need to be read after page-pruning
   *                         for filter columns, or after materialize step for payload columns
   * @param[in] mr Memory resources for the columns before the row mask is applied
   * @return The output table along with columns' metadata
   */
  template <typename RowMaskView>
  table_with_metadata finalize_output(read_columns_mode columns_mode,
                                      table_metadata& out_metadata,
                                      std::vector<std::unique_ptr<column>>& out_columns,
                                      RowMaskView row_mask,
                                      cudf::memory_resources mr);

  /**
   * @brief Read a chunk of data and return an output table.
   *
   * This function is called internally and expects all preprocessing steps have already been done.
   *
   * @tparam RowMaskView View type of the row mask column
   * @param mode Value indicating if the data sources are read all at once or chunk by chunk
   * @param[in] columns_mode Columns to materialize
   * @param[in,out] row_mask Boolean column indicating which rows need to be read after page-pruning
   *                         for filter columns, or after materialize step for payload columns
   * @return The output table along with columns' metadata
   */
  template <typename RowMaskView>
  table_with_metadata read_chunk_internal(read_mode mode,
                                          read_columns_mode columns_mode,
                                          RowMaskView row_mask);

  /**
   * @brief Check if all rows are pruned (all null or false)
   *
   * @param row_mask Input row mask column
   * @param stream CUDA stream used for device memory operations and kernel launches
   * @return True if all rows are pruned
   */
  [[nodiscard]] bool are_all_rows_pruned(cudf::column_view const& row_mask,
                                         cuda::stream_ref stream) const;

  /**
   * @brief Updates the output row mask such that out_row_mask[i + out_row_mask_offset] = true if
   * and only if both in_row_mask[i] and out_row_mask[i + out_row_mask_offset] are valid and true
   *
   * Updates the output row mask to reflect the final valid and surviving rows from the input row
   * mask. This is inline with the masking behavior of cudf::apply_retention_mask.
   *
   * @param in_row_mask Input row mask column
   * @param out_row_mask Output row mask column
   * @param out_row_mask_offset Offset into the output row mask column
   * @param stream CUDA stream
   */
  void update_row_mask(cudf::column_view const& in_row_mask,
                       cudf::mutable_column_view& out_row_mask,
                       cudf::size_type out_row_mask_offset,
                       cuda::stream_ref stream);

  /**
   * @brief Check if this is the first output chunk
   *
   * @return True if this is the first output chunk
   */
  [[nodiscard]] bool is_first_output_chunk() const
  {
    return _file_itm_data._output_chunk_count == 0 and not _output_chunk_produced;
  }

  aggregate_reader_metadata* _extended_metadata;

  std::optional<std::vector<std::string>> _filter_columns_names;

  std::vector<cudf::io::detail::inline_column_buffer> _original_output_buffers_template;

  cudf::size_type _row_mask_offset{0};
  bool _output_chunk_produced{false};

  // Currently selected columns, if any
  std::optional<read_columns_mode> _selected_columns_mode;
};

}  // namespace cudf::io::parquet::hybrid_scan::detail
