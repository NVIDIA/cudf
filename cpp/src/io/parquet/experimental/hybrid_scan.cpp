/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../compact_protocol_reader.hpp"
#include "io/parquet/hybrid_scan/hybrid_scan_helpers.hpp"
#include "io/parquet/hybrid_scan/hybrid_scan_impl.hpp"
#include "io/parquet/reader_impl_helpers.hpp"

#include <cudf/detail/nvtx/ranges.hpp>
#include <cudf/io/experimental/hybrid_scan.hpp>
#include <cudf/utilities/error.hpp>

#include <thrust/host_vector.h>

#include <algorithm>
#include <cstddef>
#include <exception>
#include <iterator>
#include <memory>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace cudf::io::parquet::experimental {

std::optional<int64_t> dictionary_page_length(std::span<uint8_t const> page_bytes)
{
  auto header = PageHeader{};
  auto reader = parquet::detail::CompactProtocolReader{page_bytes.data(), page_bytes.size()};

  // Nothing says these bytes are a page header at all, so a parse that gives up on them means there
  // is no dictionary page here rather than that the file is corrupt.
  try {
    reader.read(&header);
  } catch (std::exception const&) {
    return std::nullopt;
  }
  // A header cut off by the end of what was read does not throw, it only sets the overread flag.
  if (reader.overread()) { return std::nullopt; }

  // A chunk that claims dictionary encoding may have been written without a dictionary page, in
  // which case these bytes are the chunk's first data page.
  if (header.type != PageType::DICTIONARY_PAGE or header.compressed_page_size <= 0) {
    return std::nullopt;
  }

  // A page longer than what was read cannot be pruned with.
  auto const page_length = static_cast<int64_t>(reader.bytecount()) + header.compressed_page_size;
  if (std::cmp_greater(page_length, page_bytes.size())) { return std::nullopt; }

  return page_length;
}

hybrid_scan_metadata::hybrid_scan_metadata(
  std::vector<std::shared_ptr<parquet::detail::metadata>>&& sources)
  : _sources{std::move(sources)}
{
}

hybrid_scan_metadata::hybrid_scan_metadata(std::span<uint8_t const> footer_bytes)
  : hybrid_scan_metadata{std::span<std::span<uint8_t const> const>{&footer_bytes, 1}}
{
}

hybrid_scan_metadata::hybrid_scan_metadata(std::span<std::span<uint8_t const> const> footer_bytes)
  : hybrid_scan_metadata{
      parquet::detail::parallel_construct_metadatas(footer_bytes, [](auto const& bytes) {
        return std::make_shared<parquet::detail::metadata>(
          FileMetaData{hybrid_scan::detail::metadata{bytes}});
      })}
{
}

hybrid_scan_metadata::hybrid_scan_metadata(FileMetaData&& parquet_metadata)
  : hybrid_scan_metadata{std::vector<std::shared_ptr<parquet::detail::metadata>>{
      std::make_shared<parquet::detail::metadata>(std::move(parquet_metadata))}}
{
}

hybrid_scan_metadata::hybrid_scan_metadata(std::vector<FileMetaData>&& parquet_metadatas)
  : hybrid_scan_metadata{[&] {
      std::vector<std::shared_ptr<parquet::detail::metadata>> sources;
      sources.reserve(parquet_metadatas.size());
      std::ranges::transform(parquet_metadatas, std::back_inserter(sources), [](auto& metadata) {
        return std::make_shared<parquet::detail::metadata>(std::move(metadata));
      });
      return sources;
    }()}
{
}

hybrid_scan_metadata::hybrid_scan_metadata(std::span<hybrid_scan_metadata const> metadatas)
  : hybrid_scan_metadata{[&] {
      auto all_sources =
        metadatas | std::views::transform(&hybrid_scan_metadata::_sources) | std::views::join;
      return std::vector<std::shared_ptr<parquet::detail::metadata>>(all_sources.begin(),
                                                                     all_sources.end());
    }()}
{
}

std::size_t hybrid_scan_metadata::num_sources() const { return _sources.size(); }

std::shared_ptr<FileMetaData const> hybrid_scan_metadata::parquet_metadata(
  std::size_t source_index) const
{
  CUDF_EXPECTS(source_index < _sources.size(), "Invalid source index", std::out_of_range);
  return _sources[source_index];
}

std::vector<std::shared_ptr<FileMetaData const>> hybrid_scan_metadata::parquet_metadatas() const
{
  return {_sources.begin(), _sources.end()};
}

std::vector<byte_range_info> hybrid_scan_metadata::page_index_byte_ranges() const
{
  std::vector<byte_range_info> byte_ranges;
  byte_ranges.reserve(_sources.size());
  std::ranges::transform(_sources, std::back_inserter(byte_ranges), [](auto const& source) {
    return source->page_index_byte_range();
  });
  return byte_ranges;
}

void hybrid_scan_metadata::setup_page_indexes(
  std::span<std::span<uint8_t const> const> page_index_bytes) const
{
  CUDF_FUNC_RANGE();
  hybrid_scan::detail::setup_page_indexes(_sources, page_index_bytes);
}

hybrid_scan_metadata hybrid_scan_metadata::slice(std::size_t begin, std::size_t end) const
{
  CUDF_EXPECTS(begin <= end and end <= _sources.size(), "Invalid source range", std::out_of_range);
  return hybrid_scan_metadata{std::vector<std::shared_ptr<parquet::detail::metadata>>(
    _sources.begin() + begin, _sources.begin() + end)};
}

hybrid_scan_metadata hybrid_scan_metadata::select(std::span<std::size_t const> source_indices) const
{
  std::vector<std::shared_ptr<parquet::detail::metadata>> sources;
  sources.reserve(source_indices.size());
  std::ranges::transform(source_indices, std::back_inserter(sources), [&](auto source_index) {
    CUDF_EXPECTS(source_index < _sources.size(), "Invalid source index", std::out_of_range);
    return _sources[source_index];
  });
  return hybrid_scan_metadata{std::move(sources)};
}

hybrid_scan_reader::hybrid_scan_reader(std::span<uint8_t const> footer_bytes,
                                       parquet_reader_options const& options)
  : _impl{std::make_unique<hybrid_scan::detail::hybrid_scan_reader_impl>(
      std::vector<std::span<uint8_t const>>{footer_bytes}, options)}
{
}

hybrid_scan_reader::hybrid_scan_reader(FileMetaData const& parquet_metadata,
                                       parquet_reader_options const& options)
  : _impl{std::make_unique<hybrid_scan::detail::hybrid_scan_reader_impl>(
      std::vector<FileMetaData>{parquet_metadata}, options)}
{
}

hybrid_scan_reader::hybrid_scan_reader(FileMetaData&& parquet_metadata,
                                       parquet_reader_options const& options)
  : _impl{std::make_unique<hybrid_scan::detail::hybrid_scan_reader_impl>(
      // Move iterators avoid the copy an initializer list would make
      std::vector<FileMetaData>(std::make_move_iterator(&parquet_metadata),
                                std::make_move_iterator(&parquet_metadata + 1)),
      options)}
{
}

hybrid_scan_reader::hybrid_scan_reader(hybrid_scan_metadata metadata,
                                       parquet_reader_options const& options)
  : _impl{[&] {
      CUDF_EXPECTS(metadata.num_sources() == 1,
                   "Hybrid scan reader requires metadata of exactly one source",
                   std::invalid_argument);
      return std::make_unique<hybrid_scan::detail::hybrid_scan_reader_impl>(
        std::make_shared<hybrid_scan::detail::aggregate_reader_metadata>(
          std::move(metadata._sources),
          options.is_enabled_use_arrow_schema(),
          options.is_enabled_allow_mismatched_pq_schemas()));
    }()}
{
}

hybrid_scan_reader::~hybrid_scan_reader() = default;

[[nodiscard]] text::byte_range_info hybrid_scan_reader::page_index_byte_range() const
{
  return _impl->page_index_byte_ranges().front();
}

[[nodiscard]] std::shared_ptr<FileMetaData const> hybrid_scan_reader::parquet_metadata() const
{
  return _impl->parquet_metadatas().front();
}

void hybrid_scan_reader::setup_page_index(std::span<uint8_t const> page_index_bytes) const
{
  CUDF_FUNC_RANGE();
  return _impl->setup_page_indexes(std::vector<std::span<uint8_t const>>{page_index_bytes});
}

std::vector<cudf::size_type> hybrid_scan_reader::all_row_groups(
  parquet_reader_options const& options) const
{
  CUDF_EXPECTS(options.get_row_groups().size() <= 1,
               "Encountered invalid size of row group indices in parquet reader options");

  // If row groups are specified in parquet reader options, return them as is
  if (options.get_row_groups().size() == 1) { return options.get_row_groups().front(); }

  return _impl->all_row_groups(options).front();
}

std::size_t hybrid_scan_reader::total_rows_in_row_groups(
  std::span<size_type const> row_group_indices) const
{
  if (row_group_indices.empty()) { return 0; }

  auto const input_row_group_indices =
    std::vector<std::vector<size_type>>{{row_group_indices.begin(), row_group_indices.end()}};
  return _impl->total_rows_in_row_groups(input_row_group_indices);
}

void hybrid_scan_reader::reset_column_selection() { _impl->reset_column_selection(); }

std::vector<size_type> hybrid_scan_reader::filter_row_groups_with_byte_range(
  std::span<size_type const> row_group_indices, parquet_reader_options const& options) const
{
  CUDF_FUNC_RANGE();

  // Temporary vector with row group indices from the first source
  auto const input_row_group_indices =
    std::vector<std::vector<size_type>>{{row_group_indices.begin(), row_group_indices.end()}};

  return _impl->filter_row_groups_with_byte_range(input_row_group_indices, options).front();
}

std::vector<cudf::size_type> hybrid_scan_reader::filter_row_groups_with_stats(
  std::span<size_type const> row_group_indices,
  parquet_reader_options const& options,
  cuda::stream_ref stream,
  cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();

  // Temporary vector with row group indices from the first source
  auto const input_row_group_indices =
    std::vector<std::vector<size_type>>{{row_group_indices.begin(), row_group_indices.end()}};

  return _impl->filter_row_groups_with_stats(input_row_group_indices, options, stream, mr).front();
}

std::vector<text::byte_range_info> hybrid_scan_reader::bloom_filters_byte_ranges(
  std::span<size_type const> row_group_indices, parquet_reader_options const& options)
{
  CUDF_FUNC_RANGE();

  // Temporary vector with row group indices from the first source
  auto const input_row_group_indices =
    std::vector<std::vector<size_type>>{{row_group_indices.begin(), row_group_indices.end()}};

  return _impl->bloom_filters_byte_ranges(input_row_group_indices, options).first;
}

std::vector<text::byte_range_info> hybrid_scan_reader::dictionary_pages_byte_ranges(
  std::span<size_type const> row_group_indices, parquet_reader_options const& options)
{
  CUDF_FUNC_RANGE();

  // Temporary vector with row group indices from the first source
  auto const input_row_group_indices =
    std::vector<std::vector<size_type>>{{row_group_indices.begin(), row_group_indices.end()}};

  auto const ranges = _impl->dictionary_pages_byte_ranges(input_row_group_indices, options);
  std::vector<text::byte_range_info> byte_ranges;
  byte_ranges.reserve(ranges.first.size());
  std::ranges::transform(
    ranges.first, std::back_inserter(byte_ranges), &dictionary_byte_range::byte_range);
  return byte_ranges;
}

std::vector<dictionary_byte_range>
hybrid_scan_reader::dictionary_pages_byte_ranges_include_unbounded(
  std::span<size_type const> row_group_indices, parquet_reader_options const& options) const
{
  CUDF_FUNC_RANGE();

  // Temporary vector with row group indices from the first source
  auto const input_row_group_indices =
    std::vector<std::vector<size_type>>{{row_group_indices.begin(), row_group_indices.end()}};

  return _impl->dictionary_pages_byte_ranges(input_row_group_indices, options, true).first;
}

std::vector<cudf::size_type> hybrid_scan_reader::filter_row_groups_with_dictionary_pages(
  std::span<cudf::device_span<uint8_t const> const> dictionary_page_data,
  std::span<size_type const> row_group_indices,
  parquet_reader_options const& options,
  cuda::stream_ref stream,
  cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();

  // Temporary vector with row group indices from the first source
  auto const input_row_group_indices =
    std::vector<std::vector<size_type>>{{row_group_indices.begin(), row_group_indices.end()}};

  return _impl
    ->filter_row_groups_with_dictionary_pages(
      dictionary_page_data, input_row_group_indices, options, stream, mr)
    .front();
}

std::vector<cudf::size_type> hybrid_scan_reader::filter_row_groups_with_bloom_filters(
  std::span<cudf::device_span<uint8_t const> const> bloom_filter_data,
  std::span<size_type const> row_group_indices,
  parquet_reader_options const& options,
  cuda::stream_ref stream,
  cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();

  // Temporary vector with row group indices from the first source
  auto const input_row_group_indices =
    std::vector<std::vector<size_type>>{{row_group_indices.begin(), row_group_indices.end()}};

  return _impl
    ->filter_row_groups_with_bloom_filters(
      bloom_filter_data, input_row_group_indices, options, stream, mr)
    .front();
}

std::unique_ptr<cudf::column> hybrid_scan_reader::build_all_true_row_mask(
  std::span<size_type const> row_group_indices, cuda::stream_ref stream, cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();

  // Temporary vector with row group indices from the first source
  auto const input_row_group_indices =
    std::vector<std::vector<size_type>>{{row_group_indices.begin(), row_group_indices.end()}};

  return _impl->build_all_true_row_mask(input_row_group_indices, stream, mr);
}

std::unique_ptr<cudf::column> hybrid_scan_reader::build_row_mask_with_page_index_stats(
  std::span<size_type const> row_group_indices,
  parquet_reader_options const& options,
  cuda::stream_ref stream,
  cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();

  // Temporary vector with row group indices from the first source
  auto const input_row_group_indices =
    std::vector<std::vector<size_type>>{{row_group_indices.begin(), row_group_indices.end()}};

  return _impl->build_row_mask_with_page_index_stats(input_row_group_indices, options, stream, mr);
}

[[nodiscard]] std::vector<text::byte_range_info>
hybrid_scan_reader::filter_column_chunks_byte_ranges(std::span<size_type const> row_group_indices,
                                                     parquet_reader_options const& options)
{
  CUDF_FUNC_RANGE();

  // Temporary vector with row group indices from the first source
  auto const input_row_group_indices =
    std::vector<std::vector<size_type>>{{row_group_indices.begin(), row_group_indices.end()}};

  return _impl
    ->column_chunks_byte_ranges<read_columns_mode::FILTER_COLUMNS>(input_row_group_indices, options)
    .first;
}

table_with_metadata hybrid_scan_reader::materialize_filter_columns(
  std::span<size_type const> row_group_indices,
  std::span<cudf::device_span<uint8_t const> const> column_chunk_data,
  cudf::mutable_column_view& row_mask,
  use_data_page_mask mask_data_pages,
  parquet_reader_options const& options,
  cuda::stream_ref stream,
  cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();

  // Temporary vector with row group indices from the first source
  auto const input_row_group_indices =
    std::vector<std::vector<size_type>>{{row_group_indices.begin(), row_group_indices.end()}};

  auto output = _impl->materialize_table<read_columns_mode::FILTER_COLUMNS>(
    input_row_group_indices, column_chunk_data, row_mask, mask_data_pages, options, stream, mr);
  _impl->update_row_mask_null_count(row_mask);
  return output;
}

[[nodiscard]] std::vector<text::byte_range_info>
hybrid_scan_reader::payload_column_chunks_byte_ranges(std::span<size_type const> row_group_indices,
                                                      parquet_reader_options const& options)
{
  CUDF_FUNC_RANGE();

  auto const input_row_group_indices =
    std::vector<std::vector<size_type>>{{row_group_indices.begin(), row_group_indices.end()}};

  return _impl
    ->column_chunks_byte_ranges<read_columns_mode::PAYLOAD_COLUMNS>(input_row_group_indices,
                                                                    options)
    .first;
}

std::vector<byte_range_info> hybrid_scan_reader::payload_pages_byte_ranges(
  std::span<size_type const> row_group_indices,
  cudf::column_view const& row_mask,
  parquet_reader_options const& options,
  cuda::stream_ref stream,
  cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();

  // Temporary vector with row group indices from the first source
  auto const input_row_group_indices =
    std::vector<std::vector<size_type>>{{row_group_indices.begin(), row_group_indices.end()}};

  return _impl
    ->sparse_payload_pages_byte_ranges(input_row_group_indices, row_mask, options, stream, mr)
    .first;
}

table_with_metadata hybrid_scan_reader::materialize_payload_columns(
  std::span<size_type const> row_group_indices,
  std::span<cudf::device_span<uint8_t const> const> column_chunk_data,
  cudf::column_view const& row_mask,
  use_data_page_mask mask_data_pages,
  parquet_reader_options const& options,
  cuda::stream_ref stream,
  cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();

  // Temporary vector with row group indices from the first source
  auto const input_row_group_indices =
    std::vector<std::vector<size_type>>{{row_group_indices.begin(), row_group_indices.end()}};

  return _impl->materialize_table<read_columns_mode::PAYLOAD_COLUMNS>(
    input_row_group_indices, column_chunk_data, row_mask, mask_data_pages, options, stream, mr);
}

std::vector<byte_range_info> hybrid_scan_reader::all_column_chunks_byte_ranges(
  std::span<size_type const> row_group_indices, parquet_reader_options const& options)
{
  CUDF_FUNC_RANGE();

  auto const input_row_group_indices =
    std::vector<std::vector<size_type>>{{row_group_indices.begin(), row_group_indices.end()}};

  return _impl
    ->column_chunks_byte_ranges<read_columns_mode::ALL_COLUMNS>(input_row_group_indices, options)
    .first;
}

table_with_metadata hybrid_scan_reader::materialize_all_columns(
  std::span<size_type const> row_group_indices,
  std::span<cudf::device_span<uint8_t const> const> column_chunk_data,
  parquet_reader_options const& options,
  cuda::stream_ref stream,
  cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();

  // Temporary vector with row group indices from the first source
  auto const input_row_group_indices =
    std::vector<std::vector<size_type>>{{row_group_indices.begin(), row_group_indices.end()}};

  return _impl->materialize_table<read_columns_mode::ALL_COLUMNS>(input_row_group_indices,
                                                                  column_chunk_data,
                                                                  cudf::column_view{},
                                                                  use_data_page_mask::NO,
                                                                  options,
                                                                  stream,
                                                                  mr);
}

void hybrid_scan_reader::setup_chunking_for_filter_columns(
  std::size_t chunk_read_limit,
  std::size_t pass_read_limit,
  std::span<size_type const> row_group_indices,
  cudf::column_view const& row_mask,
  use_data_page_mask mask_data_pages,
  std::span<cudf::device_span<uint8_t const> const> column_chunk_data,
  parquet_reader_options const& options,
  cuda::stream_ref stream,
  cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();

  // Temporary vector with row group indices from the first source
  auto const input_row_group_indices =
    std::vector<std::vector<size_type>>{{row_group_indices.begin(), row_group_indices.end()}};

  _impl->setup_chunked_table_materialization<read_columns_mode::FILTER_COLUMNS>(
    chunk_read_limit,
    pass_read_limit,
    input_row_group_indices,
    column_chunk_data,
    row_mask,
    mask_data_pages,
    options,
    stream,
    mr);
}

table_with_metadata hybrid_scan_reader::materialize_filter_columns_chunk(
  cudf::mutable_column_view& row_mask)
{
  CUDF_FUNC_RANGE();

  auto output = _impl->materialize_table_chunk<read_columns_mode::FILTER_COLUMNS>(row_mask);
  _impl->update_row_mask_null_count(row_mask);
  return output;
}

void hybrid_scan_reader::setup_chunking_for_payload_columns(
  std::size_t chunk_read_limit,
  std::size_t pass_read_limit,
  std::span<size_type const> row_group_indices,
  cudf::column_view const& row_mask,
  use_data_page_mask mask_data_pages,
  std::span<cudf::device_span<uint8_t const> const> column_chunk_data,
  parquet_reader_options const& options,
  cuda::stream_ref stream,
  cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();

  // Temporary vector with row group indices from the first source
  auto const input_row_group_indices =
    std::vector<std::vector<size_type>>{{row_group_indices.begin(), row_group_indices.end()}};

  _impl->setup_chunked_table_materialization<read_columns_mode::PAYLOAD_COLUMNS>(
    chunk_read_limit,
    pass_read_limit,
    input_row_group_indices,
    column_chunk_data,
    row_mask,
    mask_data_pages,
    options,
    stream,
    mr);
}

void hybrid_scan_reader::setup_chunking_for_payload_pages(
  std::size_t chunk_read_limit,
  std::size_t pass_read_limit,
  std::span<size_type const> row_group_indices,
  cudf::column_view const& row_mask,
  std::span<cudf::device_span<uint8_t const> const> page_data,
  parquet_reader_options const& options,
  cuda::stream_ref stream,
  cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();

  // Temporary vector with row group indices from the first source
  auto const input_row_group_indices =
    std::vector<std::vector<size_type>>{{row_group_indices.begin(), row_group_indices.end()}};

  _impl->setup_chunked_sparse_payload_materialization(chunk_read_limit,
                                                      pass_read_limit,
                                                      input_row_group_indices,
                                                      page_data,
                                                      row_mask,
                                                      options,
                                                      stream,
                                                      mr);
}

table_with_metadata hybrid_scan_reader::materialize_payload_columns_chunk(
  cudf::column_view const& row_mask)
{
  CUDF_FUNC_RANGE();

  return _impl->materialize_table_chunk<read_columns_mode::PAYLOAD_COLUMNS>(row_mask);
}

void hybrid_scan_reader::setup_chunking_for_all_columns(
  std::size_t chunk_read_limit,
  std::size_t pass_read_limit,
  std::span<size_type const> row_group_indices,
  std::span<cudf::device_span<uint8_t const> const> column_chunk_data,
  parquet_reader_options const& options,
  cuda::stream_ref stream,
  cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();

  // Temporary vector with row group indices from the first source
  auto const input_row_group_indices =
    std::vector<std::vector<size_type>>{{row_group_indices.begin(), row_group_indices.end()}};

  _impl->setup_chunked_table_materialization<read_columns_mode::ALL_COLUMNS>(
    chunk_read_limit,
    pass_read_limit,
    input_row_group_indices,
    column_chunk_data,
    cudf::column_view{},
    use_data_page_mask::NO,
    options,
    stream,
    mr);
}

table_with_metadata hybrid_scan_reader::materialize_all_columns_chunk()
{
  CUDF_FUNC_RANGE();

  return _impl->materialize_table_chunk<read_columns_mode::ALL_COLUMNS>(cudf::column_view{});
}

std::vector<std::vector<cudf::size_type>> hybrid_scan_reader::construct_row_group_passes(
  read_columns_mode columns_mode,
  std::span<cudf::size_type const> row_group_indices,
  std::size_t pass_read_limit,
  parquet_reader_options const& options)
{
  CUDF_FUNC_RANGE();

  auto const total_row_groups = row_group_indices.size();
  auto const input_row_group_indices =
    std::vector<std::vector<size_type>>{{row_group_indices.begin(), row_group_indices.end()}};

  return _impl
    ->construct_row_group_passes(
      columns_mode, input_row_group_indices, total_row_groups, pass_read_limit, options)
    .first;
}

bool hybrid_scan_reader::has_next_table_chunk() { return _impl->has_next_table_chunk(); }

}  // namespace cudf::io::parquet::experimental
