/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "io/parquet/hybrid_scan/hybrid_scan_helpers.hpp"
#include "io/parquet/hybrid_scan/hybrid_scan_impl.hpp"
#include "io/parquet/reader_impl_helpers.hpp"

#include <cudf/detail/nvtx/ranges.hpp>
#include <cudf/io/experimental/hybrid_scan_multifile.hpp>
#include <cudf/utilities/error.hpp>

#include <algorithm>
#include <cstddef>
#include <iterator>
#include <memory>
#include <numeric>
#include <ranges>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace cudf::io::parquet::experimental {

hybrid_scan_multifile_metadata::hybrid_scan_multifile_metadata(
  std::vector<std::shared_ptr<parquet::detail::metadata>>&& sources)
  : _sources{std::move(sources)}
{
}

hybrid_scan_multifile_metadata::hybrid_scan_multifile_metadata(
  std::span<std::span<uint8_t const> const> footer_bytes)
  : hybrid_scan_multifile_metadata{
      parquet::detail::parallel_construct_metadatas(footer_bytes, [](auto const& bytes) {
        return std::make_shared<parquet::detail::metadata>(
          FileMetaData{hybrid_scan::detail::metadata{bytes}});
      })}
{
}

hybrid_scan_multifile_metadata::hybrid_scan_multifile_metadata(
  std::vector<FileMetaData>&& parquet_metadatas)
  : hybrid_scan_multifile_metadata{[&] {
      std::vector<std::shared_ptr<parquet::detail::metadata>> sources;
      sources.reserve(parquet_metadatas.size());
      std::ranges::transform(parquet_metadatas, std::back_inserter(sources), [](auto& metadata) {
        return std::make_shared<parquet::detail::metadata>(std::move(metadata));
      });
      return sources;
    }()}
{
}

hybrid_scan_multifile_metadata::hybrid_scan_multifile_metadata(
  std::span<hybrid_scan_multifile_metadata const> metadatas)
  : hybrid_scan_multifile_metadata{[&] {
      auto all_sources = metadatas |
                         std::views::transform(&hybrid_scan_multifile_metadata::_sources) |
                         std::views::join;
      return std::vector<std::shared_ptr<parquet::detail::metadata>>(all_sources.begin(),
                                                                     all_sources.end());
    }()}
{
}

std::size_t hybrid_scan_multifile_metadata::num_sources() const { return _sources.size(); }

std::shared_ptr<FileMetaData const> hybrid_scan_multifile_metadata::parquet_metadata(
  std::size_t source_index) const
{
  CUDF_EXPECTS(source_index < _sources.size(), "Invalid source index", std::out_of_range);
  return _sources[source_index];
}

std::vector<std::shared_ptr<FileMetaData const>> hybrid_scan_multifile_metadata::parquet_metadatas()
  const
{
  return {_sources.begin(), _sources.end()};
}

std::vector<byte_range_info> hybrid_scan_multifile_metadata::page_index_byte_ranges() const
{
  std::vector<byte_range_info> byte_ranges;
  byte_ranges.reserve(_sources.size());
  std::ranges::transform(_sources, std::back_inserter(byte_ranges), [](auto const& source) {
    return source->page_index_byte_range();
  });
  return byte_ranges;
}

void hybrid_scan_multifile_metadata::setup_page_indexes(
  std::span<std::span<uint8_t const> const> page_index_bytes) const
{
  CUDF_FUNC_RANGE();
  hybrid_scan::detail::setup_page_indexes(_sources, page_index_bytes);
}

hybrid_scan_multifile_metadata hybrid_scan_multifile_metadata::slice(std::size_t begin,
                                                                     std::size_t end) const
{
  CUDF_EXPECTS(begin <= end and end <= _sources.size(), "Invalid source range", std::out_of_range);
  return hybrid_scan_multifile_metadata{std::vector<std::shared_ptr<parquet::detail::metadata>>(
    _sources.begin() + begin, _sources.begin() + end)};
}

hybrid_scan_multifile_metadata hybrid_scan_multifile_metadata::select(
  std::span<std::size_t const> source_indices) const
{
  std::vector<std::shared_ptr<parquet::detail::metadata>> sources;
  sources.reserve(source_indices.size());
  std::ranges::transform(source_indices, std::back_inserter(sources), [&](auto source_index) {
    CUDF_EXPECTS(source_index < _sources.size(), "Invalid source index", std::out_of_range);
    return _sources[source_index];
  });
  return hybrid_scan_multifile_metadata{std::move(sources)};
}

hybrid_scan_multifile::hybrid_scan_multifile(
  cudf::host_span<cudf::host_span<uint8_t const> const> footer_bytes,
  parquet_reader_options const& options)
  : _impl{std::make_unique<hybrid_scan::detail::hybrid_scan_reader_impl>(
      std::vector<std::span<uint8_t const>>(footer_bytes.begin(), footer_bytes.end()), options)}
{
}

hybrid_scan_multifile::hybrid_scan_multifile(cudf::host_span<FileMetaData const> parquet_metadata,
                                             parquet_reader_options const& options)
  : _impl{std::make_unique<hybrid_scan::detail::hybrid_scan_reader_impl>(parquet_metadata, options)}
{
}

hybrid_scan_multifile::hybrid_scan_multifile(std::vector<FileMetaData>&& parquet_metadata,
                                             parquet_reader_options const& options)
  : _impl{std::make_unique<hybrid_scan::detail::hybrid_scan_reader_impl>(
      std::move(parquet_metadata), options)}
{
}

hybrid_scan_multifile::hybrid_scan_multifile(hybrid_scan_multifile_metadata const& metadata,
                                             parquet_reader_options const& options)
  : _impl{std::make_unique<hybrid_scan::detail::hybrid_scan_reader_impl>(
      std::make_shared<hybrid_scan::detail::aggregate_reader_metadata>(
        std::vector<std::shared_ptr<parquet::detail::metadata>>{metadata._sources},
        options.is_enabled_use_arrow_schema(),
        options.is_enabled_allow_mismatched_pq_schemas()))}
{
}

hybrid_scan_multifile::~hybrid_scan_multifile() = default;

std::vector<std::shared_ptr<FileMetaData const>> hybrid_scan_multifile::parquet_metadatas() const
{
  return _impl->parquet_metadatas();
}

std::vector<text::byte_range_info> hybrid_scan_multifile::page_index_byte_ranges() const
{
  return _impl->page_index_byte_ranges();
}

void hybrid_scan_multifile::setup_page_indexes(
  cudf::host_span<cudf::host_span<uint8_t const> const> page_index_bytes) const
{
  CUDF_FUNC_RANGE();
  _impl->setup_page_indexes(
    std::vector<std::span<uint8_t const>>(page_index_bytes.begin(), page_index_bytes.end()));
}

std::vector<std::vector<size_type>> hybrid_scan_multifile::all_row_groups(
  parquet_reader_options const& options) const
{
  return _impl->all_row_groups(options);
}

size_type hybrid_scan_multifile::total_rows_in_row_groups(
  cudf::host_span<std::vector<size_type> const> row_group_indices) const
{
  if (row_group_indices.empty()) { return 0; }
  return _impl->total_rows_in_row_groups(row_group_indices);
}

void hybrid_scan_multifile::reset_column_selection() { _impl->reset_column_selection(); }

std::vector<std::vector<size_type>> hybrid_scan_multifile::filter_row_groups_with_byte_range(
  cudf::host_span<std::vector<size_type> const> row_group_indices,
  parquet_reader_options const& options) const
{
  CUDF_FUNC_RANGE();
  return _impl->filter_row_groups_with_byte_range(row_group_indices, options);
}

std::vector<std::vector<size_type>> hybrid_scan_multifile::filter_row_groups_with_stats(
  cudf::host_span<std::vector<size_type> const> row_group_indices,
  parquet_reader_options const& options,
  cuda::stream_ref stream,
  cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  return _impl->filter_row_groups_with_stats(row_group_indices, options, stream, mr);
}

std::pair<std::vector<text::byte_range_info>, std::vector<size_type>>
hybrid_scan_multifile::bloom_filters_byte_ranges(
  std::span<std::vector<size_type> const> row_group_indices, parquet_reader_options const& options)
{
  CUDF_FUNC_RANGE();
  return _impl->bloom_filters_byte_ranges(row_group_indices, options);
}

std::vector<std::vector<size_type>> hybrid_scan_multifile::filter_row_groups_with_bloom_filters(
  std::span<cudf::device_span<uint8_t const> const> bloom_filter_data,
  std::span<std::vector<size_type> const> row_group_indices,
  parquet_reader_options const& options,
  cuda::stream_ref stream,
  cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  return _impl->filter_row_groups_with_bloom_filters(
    bloom_filter_data, row_group_indices, options, stream, mr);
}

std::unique_ptr<cudf::column> hybrid_scan_multifile::build_all_true_row_mask(
  cudf::host_span<std::vector<size_type> const> row_group_indices,
  cuda::stream_ref stream,
  cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  return _impl->build_all_true_row_mask(row_group_indices, stream, mr);
}

std::unique_ptr<cudf::column> hybrid_scan_multifile::build_row_mask_with_page_index_stats(
  cudf::host_span<std::vector<size_type> const> row_group_indices,
  parquet_reader_options const& options,
  cuda::stream_ref stream,
  cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  return _impl->build_row_mask_with_page_index_stats(row_group_indices, options, stream, mr);
}

std::pair<std::vector<text::byte_range_info>, std::vector<size_type>>
hybrid_scan_multifile::filter_column_chunks_byte_ranges(
  cudf::host_span<std::vector<size_type> const> row_group_indices,
  parquet_reader_options const& options)
{
  CUDF_FUNC_RANGE();
  return _impl->column_chunks_byte_ranges<read_columns_mode::FILTER_COLUMNS>(row_group_indices,
                                                                             options);
}

table_with_metadata hybrid_scan_multifile::materialize_filter_columns(
  cudf::host_span<std::vector<size_type> const> row_group_indices,
  cudf::host_span<cudf::device_span<uint8_t const> const> column_chunk_data,
  cudf::mutable_column_view& row_mask,
  use_data_page_mask mask_data_pages,
  parquet_reader_options const& options,
  cuda::stream_ref stream,
  cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  auto output = _impl->materialize_table<read_columns_mode::FILTER_COLUMNS>(
    row_group_indices, column_chunk_data, row_mask, mask_data_pages, options, stream, mr);
  _impl->update_row_mask_null_count(row_mask);
  return output;
}

std::pair<std::vector<text::byte_range_info>, std::vector<size_type>>
hybrid_scan_multifile::payload_column_chunks_byte_ranges(
  cudf::host_span<std::vector<size_type> const> row_group_indices,
  parquet_reader_options const& options)
{
  CUDF_FUNC_RANGE();
  return _impl->column_chunks_byte_ranges<read_columns_mode::PAYLOAD_COLUMNS>(row_group_indices,
                                                                              options);
}

std::pair<std::vector<text::byte_range_info>, std::vector<size_type>>
hybrid_scan_multifile::payload_pages_byte_ranges(
  cudf::host_span<std::vector<size_type> const> row_group_indices,
  cudf::column_view const& row_mask,
  parquet_reader_options const& options,
  cuda::stream_ref stream,
  cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  return _impl->sparse_payload_pages_byte_ranges(row_group_indices, row_mask, options, stream, mr);
}

table_with_metadata hybrid_scan_multifile::materialize_payload_columns(
  cudf::host_span<std::vector<size_type> const> row_group_indices,
  cudf::host_span<cudf::device_span<uint8_t const> const> column_chunk_data,
  cudf::column_view const& row_mask,
  use_data_page_mask mask_data_pages,
  parquet_reader_options const& options,
  cuda::stream_ref stream,
  cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  return _impl->materialize_table<read_columns_mode::PAYLOAD_COLUMNS>(
    row_group_indices, column_chunk_data, row_mask, mask_data_pages, options, stream, mr);
}

std::pair<std::vector<text::byte_range_info>, std::vector<size_type>>
hybrid_scan_multifile::all_column_chunks_byte_ranges(
  cudf::host_span<std::vector<size_type> const> row_group_indices,
  parquet_reader_options const& options)
{
  CUDF_FUNC_RANGE();
  return _impl->column_chunks_byte_ranges<read_columns_mode::ALL_COLUMNS>(row_group_indices,
                                                                          options);
}

table_with_metadata hybrid_scan_multifile::materialize_all_columns(
  cudf::host_span<std::vector<size_type> const> row_group_indices,
  cudf::host_span<cudf::device_span<uint8_t const> const> column_chunk_data,
  parquet_reader_options const& options,
  cuda::stream_ref stream,
  cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  return _impl->materialize_table<read_columns_mode::ALL_COLUMNS>(row_group_indices,
                                                                  column_chunk_data,
                                                                  cudf::column_view{},
                                                                  use_data_page_mask::NO,
                                                                  options,
                                                                  stream,
                                                                  mr);
}

void hybrid_scan_multifile::setup_chunking_for_filter_columns(
  std::size_t chunk_read_limit,
  std::size_t pass_read_limit,
  cudf::host_span<std::vector<size_type> const> row_group_indices,
  cudf::column_view const& row_mask,
  use_data_page_mask mask_data_pages,
  cudf::host_span<cudf::device_span<uint8_t const> const> column_chunk_data,
  parquet_reader_options const& options,
  cuda::stream_ref stream,
  cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  _impl->setup_chunked_table_materialization<read_columns_mode::FILTER_COLUMNS>(chunk_read_limit,
                                                                                pass_read_limit,
                                                                                row_group_indices,
                                                                                column_chunk_data,
                                                                                row_mask,
                                                                                mask_data_pages,
                                                                                options,
                                                                                stream,
                                                                                mr);
}

table_with_metadata hybrid_scan_multifile::materialize_filter_columns_chunk(
  cudf::mutable_column_view& row_mask)
{
  CUDF_FUNC_RANGE();
  auto output = _impl->materialize_table_chunk<read_columns_mode::FILTER_COLUMNS>(row_mask);
  _impl->update_row_mask_null_count(row_mask);
  return output;
}

void hybrid_scan_multifile::setup_chunking_for_payload_columns(
  std::size_t chunk_read_limit,
  std::size_t pass_read_limit,
  cudf::host_span<std::vector<size_type> const> row_group_indices,
  cudf::column_view const& row_mask,
  use_data_page_mask mask_data_pages,
  cudf::host_span<cudf::device_span<uint8_t const> const> column_chunk_data,
  parquet_reader_options const& options,
  cuda::stream_ref stream,
  cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  _impl->setup_chunked_table_materialization<read_columns_mode::PAYLOAD_COLUMNS>(chunk_read_limit,
                                                                                 pass_read_limit,
                                                                                 row_group_indices,
                                                                                 column_chunk_data,
                                                                                 row_mask,
                                                                                 mask_data_pages,
                                                                                 options,
                                                                                 stream,
                                                                                 mr);
}

void hybrid_scan_multifile::setup_chunking_for_payload_pages(
  std::size_t chunk_read_limit,
  std::size_t pass_read_limit,
  cudf::host_span<std::vector<size_type> const> row_group_indices,
  cudf::column_view const& row_mask,
  cudf::host_span<cudf::device_span<uint8_t const> const> page_data,
  parquet_reader_options const& options,
  cuda::stream_ref stream,
  cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  _impl->setup_chunked_sparse_payload_materialization(
    chunk_read_limit, pass_read_limit, row_group_indices, page_data, row_mask, options, stream, mr);
}

table_with_metadata hybrid_scan_multifile::materialize_payload_columns_chunk(
  cudf::column_view const& row_mask)
{
  CUDF_FUNC_RANGE();
  return _impl->materialize_table_chunk<read_columns_mode::PAYLOAD_COLUMNS>(row_mask);
}

void hybrid_scan_multifile::setup_chunking_for_all_columns(
  std::size_t chunk_read_limit,
  std::size_t pass_read_limit,
  cudf::host_span<std::vector<size_type> const> row_group_indices,
  cudf::host_span<cudf::device_span<uint8_t const> const> column_chunk_data,
  parquet_reader_options const& options,
  cuda::stream_ref stream,
  cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  _impl->setup_chunked_table_materialization<read_columns_mode::ALL_COLUMNS>(chunk_read_limit,
                                                                             pass_read_limit,
                                                                             row_group_indices,
                                                                             column_chunk_data,
                                                                             cudf::column_view{},
                                                                             use_data_page_mask::NO,
                                                                             options,
                                                                             stream,
                                                                             mr);
}

table_with_metadata hybrid_scan_multifile::materialize_all_columns_chunk()
{
  CUDF_FUNC_RANGE();
  return _impl->materialize_table_chunk<read_columns_mode::ALL_COLUMNS>(cudf::column_view{});
}

bool hybrid_scan_multifile::has_next_table_chunk() { return _impl->has_next_table_chunk(); }

std::vector<std::vector<std::vector<size_type>>> hybrid_scan_multifile::construct_row_group_passes(
  read_columns_mode columns_mode,
  std::span<std::vector<size_type> const> row_group_indices,
  std::size_t pass_read_limit,
  parquet_reader_options const& options)
{
  CUDF_FUNC_RANGE();

  auto const total_row_groups =
    std::accumulate(row_group_indices.begin(),
                    row_group_indices.end(),
                    std::size_t{0},
                    [](auto sum, auto const& rgs) { return sum + rgs.size(); });

  auto [passes, source_map] = _impl->construct_row_group_passes(
    columns_mode, row_group_indices, total_row_groups, pass_read_limit, options);

  if (pass_read_limit == 0) { return {passes}; }

  auto source_passes = std::vector<std::vector<std::vector<size_type>>>{};
  source_passes.reserve(passes.size());

  if (row_group_indices.size() == 1) {
    for (auto& pass : passes) {
      source_passes.emplace_back();
      source_passes.back().push_back(std::move(pass));
    }
    return source_passes;
  }

  auto source_map_it = source_map.begin();
  for (auto const& pass : passes) {
    auto source_pass = std::vector<std::vector<size_type>>(row_group_indices.size());
    for (auto const row_group_index : pass) {
      source_pass[*source_map_it++].push_back(row_group_index);
    }
    source_passes.push_back(std::move(source_pass));
  }

  return source_passes;
}

std::pair<std::vector<text::byte_range_info>, std::vector<size_type>>
hybrid_scan_multifile::dictionary_pages_byte_ranges(
  cudf::host_span<std::vector<size_type> const> row_group_indices,
  parquet_reader_options const& options)
{
  CUDF_FUNC_RANGE();
  auto [ranges, source_map] = _impl->dictionary_pages_byte_ranges(row_group_indices, options);
  std::vector<text::byte_range_info> byte_ranges;
  byte_ranges.reserve(ranges.size());
  std::ranges::transform(
    ranges, std::back_inserter(byte_ranges), &dictionary_byte_range::byte_range);
  return {std::move(byte_ranges), std::move(source_map)};
}

std::vector<std::vector<size_type>> hybrid_scan_multifile::filter_row_groups_with_dictionary_pages(
  cudf::host_span<cudf::device_span<uint8_t const> const> dictionary_page_data,
  cudf::host_span<std::vector<size_type> const> row_group_indices,
  parquet_reader_options const& options,
  cuda::stream_ref stream,
  cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  return _impl->filter_row_groups_with_dictionary_pages(
    dictionary_page_data, row_group_indices, options, stream, mr);
}

}  // namespace cudf::io::parquet::experimental
