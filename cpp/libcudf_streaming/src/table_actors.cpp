/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "actor_graph_execution.hpp"

#include <cudf/io/datasource.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/io/parquet_metadata.hpp>
#include <cudf/utilities/error.hpp>

#include <cudf_streaming/detail/actor_graph_bindings.hpp>
#include <cudf_streaming/experimental/graph_tracing.hpp>
#include <cudf_streaming/experimental/table_actors.hpp>
#include <cudf_streaming/table_chunk.hpp>

#include <rapidsmpf/memory/buffer_resource.hpp>
#include <rapidsmpf/streaming/core/channel.hpp>
#include <rapidsmpf/streaming/core/context.hpp>
#include <rapidsmpf/streaming/core/memory_reserve_or_wait.hpp>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <system_error>
#include <utility>

namespace cudf_streaming::experimental {
namespace {
using detail::trace_statistics;
using rapidsmpf::streaming::Actor;

chunk_statistics trace_statistics(std::unique_ptr<table_chunk> const& chunk)
{
  return trace_statistics(*chunk);
}

chunk_statistics trace_statistics(chunk_statistics output) { return output; }

auto evaluate_chunk(actor_io const& io,
                    std::uint64_t sequence,
                    bool is_io,
                    std::optional<chunk_statistics> input,
                    auto&& evaluate,
                    std::optional<std::string> scan_task = {})
{
  if (!io.observer) { return evaluate(); }
  detail::chunk_trace trace{io, sequence, is_io, input, std::move(scan_task)};
  try {
    auto output = evaluate();
    trace.finish(trace_statistics(output));
    return output;
  } catch (...) {
    trace.finish({}, std::current_exception());
    throw;
  }
}

auto read_footers(std::string const& path)
{
  return cudf::io::read_parquet_footers(cudf::io::make_datasources(cudf::io::source_info{path}));
}

coro::task<bool> send_metadata(actor_io const& io, channel_metadata metadata)
{
  if (!(co_await io.output->send_metadata(
        to_message(0, std::make_unique<channel_metadata>(std::move(metadata)))))) {
    co_return false;
  }
  co_await io.output->drain_metadata(io.context->executor());
  co_return true;
}

coro::task<channel_metadata> receive_metadata(actor_io const& io)
{
  auto message = co_await io.input()->receive_metadata();
  CUDF_EXPECTS(message.holds<channel_metadata>(), "Expected initial ChannelMetadata");
  co_return message.release<channel_metadata>();
}

Actor scan_rows(actor_io io,
                std::vector<std::string> const& paths,
                std::vector<std::string> const& columns)
{
  co_await io.context->executor()->schedule();
  auto br           = io.context->br();
  auto const stream = br->stream_pool()->get_stream();
  auto options      = cudf::io::parquet_reader_options::builder().build();
  if (!columns.empty()) { options.set_column_names(columns); }
  std::vector<decltype(read_footers(std::declval<std::string const&>()))> cached_footers;
  if (io.metadata == metadata_mode::MESSAGE_BEFORE) {
    cached_footers.reserve(paths.size());
    std::uint64_t count{};
    for (auto const& path : paths) {
      auto const& footers = cached_footers.emplace_back(read_footers(path));
      count += std::ranges::count_if(footers.front().row_groups,
                                     [](auto const& group) { return group.num_rows != 0; });
    }
    if (!(co_await send_metadata(io, channel_metadata{count}))) { co_return; }
  }
  std::uint64_t sequence{};
  for (std::size_t file = 0; file < paths.size(); ++file) {
    if (io.output->is_shutdown()) { co_return; }
    auto const source  = cudf::io::source_info{paths[file]};
    auto const footers = io.metadata == metadata_mode::MESSAGE_BEFORE
                           ? std::move(cached_footers[file])
                           : read_footers(paths[file]);
    auto const& groups = footers.front().row_groups;
    for (std::size_t i = 0; i < groups.size(); ++i) {
      if (io.output->is_shutdown()) { co_return; }
      auto const& group = groups[i];
      if (group.num_rows == 0) { continue; }
      options.set_row_groups({{static_cast<cudf::size_type>(i)}});
      auto task = io.observer ? std::optional{paths[file] + "#" + std::to_string(i)} : std::nullopt;
      auto disk_bytes = io.observer && columns.empty() && group.total_compressed_size &&
                            *group.total_compressed_size >= 0
                          ? std::optional{chunk_statistics{
                              static_cast<std::uint64_t>(*group.total_compressed_size)}}
                          : std::nullopt;
      std::unique_ptr<table_chunk> result;
      {
        auto reservation = co_await rapidsmpf::streaming::reserve_memory(
          io.context,
          std::max<std::int64_t>(0, group.total_byte_size),
          0,
          rapidsmpf::MemoryType::DEVICE,
          rapidsmpf::AllowOverbooking::NO);
        if (io.output->is_shutdown()) { co_return; }
        result = evaluate_chunk(
          io,
          sequence,
          true,
          disk_bytes,
          [&] {
            auto metadata = footers;
            auto output   = cudf::io::read_parquet(cudf::io::make_datasources(source),
                                                 std::move(metadata),
                                                 options,
                                                 stream,
                                                 br->device_mr());
            CUDF_EXPECTS(output.tbl->num_rows() == group.num_rows,
                         "Reader changed the row group size");
            return std::make_unique<table_chunk>(std::move(output.tbl), stream);
          },
          std::move(task));
      }
      if (!(co_await io.output->send(to_message(sequence++, std::move(result))))) { co_return; }
    }
  }
}

table_chunk available_chunk(actor_io const& io, rapidsmpf::streaming::Message& message)
{
  auto chunk = message.release<table_chunk>();
  if (chunk.is_available()) { return chunk; }
  auto reservation = io.context->br()->reserve_device_memory_and_spill(
    chunk.make_available_cost(), rapidsmpf::AllowOverbooking::NO);
  return chunk.make_available(std::move(reservation));
}

Actor map_chunks(actor_io io,
                 detail::chunk_udf const& udf,
                 table_udf_memory_estimate const& estimate,
                 metadata_transform const& transform_metadata)
{
  co_await io.context->executor()->schedule();
  if (io.metadata == metadata_mode::MESSAGE_BEFORE) {
    CUDF_EXPECTS(transform_metadata, "Metadata-first map needs a metadata transform");
    auto metadata = co_await receive_metadata(io);
    if (!(co_await send_metadata(io, transform_metadata(std::move(metadata))))) { co_return; }
  }
  while (!io.output->is_shutdown()) {
    auto message = co_await io.input()->receive();
    if (message.empty()) { co_return; }
    rapidsmpf::streaming::Message output;
    {
      auto const sequence = message.sequence_number();
      auto input          = message.release<table_chunk>();
      auto const reload   = input.make_available_cost();
      auto const extra =
        estimate(std::max(input.data_alloc_size(rapidsmpf::MemoryType::DEVICE), reload));
      CUDF_EXPECTS(extra <= std::numeric_limits<std::size_t>::max() - reload,
                   "Map memory estimate overflow");
      auto reservation =
        co_await rapidsmpf::streaming::reserve_memory(io.context,
                                                      reload + extra,
                                                      0,
                                                      rapidsmpf::MemoryType::DEVICE,
                                                      rapidsmpf::AllowOverbooking::NO);
      if (io.output->is_shutdown()) { co_return; }
      auto chunk       = input.make_available(reservation);
      auto input_stats = io.observer ? std::optional{trace_statistics(chunk)} : std::nullopt;
      auto result      = evaluate_chunk(io, sequence, false, input_stats, [&] {
        auto result = udf(std::move(chunk), io);
        CUDF_EXPECTS(result && result->is_available(), "Map must return an available chunk");
        return result;
      });
      output           = to_message(sequence, std::move(result));
    }
    if (!(co_await io.output->send(std::move(output)))) { co_return; }
  }
}

class staging_directory {
 public:
  explicit staging_directory(std::filesystem::path path) : _path{std::move(path)}
  {
    CUDF_EXPECTS(std::filesystem::create_directory(_path), "Sink staging directory exists");
  }
  ~staging_directory()
  {
    std::error_code error;
    std::filesystem::remove_all(_path, error);
  }
  staging_directory(staging_directory const&)            = delete;
  staging_directory& operator=(staging_directory const&) = delete;
  auto const& path() const { return _path; }

 private:
  std::filesystem::path _path;
};

Actor write_chunks(actor_io io,
                   std::filesystem::path const& directory,
                   std::vector<std::string> const& column_names)
{
  co_await io.context->executor()->schedule();
  if (io.metadata == metadata_mode::MESSAGE_BEFORE) { co_await receive_metadata(io); }
  std::filesystem::create_directories(directory);
  staging_directory staging{directory / ".cudf-streaming-stage"};
  while (true) {
    auto message = co_await io.input()->receive();
    if (message.empty()) { co_return; }
    auto const sequence = message.sequence_number();
    auto const name     = "part-" + std::to_string(sequence) + ".parquet";
    auto chunk          = available_chunk(io, message);
    auto table          = chunk.table_view();
    CUDF_EXPECTS(static_cast<std::size_t>(table.num_columns()) == column_names.size(),
                 "Sink needs a name for every column");
    auto metadata = cudf::io::table_input_metadata{table};
    for (std::size_t i = 0; i < column_names.size(); ++i) {
      metadata.column_metadata[i].set_name(column_names[i]);
    }
    auto const temporary = staging.path() / name;
    auto options =
      cudf::io::parquet_writer_options::builder(cudf::io::sink_info{temporary.string()}, table)
        .metadata(std::move(metadata))
        .build();
    auto input_stats = io.observer ? std::optional{trace_statistics(chunk)} : std::nullopt;
    evaluate_chunk(io, sequence, true, input_stats, [&] {
      cudf::io::write_parquet(options, chunk.stream());
      std::filesystem::create_hard_link(temporary, directory / name);
      std::filesystem::remove(temporary);
      return chunk_statistics{};
    });
  }
}

Actor discard_chunks(actor_io io)
{
  if (io.metadata == metadata_mode::MESSAGE_BEFORE) { co_await receive_metadata(io); }
  while (!(co_await io.input()->receive()).empty()) {}
}
}  // namespace

coro::task<std::optional<received_chunk>> receive_chunk(rapidsmpf::streaming::Channel& input)
{
  auto message = co_await input.receive();
  if (message.empty()) { co_return std::nullopt; }
  auto const sequence = message.sequence_number();
  co_return received_chunk{sequence, message.release<table_chunk>()};
}

coro::task<bool> send_chunk(rapidsmpf::streaming::Channel& output,
                            std::uint64_t sequence,
                            table_chunk chunk)
{
  co_return co_await output.send(
    to_message(sequence, std::make_unique<table_chunk>(std::move(chunk))));
}

source_actor parquet_scan(std::vector<std::string> paths, std::vector<std::string> columns)
{
  return {[paths = std::move(paths), columns = std::move(columns)](actor_io io) {
            return scan_rows(std::move(io), paths, columns);
          },
          {.metadata = {metadata_mode::NO_MESSAGES, metadata_mode::MESSAGE_BEFORE}}};
}

transform_actor detail::make_chunk_map(chunk_udf udf,
                                       table_udf_memory_estimate estimate,
                                       metadata_transform transform_metadata)
{
  CUDF_EXPECTS(udf, "Map needs a callable");
  CUDF_EXPECTS(estimate, "Map needs a memory estimate");
  auto const support = transform_metadata
                         ? metadata_modes{metadata_mode::NO_MESSAGES, metadata_mode::MESSAGE_BEFORE}
                         : metadata_modes{metadata_mode::NO_MESSAGES};
  return {[udf                = std::move(udf),
           estimate           = std::move(estimate),
           transform_metadata = std::move(transform_metadata)](actor_io io) {
            return map_chunks(std::move(io), udf, estimate, transform_metadata);
          },
          {.metadata = support, .progress = input_progress::CHUNKWISE}};
}

transform_actor map(table_udf udf,
                    table_udf_memory_estimate estimate,
                    metadata_transform transform_metadata)
{
  CUDF_EXPECTS(udf, "Map needs a callable");
  return detail::make_chunk_map(
    [udf = std::move(udf)](table_chunk chunk, actor_io const& io) {
      auto const stream = chunk.stream();
      auto result       = udf(chunk.table_view(), stream, io.context->br()->device_mr());
      CUDF_EXPECTS(result, "Map must return an owning table");
      return std::make_unique<table_chunk>(std::move(result), stream);
    },
    std::move(estimate),
    std::move(transform_metadata));
}

sink_actor parquet_directory_sink(std::filesystem::path directory,
                                  std::vector<std::string> column_names)
{
  return {[directory = std::move(directory), names = std::move(column_names)](actor_io io) {
            return write_chunks(std::move(io), directory, names);
          },
          {.metadata = {metadata_mode::NO_MESSAGES, metadata_mode::MESSAGE_BEFORE},
           .progress = input_progress::DRAIN_FIRST}};
}

sink_actor discard_sink()
{
  return {discard_chunks,
          {.metadata = {metadata_mode::NO_MESSAGES, metadata_mode::MESSAGE_BEFORE},
           .progress = input_progress::DRAIN_FIRST}};
}
}  // namespace cudf_streaming::experimental
