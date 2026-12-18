/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "actor_graph_execution.hpp"

#include <cudf/partitioning.hpp>
#include <cudf/utilities/error.hpp>

#include <cudf_streaming/experimental/join_actors.hpp>
#include <cudf_streaming/partition_utils.hpp>
#include <cudf_streaming/table_chunk.hpp>

#include <rapidsmpf/streaming/coll/allgather.hpp>
#include <rapidsmpf/streaming/coll/shuffler.hpp>
#include <rapidsmpf/streaming/core/channel.hpp>
#include <rapidsmpf/streaming/core/context.hpp>
#include <rapidsmpf/streaming/core/memory_reserve_or_wait.hpp>

#include <algorithm>
#include <exception>
#include <memory>
#include <utility>
#include <vector>

namespace cudf_streaming::experimental {
namespace {
using rapidsmpf::PackedData;
using rapidsmpf::streaming::Actor;
using rapidsmpf::streaming::AllGather;
using rapidsmpf::streaming::ShufflerAsync;

auto reserve_device(actor_io const& io, std::size_t bytes)
{
  return rapidsmpf::streaming::reserve_memory(
    io.context, bytes, 0, rapidsmpf::MemoryType::DEVICE, rapidsmpf::AllowOverbooking::NO);
}

coro::task<std::unique_ptr<table_chunk>> combine_chunks(actor_io const& io,
                                                        std::vector<PackedData> parts)
{
  CUDF_EXPECTS(!parts.empty(), "Collective needs a typed input chunk on at least one rank");
  if (parts.size() == 1) {
    co_return std::make_unique<table_chunk>(std::make_unique<PackedData>(std::move(parts.front())));
  }

  auto const stream = io.context->br()->stream_pool()->get_stream();
  auto reservation  = co_await reserve_device(io, unpack_and_concat_cost(parts));
  co_return std::make_unique<table_chunk>(unpack_and_concat(std::move(parts), stream, reservation),
                                          stream);
}

coro::task<void> abort_collective(rapidsmpf::Communicator& comm,
                                  auto& collective,
                                  std::exception_ptr error)
{
  comm.abort("Table collective failed");
  // An unfinished collective cannot be destroyed. Its progress callback signals
  // completion on communicator abort as well as normal completion.
  try {
    co_await collective.wait();
  } catch (...) {
  }
  std::rethrow_exception(error);
}

coro::task<void> emit_partition(actor_io const& io,
                                std::uint64_t sequence,
                                std::vector<PackedData> parts)
{
  detail::chunk_trace trace{io, sequence};
  std::unique_ptr<table_chunk> result;
  try {
    result = co_await combine_chunks(io, std::move(parts));
    if (io.observer) { trace.finish(detail::trace_statistics(*result)); }
  } catch (...) {
    trace.finish({}, std::current_exception());
    throw;
  }
  co_await io.output->send(to_message(sequence, std::move(result)));
}

Actor shuffle_chunks(actor_io io,
                     std::shared_ptr<rapidsmpf::Communicator> const& comm,
                     std::vector<cudf::size_type> const& keys)
{
  co_await io.context->executor()->schedule();
  auto const partitions = comm->nranks();
  auto const pid        = static_cast<rapidsmpf::shuffler::PartID>(comm->rank());
  ShufflerAsync shuffle{io.context,
                        comm,
                        io.collective_ids.front(),
                        static_cast<rapidsmpf::shuffler::PartID>(partitions)};
  std::vector<PackedData> parts;
  std::exception_ptr error;
  try {
    while (true) {
      auto message = co_await io.input()->receive();
      if (message.empty()) { break; }
      comm->throw_if_aborted();
      auto chunk       = co_await message.release<table_chunk>().make_available(io.context);
      auto const table = chunk.table_view();
      CUDF_EXPECTS(
        std::ranges::all_of(keys, [&](auto key) { return key >= 0 && key < table.num_columns(); }),
        "Hash shuffle key is out of range");
      auto const stream = chunk.stream();
      auto const cost   = partition_and_pack_cost(table, stream, io.context->br()->device_mr());
      auto reservation  = co_await reserve_device(io, cost);
      shuffle.insert(partition_and_pack(
        table, keys, partitions, cudf::hash_id::HASH_MURMUR3, 0, stream, reservation, cost / 2));
    }
    shuffle.insert_finished();
    co_await shuffle.wait();
    parts = shuffle.extract(pid);
  } catch (...) {
    error = std::current_exception();
  }
  if (error) { co_await abort_collective(*comm, shuffle, std::move(error)); }
  co_await emit_partition(io, pid, std::move(parts));
}

Actor gather_chunks(actor_io io, std::shared_ptr<rapidsmpf::Communicator> const& comm)
{
  co_await io.context->executor()->schedule();
  AllGather gather{io.context, comm, io.collective_ids.front()};
  std::vector<PackedData> parts;
  std::exception_ptr error;
  try {
    while (true) {
      auto message = co_await io.input()->receive();
      if (message.empty()) { break; }
      comm->throw_if_aborted();
      auto const sequence = message.sequence_number();
      auto chunk          = message.release<table_chunk>();
      auto reservation    = co_await reserve_device(io, chunk.into_packed_data_cost());
      auto packed         = std::move(chunk).into_packed_data(reservation);
      gather.insert(sequence, std::move(*packed));
    }
    gather.insert_finished();
    parts = co_await gather.extract_all(AllGather::Ordered::NO);
  } catch (...) {
    error = std::current_exception();
  }
  if (error) { co_await abort_collective(*comm, gather, std::move(error)); }
  co_await emit_partition(io, 0, std::move(parts));
}
}  // namespace

transform_actor hash_shuffle(std::shared_ptr<rapidsmpf::Communicator> comm,
                             std::vector<cudf::size_type> keys)
{
  CUDF_EXPECTS(comm, "Hash shuffle needs a communicator");
  CUDF_EXPECTS(!keys.empty(), "Hash shuffle needs at least one key column");
  return {[comm = std::move(comm), keys = std::move(keys)](actor_io io) {
            return shuffle_chunks(std::move(io), comm, keys);
          },
          {.collective_id_count = 1, .metadata = {metadata_mode::NO_MESSAGES}}};
}

transform_actor allgather(std::shared_ptr<rapidsmpf::Communicator> comm)
{
  CUDF_EXPECTS(comm, "Allgather needs a communicator");
  return {[comm = std::move(comm)](actor_io io) { return gather_chunks(std::move(io), comm); },
          {.collective_id_count = 1, .metadata = {metadata_mode::NO_MESSAGES}}};
}
}  // namespace cudf_streaming::experimental
