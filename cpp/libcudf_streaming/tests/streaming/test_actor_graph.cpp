/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../environment.hpp"

#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/cudf_gtest.hpp>
#include <cudf_test/file_utilities.hpp>
#include <cudf_test/table_utilities.hpp>

#include <cudf/io/parquet.hpp>
#include <cudf/sorting.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cudf_streaming/experimental/table_actors.hpp>
#include <cudf_streaming/table_chunk.hpp>

#ifdef CUDF_STREAMING_TEST_QUENT
#include <cudf_streaming/experimental/graph_tracing.hpp>

#include <fstream>
#endif

#include <rapidsmpf/coll/allgather.hpp>
#include <rapidsmpf/streaming/core/context.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <future>
#include <latch>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

extern Environment* GlobalEnvironment;

namespace {
namespace graph = cudf_streaming::experimental;
using ints      = cudf::test::fixed_width_column_wrapper<int>;

void write_input(std::filesystem::path const& path)
{
  ints first{8, 4, 5};
  ints second{6, 1, 2, 3};
  auto const options =
    cudf::io::chunked_parquet_writer_options::builder(cudf::io::sink_info{path.string()}).build();
  cudf::io::chunked_parquet_writer writer{options};
  writer.write(cudf::table_view{{first}});
  writer.write(cudf::table_view{{second}});
  writer.close();
}

auto sort_chunk()
{
  return graph::map(
    [](auto table, auto stream, auto mr) { return cudf::stable_sort(table, {}, {}, stream, mr); },
    [](auto input_bytes) { return 2 * input_bytes; });
}

auto gather_metadata(std::shared_ptr<rapidsmpf::Communicator> const& comm,
                     rapidsmpf::BufferResource& br,
                     rapidsmpf::OpID id,
                     std::vector<std::uint8_t> bytes)
{
  rapidsmpf::coll::AllGather gather{comm, id, &br};
  if (!bytes.empty()) {
    auto data = br.make_buffer(br.stream_pool()->get_stream(),
                               br.reserve_or_fail(0, rapidsmpf::MemoryType::HOST));
    gather.insert(
      0,
      rapidsmpf::PackedData{std::make_unique<std::vector<std::uint8_t>>(std::move(bytes)),
                            std::move(data)});
  }
  gather.insert_finished();
  return gather.wait_and_extract(rapidsmpf::coll::AllGather::Ordered::YES,
                                 std::chrono::seconds{10});
}

void agree_on_counts(std::shared_ptr<rapidsmpf::Communicator> const& comm,
                     rapidsmpf::BufferResource& br,
                     std::span<std::size_t const> counts)
{
  std::vector<std::uint8_t> bytes(counts.size_bytes());
  std::memcpy(bytes.data(), counts.data(), bytes.size());
  auto gathered = gather_metadata(comm, br, 0, bytes);
  CUDF_EXPECTS(
    gathered.size() == static_cast<std::size_t>(comm->nranks()) &&
      std::ranges::all_of(gathered, [&](auto const& item) { return *item.metadata == bytes; }),
    "Collective declarations differ between ranks");
}

rapidsmpf::streaming::Actor gather_markers(graph::actor_io io,
                                           std::shared_ptr<rapidsmpf::Communicator> comm,
                                           int marker,
                                           std::latch& overlap)
{
  co_await io.context->executor()->schedule();
  overlap.count_down();
  auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds{5};
  while (!overlap.try_wait()) {
    CUDF_EXPECTS(std::chrono::steady_clock::now() < deadline, "Other graph did not start");
    co_await io.context->executor()->schedule();
  }
  auto const& br = io.context->br();
  for (std::size_t i = 0; i < io.collective_ids.size(); ++i) {
    auto const value = static_cast<std::uint8_t>(marker + i);
    std::vector<std::uint8_t> bytes;
    if (comm->rank() == 0) { bytes.push_back(value); }
    auto result = gather_metadata(comm, *br, io.collective_ids[i], std::move(bytes));
    EXPECT_EQ(result.size(), 1);
    if (!result.empty()) { EXPECT_EQ(*result.front().metadata, std::vector<std::uint8_t>{value}); }
  }
}

rapidsmpf::streaming::Actor spill_chunks(graph::actor_io io)
{
  co_await io.context->executor()->schedule();
  while (true) {
    auto message = co_await io.input->receive();
    if (message.empty()) { co_return; }
    auto const sequence = message.sequence_number();
    auto chunk          = message.release<cudf_streaming::table_chunk>();
    auto reservation    = io.context->br()->reserve_or_fail(
      chunk.data_alloc_size(rapidsmpf::MemoryType::DEVICE), rapidsmpf::MemoryType::HOST);
    auto spilled = chunk.move(reservation);
    EXPECT_FALSE(spilled.is_available());
    if (!(co_await io.output->send(cudf_streaming::to_message(
          sequence, std::make_unique<cudf_streaming::table_chunk>(std::move(spilled)))))) {
      co_return;
    }
  }
}

rapidsmpf::streaming::Actor fail_when_memory_is_pending(graph::actor_io io)
{
  auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds{5};
  while (io.context->memory(rapidsmpf::MemoryType::DEVICE)->size() == 0) {
    CUDF_EXPECTS(std::chrono::steady_clock::now() < deadline, "Memory request did not queue");
    co_await io.context->executor()->schedule();
  }
  throw std::runtime_error("injected failure with a pending memory request");
}
}  // namespace

TEST(ActorGraph, BuildsIndependentBranches)
{
  temp_directory temp{"actor_graph"};
  auto const path  = std::filesystem::path{temp.path()};
  auto const input = path / "in.parquet";
  write_input(input);

  graph::actor_graph_builder builder;
  auto rows    = builder.add(graph::parquet_scan({input.string()}));
  auto spilled = builder.add(graph::transform_actor{spill_chunks}, rows);
  auto sorted  = builder.add(sort_chunk(), spilled);
  builder.add(graph::parquet_directory_sink(path / "sorted", {"key"}), sorted);
  builder.add(graph::discard_sink(), rows);
  builder.build().run();

  ints first{4, 5, 8};
  ints second{1, 2, 3, 6};
  std::vector<cudf::column_view> expected{first, second};
  auto original = cudf::io::read_parquet(
    cudf::io::parquet_reader_options::builder(cudf::io::source_info{input.string()}));
  for (std::size_t i = 0; i < expected.size(); ++i) {
    auto const file = path / "sorted" / ("part-" + std::to_string(i) + ".parquet");
    auto result     = cudf::io::read_parquet(
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{file.string()}));
    ASSERT_EQ(result.metadata.schema_info.size(), 1);
    EXPECT_EQ(result.metadata.schema_info.front().name, "key");
    auto const output_column = result.tbl->view().column(0);
    EXPECT_EQ(output_column.nullable(), original.tbl->view().column(0).nullable());
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(output_column, expected[i]);
  }
  EXPECT_FALSE(std::filesystem::exists(path / "sorted" / "part-2.parquet"));
}

TEST(ActorGraph, RejectsInvalidWiring)
{
  graph::actor_graph_builder first, second;
  auto rows = first.add(graph::parquet_scan({}));
  EXPECT_THROW(second.add(graph::discard_sink(), rows), cudf::logic_error);
  EXPECT_THROW(static_cast<void>(first.build()), cudf::logic_error);
}

TEST(ActorGraph, RejectsMutationDuringCollectiveReservation)
{
  graph::actor_graph_builder builder;
  auto rows = builder.add(graph::parquet_scan({}));
  builder.add(graph::discard_sink(), rows);
  EXPECT_THROW(static_cast<void>(builder.build([&](auto) {
                 builder.add(graph::discard_sink(), rows);
                 return graph::collective_ids{};
               })),
               cudf::logic_error);
  EXPECT_THROW(static_cast<void>(builder.build([&](auto) {
                 static_cast<void>(builder.build());
                 return graph::collective_ids{};
               })),
               cudf::logic_error);
  EXPECT_NO_THROW(static_cast<void>(builder.build()));
}

TEST(ActorGraph, MetadataFirstFanoutPreservesChunks)
{
  temp_directory temp{"actor_graph_metadata"};
  auto const path  = std::filesystem::path{temp.path()};
  auto const input = path / "in.parquet";
  write_input(input);

  graph::actor_graph_builder builder;
  auto rows      = builder.add(graph::parquet_scan({input.string()}));
  auto duplicate = graph::map(
    [](auto table, auto stream, auto mr) {
      auto projected = cudf::table_view{{table.column(0), table.column(0)}};
      return std::make_unique<cudf::table>(projected, stream, mr);
    },
    [](auto bytes) { return 2 * bytes; },
    [](auto metadata) {
      EXPECT_EQ(metadata.local_count, 2);
      return metadata;
    });
  auto output = builder.add(std::move(duplicate), rows);
  builder.add(graph::parquet_directory_sink(path / "first", {"left", "right"}), output);
  builder.add(graph::parquet_directory_sink(path / "second", {"left", "right"}), output);
  builder.build({}, graph::metadata_mode::SINGLE_MESSAGE_FIRST).run();

  for (auto const& name : {"part-0.parquet", "part-1.parquet"}) {
    auto first  = cudf::io::read_parquet(cudf::io::parquet_reader_options::builder(
      cudf::io::source_info{(path / "first" / name).string()}));
    auto second = cudf::io::read_parquet(cudf::io::parquet_reader_options::builder(
      cudf::io::source_info{(path / "second" / name).string()}));
    ASSERT_EQ(first.tbl->num_columns(), 2);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(first.tbl->view().column(0), first.tbl->view().column(1));
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(first.tbl->view(), second.tbl->view());
  }
}

TEST(ActorGraph, UsesCallerRuntimeOptions)
{
  graph::actor_graph_builder builder;
  auto rows =
    builder.add(graph::source_actor{[](graph::actor_io io) -> rapidsmpf::streaming::Actor {
      auto configured = io.context->options();
      EXPECT_EQ(
        configured.get<std::uint32_t>("num_streaming_threads", [](auto const&) { return 0; }), 2);
      co_return;
    }});
  builder.add(graph::discard_sink(), rows);
  rapidsmpf::config::Options options;
  options.insert_if_absent("num_streaming_threads", "2");
  builder.build().run(std::move(options));
}

#ifdef CUDF_STREAMING_TEST_QUENT
TEST(ActorGraph, WritesNativeQuentTrace)
{
  temp_directory temp{"actor_graph_quent"};
  auto const path  = std::filesystem::path{temp.path()};
  auto const input = path / "in.parquet";
  write_input(input);
  auto source   = graph::parquet_scan({input.string()});
  source.origin = {"Scan", {"scan"}};
  graph::actor_graph_builder builder;
  auto rows = builder.add(std::move(source));
  builder.add(graph::discard_sink(), rows);
  auto trace = graph::trace_to_quent({graph::quent_export::NDJSON, path.string(), {}});
  builder.build().run({}, trace.get());
  trace.reset();

  auto completed       = false;
  auto scan_statistics = false;
  for (auto const& entry : std::filesystem::recursive_directory_iterator(path)) {
    if (entry.path().extension() != ".ndjson") { continue; }
    auto const entity = entry.path().parent_path().filename();
    if (entity != "Query" && entity != "Operator") { continue; }
    std::ifstream file{entry.path()};
    for (std::string line; std::getline(file, line);) {
      if (entity == "Query" && line.find("\"Completed\"") != std::string::npos) {
        completed = true;
      }
      if (entity == "Operator" && line.find("\"Statistics\"") != std::string::npos &&
          line.find("\"output_rows\":7,") != std::string::npos) {
        scan_statistics = true;
      }
    }
  }
  EXPECT_TRUE(completed);
  EXPECT_TRUE(scan_statistics);
}
#endif

TEST(ActorGraph, RejectsOutOfRangeCollectiveCounts)
{
  graph::actor_graph_builder builder;
  auto source                = graph::parquet_scan({});
  source.collective_id_count = std::numeric_limits<std::size_t>::max();
  auto sink                  = graph::discard_sink();
  sink.collective_id_count   = 1;
  builder.add(std::move(sink), builder.add(std::move(source)));
  bool called = false;
  EXPECT_THROW(static_cast<void>(builder.build([&](auto) {
                 called = true;
                 return graph::collective_ids{};
               })),
               cudf::logic_error);
  EXPECT_FALSE(called);
}

TEST(ActorGraph, FailureStopsFanout)
{
  temp_directory temp{"actor_graph_failure"};
  auto const path  = std::filesystem::path{temp.path()};
  auto const input = path / "in.parquet";
  write_input(input);

  graph::actor_graph_builder builder;
  auto rows   = builder.add(graph::parquet_scan({input.string()}));
  auto failed = builder.add(graph::map(
                              [](auto, auto, auto) -> std::unique_ptr<cudf::table> {
                                throw std::runtime_error("injected map failure");
                              },
                              [](auto) { return 0; }),
                            rows);
  builder.add(graph::discard_sink(), rows);
  builder.add(graph::parquet_directory_sink(path / "failed", {"key"}), failed);
  EXPECT_THROW(builder.build().run(), std::runtime_error);
  EXPECT_FALSE(std::filesystem::exists(path / "failed" / "part-0.parquet"));
  EXPECT_FALSE(std::filesystem::exists(path / "failed" / ".cudf-streaming-stage"));
}

TEST(ActorGraph, FailureCancelsPendingMemoryRequest)
{
  temp_directory temp{"actor_graph_memory_wait"};
  auto const input = std::filesystem::path{temp.path()} / "in.parquet";
  write_input(input);

  graph::actor_graph_builder builder;
  bool ran     = false;
  auto rows    = builder.add(graph::parquet_scan({input.string()}));
  auto waiting = builder.add(graph::map(
                               [&ran](auto, auto, auto) -> std::unique_ptr<cudf::table> {
                                 ran = true;
                                 throw std::runtime_error("map ran before reserving memory");
                               },
                               [](auto) { return std::size_t{1} << 50; }),
                             rows);
  auto failing = builder.add(graph::source_actor{fail_when_memory_is_pending});
  builder.add(graph::discard_sink(), waiting);
  builder.add(graph::discard_sink(), failing);
  try {
    builder.build().run();
    FAIL() << "The actor observing the pending reservation should fail the graph";
  } catch (std::runtime_error const& error) {
    EXPECT_STREQ(error.what(), "injected failure with a pending memory request");
  }
  EXPECT_FALSE(ran);
}

TEST(ActorGraph, CollectiveReservations)
{
  auto comm = GlobalEnvironment->comm_;
  std::latch overlap{2};
  auto br = rapidsmpf::BufferResource::create(cudf::get_current_device_resource_ref());
  rapidsmpf::OpID next_id{1};
  auto make_graph = [&](int marker, std::weak_ptr<int>& weak_lease) {
    graph::actor_graph_builder builder;
    auto rows =
      builder.add(graph::source_actor{[comm, marker, &overlap](graph::actor_io io) {
                                        return gather_markers(std::move(io), comm, marker, overlap);
                                      },
                                      2});
    builder.add(graph::discard_sink(), rows);
    builder.add(graph::discard_sink(), rows);
    return builder.build([&](auto counts) {
      agree_on_counts(comm, *br, counts);
      EXPECT_EQ(std::vector<std::size_t>(counts.begin(), counts.end()),
                (std::vector<std::size_t>{2, 0, 0, 0}));
      std::vector<rapidsmpf::OpID> ids(
        std::accumulate(counts.begin(), counts.end(), std::size_t{}));
      std::iota(ids.begin(), ids.end(), next_id);
      next_id += static_cast<rapidsmpf::OpID>(ids.size());
      auto lease = std::make_shared<int>();
      weak_lease = lease;
      return graph::collective_ids{std::move(ids), std::move(lease)};
    });
  };
  std::weak_ptr<int> first_lease, second_lease;
  auto first  = make_graph(10, first_lease);
  auto second = make_graph(20, second_lease);
  EXPECT_FALSE(first_lease.expired());
  EXPECT_FALSE(second_lease.expired());
  auto pending = std::async(std::launch::async, [&] { first.run(); });
  second.run();
  pending.get();
  EXPECT_TRUE(first_lease.expired());
  EXPECT_TRUE(second_lease.expired());
}

TEST(ActorGraph, RejectsInconsistentCollectiveDeclarations)
{
  auto comm = GlobalEnvironment->comm_;
  if (comm->nranks() == 1) { GTEST_SKIP() << "Needs multiple ranks"; }
  auto br = rapidsmpf::BufferResource::create(cudf::get_current_device_resource_ref());
  graph::actor_graph_builder builder;
  graph::source_actor source{[](graph::actor_io) -> rapidsmpf::streaming::Actor { co_return; },
                             comm->rank() == 0 ? 1UL : 2UL};
  builder.add(graph::discard_sink(), builder.add(std::move(source)));
  EXPECT_THROW(static_cast<void>(builder.build([&](auto counts) {
                 agree_on_counts(comm, *br, counts);
                 std::vector<rapidsmpf::OpID> ids(counts.front());
                 std::iota(ids.begin(), ids.end(), rapidsmpf::OpID{1});
                 return graph::collective_ids{std::move(ids), {}};
               })),
               cudf::logic_error);
}
