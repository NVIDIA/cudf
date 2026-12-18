/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../environment.hpp"

#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/cudf_gtest.hpp>
#include <cudf_test/file_utilities.hpp>
#include <cudf_test/table_utilities.hpp>

#include <cudf/io/parquet.hpp>
#include <cudf/sorting.hpp>
#include <cudf/utilities/bit.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cudf_streaming/detail/actor_graph_bindings.hpp>
#include <cudf_streaming/experimental/join_actors.hpp>
#include <cudf_streaming/experimental/table_actors.hpp>
#include <cudf_streaming/table_chunk.hpp>

#ifdef CUDF_STREAMING_TEST_QUENT
#include <cudf_streaming/experimental/graph_tracing.hpp>

#include <fstream>
#endif

#include <rapidsmpf/coll/allgather.hpp>
#include <rapidsmpf/communicator/logger.hpp>
#include <rapidsmpf/config.hpp>
#include <rapidsmpf/streaming/core/context.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <future>
#include <latch>
#include <limits>
#include <numeric>
#include <optional>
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

using join_row = std::array<int, 4>;

std::vector<join_row> read_join_parts(std::filesystem::path const& output)
{
  std::vector<std::string> files;
  for (auto const& entry : std::filesystem::directory_iterator(output)) {
    if (entry.path().extension() == ".parquet") { files.push_back(entry.path().string()); }
  }
  if (files.empty()) { return {}; }
  auto table =
    cudf::io::read_parquet(cudf::io::parquet_reader_options::builder(cudf::io::source_info{files}));
  auto const view = table.tbl->view();
  EXPECT_EQ(view.num_columns(), 4);
  if (view.num_columns() != 4) { return {}; }
  std::vector<join_row> rows(view.num_rows());
  for (cudf::size_type col = 0; col < view.num_columns(); ++col) {
    auto const [values, mask] = cudf::test::to_host<int>(view.column(col));
    for (cudf::size_type row = 0; row < view.num_rows(); ++row) {
      rows[row][col] = mask.empty() || cudf::bit_is_set(mask.data(), row) ? values[row] : -1;
    }
  }
  return rows;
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
    auto message = co_await io.input()->receive();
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

TEST(ActorGraph, TableActorsComposeWithGenericBuilder)
{
  temp_directory temp{"generic_actor_graph"};
  auto const path  = std::filesystem::path{temp.path()};
  auto const input = path / "in.parquet";
  write_input(input);

  graph::generic::actor_graph_builder builder;
  auto rows   = builder.add(graph::as_actor_spec(graph::parquet_scan({input.string()})));
  auto sorted = builder.add(graph::as_actor_spec(sort_chunk()), rows);
  builder.add(graph::as_actor_spec(graph::parquet_directory_sink(path / "sorted", {"key"})),
              sorted);
  auto plan = builder.build();
  rapidsmpf::config::Options options;
  auto context = rapidsmpf::streaming::Context::from_options(
    cudf::get_current_device_resource_ref(), rapidsmpf::Logger::from_options(options), options);
  plan.run(context);

  ints first{4, 5, 8};
  ints second{1, 2, 3, 6};
  std::array<cudf::column_view, 2> expected{first, second};
  for (std::size_t i = 0; i < expected.size(); ++i) {
    auto result =
      cudf::io::read_parquet(cudf::io::parquet_reader_options::builder(cudf::io::source_info{
        (path / "sorted" / ("part-" + std::to_string(i) + ".parquet")).string()}));
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result.tbl->view().column(0), expected[i]);
  }
}

TEST(ActorGraph, CustomActorCanDrainSharedInputsSequentially)
{
  temp_directory temp{"actor_graph_sequential"};
  auto const input = std::filesystem::path{temp.path()} / "in.parquet";
  write_input(input);
  graph::actor_graph_builder builder;
  auto rows  = builder.add(graph::parquet_scan({input.string()}));
  auto relay = graph::binary_transform_actor{
    [](graph::actor_io io) -> rapidsmpf::streaming::Actor {
      std::vector<std::uint64_t> first, second;
      while (auto incoming = co_await graph::receive_chunk(*io.inputs[0])) {
        first.push_back(incoming->sequence);
        if (!(co_await graph::send_chunk(
              *io.output, incoming->sequence, std::move(incoming->chunk)))) {
          co_return;
        }
      }
      while (auto incoming = co_await graph::receive_chunk(*io.inputs[1])) {
        second.push_back(incoming->sequence);
      }
      EXPECT_EQ(first, (std::vector<std::uint64_t>{0, 1}));
      EXPECT_EQ(first, second);
    },
    {.metadata = {graph::metadata_mode::NO_MESSAGES}}};
  builder.add(graph::discard_sink(), builder.add(std::move(relay), rows, rows));
  builder.build().run();
}

TEST(ActorGraph, BoundsOnlyFanoutWithProvenDrainingBranches)
{
  rapidsmpf::config::Options options;
  auto context = rapidsmpf::streaming::Context::from_options(
    cudf::get_current_device_resource_ref(), rapidsmpf::Logger::from_options(options), options);
  auto policies = [&](graph::actor_graph const& built) {
    auto wiring = graph::detail::actor_graph_access::wire(built, *context);
    std::vector<bool> bounded;
    for (auto const& fanout : wiring.fanouts) {
      bounded.push_back(fanout.bounded);
    }
    return bounded;
  };
  auto copy = [] {
    return graph::map(
      [](auto table, auto stream, auto mr) {
        return std::make_unique<cudf::table>(table, stream, mr);
      },
      [](auto input_bytes) { return input_bytes; },
      [](auto metadata) { return metadata; });
  };
  auto noop       = [](graph::actor_io) -> rapidsmpf::streaming::Actor { co_return; };
  auto const both = graph::actor_requirements{
    .metadata = {graph::metadata_mode::NO_MESSAGES, graph::metadata_mode::MESSAGE_BEFORE}};

  for (auto mode : {graph::metadata_mode::NO_MESSAGES, graph::metadata_mode::MESSAGE_BEFORE}) {
    for (bool unknown : {false, true}) {
      graph::actor_graph_builder builder;
      auto rows  = builder.add(graph::parquet_scan({}));
      auto left  = builder.add(copy(), rows);
      auto right = builder.add(copy(), rows);
      builder.add(graph::discard_sink(), left);
      builder.add(graph::discard_sink(), left);
      builder.add(unknown ? graph::sink_actor{noop, both} : graph::discard_sink(), right);
      EXPECT_EQ(policies(builder.build({}, mode)), (std::vector<bool>{!unknown, true}));
    }

    graph::actor_graph_builder builder;
    auto rows   = builder.add(graph::parquet_scan({}));
    auto left   = builder.add(copy(), rows);
    auto right  = builder.add(copy(), rows);
    auto merged = builder.add(graph::binary_transform_actor{noop, both}, left, right);
    builder.add(graph::discard_sink(), merged);
    EXPECT_EQ(policies(builder.build({}, mode)), (std::vector<bool>{false}));
  }
}

TEST(ActorGraph, RejectsInvalidWiring)
{
  graph::actor_graph_builder first, second;
  auto rows = first.add(graph::parquet_scan({}));
  EXPECT_THROW(second.add(graph::discard_sink(), rows), std::logic_error);
  EXPECT_THROW(static_cast<void>(first.build()), std::logic_error);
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
               std::logic_error);
  EXPECT_THROW(static_cast<void>(builder.build([&](auto) {
                 static_cast<void>(builder.build());
                 return graph::collective_ids{};
               })),
               std::logic_error);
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
  builder.build({}, graph::metadata_mode::MESSAGE_BEFORE).run();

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
  auto source                             = graph::parquet_scan({});
  source.requirements.collective_id_count = std::numeric_limits<std::size_t>::max();
  auto sink                               = graph::discard_sink();
  sink.requirements.collective_id_count   = 1;
  builder.add(std::move(sink), builder.add(std::move(source)));
  bool called = false;
  EXPECT_THROW(static_cast<void>(builder.build([&](auto) {
                 called = true;
                 return graph::collective_ids{};
               })),
               std::logic_error);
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
                                      {.collective_id_count = 2}});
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
                             {.collective_id_count = comm->rank() == 0 ? 1UL : 2UL}};
  builder.add(graph::discard_sink(), builder.add(std::move(source)));
  EXPECT_THROW(static_cast<void>(builder.build([&](auto counts) {
                 agree_on_counts(comm, *br, counts);
                 std::vector<rapidsmpf::OpID> ids(counts.front());
                 std::iota(ids.begin(), ids.end(), rapidsmpf::OpID{1});
                 return graph::collective_ids{std::move(ids), {}};
               })),
               std::logic_error);
}

TEST(ActorGraph, DistributedStaticJoins)
{
  auto comm = GlobalEnvironment->comm_;
  auto br   = rapidsmpf::BufferResource::create(cudf::get_current_device_resource_ref());
  temp_directory temp{"actor_graph_join"};
  auto const path     = std::filesystem::path{temp.path()};
  auto write_relation = [&](std::string const& name, int rank, ints keys, ints values) {
    std::vector<std::string> files;
    if (comm->rank() == rank) {
      auto const file = (path / name).string();
      cudf::io::write_parquet(cudf::io::parquet_writer_options::builder(
        cudf::io::sink_info{file}, cudf::table_view{{keys, values}}));
      files.push_back(file);
    }
    return files;
  };
  auto const left = write_relation(
    "left.parquet", 0, ints{{1, 1, 2, 0}, {true, true, true, false}}, ints{10, 11, 20, 40});
  auto const right = write_relation("right.parquet",
                                    std::min(1, comm->nranks() - 1),
                                    ints{100, 101, 300, 400},
                                    ints{{1, 1, 3, 0}, {true, true, true, false}});
  rapidsmpf::OpID next_id{10};

  auto check = [&](graph::join_kind kind, std::optional<graph::broadcast_side> broadcast) {
    auto const output = path / ("joined-" + std::to_string(next_id));
    graph::actor_graph_builder builder;
    auto lhs = builder.add(graph::parquet_scan(left));
    auto rhs = builder.add(graph::parquet_scan(right));
    if (!broadcast) {
      lhs = builder.add(graph::hash_shuffle(comm, {0}), lhs);
      rhs = builder.add(graph::hash_shuffle(comm, {1}), rhs);
    } else if (*broadcast == graph::broadcast_side::LEFT) {
      lhs = builder.add(graph::allgather(comm), lhs);
    } else {
      rhs = builder.add(graph::allgather(comm), rhs);
    }
    lhs         = builder.add(graph::transform_actor{spill_chunks}, lhs);
    rhs         = builder.add(graph::transform_actor{spill_chunks}, rhs);
    auto joined = builder.add(broadcast ? graph::join_broadcasted({0}, {1}, kind, *broadcast)
                                        : graph::join_partitioned({0}, {1}, kind),
                              lhs,
                              rhs);
    builder.add(graph::parquet_directory_sink(output, {"left_key", "left", "right", "right_key"}),
                joined);
    builder
      .build([&](auto counts) {
        auto const total = std::accumulate(counts.begin(), counts.end(), std::size_t{});
        EXPECT_EQ(total, broadcast ? 1 : 2);
        std::vector<rapidsmpf::OpID> ids(total);
        std::iota(ids.begin(), ids.end(), next_id);
        next_id += static_cast<rapidsmpf::OpID>(total);
        return graph::collective_ids{std::move(ids), {}};
      })
      .run();

    auto const local_rows = read_join_parts(output);
    std::vector<std::uint8_t> bytes(local_rows.size() * sizeof(join_row));
    if (!bytes.empty()) { std::memcpy(bytes.data(), local_rows.data(), bytes.size()); }
    std::vector<join_row> actual;
    for (auto const& contribution : gather_metadata(comm, *br, next_id++, std::move(bytes))) {
      auto const& payload = *contribution.metadata;
      auto const offset   = actual.size();
      actual.resize(offset + payload.size() / sizeof(join_row));
      if (!payload.empty()) { std::memcpy(actual.data() + offset, payload.data(), payload.size()); }
    }
    std::vector<join_row> expected{
      {1, 10, 100, 1}, {1, 10, 101, 1}, {1, 11, 100, 1}, {1, 11, 101, 1}};
    if (kind == graph::join_kind::LEFT) {
      expected.push_back({2, 20, -1, -1});
      expected.push_back({-1, 40, -1, -1});
    }
    if (kind == graph::join_kind::RIGHT) {
      expected.push_back({-1, -1, 300, 3});
      expected.push_back({-1, -1, 400, -1});
    }
    std::ranges::sort(actual);
    std::ranges::sort(expected);
    EXPECT_EQ(actual, expected);
  };

  check(graph::join_kind::INNER, std::nullopt);
  check(graph::join_kind::LEFT, std::nullopt);
  check(graph::join_kind::RIGHT, std::nullopt);
  check(graph::join_kind::INNER, graph::broadcast_side::RIGHT);
  check(graph::join_kind::LEFT, graph::broadcast_side::RIGHT);
  check(graph::join_kind::RIGHT, graph::broadcast_side::LEFT);
}

TEST(ActorGraph, RejectsUnsupportedJoinConfiguration)
{
  EXPECT_THROW(static_cast<void>(graph::join_broadcasted(
                 {0}, {0}, graph::join_kind::LEFT, graph::broadcast_side::LEFT)),
               std::logic_error);
  graph::actor_graph_builder builder;
  auto lhs    = builder.add(graph::parquet_scan({}));
  auto rhs    = builder.add(graph::parquet_scan({}));
  auto joined = builder.add(graph::join_partitioned({0}, {0}, graph::join_kind::INNER), lhs, rhs);
  builder.add(graph::discard_sink(), joined);
  EXPECT_THROW(static_cast<void>(builder.build({}, graph::metadata_mode::MESSAGE_BEFORE)),
               std::logic_error);

  graph::actor_graph_builder map_builder;
  auto rows = map_builder.add(graph::parquet_scan({}));
  auto mapped =
    map_builder.add(graph::map([](auto, auto, auto) { return std::unique_ptr<cudf::table>{}; },
                               [](auto bytes) { return bytes; }),
                    rows);
  map_builder.add(graph::discard_sink(), mapped);
  EXPECT_THROW(static_cast<void>(map_builder.build({}, graph::metadata_mode::MESSAGE_BEFORE)),
               std::logic_error);
}
