/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>

#include <cudf_streaming/channel_metadata.hpp>

#include <rmm/resource_ref.hpp>

#include <cuda/stream>

#include <rapidsmpf/communicator/communicator.hpp>
#include <rapidsmpf/streaming/core/actor.hpp>

#include <atomic>
#include <exception>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace rapidsmpf::streaming {
class Channel;
class Context;
}  // namespace rapidsmpf::streaming

namespace rapidsmpf::config {
class Options;
}

namespace cudf_streaming::experimental {

namespace detail {
struct actor_graph_access;
struct graph_connections;
}  // namespace detail

enum class metadata_mode { NO_MESSAGES, SINGLE_MESSAGE_FIRST };

class actor_graph_builder;
class graph_observer;

class data_reference {
 public:
  data_reference(data_reference const&)            = default;
  data_reference& operator=(data_reference const&) = default;

 private:
  friend class actor_graph_builder;
  data_reference(std::shared_ptr<char const> owner, std::size_t port);
  std::shared_ptr<char const> _owner;
  std::size_t _port;
};

struct actor_io {
  std::shared_ptr<rapidsmpf::streaming::Context> context;
  std::shared_ptr<rapidsmpf::streaming::Channel> input;
  std::shared_ptr<rapidsmpf::streaming::Channel> output;
  std::span<rapidsmpf::OpID const> collective_ids;
  metadata_mode metadata = metadata_mode::NO_MESSAGES;
  graph_observer* observer{};
  std::size_t actor_index{};
};

using actor_factory = std::function<rapidsmpf::streaming::Actor(actor_io)>;

struct actor_origin {
  std::string name;
  std::vector<std::string> logical_node_ids;
};

template <bool HasInput, bool HasOutput>
struct actor_spec {
  actor_factory factory;
  std::size_t collective_id_count = 0;
  actor_origin origin{};
};

using source_actor    = actor_spec<false, true>;
using transform_actor = actor_spec<true, true>;
using sink_actor      = actor_spec<true, false>;

struct collective_ids {
  std::vector<rapidsmpf::OpID> ids;
  std::shared_ptr<void> lease;
};

// The execution scope coordinates reservations and setup failure with other
// ranks. Counts are in graph order, including actors that use no collectives.
using reserve_collective_ids = std::function<collective_ids(std::span<std::size_t const>)>;

class actor_graph {
 public:
  void run();
  // Create an execution context owned by this run, with the caller's runtime options.
  void run(rapidsmpf::config::Options options, graph_observer* observer = nullptr);

 private:
  friend class actor_graph_builder;
  friend struct detail::actor_graph_access;
  [[nodiscard]] detail::graph_connections wire(rapidsmpf::streaming::Context const& context) const;
  struct node {
    actor_factory factory;
    std::optional<std::size_t> input;
    bool has_output;
    std::size_t id_count;
    actor_origin origin{};
  };
  actor_graph(std::vector<node> nodes, collective_ids ids, metadata_mode metadata);

  std::vector<node> _nodes;
  collective_ids _ids;
  metadata_mode _metadata;
  std::atomic<bool> _started{false};
};

class actor_graph_builder {
 public:
  actor_graph_builder()                                      = default;
  actor_graph_builder(actor_graph_builder const&)            = delete;
  actor_graph_builder& operator=(actor_graph_builder const&) = delete;
  [[nodiscard]] data_reference add(source_actor actor);
  [[nodiscard]] data_reference add(transform_actor actor, data_reference const& input);
  void add(sink_actor actor, data_reference const& input);
  [[nodiscard]] actor_graph build(reserve_collective_ids reserve = {},
                                  metadata_mode metadata         = metadata_mode::NO_MESSAGES);

 private:
  friend struct detail::actor_graph_access;
  [[nodiscard]] data_reference add_external(data_reference const* input,
                                            bool has_output,
                                            std::size_t collective_id_count);
  std::size_t add_node(actor_graph::node node);
  std::size_t port(data_reference const& input) const;
  std::shared_ptr<char const> _identity = std::make_shared<char>();
  std::vector<actor_graph::node> _nodes;
};

using table_udf                 = std::function<std::unique_ptr<cudf::table>(
  cudf::table_view, cuda::stream_ref, rmm::device_async_resource_ref)>;
using table_udf_memory_estimate = std::function<std::size_t(std::size_t input_bytes)>;
using metadata_transform        = std::function<channel_metadata(channel_metadata)>;

[[nodiscard]] source_actor parquet_scan(std::vector<std::string> paths,
                                        std::vector<std::string> columns = {});
// A UDF enqueues work on the supplied stream and does not retain the input view.
// The estimate covers output and temporary storage. The actor adds the cost of reloading input.
// In metadata-first mode, transform the incoming metadata before running the UDF.
[[nodiscard]] transform_actor map(table_udf udf,
                                  table_udf_memory_estimate estimate,
                                  metadata_transform transform_metadata = {});
[[nodiscard]] sink_actor parquet_directory_sink(std::filesystem::path directory,
                                                std::vector<std::string> column_names);
[[nodiscard]] sink_actor discard_sink();

}  // namespace cudf_streaming::experimental
