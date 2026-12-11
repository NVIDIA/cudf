/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <rapidsmpf/communicator/communicator.hpp>
#include <rapidsmpf/streaming/core/actor.hpp>

#include <array>
#include <atomic>
#include <cstddef>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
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
enum class metadata_support { BOTH, NO_MESSAGES, SINGLE_MESSAGE_FIRST };

// Progress guarantees for unary actors, including initial metadata and EOF.
// Neither guarantee allows waiting on work from a sibling branch.
enum class input_progress {
  UNSPECIFIED,
  // Emits one output chunk per input chunk before requesting the next input.
  // Keeps draining while its output can advance, or closes its input.
  CHUNKWISE,
  // Drains or closes its input even if its output remains unread.
  DRAIN_FIRST
};

struct actor_requirements {
  std::size_t collective_id_count = 0;
  metadata_support metadata       = metadata_support::NO_MESSAGES;
  input_progress progress         = input_progress::UNSPECIFIED;
};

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
  std::vector<std::shared_ptr<rapidsmpf::streaming::Channel>> inputs;
  std::shared_ptr<rapidsmpf::streaming::Channel> output;
  std::span<rapidsmpf::OpID const> collective_ids;
  metadata_mode metadata = metadata_mode::NO_MESSAGES;
  graph_observer* observer{};
  std::size_t actor_index{};

  [[nodiscard]] auto const& input() const { return inputs.at(0); }
};

using actor_factory = std::function<rapidsmpf::streaming::Actor(actor_io)>;

struct actor_origin {
  std::string name;
  std::vector<std::string> logical_node_ids;
};

template <std::size_t NumInputs, bool HasOutput>
struct actor_spec {
  actor_factory factory;
  actor_requirements requirements{};
  actor_origin origin{};
};

using source_actor           = actor_spec<0, true>;
using transform_actor        = actor_spec<1, true>;
using binary_transform_actor = actor_spec<2, true>;
using sink_actor             = actor_spec<1, false>;

struct collective_ids {
  std::vector<rapidsmpf::OpID> ids;
  std::shared_ptr<void> lease;
};

// The execution scope coordinates reservations and setup failure with other
// ranks. Counts are in graph order, including automatically inserted fanout actors.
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
  enum class fanout_kind { NONE, BOUNDED, UNBOUNDED };
  struct node {
    actor_factory factory;
    std::vector<std::size_t> inputs;
    bool has_output;
    actor_requirements requirements{};
    actor_origin origin{};
    fanout_kind fanout = fanout_kind::NONE;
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
  [[nodiscard]] data_reference add(binary_transform_actor actor,
                                   data_reference const& left,
                                   data_reference const& right);
  void add(sink_actor actor, data_reference const& input);
  template <std::size_t NumInputs, bool HasOutput>
  auto add(actor_spec<NumInputs, HasOutput> actor,
           std::array<data_reference, NumInputs> const& inputs)
  {
    std::array<data_reference const*, NumInputs> ports{};
    for (std::size_t i = 0; i < NumInputs; ++i) {
      ports[i] = &inputs[i];
    }
    auto out = add_native(
      std::move(actor.factory), ports, HasOutput, actor.requirements, std::move(actor.origin));
    if constexpr (HasOutput) { return out; }
  }
  [[nodiscard]] actor_graph build(reserve_collective_ids reserve = {},
                                  metadata_mode metadata         = metadata_mode::NO_MESSAGES);

 private:
  friend struct detail::actor_graph_access;
  [[nodiscard]] data_reference add_external(std::span<data_reference const* const> inputs,
                                            bool has_output,
                                            actor_requirements requirements);
  data_reference add_native(actor_factory factory,
                            std::span<data_reference const* const> inputs,
                            bool has_output,
                            actor_requirements requirements,
                            actor_origin origin);
  data_reference register_actor(actor_factory factory,
                                std::span<data_reference const* const> inputs,
                                bool has_output,
                                actor_requirements requirements,
                                actor_origin origin = {});
  std::size_t port(data_reference const& input) const;
  std::shared_ptr<char const> _identity = std::make_shared<char>();
  std::vector<actor_graph::node> _nodes;
  bool _reserving_collective_ids = false;
};

}  // namespace cudf_streaming::experimental
