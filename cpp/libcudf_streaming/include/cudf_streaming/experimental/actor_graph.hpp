/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <rapidsmpf/communicator/communicator.hpp>
#include <rapidsmpf/streaming/experimental/graph.hpp>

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
using graph_connections = rapidsmpf::streaming::experimental::graph_connections;
}  // namespace detail

namespace generic        = rapidsmpf::streaming::experimental;
using metadata_mode      = generic::metadata_mode;
using metadata_modes     = generic::metadata_modes;
using input_progress     = generic::input_progress;
using actor_requirements = generic::actor_requirements;
using data_reference     = generic::data_reference;
class actor_graph_builder;
class graph_observer;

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

/**
 * @brief Adapt a table actor for use with the RapidsMPF builder.
 *
 * The table builder remains available when table graph tracing is required.
 * @param actor Table actor specification.
 * @return A RapidsMPF specification with the same channels and requirements.
 */
template <std::size_t NumInputs, bool HasOutput>
[[nodiscard]] generic::actor_spec as_actor_spec(actor_spec<NumInputs, HasOutput> actor)
{
  return {.factory =
            [factory = std::move(actor.factory)](generic::actor_io io) {
              return factory({std::move(io.context),
                              std::move(io.inputs),
                              io.output(),
                              io.collective_ids,
                              io.metadata});
            },
          .input_count  = NumInputs,
          .output_count = HasOutput ? 1 : 0,
          .requirements = std::move(actor.requirements)};
}

using collective_ids         = generic::collective_ids;
using reserve_collective_ids = generic::reserve_collective_ids;

class actor_graph {
 public:
  void run();
  // Create an execution context owned by this run, with the caller's runtime options.
  void run(rapidsmpf::config::Options options, graph_observer* observer = nullptr);

 private:
  friend class actor_graph_builder;
  friend struct detail::actor_graph_access;
  [[nodiscard]] detail::graph_connections wire(rapidsmpf::streaming::Context const& context) const;
  using fanout_kind = generic::fanout_kind;
  struct node {
    actor_factory factory;
    std::vector<std::size_t> inputs;
    bool has_output;
    actor_origin origin{};
    fanout_kind fanout = fanout_kind::NONE;
  };
  actor_graph(std::vector<node> nodes, generic::graph_plan plan);

  std::vector<node> _nodes;
  generic::graph_plan _plan;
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
  data_reference add_native(actor_factory factory,
                            std::span<data_reference const* const> inputs,
                            bool has_output,
                            actor_requirements requirements,
                            actor_origin origin);
  generic::actor_graph_builder _builder;
  std::vector<actor_graph::node> _nodes;
};

}  // namespace cudf_streaming::experimental
