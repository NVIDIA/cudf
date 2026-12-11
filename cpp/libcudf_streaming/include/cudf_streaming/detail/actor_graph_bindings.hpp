/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cudf_streaming/experimental/actor_graph.hpp>
#include <cudf_streaming/experimental/table_actors.hpp>

namespace cudf_streaming::experimental::detail {

struct actor_ports {
  std::vector<std::shared_ptr<rapidsmpf::streaming::Channel>> inputs;
  std::shared_ptr<rapidsmpf::streaming::Channel> output;
  std::vector<rapidsmpf::OpID> collective_ids;
};

struct fanout_ports {
  std::shared_ptr<rapidsmpf::streaming::Channel> input;
  std::vector<std::shared_ptr<rapidsmpf::streaming::Channel>> outputs;
  std::size_t index;
  bool bounded;
};

struct graph_connections {
  std::vector<actor_ports> actors;
  std::vector<fanout_ports> fanouts;
  std::vector<std::shared_ptr<rapidsmpf::streaming::Channel>> channels;
};

struct actor_graph_access {
  static auto wire(actor_graph const& graph, rapidsmpf::streaming::Context const& context)
  {
    return graph.wire(context);
  }

  static auto add_external(actor_graph_builder& builder,
                           std::span<data_reference const* const> inputs,
                           bool has_output,
                           actor_requirements requirements)
  {
    return builder.add_external(inputs, has_output, requirements);
  }
};

[[nodiscard]] constexpr bool supports_metadata(metadata_support support, metadata_mode mode)
{
  return support == metadata_support::BOTH ||
         (support == metadata_support::NO_MESSAGES && mode == metadata_mode::NO_MESSAGES) ||
         (support == metadata_support::SINGLE_MESSAGE_FIRST &&
          mode == metadata_mode::SINGLE_MESSAGE_FIRST);
}

[[nodiscard]] actor_factory make_fanout(
  std::vector<std::shared_ptr<rapidsmpf::streaming::Channel>> outputs, bool bounded);
[[nodiscard]] rapidsmpf::streaming::Actor bind_native_actor(actor_factory factory, actor_io io);

using chunk_udf = std::function<std::unique_ptr<table_chunk>(table_chunk, actor_io const&)>;

[[nodiscard]] transform_actor make_chunk_map(chunk_udf udf,
                                             table_udf_memory_estimate estimate,
                                             metadata_transform transform_metadata);

void require_default_device();

}  // namespace cudf_streaming::experimental::detail
