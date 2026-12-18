/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cudf_streaming/experimental/actor_graph.hpp>
#include <cudf_streaming/experimental/table_actors.hpp>

namespace cudf_streaming::experimental::detail {

struct actor_graph_access {
  static auto wire(actor_graph const& graph, rapidsmpf::streaming::Context const& context)
  {
    return graph.wire(context);
  }
};

[[nodiscard]] actor_factory make_fanout(
  std::vector<std::shared_ptr<rapidsmpf::streaming::Channel>> outputs, bool bounded);

using chunk_udf = std::function<std::unique_ptr<table_chunk>(table_chunk, actor_io const&)>;

[[nodiscard]] transform_actor make_chunk_map(chunk_udf udf,
                                             table_udf_memory_estimate estimate,
                                             metadata_transform transform_metadata);

void require_default_device();

}  // namespace cudf_streaming::experimental::detail
