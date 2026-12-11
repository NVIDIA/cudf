/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cudf_streaming/experimental/actor_graph.hpp>

#include <chrono>
#include <cstdint>
#include <exception>

namespace cudf_streaming::experimental {

struct graph_actor_info {
  actor_origin origin;
  std::optional<std::size_t> input;
  bool has_output;
};

struct chunk_statistics {
  std::uint64_t bytes{};
  std::uint64_t rows{};
  std::uint64_t columns{};
};

struct logical_plan_node {
  std::string id;
  std::string name;
  std::vector<std::string> inputs;
};

enum class quent_export { NDJSON, COLLECTOR };

struct quent_spmd {
  // Use a dedicated communicator. A failed control collective can abort it.
  std::shared_ptr<rapidsmpf::Communicator> communicator;
  // Hold both distinct collective IDs until the run completes.
  rapidsmpf::OpID setup_id;
  rapidsmpf::OpID completion_id;
  // Negative waits for peers to finish or for the communicator to report failure.
  std::chrono::milliseconds completion_timeout{-1};
};

struct quent_options {
  quent_export exporter;
  std::string destination;
  std::vector<logical_plan_node> logical_plan;
  std::optional<quent_spmd> spmd{};
};

// The observer lives through run(); actor callbacks may run on different threads.
class graph_observer {
 public:
  virtual ~graph_observer()                                                 = default;
  virtual void graph_started(rapidsmpf::streaming::Context const& context,
                             std::span<graph_actor_info const> actors)      = 0;
  virtual void actor_started(std::size_t actor) noexcept                    = 0;
  virtual void actor_finished(std::size_t actor,
                              actor_io const& io,
                              std::exception_ptr failure) noexcept          = 0;
  virtual void graph_finished(std::exception_ptr failure)                   = 0;
  virtual void chunk_started(std::size_t actor,
                             std::uint64_t sequence,
                             bool io,
                             std::optional<chunk_statistics> input,
                             std::optional<std::string> scan_task) noexcept = 0;
  virtual void chunk_finished(std::size_t actor,
                              chunk_statistics output,
                              std::exception_ptr failure) noexcept          = 0;
};

// Requires a build linked against the native Quent bridge. The observer flushes on destruction.
[[nodiscard]] std::unique_ptr<graph_observer> trace_to_quent(quent_options options);

}  // namespace cudf_streaming::experimental
