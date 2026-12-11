/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf/sorting.hpp>

#include <cudf_streaming/experimental/graph_tracing.hpp>
#include <cudf_streaming/experimental/table_actors.hpp>

#include <rapidsmpf/bootstrap/utils.hpp>
#include <rapidsmpf/config.hpp>

#ifdef CUDF_STREAMING_HAVE_UCXX
#include <rapidsmpf/bootstrap/ucxx.hpp>
#include <rapidsmpf/communicator/ucxx.hpp>
#include <rapidsmpf/progress_thread.hpp>
#endif

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace graph = cudf_streaming::experimental;

namespace {
auto open_trace(rapidsmpf::config::Options const& options, int ranks)
{
  auto const* destination = std::getenv("CUDF_STREAMING_QUENT_TRACE_DIR");
  auto const* collector   = std::getenv("CUDF_STREAMING_QUENT_COLLECTOR");
  if (!destination && !collector) { return std::unique_ptr<graph::graph_observer>{}; }
  if (destination && collector) { throw std::invalid_argument{"Choose one Quent destination"}; }
  graph::quent_options trace{
    collector ? graph::quent_export::COLLECTOR : graph::quent_export::NDJSON,
    collector ? collector : destination,
    {{"input", "Read input", {}},
     {"sort", "Sort rows", {"input"}},
     {"output", "Write output", {"sort"}}}};
  if (ranks > 1) {
#ifdef CUDF_STREAMING_HAVE_UCXX
    auto communicator =
      rapidsmpf::bootstrap::create_ucxx_comm(std::make_shared<rapidsmpf::ProgressThread>(),
                                             rapidsmpf::bootstrap::BackendType::AUTO,
                                             options,
                                             rapidsmpf::Logger::from_options(options));
    // This communicator is dedicated to Quent setup and completion.
    trace.spmd = graph::quent_spmd{std::move(communicator), 1, 2};
#else
    throw std::runtime_error{"Multi-rank Quent tracing requires UCXX support"};
#endif
  }
  return graph::trace_to_quent(std::move(trace));
}
}  // namespace

int main(int argc, char** argv)
try {
  if (argc < 4) {
    std::cerr << "usage: example_actor_graph OUTPUT_DIR COLUMN INPUT.parquet...\n";
    return 1;
  }

  bool const launched = rapidsmpf::bootstrap::is_running_with_rrun();
  auto const rank     = launched ? rapidsmpf::bootstrap::get_rank() : 0;
  auto const ranks    = launched ? rapidsmpf::bootstrap::get_nranks() : 1;
  std::vector<std::string> inputs;
  for (int i = 3 + rank; i < argc; i += ranks) {
    inputs.emplace_back(argv[i]);
  }

  graph::actor_graph_builder builder;
  auto scan   = graph::parquet_scan(std::move(inputs), {argv[2]});
  scan.origin = {"Parquet scan", {"input"}};
  auto rows   = builder.add(std::move(scan));
  auto sort   = graph::map(
    [](auto table, auto stream, auto mr) { return cudf::stable_sort(table, {}, {}, stream, mr); },
    [](auto input_bytes) { return 2 * input_bytes; });
  sort.origin       = {"Chunk sort", {"sort"}};
  auto sorted       = builder.add(std::move(sort), rows);
  auto const output = std::filesystem::path{argv[1]} / ("rank-" + std::to_string(rank));
  auto sink         = graph::parquet_directory_sink(output, {argv[2]});
  sink.origin       = {"Parquet sink", {"output"}};
  builder.add(std::move(sink), sorted);

  auto options = rapidsmpf::config::Options{rapidsmpf::config::get_environment_variables()};
  auto trace   = open_trace(options, ranks);
  builder.build().run(std::move(options), trace.get());
} catch (std::exception const& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
