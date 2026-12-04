/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "benchmark.hpp"
#include "common_utils.hpp"

#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <rmm/mr/statistics_resource_adaptor.hpp>

#include <algorithm>
#include <format>
#include <iostream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

/**
 * @file neighbor_list.cpp
 *
 * @brief This example demonstrates the use of libcudf JIT/LTO user-defined functions (UDFs) in a
 * molecular-dynamics (MD) workload. MD codes compute the energy and forces of particles in a
 * periodic box from the particle pairs closer than a cutoff distance, called the neighbor list.
 *
 * The example finds these pairs with the cell-list method: particles are binned into cells at least
 * a cutoff wide, so only particles in the same or adjacent cells (the candidate pairs) can be
 * within the cutoff. It then keeps the candidates within the cutoff and sums the Lennard-Jones
 * energy of the kept pairs, the standard MD pair potential
 *
 * U(r) = 4 eps ((sigma / r)^12 - (sigma / r)^6): repulsive at short range, attractive beyond. This
 * filter + energy step is implemented four ways:
 *  - Chained libcudf primitives
 *  - JIT-compiled AST expressions
 *  - Fused JIT UDFs
 *  - Handwritten CUDA kernel
 *
 * Their results are checked against each other on the device, and their run times and peak memory
 * are compared.
 */

namespace {

/// Bytes per MiB, for reporting sizes
constexpr double bytes_per_mib = 1 << 20;

/**
 * @brief Tolerance on r^2 and energies for the position precision
 *
 * @param real Position type, FLOAT32 or FLOAT64
 * @return Relative tolerance
 */
double tolerance(cudf::data_type real) { return real.id() == cudf::type_id::FLOAT32 ? 1e-4 : 1e-9; }

/**
 * @brief Splits a comma-separated list of parquet file paths
 *
 * @param arg Comma-separated file paths
 * @return List of file paths
 */
std::vector<std::string> parse_inputs(std::string const& arg)
{
  std::vector<std::string> inputs;
  std::stringstream paths{arg};
  for (std::string path; std::getline(paths, path, ',');) {
    inputs.push_back(path);
  }
  return inputs;
}

/**
 * @brief Get the letters of the implementations to run from the keyword
 *
 * @param input keyword: one or more of A, B, C, D (e.g. BCD), or all (case insensitive)
 * @return Implementation letters
 */
std::string get_impls(std::string input)
{
  constexpr std::string_view all_impls = "ABCD";
  std::ranges::transform(input, input.begin(), ::toupper);
  if (input == "ALL") { return std::string{all_impls}; }
  CUDF_EXPECTS(
    not input.empty() and
      std::ranges::all_of(
        input, [&](char letter) { return all_impls.find(letter) != std::string_view::npos; }),
    "Implementation must be one or more of A, B, C, D, or all",
    std::invalid_argument);
  return input;
}

/**
 * @brief Function to print example usage and argument information.
 */
void inline print_usage()
{
  std::cout << std::format(
    "\nUsage: neighbor_list [--input <input>] [--iterations <N>] [--impl <impls>]\n"
    "                     [--full-shell <Y/N>] [--check-error <Y/N>]\n\n"
    "Input: comma-separated parquet files with FP32 or FP64 columns x, y, z\n"
    "       (default: particles.parquet)\n"
    "Implementations: one or more of A (chained primitives), B (jit ast), C (fused jit),\n"
    "         D (handwritten kernel), e.g. BCD, or all (default)\n\n"
    "Example usage: neighbor_list --input particles.parquet --iterations 5 --impl BCD\n\n");
}

/**
 * @brief Parses the keyword arguments
 *
 * @param argc Number of command line arguments
 * @param argv Command line arguments
 * @return Map of each keyword to its value, or its default if not given
 */
std::unordered_map<std::string, std::string> parse_args(int argc, char const** argv)
{
  // Keyword arguments and their defaults
  auto args = std::unordered_map<std::string, std::string>{{"--input", "particles.parquet"},
                                                           {"--iterations", "5"},
                                                           {"--impl", "all"},
                                                           {"--full-shell", "N"},
                                                           {"--check-error", "N"}};
  for (int i = 1; i < argc; i += 2) {
    // Print usage for `-h`, `--help`, an unknown keyword or a keyword without a value
    if (auto const key = std::string{argv[i]}; args.contains(key) and i + 1 < argc) {
      args[key] = argv[i + 1];
    } else {
      print_usage();
      throw std::invalid_argument("Invalid arguments");
    }
  }
  return args;
}

/**
 * @brief Generates the candidate pairs with the cell list: bins the particles into cells, finds
 * the neighbor cells of each cell and joins particles on them
 *
 * @param xyz Particle positions
 * @param params Box parameters
 * @param shell_kind Neighbor cell shell
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resources used to allocate the returned particles and pairs
 * @return Binned particles and their candidate pairs
 */
particle_system make_particle_system(cudf::table_view xyz,
                                     box_params const& params,
                                     shell shell_kind,
                                     cuda::stream_ref stream,
                                     cudf::memory_resources mr)
{
  particle_system system;
  system.particles     = bin_particles(xyz, params, stream, mr);
  auto const cell      = system.particles->view().column(cell_column);
  auto const neighbors = neighbor_cells(cell, params, shell_kind, stream, mr.as_temporary());
  system.candidates    = join_cells(cell, neighbors->view(), stream, mr);
  return system;
}

}  // namespace

/**
 * @brief Main for neighbor list example
 *
 * Command line parameters, all optional:
 * --input: comma-separated parquet file names/paths (default: "particles.parquet")
 * --iterations: hot iterations per implementation (default: 5)
 * --impl: one or more of A, B, C, D (e.g. BCD), or all (default: all)
 * --full-shell: search all 27 neighbor cells instead of 14 (default: N)
 * --check-error: move a particle outside the box and expect the binning UDF to report
 *   `out_of_box_error` instead of running the implementations (default: N)
 *
 * Example invocation from directory `cudf/cpp/examples/neighbor_list`:
 * ./build/neighbor_list --input particles.parquet --iterations 5 --impl all
 */
int main(int argc, char const** argv)
{
  auto args = parse_args(argc, argv);

  auto const input       = args["--input"];
  auto const reps        = std::stoi(args["--iterations"]);
  auto const impls_run   = get_impls(args["--impl"]);
  auto const shell_kind  = get_boolean(args["--full-shell"]) ? shell::full : shell::half;
  auto const check_error = get_boolean(args["--check-error"]);

  // Wrap the memory resource to record the peak memory of each implementation.
  auto constexpr is_pool_used = false;
  auto stats_mr = rmm::mr::statistics_resource_adaptor{create_memory_resource(is_pool_used)};
  cudf::set_current_device_resource(stats_mr);
  auto const mr = cudf::memory_resources{cudf::get_current_device_resource_ref()};
  auto stream   = cudf::get_default_stream();

  // Parse the input arguments
  auto const inputs = parse_inputs(input);

  if (check_error) {
    // Report an out-of-box particle through the binning UDF's user error code.
    auto const xyz = load_particles(inputs.front(), stream, mr);
    check_out_of_box(xyz->view(), box_params{xyz->num_rows()}, stream, mr);
    return 0;
  }

  // Bytes of one (home, neighbor) row pair
  constexpr double bytes_per_pair = 2 * sizeof(cudf::size_type);

  using impl_fn = result (*)(
    particle_system const&, box_params const&, shell, cuda::stream_ref, cudf::memory_resources);

  // Iterate over the input sources
  for (auto const& source : inputs) {
    // Load the particles from the input source
    auto const xyz = load_particles(source, stream, mr);

    // Get the number of particles and the box parameters
    auto const num_particles = xyz->num_rows();
    auto const params        = box_params{num_particles};
    auto const real          = xyz->get_column(0).type();
    auto const rel_tolerance = tolerance(real);

    // Generate the candidate pairs, shared by all implementations and not timed
    auto const system         = make_particle_system(xyz->view(), params, shell_kind, stream, mr);
    auto const num_candidates = system.candidates.home->size();

    std::cout << std::format(
      "\nInput: {} ({} particles, {})\n"
      "Neighbor cells: {} shell ({} of 27 per particle)\n"
      "Candidate pairs: {} ({:.2f} MB of indices)\n\n",
      source,
      num_particles,
      real.id() == cudf::type_id::FLOAT32 ? "FP32" : "FP64",
      shell_kind == shell::half ? "half" : "full",
      static_cast<int32_t>(shell_kind),
      num_candidates,
      num_candidates * bytes_per_pair / bytes_per_mib);

    std::array<std::pair<std::string_view, impl_fn>, 4> const implementations{{
      {"A chained primitives", run_neighbor_list<impl::chained_primitives>},
      {"B jit ast", run_neighbor_list<impl::jit_ast>},
      {"C fused jit", run_neighbor_list<impl::fused_jit>},
      {"D handwritten kernel", run_neighbor_list<impl::handwritten_kernel>},
    }};

    // Run only the selected implementations
    auto const selected = [&](std::string_view name) {
      return impls_run.find(name.front()) != std::string::npos;
    };

    std::cout << std::format("{:<22}{:>11}{:>11}{:>10}{:>11}{:>11}\n",
                             "implementation",
                             "pairs",
                             "cold ms",
                             "hot ms",
                             "peak MB",
                             "Gcand/s");

    // The first implementation that runs is the reference the others are checked against
    std::unique_ptr<cudf::table> expected_pairs;
    double expected_energy = 0;
    for (auto const& [name, fn] : implementations) {
      if (not selected(name)) { continue; }
      cudf::scoped_range range{std::string{name}};
      std::optional<result> out;
      auto const run = [&] {
        out.reset();
        out = fn(system, params, shell_kind, stream, mr);
        stream.sync();
      };
      auto const cold = benchmark(run, 1, false);
      auto const hot  = benchmark(run, reps + 1, false);
      out.reset();
      stream.sync();
      stats_mr.push_counters();
      run();
      auto const peak = stats_mr.get_bytes_counter().peak;
      stats_mr.pop_counters();

      // Check the results against the reference
      auto const num_pairs = out->home->size();
      auto pairs           = canonical_pairs(out->home->view(), out->neighbor->view(), stream, mr);
      if (expected_pairs) {
        check_results_equal(name,
                            expected_pairs->view(),
                            pairs->view(),
                            expected_energy,
                            out->energy,
                            system.particles->view(),
                            params,
                            rel_tolerance,
                            stream,
                            mr);
      } else {
        expected_pairs  = std::move(pairs);
        expected_energy = out->energy;
      }

      std::cout << std::format("{:<22}{:>11}{:>11.2f}{:>10.2f}{:>11.2f}{:>11.2f}\n",
                               name,
                               num_pairs,
                               cold,
                               hot,
                               peak / bytes_per_mib,
                               num_candidates / hot * 1e-6);
    }
  }

  std::cout << "All implementations agree\n";
  return 0;
}
