/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "benchmark.hpp"
#include "common_utils.hpp"

#include <cudf/copying.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <rmm/mr/statistics_resource_adaptor.hpp>

#include <algorithm>
#include <array>
#include <format>
#include <iostream>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>

/**
 * @file smith_waterman.cpp
 *
 * @brief This example demonstrates the use of libcudf JIT/LTO user-defined functions (UDFs) to
 * align short DNA reads to a reference genome with the Smith-Waterman algorithm, a dynamic program
 * that no libcudf primitive implements.
 *
 * The reference is cut into overlapping windows. Each read is paired with the windows it shares a
 * k-mer with (the candidate pairs), through a hash join on k-mer codes that a UDF computes. The
 * candidates whose best local alignment score reaches a minimum are kept, in two ways:
 *  - Materialized: gather both sequences of each pair, score them, then mask
 *  - Fused JIT: one join predicate UDF that scores each pair in place
 *
 * Their results are checked against each other, and their run times, peak memory and throughput
 * are compared. An indexed transform UDF then writes the CIGAR of each kept pair.
 */

namespace {

/// Bytes per MiB, for reporting sizes
constexpr double bytes_per_mib = 1 << 20;

/**
 * @brief Writes a table to a Parquet file
 *
 * @param table Table to write
 * @param names Column names
 * @param output Parquet file path
 * @param stream CUDA stream used for device memory operations and kernel launches
 */
void write_table(cudf::table_view table,
                 std::span<std::string_view const> names,
                 std::string const& output,
                 cuda::stream_ref stream)
{
  auto metadata = cudf::io::table_input_metadata{table};
  for (std::size_t i = 0; i < names.size(); ++i) {
    metadata.column_metadata[i].set_name(std::string{names[i]});
  }
  auto const options = cudf::io::parquet_writer_options::builder(cudf::io::sink_info{output}, table)
                         .metadata(std::move(metadata))
                         .build();
  cudf::io::write_parquet(options, stream);
}

/**
 * @brief Get the letters of the implementations to run from the keyword
 *
 * @param input keyword: one or more of A, B (e.g. AB), or all (case insensitive)
 * @return Implementation letters
 */
std::string get_implementations(std::string input)
{
  constexpr std::string_view all_implementations = "AB";
  std::ranges::transform(input, input.begin(), ::toupper);
  if (input == "ALL") { return std::string{all_implementations}; }
  CUDF_EXPECTS(
    not input.empty() and
      std::ranges::all_of(
        input,
        [&](char letter) { return all_implementations.find(letter) != std::string_view::npos; }),
    "Implementation must be one or more of A, B, or all",
    std::invalid_argument);
  return input;
}

/**
 * @brief Function to print example usage and argument information.
 */
void inline print_usage()
{
  std::cout << std::format(
    "\nUsage: smith_waterman [--reads <reads>] [--reference <reference>] [--iterations <N>]\n"
    "                      [--impl <implementations>] [--match <N>] [--mismatch <N>]\n"
    "                      [--gap-open <N>] [--gap-extend <N>] [--min-score <N>]\n"
    "                      [--early-exit <Y/N>] [--check-error <Y/N>] [--output <output>]\n\n"
    "Reads: parquet file with a string column of bases, up to {} each (default: reads.parquet)\n"
    "Reference: parquet file with a string column of contig bases (default: reference.parquet)\n"
    "Implementations: one or more of A (materialized), B (fused jit), e.g. AB, or all (default)\n"
    "Output: parquet file for the alignments (default: none)\n\n"
    "Example usage: smith_waterman --reads reads.parquet --reference reference.parquet\n\n",
    max_read_length);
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
  auto args = std::unordered_map<std::string, std::string>{{"--reads", "reads.parquet"},
                                                           {"--reference", "reference.parquet"},
                                                           {"--iterations", "5"},
                                                           {"--impl", "all"},
                                                           {"--match", "2"},
                                                           {"--mismatch", "4"},
                                                           {"--gap-open", "4"},
                                                           {"--gap-extend", "2"},
                                                           {"--min-score", "60"},
                                                           {"--early-exit", "Y"},
                                                           {"--check-error", "N"},
                                                           {"--output", ""}};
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

}  // namespace

/**
 * @brief Main for the Smith-Waterman example
 *
 * Command line parameters, all optional:
 * --reads: parquet file of reads, bases in the first column (default: "reads.parquet")
 * --reference: parquet file of contigs, bases in the first column (default: "reference.parquet")
 * --iterations: hot iterations per implementation (default: 5)
 * --impl: one or more of A, B (e.g. AB), or all (default: all)
 * --match, --mismatch, --gap-open, --gap-extend: scoring (default: 2, 4, 4, 2)
 * --min-score: lowest score of a kept pair (default: 60)
 * --early-exit: let the fused predicate stop scoring a pair once it reaches the minimum score
 *   (default: Y)
 * --check-error: score a read over the length cap and expect the UDF to report
 *   `read_too_long_error` instead of running the implementations (default: N)
 * --output: parquet file to write the alignments to (default: none)
 *
 * Example invocation from directory `cudf/cpp/examples/smith_waterman`:
 * ./build/smith_waterman --reads reads.parquet --reference reference.parquet --iterations 5
 */
int main(int argc, char const** argv)
{
  auto args = parse_args(argc, argv);

  auto const reads_path          = args["--reads"];
  auto const reference_path      = args["--reference"];
  auto const iterations          = std::stoi(args["--iterations"]);
  auto const implementations_run = get_implementations(args["--impl"]);
  auto const check_error         = get_boolean(args["--check-error"]);
  auto const output              = args["--output"];
  auto const params              = scoring_params{std::stoi(args["--match"]),
                                     std::stoi(args["--mismatch"]),
                                     std::stoi(args["--gap-open"]),
                                     std::stoi(args["--gap-extend"]),
                                     std::stoi(args["--min-score"]),
                                     get_boolean(args["--early-exit"])};

  // Wrap the memory resource to record the peak memory of each implementation.
  auto constexpr is_pool_used = false;
  auto stats_mr = rmm::mr::statistics_resource_adaptor{create_memory_resource(is_pool_used)};
  cudf::set_current_device_resource(stats_mr);
  auto const mr = cudf::memory_resources{cudf::get_current_device_resource_ref()};
  auto stream   = cudf::get_default_stream();

  // Load the reads and the reference
  auto const reads      = load_table(reads_path, stream, mr);
  auto const reference  = load_table(reference_path, stream, mr);
  auto const read_bases = reads->get_column(bases_column).view();
  auto const longest    = max_length(read_bases, stream, mr);
  CUDF_EXPECTS(longest <= max_read_length,
               std::format("Reads must be at most {} bases, found {}", max_read_length, longest),
               std::invalid_argument);

  // Compile the `scoring` fragment with this run's gap penalties
  scoring const scorer{params, stream, mr};

  // Cut the reference into windows
  auto const windows      = make_windows(reference->get_column(bases_column).view(), stream, mr);
  auto const window_bases = windows->get_column(bases_column).view();

  if (check_error) {
    // Report a read over the length cap through the scoring UDF's user error code.
    check_read_too_long(window_bases, scorer, stream, mr);
    return 0;
  }

  // Seed the candidate pairs, shared by all implementations and not timed
  auto const candidates     = seed_candidates(read_bases, window_bases, scorer, stream, mr);
  auto const num_candidates = candidates.read->size();
  auto const cells          = dp_cells(read_bases, window_bases, candidates, stream, mr);

  // Bytes of one (read, window) row pair
  constexpr double bytes_per_pair = 2 * sizeof(cudf::size_type);

  std::cout << std::format(
    "\nInput: {} ({} reads, up to {} bases)\n"
    "Reference: {} ({} contigs, {} windows of {} bases)\n"
    "Scoring: match {}, mismatch {}, gap open {}, gap extend {}, min score {}\n"
    "Candidate pairs: {} ({:.2f} MB of indices, {:.3g} DP cells)\n\n",
    reads_path,
    reads->num_rows(),
    longest,
    reference_path,
    reference->num_rows(),
    windows->num_rows(),
    window_length,
    params.match,
    params.mismatch,
    params.gap_open,
    params.gap_extend,
    params.min_score,
    num_candidates,
    num_candidates * bytes_per_pair / bytes_per_mib,
    cells);

  /// Signature of `run_smith_waterman`
  using implementation_fn = pair_rows (*)(cudf::column_view,
                                          cudf::column_view,
                                          pair_rows const&,
                                          scoring const&,
                                          cuda::stream_ref,
                                          cudf::memory_resources);

  /// Implementations, by name: the first letter selects them with `--impl`
  std::array<std::pair<std::string_view, implementation_fn>, 2> const implementations{{
    {"A materialized", run_smith_waterman<impl::materialized>},
    {"B fused jit", run_smith_waterman<impl::fused_jit>},
  }};

  // Run only the selected implementations
  auto const selected = [&](std::string_view name) {
    return implementations_run.find(name.front()) != std::string::npos;
  };

  std::cout << std::format("{:<22}{:>11}{:>11}{:>10}{:>11}{:>11}\n",
                           "implementation",
                           "pairs",
                           "cold ms",
                           "hot ms",
                           "peak MB",
                           "GCUPS");

  // The first implementation that runs is the reference the others are checked against
  std::optional<pair_rows> expected;

  for (auto const& [name, fn] : implementations) {
    if (not selected(name)) { continue; }
    cudf::scoped_range range{std::string{name}};
    std::optional<pair_rows> out;
    auto const run = [&] {
      out.reset();
      out = fn(read_bases, window_bases, candidates, scorer, stream, mr);
      stream.sync();
    };
    auto const cold = benchmark(run, 1, false);
    auto const hot  = benchmark(run, iterations + 1, false);
    out.reset();
    stream.sync();
    stats_mr.push_counters();
    run();
    auto const peak = stats_mr.get_bytes_counter().peak;
    stats_mr.pop_counters();

    // Check the results against the reference
    auto const num_pairs = out->read->size();
    if (expected) {
      check_results_equal(name, *expected, *out, stream, mr);
    } else {
      expected = std::move(out);
    }

    std::cout << std::format("{:<22}{:>11}{:>11.2f}{:>10.2f}{:>11.2f}{:>11.2f}\n",
                             name,
                             num_pairs,
                             cold,
                             hot,
                             peak / bytes_per_mib,
                             cells / hot * 1e-6);
  }

  // Align the kept pairs, shared by all implementations and not timed: CIGAR, score, first aligned
  // base of the read and on the contig
  auto const alignments = align(read_bases, windows->view(), *expected, scorer, stream, mr);
  check_alignment_scores(
    read_bases, window_bases, *expected, alignments->get_column(1).view(), scorer, stream, mr);

  if (not output.empty()) {
    auto const contigs = cudf::gather(windows->select({contig_column}),
                                      expected->window->view(),
                                      cudf::out_of_bounds_policy::DONT_CHECK,
                                      stream,
                                      mr.as_temporary());
    constexpr std::array<std::string_view, 5> names{"read", "contig", "position", "score", "cigar"};
    write_table(cudf::table_view{{expected->read->view(),
                                  contigs->get_column(0).view(),
                                  alignments->get_column(3).view(),
                                  alignments->get_column(1).view(),
                                  alignments->get_column(0).view()}},
                names,
                output,
                stream);
  }

  std::cout << "All implementations agree\n";
  return 0;
}
