/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "fragments/constants.hpp"

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/column/scalar_column_view.hpp>
#include <cudf/detail/nvtx/ranges.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/transform.hpp>
#include <cudf/udf.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/span.hpp>

#include <cuda/buffer>
#include <cuda/memory_resource>
#include <cuda/stream>

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

/**
 * @file common_utils.hpp
 * @brief Common utilities for the `smith_waterman` example
 */

/// Index of the bases column in the reads, reference and windows tables
constexpr int bases_column = 0;
/// Index of the contig column in the windows table
constexpr int contig_column = 1;
/// Index of the first-base column in the windows table
constexpr int start_column = 2;

/**
 * @brief Scoring parameters, from the command line
 */
struct scoring_params {
  int32_t match;       ///< Score of a matching base
  int32_t mismatch;    ///< Penalty of a mismatching base
  int32_t gap_open;    ///< Penalty of the first base of a gap
  int32_t gap_extend;  ///< Penalty of each further base of a gap
  int32_t min_score;   ///< Lowest score of a kept pair
  bool early_exit;     ///< Whether the join predicate stops scoring a pair once it reaches
                       ///< `min_score`
};

/**
 * @brief Scoring UDFs and their inputs: the substitution matrix and the minimum score on the
 * device, and the `udfs` and `scoring` fragments
 *
 * The `scoring` fragment is compiled at construction with the gap penalties as constants.
 */
class scoring {
 public:
  /**
   * @brief Builds the substitution matrix and compiles the `scoring` fragment
   *
   * @throws std::invalid_argument if a substitution score plus `gap_open` does not fit in INT8
   *
   * @param params Scoring parameters
   * @param stream CUDA stream used for device memory operations and kernel launches
   * @param mr Device memory resources used to allocate the device inputs
   */
  scoring(scoring_params const& params, cuda::stream_ref stream, cudf::memory_resources mr);

  scoring(scoring const&)            = delete;
  scoring& operator=(scoring const&) = delete;
  scoring(scoring&&)                 = delete;
  scoring& operator=(scoring&&)      = delete;

  /**
   * @brief Returns a UDF linked from the `udfs` and `scoring` fragments
   *
   * @param symbol Name of the UDF
   * @param null_aware Whether the UDF takes and returns optional values
   * @param indexed Whether the UDF takes the row index as its first argument
   * @return The UDF
   */
  [[nodiscard]] cudf::transform_udf udf(std::string_view symbol,
                                        cudf::null_aware null_aware,
                                        bool indexed) const;

  /**
   * @brief Returns the substitution matrix as user data
   *
   * @return Device substitution scores, indexed [ref base code][read base code]
   */
  [[nodiscard]] cudf::user_data substitution() const;

  /**
   * @brief Returns the substitution matrix on the host
   *
   * @return Substitution scores, indexed [ref base code][read base code]
   */
  [[nodiscard]] std::span<int8_t const> host_substitution() const;

  /**
   * @brief Returns the minimum score as a scalar UDF input
   *
   * @return One-row column of the minimum score
   */
  [[nodiscard]] cudf::scalar_column_view min_score_input() const;

  /**
   * @brief Returns the scoring parameters
   *
   * @return Scoring parameters
   */
  [[nodiscard]] scoring_params const& params() const;

 private:
  scoring_params params_;                        ///< Scoring parameters
  std::vector<int8_t> host_substitution_;        ///< Substitution matrix on the host
  cuda::device_buffer<int8_t> substitution_;     ///< Substitution matrix on the device
  std::unique_ptr<cudf::column> min_score_;      ///< One-row column of the minimum score
  cudf::compiled_fragment scoring_fragment_;     ///< `scoring` fragment, compiled at runtime
  std::array<cudf::lto_fragment, 2> fragments_;  ///< `udfs` and `scoring` fragments
};

/**
 * @brief Pairs of (read row, window row)
 */
struct pair_rows {
  std::unique_ptr<cudf::column> read;    ///< Read rows
  std::unique_ptr<cudf::column> window;  ///< Window rows
};

/**
 * @brief Ways to keep the candidate pairs whose best local alignment score reaches the minimum
 */
enum class impl : int8_t {
  materialized,  ///< A: gather, a scoring transform UDF, then a mask
  fused_jit,     ///< B: one fused JIT join predicate UDF
};

/**
 * @brief Keeps the candidate pairs whose best local alignment score reaches the minimum
 *
 * Each implementation's source file under `implementations/` defines its specialization.
 *
 * @tparam Impl Implementation to run
 * @param reads Read bases
 * @param windows Window bases
 * @param candidates Candidate pairs
 * @param scorer Scoring UDFs
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resources used to allocate the returned pairs
 * @return Kept pairs
 */
template <impl Impl>
pair_rows run_smith_waterman(cudf::column_view reads,
                             cudf::column_view windows,
                             pair_rows const& candidates,
                             scoring const& scorer,
                             cuda::stream_ref stream,
                             cudf::memory_resources mr);

/**
 * @brief Implementation A: gathers both sequences of each pair, scores them with a transform UDF,
 * then keeps the pairs whose score reaches the minimum
 *
 * @copydetails run_smith_waterman
 */
template <>
pair_rows run_smith_waterman<impl::materialized>(cudf::column_view reads,
                                                 cudf::column_view windows,
                                                 pair_rows const& candidates,
                                                 scoring const& scorer,
                                                 cuda::stream_ref stream,
                                                 cudf::memory_resources mr);

/**
 * @brief Implementation B: one join predicate UDF (`filter_join_indices_jit`) that scores each pair
 * from the read and window rows, without gathering them
 *
 * @copydetails run_smith_waterman
 */
template <>
pair_rows run_smith_waterman<impl::fused_jit>(cudf::column_view reads,
                                              cudf::column_view windows,
                                              pair_rows const& candidates,
                                              scoring const& scorer,
                                              cuda::stream_ref stream,
                                              cudf::memory_resources mr);

/**
 * @brief Get boolean from the keyword
 *
 * @param input Keyword affirmation string such as: Y, T, YES, TRUE, ON
 * @return true or false
 */
[[nodiscard]] bool get_boolean(std::string input);

/**
 * @brief Create memory resource for libcudf functions
 *
 * @param is_pool_used Whether to use a pool memory resource
 * @return Memory resource instance
 */
cuda::mr::any_resource<cuda::mr::device_accessible> create_memory_resource(bool is_pool_used);

/**
 * @brief Loads a table from a Parquet file
 *
 * @param input Parquet file path
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resources used to allocate the returned table
 * @return The table
 */
std::unique_ptr<cudf::table> load_table(std::string const& input,
                                        cuda::stream_ref stream,
                                        cudf::memory_resources mr);

/**
 * @brief Returns the length of the longest string
 *
 * @param strings Strings column
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resources used to allocate the intermediates
 * @return Longest length, in bytes
 */
int32_t max_length(cudf::column_view strings, cuda::stream_ref stream, cudf::memory_resources mr);

/**
 * @brief Cuts the contigs into windows of `window_length` bases every `window_length / 2` bases:
 * columns (bases, contig, start)
 *
 * Windows that end within the previous window of their contig are dropped.
 *
 * @param contigs Contig bases
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resources used to allocate the returned table
 * @return Windows: bases, contig row and first base on the contig
 */
std::unique_ptr<cudf::table> make_windows(cudf::column_view contigs,
                                          cuda::stream_ref stream,
                                          cudf::memory_resources mr);

/**
 * @brief Pairs each read with the windows it shares a k-mer with, sorted
 *
 * @param reads Read bases
 * @param windows Window bases
 * @param scorer Scoring UDFs
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resources used to allocate the returned pairs
 * @return Candidate pairs, each once
 */
pair_rows seed_candidates(cudf::column_view reads,
                          cudf::column_view windows,
                          scoring const& scorer,
                          cuda::stream_ref stream,
                          cudf::memory_resources mr);

/**
 * @brief Scores pairs: gathers both sequences of each pair and runs the `sw_score_pair` UDF
 *
 * @throws cudf::evaluation_error with `read_too_long_error` or `window_too_long_error` if a
 * sequence exceeds its length cap
 *
 * @param reads Read bases
 * @param windows Window bases
 * @param pairs Pairs to score
 * @param scorer Scoring UDFs
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resources used to allocate the returned column
 * @return INT32 best local alignment score of each pair
 */
std::unique_ptr<cudf::column> score_pairs(cudf::column_view reads,
                                          cudf::column_view windows,
                                          pair_rows const& pairs,
                                          scoring const& scorer,
                                          cuda::stream_ref stream,
                                          cudf::memory_resources mr);

/**
 * @brief Returns the DP cells of all pairs: the sum of read length x window length
 *
 * @param reads Read bases
 * @param windows Window bases
 * @param pairs Pairs
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resources used to allocate the intermediates
 * @return Number of DP cells
 */
double dp_cells(cudf::column_view reads,
                cudf::column_view windows,
                pair_rows const& pairs,
                cuda::stream_ref stream,
                cudf::memory_resources mr);

/**
 * @brief Aligns each pair with the indexed `sw_align` UDF: columns (CIGAR, score, read begin,
 * contig position)
 *
 * Rows run in chunks, so the per-row traceback scratch stays bounded.
 *
 * @param reads Read bases
 * @param windows Windows: bases, contig row and first base on the contig
 * @param pairs Pairs to align
 * @param scorer Scoring UDFs
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resources used to allocate the returned table
 * @return CIGAR, score, first aligned base of the read and first aligned base on the contig
 */
std::unique_ptr<cudf::table> align(cudf::column_view reads,
                                   cudf::table_view windows,
                                   pair_rows const& pairs,
                                   scoring const& scorer,
                                   cuda::stream_ref stream,
                                   cudf::memory_resources mr);

/**
 * @brief Checks an implementation's pairs against the expected ones, on the device
 *
 * @throws std::logic_error if the pairs differ
 *
 * @param name Implementation name, for the error message
 * @param expected Expected pairs
 * @param pairs Pairs of the implementation
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resources used to allocate the intermediates
 */
void check_results_equal(std::string_view name,
                         pair_rows const& expected,
                         pair_rows const& pairs,
                         cuda::stream_ref stream,
                         cudf::memory_resources mr);

/**
 * @brief Checks that the alignment score of each pair equals its `sw_score_pair` score, on the
 * device
 *
 * @throws std::logic_error if any score differs
 *
 * @param reads Read bases
 * @param windows Window bases
 * @param pairs Aligned pairs
 * @param alignment_scores Alignment score of each pair
 * @param scorer Scoring UDFs
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resources used to allocate the intermediates
 */
void check_alignment_scores(cudf::column_view reads,
                            cudf::column_view windows,
                            pair_rows const& pairs,
                            cudf::column_view alignment_scores,
                            scoring const& scorer,
                            cuda::stream_ref stream,
                            cudf::memory_resources mr);

/**
 * @brief Scores a read over `max_read_length` and checks the scoring UDF reports
 * `read_too_long_error`
 *
 * @throws std::logic_error if the expected error is not raised
 *
 * @param windows Window bases
 * @param scorer Scoring UDFs
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resources used to allocate the intermediates
 */
void check_read_too_long(cudf::column_view windows,
                         scoring const& scorer,
                         cuda::stream_ref stream,
                         cudf::memory_resources mr);
