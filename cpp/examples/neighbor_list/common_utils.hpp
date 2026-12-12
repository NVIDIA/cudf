/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "fragments/constants.hpp"

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/detail/nvtx/ranges.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/udf.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/span.hpp>

#include <cuda/memory_resource>
#include <cuda/stream>

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

/**
 * @file common_utils.hpp
 * @brief Common utilities for the `neighbor_list` example
 */

/// Particle number density of the generated systems (a dense Lennard-Jones liquid).
constexpr double density = 0.8;
/// Interaction cutoff, in units of the LJ length scale.
constexpr double cutoff = 2.5;
/// Lennard-Jones energy scale.
constexpr double lj_eps = 1.0;
/// Lennard-Jones length scale.
constexpr double lj_sigma = 1.0;
/// Index of the cell column in the particles table, after the position columns x, y, z
constexpr int cell_column = num_dimensions;

/**
 * @brief Neighbor cells searched per particle: all 27, or the home cell plus 13 "forward" cells
 *
 * The half shell lists every pair of different cells once, halving the candidate pairs.
 */
enum class shell : int32_t { half = 14, full = 27 };

/**
 * @brief Periodic cubic box split into `ncell`^3 cells whose edge is at least the cutoff `rc`
 */
struct box_params {
  double box;      ///< Box edge
  double inv_box;  ///< 1 / box
  double rc;       ///< Interaction cutoff
  int32_t ncell;   ///< Cells per box edge

  /**
   * @brief Sizes the box for `num_particles` at the example's density
   *
   * @throws cudf::logic_error if the box holds fewer than 3 cells per edge
   *
   * @param num_particles Number of particles
   */
  explicit box_params(cudf::size_type num_particles);
};

/**
 * @brief Candidate pairs (i, j): every particle i with every particle j of its neighbor cells
 */
struct candidate_pairs {
  std::unique_ptr<cudf::column> home;      ///< Home particle rows
  std::unique_ptr<cudf::column> neighbor;  ///< Neighbor particle rows
};

/**
 * @brief Calls `f.template operator()<T>()` with `T` the floating-point type of `type`
 *
 * @throws std::invalid_argument if `type` is not FLOAT32 or FLOAT64
 *
 * @tparam F Callable with a `template <typename T> operator()()`
 * @param type Floating-point type, FLOAT32 or FLOAT64
 * @param f Callable to invoke
 * @return Result of `f.template operator()<T>()`
 */
template <typename F>
decltype(auto) dispatch_real(cudf::data_type type, F&& f)
{
  if (type.id() == cudf::type_id::FLOAT32) { return f.template operator()<float>(); }
  CUDF_EXPECTS(type.id() == cudf::type_id::FLOAT64,
               "Positions must be FLOAT32 or FLOAT64",
               std::invalid_argument);
  return f.template operator()<double>();
}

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
 * @brief Returns the UDF symbol for the position precision: `name_f32` or `name_f64`
 *
 * @param name Symbol name without the precision suffix
 * @param type Position type, FLOAT32 or FLOAT64
 * @return Symbol name with the precision suffix
 */
std::string real_symbol(std::string_view name, cudf::data_type type);

/**
 * @brief Returns a one-row column, the form scalar UDF inputs take
 *
 * @tparam T Value type
 * @param value Value of the row
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resources used to allocate the returned column
 * @return One-row column of `value`
 */
template <typename T>
std::unique_ptr<cudf::column> scalar_column(T value,
                                            cuda::stream_ref stream,
                                            cudf::memory_resources mr)
{
  return cudf::make_column_from_scalar(
    cudf::numeric_scalar<T>{value, true, stream, mr.as_temporary()}, 1, stream, mr.get_output_mr());
}

/**
 * @brief Returns a one-row column of `value` in the floating-point type `real`
 *
 * @param value Value of the row
 * @param real Column type, FLOAT32 or FLOAT64
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resources used to allocate the returned column
 * @return One-row column of `value`
 */
std::unique_ptr<cudf::column> real_scalar_column(double value,
                                                 cudf::data_type real,
                                                 cuda::stream_ref stream,
                                                 cudf::memory_resources mr);

/**
 * @brief Returns a device span over an INT32 column
 *
 * @param column INT32 column
 * @return Span over the column's data
 */
inline cudf::device_span<cudf::size_type const> as_span(cudf::column_view const& column)
{
  return {column.data<cudf::size_type>(), static_cast<std::size_t>(column.size())};
}

/**
 * @brief Returns the position columns x, y, z as user data, so a UDF reads them by row index
 *
 * @param particles Particle table: x, y, z and cell columns
 * @return User data inputs, one per dimension
 */
std::array<cudf::user_data, num_dimensions> position_pointers(cudf::table_view particles);

/**
 * @brief Wraps the index vector returned by a join API in a column, without copying it
 *
 * @tparam Vector Index vector type
 * @param indices Index vector
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resources used to allocate the returned column
 * @return INT32 column owning `indices`
 */
template <typename Vector>
std::unique_ptr<cudf::column> make_column(Vector&& indices,
                                          cuda::stream_ref stream,
                                          cudf::memory_resources mr)
{
  return std::make_unique<cudf::column>(
    std::forward<Vector>(indices),
    cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream, mr.get_output_mr()),
    0);
}

/**
 * @brief Loads particles from a Parquet file with FP32 or FP64 columns x, y, z
 *
 * @param input Parquet file path
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resources used to allocate the returned table
 * @return Particle positions x, y, z
 */
std::unique_ptr<cudf::table> load_particles(std::string const& input,
                                            cuda::stream_ref stream,
                                            cudf::memory_resources mr);

/**
 * @brief Bins particles into cells; returns columns x, y, z, cell, sorted by cell
 *
 * Sorting by cell keeps the particles of a cell contiguous, so the per-pair position loads of
 * nearby candidates hit the same cache lines.
 *
 * @throws cudf::evaluation_error with `out_of_box_error` if a particle lies outside the box
 *
 * @param xyz Particle positions x, y, z
 * @param params Box parameters
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resources used to allocate the returned table
 * @return Particles x, y, z, cell
 */
std::unique_ptr<cudf::table> bin_particles(cudf::table_view xyz,
                                           box_params const& params,
                                           cuda::stream_ref stream,
                                           cudf::memory_resources mr);

/**
 * @brief Moves particle 0 outside the box and checks the binning UDF reports `out_of_box_error`
 *
 * @throws std::logic_error if the expected error is not raised
 *
 * @param xyz Particle positions x, y, z
 * @param params Box parameters
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resources used to allocate the intermediates
 */
void check_out_of_box(cudf::table_view xyz,
                      box_params const& params,
                      cuda::stream_ref stream,
                      cudf::memory_resources mr);

/**
 * @brief Sums a column into a FP64 host value
 *
 * @param column Numeric column
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resources used to allocate the intermediates
 * @return Sum of the column
 */
double sum(cudf::column_view column, cuda::stream_ref stream, cudf::memory_resources mr);

/**
 * @brief Expands each particle into its neighbor cells: columns (particle, cell)
 *
 * An indexed transform with no column inputs: the row index selects (particle, neighbor) and the
 * home cells arrive as user data.
 *
 * @param cell Cell of each particle
 * @param params Box parameters
 * @param shell_kind Neighbor cell shell
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resources used to allocate the returned table
 * @return Columns (particle, neighbor cell), `shell_kind` rows per particle
 */
std::unique_ptr<cudf::table> neighbor_cells(cudf::column_view cell,
                                            box_params const& params,
                                            shell shell_kind,
                                            cuda::stream_ref stream,
                                            cudf::memory_resources mr);

/**
 * @brief Equi-joins home cells with neighbor cells, then maps each right row to its particle
 *
 * @param cell Cell of each particle
 * @param neighbors Columns (particle, neighbor cell) from `neighbor_cells`
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resources used to allocate the returned pairs
 * @return Candidate pairs
 */
candidate_pairs join_cells(cudf::column_view cell,
                           cudf::table_view neighbors,
                           cuda::stream_ref stream,
                           cudf::memory_resources mr);

/**
 * @brief Returns the pairs as sorted rows (min(home, neighbor), max(home, neighbor)), independent
 * of the output order and direction of an implementation
 *
 * @param home Home particle rows
 * @param neighbor Neighbor particle rows
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resources used to allocate the returned table
 * @return Sorted canonical pairs
 */
std::unique_ptr<cudf::table> canonical_pairs(cudf::column_view home,
                                             cudf::column_view neighbor,
                                             cuda::stream_ref stream,
                                             cudf::memory_resources mr);

/**
 * @brief Checks an implementation's pairs and energy against the expected ones, on the device
 *
 * The pair sets may differ only by pairs within rounding distance of the cutoff, which
 * implementations round differently.
 *
 * @throws std::logic_error if any other pair differs or the energies differ by more than
 * `rel_tolerance`
 *
 * @param name Implementation name, for the error message
 * @param expected_pairs Expected canonical pairs
 * @param pairs Canonical pairs of the implementation
 * @param expected_energy Expected energy
 * @param energy Energy of the implementation
 * @param particles Particles x, y, z, cell the pair rows refer to
 * @param params Box parameters
 * @param rel_tolerance Relative tolerance on r^2 and on the energy
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resources used to allocate the intermediates
 */
void check_results_equal(std::string_view name,
                         cudf::table_view expected_pairs,
                         cudf::table_view pairs,
                         double expected_energy,
                         double energy,
                         cudf::table_view particles,
                         box_params const& params,
                         double rel_tolerance,
                         cuda::stream_ref stream,
                         cudf::memory_resources mr);

/**
 * @brief Particles (x, y, z, cell) and their candidate pairs, shared by all implementations
 */
struct particle_system {
  std::unique_ptr<cudf::table> particles;  ///< Particles x, y, z, cell
  candidate_pairs candidates;              ///< Candidate pairs of the particles
};

/**
 * @brief Output of one implementation: the kept pairs and their total energy
 */
struct result {
  std::unique_ptr<cudf::column> home;      ///< Home particle rows of the kept pairs
  std::unique_ptr<cudf::column> neighbor;  ///< Neighbor particle rows of the kept pairs
  double energy;                           ///< Total Lennard-Jones energy of the kept pairs
};

/**
 * @brief Ways to keep the candidate pairs within the cutoff and sum their Lennard-Jones energy
 */
enum class impl : int8_t {
  chained_primitives,  ///< A: chained libcudf primitives
  jit_ast,             ///< B: JIT-compiled AST expressions
  fused_jit,           ///< C: one fused JIT join predicate UDF
  handwritten_kernel,  ///< D: one handwritten CUDA kernel
};

/**
 * @brief Keeps the candidate pairs within the cutoff and sums their Lennard-Jones energy
 *
 * Each implementation's source file under `implementations/` defines its specialization.
 *
 * @tparam M Implementation to run
 * @param system Particles and their candidate pairs
 * @param params Box parameters
 * @param shell_kind Neighbor cell shell
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resources used to allocate the returned pairs
 * @return Kept pairs and their total energy
 */
template <impl M>
result run_neighbor_list(particle_system const& system,
                         box_params const& params,
                         shell shell_kind,
                         cuda::stream_ref stream,
                         cudf::memory_resources mr);

template <>
result run_neighbor_list<impl::chained_primitives>(particle_system const& system,
                                                   box_params const& params,
                                                   shell shell_kind,
                                                   cuda::stream_ref stream,
                                                   cudf::memory_resources mr);

template <>
result run_neighbor_list<impl::jit_ast>(particle_system const& system,
                                        box_params const& params,
                                        shell shell_kind,
                                        cuda::stream_ref stream,
                                        cudf::memory_resources mr);

template <>
result run_neighbor_list<impl::fused_jit>(particle_system const& system,
                                          box_params const& params,
                                          shell shell_kind,
                                          cuda::stream_ref stream,
                                          cudf::memory_resources mr);

template <>
result run_neighbor_list<impl::handwritten_kernel>(particle_system const& system,
                                                   box_params const& params,
                                                   shell shell_kind,
                                                   cuda::stream_ref stream,
                                                   cudf::memory_resources mr);
