/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "common_utils.hpp"

#include <cudf/aggregation.hpp>
#include <cudf/binaryop.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/filling.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/join/filtered_join.hpp>
#include <cudf/join/join.hpp>
#include <cudf/reduction.hpp>
#include <cudf/sorting.hpp>
#include <cudf/table/equality.hpp>
#include <cudf/transform.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/span.hpp>

#include <rmm/cuda_device.hpp>
#include <rmm/mr/cuda_async_memory_resource.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/pool_memory_resource.hpp>

#include <neighbor_list_fragments.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <format>
#include <iostream>
#include <ranges>
#include <stdexcept>

bool get_boolean(std::string input)
{
  std::ranges::transform(input, input.begin(), ::toupper);
  // Check if the input string matches to any of the following
  return input == "ON" or input == "TRUE" or input == "YES" or input == "Y" or input == "T";
}

cuda::mr::any_resource<cuda::mr::device_accessible> create_memory_resource(bool is_pool_used)
{
  if (is_pool_used) {
    return rmm::mr::pool_memory_resource{rmm::mr::cuda_memory_resource{},
                                         rmm::percent_of_free_device_memory(80)};
  }
  return rmm::mr::cuda_async_memory_resource{};
}

box_params::box_params(cudf::size_type num_particles)
  : box{std::cbrt(num_particles / density)},
    inv_box{1.0 / box},
    rc{cutoff},
    ncell{static_cast<int32_t>(box / cutoff)}
{
  // With fewer cells per edge, neighbor cells wrap onto each other and pairs repeat.
  constexpr int32_t min_cells_per_edge = 3;
  CUDF_EXPECTS(ncell >= min_cells_per_edge,
               std::format("The box holds {} cells of edge rc per dimension, needs at least {}",
                           ncell,
                           min_cells_per_edge),
               std::invalid_argument);
}

std::unique_ptr<cudf::column> real_scalar_column(double value,
                                                 cudf::data_type real,
                                                 cuda::stream_ref stream,
                                                 cudf::memory_resources mr)
{
  return dispatch_real(
    real, [&]<typename T>() { return scalar_column(static_cast<T>(value), stream, mr); });
}

std::array<cudf::user_data, num_dimensions> position_pointers(cudf::table_view particles)
{
  std::array<cudf::user_data, num_dimensions> pointers;
  std::ranges::transform(std::views::iota(0, num_dimensions), pointers.begin(), [&](int d) {
    return cudf::user_data{const_cast<void*>(particles.column(d).head())};
  });
  return pointers;
}

std::string real_symbol(std::string_view name, cudf::data_type type)
{
  return std::format("{}_{}", name, type.id() == cudf::type_id::FLOAT32 ? "f32" : "f64");
}

namespace {

/**
 * @brief Returns a UDF from the ahead-of-time fragments embedded in the executable
 *
 * Both fragments are always linked: the UDFs in `udfs` call the helpers in `geometry`.
 *
 * @param symbol Name of the UDF
 * @param indexed Whether the UDF takes the row index as its first argument
 * @return UDF linked from the `geometry` and `udfs` fragments
 */
cudf::transform_udf aot_udf(std::string_view symbol, bool indexed = false)
{
  static std::array<cudf::lto_fragment, 2> const fragments{
    cudf::lto_fragment{cudf::lto_binary_type::FATBIN,
                       neighbor_list_fragments::get(neighbor_list_fragments::geometry)},
    cudf::lto_fragment{cudf::lto_binary_type::FATBIN,
                       neighbor_list_fragments::get(neighbor_list_fragments::udfs)}};
  return {symbol, fragments, cudf::null_aware::NO, indexed};
}

}  // namespace

std::unique_ptr<cudf::table> load_particles(std::string const& input,
                                            cuda::stream_ref stream,
                                            cudf::memory_resources mr)
{
  auto options = cudf::io::parquet_reader_options::builder(cudf::io::source_info{input}).build();
  return cudf::io::read_parquet(options, stream, mr.get_output_mr()).tbl;
}

std::unique_ptr<cudf::table> bin_particles(cudf::table_view xyz,
                                           box_params const& params,
                                           cuda::stream_ref stream,
                                           cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  auto const real  = xyz.column(0).type();
  auto const box   = real_scalar_column(params.box, real, stream, mr.as_temporary());
  auto const ncell = scalar_column(params.ncell, stream, mr.as_temporary());

  // The UDF validates positions and reports a user error code.
  cudf::transform_input const inputs[] = {xyz.column(0),
                                          xyz.column(1),
                                          xyz.column(2),
                                          cudf::scalar_column_view{box->view()},
                                          cudf::scalar_column_view{ncell->view()}};
  auto const symbol                    = real_symbol("nl_bin_particle", real);
  auto cell                            = std::move(
    cudf::transform(aot_udf(symbol),
                    inputs,
                    std::array{cudf::transform_output{cudf::data_type{cudf::type_id::INT32},
                                                      cudf::output_nullability::ALL_VALID}},
                                               {},
                    std::nullopt,
                    stream,
                    mr.as_temporary())
      ->release()
      .front());

  std::vector<cudf::column_view> columns(xyz.begin(), xyz.end());
  columns.push_back(cell->view());
  return cudf::sort_by_key(cudf::table_view{columns},
                           cudf::table_view{{cell->view()}},
                           {},
                           {},
                           stream,
                           mr.get_output_mr());
}

void check_out_of_box(cudf::table_view xyz,
                      box_params const& params,
                      cuda::stream_ref stream,
                      cudf::memory_resources mr)
{
  auto const temp_mr = mr.as_temporary();
  // Move particle 0 outside the box
  auto bad           = std::make_unique<cudf::table>(xyz, stream, temp_mr);
  auto x             = bad->mutable_view().column(0);
  auto const outside = dispatch_real(x.type(), [&]<typename T>() -> std::unique_ptr<cudf::scalar> {
    return std::make_unique<cudf::numeric_scalar<T>>(
      static_cast<T>(params.box + 1.0), true, stream, temp_mr);
  });
  cudf::fill_in_place(x, 0, 1, *outside, stream);
  try {
    std::ignore = bin_particles(bad->view(), params, stream, temp_mr);
  } catch (cudf::evaluation_error const& error) {
    auto const expected = error.error_code() == out_of_box_error;
    std::cout << std::format("Caught evaluation_error, code {}, expected out_of_box_error: {}\n",
                             static_cast<cudf::error_int>(error.error_code()),
                             expected);
    if (not expected) { throw std::logic_error("Unexpected error code"); }
    return;
  }

  throw std::logic_error(
    std::format("No error for a particle outside the box: {} cells per edge", params.ncell));
}

std::unique_ptr<cudf::table> neighbor_cells(cudf::column_view cell,
                                            box_params const& params,
                                            shell shell_kind,
                                            cuda::stream_ref stream,
                                            cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();

  // Get the number of cells per edge and the shell size
  auto const ncell = scalar_column(params.ncell, stream, mr.as_temporary());
  auto const shell_size =
    scalar_column(static_cast<int32_t>(shell_kind), stream, mr.as_temporary());

  // Transform the cell to the neighbor cells
  cudf::transform_input const inputs[] = {
    cudf::user_data{const_cast<int32_t*>(cell.data<int32_t>())},
    cudf::scalar_column_view{ncell->view()},
    cudf::scalar_column_view{shell_size->view()}};
  auto const int32_out = cudf::transform_output{cudf::data_type{cudf::type_id::INT32},
                                                cudf::output_nullability::ALL_VALID};
  return cudf::transform(aot_udf("nl_neighbor_cells", true),
                         inputs,
                         std::array{int32_out, int32_out},
                         {},
                         cell.size() * static_cast<int32_t>(shell_kind),
                         stream,
                         mr.get_output_mr());
}

double sum(cudf::column_view column, cuda::stream_ref stream, cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();

  auto const total = cudf::reduce(column,
                                  *cudf::make_sum_aggregation<cudf::reduce_aggregation>(),
                                  cudf::data_type{cudf::type_id::FLOAT64},
                                  stream,
                                  mr.as_temporary());
  return static_cast<cudf::numeric_scalar<double>&>(*total).value(stream);
}

candidate_pairs join_cells(cudf::column_view cell,
                           cudf::table_view neighbors,
                           cuda::stream_ref stream,
                           cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();

  // Join each particle's home cell with every particle's neighbor cells
  auto [home, neighbor_rows] = cudf::inner_join(cudf::table_view{{cell}},
                                                cudf::table_view{{neighbors.column(1)}},
                                                cudf::null_equality::EQUAL,
                                                stream,
                                                mr.get_output_mr());
  // Map each matched neighbor-cell row to its particle
  auto const neighbor_row_view =
    cudf::column_view{cudf::device_span<cudf::size_type const>{*neighbor_rows}};
  auto neighbor = std::move(
    cudf::gather(
      cudf::table_view{{neighbors.column(0)}}, neighbor_row_view, {}, stream, mr.get_output_mr())
      ->release()
      .front());
  return {make_column(std::move(*home), stream, mr), std::move(neighbor)};
}

std::unique_ptr<cudf::table> canonical_pairs(cudf::column_view home,
                                             cudf::column_view neighbor,
                                             cuda::stream_ref stream,
                                             cudf::memory_resources mr)
{
  auto const int32 = cudf::data_type{cudf::type_id::INT32};
  auto const lower = cudf::binary_operation(
    home, neighbor, cudf::binary_operator::NULL_MIN, int32, stream, mr.as_temporary());
  auto const upper = cudf::binary_operation(
    home, neighbor, cudf::binary_operator::NULL_MAX, int32, stream, mr.as_temporary());
  return cudf::sort(
    cudf::table_view{{lower->view(), upper->view()}}, {}, {}, stream, mr.get_output_mr());
}

namespace {

/**
 * @brief Returns the rows of `left` that are not in `right`
 *
 * @param left Table to filter
 * @param right Rows to remove from `left`
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resources used to allocate the returned table
 * @return Rows of `left` not in `right`
 */
std::unique_ptr<cudf::table> set_difference(cudf::table_view left,
                                            cudf::table_view right,
                                            cuda::stream_ref stream,
                                            cudf::memory_resources mr)
{
  auto const filter =
    cudf::filtered_join{right, cudf::null_equality::EQUAL, stream, mr.get_temporary_mr()};
  auto const rows = filter.anti_join(left, stream, mr.as_temporary());
  return cudf::gather(left,
                      cudf::column_view{cudf::device_span<cudf::size_type const>{*rows}},
                      {},
                      stream,
                      mr.get_output_mr());
}

/**
 * @brief Checks with the `nl_near_cutoff` UDF that every pair lies within rounding distance of
 * the cutoff
 *
 * @param pairs Pairs (i, j)
 * @param particles Particles x, y, z, cell the pair rows refer to
 * @param params Box parameters
 * @param rel_tolerance Tolerance on r^2 relative to the squared cutoff
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resources used to allocate the intermediates
 * @return Whether every pair lies at the cutoff
 */
bool all_near_cutoff(cudf::table_view pairs,
                     cudf::table_view particles,
                     box_params const& params,
                     double rel_tolerance,
                     cuda::stream_ref stream,
                     cudf::memory_resources mr)
{
  auto const temp_mr                   = mr.as_temporary();
  auto const real                      = particles.column(0).type();
  auto const box                       = real_scalar_column(params.box, real, stream, temp_mr);
  auto const inv_box                   = real_scalar_column(params.inv_box, real, stream, temp_mr);
  auto const rc2                       = scalar_column(params.rc * params.rc, stream, temp_mr);
  auto const rel_tolerance_scalar      = scalar_column(rel_tolerance, stream, temp_mr);
  auto const [x, y, z]                 = position_pointers(particles);
  cudf::transform_input const inputs[] = {pairs.column(0),
                                          pairs.column(1),
                                          x,
                                          y,
                                          z,
                                          cudf::scalar_column_view{box->view()},
                                          cudf::scalar_column_view{inv_box->view()},
                                          cudf::scalar_column_view{rc2->view()},
                                          cudf::scalar_column_view{rel_tolerance_scalar->view()}};
  auto const near =
    cudf::transform(aot_udf(real_symbol("nl_near_cutoff", real)),
                    inputs,
                    std::array{cudf::transform_output{cudf::data_type{cudf::type_id::BOOL8},
                                                      cudf::output_nullability::ALL_VALID}},
                    {},
                    std::nullopt,
                    stream,
                    temp_mr);
  auto const all = cudf::reduce(near->view().column(0),
                                *cudf::make_all_aggregation<cudf::reduce_aggregation>(),
                                cudf::data_type{cudf::type_id::BOOL8},
                                stream,
                                temp_mr);
  return static_cast<cudf::numeric_scalar<bool>&>(*all).value(stream);
}

/**
 * @brief Relative difference, safe at zero
 *
 * @param a First value
 * @param b Second value
 * @return |a - b| / max(|a|, |b|)
 */
double rel_diff(double a, double b)
{
  return std::abs(a - b) / std::max({std::abs(a), std::abs(b), 1e-300});
}

}  // namespace

void check_results_equal(std::string_view name,
                         cudf::table_view expected_pairs,
                         cudf::table_view pairs,
                         double expected_energy,
                         double energy,
                         cudf::table_view particles,
                         box_params const& params,
                         double rel_tolerance,
                         cuda::stream_ref stream,
                         cudf::memory_resources mr)
{
  // Check if the energy is within the tolerance
  CUDF_EXPECTS(
    rel_diff(energy, expected_energy) <= rel_tolerance,
    std::format("{} disagrees: energy {:.15g} vs {:.15g}", name, energy, expected_energy),
    std::logic_error);

  // Check if the pairs are equal
  if (cudf::tables_equal(expected_pairs, pairs, cudf::null_equality::EQUAL, stream)) { return; }

  // Pairs kept by only one of the two implementations must lie at the cutoff
  auto const temp_mr = mr.as_temporary();
  auto const missing = set_difference(expected_pairs, pairs, stream, temp_mr);
  auto const extra   = set_difference(pairs, expected_pairs, stream, temp_mr);
  std::array const diff_views{missing->view(), extra->view()};
  auto const diff = cudf::concatenate(diff_views, stream, temp_mr);

  if (diff->num_rows() == 0 or
      not all_near_cutoff(diff->view(), particles, params, rel_tolerance, stream, mr)) {
    throw std::logic_error(std::format("{} disagrees: {} pairs, {} differ from the expected {}",
                                       name,
                                       pairs.num_rows(),
                                       diff->num_rows(),
                                       expected_pairs.num_rows()));
  }
}
