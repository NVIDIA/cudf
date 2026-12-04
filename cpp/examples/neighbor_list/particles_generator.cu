/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/filling.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/table/table.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/span.hpp>
#include <cudf/utilities/traits.hpp>

#include <cub/device/device_for.cuh>
#include <cuda/iterator>
#include <cuda/std/array>
#include <cuda/std/random>

#include <array>
#include <cmath>
#include <cstdint>
#include <format>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

/**
 * @file particles_generator.cu
 * @brief Writes benchmark inputs for the `neighbor_list` example: particles on a jittered
 * m x m x m lattice at the example's density, in shuffled order (as after diffusion), generated on
 * the GPU
 */

namespace {

/// Spatial dimensions of the particle positions
constexpr int num_dimensions = 3;
/// Particle number density, the same as the `neighbor_list` example's
constexpr double density = 0.8;
/// Seed of the jitter and the shuffle, so the inputs are reproducible
constexpr uint32_t seed = 42;
/// Largest jitter of a particle from its lattice site, as a fraction of the lattice spacing
constexpr double jitter_fraction = 0.1;

/**
 * @brief Places each particle on its lattice site, moved by a random jitter along each axis
 *
 * @tparam T Position type, `float` or `double`
 */
template <typename T>
struct lattice_position {
  cudf::device_span<int32_t const> sites;          ///< Lattice site of each particle
  cuda::std::array<T*, num_dimensions> positions;  ///< Output x, y, z positions
  int32_t sites_per_edge;                          ///< Lattice sites along each axis
  T spacing;                                       ///< Lattice spacing
  T jitter;  ///< Largest jitter along each axis, below `spacing / 2` so particles stay in the box

  /**
   * @brief Writes the position of particle `row`
   *
   * Each particle draws its jitter from its own counter of the Philox engine.
   *
   * @param row Particle row
   */
  __device__ void operator()(int32_t row) const
  {
    auto const site = sites[row];
    cuda::std::array<int32_t, num_dimensions> const coords{
      site % sites_per_edge,
      site / sites_per_edge % sites_per_edge,
      site / (sites_per_edge * sites_per_edge)};
    cuda::std::philox4x32 rng{seed};
    rng.set_counter({0, 0, 0, static_cast<uint32_t>(row)});
    cuda::std::uniform_real_distribution<T> offset{-jitter, jitter};
    for (int d = 0; d < num_dimensions; ++d) {
      positions[d][row] = (coords[d] + T{0.5}) * spacing + offset(rng);
    }
  }
};

/**
 * @brief Generates the x, y, z columns of `sites_per_edge`^3 particles of type `T`
 *
 * Shuffles the lattice sites with `cudf::sample`, then places each particle on its site.
 *
 * @tparam T Position type, `float` or `double`
 * @param sites_per_edge Lattice sites per box edge
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resources used to allocate the returned table
 * @return Particle positions x, y, z
 */
template <typename T>
std::unique_ptr<cudf::table> generate(int32_t sites_per_edge,
                                      cuda::stream_ref stream,
                                      cudf::memory_resources mr)
{
  auto const temp_mr       = mr.as_temporary();
  auto const num_particles = sites_per_edge * sites_per_edge * sites_per_edge;
  auto const spacing       = std::cbrt(num_particles / density) / sites_per_edge;

  // Shuffled order: particle `row` sits on lattice site `sites[row]`
  auto const sites = cudf::sequence(
    num_particles, cudf::numeric_scalar<int32_t>{0, true, stream, temp_mr}, stream, temp_mr);
  auto const shuffled = cudf::sample(cudf::table_view{{sites->view()}},
                                     num_particles,
                                     cudf::sample_with_replacement::FALSE,
                                     seed,
                                     stream,
                                     temp_mr);

  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.reserve(num_dimensions);

  lattice_position<T> op{
    cudf::device_span<int32_t const>{shuffled->get_column(0).view().data<int32_t>(),
                                     static_cast<std::size_t>(num_particles)},
    {},
    sites_per_edge,
    static_cast<T>(spacing),
    static_cast<T>(jitter_fraction * spacing)};

  for (int d = 0; d < num_dimensions; ++d) {
    columns.push_back(cudf::make_numeric_column(cudf::data_type{cudf::type_to_id<T>()},
                                                num_particles,
                                                cudf::mask_state::UNALLOCATED,
                                                stream,
                                                mr.get_output_mr()));
    op.positions[d] = columns.back()->mutable_view().template data<T>();
  }

  CUDF_CUDA_TRY(
    cub::DeviceFor::ForEachN(cuda::counting_iterator<int32_t>{0}, num_particles, op, stream.get()));

  return std::make_unique<cudf::table>(std::move(columns));
}

/**
 * @brief Function to print example usage and argument information.
 */
void inline print_usage()
{
  std::cout << std::format(
    "\nUsage: particles_generator <num_particles> <output parquet> [FP32/FP64]\n\n"
    "Generates the nearest cube number of particles, in FP32 (default) or FP64.\n\n"
    "Example usage: particles_generator 1048576 particles_1m.parquet FP32\n\n");
}

}  // namespace

/**
 * @brief Main for the particle generator of the neighbor list example
 *
 * Command line parameters:
 * 1. number of particles, rounded to the nearest cube
 * 2. output parquet file name/path
 * 3. position type: FP32 or FP64 (default: FP32)
 */
int main(int argc, char const** argv)
{
  if (argc < 3 or argc > 4) {
    print_usage();
    throw std::invalid_argument("Invalid arguments");
  }

  auto const sites_per_edge = static_cast<int32_t>(std::lround(std::cbrt(std::stod(argv[1]))));
  auto const fp64           = argc == 4 and std::string{argv[3]} == "FP64";
  auto stream               = cudf::get_default_stream();
  auto const mr             = cudf::memory_resources{cudf::get_current_device_resource_ref()};

  auto const xyz = fp64 ? generate<double>(sites_per_edge, stream, mr)
                        : generate<float>(sites_per_edge, stream, mr);
  auto metadata  = cudf::io::table_input_metadata{xyz->view()};
  constexpr std::array<char const*, num_dimensions> column_names{"x", "y", "z"};
  for (int d = 0; d < num_dimensions; ++d) {
    metadata.column_metadata[d].set_name(column_names[d]);
  }
  auto const options =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{argv[2]}, xyz->view())
      .metadata(std::move(metadata))
      .build();
  cudf::io::write_parquet(options, stream);
  std::cout << std::format(
    "Wrote {} {} particles to {}\n", xyz->num_rows(), fp64 ? "FP64" : "FP32", argv[2]);
  return 0;
}
