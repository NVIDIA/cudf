/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "constants.hpp"

#include <cudf/udf_includes.hpp>

#include <cuda/std/algorithm>
#include <cuda/std/array>
#include <cuda/std/cmath>
#include <cuda/std/type_traits>

/**
 * @file udfs.cu
 * @brief UDFs compiled ahead of time into the `udfs` fragment: particle binning, neighbor cell
 * expansion and the borderline-pair check of the results
 *
 * The UDFs follow the cuDF UDF ABI and are `extern "C"`, one symbol per position precision. The
 * distance comes from the `geometry` fragment, which the JIT linker links in.
 */

extern "C" {
/**
 * @brief Squared minimum-image distance for FP32 positions, defined in the `geometry` fragment
 *
 * @param dx Displacement along x (FP32)
 * @param dy Displacement along y (FP32)
 * @param dz Displacement along z (FP32)
 * @param box Box edge length
 * @param inv_box Inverse of `box`
 * @return Squared distance between the closest periodic images
 */
__device__ float nl_dist2_f32(float dx, float dy, float dz, float box, float inv_box);

/**
 * @brief Squared minimum-image distance for FP64 positions, defined in the `geometry` fragment
 *
 * @param dx Displacement along x (FP64)
 * @param dy Displacement along y (FP64)
 * @param dz Displacement along z (FP64)
 * @param box Box edge length
 * @param inv_box Inverse of `box`
 * @return Squared distance between the closest periodic images
 */
__device__ double nl_dist2_f64(double dx, double dy, double dz, double box, double inv_box);
}  // extern "C"

namespace {

/// (x, y, z) coordinates of a cell in the cell grid
using cell_coords = cuda::std::array<int32_t, num_dimensions>;

/**
 * @brief Converts a linear cell id to (x, y, z) cell coordinates
 *
 * @param cell Linear cell id
 * @param ncell Number of cells along each axis
 * @return Cell coordinates
 */
__device__ constexpr cell_coords to_coords(int32_t cell, int32_t ncell)
{
  return {cell % ncell, cell / ncell % ncell, cell / (ncell * ncell)};
}

/**
 * @brief Converts (x, y, z) cell coordinates to a linear cell id
 *
 * @param coords Cell coordinates
 * @param ncell Number of cells along each axis
 * @return Linear cell id
 */
__device__ constexpr int32_t to_cell(cell_coords coords, int32_t ncell)
{
  return coords[0] + ncell * (coords[1] + ncell * coords[2]);
}

/**
 * @brief Squared minimum-image distance, from the `geometry` fragment
 *
 * @tparam T Position type, `float` or `double`
 * @param dx Displacement along x
 * @param dy Displacement along y
 * @param dz Displacement along z
 * @param box Box edge length
 * @param inv_box Inverse of `box`
 * @return Squared distance between the closest periodic images
 */
template <typename T>
__device__ T dist2(T dx, T dy, T dz, T box, T inv_box)
{
  if constexpr (cuda::std::is_same_v<T, float>) {
    return nl_dist2_f32(dx, dy, dz, box, inv_box);
  } else {
    return nl_dist2_f64(dx, dy, dz, box, inv_box);
  }
}

/**
 * @brief Bins a particle into its cell
 *
 * @tparam T Position type, `float` or `double`
 * @param[out] cell Linear id of the particle's cell, or -1 if it is outside the box
 * @param x Particle x position
 * @param y Particle y position
 * @param z Particle z position
 * @param box Box edge length
 * @param ncell Number of cells along each axis
 * @return `out_of_box_error` if the particle is outside the box, else `SUCCESS`
 */
template <typename T>
__device__ cudf::errc bin_particle(int32_t* cell, T x, T y, T z, T box, int32_t ncell)
{
  cuda::std::array<T, num_dimensions> const position{x, y, z};
  cell_coords coords{};
  for (int d = 0; d < num_dimensions; ++d) {
    if (position[d] < 0 || position[d] >= box) {
      *cell = -1;
      return out_of_box_error;
    }
    coords[d] = cuda::std::min(static_cast<int32_t>(position[d] / box * ncell), ncell - 1);
  }
  *cell = to_cell(coords, ncell);
  return cudf::errc::SUCCESS;
}

/**
 * @brief Checks whether the pair (home, neighbor) lies within rounding distance of the cutoff
 *
 * Implementations round the squared distance differently, so a pair at the cutoff may be kept by
 * one implementation and dropped by another. Such pairs are the only allowed differences between
 * implementations.
 *
 * @tparam T Position type, `float` or `double`
 * @param[out] out Whether |r^2 - rc^2| <= `rel_tolerance` * rc^2
 * @param home Row of the first particle
 * @param neighbor Row of the second particle
 * @param x User data: device pointer to the x positions
 * @param y User data: device pointer to the y positions
 * @param z User data: device pointer to the z positions
 * @param box Box edge length
 * @param inv_box Inverse of `box`
 * @param rc2 Squared cutoff distance
 * @param rel_tolerance Tolerance relative to `rc2`
 * @return `SUCCESS`
 */
template <typename T>
__device__ cudf::errc near_cutoff(bool* out,
                                  int32_t home,
                                  int32_t neighbor,
                                  void* x,
                                  void* y,
                                  void* z,
                                  T box,
                                  T inv_box,
                                  double rc2,
                                  double rel_tolerance)
{
  cuda::std::array<T const*, num_dimensions> const positions{
    static_cast<T const*>(x), static_cast<T const*>(y), static_cast<T const*>(z)};
  double const r2 = dist2(positions[0][home] - positions[0][neighbor],
                          positions[1][home] - positions[1][neighbor],
                          positions[2][home] - positions[2][neighbor],
                          box,
                          inv_box);
  *out            = cuda::std::abs(r2 - rc2) <= rel_tolerance * rc2;
  return cudf::errc::SUCCESS;
}

}  // namespace

extern "C" {

/**
 * @brief Transform UDF: bins an FP32 particle into its cell
 *
 * @param[out] cell Linear id of the particle's cell, or -1 if it is outside the box
 * @param x Particle x position (FP32)
 * @param y Particle y position (FP32)
 * @param z Particle z position (FP32)
 * @param box Scalar input: box edge length
 * @param ncell Scalar input: number of cells along each axis
 * @return `out_of_box_error` if the particle is outside the box, else `SUCCESS`
 */
__device__ cudf::errc nl_bin_particle_f32(
  int32_t* cell, float x, float y, float z, float box, int32_t ncell)
{
  return bin_particle(cell, x, y, z, box, ncell);
}

/**
 * @brief Transform UDF: bins an FP64 particle into its cell
 *
 * @param[out] cell Linear id of the particle's cell, or -1 if it is outside the box
 * @param x Particle x position (FP64)
 * @param y Particle y position (FP64)
 * @param z Particle z position (FP64)
 * @param box Scalar input: box edge length
 * @param ncell Scalar input: number of cells along each axis
 * @return `out_of_box_error` if the particle is outside the box, else `SUCCESS`
 */
__device__ cudf::errc nl_bin_particle_f64(
  int32_t* cell, double x, double y, double z, double box, int32_t ncell)
{
  return bin_particle(cell, x, y, z, box, ncell);
}

/**
 * @brief Indexed transform UDF: expands each particle into its `shell_size` neighbor cells
 *
 * Row `row` maps to particle `row / shell_size` and its neighbor `row % shell_size`. Neighbor 0 is
 * the home cell, 1-13 the half shell ("forward" offsets) and 14-26 the other half.
 *
 * @param row Output row
 * @param[out] out_particle Particle row
 * @param[out] out_cell Linear id of the neighbor cell
 * @param home_cells User data: device pointer to the cell of each particle
 * @param ncell Number of cells along each axis
 * @param shell_size Neighbor cells per particle, 14 (half shell) or 27 (full shell)
 * @return `SUCCESS`
 */
__device__ cudf::errc nl_neighbor_cells(cudf::size_type row,
                                        int32_t* out_particle,
                                        int32_t* out_cell,
                                        void* home_cells,
                                        int32_t ncell,
                                        int32_t shell_size)
{
  auto const particle = row / shell_size;
  auto const neighbor = row % shell_size;
  // Offsets of the 3 x 3 x 3 cell stencil in lexicographic (z, y, x) order, 0..26: 13 is
  // (0, 0, 0) and 14..26 are "forward"
  auto const offset      = neighbor == 0 ? 13 : (neighbor <= 13 ? 13 + neighbor : 26 - neighbor);
  auto const home_coords = to_coords(static_cast<int32_t const*>(home_cells)[particle], ncell);
  cell_coords const delta{offset % 3 - 1, offset / 3 % 3 - 1, offset / 9 - 1};
  cell_coords coords{};
  for (int d = 0; d < num_dimensions; ++d) {
    coords[d] = (home_coords[d] + delta[d] + ncell) % ncell;
  }
  *out_particle = particle;
  *out_cell     = to_cell(coords, ncell);
  return cudf::errc::SUCCESS;
}

/**
 * @brief Transform UDF: checks whether an FP32 pair lies within rounding distance of the cutoff
 *
 * @param[out] out Whether |r^2 - rc^2| <= `rel_tolerance` * rc^2
 * @param home Row of the first particle
 * @param neighbor Row of the second particle
 * @param x User data: device pointer to the FP32 x positions
 * @param y User data: device pointer to the FP32 y positions
 * @param z User data: device pointer to the FP32 z positions
 * @param box Scalar input: box edge length
 * @param inv_box Scalar input: inverse of `box`
 * @param rc2 Scalar input: squared cutoff distance
 * @param rel_tolerance Scalar input: tolerance relative to `rc2`
 * @return `SUCCESS`
 */
__device__ cudf::errc nl_near_cutoff_f32(bool* out,
                                         int32_t home,
                                         int32_t neighbor,
                                         void* x,
                                         void* y,
                                         void* z,
                                         float box,
                                         float inv_box,
                                         double rc2,
                                         double rel_tolerance)
{
  return near_cutoff(out, home, neighbor, x, y, z, box, inv_box, rc2, rel_tolerance);
}

/**
 * @brief Transform UDF: checks whether an FP64 pair lies within rounding distance of the cutoff
 *
 * @param[out] out Whether |r^2 - rc^2| <= `rel_tolerance` * rc^2
 * @param home Row of the first particle
 * @param neighbor Row of the second particle
 * @param x User data: device pointer to the FP64 x positions
 * @param y User data: device pointer to the FP64 y positions
 * @param z User data: device pointer to the FP64 z positions
 * @param box Scalar input: box edge length
 * @param inv_box Scalar input: inverse of `box`
 * @param rc2 Scalar input: squared cutoff distance
 * @param rel_tolerance Scalar input: tolerance relative to `rc2`
 * @return `SUCCESS`
 */
__device__ cudf::errc nl_near_cutoff_f64(bool* out,
                                         int32_t home,
                                         int32_t neighbor,
                                         void* x,
                                         void* y,
                                         void* z,
                                         double box,
                                         double inv_box,
                                         double rc2,
                                         double rel_tolerance)
{
  return near_cutoff(out, home, neighbor, x, y, z, box, inv_box, rc2, rel_tolerance);
}

}  // extern "C"
