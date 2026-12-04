/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cuda/std/cmath>

/**
 * @file geometry.cu
 * @brief Periodic-box geometry helpers, compiled ahead of time into the `geometry` fragment
 *
 * These are not UDFs: the UDFs in `udfs.cu` and the runtime-compiled Lennard-Jones UDF declare and
 * call them, and the JIT linker resolves the calls. They are `extern "C"`, one symbol per position
 * precision, so callers can declare them by name.
 */

namespace {

/**
 * @brief Minimum-image displacement along one axis of the periodic box
 *
 * Maps `displacement` to the shortest displacement between the periodic images of two particles.
 * Multiplies by the inverse box edge instead of dividing, which is costly in FP64.
 *
 * @tparam T Position type, `float` or `double`
 * @param displacement Displacement along one axis
 * @param box Box edge length
 * @param inv_box Inverse of `box`
 * @return Displacement in [-box / 2, box / 2]
 */
template <typename T>
__device__ T min_image(T displacement, T box, T inv_box)
{
  return displacement - box * cuda::std::rint(displacement * inv_box);
}

/**
 * @brief Squared minimum-image distance of the displacement (dx, dy, dz)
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
  auto const mx = min_image(dx, box, inv_box);
  auto const my = min_image(dy, box, inv_box);
  auto const mz = min_image(dz, box, inv_box);
  return mx * mx + my * my + mz * mz;
}

}  // namespace

extern "C" {

/**
 * @brief Minimum-image displacement along one axis, for FP32 positions
 *
 * @param displacement Displacement along one axis (FP32)
 * @param box Box edge length
 * @param inv_box Inverse of `box`
 * @return Displacement in [-box / 2, box / 2]
 */
__device__ float nl_min_image_f32(float displacement, float box, float inv_box)
{
  return min_image(displacement, box, inv_box);
}

/**
 * @brief Minimum-image displacement along one axis, for FP64 positions
 *
 * @param displacement Displacement along one axis (FP64)
 * @param box Box edge length
 * @param inv_box Inverse of `box`
 * @return Displacement in [-box / 2, box / 2]
 */
__device__ double nl_min_image_f64(double displacement, double box, double inv_box)
{
  return min_image(displacement, box, inv_box);
}

/**
 * @brief Squared minimum-image distance of the displacement (dx, dy, dz), for FP32 positions
 *
 * @param dx Displacement along x (FP32)
 * @param dy Displacement along y (FP32)
 * @param dz Displacement along z (FP32)
 * @param box Box edge length
 * @param inv_box Inverse of `box`
 * @return Squared distance between the closest periodic images
 */
__device__ float nl_dist2_f32(float dx, float dy, float dz, float box, float inv_box)
{
  return dist2(dx, dy, dz, box, inv_box);
}

/**
 * @brief Squared minimum-image distance of the displacement (dx, dy, dz), for FP64 positions
 *
 * @param dx Displacement along x (FP64)
 * @param dy Displacement along y (FP64)
 * @param dz Displacement along z (FP64)
 * @param box Box edge length
 * @param inv_box Inverse of `box`
 * @return Squared distance between the closest periodic images
 */
__device__ double nl_dist2_f64(double dx, double dy, double dz, double box, double inv_box)
{
  return dist2(dx, dy, dz, box, inv_box);
}

}  // extern "C"
