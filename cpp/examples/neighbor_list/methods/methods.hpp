/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "common_utils.hpp"

/**
 * @file methods.hpp
 * @brief Four ways to keep the candidate pairs within the cutoff and sum their Lennard-Jones energy
 *
 *   A  chained primitives: gather, binary/unary ops, apply_retention_mask, reduce
 *   B  JIT AST: AST join predicate (filter_join_indices_jit), gather, AST energy expression
 *      (compute_column_jit), reduce
 *   C  fused JIT: one filter_join_indices_jit predicate UDF that also sums the energy
 *   D  handwritten CUDA kernel: cutoff, energy and append in one pass
 */

/**
 * @brief Particles (x, y, z, cell) and their candidate pairs, shared by all methods
 */
struct particle_system {
  std::unique_ptr<cudf::table> particles;  ///< Particles x, y, z, cell
  candidate_pairs candidates;              ///< Candidate pairs of the particles
};

/**
 * @brief Output of one method: the kept pairs and their total energy
 */
struct result {
  std::unique_ptr<cudf::column> home;      ///< Home particle rows of the kept pairs
  std::unique_ptr<cudf::column> neighbor;  ///< Neighbor particle rows of the kept pairs
  double energy;                           ///< Total Lennard-Jones energy of the kept pairs
};

/**
 * @brief Method A: Chained libcudf primitives (gather, binary/unary ops, apply_retention_mask,
 * reduce)
 *
 * @param system Particles and their candidate pairs
 * @param params Box parameters
 * @param shell_kind Neighbor cell shell
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resources used to allocate the returned pairs
 * @return Kept pairs and their total energy
 */
result run_chained_primitives(particle_system const& system,
                              box_params const& params,
                              shell shell_kind,
                              cuda::stream_ref stream,
                              cudf::memory_resources mr);

/**
 * @brief Method B: a JIT-compiled AST join predicate (`filter_join_indices_jit`) and AST energy
 * expression (`compute_column_jit`)
 *
 * @param system Particles and their candidate pairs
 * @param params Box parameters
 * @param shell_kind Neighbor cell shell
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resources used to allocate the returned pairs
 * @return Kept pairs and their total energy
 */
result run_jit_ast(particle_system const& system,
                   box_params const& params,
                   shell shell_kind,
                   cuda::stream_ref stream,
                   cudf::memory_resources mr);

/**
 * @brief Method C: one fused JIT join predicate UDF (`filter_join_indices_jit`) that also sums the
 * energy
 *
 * @param system Particles and their candidate pairs
 * @param params Box parameters
 * @param shell_kind Neighbor cell shell
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resources used to allocate the returned pairs
 * @return Kept pairs and their total energy
 */
result run_fused_jit(particle_system const& system,
                     box_params const& params,
                     shell shell_kind,
                     cuda::stream_ref stream,
                     cudf::memory_resources mr);

/**
 * @brief Method D: Single handwritten CUDA kernel
 *
 * @param system Particles and their candidate pairs
 * @param params Box parameters
 * @param shell_kind Neighbor cell shell
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resources used to allocate the returned pairs
 * @return Kept pairs and their total energy
 */
result run_handwritten_kernel(particle_system const& system,
                              box_params const& params,
                              shell shell_kind,
                              cuda::stream_ref stream,
                              cudf::memory_resources mr);
