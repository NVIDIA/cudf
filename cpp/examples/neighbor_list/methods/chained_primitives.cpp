/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "common_utils.hpp"

#include <cudf/binaryop.hpp>
#include <cudf/copying.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/unary.hpp>

/**
 * @file chained_primitives.cpp
 */

namespace {

/**
 * @brief Gathers both particles of each candidate, then runs each arithmetic step as its own
 * `binary_operation` or `unary_operation` kernel
 *
 * Each step writes a full intermediate column to device memory.
 *
 * @tparam T Position type, `float` or `double`
 * @param system Particles and their candidate pairs
 * @param params Box parameters
 * @param shell_kind Neighbor cell shell
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resources used to allocate the returned pairs
 * @return Kept pairs and their total energy
 */
template <typename T>
result chained_primitives(particle_system const& system,
                          box_params const& params,
                          shell shell_kind,
                          cuda::stream_ref stream,
                          cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();

  using cudf::binary_operator;

  // Intermediates use the temporary resource; only the kept pairs are outputs
  auto const temp_mr = mr.as_temporary();

  // Box and LJ constants as scalars of the position type
  auto const real   = cudf::data_type{cudf::type_to_id<T>()};
  auto const bool8  = cudf::data_type{cudf::type_id::BOOL8};
  auto const scalar = [&](double value) {
    return cudf::numeric_scalar<T>{static_cast<T>(value), true, stream, temp_mr};
  };
  auto const box     = scalar(params.box);
  auto const inv_box = scalar(params.inv_box);
  auto const rc2     = scalar(params.rc * params.rc);
  auto const sigma2  = scalar(lj_sigma * lj_sigma);
  auto const eps4    = scalar(4 * lj_eps);
  auto const op =
    [&](auto const& lhs, auto const& rhs, binary_operator binop, cudf::data_type output_type) {
      return cudf::binary_operation(lhs, rhs, binop, output_type, stream, temp_mr);
    };

  auto const& candidates = system.candidates;

  // Gather the positions and cells of both particles of each candidate
  auto const home_particles =
    cudf::gather(system.particles->view(), candidates.home->view(), {}, stream, temp_mr);
  auto const neighbor_particles =
    cudf::gather(system.particles->view(), candidates.neighbor->view(), {}, stream, temp_mr);
  auto const home     = home_particles->view();
  auto const neighbor = neighbor_particles->view();

  // Squared minimum-image distance: d - box * rint(d / box) per axis
  std::unique_ptr<cudf::column> r2;
  for (int d = 0; d < num_dimensions; ++d) {
    auto const diff   = op(home.column(d), neighbor.column(d), binary_operator::SUB, real);
    auto const scaled = op(diff->view(), inv_box, binary_operator::MUL, real);
    auto const images =
      cudf::unary_operation(scaled->view(), cudf::unary_operator::RINT, stream, temp_mr);
    auto const shift     = op(images->view(), box, binary_operator::MUL, real);
    auto const min_image = op(diff->view(), shift->view(), binary_operator::SUB, real);
    auto squared         = op(min_image->view(), min_image->view(), binary_operator::MUL, real);
    r2 = r2 ? op(r2->view(), squared->view(), binary_operator::ADD, real) : std::move(squared);
  }

  auto const in_cutoff = op(r2->view(), rc2, binary_operator::LESS, bool8);

  // Keep each pair once: candidates in the same cell come as (i, j) and (j, i), so keep i < j. The
  // half shell visits each pair of different cells once, so keep those too.
  auto once =
    op(candidates.home->view(), candidates.neighbor->view(), binary_operator::LESS, bool8);
  if (shell_kind == shell::half) {
    auto const other_cell =
      op(home.column(cell_column), neighbor.column(cell_column), binary_operator::NOT_EQUAL, bool8);
    once = op(once->view(), other_cell->view(), binary_operator::LOGICAL_OR, bool8);
  }

  // Compact (home, neighbor, r2) of the kept pairs
  auto const mask = op(in_cutoff->view(), once->view(), binary_operator::LOGICAL_AND, bool8);
  auto kept =
    cudf::apply_retention_mask(
      cudf::table_view{{candidates.home->view(), candidates.neighbor->view(), r2->view()}},
      mask->view(),
      stream,
      mr.get_output_mr())
      ->release();

  // Pair energy 4 eps ((sigma^2 / r2)^6 - (sigma^2 / r2)^3), summed in FP64
  auto const sr2     = op(sigma2, kept[2]->view(), binary_operator::DIV, real);
  auto const sr4     = op(sr2->view(), sr2->view(), binary_operator::MUL, real);
  auto const sr6     = op(sr4->view(), sr2->view(), binary_operator::MUL, real);
  auto const sr12    = op(sr6->view(), sr6->view(), binary_operator::MUL, real);
  auto const lj_term = op(sr12->view(), sr6->view(), binary_operator::SUB, real);
  auto const energy  = op(lj_term->view(), eps4, binary_operator::MUL, real);
  return {std::move(kept[0]), std::move(kept[1]), sum(energy->view(), stream, mr)};
}

}  // namespace

/**
 * @brief Method A: chained libcudf primitives (gather, binary/unary ops, apply_retention_mask,
 * reduce)
 */
template <>
result run_neighbor_list<method::chained_primitives>(particle_system const& system,
                                                     box_params const& params,
                                                     shell shell_kind,
                                                     cuda::stream_ref stream,
                                                     cudf::memory_resources mr)
{
  return dispatch_real(system.particles->get_column(0).type(), [&]<typename T>() {
    return chained_primitives<T>(system, params, shell_kind, stream, mr);
  });
}
