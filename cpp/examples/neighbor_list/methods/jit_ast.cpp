/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "common_utils.hpp"

#include <cudf/ast/expressions.hpp>
#include <cudf/copying.hpp>
#include <cudf/filling.hpp>
#include <cudf/join/join.hpp>
#include <cudf/transform.hpp>

#include <vector>

/**
 * @file jit_ast.cpp
 */

namespace {

/**
 * @brief Filters the candidates with a JIT-compiled AST join predicate, then gathers the positions
 * of the kept pairs and computes their energy with a JIT-compiled AST expression
 *
 * An AST cannot see row indices or write anything but its output column. So the predicate
 * compares a row-number column for `i < j`, and the energy needs the positions of the kept pairs
 * gathered and their squared distance computed again.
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
result jit_ast(particle_system const& system,
               box_params const& params,
               shell shell_kind,
               cuda::stream_ref stream,
               cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  using cudf::ast::ast_operator;
  using cudf::ast::column_reference;
  using cudf::ast::expression;
  using cudf::ast::literal;
  using cudf::ast::operation;
  using cudf::ast::table_reference;

  auto const temp_mr = mr.as_temporary();

  // Box and LJ constants as scalars of the position type, used as AST literals
  auto const scalar = [&](double value) {
    return cudf::numeric_scalar<T>{static_cast<T>(value), true, stream, temp_mr};
  };

  auto box     = scalar(params.box);
  auto inv_box = scalar(params.inv_box);
  auto rc2     = scalar(params.rc * params.rc);
  auto sigma2  = scalar(lj_sigma * lj_sigma);
  auto eps4    = scalar(4 * lj_eps);

  // Pushes the squared minimum-image distance between the positions `home(d)` and `neighbor(d)`
  auto const push_r2 =
    [&](cudf::ast::tree& tree, auto const& home, auto const& neighbor) -> expression const& {
    auto const& box_literal     = tree.push(literal{box});
    auto const& inv_box_literal = tree.push(literal{inv_box});
    expression const* r2        = nullptr;
    for (int d = 0; d < num_dimensions; ++d) {
      auto const& diff      = tree.push(operation{ast_operator::SUB, home(d), neighbor(d)});
      auto const& images    = tree.push(operation{
        ast_operator::RINT, tree.push(operation{ast_operator::MUL, diff, inv_box_literal})});
      auto const& min_image = tree.push(operation{
        ast_operator::SUB, diff, tree.push(operation{ast_operator::MUL, images, box_literal})});
      auto const& squared   = tree.push(operation{ast_operator::MUL, min_image, min_image});
      r2 = r2 ? &tree.push(operation{ast_operator::ADD, *r2, squared}) : &squared;
    }
    return *r2;
  };

  // The particles with a row-number column: the AST cannot see the row indices `i < j` compares
  auto const particles = system.particles->view();
  auto const row_numbers =
    cudf::sequence(particles.num_rows(),
                   cudf::numeric_scalar<cudf::size_type>{0, true, stream, temp_mr},
                   stream,
                   temp_mr);
  std::vector<cudf::column_view> columns(particles.begin(), particles.end());
  columns.push_back(row_numbers->view());
  auto const table      = cudf::table_view{columns};
  auto const row_column = cell_column + 1;

  // Predicate: counted once and r^2 < rc^2, over the home (left) and neighbor (right) rows.
  // Candidates in the same cell come as (i, j) and (j, i), so keep i < j. The half shell visits
  // each pair of different cells once, so keep those too.
  cudf::ast::tree predicate;
  auto const left = [&](int column) -> expression const& {
    return predicate.push(column_reference(column, table_reference::LEFT));
  };
  auto const right = [&](int column) -> expression const& {
    return predicate.push(column_reference(column, table_reference::RIGHT));
  };
  auto const& in_cutoff = predicate.push(
    operation{ast_operator::LESS, push_r2(predicate, left, right), predicate.push(literal{rc2})});
  auto const* once =
    &predicate.push(operation{ast_operator::LESS, left(row_column), right(row_column)});
  if (shell_kind == shell::half) {
    auto const& other_cell =
      predicate.push(operation{ast_operator::NOT_EQUAL, left(cell_column), right(cell_column)});
    once = &predicate.push(operation{ast_operator::LOGICAL_OR, *once, other_cell});
  }
  predicate.push(operation{ast_operator::LOGICAL_AND, *once, in_cutoff});

  auto [home_rows, neighbor_rows] =
    cudf::filter_join_indices_jit(table,
                                  table,
                                  as_span(system.candidates.home->view()),
                                  as_span(system.candidates.neighbor->view()),
                                  predicate.back(),
                                  cudf::join_kind::INNER_JOIN,
                                  {},
                                  stream,
                                  mr.get_output_mr());
  auto home     = make_column(std::move(*home_rows), stream, mr);
  auto neighbor = make_column(std::move(*neighbor_rows), stream, mr);

  // Gather the positions of both particles of each kept pair: home x, y, z, then neighbor x, y, z
  auto const positions          = particles.select({0, 1, 2});
  auto const home_gathered      = cudf::gather(positions, home->view(), {}, stream, temp_mr);
  auto const neighbor_gathered  = cudf::gather(positions, neighbor->view(), {}, stream, temp_mr);
  auto const home_positions     = home_gathered->view();
  auto const neighbor_positions = neighbor_gathered->view();
  std::vector<cudf::column_view> pair_columns(home_positions.begin(), home_positions.end());
  pair_columns.insert(pair_columns.end(), neighbor_positions.begin(), neighbor_positions.end());

  // Energy: 4 eps ((sigma^2 / r^2)^6 - (sigma^2 / r^2)^3), summed in FP64
  cudf::ast::tree energy_tree;
  auto const kept = [&](int column) -> expression const& {
    return energy_tree.push(column_reference(column));
  };

  auto const& r2 = push_r2(
    energy_tree, kept, [&](int d) -> expression const& { return kept(num_dimensions + d); });
  auto const& sr2 =
    energy_tree.push(operation{ast_operator::DIV, energy_tree.push(literal{sigma2}), r2});
  auto const& sr6 = energy_tree.push(
    operation{ast_operator::MUL, energy_tree.push(operation{ast_operator::MUL, sr2, sr2}), sr2});
  auto const& lj_term = energy_tree.push(
    operation{ast_operator::SUB, energy_tree.push(operation{ast_operator::MUL, sr6, sr6}), sr6});
  energy_tree.push(operation{ast_operator::MUL, lj_term, energy_tree.push(literal{eps4})});
  auto const energy = cudf::compute_column_jit(
    cudf::table_view{pair_columns}, energy_tree.back(), {}, stream, temp_mr);
  return {std::move(home), std::move(neighbor), sum(energy->view(), stream, mr)};
}

}  // namespace

/**
 * @brief Method B: a JIT-compiled AST join predicate (`filter_join_indices_jit`) and AST energy
 * expression (`compute_column_jit`)
 */
template <>
result run_neighbor_list<method::jit_ast>(particle_system const& system,
                                          box_params const& params,
                                          shell shell_kind,
                                          cuda::stream_ref stream,
                                          cudf::memory_resources mr)
{
  return dispatch_real(system.particles->get_column(0).type(), [&]<typename T>() {
    return jit_ast<T>(system, params, shell_kind, stream, mr);
  });
}
