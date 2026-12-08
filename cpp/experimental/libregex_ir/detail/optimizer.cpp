/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file optimizer.cpp
 * @brief Optimization passes over regex instruction graphs.
 *
 * Removes unobserved capture writes, folds empty jumps, fuses literal sequences,
 * and removes unreachable blocks, including within lookaround subprograms.
 */

#include <libregex_ir/detail/detail.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

namespace regex_ir {
namespace {

std::optional<char32_t> singleton(instruction_block const& block)
{
  for (auto& item : block.instructions) {
    if (auto* match = std::get_if<match_character>(&item);
        match != nullptr && match->predicate.is_singleton()) {
      return match->predicate.singleton();
    }
  }
  return std::nullopt;
}

void strip_captures(instruction_ir& ir)
{
  std::vector<bool> observed(ir.capture_count + 1U, false);
  if (ir.selected_operation == operation_kind::EXTRACT) {
    observed.assign(observed.size(), true);
  } else if (ir.selected_operation == operation_kind::REPLACE) {
    for (auto& token : ir.replacement) {
      if (token.type == replacement_token::kind::CAPTURE) { observed[token.capture_index] = true; }
    }
  }
  for (auto& block : ir.blocks) {
    block.instructions.erase(
      std::ranges::remove_if(block.instructions,
                             [&](instruction const& item) {
                               auto* capture = std::get_if<write_capture>(&item);
                               return capture != nullptr && !observed[capture->capture_index];
                             })
        .begin(),
      block.instructions.end());
  }
}

void fold_empty_jumps(instruction_ir& ir)
{
  std::vector<block_id> destinations(ir.blocks.size(), invalid_block);
  std::vector<bool> visiting(ir.blocks.size());
  std::vector<block_id> path;
  for (auto const& block : ir.blocks) {
    auto current = block.id;
    while (destinations[current] == invalid_block && !visiting[current]) {
      auto const& next = ir.blocks[current];
      if (!next.instructions.empty() || next.successors.size() != 1) {
        destinations[current] = current;
        break;
      }
      path.push_back(current);
      visiting[current] = true;
      current           = next.successors.front().target;
    }
    auto destination = destinations[current];
    if (visiting[current]) {
      // Resolve paths up to their first cycle node. Preserve the cycle's edges.
      destination = current;
      while (path.back() != current) {
        auto member          = path.back();
        destinations[member] = member;
        visiting[member]     = false;
        path.pop_back();
      }
    }
    for (auto member : path) {
      destinations[member] = destination;
      visiting[member]     = false;
    }
    path.clear();
  }

  ir.entry = destinations[ir.entry];
  for (auto& block : ir.blocks) {
    for (auto& edge : block.successors) {
      edge.target = destinations[edge.target];
    }
  }
}

void fuse_literals(instruction_ir& ir)
{
  constexpr std::size_t literal_fusion_limit = 64;
  std::vector<std::size_t> incoming(ir.blocks.size());
  for (auto& block : ir.blocks) {
    for (auto edge : block.successors) {
      if (edge.target < incoming.size()) { ++incoming[edge.target]; }
    }
  }

  for (auto& block : ir.blocks) {
    auto first = singleton(block);
    if (!first || block.successors.size() != 1) { continue; }

    std::u32string value{*first};
    auto next = block.successors.front().target;
    std::unordered_set<block_id> visited{block.id};
    // a single incoming edge makes it safe to consume the candidate into this block
    while (value.size() < literal_fusion_limit && next < ir.blocks.size() && incoming[next] == 1 &&
           visited.insert(next).second) {
      auto& candidate = ir.blocks[next];
      auto character  = singleton(candidate);
      if (!character || candidate.successors.size() != 1) { break; }
      value.push_back(*character);
      next = candidate.successors.front().target;
    }
    if (value.size() < 2) { continue; }

    block.instructions.clear();
    block.instructions.emplace_back(can_peek{static_cast<std::uint32_t>(value.size())});
    block.instructions.emplace_back(match_literal{std::move(value)});
    block.instructions.emplace_back(advance_cursor{
      static_cast<std::uint32_t>(std::get<match_literal>(block.instructions[1]).value.size())});
    block.successors = {{next, 0}};
  }
}

void remove_unreachable(instruction_ir& ir)
{
  if (ir.entry >= ir.blocks.size()) { return; }
  std::vector<bool> reachable(ir.blocks.size());
  std::vector<block_id> work{ir.entry};
  reachable[ir.entry] = true;
  while (!work.empty()) {
    auto current = work.back();
    work.pop_back();
    for (auto edge : ir.blocks[current].successors) {
      if (edge.target < reachable.size() && !reachable[edge.target]) {
        reachable[edge.target] = true;
        work.push_back(edge.target);
      }
    }
  }

  std::vector<block_id> remap(ir.blocks.size(), invalid_block);
  std::vector<instruction_block> blocks;
  blocks.reserve(ir.blocks.size());
  for (std::size_t old = 0; old < ir.blocks.size(); ++old) {
    if (!reachable[old]) { continue; }
    remap[old] = static_cast<block_id>(blocks.size());
    auto block = std::move(ir.blocks[old]);
    block.id   = static_cast<block_id>(blocks.size());
    blocks.push_back(std::move(block));
  }
  // rewrite dense IDs only after every old-to-new mapping has been established
  for (auto& block : blocks) {
    for (auto& edge : block.successors) {
      edge.target = remap[edge.target];
    }
  }
  ir.entry  = remap[ir.entry];
  ir.accept = remap[ir.accept];
  ir.blocks = std::move(blocks);
}

}  // namespace

instruction_ir optimize(instruction_ir ir)
{
  verify(ir);

  for (auto& nested : ir.lookarounds) {
    nested = optimize(std::move(nested));
  }
  strip_captures(ir);
  fold_empty_jumps(ir);
  fuse_literals(ir);
  remove_unreachable(ir);

  verify(ir);
  return ir;
}

}  // namespace regex_ir
