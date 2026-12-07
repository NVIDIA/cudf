/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file execution_plan.cpp
 * @brief Executor selection and analysis of regex instruction graphs.
 *
 * Builds execution machines, determines observable captures, proves input-skipping
 * opportunities, and computes bounded scratch storage for nested assertions.
 */

#include <libregex_ir/detail/execution_plan.hpp>
#include <libregex_ir/detail/unicode.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

namespace regex_ir::detail {
namespace {

constexpr std::size_t inline_workspace_limit_bytes = 0x8000;
constexpr char32_t max_ascii_codepoint             = 0x7f;
constexpr char32_t max_two_byte_utf8_codepoint     = 0x7ff;
constexpr char32_t max_three_byte_utf8_codepoint   = 0xffff;
constexpr char32_t max_unicode_codepoint           = 0x10ffff;

bool equivalent_predicates(character_predicate const& left, character_predicate const& right)
{
  if (left.recognized != right.recognized || left.negated != right.negated ||
      left.matches_newline != right.matches_newline ||
      left.extended_newline != right.extended_newline ||
      left.ranges.size() != right.ranges.size()) {
    return false;
  }
  return std::ranges::equal(left.ranges, right.ranges, [](auto& lhs, auto& rhs) {
    return lhs.first == rhs.first && lhs.last == rhs.last;
  });
}

std::optional<builtin_character_class> adapted_builtin(predicate_class value)
{
  switch (value) {
    case predicate_class::DIGIT: return builtin_character_class::DIGIT;
    case predicate_class::NOT_DIGIT: return builtin_character_class::NOT_DIGIT;
    case predicate_class::WORD: return builtin_character_class::WORD;
    case predicate_class::NOT_WORD: return builtin_character_class::NOT_WORD;
    case predicate_class::SPACE: return builtin_character_class::SPACE;
    case predicate_class::NOT_SPACE: return builtin_character_class::NOT_SPACE;
    case predicate_class::NONE:
    case predicate_class::ANY: return std::nullopt;
  }
  return std::nullopt;
}

std::optional<std::uint32_t> repeated_predicate_count(deterministic_nfa_graph const& graph)
{
  character_predicate const* predicate = nullptr;
  for (auto& node : graph.nodes) {
    if (!node.consumes) { continue; }
    if (predicate == nullptr) {
      predicate = &node.predicate;
    } else if (!equivalent_predicates(*predicate, node.predicate)) {
      return std::nullopt;
    }
  }
  if (predicate == nullptr) { return std::nullopt; }

  enum class visit_state : std::uint8_t { UNVISITED = 0, VISITING = 1, COMPLETE = 2 };
  std::vector<visit_state> states(graph.nodes.size(), visit_state::UNVISITED);
  std::vector<std::optional<std::uint32_t>> counts(graph.nodes.size());
  auto visit = [&](auto&& self, std::size_t index) -> std::optional<std::uint32_t> {
    if (index >= graph.nodes.size() || states[index] == visit_state::VISITING) {
      return std::nullopt;
    }
    if (states[index] == visit_state::COMPLETE) { return counts[index]; }
    states[index] = visit_state::VISITING;
    auto& node    = graph.nodes[index];
    std::optional<std::uint32_t> suffix =
      node.accepts ? std::optional<std::uint32_t>{0U} : std::nullopt;
    for (auto target : node.targets) {
      auto target_count = self(self, target);
      if (!target_count.has_value() || (suffix.has_value() && *suffix != *target_count)) {
        states[index] = visit_state::COMPLETE;
        return std::nullopt;
      }
      suffix = target_count;
    }
    if (!suffix.has_value() ||
        (node.consumes && *suffix == std::numeric_limits<std::uint32_t>::max())) {
      states[index] = visit_state::COMPLETE;
      return std::nullopt;
    }
    counts[index] = *suffix + static_cast<std::uint32_t>(node.consumes);
    states[index] = visit_state::COMPLETE;
    return counts[index];
  };
  auto count = visit(visit, graph.entry);
  return count.has_value() && *count != 0U ? count : std::nullopt;
}

std::optional<std::uint32_t> predicate_byte_width(character_predicate const& predicate,
                                                  character_mode characters)
{
  if (characters == character_mode::BYTES) { return 1U; }
  if (predicate.negated || predicate.ranges.empty()) { return std::nullopt; }

  auto utf8_width = [](char32_t codepoint) {
    auto value = static_cast<std::uint32_t>(codepoint);
    return value <= max_ascii_codepoint             ? 1U
           : value <= max_two_byte_utf8_codepoint   ? 2U
           : value <= max_three_byte_utf8_codepoint ? 3U
                                                    : 4U;
  };
  auto width = utf8_width(predicate.ranges.front().first);
  for (auto range : predicate.ranges) {
    if (utf8_width(range.first) != width || utf8_width(range.last) != width) {
      return std::nullopt;
    }
  }
  return width;
}

std::optional<std::uint32_t> fixed_match_byte_width(deterministic_nfa_graph const& graph,
                                                    character_mode characters)
{
  enum class visit_state : std::uint8_t { UNVISITED = 0, VISITING = 1, COMPLETE = 2 };
  std::vector<visit_state> states(graph.nodes.size(), visit_state::UNVISITED);
  std::vector<std::optional<std::uint32_t>> widths(graph.nodes.size());

  auto visit = [&](auto&& self, std::size_t index) -> std::optional<std::uint32_t> {
    if (index >= graph.nodes.size()) { return std::nullopt; }
    if (states[index] == visit_state::VISITING) { return std::nullopt; }
    if (states[index] == visit_state::COMPLETE) { return widths[index]; }
    states[index] = visit_state::VISITING;

    auto& node = graph.nodes[index];
    auto own   = node.consumes ? predicate_byte_width(node.predicate, characters)
                               : std::optional<std::uint32_t>{0U};
    if (!own.has_value()) {
      states[index] = visit_state::COMPLETE;
      return std::nullopt;
    }

    std::optional<std::uint32_t> suffix =
      node.accepts ? std::optional<std::uint32_t>{0U} : std::nullopt;
    for (auto target : node.targets) {
      auto target_width = self(self, target);
      if (!target_width.has_value() || (suffix.has_value() && *suffix != *target_width)) {
        states[index] = visit_state::COMPLETE;
        return std::nullopt;
      }
      suffix = target_width;
    }
    if (!suffix.has_value() || *own > std::numeric_limits<std::uint32_t>::max() - *suffix) {
      states[index] = visit_state::COMPLETE;
      return std::nullopt;
    }
    widths[index] = *own + *suffix;
    states[index] = visit_state::COMPLETE;
    return widths[index];
  };

  auto width = visit(visit, graph.entry);
  return width.has_value() && *width != 0U ? width : std::nullopt;
}

void build_start_byte_filter(deterministic_machine& machine)
{
  if ((machine.initial_state & 0x8000U) != 0 || machine.dead_state > machine.state_mask ||
      machine.class_count == 0U) {
    return;
  }
  auto initial = static_cast<std::size_t>(machine.initial_state & machine.state_mask);
  auto offset  = initial * machine.class_count;
  if (offset + machine.class_count > machine.transitions.size()) { return; }

  std::size_t candidates        = 0;
  auto previous_ascii_candidate = false;
  for (std::size_t byte = 0; byte < machine.byte_classes.size(); ++byte) {
    auto transition = machine.transitions[offset + machine.byte_classes[byte]];
    auto target     = static_cast<std::uint16_t>(transition & machine.state_mask);
    auto candidate  = target != machine.dead_state;
    if (byte < 128U && candidate && !previous_ascii_candidate) { ++machine.start_byte_range_count; }
    if (byte < 128U) { previous_ascii_candidate = candidate; }
    if (!candidate) { continue; }
    machine.start_byte_bitmap[byte / 64U] |= std::uint64_t{1} << (byte % 64U);
    ++candidates;
  }
  // sparse, simple ranges repay the extra candidate-dispatch control flow.
  machine.start_byte_filter =
    candidates != 0U && candidates <= 16U && machine.start_byte_range_count <= 2U;
}

void build_assertion_start_byte_filter(deterministic_machine& machine)
{
  if (!machine.assertion_aware || machine.class_count == 0U || machine.boundary_class_count == 0U ||
      machine.dead_state > machine.state_mask) {
    return;
  }
  auto first_boundary =
    machine.boundary_accepts.begin() + machine.initial_state * machine.boundary_class_count;
  // A nullable match can succeed before a byte that cannot start a consuming path.
  if (std::ranges::any_of(first_boundary,
                          first_boundary + machine.boundary_class_count,
                          [](auto accepts) { return accepts != 0; })) {
    return;
  }
  std::size_t candidates        = 0;
  auto previous_ascii_candidate = false;
  for (std::size_t byte = 0; byte < machine.byte_classes.size(); ++byte) {
    auto candidate = false;
    for (std::size_t boundary = 0; boundary < machine.boundary_class_count; ++boundary) {
      auto index = (static_cast<std::size_t>(machine.initial_state) * machine.boundary_class_count +
                    boundary) *
                     machine.class_count +
                   machine.byte_classes[byte];
      if (index >= machine.transitions.size()) { return; }
      auto target = static_cast<std::uint16_t>(machine.transitions[index] & machine.state_mask);
      candidate |= target != machine.dead_state;
    }
    if (byte < 128U && candidate && !previous_ascii_candidate) { ++machine.start_byte_range_count; }
    if (byte < 128U) { previous_ascii_candidate = candidate; }
    if (!candidate) { continue; }
    machine.start_byte_bitmap[byte / 64U] |= std::uint64_t{1} << (byte % 64U);
    ++candidates;
  }
  machine.start_byte_filter =
    candidates != 0U && candidates <= 16U && machine.start_byte_range_count <= 2U;
}

void build_restart_acceleration(deterministic_machine& machine)
{
  if ((machine.initial_state & 0x8000U) != 0 || machine.class_count == 0U ||
      machine.dead_state > machine.state_mask) {
    return;
  }
  auto initial    = static_cast<std::uint16_t>(machine.initial_state & machine.state_mask);
  auto transition = [&](std::uint16_t state, std::uint16_t character_class) {
    return machine
      .transitions[static_cast<std::size_t>(state) * machine.class_count + character_class];
  };

  auto prefix_state = std::numeric_limits<std::uint16_t>::max();
  std::vector<bool> prefix_classes(machine.class_count);
  // every skipped suffix must be in the same prefix state at the failure byte.
  for (std::uint16_t character_class = 0; character_class < machine.class_count;
       ++character_class) {
    auto encoded = transition(initial, character_class);
    auto target  = static_cast<std::uint16_t>(encoded & machine.state_mask);
    if (target == machine.dead_state) { continue; }
    if ((encoded & 0xC000U) != 0U || target == initial) { return; }
    if (prefix_state == std::numeric_limits<std::uint16_t>::max()) {
      prefix_state = target;
    } else if (target != prefix_state) {
      return;
    }
    prefix_classes[character_class] = true;
  }
  if (prefix_state == std::numeric_limits<std::uint16_t>::max()) { return; }

  for (std::uint16_t character_class = 0; character_class < machine.class_count;
       ++character_class) {
    if (!prefix_classes[character_class]) { continue; }
    auto encoded = transition(prefix_state, character_class);
    if ((encoded & 0x4000U) != 0U || (encoded & machine.state_mask) != prefix_state) { return; }
  }
  for (std::uint16_t state = 0; state < machine.state_count; ++state) {
    if (state == initial || state == prefix_state) { continue; }
    for (std::uint16_t character_class = 0; character_class < machine.class_count;
         ++character_class) {
      if ((transition(state, character_class) & machine.state_mask) == prefix_state) { return; }
    }
  }
  machine.restart_state = prefix_state;
}

// A failed candidate also rules out starts encountered while every residual
// contains the initial language. Prove a conservative, one-transition simulation:
// an initial transition must either accept immediately in the covering state or
// reach the identical residual. No priority or match-end information is discarded
// on successful candidates.
void build_restart_coverage(deterministic_machine& machine)
{
  constexpr std::uint16_t accept_flag      = 0x8000U;
  constexpr std::uint16_t stop_before_flag = 0x4000U;
  constexpr auto mask_bits = std::numeric_limits<decltype(machine.restart_cover_mask)>::digits;
  if (machine.scan_input || machine.assertion_aware || machine.accept_assertion ||
      machine.capture_one_pass || machine.accept_at_end ||
      (machine.initial_state & accept_flag) != 0 || machine.state_count > mask_bits ||
      machine.class_count == 0) {
    return;
  }
  auto const initial = machine.initial_state & machine.state_mask;
  auto transition    = [&](std::size_t state, std::size_t cls) {
    return machine.transitions[state * machine.class_count + cls];
  };
  for (std::size_t state = 0; state < machine.state_count; ++state) {
    if (state == machine.dead_state) { continue; }
    auto covers = true;
    for (std::size_t cls = 0; cls < machine.class_count && covers; ++cls) {
      auto const first = transition(initial, cls);
      if ((first & machine.state_mask) == machine.dead_state && !(first & accept_flag)) {
        continue;
      }
      auto const next = transition(state, cls);
      covers =
        !(first & stop_before_flag) &&
        ((next & accept_flag) || (!(next & stop_before_flag) && !(first & accept_flag) &&
                                  (next & machine.state_mask) == (first & machine.state_mask)));
    }
    if (covers) { machine.restart_cover_mask |= std::uint32_t{1} << state; }
  }
  // An initial state alone cannot accelerate a consuming prefix.
  if (machine.restart_cover_mask == (std::uint32_t{1} << initial)) {
    machine.restart_cover_mask = 0;
  }
  if (machine.restart_cover_mask == 0) { return; }

  // A candidate can fail only before its first acceptance. If every residual
  // reachable without accepting covers the initial language, the failure byte
  // itself supplies the restart position. Successful scans need no bookkeeping,
  // even if their greedy continuation enters other residuals afterwards.
  auto covers_all       = true;
  std::uint32_t visited = 0;
  std::vector<std::size_t> pending{static_cast<std::size_t>(initial)};
  while (!pending.empty() && covers_all) {
    auto const state = pending.back();
    pending.pop_back();
    auto const bit = std::uint32_t{1} << state;
    if (visited & bit) { continue; }
    visited |= bit;
    if (!(machine.restart_cover_mask & bit)) {
      covers_all = false;
      break;
    }
    for (std::size_t cls = 0; cls < machine.class_count; ++cls) {
      auto const encoded = transition(state, cls);
      if (encoded & (accept_flag | stop_before_flag)) { continue; }
      auto const target = encoded & machine.state_mask;
      if (target != machine.dead_state) { pending.push_back(target); }
    }
  }
  machine.restart_cover_all = covers_all;
}

void set_machine_bit(std::vector<std::uint64_t>& bits, std::size_t index)
{
  bits[index / 64] |= std::uint64_t{1} << (index % 64);
}

bool machine_bit(std::vector<std::uint64_t> const& bits, std::size_t index)
{
  return (bits[index / 64] & (std::uint64_t{1} << (index % 64))) != 0;
}

character_predicate singleton_predicate(char32_t value)
{
  character_predicate result;
  result.ranges.push_back({value, value});
  return result;
}

std::optional<deterministic_nfa_graph> make_deterministic_graph(instruction_ir const& ir)
{
  if (ir.entry >= ir.blocks.size()) { return std::nullopt; }
  std::vector<std::size_t> block_starts(ir.blocks.size());
  std::vector<std::size_t> block_lengths(ir.blocks.size(), 1);
  std::size_t node_count = 0;
  for (auto& block : ir.blocks) {
    match_character const* match    = nullptr;
    match_literal const* literal    = nullptr;
    can_peek const* peek            = nullptr;
    advance_cursor const* advance   = nullptr;
    test_assertion const* assertion = nullptr;
    bool accepts                    = false;
    for (auto& item : block.instructions) {
      if (auto* candidate = std::get_if<match_character>(&item)) { match = candidate; }
      if (auto* candidate = std::get_if<match_literal>(&item)) { literal = candidate; }
      if (auto* candidate = std::get_if<can_peek>(&item)) { peek = candidate; }
      if (auto* candidate = std::get_if<advance_cursor>(&item)) { advance = candidate; }
      if (auto* candidate = std::get_if<test_assertion>(&item)) {
        if (assertion != nullptr) { return std::nullopt; }
        assertion = candidate;
      }
      if (std::holds_alternative<emit_accept>(item)) { accepts = true; }
    }
    if (match != nullptr && literal != nullptr) { return std::nullopt; }
    if ((match != nullptr || literal != nullptr) && (accepts || assertion != nullptr)) {
      return std::nullopt;
    }
    if (match != nullptr && (peek == nullptr || peek->characters != 1 || advance == nullptr ||
                             advance->characters != 1)) {
      return std::nullopt;
    }
    if (literal != nullptr) {
      if (literal->value.empty() || peek == nullptr || peek->characters != literal->value.size() ||
          advance == nullptr || advance->characters != literal->value.size()) {
        return std::nullopt;
      }
      block_lengths[block.id] = literal->value.size();
    }
    block_starts[block.id] = node_count;
    node_count += block_lengths[block.id];
  }
  if (node_count == 0) { return std::nullopt; }

  deterministic_nfa_graph graph;
  graph.nodes.resize(node_count);
  if (!ir.lookarounds.empty()) { graph.lookarounds.resize(node_count); }
  graph.entry = block_starts[ir.entry];
  for (auto& block : ir.blocks) {
    auto start                      = block_starts[block.id];
    match_character const* match    = nullptr;
    match_literal const* literal    = nullptr;
    write_capture const* capture    = nullptr;
    test_assertion const* assertion = nullptr;
    for (auto& item : block.instructions) {
      if (auto* candidate = std::get_if<match_character>(&item)) { match = candidate; }
      if (auto* candidate = std::get_if<match_literal>(&item)) { literal = candidate; }
      if (auto* candidate = std::get_if<write_capture>(&item)) { capture = candidate; }
      if (auto* candidate = std::get_if<test_assertion>(&item)) {
        if (candidate->kind == assertion_kind::LOOKAROUND) {
          graph.lookarounds[start] = *candidate;
        } else {
          assertion = candidate;
        }
      }
      if (std::holds_alternative<emit_accept>(item)) { graph.nodes[start].accepts = true; }
    }
    if (capture != nullptr) { graph.nodes[start].capture = *capture; }
    if (assertion != nullptr) { graph.nodes[start].assertion = assertion->kind; }

    auto append_successors = [&](deterministic_nfa_node& node) {
      auto successors = block.successors;
      std::ranges::stable_sort(
        successors, [](auto& left, auto& right) { return left.priority < right.priority; });
      for (auto edge : successors) {
        node.targets.push_back(block_starts[edge.target]);
      }
    };

    if (match != nullptr) {
      graph.nodes[start].predicate = match->predicate;
      graph.nodes[start].consumes  = true;
      append_successors(graph.nodes[start]);
    } else if (literal != nullptr) {
      for (std::size_t index = 0; index < literal->value.size(); ++index) {
        auto& node     = graph.nodes[start + index];
        node.predicate = singleton_predicate(literal->value[index]);
        node.consumes  = true;
        if (index + 1 < literal->value.size()) {
          node.targets.push_back(start + index + 1);
        } else {
          append_successors(node);
        }
      }
    } else {
      append_successors(graph.nodes[start]);
    }
  }
  return graph;
}

// Compare membership, including predicates whose spelling/category differs (for
// example dot versus a negated newline class). Every possible change in either
// predicate's membership is a range endpoint or a configured line terminator.
bool same_character_set(character_predicate const& left, character_predicate const& right)
{
  // Normalized classes usually agree directly, avoiding repeated Unicode range
  // searches for every required character of a long word run.
  if (left.recognized != predicate_class::ANY && right.recognized != predicate_class::ANY &&
      left.negated == right.negated &&
      std::ranges::equal(left.ranges, right.ranges, [](auto lhs, auto rhs) {
        return lhs.first == rhs.first && lhs.last == rhs.last;
      })) {
    return true;
  }
  auto same = [&](char32_t value) { return left.matches(value) == right.matches(value); };
  constexpr std::array character_set_boundaries{
    U'\0', U'\n', U'\r', U'\u0085', U'\u2028', U'\u2029', max_unicode_codepoint};
  for (auto value : character_set_boundaries) {
    if (!same(value)) { return false; }
    if (value > 0 && !same(value - 1)) { return false; }
    if (value < max_unicode_codepoint && !same(value + 1)) { return false; }
  }
  for (auto* predicate : {&left, &right}) {
    for (auto range : predicate->ranges) {
      if (!same(range.first) || !same(range.last)) { return false; }
      if (range.first > 0 && !same(range.first - 1)) { return false; }
      if (range.last < max_unicode_codepoint && !same(range.last + 1)) { return false; }
    }
  }
  return true;
}

std::optional<std::size_t> skip_epsilon_chain(deterministic_nfa_graph const& graph,
                                              std::size_t current)
{
  for (std::size_t steps = 0; steps < graph.nodes.size(); ++steps) {
    if (current >= graph.nodes.size()) { return std::nullopt; }
    auto const& node = graph.nodes[current];
    if (node.capture) { return std::nullopt; }
    if (node.consumes || node.assertion || node.accepts || node.targets.size() != 1U) {
      return current;
    }
    current = node.targets.front();
  }
  return std::nullopt;
}

// Recognize a chain of identical predicates followed by a greedy single-character
// loop, a terminal assertion, and acceptance. Branch order proves greediness;
// the back edge proves an unbounded run rather than a bounded/optional suffix.
std::optional<std::uint32_t> terminal_run_minimum(deterministic_nfa_graph const& graph,
                                                  std::size_t start,
                                                  character_predicate const& predicate,
                                                  assertion_kind assertion)
{
  auto current          = skip_epsilon_chain(graph, start);
  std::uint32_t minimum = 0;
  for (std::size_t steps = 0; current && steps < graph.nodes.size(); ++steps) {
    auto const& node = graph.nodes[*current];
    if (node.consumes && !node.assertion && !node.accepts && node.targets.size() == 1U &&
        same_character_set(node.predicate, predicate)) {
      ++minimum;
      current = skip_epsilon_chain(graph, node.targets.front());
      continue;
    }
    if (node.consumes || node.assertion || node.accepts || node.targets.size() != 2U) {
      return std::nullopt;
    }
    auto repeat = skip_epsilon_chain(graph, node.targets[0]);
    auto exit   = skip_epsilon_chain(graph, node.targets[1]);
    if (!repeat || !exit) { return std::nullopt; }
    auto const& repeated = graph.nodes[*repeat];
    auto const& terminal = graph.nodes[*exit];
    if (!repeated.consumes || repeated.assertion || repeated.accepts ||
        repeated.targets.size() != 1U || !same_character_set(repeated.predicate, predicate) ||
        skip_epsilon_chain(graph, repeated.targets.front()) != current || terminal.consumes ||
        terminal.accepts || terminal.assertion != assertion || terminal.targets.size() != 1U) {
      return std::nullopt;
    }
    auto accept = skip_epsilon_chain(graph, terminal.targets.front());
    if (!accept) { return std::nullopt; }
    auto const& accepting = graph.nodes[*accept];
    return accepting.accepts && !accepting.consumes && !accepting.assertion &&
               accepting.targets.empty()
             ? std::optional<std::uint32_t>{minimum}
             : std::nullopt;
  }
  return std::nullopt;
}

std::optional<std::vector<std::uint32_t>> make_deterministic_alphabet(
  std::vector<deterministic_nfa_node> const& nodes, deterministic_machine& machine)
{
  constexpr std::uint32_t unicode_limit = 0x110000;
  auto word_count                       = (nodes.size() + 63U) / 64U;
  std::vector<std::uint32_t> boundaries{0, 256, unicode_limit};
  for (auto& node : nodes) {
    if (!node.consumes) { continue; }
    if (node.predicate.recognized == predicate_class::ANY && !node.predicate.matches_newline) {
      boundaries.insert(boundaries.end(), {10, 11});
      if (node.predicate.extended_newline) {
        boundaries.insert(boundaries.end(), {13, 14, 133, 134, 8232, 8234});
      }
    }
    for (auto range : node.predicate.ranges) {
      auto first = static_cast<std::uint32_t>(range.first);
      auto last  = static_cast<std::uint32_t>(range.last);
      if (first < unicode_limit) { boundaries.push_back(first); }
      if (last < unicode_limit - 1) { boundaries.push_back(last + 1); }
    }
  }
  std::ranges::sort(boundaries);
  boundaries.erase(std::ranges::unique(boundaries).begin(), boundaries.end());

  std::map<std::vector<std::uint64_t>, std::uint16_t> class_ids;
  std::vector<std::uint32_t> representatives;
  std::vector<deterministic_interval> intervals;
  for (std::size_t index = 0; index + 1 < boundaries.size(); ++index) {
    auto first = boundaries[index];
    auto last  = boundaries[index + 1] - 1;
    if (first > last || first >= unicode_limit) { continue; }
    std::vector<std::uint64_t> signature(word_count);
    for (std::size_t node_index = 0; node_index < nodes.size(); ++node_index) {
      if (nodes[node_index].consumes &&
          nodes[node_index].predicate.matches(static_cast<char32_t>(first))) {
        set_machine_bit(signature, node_index);
      }
    }
    auto existing          = class_ids.find(signature);
    std::uint16_t class_id = 0;
    if (existing == class_ids.end()) {
      if (class_ids.size() >= 32767) { return std::nullopt; }
      class_id = static_cast<std::uint16_t>(class_ids.size());
      class_ids.emplace(std::move(signature), class_id);
      representatives.push_back(first);
    } else {
      class_id = existing->second;
    }
    intervals.push_back({first, last, class_id});
  }
  if (class_ids.empty()) { return std::nullopt; }

  machine.class_count        = static_cast<std::uint16_t>(class_ids.size());
  std::size_t interval_index = 0;
  for (std::size_t value = 0; value < machine.byte_classes.size(); ++value) {
    while (interval_index + 1 < intervals.size() && value > intervals[interval_index].last) {
      ++interval_index;
    }
    machine.byte_classes[value] = intervals[interval_index].class_id;
  }
  for (auto interval : intervals) {
    if (interval.last < 256) { continue; }
    interval.first = std::ranges::max(interval.first, 256U);
    if (!machine.unicode_intervals.empty() &&
        machine.unicode_intervals.back().class_id == interval.class_id &&
        machine.unicode_intervals.back().last + 1 == interval.first) {
      machine.unicode_intervals.back().last = interval.last;
    } else {
      machine.unicode_intervals.push_back(interval);
    }
  }
  return representatives;
}

bool has_unique_assertion_match_end(instruction_ir const& ir, deterministic_nfa_graph const& graph)
{
  // Without multiline matching, $ accepts only at EOF or before the final newline.
  // If no consuming node matches a newline, a single candidate start cannot reach
  // both positions. Branch priority then cannot change the observable match span.
  auto line_end_is_unique =
    !ir.options.multiline && std::ranges::none_of(graph.nodes, [&](auto const& node) {
      return node.consumes &&
             (node.predicate.matches(U'\n') ||
              (ir.options.extended_newline &&
               (node.predicate.matches(U'\r') || node.predicate.matches(U'\u0085') ||
                node.predicate.matches(U'\u2028') || node.predicate.matches(U'\u2029'))));
    });
  std::vector<bool> visited(graph.nodes.size());
  std::vector<std::size_t> pending{graph.entry};
  while (!pending.empty()) {
    auto index = pending.back();
    pending.pop_back();
    if (visited[index]) { continue; }
    visited[index]   = true;
    auto const& node = graph.nodes[index];
    if (node.assertion == assertion_kind::END_INPUT ||
        (line_end_is_unique && node.assertion == assertion_kind::END_LINE)) {
      continue;
    }
    if (node.accepts) { return false; }
    pending.insert(pending.end(), node.targets.begin(), node.targets.end());
  }
  return true;
}

bool has_unambiguous_branch_priorities(deterministic_nfa_graph const& graph,
                                       std::vector<std::uint32_t> const& representatives)
{
  struct first_set {
    std::vector<std::uint8_t> matches;
    bool nullable = false;
  };

  auto collect_first_set = [&](std::size_t start) {
    first_set result;
    result.matches.resize(representatives.size(), 0);
    std::vector<std::size_t> pending{start};
    std::vector<bool> visited(graph.nodes.size(), false);
    while (!pending.empty()) {
      auto index = pending.back();
      pending.pop_back();
      if (index >= graph.nodes.size() || visited[index]) { continue; }
      visited[index] = true;

      auto const& node = graph.nodes[index];
      if (node.accepts) { result.nullable = true; }
      if (node.consumes) {
        for (std::size_t character_index = 0; character_index < representatives.size();
             ++character_index) {
          auto code_point = static_cast<char32_t>(representatives[character_index]);
          if (node.predicate.matches(code_point)) { result.matches[character_index] = 1; }
        }
        continue;
      }
      pending.insert(pending.end(), node.targets.begin(), node.targets.end());
    }
    return result;
  };

  for (auto const& node : graph.nodes) {
    if (node.targets.size() < 2U) { continue; }

    std::vector<std::uint8_t> earlier(representatives.size());
    for (std::size_t branch_index = 0; branch_index < node.targets.size(); ++branch_index) {
      auto first = collect_first_set(node.targets[branch_index]);
      // An earlier empty alternative can win before a later consuming branch.
      if (first.nullable && branch_index + 1U < node.targets.size()) { return false; }
      for (std::size_t i = 0; i < representatives.size(); ++i) {
        if (earlier[i] && first.matches[i]) { return false; }
        earlier[i] |= first.matches[i];
      }
    }
  }
  return true;
}

std::optional<glushkov_machine> make_glushkov_machine(instruction_ir const& ir, bool scan_input)
{
  auto graph = make_deterministic_graph(ir);
  if (!graph) { return std::nullopt; }

  std::vector<std::size_t> positions;
  std::vector<std::size_t> position_ids(graph->nodes.size(),
                                        std::numeric_limits<std::size_t>::max());
  for (std::size_t index = 0; index < graph->nodes.size(); ++index) {
    auto& node = graph->nodes[index];
    if (node.capture.has_value() || node.assertion.has_value()) { return std::nullopt; }
    if (!node.consumes) { continue; }
    if (positions.size() == 64U) { return std::nullopt; }
    position_ids[index] = positions.size();
    positions.push_back(index);
  }
  if (positions.empty()) { return std::nullopt; }

  struct closure_result {
    std::uint64_t positions = 0;
    bool accepts : 1        = false;
  };
  // epsilon closure stops at consuming nodes because those nodes are the positions.
  auto close = [&](std::vector<std::size_t> seeds) {
    closure_result result;
    std::vector<bool> visited(graph->nodes.size(), false);
    while (!seeds.empty()) {
      auto index = seeds.back();
      seeds.pop_back();
      if (index >= graph->nodes.size() || visited[index]) { continue; }
      visited[index] = true;

      auto& node = graph->nodes[index];
      if (node.accepts) { result.accepts = true; }
      if (node.consumes) {
        result.positions |= std::uint64_t{1} << position_ids[index];
        continue;
      }
      seeds.insert(seeds.end(), node.targets.begin(), node.targets.end());
    }
    return result;
  };

  glushkov_machine machine;
  machine.position_count           = static_cast<std::uint8_t>(positions.size());
  machine.scan_input               = scan_input;
  machine.accept_at_end            = ir.control.require_end;
  machine.fixed_match_bytes        = fixed_match_byte_width(*graph, ir.options.characters);
  machine.repeated_predicate_count = repeated_predicate_count(*graph);
  if (machine.repeated_predicate_count.has_value()) {
    auto repeated = std::ranges::find_if(graph->nodes, [](auto& node) { return node.consumes; });
    machine.repeated_predicate_class = repeated->predicate.recognized;
  }

  auto initial = close({graph->entry});
  if (initial.accepts || initial.positions == 0U) { return std::nullopt; }
  machine.first_set = initial.positions;

  auto follow = std::array<std::uint64_t, 64>{};
  for (std::size_t position = 0; position < positions.size(); ++position) {
    auto& node       = graph->nodes[positions[position]];
    auto successors  = close(node.targets);
    follow[position] = successors.positions;
    if (successors.accepts) { machine.accept_mask |= std::uint64_t{1} << position; }
  }
  if (machine.accept_mask == 0U) { return std::nullopt; }

  auto representatives = make_deterministic_alphabet(graph->nodes, machine.alphabet);
  if (!representatives) { return std::nullopt; }
  // Position bits do not retain the ordered threads of the Thompson machine.
  // Trimming by position cannot resolve overlapping or nullable alternatives
  // whose priority depends on the path taken to reach them.
  if (ir.control.result != result_shape::BOOLEAN &&
      !has_unambiguous_branch_priorities(*graph, *representatives)) {
    return std::nullopt;
  }
  machine.reach_masks.reserve(representatives->size());
  for (auto representative : *representatives) {
    std::uint64_t reach = 0;
    for (std::size_t position = 0; position < positions.size(); ++position) {
      if (graph->nodes[positions[position]].predicate.matches(
            static_cast<char32_t>(representative))) {
        reach |= std::uint64_t{1} << position;
      }
    }
    machine.reach_masks.push_back(reach);
  }

  std::map<std::int32_t, std::uint64_t> span_sources;
  for (std::size_t position = 0; position < positions.size(); ++position) {
    for (std::size_t successor = 0; successor < positions.size(); ++successor) {
      if ((follow[position] & (std::uint64_t{1} << successor)) == 0U) { continue; }
      auto span = static_cast<std::int32_t>(successor) - static_cast<std::int32_t>(position);
      if (span > 0) {
        span_sources[span] |= std::uint64_t{1} << position;
      } else {
        machine.exception_mask |= std::uint64_t{1} << position;
        machine.exception_successors[position] |= std::uint64_t{1} << successor;
      }
    }
  }

  std::vector<std::pair<std::int32_t, std::uint64_t>> spans(span_sources.begin(),
                                                            span_sources.end());
  // common forward spans become shifts; uncommon and backward edges stay explicit.
  std::ranges::stable_sort(spans, [](auto& left, auto& right) {
    return std::popcount(left.second) > std::popcount(right.second);
  });
  auto shift_count = std::ranges::min(spans.size(), std::size_t{8});
  machine.shifts.reserve(shift_count);
  for (std::size_t index = 0; index < shift_count; ++index) {
    machine.shifts.push_back({spans[index].second, static_cast<std::uint8_t>(spans[index].first)});
  }
  for (std::size_t index = shift_count; index < spans.size(); ++index) {
    auto sources = spans[index].second;
    while (sources != 0U) {
      auto position = static_cast<std::size_t>(std::countr_zero(sources));
      sources &= sources - 1U;
      auto successor = position + static_cast<std::size_t>(spans[index].first);
      machine.exception_mask |= std::uint64_t{1} << position;
      machine.exception_successors[position] |= std::uint64_t{1} << successor;
    }
  }

  auto first_positions = machine.first_set;
  std::optional<std::uint8_t> start_byte;
  while (first_positions != 0U) {
    auto position = static_cast<std::size_t>(std::countr_zero(first_positions));
    first_positions &= first_positions - 1U;
    auto& predicate = graph->nodes[positions[position]].predicate;
    if (!predicate.is_singleton() || predicate.singleton() > max_ascii_codepoint) {
      start_byte.reset();
      break;
    }
    auto byte = static_cast<std::uint8_t>(predicate.singleton());
    if (start_byte.has_value() && *start_byte != byte) {
      start_byte.reset();
      break;
    }
    start_byte = byte;
  }
  machine.start_byte = start_byte;
  return machine;
}

// Boolean matching needs no thread priority or capture tags. Keep a bounded
// multiword position frontier when a one-word machine would spill into Thompson.
std::optional<wide_glushkov_machine> make_wide_glushkov_machine(instruction_ir const& ir)
{
  constexpr std::size_t word_bits         = 64;
  constexpr std::size_t maximum_positions = 4 * word_bits;
  constexpr std::size_t maximum_terms     = 128;
  auto graph                              = make_deterministic_graph(ir);
  if (!graph) { return std::nullopt; }
  std::vector<std::size_t> positions;
  std::vector<std::size_t> ids(graph->nodes.size());
  for (std::size_t i = 0; i < graph->nodes.size(); ++i) {
    auto const& node = graph->nodes[i];
    if (node.capture || node.assertion) { return std::nullopt; }
    if (!node.consumes) { continue; }
    if (positions.size() == maximum_positions) { return std::nullopt; }
    ids[i] = positions.size();
    positions.push_back(i);
  }
  if (positions.size() <= word_bits) { return std::nullopt; }
  auto const words = (positions.size() + word_bits - 1) / word_bits;
  struct closure_result {
    std::vector<std::uint64_t> bits;
    bool accepts = false;
  };
  auto close = [&](std::vector<std::size_t> seeds) {
    closure_result result{std::vector<std::uint64_t>(words)};
    std::vector<bool> seen(graph->nodes.size());
    while (!seeds.empty()) {
      auto const i = seeds.back();
      seeds.pop_back();
      if (seen[i]) { continue; }
      seen[i]          = true;
      auto const& node = graph->nodes[i];
      result.accepts |= node.accepts;
      if (node.consumes) {
        result.bits[ids[i] / word_bits] |= std::uint64_t{1} << (ids[i] % word_bits);
      } else {
        seeds.insert(seeds.end(), node.targets.begin(), node.targets.end());
      }
    }
    return result;
  };
  auto initial = close({graph->entry});
  if (initial.accepts) { return std::nullopt; }
  wide_glushkov_machine result;
  result.positions = positions.size();
  result.first     = std::move(initial.bits);
  result.accepts.resize(words);
  std::vector<std::pair<std::size_t, std::size_t>> edges;
  std::map<int, std::size_t> spans;
  for (std::size_t i = 0; i < positions.size(); ++i) {
    auto next = close(graph->nodes[positions[i]].targets);
    if (next.accepts) { result.accepts[i / word_bits] |= std::uint64_t{1} << (i % word_bits); }
    for (std::size_t w = 0; w < words; ++w) {
      for (auto bits = next.bits[w]; bits; bits &= bits - 1) {
        auto const j = w * word_bits + std::countr_zero(bits);
        edges.emplace_back(i, j);
        ++spans[static_cast<int>(j) - static_cast<int>(i)];
      }
    }
  }
  auto representatives = make_deterministic_alphabet(graph->nodes, result.alphabet);
  if (!representatives) { return std::nullopt; }
  for (auto cp : *representatives) {
    auto const base = result.reach.size();
    result.reach.resize(base + words);
    for (std::size_t i = 0; i < positions.size(); ++i) {
      if (graph->nodes[positions[i]].predicate.matches(static_cast<char32_t>(cp))) {
        result.reach[base + i / word_bits] |= std::uint64_t{1} << (i % word_bits);
      }
    }
  }
  // Forward simulation removes redundant Boolean threads. In particular, the
  // epsilon skips between identical optional copies otherwise create a dense
  // triangular follow graph even though one earlier copy subsumes later copies.
  // Only a completed greatest-fixed-point proof may remove an edge.
  std::vector<std::vector<std::uint64_t>> follow(positions.size(),
                                                 std::vector<std::uint64_t>(words));
  for (auto [i, j] : edges) {
    follow[i][j / word_bits] |= std::uint64_t{1} << (j % word_bits);
  }
  auto simulates = follow;
  for (auto& row : simulates) {
    std::ranges::fill(row, 0);
  }
  auto contains = [word_bits](auto const& bits, std::size_t i) {
    return (bits[i / word_bits] & (std::uint64_t{1} << (i % word_bits))) != 0;
  };
  for (std::size_t a = 0; a < positions.size(); ++a) {
    for (std::size_t b = 0; b < positions.size(); ++b) {
      bool includes = !contains(result.accepts, b) || contains(result.accepts, a);
      for (std::size_t cls = 0; includes && cls < representatives->size(); ++cls) {
        includes = !((result.reach[cls * words + b / word_bits] >> (b % word_bits)) & 1) ||
                   ((result.reach[cls * words + a / word_bits] >> (a % word_bits)) & 1);
      }
      if (includes) { simulates[a][b / word_bits] |= std::uint64_t{1} << (b % word_bits); }
    }
  }
  bool proved = false;
  for (std::size_t iteration = 0; iteration < maximum_positions; ++iteration) {
    auto covered = follow;
    for (auto& row : covered) {
      std::ranges::fill(row, 0);
    }
    for (auto [a, target] : edges) {
      for (std::size_t w = 0; w < words; ++w) {
        covered[a][w] |= simulates[target][w];
      }
    }
    bool changed = false;
    for (std::size_t a = 0; a < positions.size(); ++a) {
      for (std::size_t b = 0; b < positions.size(); ++b) {
        if (!contains(simulates[a], b)) { continue; }
        for (std::size_t w = 0; w < words; ++w) {
          if (follow[b][w] & ~covered[a][w]) {
            simulates[a][b / word_bits] &= ~(std::uint64_t{1} << (b % word_bits));
            changed = true;
            break;
          }
        }
      }
    }
    if (!changed) {
      proved = true;
      break;
    }
  }
  if (proved) {
    auto reduce = [&](auto const& original) {
      auto reduced = original;
      for (std::size_t b = 0; b < positions.size(); ++b) {
        if (!contains(original, b)) { continue; }
        for (std::size_t a = 0; a < positions.size(); ++a) {
          if (a == b || !contains(original, a) || !contains(simulates[a], b)) { continue; }
          if (a < b || !contains(simulates[b], a)) {
            reduced[b / word_bits] &= ~(std::uint64_t{1} << (b % word_bits));
            break;
          }
        }
      }
      return reduced;
    };
    result.first = reduce(result.first);
    edges.clear();
    spans.clear();
    for (std::size_t a = 0; a < positions.size(); ++a) {
      auto reduced = reduce(follow[a]);
      for (std::size_t b = 0; b < positions.size(); ++b) {
        if (!contains(reduced, b)) { continue; }
        edges.emplace_back(a, b);
        ++spans[static_cast<int>(b) - static_cast<int>(a)];
      }
    }
  }
  // Long linear edges become masked shifts, including cross-word carries.
  // Remaining fan-in edges share one masked test per destination bit and word.
  std::vector<std::pair<int, std::size_t>> ranked(spans.begin(), spans.end());
  std::ranges::stable_sort(ranked, [](auto a, auto b) { return a.second > b.second; });
  if (ranked.size() > 8) { ranked.resize(8); }
  std::vector<wide_glushkov_term> best;
  for (std::size_t shifts = 0; shifts <= ranked.size(); ++shifts) {
    std::map<std::tuple<std::size_t, std::size_t, int>, std::uint64_t> shifted;
    std::vector<std::vector<std::uint64_t>> remaining(positions.size(),
                                                      std::vector<std::uint64_t>(words));
    for (auto [i, j] : edges) {
      auto const span  = static_cast<int>(j) - static_cast<int>(i);
      auto const shift = std::ranges::any_of(
        ranked.begin(), ranked.begin() + shifts, [span](auto p) { return p.first == span; });
      if (shift) {
        shifted[{i / word_bits,
                 j / word_bits,
                 static_cast<int>(j % word_bits) - static_cast<int>(i % word_bits)}] |=
          std::uint64_t{1} << (i % word_bits);
      } else {
        remaining[i][j / word_bits] |= std::uint64_t{1} << (j % word_bits);
      }
    }
    std::vector<wide_glushkov_term> candidate;
    for (auto const& [key, sources] : shifted) {
      auto [source, target, amount] = key;
      candidate.push_back({sources, 0, source, target, amount, false});
    }
    // Factor shared successor sets before emitting exceptional edges. Nullable
    // bounded repetitions often form dense triangular follow relations; a
    // separate test for every edge would recreate their state-count cliff.
    auto partition = [&](auto&& self, std::size_t begin, std::size_t end) -> void {
      for (std::size_t target = 0; target < words; ++target) {
        auto common = remaining[begin][target];
        for (auto i = begin + 1; i < end; ++i) {
          common &= remaining[i][target];
        }
        if (!common) { continue; }
        std::vector<std::uint64_t> sources(words);
        for (auto i = begin; i < end; ++i) {
          sources[i / word_bits] |= std::uint64_t{1} << (i % word_bits);
          remaining[i][target] &= ~common;
        }
        for (std::size_t source = 0; source < words; ++source) {
          if (sources[source]) {
            candidate.push_back({sources[source], common, source, target, 0, true});
          }
        }
      }
      if (end - begin > 1) {
        auto const middle = begin + (end - begin) / 2;
        self(self, begin, middle);
        self(self, middle, end);
      }
    };
    partition(partition, 0, positions.size());
    if (best.empty() || candidate.size() < best.size()) { best = std::move(candidate); }
  }
  if (best.size() > maximum_terms) { return std::nullopt; }
  result.terms = std::move(best);
  return result;
}

bool prefer_glushkov(glushkov_machine const& machine,
                     std::optional<deterministic_machine> const& deterministic)
{
  if (!deterministic.has_value()) { return true; }

  auto exceptions = std::popcount(machine.exception_mask);
  // Small position machines stay entirely in registers and avoid even the compact DFA's table
  // lookup. Use larger machines only when they remove a large table or form a long linear graph.
  auto small = machine.position_count <= 8U && exceptions <= 2;
  auto large_linear =
    machine.position_count >= 32U && machine.shifts.size() == 1U && machine.exception_mask == 0U;
  return small || (deterministic->transition_address_space == 1U && exceptions <= 5) ||
         large_linear;
}

std::uint8_t assertion_bit(assertion_kind assertion)
{
  return static_cast<std::uint8_t>(1U << static_cast<std::uint8_t>(assertion));
}

std::optional<deterministic_machine> make_assertion_deterministic_machine(
  instruction_ir const& ir, deterministic_nfa_graph const& graph, bool scan_input)
{
  deterministic_machine machine;
  machine.scan_input      = scan_input;
  machine.accept_at_end   = ir.control.require_end;
  machine.state_mask      = 32767U;
  machine.assertion_aware = true;
  for (auto& node : graph.nodes) {
    if (node.capture.has_value()) { return std::nullopt; }
    if (node.assertion && *node.assertion > assertion_kind::LOOKAROUND) { return std::nullopt; }
    if (node.assertion.has_value()) { machine.assertion_mask |= assertion_bit(*node.assertion); }
  }
  if (machine.assertion_mask == 0) { return std::nullopt; }

  std::vector<std::uint8_t> context_masks;
  for (std::uint8_t mask = 0; mask < 64U; ++mask) {
    auto relevant = static_cast<std::uint8_t>(mask & machine.assertion_mask);
    if (std::ranges::find(context_masks, relevant) == context_masks.end()) {
      context_masks.push_back(relevant);
    }
  }
  machine.boundary_class_count = static_cast<std::uint8_t>(context_masks.size());

  auto representatives = make_deterministic_alphabet(graph.nodes, machine);
  if (!representatives) { return std::nullopt; }
  // The assertion DFA does not retain prioritized threads. A unique possible end
  // makes branch order irrelevant to spans; otherwise require disjoint first sets.
  if (ir.control.result != result_shape::BOOLEAN && !has_unique_assertion_match_end(ir, graph) &&
      !has_unambiguous_branch_priorities(graph, *representatives)) {
    return std::nullopt;
  }

  struct assertion_closure {
    std::vector<std::size_t> consumers = std::vector<std::size_t>{};
    bool accepts : 1                   = false;
  };
  auto close = [&](std::vector<std::size_t> seeds, std::uint8_t assertion_mask) {
    assertion_closure result;
    std::vector<bool> visited(graph.nodes.size());
    std::vector<std::size_t> work;
    for (auto seed = seeds.rbegin(); seed != seeds.rend(); ++seed) {
      work.push_back(*seed);
    }
    while (!work.empty()) {
      auto index = work.back();
      work.pop_back();
      if (visited[index]) { continue; }
      visited[index] = true;
      auto& node     = graph.nodes[index];
      if (node.assertion.has_value() && (assertion_mask & assertion_bit(*node.assertion)) == 0) {
        continue;
      }
      if (node.accepts) { result.accepts = true; }
      if (node.consumes) {
        result.consumers.push_back(index);
        continue;
      }
      for (auto target = node.targets.rbegin(); target != node.targets.rend(); ++target) {
        work.push_back(*target);
      }
    }
    std::ranges::sort(result.consumers);
    result.consumers.erase(std::ranges::unique(result.consumers).begin(), result.consumers.end());
    return result;
  };
  auto canonicalize = [](std::vector<std::size_t>& state) {
    std::ranges::sort(state);
    state.erase(std::ranges::unique(state).begin(), state.end());
  };

  constexpr std::size_t max_table_items = 4U * 1024U * 1024U;
  std::map<std::vector<std::size_t>, std::uint16_t> state_ids;
  std::vector<std::vector<std::size_t>> states{{graph.entry}};
  state_ids.emplace(states.front(), 0);
  machine.dead_state = std::numeric_limits<std::uint16_t>::max();
  for (std::size_t state_index = 0; state_index < states.size(); ++state_index) {
    if (states.size() * context_masks.size() * representatives->size() > max_table_items) {
      return std::nullopt;
    }
    for (auto context : context_masks) {
      auto seeds = states[state_index];
      if (scan_input) {
        seeds.push_back(graph.entry);
        canonicalize(seeds);
      }
      auto closure = close(std::move(seeds), context);
      machine.boundary_accepts.push_back(closure.accepts ? 1U : 0U);
      for (auto representative : *representatives) {
        std::vector<std::size_t> next;
        for (auto node_index : closure.consumers) {
          auto& node = graph.nodes[node_index];
          if (!node.predicate.matches(static_cast<char32_t>(representative))) { continue; }
          next.insert(next.end(), node.targets.begin(), node.targets.end());
        }
        canonicalize(next);
        auto existing        = state_ids.find(next);
        std::uint16_t target = 0;
        if (existing == state_ids.end()) {
          if (states.size() >= machine.state_mask) { return std::nullopt; }
          target = static_cast<std::uint16_t>(states.size());
          state_ids.emplace(next, target);
          states.push_back(std::move(next));
        } else {
          target = existing->second;
        }
        if (states[target].empty()) { machine.dead_state = target; }
        machine.transitions.push_back(
          static_cast<std::uint16_t>(target | (closure.accepts ? 0x8000U : 0U)));
      }
    }
  }
  machine.initial_state = 0;
  machine.state_count   = static_cast<std::uint16_t>(states.size());
  if (machine.transitions.size() * sizeof(std::uint16_t) > 32U * 1024U) {
    machine.transition_address_space = 1;
  }
  build_assertion_start_byte_filter(machine);
  return machine;
}

// Collapse self-loop runs whose tag updates are independent and idempotent.
void compose_tagged_runs(tagged_dfa_machine& machine)
{
  auto stride = machine.alphabet.class_count + 1U;
  machine.runs.resize(machine.states);
  for (std::size_t state = 0; state < machine.states; ++state) {
    std::map<std::vector<int>, std::vector<std::size_t>> candidates;
    for (std::size_t cls = 0; cls < machine.alphabet.class_count; ++cls) {
      auto const& edge = machine.edges[state * stride + cls];
      if (edge.target != static_cast<int>(state)) { continue; }
      bool independent = true;
      for (std::size_t i = 0; i < edge.sources.size(); ++i) {
        independent &= edge.sources[i] < 0 || edge.sources[i] == static_cast<int>(i);
      }
      if (independent) { candidates[edge.sources].push_back(cls); }
    }
    std::size_t best = 0;
    for (auto const& [updates, classes] : candidates) {
      auto weight = static_cast<std::size_t>(std::ranges::count_if(
        machine.alphabet.byte_classes,
        [&](auto cls) { return std::ranges::find(classes, cls) != classes.end(); }));
      if (weight > best) {
        best                = weight;
        machine.runs[state] = {classes, updates};
      }
    }
  }
}

// Determinize ordered configurations together with symbolic tag versions. Epsilon
// closure is delayed until the lookahead is known, so tag writes use the current
// input boundary. Pending accept configurations retain their own end and tags.
std::optional<tagged_dfa_machine> make_tagged_dfa(instruction_ir const& ir,
                                                  std::vector<std::size_t> const& slots,
                                                  bool anchored,
                                                  std::string& rejection_reason)
{
  auto reject = [&](std::string_view reason) -> std::optional<tagged_dfa_machine> {
    rejection_reason = reason;
    return std::nullopt;
  };
  auto graph = make_deterministic_graph(ir);
  if (!graph) { return reject("unsupported instruction graph"); }
  if (!graph->lookarounds.empty()) { return reject("nested lookaround"); }
  if (graph->nodes.size() > 4096) { return reject("NFA-node budget"); }
  // The existing straight-line capture emitter already avoids frontiers and
  // per-character state dispatch. Keep that specialization for linear graphs.
  if (ir.control.result == result_shape::CAPTURES &&
      std::ranges::all_of(graph->nodes,
                          [](auto const& node) { return node.targets.size() <= 1; })) {
    return reject("existing linear capture path");
  }
  tagged_dfa_machine machine;
  machine.slots    = slots;
  machine.anchored = anchored;
  for (auto const& node : graph->nodes) {
    if (!node.assertion) { continue; }
    auto kind = *node.assertion;
    if (kind == assertion_kind::END_INPUT) { continue; }
    if (anchored && (kind == assertion_kind::BEGIN_INPUT ||
                     (kind == assertion_kind::BEGIN_LINE && !ir.options.multiline))) {
      continue;
    }
    if (kind > assertion_kind::END_LINE) { return reject("unsupported assertion context"); }
    machine.alphabet.assertion_mask |= assertion_bit(kind);
  }
  std::vector<std::uint8_t> context_masks;
  for (std::uint8_t mask = 0; mask < 64; ++mask) {
    auto relevant = static_cast<std::uint8_t>(mask & machine.alphabet.assertion_mask);
    if (std::ranges::find(context_masks, relevant) == context_masks.end()) {
      context_masks.push_back(relevant);
    }
  }
  machine.alphabet.boundary_class_count = static_cast<std::uint8_t>(context_masks.size());
  auto representatives = make_deterministic_alphabet(graph->nodes, machine.alphabet);
  if (!representatives) { return reject("unsupported alphabet"); }
  auto const classes        = representatives->size();
  auto const pending_accept = graph->nodes.size();
  struct configuration {
    std::size_t node;
    std::vector<int> tags;
    bool operator==(configuration const&) const = default;
  };
  using state = std::vector<configuration>;
  auto key    = [](state const& value) {
    std::vector<int> result;
    for (auto const& config : value) {
      result.push_back(static_cast<int>(config.node));
      result.insert(result.end(), config.tags.begin(), config.tags.end());
    }
    return result;
  };
  std::vector<state> states{{{graph->entry, std::vector<int>(slots.size() + 2, -1)}}};
  std::map<std::vector<int>, int> ids{{key(states.front()), 0}};
  auto max_states = std::ranges::min(std::size_t{4096}, ir.options.limits.max_states);
  auto max_edges  = std::ranges::min(std::size_t{262144}, ir.options.limits.max_transitions);
  // Bound both the interned symbolic histories and transient closure work.
  constexpr std::size_t max_history_words = 16U * 1024U * 1024U;
  auto const words_per_config             = 2 * (slots.size() + 2) + 9;
  std::size_t history_words               = words_per_config;
  for (std::size_t id = 0; id < states.size(); ++id) {
    auto const projected_transitions = states.size() * (classes + 1) * context_masks.size();
    if (projected_transitions > max_edges) { return reject("DFA-transition budget"); }
    for (std::size_t encoded = 0; encoded < (classes + 1) * context_masks.size(); ++encoded) {
      auto cls       = encoded % (classes + 1);
      auto context   = context_masks[encoded / (classes + 1)];
      bool const eof = cls == classes;
      std::vector<bool> visited(graph->nodes.size() + 1);
      state work;
      for (auto it = states[id].rbegin(); it != states[id].rend(); ++it) {
        work.push_back(*it);
      }
      state seeds;
      std::vector<bool> seeded(graph->nodes.size() + 1);
      std::optional<configuration> accepted;
      while (!work.empty()) {
        auto current = std::move(work.back());
        work.pop_back();
        if (visited[current.node]) { continue; }
        visited[current.node] = true;
        if (current.node == pending_accept) {
          accepted = std::move(current);
          break;
        }
        auto const& node = graph->nodes[current.node];
        // Each scan start owns a whole-match begin tag. Existing configurations
        // precede fresh starts, preserving earliest-start priority.
        if (current.node == graph->entry && current.tags[slots.size()] == -1) {
          current.tags[slots.size()] = -2;
        }
        if (node.assertion) {
          auto kind = *node.assertion;
          if (kind == assertion_kind::END_INPUT) {
            if (!eof) { continue; }
          } else if ((machine.alphabet.assertion_mask & assertion_bit(kind)) != 0) {
            if ((context & assertion_bit(kind)) == 0) { continue; }
          } else if (id != 0) {
            continue;
          }
        }
        if (node.capture) {
          auto slot = node.capture->capture_index * 2U +
                      (node.capture->action == capture_action::END ? 1U : 0U);
          auto found = std::ranges::find(slots, slot);
          if (found != slots.end()) { current.tags[found - slots.begin()] = -2; }
          if (node.capture->action == capture_action::BEGIN) {
            auto end = std::ranges::find(slots, slot + 1);
            if (end != slots.end()) { current.tags[end - slots.begin()] = -1; }
          }
        }
        if (node.accepts) {
          if (!ir.control.require_end || eof) {
            current.tags.back() = -2;
            current.node        = pending_accept;
            accepted            = std::move(current);
            break;
          }
          continue;
        }
        if (node.consumes) {
          if (!eof && node.predicate.matches(static_cast<char32_t>((*representatives)[cls]))) {
            for (auto target : node.targets) {
              if (seeded[target]) { continue; }
              seeded[target] = true;
              seeds.push_back({target, current.tags});
            }
          }
          continue;
        }
        for (auto it = node.targets.rbegin(); it != node.targets.rend(); ++it) {
          if (visited[*it]) { continue; }
          if ((work.size() + 1) * words_per_config > max_history_words) {
            return reject("closure-work budget");
          }
          work.push_back({*it, current.tags});
        }
      }
      // Inject the next candidate only if there is no accepted match that
      // already dominates all later starts. This searches in one forward pass.
      if (!eof && !accepted && ir.control.scan_input && !anchored && !seeded[graph->entry]) {
        seeds.push_back({graph->entry, std::vector<int>(slots.size() + 2, -1)});
      }
      tagged_dfa_edge edge;
      if (accepted && seeds.empty()) {
        edge.target  = -2;
        edge.sources = accepted->tags;
      } else if (!seeds.empty()) {
        if (accepted) { seeds.push_back(std::move(*accepted)); }
        // Canonical register names make loop states finite without conflating
        // histories that hold different offsets. Preserve parallel-copy sources.
        std::map<int, int> versions;
        for (auto& config : seeds) {
          for (auto& tag : config.tags) {
            if (tag == -1) { continue; }
            auto [it, inserted] = versions.emplace(tag, static_cast<int>(versions.size()));
            if (inserted) { edge.sources.push_back(tag); }
            tag = it->second;
          }
        }
        if (versions.size() > 63) { return reject("tag-register budget"); }
        machine.registers = std::ranges::max(machine.registers, versions.size());
        auto candidate    = key(seeds);
        auto existing     = ids.find(candidate);
        if (existing == ids.end()) {
          if (states.size() >= max_states) { return reject("DFA-state budget"); }
          history_words += seeds.size() * words_per_config;
          if (history_words > max_history_words) { return reject("symbolic-history budget"); }
          edge.target = static_cast<int>(states.size());
          ids.emplace(std::move(candidate), edge.target);
          states.push_back(std::move(seeds));
        } else {
          edge.target = existing->second;
        }
      }
      machine.edges.push_back(std::move(edge));
    }
  }
  machine.states = states.size();
  return machine;
}

std::optional<deterministic_machine> make_deterministic_machine(instruction_ir const& ir,
                                                                bool scan_input,
                                                                bool preserve_priority)
{
  auto block_assertion = [](instruction_block const& block) -> std::optional<assertion_kind> {
    if (block.instructions.size() != 1U ||
        !std::holds_alternative<test_assertion>(block.instructions.front())) {
      return std::nullopt;
    }
    return std::get<test_assertion>(block.instructions.front()).kind;
  };
  std::optional<block_id> begin_anchor;
  std::optional<block_id> end_anchor;
  std::optional<assertion_kind> end_assertion;
  bool has_assertions = false;
  if (ir.entry < ir.blocks.size()) {
    auto assertion = block_assertion(ir.blocks[ir.entry]);
    if (assertion == assertion_kind::BEGIN_INPUT ||
        (assertion == assertion_kind::BEGIN_LINE && !ir.options.multiline)) {
      begin_anchor = ir.entry;
    }
  }
  if (ir.accept < ir.blocks.size()) {
    std::vector<block_id> predecessors;
    for (auto& block : ir.blocks) {
      for (auto edge : block.successors) {
        if (edge.target == ir.accept) { predecessors.push_back(block.id); }
      }
    }
    if (predecessors.size() == 1U) {
      auto assertion = block_assertion(ir.blocks[predecessors.front()]);
      if (assertion == assertion_kind::END_INPUT || assertion == assertion_kind::END_LINE) {
        end_anchor    = predecessors.front();
        end_assertion = assertion;
      }
    }
  }
  for (auto& block : ir.blocks) {
    for (auto& item : block.instructions) {
      if (std::holds_alternative<test_assertion>(item)) {
        has_assertions = true;
        if (preserve_priority && block.id != begin_anchor && block.id != end_anchor) {
          return std::nullopt;
        }
      }
    }
  }
  if (has_assertions && !preserve_priority) {
    auto graph = make_deterministic_graph(ir);
    if (!graph) { return std::nullopt; }
    return make_assertion_deterministic_machine(ir, *graph, scan_input);
  }
  if ((begin_anchor.has_value() || end_anchor.has_value()) &&
      ir.control.result != result_shape::BOOLEAN) {
    return std::nullopt;
  }

  std::vector<std::size_t> block_starts(ir.blocks.size());
  std::vector<std::size_t> block_lengths(ir.blocks.size(), 1);
  std::size_t node_count = 0;
  for (auto& block : ir.blocks) {
    match_character const* match  = nullptr;
    match_literal const* literal  = nullptr;
    can_peek const* peek          = nullptr;
    advance_cursor const* advance = nullptr;
    bool accepts                  = false;
    for (auto& item : block.instructions) {
      if (auto* candidate = std::get_if<match_character>(&item)) { match = candidate; }
      if (auto* candidate = std::get_if<match_literal>(&item)) { literal = candidate; }
      if (auto* candidate = std::get_if<can_peek>(&item)) { peek = candidate; }
      if (auto* candidate = std::get_if<advance_cursor>(&item)) { advance = candidate; }
      if (std::holds_alternative<emit_accept>(item)) { accepts = true; }
    }
    if (match != nullptr && literal != nullptr) { return std::nullopt; }
    if ((match != nullptr || literal != nullptr) && accepts) { return std::nullopt; }
    if (match != nullptr && (peek == nullptr || peek->characters != 1 || advance == nullptr ||
                             advance->characters != 1)) {
      return std::nullopt;
    }
    if (literal != nullptr) {
      if (literal->value.empty() || peek == nullptr || peek->characters != literal->value.size() ||
          advance == nullptr || advance->characters != literal->value.size()) {
        return std::nullopt;
      }
      block_lengths[block.id] = literal->value.size();
    }
    block_starts[block.id] = node_count;
    node_count += block_lengths[block.id];
  }
  if (node_count == 0) { return std::nullopt; }

  std::vector<deterministic_nfa_node> nodes(node_count);
  for (auto& block : ir.blocks) {
    auto start                   = block_starts[block.id];
    match_character const* match = nullptr;
    match_literal const* literal = nullptr;
    write_capture const* capture = nullptr;
    for (auto& item : block.instructions) {
      if (auto* candidate = std::get_if<match_character>(&item)) { match = candidate; }
      if (auto* candidate = std::get_if<match_literal>(&item)) { literal = candidate; }
      if (auto* candidate = std::get_if<write_capture>(&item)) { capture = candidate; }
      if (std::holds_alternative<emit_accept>(item)) { nodes[start].accepts = true; }
    }
    if (capture != nullptr) { nodes[start].capture = *capture; }

    auto append_successors = [&](deterministic_nfa_node& node) {
      auto successors = block.successors;
      std::ranges::stable_sort(
        successors, [](auto& left, auto& right) { return left.priority < right.priority; });
      for (auto edge : successors) {
        node.targets.push_back(block_starts[edge.target]);
      }
    };

    if (match != nullptr) {
      nodes[start].predicate = match->predicate;
      nodes[start].consumes  = true;
      append_successors(nodes[start]);
    } else if (literal != nullptr) {
      for (std::size_t index = 0; index < literal->value.size(); ++index) {
        auto& node     = nodes[start + index];
        node.predicate = singleton_predicate(literal->value[index]);
        node.consumes  = true;
        if (index + 1 < literal->value.size()) {
          node.targets.push_back(start + index + 1);
        } else {
          append_successors(node);
        }
      }
    } else {
      append_successors(nodes[start]);
    }
  }

  auto bit_count  = nodes.size() + 1;
  auto word_count = (bit_count + 63) / 64;
  auto accept_bit = nodes.size();
  struct closure_state {
    std::vector<std::uint64_t> bits  = std::vector<std::uint64_t>{};
    std::vector<std::size_t> ordered = std::vector<std::size_t>{};
    std::vector<std::vector<deterministic_capture_action>> captures =
      std::vector<std::vector<deterministic_capture_action>>{};
  };

  struct closure_work_item {
    std::size_t node                                  = 0;
    std::vector<deterministic_capture_action> actions = std::vector<deterministic_capture_action>{};
  };
  auto capture_paths_deterministic = true;
  auto empty_bits                  = [&] { return std::vector<std::uint64_t>(word_count); };
  auto closure                     = [&](std::vector<std::size_t> const& seeds) {
    closure_state result{empty_bits(), {}, {}};
    auto visited = empty_bits();
    std::vector<std::optional<std::vector<deterministic_capture_action>>> visited_actions(
      nodes.size());
    std::vector<closure_work_item> work;
    for (auto seed = seeds.rbegin(); seed != seeds.rend(); ++seed) {
      work.push_back({*seed, {}});
    }
    while (!work.empty()) {
      auto current = std::move(work.back());
      work.pop_back();
      auto index = current.node;
      if (machine_bit(visited, index)) {
        if (visited_actions[index] != current.actions) { capture_paths_deterministic = false; }
        continue;
      }
      set_machine_bit(visited, index);
      visited_actions[index] = current.actions;
      auto& node             = nodes[index];
      if (node.capture.has_value()) {
        auto slot = node.capture->capture_index * 2U +
                    (node.capture->action == capture_action::END ? 1U : 0U);
        current.actions.push_back({slot, node.capture->action == capture_action::BEGIN});
      }
      if (node.accepts) {
        set_machine_bit(result.bits, accept_bit);
        result.ordered.push_back(accept_bit);
        result.captures.push_back(current.actions);
        if (preserve_priority) { break; }
      }
      if (node.consumes) {
        set_machine_bit(result.bits, index);
        result.ordered.push_back(index);
        result.captures.push_back(current.actions);
        continue;
      }
      for (auto target = node.targets.rbegin(); target != node.targets.rend(); ++target) {
        work.push_back({*target, current.actions});
      }
    }
    if (!preserve_priority) {
      std::ranges::sort(result.ordered);
      result.ordered.erase(std::ranges::unique(result.ordered).begin(), result.ordered.end());
      result.captures.assign(result.ordered.size(), {});
    }
    return result;
  };

  auto start_state = closure({block_starts[ir.entry]});

  constexpr std::uint32_t unicode_limit = 0x110000;
  std::vector<std::uint32_t> boundaries{0, 256, unicode_limit};
  for (auto& node : nodes) {
    if (!node.consumes) { continue; }
    if (node.predicate.recognized == predicate_class::ANY && !node.predicate.matches_newline) {
      boundaries.insert(boundaries.end(), {10, 11});
      if (node.predicate.extended_newline) {
        boundaries.insert(boundaries.end(), {13, 14, 133, 134, 8232, 8234});
      }
    }
    for (auto range : node.predicate.ranges) {
      auto first = static_cast<std::uint32_t>(range.first);
      auto last  = static_cast<std::uint32_t>(range.last);
      if (first < unicode_limit) { boundaries.push_back(first); }
      if (last < unicode_limit - 1) { boundaries.push_back(last + 1); }
    }
  }
  std::ranges::sort(boundaries);
  boundaries.erase(std::ranges::unique(boundaries).begin(), boundaries.end());

  std::map<std::vector<std::uint64_t>, std::uint16_t> class_ids;
  std::vector<std::uint32_t> representatives;
  std::vector<deterministic_interval> intervals;
  for (std::size_t index = 0; index + 1 < boundaries.size(); ++index) {
    auto first = boundaries[index];
    auto last  = boundaries[index + 1] - 1;
    if (first > last || first >= unicode_limit) { continue; }
    auto signature = empty_bits();
    for (std::size_t node_index = 0; node_index < nodes.size(); ++node_index) {
      if (nodes[node_index].consumes &&
          nodes[node_index].predicate.matches(static_cast<char32_t>(first))) {
        set_machine_bit(signature, node_index);
      }
    }
    auto existing          = class_ids.find(signature);
    std::uint16_t class_id = 0;
    if (existing == class_ids.end()) {
      if (class_ids.size() >= 32767) { return std::nullopt; }
      class_id = static_cast<std::uint16_t>(class_ids.size());
      class_ids.emplace(std::move(signature), class_id);
      representatives.push_back(first);
    } else {
      class_id = existing->second;
    }
    intervals.push_back({first, last, class_id});
  }
  if (class_ids.empty()) { return std::nullopt; }

  deterministic_machine machine;
  machine.class_count        = static_cast<std::uint16_t>(class_ids.size());
  machine.scan_input         = scan_input && !begin_anchor.has_value();
  machine.accept_at_end      = ir.control.require_end;
  machine.accept_assertion   = end_assertion;
  machine.state_mask         = preserve_priority ? 16383U : 32767U;
  std::size_t interval_index = 0;
  for (std::size_t value = 0; value < machine.byte_classes.size(); ++value) {
    while (interval_index + 1 < intervals.size() && value > intervals[interval_index].last) {
      ++interval_index;
    }
    machine.byte_classes[value] = intervals[interval_index].class_id;
  }
  for (auto interval : intervals) {
    if (interval.last < 256) { continue; }
    interval.first = std::ranges::max(interval.first, 256U);
    if (!machine.unicode_intervals.empty() &&
        machine.unicode_intervals.back().class_id == interval.class_id &&
        machine.unicode_intervals.back().last + 1 == interval.first) {
      machine.unicode_intervals.back().last = interval.last;
    } else {
      machine.unicode_intervals.push_back(interval);
    }
  }

  auto max_dfa_states                   = static_cast<std::size_t>(machine.state_mask);
  constexpr std::size_t max_table_items = 4 * 1024 * 1024;
  std::map<std::vector<std::size_t>, std::uint16_t> state_ids;
  std::vector<std::vector<std::uint64_t>> states;
  std::vector<std::vector<std::size_t>> state_orders;
  std::vector<std::vector<std::vector<deterministic_capture_action>>> state_capture_actions;
  state_ids.emplace(start_state.ordered, 0);
  states.push_back(start_state.bits);
  state_orders.push_back(start_state.ordered);
  state_capture_actions.push_back(start_state.captures);
  machine.dead_state   = std::numeric_limits<std::uint16_t>::max();
  auto strict_one_pass = !machine_bit(start_state.bits, accept_bit);
  auto terminal_accept = true;
  for (std::size_t state_index = 0; state_index < states.size(); ++state_index) {
    if (states.size() * representatives.size() > max_table_items) { return std::nullopt; }
    for (auto representative : representatives) {
      std::vector<std::size_t> seeds;
      std::vector<deterministic_capture_action> transition_captures;
      std::vector<deterministic_capture_action> deferred_accept_captures;
      auto matching_consumers  = 0U;
      auto has_deferred_accept = false;
      for (std::size_t order_index = 0; order_index < state_orders[state_index].size();
           ++order_index) {
        auto node_index = state_orders[state_index][order_index];
        if (node_index == accept_bit) {
          if (preserve_priority) {
            has_deferred_accept      = true;
            deferred_accept_captures = state_capture_actions[state_index][order_index];
            break;
          }
          continue;
        }
        auto& node = nodes[node_index];
        if (!node.predicate.matches(static_cast<char32_t>(representative))) { continue; }
        if (matching_consumers++ == 0U) {
          transition_captures = state_capture_actions[state_index][order_index];
        }
        seeds.insert(seeds.end(), node.targets.begin(), node.targets.end());
      }
      if (matching_consumers > 1U) { strict_one_pass = false; }
      auto next              = closure(seeds);
      auto discovered_accept = machine_bit(next.bits, accept_bit);
      auto stop_before       = preserve_priority && has_deferred_accept && matching_consumers == 0U;
      if (preserve_priority && has_deferred_accept && matching_consumers != 0U &&
          !discovered_accept) {
        // preserve a lower-priority accept while descendants of earlier threads continue.
        set_machine_bit(next.bits, accept_bit);
        next.ordered.push_back(accept_bit);
        next.captures.push_back(std::move(deferred_accept_captures));
      }
      // A deferred acceptance wins before this character. Injecting a new scan start here would
      // make a nullable initial state accepting again and incorrectly consume the character.
      if (machine.scan_input && !stop_before) {
        for (std::size_t word = 0; word < next.bits.size(); ++word) {
          next.bits[word] |= start_state.bits[word];
        }
        for (std::size_t start_index = 0; start_index < start_state.ordered.size(); ++start_index) {
          auto node_index = start_state.ordered[start_index];
          if (std::ranges::find(next.ordered, node_index) == next.ordered.end()) {
            next.ordered.push_back(node_index);
            next.captures.push_back(start_state.captures[start_index]);
          }
        }
        if (!preserve_priority) {
          std::ranges::sort(next.ordered);
          next.ordered.erase(std::ranges::unique(next.ordered).begin(), next.ordered.end());
          next.captures.assign(next.ordered.size(), {});
        }
      }
      auto existing        = state_ids.find(next.ordered);
      std::uint16_t target = 0;
      if (existing == state_ids.end()) {
        if (states.size() >= max_dfa_states) { return std::nullopt; }
        target = static_cast<std::uint16_t>(states.size());
        state_ids.emplace(next.ordered, target);
        states.push_back(std::move(next.bits));
        state_orders.push_back(std::move(next.ordered));
        state_capture_actions.push_back(std::move(next.captures));
      } else {
        target = existing->second;
        if (state_capture_actions[target] != next.captures) { capture_paths_deterministic = false; }
      }
      if (std::ranges::none_of(states[target], [](auto word) { return word != 0; })) {
        machine.dead_state = target;
      }
      auto accepts  = machine_bit(states[target], accept_bit);
      auto consumes = std::ranges::any_of(
        state_orders[target], [&](auto node_index) { return node_index != accept_bit; });
      if (accepts && consumes) { terminal_accept = false; }
      std::vector<deterministic_capture_action> accept_captures;
      if (accepts) {
        auto accept     = std::ranges::find(state_orders[target], accept_bit);
        auto index      = static_cast<std::size_t>(accept - state_orders[target].begin());
        accept_captures = state_capture_actions[target][index];
      }
      auto update_accept =
        preserve_priority ? discovered_accept : machine_bit(states[target], accept_bit);
      if (update_accept) { target |= 0x8000U; }
      if (stop_before) { target |= 0x4000U; }
      machine.transitions.push_back(target);
      machine.transition_capture_actions.push_back(std::move(transition_captures));
      machine.accept_capture_actions.push_back(std::move(accept_captures));
    }
  }
  machine.state_count      = static_cast<std::uint16_t>(states.size());
  machine.initial_state    = machine_bit(start_state.bits, accept_bit) ? 0x8000U : 0U;
  machine.capture_one_pass = strict_one_pass && terminal_accept && capture_paths_deterministic;
  if (machine.transitions.size() * sizeof(std::uint16_t) > 32U * 1024U) {
    machine.transition_address_space = 1;
  }
  build_start_byte_filter(machine);
  build_restart_acceleration(machine);
  build_restart_coverage(machine);
  return machine;
}

std::optional<position_oracle_machine> make_position_oracle(instruction_ir const& ir)
{
  if (ir.assertion_program || ir.control.result != result_shape::BOOLEAN ||
      ir.lookarounds.empty()) {
    return std::nullopt;
  }
  position_oracle_machine result;
  bool cyclic = false;
  auto append = [&](auto&& self, instruction_ir const& program) -> std::optional<std::size_t> {
    if (result.modules.size() >= 8) { return std::nullopt; }
    std::vector<std::size_t> children;
    for (auto const& child : program.lookarounds) {
      auto index = self(self, child);
      if (!index) { return std::nullopt; }
      children.push_back(*index);
    }
    auto graph = make_deterministic_graph(program);
    if (!graph || graph->nodes.size() > 64 || result.modules.size() >= 8) { return std::nullopt; }
    for (std::size_t state = 0; state < graph->nodes.size(); ++state) {
      auto const& node = graph->nodes[state];
      bool guarded = node.assertion || (!graph->lookarounds.empty() && graph->lookarounds[state]);
      if (guarded && (node.accepts || node.consumes)) { return std::nullopt; }
    }
    std::vector<unsigned char> colors(graph->nodes.size());
    auto visit = [&](auto&& walk, std::size_t state) -> void {
      if (colors[state] == 1) {
        cyclic = true;
        return;
      }
      if (colors[state] == 2) { return; }
      colors[state] = 1;
      for (auto next : graph->nodes[state].targets) {
        walk(walk, next);
      }
      colors[state] = 2;
    };
    visit(visit, graph->entry);
    auto index = result.modules.size();
    result.modules.push_back({std::move(*graph),
                              std::move(children),
                              program.reverse,
                              program.options.multiline,
                              program.options.ascii_classes});
    return index;
  };
  if (!append(append, ir) || !cyclic) { return std::nullopt; }
  // Fixed, acyclic lookbehinds retain the existing candidate-seeking path.
  return result;
}

}  // namespace

execution_plan::execution_plan(instruction_ir ir,
                               bool allow_tagged,
                               bool allow_runs,
                               bool allow_derivatives)
  : allow_tagged_(allow_tagged),
    allow_derivatives_(allow_derivatives),
    allow_runs_(allow_runs),
    ir_(std::move(ir))
{
  if (ir_.assertion_program || !ir_.lookarounds.empty()) {
    tagged_rejection_reason_ = ir_.assertion_program ? "assertion subprogram" : "nested lookaround";
    capture_slots_           = live_capture_slots();
    for (auto& nested : ir_.lookarounds) {
      lookarounds_.emplace_back(nested, allow_tagged_, allow_runs_, allow_derivatives_);
    }
    prepare_thompson();
    // The start proof already includes every assertion as a potentially
    // successful epsilon edge. Reuse the wide byte seeker for a unique ASCII
    // candidate instead of testing every byte before a lookbehind.
    if (candidate_seeker_ && candidate_bitmap_[2] == 0 && candidate_bitmap_[3] == 0 &&
        std::popcount(candidate_bitmap_[0]) + std::popcount(candidate_bitmap_[1]) == 1) {
      constexpr auto word_bits = std::numeric_limits<std::uint64_t>::digits;
      auto byte                = candidate_bitmap_[0] != 0 ? std::countr_zero(candidate_bitmap_[0])
                                                           : word_bits + std::countr_zero(candidate_bitmap_[1]);
      prefix_seek_byte_        = static_cast<std::uint8_t>(byte);
    }
    own_storage_words_       = storage_words_;
    std::size_t nested_words = 0;
    for (auto& nested : lookarounds_) {
      nested_words = std::ranges::max(nested_words, nested.storage_words_);
    }
    if (!capture_slots_.empty() && std::ranges::any_of(lookarounds_, [](auto const& nested) {
          return !nested.capture_slots_.empty();
        })) {
      nested_words += static_cast<std::size_t>(ir_.capture_count + 1) * 2;
    }
    storage_words_ += nested_words;
    auto bytes       = storage_words_ * sizeof(std::int64_t);
    workspace_bytes_ = bytes > inline_workspace_limit_bytes ? bytes : 0;
    position_oracle_ = make_position_oracle(ir_);
    if (position_oracle_) {
      position_oracle_->storage_offset_words = storage_words_;
      auto const boundaries                  = position_oracle_machine::max_input_bytes + 1;
      auto oracle_bytes =
        boundaries * (sizeof(std::uint16_t) + position_oracle_->modules.size() - 1);
      storage_words_ += (oracle_bytes + sizeof(std::int64_t) - 1) / sizeof(std::int64_t);
      workspace_bytes_ = storage_words_ * sizeof(std::int64_t);
      executor_        = executor_kind::POSITION_ORACLE;
      deterministic_machine alphabet;
      auto representatives =
        make_deterministic_alphabet(position_oracle_->modules.back().graph.nodes, alphabet);
      if (representatives) {
        position_oracle_->root_derivative =
          make_context_derivative_machine(ir_, *representatives, alphabet);
        if (position_oracle_->root_derivative) { executor_ = executor_kind::CONTEXT_DERIVATIVE; }
      }
    }
    return;
  }
  exact_ascii_literal_metadata_ = exact_ascii_literal();
  auto result                   = ir_.control.result;
  auto adapt_count              = result == result_shape::MATCH_COUNT;
  auto adapt_find               = result == result_shape::MATCH_SPAN &&
                    ir_.selected_operation == operation_kind::FIND &&
                    !ir_.options.find_match_end_observable;
  if (begins_at_input_start() && (adapt_count || adapt_find)) {
    anchored_boolean_result_ = result;
    ir_.control.result       = result_shape::BOOLEAN;
  }
  select();
  if (ir_.selected_operation == operation_kind::FIND && !ir_.options.find_match_end_observable &&
      ir_.control.result == result_shape::MATCH_SPAN && deterministic_ &&
      !deterministic_->assertion_aware && !prefix_seek_byte_) {
    auto required = mandatory_ascii_literal(1);
    // A known prefix already accelerates restarts. Embedded multi-byte literals
    // instead reject expensive candidate scans when the required text is absent.
    if (required) {
      mandatory_ascii_literal_ = std::move(required);
      // A contiguous start range is cheap even when it contains many bytes.
      // Skip impossible starts before considering a separate literal scan.
      if (deterministic_->start_byte_range_count == 1) { deterministic_->start_byte_filter = true; }
    }
  }
  if (ir_.control.result == result_shape::MATCH_COUNT && deterministic_ &&
      deterministic_->restart_cover_mask != 0) {
    mandatory_ascii_literal_ = mandatory_ascii_literal(1);
  }
  mandatory_at_start_ = mandatory_is_fixed_prefix();
}

std::optional<execution_plan::fixed_ascii_suffix> execution_plan::fixed_ascii_suffix_plan() const
{
  if (ir_.control.result != result_shape::BOOLEAN || ir_.entry >= ir_.blocks.size() ||
      ir_.accept >= ir_.blocks.size()) {
    return std::nullopt;
  }

  auto begins             = !ir_.control.scan_input;
  auto ends               = false;
  auto line_end           = false;
  auto predicates         = std::vector<character_predicate>{};
  auto eligible_predicate = [](character_predicate const& predicate) {
    return predicate.recognized != predicate_class::ANY && !predicate.negated &&
           !predicate.ranges.empty() && std::ranges::all_of(predicate.ranges, [](auto& range) {
             return range.last <= max_ascii_codepoint;
           });
  };

  auto visited = std::vector<bool>(ir_.blocks.size(), false);
  auto current = ir_.entry;
  while (current < ir_.blocks.size() && !visited[current]) {
    visited[current] = true;
    auto& block      = ir_.blocks[current];
    if (current == ir_.accept) {
      auto accepting = block.instructions.size() == 1U &&
                       std::holds_alternative<emit_accept>(block.instructions.front()) &&
                       block.successors.empty();
      if (!accepting || predicates.empty() || !ends) { return std::nullopt; }
      return fixed_ascii_suffix{std::move(predicates), begins, line_end};
    }
    if (block.successors.size() != 1U) { return std::nullopt; }

    auto consumed = std::vector<character_predicate>{};
    std::optional<std::uint32_t> peek_count;
    std::optional<std::uint32_t> advance_count;
    auto reads_character = false;
    for (auto& item : block.instructions) {
      if (auto* assertion = std::get_if<test_assertion>(&item)) {
        if (assertion->kind == assertion_kind::BEGIN_INPUT ||
            (assertion->kind == assertion_kind::BEGIN_LINE && !ir_.options.multiline)) {
          if (!predicates.empty()) { return std::nullopt; }
          begins = true;
        } else if (assertion->kind == assertion_kind::END_INPUT) {
          if (consumed.size() != 0U) { return std::nullopt; }
          ends = true;
        } else if (assertion->kind == assertion_kind::END_LINE && !ir_.options.multiline &&
                   !ir_.options.extended_newline) {
          if (consumed.size() != 0U) { return std::nullopt; }
          ends     = true;
          line_end = true;
        } else {
          return std::nullopt;
        }
      } else if (auto* peek = std::get_if<can_peek>(&item)) {
        if (peek_count.has_value()) { return std::nullopt; }
        peek_count = peek->characters;
      } else if (std::holds_alternative<read_character>(item)) {
        if (reads_character) { return std::nullopt; }
        reads_character = true;
      } else if (auto* match = std::get_if<match_character>(&item)) {
        if (!consumed.empty() || !eligible_predicate(match->predicate)) { return std::nullopt; }
        consumed.push_back(match->predicate);
      } else if (auto* literal = std::get_if<match_literal>(&item)) {
        if (!consumed.empty()) { return std::nullopt; }
        for (auto codepoint : literal->value) {
          if (codepoint > max_ascii_codepoint) { return std::nullopt; }
          character_predicate predicate;
          predicate.ranges.push_back({codepoint, codepoint});
          consumed.push_back(std::move(predicate));
        }
      } else if (auto* advance = std::get_if<advance_cursor>(&item)) {
        if (advance_count.has_value()) { return std::nullopt; }
        advance_count = advance->characters;
      } else {
        return std::nullopt;
      }
    }

    if (!consumed.empty()) {
      auto count = static_cast<std::uint32_t>(consumed.size());
      if (!peek_count.has_value() || *peek_count != count || !advance_count.has_value() ||
          *advance_count != count || (reads_character && count != 1U) || ends) {
        return std::nullopt;
      }
      predicates.insert(predicates.end(), consumed.begin(), consumed.end());
    } else if (!block.instructions.empty() &&
               !std::holds_alternative<test_assertion>(block.instructions.front())) {
      return std::nullopt;
    }
    current = block.successors.front().target;
  }
  return std::nullopt;
}

std::optional<execution_plan::string_operation> execution_plan::string_operation_plan() const
{
  if (ir_.control.result != result_shape::BOOLEAN || ir_.entry >= ir_.blocks.size() ||
      ir_.accept >= ir_.blocks.size()) {
    return std::nullopt;
  }

  auto begins            = !ir_.control.scan_input;
  auto ends              = ir_.control.require_end;
  auto line_end          = false;
  auto explicit_boundary = false;
  auto explicit_end      = false;
  std::vector<bool> visited(ir_.blocks.size(), false);
  std::string literal;
  auto current = ir_.entry;
  while (current < ir_.blocks.size() && !visited[current]) {
    visited[current] = true;
    auto& block      = ir_.blocks[current];
    if (current == ir_.accept) {
      auto accepting = block.instructions.size() == 1U &&
                       std::holds_alternative<emit_accept>(block.instructions.front()) &&
                       block.successors.empty();
      if (!accepting || literal.empty() || !explicit_boundary || (!begins && !ends)) {
        return std::nullopt;
      }
      auto kind = begins && ends && line_end ? string_operation_kind::EQUALS_LINE
                  : begins && ends           ? string_operation_kind::EQUALS
                  : begins                   ? string_operation_kind::BEGINS_WITH
                  : line_end                 ? string_operation_kind::ENDS_LINE
                                             : string_operation_kind::ENDS_WITH;
      return string_operation{kind, std::move(literal)};
    }
    if (block.successors.size() != 1U) { return std::nullopt; }

    std::u32string consumed;
    std::optional<std::uint32_t> peek_count;
    std::optional<std::uint32_t> advance_count;
    auto reads_character = false;
    for (auto& item : block.instructions) {
      if (auto* assertion = std::get_if<test_assertion>(&item)) {
        if (assertion->kind == assertion_kind::BEGIN_INPUT ||
            (assertion->kind == assertion_kind::BEGIN_LINE && !ir_.options.multiline)) {
          if (!literal.empty()) { return std::nullopt; }
          begins            = true;
          explicit_boundary = true;
        } else if (assertion->kind == assertion_kind::END_INPUT ||
                   (assertion->kind == assertion_kind::END_LINE && !ir_.options.multiline &&
                    !ir_.options.extended_newline)) {
          if (literal.empty()) { return std::nullopt; }
          ends              = true;
          line_end          = assertion->kind == assertion_kind::END_LINE;
          explicit_boundary = true;
          explicit_end      = true;
        } else {
          return std::nullopt;
        }
      } else if (auto* peek = std::get_if<can_peek>(&item)) {
        if (peek_count.has_value()) { return std::nullopt; }
        peek_count = peek->characters;
      } else if (std::holds_alternative<read_character>(item)) {
        if (reads_character) { return std::nullopt; }
        reads_character = true;
      } else if (auto* character_match = std::get_if<match_character>(&item)) {
        if (explicit_end || !consumed.empty() || !character_match->predicate.is_singleton()) {
          return std::nullopt;
        }
        consumed.push_back(character_match->predicate.singleton());
      } else if (auto* literal_match = std::get_if<match_literal>(&item)) {
        if (explicit_end || !consumed.empty()) { return std::nullopt; }
        consumed = literal_match->value;
      } else if (auto* advance = std::get_if<advance_cursor>(&item)) {
        if (advance_count.has_value()) { return std::nullopt; }
        advance_count = advance->characters;
      } else {
        return std::nullopt;
      }
    }

    if (!consumed.empty()) {
      auto count = static_cast<std::uint32_t>(consumed.size());
      if (!peek_count.has_value() || *peek_count != count || !advance_count.has_value() ||
          *advance_count != count || (reads_character && count != 1U)) {
        return std::nullopt;
      }
      for (auto codepoint : consumed) {
        if (codepoint > max_ascii_codepoint) { return std::nullopt; }
        literal.push_back(static_cast<char>(codepoint));
      }
    } else if (!block.instructions.empty() &&
               !std::holds_alternative<test_assertion>(block.instructions.front())) {
      return std::nullopt;
    }
    current = block.successors.front().target;
  }
  return std::nullopt;
}

std::optional<std::string> execution_plan::line_tail_literal() const
{
  auto supported_result = ir_.control.result == result_shape::BOOLEAN ||
                          ir_.control.result == result_shape::MATCH_COUNT ||
                          ir_.control.result == result_shape::MATCH_SPAN ||
                          (ir_.control.result == result_shape::CAPTURES && ir_.capture_count == 0U);
  if (!supported_result || !ir_.control.scan_input || ir_.options.multiline ||
      ir_.options.extended_newline || !ir_.lookarounds.empty()) {
    return std::nullopt;
  }

  auto graph = make_deterministic_graph(ir_);
  if (!graph) { return std::nullopt; }
  std::string literal;
  auto current = skip_epsilon_chain(*graph, graph->entry);
  for (std::size_t steps = 0; current && steps < graph->nodes.size(); ++steps) {
    auto const& node = graph->nodes[*current];
    if (!node.consumes || node.assertion || node.accepts || node.targets.size() != 1U ||
        !node.predicate.is_singleton()) {
      break;
    }
    auto value = node.predicate.singleton();
    if (value > max_ascii_codepoint || value == U'\n') { return std::nullopt; }
    literal.push_back(static_cast<char>(value));
    current = skip_epsilon_chain(*graph, node.targets.front());
  }
  if (!current || literal.empty()) { return std::nullopt; }
  character_predicate tail;
  tail.recognized      = predicate_class::ANY;
  tail.matches_newline = false;
  auto minimum         = terminal_run_minimum(*graph, *current, tail, assertion_kind::END_LINE);
  return minimum && *minimum == 0 ? std::optional<std::string>{std::move(literal)} : std::nullopt;
}

std::optional<std::uint32_t> execution_plan::word_run_minimum() const
{
  if (ir_.options.characters == character_mode::BYTES && !ir_.options.ascii_classes) {
    return std::nullopt;
  }
  if (ir_.control.result != result_shape::BOOLEAN &&
      ir_.control.result != result_shape::MATCH_COUNT &&
      ir_.control.result != result_shape::MATCH_SPAN) {
    return std::nullopt;
  }
  if (!ir_.lookarounds.empty()) { return std::nullopt; }
  auto graph = make_deterministic_graph(ir_);
  if (!graph) { return std::nullopt; }
  auto entry = skip_epsilon_chain(*graph, graph->entry);
  if (!entry) { return std::nullopt; }
  auto const& boundary = graph->nodes[*entry];
  if (boundary.assertion != assertion_kind::WORD_BOUNDARY || boundary.consumes ||
      boundary.accepts || boundary.targets.size() != 1U) {
    return std::nullopt;
  }
  character_predicate word;
  if (ir_.options.ascii_classes) {
    constexpr std::array<codepoint_range, 4> ascii_word_ranges{
      {{U'0', U'9'}, {U'A', U'Z'}, {U'_', U'_'}, {U'a', U'z'}}};
    word.ranges.assign(ascii_word_ranges.begin(), ascii_word_ranges.end());
  } else {
    for (auto range : unicode_word_ranges) {
      word.ranges.push_back({range.first, range.last});
    }
    word.ranges.push_back({U'_', U'_'});
    std::ranges::sort(word.ranges, {}, &codepoint_range::first);
  }
  auto minimum =
    terminal_run_minimum(*graph, boundary.targets.front(), word, assertion_kind::WORD_BOUNDARY);
  return minimum && *minimum > 0 ? minimum : std::nullopt;
}

std::string execution_plan::encode_utf8_literal(std::u32string_view codepoints)
{
  auto bytes = std::string{};
  for (auto codepoint : codepoints) {
    if (codepoint <= max_ascii_codepoint) {
      bytes.push_back(static_cast<char>(codepoint));
    } else if (codepoint <= max_two_byte_utf8_codepoint) {
      bytes.push_back(static_cast<char>(0xc0U | (codepoint >> 6U)));
      bytes.push_back(static_cast<char>(0x80U | (codepoint & 0x3fU)));
    } else if (codepoint <= max_three_byte_utf8_codepoint) {
      bytes.push_back(static_cast<char>(0xe0U | (codepoint >> 12U)));
      bytes.push_back(static_cast<char>(0x80U | ((codepoint >> 6U) & 0x3fU)));
      bytes.push_back(static_cast<char>(0x80U | (codepoint & 0x3fU)));
    } else {
      bytes.push_back(static_cast<char>(0xf0U | (codepoint >> 18U)));
      bytes.push_back(static_cast<char>(0x80U | ((codepoint >> 12U) & 0x3fU)));
      bytes.push_back(static_cast<char>(0x80U | ((codepoint >> 6U) & 0x3fU)));
      bytes.push_back(static_cast<char>(0x80U | (codepoint & 0x3fU)));
    }
  }
  return bytes;
}

std::optional<std::size_t> execution_plan::utf8_literal_pivot(utf8_literal const& literal)
{
  auto bytes = encode_utf8_literal(literal.codepoints);
  if (bytes.size() < sizeof(std::uint64_t)) { return std::nullopt; }
  return literal_anchor(bytes);
}

std::optional<execution_plan::utf8_literal> execution_plan::exact_literal() const
{
  if (ir_.entry >= ir_.blocks.size() || ir_.accept >= ir_.blocks.size()) { return std::nullopt; }

  std::vector<bool> visited(ir_.blocks.size(), false);
  std::u32string literal;
  auto current = ir_.entry;
  while (current < ir_.blocks.size() && !visited[current]) {
    visited[current] = true;
    auto& block      = ir_.blocks[current];
    if (current == ir_.accept) {
      auto accepting = block.instructions.size() == 1U &&
                       std::holds_alternative<emit_accept>(block.instructions.front()) &&
                       block.successors.empty();
      if (!accepting || literal.empty()) { return std::nullopt; }
      return utf8_literal{std::move(literal)};
    }
    if (block.successors.size() != 1U) { return std::nullopt; }

    std::u32string consumed;
    std::optional<std::uint32_t> peek_count;
    std::optional<std::uint32_t> advance_count;
    auto reads_character = false;
    for (auto& item : block.instructions) {
      if (auto* peek = std::get_if<can_peek>(&item)) {
        if (peek_count.has_value()) { return std::nullopt; }
        peek_count = peek->characters;
      } else if (std::holds_alternative<read_character>(item)) {
        if (reads_character) { return std::nullopt; }
        reads_character = true;
      } else if (auto* character_match = std::get_if<match_character>(&item)) {
        if (!consumed.empty() || !character_match->predicate.is_singleton()) {
          return std::nullopt;
        }
        consumed.push_back(character_match->predicate.singleton());
      } else if (auto* literal_match = std::get_if<match_literal>(&item)) {
        if (!consumed.empty()) { return std::nullopt; }
        consumed = literal_match->value;
      } else if (auto* advance = std::get_if<advance_cursor>(&item)) {
        if (advance_count.has_value()) { return std::nullopt; }
        advance_count = advance->characters;
      } else {
        return std::nullopt;
      }
    }

    if (!block.instructions.empty()) {
      auto count = static_cast<std::uint32_t>(consumed.size());
      if (count == 0U || !peek_count.has_value() || *peek_count != count ||
          !advance_count.has_value() || *advance_count != count ||
          (reads_character && count != 1U)) {
        return std::nullopt;
      }
      for (auto codepoint : consumed) {
        if (codepoint > max_unicode_codepoint || (codepoint >= 0xd800U && codepoint <= 0xdfffU)) {
          return std::nullopt;
        }
        literal.push_back(codepoint);
      }
    }
    current = block.successors.front().target;
  }
  return std::nullopt;
}

std::optional<std::string> execution_plan::exact_ascii_literal() const
{
  auto literal = exact_literal();
  if (!literal.has_value() || std::ranges::any_of(literal->codepoints, [](auto codepoint) {
        return codepoint > max_ascii_codepoint;
      })) {
    return std::nullopt;
  }
  return encode_utf8_literal(literal->codepoints);
}

std::optional<execution_plan::utf8_literal> execution_plan::exact_utf8_literal() const
{
  if (ir_.options.characters == character_mode::BYTES) { return std::nullopt; }
  auto literal = exact_literal();
  return literal.has_value() &&
             std::ranges::any_of(literal->codepoints,
                                 [](auto value) { return value > max_ascii_codepoint; })
           ? std::move(literal)
           : std::nullopt;
}

std::optional<std::uint8_t> execution_plan::required_ascii_prefix() const
{
  if (!ir_.control.scan_input || ir_.entry >= ir_.blocks.size()) { return std::nullopt; }
  for (auto& instruction : ir_.blocks[ir_.entry].instructions) {
    if (auto* literal = std::get_if<match_literal>(&instruction)) {
      if (!literal->value.empty() && literal->value.front() <= max_ascii_codepoint) {
        return static_cast<std::uint8_t>(literal->value.front());
      }
      return std::nullopt;
    }
    if (auto* character = std::get_if<match_character>(&instruction)) {
      if (character->predicate.is_singleton() &&
          character->predicate.singleton() <= max_ascii_codepoint) {
        return static_cast<std::uint8_t>(character->predicate.singleton());
      }
      return std::nullopt;
    }
    if (std::holds_alternative<advance_cursor>(instruction) ||
        std::holds_alternative<emit_accept>(instruction)) {
      return std::nullopt;
    }
  }
  return std::nullopt;
}

std::optional<std::string> execution_plan::mandatory_ascii_literal(std::size_t minimum_bytes) const
{
  if (ir_.entry >= ir_.blocks.size() || ir_.accept >= ir_.blocks.size()) { return std::nullopt; }

  std::vector<std::pair<std::size_t, std::string>> candidates;
  for (std::size_t block = 0; block < ir_.blocks.size(); ++block) {
    for (auto& instruction : ir_.blocks[block].instructions) {
      if (minimum_bytes == 1) {
        auto const* character = std::get_if<match_character>(&instruction);
        if (character && character->predicate.is_singleton() &&
            character->predicate.singleton() <= max_ascii_codepoint) {
          candidates.emplace_back(
            block, std::string(1, static_cast<char>(character->predicate.singleton())));
          continue;
        }
      }
      auto* matched = std::get_if<match_literal>(&instruction);
      if (matched == nullptr || matched->value.size() < minimum_bytes ||
          std::ranges::any_of(matched->value,
                              [](auto codepoint) { return codepoint > max_ascii_codepoint; })) {
        continue;
      }
      auto literal = std::string{};
      literal.reserve(matched->value.size());
      for (auto codepoint : matched->value) {
        literal.push_back(static_cast<char>(codepoint));
      }
      candidates.emplace_back(block, std::move(literal));
    }
  }
  std::ranges::stable_sort(
    candidates, [](auto& lhs, auto& rhs) { return lhs.second.size() > rhs.second.size(); });

  for (auto& [candidate, literal] : candidates) {
    std::vector<bool> reachable(ir_.blocks.size(), false);
    std::vector<std::size_t> pending;
    if (ir_.entry != candidate) {
      reachable[ir_.entry] = true;
      pending.push_back(ir_.entry);
    }
    while (!pending.empty()) {
      auto block = pending.back();
      pending.pop_back();
      for (auto& successor : ir_.blocks[block].successors) {
        if (successor.target >= ir_.blocks.size() || successor.target == candidate ||
            reachable[successor.target]) {
          continue;
        }
        reachable[successor.target] = true;
        pending.push_back(successor.target);
      }
    }
    if (!reachable[ir_.accept]) { return literal; }
  }
  return std::nullopt;
}

bool execution_plan::mandatory_is_fixed_prefix() const
{
  if (!mandatory_ascii_literal_ || ir_.assertion_program) { return false; }
  auto graph = make_deterministic_graph(ir_);
  if (!graph) { return false; }
  auto current        = graph->entry;
  std::size_t matched = 0;
  bool anchored       = !ir_.control.scan_input;
  auto const& literal = *mandatory_ascii_literal_;
  for (std::size_t steps = 0; steps < graph->nodes.size(); ++steps) {
    if (current >= graph->nodes.size()) { return false; }
    auto const& node = graph->nodes[current];
    if (node.accepts) { return false; }
    // Captures and other epsilon actions may precede the anchor. Prove the
    // unique start along the same sole path used to prove the literal prefix.
    if (matched == 0 && node.assertion &&
        (*node.assertion == assertion_kind::BEGIN_INPUT ||
         (*node.assertion == assertion_kind::BEGIN_LINE && !ir_.options.multiline))) {
      anchored = true;
    }
    if (node.consumes) {
      if (!anchored || !node.predicate.is_singleton() ||
          node.predicate.singleton() != static_cast<unsigned char>(literal[matched])) {
        return false;
      }
      if (++matched == literal.size()) { return true; }
    }
    if (node.targets.size() != 1U) { return false; }
    current = node.targets.front();
  }
  return false;
}

bool execution_plan::begins_at_input_start() const
{
  if (ir_.entry >= ir_.blocks.size()) { return false; }
  auto& entry = ir_.blocks[ir_.entry];
  if (entry.instructions.size() != 1U ||
      !std::holds_alternative<test_assertion>(entry.instructions.front())) {
    return false;
  }
  auto assertion = std::get<test_assertion>(entry.instructions.front()).kind;
  return assertion == assertion_kind::BEGIN_INPUT ||
         (assertion == assertion_kind::BEGIN_LINE && !ir_.options.multiline);
}

std::vector<std::size_t> execution_plan::live_capture_slots() const
{
  std::vector<bool> live(static_cast<std::size_t>(ir_.capture_count + 1U) * 2U, false);
  if (ir_.control.result == result_shape::CAPTURES) {
    for (std::uint32_t capture = 1; capture <= ir_.capture_count; ++capture) {
      if (ir_.options.extract_capture_group && capture != *ir_.options.extract_capture_group) {
        continue;
      }
      if (std::ranges::find(whole_match_captures_, capture) != whole_match_captures_.end()) {
        continue;
      }
      auto slot       = static_cast<std::size_t>(capture) * 2U;
      live[slot]      = true;
      live[slot + 1U] = true;
    }
  } else if (ir_.control.result == result_shape::REPLACEMENT) {
    for (auto& token : ir_.replacement) {
      if (token.type == replacement_token::kind::CAPTURE && token.capture_index != 0 &&
          (ir_.assertion_program || !is_whole_match_capture(token.capture_index))) {
        auto slot       = static_cast<std::size_t>(token.capture_index) * 2U;
        live[slot]      = true;
        live[slot + 1U] = true;
      }
    }
  }
  if (ir_.assertion_program || !ir_.lookarounds.empty()) {
    // An assertion can only change captures written by its own subtree. Groups
    // confined to a negative assertion remain null in the enclosing program.
    std::vector<bool> written(live.size(), false);
    auto mark_written = [&](auto&& self, instruction_ir const& program) -> void {
      if (program.control.result == result_shape::BOOLEAN) { return; }
      for (auto const& block : program.blocks) {
        for (auto const& item : block.instructions) {
          if (auto capture = std::get_if<write_capture>(&item)) {
            auto slot     = static_cast<std::size_t>(capture->capture_index) * 2;
            written[slot] = written[slot + 1] = true;
          }
        }
      }
      for (auto const& nested : program.lookarounds) {
        self(self, nested);
      }
    };
    mark_written(mark_written, ir_);
    for (std::size_t slot = 0; slot < live.size(); ++slot) {
      live[slot] = live[slot] && written[slot];
    }
  }
  std::vector<std::size_t> result;
  for (std::size_t slot = 0; slot < live.size(); ++slot) {
    if (live[slot]) { result.push_back(slot); }
  }
  return result;
}

std::vector<std::uint32_t> execution_plan::whole_match_captures() const
{
  if (ir_.control.result != result_shape::CAPTURES) { return {}; }
  auto result = std::vector<std::uint32_t>{};
  for (std::uint32_t capture = 1; capture <= ir_.capture_count; ++capture) {
    if (is_whole_match_capture(capture)) { result.push_back(capture); }
  }
  return result;
}

bool execution_plan::uses_capture_buffer() const { return !capture_slots_.empty(); }

bool execution_plan::is_whole_match_capture(std::uint32_t capture_index) const
{
  auto is_capture = [&](instruction_block const& block, capture_action action) {
    return block.instructions.size() == 1U &&
           std::holds_alternative<write_capture>(block.instructions.front()) &&
           std::get<write_capture>(block.instructions.front()).capture_index == capture_index &&
           std::get<write_capture>(block.instructions.front()).action == action;
  };

  auto begin_writes = std::size_t{0};
  auto end_writes   = std::size_t{0};
  for (auto& candidate : ir_.blocks) {
    for (auto& item : candidate.instructions) {
      auto* capture = std::get_if<write_capture>(&item);
      if (capture == nullptr || capture->capture_index != capture_index) { continue; }
      if (capture->action == capture_action::BEGIN) {
        ++begin_writes;
      } else {
        ++end_writes;
      }
    }
  }
  if (begin_writes != 1U || end_writes != 1U) { return false; }

  std::vector<bool> visited(ir_.blocks.size(), false);
  auto block           = ir_.entry;
  auto begins_at_start = false;
  while (block < ir_.blocks.size() && !visited[block]) {
    visited[block]  = true;
    auto& candidate = ir_.blocks[block];
    if (is_capture(candidate, capture_action::BEGIN)) { begins_at_start = true; }
    if (!candidate.instructions.empty() && !is_capture(candidate, capture_action::BEGIN)) { break; }
    if (candidate.successors.size() != 1U) { break; }
    block = candidate.successors.front().target;
  }
  if (!begins_at_start) { return false; }

  std::vector<std::vector<block_id>> predecessors(ir_.blocks.size());
  for (auto& candidate : ir_.blocks) {
    for (auto edge : candidate.successors) {
      predecessors[edge.target].push_back(candidate.id);
    }
  }
  visited.assign(visited.size(), false);
  block               = ir_.accept;
  auto ends_at_accept = false;
  while (block < ir_.blocks.size() && !visited[block]) {
    visited[block]  = true;
    auto& candidate = ir_.blocks[block];
    if (is_capture(candidate, capture_action::END)) { ends_at_accept = true; }
    auto is_accept = candidate.instructions.size() == 1U &&
                     std::holds_alternative<emit_accept>(candidate.instructions.front());
    if (!candidate.instructions.empty() && !is_capture(candidate, capture_action::END) &&
        !is_accept) {
      break;
    }
    if (predecessors[block].size() != 1U) { break; }
    block = predecessors[block].front();
  }
  return ends_at_accept;
}

bool execution_plan::uses_unicode_word_boundaries() const
{
  if (ir_.options.characters == character_mode::BYTES) { return false; }
  auto const needs_unicode = [](assertion_kind kind, bool ascii_classes) {
    return ascii_classes
             ? kind == assertion_kind::SCOPED_WORD_BOUNDARY ||
                 kind == assertion_kind::SCOPED_NOT_WORD_BOUNDARY
             : kind == assertion_kind::WORD_BOUNDARY || kind == assertion_kind::NOT_WORD_BOUNDARY;
  };
  for (instruction_block const& block : ir_.blocks) {
    for (instruction const& item : block.instructions) {
      auto* assertion = std::get_if<test_assertion>(&item);
      if (assertion != nullptr && needs_unicode(assertion->kind, ir_.options.ascii_classes)) {
        return true;
      }
    }
  }
  // The position oracle evaluates every module's assertions with the outer pattern type.
  return position_oracle_ &&
         std::ranges::any_of(position_oracle_->modules, [&](auto const& module) {
           return std::ranges::any_of(module.graph.nodes, [&](auto const& node) {
             return node.assertion && needs_unicode(*node.assertion, module.ascii_classes);
           });
         });
}

void execution_plan::prepare_start_seeker(deterministic_nfa_graph const& graph)
{
  if (!ir_.control.scan_input || begins_at_input_start() || prefix_seek_byte_) { return; }

  std::vector<std::size_t> first, pending{graph.entry};
  std::vector<bool> visited(graph.nodes.size());
  while (!pending.empty()) {
    auto id = pending.back();
    pending.pop_back();
    if (visited[id]) { continue; }
    visited[id] = true;
    auto& node  = graph.nodes[id];
    if (node.accepts) {
      return;  // A nullable expression may match without a byte.
    }
    if (node.consumes) {
      first.push_back(id);
    } else {
      pending.insert(pending.end(), node.targets.begin(), node.targets.end());
    }
  }
  if (first.empty() || first.size() > 8U) { return; }

  constexpr char32_t byte_value_count              = std::numeric_limits<std::uint8_t>::max() + 1U;
  constexpr auto utf8_continuation_payload_bits    = 6U;
  constexpr char32_t two_byte_utf8_sample_stride   = 1U << utf8_continuation_payload_bits;
  constexpr char32_t three_byte_utf8_sample_stride = 1U << (2U * utf8_continuation_payload_bits);
  constexpr char32_t four_byte_utf8_sample_stride  = 1U << (3U * utf8_continuation_payload_bits);
  constexpr auto two_byte_utf8_prefix              = 0xc0U;
  constexpr auto three_byte_utf8_prefix            = 0xe0U;
  constexpr auto four_byte_utf8_prefix             = 0xf0U;
  constexpr std::array unicode_line_separator_boundaries{U'\u2028', U'\u2029', U'\u202a'};

  // Sample each possible leading UTF-8 byte, plus predicate and newline boundaries.
  std::vector<char32_t> points;
  for (char32_t code_point = 0; code_point < byte_value_count; ++code_point) {
    points.push_back(code_point);
  }
  for (char32_t code_point = max_ascii_codepoint + 1; code_point <= max_two_byte_utf8_codepoint;
       code_point += two_byte_utf8_sample_stride) {
    points.push_back(code_point);
  }
  for (char32_t code_point = max_two_byte_utf8_codepoint + 1;
       code_point <= max_three_byte_utf8_codepoint;
       code_point += three_byte_utf8_sample_stride) {
    points.push_back(code_point);
  }
  points.push_back(max_three_byte_utf8_codepoint + 1);
  for (char32_t code_point = four_byte_utf8_sample_stride; code_point <= max_unicode_codepoint;
       code_point += four_byte_utf8_sample_stride) {
    points.push_back(code_point);
  }
  for (auto code_point : unicode_line_separator_boundaries) {
    points.push_back(code_point);
  }
  for (auto id : first) {
    for (auto range : graph.nodes[id].predicate.ranges) {
      points.push_back(range.first);
      if (range.last < max_unicode_codepoint) { points.push_back(range.last + 1); }
    }
  }
  std::array<std::uint64_t, 4> bitmap{};
  for (auto code_point : points) {
    if (code_point >= byte_value_count && ir_.options.characters == character_mode::BYTES) {
      continue;
    }
    if (!std::ranges::any_of(
          first, [&](auto id) { return graph.nodes[id].predicate.matches(code_point); })) {
      continue;
    }
    auto byte = ir_.options.characters == character_mode::BYTES || code_point <= max_ascii_codepoint
                  ? static_cast<std::uint32_t>(code_point)
                : code_point <= max_two_byte_utf8_codepoint
                  ? two_byte_utf8_prefix | (code_point >> utf8_continuation_payload_bits)
                : code_point <= max_three_byte_utf8_codepoint
                  ? three_byte_utf8_prefix | (code_point >> (2U * utf8_continuation_payload_bits))
                  : four_byte_utf8_prefix | (code_point >> (3U * utf8_continuation_payload_bits));
    bitmap[byte / 64] |= std::uint64_t{1} << (byte % 64);
  }
  auto candidates = std::size_t{0};
  for (auto word : bitmap) {
    candidates += std::popcount(word);
  }
  if (candidates == 0 || candidates > 32U) { return; }
  candidate_seeker_ = true;
  candidate_bitmap_ = bitmap;
}

void execution_plan::prepare_thompson()
{
  thompson_ = make_deterministic_graph(ir_);
  if (!thompson_) { throw std::invalid_argument("unsupported Thompson instruction graph"); }
  auto& graph = *thompson_;
  if (!ir_.assertion_program) { prepare_start_seeker(graph); }
  ir_.blocks.clear();
  ir_.entry = static_cast<block_id>(graph.entry);
  for (std::size_t id = 0; id < graph.nodes.size(); ++id) {
    auto& node = graph.nodes[id];
    instruction_block block;
    block.id = static_cast<block_id>(id);
    if (!graph.lookarounds.empty() && graph.lookarounds[id]) {
      block.instructions.emplace_back(*graph.lookarounds[id]);
    }
    if (node.capture) { block.instructions.emplace_back(*node.capture); }
    if (node.assertion) { block.instructions.emplace_back(test_assertion{*node.assertion}); }
    if (node.consumes) {
      block.instructions.emplace_back(can_peek{1});
      block.instructions.emplace_back(read_character{});
      block.instructions.emplace_back(match_character{node.predicate});
      block.instructions.emplace_back(advance_cursor{1});
    }
    if (node.accepts) {
      block.instructions.emplace_back(emit_accept{});
      ir_.accept = block.id;
    }
    for (std::size_t edge = 0; edge < node.targets.size(); ++edge) {
      block.successors.push_back(
        {static_cast<block_id>(node.targets[edge]), static_cast<std::uint32_t>(edge)});
    }
    ir_.blocks.push_back(std::move(block));
  }
  auto states = graph.nodes.size();
  auto record = capture_slots_.size() + 1;
  std::vector<bool> frontier_targets(states);
  closure_records_ = 1;
  for (auto& node : graph.nodes) {
    if (node.consumes) {
      for (auto target : node.targets) {
        frontier_targets[target] = true;
      }
    } else if (node.targets.size() > 1) {
      closure_records_ += node.targets.size() - 1;
    }
  }
  frontier_words_ =
    std::ranges::max(std::size_t{1},
                     static_cast<std::size_t>(std::ranges::count(frontier_targets, true))) *
    record;
  storage_words_ =
    2 * frontier_words_ + closure_records_ * record + record + 2 * ((states + 63) / 64);
  auto bytes       = storage_words_ * sizeof(std::int64_t);
  workspace_bytes_ = bytes > inline_workspace_limit_bytes ? bytes : 0;
}

void execution_plan::select()
{
  verify(ir_);
  whole_match_captures_ = whole_match_captures();
  capture_slots_        = live_capture_slots();
  if (ir_.control.result == result_shape::CAPTURES && ir_.options.extract_capture_group) {
    for (auto& block : ir_.blocks) {
      std::erase_if(block.instructions, [&](instruction const& item) {
        auto* capture = std::get_if<write_capture>(&item);
        return capture && capture->capture_index != *ir_.options.extract_capture_group;
      });
    }
  }
  if (!whole_match_captures_.empty()) {
    for (auto& block : ir_.blocks) {
      std::erase_if(block.instructions, [&](instruction const& item) {
        auto* capture = std::get_if<write_capture>(&item);
        return capture != nullptr &&
               std::ranges::find(whole_match_captures_, capture->capture_index) !=
                 whole_match_captures_.end();
      });
    }
  }
  auto boolean_result = ir_.control.result == result_shape::BOOLEAN;
  auto const preserve_priority =
    !boolean_result &&
    !(ir_.selected_operation == operation_kind::FIND && !ir_.options.find_match_end_observable);
  string_operations_  = string_operation_plan();
  fixed_ascii_suffix_ = string_operations_.has_value() ? std::nullopt : fixed_ascii_suffix_plan();
  line_tail_literal_  = string_operations_.has_value() || fixed_ascii_suffix_.has_value()
                          ? std::nullopt
                          : line_tail_literal();
  word_run_minimum_   = string_operations_.has_value() || fixed_ascii_suffix_.has_value() ||
                          line_tail_literal_.has_value()
                          ? std::nullopt
                          : word_run_minimum();
  ascii_literal_      = word_run_minimum_.has_value() || line_tail_literal_.has_value()
                          ? std::nullopt
                          : exact_ascii_literal();
  if (string_operations_.has_value() || fixed_ascii_suffix_.has_value()) { ascii_literal_.reset(); }
  utf8_literal_        = string_operations_.has_value() || fixed_ascii_suffix_.has_value() ||
                      line_tail_literal_.has_value() || word_run_minimum_.has_value() ||
                      ascii_literal_.has_value()
                           ? std::nullopt
                           : exact_utf8_literal();
  exact_literal_bytes_ = exact_ascii_literal_metadata_;
  if (!exact_literal_bytes_.has_value() && utf8_literal_.has_value()) {
    exact_literal_bytes_ = encode_utf8_literal(utf8_literal_->codepoints);
  }
  if (boolean_result && !ir_.control.scan_input) { utf8_literal_.reset(); }
  utf8_literal_pivot_ =
    utf8_literal_.has_value() ? utf8_literal_pivot(*utf8_literal_) : std::nullopt;
  prefix_seek_byte_ = required_ascii_prefix();
  if (string_operations_.has_value() || fixed_ascii_suffix_.has_value() ||
      line_tail_literal_.has_value() || word_run_minimum_.has_value() ||
      ascii_literal_.has_value() || utf8_literal_.has_value()) {
    prefix_seek_byte_.reset();
  }
  // Very short early-hit scans favor the compact DFA; longer literals repay wide candidate
  // scans and packed verification.
  if (boolean_result && ir_.control.scan_input && ascii_literal_.has_value() &&
      ascii_literal_->size() > 1U && ascii_literal_->size() < 8U) {
    ascii_literal_.reset();
  }
  if (!line_tail_literal_.has_value() && !word_run_minimum_.has_value() &&
      !ascii_literal_.has_value() && !utf8_literal_.has_value()) {
    auto replacement_uses_captures = std::ranges::any_of(
      ir_.replacement, [](auto& token) { return token.type == replacement_token::kind::CAPTURE; });
    auto span_or_count =
      ir_.control.result == result_shape::MATCH_SPAN ||
      ir_.control.result == result_shape::MATCH_COUNT ||
      (ir_.control.result == result_shape::REPLACEMENT && !replacement_uses_captures) ||
      ir_.control.result == result_shape::SPLIT_FIELDS ||
      (ir_.control.result == result_shape::CAPTURES && !uses_capture_buffer());
    // The streaming position automaton wins when every input position is a plausible restart.
    // A known prefix instead favors the deterministic executor's restart acceleration, and
    // capture substitutions need its one-pass capture propagation rather than a second
    // span-recovery pass.
    auto accelerated_restart = required_ascii_prefix().has_value();
    auto streaming_span_result =
      span_or_count && !uses_capture_buffer() && !ir_.has_lazy_quantifier && !accelerated_restart;
    if ((boolean_result && !begins_at_input_start()) || streaming_span_result) {
      glushkov_      = make_glushkov_machine(ir_, ir_.control.scan_input);
      deterministic_ = make_deterministic_machine(ir_, ir_.control.scan_input, false);
    } else if (boolean_result && begins_at_input_start() &&
               ir_.blocks[ir_.entry].successors.size() == 1) {
      // the selected successor is already constrained to byte zero by the removed assertion.
      auto anchored_ir               = ir_;
      anchored_ir.entry              = ir_.blocks[ir_.entry].successors.front().target;
      anchored_ir.control.scan_input = false;
      anchored_ir.blocks[ir_.entry].instructions.clear();
      anchored_ir.blocks[ir_.entry].successors.clear();
      deterministic_ = make_deterministic_machine(anchored_ir, false, false);
    } else {
      deterministic_ = make_deterministic_machine(
        ir_, boolean_result && ir_.control.scan_input, preserve_priority);
    }
    // Expressions without a streaming representation need a restarting DFA.
    // Preserve ordered ends when observable; start-only FIND may accept any
    // successful path at its earliest candidate start.
    if (streaming_span_result && !glushkov_.has_value()) {
      deterministic_ = make_deterministic_machine(ir_, false, preserve_priority);
    }
    auto assertion_candidate =
      !boolean_result && !deterministic_.has_value() && !uses_capture_buffer();
    auto keep_prefix_count =
      ir_.control.result == result_shape::MATCH_COUNT && required_ascii_prefix().has_value();
    if (assertion_candidate && !keep_prefix_count) {
      auto graph = make_deterministic_graph(ir_);
      if (graph.has_value()) {
        deterministic_ = make_assertion_deterministic_machine(ir_, *graph, false);
      }
    }
  }
  if (glushkov_.has_value()) {
    if (!boolean_result || prefer_glushkov(*glushkov_, deterministic_)) {
      deterministic_.reset();
    } else {
      glushkov_.reset();
    }
  }
  if (boolean_result && !glushkov_.has_value() && !deterministic_.has_value() &&
      ir_.control.scan_input) {
    deterministic_ = make_deterministic_machine(ir_, true, true);
  }
  auto tagged_result = ir_.control.result == result_shape::CAPTURES && deterministic_.has_value() &&
                       deterministic_->capture_one_pass;
  if (!boolean_result &&
      (!deterministic_.has_value() || (uses_capture_buffer() && !tagged_result))) {
    deterministic_.reset();
  }
  if (!ascii_literal_.has_value() && !utf8_literal_.has_value() && !glushkov_.has_value() &&
      !deterministic_.has_value()) {
    mandatory_ascii_literal_ = mandatory_ascii_literal();
  }
  executor_ = executor_kind::ITERATIVE_THOMPSON;
  if (string_operations_.has_value()) {
    executor_ = executor_kind::STRING_OPERATIONS;
  } else if (fixed_ascii_suffix_.has_value()) {
    executor_ = executor_kind::STRING_OPERATIONS;
  } else if (line_tail_literal_.has_value()) {
    executor_ = executor_kind::STRING_OPERATIONS;
  } else if (word_run_minimum_.has_value()) {
    executor_ = executor_kind::WORD_RUN;
  } else if (ascii_literal_.has_value()) {
    executor_ = ascii_literal_->size() == 1U ? executor_kind::SINGLE_BYTE_LITERAL
                                             : executor_kind::PACKED_ASCII_LITERAL;
  } else if (utf8_literal_.has_value()) {
    executor_ = utf8_literal_pivot_.has_value() ? executor_kind::PACKED_UTF8_LITERAL
                                                : executor_kind::UTF8_KMP_LITERAL;
  } else if (glushkov_.has_value()) {
    executor_ =
      boolean_result ? executor_kind::GLUSHKOV : executor_kind::STREAMING_PRIORITIZED_GLUSHKOV;
  } else if (deterministic_.has_value()) {
    executor_ = deterministic_->assertion_aware ? executor_kind::ASSERTION_AWARE_DETERMINISTIC
                : boolean_result                ? executor_kind::DETERMINISTIC
                : tagged_result                 ? executor_kind::TAGGED_PRIORITIZED_DETERMINISTIC
                                                : executor_kind::PRIORITIZED_DETERMINISTIC;
  }
  if (allow_derivatives_ && boolean_result && !ir_.assertion_program && lookarounds_.empty()) {
    // A wide union of positive character runs has two expanded positions per
    // branch, but only one accepting residual per branch. Keep that compact
    // whole-pattern machine instead of emitting a serial branch dispatcher.
    if ((glushkov_ || deterministic_) && ir_.blocks.size() >= 80 && ir_.entry < ir_.blocks.size() &&
        ir_.blocks[ir_.entry].instructions.empty() &&
        ir_.blocks[ir_.entry].successors.size() >= 2) {
      auto graph = make_deterministic_graph(ir_);
      deterministic_machine alphabet;
      if (graph) {
        auto reps = make_deterministic_alphabet(graph->nodes, alphabet);
        if (reps) {
          auto partial = make_partial_derivative_machine(ir_, *reps, std::move(alphabet));
          if (partial && partial->position_count <= 32 &&
              (!glushkov_ || 2U * partial->position_count <= glushkov_->position_count + 2U)) {
            auto accepting        = (std::uint64_t{1} << partial->position_count) - 2;
            bool independent_runs = partial->accept_mask == accepting;
            for (std::size_t state = 1; state < partial->position_count; ++state) {
              independent_runs &=
                partial->exception_successors[state] == (std::uint64_t{1} << state);
            }
            for (auto const& shift : partial->shifts) {
              independent_runs &= (shift.sources & accepting) == 0;
            }
            if (independent_runs) {
              glushkov_ = std::move(*partial);
              deterministic_.reset();
              whole_pattern_derivative_ = true;
              executor_                 = executor_kind::GLUSHKOV;
            }
          }
        }
      }
    }
    // A compact partial-derivative NFA can fit in one word even when expanded
    // positions exceed the Glushkov executor's capacity and a DFA would explode.
    if (executor_ == executor_kind::ITERATIVE_THOMPSON) {
      auto graph = make_deterministic_graph(ir_);
      deterministic_machine alphabet;
      if (graph) {
        auto reps = make_deterministic_alphabet(graph->nodes, alphabet);
        if (reps) {
          auto partial = make_partial_derivative_machine(ir_, *reps, std::move(alphabet));
          if (partial && prefer_glushkov(*partial, deterministic_)) {
            glushkov_ = std::move(*partial);
            deterministic_.reset();
            whole_pattern_derivative_ = true;
            executor_                 = executor_kind::GLUSHKOV;
          }
        }
      }
    }
    // Preserve cheap/small executors. Use a whole-pattern derivative DFA only
    // when it removes at least two thirds of a large existing transition table.
    if (!whole_pattern_derivative_ && ir_.blocks.size() >= 256 && deterministic_ &&
        deterministic_->transitions.size() >= 16384 && !glushkov_) {
      auto graph = make_deterministic_graph(ir_);
      deterministic_machine alphabet;
      if (graph) {
        auto reps = make_deterministic_alphabet(graph->nodes, alphabet);
        if (reps) {
          auto derived = make_boolean_derivative_machine(ir_, *reps, std::move(alphabet));
          if (derived && derived->transitions.size() <= deterministic_->transitions.size() / 3) {
            deterministic_            = std::move(*derived);
            whole_pattern_derivative_ = true;
            executor_                 = executor_kind::ASSERTION_AWARE_DETERMINISTIC;
          }
        }
      }
    }
  }
  if (allow_tagged_ && executor_ == executor_kind::ITERATIVE_THOMPSON && uses_capture_buffer()) {
    tagged_dfa_ =
      make_tagged_dfa(ir_, capture_slots_, begins_at_input_start(), tagged_rejection_reason_);
    if (tagged_dfa_) {
      executor_ = executor_kind::TAGGED_LOOKAHEAD_DETERMINISTIC;
      if (allow_runs_ && tagged_dfa_->alphabet.assertion_mask == 0) {
        compose_tagged_runs(*tagged_dfa_);
        if (std::ranges::any_of(tagged_dfa_->runs,
                                [](auto const& run) { return !run.classes.empty(); })) {
          executor_ = executor_kind::CAPTURE_COMPOSITION;
        }
      }
    }
  }
  auto expensive_frontier = glushkov_ && std::popcount(glushkov_->exception_mask) > 8;
  if (allow_derivatives_ && boolean_result && !ir_.assertion_program && lookarounds_.empty() &&
      !mandatory_ascii_literal_ && ir_.blocks.size() <= 192 &&
      (expensive_frontier || executor_ == executor_kind::ITERATIVE_THOMPSON)) {
    auto graph = make_deterministic_graph(ir_);
    deterministic_machine alphabet;
    if (graph) {
      auto representatives = make_deterministic_alphabet(graph->nodes, alphabet);
      if (representatives) {
        auto candidates = make_boolean_nfa_candidates(ir_, *representatives, alphabet);
        if (!candidates.empty()) {
          auto cost = [](boolean_nfa_machine const& machine) {
            std::size_t edges = 0;
            for (auto targets : machine.transitions) {
              edges += std::popcount(targets);
            }
            return machine.transitions.size() + edges;
          };
          auto best = std::ranges::min_element(candidates, {}, cost);
          if (best->states <= 32) {
            boolean_nfa_ = std::move(*best);
            glushkov_.reset();
            deterministic_.reset();
            executor_ = executor_kind::EPSILON_FREE_NFA;
          }
        }
      }
    }
  }
  if (allow_derivatives_ && boolean_result && !ir_.control.scan_input && glushkov_ &&
      glushkov_->position_count <= 8 && ir_.blocks.size() <= 32) {
    auto graph = make_deterministic_graph(ir_);
    if (graph && std::ranges::any_of(graph->nodes, [](auto const& node) {
          return node.consumes && node.predicate.ranges.size() > 8;
        })) {
      deterministic_machine alphabet;
      auto representatives = make_deterministic_alphabet(graph->nodes, alphabet);
      if (representatives) {
        pointed_ = make_pointed_machine(ir_, *representatives, alphabet);
        if (pointed_) {
          glushkov_.reset();
          deterministic_.reset();
          executor_ = executor_kind::POINTED;
        }
      }
    }
  }
  if (boolean_result && executor_ == executor_kind::ITERATIVE_THOMPSON && lookarounds_.empty()) {
    wide_glushkov_ = make_wide_glushkov_machine(ir_);
    if (wide_glushkov_) { executor_ = executor_kind::GLUSHKOV; }
  }
  if (executor_ == executor_kind::ITERATIVE_THOMPSON) { prepare_thompson(); }
  if (ir_.control.result == result_shape::MATCH_COUNT && glushkov_ &&
      glushkov_->repeated_predicate_count && !ir_.options.ascii_classes) {
    auto const builtin = adapted_builtin(glushkov_->repeated_predicate_class);
    // The adapter's negated word and digit predicates exclude newline in cuDF.
    // Standalone negated shorthands use their complete compiled ranges.
    if (ir_.options.cudf_compatibility || (builtin != builtin_character_class::NOT_DIGIT &&
                                           builtin != builtin_character_class::NOT_WORD)) {
      repeated_builtin_ = builtin;
    }
  }
}

}  // namespace regex_ir::detail
