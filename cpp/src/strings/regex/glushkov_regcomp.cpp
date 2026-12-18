/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "glushkov_regcomp.hpp"

#include "strings/char_types/char_flags.h"

#include <cudf/strings/detail/char_tables.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <memory>
#include <unordered_set>
#include <utility>
#include <vector>

/**
 * @brief Glushkov NFA compiler: ε-elimination from a Thompson NFA.
 *
 * Algorithm overview
 * ------------------
 * The Thompson NFA instructions form a directed graph where:
 *   - Character-consuming nodes (CHAR, ANY, ANYNL, CCLASS, NCCLASS) are the
 *     "positions" of Glushkov's construction.
 *   - ε-transition nodes (LBRA, RBRA, OR) are transparent: they are traversed
 *     during ε-closure without consuming input.
 *   - END is the accept node.
 *
 * For each position p we compute:
 *   follow(p) = ε_closure( p.next_id ) ∩ {char-consuming nodes}
 *   is_accept(p) = ε_closure( p.next_id ) reaches END
 *
 * The initial set (first_set) is built from ε_closure(startinst_id).
 *
 * Shift-and optimization (Hyperscan technique)
 * --------------------------------------------
 * Positions are numbered by their instruction index order (low → high).
 * Most follow transitions go from a smaller to a slightly larger index, i.e.
 * they have a small positive "span" s = q - p.
 * We store up to GLUSHKOV_MAX_SHIFTS such spans as shift masks so that the
 * GPU can compute most of follow(state) with a handful of shift+OR operations.
 * Remaining transitions (backward / large-span) are stored as per-position
 * exception successor masks.
 */

namespace cudf {
namespace strings {
namespace detail {

namespace {

/// True for instructions that consume a character (Glushkov positions).
bool is_char_consuming(int32_t const type)
{
  return type == CHAR || type == ANY || type == ANYNL || type == CCLASS || type == NCCLASS;
}

/**
 * @brief Returns true if ASCII character @p c matches the host-side character class @p cls.
 *
 * Mirrors reclass_device::is_match for ASCII input (codepoint == char value),
 * so the same builtin flags and literal ranges produce identical results on host
 * and device for characters in [0, 127].
 */
bool host_reclass_match_ascii(reclass const& cls, uint8_t const c)
{
  for (auto const& lit : cls.literals) {
    if (static_cast<char32_t>(c) >= lit.first && static_cast<char32_t>(c) <= lit.last) {
      return true;
    }
  }
  if (!cls.builtins) { return false; }

  // ASCII code points map 1:1 into g_character_codepoint_flags, the same table
  // used by reclass_device::is_match on the device, so the flags looked up here
  // match device-side IS_ALPHANUM/IS_SPACE/IS_DIGIT exactly (e.g. control
  // characters 0x1c-0x1f are flagged as whitespace, same as \s on device).
  uint8_t const fl = g_character_codepoint_flags[c];

  if ((cls.builtins & CCLASS_W) && (c == '_' || IS_ALPHANUM(fl))) return true;
  if ((cls.builtins & CCLASS_S) && IS_SPACE(fl)) return true;
  if ((cls.builtins & CCLASS_D) && IS_DIGIT(fl)) return true;
  if ((cls.builtins & NCCLASS_W) && (c != '\n' && c != '_' && !IS_ALPHANUM(fl))) return true;
  if ((cls.builtins & NCCLASS_S) && !IS_SPACE(fl)) return true;
  if ((cls.builtins & NCCLASS_D) && (c != '\n' && !IS_DIGIT(fl))) return true;
  return false;
}

// ---------------------------------------------------------------------------
// ε-closure traversal
// ---------------------------------------------------------------------------

/**
 * @brief Result of an ε-closure that may pass through `^` or `$`
 */
struct closure_result {
  std::vector<int32_t> positions;      ///< char-consuming instructions reached without a `^`
  std::vector<int32_t> bol_positions;  ///< char-consuming instructions reached through a `^`
  bool accept{};                       ///< END reached without a `$`
  bool eol_accept{};                   ///< END reached through a `$`
  bool unsupported{};                  ///< an assertion Glushkov cannot represent was reached
};

/**
 * @brief Records the variant of a `^` or `$` instruction.
 *
 * All `^` (and all `$`) in a pattern must be the same variant since the device program holds
 * one of each. Different variants are possible only with scoped inline flags.
 *
 * @return false if @p type already holds a different variant
 */
bool record_anchor_type(char& type, char32_t const c)
{
  auto const t = static_cast<char>(c);
  if (type != 0 && type != t) { return false; }
  type = t;
  return true;
}

/**
 * @brief Iterative (explicit-stack) depth-first ε-closure from @p start.
 *
 * Traversal order does not matter here: results are OR'd into bitmasks /
 * boolean flags by the caller.
 *
 * Only anchors at the edges of the pattern are supported: a `^` (BOL) may appear only before
 * the first character (@p allow_bol) and a `$` (EOL) only before END. These become conditions
 * on injecting a start position and on accepting a match. Any other zero-width assertion
 * (including `\b` and `\B`) sets `unsupported`.
 *
 * @param start Instruction to start from
 * @param prog Thompson program
 * @param allow_bol True for the closure from the start instruction
 * @param gp Records the variants of the anchors found
 */
closure_result eps_closure_from(int32_t const start,
                                reprog const& prog,
                                bool const allow_bol,
                                gkprog& gp)
{
  closure_result result;
  // an instruction may be reached with different anchor flags so visits are tracked per flag
  constexpr int32_t bol_flag = 1;
  constexpr int32_t eol_flag = 2;
  // number of distinct flags values, so each (instruction, flags) pair has its own key
  constexpr int64_t flag_states = (bol_flag | eol_flag) + 1;
  std::unordered_set<int64_t> seen;

  std::vector<std::pair<int32_t, int32_t>> stack{{start, 0}};
  while (!stack.empty()) {
    auto const [inst_id, flags] = stack.back();
    stack.pop_back();
    if (inst_id < 0 || inst_id >= prog.insts_count()) continue;
    if (!seen.insert(static_cast<int64_t>(inst_id) * flag_states + flags).second) continue;

    auto const& inst = prog.insts_data()[inst_id];
    switch (inst.type) {
      // Character-consuming: record position, do NOT follow further
      case CHAR:
      case ANY:
      case ANYNL:
      case CCLASS:
      case NCCLASS:
        if (flags & eol_flag) {
          result.unsupported = true;  // a character after `$`
        } else {
          ((flags & bol_flag) ? result.bol_positions : result.positions).push_back(inst_id);
        }
        break;

      // Accept
      case END: ((flags & eol_flag) ? result.eol_accept : result.accept) = true; break;

      // ε-transitions: follow without consuming
      case LBRA:
      case RBRA: stack.emplace_back(inst.u2.next_id, flags); break;

      case OR:
        stack.emplace_back(inst.u2.left_id, flags);
        stack.emplace_back(inst.u1.right_id, flags);
        break;

      case BOL:
        if (!allow_bol || (flags & eol_flag) || !record_anchor_type(gp.bol_type, inst.u1.c)) {
          result.unsupported = true;
        } else {
          stack.emplace_back(inst.u2.next_id, flags | bol_flag);
        }
        break;

      case EOL:
        if (!record_anchor_type(gp.eol_type, inst.u1.c)) {
          result.unsupported = true;
        } else {
          stack.emplace_back(inst.u2.next_id, flags | eol_flag);
        }
        break;

      // Word boundaries depend on the characters on both sides of a position
      case BOW:
      case NBOW: result.unsupported = true; break;

      default: break;
    }
  }
  return result;
}

// ---------------------------------------------------------------------------
// Thompson-priority frontier and conflict detection
// ---------------------------------------------------------------------------

/// One item in an ordered ε-frontier: either a char-consuming position or END.
struct frontier_item {
  enum kind_t : int32_t { CHAR_POS, ACCEPT };
  kind_t kind;
  int32_t gpos;  ///< Glushkov position index; valid only when kind == CHAR_POS
};

/**
 * @brief Iterative ε-closure in Thompson priority order (right_id before left_id for OR).
 *
 * Uses an explicit work-stack instead of recursion so deeply nested patterns
 * cannot overflow the host call stack. Records each distinct char-consuming
 * position or END in first-visit order.
 */
void ordered_eps_frontier(int32_t const start,
                          reprog const& prog,
                          std::vector<int32_t> const& inst_to_pos,
                          std::unordered_set<int32_t>& seen,
                          std::vector<frontier_item>& items)
{
  std::vector<int32_t> stack{start};
  while (!stack.empty()) {
    int32_t const inst_id = stack.back();
    stack.pop_back();
    if (inst_id < 0 || inst_id >= prog.insts_count()) continue;
    if (!seen.insert(inst_id).second) continue;

    auto const& inst = prog.insts_data()[inst_id];
    switch (inst.type) {
      case CHAR:
      case ANY:
      case ANYNL:
      case CCLASS:
      case NCCLASS: items.push_back({frontier_item::CHAR_POS, inst_to_pos[inst_id]}); break;

      case END: items.push_back({frontier_item::ACCEPT, -1}); break;

      // the anchors are conditions on the edges of the pattern (see eps_closure_from)
      case BOL:
      case EOL:
      case LBRA:
      case RBRA: stack.push_back(inst.u2.next_id); break;

      case OR:
        // Thompson priority: right_id (first alternative) before left_id (second).
        // Push left first so right is popped/visited first.
        stack.push_back(inst.u2.left_id);
        stack.push_back(inst.u1.right_id);
        break;

      default: break;
    }
  }
}

/**
 * @brief Returns true if Glushkov position @p p matches ASCII character @p c.
 */
bool position_matches_char(gkprog const& gp, uint32_t const p, uint8_t const c)
{
  switch (gp.pos_insts[p].type) {
    case CHAR: return gp.pos_insts[p].u1.c == static_cast<char32_t>(c);
    case ANY: return (gp.pos_insts[p].u1.c == 'N') ? (c != '\n' && c != '\r') : (c != '\n');
    case ANYNL: return true;
    case CCLASS:
    case NCCLASS: {
      bool const m = host_reclass_match_ascii(gp.classes[gp.pos_insts[p].u1.cls_id], c);
      return (gp.pos_insts[p].type == CCLASS) ? m : !m;
    }
    default: return false;
  }
}

/**
 * @brief Returns true if positions @p p and @p q can match a common character.
 *
 * Iterates all ASCII characters for an exact answer.  For non-ASCII input the
 * function is conservative: if either side is a wildcard type (ANY/ANYNL/
 * CCLASS/NCCLASS) it may match non-ASCII code points, so overlap is assumed.
 */
bool positions_chars_overlap(gkprog const& gp, uint32_t const p, uint32_t const q)
{
  for (int c = 0; c < GLUSHKOV_ASCII_TABLE_SIZE; ++c) {
    if (position_matches_char(gp, p, static_cast<uint8_t>(c)) &&
        position_matches_char(gp, q, static_cast<uint8_t>(c))) {
      return true;
    }
  }
  // Non-ASCII: conservative overlap if both positions are non-CHAR types
  bool const p_nonascii =
    (gp.pos_insts[p].type != CHAR) || (gp.pos_insts[p].u1.c >= GLUSHKOV_ASCII_TABLE_SIZE);
  bool const q_nonascii =
    (gp.pos_insts[q].type != CHAR) || (gp.pos_insts[q].u1.c >= GLUSHKOV_ASCII_TABLE_SIZE);
  if (p_nonascii && q_nonascii) { return true; }
  // One side is a non-ASCII CHAR literal; if the other is a wildcard it might match
  if (gp.pos_insts[p].type == CHAR && gp.pos_insts[p].u1.c >= GLUSHKOV_ASCII_TABLE_SIZE) {
    return (gp.pos_insts[q].type != CHAR);
  }
  if (gp.pos_insts[q].type == CHAR && gp.pos_insts[q].u1.c >= GLUSHKOV_ASCII_TABLE_SIZE) {
    return (gp.pos_insts[p].type != CHAR);
  }
  return false;
}

/**
 * @brief Returns true if the frontier contains a priority conflict that
 *        Glushkov's bit-order cannot represent.
 *
 * Two rules:
 *   Rule 1 – ACCEPT before later char: an ACCEPT item appears before a CHAR_POS
 *             item in Thompson priority order → the accepted path has higher
 *             priority than a continuation that Glushkov cannot kill correctly.
 *   Rule 2 – non-monotone gpos + char overlap: two CHAR_POS items appear with
 *             the higher-priority one at a larger gpos (inverted bit order), AND
 *             they can match a common character → priority_kill picks the wrong
 *             alternative when both are active.
 */
bool frontier_has_priority_conflict(std::vector<frontier_item> const& items, gkprog const& gp)
{
  // Rule 1: ACCEPT before a later CHAR_POS. A frontier ending in ACCEPT (the
  // normal "end of pattern" case) is not a priority conflict.
  bool seen_accept = false;
  for (auto const& item : items) {
    if (item.kind == frontier_item::ACCEPT) { seen_accept = true; }
    if (item.kind == frontier_item::CHAR_POS && seen_accept) { return true; }
  }

  // Rule 2: non-monotone gpos pair with character overlap
  for (size_t i = 0; i < items.size(); ++i) {
    if (items[i].kind != frontier_item::CHAR_POS) continue;
    for (size_t j = i + 1; j < items.size(); ++j) {
      if (items[j].kind != frontier_item::CHAR_POS) continue;
      // items[i] has higher Thompson priority than items[j].
      // If items[i].gpos > items[j].gpos, bit order is inverted.
      if (items[i].gpos > items[j].gpos) {
        if (positions_chars_overlap(
              gp, static_cast<uint32_t>(items[i].gpos), static_cast<uint32_t>(items[j].gpos))) {
          return true;
        }
      }
    }
  }
  return false;
}

// ---------------------------------------------------------------------------
// Shift-and mask construction
// ---------------------------------------------------------------------------

/**
 * @brief Build shift masks and exception tables from the follow_table.
 *
 * For each pair (p, q) where q ∈ follow_table[p]:
 *   span = q - p
 *   • 1 ≤ span ≤ 63 (forward): candidate for a shift-mask slot.
 *   • otherwise          : unconditional exception (backward / 0-span / >63).
 *
 * We select the GLUSHKOV_MAX_SHIFTS most-populated span values as shift slots.
 * Any span that does not get a slot is demoted to the exception table.
 */
void build_shift_masks(gkprog& gp)
{
  // Collect per-span source-position bitmasks.  Spans are bounded to [1, 63]
  // (see the shift-slot check below), so a fixed array indexed by span suffices;
  // Index 0 is unused.
  std::array<glushkov_state_t, 64> span_to_mask{};

  for (uint32_t p = 0; p < gp.num_states; ++p) {
    glushkov_state_t follow = gp.follow_table[p];
    while (follow) {
      auto const q = std::countr_zero(follow);
      follow &= follow - 1;

      int32_t const span = static_cast<int32_t>(q) - static_cast<int32_t>(p);
      if (span >= 1 && span <= 63) {
        span_to_mask[span] |= glushkov_state_t(1) << p;
      } else {
        // Unconditional exception
        gp.exception_mask |= glushkov_state_t(1) << p;
        gp.exception_successors[p] |= glushkov_state_t(1) << q;
      }
    }
  }

  // Gather populated spans in ascending span order (deterministic input).
  std::vector<std::pair<int32_t, glushkov_state_t>> span_list;
  for (int32_t span = 1; span <= 63; ++span) {
    if (span_to_mask[span]) { span_list.emplace_back(span, span_to_mask[span]); }
  }

  // Sort candidate spans by population (descending) to pick the best slots.
  // Break ties by smaller span so the selection is deterministic regardless of
  // std::sort's (unspecified) ordering of equal elements.
  std::ranges::sort(span_list, [](auto const& a, auto const& b) {
    auto const pa = std::popcount(a.second);
    auto const pb = std::popcount(b.second);
    return (pa != pb) ? (pa > pb) : (a.first < b.first);
  });

  // Use a local const for the loop bound so GCC's static analyzer can prove
  // k < GLUSHKOV_MAX_SHIFTS at each array access (avoids -Wstringop-overflow
  // false positive when the function is inlined in release builds).
  uint32_t const shift_count =
    static_cast<uint32_t>(std::min<size_t>(span_list.size(), GLUSHKOV_MAX_SHIFTS));
  gp.shift_count = shift_count;

  for (uint32_t k = 0; k < shift_count; ++k) {
    gp.shift_amounts[k] = static_cast<uint8_t>(span_list[k].first);
    gp.shift_masks[k]   = span_list[k].second;
  }

  // Demote overflow spans to exceptions
  for (size_t i = gp.shift_count; i < span_list.size(); ++i) {
    glushkov_state_t src = span_list[i].second;
    int32_t const s      = span_list[i].first;
    while (src) {
      auto const p = std::countr_zero(src);
      src &= src - 1;
      auto const q = static_cast<uint32_t>(static_cast<int32_t>(p) + s);
      gp.exception_mask |= glushkov_state_t(1) << p;
      gp.exception_successors[p] |= glushkov_state_t(1) << q;
    }
  }
}

}  // anonymous namespace

// ---------------------------------------------------------------------------
// Public entry point
// ---------------------------------------------------------------------------

std::unique_ptr<gkprog> build_glushkov_program(reprog const& prog)
{
  int32_t const num_insts = prog.insts_count();

  // ---- Step 1: Zero-width assertions ---------------------------------------
  // Only `^` before the first character and `$` before the end are supported; they are found
  // and checked by eps_closure_from below.

  // ---- Step 2: Enumerate all character-consuming instruction IDs ----------
  std::vector<int32_t> char_insts;
  char_insts.reserve(static_cast<size_t>(num_insts));
  for (int32_t i = 0; i < num_insts; ++i) {
    if (is_char_consuming(prog.insts_data()[i].type)) { char_insts.push_back(i); }
  }

  if (static_cast<int32_t>(char_insts.size()) > GLUSHKOV_MAX_STATES) { return nullptr; }
  if (char_insts.empty()) { return nullptr; }  // degenerate (e.g. empty pattern)

  // Map instruction ID → Glushkov position index (0-based, left-to-right order)
  std::vector<int32_t> inst_to_pos(static_cast<size_t>(num_insts), -1);
  for (int32_t idx = 0; std::cmp_less(idx, char_insts.size()); ++idx) {
    inst_to_pos[char_insts[idx]] = idx;
  }

  auto gp        = std::make_unique<gkprog>();
  gp->num_states = static_cast<uint32_t>(char_insts.size());

  // ---- Step 3: Per-position character-matching descriptors ----------------
  for (uint32_t idx = 0; idx < gp->num_states; ++idx) {
    int32_t const inst_id = char_insts[idx];
    auto const& inst      = prog.insts_data()[inst_id];
    gp->pos_insts[idx]    = inst;
  }

  // Copy character class definitions (referenced by CCLASS/NCCLASS positions)
  gp->classes.resize(static_cast<size_t>(prog.classes_count()));
  for (int32_t i = 0; i < prog.classes_count(); ++i) {
    gp->classes[i] = prog.class_at(i);
  }

  // ---- Step 4: first_set = ε_closure(startinst) ∩ {char-consuming} ------
  // Positions reached only through a `^` go in first_bol_set instead.
  bool empty_matchable = false;
  {
    auto const closure = eps_closure_from(prog.get_start_inst(), prog, true, *gp);
    if (closure.unsupported) { return nullptr; }
    for (int32_t iid : closure.positions) {
      gp->first_set |= glushkov_state_t(1) << inst_to_pos[iid];
    }
    for (int32_t iid : closure.bol_positions) {
      gp->first_bol_set |= glushkov_state_t(1) << inst_to_pos[iid];
    }
    gp->first_bol_set &= ~gp->first_set;
    empty_matchable = closure.accept || closure.eol_accept;
  }

  // Empty-matchable patterns have ε-paths not represented as Glushkov positions.
  // When the ε-path is the first alternative (e.g. `(|a)`), Thompson gives it
  // highest priority (its END fires first), but Glushkov has no position to
  // represent that priority.
  if (empty_matchable) { return nullptr; }

  // ---- Step 5: follow_table + accept_mask for each position --------------
  for (uint32_t idx = 0; idx < gp->num_states; ++idx) {
    int32_t const inst_id = char_insts[idx];
    int32_t const next_id = prog.insts_data()[inst_id].u2.next_id;

    auto const closure = eps_closure_from(next_id, prog, false, *gp);
    if (closure.unsupported) { return nullptr; }

    for (int32_t fiid : closure.positions) {
      gp->follow_table[idx] |= glushkov_state_t(1) << inst_to_pos[fiid];
    }
    if (closure.accept) {
      gp->accept_mask |= glushkov_state_t(1) << idx;
    } else if (closure.eol_accept) {
      gp->accept_eol_mask |= glushkov_state_t(1) << idx;
    }
  }

  // ---- Step 5b: Detect Thompson priority conflicts ------------------------
  // Verify that Glushkov's bit-order priority agrees with Thompson's branch-
  // priority order for every ε-frontier in the NFA.  If a conflict is found
  // (Rule 1: accept before char; Rule 2: inverted gpos pair with char overlap),
  // the pattern cannot be correctly simulated by Glushkov → fall back.
  {
    std::unordered_set<int32_t> seen;
    std::vector<frontier_item> items;

    // Check start frontier
    ordered_eps_frontier(prog.get_start_inst(), prog, inst_to_pos, seen, items);
    if (frontier_has_priority_conflict(items, *gp)) { return nullptr; }

    // Check follow frontier for each char-consuming position
    for (uint32_t idx = 0; idx < gp->num_states; ++idx) {
      int32_t const inst_id = char_insts[idx];
      int32_t const next_id = prog.insts_data()[inst_id].u2.next_id;
      seen.clear();
      items.clear();
      ordered_eps_frontier(next_id, prog, inst_to_pos, seen, items);
      if (frontier_has_priority_conflict(items, *gp)) { return nullptr; }
    }
  }

  // ---- Step 6: Shift-and masks ------------------------------------------
  build_shift_masks(*gp);

  // ---- Step 7: Precompute ASCII reach table -------------------------------
  // For each ASCII character c (0-127), compute the bitmask of positions that
  // match c.  This converts the O(num_states) on-the-fly loop in
  // glushkov_compute_reach into a single array lookup for ASCII input.
  for (int32_t c = 0; c < GLUSHKOV_ASCII_TABLE_SIZE; ++c) {
    for (uint32_t p = 0; p < gp->num_states; ++p) {
      bool matches = false;
      switch (gp->pos_insts[p].type) {
        case CHAR: matches = (gp->pos_insts[p].u1.c == static_cast<char32_t>(c)); break;
        case ANY: {
          // 'N' = EXT_NEWLINE: reject all ASCII newlines (\n, \r)
          // default: reject only \n (matches Thompson NFA behaviour)
          matches = (gp->pos_insts[p].u1.c == 'N') ? (c != '\n' && c != '\r') : (c != '\n');
          break;
        }
        case ANYNL: matches = true; break;
        case CCLASS:
        case NCCLASS: {
          bool const m = host_reclass_match_ascii(gp->classes[gp->pos_insts[p].u1.cls_id],
                                                  static_cast<uint8_t>(c));
          matches      = (gp->pos_insts[p].type == CCLASS) ? m : !m;
          break;
        }
        default: break;
      }
      if (matches) { gp->reach_ascii[c] |= glushkov_state_t(1) << p; }
    }
  }

  // ---- Step 8: First-character skip optimization -------------------------
  // When every position in first_set is a CHAR instruction for the same
  // literal, record that character so glushkov_find can use a tight byte-scan
  // (like Thompson NFA's find_char) instead of a reach-table lookup per byte.
  if ((gp->first_set | gp->first_bol_set) != 0) {
    glushkov_state_t fs = gp->first_set | gp->first_bol_set;
    char32_t common     = 0;
    bool all_char       = true;
    bool seen_first     = false;
    while (fs) {
      auto const p = std::countr_zero(fs);
      fs &= fs - 1;
      if (gp->pos_insts[p].type != CHAR) {
        all_char = false;
        break;
      }
      if (!seen_first) {
        common     = gp->pos_insts[p].u1.c;
        seen_first = true;
      } else if (gp->pos_insts[p].u1.c != common) {
        all_char = false;
        break;
      }
    }
    if (all_char) { gp->startchar = common; }
  }

  return gp;
}

}  // namespace detail
}  // namespace strings
}  // namespace cudf
