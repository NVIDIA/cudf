/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file execution_plan.hpp
 * @brief Private executor representations and execution-plan interface.
 *
 * Describes deterministic, position, and Thompson machines together with capture
 * layouts, input-search metadata, and workspace requirements.
 */

#pragma once

#include <libregex_ir/detail/detail.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace regex_ir::detail {

struct deterministic_nfa_node {
  character_predicate predicate           = character_predicate{};
  std::vector<std::size_t> targets        = std::vector<std::size_t>{};
  std::optional<write_capture> capture    = std::nullopt;
  std::optional<assertion_kind> assertion = std::nullopt;
  bool consumes : 1                       = false;
  bool accepts  : 1                       = false;
};

struct deterministic_nfa_graph {
  std::vector<deterministic_nfa_node> nodes = std::vector<deterministic_nfa_node>{};
  std::vector<std::optional<test_assertion>> lookarounds;
  std::size_t entry = 0;
};

struct position_oracle_module {
  deterministic_nfa_graph graph;
  std::vector<std::size_t> children;
  bool reverse       = false;
  bool multiline     = false;
  bool ascii_classes = true;
};

struct deterministic_capture_action {
  std::uint32_t slot = 0;
  bool reset_end : 1 = false;

  bool operator==(deterministic_capture_action const&) const = default;
};

struct deterministic_interval {
  std::uint32_t first    = 0;
  std::uint32_t last     = 0;
  std::uint16_t class_id = 0;
};

struct deterministic_machine {
  std::array<std::uint16_t, 256> byte_classes           = std::array<std::uint16_t, 256>{};
  std::array<std::uint64_t, 4> start_byte_bitmap        = std::array<std::uint64_t, 4>{};
  std::vector<deterministic_interval> unicode_intervals = std::vector<deterministic_interval>{};
  std::vector<std::uint16_t> transitions                = std::vector<std::uint16_t>{};
  std::vector<std::vector<deterministic_capture_action>> transition_capture_actions =
    std::vector<std::vector<deterministic_capture_action>>{};
  std::vector<std::vector<deterministic_capture_action>> accept_capture_actions =
    std::vector<std::vector<deterministic_capture_action>>{};
  std::vector<std::uint8_t> boundary_accepts     = std::vector<std::uint8_t>{};
  std::uint16_t initial_state                    = 0;
  std::uint16_t dead_state                       = 0;
  std::uint16_t class_count                      = 0;
  std::uint16_t state_count                      = 0;
  std::uint16_t state_mask                       = 16383;
  std::uint16_t restart_state                    = std::numeric_limits<std::uint16_t>::max();
  std::uint32_t restart_cover_mask               = 0;
  std::uint8_t transition_address_space          = 4;
  std::uint8_t boundary_class_count              = 0;
  std::uint8_t assertion_mask                    = 0;
  std::uint8_t start_byte_range_count            = 0;
  std::optional<assertion_kind> accept_assertion = std::nullopt;
  bool scan_input        : 1                     = false;
  bool accept_at_end     : 1                     = false;
  bool capture_one_pass  : 1                     = false;
  bool assertion_aware   : 1                     = false;
  bool start_byte_filter : 1                     = false;
  bool restart_cover_all : 1                     = false;
};

struct context_derivative_machine {
  deterministic_machine alphabet;
  std::vector<std::uint16_t> transitions;
  std::vector<std::uint8_t> accepts;
  std::uint16_t contexts = 0;
};

std::optional<context_derivative_machine> make_context_derivative_machine(
  instruction_ir const&, std::vector<std::uint32_t> const&, deterministic_machine const&);

struct position_oracle_machine {
  std::vector<position_oracle_module> modules;
  std::optional<context_derivative_machine> root_derivative;
  std::size_t storage_offset_words             = 0;
  static constexpr std::size_t max_input_bytes = 512;
};

struct tagged_dfa_edge {
  int target = -1;  // -1: reject, -2: commit the selected capture history.
  std::vector<int> sources;
  bool operator==(tagged_dfa_edge const&) const = default;
};

struct tagged_dfa_run {
  std::vector<std::size_t> classes;
  std::vector<int> updates;
};

struct tagged_dfa_machine {
  deterministic_machine alphabet;
  std::vector<tagged_dfa_edge> edges;
  std::vector<tagged_dfa_run> runs;
  std::vector<std::size_t> slots;
  std::size_t registers = 0;
  std::size_t states    = 0;
  bool anchored         = false;
  bool table_dispatch   = false;
};

struct glushkov_shift {
  std::uint64_t sources = 0;
  std::uint8_t amount   = 0;
};

struct glushkov_machine {
  deterministic_machine alphabet                        = deterministic_machine{};
  std::vector<std::uint64_t> reach_masks                = std::vector<std::uint64_t>{};
  std::vector<glushkov_shift> shifts                    = std::vector<glushkov_shift>{};
  std::array<std::uint64_t, 64> exception_successors    = std::array<std::uint64_t, 64>{};
  std::uint64_t first_set                               = 0;
  std::uint64_t accept_mask                             = 0;
  std::uint64_t exception_mask                          = 0;
  std::optional<std::uint8_t> start_byte                = std::nullopt;
  std::optional<std::uint32_t> fixed_match_bytes        = std::nullopt;
  std::optional<std::uint32_t> repeated_predicate_count = std::nullopt;
  predicate_class repeated_predicate_class              = predicate_class::NONE;
  std::uint8_t position_count                           = 0;
  bool scan_input    : 1                                = false;
  bool accept_at_end : 1                                = false;
};

struct boolean_nfa_machine {
  deterministic_machine alphabet;
  std::vector<std::uint64_t> transitions;
  std::uint64_t accept_mask = 0;
  std::size_t states        = 0;
};

struct wide_glushkov_term {
  std::uint64_t sources;
  std::uint64_t target;
  std::size_t source_word;
  std::size_t target_word;
  int shift;
  bool test;
};

struct wide_glushkov_machine {
  deterministic_machine alphabet;
  std::vector<std::uint64_t> first;
  std::vector<std::uint64_t> accepts;
  std::vector<std::uint64_t> reach;
  std::vector<wide_glushkov_term> terms;
  std::size_t positions = 0;
};

std::vector<boolean_nfa_machine> make_boolean_nfa_candidates(instruction_ir const&,
                                                             std::vector<std::uint32_t> const&,
                                                             deterministic_machine const&);

enum class pointed_gate_kind : std::uint8_t {
  ZERO      = 0,
  ONE       = 1,
  SEED      = 2,
  OLD       = 3,
  PREDICATE = 4,
  AND       = 5,
  OR        = 6,
};

struct pointed_gate {
  pointed_gate_kind kind;
  std::uint16_t left  = 0;
  std::uint16_t right = 0;
};

struct pointed_machine {
  deterministic_machine alphabet;
  std::vector<pointed_gate> gates;
  std::vector<std::uint16_t> updates;
  std::vector<std::uint64_t> predicate_masks;
  std::uint16_t accept = 0;
  bool nullable        = false;
};

std::optional<pointed_machine> make_pointed_machine(instruction_ir const&,
                                                    std::vector<std::uint32_t> const&,
                                                    deterministic_machine const&);

std::optional<deterministic_machine> make_boolean_derivative_machine(
  instruction_ir const&, std::vector<std::uint32_t> const&, deterministic_machine);

std::optional<glushkov_machine> make_partial_derivative_machine(instruction_ir const&,
                                                                std::vector<std::uint32_t> const&,
                                                                deterministic_machine);

class execution_plan {
 public:
  explicit execution_plan(instruction_ir ir,
                          bool allow_tagged,
                          bool allow_runs,
                          bool allow_derivatives);

  enum class string_operation_kind : std::uint8_t {
    BEGINS_WITH = 0,
    ENDS_WITH   = 1,
    ENDS_LINE   = 2,
    EQUALS      = 3,
    EQUALS_LINE = 4
  };

  struct string_operation {
    string_operation_kind kind;
    std::string literal;
  };

  struct fixed_ascii_suffix {
    std::vector<character_predicate> predicates;
    bool begins   : 1;
    bool line_end : 1;
  };

  struct utf8_literal {
    std::u32string codepoints;
  };

 private:
  bool allow_tagged_;
  bool allow_derivatives_;
  bool allow_runs_;

 public:
  instruction_ir ir_;
  std::vector<execution_plan> lookarounds_;
  std::optional<position_oracle_machine> position_oracle_;
  std::size_t own_storage_words_                           = 0;
  std::optional<result_shape> anchored_boolean_result_     = std::nullopt;
  std::optional<std::string> exact_ascii_literal_metadata_ = std::nullopt;
  std::optional<std::string> exact_literal_bytes_          = std::nullopt;
  std::optional<builtin_character_class> repeated_builtin_ = std::nullopt;
  std::optional<deterministic_machine> deterministic_      = std::nullopt;
  std::optional<tagged_dfa_machine> tagged_dfa_;
  std::string tagged_rejection_reason_;
  bool whole_pattern_derivative_                      = false;
  std::optional<glushkov_machine> glushkov_           = std::nullopt;
  std::optional<wide_glushkov_machine> wide_glushkov_ = std::nullopt;
  std::optional<boolean_nfa_machine> boolean_nfa_;
  std::optional<pointed_machine> pointed_;
  std::optional<string_operation> string_operations_    = std::nullopt;
  std::optional<fixed_ascii_suffix> fixed_ascii_suffix_ = std::nullopt;
  std::optional<std::string> line_tail_literal_         = std::nullopt;
  std::optional<std::uint32_t> word_run_minimum_        = std::nullopt;
  std::optional<std::string> ascii_literal_             = std::nullopt;
  std::optional<utf8_literal> utf8_literal_             = std::nullopt;
  std::optional<std::size_t> utf8_literal_pivot_        = std::nullopt;
  std::optional<std::string> mandatory_ascii_literal_   = std::nullopt;
  bool mandatory_at_start_                              = false;
  std::optional<std::uint8_t> prefix_seek_byte_         = std::nullopt;
  bool candidate_seeker_                                = false;
  std::vector<std::uint32_t> whole_match_captures_      = std::vector<std::uint32_t>{};
  std::vector<std::size_t> capture_slots_               = std::vector<std::size_t>{};
  std::optional<deterministic_nfa_graph> thompson_;
  std::size_t workspace_bytes_ = 0;
  executor_kind executor_      = executor_kind::ITERATIVE_THOMPSON;
  std::size_t frontier_words_  = 0;
  std::size_t closure_records_ = 0;
  std::size_t storage_words_   = 0;
  std::array<std::uint64_t, 4> candidate_bitmap_{};

  [[nodiscard]] std::optional<fixed_ascii_suffix> fixed_ascii_suffix_plan() const;

  [[nodiscard]] std::optional<string_operation> string_operation_plan() const;

  [[nodiscard]] std::optional<std::string> line_tail_literal() const;

  [[nodiscard]] std::optional<std::uint32_t> word_run_minimum() const;

  [[nodiscard]] static std::string encode_utf8_literal(std::u32string_view codepoints);

  [[nodiscard]] static std::optional<std::size_t> utf8_literal_pivot(utf8_literal const& literal);

  [[nodiscard]] std::optional<utf8_literal> exact_literal() const;

  [[nodiscard]] std::optional<std::string> exact_ascii_literal() const;

  [[nodiscard]] std::optional<utf8_literal> exact_utf8_literal() const;

  [[nodiscard]] std::optional<std::uint8_t> required_ascii_prefix() const;

  [[nodiscard]] std::optional<std::string> mandatory_ascii_literal(
    std::size_t minimum_bytes = 2) const;

  [[nodiscard]] bool begins_at_input_start() const;

  [[nodiscard]] bool mandatory_is_fixed_prefix() const;

  [[nodiscard]] std::vector<std::size_t> live_capture_slots() const;

  [[nodiscard]] std::vector<std::uint32_t> whole_match_captures() const;

  [[nodiscard]] bool uses_capture_buffer() const;

  [[nodiscard]] bool is_whole_match_capture(std::uint32_t capture_index) const;

  [[nodiscard]] bool uses_unicode_word_boundaries() const;

  void prepare_start_seeker(deterministic_nfa_graph const& graph);

  void prepare_thompson();

 private:
  void select();
};

}  // namespace regex_ir::detail
