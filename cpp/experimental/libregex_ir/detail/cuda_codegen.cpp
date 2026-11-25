/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file cuda_codegen.cpp
 * @brief CUDA source emission for regex execution plans.
 *
 * Renders pattern policies, transition and Unicode tables, matcher entry points,
 * and replacement handling using the shared device runtime.
 */

#include <libregex_ir/detail/cuda_abi.hpp>
#include <libregex_ir/detail/cuda_codegen.hpp>
#include <libregex_ir/detail/execution_plan.hpp>
#include <libregex_ir/detail/unicode.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <format>
#include <iterator>
#include <limits>
#include <map>
#include <optional>
#include <ranges>
#include <stdexcept>
#include <utility>
#include <vector>

namespace regex_ir::detail {
namespace {

class source_buffer {
 public:
  template <typename... Arguments>
  void emit(std::format_string<Arguments...> format, Arguments&&... arguments)
  {
    std::format_to(std::back_inserter(value_), format, std::forward<Arguments>(arguments)...);
    value_ += '\n';
  }

  void blank() { value_ += '\n'; }
  [[nodiscard]] std::string take() { return std::move(value_); }

 private:
  std::string value_ = "";
};

class constant_memory_budget {
 public:
  bool reserve(std::size_t bytes)
  {
    // Round each array up conservatively, including padding between namespaces.
    constexpr std::size_t alignment = 16;
    auto const aligned              = (bytes + alignment - 1) / alignment * alignment;
    if (aligned > remaining_) { return false; }
    remaining_ -= aligned;
    return true;
  }

 private:
  // CUDA provides 64 KiB; leave room for constants in the embedding wrapper.
  static constexpr std::size_t capacity = 0x10000 - 0x1000;
  std::size_t remaining_                = capacity;
};

void require_identifier(std::string_view value, std::string_view field)
{
  auto first_is_valid = [](std::uint8_t character) {
    return std::isalpha(character) != 0 || character == '_';
  };
  auto rest_is_valid = [&](std::uint8_t character) {
    return first_is_valid(character) || std::isdigit(character) != 0;
  };
  if (value.empty() || !first_is_valid(static_cast<std::uint8_t>(value.front())) ||
      !std::ranges::all_of(value.begin() + 1, value.end(), [&](char character) {
        return rest_is_valid(static_cast<std::uint8_t>(character));
      })) {
    throw std::invalid_argument(std::format("{} must be a valid source identifier", field));
  }
}

// Emit symbolic enum constants; their numeric ordinals do not form the fragment ABI.
std::string executor_name(executor_kind kind)
{
  switch (kind) {
    case executor_kind::ITERATIVE_THOMPSON: return "d_regex_ir::executor_kind::ITERATIVE_THOMPSON";
    case executor_kind::STRING_OPERATIONS: return "d_regex_ir::executor_kind::STRING_OPERATIONS";
    case executor_kind::WORD_RUN: return "d_regex_ir::executor_kind::WORD_RUN";
    case executor_kind::SINGLE_BYTE_LITERAL:
      return "d_regex_ir::executor_kind::SINGLE_BYTE_LITERAL";
    case executor_kind::PACKED_ASCII_LITERAL:
      return "d_regex_ir::executor_kind::PACKED_ASCII_LITERAL";
    case executor_kind::PACKED_UTF8_LITERAL:
      return "d_regex_ir::executor_kind::PACKED_UTF8_LITERAL";
    case executor_kind::UTF8_KMP_LITERAL: return "d_regex_ir::executor_kind::UTF8_KMP_LITERAL";
    case executor_kind::GLUSHKOV: return "d_regex_ir::executor_kind::GLUSHKOV";
    case executor_kind::STREAMING_PRIORITIZED_GLUSHKOV:
      return "d_regex_ir::executor_kind::STREAMING_PRIORITIZED_GLUSHKOV";
    case executor_kind::DETERMINISTIC: return "d_regex_ir::executor_kind::DETERMINISTIC";
    case executor_kind::ASSERTION_AWARE_DETERMINISTIC:
      return "d_regex_ir::executor_kind::ASSERTION_AWARE_DETERMINISTIC";
    case executor_kind::PRIORITIZED_DETERMINISTIC:
      return "d_regex_ir::executor_kind::PRIORITIZED_DETERMINISTIC";
    case executor_kind::TAGGED_PRIORITIZED_DETERMINISTIC:
      return "d_regex_ir::executor_kind::TAGGED_PRIORITIZED_DETERMINISTIC";
    case executor_kind::TAGGED_TABLE_DETERMINISTIC:
      return "d_regex_ir::executor_kind::TAGGED_TABLE_DETERMINISTIC";
    case executor_kind::CAPTURE_COMPOSITION:
      return "d_regex_ir::executor_kind::CAPTURE_COMPOSITION";
    case executor_kind::TAGGED_LOOKAHEAD_DETERMINISTIC:
      return "d_regex_ir::executor_kind::TAGGED_LOOKAHEAD_DETERMINISTIC";
    case executor_kind::BOOLEAN_ALTERNATION:
      return "d_regex_ir::executor_kind::BOOLEAN_ALTERNATION";
    case executor_kind::POSITION_ORACLE: return "d_regex_ir::executor_kind::POSITION_ORACLE";
    case executor_kind::EPSILON_FREE_NFA: return "d_regex_ir::executor_kind::EPSILON_FREE_NFA";
    case executor_kind::CONTEXT_DERIVATIVE: return "d_regex_ir::executor_kind::CONTEXT_DERIVATIVE";
    case executor_kind::POINTED: return "d_regex_ir::executor_kind::POINTED";
  }
  throw std::invalid_argument("invalid executor kind");
}

std::string assertion_name(assertion_kind kind)
{
  switch (kind) {
    case assertion_kind::BEGIN_INPUT: return "d_regex_ir::assertion_kind::BEGIN_INPUT";
    case assertion_kind::END_INPUT: return "d_regex_ir::assertion_kind::END_INPUT";
    case assertion_kind::SCOPED_WORD_BOUNDARY:
    case assertion_kind::WORD_BOUNDARY: return "d_regex_ir::assertion_kind::WORD_BOUNDARY";
    case assertion_kind::SCOPED_NOT_WORD_BOUNDARY:
    case assertion_kind::NOT_WORD_BOUNDARY: return "d_regex_ir::assertion_kind::NOT_WORD_BOUNDARY";
    case assertion_kind::SCOPED_BEGIN_LINE:
    case assertion_kind::BEGIN_LINE: return "d_regex_ir::assertion_kind::BEGIN_LINE";
    case assertion_kind::SCOPED_END_LINE:
    case assertion_kind::END_LINE: return "d_regex_ir::assertion_kind::END_LINE";
    case assertion_kind::LOOKAROUND: break;
  }
  throw std::invalid_argument("invalid assertion kind");
}

std::string_view assertion_policy(assertion_kind kind)
{
  if (kind == assertion_kind::SCOPED_BEGIN_LINE || kind == assertion_kind::SCOPED_END_LINE) {
    return "assertion_context<pattern, true, false>";
  }
  if (kind == assertion_kind::SCOPED_WORD_BOUNDARY ||
      kind == assertion_kind::SCOPED_NOT_WORD_BOUNDARY) {
    return "assertion_context<pattern, false, true>";
  }
  return "pattern";
}

class cuda_source_emitter {
 public:
  cuda_source_emitter(execution_plan const& plan,
                      cuda_codegen_options options,
                      constant_memory_budget& constants,
                      bool shared_words,
                      bool internal_entry)
    : plan_(plan),
      options_(std::move(options)),
      constants_(constants),
      shared_words_(shared_words),
      internal_entry_(internal_entry)
  {
  }

  compile_result render()
  {
    require_identifier(options_.symbol, "symbol");
    if (!plan_.tagged_rejection_reason_.empty()) {
      output_.emit("// Capture specialization fallback: {}", plan_.tagged_rejection_reason_);
    }
    output_.emit("namespace {{ using namespace d_regex_ir;");
    if (!shared_words_ && !plan_.lookarounds_.empty()) {
      auto needs_words = [&](auto&& self, execution_plan const& plan) -> bool {
        if (plan.uses_unicode_word_boundaries()) { return true; }
        return std::ranges::any_of(plan.lookarounds_,
                                   [&](auto& nested) { return self(self, nested); });
      };
      if (needs_words(needs_words, plan_)) {
        shared_words_ = true;
        emit_word_tables();
        output_.emit("struct words {{");
        emit_word_definition();
        output_.emit("}};");
      }
    }
    for (std::size_t index = 0; index < plan_.lookarounds_.size(); ++index) {
      output_.emit(
        R"CUDA(
namespace lookaround_{} {{
{}
}})CUDA",
        index,
        cuda_source_emitter(plan_.lookarounds_[index], options_, constants_, shared_words_, false)
          .render()
          .cuda_source);
    }
    globals();
    if (plan_.tagged_dfa_ && plan_.tagged_dfa_->table_dispatch) {
      emit_tagged_table(*plan_.tagged_dfa_, true);
    }
    output_.emit(R"CUDA(
struct pattern : policy {{)CUDA");
    constant("executor", executor_name(plan_.executor_));
    if (plan_.ir_.reverse) { constant("reverse", true); }
    auto const find_start_only = plan_.ir_.selected_operation == operation_kind::FIND &&
                                 !plan_.ir_.options.find_match_end_observable;
    if (find_start_only) { constant("find_start_only", true); }
    if (plan_.capture_slots_.empty() &&
        (plan_.ir_.assertion_program || find_start_only ||
         (!plan_.lookarounds_.empty() && plan_.ir_.control.result == result_shape::BOOLEAN))) {
      constant("accept_first", true);
    }
    constant("bytes", plan_.ir_.options.characters == character_mode::BYTES);
    constant("ascii_word_classes", plan_.ir_.options.ascii_classes);
    constant("multiline", plan_.ir_.options.multiline);
    constant("extended_newline", plan_.ir_.options.extended_newline);
    constant("scan_input", plan_.ir_.control.scan_input && !plan_.begins_at_input_start());
    constant("require_end", plan_.ir_.control.require_end);
    bool positive_unicode_predicate = false;
    bool unicode_predicate          = false;
    for (auto& block : plan_.ir_.blocks) {
      for (auto& instruction : block.instructions) {
        auto* character_match = std::get_if<match_character>(&instruction);
        if (character_match != nullptr) {
          auto unicode_range =
            std::ranges::any_of(character_match->predicate.ranges,
                                [](codepoint_range range) { return range.last > 127; });
          unicode_predicate |= character_match->predicate.negated || unicode_range;
          positive_unicode_predicate |=
            !character_match->predicate.negated && unicode_range &&
            character_match->predicate.recognized != predicate_class::ANY;
        }
      }
    }
    constant("fused_unicode_decode", unicode_predicate);
    constant("aligned_prefix_seek",
             plan_.ir_.control.result != result_shape::MATCH_COUNT || !positive_unicode_predicate);
    constant("capture_slots", (plan_.ir_.capture_count + 1) * 2);
    constant("live_captures", plan_.capture_slots_.size());
    constant("external_workspace", plan_.workspace_bytes_ != 0);
    constant("prefix",
             plan_.prefix_seek_byte_ ? static_cast<std::int32_t>(*plan_.prefix_seek_byte_) : -1);
    constant("repeated_builtin", plan_.repeated_builtin_.has_value());
    if (plan_.repeated_builtin_) {
      output_.emit(
        "__device__ static bool test_repeated_builtin(u32 code_point, char const* flags);");
    }
    emit_word();
    emit_captures();
    if (literal_) { emit_literal(*literal_); }
    if (plan_.string_operations_ || plan_.fixed_ascii_suffix_ || plan_.line_tail_literal_) {
      emit_string();
    }
    if (plan_.word_run_minimum_) { constant("minimum", *plan_.word_run_minimum_); }
    if (plan_.glushkov_) { emit_glushkov(*plan_.glushkov_); }
    if (plan_.wide_glushkov_) { emit_wide_glushkov(*plan_.wide_glushkov_); }
    if (plan_.pointed_) { emit_pointed(*plan_.pointed_); }
    if (plan_.boolean_nfa_) {
      auto const& machine = *plan_.boolean_nfa_;
      constant("accepts_any_first", false);
      emit_classifier(machine.alphabet);
      output_.emit(R"CUDA(
static constexpr u64 accept_mask = {}ULL;
__device__ __forceinline__ static u64 nfa_transition(u32 state, u32 cls) {{
  return boolean_nfa_edges[transition_offset<{}>(state, cls)];
}})CUDA",
                   machine.accept_mask,
                   machine.alphabet.class_count);
    }
    if (plan_.deterministic_) { emit_dfa(*plan_.deterministic_); }
    if (plan_.thompson_) { emit_thompson(*plan_.thompson_); }
    if (plan_.position_oracle_) { emit_position_oracle(); }
    if (plan_.thompson_ || plan_.mandatory_ascii_literal_) { emit_mandatory_filter(); }
    if (plan_.tagged_dfa_) {
      if (plan_.tagged_dfa_->table_dispatch) {
        emit_tagged_table(*plan_.tagged_dfa_);
      } else {
        emit_tagged_dfa(*plan_.tagged_dfa_);
      }
    }
    if (!plan_.ir_.assertion_program) { emit_replacement(); }
    output_.emit(R"CUDA(}};
}} // namespace)CUDA");
    if (!plan_.ir_.assertion_program) { emit_entry(); }
    auto states = plan_.pointed_       ? static_cast<std::uint32_t>(plan_.pointed_->updates.size())
                  : plan_.boolean_nfa_ ? static_cast<std::uint32_t>(plan_.boolean_nfa_->states)
                  : plan_.tagged_dfa_  ? static_cast<std::uint32_t>(plan_.tagged_dfa_->states)
                  : plan_.thompson_    ? static_cast<std::uint32_t>(plan_.thompson_->nodes.size())
                  : plan_.deterministic_ ? plan_.deterministic_->state_count
                  : plan_.wide_glushkov_
                    ? static_cast<std::uint32_t>(plan_.wide_glushkov_->positions)
                  : plan_.glushkov_ ? plan_.glushkov_->position_count
                                    : 0;
    std::uint32_t const classes = plan_.pointed_         ? plan_.pointed_->alphabet.class_count
                                  : plan_.boolean_nfa_   ? plan_.boolean_nfa_->alphabet.class_count
                                  : plan_.tagged_dfa_    ? plan_.tagged_dfa_->alphabet.class_count
                                  : plan_.deterministic_ ? plan_.deterministic_->class_count
                                  : plan_.wide_glushkov_
                                    ? plan_.wide_glushkov_->alphabet.class_count
                                  : plan_.glushkov_ ? plan_.glushkov_->alphabet.class_count
                                                    : 0;
    return {output_.take(),
            plan_.ir_.capture_count,
            plan_.executor_,
            states,
            classes,
            plan_.exact_ascii_literal_metadata_,
            plan_.exact_literal_bytes_,
            plan_.repeated_builtin_,
            plan_.workspace_bytes_};
  }

 private:
  std::string entry_signature(matcher_abi abi, std::string_view symbol) const
  {
    return matcher_signature(abi, symbol, !internal_entry_);
  }

  template <typename Value>
  void constant(std::string_view name, Value value)
  {
    output_.emit("static constexpr auto {} = {};", name, value);
  }

  template <typename Range>
  void array(std::string_view name, std::string_view type, Range const& values, bool small = true)
  {
    auto const width = type == "u8" ? 1U : type == "u16" ? 2U : type == "u32" ? 4U : 8U;
    auto const bytes = std::ranges::max(std::size(values), std::size_t{1}) * width;
    auto const in_constant_memory = small && constants_.reserve(bytes);
    output_.emit(R"CUDA(
__device__ {} {} const {}[] = {{)CUDA",
                 in_constant_memory ? "__constant__" : "",
                 type,
                 name);
    if (std::empty(values)) { output_.emit("0,"); }
    for (auto value : values) {
      output_.emit("{}{},", static_cast<std::uint64_t>(value), type == "u64" ? "ULL" : "");
    }
    output_.emit("}};");
  }

  std::string predicate(character_predicate const& predicate_value,
                        std::string_view code_point = "code_point")
  {
    if (predicate_value.recognized == predicate_class::ANY) {
      return predicate_value.matches_newline
               ? "true"
               : std::format("!newline<{}>({})", predicate_value.extended_newline, code_point);
    }
    std::string result = "false";
    for (auto& range : predicate_value.ranges) {
      auto first = static_cast<std::uint32_t>(range.first);
      auto last  = static_cast<std::uint32_t>(range.last);
      result += first == last
                  ? std::format(" || {} == {}U", code_point, first)
                  : std::format(" || ({} - {}U <= {}U)", code_point, first, last - first);
    }
    return std::format("{}({})", predicate_value.negated ? "!" : "", result);
  }

  void globals()
  {
    if (plan_.position_oracle_) {
      auto const& modules = plan_.position_oracle_->modules;
      for (std::size_t id = 0; id < modules.size(); ++id) {
        auto const& nodes = modules[id].graph.nodes;
        std::vector<std::uint64_t> forward(nodes.size()), reverse(nodes.size());
        for (std::size_t state = 0; state < nodes.size(); ++state) {
          for (auto target : nodes[state].targets) {
            forward[state] |= std::uint64_t{1} << target;
            reverse[target] |= std::uint64_t{1} << state;
          }
        }
        array(std::format("oracle_forward_{}", id), "u64", forward);
        array(std::format("oracle_reverse_{}", id), "u64", reverse);
      }
    }
    literal_ = plan_.ascii_literal_;
    if (plan_.utf8_literal_) {
      literal_ = execution_plan::encode_utf8_literal(plan_.utf8_literal_->codepoints);
    }
    if (plan_.string_operations_) { literal_ = plan_.string_operations_->literal; }
    if (plan_.line_tail_literal_) { literal_ = *plan_.line_tail_literal_; }
    if (literal_) {
      std::vector<std::uint8_t> bytes(literal_->begin(), literal_->end());
      array("literal_bytes", "u8", bytes, bytes.size() <= 32768);
      if (plan_.utf8_literal_) {
        std::vector<std::uint32_t> failure(bytes.size());
        std::size_t length = 0;
        for (std::size_t index = 1; index < bytes.size(); ++index) {
          while (length && bytes[index] != bytes[length]) {
            length = failure[length - 1];
          }
          if (bytes[index] == bytes[length]) { ++length; }
          failure[index] = length;
        }
        array("literal_failure", "u32", failure, failure.size() * 4 <= 32768);
      }
    }
    if (plan_.boolean_nfa_) { array("boolean_nfa_edges", "u64", plan_.boolean_nfa_->transitions); }
    if (plan_.wide_glushkov_) { array("wide_reach", "u64", plan_.wide_glushkov_->reach); }
    if (plan_.position_oracle_ && plan_.position_oracle_->root_derivative) {
      array("context_transitions", "u16", plan_.position_oracle_->root_derivative->transitions);
      array("context_accepts", "u8", plan_.position_oracle_->root_derivative->accepts);
    }
    if (plan_.pointed_) { array("pointed_masks", "u64", plan_.pointed_->predicate_masks); }
    auto* machine = plan_.position_oracle_ && plan_.position_oracle_->root_derivative
                      ? &plan_.position_oracle_->root_derivative->alphabet
                    : plan_.pointed_       ? &plan_.pointed_->alphabet
                    : plan_.boolean_nfa_   ? &plan_.boolean_nfa_->alphabet
                    : plan_.tagged_dfa_    ? &plan_.tagged_dfa_->alphabet
                    : plan_.wide_glushkov_ ? &plan_.wide_glushkov_->alphabet
                    : plan_.glushkov_      ? &plan_.glushkov_->alphabet
                    : plan_.deterministic_ ? &*plan_.deterministic_
                                           : nullptr;
    if (machine) {
      array("byte_classes", "u16", machine->byte_classes);
      std::vector<std::uint32_t> ends;
      std::vector<std::uint32_t> classes;
      for (auto interval : machine->unicode_intervals) {
        ends.push_back(interval.last);
        classes.push_back(interval.class_id);
      }
      if (ends.size() > 8) {
        array("unicode_ends", "u32", ends, false);
        array("unicode_classes", "u32", classes, false);
      }
    }
    if (plan_.deterministic_) {
      auto& machine = *plan_.deterministic_;
      array("transitions", "u16", machine.transitions, machine.transition_address_space == 4);
      if (machine.assertion_aware) { array("boundary_accepts", "u8", machine.boundary_accepts); }
    }
    if (plan_.glushkov_ && plan_.glushkov_->reach_masks.size() > 8) {
      array("reach_masks", "u64", plan_.glushkov_->reach_masks);
    }
    auto unicode_word = plan_.uses_unicode_word_boundaries() ||
                        (plan_.word_run_minimum_ && !plan_.ir_.options.ascii_classes);
    if (unicode_word && !shared_words_) { emit_word_tables(); }
    for (std::size_t index = 0;
         !plan_.ir_.assertion_program && index < plan_.ir_.replacement.size();
         ++index) {
      auto& token = plan_.ir_.replacement[index];
      if (token.type == replacement_token::kind::LITERAL && !token.literal.empty()) {
        std::vector<std::uint8_t> bytes(token.literal.begin(), token.literal.end());
        array(std::format("replacement_{}", index), "u8", bytes, bytes.size() <= 32768);
      }
    }
  }

  void emit_word_tables()
  {
    std::vector<std::uint32_t> firsts;
    std::vector<std::uint32_t> ends;
    for (auto& range : unicode_word_ranges) {
      firsts.push_back(range.first);
      ends.push_back(range.last);
    }
    array("word_firsts", "u32", firsts);
    array("word_ends", "u32", ends);
  }

  void emit_word()
  {
    if (!(plan_.uses_unicode_word_boundaries() ||
          (plan_.word_run_minimum_ && !plan_.ir_.options.ascii_classes))) {
      return;
    }
    auto const name = plan_.ir_.options.ascii_classes ? "unicode_word" : "is_word";
    if (shared_words_) {
      output_.emit(R"CUDA(
__device__ __forceinline__ static bool {}(u32 code_point) {{
  return words::is_word(code_point);
}})CUDA",
                   name);
      return;
    }
    emit_word_definition(name);
  }

  void emit_word_definition(std::string_view name = "is_word")
  {
    output_.emit(R"CUDA(
__device__ __forceinline__ static bool {}(u32 code_point) {{
return d_regex_ir::unicode_word<{}>(code_point, word_firsts, word_ends);
}})CUDA",
                 name,
                 std::size(unicode_word_ranges));
  }

  void emit_captures()
  {
    auto indices = [](auto const& values) {
      std::string result;
      for (auto value : values) {
        if (!result.empty()) { result += ", "; }
        result += std::to_string(value);
      }
      return result;
    };

    auto const& slots = plan_.capture_slots_;
    auto const first  = slots.empty() ? 0U : slots.front();
    auto const consecutive =
      std::ranges::all_of(std::views::iota(std::size_t{0}, slots.size()),
                          [&](auto index) { return slots[index] == first + index; });

    output_.emit(R"CUDA(
__device__ __forceinline__ static u32 capture_slot(u32 index) {{)CUDA");
    if (consecutive) {
      output_.emit("return capture_slot_range<{}, {}>(index);", first, slots.size());
    } else {
      output_.emit("switch (index) {{");
      for (std::size_t index = 0; index < slots.size(); ++index) {
        output_.emit("case {}: return {};", index, slots[index]);
      }
      output_.emit("default: return 0; }}");
    }
    output_.emit(R"CUDA(}}
__device__ __forceinline__ static void whole_captures(i64* spans, i64 begin, i64 end) {{
  whole_match_captures<{}>(spans, begin, end);
}})CUDA",
                 indices(plan_.whole_match_captures_));
  }

  void emit_literal(std::string_view literal)
  {
    constant("literal_size", literal.size());
    auto short_boolean = !plan_.utf8_literal_ &&
                         plan_.ir_.control.result == result_shape::BOOLEAN && literal.size() < 8;
    auto pivot = short_boolean || literal.size() == 1 ? 0
                 : plan_.utf8_literal_ && !plan_.utf8_literal_pivot_
                   ? -1
                   : static_cast<std::int32_t>(literal_anchor(literal));
    constant("pivot", pivot);
    constant("vector_seek", !short_boolean);
    constexpr auto packed_bytes = sizeof(std::uint64_t);
    auto const seek_threshold   = plan_.utf8_literal_              ? std::size_t{0}
                                  : literal.size() >= packed_bytes ? literal.size() + packed_bytes
                                  : literal.size() == 2            ? std::size_t{129}
                                                                   : std::size_t{64};
    constant("seek_threshold", seek_threshold);
    output_.emit(
      R"CUDA(
__device__ __forceinline__ static bool literal_guard(input input_value, i64 pos) {{)CUDA");
    if (plan_.utf8_literal_pivot_) {
      auto offset =
        std::ranges::min(*plan_.utf8_literal_pivot_, literal.size() - sizeof(std::uint64_t));
      std::uint64_t value = 0;
      for (std::uint32_t index = 0; index < 8; ++index) {
        value |= std::uint64_t(static_cast<std::uint8_t>(literal[offset + index])) << (8 * index);
      }
      output_.emit("return packed_equal<u64, {}, {}ULL>(input_value, pos); }}", offset, value);
    } else if (pivot > 0) {
      output_.emit("return input_value.byte(pos + {}) == {}; }}",
                   pivot - 1,
                   static_cast<std::uint8_t>(literal[pivot - 1]));
    } else {
      output_.emit("return true; }}");
    }
    constant("kmp", plan_.utf8_literal_.has_value());
    constant("hybrid",
             plan_.utf8_literal_ && plan_.ir_.control.result != result_shape::BOOLEAN &&
               plan_.ir_.control.result != result_shape::MATCH_COUNT);
    output_.emit(
      R"CUDA(
__device__ __forceinline__ static u32 literal_byte(u32 index) {{ return literal_bytes[index]; }})CUDA");
    if (plan_.utf8_literal_) {
      output_.emit(
        R"CUDA(
__device__ __forceinline__ static u32 failure(u32 index) {{ return literal_failure[index]; }})CUDA");
    }
    output_.emit(R"CUDA(
__device__ __forceinline__ static bool literal_at(input input_value, i64 pos) {{)CUDA");
    std::string comparisons;
    for (std::size_t offset = 0; offset < literal.size();) {
      auto remaining      = literal.size() - offset;
      auto chunk          = remaining >= 8 ? 8 : remaining >= 4 ? 4U : remaining >= 2 ? 2U : 1U;
      std::uint64_t value = 0;
      for (std::uint32_t index = 0; index < chunk; ++index) {
        value |= static_cast<std::uint64_t>(static_cast<std::uint8_t>(literal[offset + index]))
                 << (8 * index);
      }
      // All chunks are row-bounded. String operations compare them eagerly so independent
      // loads can issue together; scanning literals retain their selective comparisons.
      comparisons += std::format(", packed_chunk<u{}, {}, {}ULL>", chunk * 8, offset, value);
      offset += chunk;
    }
    output_.emit(R"CUDA(return {};
}}

__device__ __forceinline__ static bool literal_candidate_at(input input_value, i64 pos) {{)CUDA",
                 std::format("bounded_literal<literal_size, {}{}>(input_value, pos)",
                             plan_.string_operations_.has_value() && literal.size() <= 16,
                             comparisons));
    if (!plan_.utf8_literal_ && literal.size() == 2 && pivot == 1) {
      output_.emit("return true; }}");
    } else {
      output_.emit("return literal_at(input_value, pos); }}");
    }
  }

  void emit_string()
  {
    if (plan_.line_tail_literal_) {
      output_.emit(R"CUDA(
__device__ __forceinline__ static bool string_find(input input_value,
                                                   i64 search,
                                                   i64& begin,
                                                   i64& end)
{{
  return line_tail_find<pattern>(input_value, search, begin, end);
}}

__device__ __forceinline__ static bool string_boolean(input input_value)
{{
  i64 begin, end;
  return string_find(input_value, 0, begin, end);
}})CUDA");
      return;
    }
    std::string_view kind;
    if (plan_.string_operations_) {
      switch (plan_.string_operations_->kind) {
        case execution_plan::string_operation_kind::BEGINS_WITH:
          kind = "string_operation_kind::BEGINS_WITH";
          break;
        case execution_plan::string_operation_kind::ENDS_WITH:
          kind = "string_operation_kind::ENDS_WITH";
          break;
        case execution_plan::string_operation_kind::ENDS_LINE:
          kind = "string_operation_kind::ENDS_LINE";
          break;
        case execution_plan::string_operation_kind::EQUALS:
          kind = "string_operation_kind::EQUALS";
          break;
        case execution_plan::string_operation_kind::EQUALS_LINE:
          kind = "string_operation_kind::EQUALS_LINE";
          break;
      }
    } else {
      auto& suffix = *plan_.fixed_ascii_suffix_;
      kind         = suffix.begins     ? suffix.line_end ? "string_operation_kind::EQUALS_LINE"
                                                         : "string_operation_kind::EQUALS"
                     : suffix.line_end ? "string_operation_kind::ENDS_LINE"
                                       : "string_operation_kind::ENDS_WITH";
      constant("literal_size", suffix.predicates.size());
      output_.emit(R"CUDA(
__device__ __forceinline__ static bool literal_at(input input_value, i64 pos) {{
if (pos < 0 || pos > input_value.size || input_value.size - pos < {}) return false;)CUDA",
                   suffix.predicates.size());
      // Folded first classes use eager verification; other classes retain
      // the selective byte guard before the branchless remainder.
      bool case_folded_first = false;
      for (char32_t uppercase = U'A'; uppercase <= U'Z'; ++uppercase) {
        case_folded_first |= suffix.predicates.front().matches(uppercase) &&
                             suffix.predicates.front().matches(uppercase + 32);
      }
      if (!case_folded_first) {
        output_.emit("if (!{}) return false;",
                     predicate(suffix.predicates.front(), "input_value.byte(pos)"));
      }
      output_.emit("bool matched = true;");
      for (std::size_t index = case_folded_first ? 0 : 1; index < suffix.predicates.size();
           ++index) {
        output_.emit(
          "matched &= {};",
          predicate(suffix.predicates[index], std::format("input_value.byte(pos + {})", index)));
      }
      output_.emit("return matched; }}");
    }
    output_.emit(
      R"CUDA(
__device__ __forceinline__ static bool string_boolean(input input_value)
{{
  return d_regex_ir::string_boolean<pattern, {}>(input_value);
}})CUDA",
      kind);
  }

  void emit_pointed(pointed_machine const& machine)
  {
    constant("accepts_any_first", false);
    emit_classifier(machine.alphabet);
    output_.emit(R"CUDA(
__device__ __forceinline__ static u64 pointed_predicates(u32 cls) {{
  return pointed_masks[cls];
}}
__device__ __forceinline__ static u64 pointed_step(u64 marks, u64 predicates, bool seed, bool& matched) {{)CUDA");
    for (std::size_t index = 0; index < machine.gates.size(); ++index) {
      auto const& gate = machine.gates[index];
      std::string expression;
      switch (gate.kind) {
        case pointed_gate_kind::ZERO: expression = "false"; break;
        case pointed_gate_kind::ONE: expression = "true"; break;
        case pointed_gate_kind::SEED: expression = "seed"; break;
        case pointed_gate_kind::OLD:
          expression = std::format("((marks >> {}) & 1) != 0", gate.left);
          break;
        case pointed_gate_kind::PREDICATE:
          expression = std::format("((predicates >> {}) & 1) != 0", gate.left);
          break;
        case pointed_gate_kind::AND:
          expression = std::format("v{} && v{}", gate.left, gate.right);
          break;
        case pointed_gate_kind::OR:
          expression = std::format("v{} || v{}", gate.left, gate.right);
          break;
      }
      output_.emit("bool v{} = {};", index, expression);
    }
    output_.emit("u64 next = 0;");
    for (std::size_t bit = 0; bit < machine.updates.size(); ++bit) {
      output_.emit("next |= static_cast<u64>(v{}) << {};", machine.updates[bit], bit);
    }
    output_.emit(R"CUDA(
matched = v{};
return next;
}}
__device__ __forceinline__ static bool pointed_boolean(input text) {{
  return d_regex_ir::pointed_boolean<pattern, {}>(text);
}})CUDA",
                 machine.accept,
                 machine.nullable);
  }

  void emit_classifier(deterministic_machine const& machine)
  {
    std::vector<std::size_t> frequency(machine.class_count);
    for (auto cls : machine.byte_classes) {
      ++frequency[cls];
    }
    auto default_class = std::ranges::max_element(frequency) - frequency.begin();
    std::vector<deterministic_interval> intervals;
    for (std::uint32_t byte = 0; byte < 256;) {
      auto cls = machine.byte_classes[byte];
      if (cls == default_class) {
        ++byte;
        continue;
      }
      auto first = byte;
      while (byte + 1 < 256 && machine.byte_classes[byte + 1] == cls) {
        ++byte;
      }
      intervals.push_back({first, byte++, cls});
    }
    output_.emit(
      R"CUDA(
__device__ __forceinline__ static u32 classify(u32 code_point) {{
if (code_point < 256) {{)CUDA");
    if (!intervals.empty() && intervals.size() <= 2) {
      std::string ranges;
      for (auto interval : intervals) {
        ranges += std::format(
          ", class_interval<{}, {}, {}>", interval.first, interval.last, interval.class_id);
      }
      output_.emit("return interval_classes<{}, false{}>(code_point);", default_class, ranges);
    } else {
      output_.emit("return byte_classes[code_point];");
    }
    output_.emit("}}");
    if (machine.unicode_intervals.empty()) {
      output_.emit("return 0;");
    } else if (machine.unicode_intervals.size() <= 8) {
      std::string ranges;
      for (std::size_t reverse = machine.unicode_intervals.size() - 1; reverse > 0; --reverse) {
        auto interval = machine.unicode_intervals[reverse - 1];
        ranges += std::format(", class_interval<0, {}, {}>", interval.last, interval.class_id);
      }
      output_.emit("return interval_classes<{}, true{}>(code_point);",
                   machine.unicode_intervals.back().class_id,
                   ranges);
    } else {
      output_.emit(
        R"CUDA(return unicode_class<{}>(code_point, unicode_ends, unicode_classes);)CUDA",
        machine.unicode_intervals.size());
    }
    output_.emit("}}");
  }

  void emit_dfa(deterministic_machine const& machine)
  {
    constexpr auto transition_accept_mask = 0x8000U;
    auto accepts_any_first                = machine.class_count != 0 && !machine.assertion_aware &&
                             !plan_.ir_.control.require_end &&
                             !machine.accept_assertion.has_value();
    if (accepts_any_first) {
      auto initial = machine.initial_state & machine.state_mask;
      for (std::uint32_t character_class = 0; character_class < machine.class_count;
           ++character_class) {
        accepts_any_first &= (machine.transitions[initial * machine.class_count + character_class] &
                              transition_accept_mask) != 0;
      }
    }
    constant("accepts_any_first", accepts_any_first);
    emit_classifier(machine);
    constant("class_count", machine.class_count);
    constant("initial_state", machine.initial_state);
    constant("state_mask", machine.state_mask);
    constant("dead_state", machine.dead_state);
    constant("restart_state", machine.restart_state);
    constant("restart_cover_mask", machine.restart_cover_mask);
    constant("restart_cover_all", machine.restart_cover_all);
    constant("assertion_aware", machine.assertion_aware);
    constant("assertion_mask", machine.assertion_mask);
    constant("boundary_classes",
             machine.boundary_class_count == 0 ? 1 : machine.boundary_class_count);
    constant("tagged", plan_.executor_ == executor_kind::TAGGED_PRIORITIZED_DETERMINISTIC);
    std::int32_t filter_prefix = -1;
    if (machine.start_byte_filter && machine.start_byte_bitmap[2] == 0 &&
        machine.start_byte_bitmap[3] == 0 &&
        std::popcount(machine.start_byte_bitmap[0]) + std::popcount(machine.start_byte_bitmap[1]) ==
          1) {
      filter_prefix = machine.start_byte_bitmap[0] != 0
                        ? std::countr_zero(machine.start_byte_bitmap[0])
                        : 64 + std::countr_zero(machine.start_byte_bitmap[1]);
    }
    // A sparse ASCII bitmap alone does not exclude Unicode alternatives.
    if (filter_prefix >= 0 && plan_.ir_.options.characters != character_mode::BYTES) {
      auto boundary_count = machine.boundary_class_count == 0 ? 1U : machine.boundary_class_count;
      for (auto interval : machine.unicode_intervals) {
        if (interval.last < 256) { continue; }
        for (std::uint32_t context = 0; context < boundary_count; ++context) {
          auto index = ((machine.initial_state & machine.state_mask) * boundary_count + context) *
                         machine.class_count +
                       interval.class_id;
          auto transition = machine.transitions[index];
          if ((transition & machine.state_mask) != machine.dead_state ||
              (transition & transition_accept_mask) != 0) {
            filter_prefix = -1;
          }
        }
      }
    }
    // Initial and dead states must be equivalent in every assertion context.
    // Other characters must return to that equivalence class without accepting.
    auto boolean_seek_byte =
      plan_.prefix_seek_byte_ ? static_cast<std::int32_t>(*plan_.prefix_seek_byte_) : filter_prefix;
    bool boolean_prefix_skip =
      machine.assertion_aware && boolean_seek_byte >= 0 && boolean_seek_byte < 128;
    if (boolean_prefix_skip) {
      auto boundary_count = machine.boundary_class_count == 0 ? 1U : machine.boundary_class_count;
      auto initial        = machine.initial_state & machine.state_mask;
      boolean_prefix_skip &= machine.dead_state < machine.boundary_accepts.size() / boundary_count;
      for (std::uint32_t context = 0; context < boundary_count && boolean_prefix_skip; ++context) {
        boolean_prefix_skip &=
          machine.boundary_accepts[initial * boundary_count + context] == 0 &&
          machine.boundary_accepts[machine.dead_state * boundary_count + context] == 0;
        for (std::uint32_t character_class = 0; character_class < machine.class_count;
             ++character_class) {
          boolean_prefix_skip &=
            machine.transitions[(initial * boundary_count + context) * machine.class_count +
                                character_class] ==
            machine
              .transitions[(machine.dead_state * boundary_count + context) * machine.class_count +
                           character_class];
        }
        for (std::uint32_t code_point = 0; code_point < 256; ++code_point) {
          if (code_point == static_cast<std::uint32_t>(boolean_seek_byte)) { continue; }
          auto transition =
            machine.transitions[(initial * boundary_count + context) * machine.class_count +
                                machine.byte_classes[code_point]];
          boolean_prefix_skip &= ((transition & machine.state_mask) == initial ||
                                  (transition & machine.state_mask) == machine.dead_state) &&
                                 (transition & transition_accept_mask) == 0;
        }
        for (auto interval : machine.unicode_intervals) {
          if (interval.last < 256) { continue; }
          auto transition =
            machine.transitions[(initial * boundary_count + context) * machine.class_count +
                                interval.class_id];
          boolean_prefix_skip &= ((transition & machine.state_mask) == initial ||
                                  (transition & machine.state_mask) == machine.dead_state) &&
                                 (transition & transition_accept_mask) == 0;
        }
      }
    }
    constant("boolean_prefix_skip", boolean_prefix_skip);
    constant("boolean_seek_byte", boolean_seek_byte);
    constant("start_filter_prefix", filter_prefix);
    constant("accept_assertion",
             machine.accept_assertion ? assertion_name(*machine.accept_assertion)
                                      : "d_regex_ir::assertion_kind::NONE");
    output_.emit(R"CUDA(
__device__ __forceinline__ static u32 transition_index(u32 index) {{ return transitions[index]; }}

__device__ __forceinline__ static u32 transition(u32 state, u32 cls, u32 context)
{{
  return transitions[transition_offset<class_count, boundary_classes>(state, cls, context)];
}})CUDA");
    if (machine.assertion_aware) {
      output_.emit(
        R"CUDA(
__device__ __forceinline__ static bool boundary_accept(u32 state, u32 context)
{{
  return boundary_accepts[state * boundary_classes + context] != 0;
}})CUDA");
    }
    output_.emit(R"CUDA(
__device__ __forceinline__ static bool start_byte(u32 code_point) {{)CUDA");
    if (machine.start_byte_filter) {
      output_.emit("if (code_point >= 128) return true;");
      if (machine.start_byte_range_count == 1) {
        constexpr std::uint32_t ascii_limit      = 128;
        constexpr std::uint32_t bitmap_word_bits = 64;
        std::uint32_t first                      = ascii_limit;
        std::uint32_t last                       = 0;
        for (std::uint32_t byte = 0; byte < ascii_limit; ++byte) {
          if (machine.start_byte_bitmap[byte / bitmap_word_bits] &
              (std::uint64_t{1} << (byte % bitmap_word_bits))) {
            first = std::min(first, byte);
            last  = byte;
          }
        }
        output_.emit("return code_point >= {}U && code_point <= {}U;", first, last);
      } else {
        for (std::uint32_t word = 0; word < 2; ++word) {
          output_.emit(
            "if (code_point / 64 == {}) return ({}ULL & (1ULL << (code_point % 64))) != 0;",
            word,
            machine.start_byte_bitmap[word]);
        }
        output_.emit("return true;");
      }
    } else {
      output_.emit("return true;");
    }
    output_.emit("}}");
    auto captures = [&](std::string_view name, auto& actions) {
      output_.emit(
        R"CUDA(
__device__ __forceinline__ static void {}(u32 index, i64 pos, i64* spans) {{ switch (index) {{)CUDA",
        name);
      std::map<std::vector<std::pair<std::uint32_t, bool>>, std::vector<std::size_t>> groups;
      for (std::size_t index = 0; index < actions.size(); ++index) {
        std::vector<std::pair<std::uint32_t, bool>> key;
        for (auto action : actions[index]) {
          if (std::ranges::find(plan_.capture_slots_, action.slot) != plan_.capture_slots_.end()) {
            key.emplace_back(action.slot, static_cast<bool>(action.reset_end));
          }
        }
        if (!key.empty()) { groups[key].push_back(index); }
      }
      for (auto& [actions, indices] : groups) {
        for (auto index : indices) {
          output_.emit("case {}:", index);
        }
        for (auto [slot, reset] : actions) {
          output_.emit("spans[{}] = pos;", slot);
          if (reset) { output_.emit("spans[{}] = -1;", slot + 1); }
        }
        output_.emit("break;");
      }
      output_.emit("default: break; }} }}");
    };
    if (plan_.executor_ == executor_kind::TAGGED_PRIORITIZED_DETERMINISTIC) {
      captures("capture_transition", machine.transition_capture_actions);
      captures("capture_accept", machine.accept_capture_actions);
    }
    emit_reverse_count(machine);
    emit_reverse_summary(machine);
  }

  void emit_reverse_count(deterministic_machine const& machine)
  {
    constexpr auto accept                     = 0x8000U;
    constexpr auto stop                       = 0x4000U;
    constexpr std::size_t maximum_states      = 16;
    constexpr std::size_t maximum_transitions = 256;
    if (plan_.ir_.selected_operation != operation_kind::COUNT ||
        plan_.executor_ != executor_kind::PRIORITIZED_DETERMINISTIC || machine.assertion_aware ||
        machine.accept_assertion || (machine.initial_state & accept) ||
        !plan_.ir_.control.scan_input || plan_.ir_.control.require_end ||
        machine.state_count > maximum_states || machine.transitions.size() > maximum_transitions) {
      return;
    }
    // Each state carries the count after its highest-priority successful end.
    // A later accept supersedes an earlier accept exactly as in dfa_find.
    // The search continuation is already known because this scan runs backwards.
    output_.emit(R"CUDA(
template <typename CountWord = i64>
__device__ __forceinline__ static i64 reverse_count(input text) {{
  static_assert(CountWord{{-1}} < 0);
  CountWord future[{}];
)CUDA",
                 machine.state_count);
    for (std::size_t state = 0; state < machine.state_count; ++state) {
      output_.emit("future[{}] = -1;", state);
    }
    output_.emit(R"CUDA(
  CountWord continuation = 0;
  reverse_buffered_input reader{{text}};
  for (i64 pos = text.size; pos > 0;) {{
    i64 previous;
    auto character = reader.read<bytes, fused_unicode_decode>(pos, previous);
    auto cls = classify(character.code_point);
    CountWord current[{}];
    switch (cls) {{
)CUDA",
                 machine.state_count);
    for (std::size_t cls = 0; cls < machine.class_count; ++cls) {
      output_.emit("case {}:", cls);
      for (std::size_t state = 0; state < machine.state_count; ++state) {
        auto const edge = machine.transitions[state * machine.class_count + cls];
        auto const next = edge & machine.state_mask;
        if ((edge & stop) || next == machine.dead_state) {
          output_.emit("current[{}] = -1;", state);
        } else {
          output_.emit("current[{}] = future[{}] >= 0 ? future[{}] : {};",
                       state,
                       next,
                       next,
                       (edge & accept) ? "continuation + 1" : "CountWord{-1}");
        }
      }
      output_.emit("break;");
    }
    output_.emit("default: return 0; }}");
    auto const initial = machine.initial_state & machine.state_mask;
    output_.emit("if (current[{}] >= 0) continuation = current[{}];", initial, initial);
    for (std::size_t state = 0; state < machine.state_count; ++state) {
      output_.emit("future[{}] = current[{}];", state, state);
    }
    output_.emit(R"CUDA(
    pos = previous;
  }}
  return continuation;
}})CUDA");
  }

  void emit_reverse_summary(deterministic_machine const& machine)
  {
    constexpr auto accept                     = 0x8000U;
    constexpr auto stop                       = 0x4000U;
    constexpr std::size_t maximum_states      = 16;
    constexpr std::size_t maximum_transitions = 256;
    auto const operation                      = plan_.ir_.selected_operation;
    if ((operation != operation_kind::REPLACE && operation != operation_kind::SPLIT &&
         operation != operation_kind::FIND_ALL && operation != operation_kind::EXTRACT) ||
        plan_.executor_ != executor_kind::PRIORITIZED_DETERMINISTIC || machine.assertion_aware ||
        machine.accept_assertion || (machine.initial_state & accept) ||
        !plan_.ir_.control.scan_input || plan_.ir_.control.require_end ||
        machine.state_count > maximum_states || machine.transitions.size() > maximum_transitions) {
      return;
    }
    if (operation == operation_kind::REPLACE) {
      std::size_t fixed  = 0;
      std::size_t copies = 0;
      for (auto const& token : plan_.ir_.replacement) {
        if (token.type == replacement_token::kind::LITERAL) {
          fixed += token.literal.size();
        } else if (token.capture_index == 0 || plan_.is_whole_match_capture(token.capture_index)) {
          ++copies;
        } else {
          return;
        }
      }
      constant("replacement_fixed_bytes", fixed);
      constant("replacement_match_copies", copies);
    }
    output_.emit(R"CUDA(
__device__ __forceinline__ static reverse_match_result reverse_summary(
  input text, i64 search, i64 limit, i64 rank) {{
  text.size = limit;
  reverse_match_result future[{}];
)CUDA",
                 machine.state_count);
    for (std::size_t state = 0; state < machine.state_count; ++state) {
      output_.emit("future[{}] = {{-1, 0, -1, -1}};", state);
    }
    output_.emit(R"CUDA(
  reverse_match_result continuation{{0, 0, -1, -1}};
  reverse_buffered_input reader{{text}};
  for (i64 pos = limit; pos > search;) {{
    i64 previous;
    auto character = reader.read<bytes, fused_unicode_decode>(pos, previous);
    auto cls = classify(character.code_point);
    reverse_match_result current[{}];
    switch (cls) {{
)CUDA",
                 machine.state_count);
    for (std::size_t cls = 0; cls < machine.class_count; ++cls) {
      output_.emit("case {}:", cls);
      for (std::size_t state = 0; state < machine.state_count; ++state) {
        auto const edge = machine.transitions[state * machine.class_count + cls];
        auto const next = edge & machine.state_mask;
        if ((edge & stop) || next == machine.dead_state) {
          output_.emit("current[{}] = {{-1, 0, -1, -1}};", state);
        } else {
          output_.emit(
            "if (future[{}].count >= 0) current[{}] = future[{}]; else", next, state, next);
          if (edge & accept) {
            output_.emit(R"CUDA(current[{}] = {{continuation.count + 1, pos + continuation.consumed,
              continuation.count + 1 == rank ? -1 : continuation.begin,
              continuation.count + 1 == rank ? pos : continuation.end}};)CUDA",
                         state);
          } else {
            output_.emit("current[{}] = {{-1, 0, -1, -1}};", state);
          }
        }
      }
      output_.emit("break;");
    }
    output_.emit("default: return continuation; }}");
    auto const initial = machine.initial_state & machine.state_mask;
    output_.emit(R"CUDA(
    if (current[{}].count >= 0) {{
      continuation = current[{}];
      continuation.consumed -= previous;
      if (continuation.count == rank) continuation.begin = previous;
    }}
)CUDA",
                 initial,
                 initial);
    for (std::size_t state = 0; state < machine.state_count; ++state) {
      output_.emit("future[{}] = current[{}];", state, state);
    }
    output_.emit(R"CUDA(
    pos = previous;
  }}
  return continuation;
}})CUDA");
  }

  void emit_tagged_run(tagged_dfa_machine const& machine, tagged_dfa_run const& run)
  {
    auto member = std::string{};
    for (auto cls : run.classes) {
      if (!member.empty()) { member += " || "; }
      member += std::format("cls=={}", cls);
    }
    std::vector<std::uint32_t> forbidden;
    for (std::uint32_t byte = 0; byte < 128; ++byte) {
      if (std::ranges::find(run.classes, machine.alphabet.byte_classes[byte]) ==
          run.classes.end()) {
        forbidden.push_back(byte);
      }
    }
    auto parameters = std::string{};
    for (auto cls : run.classes) {
      if (!parameters.empty()) { parameters += ", "; }
      parameters += std::to_string(cls);
    }
    parameters = std::format("character_classes<{}>", parameters);
    for (auto byte : forbidden) {
      parameters += std::format(", {}", byte);
    }
    output_.emit(R"CUDA(
if ({}) {{
  auto run = tagged_run<pattern, {}>(input_value, pos, cls, width);
  auto last = run.last;
  pos = run.pos;
  cls = run.cls;
  width = run.width;)CUDA",
                 member,
                 parameters);
    for (std::size_t i = 0; i < run.updates.size(); ++i) {
      if (run.updates[i] == -2) {
        output_.emit("r{}=last;", i);
      } else if (run.updates[i] == -1) {
        output_.emit("r{}=-1;", i);
      }
    }
    output_.emit("}}");
  }

  static std::string tagged_value(int source)
  {
    return source == -1   ? std::string{"i64{-1}"}
           : source == -2 ? std::string{"pos"}
                          : std::format("r{}", source);
  }
  void emit_tagged_moves(std::vector<int> const& sources)
  {
    // Schedule parallel copies without doubling the live register set.
    // Break each remaining cycle with a single reusable temporary.
    std::vector<std::pair<std::size_t, int>> moves;
    for (std::size_t i = 0; i < sources.size(); ++i) {
      if (sources[i] != static_cast<int>(i)) { moves.emplace_back(i, sources[i]); }
    }
    std::vector<std::string> assignments;
    bool temporary = false;
    while (!moves.empty()) {
      auto ready = std::ranges::find_if(moves, [&](auto const& move) {
        return std::ranges::none_of(
          moves, [&](auto const& other) { return other.second == static_cast<int>(move.first); });
      });
      if (ready == moves.end()) {
        auto saved = static_cast<int>(moves.front().first);
        assignments.push_back(std::format("tag_tmp=r{};", saved));
        temporary = true;
        for (auto& move : moves) {
          if (move.second == saved) { move.second = -3; }
        }
      } else {
        assignments.push_back(
          std::format("r{}={};",
                      ready->first,
                      ready->second == -3 ? std::string{"tag_tmp"} : tagged_value(ready->second)));
        moves.erase(ready);
      }
    }
    if (temporary) { output_.emit("i64 tag_tmp;"); }
    for (auto const& assignment : assignments) {
      output_.emit("{}", assignment);
    }
  }

  // Transition dispatch stays data-driven, while tag moves retain constant
  // register indices. Dynamic register arrays would spill to local memory.
  void emit_tagged_table(tagged_dfa_machine const& machine, bool globals = false)
  {
    using action = std::pair<bool, std::vector<int>>;
    std::map<action, std::size_t> ids;
    std::vector<action> actions;
    std::vector<std::uint32_t> transitions;
    for (auto const& edge : machine.edges) {
      action key{edge.target == -2, edge.sources};
      auto [it, added] = ids.emplace(key, actions.size());
      if (added) { actions.push_back(key); }
      transitions.push_back((static_cast<std::uint32_t>(edge.target + 2) << 16U) |
                            static_cast<std::uint32_t>(it->second));
    }
    if (globals) {
      array("tagged_transition", "u32", transitions);
      return;
    }
    emit_classifier(machine.alphabet);
    constant("assertion_mask", machine.alphabet.assertion_mask);
    output_.emit(R"CUDA(

__device__ __forceinline__ static bool tagged_find(input input_value, i64 search, i64& begin,
                                                   i64& end, i64* captures) {{
  if (search < 0 || search > input_value.size) return false;)CUDA");
    auto anchored = machine.anchored || !plan_.ir_.control.scan_input;
    if (anchored) { output_.emit("if(search!=0) return false;"); }
    for (std::size_t i = 0; i < machine.registers; ++i) {
      output_.emit("i64 r{}=-1;", i);
    }
    output_.emit("u32 state=0; i64 pos=search;");
    if (machine.alphabet.assertion_mask) {
      output_.emit(R"CUDA(
u32 previous = 0;
if (pos > 0)
  previous = input_value.decode<bytes, fused_unicode_decode>(input_value.previous<bytes>(pos));)CUDA");
    }
    output_.emit("for(;;) {{ u32 cls={}; i64 width=0;", machine.alphabet.class_count);
    if (!anchored && !machine.alphabet.assertion_mask && plan_.prefix_seek_byte_) {
      output_.emit(R"CUDA(
if (state == 0) pos = input_value.seek<aligned_prefix_seek, !aligned_prefix_seek>(pos, prefix);)CUDA");
    }
    if (machine.alphabet.assertion_mask) { output_.emit("u32 current=0;"); }
    output_.emit(R"CUDA(
if (pos < input_value.size) {{
  auto ch = input_value.read<bytes, fused_unicode_decode>(pos);
  cls = classify(ch.code_point);
  width = ch.width;)CUDA");
    if (machine.alphabet.assertion_mask) { output_.emit("current=ch.code_point;"); }
    output_.emit("}}");
    if (machine.alphabet.assertion_mask) {
      output_.emit("cls+=boundary<pattern>(input_value,pos,previous,current,width)*{};",
                   machine.alphabet.class_count + 1U);
    }
    auto stride = (machine.alphabet.class_count + 1U) * machine.alphabet.boundary_class_count;
    output_.emit(R"CUDA(
auto edge = state * {} + cls;
auto encoded = tagged_transition[edge];
int target = static_cast<int>(encoded >> 16) - 2;
if (target == -1) return false;
auto code = encoded & 65535U;
switch (code) {{)CUDA",
                 stride);
    for (std::size_t i = 0; i < actions.size(); ++i) {
      auto const& [commit, values] = actions[i];
      output_.emit("case {}: {{", i);
      if (commit) {
        output_.emit("if(captures) {{");
        for (std::size_t j = 0; j < machine.slots.size(); ++j) {
          output_.emit("captures[{}]={};", machine.slots[j], tagged_value(values[j]));
        }
        output_.emit("}} begin={}; end={}; return true;",
                     tagged_value(values[machine.slots.size()]),
                     tagged_value(values.back()));
      } else {
        emit_tagged_moves(values);
        output_.emit("break;");
      }
      output_.emit("}}");
    }
    output_.emit("default: return false; }}");
    if (machine.alphabet.assertion_mask) { output_.emit("previous=current;"); }
    output_.emit("state=target; pos+=width; }} }}");
  }

  void emit_tagged_dfa(tagged_dfa_machine const& machine)
  {
    emit_classifier(machine.alphabet);
    constant("assertion_mask", machine.alphabet.assertion_mask);
    constant("tagged_class_count", machine.alphabet.class_count);
    output_.emit(R"CUDA(

__device__ __forceinline__ static bool tagged_find(input input_value, i64 search, i64& begin,
                                                   i64& end, i64* captures) {{
  if (search < 0 || search > input_value.size) return false;)CUDA");
    auto anchored = machine.anchored || !plan_.ir_.control.scan_input;
    if (anchored) { output_.emit("if (search != 0) return false;"); }
    output_.emit("i64 start=search; {{");
    for (std::size_t i = 0; i < machine.registers; ++i) {
      output_.emit("i64 r{} = -1;", i);
    }
    output_.emit("u32 state=0; i64 pos=start;");
    if (machine.alphabet.assertion_mask) {
      output_.emit(R"CUDA(
u32 previous = 0;
if (start > 0)
  previous = input_value.decode<bytes, fused_unicode_decode>(input_value.previous<bytes>(start));)CUDA");
    }
    output_.emit("for (;;) {{");
    // State zero contains only a fresh search start, with no live histories.
    // Reuse the existing required-prefix seeker before starting an attempt.
    if (!anchored && !machine.alphabet.assertion_mask && plan_.prefix_seek_byte_) {
      output_.emit(R"CUDA(
if (state == 0) pos = input_value.seek<aligned_prefix_seek, !aligned_prefix_seek>(pos, prefix);)CUDA");
    }
    output_.emit("u32 cls={}; i64 width=0;", machine.alphabet.class_count);
    if (machine.alphabet.assertion_mask) { output_.emit("u32 current=0;"); }
    output_.emit(R"CUDA(
if (pos < input_value.size) {{
  auto ch = input_value.read<bytes, fused_unicode_decode>(pos);
  cls = classify(ch.code_point);
  width = ch.width;)CUDA");
    if (machine.alphabet.assertion_mask) { output_.emit("current=ch.code_point;"); }
    output_.emit("}}");
    if (machine.alphabet.assertion_mask) {
      output_.emit("cls += boundary<pattern>(input_value,pos,previous,current,width)*{};",
                   machine.alphabet.class_count + 1U);
    }
    output_.emit("switch(state) {{");
    auto stride = (machine.alphabet.class_count + 1U) * machine.alphabet.boundary_class_count;
    for (std::size_t state = 0; state < machine.states; ++state) {
      output_.emit("case {}: {{", state);
      if (!machine.runs.empty() && !machine.runs[state].classes.empty()) {
        emit_tagged_run(machine, machine.runs[state]);
      }
      output_.emit("switch(cls) {{");
      std::map<std::pair<int, std::vector<int>>, std::vector<std::size_t>> groups;
      for (std::size_t cls = 0; cls < stride; ++cls) {
        auto const& edge = machine.edges[state * stride + cls];
        groups[{edge.target, edge.sources}].push_back(cls);
      }
      for (auto const& [edge, classes] : groups) {
        for (auto cls : classes) {
          output_.emit("case {}:", cls);
        }
        output_.emit("{{");
        if (edge.first == -1) {
          output_.emit("goto failed;");
        } else if (edge.first == -2) {
          output_.emit("if (captures) {{");
          for (std::size_t i = 0; i < machine.slots.size(); ++i) {
            output_.emit("captures[{}]={};", machine.slots[i], tagged_value(edge.second[i]));
          }
          output_.emit("}} begin={}; end={}; return true;",
                       tagged_value(edge.second[machine.slots.size()]),
                       tagged_value(edge.second.back()));
        } else {
          emit_tagged_moves(edge.second);
          if (machine.alphabet.assertion_mask) { output_.emit("previous=current;"); }
          output_.emit("state={}; pos+=width; break;", edge.first);
        }
        output_.emit("}}");
      }
      output_.emit("default: goto failed; }} break; }}");
    }
    output_.emit(R"CUDA(
default:
  goto failed;
  }}
  }}
  failed :;
  return false;
  }}
  return false;
  }})CUDA");
  }

  void emit_glushkov(glushkov_machine const& machine)
  {
    auto accepts_any_first = !plan_.ir_.control.require_end &&
                             std::ranges::all_of(machine.reach_masks, [&](auto reach_mask) {
                               return (reach_mask & machine.first_set & machine.accept_mask) != 0;
                             });
    constant("accepts_any_first", accepts_any_first);
    emit_classifier(machine.alphabet);
    output_.emit(
      R"CUDA(static constexpr u64 first_set = {}ULL;
static constexpr u64 accept_mask = {}ULL;)CUDA",
      machine.first_set,
      machine.accept_mask);
    constant(
      "fixed_match_bytes",
      machine.fixed_match_bytes ? static_cast<std::int64_t>(*machine.fixed_match_bytes) : -1);
    constant("glushkov_prefix",
             machine.start_byte ? static_cast<std::int32_t>(*machine.start_byte) : -1);
    if (plan_.repeated_builtin_) { constant("repeat_count", *machine.repeated_predicate_count); }
    output_.emit(R"CUDA(
__device__ __forceinline__ static u64 reach(u32 cls) {{)CUDA");
    if (machine.reach_masks.size() > 8) {
      output_.emit("return reach_masks[cls];");
    } else {
      output_.emit("u64 result = {}ULL;", machine.reach_masks.back());
      for (std::size_t index = 0; index + 1 < machine.reach_masks.size(); ++index) {
        output_.emit("result = cls == {} ? {}ULL : result;", index, machine.reach_masks[index]);
      }
      output_.emit("return result;");
    }
    std::string terms;
    auto add_term = [&](std::string term) {
      if (!terms.empty()) { terms += ", "; }
      terms += term;
    };

    for (auto shift : machine.shifts) {
      add_term(std::format("wide_follow_shift<{}ULL, {}>", shift.sources, shift.amount));
    }
    for (std::uint32_t index = 0; index < 64; ++index) {
      if ((machine.exception_mask >> index) & 1) {
        add_term(
          std::format("follow_exception<{}, {}ULL>", index, machine.exception_successors[index]));
      }
    }
    output_.emit(R"CUDA(}}
__device__ __forceinline__ static u64 follow(u64 state) {{
  return follow_terms<{}>(state);
}})CUDA",
                 terms);
  }

  void emit_wide_glushkov(wide_glushkov_machine const& machine)
  {
    auto const words = machine.first.size();
    constant("accepts_any_first", false);
    emit_classifier(machine.alphabet);
    output_.emit(
      R"CUDA(
__device__ __forceinline__ static bool wide_boolean(input text) {{
  {}
  u64 state[{}]{{}};
  for (i64 pos = 0; pos < text.size;) {{
    auto character = text.read<bytes, fused_unicode_decode>(pos);
    auto cls = classify(character.code_point);
    u64 next[{}]{{}};
)CUDA",
      plan_.mandatory_ascii_literal_ ? "if (!mandatory_present(text)) return false;" : "",
      words,
      words);
    for (auto const& term : machine.terms) {
      if (term.test) {
        output_.emit("next[{}] |= (state[{}] & {}ULL) ? {}ULL : 0ULL;",
                     term.target_word,
                     term.source_word,
                     term.sources,
                     term.target);
      } else {
        output_.emit("next[{}] |= (state[{}] & {}ULL) {} {};",
                     term.target_word,
                     term.source_word,
                     term.sources,
                     term.shift < 0 ? ">>" : "<<",
                     std::abs(term.shift));
      }
    }
    std::string accepting;
    std::string alive;
    for (std::size_t w = 0; w < words; ++w) {
      output_.emit(
        "state[{}] = (next[{}] | ((scan_input || pos == 0) ? {}ULL : 0ULL)) & wide_reach[cls * {} "
        "+ {}];",
        w,
        w,
        machine.first[w],
        words,
        w);
      if (w) {
        accepting += " | ";
        alive += " | ";
      }
      accepting += std::format("(state[{}] & {}ULL)", w, machine.accepts[w]);
      alive += std::format("state[{}]", w);
    }
    output_.emit(R"CUDA(
    pos += character.width;
    if constexpr (!require_end) {{ if ({}) return true; }}
    if constexpr (!scan_input) {{ if (({}) == 0) return false; }}
  }}
  return require_end && ({}) != 0;
}})CUDA",
                 accepting,
                 alive,
                 accepting);
  }

  void emit_thompson(deterministic_nfa_graph const& graph);
  void emit_position_oracle();
  void emit_mandatory_filter();

  void emit_replacement()
  {
    std::string tokens;
    for (std::size_t index = 0; index < plan_.ir_.replacement.size(); ++index) {
      auto const& token = plan_.ir_.replacement[index];
      if (token.type == replacement_token::kind::LITERAL) {
        if (!token.literal.empty()) {
          tokens += std::format(
            ", literal_replacement<{}>{{reinterpret_cast<char const*>(replacement_{})}}",
            token.literal.size(),
            index);
        }
      } else {
        auto slot = token.capture_index == 0 || plan_.is_whole_match_capture(token.capture_index)
                      ? 0
                      : token.capture_index * 2;
        tokens += std::format(", capture_replacement<{}>{{}}", slot);
      }
    }
    output_.emit(R"CUDA(
__device__ __forceinline__ static i64 replacement(input input_value, i64 const* spans,
                                                char* output, i64 cursor) {{
  return apply_replacement(input_value, spans, output, cursor{});
}})CUDA",
                 tokens);
  }

  void emit_entry()
  {
    auto shape = plan_.anchored_boolean_result_.value_or(plan_.ir_.control.result);
    auto abi   = shape == result_shape::BOOLEAN ? matcher_abi::BOOLEAN
                 : shape == result_shape::MATCH_COUNT
                   ? plan_.repeated_builtin_ ? matcher_abi::BUILTIN_COUNT : matcher_abi::COUNT
                 : shape == result_shape::MATCH_SPAN
                   ? plan_.ir_.selected_operation == operation_kind::FIND_ALL ? matcher_abi::CAPTURES
                                                                              : matcher_abi::FIND
                 : shape == result_shape::CAPTURES    ? matcher_abi::CAPTURES
                 : shape == result_shape::REPLACEMENT ? matcher_abi::REPLACE
                                                      : matcher_abi::SPLIT;
    output_.emit(
      R"CUDA({} {{
using Pattern = pattern;
using namespace d_regex_ir;
input input_value{{data, size}};
auto* scratch = {};)CUDA",
      entry_signature(abi, options_.symbol),
      plan_.workspace_bytes_ ? "reinterpret_cast<i64*>(workspace)" : "static_cast<i64*>(nullptr)");
    if (plan_.anchored_boolean_result_) {
      output_.emit("bool matched = boolean<Pattern>(input_value, scratch);");
      if (shape == result_shape::MATCH_SPAN) {
        output_.emit("if (matched) spans[0] = 0; return matched;");
      } else {
        output_.emit("return static_cast<i64>(matched);");
      }
    } else if (shape == result_shape::BOOLEAN) {
      if (plan_.position_oracle_) {
        output_.emit(R"CUDA(
if (size <= Pattern::oracle_max_bytes)
  return position_oracle<Pattern>(
      input_value, reinterpret_cast<u8*>(scratch + {}));)CUDA",
                     plan_.position_oracle_->storage_offset_words);
      }
      output_.emit("return boolean<Pattern>(input_value, scratch);");
    } else if (shape == result_shape::MATCH_COUNT) {
      output_.emit("return count<Pattern>(input_value, scratch{});",
                   plan_.repeated_builtin_ ? ", flags" : "");
    } else if (shape == result_shape::CAPTURES) {
      output_.emit("return captures<Pattern>(input_value, search, spans, scratch);");
    } else if (shape == result_shape::MATCH_SPAN) {
      output_.emit("return find<Pattern>(input_value, {}, spans[0], spans[1], nullptr, scratch);",
                   abi == matcher_abi::CAPTURES ? "search" : "0");
    } else if (shape == result_shape::REPLACEMENT) {
      output_.emit("return replace<Pattern>(input_value, output, scratch);");
    } else {
      output_.emit("return split<Pattern>(input_value, spans, scratch);");
    }
    output_.emit("}}");
    if (shape == result_shape::SPLIT_FIELDS) {
      output_.emit(R"CUDA(

namespace {{
{} {{
  using namespace d_regex_ir;
  return split<pattern>({{data, size}}, spans, {}, limit,
                        capacity, overflow);
}}
}}  // namespace)CUDA",
                   matcher_signature(matcher_abi::LIMITED_SPLIT, "split_limited", false),
                   plan_.workspace_bytes_ ? "reinterpret_cast<i64*>(workspace)" : "nullptr");
    }
  }

  execution_plan const& plan_;
  cuda_codegen_options options_;
  constant_memory_budget& constants_;
  source_buffer output_;
  bool shared_words_;
  bool internal_entry_;
  std::optional<std::string> literal_;
};

void cuda_source_emitter::emit_position_oracle()
{
  auto const& machine = *plan_.position_oracle_;
  constant("oracle_modules", machine.modules.size());
  constant("oracle_max_bytes", position_oracle_machine::max_input_bytes);
  constant("oracle_root_derivative", machine.root_derivative.has_value());
  if (machine.root_derivative) {
    auto const& root = *machine.root_derivative;
    emit_classifier(root.alphabet);
    constant("oracle_dead_state", root.alphabet.dead_state);
    output_.emit(R"CUDA(
__device__ __forceinline__ static u32 oracle_context(u8 const* answers, i64 pos) {{
  u32 context = 0;)CUDA");
    auto const& children = machine.modules.back().children;
    for (std::size_t index = 0; index < children.size(); ++index) {
      output_.emit("context |= (answers[{} + pos] != 0) ? {}U : 0U;",
                   children[index] * (position_oracle_machine::max_input_bytes + 1),
                   1U << index);
    }
    output_.emit(R"CUDA(
return context;
}}
__device__ __forceinline__ static bool oracle_nullable(u32 state, u32 context) {{
  return context_accepts[state * {}U + context] != 0;
}}
__device__ __forceinline__ static u32 oracle_transition(u32 state, u32 context, u32 cls) {{
  return context_transitions[transition_offset<{}, {}>(state, cls, context)];
}})CUDA",
                 root.contexts,
                 root.alphabet.class_count,
                 root.contexts);
  }
  auto mask_property = [&](std::string_view name, auto value) {
    output_.emit("__device__ __forceinline__ static u64 {}(u32 module) {{ switch(module) {{", name);
    for (std::size_t id = 0; id < machine.modules.size(); ++id) {
      output_.emit("case {}: return {}ULL;", id, value(machine.modules[id]));
    }
    output_.emit("default: return 0; }} }}");
  };
  mask_property("oracle_entry",
                [](auto const& module) { return std::uint64_t{1} << module.graph.entry; });
  mask_property("oracle_reverse", [](auto const& module) { return std::uint64_t(module.reverse); });
  mask_property("oracle_accepting", [](auto const& module) {
    std::uint64_t mask = 0;
    for (std::size_t state = 0; state < module.graph.nodes.size(); ++state) {
      if (module.graph.nodes[state].accepts) { mask |= std::uint64_t{1} << state; }
    }
    return mask;
  });
  mask_property("oracle_consuming", [](auto const& module) {
    std::uint64_t mask = 0;
    for (std::size_t state = 0; state < module.graph.nodes.size(); ++state) {
      if (module.graph.nodes[state].consumes) { mask |= std::uint64_t{1} << state; }
    }
    return mask;
  });
  output_.emit(R"CUDA(
__device__ __forceinline__ static u64 oracle_edges(u32 module, u32 state, bool reverse)
{{ switch (module) {{)CUDA");
  for (std::size_t id = 0; id < machine.modules.size(); ++id) {
    output_.emit(
      "case {}: return reverse ? oracle_reverse_{}[state] : oracle_forward_{}[state];", id, id, id);
  }
  output_.emit(R"CUDA(
default:
  return 0;
  }}
  }}

  __device__ __forceinline__ static bool oracle_predicate(u32 module, u32 state, u32 code_point) {{
    switch (module) {{)CUDA");
  for (std::size_t id = 0; id < machine.modules.size(); ++id) {
    output_.emit("case {}: switch(state) {{", id);
    auto const& nodes = machine.modules[id].graph.nodes;
    for (std::size_t state = 0; state < nodes.size(); ++state) {
      if (nodes[state].consumes) {
        output_.emit("case {}: return {};", state, predicate(nodes[state].predicate));
      }
    }
    output_.emit("default: return false; }}");
  }
  output_.emit(R"CUDA(
default:
  return false;
  }}
  }}

  __device__ __forceinline__ static bool oracle_guard(u32 module, u32 state, input input_value,
                                                      i64 pos, u8 const* answers) {{
    switch (module) {{)CUDA");
  for (std::size_t id = 0; id < machine.modules.size(); ++id) {
    output_.emit("case {}: switch(state) {{", id);
    auto const& module = machine.modules[id];
    auto const& graph  = module.graph;
    for (std::size_t state = 0; state < graph.nodes.size(); ++state) {
      auto const& node = graph.nodes[state];
      if (node.assertion) {
        auto kind         = *node.assertion;
        bool toggle_lines = module.multiline != plan_.ir_.options.multiline;
        bool toggle_words = module.ascii_classes != plan_.ir_.options.ascii_classes;
        toggle_lines ^=
          kind == assertion_kind::SCOPED_BEGIN_LINE || kind == assertion_kind::SCOPED_END_LINE;
        toggle_words ^= kind == assertion_kind::SCOPED_WORD_BOUNDARY ||
                        kind == assertion_kind::SCOPED_NOT_WORD_BOUNDARY;
        output_.emit(
          "case {}: return assertion<assertion_context<pattern, {}, {}>>(input_value, pos, {});",
          state,
          toggle_lines,
          toggle_words,
          assertion_name(kind));
      } else if (!graph.lookarounds.empty() && graph.lookarounds[state]) {
        auto const& guard = *graph.lookarounds[state];
        auto child        = module.children.at(guard.program_index);
        output_.emit("case {}: return {}(answers[{} + pos] != 0);",
                     state,
                     guard.negative ? "!" : "",
                     child * (position_oracle_machine::max_input_bytes + 1));
      }
    }
    output_.emit("default: return true; }}");
  }
  output_.emit("default: return false; }} }}");
}

void cuda_source_emitter::emit_thompson(deterministic_nfa_graph const& graph)
{
  constant("entry", graph.entry);
  constant("frontier_words", plan_.frontier_words_);
  constant("closure_records", plan_.closure_records_);
  constant("storage_words", plan_.storage_words_);
  if (!plan_.lookarounds_.empty()) {
    constant("lookaround_storage_offset", plan_.own_storage_words_);
  }
  constant("bitset_words", (graph.nodes.size() + 63) / 64);
  // A slot is live before a state if some accepting continuation reads it before
  // the state writes it. BEGIN also clears its matching END slot.
  auto capture_masks = std::vector<std::uint64_t>(graph.nodes.size());
  if (plan_.capture_slots_.size() <= 64) {
    auto all_captures = plan_.capture_slots_.size() == 64
                          ? ~std::uint64_t{0}
                          : (std::uint64_t{1} << plan_.capture_slots_.size()) - 1;
    bool changed;
    do {
      changed = false;
      for (std::size_t reverse = graph.nodes.size(); reverse > 0; --reverse) {
        auto state = reverse - 1;
        auto& node = graph.nodes[state];
        auto live  = node.accepts ? all_captures : std::uint64_t{0};
        for (auto target : node.targets) {
          live |= capture_masks[target];
        }
        if (node.capture) {
          auto slot =
            node.capture->capture_index * 2 + (node.capture->action == capture_action::END);
          for (std::size_t capture_index = 0; capture_index < plan_.capture_slots_.size();
               ++capture_index) {
            auto capture_slot = plan_.capture_slots_[capture_index];
            if (capture_slot == slot ||
                (node.capture->action == capture_action::BEGIN && capture_slot == slot + 1)) {
              live &= ~(std::uint64_t{1} << capture_index);
            }
          }
        }
        changed |= capture_masks[state] != live;
        capture_masks[state] = live;
      }
    } while (changed);
  }
  if (plan_.ir_.assertion_program || !plan_.lookarounds_.empty()) {
    auto count = plan_.capture_slots_.size();
    auto mask  = count >= 64 ? ~std::uint64_t{0} : (std::uint64_t{1} << count) - 1;
    std::ranges::fill(capture_masks, mask);
  }
  output_.emit(R"CUDA(
__device__ static constexpr u64 capture_mask(u32 state) {{ switch (state) {{)CUDA");
  std::map<std::uint64_t, std::vector<std::size_t>> capture_groups;
  for (std::size_t state = 0; state < capture_masks.size(); ++state) {
    capture_groups[capture_masks[state]].push_back(state);
  }
  for (auto& [mask, states] : capture_groups) {
    for (auto state : states) {
      output_.emit("case {}:", state);
    }
    output_.emit("return {}ULL;", mask);
  }
  output_.emit(R"CUDA(default: return 0; }} }}

__device__ __forceinline__ static bool candidate_byte(u32 code_point) {{)CUDA");
  if (plan_.candidate_seeker_) {
    for (std::uint32_t index = 0; index < 4; ++index) {
      output_.emit("if (code_point / 64 == {}) return ({}ULL & (1ULL << (code_point % 64))) != 0;",
                   index,
                   plan_.candidate_bitmap_[index]);
    }
    output_.emit("return false;");
  } else if (plan_.prefix_seek_byte_) {
    output_.emit("return code_point == {};", *plan_.prefix_seek_byte_);
  } else {
    output_.emit("return true;");
  }
  output_.emit(R"CUDA(}}
template <typename Work>
__device__ __forceinline__ static i32 dispatch(
  u32 state, input input_value, i64 pos, u32 code_point, Work& work)
{{
  switch (state) {{)CUDA");
  for (std::size_t id = 0; id < graph.nodes.size(); ++id) {
    auto& node = graph.nodes[id];
    output_.emit("case {}:", id);
    if (node.capture) {
      auto slot  = node.capture->capture_index * 2 + (node.capture->action == capture_action::END);
      auto write = [&](std::size_t slot, std::string_view value) {
        auto found = std::ranges::find(plan_.capture_slots_, slot);
        if (found != plan_.capture_slots_.end()) {
          output_.emit("work.active[{}] = {};", found - plan_.capture_slots_.begin() + 1, value);
        }
      };
      write(slot, "pos");
      if (node.capture->action ==
          (plan_.ir_.reverse ? capture_action::END : capture_action::BEGIN)) {
        write(plan_.ir_.reverse ? slot - 1 : slot + 1, "-1");
      }
    }
    if (!graph.lookarounds.empty() && graph.lookarounds[id]) {
      // Lookaround does not move the cursor. Reject a failed following anchor
      // before evaluating the assertion body, including across capture writes.
      auto next = id;
      for (std::size_t remaining = graph.nodes.size(); remaining != 0; --remaining) {
        auto const& continuation = graph.nodes[next];
        if (continuation.consumes || continuation.accepts || continuation.targets.size() != 1) {
          break;
        }
        next = continuation.targets.front();
        if (graph.nodes[next].assertion) {
          output_.emit(
            R"CUDA(if (!assertion<{}>(input_value, pos, {})) return static_cast<i32>(dispatch_status::EXHAUSTED);)CUDA",
            assertion_policy(*graph.nodes[next].assertion),
            assertion_name(*graph.nodes[next].assertion));
        }
      }
      auto lookaround = *graph.lookarounds[id];
      output_.emit(R"CUDA(
if (!lookaround<pattern, lookaround_{}::pattern,
                {}>(input_value, pos, work))
  return static_cast<i32>(dispatch_status::EXHAUSTED);)CUDA",
                   lookaround.program_index,
                   lookaround.negative);
    }
    if (node.assertion) {
      output_.emit(
        R"CUDA(if (!assertion<{}>(input_value, pos, {})) return static_cast<i32>(dispatch_status::EXHAUSTED);)CUDA",
        assertion_policy(*node.assertion),
        assertion_name(*node.assertion));
    }
    if (node.accepts) {
      output_.emit(
        R"CUDA(return {} ? static_cast<i32>(dispatch_status::ACCEPTED)
                       : static_cast<i32>(dispatch_status::EXHAUSTED);)CUDA",
        plan_.ir_.control.require_end ? "pos == input_value.size" : "true");
      continue;
    }
    if (node.consumes) {
      output_.emit("if ({} || !{}) return static_cast<i32>(dispatch_status::EXHAUSTED);",
                   plan_.ir_.reverse ? "pos <= 0" : "pos >= input_value.size",
                   predicate(node.predicate));
    }
    for (std::size_t index = 0; index < node.targets.size(); ++index) {
      auto target = node.targets[node.consumes ? index : node.targets.size() - index - 1];
      if (!node.consumes && index + 1 == node.targets.size()) {
        output_.emit("return {};", target);
      } else {
        output_.emit("work.{}({});", node.consumes ? "enqueue" : "push", target);
      }
    }
    if (node.consumes || node.targets.empty()) {
      output_.emit("return static_cast<i32>(dispatch_status::EXHAUSTED);");
    }
  }
  output_.emit("default: return static_cast<i32>(dispatch_status::EXHAUSTED); }} }}");

  struct run_loop {
    std::size_t state;
    std::size_t consume;
    std::uint64_t low;
    std::uint64_t high;
  };

  std::vector<run_loop> loops;
  auto has_lookaround = [&](std::size_t state) {
    return !graph.lookarounds.empty() && graph.lookarounds[state].has_value();
  };
  for (std::size_t start = 0;
       !plan_.ir_.assertion_program &&
       (plan_.lookarounds_.empty() || plan_.ir_.control.result != result_shape::BOOLEAN) &&
       start < graph.nodes.size();
       ++start) {
    auto& branch = graph.nodes[start];
    if (branch.consumes || branch.capture || branch.assertion || has_lookaround(start) ||
        branch.accepts || branch.targets.size() != 2) {
      continue;
    }
    auto consume = branch.targets[0];
    auto& loop   = graph.nodes[consume];
    if (!loop.consumes || loop.capture || loop.assertion || has_lookaround(consume) ||
        loop.accepts || loop.targets.size() != 1 || loop.targets[0] != start) {
      continue;
    }
    auto disjoint = [&](character_predicate const& other) {
      std::vector<char32_t> points{0, 10, 11, 13, 14, 133, 134, 8232, 8233, 8234};
      for (auto* predicate_value :
           std::array<character_predicate const*, 2>{&loop.predicate, &other}) {
        for (auto range : predicate_value->ranges) {
          points.push_back(range.first);
          if (range.last < 0x10ffff) { points.push_back(range.last + 1); }
        }
      }
      return std::ranges::none_of(points, [&](auto code_point) {
        return loop.predicate.matches(code_point) && other.matches(code_point);
      });
    };
    std::vector<std::uint8_t> visited(graph.nodes.size());
    std::size_t proof_steps = 0;
    auto safe               = [&](auto&& self, std::size_t state) -> bool {
      if (++proof_steps > 256 || visited[state] == 1) { return false; }
      if (visited[state] == 2) { return true; }
      auto& node = graph.nodes[state];
      if (node.assertion || has_lookaround(state)) { return false; }
      if (node.consumes) { return disjoint(node.predicate); }
      if (node.accepts) { return true; }
      visited[state] = 1;
      for (auto target : node.targets) {
        if (!self(self, target)) { return false; }
      }
      visited[state] = 2;
      return true;
    };
    if (!safe(safe, branch.targets[1])) { continue; }
    std::uint64_t low  = 0;
    std::uint64_t high = 0;
    for (char32_t code_point = 0; code_point < 128; ++code_point) {
      if (loop.predicate.matches(code_point)) {
        if (code_point < 64) {
          low |= std::uint64_t{1} << code_point;
        } else {
          high |= std::uint64_t{1} << (code_point - 64);
        }
      }
    }
    loops.push_back({start, consume, low, high});
  }
  // A linear capture path with proven non-backtracking greedy runs does not
  // need a frontier or capture records. Any other graph keeps the general executor.
  auto simple_path    = std::vector<std::size_t>{};
  auto visited_path   = std::vector<bool>(graph.nodes.size());
  auto simple_state   = static_cast<std::size_t>(graph.entry);
  bool simple_capture = !plan_.ir_.assertion_program && plan_.lookarounds_.empty() &&
                        plan_.ir_.control.result == result_shape::CAPTURES;
  while (simple_capture) {
    if (visited_path[simple_state]) {
      simple_capture = false;
      break;
    }
    visited_path[simple_state] = true;
    simple_path.push_back(simple_state);
    auto& node = graph.nodes[simple_state];
    if (node.accepts) { break; }
    auto loop =
      std::ranges::find_if(loops, [&](auto& candidate) { return candidate.state == simple_state; });
    if (loop != loops.end()) {
      simple_state = node.targets[1];
    } else if (node.targets.size() == 1) {
      simple_state = node.targets[0];
    } else {
      simple_capture = false;
    }
  }
  constant("simple_capture", simple_capture);
  if (simple_capture) {
    output_.emit(
      R"CUDA(
__device__ __forceinline__ static bool simple_capture_find(
  input input_value, i64 search, i64& begin, i64& end, i64* captures)
{{
  return simple_capture_search<pattern>(input_value, search, [&](i64 start) {{
      auto pos = start;)CUDA");
    for (auto state : simple_path) {
      auto& node = graph.nodes[state];
      if (node.capture) {
        auto slot = node.capture->capture_index * 2 + (node.capture->action == capture_action::END);
        if (std::ranges::find(plan_.capture_slots_, slot) != plan_.capture_slots_.end()) {
          output_.emit("if (captures != nullptr) captures[{}] = pos;", slot);
        }
      }
      if (node.assertion) {
        output_.emit("if (!assertion<{}>(input_value, pos, {})) return false;",
                     assertion_policy(*node.assertion),
                     assertion_name(*node.assertion));
      }
      auto loop =
        std::ranges::find_if(loops, [&](auto& candidate) { return candidate.state == state; });
      if (loop != loops.end()) {
        output_.emit(
          R"CUDA(pos = scan_ascii_run<pattern, {}>(input_value, pos);
while (pos < input_value.size) {{
  auto character  = input_value.read<bytes, fused_unicode_decode>(pos);
  auto code_point = character.code_point;
  if (!{}) break;
  pos += character.width;
}})CUDA",
          state,
          predicate(graph.nodes[loop->consume].predicate));
      } else if (node.consumes) {
        output_.emit(
          R"CUDA({{
  if (pos >= input_value.size) return false;
  auto character  = input_value.read<bytes, fused_unicode_decode>(pos);
  auto code_point = character.code_point;
  if (!{}) return false;
  pos += character.width;
}})CUDA",
          predicate(node.predicate));
      }
      if (node.accepts) {
        output_.emit(
          R"CUDA(if (require_end && pos != input_value.size) return false; begin = start; end = pos; return true;)CUDA");
      }
    }
    output_.emit(
      R"CUDA(}});
}})CUDA");
  }
  bool multi_run = false;
  for (std::size_t index = 0; index < loops.size(); ++index) {
    for (std::size_t other_index = index + 1; other_index < loops.size(); ++other_index) {
      multi_run |= (loops[index].low & loops[other_index].low) != 0 ||
                   (loops[index].high & loops[other_index].high) != 0;
    }
  }
  constant("multi_run", multi_run);
  output_.emit(
    R"CUDA(
__device__ static constexpr ascii_run_filter run_filter(u32 state) {{ switch (state) {{)CUDA");
  for (auto loop : loops) {
    auto excluded_low   = ~loop.low;
    auto excluded_high  = ~loop.high;
    auto excluded_count = std::popcount(excluded_low) + std::popcount(excluded_high);
    if (excluded_count <= 1) {
      auto excluded = excluded_count == 0 ? 0
                      : excluded_low != 0 ? std::countr_zero(excluded_low)
                                          : 64 + std::countr_zero(excluded_high);
      output_.emit("case {}: return {{ascii_run_kind::{}, {}}};",
                   loop.state,
                   excluded_count == 0 ? "ALL_ASCII" : "EXCEPT_BYTE",
                   excluded);
    }
  }
  output_.emit(R"CUDA(default: return {{ascii_run_kind::GENERAL, 0}}; }} }}

__device__ __forceinline__ static bool run_predicate(u32 state, u32 code_point) {{ switch (state) {{)CUDA");
  for (auto loop : loops) {
    output_.emit("case {}: return {};", loop.state, predicate(graph.nodes[loop.consume].predicate));
  }
  output_.emit(R"CUDA(default: return false;
  }}
  }}

  __device__ __forceinline__ static bool run_masks(u32 state, u64& low, u64& high)
  {{
    switch (state) {{)CUDA");
  for (auto loop : loops) {
    output_.emit(
      "case {}: low = {}ULL; high = {}ULL; return true;", loop.state, loop.low, loop.high);
  }
  output_.emit(R"CUDA(default: return false;
  }}
  }}

  template <typename StateWord>
  __device__ __forceinline__ static i64 scan_run(input input_value,
                                                 i64 pos,
                                                 StateWord const* current,
                                                 i64 count)
  {{
    if (count == 1) {{
      switch (current[0]) {{)CUDA");
  for (auto loop : loops) {
    output_.emit(
      "case {}: return scan_ascii_run<pattern, {}>(input_value, pos);", loop.state, loop.state);
  }
  output_.emit(
    "default: return pos; }} }} return scan_runs<pattern>(input_value, pos, current, count); }}");
}

void cuda_source_emitter::emit_mandatory_filter()
{
  constant("mandatory_filter", plan_.mandatory_ascii_literal_.has_value());
  if (plan_.mandatory_ascii_literal_) {
    auto& literal = *plan_.mandatory_ascii_literal_;
    constant("mandatory_size", literal.size());
    std::string chunks;
    for (std::size_t offset = 0; offset < literal.size();) {
      auto remaining            = literal.size() - offset;
      std::uint32_t const width = remaining >= 4 ? 4U : remaining >= 2 ? 2U : 1U;
      std::uint64_t value       = 0;
      for (std::uint32_t index = 0; index < width; ++index) {
        value |= std::uint64_t(static_cast<std::uint8_t>(literal[offset + index])) << (8 * index);
      }
      chunks += std::format(", packed_chunk<u{}, {}, {}ULL>", width * 8, offset, value);
      offset += width;
    }
    output_.emit(R"CUDA(
__device__ __forceinline__ static bool mandatory_at(input input_value, i64 pos) {{
  return input_value.byte(pos) == {}U && packed_chunks<false{}>(input_value, pos))CUDA",
                 static_cast<std::uint8_t>(literal.front()),
                 chunks);
    output_.emit("; }}");
    if (plan_.mandatory_at_start_) {
      output_.emit(R"CUDA(
__device__ __forceinline__ static bool mandatory_present(input input_value) {{
  return input_value.size >= mandatory_size && mandatory_at(input_value, 0);
}})CUDA");
    } else if (literal.size() == 1) {
      output_.emit(R"CUDA(
__device__ __forceinline__ static bool mandatory_present(input input_value) {{
  return input_value.template seek<aligned_prefix_seek>(0, {}U) != input_value.size;
}})CUDA",
                   static_cast<std::uint8_t>(literal.front()));
    } else {
      output_.emit(R"CUDA(
__device__ __forceinline__ static bool mandatory_present(input input_value) {{
  return mandatory_literal<pattern>(input_value);
}})CUDA");
    }
  } else {
    output_.emit(
      R"CUDA(
__device__ __forceinline__ static bool mandatory_present(input) {{ return true; }})CUDA");
  }
}

compile_result render_cuda(instruction_ir const& ir,
                           cuda_codegen_options const& options,
                           constant_memory_budget& constants,
                           bool internal_entry = false)
{
  require_identifier(options.symbol, "symbol");
  auto plan = execution_plan(ir, options.allow_tagged, options.allow_runs, options.whole_pattern);
  // Decomposition is a fallback for patterns without a selected native executor.
  // Replacing a whole-pattern automaton can rescan the input once per branch and
  // discard its shared-prefix transitions and restart acceleration.
  if (options.split_boolean_alternation && plan.executor_ == executor_kind::ITERATIVE_THOMPSON &&
      ir.lookarounds.empty() && !ir.assertion_program &&
      ir.control.result == result_shape::BOOLEAN && ir.blocks.size() >= 80 &&
      ir.entry < ir.blocks.size() && ir.blocks[ir.entry].instructions.empty() &&
      ir.blocks[ir.entry].successors.size() >= 2) {
    std::string source;
    std::vector<std::string> functions;
    std::size_t workspace = 0;
    // Flatten the epsilon-only dispatch graph before rendering any branch. Flat
    // alternations can be left-associated, so recursively rendering each entry
    // would retain one large execution plan per alternative on the host stack.
    std::vector<block_id> pending{ir.entry};
    std::vector<block_id> entries;
    std::vector<bool> visited(ir.blocks.size(), false);
    while (!pending.empty()) {
      auto const entry = pending.back();
      pending.pop_back();
      if (visited[entry]) { continue; }
      visited[entry]    = true;
      auto const& block = ir.blocks[entry];
      if (block.instructions.empty() && !block.successors.empty()) {
        // Reverse insertion preserves the original ordered branch traversal.
        for (auto edge = block.successors.rbegin(); edge != block.successors.rend(); ++edge) {
          pending.push_back(edge->target);
        }
      } else {
        entries.push_back(entry);
      }
    }
    for (auto entry : entries) {
      auto branch                  = ir;
      branch.entry                 = entry;
      auto branch_options          = options;
      branch_options.whole_pattern = false;
      auto scope                   = std::format("alternative_{}", functions.size());
      branch_options.symbol        = "execute";
      auto result = render_cuda(optimize(std::move(branch)), branch_options, constants, true);
      source += std::format("namespace {{ namespace {} {{\n{}\n}} }}\n", scope, result.cuda_source);
      functions.push_back(scope + "::" + branch_options.symbol);
      workspace = std::ranges::max(workspace, result.workspace_bytes);
    }
    source += matcher_signature(matcher_abi::BOOLEAN, options.symbol, !internal_entry) +
              R"CUDA( {
)CUDA";
    for (auto const& function : functions) {
      source += std::format(
        R"CUDA(if ({}(workspace, data, size)) return true;
)CUDA",
        function);
    }
    source += R"CUDA(return false;
}
)CUDA";
    return {std::move(source),
            ir.capture_count,
            executor_kind::BOOLEAN_ALTERNATION,
            0,
            0,
            std::nullopt,
            std::nullopt,
            std::nullopt,
            workspace};
  }
  auto saved_budget = constants;
  auto result       = cuda_source_emitter(plan, options, constants, false, internal_entry).render();
  // Large capture histories repay table dispatch. Keep small direct matchers
  // and bound the transition/action pair to at most32KiB of device tables.
  if (plan.tagged_dfa_ && plan.tagged_dfa_->registers >= 8 &&
      plan.tagged_dfa_->edges.size() <= 8192 && result.cuda_source.size() > 64U * 1024U) {
    constants                        = saved_budget;
    plan.tagged_dfa_->table_dispatch = true;
    plan.executor_                   = executor_kind::TAGGED_TABLE_DETERMINISTIC;
    result = cuda_source_emitter(plan, options, constants, false, internal_entry).render();
  }
  if (plan.tagged_dfa_ && result.cuda_source.size() > 512U * 1024U) {
    constants    = saved_budget;
    auto plain   = execution_plan(ir, true, false, options.whole_pattern);
    auto unfused = cuda_source_emitter(plain, options, constants, false, internal_entry).render();
    if (!plain.tagged_dfa_ || unfused.cuda_source.size() <= 512U * 1024U) {
      constexpr std::string_view note =
        "// Capture run composition omitted: generated-source budget\n";
      if (plain.tagged_dfa_ && unfused.cuda_source.size() + note.size() <= 512U * 1024U) {
        unfused.cuda_source.insert(0, note);
      }
      return unfused;
    }
    constants                         = saved_budget;
    auto fallback                     = execution_plan(ir, false, true, options.whole_pattern);
    fallback.tagged_rejection_reason_ = "generated-source budget";
    return cuda_source_emitter(fallback, options, constants, false, internal_entry).render();
  }
  return result;
}

compile_result render_cuda(instruction_ir const& ir, cuda_codegen_options const& options)
{
  constant_memory_budget constants;
  return render_cuda(ir, options, constants);
}

}  // namespace
}  // namespace regex_ir::detail

namespace regex_ir {

compile_result generate_cuda_source(instruction_ir const& ir, cuda_codegen_options const& options)
{
  return detail::render_cuda(ir, options);
}

}  // namespace regex_ir
