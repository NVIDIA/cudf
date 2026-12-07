/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <libregex_ir/detail/cuda_abi.hpp>
#include <libregex_ir/detail/cuda_codegen.hpp>
#include <libregex_ir/detail/unicode.hpp>
#include <strings/experimental/regex_jit/kernel_ir.hpp>

#include <algorithm>
#include <cctype>
#include <format>
#include <iterator>
#include <stdexcept>

namespace cudf::strings::detail::regex_jit::codegen {
namespace {
using regex_ir::matcher_abi;

std::string preamble(bool offset64, std::optional<matcher_abi> abi = std::nullopt)
{
  std::string result = std::format(R"CUDA(using namespace d_regex_ir;

    using input_offset = {};
)CUDA",
                                   offset64 ? "i64" : "i32");
  if (abi) {
    auto symbol     = *abi == matcher_abi::LIMITED_SPLIT ? "split_limited" : "regex_ir_execute";
    auto const call = *abi == matcher_abi::COUNT || *abi == matcher_abi::BUILTIN_COUNT
                        ? "d_regex_ir::count_for_offsets<pattern, input_offset, regex_ir_execute>("
                          "workspace, data, size, args...)"
                        : std::format("{}(workspace, data, size, args...)", symbol);
    result += std::format(
      R"CUDA(struct matcher {{
  {}
  template <typename... Args>
  __device__ static auto call(char* workspace, char const* data, i64 size, Args... args)
  {{
    return {};
  }}
}};
)CUDA",
      *abi == matcher_abi::CAPTURES ? "using policy = pattern;" : "",
      call);
  }
  return result;
}

std::string entry(std::string_view source,
                  std::string_view name,
                  std::string_view parameters,
                  std::string_view body)
{
  if (name.empty() || !(std::isalpha(static_cast<std::uint8_t>(name[0])) || name[0] == '_') ||
      !std::ranges::all_of(name.begin() + 1, name.end(), [](std::uint8_t character) {
        return std::isalnum(character) || character == '_';
      })) {
    throw std::invalid_argument("kernel_name must be a valid source identifier");
  }
  return std::format(
    R"CUDA(namespace {{
{}
}}
extern "C" __global__ void {}(char* scratch,
                                           i32 tile_begin,
                                           i32 tile_end,
                                           char const* chars,
                                           input_offset const* offsets,
                                           u32 const* validity,
                                           i32 row_offset,
                                           i32 rows{})
{{
  worker worker_state{{i64{{blockIdx.x}} * blockDim.x + threadIdx.x,
                       dispatch_workspace_bytes ? scratch : nullptr,
                       dispatch_workspace_bytes ? tile_begin : 0,
                       dispatch_workspace_bytes ? tile_end : max_i32,
                       dispatch_workspace_bytes}};
  column<input_offset> strings{{chars, offsets, validity, row_offset, rows}};
  {}
}}
)CUDA",
    source,
    name,
    parameters,
    body);
}

std::string bytes(std::string_view value)
{
  std::string result;
  for (std::uint8_t character : value) {
    result += std::format("{},", std::uint32_t(character));
  }
  return result;
}

std::string_view output_type(bool offset64) { return offset64 ? "i64" : "i32"; }
}  // namespace

std::string make_module(std::string wrapper, std::size_t workspace_bytes)
{
  return std::format(R"CUDA(namespace {{
constexpr d_regex_ir::i64 dispatch_workspace_bytes = {};
}}
{}
)CUDA",
                     workspace_bytes,
                     wrapper);
}

std::string make_fixed_kernel(bool offset64,
                              regex_ir::operation_kind op,
                              bool find_bytes,
                              std::optional<regex_ir::builtin_character_class> builtin,
                              std::string_view name)
{
  bool const boolean =
    op == regex_ir::operation_kind::CONTAINS || op == regex_ir::operation_kind::MATCHES;
  auto abi    = boolean ? matcher_abi::BOOLEAN
                : op == regex_ir::operation_kind::COUNT
                  ? builtin ? matcher_abi::BUILTIN_COUNT : matcher_abi::COUNT
                  : matcher_abi::FIND;
  auto source = preamble(offset64, abi);
  if (builtin) {
    std::string_view kind;
    bool negated = false;
    switch (*builtin) {
      case regex_ir::builtin_character_class::NOT_DIGIT: negated = true; [[fallthrough]];
      case regex_ir::builtin_character_class::DIGIT: kind = "DIGIT"; break;
      case regex_ir::builtin_character_class::NOT_WORD: negated = true; [[fallthrough]];
      case regex_ir::builtin_character_class::WORD: kind = "WORD"; break;
      case regex_ir::builtin_character_class::NOT_SPACE: negated = true; [[fallthrough]];
      case regex_ir::builtin_character_class::SPACE: kind = "SPACE"; break;
    }
    std::string supplementary_check;
    if (kind != "SPACE") {
      auto const ranges =
        kind == "DIGIT"
          ? std::span<regex_ir::unicode_data_range const>{regex_ir::unicode_digit_ranges}
          : std::span<regex_ir::unicode_data_range const>{regex_ir::unicode_word_ranges};
      auto const first =
        std::ranges::find_if(ranges, [](auto range) { return range.first >= 0x10000; });
      std::string starts, ends;
      for (auto it = first; it != ranges.end(); ++it) {
        std::format_to(std::back_inserter(starts), "{},", it->first);
        std::format_to(std::back_inserter(ends), "{},", it->last);
      }
      source += std::format(
        R"CUDA(__device__ u32 const supplementary_starts[] = {{{}}};
__device__ u32 const supplementary_ends[] = {{{}}};
)CUDA",
        starts,
        ends);
      supplementary_check = std::format(
        R"CUDA(if (code_point >= 0x10000) {{
    return {}d_regex_ir::in_codepoint_ranges<{}>(
      code_point, supplementary_starts, supplementary_ends);
  }}
  )CUDA",
        negated ? "!" : "",
        ranges.end() - first);
    }
    source += std::format(
      R"CUDA(__device__ bool pattern::test_repeated_builtin(u32 code_point, char const* flags) {{
  {}return d_regex_ir::test_builtin_character<
    d_regex_ir::builtin_character_kind::{}, {}>(code_point, flags);
}}
)CUDA",
      supplementary_check,
      kind,
      negated);
  }
  return entry(source,
               name,
               builtin ? ", void* output, char const* flags" : ", void* output",
               std::format("fixed<matcher, {}, {}>(worker_state, strings, output{});",
                           boolean                                 ? "fixed_output_kind::BOOLEAN"
                           : op == regex_ir::operation_kind::COUNT ? "fixed_output_kind::COUNT"
                           : find_bytes                            ? "fixed_output_kind::FIND_BYTES"
                                                                   : "fixed_output_kind::FIND",
                           builtin.has_value(),
                           builtin ? ", flags" : ""));
}

std::string make_warp_literal_contains_kernel(bool offset64,
                                              std::string_view literal,
                                              std::string_view name)
{
  if (literal.empty()) { throw std::invalid_argument("literal must not be empty"); }
  auto source = preamble(offset64);
  auto pivot  = regex_ir::literal_anchor(literal);
  source += std::format(
    R"CUDA(struct literal {{
  static constexpr i64 size   = {};
  static constexpr i32 pivot  = {};
  static constexpr u32 anchor = {};
  __device__ static constexpr u32 previous_anchor() {{ return {}; }}
  __device__ static bool matches(input input_value, i64 pos)
  {{
    if (input_value.byte(pos) != {}U) {{ return false; }}
    return true)CUDA",
    literal.size(),
    pivot,
    std::uint32_t(static_cast<std::uint8_t>(literal[pivot])),
    std::uint32_t(static_cast<std::uint8_t>(literal[pivot == 0 ? 0 : pivot - 1])),
    std::uint32_t(static_cast<std::uint8_t>(literal.front())));
  for (std::size_t offset = 0; offset < literal.size();) {
    auto remaining      = literal.size() - offset;
    std::uint32_t width = remaining >= 8 ? 8 : remaining >= 4 ? 4 : remaining >= 2 ? 2 : 1;
    std::uint64_t value = 0;
    for (std::uint32_t piece_index = 0; piece_index < width; ++piece_index) {
      value |= std::uint64_t(static_cast<std::uint8_t>(literal[offset + piece_index]))
               << (8 * piece_index);
    }
    source += std::format(
      " && load_unaligned<u{}>(input_value.data + pos + {}) == {}ULL", width * 8, offset, value);
    offset += width;
  }
  source += R"CUDA(; } };
)CUDA";
  return entry(source, name, ", char* output", "warp_literal<literal>(strings, output);");
}

std::string make_capture_kernel(bool offset64,
                                std::int32_t slots,
                                std::int32_t first,
                                std::int32_t groups,
                                bool major,
                                std::string_view name)
{
  return entry(preamble(offset64, matcher_abi::CAPTURES),
               name,
               ", string_pair* output",
               std::format("capture<matcher, {}, {}, {}, {}>(worker_state, strings, output);",
                           slots,
                           first,
                           groups,
                           major));
}

std::string make_enumeration_size_kernel(bool offset64,
                                         std::int32_t slots,
                                         std::int32_t multiplier,
                                         bool require,
                                         bool cache,
                                         std::string_view name)
{
  return entry(
    preamble(offset64, matcher_abi::CAPTURES),
    name,
    cache ? ", i64* output, char* output_validity, i64* cache, i32 capacity, char* overflow, i32 "
            "cache_shift"
          : ", i64* output, char* output_validity",
    std::format(
      R"CUDA(enumeration_size<matcher, {}, {}, {}, {}>(worker_state, strings, output, output_validity{});)CUDA",
      slots,
      multiplier,
      require,
      cache,
      cache ? ", cache, capacity, overflow, cache_shift" : ""));
}

std::string make_enumeration_emit_kernel(bool offset64,
                                         std::int32_t slots,
                                         std::int32_t groups,
                                         bool findall,
                                         bool overflow,
                                         std::string_view name)
{
  return entry(
    preamble(offset64, matcher_abi::CAPTURES),
    name,
    overflow ? ", string_pair* output, i32 const* output_offsets, char const* overflow"
             : ", string_pair* output, i32 const* output_offsets",
    std::format(
      "enumeration_emit<matcher, {}, {}, {}, {}>(worker_state, strings, output, output_offsets{});",
      slots,
      groups,
      findall,
      overflow,
      overflow ? ", overflow" : ""));
}

std::string make_limited_replace_kernel(bool offset64,
                                        bool emit,
                                        bool output64,
                                        bool cache,
                                        std::span<replacement_piece const> pieces,
                                        std::int32_t slots,
                                        std::int32_t limit,
                                        std::string_view name)
{
  auto source = preamble(offset64, matcher_abi::CAPTURES);
  using regex_ir::detail::constant_memory_budget;
  auto budget = constant_memory_budget{constant_memory_budget::wrapper_capacity};
  for (std::size_t piece_index = 0; piece_index < pieces.size(); ++piece_index) {
    auto const& literal = pieces[piece_index].literal;
    if (!literal.empty()) {
      auto const use_constant_memory = budget.reserve(literal.size());
      source += std::format(R"CUDA(__device__ {} u8 const replacement_{}[] = {{{}}};
)CUDA",
                            use_constant_memory ? "__constant__" : "",
                            piece_index,
                            bytes(literal));
    }
  }
  source +=
    R"CUDA(struct replacement {
  __device__ static i64 apply(input input_value, i64 const* spans, char* output, i64 cursor)
  {
)CUDA";
  for (std::size_t piece_index = 0; piece_index < pieces.size(); ++piece_index) {
    auto& piece = pieces[piece_index];
    if (piece.capture) {
      auto slot = *piece.capture * 2;
      source += std::format(
        R"CUDA(if (spans[{}] >= 0 && spans[{}] >= spans[{}])
  cursor = append(input_value.data, spans[{}], spans[{}], output, cursor);
)CUDA",
        slot,
        slot + 1,
        slot,
        slot,
        slot + 1);
    } else if (!piece.literal.empty()) {
      source += std::format(
        R"CUDA(cursor = append(reinterpret_cast<char const*>(replacement_{}), 0, {}, output, cursor);
)CUDA",
        piece_index,
        piece.literal.size());
    }
  }
  source += R"CUDA(return cursor; } };
)CUDA";
  std::string parameters =
    emit ? std::format(", void* output, {} const* output_offsets", output_type(output64))
         : ", void* output";
  if (cache) {
    parameters += ", i64* cache, i32 capacity, char* overflow, i32 cache_shift, i32* counts";
  }
  if (!emit) { parameters += ", i32* size_overflow"; }
  return entry(source,
               name,
               parameters,
               std::format(
                 R"CUDA(limited_replace<matcher,
                replacement,
                {},
                {},
                {},
                {},
                {}>(worker_state,
                                 strings,
                                 output,
                                 {},
                                 {},
                                 {},
                                 {},
                                 {},
                                 {},
                                 {});)CUDA",
                 slots,
                 limit,
                 emit,
                 cache,
                 output_type(output64),
                 emit ? "output_offsets" : "nullptr",
                 cache ? "cache" : "nullptr",
                 cache ? "capacity" : "0",
                 cache ? "overflow" : "nullptr",
                 cache ? "counts" : "nullptr",
                 emit ? "nullptr" : "size_overflow",
                 cache ? "cache_shift" : "0"));
}

std::string encode_replacement(std::span<replacement_piece const> replacement)
{
  std::string result;
  for (auto& piece : replacement) {
    if (piece.capture) {
      result += std::format("${{{}}}", *piece.capture);
      continue;
    }
    for (char character : piece.literal) {
      result += character;
      if (character == '$') { result += '$'; }
    }
  }
  return result;
}

std::string make_replace_kernel(bool offset64, bool emit, bool output64, std::string_view name)
{
  return entry(preamble(offset64, matcher_abi::REPLACE),
               name,
               emit ? std::format(", void* output, {} const* output_offsets", output_type(output64))
                    : ", void* output, i32* size_overflow",
               std::format("replace<matcher, {}, {}>(worker_state, strings, output{});",
                           emit,
                           output_type(output64),
                           emit ? ", output_offsets" : ", nullptr, size_overflow"));
}

std::string make_split_size_kernel(
  bool offset64, std::int32_t limit, bool cache, bool strided_cache, std::string_view name)
{
  return entry(preamble(offset64, matcher_abi::LIMITED_SPLIT),
               name,
               cache ? ", i64* output, i64* cache, i32 capacity, char* overflow, i32 cache_shift"
                     : ", i64* output",
               std::format("split_size<matcher, {}, {}, {}>(worker_state, strings, output{});",
                           limit,
                           cache,
                           strided_cache,
                           cache ? ", cache, capacity, overflow, cache_shift" : ""));
}

std::string make_split_emit_kernel(
  bool offset64, bool reverse, std::int32_t limit, bool overflow, std::string_view name)
{
  return entry(
    preamble(offset64, matcher_abi::LIMITED_SPLIT),
    name,
    std::format(", string_pair* output, i32 const* output_offsets, i64 const* counts, i64* spans{}",
                overflow ? ", char const* overflow" : ""),
    std::format("split_emit<matcher, {}, {}, {}>(worker_state, strings, output, output_offsets, "
                "counts, spans{});",
                limit,
                reverse,
                overflow,
                overflow ? ", overflow" : ""));
}

std::string make_span_cache_sample_kernel(
  bool offset64, bool split, std::int32_t slots, std::int32_t limit, std::string_view name)
{
  return entry(
    preamble(offset64, split ? matcher_abi::LIMITED_SPLIT : matcher_abi::CAPTURES),
    name,
    ", i32 samples, i32 capacity, u64* stats",
    std::format("sample<matcher, {}, {}, {}>(worker_state, strings, samples, capacity, stats);",
                split,
                std::ranges::max(slots, 2),
                limit));
}
}  // namespace cudf::strings::detail::regex_jit::codegen
