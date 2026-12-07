/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file executor.cuh
 * @brief Shared CUDA runtime for generated regex matchers.
 *
 * Implements input decoding, predicates, anchors, execution algorithms, lookaround
 * evaluation, and span, count, replacement, and split operations.
 */
#pragma once

namespace d_regex_ir {

// Types.
using i8  = signed char;
using i16 = signed short;
using i32 = signed int;
using i64 = signed long long;
using u8  = unsigned char;
using u16 = unsigned short;
using u32 = unsigned int;
using u64 = unsigned long long;

static_assert(sizeof(i8) == 1);
static_assert(sizeof(i16) == 2);
static_assert(sizeof(i32) == 4);
static_assert(sizeof(i64) == 8);
static_assert(sizeof(u8) == 1);
static_assert(sizeof(u16) == 2);
static_assert(sizeof(u32) == 4);
static_assert(sizeof(u64) == 8);

// Enums.
enum class executor_kind : u8 {
  ITERATIVE_THOMPSON               = 0,
  STRING_OPERATIONS                = 1,
  WORD_RUN                         = 2,
  SINGLE_BYTE_LITERAL              = 3,
  PACKED_ASCII_LITERAL             = 4,
  PACKED_UTF8_LITERAL              = 5,
  UTF8_KMP_LITERAL                 = 6,
  GLUSHKOV                         = 7,
  STREAMING_PRIORITIZED_GLUSHKOV   = 8,
  DETERMINISTIC                    = 9,
  ASSERTION_AWARE_DETERMINISTIC    = 10,
  PRIORITIZED_DETERMINISTIC        = 11,
  TAGGED_PRIORITIZED_DETERMINISTIC = 12,
  BOOLEAN_ALTERNATION              = 13,
  TAGGED_LOOKAHEAD_DETERMINISTIC   = 14,
  CAPTURE_COMPOSITION              = 15,
  TAGGED_TABLE_DETERMINISTIC       = 16,
  POSITION_ORACLE                  = 17,
  EPSILON_FREE_NFA                 = 18,
  CONTEXT_DERIVATIVE               = 19,
  POINTED                          = 20,
};

enum class assertion_kind : u8 {
  BEGIN_INPUT       = 0,
  END_INPUT         = 1,
  WORD_BOUNDARY     = 2,
  NOT_WORD_BOUNDARY = 3,
  BEGIN_LINE        = 4,
  END_LINE          = 5,
  NONE              = 6
};

enum class string_operation_kind : u8 {
  BEGINS_WITH = 0,
  ENDS_WITH   = 1,
  ENDS_LINE   = 2,
  EQUALS      = 3,
  EQUALS_LINE = 4
};

enum class dispatch_status : i32 { EXHAUSTED = -1, ACCEPTED = -2 };

enum class ascii_run_kind : u8 { GENERAL = 0, ALL_ASCII = 1, EXCEPT_BYTE = 2 };

enum class builtin_character_kind : u8 { DIGIT = 0, WORD = 1, SPACE = 2 };

inline constexpr u32 transition_accept_mask      = 0x8000U;
inline constexpr u32 transition_stop_before_mask = 0x4000U;

enum class fixed_output_kind : u8 { BOOLEAN = 0, COUNT = 1, FIND = 2, FIND_BYTES = 3 };

enum class unicode_decoder_kind : u8 { SCALAR = 0, BUFFERED = 1 };

__device__ constexpr bool is_literal_executor(executor_kind kind)
{
  return kind == executor_kind::SINGLE_BYTE_LITERAL ||
         kind == executor_kind::PACKED_ASCII_LITERAL ||
         kind == executor_kind::PACKED_UTF8_LITERAL || kind == executor_kind::UTF8_KMP_LITERAL;
}

__device__ constexpr bool is_deterministic_executor(executor_kind kind)
{
  return kind == executor_kind::DETERMINISTIC ||
         kind == executor_kind::ASSERTION_AWARE_DETERMINISTIC ||
         kind == executor_kind::PRIORITIZED_DETERMINISTIC ||
         kind == executor_kind::TAGGED_PRIORITIZED_DETERMINISTIC;
}

namespace constants {
constexpr u32 byte_bits          = 8;
constexpr u32 u32_bits           = sizeof(u32) * byte_bits;
constexpr u32 u64_bits           = sizeof(u64) * byte_bits;
constexpr u32 u64_bit_index_mask = u64_bits - 1;
constexpr u32 byte_mask          = 0xffU;
constexpr u32 ascii_limit        = 0x80U;

constexpr i32 packed_bytes = sizeof(u64);

constexpr u64 packed_byte_ones      = 0x0101010101010101ULL;
constexpr u64 packed_byte_high_bits = 0x8080808080808080ULL;
constexpr u64 packed_byte_low_bits  = 0x7f7f7f7f7f7f7f7fULL;

}  // namespace constants

namespace utf8 {
constexpr u32 continuation_tag_mask     = 0xc0U;
constexpr u32 continuation_tag          = 0x80U;
constexpr u32 continuation_bits         = 6;
constexpr u32 continuation_payload_mask = 0x3fU;
constexpr u32 two_byte_lead_min         = 0xc2U;
constexpr u32 two_byte_lead_max         = 0xdfU;
constexpr u32 three_byte_lead_min       = 0xe0U;
constexpr u32 three_byte_lead_max       = 0xefU;
constexpr u32 four_byte_lead_min        = 0xf0U;
constexpr u32 four_byte_lead_max        = 0xf4U;
constexpr u32 two_byte_payload_mask     = 0x1fU;
constexpr u32 three_byte_payload_mask   = 0x0fU;
constexpr u32 four_byte_payload_mask    = 0x07U;
}  // namespace utf8

// Input.
__device__ __forceinline__ u32 trailing_zeroes(u64 value)
{
  return value == 0 ? constants::u64_bits : __ffsll(static_cast<i64>(value)) - 1;
}

template <typename Value>
__device__ __forceinline__ Value load_unaligned(char const* address)
{
  Value value;
  auto* bytes = reinterpret_cast<char*>(&value);
#pragma unroll
  for (u32 byte_index = 0; byte_index < sizeof(Value); ++byte_index) {
    bytes[byte_index] = address[byte_index];
  }
  return value;
}

struct input {
  char const* data;
  i64 size;

  __device__ __forceinline__ u32 byte(i64 position) const
  {
    return static_cast<u8>(data[position]);
  }

  template <bool Bytes>
  __device__ __forceinline__ i64 width(i64 position) const
  {
    if (position >= size) { return 0; }
    if constexpr (Bytes) { return 1; }
    auto first = byte(position);
    if (first < constants::ascii_limit) { return 1; }
    auto count = first >= utf8::two_byte_lead_min && first <= utf8::two_byte_lead_max       ? 2
                 : first >= utf8::three_byte_lead_min && first <= utf8::three_byte_lead_max ? 3
                 : first >= utf8::four_byte_lead_min && first <= utf8::four_byte_lead_max   ? 4
                                                                                            : 1;
    if (size - position < count) { return 1; }
    for (i32 byte_index = 1; byte_index < count; ++byte_index) {
      if ((byte(position + byte_index) & utf8::continuation_tag_mask) != utf8::continuation_tag) {
        return 1;
      }
    }
    return count;
  }

  struct decoded {
    u32 code_point;
    i64 width;
  };

  template <bool Bytes, bool FuseContinuationLoads = true>
  __device__ __forceinline__ decoded read(i64 position) const
  {
    if (position >= size) { return {0, 0}; }
    auto code_point = byte(position);
    if constexpr (Bytes) { return {code_point, 1}; }
    if (code_point < constants::ascii_limit) { return {code_point, 1}; }
    if constexpr (!FuseContinuationLoads) {
      auto count = width<false>(position);
      if (count == 1) { return {code_point, 1}; }
      code_point &= count == 2   ? utf8::two_byte_payload_mask
                    : count == 3 ? utf8::three_byte_payload_mask
                                 : utf8::four_byte_payload_mask;
      for (i64 byte_index = 1; byte_index < count; ++byte_index) {
        code_point = (code_point << utf8::continuation_bits) |
                     (byte(position + byte_index) & utf8::continuation_payload_mask);
      }
      return {code_point, count};
    } else {
      auto first_byte = code_point;
      auto count =
        first_byte >= utf8::two_byte_lead_min && first_byte <= utf8::two_byte_lead_max       ? 2
        : first_byte >= utf8::three_byte_lead_min && first_byte <= utf8::three_byte_lead_max ? 3
        : first_byte >= utf8::four_byte_lead_min && first_byte <= utf8::four_byte_lead_max   ? 4
                                                                                             : 1;
      if (count == 1 || size - position < count) { return {first_byte, 1}; }
      code_point &= count == 2   ? utf8::two_byte_payload_mask
                    : count == 3 ? utf8::three_byte_payload_mask
                                 : utf8::four_byte_payload_mask;
      // Validate and assemble from the same loads. Invalid sequences still consume one byte.
      for (i32 byte_index = 1; byte_index < count; ++byte_index) {
        auto continuation = byte(position + byte_index);
        if ((continuation & utf8::continuation_tag_mask) != utf8::continuation_tag) {
          return {first_byte, 1};
        }
        code_point = (code_point << utf8::continuation_bits) |
                     (continuation & utf8::continuation_payload_mask);
      }
      return {code_point, count};
    }
  }

  template <bool Bytes, bool FuseContinuationLoads = true>
  __device__ __forceinline__ decoded read_previous(i64 position, i64& previous_position) const
  {
    previous_position = position == 0 ? 0 : position - 1;
    if constexpr (!Bytes) {
      constexpr i64 max_utf8_bytes = 4;
      auto lower                   = position > max_utf8_bytes ? position - max_utf8_bytes : 0;
      while (previous_position > lower &&
             (byte(previous_position) & utf8::continuation_tag_mask) == utf8::continuation_tag) {
        --previous_position;
      }
    }
    auto character = read<Bytes, FuseContinuationLoads>(previous_position);
    if (position > 0 && character.width != position - previous_position) {
      // Match the forward decoder's one-byte fallback for malformed sequences.
      previous_position = position - 1;
      character         = read<Bytes, FuseContinuationLoads>(previous_position);
    }
    return character;
  }

  template <bool Bytes, bool FuseContinuationLoads = true>
  __device__ __forceinline__ u32 decode(i64 position) const
  {
    return read<Bytes, FuseContinuationLoads>(position).code_point;
  }

  template <bool Bytes>
  __device__ __forceinline__ i64 advance(i64 position) const
  {
    return position + width<Bytes>(position);
  }

  template <bool Bytes>
  __device__ __forceinline__ i64 previous(i64 position) const
  {
    if (position == 0) { return 0; }
    --position;
    if constexpr (!Bytes) {
      while (position > 0 &&
             (byte(position) & utf8::continuation_tag_mask) == utf8::continuation_tag) {
        --position;
      }
    }
    return position;
  }

  // Eight bytes must be available within this string. Match the original NVVM
  // unaligned load without reading before or beyond the row.
  template <bool AlignedWords, bool AlignShortRows = false>
  __device__ __forceinline__ u64 search_word(i64 position) const
  {
    constexpr i64 short_row_bytes = 256;
    constexpr u32 alignment_mask  = sizeof(u32) - 1;
    if constexpr (AlignedWords || AlignShortRows) {
      if (AlignedWords || size < short_row_bytes) {
        auto address  = reinterpret_cast<u64>(data + position);
        auto base     = reinterpret_cast<u64>(data);
        auto aligned  = address & ~u64{alignment_mask};
        auto offset   = static_cast<u32>(address & alignment_mask);
        auto required = offset == 0 ? 2U * sizeof(u32) : 3U * sizeof(u32);
        if (aligned >= base && aligned + required <= base + size) {
          auto* aligned_words = reinterpret_cast<u32 const*>(data + (aligned - base));
          auto first_word     = aligned_words[0];
          auto second_word    = aligned_words[1];
          if (offset == 0) {
            return static_cast<u64>(first_word) |
                   (static_cast<u64>(second_word) << constants::u32_bits);
          }
          auto third_word = aligned_words[2];
          auto shift      = offset * constants::byte_bits;
          return static_cast<u64>(__funnelshift_r(first_word, second_word, shift)) |
                 (static_cast<u64>(__funnelshift_r(second_word, third_word, shift))
                  << constants::u32_bits);
        }
      }
    }
    return load_unaligned<u64>(data + position);
  }

  template <bool AlignedWords = false, bool AlignShortRows = false>
  __device__ __forceinline__ i64 seek(i64 position, u32 needle) const
  {
    auto repeated = static_cast<u64>(needle) * constants::packed_byte_ones;
    while (size - position >= constants::packed_bytes) {
      auto differences = search_word<AlignedWords, AlignShortRows>(position) ^ repeated;
      auto candidates  = (differences - constants::packed_byte_ones) & ~differences &
                        constants::packed_byte_high_bits;
      while (candidates) {
        auto candidate = position + trailing_zeroes(candidates) / constants::byte_bits;
        // Subtraction can propagate a borrow into a neighboring byte.
        if (byte(candidate) == needle) { return candidate; }
        candidates &= candidates - 1;
      }
      position += constants::packed_bytes;
    }
    while (position < size && byte(position) != needle) {
      ++position;
    }
    return position;
  }

  template <bool AlignedWords = false>
  __device__ __forceinline__ i64 seek_pair(i64 position, u32 preceding, u32 needle) const
  {
    if (position < 1) { position = 1; }
    if (position >= size) { return size; }
    auto repeated          = static_cast<u64>(needle) * constants::packed_byte_ones;
    auto previous_repeated = static_cast<u64>(preceding) * constants::packed_byte_ones;
    while (size - position >= constants::packed_bytes) {
      auto word        = search_word<AlignedWords>(position);
      auto differences = word ^ repeated;
      auto candidates  = (differences - constants::packed_byte_ones) & ~differences &
                        constants::packed_byte_high_bits;
      if (candidates) {
        auto previous = (word << constants::byte_bits) | byte(position - 1);
        differences |= previous ^ previous_repeated;
        candidates = (differences - constants::packed_byte_ones) & ~differences &
                     constants::packed_byte_high_bits;
        // Borrow propagation can only mark bytes above an actual zero byte.
        // The first marked byte is therefore an exact pair match.
        if (candidates) { return position + trailing_zeroes(candidates) / constants::byte_bits; }
      }
      position += constants::packed_bytes;
    }
    while (position < size) {
      if (byte(position) == needle && byte(position - 1) == preceding) { return position; }
      ++position;
    }
    return size;
  }
};

__device__ __forceinline__ bool ascii_word(u32 code_point)
{
  return (code_point >= 'a' && code_point <= 'z') || (code_point >= 'A' && code_point <= 'Z') ||
         (code_point >= '0' && code_point <= '9') || code_point == '_';
}

template <bool Extended>
__device__ __forceinline__ bool newline(u32 code_point)
{
  return code_point == U'\n' || (Extended && (code_point == U'\r' || code_point == U'\u0085' ||
                                              code_point == U'\u2028' || code_point == U'\u2029'));
}

template <typename Pattern, bool ToggleLines, bool ToggleWords>
struct assertion_context : Pattern {
  static constexpr bool multiline = ToggleLines ? !Pattern::multiline : Pattern::multiline;

  __device__ __forceinline__ static bool is_word(u32 code_point)
  {
    if constexpr (!ToggleWords) {
      return Pattern::is_word(code_point);
    } else if constexpr (Pattern::ascii_word_classes) {
      return Pattern::unicode_word(code_point);
    } else {
      return ascii_word(code_point);
    }
  }
};

template <typename Pattern>
__device__ __forceinline__ bool assertion(
  input input_value, i64 position, assertion_kind kind, u32 before, u32 current, i64 current_width)
{
  if (kind == assertion_kind::BEGIN_INPUT) { return position == 0; }
  if (kind == assertion_kind::END_INPUT) { return position == input_value.size; }
  auto mid_crlf = Pattern::extended_newline && before == U'\r' && current == U'\n';
  if (kind == assertion_kind::WORD_BOUNDARY || kind == assertion_kind::NOT_WORD_BOUNDARY) {
    auto boundary = (position > 0 && Pattern::is_word(before)) !=
                    (position < input_value.size && Pattern::is_word(current));
    return kind == assertion_kind::WORD_BOUNDARY ? boundary : !boundary;
  }
  if (kind == assertion_kind::BEGIN_LINE) {
    return position == 0 ||
           (Pattern::multiline && newline<Pattern::extended_newline>(before) && !mid_crlf);
  }
  if (position == input_value.size) { return true; }
  if (!newline<Pattern::extended_newline>(current) || mid_crlf) { return false; }
  if (Pattern::multiline) { return true; }
  auto next = position + current_width;
  return next == input_value.size ||
         (Pattern::extended_newline && current == U'\r' &&
          input_value.template decode<Pattern::bytes, Pattern::fused_unicode_decode>(next) ==
            U'\n' &&
          input_value.template advance<Pattern::bytes>(next) == input_value.size);
}

template <typename Pattern>
__device__ __forceinline__ bool assertion(input input_value, i64 position, assertion_kind kind)
{
  auto previous = input_value.template previous<Pattern::bytes>(position);
  auto before =
    position > 0
      ? input_value.template decode<Pattern::bytes, Pattern::fused_unicode_decode>(previous)
      : 0;
  auto current = input_value.template read<Pattern::bytes, Pattern::fused_unicode_decode>(position);
  return assertion<Pattern>(input_value, position, kind, before, current.code_point, current.width);
}

__device__ __forceinline__ i64
append(char const* source, i64 begin, i64 end, char* output, i64 cursor)
{
  auto count = end - begin;
  if (output != nullptr && count > 0) {
    i64 chunk_offset = 0;
    for (; count - chunk_offset >= constants::packed_bytes;
         chunk_offset += constants::packed_bytes) {
      auto value  = load_unaligned<u64>(source + begin + chunk_offset);
      auto* bytes = reinterpret_cast<char const*>(&value);
#pragma unroll
      for (u32 byte_index = 0; byte_index < sizeof(value); ++byte_index) {
        output[cursor + chunk_offset + byte_index] = bytes[byte_index];
      }
    }
    for (; chunk_offset < count; ++chunk_offset) {
      output[cursor + chunk_offset] = source[begin + chunk_offset];
    }
  }
  return cursor + count;
}

// Sequential decoding keeps a row-bounded aligned window in registers. A character
// that crosses the window, or an unaligned row edge, uses the scalar decoder.
struct buffered_unicode_input {
  input input_value;
  u64 buffered_bytes  = 0;
  i32 remaining_bytes = 0;

  __device__ __forceinline__ input::decoded read(i64 position)
  {
    if (remaining_bytes == 0) {
      constexpr u64 alignment_mask = constants::packed_bytes - 1;
      auto address                 = reinterpret_cast<u64>(input_value.data + position);
      auto aligned_address         = address & ~alignment_mask;
      auto leading_bytes           = static_cast<i32>(address & alignment_mask);
      auto available_bytes         = constants::packed_bytes - leading_bytes;
      if (aligned_address >= reinterpret_cast<u64>(input_value.data) &&
          input_value.size - position >= available_bytes) {
        buffered_bytes = *reinterpret_cast<u64 const*>(aligned_address);
        buffered_bytes >>= constants::byte_bits * leading_bytes;
        remaining_bytes = available_bytes;
      }
    }
    if (remaining_bytes == 0) { return input_value.read<false, true>(position); }
    auto first_byte = static_cast<u32>(buffered_bytes & constants::byte_mask);
    auto width =
      first_byte < constants::ascii_limit                                                  ? 1
      : first_byte >= utf8::two_byte_lead_min && first_byte <= utf8::two_byte_lead_max     ? 2
      : first_byte >= utf8::three_byte_lead_min && first_byte <= utf8::three_byte_lead_max ? 3
      : first_byte >= utf8::four_byte_lead_min && first_byte <= utf8::four_byte_lead_max   ? 4
                                                                                           : 1;
    if (width > remaining_bytes) {
      remaining_bytes = 0;
      return input_value.read<false, true>(position);
    }
    auto code_point = first_byte;
    if (width > 1) {
      code_point &= width == 2   ? utf8::two_byte_payload_mask
                    : width == 3 ? utf8::three_byte_payload_mask
                                 : utf8::four_byte_payload_mask;
#pragma unroll 3
      for (i32 byte_index = 1; byte_index < width; ++byte_index) {
        auto continuation = static_cast<u32>(
          (buffered_bytes >> (constants::byte_bits * byte_index)) & constants::byte_mask);
        if ((continuation & utf8::continuation_tag_mask) != utf8::continuation_tag) {
          code_point = first_byte;
          width      = 1;
          break;
        }
        code_point = (code_point << utf8::continuation_bits) |
                     (continuation & utf8::continuation_payload_mask);
      }
    }
    buffered_bytes >>= constants::byte_bits * width;
    remaining_bytes -= width;
    return {code_point, width};
  }
};

// Reverse scans reuse aligned bytes for ASCII runs. Unicode characters and
// partial words at either row boundary retain the scalar decoder's behavior.
struct reverse_buffered_input {
  input text;
  u64 buffered_bytes = 0;
  i64 window_begin   = -1;

  template <bool Bytes, bool Fused>
  __device__ __forceinline__ input::decoded read(i64 position, i64& previous)
  {
    constexpr u64 alignment_mask = constants::packed_bytes - 1;
    auto const byte_position     = position - 1;
    if (window_begin < 0 || byte_position < window_begin ||
        byte_position - window_begin >= constants::packed_bytes) {
      auto const address = reinterpret_cast<u64>(text.data + byte_position);
      auto const aligned = address & ~alignment_mask;
      auto const start   = reinterpret_cast<u64>(text.data);
      window_begin       = -1;
      if (aligned >= start && aligned - start <= static_cast<u64>(text.size) &&
          static_cast<u64>(text.size) - (aligned - start) >= constants::packed_bytes) {
        buffered_bytes = *reinterpret_cast<u64 const*>(aligned);
        window_begin   = static_cast<i64>(aligned - start);
      }
    }
    if (window_begin >= 0) {
      auto const byte = static_cast<u32>(
        (buffered_bytes >> ((byte_position - window_begin) * constants::byte_bits)) &
        constants::byte_mask);
      if (Bytes || byte < constants::ascii_limit) {
        previous = byte_position;
        return {byte, 1};
      }
    }
    return text.template read_previous<Bytes, Fused>(position, previous);
  }
};

struct reverse_match_result {
  i64 count;
  i64 consumed;
  i64 begin;
  i64 end;
};

template <u32 Count, typename End>
__device__ __forceinline__ u32 interval_lower_bound(End const* ends, u32 code_point)
{
  u32 low  = 0;
  u32 high = Count;
  while (low < high) {
    auto mid = low + (high - low) / 2;
    if (ends[mid] < code_point) {
      low = mid + 1;
    } else {
      high = mid;
    }
  }
  return low;
}

template <builtin_character_kind Kind, bool Negated>
__device__ __forceinline__ static bool test_builtin_character(u32 code_point, char const* flags)
{
  constexpr u32 digit_mask = 4;
  constexpr u32 word_mask  = 15;
  constexpr u32 space_mask = 16;
  constexpr u32 mask       = Kind == builtin_character_kind::DIGIT  ? digit_mask
                             : Kind == builtin_character_kind::WORD ? word_mask
                                                                    : space_mask;
  bool positive;
  if (code_point < 128 && Kind != builtin_character_kind::SPACE) {
    if constexpr (Kind == builtin_character_kind::WORD) {
      positive = ((code_point | 32U) - 'a') < 26U || (code_point - '0') < 10U || code_point == '_';
    } else {
      positive = (code_point - '0') < 10U;
    }
  } else {
    u32 const bits = code_point < 0x10000 ? static_cast<u8>(flags[code_point]) : 0;
    positive       = (bits & mask) != 0;
  }
  if constexpr (Negated && Kind != builtin_character_kind::SPACE) {
    return !positive && code_point != '\n';
  } else {
    return Negated ? !positive : positive;
  }
}

// Pattern-independent mechanics; parameter packs retain compile-time indices and values.
template <u32 Count, typename First, typename End>
__device__ __forceinline__ bool in_codepoint_ranges(u32 code_point,
                                                    First const* firsts,
                                                    End const* ends)
{
  auto low = interval_lower_bound<Count>(ends, code_point);
  return low < Count && code_point >= firsts[low];
}

template <u32 Count, typename First, typename End>
__device__ __forceinline__ bool unicode_word(u32 code_point, First const* firsts, End const* ends)
{
  if (code_point < 128) { return ascii_word(code_point); }
  return in_codepoint_ranges<Count>(code_point, firsts, ends);
}

template <u32 Count, typename End, typename Class>
__device__ __forceinline__ u32 unicode_class(u32 code_point, End const* ends, Class const* classes)
{
  auto low = interval_lower_bound<Count>(ends, code_point);
  return low < Count ? classes[low] : 0;
}

template <u32... Slots>
__device__ __forceinline__ void whole_match_captures(i64* spans, i64 begin, i64 end)
{
  ((spans[Slots * 2] = begin, spans[Slots * 2 + 1] = end), ...);
}

// Consecutive slots use an offset; generated switches handle sparse mappings.
template <u32 First, u32 Count>
__device__ __forceinline__ u32 capture_slot_range(u32 index)
{
  return index < Count ? First + index : 0;
}

template <typename Value, u32 Offset, u64 Expected>
__device__ __forceinline__ bool packed_equal(input text, i64 pos)
{
  return load_unaligned<Value>(text.data + pos + Offset) == Expected;
}

template <typename Value, u32 Offset, u64 Expected>
struct packed_chunk {
  __device__ __forceinline__ static bool equal(input text, i64 pos)
  {
    return packed_equal<Value, Offset, Expected>(text, pos);
  }
};

template <bool Eager, typename... Chunks>
__device__ __forceinline__ bool packed_chunks(input text, i64 pos)
{
  if constexpr (Eager) {
    return (true & ... & Chunks::equal(text, pos));
  } else {
    return (true && ... && Chunks::equal(text, pos));
  }
}

template <u32 Size, bool Eager, typename... Chunks>
__device__ __forceinline__ bool bounded_literal(input text, i64 pos)
{
  if (pos < 0 || pos > text.size || text.size - pos < Size) { return false; }
  return packed_chunks<Eager, Chunks...>(text, pos);
}

template <typename Pattern, bool Nullable>
__device__ __forceinline__ bool pointed_boolean(input text)
{
  u64 marks    = 0;
  bool matched = Nullable;
  if (matched && !Pattern::require_end) { return true; }
  for (i64 pos = 0; pos < text.size;) {
    auto character  = text.read<Pattern::bytes, Pattern::fused_unicode_decode>(pos);
    auto predicates = Pattern::pointed_predicates(Pattern::classify(character.code_point));
    marks = Pattern::pointed_step(marks, predicates, Pattern::scan_input || pos == 0, matched);
    pos += character.width;
    if (matched && (!Pattern::require_end || pos == text.size)) { return true; }
    if (!Pattern::scan_input && !marks) { return false; }
  }
  return Pattern::require_end && matched;
}

template <typename Pattern, typename Attempt>
__device__ __forceinline__ bool simple_capture_search(input text, i64 search, Attempt attempt)
{
  for (auto start = search; start <= text.size;) {
    if (start < text.size && !Pattern::candidate_byte(text.byte(start))) {
      if constexpr (Pattern::prefix >= 0) {
        start = text.seek<Pattern::aligned_prefix_seek, !Pattern::aligned_prefix_seek>(
          start + 1, Pattern::prefix);
      } else {
        ++start;
      }
      continue;
    }
    if (attempt(start)) { return true; }
    if (!Pattern::scan_input || start == text.size) { return false; }
    if constexpr (Pattern::prefix >= 0) {
      start = text.seek<Pattern::aligned_prefix_seek, !Pattern::aligned_prefix_seek>(
        start + 1, Pattern::prefix);
    } else {
      start = text.advance<Pattern::bytes>(start);
    }
  }
  return false;
}

template <u32... Classes>
struct character_classes {
  __device__ __forceinline__ static bool contains(u32 cls) { return ((cls == Classes) || ...); }
};

struct tagged_run_result {
  i64 pos;
  i64 last;  // Start of the last consumed character, including multi-byte UTF-8.
  u32 cls;
  i64 width;
};

template <typename Pattern, typename Classes, u32... Forbidden>
__device__ __forceinline__ tagged_run_result tagged_run(input text, i64 pos, u32 cls, i64 width)
{
  i64 last = pos;
  for (;;) {
    if constexpr (sizeof...(Forbidden) <= 8) {
      while (text.size - pos >= 8) {
        auto word    = text.search_word<false>(pos);
        u64 bad      = word & 0x8080808080808080ULL;
        auto exclude = [&](u32 byte) {
          auto x = word ^ (static_cast<u64>(byte) * 0x0101010101010101ULL);
          bad |= (x - 0x0101010101010101ULL) & ~x & 0x8080808080808080ULL;
        };

        (exclude(Forbidden), ...);
        auto count = trailing_zeroes(bad) / 8;
        if (count == 0) { break; }
        last = pos + count - 1;
        pos += count;
        if (count < 8) { break; }
      }
    }
    if (pos == text.size) {
      cls   = Pattern::tagged_class_count;
      width = 0;
      break;
    }
    auto ch = text.read<Pattern::bytes, Pattern::fused_unicode_decode>(pos);
    cls     = Pattern::classify(ch.code_point);
    width   = ch.width;
    if (!Classes::contains(cls)) { break; }
    last = pos;
    pos += width;
  }
  return {pos, last, cls, width};
}

template <u64 Sources, u32 Amount>
struct wide_follow_shift {
  __device__ __forceinline__ static u64 apply(u64 state) { return (state & Sources) << Amount; }
};

template <u32 Bit, u64 Successors>
struct follow_exception {
  __device__ __forceinline__ static u64 apply(u64 state)
  {
    return (state & (1ULL << Bit)) != 0 ? Successors : 0ULL;
  }
};

template <typename... Terms>
__device__ __forceinline__ u64 follow_terms(u64 state)
{
  return (0ULL | ... | Terms::apply(state));
}

template <u32 Classes, u32 Contexts = 1>
__device__ __forceinline__ u32 transition_offset(u32 state, u32 cls, u32 context = 0)
{
  return (state * Contexts + context) * Classes + cls;
}

template <u32 Length>
struct literal_replacement {
  char const* data;

  __device__ __forceinline__ i64 apply(input, i64 const*, char* output, i64 cursor) const
  {
    return append(data, 0, Length, output, cursor);
  }
};

template <u32 Slot>
struct capture_replacement {
  __device__ __forceinline__ i64 apply(input text, i64 const* spans, char* output, i64 cursor) const
  {
    if constexpr (Slot != 0) {
      if (spans[Slot] < 0 || spans[Slot + 1] < spans[Slot]) { return cursor; }
    }
    return append(text.data, spans[Slot], spans[Slot + 1], output, cursor);
  }
};

template <typename... Tokens>
__device__ __forceinline__ i64
apply_replacement(input text, i64 const* spans, char* output, i64 cursor, Tokens... tokens)
{
  ((cursor = tokens.apply(text, spans, output, cursor)), ...);
  return cursor;
}

template <u32 First, u32 Last, u32 Class>
struct class_interval {
  __device__ __forceinline__ static u32 ascii(u32 code_point, u32 fallback)
  {
    return code_point - First <= Last - First ? Class : fallback;
  }

  __device__ __forceinline__ static u32 unicode(u32 code_point, u32 fallback)
  {
    return code_point <= Last ? Class : fallback;
  }
};

template <u32 Default, bool Unicode, typename... Intervals>
__device__ __forceinline__ u32 interval_classes(u32 code_point)
{
  u32 result = Default;
  if constexpr (Unicode) {
    ((result = Intervals::unicode(code_point, result)), ...);
  } else {
    ((result = Intervals::ascii(code_point, result)), ...);
  }
  return result;
}

// Policy.
// Defaults let a generated policy specify only the capabilities it needs.
struct policy {
  static constexpr bool bytes                      = false;
  static constexpr bool fused_unicode_decode       = true;
  static constexpr bool ascii_word_classes         = false;
  static constexpr bool multiline                  = false;
  static constexpr bool extended_newline           = false;
  static constexpr bool scan_input                 = false;
  static constexpr bool require_end                = false;
  static constexpr bool assertion_aware            = false;
  static constexpr u32 capture_slots               = 2;
  static constexpr u32 live_captures               = 0;
  static constexpr i32 prefix                      = -1;
  static constexpr assertion_kind accept_assertion = assertion_kind::NONE;
  static constexpr i64 fixed_match_bytes           = -1;
  static constexpr u32 initial_state               = 0;
  static constexpr u32 state_mask                  = transition_stop_before_mask - 1;
  static constexpr u32 dead_state                  = 0xffffU;
  static constexpr u32 restart_state               = dead_state;
  static constexpr u32 restart_cover_mask          = 0;
  static constexpr bool restart_cover_all          = false;
  static constexpr u32 assertion_mask              = 0;
  static constexpr u32 boundary_classes            = 1;
  static constexpr bool mandatory_filter           = false;
  static constexpr bool find_start_only            = false;
  static constexpr bool simple_capture             = false;
  static constexpr bool accepts_any_first          = false;
  static constexpr bool boolean_prefix_skip        = false;
  static constexpr bool aligned_prefix_seek        = true;

  __device__ __forceinline__ static bool is_word(u32 code_point) { return ascii_word(code_point); }

  __device__ __forceinline__ static bool start_byte(u32) { return true; }

  __device__ __forceinline__ static bool candidate_byte(u32) { return true; }
};

struct ascii_run_filter {
  ascii_run_kind kind;
  u32 excluded_byte;
};

template <typename Pattern>
__device__ __forceinline__ bool literal_find(input, i64, i64&, i64&);

template <typename Pattern>
__device__ __forceinline__ bool dfa_boolean(input);

template <typename Pattern, bool SingleCandidate = false>
__device__ __forceinline__ bool dfa_find(input, i64, i64&, i64&, i64*, i64* = nullptr);

template <typename Pattern>
__device__ __forceinline__ bool glushkov_boolean(input);

template <typename Pattern>
__device__ __forceinline__ bool glushkov_find(input, i64, i64&, i64&);

template <typename Pattern>
__device__ __forceinline__ bool thompson_run(input, i64, i64&, i64*, i64*);

// Literals.
template <typename Pattern>
__device__ __forceinline__ bool literal_find(input input_value, i64 start, i64& begin, i64& end)
{
  constexpr i64 hybrid_literal_row_bytes = 256;
  constexpr i64 hybrid_literal_min_bytes = 8;
  constexpr i64 hybrid_literal_max_bytes = 16;
  if constexpr (Pattern::kmp && Pattern::hybrid && Pattern::scan_input && !Pattern::require_end &&
                Pattern::literal_size >= hybrid_literal_min_bytes &&
                Pattern::literal_size <= hybrid_literal_max_bytes) {
    if (input_value.size >= hybrid_literal_row_bytes) {
      // UTF-8 leading bytes can be common throughout a row. Preserve the generated
      // selective pivot and its verification guard instead of always seeking byte zero.
      constexpr i32 candidate_offset = Pattern::pivot < 0 ? 0 : Pattern::pivot;
      auto position                  = start;
      auto needle                    = Pattern::literal_byte(candidate_offset);
      while (input_value.size - position >= Pattern::literal_size) {
        auto found = input_value.template seek<true>(position + candidate_offset, needle);
        if (found == input_value.size) { return false; }
        position = found - candidate_offset;
        if (input_value.size - position < Pattern::literal_size) { return false; }
        if (Pattern::literal_guard(input_value, position) &&
            Pattern::literal_at(input_value, position)) {
          begin = position;
          end   = position + Pattern::literal_size;
          return true;
        }
        ++position;
      }
      return false;
    }
  }
  if constexpr (Pattern::kmp) {
    if (Pattern::pivot < 0 || (Pattern::hybrid && input_value.size >= hybrid_literal_row_bytes)) {
      u32 matched = 0;
      for (auto pos = start; pos < input_value.size; ++pos) {
        auto value = input_value.byte(pos);
        while (matched && value != Pattern::literal_byte(matched)) {
          matched = Pattern::failure(matched - 1);
        }
        if (value == Pattern::literal_byte(matched)) { ++matched; }
        if (matched == Pattern::literal_size) {
          end   = pos + 1;
          begin = end - Pattern::literal_size;
          return true;
        }
      }
      return false;
    }
  }
  constexpr auto pivot = Pattern::pivot < 0 ? 0 : Pattern::pivot;
  auto pos             = start;
  bool const vector_seek =
    Pattern::vector_seek && input_value.size - start >= Pattern::seek_threshold;
  while (pos <= input_value.size && input_value.size - pos >= Pattern::literal_size) {
    if (vector_seek) {
      input searchable{input_value.data,
                       input_value.size - static_cast<i64>(Pattern::literal_size) + pivot + 1};
      auto found = [&] {
        if constexpr (!Pattern::kmp && pivot > 0) {
          return searchable.template seek_pair<true>(
            pos + pivot, Pattern::literal_byte(pivot - 1), Pattern::literal_byte(pivot));
        } else {
          return searchable.template seek<!Pattern::kmp>(pos + pivot, Pattern::literal_byte(pivot));
        }
      }();
      if (found == searchable.size) { return false; }
      pos = found - pivot;
      if (input_value.size - pos < Pattern::literal_size) { return false; }
    }
    bool matched;
    if constexpr (!Pattern::kmp && Pattern::literal_size == 2) {
      matched = (vector_seek || input_value.byte(pos + pivot) == Pattern::literal_byte(pivot)) &&
                Pattern::literal_guard(input_value, pos) &&
                Pattern::literal_candidate_at(input_value, pos);
    } else if constexpr (!Pattern::kmp && pivot > 0) {
      // Packed pair search already proved both bytes of the guard.
      matched = (vector_seek || (input_value.byte(pos + pivot) == Pattern::literal_byte(pivot) &&
                                 Pattern::literal_guard(input_value, pos))) &&
                Pattern::literal_at(input_value, pos);
    } else {
      matched = input_value.byte(pos + pivot) == Pattern::literal_byte(pivot) &&
                Pattern::literal_guard(input_value, pos) && Pattern::literal_at(input_value, pos);
    }
    if (matched) {
      begin = pos;
      end   = pos + Pattern::literal_size;
      return true;
    }
    ++pos;
  }
  return false;
}

// Strings.
template <typename Pattern, string_operation_kind Kind>
__device__ __forceinline__ bool string_boolean(input input_value)
{
  constexpr bool begins = Kind == string_operation_kind::BEGINS_WITH ||
                          Kind == string_operation_kind::EQUALS ||
                          Kind == string_operation_kind::EQUALS_LINE;
  constexpr bool ends = Kind != string_operation_kind::BEGINS_WITH;
  constexpr bool line =
    Kind == string_operation_kind::ENDS_LINE || Kind == string_operation_kind::EQUALS_LINE;
  auto matches = [&](i64 end) {
    if (end < Pattern::literal_size) { return false; }
    if constexpr (begins && ends) {
      if (end != Pattern::literal_size) { return false; }
    }
    return Pattern::literal_at(input_value, begins ? 0 : end - Pattern::literal_size);
  };
  if (matches(input_value.size)) { return true; }
  if constexpr (line) {
    return input_value.size > Pattern::literal_size &&
           input_value.byte(input_value.size - 1) == 10 && matches(input_value.size - 1);
  }
  return false;
}

template <typename Pattern>
__device__ __forceinline__ bool line_tail_find(input input_value, i64 search, i64& begin, i64& end)
{
  end = input_value.size;
  if (end > 0 && input_value.byte(end - 1) == 10) { --end; }
  auto start = end;
  while (start > 0 && input_value.byte(start - 1) != 10) {
    --start;
  }
  if (search > start) { start = search; }
  i64 literal_end;
  return literal_find<Pattern>({input_value.data, end}, start, begin, literal_end);
}

// Dfa.
template <typename Pattern>
__device__ __forceinline__ u32
boundary(input input_value, i64 position, u32 before, u32 current, i64 width)
{
  u32 context = 0;
  u32 bit     = 1;
  // Context classes pack only the assertion bits present in this machine.
  for (u32 kind = 0; kind < 6; ++kind) {
    if ((Pattern::assertion_mask & (1U << kind)) == 0) { continue; }
    if (assertion<Pattern>(
          input_value, position, static_cast<assertion_kind>(kind), before, current, width)) {
      context |= bit;
    }
    bit <<= 1;
  }
  return context;
}

template <typename Pattern>
__device__ __forceinline__ bool dfa_boolean(input input_value)
{
  auto state = Pattern::initial_state;
  if constexpr (!Pattern::assertion_aware && !Pattern::require_end &&
                Pattern::accept_assertion == assertion_kind::NONE) {
    if (state & transition_accept_mask) { return true; }
  }
  i64 pos                 = 0;
  u32 previous_code_point = 0;
  for (; pos < input_value.size;) {
    auto character  = input_value.template read<Pattern::bytes, Pattern::fused_unicode_decode>(pos);
    auto code_point = character.code_point;
    if constexpr (!Pattern::assertion_aware && Pattern::prefix >= 0) {
      if ((state & Pattern::state_mask) == (Pattern::initial_state & Pattern::state_mask) &&
          code_point < constants::ascii_limit && code_point != Pattern::prefix) {
        pos =
          input_value.template seek<Pattern::aligned_prefix_seek, !Pattern::aligned_prefix_seek>(
            pos + 1, Pattern::prefix);
        continue;
      }
    }
    if constexpr (Pattern::assertion_aware && Pattern::boolean_prefix_skip) {
      if ((state == (Pattern::initial_state & Pattern::state_mask) ||
           state == Pattern::dead_state) &&
          code_point != Pattern::boolean_seek_byte) {
        pos =
          input_value.template seek<Pattern::aligned_prefix_seek, !Pattern::aligned_prefix_seek>(
            pos + 1, Pattern::boolean_seek_byte);
        previous_code_point =
          input_value.template decode<Pattern::bytes, Pattern::fused_unicode_decode>(
            input_value.template previous<Pattern::bytes>(pos));
        continue;
      }
    }
    auto context =
      Pattern::assertion_aware
        ? boundary<Pattern>(input_value, pos, previous_code_point, code_point, character.width)
        : 0;
    auto encoded =
      Pattern::transition(state & Pattern::state_mask, Pattern::classify(code_point), context);
    previous_code_point = code_point;
    pos += character.width;
    state = Pattern::assertion_aware ? encoded & Pattern::state_mask : encoded;
    if constexpr (!Pattern::assertion_aware && !Pattern::scan_input) {
      if ((state & Pattern::state_mask) == Pattern::dead_state) { return false; }
    }
    if constexpr (!Pattern::require_end) {
      if ((encoded & transition_accept_mask) &&
          (Pattern::accept_assertion == assertion_kind::NONE ||
           assertion<Pattern>(input_value, pos, Pattern::accept_assertion))) {
        return true;
      }
    }
  }
  if constexpr (Pattern::assertion_aware) {
    return Pattern::boundary_accept(state,
                                    boundary<Pattern>(input_value, pos, previous_code_point, 0, 0));
  } else {
    return (state & transition_accept_mask) &&
           (Pattern::require_end || Pattern::accept_assertion != assertion_kind::NONE) &&
           (Pattern::accept_assertion == assertion_kind::NONE ||
            assertion<Pattern>(input_value, pos, Pattern::accept_assertion));
  }
}

// Replay only a failed candidate's prefix to locate the first start not covered
// by its residual. Successful candidates keep the original scalar fast path.
template <typename Pattern>
__device__ __forceinline__ i64 dfa_failure_resume(input text, i64 start, i64 failed_position)
{
  if constexpr (Pattern::restart_cover_all) {
    return failed_position;
  } else {
    auto state = Pattern::initial_state & Pattern::state_mask;
    auto pos   = start;
    while (pos < failed_position) {
      auto character = text.template read<Pattern::bytes, Pattern::fused_unicode_decode>(pos);
      auto encoded   = Pattern::transition_index(state * Pattern::class_count +
                                               Pattern::classify(character.code_point));
      state          = encoded & Pattern::state_mask;
      pos += character.width;
      if (!(Pattern::restart_cover_mask & (u32{1} << state))) { return pos; }
    }
    return failed_position;
  }
}

template <typename Pattern, bool SingleCandidate>
__device__ __forceinline__ bool dfa_find(
  input input_value, i64 search, i64& begin, i64& end, i64* captures, i64* next_search)
{
  if constexpr (SingleCandidate) { *next_search = input_value.size; }
  [[maybe_unused]] bool check_mandatory = true;
  for (auto start = search; start <= input_value.size;) {
    if (start < input_value.size && !Pattern::start_byte(input_value.byte(start))) {
      if constexpr (Pattern::start_filter_prefix >= 0) {
        start = input_value.seek(start + 1, Pattern::start_filter_prefix);
      } else if constexpr (Pattern::prefix >= 0) {
        start =
          input_value.template seek<Pattern::aligned_prefix_seek, !Pattern::aligned_prefix_seek>(
            start + 1, Pattern::prefix);
      } else {
        ++start;
      }
      continue;
    }
    auto state              = Pattern::initial_state;
    auto pos                = start;
    u32 previous_code_point = 0;
    if constexpr (Pattern::assertion_aware) {
      if (start > 0) {
        previous_code_point =
          input_value.template decode<Pattern::bytes, Pattern::fused_unicode_decode>(
            input_value.template previous<Pattern::bytes>(start));
      }
    }
    auto accepted = (state & transition_accept_mask) ? start : i64{-1};
    if constexpr (Pattern::find_start_only && !Pattern::assertion_aware) {
      if (accepted >= 0) {
        begin = start;
        end   = accepted;
        if constexpr (SingleCandidate) { *next_search = accepted; }
        return true;
      }
    }
    if constexpr (Pattern::tagged) {
      for (u32 slot = 0; slot < Pattern::live_captures; ++slot) {
        captures[Pattern::capture_slot(slot)] = -1;
      }
    }
    for (; pos < input_value.size;) {
      auto character =
        input_value.template read<Pattern::bytes, Pattern::fused_unicode_decode>(pos);
      auto code_point = character.code_point;
      auto context =
        Pattern::assertion_aware
          ? boundary<Pattern>(input_value, pos, previous_code_point, code_point, character.width)
          : 0;
      auto index = ((state & Pattern::state_mask) * Pattern::boundary_classes + context) *
                     Pattern::class_count +
                   Pattern::classify(code_point);
      auto encoded = Pattern::transition_index(index);
      if constexpr (Pattern::assertion_aware) {
        if (encoded & transition_accept_mask) {
          accepted = pos;
          if constexpr (Pattern::find_start_only) {
            begin = start;
            end   = pos;
            if constexpr (SingleCandidate) { *next_search = pos; }
            return true;
          }
        }
      } else if constexpr (!Pattern::find_start_only) {
        if (encoded & transition_stop_before_mask) { break; }
      }
      auto next = encoded & Pattern::state_mask;
      if (next == Pattern::dead_state) {
        // A restart state is inspected before advancing the candidate start.
        if constexpr (Pattern::assertion_aware) { state = next; }
        break;
      }
      if constexpr (Pattern::tagged) { Pattern::capture_transition(index, pos, captures); }
      previous_code_point = code_point;
      pos += character.width;
      state = next;
      if constexpr (!Pattern::assertion_aware) {
        if (encoded & transition_accept_mask) {
          accepted = pos;
          if constexpr (Pattern::find_start_only) {
            begin = start;
            end   = pos;
            if constexpr (SingleCandidate) { *next_search = pos; }
            return true;
          }
          if constexpr (Pattern::tagged) {
            Pattern::capture_accept(index, pos, captures);
            begin = start;
            end   = pos;
            if constexpr (SingleCandidate) { *next_search = pos; }
            return true;
          }
        }
      }
    }
    if constexpr (Pattern::assertion_aware) {
      if (pos == input_value.size &&
          Pattern::boundary_accept(
            state, boundary<Pattern>(input_value, pos, previous_code_point, 0, 0))) {
        accepted = pos;
      }
    }
    if (accepted != -1) {
      begin = start;
      end   = accepted;
      if constexpr (SingleCandidate) { *next_search = accepted; }
      return true;
    }
    if (start == input_value.size) { return false; }
    [[maybe_unused]] i64 resume = start;
    if constexpr (Pattern::restart_cover_mask != 0) {
      resume = dfa_failure_resume<Pattern>(input_value, start, pos);
    }
    if constexpr (SingleCandidate) {
      *next_search = Pattern::restart_cover_mask != 0 && resume > start
                       ? resume
                       : input_value.template advance<Pattern::bytes>(start);
      return false;
    }
    if constexpr (Pattern::restart_cover_mask != 0) {
      if (resume == input_value.size) { return false; }
    }
    if constexpr (Pattern::mandatory_filter) {
      // Preserve first-candidate successes before paying for a separate scan.
      // One failed candidate is sufficient to enable the filter; never rescan
      // the mandatory literal at every restart.
      if (check_mandatory) {
        check_mandatory = false;
        if (!Pattern::mandatory_present(input_value)) { return false; }
      }
    }
    if constexpr (Pattern::prefix >= 0) {
      auto base =
        state == Pattern::restart_state && pos > start && pos < input_value.size ? pos : start;
      start =
        input_value.template seek<Pattern::aligned_prefix_seek, !Pattern::aligned_prefix_seek>(
          base + 1, Pattern::prefix);
    } else {
      start = Pattern::restart_cover_mask != 0 && resume > start
                ? resume
                : input_value.template advance<Pattern::bytes>(start);
    }
  }
  return false;
}

// Glushkov.
template <typename Pattern>
__device__ __forceinline__ u64 priority_trim(u64 state)
{
  if constexpr (Pattern::accept_mask != 0 &&
                (Pattern::accept_mask & (Pattern::accept_mask - 1)) == 0) {
    // A singleton accept bit makes the priority prefix constant. Unsigned wrap
    // gives an all-ones mask for bit 63, preserving the highest-bit case.
    constexpr u64 priority_mask = Pattern::accept_mask + (Pattern::accept_mask - 1);
    return (state & Pattern::accept_mask) != 0 ? state & priority_mask : state;
  }
  auto accepts = state & Pattern::accept_mask;
  if (accepts == 0) { return state; }
  auto first = trailing_zeroes(accepts);
  return first == constants::u64_bit_index_mask ? state : state & ((u64{1} << (first + 1)) - 1);
}

template <typename Pattern>
__device__ __forceinline__ bool glushkov_boolean(input input_value)
{
  if constexpr (Pattern::mandatory_filter) {
    if (!Pattern::mandatory_present(input_value)) { return false; }
  }
  u64 state = 0;
  for (i64 pos = 0; pos < input_value.size;) {
    if constexpr (Pattern::scan_input && Pattern::glushkov_prefix >= 0) {
      if (state == 0 && input_value.byte(pos) != Pattern::glushkov_prefix) {
        pos = input_value.template seek<Pattern::aligned_prefix_seek>(pos + 1,
                                                                      Pattern::glushkov_prefix);
        if (pos == input_value.size) { return false; }
      }
    }
    auto character  = input_value.template read<Pattern::bytes, Pattern::fused_unicode_decode>(pos);
    auto code_point = character.code_point;
    auto seed       = Pattern::scan_input || pos == 0 ? Pattern::first_set : 0;
    state = (Pattern::follow(state) | seed) & Pattern::reach(Pattern::classify(code_point));
    pos += character.width;
    if constexpr (!Pattern::require_end) {
      if (state & Pattern::accept_mask) { return true; }
    } else if (state == 0) {
      return false;
    }
    // An anchored Boolean match cannot recover after its frontier dies.
    // Contains keeps injecting starts, so it must continue scanning.
    if constexpr (!Pattern::scan_input) {
      if (state == 0) { return false; }
    }
  }
  return Pattern::require_end && (state & Pattern::accept_mask) != 0;
}

template <typename Pattern>
__device__ __forceinline__ bool glushkov_find(input input_value, i64 search, i64& begin, i64& end)
{
  if (search >= input_value.size) { return false; }
  u64 state     = 0;
  i64 saved_end = -1;
  i64 window    = search;
  for (auto pos = search; pos < input_value.size;) {
    if constexpr (Pattern::fixed_match_bytes >= 0 && Pattern::glushkov_prefix >= 0) {
      if (state == 0 && saved_end == -1) { pos = input_value.seek(pos, Pattern::glushkov_prefix); }
      if (pos == input_value.size) { return false; }
    }
    auto character  = input_value.template read<Pattern::bytes, Pattern::fused_unicode_decode>(pos);
    auto code_point = character.code_point;
    auto raw        = (Pattern::follow(state) | (saved_end == -1 ? Pattern::first_set : 0)) &
               Pattern::reach(Pattern::classify(code_point));
    if (state == 0 && saved_end == -1) { window = pos; }
    pos += character.width;
    if ((raw & Pattern::accept_mask) && (!Pattern::require_end || pos == input_value.size)) {
      if constexpr (Pattern::fixed_match_bytes >= 0) {
        if (saved_end == -1) { saved_end = pos; }
      } else {
        saved_end = pos;
      }
    }
    state = priority_trim<Pattern>(raw);
    if (state == 0 && saved_end != -1) { break; }
  }
  if (saved_end == -1) { return false; }
  if constexpr (Pattern::fixed_match_bytes >= 0) {
    begin = saved_end - Pattern::fixed_match_bytes;
    end   = saved_end;
    return true;
  }
  // Recover the earliest start using the same prioritized automaton, without
  // reinjecting starts. Only the last live window from the streaming pass matters.
  for (auto start = window; start < saved_end;
       start      = input_value.template advance<Pattern::bytes>(start)) {
    state        = 0;
    i64 accepted = -1;
    for (auto pos = start; pos < input_value.size;) {
      auto character =
        input_value.template read<Pattern::bytes, Pattern::fused_unicode_decode>(pos);
      auto code_point = character.code_point;
      auto raw        = (Pattern::follow(state) | (pos == start ? Pattern::first_set : 0)) &
                 Pattern::reach(Pattern::classify(code_point));
      pos += character.width;
      if ((raw & Pattern::accept_mask) && (!Pattern::require_end || pos == input_value.size)) {
        accepted = pos;
      }
      state = priority_trim<Pattern>(raw);
      if (state == 0) { break; }
    }
    if (accepted != -1) {
      begin = start;
      end   = accepted;
      return true;
    }
  }
  return false;
}

// Runs.
template <typename Pattern, u32 State>
__device__ __forceinline__ i64 scan_ascii_run(input input_value, i64 pos)
{
  constexpr auto filter = Pattern::run_filter(State);
  if constexpr (filter.kind != ascii_run_kind::GENERAL) {
    // Peel at most seven bytes, then keep every wide load aligned and row-bounded.
    while (pos < input_value.size &&
           (reinterpret_cast<u64>(input_value.data + pos) & (constants::packed_bytes - 1))) {
      auto code_point = input_value.byte(pos);
      if (code_point >= constants::ascii_limit || !Pattern::run_predicate(State, code_point)) {
        return pos;
      }
      ++pos;
    }
  }
  while (input_value.size - pos >= constants::packed_bytes) {
    u64 characters;
    if constexpr (filter.kind == ascii_run_kind::GENERAL) {
      characters = input_value.template search_word<true>(pos);
    } else {
      characters = *reinterpret_cast<u64 const*>(input_value.data + pos);
    }
    bool matched;
    if constexpr (filter.kind != ascii_run_kind::GENERAL) {
      matched = (characters & constants::packed_byte_high_bits) == 0;
      if constexpr (filter.kind == ascii_run_kind::EXCEPT_BYTE) {
        auto differences =
          characters ^ (static_cast<u64>(filter.excluded_byte) * constants::packed_byte_ones);
        auto candidates = (differences - constants::packed_byte_ones) & ~differences &
                          constants::packed_byte_high_bits;
        matched &= candidates == 0;
      }
    } else {
      matched = true;
#pragma unroll
      for (u32 byte_index = 0; byte_index < constants::packed_bytes; ++byte_index) {
        auto code_point = static_cast<u32>((characters >> (byte_index * constants::byte_bits)) &
                                           constants::byte_mask);
        matched &= code_point < constants::ascii_limit && Pattern::run_predicate(State, code_point);
      }
    }
    if (!matched) { break; }
    pos += constants::packed_bytes;
  }
  while (pos < input_value.size) {
    auto code_point = input_value.byte(pos);
    if (code_point >= constants::ascii_limit || !Pattern::run_predicate(State, code_point)) {
      break;
    }
    ++pos;
  }
  return pos;
}

template <typename Pattern, typename StateWord>
__device__ __forceinline__ i64
scan_runs(input input_value, i64 pos, StateWord const* current, i64 count)
{
  if (count == 1) {
    auto state = static_cast<u32>(current[0]);
    while (pos < input_value.size) {
      auto code_point = input_value.byte(pos);
      if (code_point >= constants::ascii_limit || !Pattern::run_predicate(state, code_point)) {
        break;
      }
      ++pos;
    }
    return pos;
  }
  if constexpr (Pattern::multi_run) {
    constexpr i64 max_combined_runs = 8;
    if (count > max_combined_runs) { return pos; }
    u64 low  = ~u64{0};
    u64 high = ~u64{0};
    for (i64 capture_index = 0; capture_index < count; ++capture_index) {
      u64 next_low;
      u64 next_high;
      if (!Pattern::run_masks(
            static_cast<u32>(current[capture_index * (Pattern::live_captures + 1)]),
            next_low,
            next_high)) {
        return pos;
      }
      low &= next_low;
      high &= next_high;
    }
    while (pos < input_value.size) {
      auto code_point = input_value.byte(pos);
      if (code_point >= constants::ascii_limit ||
          (((code_point < constants::u64_bits ? low : high) >>
            (code_point & constants::u64_bit_index_mask)) &
           1U) == 0) {
        break;
      }
      ++pos;
    }
  }
  return pos;
}

// Thompson.
template <typename Pattern>
__device__ __forceinline__ bool mandatory_literal(input input_value)
{
  for (i64 pos = 0; pos <= input_value.size && input_value.size - pos >= Pattern::mandatory_size;
       ++pos) {
    if (Pattern::mandatory_at(input_value, pos)) { return true; }
  }
  return false;
}

// Dispatch callbacks are specialized by the generated Thompson switch. Records
// retain state ID plus only observable captures, with the original bounded layout.
template <bool HasCaptures>
struct record_word_type {
  using type = i64;
};

template <>
struct record_word_type<false> {
  using type = u32;
};

template <typename Pattern,
          typename RecordWord = typename record_word_type<(Pattern::live_captures != 0)>::type>
struct closure {
  using record_word = RecordWord;

  record_word* active;
  record_word* stack;
  record_word* next;
  u64* queued;
  i64* lookaround_storage     = nullptr;
  i64 depth                   = 0;
  i64 produced                = 0;
  static constexpr u32 record = Pattern::live_captures + 1;

  __device__ __forceinline__ void copy(record_word* target, record_word const* source, u32 state)
  {
    target[0] = state;
    if constexpr (Pattern::live_captures > 0) {
      if constexpr (Pattern::live_captures <= constants::u64_bits) {
        auto live = Pattern::capture_mask(state);
#pragma unroll
        for (u32 capture_index = 0; capture_index < Pattern::live_captures; ++capture_index) {
          if (live & (u64{1} << capture_index)) {
            target[capture_index + 1] = source[capture_index + 1];
          }
        }
      } else {
#pragma unroll
        for (u32 capture_index = 0; capture_index < Pattern::live_captures; ++capture_index) {
          target[capture_index + 1] = source[capture_index + 1];
        }
      }
    }
  }

  __device__ __forceinline__ void copy(record_word* target, record_word const* source)
  {
    copy(target, source, static_cast<u32>(source[0]));
  }

  __device__ __forceinline__ void push(u32 state)
  {
    auto* target = stack + depth++ * record;
    copy(target, active, state);
  }

  __device__ __forceinline__ void enqueue(u32 state)
  {
    auto mask  = u64{1} << (state & constants::u64_bit_index_mask);
    auto& word = queued[state / constants::u64_bits];
    if (word & mask) { return; }
    word |= mask;
    auto* target = next + produced++ * record;
    copy(target, active, state);
  }
};

template <typename Pattern>
__device__ constexpr bool reverse_execution()
{
  if constexpr (requires { Pattern::reverse; }) { return Pattern::reverse; }
  return false;
}

template <typename Pattern, typename RecordWord>
__device__ __forceinline__ bool thompson_run_words(
  input input_value, i64 start, i64& end, i64* captures, i64* storage)
{
  constexpr auto record = Pattern::live_captures + 1;
  using record_word     = RecordWord;
  auto* storage_bytes   = reinterpret_cast<u8*>(storage);
  auto* current         = reinterpret_cast<record_word*>(storage_bytes);
  auto* next =
    reinterpret_cast<record_word*>(storage_bytes + Pattern::frontier_words * sizeof(i64));
  auto* stack =
    reinterpret_cast<record_word*>(storage_bytes + u64{2} * Pattern::frontier_words * sizeof(i64));
  auto* active_bytes =
    storage_bytes +
    (u64{2} * Pattern::frontier_words + Pattern::closure_records * record) * sizeof(i64);
  auto* active = reinterpret_cast<record_word*>(active_bytes);
  auto* seen   = reinterpret_cast<u64*>(active_bytes + record * sizeof(i64));
  auto* queued = seen + Pattern::bitset_words;
  current[0]   = Pattern::entry;
  for (u32 capture_index = 0; capture_index < Pattern::live_captures; ++capture_index) {
    current[capture_index + 1] =
      captures == nullptr ? -1 : captures[Pattern::capture_slot(capture_index)];
  }
  i64 count  = 1;
  i64 pos    = start;
  bool found = false;
  for (;;) {
    pos                = Pattern::scan_run(input_value, pos, current, count);
    auto read_position = pos;
    auto character =
      input_value.template read<Pattern::bytes, Pattern::fused_unicode_decode>(read_position);
    if constexpr (reverse_execution<Pattern>()) {
      character = input_value.template read_previous<Pattern::bytes, Pattern::fused_unicode_decode>(
        pos, read_position);
    }
    auto code_point = character.code_point;
    for (u32 capture_index = 0; capture_index < Pattern::bitset_words; ++capture_index) {
      seen[capture_index] = queued[capture_index] = 0;
    }
    closure<Pattern, RecordWord> work{active, stack, next, queued};
    if constexpr (requires { Pattern::lookaround_storage_offset; }) {
      work.lookaround_storage = storage + Pattern::lookaround_storage_offset;
    }
    bool accepted = false;
    for (i64 seed = 0; seed < count && !accepted; ++seed) {
      work.copy(active, current + seed * record);
      work.depth  = 0;
      bool expand = true;
      while (expand) {
        auto state = static_cast<u32>(active[0]);
        auto mask  = u64{1} << (state & constants::u64_bit_index_mask);
        auto& word = seen[state / constants::u64_bits];
        i32 direct = static_cast<i32>(dispatch_status::EXHAUSTED);
        if ((word & mask) == 0) {
          word |= mask;
          direct = Pattern::dispatch(state, input_value, pos, code_point, work);
          if (direct == static_cast<i32>(dispatch_status::ACCEPTED)) {
            accepted = true;
            break;
          }
        }
        if (direct >= 0) {
          active[0] = direct;
          continue;
        }
        if (work.depth == 0) { break; }
        work.copy(active, stack + --work.depth * record);
      }
    }
    if (accepted) {
      found = true;
      end   = pos;
      if (captures != nullptr) {
        for (u32 capture_index = 0; capture_index < Pattern::live_captures; ++capture_index) {
          captures[Pattern::capture_slot(capture_index)] = active[capture_index + 1];
        }
      }
      if constexpr (requires { Pattern::accept_first; }) {
        if constexpr (Pattern::accept_first) { return true; }
      }
    }
    if (work.produced == 0) { return found; }
    count      = work.produced;
    auto* swap = current;
    current    = next;
    next       = swap;
    if constexpr (reverse_execution<Pattern>()) {
      pos = read_position;
    } else {
      pos += character.width;
    }
  }
}

template <typename Pattern>
__device__ __forceinline__ bool thompson_run(
  input input_value, i64 start, i64& end, i64* captures, i64* storage)
{
  if constexpr (Pattern::live_captures != 0) {
    // Captures store row-relative byte offsets and -1 for an unset slot.
    // A wide offsets column can still contain short rows, so establish this
    // bound from the individual row rather than the column's offset type.
    constexpr i64 maximum_compact_offset = static_cast<i64>(~u32{0} >> 1);
    if (input_value.size <= maximum_compact_offset) {
      return thompson_run_words<Pattern, i32>(input_value, start, end, captures, storage);
    }
  }
  return thompson_run_words<Pattern, typename closure<Pattern>::record_word>(
    input_value, start, end, captures, storage);
}

// Assertions are atomic: only the highest-priority successful path exports
// captures, and negative assertions never export speculative capture writes.
template <typename Parent, typename Assertion, bool Negative, typename Work>
__device__ __forceinline__ bool lookaround(input value, i64 pos, Work& work)
{
  constexpr bool observes_captures =
    !Negative && Parent::live_captures != 0 && Assertion::live_captures != 0;
  auto* captures = observes_captures ? work.lookaround_storage + Assertion::storage_words
                                     : static_cast<i64*>(nullptr);
  if constexpr (observes_captures) {
    for (u32 slot = 0; slot < Parent::capture_slots; ++slot) {
      captures[slot] = -1;
    }
    for (u32 index = 0; index < Parent::live_captures; ++index) {
      captures[Parent::capture_slot(index)] = work.active[index + 1];
    }
  }
  i64 end;
  auto matched = thompson_run<Assertion>(value, pos, end, captures, work.lookaround_storage);
  if constexpr (observes_captures) {
    if (matched) {
      for (u32 index = 0; index < Parent::live_captures; ++index) {
        work.active[index + 1] = captures[Parent::capture_slot(index)];
      }
    }
  }
  return Negative ? !matched : matched;
}

// Dispatch.
template <typename Pattern>
__device__ __forceinline__ bool find(input input_value,
                                     i64 search,
                                     i64& begin,
                                     i64& end,
                                     i64* captures,
                                     i64* external,
                                     char const* flags = nullptr)
{
  if constexpr (is_literal_executor(Pattern::executor)) {
    return literal_find<Pattern>(input_value, search, begin, end);
  } else if constexpr (Pattern::executor == executor_kind::STREAMING_PRIORITIZED_GLUSHKOV) {
    if constexpr (Pattern::repeated_builtin) {
      i64 run_begin = search;
      u32 count     = 0;
      for (auto pos = search; pos < input_value.size;) {
        auto character =
          input_value.template read<Pattern::bytes, Pattern::fused_unicode_decode>(pos);
        auto code_point = character.code_point;
        pos += character.width;
        if (Pattern::test_repeated_builtin(code_point, flags)) {
          if (++count == Pattern::repeat_count) {
            begin = run_begin;
            end   = pos;
            return true;
          }
        } else {
          count     = 0;
          run_begin = pos;
        }
      }
      return false;
    } else {
      return glushkov_find<Pattern>(input_value, search, begin, end);
    }
  } else if constexpr (Pattern::executor == executor_kind::TAGGED_LOOKAHEAD_DETERMINISTIC ||
                       Pattern::executor == executor_kind::CAPTURE_COMPOSITION ||
                       Pattern::executor == executor_kind::TAGGED_TABLE_DETERMINISTIC) {
    return Pattern::tagged_find(input_value, search, begin, end, captures);
  } else if constexpr (is_deterministic_executor(Pattern::executor)) {
    return dfa_find<Pattern>(input_value, search, begin, end, captures);
  } else if constexpr (Pattern::executor == executor_kind::WORD_RUN) {
    if constexpr (Pattern::ascii_word_classes) {
      for (auto pos = search; pos < input_value.size;) {
        if (!Pattern::is_word(input_value.byte(pos))) {
          if constexpr (!Pattern::scan_input) { return false; }
          ++pos;
          continue;
        }
        auto start = pos;
        do {
          ++pos;
        } while (pos < input_value.size && Pattern::is_word(input_value.byte(pos)));
        if (pos - start >= Pattern::minimum) {
          begin = start;
          end   = pos;
          return true;
        }
        if constexpr (!Pattern::scan_input) { return false; }
      }
      return false;
    }
    auto position = search;
    while (position < input_value.size) {
      auto character =
        input_value.template read<Pattern::bytes, Pattern::fused_unicode_decode>(position);
      auto start = position;
      u32 count  = 0;
      while (Pattern::is_word(character.code_point)) {
        ++count;
        position += character.width;
        if (position == input_value.size) { break; }
        character =
          input_value.template read<Pattern::bytes, Pattern::fused_unicode_decode>(position);
      }
      if (count >= Pattern::minimum) {
        begin = start;
        end   = position;
        return true;
      }
      if constexpr (!Pattern::scan_input) { return false; }
      // The decoded delimiter also supplies its width; never decode it again.
      position += character.width;
    }
    return false;
  } else if constexpr (Pattern::executor == executor_kind::STRING_OPERATIONS) {
    return Pattern::string_find(input_value, search, begin, end);
  } else {
    if (!Pattern::mandatory_present(input_value)) { return false; }
    if constexpr (Pattern::simple_capture) {
      constexpr i64 simple_capture_row_bytes = 256;
      if (input_value.size <= simple_capture_row_bytes) {
        return Pattern::simple_capture_find(input_value, search, begin, end, captures);
      }
    }
    alignas(alignof(i64))
      u8 local[(Pattern::external_workspace ? 1 : Pattern::storage_words) * sizeof(i64)];
    auto* storage = Pattern::external_workspace ? external : reinterpret_cast<i64*>(local);
    for (auto start = search; start <= input_value.size;) {
      if (start < input_value.size && !Pattern::candidate_byte(input_value.byte(start))) {
        if constexpr (Pattern::prefix >= 0) {
          start =
            input_value.template seek<Pattern::aligned_prefix_seek, !Pattern::aligned_prefix_seek>(
              start + 1, Pattern::prefix);
        } else {
          ++start;
        }
        continue;
      }
      if (thompson_run<Pattern>(input_value, start, end, captures, storage)) {
        begin = start;
        return true;
      }
      if (!Pattern::scan_input || start == input_value.size) { return false; }
      if constexpr (Pattern::prefix >= 0) {
        start =
          input_value.template seek<Pattern::aligned_prefix_seek, !Pattern::aligned_prefix_seek>(
            start + 1, Pattern::prefix);
      } else {
        start = input_value.template advance<Pattern::bytes>(start);
      }
    }
    return false;
  }
}

template <typename Pattern>
__device__ __forceinline__ u64
oracle_close(u32 module, bool reverse, u64 current, input text, i64 pos, u8 const* answers)
{
  u64 pending    = current;
  auto consuming = Pattern::oracle_consuming(module);
  while (pending) {
    auto state = static_cast<u32>(__ffsll(static_cast<i64>(pending)) - 1);
    auto bit   = u64{1} << state;
    pending &= pending - 1;
    u64 next = 0;
    if (!reverse) {
      if (!(consuming & bit) && Pattern::oracle_guard(module, state, text, pos, answers)) {
        next = Pattern::oracle_edges(module, state, false);
      }
    } else {
      auto sources = Pattern::oracle_edges(module, state, true) & ~consuming;
      while (sources) {
        auto source = static_cast<u32>(__ffsll(static_cast<i64>(sources)) - 1);
        sources &= sources - 1;
        if (Pattern::oracle_guard(module, source, text, pos, answers)) { next |= u64{1} << source; }
      }
    }
    pending |= next & ~current;
    current |= next;
  }
  return current;
}

template <typename Pattern>
__device__ __forceinline__ u64 oracle_step(u32 module, bool reverse, u64 current, u32 cp)
{
  auto consuming = Pattern::oracle_consuming(module);
  u64 candidates = current & consuming;
  if (reverse) {
    candidates = 0;
    while (current) {
      auto state = static_cast<u32>(__ffsll(static_cast<i64>(current)) - 1);
      current &= current - 1;
      candidates |= Pattern::oracle_edges(module, state, true);
    }
    candidates &= consuming;
  }
  u64 next = 0;
  while (candidates) {
    auto state = static_cast<u32>(__ffsll(static_cast<i64>(candidates)) - 1);
    candidates &= candidates - 1;
    if (Pattern::oracle_predicate(module, state, cp)) {
      next |= reverse ? u64{1} << state : Pattern::oracle_edges(module, state, false);
    }
  }
  return next;
}

// Assertion tables are bounded by bytes, but only decoded input boundaries are
// visited. Longer inputs use the original matcher without this prepass.
template <typename Pattern>
__device__ __forceinline__ bool position_oracle(input text, u8* storage)
{
  constexpr u32 boundaries = Pattern::oracle_max_bytes + 1;
  auto* positions          = reinterpret_cast<u16*>(storage);
  auto* answers            = storage + boundaries * sizeof(u16);
  u32 count                = 0;
  for (i64 pos = 0; pos < text.size;) {
    positions[count++] = static_cast<u16>(pos);
    pos                = text.template advance<Pattern::bytes>(pos);
  }
  positions[count] = static_cast<u16>(text.size);
  for (u32 module = 0; module + 1 < Pattern::oracle_modules; ++module) {
    u64 current  = 0;
    bool forward = Pattern::oracle_reverse(module);
    for (u32 step = 0; step <= count; ++step) {
      auto index = forward ? step : count - step;
      auto pos   = positions[index];
      current |= Pattern::oracle_accepting(module);
      current = oracle_close<Pattern>(module, true, current, text, pos, answers);
      answers[module * boundaries + pos] = (current & Pattern::oracle_entry(module)) != 0;
      if (step == count) { break; }
      auto character = text.template read<Pattern::bytes>(positions[forward ? index : index - 1]);
      current        = oracle_step<Pattern>(module, true, current, character.code_point);
    }
  }
  constexpr u32 root = Pattern::oracle_modules - 1;
  if constexpr (Pattern::oracle_root_derivative) {
    u32 state = 0;
    for (u32 index = 0; index <= count; ++index) {
      auto pos     = positions[index];
      auto context = Pattern::oracle_context(answers, pos);
      if (Pattern::oracle_nullable(state, context) && (!Pattern::require_end || pos == text.size)) {
        return true;
      }
      if (index == count) { break; }
      auto character = text.template read<Pattern::bytes>(pos);
      state = Pattern::oracle_transition(state, context, Pattern::classify(character.code_point));
      if (!Pattern::scan_input && state == Pattern::oracle_dead_state) { return false; }
    }
    return false;
  }
  u64 current = 0;
  for (u32 index = 0; index <= count; ++index) {
    auto pos = positions[index];
    if (Pattern::scan_input || index == 0) { current |= Pattern::oracle_entry(root); }
    current = oracle_close<Pattern>(root, false, current, text, pos, answers);
    if ((current & Pattern::oracle_accepting(root)) &&
        (!Pattern::require_end || pos == text.size)) {
      return true;
    }
    if (index == count || (!current && !Pattern::scan_input)) { break; }
    auto character = text.template read<Pattern::bytes>(pos);
    current        = oracle_step<Pattern>(root, false, current, character.code_point);
  }
  return false;
}

template <typename Pattern>
__device__ __forceinline__ bool boolean(input input_value, i64* workspace)
{
  // The generated transition proof includes every possible classifier result.
  // Empty input still follows the executor's original nullable-match policy.
  if constexpr (Pattern::accepts_any_first) {
    if (input_value.size > 0) { return true; }
  }

  if constexpr (Pattern::executor == executor_kind::POINTED) {
    return Pattern::pointed_boolean(input_value);
  } else if constexpr (Pattern::executor == executor_kind::EPSILON_FREE_NFA) {
    u64 current = 1;
    if ((current & Pattern::accept_mask) && !Pattern::require_end) { return true; }
    for (i64 pos = 0; pos < input_value.size;) {
      auto character =
        input_value.template read<Pattern::bytes, Pattern::fused_unicode_decode>(pos);
      auto cls = Pattern::classify(character.code_point);
      u64 next = 0;
      while (current) {
        auto state = static_cast<u32>(__ffsll(static_cast<i64>(current)) - 1);
        current &= current - 1;
        next |= Pattern::nfa_transition(state, cls);
      }
      pos += character.width;
      current = next;
      if ((current & Pattern::accept_mask) && (!Pattern::require_end || pos == input_value.size)) {
        return true;
      }
      if constexpr (Pattern::scan_input) {
        current |= 1;
      } else if (!current) {
        return false;
      }
    }
    return Pattern::require_end && (current & Pattern::accept_mask) != 0;
  } else if constexpr (Pattern::executor == executor_kind::GLUSHKOV) {
    if constexpr (requires { Pattern::wide_boolean(input_value); }) {
      return Pattern::wide_boolean(input_value);
    } else {
      return glushkov_boolean<Pattern>(input_value);
    }
  } else if constexpr (is_deterministic_executor(Pattern::executor)) {
    return dfa_boolean<Pattern>(input_value);
  } else if constexpr (Pattern::executor == executor_kind::STRING_OPERATIONS) {
    return Pattern::string_boolean(input_value);
  } else {
    i64 begin;
    i64 end;
    if constexpr (is_literal_executor(Pattern::executor) && !Pattern::scan_input) {
      return Pattern::literal_at(input_value, 0);
    }
    return find<Pattern>(input_value, 0, begin, end, nullptr, workspace);
  }
}

// Recover ordered nonoverlapping spans by bisecting their output ranks. Each
// level scans disjoint input intervals, bounding work by O(states * bytes *
// log(matches + 1)). The fixed-depth stack follows match ranks, not regex nesting.
// This is a cold materialization path; keep its stack out of ordinary matchers.
template <typename Pattern, typename Consumer>
__device__ __noinline__ void reverse_emit(
  input text, i64 total, i64 take, Consumer consume, i64 search = 0)
{
  struct frame {
    i64 search, limit, count, take, begin, end;
    u32 phase;
  };
  constexpr auto maximum_depth = sizeof(i64) * constants::byte_bits;
  frame stack[maximum_depth];
  u32 depth = 1;
  stack[0]  = {search, text.size, total, take, 0, 0, 0};
  while (depth) {
    auto& node      = stack[depth - 1];
    auto const left = node.take / 2;
    if (node.phase == 0) {
      auto result = Pattern::reverse_summary(text, node.search, node.limit, node.count - left);
      node.begin  = result.begin;
      node.end    = result.end;
      node.phase  = 1;
      if (left) {
        auto child     = frame{node.search, node.begin, left, left, 0, 0, 0};
        stack[depth++] = child;
        continue;
      }
    }
    if (node.phase == 1) {
      consume(node.begin, node.end);
      node.phase       = 2;
      auto const right = node.take - left - 1;
      if (right) {
        auto child     = frame{node.end, node.limit, node.count - left - 1, right, 0, 0, 0};
        stack[depth++] = child;
        continue;
      }
    }
    --depth;
  }
}

// Operations.
template <typename Pattern>
__device__ __forceinline__ bool captures(input input_value, i64 search, i64* output, i64* workspace)
{
  for (u32 capture_index = 0; capture_index < Pattern::capture_slots; ++capture_index) {
    output[capture_index] = -1;
  }
  i64 begin;
  i64 end;
  auto matched = find<Pattern>(input_value, search, begin, end, output, workspace);
  if (matched) {
    output[0] = begin;
    output[1] = end;
    Pattern::whole_captures(output, begin, end);
  }
  return matched;
}

template <typename Pattern, unicode_decoder_kind DecoderKind>
__device__ __forceinline__ i64 count_repeated_predicate(
  input input_value, i64 position, u32 run_length, i64 total, char const* flags)
{
  buffered_unicode_input reader{input_value};
  for (; position < input_value.size;) {
    auto character =
      DecoderKind == unicode_decoder_kind::BUFFERED
        ? reader.read(position)
        : input_value.template read<Pattern::bytes, Pattern::fused_unicode_decode>(position);
    position += character.width;
    if (Pattern::test_repeated_builtin(character.code_point, flags)) {
      if (++run_length == Pattern::repeat_count) {
        ++total;
        run_length = 0;
      }
    } else {
      run_length = 0;
    }
  }
  return total;
}

template <typename Pattern, typename CountWord = i64>
__device__ __forceinline__ i64 count(input input_value, i64* workspace, char const* flags = nullptr)
{
  if constexpr (Pattern::repeated_builtin) {
    if constexpr (Pattern::bytes || !Pattern::fused_unicode_decode) {
      return count_repeated_predicate<Pattern, unicode_decoder_kind::SCALAR>(
        input_value, 0, 0, 0, flags);
    }
    constexpr i64 buffered_row_bytes = 256;
    if (input_value.size < buffered_row_bytes) {
      return count_repeated_predicate<Pattern, unicode_decoder_kind::SCALAR>(
        input_value, 0, 0, 0, flags);
    }
    constexpr u32 scalar_prefix_characters = 16;
    i64 position                           = 0;
    u32 run_length                         = 0;
    i64 total                              = 0;
    // Count the prefix normally, carrying partial runs into the remaining scan.
    // Completed prefix matches retain the scalar path for dense inputs.
    for (u32 character_index = 0;
         character_index < scalar_prefix_characters && position < input_value.size;
         ++character_index) {
      auto character =
        input_value.template read<Pattern::bytes, Pattern::fused_unicode_decode>(position);
      position += character.width;
      if (Pattern::test_repeated_builtin(character.code_point, flags)) {
        if (++run_length == Pattern::repeat_count) {
          ++total;
          run_length = 0;
        }
      } else {
        run_length = 0;
      }
    }
    if (total != 0) {
      return count_repeated_predicate<Pattern, unicode_decoder_kind::SCALAR>(
        input_value, position, run_length, total, flags);
    }
    return count_repeated_predicate<Pattern, unicode_decoder_kind::BUFFERED>(
      input_value, position, run_length, total, flags);
  }
  if constexpr (Pattern::executor == executor_kind::SINGLE_BYTE_LITERAL && Pattern::scan_input &&
                !Pattern::require_end) {
    auto needle                  = Pattern::literal_byte(0);
    auto repeated                = static_cast<u64>(needle) * constants::packed_byte_ones;
    constexpr u64 alignment_mask = constants::packed_bytes - 1;
    i64 total                    = 0;
    i64 position                 = 0;
    while (position < input_value.size &&
           (reinterpret_cast<u64>(input_value.data + position) & alignment_mask)) {
      total += input_value.byte(position) == needle;
      ++position;
    }
    while (input_value.size - position >= constants::packed_bytes) {
      auto characters  = *reinterpret_cast<u64 const*>(input_value.data + position);
      auto differences = characters ^ repeated;
      // Exact zero-byte detection avoids borrow propagation into neighboring bytes.
      auto matching_bytes =
        ~(((differences & constants::packed_byte_low_bits) + constants::packed_byte_low_bits) |
          differences) &
        constants::packed_byte_high_bits;
      total += __popcll(matching_bytes);
      position += constants::packed_bytes;
    }
    while (position < input_value.size) {
      total += input_value.byte(position) == needle;
      ++position;
    }
    return total;
  }
  i64 total  = 0;
  i64 search = 0;
  i64 begin;
  i64 end;
  if constexpr (requires { Pattern::reverse_count(input_value); }) {
    if (input_value.size == 0) { return 0; }
    // One candidate preserves cheap successes. Its match end, or the position
    // following a failed candidate, safely cuts the suffix: reverse-count
    // eligibility excludes assertions, captures and empties. Never restart this
    // probe per match, which would permit quadratic global matching.
    i64 suffix;
    auto const prefix_count = dfa_find<Pattern, true>(input_value, 0, begin, end, nullptr, &suffix);
    input remaining{input_value.data + suffix, input_value.size - suffix};
    if constexpr (Pattern::mandatory_filter) {
      if (!prefix_count && remaining.size && !Pattern::mandatory_present(remaining)) { return 0; }
    }
    if constexpr (requires { Pattern::template reverse_count<CountWord>(remaining); }) {
      return prefix_count +
             (remaining.size ? Pattern::template reverse_count<CountWord>(remaining) : 0);
    } else {
      return prefix_count + (remaining.size ? Pattern::reverse_count(remaining) : 0);
    }
  }

  while (find<Pattern>(input_value, search, begin, end, nullptr, workspace, flags)) {
    ++total;
    if (end != begin) {
      search = end;
    } else {
      if (end == input_value.size) { break; }
      search = input_value.template advance<Pattern::bytes>(end);
    }
  }
  return total;
}

template <typename Pattern>
__device__ __forceinline__ i64 replace(input input_value, char* output, i64* workspace)
{
  i64 capture[Pattern::capture_slots];
  i64 search = 0;
  i64 copied = 0;
  i64 cursor = 0;
  if constexpr (requires { Pattern::reverse_summary(input_value, i64{0}, i64{0}, i64{0}); }) {
    auto const result = Pattern::reverse_summary(input_value, 0, input_value.size, output ? 1 : 0);
    if (output == nullptr) {
      return input_value.size + static_cast<i64>(Pattern::replacement_fixed_bytes) * result.count +
             (static_cast<i64>(Pattern::replacement_match_copies) - 1) * result.consumed;
    }
    auto emit = [&](i64 begin, i64 end) {
      cursor     = append(input_value.data, copied, begin, output, cursor);
      capture[0] = begin;
      capture[1] = end;
      cursor     = Pattern::replacement(input_value, capture, output, cursor);
      copied     = end;
    };
    if (result.count == 1) {
      emit(result.begin, result.end);
    } else if (result.count > 1) {
      reverse_emit<Pattern>(input_value, result.count, result.count, emit);
    }
    return append(input_value.data, copied, input_value.size, output, cursor);
  }
  while (captures<Pattern>(input_value, search, capture, workspace)) {
    auto begin = capture[0];
    auto end   = capture[1];
    cursor     = append(input_value.data, copied, begin, output, cursor);
    cursor     = Pattern::replacement(input_value, capture, output, cursor);
    copied     = end;
    if (begin != end) {
      search = end;
    } else {
      if (end == input_value.size) { break; }
      search = input_value.template advance<Pattern::bytes>(end);
    }
  }
  return append(input_value.data, copied, input_value.size, output, cursor);
}

template <typename Pattern>
__device__ __forceinline__ i64 split(input input_value,
                                     i64* spans,
                                     i64* workspace,
                                     i64 limit      = -1,
                                     i64 capacity   = -1,
                                     char* overflow = nullptr,
                                     i64 skip       = 0)
{
  i64 search = 0;
  i64 copied = 0;
  i64 count  = 0;
  i64 begin;
  i64 end;
  auto write = [&](i64 end) {
    if (spans == nullptr) { return; }
    if (capacity >= 0 && count >= capacity) {
      if (overflow != nullptr) { *overflow = 1; }
      return;
    }
    spans[2 * count]     = copied;
    spans[2 * count + 1] = end;
  };
  if constexpr (requires { Pattern::reverse_summary(input_value, i64{0}, i64{0}, i64{0}); }) {
    auto const result    = Pattern::reverse_summary(input_value, 0, input_value.size, 1);
    auto const remaining = result.count - skip;
    auto const matches   = limit > 0 && limit < remaining ? limit : remaining;
    if (spans == nullptr) { return matches + 1; }
    if (capacity >= 0 && matches + 1 > capacity) {
      if (overflow != nullptr) { *overflow = 1; }
    }
    auto const take = capacity >= 0 && capacity < matches ? capacity : matches;
    auto emit       = [&](i64 match_begin, i64 match_end) {
      write(match_begin);
      ++count;
      copied = match_end;
    };
    if (result.count == 1 && take == 1) {
      emit(result.begin, result.end);
    } else if (take > 0) {
      // Start immediately after the last discarded delimiter. Leave copied at
      // zero so the leading field includes the discarded part of the row.
      auto const start =
        skip == 0 ? i64{0}
                  : Pattern::reverse_summary(input_value, 0, input_value.size, remaining + 1).end;
      reverse_emit<Pattern>(input_value, remaining, take, emit, start);
    }
    write(input_value.size);
    return matches + 1;
  }
  while ((limit <= 0 || count < limit) &&
         find<Pattern>(input_value, search, begin, end, nullptr, workspace)) {
    if (skip > 0) {
      --skip;
    } else {
      write(begin);
      ++count;
      copied = end;
    }
    if (begin != end) {
      search = end;
    } else {
      if (end == input_value.size) { break; }
      search = input_value.template advance<Pattern::bytes>(end);
    }
  }
  write(input_value.size);
  return count + 1;
}
}  // namespace d_regex_ir
