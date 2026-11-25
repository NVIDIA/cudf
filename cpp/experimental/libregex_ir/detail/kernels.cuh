/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file kernels.cuh
 * @brief CUDA column-dispatch and output helpers for cuDF regex integration.
 *
 * Adapts string offsets and validity masks to matcher calls and implements
 * capture materialization, span caching, replacement, and split output.
 */
#pragma once

#include <libregex_ir/detail/pair.cuh>
#include <libregex_ir/executor.cuh>

namespace d_regex_ir {

inline constexpr i32 max_i32 = 0x7fffffff;

struct worker {
  i32 index;
  i32 end;
  char* workspace;

  __device__ worker(i32 worker_index,
                    char* scratch       = nullptr,
                    i32 begin           = 0,
                    i32 limit           = max_i32,
                    i64 workspace_bytes = 0)
    : index(worker_index),
      end(limit),
      workspace(scratch == nullptr ? nullptr : scratch + i64(worker_index) * workspace_bytes)
  {
    index += begin;
  }

  __device__ bool active(i32 rows) const { return index < rows && index < end; }
};

__device__ inline void store_size(void* output, i32 row, i64 size, i32* overflow)
{
  if (size > max_i32) { atomicMax(overflow, 1); }
  static_cast<i32*>(output)[row] = static_cast<i32>(size);
}

template <typename Offset>
struct column {
  char const* chars;
  Offset const* offsets;
  u32 const* mask;
  i32 row_offset;
  i32 rows;

  __device__ bool valid(i32 row) const
  {
    constexpr i32 mask_word_bits = 32;
    auto physical                = row + row_offset;
    return mask == nullptr ||
           (mask[physical / mask_word_bits] & (1u << (physical % mask_word_bits)));
  }

  __device__ input load(i32 row) const
  {
    auto physical = row + row_offset;
    return {chars + offsets[physical], i64(offsets[physical + 1]) - offsets[physical]};
  }

  __device__ string_pair pair(input input_value, i64 begin, i64 end) const
  {
    if (begin < 0 || end < begin) { return {nullptr, 0}; }
    return {end == begin ? reinterpret_cast<char const*>(offsets) : input_value.data + begin,
            i32(end - begin)};
  }
};

__device__ inline i64 advance(input input_value, i64 pos)
{
  auto strings = input_value.byte(pos);
  auto width   = (strings & 0xe0) == 0xc0   ? 2
                 : (strings & 0xf0) == 0xe0 ? 3
                 : (strings & 0xf8) == 0xf0 ? 4
                                            : 1;
  return pos + width < input_value.size ? pos + width : input_value.size;
}

__device__ inline i32 character_index(input input_value, i64 byte_offset)
{
  constexpr i64 packed_bytes    = sizeof(u64);
  constexpr u64 ascii_high_bits = 0x8080808080808080ULL;
  i32 count                     = 0;
  i64 position                  = 0;
  auto aligned_input = (reinterpret_cast<u64>(input_value.data) & (packed_bytes - 1)) == 0;
  while (byte_offset - position >= packed_bytes) {
    auto characters = aligned_input ? *reinterpret_cast<u64 const*>(input_value.data + position)
                                    : load_unaligned<u64>(input_value.data + position);
    if ((characters & ascii_high_bits) != 0) { break; }
    position += packed_bytes;
    count += packed_bytes;
  }
  // Keep the existing character-width behavior after the first non-ASCII block.
  for (; position < byte_offset; position = advance(input_value, position)) {
    ++count;
  }
  return count;
}

__device__ inline bool next(input input_value, i64 begin, i64 end, i64& search)
{
  if (begin != end) {
    search = end;
    return true;
  }
  if (end == input_value.size) { return false; }
  search = advance(input_value, end);
  return true;
}

template <typename Matcher, fixed_output_kind Kind, bool Builtin, typename Column>
__device__ void fixed(worker worker_state,
                      Column strings,
                      void* output,
                      char const* flags = nullptr)
{
  if (!worker_state.active(strings.rows)) { return; }
  auto row = worker_state.index;
  if constexpr (Kind == fixed_output_kind::BOOLEAN) {
    static_cast<char*>(output)[row] =
      strings.valid(row) &&
      Matcher::call(worker_state.workspace, strings.load(row).data, strings.load(row).size);
  } else if constexpr (Kind == fixed_output_kind::COUNT) {
    i64 value = 0;
    if (strings.valid(row)) {
      auto input_value = strings.load(row);
      if constexpr (Builtin) {
        value = Matcher::call(worker_state.workspace, input_value.data, input_value.size, flags);
      } else {
        value = Matcher::call(worker_state.workspace, input_value.data, input_value.size);
      }
    }
    static_cast<i32*>(output)[row] = i32(value);
  } else {
    i32 value = -1;
    if (strings.valid(row)) {
      auto input_value = strings.load(row);
      i64 spans[2];
      if (Matcher::call(worker_state.workspace, input_value.data, input_value.size, spans)) {
        value = character_index(input_value, spans[0]);
      }
    }
    static_cast<i32*>(output)[row] = value;
  }
}

template <typename Matcher, i32 Slots, i32 First, i32 Groups, bool ColumnMajor, typename Column>
__device__ void capture(worker worker_state, Column strings, string_pair* output)
{
  if (!worker_state.active(strings.rows)) { return; }
  auto row = worker_state.index;
  i64 spans[Slots];
  input input_value{};
  bool matched = false;
  if (strings.valid(row)) {
    input_value = strings.load(row);
    matched = Matcher::call(worker_state.workspace, input_value.data, input_value.size, 0, spans);
  }
  for (i32 group = 0; group < Groups; ++group) {
    auto slot  = 2 * (First + group + 1);
    auto index = ColumnMajor ? i64(group) * strings.rows + row : row;
    output[index] =
      matched ? strings.pair(input_value, spans[slot], spans[slot + 1]) : string_pair{nullptr, 0};
  }
}

template <i32 Slots>
__device__ void cache_match(i64* cache,
                            i32 row,
                            i32 count,
                            i32 capacity,
                            char* overflow,
                            i64 const* spans,
                            i32 cache_shift = 0)
{
  if ((static_cast<u32>(row) & ((u32{1} << cache_shift) - 1)) || count >= capacity) {
    overflow[row] = 1;
    return;
  }
  auto record = cache + (i64(row >> cache_shift) * capacity + count) * Slots;
  for (i32 slot = 0; slot < Slots; ++slot) {
    record[slot] = spans[slot];
  }
}

// Nonnegative 32-bit offsets bound each row's bytes and nonempty-match count.
// Positions and counters for wide-offset columns remain 64-bit.
template <typename Pattern, typename InputOffset, auto Fallback, typename... Args>
__device__ __forceinline__ i64
count_for_offsets(char* workspace, char const* data, i64 size, Args... args)
{
  input text{data, size};
  if constexpr (sizeof(InputOffset) == sizeof(i32) &&
                requires { Pattern::template reverse_count<i32>(text); }) {
    return count<Pattern, i32>(text, reinterpret_cast<i64*>(workspace), args...);
  } else {
    return Fallback(workspace, data, size, args...);
  }
}

template <typename Matcher>
inline constexpr bool reverse_enumeration =
  requires(input text) { Matcher::policy::reverse_summary(text, i64{0}, i64{0}, i64{0}); };

template <typename Matcher, i32 Slots, i32 Multiplier, bool Require, bool Cache, typename Column>
__device__ void enumeration_size(worker worker_state,
                                 Column strings,
                                 i32* sizes,
                                 char* validity,
                                 i64* cache      = nullptr,
                                 i32 capacity    = 0,
                                 char* overflow  = nullptr,
                                 i32 cache_shift = 0)
{
  if (!worker_state.active(strings.rows)) { return; }
  auto row   = worker_state.index;
  i32 count  = 0;
  bool valid = strings.valid(row);
  if (valid) {
    auto input_value = strings.load(row);
    i64 spans[Slots];
    if constexpr (reverse_enumeration<Matcher>) {
      using Pattern     = typename Matcher::policy;
      auto const result = Pattern::reverse_summary(input_value, 0, input_value.size, Cache ? 1 : 0);
      count             = static_cast<i32>(result.count);
      if constexpr (Cache) {
        bool const selected = (static_cast<u32>(row) & ((u32{1} << cache_shift) - 1)) == 0;
        if (!selected || count > capacity) {
          if (count) { overflow[row] = 1; }
        } else if (count) {
          for (i32 slot = 0; slot < Slots; ++slot) {
            spans[slot] = -1;
          }
          i32 index = 0;
          auto emit = [&](i64 begin, i64 end) {
            spans[0] = begin;
            spans[1] = end;
            Pattern::whole_captures(spans, begin, end);
            cache_match<Slots>(cache, row, index++, capacity, overflow, spans, cache_shift);
          };
          if (count == 1) {
            emit(result.begin, result.end);
          } else {
            reverse_emit<Pattern>(input_value, count, count, emit);
          }
        }
      }
    } else {
      i64 search = 0;
      while (
        Matcher::call(worker_state.workspace, input_value.data, input_value.size, search, spans)) {
        if constexpr (Cache) {
          cache_match<Slots>(cache, row, count, capacity, overflow, spans, cache_shift);
        }
        ++count;
        if (!next(input_value, spans[0], spans[1], search)) { break; }
      }
    }
  }
  sizes[row]    = count * Multiplier;
  validity[row] = valid && (!Require || count != 0);
}

template <typename Matcher, i32 Slots, i32 Groups, bool FindAll, bool OverflowOnly, typename Column>
__device__ void enumeration_emit(worker worker_state,
                                 Column strings,
                                 string_pair* output,
                                 i32 const* offsets,
                                 char const* overflow = nullptr)
{
  if (!worker_state.active(strings.rows) || !strings.valid(worker_state.index)) { return; }
  auto row = worker_state.index;
  if (offsets[row] == offsets[row + 1]) { return; }
  if constexpr (OverflowOnly) {
    if (!overflow[row]) { return; }
  }
  auto input_value = strings.load(row);
  i64 spans[Slots];
  i64 search = 0;
  i64 cursor = offsets[row];
  auto write = [&] {
    if constexpr (FindAll) {
      constexpr i32 slot = Groups == 0 ? 0 : 2;
      output[cursor++]   = strings.pair(input_value, spans[slot], spans[slot + 1]);
    } else {
      for (i32 group = 1; group <= Groups; ++group) {
        output[cursor++] = strings.pair(input_value, spans[group * 2], spans[group * 2 + 1]);
      }
    }
  };
  if constexpr (reverse_enumeration<Matcher>) {
    using Pattern          = typename Matcher::policy;
    constexpr auto divisor = !FindAll && Groups > 1 ? Groups : 1;
    auto const count       = (offsets[row + 1] - offsets[row]) / divisor;
    for (i32 slot = 0; slot < Slots; ++slot) {
      spans[slot] = -1;
    }
    auto emit = [&](i64 begin, i64 end) {
      spans[0] = begin;
      spans[1] = end;
      Pattern::whole_captures(spans, begin, end);
      write();
    };
    if (count == 1) {
      auto const result = Pattern::reverse_summary(input_value, 0, input_value.size, 1);
      emit(result.begin, result.end);
    } else {
      reverse_emit<Pattern>(input_value, count, count, emit);
    }
  } else {
    while (
      Matcher::call(worker_state.workspace, input_value.data, input_value.size, search, spans)) {
      write();
      if (!next(input_value, spans[0], spans[1], search)) { break; }
    }
  }
}

template <typename Matcher, bool Emit, typename OutOffset, typename Column>
__device__ void replace(worker worker_state,
                        Column strings,
                        void* output,
                        OutOffset const* offsets = nullptr,
                        i32* size_overflow       = nullptr)
{
  if (!worker_state.active(strings.rows)) { return; }
  auto row = worker_state.index;
  if constexpr (Emit) {
    if (offsets[row] == offsets[row + 1]) { return; }
    if (strings.valid(row)) {
      auto input_value = strings.load(row);
      Matcher::call(worker_state.workspace,
                    input_value.data,
                    input_value.size,
                    static_cast<char*>(output) + offsets[row]);
    }
  } else {
    i64 size = 0;
    if (strings.valid(row)) {
      auto input_value = strings.load(row);
      size = Matcher::call(worker_state.workspace, input_value.data, input_value.size, nullptr);
    }
    store_size(output, row, size, size_overflow);
  }
}

template <typename Matcher,
          typename Replacement,
          i32 Slots,
          i32 Limit,
          bool Emit,
          bool Cache,
          typename OutOffset,
          typename Column>
__device__ void limited_replace(worker worker_state,
                                Column strings,
                                void* output,
                                OutOffset const* offsets,
                                i64* cache,
                                i32 capacity,
                                char* overflow,
                                i32* counts,
                                i32* size_overflow,
                                i32 cache_shift = 0)
{
  if (!worker_state.active(strings.rows)) { return; }
  auto row = worker_state.index;
  if constexpr (Emit) {
    if (offsets[row] == offsets[row + 1]) { return; }
  }
  i64 cursor = 0;
  i64 copied = 0;
  i64 search = 0;
  i32 count  = 0;
  if (strings.valid(row)) {
    auto input_value  = strings.load(row);
    char* destination = Emit ? static_cast<char*>(output) + offsets[row] : nullptr;
    bool cached       = false;
    if constexpr (Emit && Cache) { cached = !overflow[row]; }
    i64 spans[Slots];
    while (count < Limit) {
      if (cached) {
        if (count >= counts[row]) { break; }
        auto record = cache + (i64(row >> cache_shift) * capacity + count) * Slots;
        for (i32 slot = 0; slot < Slots; ++slot) {
          spans[slot] = record[slot];
        }
      } else if (!Matcher::call(
                   worker_state.workspace, input_value.data, input_value.size, search, spans)) {
        break;
      }
      if constexpr (Cache && !Emit) {
        cache_match<Slots>(cache, row, count, capacity, overflow, spans, cache_shift);
      }
      cursor = append(input_value.data, copied, spans[0], destination, cursor);
      cursor = Replacement::apply(input_value, spans, destination, cursor);
      copied = spans[1];
      ++count;
      if (!next(input_value, spans[0], spans[1], search)) { break; }
    }
    cursor = append(input_value.data, copied, input_value.size, destination, cursor);
  }
  if constexpr (!Emit) {
    store_size(output, row, cursor, size_overflow);
    if constexpr (Cache) { counts[row] = count; }
  }
}

template <typename Matcher, i32 Limit, bool Cache, bool StridedCache, typename Column>
__device__ void split_size(worker worker_state,
                           Column strings,
                           i32* output,
                           i64* cache      = nullptr,
                           i32 capacity    = 0,
                           char* overflow  = nullptr,
                           i32 cache_shift = 0)
{
  if (!worker_state.active(strings.rows)) { return; }
  auto row  = worker_state.index;
  i64 count = 0;
  if (strings.valid(row)) {
    auto input_value = strings.load(row);
    bool const cached =
      Cache && (!StridedCache || (static_cast<u32>(row) & ((u32{1} << cache_shift) - 1)) == 0);
    if constexpr (Cache) {
      if (!cached) { overflow[row] = 1; }
    }
    auto const cache_row = StridedCache ? row >> cache_shift : row;
    auto spans           = cached ? cache + i64(cache_row) * (capacity + 1) * 2 : nullptr;
    count                = Matcher::call(worker_state.workspace,
                          input_value.data,
                          input_value.size,
                          spans,
                          Limit,
                          cached ? capacity + 1 : -1,
                          cached ? overflow + row : nullptr);
  }
  output[row] = i32(count);
}

template <typename Matcher, i32 Limit, bool Reverse, bool OverflowOnly, typename Column>
__device__ void split_emit(worker worker_state,
                           Column strings,
                           string_pair* output,
                           i32 const* effective,
                           i32 const* full,
                           i64* buffer,
                           char const* overflow = nullptr)
{
  if (!worker_state.active(strings.rows) || !strings.valid(worker_state.index)) { return; }
  auto row = worker_state.index;
  if constexpr (OverflowOnly) {
    if (!overflow[row]) { return; }
  }
  auto input_value = strings.load(row);
  auto spans       = buffer + i64(full[row]) * 2;
  Matcher::call(worker_state.workspace,
                input_value.data,
                input_value.size,
                spans,
                Reverse ? -1 : Limit,
                -1,
                nullptr);
  i32 field_count = effective[row + 1] - effective[row];
  i32 total       = full[row + 1] - full[row];
  for (i32 index = 0; index < field_count; ++index) {
    i32 source = Reverse && field_count < total && index != 0 ? total - field_count + index : index;
    auto begin = spans[source * 2];
    auto end   = spans[source * 2 + 1];
    if constexpr (Reverse) {
      if (field_count < total && index == 0) { end = spans[(total - field_count) * 2 + 1]; }
    } else {
      if (field_count < total && index == field_count - 1) { end = input_value.size; }
    }
    output[effective[row] + index] = strings.pair(input_value, begin, end);
  }
}

template <typename Matcher, bool Split, i32 Slots, i32 Limit, typename Column>
__device__ void sample(worker worker_state, Column strings, i32 samples, i32 capacity, u64* stats)
{
  if (!worker_state.active(samples)) { return; }
  auto row = i32((u64(worker_state.index) * strings.rows) / samples);
  if (!strings.valid(row)) { return; }
  auto input_value = strings.load(row);
  i64 count        = 0;
  if constexpr (Split) {
    count =
      Matcher::call(
        worker_state.workspace, input_value.data, input_value.size, nullptr, Limit, -1, nullptr) -
      1;
  } else {
    i64 spans[Slots];
    i64 search = 0;
    while (
      (Limit <= 0 || count < Limit) &&
      Matcher::call(worker_state.workspace, input_value.data, input_value.size, search, spans)) {
      ++count;
      if (count > capacity || !next(input_value, spans[0], spans[1], search)) { break; }
    }
  }
  atomicAdd(stats, 1ULL);
  atomicAdd(stats + 1, static_cast<u64>(input_value.size));
  atomicAdd(stats + 2, static_cast<u64>(count > capacity ? capacity + 1 : count));
  atomicAdd(stats + 3, static_cast<u64>(count > capacity));
  atomicMax(stats + 4, static_cast<u64>(count > capacity ? capacity + 1 : count));
}

template <typename Pattern, typename Column>
__device__ void warp_literal(Column strings, char* output)
{
  constexpr i32 warp_size           = 32;
  constexpr u32 full_warp_mask      = 0xffffffffu;
  constexpr i32 candidates_per_lane = sizeof(u32);
  constexpr u64 alignment_mask      = candidates_per_lane - 1;
  constexpr u32 byte_ones           = static_cast<u32>(constants::packed_byte_ones);
  constexpr u32 byte_high_bits      = static_cast<u32>(constants::packed_byte_high_bits);
  auto lane                         = threadIdx.x % warp_size;
  auto row                          = (threadIdx.x + blockDim.x * blockIdx.x) / warp_size;
  if (row >= strings.rows) { return; }
  bool found = false;
  if (strings.valid(row)) {
    auto text = strings.load(row);
    auto last = text.size - Pattern::size;
    bool hit  = lane <= last && text.byte(lane + Pattern::pivot) == Pattern::anchor &&
               Pattern::matches(text, lane);
    found = __any_sync(full_warp_mask, hit);
    if (!found && last >= warp_size) {
      // The prefix round covers the overlap introduced by aligning later loads.
      auto base = i64{warp_size} -
                  static_cast<i64>(reinterpret_cast<u64>(text.data + warp_size + Pattern::pivot) &
                                   alignment_mask);
      for (; !found && base <= last; base += warp_size * candidates_per_lane) {
        auto position = base + lane * candidates_per_lane;
        hit           = false;
        if (position <= last && text.size - position - Pattern::pivot >= candidates_per_lane) {
          auto word       = *reinterpret_cast<u32 const*>(text.data + position + Pattern::pivot);
          auto difference = word ^ (Pattern::anchor * byte_ones);
          auto candidates = (difference - byte_ones) & ~difference & byte_high_bits;
          if constexpr (Pattern::pivot > 0) {
            if (candidates) {
              auto previous =
                (word << constants::byte_bits) | text.byte(position + Pattern::pivot - 1);
              difference |= previous ^ (Pattern::previous_anchor() * byte_ones);
              candidates = (difference - byte_ones) & ~difference & byte_high_bits;
            }
          }
          while (candidates) {
            auto candidate = position + (__ffs(candidates) - 1) / constants::byte_bits;
            if (candidate <= last && Pattern::matches(text, candidate)) {
              hit = true;
              break;
            }
            // Subtraction can mark an adjacent byte too; the complete literal
            // comparison rejects those false positives before accepting a hit.
            candidates &= candidates - 1;
          }
        } else {
          for (i32 offset = 0; offset < candidates_per_lane && position + offset <= last;
               ++offset) {
            auto candidate = position + offset;
            if (text.byte(candidate + Pattern::pivot) == Pattern::anchor &&
                Pattern::matches(text, candidate)) {
              hit = true;
              break;
            }
          }
        }
        found = __any_sync(full_warp_mask, hit);
      }
    }
  }
  if (lane == 0) { output[row] = found; }
}

}  // namespace d_regex_ir
