/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cudf/udf.hpp>

#include <rtcx/rtcx.hpp>

#define XXH_INLINE_ALL
#include <xxhash.h>

#include <cstring>
#include <optional>
#include <span>
#include <string>
#include <type_traits>

namespace cudf::detail {

struct xxhash_builder {
  xxhash_builder()
  {
    XXH3_INITSTATE(&_state);
    XXH3_128bits_reset(&_state);
  }

  explicit xxhash_builder(lto_fragments fragments) : xxhash_builder{} { add(fragments); }

  template <typename T>
    requires(std::is_integral_v<T> || std::is_enum_v<T> || std::is_same_v<T, __uint128_t>)
  void add(T const& value)
  {
    XXH3_128bits_update(&_state, &value, sizeof(value));
  }

  void add(lto_fragments fragments)
  {
    add(fragments.size());
    for (auto const& fragment : fragments) {
      add(fragment.type);
      add(fragment.data.size());
      XXH3_128bits_update(&_state, fragment.data.data(), fragment.data.size());
    }
  }

  template <typename T>
    requires(std::is_same_v<T, std::string>)
  void add(std::optional<T> const& symbol)
  {
    add(symbol.has_value());
    if (symbol.has_value()) {
      add(symbol->size());
      add(std::span<char const>{*symbol});
    }
  }

  void add(std::span<char const> input)
  {
    XXH3_128bits_update(&_state, input.data(), input.size());
  }

  void add(std::span<char const* const> inputs)
  {
    for (auto const* input : inputs) {
      XXH3_128bits_update(&_state, input, std::strlen(input));
      XXH3_128bits_update(&_state, "\0", 1);  // null terminator
    }
  }

  void add(std::span<rtcx::file_fragment const> file_fragments)
  {
    for (auto const& fragment : file_fragments) {
      XXH3_128bits_update(&_state, fragment.path, std::strlen(fragment.path));
      XXH3_128bits_update(&_state, "\0", 1);  // null terminator
    }
  }

  void add(std::span<rtcx::memory_fragment const> memory_fragments)
  {
    for (auto const& fragment : memory_fragments) {
      if (fragment.name != nullptr) {
        XXH3_128bits_update(&_state, fragment.name, std::strlen(fragment.name));
        XXH3_128bits_update(&_state, "\0", 1);  // null terminator
      } else {
        // The bytes are linked as the given type, so both identify an unnamed fragment.
        XXH3_128bits_update(&_state, &fragment.type, sizeof(fragment.type));
        XXH3_128bits_update(&_state, fragment.data.data(), fragment.data.size());
        XXH3_128bits_update(&_state, "\0", 1);  // null terminator
      }
    }
  }

  [[nodiscard]] rtcx::hash128 digest() const
  {
    auto const result = XXH3_128bits_digest(&_state);
    return {result.high64, result.low64};
  }

 private:
  XXH3_state_t _state;
};

}  // namespace cudf::detail
