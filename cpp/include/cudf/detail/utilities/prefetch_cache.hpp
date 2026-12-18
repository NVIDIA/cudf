/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuda_runtime_api.h>

#include <array>
#include <chrono>
#include <cstddef>

namespace cudf::prefetch::detail {

/**
 * @brief Cache key identifying a managed-memory prefetch request.
 */
struct prefetch_key {
  void const* ptr{};
  std::size_t size{};
  cudaStream_t stream{};
  int device_id{};

  [[nodiscard]] bool operator==(prefetch_key const&) const noexcept = default;
};

/**
 * @brief Fixed-capacity thread-local FIFO cache with a monotonic TTL for prefetch deduplication.
 *
 * Suppresses redundant calls to cudaMemPrefetchAsync for the same `(ptr, size, stream, device_id)`
 * within `ttl` of the last successful submission. Cache hits do not refresh entry timestamps.
 */
class prefetch_cache {
 public:
  static constexpr std::size_t capacity = 16;
  static constexpr auto ttl             = std::chrono::milliseconds{20};
  using time_point                      = std::chrono::steady_clock::time_point;

  /**
   * @brief Returns true if `key` was inserted less than `ttl` before `now`.
   */
  [[nodiscard]] bool contains(prefetch_key const& key, time_point now) const noexcept
  {
    for (std::size_t i = 0; i < used_; ++i) {
      if (entries_[i].key == key) { return (now - entries_[i].timestamp) < ttl; }
    }
    return false;
  }

  /**
   * @brief Records `key` at `now`, updating in place if present or evicting the oldest FIFO slot.
   */
  void insert(prefetch_key const& key, time_point now) noexcept
  {
    for (std::size_t i = 0; i < used_; ++i) {
      if (entries_[i].key == key) {
        entries_[i].timestamp = now;
        if (used_ == capacity && i == next_slot_) { next_slot_ = (next_slot_ + 1) % capacity; }
        return;
      }
    }
    entries_[next_slot_] = entry{key, now};
    if (used_ < capacity) { ++used_; }
    next_slot_ = (next_slot_ + 1) % capacity;
  }

  /**
   * @brief Removes all cached entries.
   */
  void clear() noexcept
  {
    used_      = 0;
    next_slot_ = 0;
  }

 private:
  struct entry {
    prefetch_key key{};
    time_point timestamp{};
  };

  std::array<entry, capacity> entries_{};
  std::size_t used_{0};
  std::size_t next_slot_{0};
};

}  // namespace cudf::prefetch::detail
