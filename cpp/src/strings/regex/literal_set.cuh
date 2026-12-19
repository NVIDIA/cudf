/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cudf/detail/utilities/cuda_memcpy.hpp>
#include <cudf/detail/utilities/vector_factories.hpp>
#include <cudf/strings/string_view.cuh>
#include <cudf/types.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cuda/buffer>
#include <cuda/stream>

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <string>
#include <vector>

namespace cudf::strings::detail {

/**
 * @brief Device view of a set of literal strings, such as the alternatives of the pattern
 * `timeout|retry|cache`, for finding the leftmost-first match of any of them
 *
 * The literals are grouped by their first byte so only the literals that can match at a
 * position are compared. Within a group they keep their order in the pattern so the first
 * match found at a position is the one a regex alternation would choose.
 */
struct literal_set_device {
  char const* d_chars{};       ///< bytes of the literals, grouped by first byte
  int32_t const* d_offsets{};  ///< [count + 1] offsets of each literal into d_chars
  int32_t const* d_groups{};   ///< [257] index of the first literal starting with each byte

  /// Number of entries in d_groups: one per byte value plus the end
  static constexpr int32_t groups_size = 257;

  /**
   * @brief Returns the size in bytes of the first literal (in pattern order) that matches at
   * @p ptr, or 0 if none does
   *
   * @param ptr Position in a string to check
   * @param bytes Number of bytes from @p ptr to the end of the string
   */
  [[nodiscard]] __device__ size_type match_at(char const* ptr, size_type bytes) const
  {
    auto const first = static_cast<uint8_t>(*ptr);
    auto const end   = d_groups[first + 1];
    for (auto i = d_groups[first]; i < end; ++i) {
      auto const begin = d_offsets[i];
      auto const size  = d_offsets[i + 1] - begin;
      if (size > bytes) { continue; }
      auto const* lit = d_chars + begin;
      int32_t j       = 1;  // the first byte already matches
      while (j < size && lit[j] == ptr[j]) {
        ++j;
      }
      if (j == size) { return size; }
    }
    return 0;
  }

  /**
   * @brief Returns the byte position and size of the leftmost-first match in @p d_str at or
   * after byte position @p pos, or a size of 0 if there is no match
   */
  [[nodiscard]] __device__ cuda::std::pair<size_type, size_type> find(string_view d_str,
                                                                      size_type pos) const
  {
    auto const bytes = d_str.size_bytes();
    auto const* data = d_str.data();
    for (; pos < bytes; ++pos) {
      if (auto const size = match_at(data + pos, bytes - pos); size > 0) { return {pos, size}; }
    }
    return {bytes, 0};
  }
};

/**
 * @brief Owns the device memory for a literal_set_device
 */
class literal_set {
 public:
  /**
   * @brief Copies @p literals to the device
   *
   * @param literals Non-empty literal strings in pattern order
   * @param stream CUDA stream used for the copy
   * @param mr Memory resources; the temporary resource is used
   */
  literal_set(std::vector<std::string> const& literals,
              cuda::stream_ref stream,
              cudf::memory_resources mr)
    : _buffer(stream, mr.get_temporary_mr(), 0, cuda::no_init)
  {
    auto const count = static_cast<int32_t>(literals.size());
    // order the literals by first byte, keeping pattern order within each first byte
    std::vector<int32_t> order(count);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](auto lhs, auto rhs) {
      return static_cast<uint8_t>(literals[lhs].front()) <
             static_cast<uint8_t>(literals[rhs].front());
    });

    auto const chars_size = std::transform_reduce(
      literals.begin(), literals.end(), std::size_t{0}, std::plus<>{}, [](auto const& lit) {
        return lit.size();
      });
    auto const ints_size = (literal_set_device::groups_size + count + 1) * sizeof(int32_t);
    auto h_buffer        = cudf::detail::make_host_vector<char>(ints_size + chars_size, stream);
    auto* h_groups       = reinterpret_cast<int32_t*>(h_buffer.data());
    auto* h_offsets      = h_groups + literal_set_device::groups_size;
    auto* h_chars        = h_buffer.data() + ints_size;

    std::fill(h_groups, h_groups + literal_set_device::groups_size, 0);
    int32_t offset = 0;
    for (int32_t i = 0; i < count; ++i) {
      auto const& lit = literals[order[i]];
      h_offsets[i]    = offset;
      std::copy(lit.begin(), lit.end(), h_chars + offset);
      offset += static_cast<int32_t>(lit.size());
      ++h_groups[static_cast<uint8_t>(lit.front()) + 1];
    }
    h_offsets[count] = offset;
    std::partial_sum(h_groups, h_groups + literal_set_device::groups_size, h_groups);

    _buffer =
      cuda::device_buffer<char>(stream, mr.get_temporary_mr(), h_buffer.size(), cuda::no_init);
    cudf::detail::cuda_memcpy_async<char>(_buffer, h_buffer, stream);
    // h_buffer is released when this returns
    stream.sync();

    auto const* d_ints = reinterpret_cast<int32_t const*>(_buffer.data());
    _view              = literal_set_device{
      _buffer.data() + ints_size, d_ints + literal_set_device::groups_size, d_ints};
  }

  [[nodiscard]] literal_set_device view() const { return _view; }

 private:
  cuda::device_buffer<char> _buffer;
  literal_set_device _view{};
};

}  // namespace cudf::strings::detail
