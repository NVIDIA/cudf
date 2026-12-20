/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstddef>

namespace cudf::detail {

/**
 * @brief Size and alignment of an object, used to lay out structure fields on the host.
 */
struct [[nodiscard]] layout {
  std::size_t alignment = 1;  ///< Power-of-two alignment
  std::size_t size      = 0;  ///< Size without tail padding

  /// @brief Returns this layout with `other` appended at its next aligned offset.
  constexpr layout extend(layout const& other) const
  {
    return {.alignment = alignment > other.alignment ? alignment : other.alignment,
            .size      = realign(size, other.alignment) + other.size};
  }

  /// @brief Returns this layout with tail padding added.
  constexpr layout aligned() const
  {
    return {.alignment = alignment, .size = realign(size, alignment)};
  }

  constexpr bool operator==(layout const& other) const
  {
    return alignment == other.alignment && size == other.size;
  }

  constexpr bool operator!=(layout const& other) const { return !(*this == other); }

 private:
  static constexpr std::size_t realign(std::size_t size, std::size_t alignment)
  {
    return (size + alignment - 1) & ~(alignment - 1);
  }
};

/// @brief Layout of type T.
template <typename T>
inline constexpr layout layout_of{.alignment = alignof(T), .size = sizeof(T)};

}  // namespace cudf::detail
