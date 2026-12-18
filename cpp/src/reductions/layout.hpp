/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cuda/cmath>

#include <algorithm>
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
    return {.alignment = std::max(alignment, other.alignment),
            .size      = cuda::round_up(size, other.alignment) + other.size};
  }

  /// @brief Returns this layout with tail padding added.
  constexpr layout aligned() const
  {
    return {.alignment = alignment, .size = cuda::round_up(size, alignment)};
  }
};

/// @brief Layout of type T.
template <typename T>
inline constexpr layout layout_of{.alignment = alignof(T), .size = sizeof(T)};

}  // namespace cudf::detail
