/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cuda/std/optional>

namespace cudf::jit {

template <bool IsNullAware, typename T = bool>
struct predication {
  T value{false};

  [[nodiscard]] __device__ constexpr bool unwrap() const noexcept { return value; }
};

template <typename T>
struct predication<true, T> {
  cuda::std::optional<T> value{false};

  [[nodiscard]] __device__ constexpr bool unwrap() const noexcept { return value.value_or(false); }
};

}  // namespace cudf::jit
