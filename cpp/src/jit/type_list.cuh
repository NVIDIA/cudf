/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

namespace cudf {
namespace jit {

/**
 * @brief A list of types with some helper functions to operate on them.
 *
 */
template <typename... T>
struct type_list {
  static constexpr int size = sizeof...(T);

  template <typename Fn>
  static constexpr __device__ decltype(auto) map(Fn&& fn)
  {
    return fn.template operator()<T...>();
  }

  template <typename Fn>
  static constexpr __device__ void for_each(Fn&& fn)
  {
    (static_cast<void>(fn.template operator()<T>()), ...);
  }

  template <typename Fn>
  [[nodiscard]] static constexpr __device__ auto sum(Fn&& fn)
  {
    return (0 + ... + fn.template operator()<T>());
  }

  template <typename Fn>
  [[nodiscard]] static constexpr __device__ auto product(Fn&& fn)
  {
    return (1 * ... * fn.template operator()<T>());
  }

  template <typename Fn>
  [[nodiscard]] static constexpr __device__ bool all(Fn&& fn)
  {
    return (true && ... && fn.template operator()<T>());
  }

  template <typename Fn>
  [[nodiscard]] static constexpr __device__ bool any(Fn&& fn)
  {
    return (false || ... || fn.template operator()<T>());
  }
};

}  // namespace jit
}  // namespace cudf
