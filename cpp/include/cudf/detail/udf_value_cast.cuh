/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cudf/utilities/export.hpp>

#include <cuda/std/bit>
#include <cuda/std/optional>
#include <cuda/std/type_traits>

namespace CUDF_EXPORT cudf {
namespace detail {

/**
 * @brief Converts a value between the physical storage type that kernels pass and the value type
 * of the UDF ABI, which have the same size.
 *
 * @tparam To The target type
 * @param from The value to convert
 * @return `from != 0` for a `bool` target, otherwise the value with the bits of `from`
 */
template <typename To, typename From>
__device__ constexpr To udf_value_cast(From const& from)
{
  if constexpr (cuda::std::is_same_v<To, bool>) {
    return from != From{};
  } else {
    return cuda::std::bit_cast<To>(from);
  }
}

/**
 * @brief Converts the value an optional holds, keeping an empty optional empty.
 *
 * @tparam To The target optional type
 * @param from The optional to convert
 * @return The converted optional
 */
template <typename To, typename From>
__device__ constexpr To udf_value_cast(cuda::std::optional<From> const& from)
{
  if (!from.has_value()) { return To{}; }
  return To{udf_value_cast<typename To::value_type>(*from)};
}

}  // namespace detail
}  // namespace CUDF_EXPORT cudf
