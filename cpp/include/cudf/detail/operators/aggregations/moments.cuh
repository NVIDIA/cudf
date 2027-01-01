/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cudf/types.hpp>

#include <cuda/std/cmath>
#include <cuda/std/limits>
#include <cuda/std/optional>
#include <cuda/std/tuple>
#include <cuda/std/type_traits>

#include <nv/target>

namespace cudf::detail::ops::aggregations {

/// Second central moment callbacks shared by Row IR and native reductions.
template <typename ResultType>
struct moment2_state {
  using state_type = cuda::std::tuple<ResultType, ResultType, size_type>;

  CUDF_HOST_DEVICE static state_type init() { return {ResultType{0}, ResultType{0}, 0}; }

  CUDF_HOST_DEVICE static state_type merge(ResultType mean,
                                           ResultType m2,
                                           size_type m,
                                           ResultType other_mean,
                                           ResultType other_m2,
                                           size_type n)
  {
    if (m == 0) { return {other_mean, other_m2, n}; }
    if (n == 0) { return {mean, m2, m}; }
    if (!cuda::std::isfinite(mean) || !cuda::std::isfinite(other_mean)) {
      auto nan = cuda::std::numeric_limits<ResultType>::quiet_NaN();
      return {nan, nan, m + n};
    }
    auto delta         = other_mean - mean;
    auto inverse_count = [&]() -> ResultType {
      if constexpr (cuda::std::is_same_v<ResultType, float>) {
        NV_IF_TARGET(NV_IS_DEVICE,
                     (if (m + n <= (1 << 24)) { return __frcp_rn(static_cast<float>(m + n)); }))
      }
      NV_IF_ELSE_TARGET(NV_IS_DEVICE,
                        (return __drcp_rn(static_cast<double>(m + n));),
                        (return 1.0 / static_cast<double>(m + n);))
    }();
    auto delta_n = delta * inverse_count;
    return {mean + delta_n * n, m2 + other_m2 + delta * delta_n * m * n, m + n};
  }

  template <typename T>
  CUDF_HOST_DEVICE static state_type update(ResultType mean,
                                            ResultType m2,
                                            size_type count,
                                            T input)
  {
    return merge(mean, m2, count, static_cast<ResultType>(input), ResultType{0}, 1);
  }

  CUDF_HOST_DEVICE static auto finalize(ResultType, ResultType m2, size_type count)
  {
    return cuda::std::make_tuple(count != 0 ? cuda::std::optional<ResultType>{m2}
                                            : cuda::std::nullopt);
  }
};

}  // namespace cudf::detail::ops::aggregations
