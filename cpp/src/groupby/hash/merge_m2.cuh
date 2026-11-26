/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cudf/utilities/concepts.hpp>

#include <cub/block/block_reduce.cuh>
#include <cuda/std/cmath>
#include <cuda/std/limits>

namespace cudf::groupby::detail::hash {

template <cudf::concepts::arithmetic_not_bool T>
struct m2_state {
  double mean;
  double m2;
  T count;
};

template <cudf::concepts::arithmetic_not_bool T>
struct merge_m2 {
  // Merging the intermediate states is expensive: raking avoids the overlapping partial reductions
  // performed by the default warp-based block algorithm, and benchmarks as more performant.
  // Although this operator is commutative, cub::BLOCK_REDUCE_RAKING_COMMUTATIVE_ONLY
  // benchmarked as slower on B200.
  static constexpr auto block_reduce_algorithm = cub::BLOCK_REDUCE_RAKING;

  __device__ m2_state<T> operator()(m2_state<T> const& a, m2_state<T> const& b) const
  {
    // Avoid inf * 0 for empty partials and retain non-finite singleton M2.
    if (a.count == 0) { return b; }
    if (b.count == 0) { return a; }
    auto const count = a.count + b.count;
    auto const delta = b.mean - a.mean;
    // Non-finite inputs always yield a non-finite delta, so both non-finite and overflowing-delta
    // merges share one cold path while keeping results independent of merge order.
    if (!cuda::std::isfinite(delta)) {
      if (!cuda::std::isfinite(a.mean) || !cuda::std::isfinite(b.mean)) {
        auto constexpr nan = cuda::std::numeric_limits<double>::quiet_NaN();
        return {a.mean + b.mean, nan, count};
      }
      auto const rcp = __drcp_rn(static_cast<double>(count));
      return {a.mean * (a.count * rcp) + b.mean * (b.count * rcp),
              a.m2 + b.m2 + cuda::std::numeric_limits<double>::infinity(),
              count};
    }
    // This is the same merge operator as for whole-column reductions of M2. A rounded
    // reciprocal avoids both full division and a count-dependent lookup, including when
    // merging partials across chunks.
    auto const delta_n = delta * __drcp_rn(static_cast<double>(count));
    return {a.mean + delta_n * b.count, a.m2 + b.m2 + delta * delta_n * a.count * b.count, count};
  }
};

}  // namespace cudf::groupby::detail::hash
