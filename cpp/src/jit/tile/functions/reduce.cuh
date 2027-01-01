/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cudf/detail/evaluation_status.hpp>
#include <cudf/detail/utilities/cuda.cuh>

#include <cuda/std/cstdint>

namespace cudf::tile {

struct warp_reduce {
  enum class op : uint8_t { SUM = 0, MIN = 1, MAX = 2, PROD = 3 };

  // All lanes participate. Lane zero receives the reduced value.
  template <op Op, typename T>
  [[nodiscard]] static __device__ T run(T value)
  {
#pragma unroll
    for (int offset = detail::warp_size / 2; offset != 0; offset /= 2) {
      auto other = __shfl_down_sync(0xffff'ffffu, value, offset);

      if constexpr (Op == op::SUM) {
        value += other;
      } else if constexpr (Op == op::MIN) {
        value = other < value ? other : value;
      } else if constexpr (Op == op::MAX) {
        value = value < other ? other : value;
      } else {
        value *= other;
      }
    }

    return value;
  }

  static __device__ void sum(int64_t value, int64_t* __restrict__ output)
  {
    auto count = run<op::SUM>(static_cast<unsigned long long>(value));

    if (threadIdx.x % detail::warp_size == 0) {
      atomicAdd(reinterpret_cast<unsigned long long*>(output), count);
    }
  }

  static __device__ void null_count(int64_t thread_null_count, int64_t* __restrict__ output)
  {
    if (__all_sync(0xffff'ffffu, thread_null_count == 0)) { return; }

    sum(thread_null_count, output);
  }

  static __device__ void status(detail::packed_evaluation_status thread_status,
                                detail::packed_evaluation_status* __restrict__ status)
  {
    if (__all_sync(0xffff'ffffu, thread_status == detail::evaluation_status::success)) { return; }

    auto warp_status = run<op::MIN>(thread_status);

    if (threadIdx.x % detail::warp_size == 0) {
      atomicMin(reinterpret_cast<unsigned long long*>(status), warp_status);
    }
  }
};

}  // namespace cudf::tile
