/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cudf/column/column_device_view_base.cuh>
#include <cudf/detail/accessors.cuh>
#include <cudf/detail/evaluation_status.hpp>
#include <cudf/detail/utilities/cuda.cuh>
#include <cudf/detail/utilities/grid_1d.cuh>
#include <cudf/errc.hpp>
#include <cudf/types.hpp>

#include <cuda/cmath>
#include <cuda/std/algorithm.min.h>
#include <cuda/std/array>
#include <cuda/std/cstdint>
#include <cuda/std/optional>
#include <cuda/std/tuple>
#include <cuda/std/type_traits>
#include <cuda/warp>

namespace cudf::detail {

enum class reduce_phase : int8_t {
  REDUCE     = 0,  ///< Update input rows and reduce them into block partials.
  GRID_MERGE = 1   ///< Merge block partials into the final reduction state.
};

template <typename... T>
using reduce_state = cuda::std::tuple<T...>;

template <bool NullAware,
          typename Inputs,
          typename FilterInputs,
          typename State,
          typename Filter,
          typename Update>
__device__ errc update_row(State& state,
                           encoded_column_device_view const* inputs,
                           bitmask_type const* varying,
                           encoded_column_device_view const* filter_inputs,
                           bitmask_type const* filter_inputs_varying,
                           int64_t row,
                           Filter&& filter,
                           Update&& update)
{
  auto index = [&]<typename A>(bitmask_type const* mask) {
    return codec::detail::test_mask(mask, A::index) ? row : 0;
  };
  if constexpr (!NullAware) {
    if (Inputs::any([&]<typename A> {
          return A::get(inputs)->is_null(index.template operator()<A>(varying));
        })) {
      return errc::SUCCESS;
    }
    if (FilterInputs::any([&]<typename A> {
          return A::get(filter_inputs)
            ->is_null(index.template operator()<A>(filter_inputs_varying));
        })) {
      return errc::SUCCESS;
    }
  }

  bool selected     = false;
  auto filter_error = FilterInputs::map([&]<typename... A> {
    return filter(
      &selected,
      A::get(filter_inputs)
        ->template get<NullAware>(index.template operator()<A>(filter_inputs_varying))...);
  });
  if (!selected || filter_error != errc::SUCCESS) { return filter_error; }
  return Inputs::map([&]<typename... A> {
    return cuda::std::apply(
      [&](auto&... fields) {
        return update(
          &fields...,
          A::get(inputs)->template get<NullAware>(index.template operator()<A>(varying))...);
      },
      state);
  });
}

template <typename State, typename Merge>
__device__ errc merge(State& a, State const& b, Merge&& fn)
{
  return cuda::std::apply(
    [&](auto&... targets) {
      return cuda::std::apply([&](auto const&... sources) { return fn(&targets..., sources...); },
                              b);
    },
    a);
}

template <int GroupSize, typename State, typename Merge>
  requires(cuda::is_power_of_two(GroupSize) && GroupSize <= detail::warp_size)
__device__ State warp_combine(State local, Merge&& merge, bool active)
{
  auto rank = threadIdx.x % GroupSize;
#pragma unroll
  for (int offset = GroupSize / 2; offset != 0; offset /= 2) {
    State other = cuda::device::warp_shuffle_down(local, offset).data;
    if (active && rank < offset) { local = merge(local, other); }
  }
  return local;
}

template <int BlockSize, typename State, typename Merge>
  requires(cuda::is_power_of_two(BlockSize) && BlockSize >= detail::warp_size &&
           BlockSize <= 1024 && cuda::std::is_trivially_copyable_v<State>)
__device__ State block_combine(State local, Merge&& merge)
{
  constexpr int warps = BlockSize / detail::warp_size;
  auto lane           = threadIdx.x % detail::warp_size;
  auto warp           = threadIdx.x / detail::warp_size;
  local               = warp_combine<detail::warp_size>(local, merge, true);

  if constexpr (warps > 1) {
    // Raw storage avoids constructing shared states. Only initialized warp leaders are read.
    __shared__ __align__(alignof(State)) char storage[warps * sizeof(State)];
    auto* leaders = reinterpret_cast<State*>(storage);

    if (lane == 0) { leaders[warp] = local; }

    __syncthreads();

    if (warp == 0) {
      if (lane < warps) { local = leaders[lane]; }

      local = warp_combine<warps>(local, merge, lane < warps);
    }
  }
  return local;
}

/// Combines one state per thread and returns the result in thread zero.
/// With scratch storage, callers must synchronize before the block reuses it.
template <int BlockSize, bool UseWarpReduce, typename State, typename Merge>
__device__ State block_combine(State local, State* __restrict__ scratch, Merge&& merge)
{
  if constexpr (UseWarpReduce) {
    return block_combine<BlockSize>(local, merge);
  } else {
    // Wide states spill registers with shuffles, so each block reduces in its own scratch slots.
    auto* states        = scratch + static_cast<size_t>(blockIdx.x) * BlockSize;
    states[threadIdx.x] = local;
    for (int offset = BlockSize / 2; offset != 0; offset /= 2) {
      __syncthreads();
      if (threadIdx.x < offset) {
        states[threadIdx.x] = merge(states[threadIdx.x], states[threadIdx.x + offset]);
      }
    }
    if (threadIdx.x == 0) { local = states[0]; }
    return local;
  }
}

template <bool Segmented, bool NullAware, typename Outputs, typename State, typename Finalize>
__device__ errc finalize(State const& state,
                         mutable_column_device_view_core const* __restrict__ outputs,
                         size_type* __restrict__ null_counts,
                         int64_t row,
                         Finalize&& finalize)
{
  return Outputs::map([&]<typename... A> {
    auto values = cuda::std::tuple{A::template get_output_arg<NullAware>(outputs, row)...};

    auto err = cuda::std::apply(
      [&](auto const&... fields) {
        return finalize(&cuda::std::get<A::index>(values)..., fields...);
      },
      state);

    Outputs::for_each([&]<typename Out> {
      auto const& value = cuda::std::get<Out::index>(values);
      if constexpr (NullAware) {
        using value_type = typename cuda::std::remove_cvref_t<decltype(value)>::value_type;
        Out::assign(outputs, row, value.value_or(value_type{}));
        null_counts[Out::index] += !value.has_value();
        if constexpr (Segmented) {
          // Segments can share a mask word. Bits start valid, so only null outputs need an atomic.
          if (!value.has_value()) { Out::column(outputs).set_null(row); }
        } else {
          Out::set_null_mask_word(outputs, 0, value.has_value());
        }
      } else {
        Out::assign(outputs, row, value);
      }
    });

    return err;
  });
}

__device__ inline void flush_null_count(size_type* total, size_type count)
{
  if (count != 0) { atomicAdd(total, count); }
}

__device__ inline void flush_status(packed_evaluation_status* status,
                                    packed_evaluation_status thread_status)
{
  if (thread_status != evaluation_status::success) { atomicMin(status, thread_status); }
}

/**
 * @brief Executes one phase of a user-defined scalar reduction.
 *
 * The `REDUCE` phase updates input rows and writes one partial state per block to `results`. The
 * `GRID_MERGE` phase merges `num_rows` partial states from `partials` the same way. With
 * `finalize_inline`, a single-block launch also finalizes `results[0]` into `outputs`.
 */
template <bool NullAware,
          typename Inputs,
          typename FilterInputs,
          typename Outputs,
          int BlockSize,
          bool UseWarpReduce,
          typename State,
          typename Init,
          typename Filter,
          typename Update,
          typename Merge,
          typename Finalize>
__device__ void reduce_kernel(reduce_phase phase,
                              bool finalize_inline,
                              int64_t num_rows,
                              encoded_column_device_view const* __restrict__ inputs,
                              bitmask_type const* __restrict__ varying,
                              encoded_column_device_view const* __restrict__ filter_inputs,
                              bitmask_type const* __restrict__ filter_inputs_varying,
                              mutable_column_device_view_core const* __restrict__ outputs,
                              size_type* __restrict__ null_counts,
                              State const* __restrict__ partials,
                              State* __restrict__ results,
                              State* __restrict__ scratch,
                              detail::packed_evaluation_status* __restrict__ status,
                              Init&& init,
                              Filter&& filter,
                              Update&& update,
                              Merge&& merge,
                              Finalize&& finalize)
{
  State local{};

  auto init_error = cuda::std::apply([&](auto&... fields) { return init(&fields...); }, local);
  auto thread_status =
    detail::evaluation_status::make(init_error, detail::evaluation_status::no_row);

  auto start  = detail::grid_1d::global_thread_id();
  auto stride = detail::grid_1d::grid_stride();

  auto do_merge = [&](auto a, auto const& b) {
    auto error    = detail::merge(a, b, merge);
    thread_status = cuda::std::min(
      thread_status, detail::evaluation_status::make(error, detail::evaluation_status::no_row));
    return a;
  };

  for (auto row = start; row < num_rows; row += stride) {
    if (phase == reduce_phase::GRID_MERGE) {
      local = do_merge(local, partials[row]);
      continue;
    }

    auto error = detail::update_row<NullAware, Inputs, FilterInputs>(
      local, inputs, varying, filter_inputs, filter_inputs_varying, row, filter, update);
    thread_status = cuda::std::min(
      thread_status, detail::evaluation_status::make(error, static_cast<size_type>(row)));
  }

  auto result = detail::block_combine<BlockSize, UseWarpReduce>(local, scratch, do_merge);
  if (threadIdx.x == 0) { results[blockIdx.x] = result; }

  // Thread zero wrote results[0] itself, so finalization needs no barrier.
  if (finalize_inline && threadIdx.x == 0) {
    auto error =
      detail::finalize<false, NullAware, Outputs>(results[0], outputs, null_counts, 0, finalize);
    thread_status = cuda::std::min(
      thread_status, detail::evaluation_status::make(error, detail::evaluation_status::no_row));
  }

  flush_status(status, thread_status);
}

}  // namespace cudf::detail
