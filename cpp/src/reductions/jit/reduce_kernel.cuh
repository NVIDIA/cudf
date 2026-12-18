/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cudf/column/column_device_view_base.cuh>
#include <cudf/detail/evaluation_status.hpp>
#include <cudf/detail/utilities/cuda.cuh>
#include <cudf/detail/utilities/grid_1d.cuh>
#include <cudf/errc.hpp>
#include <cudf/types.hpp>

#include <cuda/atomic>
#include <cuda/cmath>
#include <cuda/std/algorithm.min.h>
#include <cuda/std/cstdint>
#include <cuda/std/optional>
#include <cuda/std/tuple>
#include <cuda/std/type_traits>
#include <cuda/warp>

namespace cudf::jit {

namespace reduce {

template <typename... T>
using state = cuda::std::tuple<T...>;

enum class phase : int8_t {
  REDUCE     = 0,  ///< Update input rows and reduce them into block partials.
  GRID_MERGE = 1   ///< Merge block partials into the final reduction state.
};

template <bool NullAware,
          typename Inputs,
          typename FilterInputs,
          typename State,
          typename Filter,
          typename Update,
          typename... Context>
__device__ errc update_row(State& state,
                           column_device_view_core const* inputs,
                           column_device_view_core const* filter_inputs,
                           size_type row,
                           Filter&& filter,
                           Update&& update,
                           Context... context)
{
  if constexpr (!NullAware) {
    auto valid = [&]<typename... A> { return (A::is_valid(inputs, row) && ... && true); };
    if (!Inputs::map(valid)) { return errc::SUCCESS; }
  }

  auto load = [&]<typename Accessor>(column_device_view_core const* columns) {
    if constexpr (NullAware) {
      return Accessor::nullable_element(columns, row);
    } else {
      return Accessor::element(columns, row);
    }
  };

  bool selected     = false;
  auto filter_error = FilterInputs::map([&]<typename... A> {
    if constexpr (!NullAware) {
      if (!(A::is_valid(filter_inputs, row) && ... && true)) { return errc::SUCCESS; }
    }
    return filter(context..., row, &selected, load.template operator()<A>(filter_inputs)...);
  });

  if (!selected || filter_error != errc::SUCCESS) { return filter_error; }

  return Inputs::map([&]<typename... A> {
    return cuda::std::apply(
      [&](auto&... fields) {
        return update(context..., row, &fields..., load.template operator()<A>(inputs)...);
      },
      state);
  });
}

template <typename State, typename Merge, typename... Context>
__device__ errc merge(State& a, State const& b, Merge&& fn, Context&&... context)
{
  return cuda::std::apply(
    [&](auto&... targets) {
      return cuda::std::apply(
        [&](auto const&... sources) { return fn(context..., &targets..., sources...); }, b);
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

template <bool NullAware, typename Outputs, typename State, typename Finalize, typename... Context>
__device__ errc finalize(State const& state,
                         mutable_column_device_view_core const* __restrict__ outputs,
                         Finalize&& finalize,
                         Context&&... context)
{
  return Outputs::map([&]<typename... A> {
    auto values = [&] {
      if constexpr (NullAware) {
        return cuda::std::tuple{A::nullable_output_arg(outputs, 0)...};
      } else {
        return cuda::std::tuple{A::output_arg(outputs, 0)...};
      }
    }();

    auto err = cuda::std::apply(
      [&](auto const&... fields) {
        return finalize(context..., &cuda::std::get<A::index>(values)..., fields...);
      },
      state);

    auto assign = [&]<typename Out> {
      auto const& value = cuda::std::get<Out::index>(values);
      if constexpr (NullAware) {
        using value_type = typename cuda::std::remove_cvref_t<decltype(value)>::value_type;
        Out::assign(outputs, 0, value.value_or(value_type{}));
        Out::set_null_mask_word(outputs, 0, value.has_value());
      } else {
        Out::assign(outputs, 0, value);
      }
    };
    (assign.template operator()<A>(), ...);

    return err;
  });
}

}  // namespace reduce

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
__device__ void reduce_kernel(reduce::phase phase,
                              bool finalize_inline,
                              size_type num_rows,
                              column_device_view_core const* __restrict__ inputs,
                              column_device_view_core const* __restrict__ filter_inputs,
                              mutable_column_device_view_core const* __restrict__ outputs,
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

  auto init_error    = cuda::std::apply([&](auto&... fields) { return init(&fields...); }, local);
  auto thread_status = detail::evaluation_status::make(init_error, -1);

  auto start  = detail::grid_1d::global_thread_id();
  auto stride = detail::grid_1d::grid_stride();

  auto do_merge = [&](auto a, auto const& b) {
    auto error    = reduce::merge(a, b, merge);
    thread_status = cuda::std::min(thread_status, detail::evaluation_status::make(error, -1));
    return a;
  };

  for (auto row = start; row < num_rows; row += stride) {
    if (phase == reduce::phase::GRID_MERGE) {
      local = do_merge(local, partials[row]);
      continue;
    }

    auto error = reduce::update_row<NullAware, Inputs, FilterInputs>(
      local, inputs, filter_inputs, row, filter, update);
    thread_status = cuda::std::min(thread_status, detail::evaluation_status::make(error, row));
  }

  if constexpr (UseWarpReduce) {
    auto result = reduce::block_combine<BlockSize>(local, do_merge);

    if (threadIdx.x == 0) { results[blockIdx.x] = result; }
  } else {
    // Wide states spill registers with shuffles, so each block reduces in its own scratch slots.
    auto* block        = scratch + static_cast<size_t>(blockIdx.x) * BlockSize;
    block[threadIdx.x] = local;

    __syncthreads();

    for (int offset = BlockSize / 2; offset != 0; offset /= 2) {
      if (threadIdx.x < offset) {
        block[threadIdx.x] = do_merge(block[threadIdx.x], block[threadIdx.x + offset]);
      }

      __syncthreads();
    }

    if (threadIdx.x == 0) { results[blockIdx.x] = block[0]; }
  }

  // Thread zero wrote results[0] itself, so finalization needs no barrier.
  if (finalize_inline && threadIdx.x == 0) {
    auto error    = reduce::finalize<NullAware, Outputs>(results[0], outputs, finalize);
    thread_status = cuda::std::min(thread_status, detail::evaluation_status::make(error, -1));
  }

  if (thread_status == detail::evaluation_status::success) { return; }

  cuda::atomic_ref<detail::packed_evaluation_status, cuda::thread_scope_device>{*status}.fetch_min(
    thread_status, cuda::memory_order_relaxed);
}

}  // namespace cudf::jit
