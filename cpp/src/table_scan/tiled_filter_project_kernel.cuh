/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cudf/detail/accessors.cuh>
#include <cudf/detail/encoded_column_device_view.cuh>
#include <cudf/detail/evaluation_status.hpp>
#include <cudf/detail/utilities/cuda.cuh>
#include <cudf/detail/utilities/integer_utils.hpp>
#include <cudf/optional.hpp>

#include <cuda/std/algorithm.min.h>
#include <cuda/std/cstdint>
#include <cuda/std/tuple>

#include <jit/column_output.cuh>
#include <jit/predication.cuh>
#include <jit/tile/functions/exclusive_scan.cuh>
#include <jit/tile/functions/load_inputs.cuh>
#include <jit/tile/functions/pack_bools.cuh>
#include <jit/tile/functions/reduce.cuh>
#include <jit/tile/functions/scatter_bits.cuh>
#include <jit/tile/functions/selection_offsets.cuh>
#include <jit/tiled_column_view.cuh>
#include <jit/type_list.cuh>

namespace cudf::detail {

template <bool IsPredicateNullAware,
          bool IsProjectNullAware,
          typename PredicateInputs,
          typename Inputs,
          typename Outputs,
          typename Predicate,
          typename Project>
__device__ void tiled_filter_project_kernel(int64_t rows,
                                            int64_t rows_per_tile,
                                            int64_t first_row,
                                            int64_t output_offset,
                                            int64_t output_capacity,
                                            encoded_column_device_view const* __restrict__ inputs,
                                            uint32_t const* __restrict__ varying,
                                            column_tile const* __restrict__ tile,
                                            column_output* __restrict__ outputs,
                                            tile::exclusive_scan<int64_t>::state_type prefix_state,
                                            int64_t* __restrict__ tile_counter,
                                            int64_t* __restrict__ num_selected,
                                            packed_evaluation_status* __restrict__ status,
                                            int64_t scratch_offset,
                                            Predicate&& predicate,
                                            Project&& project)
{
  using prefix = tile::exclusive_scan<int64_t>;
  extern __shared__ __align__(16) char shared[];
  __shared__ int64_t index;

  if (threadIdx.x == 0) {
    index = atomicAdd(reinterpret_cast<unsigned long long*>(tile_counter), 1ULL);
  }

  __syncthreads();

  auto local_first = index * rows_per_tile;
  auto first       = first_row + local_first;
  auto count       = cuda::std::min<int64_t>(rows_per_tile, rows - local_first);

  constexpr auto temporary_bytes =
    cuda::std::max(sizeof(prefix::shmem), sizeof(tile::selection_offsets::shmem));

  auto words = div_rounding_up_safe<int64_t>(rows_per_tile, warp_size);

  auto* selections = reinterpret_cast<bitmask_type*>(shared + temporary_bytes);

  auto offsets_offset =
    round_up_safe<int64_t>(temporary_bytes + words * sizeof(bitmask_type), alignof(int64_t));
  auto* offsets = reinterpret_cast<int64_t*>(shared + offsets_offset);
  auto* scratch = shared + scratch_offset;

  auto load_columns = [&]<bool Evaluate>() {
    Inputs::for_each([&]<typename A>() {
      constexpr bool evaluated =
        PredicateInputs::any([&]<typename E>() { return A::index == E::index; });

      if constexpr (Evaluate ? evaluated : !evaluated) {
        tile::load_inputs<jit::type_list<A>>::run(
          inputs, varying, tile, first, count, shared, scratch, true, true);
      }
    });
  };

  load_columns.template operator()<true>();

  auto column = [&]<typename Accessor>() {
    return tiled_column_view<typename Accessor::type>{
      static_cast<typename Accessor::type const*>(inputs + Accessor::index),
      tile + Accessor::index,
      shared,
      first,
      codec::detail::test_mask(varying, Accessor::index)};
  };

  auto thread_status = evaluation_status::success;

  for (int64_t offset = 0; offset < count; offset += blockDim.x) {
    auto i                  = offset + threadIdx.x;
    auto participation_mask = __ballot_sync(0xffffffff, i < count);
    bool selected           = false;

    if (i < count) {
      jit::predication<IsPredicateNullAware> result;

      auto error = PredicateInputs::map([&]<typename... A>() {
        if constexpr (!IsPredicateNullAware) {
          if (!(column.template operator()<A>().is_valid(i) && ...)) { return errc::SUCCESS; }
        }

        return predicate(&result.value,
                         column.template operator()<A>().template get<IsPredicateNullAware>(i)...);
      });

      auto row        = first + i;
      auto row_status = evaluation_status::make(error, static_cast<size_type>(row));
      thread_status   = cuda::std::min(thread_status, row_status);
      selected        = result.unwrap();
    }

    (void)tile::pack_bools::run(i, selected, participation_mask, selections);
  }

  __syncthreads();

  auto* selection_storage = reinterpret_cast<tile::selection_offsets::shmem*>(shared);
  auto selected = tile::selection_offsets::run(selections, count, offsets, selection_storage);
  __syncthreads();

  auto* prefix_storage = reinterpret_cast<prefix::shmem*>(shared);
  auto output_first =
    output_offset +
    prefix::run(selected, prefix_state, prefix_storage, static_cast<int32_t>(index));

  if (local_first + count == rows && threadIdx.x == 0) { *num_selected = output_first + selected; }

  // Every tile must publish its prefix, including tiles that have no output to materialize.
  if (selected == 0 || output_first >= output_capacity) {
    tile::warp_reduce::status(thread_status, status);
    return;
  }

  load_columns.template operator()<false>();

  auto* validity_scratch = reinterpret_cast<tile::scatter_bits::shmem*>(offsets + words);

  Outputs::map([&]<typename... T>() {
    using Values = cuda::std::tuple<cuda::std::conditional_t<IsProjectNullAware,
                                                             optional<typename T::type>,
                                                             typename T::type>...>;
    int64_t thread_null_count[sizeof...(T)]{};
    column_output::sizing thread_sizes[sizeof...(T)]{};

    for (int64_t offset = 0; offset < count; offset += blockDim.x) {
      auto i           = offset + threadIdx.x;
      bool is_selected = i < count && tile::row_selected(selections, i);
      auto output_row =
        is_selected ? output_first + tile::compacted_row(selections, offsets, i) : int64_t{0};
      bool written            = is_selected && (output_row < output_capacity);
      auto participation_mask = __ballot_sync(0xffffffff, i < count);

      Values values{};
      bool project_valid = written;

      if (written) {
        auto error    = Inputs::map([&]<typename... A>() {
          if constexpr (!IsProjectNullAware) {
            project_valid = (column.template operator()<A>().is_valid(i) && ...);
            if (!project_valid) { return errc::SUCCESS; }
          }
          return project(&cuda::std::get<T::index>(values)...,
                         column.template operator()<A>().template get<IsProjectNullAware>(i)...);
        });
        thread_status = cuda::std::min(
          thread_status, evaluation_status::make(error, static_cast<size_type>(first + i)));
      }

      auto write = [&]<typename Output>() {
        using Value = typename Output::type;

        auto* output = outputs + Output::index;

        auto value = [&] {
          if constexpr (IsProjectNullAware) {
            return cuda::std::get<Output::index>(values).value_or(Value{});
          } else {
            return cuda::std::get<Output::index>(values);
          }
        }();

        bool valid = [&] {
          if constexpr (IsProjectNullAware) {
            return written && cuda::std::get<Output::index>(values).has_value();
          } else {
            return written && project_valid;
          }
        }();

        if (written) {
          output->write(output_row, &value);

          if constexpr (concepts::string_view<Value>) {
            thread_sizes[Output::index].string.chars += varlen_size(value);
          } else if constexpr (concepts::values_view<Value>) {
            if constexpr (concepts::string_view<typename Value::value_type>) {
              thread_sizes[Output::index].string_list.elements += varlen_size(value);
              thread_sizes[Output::index].string_list.chars += value.chars_size();
            } else {
              thread_sizes[Output::index].list.elements += varlen_size(value);
            }
          }
        }

        if (output->validity != nullptr) {
          thread_null_count[Output::index] += (written && !valid) ? 1 : 0;
          tile::scatter_bits::stage(written,
                                    output_row,
                                    valid,
                                    participation_mask,
                                    output_first,
                                    validity_scratch + Output::index * rows_per_tile);
        }
      };

      (write.template operator()<T>(), ...);
    }

    auto flush = [&]<typename Output>() {
      using Value  = typename Output::type;
      auto* output = outputs + Output::index;

      if constexpr (concepts::string_view<Value>) {
        tile::warp_reduce::sum(thread_sizes[Output::index].string.chars,
                               &output->sizes.string.chars);
      } else if constexpr (concepts::values_view<Value>) {
        if constexpr (concepts::string_view<typename Value::value_type>) {
          tile::warp_reduce::sum(thread_sizes[Output::index].string_list.elements,
                                 &output->sizes.string_list.elements);
          tile::warp_reduce::sum(thread_sizes[Output::index].string_list.chars,
                                 &output->sizes.string_list.chars);
        } else {
          tile::warp_reduce::sum(thread_sizes[Output::index].list.elements,
                                 &output->sizes.list.elements);
        }
      }

      if (output->validity != nullptr) {
        auto written =
          cuda::std::min(selected, cuda::std::max(int64_t{0}, output_capacity - output_first));
        tile::scatter_bits::run(output_first,
                                written,
                                validity_scratch + Output::index * rows_per_tile,
                                output->validity);
        tile::warp_reduce::null_count(thread_null_count[Output::index], &output->null_count);
        __syncthreads();
      }
    };

    (flush.template operator()<T>(), ...);
  });

  tile::warp_reduce::status(thread_status, status);
}

}  // namespace cudf::detail
