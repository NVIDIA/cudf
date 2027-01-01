/*
 * SPDX-FileCopyrightText: Copyright (c) 2027, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "jit/predication.cuh"
#include "jit/type_list.cuh"
#include "join/jit/hash_join.cuh"

#include <cudf/detail/row_operator/physical_equality.cuh>
#include <cudf/detail/utilities/cuda.cuh>
#include <cudf/hashing/detail/default_hash.cuh>
#include <cudf/hashing/detail/hash_combine.hpp>

#include <cub/block/block_radix_sort.cuh>
#include <cuda/std/algorithm.min.h>
#include <cuda/std/limits>
#include <cuda/std/tuple>

namespace cudf::detail {

template <jit_join_algorithm Algorithm,
          bool IsOuter,
          bool NullsEqual,
          bool NullAware,
          bool HasLeftFilter,
          bool HasRightFilter,
          bool HasPredicate,
          typename Keys,
          typename PredicateInputs,
          typename LeftFilterInputs,
          typename RightFilterInputs>
struct jit_hash_join {
  static constexpr int32_t block_threads = 256;
  static constexpr int32_t block_items   = 4;
  static constexpr size_type no_match    = cuda::std::numeric_limits<size_type>::min();

  static __device__ bool selected(bitmask_type const* mask, int64_t row)
  {
    return mask == nullptr || (mask[row / 32] & (bitmask_type{1} << (row % 32))) != 0;
  }

  static __device__ bool valid_keys(column_device_view_core const* keys, size_type row)
  {
    if constexpr (NullsEqual) { return true; }
    return Keys::all([&]<typename Key>() { return Key::is_valid(keys, row); });
  }

  static __device__ hash_value_type hash(column_device_view_core const* keys, size_type row)
  {
    hash_value_type result{};
    bool first = true;
    Keys::for_each([&]<typename Key>() {
      auto value = cuda::std::numeric_limits<hash_value_type>::max();
      if (Key::is_valid(keys, row)) {
        value = hashing::detail::default_hash<typename Key::element_type>{
          hashing::detail::DEFAULT_ALGORITHM_HASH_SEED}(Key::element(keys, row));
      }
      result = first ? value : hashing::detail::hash_combine(result, value);
      first  = false;
    });
    return result;
  }

  static __device__ bool equal(column_device_view_core const* left,
                               column_device_view_core const* right,
                               size_type left_row,
                               size_type right_row)
  {
    return Keys::all([&]<typename Key>() {
      auto left_null  = Key::is_null(left, left_row);
      auto right_null = Key::is_null(right, right_row);
      if (left_null || right_null) { return NullsEqual && left_null == right_null; }
      return row::equality::nan_equal_physical_equality_comparator<true>{}(
        Key::element(left, left_row), Key::element(right, right_row));
    });
  }

  static __device__ size_type direct_group(jit_join_args const& args,
                                           column_device_view_core const* keys,
                                           size_type row)
  {
    int64_t result = 0;
    bool inside    = true;
    Keys::for_each([&]<typename Key>() {
      using U =
        cuda::std::conditional_t<(sizeof(typename Key::element_type) <= 4), uint32_t, uint64_t>;
      auto range = args.bounds[Key::index];
      auto delta = static_cast<U>(Key::element(keys, row)) - static_cast<U>(range.minimum);
      inside     = inside && delta < range.width;
      // Unsigned subtraction handles signed bounds and UINT64 extrema without device int128.
      if (inside) { result = result * range.width + static_cast<int64_t>(delta); }
    });
    return inside ? static_cast<size_type>(result) : CUDF_SIZE_TYPE_SENTINEL;
  }

  template <bool Enabled, typename Inputs, typename Function>
  static __device__ bool filter(jit_join_args const& args,
                                size_type left_row,
                                size_type right_row,
                                size_type error_row,
                                packed_evaluation_status& status,
                                Function&& function)
  {
    if constexpr (!Enabled) {
      return true;
    } else {
      auto index = [&]<typename Input>() { return Input::table_index == 0 ? left_row : right_row; };
      if constexpr (!NullAware) {
        if (Inputs::any([&]<typename Input>() {
              return Input::is_null(args.columns, index.template operator()<Input>());
            })) {
          return false;
        }
      }
      jit::predication<NullAware> result;
      auto error = Inputs::map([&]<typename... Input>() {
        return function(
          &result.value,
          Input::template get<NullAware>(args.columns, index.template operator()<Input>())...);
      });
      status     = cuda::std::min(status, evaluation_status::make(error, error_row));
      return result.unwrap();
    }
  }

  template <typename Predicate>
  static __device__ void probe(jit_join_phase phase,
                               jit_join_args const& args,
                               size_type left_row,
                               size_type group,
                               csr_ref csr,
                               packed_evaluation_status& status,
                               Predicate&& predicate)
  {
    int64_t count = 0;
    auto position = phase == jit_join_phase::EMIT ? args.output_offsets[left_row] : int64_t{0};
    if constexpr (!HasPredicate) {
      if (phase == jit_join_phase::COUNT) {
        count                         = group == CUDF_SIZE_TYPE_SENTINEL ? 0 : csr.size(group);
        args.output_offsets[left_row] = IsOuter && count == 0 ? 1 : count;
        return;
      }
    }
    if (group != CUDF_SIZE_TYPE_SENTINEL) {
      auto const end = csr.begin(group) + csr.size(group);
      for (auto i = csr.begin(group); i < end; ++i) {
        auto right_row = csr.values[i];
        if (filter<HasPredicate, PredicateInputs>(
              args, left_row, right_row, left_row, status, predicate)) {
          if (phase == jit_join_phase::EMIT) {
            args.left_indices[position + count]  = left_row;
            args.right_indices[position + count] = right_row;
          }
          ++count;
        }
      }
    }
    if constexpr (IsOuter) {
      if (count == 0) {
        if (phase == jit_join_phase::EMIT) {
          args.left_indices[position]  = left_row;
          args.right_indices[position] = no_match;
        }
        count = 1;
      }
    }
    if (phase == jit_join_phase::COUNT) { args.output_offsets[left_row] = count; }
  }

  template <typename LeftFilter, typename RightFilter, typename Predicate>
  static __device__ void run(jit_join_phase phase,
                             jit_join_args const& args,
                             LeftFilter&& left_filter,
                             RightFilter&& right_filter,
                             Predicate&& predicate)
  {
    auto status          = evaluation_status::success;
    int64_t const start  = int64_t{blockIdx.x} * blockDim.x + threadIdx.x;
    int64_t const stride = int64_t{blockDim.x} * gridDim.x;
    auto const* right    = args.columns + Keys::size;

    if (phase == jit_join_phase::BUILD) {
      for (int64_t row = start; row < args.right_rows; row += stride) {
        auto representative = size_type{CUDF_SIZE_TYPE_SENTINEL};
        if (selected(args.right_selection, row) &&
            filter<HasRightFilter, RightFilterInputs>(args, 0, row, row, status, right_filter) &&
            valid_keys(right, row)) {
          if constexpr (Algorithm == jit_join_algorithm::HASH_CSR) {
            representative =
              args.map.insert(cuda::std::pair{hash(right, row), static_cast<size_type>(row)},
                              [&](cuda::std::pair<hash_value_type, size_type> left,
                                  cuda::std::pair<hash_value_type, size_type> right_key) {
                                return equal(right, right, left.second, right_key.second);
                              });
          } else if constexpr (Algorithm == jit_join_algorithm::DIRECT_CSR) {
            representative = direct_group(args, right, row);
          } else {
            representative = static_cast<size_type>(row);
          }
        }
        args.representatives[row] = representative;
        if constexpr (Algorithm != jit_join_algorithm::BLOCK_LOCAL) {
          if (representative == CUDF_SIZE_TYPE_SENTINEL) { continue; }
          auto peers = __match_any_sync(__activemask(), representative);
          if (threadIdx.x % 32 == __ffs(peers) - 1) {
            atomicAdd(args.build_offsets + representative, __popc(peers));
          }
        }
      }
    } else if (phase == jit_join_phase::FILL) {
      for (int64_t row = start; row < args.right_rows; row += stride) {
        auto representative = args.representatives[row];
        if (representative != CUDF_SIZE_TYPE_SENTINEL) {
          hash_csr_scatter_build_row(row, representative, args.build_offsets, args.build_rows);
        }
      }
    } else {
      csr_ref csr{args.build_offsets, args.build_rows};
      if constexpr (Algorithm == jit_join_algorithm::BLOCK_LOCAL) {
        // The entire build fits one block. Rebuild once per persistent probing block and pass.
        using Sort = cub::BlockRadixSort<int32_t, block_threads, block_items, size_type>;
        __shared__ typename Sort::TempStorage sort_storage;
        __shared__ int32_t groups[block_threads * block_items];
        __shared__ size_type rows[block_threads * block_items];
        __shared__ size_type offsets[block_threads + 1];
        int32_t local_groups[block_items];
        size_type local_rows[block_items];
        for (int32_t item = 0; item < block_items; ++item) {
          auto row         = static_cast<size_type>(threadIdx.x) + item * block_threads;
          local_rows[item] = row;
          local_groups[item] =
            row < args.right_rows && (args.representatives == nullptr ||
                                      args.representatives[row] != CUDF_SIZE_TYPE_SENTINEL)
              ? direct_group(args, right, row)
              : args.domain;
        }
        Sort(sort_storage).SortBlockedToStriped(local_groups, local_rows);
        for (int32_t item = 0; item < block_items; ++item) {
          auto i    = threadIdx.x + item * block_threads;
          groups[i] = local_groups[item];
          rows[i]   = local_rows[item];
        }
        __syncthreads();
        // Lower bounds also initialize absent groups and the exclusive end of the last group.
        for (int32_t group = threadIdx.x; group <= args.domain; group += block_threads) {
          int32_t first = 0;
          int32_t last  = block_threads * block_items;
          while (first < last) {
            auto middle = first + (last - first) / 2;
            if (groups[middle] < group) {
              first = middle + 1;
            } else {
              last = middle;
            }
          }
          offsets[group] = first;
        }
        __syncthreads();
        csr = {offsets, rows};
      }

      // Whole warps service long ranges together; padding keeps every lane in the ballots.
      auto const padded = (int64_t{args.left_rows} + 31) / 32 * 32;
      for (int64_t row = start; row < padded; row += stride) {
        bool active = row < args.left_rows;
        auto group  = size_type{CUDF_SIZE_TYPE_SENTINEL};
        if (phase == jit_join_phase::COUNT) {
          active = active && selected(args.left_selection, row) &&
                   filter<HasLeftFilter, LeftFilterInputs>(args, row, 0, row, status, left_filter);
          if (active && valid_keys(args.columns, row)) {
            if constexpr (Algorithm == jit_join_algorithm::HASH_CSR) {
              group =
                args.map.find(cuda::std::pair{hash(args.columns, row), static_cast<size_type>(row)},
                              [&](cuda::std::pair<hash_value_type, size_type> left,
                                  cuda::std::pair<hash_value_type, size_type> right_key) {
                                return equal(args.columns, right, left.second, right_key.second);
                              });
            } else {
              group = direct_group(args, args.columns, row);
            }
          }
          if (row < args.left_rows) {
            args.probe_groups[row] = group;
            if (!active) { args.output_offsets[row] = 0; }
          }
        } else {
          // Zero output distinguishes excluded probe rows from retained, unmatched left rows.
          active = active && args.output_offsets[row] != args.output_offsets[row + 1];
          if (active) { group = args.probe_groups[row]; }
        }
        if constexpr (!HasPredicate) {
          if (phase == jit_join_phase::COUNT) {
            if (active) { probe(phase, args, row, group, csr, status, predicate); }
            continue;
          }
        }
        bool cooperative = active && group != CUDF_SIZE_TYPE_SENTINEL && csr.size(group) > 8;
        if (active && !cooperative) { probe(phase, args, row, group, csr, status, predicate); }
        auto pending = __ballot_sync(0xffff'ffffu, cooperative);
        while (pending != 0) {
          auto owner       = __ffs(pending) - 1;
          auto owner_row   = __shfl_sync(0xffff'ffffu, static_cast<size_type>(row), owner);
          auto owner_group = __shfl_sync(0xffff'ffffu, group, owner);
          probe_warp(phase, args, owner_row, owner_group, csr, status, predicate);
          pending &= pending - 1;
        }
      }
    }
    if (status != evaluation_status::success) { atomicMin(args.status, status); }
  }

  template <typename Predicate>
  static __device__ void probe_warp(jit_join_phase phase,
                                    jit_join_args const& args,
                                    size_type left_row,
                                    size_type group,
                                    csr_ref csr,
                                    packed_evaluation_status& status,
                                    Predicate&& predicate)
  {
    auto lane      = threadIdx.x % 32;
    auto const end = csr.begin(group) + csr.size(group);
    int64_t count  = 0;
    auto position  = phase == jit_join_phase::EMIT ? args.output_offsets[left_row] : int64_t{0};
    for (int64_t first = csr.begin(group); first < end; first += 32) {
      auto i         = first + lane;
      auto right_row = i < end ? csr.values[i] : size_type{0};
      bool accepted  = i < end && filter<HasPredicate, PredicateInputs>(
                                   args, left_row, right_row, left_row, status, predicate);
      auto bits = __ballot_sync(0xffff'ffffu, accepted);
      if (phase == jit_join_phase::EMIT && accepted) {
        auto offset = position + count + __popc(bits & ((bitmask_type{1} << lane) - 1));
        args.left_indices[offset]  = left_row;
        args.right_indices[offset] = right_row;
      }
      count += __popc(bits);
    }
    if constexpr (IsOuter) {
      if (count == 0) {
        if (phase == jit_join_phase::EMIT && lane == 0) {
          args.left_indices[position]  = left_row;
          args.right_indices[position] = no_match;
        }
        count = 1;
      }
    }
    if (phase == jit_join_phase::COUNT && lane == 0) { args.output_offsets[left_row] = count; }
  }
};

}  // namespace cudf::detail
