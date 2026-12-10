/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "join_common_utils.hpp"

#include <cudf/column/column_view.hpp>
#include <cudf/detail/algorithms/copy_if.cuh>
#include <cudf/detail/device_scalar.hpp>
#include <cudf/detail/nvtx/ranges.hpp>
#include <cudf/join/direct_join.hpp>
#include <cudf/join/join.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cub/block/block_reduce.cuh>
#include <cub/device/device_for.cuh>
#include <cub/device/device_transform.cuh>
#include <cuda/buffer>
#include <cuda/iterator>
#include <cuda/std/iterator>
#include <cuda/std/tuple>
#include <cuda/stream>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <utility>

namespace cudf {
namespace detail {
namespace {

// Scatters each right row index to the lookup slot addressed by its key value
struct scatter_right_index {
  size_type* lookup;
  std::uint32_t const* right_keys;

  __device__ void operator()(size_type right_idx) const
  {
    lookup[right_keys[right_idx]] = right_idx;
  }
};

// Writes the (left, right) index pair of the `out_idx`-th match, given a matched left row index
struct emit_match_pair {
  size_type* left_out;
  size_type* right_out;
  size_type const* lookup;
  std::uint32_t const* left_keys;

  __device__ void operator()(size_type out_idx, size_type left_idx) const
  {
    left_out[out_idx]  = left_idx;
    right_out[out_idx] = lookup[left_keys[left_idx]];
  }
};

// Returns true if the left row's key hits a right row in the lookup table
struct is_match {
  size_type const* lookup;
  std::uint32_t const* left_keys;

  __device__ bool operator()(size_type left_idx) const
  {
    return lookup[left_keys[left_idx]] != JoinNoMatch;
  }
};

void validate_keys(column_view const& left_keys,
                   column_view const& right_keys,
                   std::size_t capacity)
{
  CUDF_EXPECTS(
    left_keys.type().id() == type_id::UINT32 and right_keys.type().id() == type_id::UINT32,
    "direct_inner_join keys must be of type UINT32",
    cudf::data_type_error);
  CUDF_EXPECTS(not left_keys.has_nulls() and not right_keys.has_nulls(),
               "direct_inner_join keys must not contain nulls",
               std::invalid_argument);
  CUDF_EXPECTS(static_cast<std::size_t>(right_keys.size()) <= capacity,
               "capacity must be at least the number of right keys",
               std::invalid_argument);
}

cuda::device_buffer<size_type> build_lookup(column_view const& right_keys,
                                            std::size_t capacity,
                                            bool initialize,
                                            cuda::stream_ref stream,
                                            rmm::device_async_resource_ref mr)
{
  auto lookup = cuda::device_buffer<size_type>(stream, mr, capacity, cuda::no_init);
  if (initialize) {
    CUDF_CUDA_TRY(
      cub::DeviceTransform::Fill(lookup.begin(), lookup.size(), JoinNoMatch, stream.get()));
  }
  CUDF_CUDA_TRY(
    cub::DeviceFor::Bulk(right_keys.size(),
                         scatter_right_index{lookup.data(), right_keys.begin<std::uint32_t>()},
                         stream.get()));
  return lookup;
}

constexpr int probe_block_size = 256;
constexpr int max_probe_blocks = 4096;  // Bound the number of atomic updates to the count.

CUDF_KERNEL void probe_and_count(size_type num_rows,
                                 std::uint32_t const* left_keys,
                                 size_type const* lookup,
                                 size_type* cached_right,
                                 size_type* num_matches)
{
  auto const start  = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  auto const stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  size_type local_count{0};
  for (auto i = start; i < static_cast<std::size_t>(num_rows); i += stride) {
    auto const right_idx = lookup[left_keys[i]];
    cached_right[i]      = right_idx;
    local_count += right_idx != JoinNoMatch;
  }

  using block_reduce = cub::BlockReduce<size_type, probe_block_size>;
  __shared__ typename block_reduce::TempStorage storage;
  auto const block_count = block_reduce(storage).Sum(local_count);
  if (threadIdx.x == 0 && block_count != 0) { atomicAdd(num_matches, block_count); }
}

}  // namespace

template <bool Reallocate>
std::pair<std::unique_ptr<cuda::device_buffer<size_type>>,
          std::unique_ptr<cuda::device_buffer<size_type>>>
direct_inner_join(column_view const& left_keys,
                  column_view const& right_keys,
                  std::size_t capacity,
                  cuda::stream_ref stream,
                  cudf::memory_resources mr)
{
  validate_keys(left_keys, right_keys, capacity);

  if (left_keys.is_empty() or right_keys.is_empty()) {
    return std::pair(std::make_unique<cuda::device_buffer<size_type>>(stream, mr.get_output_mr()),
                     std::make_unique<cuda::device_buffer<size_type>>(stream, mr.get_output_mr()));
  }

  // Build: scatter each right row index to the slot addressed by its key value
  auto lookup =
    build_lookup(right_keys, capacity, true, stream, cudf::get_current_device_resource_ref());

  // Probe: a single pass emitting the (left index, matched right index) pairs
  auto left_indices = std::make_unique<cuda::device_buffer<size_type>>(
    stream, mr.get_output_mr(), left_keys.size(), cuda::no_init);
  auto right_indices = std::make_unique<cuda::device_buffer<size_type>>(
    stream, mr.get_output_mr(), left_keys.size(), cuda::no_init);

  auto const d_left_keys = left_keys.begin<std::uint32_t>();
  auto const out_iter    = cuda::tabulate_output_iterator{
    emit_match_pair{left_indices->data(), right_indices->data(), lookup.data(), d_left_keys}};

  cudf::memory_resources mrs{mr};
  auto const out_end = cudf::detail::copy_if(cuda::counting_iterator<size_type>{0},
                                             cuda::counting_iterator<size_type>{left_keys.size()},
                                             out_iter,
                                             is_match{lookup.data(), d_left_keys},
                                             stream,
                                             mrs.as_temporary());

  if constexpr (Reallocate) {
    auto const num_matches = cuda::std::distance(out_iter, out_end);
    left_indices  = truncate_join_indices(std::move(left_indices), num_matches, stream, mr);
    right_indices = truncate_join_indices(std::move(right_indices), num_matches, stream, mr);
  }
  return std::pair(std::move(left_indices), std::move(right_indices));
}

std::pair<std::unique_ptr<cuda::device_buffer<size_type>>,
          std::unique_ptr<cuda::device_buffer<size_type>>>
direct_inner_join_cached(column_view const& left_keys,
                         column_view const& right_keys,
                         std::size_t capacity,
                         cuda::stream_ref stream,
                         cudf::memory_resources mr)
{
  validate_keys(left_keys, right_keys, capacity);
  auto const output_mr        = mr.get_output_mr();
  auto const temp_mr          = mr.get_temporary_mr();
  auto const allocate_indices = [stream, output_mr](size_type size) {
    return std::pair{
      std::make_unique<cuda::device_buffer<size_type>>(stream, output_mr, size, cuda::no_init),
      std::make_unique<cuda::device_buffer<size_type>>(stream, output_mr, size, cuda::no_init)};
  };
  if (left_keys.is_empty() || right_keys.is_empty()) { return allocate_indices(0); }

  auto const num_rows    = left_keys.size();
  auto const d_left_keys = left_keys.begin<std::uint32_t>();
  if (static_cast<std::size_t>(right_keys.size()) == capacity) {
    // Its distinct keys fill every slot, so every left row matches.
    auto lookup  = build_lookup(right_keys, capacity, false, stream, temp_mr);
    auto indices = allocate_indices(num_rows);
    auto const emit =
      emit_match_pair{indices.first->data(), indices.second->data(), lookup.data(), d_left_keys};
    CUDF_CUDA_TRY(
      cub::DeviceFor::Bulk(num_rows, [emit] __device__(size_type i) { emit(i, i); }, stream.get()));
    return indices;
  }

  auto cached_right      = cuda::device_buffer<size_type>(stream, temp_mr, num_rows, cuda::no_init);
  auto const num_matches = [&] {
    auto lookup           = build_lookup(right_keys, capacity, true, stream, temp_mr);
    auto count            = cudf::detail::device_scalar<size_type>(0, stream, temp_mr);
    auto const num_blocks = std::min(1 + (num_rows - 1) / probe_block_size, max_probe_blocks);
    probe_and_count<<<num_blocks, probe_block_size, 0, stream.get()>>>(
      num_rows, d_left_keys, lookup.data(), cached_right.data(), count.data());
    CUDF_CUDA_TRY(cudaPeekAtLastError());
    return count.value(stream);
  }();

  auto indices = allocate_indices(num_matches);
  if (num_matches == 0) { return indices; }

  auto const output = cuda::make_zip_iterator(indices.first->begin(), indices.second->begin());
  if (num_matches == num_rows) {
    CUDF_CUDA_TRY(cub::DeviceFor::Bulk(
      num_rows,
      [output, cached = cached_right.begin()] __device__(size_type i) {
        output[i] = cuda::std::make_tuple(i, cached[i]);
      },
      stream.get()));
  } else {
    auto const input =
      cuda::make_zip_iterator(cuda::counting_iterator<size_type>{0}, cached_right.begin());
    cudf::detail::copy_if_async(
      input,
      input + num_rows,
      output,
      [] __device__(auto const& pair) -> bool { return cuda::std::get<1>(pair) != JoinNoMatch; },
      stream,
      mr);
  }
  return indices;
}

}  // namespace detail

template <bool Reallocate>
std::pair<std::unique_ptr<cuda::device_buffer<size_type>>,
          std::unique_ptr<cuda::device_buffer<size_type>>>
direct_inner_join(column_view const& left_keys,
                  column_view const& right_keys,
                  std::size_t capacity,
                  cuda::stream_ref stream,
                  cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  return detail::direct_inner_join<Reallocate>(left_keys, right_keys, capacity, stream, mr);
}

template decltype(direct_inner_join<true>) direct_inner_join<true>;
template decltype(direct_inner_join<false>) direct_inner_join<false>;

std::pair<std::unique_ptr<cuda::device_buffer<size_type>>,
          std::unique_ptr<cuda::device_buffer<size_type>>>
direct_inner_join_cached(column_view const& left_keys,
                         column_view const& right_keys,
                         std::size_t capacity,
                         cuda::stream_ref stream,
                         cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  return detail::direct_inner_join_cached(left_keys, right_keys, capacity, stream, mr);
}

}  // namespace cudf
