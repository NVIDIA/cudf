/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf/column/column_view.hpp>
#include <cudf/detail/algorithms/copy_if.cuh>
#include <cudf/detail/device_scalar.hpp>
#include <cudf/detail/nvtx/ranges.hpp>
#include <cudf/detail/utilities/grid_1d.cuh>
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
#include <cuda/memory_resource>
#include <cuda/std/tuple>
#include <cuda/stream>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <utility>

namespace cudf {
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
                                            cuda::mr::device_resource_ref mr)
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
constexpr thread_index_type max_probe_blocks =
  4096;  // Bound the number of atomic updates to the count.

CUDF_KERNEL void probe_and_count(size_type num_rows,
                                 std::uint32_t const* left_keys,
                                 size_type const* lookup,
                                 size_type* cached_right,
                                 size_type* num_matches)
{
  auto const stride = detail::grid_1d::grid_stride<probe_block_size>();
  size_type local_count{0};
  for (auto i = detail::grid_1d::global_thread_id<probe_block_size>(); i < num_rows; i += stride) {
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

std::pair<std::unique_ptr<cuda::device_buffer<size_type>>,
          std::unique_ptr<cuda::device_buffer<size_type>>>
direct_inner_join(column_view const& left_keys,
                  column_view const& right_keys,
                  std::size_t capacity,
                  cuda::stream_ref stream,
                  cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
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
    auto const grid       = detail::grid_1d{num_rows, probe_block_size};
    auto const num_blocks = std::min(grid.num_blocks, max_probe_blocks);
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

}  // namespace cudf
