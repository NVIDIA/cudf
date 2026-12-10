/*
 * SPDX-FileCopyrightText: Copyright (c) 2021-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "join_common_utils.cuh"
#include "join_common_utils.hpp"

#include <cudf/detail/algorithms/copy_if.cuh>
#include <cudf/detail/algorithms/reduce.cuh>
#include <cudf/detail/utilities/buffer_factories.hpp>
#include <cudf/detail/utilities/cuda_memcpy.hpp>
#include <cudf/detail/utilities/execution_env.hpp>
#include <cudf/detail/utilities/vector_factories.hpp>
#include <cudf/join/join.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/type_checks.hpp>

#include <rmm/exec_policy.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda/buffer>
#include <cuda/iterator>
#include <cuda/std/functional>
#include <cuda/std/iterator>
#include <cuda/std/tuple>
#include <cuda/stream>
#include <thrust/copy.h>
#include <thrust/count.h>
#include <thrust/reduce.h>
#include <thrust/scatter.h>
#include <thrust/sequence.h>
#include <thrust/uninitialized_fill.h>

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

namespace cudf {
namespace detail {

double checked_load_factor(double load_factor)
{
  CUDF_EXPECTS(load_factor > 0.0 && load_factor <= 1.0,
               "Invalid load factor: must be greater than 0 and less than or equal to 1.",
               std::invalid_argument);
  return load_factor;
}

void validate_hash_join_probe(table_view const& right, table_view const& left, bool has_nulls)
{
  CUDF_EXPECTS(0 != left.num_columns(), "Hash join left table is empty", std::invalid_argument);
  CUDF_EXPECTS(right.num_columns() == left.num_columns(),
               "Mismatch in number of columns to be joined on",
               std::invalid_argument);
  CUDF_EXPECTS(has_nulls || !cudf::has_nested_nulls(left),
               "Left table has nulls while right table was not hashed with null check.",
               std::invalid_argument);
  CUDF_EXPECTS(cudf::have_same_types(right, left),
               "Mismatch in joining column data types",
               cudf::data_type_error);
}

VectorPair get_trivial_left_join_indices(table_view const& left,
                                         size_type left_offset,
                                         cuda::stream_ref stream,
                                         cudf::memory_resources mr)
{
  auto left_indices = std::make_unique<cuda::device_buffer<size_type>>(
    stream, mr.get_output_mr(), left.num_rows(), cuda::no_init);
  thrust::sequence(rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
                   left_indices->begin(),
                   left_indices->end(),
                   left_offset);
  auto right_indices = std::make_unique<cuda::device_buffer<size_type>>(
    stream, mr.get_output_mr(), left.num_rows(), cuda::no_init);
  thrust::uninitialized_fill(
    rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
    right_indices->begin(),
    right_indices->end(),
    cudf::JoinNoMatch);
  return std::pair(std::move(left_indices), std::move(right_indices));
}

namespace {

// Predicate: right row `idx` is unmatched iff its flag slot is zero.
// We use an int32 flag (one per right row) rather than a packed bit or a byte: byte stores
// from a dense 32-wide scatter don't coalesce into full-word transactions, which costs 2–3×
// in the mark kernel for skewed left/right ratios.
struct unmatched_flag {
  size_type const* flags;
  __device__ bool operator()(size_type idx) const noexcept { return flags[idx] == 0; }
};

// Transform a selected (unmatched) right index into a (JoinNoMatch, idx) pair that is stored
// through a zip iterator over (left_out_tail, right_out_tail).
struct to_no_match_pair {
  __device__ cuda::std::tuple<size_type, size_type> operator()(size_type idx) const noexcept
  {
    return cuda::std::make_tuple(size_type{cudf::JoinNoMatch}, idx);
  }
};

// Mark matched right rows directly from the partials so the final buffers can be allocated once.
cuda::device_buffer<size_type> mark_right_matches(
  host_span<device_span<size_type const> const> right_partials,
  size_type right_rows,
  cuda::stream_ref stream)
{
  auto const temp_mr = cudf::get_current_device_resource_ref();
  auto flags =
    cudf::detail::make_zeroed_device_buffer_async<size_type>(right_rows, stream, temp_mr);
  for (auto const indices : right_partials) {
    thrust::scatter_if(rmm::exec_policy_nosync(stream, temp_mr),
                       cuda::make_constant_iterator(size_type{1}),
                       cuda::make_constant_iterator(size_type{1}) + indices.size(),
                       indices.begin(),
                       indices.begin(),
                       flags.begin(),
                       valid_range<size_type>{0, right_rows});
  }
  return flags;
}

std::size_t count_unmatched(device_span<size_type const> flags, cuda::stream_ref stream)
{
  return thrust::count(rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
                       flags.begin(),
                       flags.end(),
                       size_type{0});
}

void emit_unmatched(VectorPair const& output,
                    std::size_t match_total,
                    size_type right_rows,
                    device_span<size_type const> flags,
                    cuda::stream_ref stream,
                    cudf::memory_resources mr)
{
  if (match_total == output.first->size()) { return; }

  if (flags.empty()) {
    auto const policy = rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref());
    thrust::sequence(
      policy, output.second->begin() + match_total, output.second->end(), size_type{0});
    thrust::uninitialized_fill(
      policy, output.first->begin() + match_total, output.first->end(), cudf::JoinNoMatch);
    return;
  }

  auto zip_tail = cuda::make_zip_iterator(output.first->begin() + match_total,
                                          output.second->begin() + match_total);
  cudf::detail::copy_if_async(cuda::counting_iterator<size_type>{0},
                              cuda::counting_iterator<size_type>{right_rows},
                              cuda::make_transform_output_iterator(zip_tail, to_no_match_pair{}),
                              unmatched_flag{flags.data()},
                              stream,
                              mr);
}

VectorPair allocate_join_indices(std::size_t size,
                                 cuda::stream_ref stream,
                                 cudf::memory_resources mr)
{
  return {std::make_unique<cuda::device_buffer<size_type>>(
            stream, mr.get_output_mr(), size, cuda::no_init),
          std::make_unique<cuda::device_buffer<size_type>>(
            stream, mr.get_output_mr(), size, cuda::no_init)};
}

}  // namespace

std::unique_ptr<cuda::device_buffer<size_type>> gather_join_matches(device_span<bool const> matches,
                                                                    bool keep_matches,
                                                                    cuda::stream_ref stream,
                                                                    memory_resources mr)
{
  auto const temp_mr = mr.as_temporary();
  auto const match_count =
    cudf::detail::count_if(matches.begin(), matches.end(), cuda::std::identity{}, stream, temp_mr);
  auto const size = keep_matches ? match_count : matches.size() - match_count;
  auto result     = std::make_unique<cuda::device_buffer<size_type>>(
    stream, mr.get_output_mr(), size, cuda::no_init);
  if (size != 0) {
    auto const begin = cuda::counting_iterator<size_type>{0};
    cudf::detail::copy_if_async(
      begin,
      begin + static_cast<size_type>(matches.size()),
      matches.begin(),
      result->begin(),
      [keep_matches] __device__(bool match) -> bool { return match == keep_matches; },
      stream,
      temp_mr);
  }
  return result;
}

std::unique_ptr<cuda::device_buffer<size_type>> truncate_join_indices(
  std::unique_ptr<cuda::device_buffer<size_type>> indices,
  std::size_t size,
  cuda::stream_ref stream,
  cudf::memory_resources mr)
{
  if (size == indices->size()) { return indices; }

  // TODO(https://github.com/NVIDIA/cccl/issues/12051): Resize the buffer in place when supported.
  auto output = std::make_unique<cuda::device_buffer<size_type>>(
    stream, mr.get_output_mr(), size, cuda::no_init);
  thrust::copy_n(rmm::exec_policy_nosync(stream, mr.get_temporary_mr()),
                 indices->begin(),
                 size,
                 output->begin());
  return output;
}

VectorPair finalize_full_join(VectorPair&& indices,
                              size_type left_table_num_rows,
                              size_type right_table_num_rows,
                              cuda::stream_ref stream,
                              cudf::memory_resources mr)
{
  auto const match_total = indices.first->size();
  CUDF_EXPECTS(match_total == indices.second->size(),
               "left/right index buffers must have equal size",
               std::invalid_argument);
  if (right_table_num_rows == 0) { return std::move(indices); }

  std::array const right{device_span<size_type const>{*indices.second}};
  auto const temp_mr       = cudf::get_current_device_resource_ref();
  auto const all_unmatched = left_table_num_rows == 0 || match_total == 0;
  auto flags               = all_unmatched
                               ? cuda::device_buffer<size_type>{stream, temp_mr}
                               : mark_right_matches({right.data(), right.size()}, right_table_num_rows, stream);
  auto const unmatched =
    all_unmatched ? static_cast<std::size_t>(right_table_num_rows) : count_unmatched(flags, stream);
  if (unmatched == 0) { return std::move(indices); }

  // TODO(https://github.com/NVIDIA/cccl/issues/12051): Grow the existing buffers when supported.
  auto output       = allocate_join_indices(match_total + unmatched, stream, mr);
  auto const policy = rmm::exec_policy_nosync(stream, temp_mr);
  thrust::copy(policy, indices.first->begin(), indices.first->end(), output.first->begin());
  thrust::copy(policy, indices.second->begin(), indices.second->end(), output.second->begin());
  emit_unmatched(output, match_total, right_table_num_rows, flags, stream, mr);
  return output;
}

void append_full_join_complement(VectorPair const& output,
                                 std::size_t match_total,
                                 size_type right_rows,
                                 cuda::stream_ref stream,
                                 cudf::memory_resources mr)
{
  if (match_total == output.first->size()) { return; }

  auto const temp_mr = cudf::get_current_device_resource_ref();
  std::array const right{device_span<size_type const>{output.second->data(), match_total}};
  auto flags = match_total == 0
                 ? cuda::device_buffer<size_type>{stream, temp_mr}
                 : mark_right_matches({right.data(), right.size()}, right_rows, stream);
  emit_unmatched(output, match_total, right_rows, flags, stream, mr);
}

VectorPair finalize_full_join(
  cudf::host_span<cudf::device_span<size_type const> const> left_partials,
  cudf::host_span<cudf::device_span<size_type const> const> right_partials,
  size_type left_table_num_rows,
  size_type right_table_num_rows,
  cuda::stream_ref stream,
  cudf::memory_resources mr)
{
  CUDF_EXPECTS(left_partials.size() == right_partials.size(),
               "left_partials and right_partials must have the same length",
               std::invalid_argument);

  std::size_t match_total = 0;
  for (std::size_t i = 0; i < left_partials.size(); ++i) {
    CUDF_EXPECTS(left_partials[i].size() == right_partials[i].size(),
                 "matching partials must have equal left/right sizes",
                 std::invalid_argument);
    match_total += left_partials[i].size();
  }

  // TODO(https://github.com/NVIDIA/cccl/issues/12051): Revisit appending the complement in place
  // when device_buffer can grow and shrink. Count first to allocate the exact final size.
  auto const temp_mr                = cudf::get_current_device_resource_ref();
  auto const all_unmatched          = left_table_num_rows == 0 || match_total == 0;
  auto flags                        = all_unmatched || right_table_num_rows == 0
                                        ? cuda::device_buffer<size_type>{stream, temp_mr}
                                        : mark_right_matches(right_partials, right_table_num_rows, stream);
  auto const unmatched              = all_unmatched || right_table_num_rows == 0
                                        ? static_cast<std::size_t>(right_table_num_rows)
                                        : count_unmatched(flags, stream);
  auto output                       = allocate_join_indices(match_total + unmatched, stream, mr);
  auto const& [left_out, right_out] = output;

  // Concatenate every partial into the head of the output via one batched memcpy.
  if (match_total > 0) {
    auto const n = left_partials.size();
    std::vector<void*> dsts;
    std::vector<void const*> srcs;
    std::vector<std::size_t> sizes;
    dsts.reserve(2 * n);
    srcs.reserve(2 * n);
    sizes.reserve(2 * n);
    std::size_t offset = 0;
    for (std::size_t i = 0; i < n; ++i) {
      auto const sz = left_partials[i].size() * sizeof(size_type);
      dsts.push_back(left_out->data() + offset);
      srcs.push_back(left_partials[i].data());
      sizes.push_back(sz);
      dsts.push_back(right_out->data() + offset);
      srcs.push_back(right_partials[i].data());
      sizes.push_back(sz);
      offset += left_partials[i].size();
    }
    CUDF_CUDA_TRY(cudf::detail::memcpy_batch_async(
      dsts.data(), srcs.data(), sizes.data(), dsts.size(), stream));
  }

  emit_unmatched(output, match_total, right_table_num_rows, flags, stream, mr);
  return output;
}

}  // namespace detail

std::size_t join_match_context::output_size(cuda::stream_ref stream,
                                            cudf::memory_resources mr) const
{
  auto const counts = match_counts();
  return thrust::reduce(
    cudf::detail::exec_policy_nosync(stream, mr), counts.begin(), counts.end(), std::size_t{0});
}
}  // namespace cudf
