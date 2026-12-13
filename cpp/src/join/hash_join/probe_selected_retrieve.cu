/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../../selection/row_selection.hpp"
#include "common.cuh"
#include "dispatch.cuh"
#include "hash_csr_kernels.cuh"

#include <cudf/detail/null_mask.hpp>
#include <cudf/detail/nvtx/ranges.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cuda/buffer>

#include <memory>
#include <utility>

namespace cudf::detail {

template <typename Hasher>
std::pair<std::unique_ptr<cuda::device_buffer<size_type>>,
          std::unique_ptr<cuda::device_buffer<size_type>>>
hash_join<Hasher>::join_retrieve_selected(cudf::table_view const& left_keys,
                                          cudf::selection_view const& left_selection,
                                          cuda::stream_ref stream,
                                          cudf::memory_resources mr) const
{
  CUDF_FUNC_RANGE();

  validate_hash_join_probe(_right, left_keys, _has_nulls);
  validate_selection_view(left_selection);
  CUDF_EXPECTS(left_selection.maps.size() == 1,
               "probe_selected requires a single-axis selection over left_keys");

  if (left_selection.num_rows == 0 || _is_empty) {
    return std::pair(std::make_unique<cuda::device_buffer<size_type>>(stream, mr.get_output_mr()),
                     std::make_unique<cuda::device_buffer<size_type>>(stream, mr.get_output_mr()));
  }

  auto const temp_mr     = cudf::get_current_device_resource_ref();
  auto const row_bitmask = cudf::detail::bitmask_and(left_keys, stream, temp_mr).first;
  auto const valid_rows  = _nulls_equal == null_equality::UNEQUAL ? row_bitmask.data() : nullptr;

  auto const selection = left_selection.maps.front();
  cuda::device_buffer<size_type> probe_groups(
    stream, temp_mr, static_cast<std::size_t>(left_selection.num_rows), cuda::no_init);
  cuda::device_buffer<size_type> match_counts(
    stream, temp_mr, static_cast<std::size_t>(left_selection.num_rows), cuda::no_init);

  {
    auto const preprocessed_left =
      cudf::detail::row::equality::preprocessed_table::create(left_keys, stream, temp_mr);
    auto probe_rows = [&](auto equality, auto hasher) {
      launch_hash_csr_probe_selected_count_kernel(left_selection.num_rows,
                                                  selection,
                                                  left_keys.num_rows(),
                                                  valid_rows,
                                                  probe_groups.data(),
                                                  match_counts.data(),
                                                  /*matched_groups=*/nullptr,
                                                  /*matched_build_rows=*/nullptr,
                                                  _impl->hash_table(),
                                                  _impl->csr(),
                                                  equality,
                                                  hasher,
                                                  stream);
    };
    dispatch_join_comparator(_right,
                             left_keys,
                             _preprocessed_right,
                             preprocessed_left,
                             _has_nulls,
                             _nulls_equal,
                             probe_rows);
  }

  auto [offsets, join_size] = hash_csr_match_offsets(match_counts, stream, mr);
  return hash_csr_retrieve_selected(
    join_size, offsets, probe_groups, selection, _impl->csr(), stream, mr);
}

template std::pair<std::unique_ptr<cuda::device_buffer<size_type>>,
                   std::unique_ptr<cuda::device_buffer<size_type>>>
hash_join<hash_join_hasher>::join_retrieve_selected(cudf::table_view const&,
                                                    cudf::selection_view const&,
                                                    cuda::stream_ref,
                                                    cudf::memory_resources) const;

}  // namespace cudf::detail
