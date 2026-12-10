/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "algebraic_segmented_reduction.cuh"
#include "minmax_special_case.cuh"
#include "update_validity.hpp"

#include <cudf/column/column_device_view.cuh>
#include <cudf/column/column_factories.hpp>
#include <cudf/detail/aggregation/aggregation.hpp>
#include <cudf/detail/gather.hpp>
#include <cudf/reduction/detail/segmented_reduction.cuh>
#include <cudf/strings/string_view.cuh>
#include <cudf/table/table_view.hpp>

#include <cuda/iterator>

namespace cudf::reduction::detail {

namespace {
struct reduce_string_argminmax_fn {
  column_device_view const d_col;
  bool const arg_min;
  null_policy null_handler;

  __device__ size_type operator()(size_type const& lhs_idx, size_type const& rhs_idx) const
  {
    // CUB segmented reduce calls with OOB indices
    if (lhs_idx < 0 || lhs_idx >= d_col.size()) { return rhs_idx; }
    if (rhs_idx < 0 || rhs_idx >= d_col.size()) { return lhs_idx; }
    if (d_col.is_null(lhs_idx)) { return null_handler == null_policy::INCLUDE ? lhs_idx : rhs_idx; }
    if (d_col.is_null(rhs_idx)) { return null_handler == null_policy::INCLUDE ? rhs_idx : lhs_idx; }
    auto const less = d_col.element<string_view>(lhs_idx) < d_col.element<string_view>(rhs_idx);
    return less == arg_min ? lhs_idx : rhs_idx;
  }
};
}  // namespace

std::unique_ptr<column> string_segmented_minmax(column_view const& col,
                                                device_span<size_type const> offsets,
                                                bool is_argmin,
                                                null_policy null_handling,
                                                cuda::stream_ref stream,
                                                cudf::memory_resources mr)
{
  auto device_col         = cudf::column_device_view::create(col, stream, mr.get_temporary_mr());
  auto it                 = cuda::counting_iterator<cudf::size_type>{0};
  auto const num_segments = static_cast<size_type>(offsets.size()) - 1;
  auto string_comparator  = reduce_string_argminmax_fn{*device_col, is_argmin, null_handling};
  auto const identity = is_argmin ? cudf::detail::ARGMIN_SENTINEL : cudf::detail::ARGMAX_SENTINEL;

  auto gather_map    = make_fixed_width_column(data_type{type_to_id<size_type>()},
                                            num_segments,
                                            mask_state::UNALLOCATED,
                                            stream,
                                            mr.as_temporary());
  auto gather_map_it = gather_map->mutable_view().begin<size_type>();

  segmented_reduce(
    it, offsets.begin(), offsets.end(), gather_map_it, string_comparator, identity, stream, mr);

  auto result = std::move(cudf::detail::gather(table_view{{col}},
                                               *gather_map,
                                               cudf::out_of_bounds_policy::NULLIFY,
                                               cudf::negative_index_policy::NOT_ALLOWED,
                                               stream,
                                               mr)
                            ->release()[0]);
  segmented_update_validity(*result, col, offsets, null_handling, std::nullopt, stream, mr);
  return result;
}

template <>
struct segmented_reduce_special_case<aggregation::MIN>
  : segmented_minmax_special_case<aggregation::MIN> {};

template std::unique_ptr<column> algebraic_segmented_reduce<aggregation::MIN>(
  column_view const&,
  device_span<size_type const>,
  data_type,
  null_policy,
  std::optional<std::reference_wrapper<scalar const>>,
  segmented_reduce_aggregation const&,
  cuda::stream_ref,
  cudf::memory_resources);

}  // namespace cudf::reduction::detail
