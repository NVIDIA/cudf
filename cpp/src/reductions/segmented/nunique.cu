/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "update_validity.hpp"

#include <cudf/column/column_device_view.cuh>
#include <cudf/column/column_factories.hpp>
#include <cudf/detail/row_operator/equality.cuh>
#include <cudf/reduction/detail/segmented_reduction.cuh>
#include <cudf/reduction/detail/segmented_reduction_functions.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cuda/buffer>
#include <cuda/iterator>
#include <cuda/stream>
#include <thrust/for_each.h>
#include <thrust/transform.h>

namespace cudf {
namespace reduction {
namespace detail {
namespace {
/**
 * @brief Returns 1 if the row differs from the previous row, 0 otherwise
 *
 * Row 0 always returns 1 and null rows return 0 under `null_policy::EXCLUDE`.
 * Segment boundaries are ignored here and are handled by `mark_segment_start_fn`.
 */
template <typename ComparatorType>
struct is_unique_fn {
  column_device_view const d_col;
  ComparatorType row_equal;
  null_policy null_handling;

  __device__ size_type operator()(size_type idx) const
  {
    if (null_handling == null_policy::EXCLUDE && d_col.is_null(idx)) { return 0; }
    return static_cast<size_type>(idx == 0 || !row_equal(idx, idx - 1));
  }
};

/**
 * @brief Marks the first row of each non-empty segment as unique
 */
struct mark_segment_start_fn {
  column_device_view const d_col;
  null_policy null_handling;
  size_type const* offsets;
  size_type* identifiers;

  __device__ void operator()(size_type segment) const
  {
    auto const start = offsets[segment];
    // skipping empty segments ensures each start row has a single writer
    if (start >= offsets[segment + 1]) { return; }
    if (null_handling == null_policy::EXCLUDE && d_col.is_null(start)) { return; }
    identifiers[start] = 1;
  }
};
}  // namespace

std::unique_ptr<cudf::column> segmented_nunique(column_view const& col,
                                                device_span<size_type const> offsets,
                                                null_policy null_handling,
                                                cuda::stream_ref stream,
                                                cudf::memory_resources mr)
{
  // only support non-nested types
  CUDF_EXPECTS(!cudf::is_nested(col.type()),
               "segmented reduce nunique only supports non-nested column types");

  // compute the unique identifiers within each segment
  auto const identifiers = [&] {
    cudf::memory_resources mrs(mr);
    auto const temp_mr = mrs.get_temporary_mr();
    auto const d_col   = column_device_view::create(col, stream, temp_mr);
    auto const comparator =
      cudf::detail::row::equality::self_comparator{table_view({col}), stream, temp_mr};
    auto const row_equal =
      comparator.equal_to<false>(cudf::nullate::DYNAMIC{col.has_nulls()}, null_equality::EQUAL);

    auto identifiers = cuda::device_buffer<size_type>(stream, temp_mr, col.size(), cuda::no_init);
    thrust::transform(rmm::exec_policy_nosync(stream, temp_mr),
                      cuda::counting_iterator<size_type>{0},
                      cuda::counting_iterator<size_type>{col.size()},
                      identifiers.begin(),
                      is_unique_fn{*d_col, row_equal, null_handling});
    // The first row of each segment is always unique within that segment.
    // Rows outside of the given segments are never included in the reduction below.
    thrust::for_each(
      rmm::exec_policy_nosync(stream, temp_mr),
      cuda::counting_iterator<size_type>{0},
      cuda::counting_iterator<size_type>{static_cast<size_type>(offsets.size() - 1)},
      mark_segment_start_fn{*d_col, null_handling, offsets.data(), identifiers.data()});
    return identifiers;
  }();

  auto result = cudf::make_numeric_column(data_type(type_to_id<size_type>()),
                                          static_cast<size_type>(offsets.size() - 1),
                                          cudf::mask_state::UNALLOCATED,
                                          stream,
                                          mr);

  // Sum the unique identifiers within each segment
  auto add_op = op::sum{};
  cudf::reduction::detail::segmented_reduce(identifiers.begin(),
                                            offsets.begin(),
                                            offsets.end(),
                                            result->mutable_view().data<size_type>(),
                                            add_op.get_binary_op(),
                                            0,
                                            stream,
                                            mr);

  // Compute the output null mask
  // - only empty segments are tagged as null
  // - nulls are counted appropriately above per null_handling policy
  auto const bitmask_col = null_handling == null_policy::EXCLUDE ? col : result->view();
  cudf::reduction::detail::segmented_update_validity(
    *result, bitmask_col, offsets, null_policy::EXCLUDE, std::nullopt, stream, mr);

  return result;
}
}  // namespace detail
}  // namespace reduction
}  // namespace cudf
