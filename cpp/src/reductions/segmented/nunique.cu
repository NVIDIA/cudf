/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "update_validity.hpp"

#include <cudf/column/column_device_view.cuh>
#include <cudf/column/column_factories.hpp>
#include <cudf/detail/iterator.cuh>
#include <cudf/detail/labeling/label_segments.cuh>
#include <cudf/detail/row_operator/equality.cuh>
#include <cudf/reduction/detail/segmented_reduction.cuh>
#include <cudf/reduction/detail/segmented_reduction_functions.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cuda/buffer>
#include <cuda/iterator>
#include <cuda/stream>
#include <thrust/transform.h>

namespace cudf {
namespace reduction {
namespace detail {
namespace {
template <typename ComparatorType, typename OffsetIterator, typename LabelIterator>
struct is_unique_fn {
  column_device_view const d_col;
  ComparatorType row_equal;
  null_policy null_handling;
  OffsetIterator offsets;
  LabelIterator labels;
  size_type num_segments;

  __device__ size_type operator()(size_type idx) const
  {
    if (null_handling == null_policy::EXCLUDE && d_col.is_null(idx)) { return 0; }
    auto const segment_start = offsets[labels[idx]];
    if (idx < segment_start || idx >= offsets[num_segments]) { return 0; }
    return static_cast<size_type>(segment_start == idx || (!row_equal(idx, idx - 1)));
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

  auto const num_segments = static_cast<size_type>(offsets.size() - 1);
  if (num_segments == 0) { return cudf::make_empty_column(type_id::INT32); }

  // compute the unique identifiers within each segment
  auto const identifiers = [&] {
    cudf::memory_resources mrs(mr);
    auto const temp_mr = mrs.get_temporary_mr();
    auto const d_col   = column_device_view::create(col, stream, temp_mr);
    auto const comparator =
      cudf::detail::row::equality::self_comparator{table_view({col}), stream, temp_mr};
    auto const row_equal =
      comparator.equal_to<false>(cudf::nullate::DYNAMIC{col.has_nulls()}, null_equality::EQUAL);

    auto labels = cuda::device_buffer<size_type>(stream, temp_mr, col.size(), cuda::no_init);
    // Extend the outer segments to label absolute column rows. The predicate ignores
    // rows outside the requested range.
    auto const label_offsets = cudf::detail::make_counting_transform_iterator(
      0,
      [boundaries = offsets.data(), num_segments, rows = col.size()] __device__(
        size_type i) -> size_type {
        return i == 0 ? size_type{0} : (i == num_segments ? rows : boundaries[i]);
      });
    cudf::detail::label_segments(label_offsets,
                                 label_offsets + offsets.size(),
                                 labels.begin(),
                                 labels.end(),
                                 stream,
                                 mrs.as_temporary());
    auto fn =
      is_unique_fn{*d_col, row_equal, null_handling, offsets.begin(), labels.begin(), num_segments};

    auto identifiers = cuda::device_buffer<size_type>(stream, temp_mr, col.size(), cuda::no_init);
    thrust::transform(rmm::exec_policy_nosync(stream, temp_mr),
                      cuda::counting_iterator<size_type>{0},
                      cuda::counting_iterator<size_type>{col.size()},
                      identifiers.begin(),
                      fn);
    return identifiers;
  }();

  auto result = cudf::make_numeric_column(
    data_type(type_to_id<size_type>()), num_segments, cudf::mask_state::UNALLOCATED, stream, mr);

  // Sum the unique identifiers within each segment
  auto add_op = op::sum{};
  cudf::reduction::detail::segmented_reduce(identifiers.begin(),
                                            offsets.begin(),
                                            offsets.end(),
                                            result->mutable_view().data<size_type>(),
                                            add_op.get_binary_op(),
                                            0,
                                            stream,
                                            cudf::get_current_device_resource_ref());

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
