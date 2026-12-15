/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf/detail/nvtx/ranges.hpp>
#include <cudf/detail/row_operator/lexicographic.cuh>
#include <cudf/detail/utilities/execution_env.hpp>
#include <cudf/detail/utilities/vector_factories.hpp>
#include <cudf/table/table_device_view.cuh>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cuda/buffer>
#include <cuda/iterator>
#include <cuda/stream>
#include <thrust/count.h>
#include <thrust/sort.h>
#include <thrust/transform.h>

namespace cudf {
namespace detail {

bool is_sorted(cudf::table_view const& in,
               std::vector<order> const& column_order,
               std::vector<null_order> const& null_precedence,
               cuda::stream_ref stream,
               cudf::memory_resources mr)
{
  auto const comparator = detail::row::lexicographic::self_comparator{
    in, column_order, null_precedence, stream, mr.as_temporary()};

  if (cudf::detail::has_nested_columns(in)) {
    auto const device_comparator = comparator.less<true>(has_nested_nulls(in));

    // Using a temporary buffer for intermediate transform results from the lambda containing
    // the comparator speeds up compile-time significantly over using the comparator directly
    // in thrust::is_sorted.
    auto d_results =
      cuda::device_buffer<bool>(stream, mr.get_temporary_mr(), in.num_rows(), cuda::no_init);
    thrust::transform(cudf::detail::exec_policy_nosync(stream, mr),
                      cuda::counting_iterator<size_type>{0},
                      cuda::counting_iterator<size_type>{in.num_rows()},
                      d_results.begin(),
                      [device_comparator] __device__(auto idx) -> bool {
                        // equal adjacent rows are in order: only a row less than its
                        // predecessor breaks the ordering
                        return (idx == 0) || !device_comparator(idx, idx - 1);
                      });

    return thrust::count(cudf::detail::exec_policy_nosync(stream, mr),
                         d_results.begin(),
                         d_results.end(),
                         false) == 0;
  } else {
    auto const device_comparator = comparator.less<false>(has_nested_nulls(in));

    return thrust::is_sorted(cudf::detail::exec_policy_nosync(stream, mr),
                             cuda::counting_iterator<size_type>{0},
                             cuda::counting_iterator<size_type>{in.num_rows()},
                             device_comparator);
  }
}

}  // namespace detail

bool is_sorted(cudf::table_view const& in,
               std::vector<order> const& column_order,
               std::vector<null_order> const& null_precedence,
               cuda::stream_ref stream,
               cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  if (in.num_columns() == 0 || in.num_rows() == 0) { return true; }

  if (not column_order.empty()) {
    CUDF_EXPECTS(static_cast<unsigned int>(in.num_columns()) == column_order.size(),
                 "Number of columns in the table doesn't match the vector column_order's size .\n");
  }

  if (not null_precedence.empty()) {
    CUDF_EXPECTS(
      static_cast<unsigned int>(in.num_columns()) == null_precedence.size(),
      "Number of columns in the table doesn't match the vector null_precedence's size .\n");
  }

  return detail::is_sorted(in, column_order, null_precedence, stream, mr);
}

}  // namespace cudf
