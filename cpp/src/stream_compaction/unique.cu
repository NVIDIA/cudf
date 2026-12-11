/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "stream_compaction_common.cuh"

#include <cudf/column/column_device_view.cuh>
#include <cudf/column/column_factories.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/detail/algorithms/copy_if.cuh>
#include <cudf/detail/copy.hpp>
#include <cudf/detail/gather.hpp>
#include <cudf/detail/iterator.cuh>
#include <cudf/detail/nvtx/ranges.hpp>
#include <cudf/detail/row_operator/equality.cuh>
#include <cudf/detail/sorting.hpp>
#include <cudf/detail/stream_compaction.hpp>
#include <cudf/detail/utilities/execution_env.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <rmm/exec_policy.hpp>

#include <cuda/buffer>
#include <cuda/iterator>
#include <cuda/std/functional>
#include <cuda/std/iterator>
#include <cuda/stream>

#include <utility>
#include <vector>

namespace cudf {
namespace detail {
std::unique_ptr<table> unique(table_view const& input,
                              std::vector<size_type> const& keys,
                              duplicate_keep_option keep,
                              null_equality nulls_equal,
                              cuda::stream_ref stream,
                              cudf::memory_resources mr)
{
  // If keep is KEEP_ANY, just alias it to KEEP_FIRST.
  if (keep == duplicate_keep_option::KEEP_ANY) { keep = duplicate_keep_option::KEEP_FIRST; }

  auto const num_rows = input.num_rows();
  if (num_rows == 0 or input.num_columns() == 0 or keys.empty()) { return empty_like(input); }

  cudf::memory_resources mrs(mr);
  auto temp_mr        = mrs.get_temporary_mr();
  auto unique_indices = make_numeric_column(data_type{type_to_id<size_type>()},
                                            num_rows,
                                            mask_state::UNALLOCATED,
                                            stream,
                                            mrs.as_temporary());
  auto mutable_view =
    mutable_column_device_view::create(*unique_indices, stream, mrs.as_temporary());
  auto keys_view = input.select(keys);

  auto comp = cudf::detail::row::equality::self_comparator(keys_view, stream, temp_mr);

  size_type const unique_size = [&] {
    if (cudf::detail::has_nested_columns(keys_view)) {
      // Using a temporary buffer for intermediate transform results from the functor containing
      // the comparator speeds up compile-time significantly without much degradation in
      // runtime performance over using the comparator directly in thrust::unique_copy.
      auto row_equal =
        comp.equal_to<true>(nullate::DYNAMIC{has_nested_nulls(keys_view)}, nulls_equal);
      auto d_results = cuda::device_buffer<bool>(stream, temp_mr, num_rows, cuda::no_init);
      auto itr       = cuda::counting_iterator<size_type>{0};
      thrust::transform(
        cudf::detail::exec_policy_nosync(stream, mrs),
        itr,
        itr + num_rows,
        d_results.begin(),
        unique_copy_fn<decltype(itr), decltype(row_equal)>{itr, keep, row_equal, num_rows - 1});
      auto result_end = cudf::detail::copy_if(itr,
                                              itr + num_rows,
                                              d_results.begin(),
                                              mutable_view->begin<size_type>(),
                                              cuda::std::identity{},
                                              stream,
                                              mrs.as_temporary());
      return static_cast<size_type>(
        cuda::std::distance(mutable_view->begin<size_type>(), result_end));
    } else {
      // Using thrust::unique_copy with the comparator directly will compile more slowly but
      // improves runtime by up to 2x over the transform/copy_if approach above.
      auto row_equal =
        comp.equal_to<false>(nullate::DYNAMIC{has_nested_nulls(keys_view)}, nulls_equal);
      auto result_end = unique_copy(cuda::counting_iterator<size_type>{0},
                                    cuda::counting_iterator<size_type>{num_rows},
                                    mutable_view->begin<size_type>(),
                                    row_equal,
                                    keep,
                                    stream,
                                    mrs.as_temporary());
      return static_cast<size_type>(
        cuda::std::distance(mutable_view->begin<size_type>(), result_end));
    }
  }();
  auto indices_view = cudf::detail::slice(column_view(*unique_indices), 0, unique_size, stream);

  // gather unique rows and return
  return detail::gather(input,
                        indices_view,
                        out_of_bounds_policy::DONT_CHECK,
                        negative_index_policy::NOT_ALLOWED,
                        stream,
                        mr);
}
}  // namespace detail

std::unique_ptr<table> unique(table_view const& input,
                              std::vector<size_type> const& keys,
                              duplicate_keep_option const keep,
                              null_equality nulls_equal,
                              cuda::stream_ref stream,
                              cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  return detail::unique(input, keys, keep, nulls_equal, stream, mr);
}

}  // namespace cudf
