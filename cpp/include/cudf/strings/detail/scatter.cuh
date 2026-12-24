/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cudf/column/column_factories.hpp>
#include <cudf/detail/utilities/execution_env.hpp>
#include <cudf/strings/detail/strings_column_factories.cuh>
#include <cudf/strings/detail/utilities.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cuda/buffer>
#include <cuda/functional>
#include <cuda/iterator>
#include <cuda/std/iterator>
#include <cuda/stream>
#include <thrust/scatter.h>

namespace cudf {
namespace strings {
namespace detail {
/**
 * @brief Scatters strings or binary rows into a copy of the target column
 * according to a scatter map.
 *
 * The scatter is performed according to the scatter iterator such that row
 * `scatter_map[i]` of the output column is replaced by the source string.
 * All other rows of the output column equal corresponding rows of the target table.
 *
 * If the same index appears more than once in the scatter map, the result is
 * undefined.
 *
 * The caller must update the null mask in the output column.
 *
 * @tparam SourceIterator must produce string_view objects
 * @tparam MapIterator must produce index values within the target column.
 *
 * @param begin Begin iterator of source strings to scatter into the output column.
 * @param end End iterator of source strings to scatter into the output column.
 * @param scatter_map Iterator of indices into the output column.
 * @param target The set of columns into which values from the source column
 *        are to be scattered.
 * @param stream CUDA stream used for device memory operations and kernel launches.
 * @param mr Device memory resource used to allocate the returned column's device memory
 * @return New column of the same type as `target`.
 */
template <typename SourceIterator, typename MapIterator>
std::unique_ptr<column> scatter(SourceIterator begin,
                                SourceIterator end,
                                MapIterator scatter_map,
                                cudf::detail::bytes_column_view const& target,
                                cuda::stream_ref stream,
                                cudf::memory_resources mr)
{
  if (target.is_empty()) return make_empty_column(target.type());

  // create vector of string_view's to scatter into
  auto target_vector = create_string_vector_from_column(target, stream, mr.as_temporary());

  // this ensures empty strings are not mapped to nulls in the make_strings_column function
  auto const size = cuda::std::distance(begin, end);
  auto itr        = cuda::transform_iterator(
    begin, cuda::proclaim_return_type<string_view>([] __device__(string_view const sv) {
      return sv.empty() ? string_view{} : sv;
    }));

  // do the scatter
  thrust::scatter(cudf::detail::exec_policy_nosync(stream, mr),
                  itr,
                  itr + size,
                  scatter_map,
                  target_vector.begin());

  // build the output column; null rows are string_view{nullptr, 0}
  auto pairs = cuda::transform_iterator(
    target_vector.begin(),
    cuda::proclaim_return_type<string_index_pair>([] __device__(string_view const sv) {
      return sv.data() == nullptr ? string_index_pair{nullptr, 0}
                                  : string_index_pair{sv.data(), sv.size_bytes()};
    }));
  return make_bytes_column(target.type(), pairs, pairs + target_vector.size(), stream, mr);
}

}  // namespace detail
}  // namespace strings
}  // namespace cudf
