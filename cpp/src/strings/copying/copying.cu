/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf/column/column_factories.hpp>
#include <cudf/detail/bytes_column.hpp>
#include <cudf/detail/copy.hpp>
#include <cudf/detail/null_mask.hpp>
#include <cudf/detail/offsets_iterator_factory.cuh>
#include <cudf/detail/utilities/execution_env.hpp>
#include <cudf/strings/detail/copying.hpp>
#include <cudf/strings/detail/utilities.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cuda/buffer>
#include <cuda/functional>
#include <cuda/stream>
#include <thrust/transform.h>

namespace cudf {
namespace strings {
namespace detail {

std::unique_ptr<cudf::column> copy_slice(cudf::detail::bytes_column_view const& input,
                                         size_type start,
                                         size_type end,
                                         cuda::stream_ref stream,
                                         cudf::memory_resources mr)
{
  if (input.is_empty()) { return make_empty_column(input.type()); }
  CUDF_EXPECTS(((start >= 0) && (start < end)), "Invalid start parameter value.");
  auto const strings_count  = end - start;
  auto const offsets_offset = start + input.offset();

  // slice the offsets child column
  auto offsets_column = std::make_unique<cudf::column>(
    cudf::detail::slice(
      input.offsets(), {offsets_offset, offsets_offset + strings_count + 1}, stream)
      .front(),
    stream,
    mr);
  auto const chars_offset =
    offsets_offset == 0 ? 0L : get_offset_value(offsets_column->view(), 0, stream);
  if (chars_offset > 0) {
    // adjust the individual offset values only if needed
    auto d_offsets =
      cudf::detail::offsetalator_factory::make_output_iterator(offsets_column->mutable_view());
    auto input_offsets =
      cudf::detail::offsetalator_factory::make_input_iterator(input.offsets(), offsets_offset);
    thrust::transform(cudf::detail::exec_policy_nosync(stream, mr),
                      input_offsets,
                      input_offsets + offsets_column->size(),
                      d_offsets,
                      cuda::proclaim_return_type<int64_t>(
                        [chars_offset] __device__(auto offset) { return offset - chars_offset; }));
  }

  // slice the chars child column
  auto const data_size =
    static_cast<std::size_t>(get_offset_value(offsets_column->view(), strings_count, stream));
  auto chars_buffer =
    cuda::device_buffer<char>{stream,
                              mr.get_output_mr(),
                              input.chars_begin(stream) + chars_offset,
                              input.chars_begin(stream) + chars_offset + (data_size)};

  // slice the null mask
  auto null_mask = cudf::detail::copy_bitmask(
    input.null_mask(), offsets_offset, offsets_offset + strings_count, stream, mr);

  auto null_count =
    cudf::detail::null_count(null_mask.data(), 0, strings_count, stream, mr.as_temporary());

  return cudf::detail::make_bytes_column(input.type(),
                                         strings_count,
                                         std::move(offsets_column),
                                         std::move(chars_buffer),
                                         null_count,
                                         std::move(null_mask));
}

}  // namespace detail
}  // namespace strings
}  // namespace cudf
