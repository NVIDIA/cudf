/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf/detail/bytes_column.hpp>
#include <cudf/detail/nvtx/ranges.hpp>
#include <cudf/strings/detail/utilities.hpp>
#include <cudf/utilities/error.hpp>

#include <utility>
#include <vector>

namespace cudf {
namespace detail {

bytes_column_view::bytes_column_view(column_view column) : column_view(column)
{
  CUDF_EXPECTS(is_bytes_type(type()),
               "bytes_column_view only supports STRING and BINARY columns",
               cudf::data_type_error);
}

bytes_column_view::bytes_column_view(strings_column_view const& strings)
  : column_view(strings.parent())
{
}

column_view bytes_column_view::parent() const { return static_cast<column_view>(*this); }

column_view bytes_column_view::offsets() const
{
  CUDF_EXPECTS(num_children() > 0, "bytes column has no children");
  return child(offsets_column_index);
}

int64_t bytes_column_view::chars_size(cuda::stream_ref stream) const
{
  if (size() == 0) { return 0L; }
  return cudf::strings::detail::get_offset_value(offsets(), offsets().size() - 1, stream);
}

bytes_column_view::chars_iterator bytes_column_view::chars_begin(cuda::stream_ref) const noexcept
{
  return head<char>();
}

bytes_column_view::chars_iterator bytes_column_view::chars_end(cuda::stream_ref stream) const
{
  return chars_begin(stream) + chars_size(stream);
}

std::unique_ptr<column> make_bytes_column(data_type type,
                                          size_type num_rows,
                                          std::unique_ptr<column> offsets_column,
                                          cuda::device_buffer<char>&& chars_buffer,
                                          size_type null_count,
                                          cuda::device_buffer<bitmask_type>&& null_mask)
{
  CUDF_FUNC_RANGE();
  CUDF_EXPECTS(is_bytes_type(type),
               "make_bytes_column only supports STRING and BINARY columns",
               cudf::data_type_error);
  if (null_count > 0) { CUDF_EXPECTS(null_mask.size() > 0, "Column with nulls must be nullable."); }
  CUDF_EXPECTS(num_rows == offsets_column->size() - 1, "Invalid offsets column size.");
  CUDF_EXPECTS(offsets_column->null_count() == 0, "Offsets column should not contain nulls");

  std::vector<std::unique_ptr<column>> children;
  children.emplace_back(std::move(offsets_column));

  return std::make_unique<column>(
    type, num_rows, std::move(chars_buffer), std::move(null_mask), null_count, std::move(children));
}

}  // namespace detail
}  // namespace cudf
