/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cudf/column/column_device_view.cuh>
#include <cudf/detail/bytes_column.hpp>
#include <cudf/strings/string_view.cuh>
#include <cudf/types.hpp>

#include <cuda/iterator>
#include <cuda/std/optional>

namespace cudf::detail {

/**
 * @brief Returns the bytes of row `idx` of a `STRING` or `BINARY` column as a `string_view`
 *
 * The copying operations shared by both bytes types move bytes without interpreting them, so they
 * use `string_view` as the pointer/size type for either column type.
 */
struct bytes_element_accessor {
  column_device_view col;  ///< A `STRING` or `BINARY` column

  /**
   * @brief Returns the bytes of row `idx`
   *
   * @param idx Row index
   * @return The row's bytes
   */
  __device__ string_view operator()(size_type idx) const { return col.element<string_view>(idx); }
};

/**
 * @brief Returns an iterator over the rows of a `STRING` or `BINARY` column as `string_view`s
 *
 * Unlike `column_device_view::begin<string_view>()`, this accepts both bytes types. Null rows are
 * not checked.
 *
 * @param col A `STRING` or `BINARY` column
 * @return Iterator over the rows' bytes
 */
inline auto make_bytes_element_iterator(column_device_view const& col)
{
  return cuda::transform_iterator(cuda::counting_iterator<size_type>{0},
                                  bytes_element_accessor{col});
}

/**
 * @brief Returns the bytes of row `idx` of a `STRING` or `BINARY` column, or no value if the row
 * is null
 */
struct bytes_optional_accessor {
  column_device_view col;  ///< A `STRING` or `BINARY` column
  bool has_nulls;          ///< Whether to check the null mask

  /**
   * @brief Returns the bytes of row `idx`, or no value if it is null
   *
   * @param idx Row index
   * @return The row's bytes, or no value
   */
  __device__ cuda::std::optional<string_view> operator()(size_type idx) const
  {
    if (has_nulls and col.is_null_nocheck(idx)) { return cuda::std::nullopt; }
    return col.element<string_view>(idx);
  }
};

/**
 * @brief Returns an iterator over the rows of a `STRING` or `BINARY` column as
 * `cuda::std::optional<string_view>`s that have no value for null rows
 *
 * @param col A `STRING` or `BINARY` column
 * @param has_nulls Whether to check the null mask
 * @return Iterator over the rows' bytes
 */
inline auto make_bytes_optional_iterator(column_device_view const& col, bool has_nulls)
{
  return cuda::transform_iterator(cuda::counting_iterator<size_type>{0},
                                  bytes_optional_accessor{col, has_nulls});
}

}  // namespace cudf::detail
