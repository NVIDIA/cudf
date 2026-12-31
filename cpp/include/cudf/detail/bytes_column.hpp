/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/export.hpp>

#include <cuda/buffer>
#include <cuda/stream>

#include <memory>

/**
 * @file
 * @brief Internal view and factory shared by the two variable-width bytes column types, `STRING`
 * and `BINARY`.
 */

namespace CUDF_EXPORT cudf {
namespace detail {

/**
 * @brief Returns true if `type` is one of the variable-width bytes types, `STRING` or `BINARY`.
 *
 * Both are stored the same way: a buffer of bytes and an offsets child column with one more
 * element than the column has rows.
 *
 * @param type The data type to check
 * @return true if `type` is `STRING` or `BINARY`
 */
constexpr bool is_bytes_type(data_type type) noexcept
{
  return type.id() == type_id::STRING or type.id() == type_id::BINARY;
}

/**
 * @brief A wrapper around a `STRING` or `BINARY` column view that gives access to its offsets and
 * bytes.
 *
 * Copying operations (gather, scatter, concatenate, ...) only move bytes and offsets, so they are
 * implemented once on this view and produce a column of the same type as their input.
 */
class bytes_column_view : private column_view {
 public:
  /**
   * @brief Construct a view of a `STRING` or `BINARY` column
   *
   * @throw cudf::data_type_error if the column is not `STRING` or `BINARY`
   * @param column The column to wrap
   */
  bytes_column_view(column_view column);

  /**
   * @brief Construct a view of a strings column
   *
   * @param strings The strings column to wrap
   */
  bytes_column_view(strings_column_view const& strings);

  bytes_column_view(bytes_column_view&&)      = default;  ///< Move constructor
  bytes_column_view(bytes_column_view const&) = default;  ///< Copy constructor
  ~bytes_column_view() override               = default;
  /**
   * @brief Copy assignment operator
   *
   * @return Reference to this instance
   */
  bytes_column_view& operator=(bytes_column_view const&) = default;
  /**
   * @brief Move assignment operator
   *
   * @return Reference to this instance (after transferring ownership)
   */
  bytes_column_view& operator=(bytes_column_view&&) = default;

  static constexpr size_type offsets_column_index{0};  ///< Child index of the offsets column

  using column_view::has_nulls;
  using column_view::is_empty;
  using column_view::null_count;
  using column_view::null_mask;
  using column_view::offset;
  using column_view::size;
  using column_view::type;

  using chars_iterator = char const*;  ///< Byte iterator type

  /**
   * @brief Returns the parent column
   *
   * @return The parent column
   */
  [[nodiscard]] column_view parent() const;

  /**
   * @brief Returns the internal column of offsets
   *
   * @throw cudf::logic_error if this is an empty column
   * @return The offsets column
   */
  [[nodiscard]] column_view offsets() const;

  /**
   * @brief Returns the number of bytes in the bytes buffer, accounting for this view's offset and
   * size
   *
   * @param stream CUDA stream used to read the offsets
   * @return Number of bytes
   */
  [[nodiscard]] int64_t chars_size(cuda::stream_ref stream) const;

  /**
   * @brief Returns a pointer to the beginning of the bytes buffer
   *
   * The pointer does not account for this view's offset.
   *
   * @return Pointer to the first byte
   */
  [[nodiscard]] chars_iterator chars_begin(cuda::stream_ref) const noexcept;

  /**
   * @brief Returns a pointer to one past the last byte used by this view
   *
   * @param stream CUDA stream used to read the offsets
   * @return Pointer past the last byte
   */
  [[nodiscard]] chars_iterator chars_end(cuda::stream_ref stream) const;
};

/**
 * @brief Constructs a `STRING` or `BINARY` column from an offsets column and a bytes buffer
 *
 * @throw cudf::data_type_error if `type` is not `STRING` or `BINARY`
 *
 * @param type The type of the new column, `STRING` or `BINARY`
 * @param num_rows The number of rows in the new column
 * @param offsets_column Offsets column with `num_rows + 1` elements and no nulls
 * @param chars_buffer The bytes of all rows
 * @param null_count The number of null rows
 * @param null_mask The null mask, empty if `null_count` is 0
 * @return The new column
 */
std::unique_ptr<column> make_bytes_column(data_type type,
                                          size_type num_rows,
                                          std::unique_ptr<column> offsets_column,
                                          cuda::device_buffer<char>&& chars_buffer,
                                          size_type null_count,
                                          cuda::device_buffer<bitmask_type>&& null_mask);

}  // namespace detail
}  // namespace CUDF_EXPORT cudf
