/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cudf/types.hpp>
#include <cudf/utilities/export.hpp>

#include <cuda/std/algorithm>

#include <cstdint>

/**
 * @file
 * @brief Class definition for `cudf::binary_view`.
 */

namespace CUDF_EXPORT cudf {

/**
 * @brief A non-owning, immutable view of a variable-length sequence of bytes.
 *
 * The caller must maintain the device memory for the lifetime of this object.
 * Binary values have no character encoding; comparisons use unsigned-byte
 * lexicographic ordering.
 */
class binary_view {
 public:
  using value_type     = uint8_t;            ///< The type of each byte
  using const_iterator = value_type const*;  ///< Iterator over the bytes

  /**
   * @brief Constructs an empty view.
   */
  CUDF_HOST_DEVICE constexpr binary_view() = default;

  /**
   * @brief Constructs a view over `size` bytes beginning at `data`.
   *
   * @param data Pointer to the first byte
   * @param size Number of bytes
   */
  CUDF_HOST_DEVICE constexpr binary_view(value_type const* data, size_type size)
    : _data{data}, _size{size}
  {
  }

  /**
   * @brief Returns the number of bytes in this value.
   *
   * @return The number of bytes
   */
  CUDF_HOST_DEVICE [[nodiscard]] constexpr size_type size_bytes() const noexcept { return _size; }

  /**
   * @brief Returns a pointer to the first byte.
   *
   * @return Pointer to the first byte
   */
  CUDF_HOST_DEVICE [[nodiscard]] constexpr value_type const* data() const noexcept { return _data; }

  /**
   * @brief Returns whether this value contains no bytes.
   *
   * @return true if the value has no bytes
   */
  CUDF_HOST_DEVICE [[nodiscard]] constexpr bool empty() const noexcept { return _size == 0; }

  /**
   * @brief Returns an iterator to the first byte.
   *
   * @return Iterator to the first byte
   */
  CUDF_HOST_DEVICE [[nodiscard]] constexpr const_iterator begin() const noexcept { return _data; }
  /**
   * @brief Returns an iterator past the last byte.
   *
   * @return Iterator past the last byte
   */
  CUDF_HOST_DEVICE [[nodiscard]] constexpr const_iterator end() const noexcept
  {
    return _data + _size;
  }

  /**
   * @brief Returns the byte at `index`.
   *
   * @param index Position of the byte, less than `size_bytes()`
   * @return The byte at `index`
   */
  CUDF_HOST_DEVICE [[nodiscard]] constexpr value_type operator[](size_type index) const noexcept
  {
    return _data[index];
  }

  /**
   * @brief Compares values using unsigned-byte lexicographic ordering.
   *
   * A value that is a prefix of a longer value orders first.
   *
   * @param rhs The value to compare with
   * @return Negative if this value orders before `rhs`, positive if after, zero if equal
   */
  CUDF_HOST_DEVICE [[nodiscard]] constexpr int compare(binary_view rhs) const noexcept
  {
    auto const count = cuda::std::min(_size, rhs._size);
    for (size_type i = 0; i < count; ++i) {
      if (_data[i] < rhs._data[i]) { return -1; }
      if (_data[i] > rhs._data[i]) { return 1; }
    }
    return (_size > rhs._size) - (_size < rhs._size);
  }

  /**
   * @brief Returns whether this value equals `rhs`.
   *
   * @param rhs The value to compare with
   * @return The result of the comparison
   */
  CUDF_HOST_DEVICE [[nodiscard]] constexpr bool operator==(binary_view rhs) const noexcept
  {
    return compare(rhs) == 0;
  }

  /**
   * @brief Returns whether this value does not equal `rhs`.
   *
   * @param rhs The value to compare with
   * @return The result of the comparison
   */
  CUDF_HOST_DEVICE [[nodiscard]] constexpr bool operator!=(binary_view rhs) const noexcept
  {
    return not(*this == rhs);
  }

  /**
   * @brief Returns whether this value orders before `rhs`.
   *
   * @param rhs The value to compare with
   * @return The result of the comparison
   */
  CUDF_HOST_DEVICE [[nodiscard]] constexpr bool operator<(binary_view rhs) const noexcept
  {
    return compare(rhs) < 0;
  }

  /**
   * @brief Returns whether this value orders after `rhs`.
   *
   * @param rhs The value to compare with
   * @return The result of the comparison
   */
  CUDF_HOST_DEVICE [[nodiscard]] constexpr bool operator>(binary_view rhs) const noexcept
  {
    return compare(rhs) > 0;
  }

  /**
   * @brief Returns whether this value orders before or equals `rhs`.
   *
   * @param rhs The value to compare with
   * @return The result of the comparison
   */
  CUDF_HOST_DEVICE [[nodiscard]] constexpr bool operator<=(binary_view rhs) const noexcept
  {
    return compare(rhs) <= 0;
  }

  /**
   * @brief Returns whether this value orders after or equals `rhs`.
   *
   * @param rhs The value to compare with
   * @return The result of the comparison
   */
  CUDF_HOST_DEVICE [[nodiscard]] constexpr bool operator>=(binary_view rhs) const noexcept
  {
    return compare(rhs) >= 0;
  }

 private:
  value_type const* _data{};
  size_type _size{};
};

}  // namespace CUDF_EXPORT cudf
