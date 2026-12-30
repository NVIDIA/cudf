/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cudf/lists/values_view.hpp>
#include <cudf/numeric_types.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/concepts.hpp>

#include <cuda/std/cstdint>

#include <cstddef>

namespace CUDF_EXPORT cudf {

namespace concepts {

template <typename T>
concept encoded_value =
  fixed_width<T> || string_view<T> || user_data<T> ||
  (values_view<T> && (fixed_width<typename T::value_type> || string_view<typename T::value_type> ||
                      user_data<typename T::value_type>));

}  // namespace concepts

using encoded_value_type_int = uint8_t;

enum class [[nodiscard]] encoded_value_type : encoded_value_type_int {
  INT8   = 0,
  INT16  = 1,
  INT32  = 2,
  INT64  = 3,
  INT128 = 4,

  UINT8   = 5,
  UINT16  = 6,
  UINT32  = 7,
  UINT64  = 8,
  UINT128 = 9,

  FLOAT32 = 10,
  FLOAT64 = 11,

  BOOL8 = 12,

  DECIMAL32  = 13,
  DECIMAL64  = 14,
  DECIMAL128 = 15,

  TIMESTAMP_DAYS         = 16,
  TIMESTAMP_SECONDS      = 17,
  TIMESTAMP_MILLISECONDS = 18,
  TIMESTAMP_MICROSECONDS = 19,
  TIMESTAMP_NANOSECONDS  = 20,

  DURATION_DAYS         = 21,
  DURATION_SECONDS      = 22,
  DURATION_MILLISECONDS = 23,
  DURATION_MICROSECONDS = 24,
  DURATION_NANOSECONDS  = 25,

  STRING_VIEW = 26,
  USER_DATA   = 27,

  _NESTED_SHIFT = 6,
  _NESTED_MASK  = (1 << _NESTED_SHIFT) - 1,
  LIST          = 1 << _NESTED_SHIFT
};

[[nodiscard]] CUDF_HOST_DEVICE constexpr encoded_value_type operator|(
  encoded_value_type lhs, encoded_value_type rhs) noexcept
{
  return static_cast<encoded_value_type>(static_cast<encoded_value_type_int>(lhs) |
                                         static_cast<encoded_value_type_int>(rhs));
}

[[nodiscard]] CUDF_HOST_DEVICE constexpr encoded_value_type operator&(
  encoded_value_type lhs, encoded_value_type rhs) noexcept
{
  return static_cast<encoded_value_type>(static_cast<encoded_value_type_int>(lhs) &
                                         static_cast<encoded_value_type_int>(rhs));
}

[[nodiscard]] CUDF_HOST_DEVICE constexpr encoded_value_type operator~(
  encoded_value_type value) noexcept
{
  return static_cast<encoded_value_type>(~static_cast<encoded_value_type_int>(value));
}

struct [[nodiscard]] encoded_type {
  CUDF_HOST_DEVICE constexpr encoded_type() = default;

  CUDF_HOST_DEVICE constexpr encoded_type(encoded_value_type type,
                                          numeric::scale_type scale = numeric::scale_type{0})
    : _value_type{type}, _scale{scale}
  {
  }

  void validate() const;

  [[nodiscard]] CUDF_HOST_DEVICE constexpr encoded_value_type value_type() const noexcept
  {
    return _value_type;
  }

  [[nodiscard]] CUDF_HOST_DEVICE constexpr encoded_value_type element_type() const noexcept
  {
    return _value_type & encoded_value_type::_NESTED_MASK;
  }

  [[nodiscard]] CUDF_HOST_DEVICE constexpr bool is_list() const noexcept
  {
    return (_value_type & ~encoded_value_type::_NESTED_MASK) == encoded_value_type::LIST;
  }

  [[nodiscard]] CUDF_HOST_DEVICE constexpr numeric::scale_type scale() const noexcept
  {
    return _scale;
  }

  [[nodiscard]] CUDF_HOST_DEVICE constexpr bool operator==(encoded_type other) const noexcept
  {
    return value_type() == other.value_type() && scale() == other.scale();
  }

 private:
  encoded_value_type _value_type{encoded_value_type::INT8};
  numeric::scale_type _scale{0};
};

[[nodiscard]] encoded_type as_encoded_type(type_id type,
                                           numeric::scale_type scale = numeric::scale_type{0});

[[nodiscard]] data_type decoded_type_of(encoded_type type);

[[nodiscard]] char const* cxx_name_of(encoded_value_type type);

[[nodiscard]] std::size_t size_of(encoded_type type);

}  // namespace CUDF_EXPORT cudf
