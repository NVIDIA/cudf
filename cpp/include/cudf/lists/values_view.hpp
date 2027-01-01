/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cudf/detail/codec_null_mask.hpp>
#include <cudf/strings/string_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/concepts.hpp>

#include <cuda/std/cstdint>
#include <cuda/std/iterator>
#include <cuda/std/span>
#include <cuda/std/type_traits>

namespace CUDF_EXPORT cudf {

template <typename T>
struct [[nodiscard]] values_view {
  using value_type = T;
  using size_type  = int64_t;

  CUDF_HOST_DEVICE constexpr values_view() noexcept
    : values_view{nullptr, 0, numeric::scale_type{0}}
  {
  }

  CUDF_HOST_DEVICE constexpr values_view(void const* data,
                                         int64_t size,
                                         numeric::scale_type scale) noexcept
    : values_view{data, size, scale, nullptr, sizeof(int32_t), nullptr, 0}
  {
  }

  CUDF_HOST_DEVICE constexpr values_view(void const* data,
                                         int64_t size,
                                         numeric::scale_type scale,
                                         void const* offsets,
                                         int32_t offset_size,
                                         void const* nullmask,
                                         int64_t row_offset,
                                         int64_t string_offsets_offset = 0) noexcept
    : _row_offset{row_offset},
      _string_offsets_offset{string_offsets_offset},
      _data{data},
      _size{size},
      _scale{scale},
      _varlen_offset_size{offset_size},
      _varlen_offsets{offsets},
      _nullmask{nullmask}
  {
  }

  template <typename U>
    requires((concepts::rep_layout_compatible<T> || concepts::user_data<T>) &&
             cuda::std::is_convertible_v<U (*)[], T const (*)[]>)
  CUDF_HOST_DEVICE constexpr values_view(cuda::std::span<U> data,
                                         cuda::std::span<bitmask_type const> nullmask = {},
                                         int64_t offset                               = 0) noexcept
    : values_view{data.data(),
                  cuda::std::ssize(data) - offset,
                  numeric::scale_type{0},
                  nullptr,
                  sizeof(int32_t),
                  nullmask.data(),
                  offset}
  {
  }

  template <typename Rep, concepts::fixed_point U = T>
    requires(cuda::std::is_same_v<cuda::std::remove_const_t<Rep>, typename U::rep>)
  CUDF_HOST_DEVICE constexpr values_view(cuda::std::span<Rep> data,
                                         numeric::scale_type scale,
                                         cuda::std::span<bitmask_type const> nullmask = {},
                                         int64_t offset                               = 0) noexcept
    : values_view{data.data(),
                  cuda::std::ssize(data) - offset,
                  scale,
                  nullptr,
                  sizeof(int32_t),
                  nullmask.data(),
                  offset}
  {
  }

  template <typename Character, typename Offset>
    requires(concepts::string_view<T> &&
             cuda::std::is_same_v<cuda::std::remove_const_t<Character>, char> &&
             (cuda::std::is_same_v<cuda::std::remove_const_t<Offset>, int32_t> ||
              cuda::std::is_same_v<cuda::std::remove_const_t<Offset>, int64_t>))
  CUDF_HOST_DEVICE constexpr values_view(cuda::std::span<Character> characters,
                                         cuda::std::span<Offset> offsets,
                                         cuda::std::span<bitmask_type const> nullmask = {},
                                         int64_t row_offset                           = 0,
                                         int64_t string_offsets_offset                = 0) noexcept
    : values_view{characters.data(),
                  offsets.empty()
                    ? int64_t{0}
                    : cuda::std::ssize(offsets) - 1 - row_offset - string_offsets_offset,
                  numeric::scale_type{0},
                  offsets.data(),
                  sizeof(Offset),
                  nullmask.data(),
                  row_offset,
                  string_offsets_offset}
  {
  }

  [[nodiscard]] CUDF_HOST_DEVICE constexpr void const* data() const noexcept
  {
    if constexpr (concepts::string_view<T>) {
      return _data;
    } else if constexpr (concepts::fixed_point<T>) {
      return static_cast<typename T::rep const*>(_data) + _row_offset;
    } else {
      return static_cast<T const*>(_data) + _row_offset;
    }
  }

  [[nodiscard]] CUDF_HOST_DEVICE constexpr int64_t size() const noexcept { return _size; }

  [[nodiscard]] CUDF_HOST_DEVICE constexpr int64_t chars_size() const noexcept
    requires concepts::string_view<T>
  {
    if (empty()) { return 0; }

    return string_offset(_size) - string_offset(0);
  }

  [[nodiscard]] CUDF_HOST_DEVICE constexpr numeric::scale_type scale() const noexcept
  {
    return _scale;
  }

  [[nodiscard]] CUDF_HOST_DEVICE constexpr void const* offsets() const noexcept
  {
    if constexpr (concepts::string_view<T>) {
      return static_cast<char const*>(_varlen_offsets) +
             (_string_offsets_offset + _row_offset) * _varlen_offset_size;
    } else {
      return _varlen_offsets;
    }
  }

  [[nodiscard]] CUDF_HOST_DEVICE constexpr int32_t offset_size() const noexcept
  {
    return _varlen_offset_size;
  }

  [[nodiscard]] CUDF_HOST_DEVICE constexpr bitmask_type const* nullmask() const noexcept
  {
    return static_cast<bitmask_type const*>(_nullmask);
  }

  [[nodiscard]] CUDF_HOST_DEVICE constexpr int64_t offset() const noexcept { return _row_offset; }

  [[nodiscard]] CUDF_HOST_DEVICE constexpr int64_t string_offsets_offset() const noexcept
  {
    return _string_offsets_offset;
  }

  [[nodiscard]] CUDF_HOST_DEVICE constexpr bool empty() const noexcept { return _size == 0; }

  [[nodiscard]] CUDF_HOST_DEVICE constexpr bool is_nullable() const noexcept
  {
    return _nullmask != nullptr;
  }

  [[nodiscard]] CUDF_HOST_DEVICE constexpr bool is_valid(int64_t index) const noexcept
  {
    return codec::detail::test_valid(nullmask(), _row_offset + index);
  }

  [[nodiscard]] CUDF_HOST_DEVICE constexpr bool is_null(int64_t index) const noexcept
  {
    return codec::detail::test_null(nullmask(), _row_offset + index);
  }

  [[nodiscard]] CUDF_HOST_DEVICE constexpr decltype(auto) element(int64_t index) const noexcept
  {
    if constexpr (concepts::string_view<T>) {
      auto first  = string_offset(index);
      auto length = string_offset(index + 1) - first;
      return string_view{static_cast<char const*>(_data) + first, length};
    } else if constexpr (concepts::fixed_point<T>) {
      using rep  = typename value_type::rep;
      auto value = static_cast<rep const*>(_data)[_row_offset + index];
      return value_type{numeric::scaled_integer<rep>{value, _scale}};
    } else {
      return static_cast<T const*>(_data)[_row_offset + index];
    }
  }

  [[nodiscard]] CUDF_HOST_DEVICE constexpr values_view subspan(int64_t offset,
                                                               int64_t count) const noexcept
  {
    return values_view{_data,
                       count,
                       _scale,
                       _varlen_offsets,
                       _varlen_offset_size,
                       _nullmask,
                       _row_offset + offset,
                       _string_offsets_offset};
  }

  [[nodiscard]] CUDF_HOST_DEVICE constexpr values_view subspan(int64_t offset) const noexcept
  {
    return subspan(offset, _size - offset);
  }

 private:
  [[nodiscard]] CUDF_HOST_DEVICE constexpr int64_t string_offset(int64_t index) const noexcept
  {
    return _varlen_offset_size == sizeof(int32_t)
             ? static_cast<int32_t const*>(
                 _varlen_offsets)[_string_offsets_offset + _row_offset + index]
             : static_cast<int64_t const*>(
                 _varlen_offsets)[_string_offsets_offset + _row_offset + index];
  }

  int64_t _row_offset;
  int64_t _string_offsets_offset;
  void const* _data;
  int64_t _size;
  numeric::scale_type _scale;
  int32_t _varlen_offset_size;
  void const* _varlen_offsets;
  void const* _nullmask;
};

}  // namespace CUDF_EXPORT cudf
