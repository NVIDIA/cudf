/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cudf/types.hpp>

#include <cuda/std/cstdint>

namespace cudf {

struct [[nodiscard]] alignas(16) encoded_column_device_view {
  union header {
    struct fixed_width {
      int64_t row_offset;
      void const* values;
      bitmask_type const* nullmask;
      int32_t scale;
    };

    struct string {
      int64_t row_offset;
      int64_t string_offsets_offset;
      void const* string_offsets;
      char const* chars;
      bitmask_type const* nullmask;
    };

    struct fixed_width_dictionary {
      int64_t row_offset;
      int64_t indices_offset;
      int64_t values_offset;
      void const* indices;
      void const* values;
      bitmask_type const* nullmask;
      int32_t scale;
    };

    struct string_dictionary {
      int64_t row_offset;
      int64_t indices_offset;
      int64_t values_offset;
      int64_t string_offsets_offset;
      void const* indices;
      void const* string_offsets;
      char const* chars;
      bitmask_type const* nullmask;
    };

    struct fixed_width_list {
      int64_t row_offset;
      int64_t list_offsets_offset;
      int64_t values_offset;
      void const* list_offsets;
      void const* values;
      bitmask_type const* nullmask;
      bitmask_type const* element_nullmask;
      int32_t scale;
    };

    struct string_list {
      int64_t row_offset;
      int64_t list_offsets_offset;
      int64_t values_offset;
      int64_t string_offsets_offset;
      void const* list_offsets;
      void const* string_offsets;
      char const* chars;
      bitmask_type const* nullmask;
      bitmask_type const* element_nullmask;
    };

    struct user_defined {
      int64_t row_offset;
      void const* values;
      void const* validity;
    };

    struct user_data {
      void const* data;
    };

    struct indexed {
      int64_t row_offset;
    };

    fixed_width fixed_width;
    string string;
    fixed_width_dictionary fixed_width_dictionary;
    string_dictionary string_dictionary;
    fixed_width_list fixed_width_list;
    string_list string_list;
    user_defined user_defined;
    user_data user_data;
    indexed indexed;
  };

  CUDF_HOST_DEVICE explicit constexpr encoded_column_device_view(struct header::fixed_width value)
    : _header{.fixed_width = value}
  {
  }

  CUDF_HOST_DEVICE explicit constexpr encoded_column_device_view(struct header::string value)
    : _header{.string = value}
  {
  }

  CUDF_HOST_DEVICE explicit constexpr encoded_column_device_view(
    struct header::fixed_width_dictionary value)
    : _header{.fixed_width_dictionary = value}
  {
  }

  CUDF_HOST_DEVICE explicit constexpr encoded_column_device_view(
    struct header::string_dictionary value)
    : _header{.string_dictionary = value}
  {
  }

  CUDF_HOST_DEVICE explicit constexpr encoded_column_device_view(
    struct header::fixed_width_list value)
    : _header{.fixed_width_list = value}
  {
  }

  CUDF_HOST_DEVICE explicit constexpr encoded_column_device_view(struct header::string_list value)
    : _header{.string_list = value}
  {
  }

  CUDF_HOST_DEVICE explicit constexpr encoded_column_device_view(struct header::user_defined value)
    : _header{.user_defined = value}
  {
  }

  CUDF_HOST_DEVICE explicit constexpr encoded_column_device_view(struct header::user_data value)
    : _header{.user_data = value}
  {
  }

  CUDF_HOST_DEVICE explicit constexpr encoded_column_device_view(struct header::indexed value)
    : _header{.indexed = value}
  {
  }

 protected:
  header _header;

  /**
   * @par Memory layout (64-bit pointers)
   *
   * | Member    | Offset | Size | Alignment |
   * |-----------|-------:|-----:|----------:|
   * | `_header` |      0 |   72 |         8 |
   *
   * Total: 80 bytes, alignment: 16 bytes, padding: 8 bytes.
   */
};

}  // namespace cudf
