/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cudf/codec_abi.cuh>
#include <cudf/detail/codec_null_mask.hpp>
#include <cudf/detail/encoded_column_device_view.cuh>
#include <cudf/lists/values_view.hpp>
#include <cudf/numeric_types.hpp>
#include <cudf/strings/string_view.hpp>
#include <cudf/utilities/concepts.hpp>

#include <cuda/std/cstdint>
#include <cuda/std/optional>
#include <cuda/std/type_traits>

namespace cudf::detail {

template <int32_t Index, typename T>
struct indexed {
  static constexpr int32_t index = Index;
  using type                     = T;

  template <typename U>
  [[nodiscard]] CUDF_HOST_DEVICE static constexpr T* get(U* values)
  {
    return static_cast<T*>(values + Index);
  }

  template <typename U>
  [[nodiscard]] CUDF_HOST_DEVICE static constexpr T const* get(U const* values)
  {
    return static_cast<T const*>(values + Index);
  }

  [[nodiscard]] static __device__ int64_t map_index(bitmask_type const* varying, int64_t row)
  {
    return codec::detail::test_mask(varying, Index) ? row : 0;
  }

  template <bool Nullable, typename U>
  [[nodiscard]] static __device__ auto at(U const* cols, bitmask_type const* varying, int64_t row)
  {
    return get(cols)->template get<Nullable>(map_index(varying, row));
  }

  template <typename U>
  [[nodiscard]] static __device__ auto at(U const* cols, bitmask_type const* varying, int64_t row)
  {
    return at<false>(cols, varying, row);
  }

  template <typename U>
  [[nodiscard]] static __device__ bool validity_at(U const* cols,
                                                   bitmask_type const* varying,
                                                   int64_t row)
  {
    bool validity;
    get(cols)->decode_validity(map_index(varying, row), &validity);
    return validity;
  }
};

template <concepts::index_type T>
struct indices_accessor final : encoded_column_device_view {
  static constexpr bool is_native = true;

  static constexpr int32_t value_tile_dim    = 1;
  static constexpr int32_t validity_tile_dim = 1;

  using encoded_column_device_view::encoded_column_device_view;
  using value_type = T;

  __device__ void decode_value(int64_t row, value_type* value) const
  {
    *value = static_cast<value_type>((row + _header.indexed.row_offset));
  }

  [[nodiscard]] __device__ bitmask_type const* null_mask() const { return nullptr; }

  [[nodiscard]] __device__ int64_t row_offset() const { return 0; }

  __device__ void decode_validity(int64_t, bool* validity) const { *validity = true; }

  [[nodiscard]] __device__ bool is_valid(int64_t) const { return true; }

  [[nodiscard]] __device__ bool is_null(int64_t row) const { return !is_valid(row); }

  [[nodiscard]] __device__ value_type element(int64_t row) const
  {
    value_type value;
    decode_value(row, &value);
    return value;
  }

  [[nodiscard]] __device__ value_type nullable_element(int64_t row) const { return element(row); }

  template <bool Nullable>
  [[nodiscard]] __device__ value_type get(int64_t row) const
  {
    return element(row);
  }
};

template <concepts::fixed_width T>
struct fixed_width_accessor final : encoded_column_device_view {
  static constexpr bool is_native = true;

  static constexpr int32_t value_tile_dim    = 1;
  static constexpr int32_t validity_tile_dim = 1;

  using encoded_column_device_view::encoded_column_device_view;
  using value_type = T;

  __device__ void decode_value(int64_t row, value_type* value) const
  {
    auto index = (row + _header.fixed_width.row_offset);

    if constexpr (concepts::fixed_point<T>) {
      auto* data = static_cast<typename T::rep const*>(_header.fixed_width.values);
      *value     = T{numeric::scaled_integer<typename T::rep>{
        data[index], numeric::scale_type{_header.fixed_width.scale}}};
    } else {
      *value = static_cast<T const*>(_header.fixed_width.values)[index];
    }
  }

  [[nodiscard]] __device__ bitmask_type const* null_mask() const
  {
    return _header.fixed_width.nullmask;
  }

  [[nodiscard]] __device__ int64_t row_offset() const { return _header.fixed_width.row_offset; }

  __device__ void decode_validity(int64_t row, bool* validity) const { *validity = is_valid(row); }

  [[nodiscard]] __device__ bool is_valid(int64_t row) const { return !is_null(row); }

  [[nodiscard]] __device__ bool is_null(int64_t row) const
  {
    return codec::detail::test_null(_header.fixed_width.nullmask,
                                    row + _header.fixed_width.row_offset);
  }

  [[nodiscard]] __device__ value_type element(int64_t row) const
  {
    value_type value;
    decode_value(row, &value);
    return value;
  }

  [[nodiscard]] __device__ cuda::std::optional<value_type> nullable_element(int64_t row) const
  {
    if (is_null(row)) { return cuda::std::nullopt; }

    return element(row);
  }

  template <bool Nullable>
  [[nodiscard]] __device__ auto get(int64_t row) const
  {
    if constexpr (Nullable) {
      return nullable_element(row);
    } else {
      return element(row);
    }
  }
};

template <concepts::index_type Offset>
struct string_accessor final : encoded_column_device_view {
  static constexpr bool is_native = true;

  static constexpr int32_t value_tile_dim    = 1;
  static constexpr int32_t validity_tile_dim = 1;

  using encoded_column_device_view::encoded_column_device_view;
  using offset_type = Offset;
  using value_type  = string_view;

  __device__ void decode_value(int64_t row, value_type* value) const
  {
    auto* offsets = static_cast<Offset const*>(_header.string.string_offsets);
    auto index    = row + _header.string.row_offset + _header.string.string_offsets_offset;
    auto first    = offsets[index];
    auto last     = offsets[index + 1];

    *value = value_type(_header.string.chars + first, last - first);
  }

  [[nodiscard]] __device__ bitmask_type const* null_mask() const { return _header.string.nullmask; }

  [[nodiscard]] __device__ int64_t row_offset() const { return _header.string.row_offset; }

  __device__ void decode_validity(int64_t row, bool* validity) const { *validity = is_valid(row); }

  [[nodiscard]] __device__ bool is_valid(int64_t row) const { return !is_null(row); }

  [[nodiscard]] __device__ bool is_null(int64_t row) const
  {
    return codec::detail::test_null(_header.string.nullmask, row + _header.string.row_offset);
  }

  [[nodiscard]] __device__ value_type element(int64_t row) const
  {
    value_type value;
    decode_value(row, &value);
    return value;
  }

  [[nodiscard]] __device__ cuda::std::optional<value_type> nullable_element(int64_t row) const
  {
    if (is_null(row)) { return cuda::std::nullopt; }

    return element(row);
  }

  template <bool Nullable>
  [[nodiscard]] __device__ auto get(int64_t row) const
  {
    if constexpr (Nullable) {
      return nullable_element(row);
    } else {
      return element(row);
    }
  }
};

template <concepts::fixed_width T, concepts::index_type Index>
struct fixed_width_dictionary_accessor final : encoded_column_device_view {
  static constexpr bool is_native = true;

  static constexpr int32_t value_tile_dim    = 1;
  static constexpr int32_t validity_tile_dim = 1;

  using encoded_column_device_view::encoded_column_device_view;
  using index_type = Index;
  using value_type = T;

  __device__ void decode_value(int64_t row, value_type* value) const
  {
    auto* indices = static_cast<Index const*>(_header.fixed_width_dictionary.indices);
    auto index    = indices[row + _header.fixed_width_dictionary.row_offset +
                         _header.fixed_width_dictionary.indices_offset] +
                 _header.fixed_width_dictionary.values_offset;

    if constexpr (concepts::fixed_point<T>) {
      auto* data = static_cast<typename T::rep const*>(_header.fixed_width_dictionary.values);
      *value     = T{numeric::scaled_integer<typename T::rep>{
        data[index], numeric::scale_type{_header.fixed_width_dictionary.scale}}};
    } else {
      *value = static_cast<T const*>(_header.fixed_width_dictionary.values)[index];
    }
  }

  [[nodiscard]] __device__ bitmask_type const* null_mask() const
  {
    return _header.fixed_width_dictionary.nullmask;
  }

  [[nodiscard]] __device__ int64_t row_offset() const
  {
    return _header.fixed_width_dictionary.row_offset;
  }

  __device__ void decode_validity(int64_t row, bool* validity) const { *validity = is_valid(row); }

  [[nodiscard]] __device__ bool is_valid(int64_t row) const { return !is_null(row); }

  [[nodiscard]] __device__ bool is_null(int64_t row) const
  {
    return codec::detail::test_null(_header.fixed_width_dictionary.nullmask,
                                    row + _header.fixed_width_dictionary.row_offset);
  }

  [[nodiscard]] __device__ value_type element(int64_t row) const
  {
    value_type value;
    decode_value(row, &value);
    return value;
  }

  [[nodiscard]] __device__ cuda::std::optional<value_type> nullable_element(int64_t row) const
  {
    if (is_null(row)) { return cuda::std::nullopt; }

    return element(row);
  }

  template <bool Nullable>
  [[nodiscard]] __device__ auto get(int64_t row) const
  {
    if constexpr (Nullable) {
      return nullable_element(row);
    } else {
      return element(row);
    }
  }
};

template <concepts::index_type Index, concepts::index_type Offset>
struct string_dictionary_accessor final : encoded_column_device_view {
  static constexpr bool is_native = true;

  static constexpr int32_t value_tile_dim    = 1;
  static constexpr int32_t validity_tile_dim = 1;

  using encoded_column_device_view::encoded_column_device_view;
  using index_type  = Index;
  using offset_type = Offset;
  using value_type  = string_view;

  __device__ void decode_value(int64_t row, value_type* value) const
  {
    auto* indices = static_cast<Index const*>(_header.string_dictionary.indices);
    auto index    = indices[row + _header.string_dictionary.row_offset +
                         _header.string_dictionary.indices_offset] +
                 _header.string_dictionary.values_offset +
                 _header.string_dictionary.string_offsets_offset;
    auto* offsets = static_cast<Offset const*>(_header.string_dictionary.string_offsets);
    auto first    = offsets[index];
    auto last     = offsets[index + 1];

    *value = value_type(_header.string_dictionary.chars + first, last - first);
  }

  [[nodiscard]] __device__ bitmask_type const* null_mask() const
  {
    return _header.string_dictionary.nullmask;
  }

  [[nodiscard]] __device__ int64_t row_offset() const
  {
    return _header.string_dictionary.row_offset;
  }

  __device__ void decode_validity(int64_t row, bool* validity) const { *validity = is_valid(row); }

  [[nodiscard]] __device__ bool is_valid(int64_t row) const { return !is_null(row); }

  [[nodiscard]] __device__ bool is_null(int64_t row) const
  {
    return codec::detail::test_null(_header.string_dictionary.nullmask,
                                    row + _header.string_dictionary.row_offset);
  }

  [[nodiscard]] __device__ value_type element(int64_t row) const
  {
    value_type value;
    decode_value(row, &value);
    return value;
  }

  [[nodiscard]] __device__ cuda::std::optional<value_type> nullable_element(int64_t row) const
  {
    if (is_null(row)) { return cuda::std::nullopt; }

    return element(row);
  }

  template <bool Nullable>
  [[nodiscard]] __device__ auto get(int64_t row) const
  {
    if constexpr (Nullable) {
      return nullable_element(row);
    } else {
      return element(row);
    }
  }
};

template <typename T, concepts::index_type Offset>
  requires(concepts::fixed_width<T> || concepts::user_data<T>)
struct fixed_width_list_accessor final : encoded_column_device_view {
  static constexpr bool is_native = true;

  static constexpr int32_t value_tile_dim    = 1;
  static constexpr int32_t validity_tile_dim = 1;

  using encoded_column_device_view::encoded_column_device_view;
  using list_value_type = T;
  using offset_type     = Offset;
  using value_type      = values_view<T>;

  __device__ void decode_value(int64_t row, value_type* value) const
  {
    auto& list    = _header.fixed_width_list;
    auto* offsets = static_cast<Offset const*>(list.list_offsets);
    auto index    = row + list.row_offset + list.list_offsets_offset;
    auto first    = offsets[index];
    auto end      = static_cast<int64_t>(offsets[index + 1]);
    auto elements = value_type{list.values,
                               end,
                               numeric::scale_type{list.scale},
                               nullptr,
                               sizeof(int32_t),
                               list.element_nullmask,
                               list.values_offset};
    *value        = elements.subspan(first, end - first);
  }

  [[nodiscard]] __device__ bitmask_type const* null_mask() const
  {
    return _header.fixed_width_list.nullmask;
  }

  [[nodiscard]] __device__ int64_t row_offset() const
  {
    return _header.fixed_width_list.row_offset;
  }

  __device__ void decode_validity(int64_t row, bool* validity) const { *validity = is_valid(row); }

  [[nodiscard]] __device__ bool is_valid(int64_t row) const { return !is_null(row); }

  [[nodiscard]] __device__ bool is_null(int64_t row) const
  {
    return codec::detail::test_null(_header.fixed_width_list.nullmask,
                                    row + _header.fixed_width_list.row_offset);
  }

  [[nodiscard]] __device__ value_type element(int64_t row) const
  {
    value_type value;
    decode_value(row, &value);
    return value;
  }

  [[nodiscard]] __device__ cuda::std::optional<value_type> nullable_element(int64_t row) const
  {
    if (is_null(row)) { return cuda::std::nullopt; }

    return element(row);
  }

  template <bool Nullable>
  [[nodiscard]] __device__ auto get(int64_t row) const
  {
    if constexpr (Nullable) {
      return nullable_element(row);
    } else {
      return element(row);
    }
  }
};

template <concepts::index_type ListOffset, concepts::index_type StringOffset>
struct string_list_accessor final : encoded_column_device_view {
  static constexpr bool is_native = true;

  static constexpr int32_t value_tile_dim    = 1;
  static constexpr int32_t validity_tile_dim = 1;

  using encoded_column_device_view::encoded_column_device_view;
  using offset_type              = ListOffset;
  using list_element_offset_type = StringOffset;
  using value_type               = values_view<string_view>;

  __device__ void decode_value(int64_t row, value_type* value) const
  {
    auto& list    = _header.string_list;
    auto* offsets = static_cast<ListOffset const*>(list.list_offsets);
    auto index    = row + list.row_offset + list.list_offsets_offset;
    auto first    = offsets[index];
    auto count    = static_cast<int64_t>(offsets[index + 1]) - first;
    *value        = value_type{list.chars,
                        count,
                        numeric::scale_type{0},
                        list.string_offsets,
                        sizeof(StringOffset),
                        list.element_nullmask,
                        first + list.values_offset,
                        list.string_offsets_offset};
  }

  [[nodiscard]] __device__ bitmask_type const* null_mask() const
  {
    return _header.string_list.nullmask;
  }

  [[nodiscard]] __device__ int64_t row_offset() const { return _header.string_list.row_offset; }

  __device__ void decode_validity(int64_t row, bool* validity) const { *validity = is_valid(row); }

  [[nodiscard]] __device__ bool is_valid(int64_t row) const { return !is_null(row); }

  [[nodiscard]] __device__ bool is_null(int64_t row) const
  {
    return codec::detail::test_null(_header.string_list.nullmask,
                                    row + _header.string_list.row_offset);
  }

  [[nodiscard]] __device__ value_type element(int64_t row) const
  {
    value_type value;
    decode_value(row, &value);
    return value;
  }

  [[nodiscard]] __device__ cuda::std::optional<value_type> nullable_element(int64_t row) const
  {
    if (is_null(row)) { return cuda::std::nullopt; }

    return element(row);
  }

  template <bool Nullable>
  [[nodiscard]] __device__ auto get(int64_t row) const
  {
    if constexpr (Nullable) {
      return nullable_element(row);
    } else {
      return element(row);
    }
  }
};

struct user_data_accessor final : encoded_column_device_view {
  static constexpr bool is_native = true;

  static constexpr int32_t value_tile_dim    = 1;
  static constexpr int32_t validity_tile_dim = 1;

  using encoded_column_device_view::encoded_column_device_view;
  using value_type = void*;

  __device__ void decode_value(int64_t, value_type* value) const
  {
    *value = const_cast<void*>(_header.user_data.data);
  }

  [[nodiscard]] __device__ bitmask_type const* null_mask() const { return nullptr; }

  [[nodiscard]] __device__ int64_t row_offset() const { return 0; }

  __device__ void decode_validity(int64_t, bool* validity) const { *validity = true; }

  [[nodiscard]] __device__ bool is_valid(int64_t) const { return true; }

  [[nodiscard]] __device__ bool is_null(int64_t row) const { return !is_valid(row); }

  [[nodiscard]] __device__ value_type element(int64_t row) const
  {
    value_type value;
    decode_value(row, &value);
    return value;
  }

  [[nodiscard]] __device__ value_type nullable_element(int64_t row) const { return element(row); }

  template <bool Nullable>
  [[nodiscard]] __device__ value_type get(int64_t row) const
  {
    return element(row);
  }
};

template <int32_t Index, int32_t TileDim>
struct lto_codec {
  static constexpr int32_t index    = Index;
  static constexpr int32_t tile_dim = TileDim;

  static __device__ abi::decode decode;
};

template <typename T, typename ValueCodec, typename ValidityCodec>
struct codec_accessor final : encoded_column_device_view {
  static constexpr bool is_native = false;

  static constexpr int32_t value_tile_dim    = ValueCodec::tile_dim;
  static constexpr int32_t validity_tile_dim = ValidityCodec::tile_dim;

  using encoded_column_device_view::encoded_column_device_view;
  using value_type     = T;
  using value_codec    = ValueCodec;
  using validity_codec = ValidityCodec;

  __device__ void decode_value(int64_t row, value_type* value) const
    requires(value_tile_dim == 1)
  {
    ValueCodec::decode(1,
                       1,
                       _header.user_defined.values,
                       (row + _header.user_defined.row_offset),
                       1,
                       nullptr,
                       value);
  }

  __device__ void decode_validity(int64_t row, bool* validity) const
    requires(validity_tile_dim == 1)
  {
    ValidityCodec::decode(1,
                          1,
                          _header.user_defined.validity,
                          row + _header.user_defined.row_offset,
                          1,
                          nullptr,
                          validity);
  }

  __device__ void tiled_decode_value(int64_t rows_per_tile,
                                     int32_t threads_per_block,
                                     int64_t first,
                                     int64_t size,
                                     void* scratch,
                                     value_type* values) const
    requires(value_tile_dim > 1)
  {
    ValueCodec::decode(rows_per_tile,
                       threads_per_block,
                       _header.user_defined.values,
                       (first + _header.user_defined.row_offset),
                       size,
                       scratch,
                       values);
  }

  __device__ void tiled_decode_validity(int64_t rows_per_tile,
                                        int32_t threads_per_block,
                                        int64_t first,
                                        int64_t size,
                                        void* scratch,
                                        bool* validity) const
    requires(validity_tile_dim > 1)
  {
    ValidityCodec::decode(rows_per_tile,
                          threads_per_block,
                          _header.user_defined.validity,
                          first + _header.user_defined.row_offset,
                          size,
                          scratch,
                          validity);
  }

  [[nodiscard]] __device__ bool is_valid(int64_t row) const
    requires(validity_tile_dim == 1)
  {
    bool validity;
    decode_validity(row, &validity);
    return validity;
  }

  [[nodiscard]] __device__ bool is_null(int64_t row) const
    requires(validity_tile_dim == 1)
  {
    return !is_valid(row);
  }

  [[nodiscard]] __device__ T element(int64_t row) const
    requires(value_tile_dim == 1)
  {
    T value;
    decode_value(row, &value);
    return value;
  }

  [[nodiscard]] __device__ cuda::std::optional<T> nullable_element(int64_t row) const
    requires(value_tile_dim == 1 && validity_tile_dim == 1)
  {
    if (is_null(row)) { return cuda::std::nullopt; }

    return element(row);
  }

  template <bool Nullable>
  [[nodiscard]] __device__ auto get(int64_t row) const
    requires(value_tile_dim == 1 && (!Nullable || validity_tile_dim == 1))
  {
    if constexpr (Nullable) {
      return nullable_element(row);
    } else {
      return element(row);
    }
  }
};

}  // namespace cudf::detail
