/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cudf/codec.hpp>
#include <cudf/encoded_type_dispatch.hpp>
#include <cudf/lists/values_view.hpp>
#include <cudf/utilities/concepts.hpp>
#include <cudf/utilities/default_stream.hpp>

#include <cuda/std/cstdint>
#include <cuda/std/optional>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace CUDF_EXPORT cudf {

class column_view;
class scalar;

struct [[nodiscard]] encoded_column_view {
 private:
  template <typename... Ts>
  using constant_variant = std::variant<Ts..., values_view<Ts>...>;

  using constant_value = constant_variant<int8_t,
                                          int16_t,
                                          int32_t,
                                          int64_t,
                                          uint8_t,
                                          uint16_t,
                                          uint32_t,
                                          uint64_t,
                                          char,
                                          float,
                                          double,
                                          bool,
                                          timestamp_D,
                                          timestamp_s,
                                          timestamp_ms,
                                          timestamp_us,
                                          timestamp_ns,
                                          duration_D,
                                          duration_s,
                                          duration_ms,
                                          duration_us,
                                          duration_ns,
                                          numeric::decimal32,
                                          numeric::decimal64,
                                          numeric::decimal128,
                                          string_view,
                                          user_data>;

 public:
  enum class accessor_type : int8_t {
    USER_DEFINED           = 0,
    FIXED_WIDTH            = 1,
    STRING                 = 2,
    FIXED_WIDTH_DICTIONARY = 3,
    STRING_DICTIONARY      = 4,
    FIXED_WIDTH_LIST       = 5,
    STRING_LIST            = 6,
    USER_DATA              = 7,
    INDEXED                = 8
  };

  struct device_component {
    void const* data;
  };

  using inline_component = std::shared_ptr<std::vector<std::byte> const>;

  using component = std::variant<device_component, inline_component>;

  struct header {
    struct fixed_width {
      component values;
      component nullmask;
    };

    struct string {
      int64_t string_offsets_offset = 0;
      component string_offsets;
      component chars;
      component nullmask;
      encoded_value_type offsets_type = encoded_value_type::INT32;
    };

    struct fixed_width_dictionary {
      int64_t indices_offset = 0;
      int64_t values_offset  = 0;
      component indices;
      component values;
      component nullmask;
      encoded_value_type indices_type = encoded_value_type::INT32;
    };

    struct string_dictionary {
      int64_t indices_offset        = 0;
      int64_t values_offset         = 0;
      int64_t string_offsets_offset = 0;
      component indices;
      component string_offsets;
      component chars;
      component nullmask;
      encoded_value_type indices_type = encoded_value_type::INT32;
      encoded_value_type offsets_type = encoded_value_type::INT32;
    };

    struct fixed_width_list {
      int64_t list_offsets_offset = 0;
      int64_t values_offset       = 0;
      component list_offsets;
      component values;
      component nullmask;
      component element_nullmask;
      encoded_value_type offsets_type = encoded_value_type::INT32;
    };

    struct string_list {
      int64_t list_offsets_offset   = 0;
      int64_t values_offset         = 0;
      int64_t string_offsets_offset = 0;
      component list_offsets;
      component string_offsets;
      component chars;
      component nullmask;
      component element_nullmask;
      encoded_value_type list_offsets_type   = encoded_value_type::INT32;
      encoded_value_type string_offsets_type = encoded_value_type::INT32;
    };

    struct user_defined {
      component values;
      component validity;
    };

    struct user_data {
      component data;
    };

    struct indexed {};

    using storage = std::variant<fixed_width,
                                 string,
                                 fixed_width_dictionary,
                                 string_dictionary,
                                 fixed_width_list,
                                 string_list,
                                 user_defined,
                                 user_data,
                                 indexed>;
  };

  [[nodiscard]] static encoded_column_view from_column_view(column_view const& column,
                                                            int64_t size,
                                                            bool varying);

  [[nodiscard]] static encoded_column_view constant(scalar const& value,
                                                    int64_t size,
                                                    cuda::stream_ref stream = get_default_stream());

  [[nodiscard]] encoded_column_view broadcast(int64_t size) const;

  template <concepts::encoded_value T>
  [[nodiscard]] static encoded_column_view constant(T const& value, int64_t size)
  {
    return make_constant(constant_value{std::in_place_type<T>, value}, size, true);
  }

  template <concepts::encoded_value T>
  [[nodiscard]] static encoded_column_view constant(cuda::std::optional<T> const& value,
                                                    int64_t size)
  {
    return make_constant(
      constant_value{std::in_place_type<T>, value.value_or(T{})}, size, value.has_value());
  }

  template <concepts::index_type T>
  [[nodiscard]] static encoded_column_view indices(int64_t offset, int64_t size)
  {
    return encoded_column_view{encoded_type{encoded_type_to_id<T>()},
                               std::nullopt,
                               std::nullopt,
                               header::indexed{},
                               true,
                               offset,
                               size,
                               0};
  }

  template <typename T>
    requires(concepts::rep_layout_compatible<T> || concepts::string_view<T> ||
             concepts::user_data<T>)
  [[nodiscard]] static encoded_column_view make_encoded(int64_t size,
                                                        void const* data,
                                                        decoder data_decoder,
                                                        void const* validity,
                                                        decoder validity_decoder,
                                                        int64_t null_count,
                                                        int64_t offset)
  {
    return encoded_column_view{
      encoded_type{encoded_type_to_id<T>()},
      std::move(data_decoder),
      std::move(validity_decoder),
      header::user_defined{device_component{data}, device_component{validity}},
      true,
      offset,
      size,
      null_count};
  }

  template <concepts::fixed_point T>
  [[nodiscard]] static encoded_column_view make_encoded(numeric::scale_type scale,
                                                        int64_t size,
                                                        void const* data,
                                                        decoder data_decoder,
                                                        void const* validity,
                                                        decoder validity_decoder,
                                                        int64_t null_count,
                                                        int64_t offset)
  {
    return encoded_column_view{
      encoded_type{encoded_type_to_id<T>(), scale},
      std::move(data_decoder),
      std::move(validity_decoder),
      header::user_defined{device_component{data}, device_component{validity}},
      true,
      offset,
      size,
      null_count};
  }

  [[nodiscard]] encoded_type type() const noexcept { return _type; }

  [[nodiscard]] data_type decoded_type() const;

  [[nodiscard]] accessor_type accessor() const noexcept;

  [[nodiscard]] std::optional<decoder> const& value_decoder() const noexcept
  {
    return _value_decoder;
  }

  [[nodiscard]] std::optional<decoder> const& validity_decoder() const noexcept
  {
    return _validity_decoder;
  }

  [[nodiscard]] int64_t size() const noexcept { return _size; }

  [[nodiscard]] int64_t offset() const noexcept { return _offset; }

  [[nodiscard]] int64_t null_count() const noexcept { return _null_count; }

  [[nodiscard]] bool is_varying() const noexcept { return _varying; }

  [[nodiscard]] bool has_nulls() const noexcept { return _null_count != 0; }

  [[nodiscard]] bool all_valid() const noexcept { return _null_count == 0; }

  [[nodiscard]] bool all_nulls() const noexcept { return _null_count == _size; }

  [[nodiscard]] bool is_empty() const noexcept { return _size == 0; }

  [[nodiscard]] header::storage const& get_header() const noexcept { return _header; }

 private:
  static encoded_column_view make_constant(constant_value const& value, int64_t size, bool valid);

  encoded_column_view(encoded_type type,
                      std::optional<decoder> value_decoder,
                      std::optional<decoder> validity_decoder,
                      header::storage header,
                      bool varying,
                      int64_t offset,
                      int64_t size,
                      int64_t null_count);

  encoded_type _type;
  header::storage _header;
  bool _varying;
  int64_t _offset;
  int64_t _size;
  int64_t _null_count;
  std::optional<decoder> _value_decoder;
  std::optional<decoder> _validity_decoder;
};

namespace detail {

struct lto_codec_binding {
  int32_t index{0};
  int64_t rows_per_tile{1};
  int32_t tile_dim{1};
};

struct accessor_binding {
  lto_codec_binding value{};
  lto_codec_binding validity{};
};

[[nodiscard]] std::string cxx_accessor_of(encoded_column_view const& input,
                                          std::optional<accessor_binding> binding = std::nullopt);

}  // namespace detail

}  // namespace CUDF_EXPORT cudf
