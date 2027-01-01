/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf/column/column_view.hpp>
#include <cudf/detail/utilities/assert.cuh>
#include <cudf/detail/utilities/visitor_overload.hpp>
#include <cudf/dictionary/dictionary_column_view.hpp>
#include <cudf/encoded_column_view.hpp>
#include <cudf/encoded_type_dispatch.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/traits.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <cuda/std/cstdint>

#include <rtcx/rtcx.hpp>

#include <concepts>
#include <limits>
#include <span>
#include <stdexcept>
#include <utility>

namespace cudf {
namespace {

using view             = encoded_column_view;
using device_component = view::device_component;
using host_header      = view::header;

view::inline_component inline_bytes(std::span<std::byte const> bytes)
{
  return std::make_shared<std::vector<std::byte> const>(bytes.begin(), bytes.end());
}

template <std::integral T, size_t Extent>
view::inline_component inline_bytes(std::span<T, Extent> values)
{
  return inline_bytes(std::as_bytes(values));
}

template <std::integral T, size_t Extent>
view::inline_component inline_bytes(T const (&values)[Extent])
{
  return inline_bytes(std::span{values});
}

auto make_constant_offsets(int64_t size)
{
  if (std::in_range<int32_t>(size)) {
    int32_t const offsets[]{0, static_cast<int32_t>(size)};
    return std::pair{inline_bytes(offsets), encoded_value_type::INT32};
  }

  int64_t const offsets[]{0, size};
  return std::pair{inline_bytes(offsets), encoded_value_type::INT64};
}

host_header::string_list make_constant_header(values_view<string_view> const& list)
{
  auto [list_offsets, list_offsets_type] = make_constant_offsets(list.size());
  auto make                              = [&]<typename Offset>() {
    auto offsets = list.empty()
                                                  ? std::span<Offset const>{}
                                                  : std::span<Offset const>{static_cast<Offset const*>(list.offsets()),
                                               static_cast<size_t>(list.size()) + 1};

    auto chars = offsets.empty() ? std::span<char const>{}
                                                              : std::span<char const>{static_cast<char const*>(list.data()),
                                                         static_cast<size_t>(offsets.back())};

    return host_header::string_list{0,
                                    0,
                                    0,
                                    std::move(list_offsets),
                                    inline_bytes(offsets),
                                    inline_bytes(chars),
                                    device_component{nullptr},
                                    device_component{nullptr},
                                    list_offsets_type,
                                    encoded_type_to_id<Offset>()};
  };

  switch (list.offset_size()) {
    case sizeof(int32_t): return make.template operator()<int32_t>();
    case sizeof(int64_t): return make.template operator()<int64_t>();
    default: CUDF_UNREACHABLE("Invalid string-list offset size");
  }
}

host_header::string make_constant_header(string_view value)
{
  auto chars = std::span<char const>{value.data(), static_cast<size_t>(value.size_bytes())};
  auto [offsets, offsets_type] = make_constant_offsets(value.size_bytes());
  return host_header::string{
    0, std::move(offsets), inline_bytes(chars), device_component{nullptr}, offsets_type};
}

host_header::user_data make_constant_header(user_data value)
{
  return host_header::user_data{device_component{value.data}};
}

template <typename T>
  requires(!concepts::string_view<T>)
host_header::fixed_width_list make_constant_header(values_view<T> const& list)
{
  using Rep                    = device_storage_type_t<T>;
  auto [offsets, offsets_type] = make_constant_offsets(list.size());
  auto values = std::span{static_cast<Rep const*>(list.data()), static_cast<size_t>(list.size())};
  return host_header::fixed_width_list{0,
                                       0,
                                       std::move(offsets),
                                       inline_bytes(std::as_bytes(values)),
                                       device_component{nullptr},
                                       device_component{nullptr},
                                       offsets_type};
}

template <concepts::rep_layout_compatible T>
host_header::fixed_width make_constant_header(T const& value)
{
  return host_header::fixed_width{inline_bytes(std::as_bytes(std::span{&value, 1})),
                                  device_component{nullptr}};
}

template <concepts::fixed_point T>
host_header::fixed_width make_constant_header(T const& value)
{
  return make_constant_header(value.value());
}

host_header::string make_string_column_header(column_view const& strings)
{
  auto offsets = strings.size() == 0 && strings.num_children() == 0
                   ? column_view{data_type{type_id::INT32}, 0, nullptr, nullptr, 0}
                   : strings_column_view{strings}.offsets();
  return host_header::string{
    offsets.offset(),
    device_component{offsets.head()},
    device_component{strings.head<char>()},
    device_component{strings.null_mask()},
    as_encoded_type(offsets.type().id(), numeric::scale_type{0}).value_type()};
}

struct make_dictionary_header {
  int64_t indices_offset;
  device_component indices;
  device_component nullmask;
  encoded_value_type indices_type;

  template <concepts::fixed_width T>
  host_header::storage operator()(column_view const& keys) const
  {
    return host_header::fixed_width_dictionary{indices_offset,
                                               keys.offset(),
                                               indices,
                                               device_component{keys.head()},
                                               nullmask,
                                               indices_type};
  }

  template <concepts::string_view T>
  host_header::storage operator()(column_view const& keys) const
  {
    auto storage = make_string_column_header(keys);
    return host_header::string_dictionary{indices_offset,
                                          keys.offset(),
                                          storage.string_offsets_offset,
                                          indices,
                                          std::move(storage.string_offsets),
                                          std::move(storage.chars),
                                          nullmask,
                                          indices_type,
                                          storage.offsets_type};
  }

  template <typename T>
  host_header::storage operator()(column_view const&) const
  {
    CUDF_FAIL("Unsupported dictionary value type", std::invalid_argument);
  }
};

struct make_column_header {
  template <concepts::fixed_width T>
  std::pair<data_type, host_header::storage> operator()(column_view const& column) const
  {
    return {column.type(),
            host_header::fixed_width{device_component{column.head()},
                                     device_component{column.null_mask()}}};
  }

  template <concepts::string_view T>
  std::pair<data_type, host_header::storage> operator()(column_view const& column) const
  {
    return {column.type(), make_string_column_header(column)};
  }

  template <concepts::dictionary T>
  std::pair<data_type, host_header::storage> operator()(column_view const& column) const
  {
    CUDF_EXPECTS(column.num_children() == 2,
                 "Dictionary inputs require indices and keys",
                 std::invalid_argument);

    auto dictionary = dictionary_column_view{column};
    auto indices    = dictionary.indices();
    auto keys       = dictionary.keys();
    return {
      keys.type(),
      type_dispatcher(keys.type(),
                      make_dictionary_header{indices.offset(),
                                             device_component{indices.head()},
                                             device_component{column.null_mask()},
                                             as_encoded_type(indices.type().id()).value_type()},
                      keys)};
  }

  template <typename T>
  std::pair<data_type, host_header::storage> operator()(column_view const&) const
  {
    CUDF_FAIL("Native encoded wrapping requires fixed-width, string, or dictionary values",
              std::invalid_argument);
  }
};

}  // namespace

encoded_column_view encoded_column_view::from_column_view(column_view const& column,
                                                          int64_t size,
                                                          bool varying)
{
  CUDF_EXPECTS(varying ? size == column.size() : column.size() == 1,
               "Native input must match the logical size or contain one broadcast row",
               std::invalid_argument);

  auto [type, storage] = type_dispatcher(column.type(), make_column_header{}, column);
  auto nulls           = varying ? column.null_count() : (column.has_nulls() ? size : 0);
  return encoded_column_view{as_encoded_type(type.id(), numeric::scale_type{type.scale()}),
                             std::nullopt,
                             std::nullopt,
                             std::move(storage),
                             varying,
                             column.offset(),
                             size,
                             nulls};
}

// TODO: drop this conversion so that we don't need to copy or allocate?
encoded_column_view encoded_column_view::constant(scalar const& value,
                                                  int64_t size,
                                                  cuda::stream_ref stream)
{
  auto valid = value.is_valid(stream);
  return type_dispatcher(value.type(), [&]<typename T>() -> encoded_column_view {
    if constexpr (concepts::fixed_width<T>) {
      auto const& typed = static_cast<scalar_type_t<T> const&>(value);
      auto host_value   = [&] {
        if constexpr (concepts::fixed_point<T>) {
          return valid ? typed.fixed_point_value(stream)
                         : T{numeric::scaled_integer<typename T::rep>{
                           0, numeric::scale_type{value.type().scale()}}};
        } else {
          return valid ? typed.value(stream) : T{};
        }
      }();
      return make_constant(constant_value{std::in_place_type<T>, host_value}, size, valid);
    } else if constexpr (concepts::string_view<T>) {
      auto text =
        valid ? static_cast<string_scalar const&>(value).to_string(stream) : std::string{};
      return make_constant(
        constant_value{std::in_place_type<string_view>,
                       string_view{text.data(), static_cast<int64_t>(text.size())}},
        size,
        valid);
    } else {
      CUDF_FAIL("Encoded constants require fixed-width or string scalars", std::invalid_argument);
    }
  });
}

encoded_column_view encoded_column_view::broadcast(int64_t size) const
{
  CUDF_EXPECTS(!is_varying(), "Only broadcast inputs can be resized", std::invalid_argument);
  // An inline null mask retains a null literal even when its logical size is zero.
  auto null = has_nulls() || std::visit(
                               [](auto const& h) {
                                 if constexpr (requires { h.nullmask; }) {
                                   return std::holds_alternative<inline_component>(h.nullmask);
                                 }
                                 return false;
                               },
                               _header);
  return encoded_column_view{
    _type, _value_decoder, _validity_decoder, _header, false, _offset, size, null ? size : 0};
}

encoded_column_view encoded_column_view::make_constant(constant_value const& value,
                                                       int64_t size,
                                                       bool valid)
{
  return std::visit(
    [&]<typename T>(T const& constant) {
      if constexpr (concepts::values_view<T>) {
        CUDF_EXPECTS(!constant.is_nullable(),
                     "Nullable list elements are not supported",
                     std::invalid_argument);
      }

      header::storage storage{make_constant_header(constant)};

      if (!valid) {
        constexpr bitmask_type all_null = 0;

        std::visit(
          [&](auto& h) {
            if constexpr (requires { h.nullmask; }) {
              h.nullmask = inline_bytes(std::span{&all_null, 1});
            }
          },
          storage);
      }

      numeric::scale_type scale{0};
      if constexpr (concepts::fixed_point<T> || concepts::values_view<T>) {
        scale = constant.scale();
      }

      return encoded_column_view{encoded_type{encoded_type_to_id<T>(), scale},
                                 std::nullopt,
                                 std::nullopt,
                                 std::move(storage),
                                 false,
                                 0,
                                 size,
                                 valid ? int64_t{0} : size};
    },
    value);
}

encoded_column_view::encoded_column_view(encoded_type type,
                                         std::optional<decoder> value_decoder,
                                         std::optional<decoder> validity_decoder,
                                         header::storage header,
                                         bool varying,
                                         int64_t offset,
                                         int64_t size,
                                         int64_t null_count)
  : _type{type},
    _header{std::move(header)},
    _varying{varying},
    _offset{offset},
    _size{size},
    _null_count{null_count},
    _value_decoder{std::move(value_decoder)},
    _validity_decoder{std::move(validity_decoder)}
{
  _type.validate();

  CUDF_EXPECTS(size >= 0, "Column size must be nonnegative", std::invalid_argument);

  if (!std::holds_alternative<header::indexed>(_header)) {
    CUDF_EXPECTS(offset >= 0, "Column offset must be nonnegative", std::invalid_argument);
    CUDF_EXPECTS(size <= std::numeric_limits<int64_t>::max() - offset,
                 "Encoded row range exceeds INT64_MAX",
                 std::invalid_argument);
  }

  CUDF_EXPECTS(null_count >= 0 && null_count <= size, "Invalid null count", std::invalid_argument);
}

encoded_column_view::accessor_type encoded_column_view::accessor() const noexcept
{
  using enum encoded_column_view::accessor_type;

  auto visitor = detail::visitor_overload{
    [](host_header::fixed_width const&) { return FIXED_WIDTH; },
    [](host_header::string const&) { return STRING; },
    [](host_header::fixed_width_dictionary const&) { return FIXED_WIDTH_DICTIONARY; },
    [](host_header::string_dictionary const&) { return STRING_DICTIONARY; },
    [](host_header::fixed_width_list const&) { return FIXED_WIDTH_LIST; },
    [](host_header::string_list const&) { return STRING_LIST; },
    [](host_header::user_defined const&) { return USER_DEFINED; },
    [](host_header::user_data const&) { return USER_DATA; },
    [](host_header::indexed const&) { return INDEXED; },
  };

  return std::visit(visitor, _header);
}

data_type encoded_column_view::decoded_type() const { return decoded_type_of(_type); }

namespace detail {

std::string cxx_accessor_of(encoded_column_view const& input,
                            std::optional<accessor_binding> binding)
{
  using enum encoded_column_view::accessor_type;

  auto* element_type = cxx_name_of(input.type().element_type());

  switch (input.accessor()) {
    case USER_DEFINED: {
      CUDF_EXPECTS(binding.has_value(),
                   "User-defined accessor requires codec bindings",
                   std::invalid_argument);

      auto reflect_slot = [](lto_codec_binding slot) {
        return rtcx::reflect_template(
          "cudf::detail::lto_codec", std::to_string(slot.index), std::to_string(slot.tile_dim));
      };

      return rtcx::reflect_template("cudf::detail::codec_accessor",
                                    cxx_name_of(input.type().value_type()),
                                    reflect_slot(binding->value),
                                    reflect_slot(binding->validity));
    }

    case USER_DATA: {
      return "cudf::detail::user_data_accessor";
    }

    case INDEXED: {
      return rtcx::reflect_template("cudf::detail::indices_accessor", element_type);
    }

    case STRING: {
      return rtcx::reflect_template(
        "cudf::detail::string_accessor",
        cxx_name_of(std::get<host_header::string>(input.get_header()).offsets_type));
    }

    case FIXED_WIDTH: {
      return rtcx::reflect_template("cudf::detail::fixed_width_accessor", element_type);
    }

    case FIXED_WIDTH_DICTIONARY: {
      auto& header = std::get<host_header::fixed_width_dictionary>(input.get_header());
      return rtcx::reflect_template("cudf::detail::fixed_width_dictionary_accessor",
                                    element_type,
                                    cxx_name_of(header.indices_type));
    }

    case STRING_DICTIONARY: {
      auto& header = std::get<host_header::string_dictionary>(input.get_header());
      return rtcx::reflect_template("cudf::detail::string_dictionary_accessor",
                                    cxx_name_of(header.indices_type),
                                    cxx_name_of(header.offsets_type));
    }

    case FIXED_WIDTH_LIST: {
      auto& header = std::get<host_header::fixed_width_list>(input.get_header());
      return rtcx::reflect_template(
        "cudf::detail::fixed_width_list_accessor", element_type, cxx_name_of(header.offsets_type));
    }

    case STRING_LIST: {
      auto& header = std::get<host_header::string_list>(input.get_header());
      return rtcx::reflect_template("cudf::detail::string_list_accessor",
                                    cxx_name_of(header.list_offsets_type),
                                    cxx_name_of(header.string_offsets_type));
    }

    default: {
      CUDF_FAIL("Unsupported encoded accessor", std::invalid_argument);
    }
  }
}

}  // namespace detail

}  // namespace cudf
