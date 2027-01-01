/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cudf/encoded_type.hpp>

#ifndef __CUDACC_RTC__
#include <cudf/utilities/error.hpp>
#endif

#include <cuda/std/type_traits>

namespace CUDF_EXPORT cudf {

#define CUDF_ENCODED_TYPES(APPLY)                   \
  APPLY(INT8, cudf::int8)                           \
  APPLY(INT16, cudf::int16)                         \
  APPLY(INT32, cudf::int32)                         \
  APPLY(INT64, cudf::int64)                         \
  APPLY(INT128, cudf::int128)                       \
  APPLY(UINT8, cudf::uint8)                         \
  APPLY(UINT16, cudf::uint16)                       \
  APPLY(UINT32, cudf::uint32)                       \
  APPLY(UINT64, cudf::uint64)                       \
  APPLY(UINT128, cudf::uint128)                     \
  APPLY(FLOAT32, cudf::float32)                     \
  APPLY(FLOAT64, cudf::float64)                     \
  APPLY(BOOL8, cudf::bool8)                         \
  APPLY(DECIMAL32, cudf::decimal32)                 \
  APPLY(DECIMAL64, cudf::decimal64)                 \
  APPLY(DECIMAL128, cudf::decimal128)               \
  APPLY(TIMESTAMP_DAYS, cudf::timestamp_D)          \
  APPLY(TIMESTAMP_SECONDS, cudf::timestamp_s)       \
  APPLY(TIMESTAMP_MILLISECONDS, cudf::timestamp_ms) \
  APPLY(TIMESTAMP_MICROSECONDS, cudf::timestamp_us) \
  APPLY(TIMESTAMP_NANOSECONDS, cudf::timestamp_ns)  \
  APPLY(DURATION_DAYS, cudf::duration_D)            \
  APPLY(DURATION_SECONDS, cudf::duration_s)         \
  APPLY(DURATION_MILLISECONDS, cudf::duration_ms)   \
  APPLY(DURATION_MICROSECONDS, cudf::duration_us)   \
  APPLY(DURATION_NANOSECONDS, cudf::duration_ns)    \
  APPLY(STRING_VIEW, cudf::string_view)             \
  APPLY(USER_DATA, cudf::voidptr_t)

namespace detail {

template <typename T>
struct encoded_type_info;

#define CUDF_ENCODED_TYPE_INFO(ID, TYPE)                                     \
  template <>                                                                \
  struct encoded_type_info<TYPE> {                                           \
    static constexpr encoded_value_type id = encoded_value_type::ID;         \
    static constexpr char const* name      = #TYPE;                          \
    static constexpr char const* list_name = "cudf::values_view<" #TYPE ">"; \
  };

CUDF_ENCODED_TYPES(CUDF_ENCODED_TYPE_INFO)

#undef CUDF_ENCODED_TYPE_INFO

template <>
struct encoded_type_info<char> : encoded_type_info<int8_t> {};

template <>
struct encoded_type_info<user_data> : encoded_type_info<voidptr_t> {};

template <typename T>
  requires(!concepts::values_view<T>)
struct encoded_type_info<values_view<T>> {
  using element                          = encoded_type_info<cuda::std::remove_cv_t<T>>;
  static constexpr encoded_value_type id = encoded_value_type::LIST | element::id;
  static constexpr char const* name      = element::list_name;
};

}  // namespace detail

template <typename T>
[[nodiscard]] CUDF_HOST_DEVICE constexpr encoded_value_type encoded_type_to_id() noexcept
{
  return detail::encoded_type_info<cuda::std::remove_cv_t<T>>::id;
}

#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
template <typename Fn, typename... Args>
CUDF_HOST_DEVICE constexpr decltype(auto) encoded_type_dispatcher(encoded_type type,
                                                                  Fn&& function,
                                                                  Args&&... args)
{
#define CUDF_ENCODED_DISPATCH_CASE(ID, TYPE)                                                     \
  case static_cast<encoded_value_type_int>(encoded_value_type::ID): {                            \
    return static_cast<Fn&&>(function).template operator()<TYPE>(static_cast<Args&&>(args)...);  \
  }                                                                                              \
  case static_cast<encoded_value_type_int>(encoded_value_type::LIST | encoded_value_type::ID): { \
    return static_cast<Fn&&>(function).template operator()<values_view<TYPE>>(                   \
      static_cast<Args&&>(args)...);                                                             \
  }

  switch (static_cast<encoded_value_type_int>(type.value_type())) {
    CUDF_ENCODED_TYPES(CUDF_ENCODED_DISPATCH_CASE)
#undef CUDF_ENCODED_DISPATCH_CASE

    default: {
#ifndef __CUDA_ARCH__
      CUDF_FAIL("Invalid encoded value type", std::invalid_argument);
#else
      CUDF_UNREACHABLE("Invalid encoded value type");
#endif
    }
  }
}

#undef CUDF_ENCODED_TYPES

}  // namespace CUDF_EXPORT cudf
