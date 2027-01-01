/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf/encoded_type_dispatch.hpp>
#include <cudf/lists/values_view.hpp>
#include <cudf/strings/string_view.hpp>
#include <cudf/utilities/error.hpp>

#include <limits>
#include <stdexcept>

namespace cudf {

encoded_type as_encoded_type(type_id type, numeric::scale_type scale)
{
  switch (type) {
    case type_id::INT8: {
      return encoded_type{encoded_value_type::INT8, scale};
    }

    case type_id::INT16: {
      return encoded_type{encoded_value_type::INT16, scale};
    }

    case type_id::INT32: {
      return encoded_type{encoded_value_type::INT32, scale};
    }

    case type_id::INT64: {
      return encoded_type{encoded_value_type::INT64, scale};
    }

    case type_id::UINT8: {
      return encoded_type{encoded_value_type::UINT8, scale};
    }

    case type_id::UINT16: {
      return encoded_type{encoded_value_type::UINT16, scale};
    }

    case type_id::UINT32: {
      return encoded_type{encoded_value_type::UINT32, scale};
    }

    case type_id::UINT64: {
      return encoded_type{encoded_value_type::UINT64, scale};
    }

    case type_id::FLOAT32: {
      return encoded_type{encoded_value_type::FLOAT32, scale};
    }

    case type_id::FLOAT64: {
      return encoded_type{encoded_value_type::FLOAT64, scale};
    }

    case type_id::BOOL8: {
      return encoded_type{encoded_value_type::BOOL8, scale};
    }

    case type_id::DECIMAL32: {
      return encoded_type{encoded_value_type::DECIMAL32, scale};
    }

    case type_id::DECIMAL64: {
      return encoded_type{encoded_value_type::DECIMAL64, scale};
    }

    case type_id::DECIMAL128: {
      return encoded_type{encoded_value_type::DECIMAL128, scale};
    }

    case type_id::TIMESTAMP_DAYS: {
      return encoded_type{encoded_value_type::TIMESTAMP_DAYS, scale};
    }

    case type_id::TIMESTAMP_SECONDS: {
      return encoded_type{encoded_value_type::TIMESTAMP_SECONDS, scale};
    }

    case type_id::TIMESTAMP_MILLISECONDS: {
      return encoded_type{encoded_value_type::TIMESTAMP_MILLISECONDS, scale};
    }

    case type_id::TIMESTAMP_MICROSECONDS: {
      return encoded_type{encoded_value_type::TIMESTAMP_MICROSECONDS, scale};
    }

    case type_id::TIMESTAMP_NANOSECONDS: {
      return encoded_type{encoded_value_type::TIMESTAMP_NANOSECONDS, scale};
    }

    case type_id::DURATION_DAYS: {
      return encoded_type{encoded_value_type::DURATION_DAYS, scale};
    }

    case type_id::DURATION_SECONDS: {
      return encoded_type{encoded_value_type::DURATION_SECONDS, scale};
    }

    case type_id::DURATION_MILLISECONDS: {
      return encoded_type{encoded_value_type::DURATION_MILLISECONDS, scale};
    }

    case type_id::DURATION_MICROSECONDS: {
      return encoded_type{encoded_value_type::DURATION_MICROSECONDS, scale};
    }

    case type_id::DURATION_NANOSECONDS: {
      return encoded_type{encoded_value_type::DURATION_NANOSECONDS, scale};
    }

    case type_id::STRING: {
      return encoded_type{encoded_value_type::STRING_VIEW, scale};
    }

    default: {
      CUDF_FAIL("Unsupported native type for encoded storage", std::invalid_argument);
    }
  }
}

void encoded_type::validate() const
{
  switch (element_type()) {
    case encoded_value_type::INT8:
    case encoded_value_type::INT16:
    case encoded_value_type::INT32:
    case encoded_value_type::INT64:
    case encoded_value_type::UINT8:
    case encoded_value_type::UINT16:
    case encoded_value_type::UINT32:
    case encoded_value_type::UINT64:
    case encoded_value_type::FLOAT32:
    case encoded_value_type::FLOAT64:
    case encoded_value_type::BOOL8:
    case encoded_value_type::TIMESTAMP_DAYS:
    case encoded_value_type::TIMESTAMP_SECONDS:
    case encoded_value_type::TIMESTAMP_MILLISECONDS:
    case encoded_value_type::TIMESTAMP_MICROSECONDS:
    case encoded_value_type::TIMESTAMP_NANOSECONDS:
    case encoded_value_type::DURATION_DAYS:
    case encoded_value_type::DURATION_SECONDS:
    case encoded_value_type::DURATION_MILLISECONDS:
    case encoded_value_type::DURATION_MICROSECONDS:
    case encoded_value_type::DURATION_NANOSECONDS:
    case encoded_value_type::INT128:
    case encoded_value_type::UINT128:
    case encoded_value_type::DECIMAL32:
    case encoded_value_type::DECIMAL64:
    case encoded_value_type::DECIMAL128:
    case encoded_value_type::STRING_VIEW:
    case encoded_value_type::USER_DATA: {
    } break;

    default: {
      CUDF_FAIL("Invalid encoded value type", std::invalid_argument);
    }
  }

  auto nesting = value_type() & ~encoded_value_type::_NESTED_MASK;
  CUDF_EXPECTS(nesting == encoded_value_type{} || nesting == encoded_value_type::LIST,
               "Unsupported encoded nesting specification",
               std::invalid_argument);

  auto is_decimal = element_type() == encoded_value_type::DECIMAL32 ||
                    element_type() == encoded_value_type::DECIMAL64 ||
                    element_type() == encoded_value_type::DECIMAL128;

  CUDF_EXPECTS(
    scale() == 0 || is_decimal, "Only decimal values have a scale", std::invalid_argument);
}

data_type decoded_type_of(encoded_type type)
{
  type.validate();

  if (type.is_list()) { return data_type{type_id::LIST}; }

  switch (type.value_type()) {
    case encoded_value_type::DECIMAL32: {
      return data_type{type_id::DECIMAL32, type.scale()};
    }

    case encoded_value_type::DECIMAL64: {
      return data_type{type_id::DECIMAL64, type.scale()};
    }

    case encoded_value_type::DECIMAL128: {
      return data_type{type_id::DECIMAL128, type.scale()};
    }

    case encoded_value_type::STRING_VIEW: {
      return data_type{type_id::STRING};
    }

    case encoded_value_type::INT8: {
      return data_type{type_id::INT8};
    }

    case encoded_value_type::INT16: {
      return data_type{type_id::INT16};
    }

    case encoded_value_type::INT32: {
      return data_type{type_id::INT32};
    }

    case encoded_value_type::INT64: {
      return data_type{type_id::INT64};
    }

    case encoded_value_type::UINT8: {
      return data_type{type_id::UINT8};
    }

    case encoded_value_type::UINT16: {
      return data_type{type_id::UINT16};
    }

    case encoded_value_type::UINT32: {
      return data_type{type_id::UINT32};
    }

    case encoded_value_type::UINT64: {
      return data_type{type_id::UINT64};
    }

    case encoded_value_type::FLOAT32: {
      return data_type{type_id::FLOAT32};
    }

    case encoded_value_type::FLOAT64: {
      return data_type{type_id::FLOAT64};
    }

    case encoded_value_type::BOOL8: {
      return data_type{type_id::BOOL8};
    }

    case encoded_value_type::TIMESTAMP_DAYS: {
      return data_type{type_id::TIMESTAMP_DAYS};
    }

    case encoded_value_type::TIMESTAMP_SECONDS: {
      return data_type{type_id::TIMESTAMP_SECONDS};
    }

    case encoded_value_type::TIMESTAMP_MILLISECONDS: {
      return data_type{type_id::TIMESTAMP_MILLISECONDS};
    }

    case encoded_value_type::TIMESTAMP_MICROSECONDS: {
      return data_type{type_id::TIMESTAMP_MICROSECONDS};
    }

    case encoded_value_type::TIMESTAMP_NANOSECONDS: {
      return data_type{type_id::TIMESTAMP_NANOSECONDS};
    }

    case encoded_value_type::DURATION_DAYS: {
      return data_type{type_id::DURATION_DAYS};
    }

    case encoded_value_type::DURATION_SECONDS: {
      return data_type{type_id::DURATION_SECONDS};
    }

    case encoded_value_type::DURATION_MILLISECONDS: {
      return data_type{type_id::DURATION_MILLISECONDS};
    }

    case encoded_value_type::DURATION_MICROSECONDS: {
      return data_type{type_id::DURATION_MICROSECONDS};
    }

    case encoded_value_type::DURATION_NANOSECONDS: {
      return data_type{type_id::DURATION_NANOSECONDS};
    }

    case encoded_value_type::INT128:
    case encoded_value_type::UINT128:
    case encoded_value_type::USER_DATA: {
      CUDF_FAIL("Encoded value type has no native cuDF type", std::invalid_argument);
    }

    default: {
      CUDF_FAIL("Invalid encoded value type", std::invalid_argument);
    }
  }
}

char const* cxx_name_of(encoded_value_type type)
{
  return encoded_type_dispatcher(encoded_type{type},
                                 []<typename T> { return detail::encoded_type_info<T>::name; });
}

std::size_t size_of(encoded_type type)
{
  return encoded_type_dispatcher(type, []<typename T>() -> std::size_t { return sizeof(T); });
}

}  // namespace cudf
