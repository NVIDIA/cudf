/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf/udf_includes.hpp>

namespace cudf::java_test_udfs {

extern "C" {

__device__ errc digits_scratch(string_view* output, size_type row, void* user_data, int input)
{
  // The Java test allocates two scratch bytes per row.
  char* slot = static_cast<char*>(user_data) + row * 2;
  int size   = 0;
  if (input >= 10) { slot[size++] = '0' + input / 10; }
  slot[size++] = '0' + input % 10;
  *output      = string_view{slot, size};
  return errc::SUCCESS;
}

__device__ errc digits_write(mutable_string_view* output, int input)
{
  char* out = output->data();
  if (input >= 10) { *out++ = '0' + input / 10; }
  *out = '0' + input % 10;
  return errc::SUCCESS;
}

__device__ errc digits_size(int* output, int input)
{
  *output = input >= 10 ? 2 : 1;
  return errc::SUCCESS;
}

__device__ errc letters_write(mutable_string_view* output, void* user_data, int input)
{
  char const* letters = static_cast<char const*>(user_data);
  char* out           = output->data();
  if (input >= 10) { *out++ = letters[input / 10]; }
  *out = letters[input % 10];
  return errc::SUCCESS;
}

__device__ errc scale_add_row(int* output, size_type row, void* user_data, int input)
{
  *output = input * *static_cast<int const*>(user_data) + row;
  return errc::SUCCESS;
}

__device__ errc square(long long* output, int input)
{
  *output = static_cast<long long>(input) * input;
  return errc::SUCCESS;
}

__device__ errc truncate_scaled(long long* output, double input)
{
  *output = static_cast<long long>(input * 2.0);
  return errc::SUCCESS;
}

__device__ errc scale_add(double* output, double input)
{
  *output = input * 0.5 + 1.0;
  return errc::SUCCESS;
}

__device__ errc to_decimal(numeric::decimal64* output, int input)
{
  *output = numeric::decimal64{
    numeric::scaled_integer<int64_t>{static_cast<int64_t>(input) * 100, numeric::scale_type{-2}}};
  return errc::SUCCESS;
}

__device__ errc prefix3(string_view* output, string_view input)
{
  auto const size = input.size_bytes() < 3 ? input.size_bytes() : 3;
  *output         = string_view{input.data(), size};
  return errc::SUCCESS;
}

__device__ errc parity(string_view* output, int input)
{
  *output = input % 2 == 0 ? string_view{"even", 4} : string_view{"odd", 3};
  return errc::SUCCESS;
}

__device__ errc mulsub(int* output, int input)
{
  auto const value = static_cast<int64_t>(input);
  *output          = static_cast<int>(value * value - value);
  return errc::SUCCESS;
}

__device__ errc mulsub_days(timestamp_D* output, int input)
{
  *output = timestamp_D{duration_D{input * input - input}};
  return errc::SUCCESS;
}

// UDFs of the multi-column ColumnView.transform tests.

__device__ errc add_mul(double* output, int a, long long b, double c)
{
  *output = a + b * c;
  return errc::SUCCESS;
}

__device__ errc subtract(int* output, int a, int b)
{
  *output = a - b;
  return errc::SUCCESS;
}

__device__ errc add_row(int* output, size_type row, int a, int b)
{
  *output = a + b + row * 100;
  return errc::SUCCESS;
}

__device__ errc sum_half_positive_sign(
  long long* sum, double* half, bool* positive, string_view* sign, int a, int b)
{
  *sum      = static_cast<long long>(a) + b;
  *half     = a / 2.0;
  *positive = a > 0;
  *sign     = a < 0 ? string_view{"-", 1} : string_view{"+", 1};
  return errc::SUCCESS;
}

__device__ errc add(int* output, int a, int b)
{
  *output = a + b;
  return errc::SUCCESS;
}

__device__ errc add_twice(int* first, int* second, int a, int b)
{
  *first  = a + b;
  *second = a + b;
  return errc::SUCCESS;
}

__device__ errc add_to_long(long long* output, int a, long long b)
{
  *output = a + b;
  return errc::SUCCESS;
}

// The first output is null when a is null or b is negative, also for rows where no input is
// null. The second output replaces a null a with -1 and is never null.
__device__ errc product_and_default(cuda::std::optional<long long>* product,
                                    cuda::std::optional<int>* a_or_default,
                                    cuda::std::optional<int> a,
                                    cuda::std::optional<long long> b)
{
  if (a.has_value() && b.has_value() && *b >= 0) {
    *product = *a * *b;
  } else {
    *product = cuda::std::nullopt;
  }
  *a_or_default = a.value_or(-1);
  return errc::SUCCESS;
}

__device__ errc checked_divide_optional(cuda::std::optional<int>* output,
                                        cuda::std::optional<int> a,
                                        cuda::std::optional<int> b)
{
  if (!a.has_value() || !b.has_value()) {
    *output = cuda::std::nullopt;
    return errc::SUCCESS;
  }
  if (*b == 0) { return errc::DIVISION_BY_ZERO; }
  *output = *a / *b;
  return errc::SUCCESS;
}

__device__ errc checked_divide(int* output, int a, int b)
{
  if (b == 0) { return errc::DIVISION_BY_ZERO; }
  *output = a / b;
  return errc::SUCCESS;
}

// Outputs DECIMAL64 with scale -2 and DECIMAL32 with scale -1.
__device__ errc to_decimals(numeric::decimal64* hundredths, numeric::decimal32* tenths, int a)
{
  *hundredths = numeric::decimal64{
    numeric::scaled_integer<int64_t>{static_cast<int64_t>(a) * 100, numeric::scale_type{-2}}};
  *tenths = numeric::decimal32{numeric::scaled_integer<int32_t>{a * 10, numeric::scale_type{-1}}};
  return errc::SUCCESS;
}

}  // extern "C"

}  // namespace cudf::java_test_udfs
