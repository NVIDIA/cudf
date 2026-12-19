/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf/udf_includes.hpp>

namespace cudf::java_test_udfs {

extern "C" {

__device__ errc digits_scratch(size_type row, string_view* output, void* user_data, int input)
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

__device__ errc scale_add_row(size_type row, int* output, void* user_data, int input)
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

}  // extern "C"

}  // namespace cudf::java_test_udfs
