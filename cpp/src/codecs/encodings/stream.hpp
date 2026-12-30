/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cudf/codecs/integer.hpp>

#include <cstdint>

namespace cudf {

template <integer T>
struct delta_bitpack_stream {
  uint32_t const* data = nullptr;
  delta_bitpack_params<T> params{};
  int64_t size{};
};

template <integer T>
struct for_bitpack_stream {
  uint32_t const* data = nullptr;
  for_bitpack_params<T> params{};
  int64_t size{};
};

template <integer T>
struct for_bitpack_16b_stream {
  uint32_t const* data = nullptr;
  for_bitpack_16b_params<T> params{};
  int64_t size{};
};

template <integer T>
struct linear_stream {
  uint32_t const* data = nullptr;
  linear_params<T> params{};
  int64_t size{};
};

}  // namespace cudf
