/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cudf/codec.hpp>
#include <cudf/encoded_column_view.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <concepts>
#include <cstddef>
#include <cstdint>

namespace CUDF_EXPORT cudf {

template <typename T>
concept integer =
  std::same_as<T, int8_t> || std::same_as<T, int16_t> || std::same_as<T, int32_t> ||
  std::same_as<T, int64_t> || std::same_as<T, uint8_t> || std::same_as<T, uint16_t> ||
  std::same_as<T, uint32_t> || std::same_as<T, uint64_t>;

template <integer T>
struct delta_bitpack_params {
  T base{};
  int32_t bit_width       = sizeof(T) * 8;
  T* checkpoints          = nullptr;
  int64_t checkpoint_rows = 1024;
};

template <integer T>
struct for_bitpack_params {
  T minimum{};
  int32_t bit_width = sizeof(T) * 8;
};

template <integer T>
struct for_bitpack_16b_params {
  static constexpr int32_t group_bits               = 128;
  static constexpr int32_t default_values_per_group = group_bits / (sizeof(T) * 8) - 1;

  int32_t minimum_bit_width    = sizeof(T) * 8;
  int32_t difference_bit_width = sizeof(T) * 8;
  int32_t values_per_group     = default_values_per_group;
};

template <integer T>
struct linear_params {
  T intercept{};
  int64_t slope     = 0;
  int32_t bit_width = sizeof(T) * 8;
};

template <integer T>
decoder make_delta_bitpack_decoder();

template <integer T>
encoder make_delta_bitpack_encoder();

template <integer T>
decoder make_for_bitpack_decoder();

template <integer T>
encoder make_for_bitpack_encoder();

template <integer T>
decoder make_for_bitpack_16b_decoder();

template <integer T>
encoder make_for_bitpack_16b_encoder(
  int32_t values_per_group = for_bitpack_16b_params<T>::default_values_per_group);

template <integer T>
decoder make_linear_decoder();

template <integer T>
encoder make_linear_encoder();

template <integer T>
void encode(encoded_column_view const& input,
            delta_bitpack_params<T> const& params,
            void* dest,
            size_t* size,
            cuda::stream_ref stream = get_default_stream(),
            memory_resources mr     = get_current_device_resource_ref());

template <integer T>
void encode(encoded_column_view const& input,
            for_bitpack_params<T> const& params,
            void* dest,
            size_t* size,
            cuda::stream_ref stream = get_default_stream(),
            memory_resources mr     = get_current_device_resource_ref());

template <integer T>
void encode(encoded_column_view const& input,
            for_bitpack_16b_params<T> const& params,
            void* dest,
            size_t* size,
            cuda::stream_ref stream = get_default_stream(),
            memory_resources mr     = get_current_device_resource_ref());

template <integer T>
void encode(encoded_column_view const& input,
            linear_params<T> const& params,
            void* dest,
            size_t* size,
            cuda::stream_ref stream = get_default_stream(),
            memory_resources mr     = get_current_device_resource_ref());

}  // namespace CUDF_EXPORT cudf
