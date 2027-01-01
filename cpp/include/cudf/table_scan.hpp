/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cudf/codec.hpp>
#include <cudf/encoded_table_view.hpp>
#include <cudf/table/table.hpp>
#include <cudf/transform.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cuda/buffer>
#include <cuda/std/cstddef>
#include <cuda/std/cstdint>

#include <memory>
#include <optional>
#include <span>

namespace CUDF_EXPORT cudf {

std::unique_ptr<column> decode(encoded_column_view const& input,
                               cuda::stream_ref stream = get_default_stream(),
                               memory_resources mr     = get_current_device_resource_ref());

void encode(encoded_column_view const& input,
            encoder const& descriptor,
            void* output,
            cuda::stream_ref stream = get_default_stream(),
            memory_resources mr     = get_current_device_resource_ref());

cuda::device_buffer<cuda::std::byte> encode(
  encoded_column_view const& input,
  encoder const& descriptor,
  size_t output_size_bytes,
  cuda::stream_ref stream = get_default_stream(),
  memory_resources mr     = get_current_device_resource_ref());

struct [[nodiscard]] filter_result {
  std::unique_ptr<table> output{};
  int64_t num_passed = 0;
};

filter_result filter_project(encoded_table_view const& input,
                             transform_udf const& predicate,
                             transform_udf const& project,
                             std::span<encoded_type const> output_types,
                             std::span<int32_t const> predicate_columns = {},
                             std::optional<size_type> max_output        = std::nullopt,
                             cuda::stream_ref stream                    = get_default_stream(),
                             memory_resources mr = get_current_device_resource_ref());

}  // namespace CUDF_EXPORT cudf
