/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cudf/encoded_column_view.hpp>

#include <cuda/std/cstdint>

#include <jit/cache.hpp>
#include <jit/column_tile.hpp>

#include <optional>
#include <span>
#include <string>
#include <vector>

namespace cudf::detail {

struct kernel_reflection {
  struct codec_binding {
    int32_t column = 0;
    accessor_binding accessor;
    bool load_value    = true;
    bool load_validity = true;
  };

  struct reflected_accessor {
    std::string name;
    std::string value_type;
    std::optional<codec_binding> binding;
  };

  std::string input_accessors;
  std::string evaluation_accessors;
  std::vector<std::string> predicate_parameters;
  std::vector<std::string> value_types;
  std::vector<codec_binding> codec_bindings;

  [[nodiscard]] static reflected_accessor reflect_accessor(encoded_column_view const& input,
                                                           int32_t column,
                                                           accessor_binding const& binding,
                                                           bool load_value,
                                                           bool load_validity);

  [[nodiscard]] static kernel_reflection reflect(std::span<encoded_column_view const> inputs,
                                                 std::span<int32_t const> evaluation_columns,
                                                 column_tiling_plan const& plan,
                                                 bool null_aware);

  [[nodiscard]] static std::optional<rtcx::blob> get_codec_binder_fragment(
    std::span<encoded_column_view const> inputs, std::span<codec_binding const> bindings);

  [[nodiscard]] static std::vector<lto_fragment> collect_fragments(
    std::span<encoded_column_view const> inputs,
    std::span<encoded_column_view const> filter_inputs,
    std::span<encoder const> encoders);

  [[nodiscard]] static std::vector<lto_fragment> collect_fragments(
    std::span<encoded_column_view const> inputs, std::span<encoder const> encoders = {});
};

}  // namespace cudf::detail
