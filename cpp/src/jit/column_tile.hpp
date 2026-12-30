/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "column_tile.cuh"
#include "jit/cache.hpp"

#include <cudf/encoded_column_view.hpp>
#include <cudf/utilities/error.hpp>

#include <cuda/std/cstdint>

#include <cstddef>
#include <functional>
#include <optional>
#include <span>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

namespace cudf {

struct column_tiling_plan {
  std::vector<column_tile> columns;
  std::vector<detail::accessor_binding> codecs;
  codec_tiling output{1, 1, 0};
  int64_t rows_per_tile      = 0;
  int32_t threads_per_block  = 0;
  int64_t lookahead_rows     = 0;
  int64_t scratch_offset     = 0;
  size_t shared_memory_bytes = 0;
  bool load_validity         = true;
};

[[nodiscard]] std::vector<codec_tiling> table_scan_kernel_tilings(
  std::span<encoded_column_view const> inputs, bool load_validity);

[[nodiscard]] std::optional<column_tiling_plan> make_column_tiling_plan(
  std::span<encoded_column_view const> inputs,
  codec_tiling const& cfg,
  std::optional<std::reference_wrapper<encoder const>> output,
  bool load_validity);

template <typename Build>
[[nodiscard]] std::tuple<kernel, column_tiling_plan> build_tiled_kernel(
  std::span<codec_tiling const> tilings,
  std::span<encoded_column_view const> inputs,
  std::optional<std::reference_wrapper<encoder const>> output,
  bool load_validity,
  Build&& build)
{
  for (auto const& cfg : tilings) {
    auto plan = make_column_tiling_plan(inputs, cfg, output, load_validity);
    if (!plan) { continue; }

    auto compiled = build(*plan);
    if (compiled.can_launch(plan->threads_per_block, plan->shared_memory_bytes)) {
      return {std::move(compiled), std::move(*plan)};
    }
  }

  CUDF_FAIL("No declared kernel and codec configuration fits the device", std::invalid_argument);
}

}  // namespace cudf
