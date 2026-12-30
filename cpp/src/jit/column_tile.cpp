/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "column_tile.hpp"

#include "for_each_tile_dim.hpp"
#include "runtime/context.hpp"

#include <cudf/detail/utilities/integer_utils.hpp>
#include <cudf/utilities/error.hpp>

#include <cuda/std/cstddef>

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace cudf {

static std::optional<codec_tiling> select_input_tiling(std::optional<decoder> const& descriptor,
                                                       int32_t tile_dim)
{
  if (!descriptor.has_value()) { return codec_tiling{1, 1, 0}; }

  return descriptor->get_tiling(tile_dim);
}

static std::optional<codec_tiling> select_output_tiling(
  std::optional<std::reference_wrapper<encoder const>> output, codec_tiling const& cfg)
{
  if (!output.has_value()) { return codec_tiling{1, 1, 0}; }

  auto const& descriptor = output->get();

  auto selected = descriptor.get_tiling(cfg.tile_dim);

  if (selected.has_value() && selected->tile_dim != 1 &&
      selected->rows_per_tile != cfg.rows_per_tile) {
    selected = descriptor.get_tiling(1);
  }

  if (!selected.has_value() ||
      (selected->tile_dim == 1 && descriptor.encode_lookahead_rows() != 0)) {
    return std::nullopt;
  }

  return selected;
}

static std::optional<int64_t> reserve_column_shmem(codec_tiling const& selected,
                                                   size_t width,
                                                   size_t rows,
                                                   size_t budget,
                                                   size_t& cursor,
                                                   size_t& scratch)
{
  if (selected.tile_dim == 1) { return 0; }

  cursor = detail::round_up_safe(cursor, alignof(cuda::std::max_align_t));

  if (cursor > budget || rows > (budget - cursor) / width) { return std::nullopt; }

  auto offset = static_cast<int64_t>(cursor);

  cursor += rows * width;

  scratch = std::max(scratch, selected.shmem_scratch_bytes);

  return offset;
}

std::vector<codec_tiling> table_scan_kernel_tilings(std::span<encoded_column_view const> inputs,
                                                    bool load_validity)
{
  std::vector<codec_tiling> tilings;
#define APPEND_TILING(TILE_DIM) \
  if constexpr (TILE_DIM > 1) { tilings.push_back({TILE_DIM, TILE_DIM, 0}); }
  CUDF_FOR_EACH_TILE_DIM(APPEND_TILING)
#undef APPEND_TILING
  std::vector<codec_tiling> partial;
  for (auto& cfg : tilings) {
    auto include = [&](std::optional<decoder> const& descriptor) {
      if (!descriptor.has_value()) { return; }
      if (auto selected = descriptor->get_tiling(cfg.tile_dim); selected.has_value()) {
        cfg.rows_per_tile = std::max(cfg.rows_per_tile, selected->rows_per_tile);
      }
    };
    for (auto const& input : inputs) {
      include(input.value_decoder());
      if (load_validity) { include(input.validity_decoder()); }
    }
    cfg.rows_per_tile = detail::round_up_safe<int64_t>(cfg.rows_per_tile, cfg.tile_dim);
    if (cfg.rows_per_tile != cfg.tile_dim) { partial.push_back({cfg.tile_dim, cfg.tile_dim, 0}); }
  }
  // Wide tables may fit shared memory only when decoding partial codec tiles.
  tilings.insert(tilings.end(), partial.begin(), partial.end());
  return tilings;
}

std::optional<column_tiling_plan> make_column_tiling_plan(
  std::span<encoded_column_view const> inputs,
  codec_tiling const& cfg,
  std::optional<std::reference_wrapper<encoder const>> output,
  bool load_validity)
{
  CUDF_EXPECTS(cfg.rows_per_tile > 0, "Kernel tile rows must be positive", std::invalid_argument);
  CUDF_EXPECTS((cfg.tile_dim == 1 && cfg.rows_per_tile == 1) ||
                 (cfg.tile_dim >= 32 && cfg.tile_dim <= 1024 && cfg.tile_dim % 32 == 0),
               "Kernel tilings require one scalar thread or whole CUDA warps",
               std::invalid_argument);

  auto lookahead = output.has_value() ? output->get().encode_lookahead_rows() : int64_t{0};

  CUDF_EXPECTS(
    lookahead >= 0 && lookahead <= std::numeric_limits<int64_t>::max() - cfg.rows_per_tile,
    "Invalid kernel lookahead row count",
    std::invalid_argument);

  auto budget = get_context().get_device_properties().max_shared_memory_per_block_optin;

  auto output_tiling = select_output_tiling(output, cfg);

  if (!output_tiling.has_value()) { return std::nullopt; }

  auto rows    = static_cast<size_t>(cfg.rows_per_tile + lookahead);
  auto cursor  = cfg.shmem_scratch_bytes;
  auto scratch = output_tiling->shmem_scratch_bytes;

  if (cursor > budget) { return std::nullopt; }

  std::vector<column_tile> columns;
  std::vector<detail::accessor_binding> codecs;

  for (size_t i = 0; i < inputs.size(); ++i) {
    auto value = select_input_tiling(inputs[i].value_decoder(), cfg.tile_dim);

    auto validity = load_validity ? select_input_tiling(inputs[i].validity_decoder(), cfg.tile_dim)
                                  : std::optional{codec_tiling{1, 1, 0}};

    if (!value.has_value() || !validity.has_value()) { return std::nullopt; }

    auto values_offset =
      reserve_column_shmem(*value, size_of(inputs[i].type()), rows, budget, cursor, scratch);

    if (!values_offset.has_value()) { return std::nullopt; }

    auto validity_offset =
      reserve_column_shmem(*validity, sizeof(bool), rows, budget, cursor, scratch);
    if (!validity_offset.has_value()) { return std::nullopt; }

    columns.push_back({.values_offset          = *values_offset,
                       .validity_offset        = *validity_offset,
                       .value_rows_per_tile    = value->rows_per_tile,
                       .validity_rows_per_tile = validity->rows_per_tile});

    auto index = static_cast<int32_t>(2 * i);
    codecs.push_back({{index, value->rows_per_tile, value->tile_dim},
                      {index + 1, validity->rows_per_tile, validity->tile_dim}});
  }

  cursor = detail::round_up_safe(cursor, alignof(cuda::std::max_align_t));

  if (cursor > budget || scratch > budget - cursor) { return std::nullopt; }

  return column_tiling_plan{.columns             = std::move(columns),
                            .codecs              = std::move(codecs),
                            .output              = *output_tiling,
                            .rows_per_tile       = cfg.rows_per_tile,
                            .threads_per_block   = cfg.tile_dim,
                            .lookahead_rows      = lookahead,
                            .scratch_offset      = static_cast<int64_t>(cursor),
                            .shared_memory_bytes = cursor + scratch,
                            .load_validity       = load_validity};
}

}  // namespace cudf
