/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "xxhash_builder.hpp"

#include <cudf/codec.hpp>
#include <cudf/utilities/error.hpp>

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace cudf {
namespace {

void validate_tilings(std::span<codec_tiling const> tilings)
{
  for (auto const& cfg : tilings) {
    CUDF_EXPECTS(cfg.rows_per_tile > 0, "Codec tile rows must be positive", std::invalid_argument);
    if (cfg.tile_dim == 1) {
      CUDF_EXPECTS(
        cfg.rows_per_tile == 1, "Scalar codec tiling must contain one row", std::invalid_argument);
      CUDF_EXPECTS(cfg.shmem_scratch_bytes == 0,
                   "Scalar codec tiling must not require shared memory",
                   std::invalid_argument);
    } else {
      CUDF_EXPECTS(cfg.tile_dim >= 32,
                   "Collective codec tiling requires at least 32 threads per block",
                   std::invalid_argument);
      CUDF_EXPECTS(cfg.tile_dim <= 1024,
                   "Collective codec tiling must not exceed 1024 threads per block",
                   std::invalid_argument);
      CUDF_EXPECTS(cfg.tile_dim % 32 == 0,
                   "Collective codec tiling requires whole CUDA warps",
                   std::invalid_argument);
    }
  }
}

void hash_tilings(detail::xxhash_builder& builder, std::span<codec_tiling const> tilings)
{
  builder.add(tilings.size());
  for (auto const& cfg : tilings) {
    builder.add(cfg.rows_per_tile);
    builder.add(cfg.tile_dim);
    builder.add(cfg.shmem_scratch_bytes);
  }
}

std::optional<codec_tiling> find_tiling(std::span<codec_tiling const> tilings, int32_t tile_dim)
{
  if (auto found = std::ranges::find(tilings, tile_dim, &codec_tiling::tile_dim);
      found != tilings.end()) {
    return *found;
  }
  return std::nullopt;
}

std::optional<codec_tiling> resolve_tiling(std::span<codec_tiling const> tilings, int32_t tile_dim)
{
  auto tiling = find_tiling(tilings, tile_dim);
  if (!tiling.has_value() && tile_dim != 1) { tiling = find_tiling(tilings, 1); }
  return tiling;
}

}  // namespace

decoder::decoder() : decoder{{}, {}, {}} {}

decoder::decoder(lto_fragments fragments,
                 std::optional<std::string> decode,
                 std::vector<codec_tiling> tilings)
  : _fragments{fragments},
    _fragments_hash{detail::xxhash_builder{fragments}.digest().value},
    _decode{std::move(decode)},
    _tilings{std::move(tilings)}
{
  CUDF_EXPECTS(_decode.has_value() || (_fragments.empty() && _tilings.empty()),
               "Decoder requires a decode callback",
               std::invalid_argument);
  CUDF_EXPECTS(!_decode.has_value() || !_decode->empty(),
               "Decoder callback must not be empty",
               std::invalid_argument);
  validate_tilings(_tilings);

  detail::xxhash_builder builder;
  builder.add(_fragments_hash);
  builder.add(_decode);
  hash_tilings(builder, _tilings);
  _hash = builder.digest().value;
}

bool decoder::has_tiling(int32_t tile_dim) const noexcept
{
  return find_tiling(_tilings, tile_dim).has_value();
}

std::optional<codec_tiling> decoder::get_tiling(int32_t tile_dim) const
{
  return resolve_tiling(_tilings, tile_dim);
}

encoder::encoder() : encoder{{}, {}, {}, 0} {}

encoder::encoder(lto_fragments fragments,
                 std::optional<std::string> encode,
                 std::vector<codec_tiling> tilings,
                 int64_t encode_lookahead_rows)
  : _fragments{fragments},
    _fragments_hash{detail::xxhash_builder{fragments}.digest().value},
    _encode{std::move(encode)},
    _tilings{std::move(tilings)},
    _encode_lookahead_rows{encode_lookahead_rows}
{
  CUDF_EXPECTS(_encode.has_value() || (_fragments.empty() && _tilings.empty()),
               "Encoder requires an encode callback",
               std::invalid_argument);
  CUDF_EXPECTS(!_encode.has_value() || !_encode->empty(),
               "Encoder callback must not be empty",
               std::invalid_argument);
  validate_tilings(_tilings);

  detail::xxhash_builder builder;
  builder.add(_fragments_hash);
  builder.add(_encode);
  hash_tilings(builder, _tilings);
  builder.add(_encode_lookahead_rows);
  _hash = builder.digest().value;
}

bool encoder::has_tiling(int32_t tile_dim) const noexcept
{
  return find_tiling(_tilings, tile_dim).has_value();
}

std::optional<codec_tiling> encoder::get_tiling(int32_t tile_dim) const
{
  return resolve_tiling(_tilings, tile_dim);
}

}  // namespace cudf
