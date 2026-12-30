/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cudf/codec_abi.cuh>
#include <cudf/types.hpp>
#include <cudf/udf.hpp>
#include <cudf/utilities/export.hpp>

#include <cuda/std/cstdint>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace CUDF_EXPORT cudf {

struct codec_tiling {
  int64_t rows_per_tile{};
  int32_t tile_dim{};
  size_t shmem_scratch_bytes{};
};

struct decoder {
  decoder();

  explicit decoder(lto_fragments fragments,
                   std::optional<std::string> decode,
                   std::vector<codec_tiling> tilings);

  [[nodiscard]] lto_fragments fragments() const noexcept { return _fragments; }

  [[nodiscard]] __uint128_t fragments_hash() const noexcept { return _fragments_hash; }

  [[nodiscard]] bool has_tiling(int32_t tile_dim) const noexcept;

  [[nodiscard]] std::optional<codec_tiling> get_tiling(int32_t tile_dim) const;

  [[nodiscard]] std::optional<std::string> const& decode() const noexcept { return _decode; }

  [[nodiscard]] std::span<codec_tiling const> get_tilings() const noexcept { return _tilings; }

  [[nodiscard]] __uint128_t hash() const noexcept { return _hash; }

  bool operator==(decoder const& other) const noexcept { return _hash == other._hash; }

 private:
  lto_fragments _fragments{};
  __uint128_t _fragments_hash{};
  std::optional<std::string> _decode{};
  std::vector<codec_tiling> _tilings{};
  __uint128_t _hash{};
};

struct encoder {
  encoder();

  explicit encoder(lto_fragments fragments,
                   std::optional<std::string> encode,
                   std::vector<codec_tiling> tilings,
                   int64_t encode_lookahead_rows);

  [[nodiscard]] lto_fragments fragments() const noexcept { return _fragments; }

  [[nodiscard]] __uint128_t fragments_hash() const noexcept { return _fragments_hash; }

  [[nodiscard]] bool has_tiling(int32_t tile_dim) const noexcept;

  [[nodiscard]] std::optional<codec_tiling> get_tiling(int32_t tile_dim) const;

  [[nodiscard]] std::optional<std::string> const& encode() const noexcept { return _encode; }

  [[nodiscard]] std::span<codec_tiling const> get_tilings() const noexcept { return _tilings; }

  [[nodiscard]] int64_t encode_lookahead_rows() const noexcept { return _encode_lookahead_rows; }

  [[nodiscard]] __uint128_t hash() const noexcept { return _hash; }

  bool operator==(encoder const& other) const noexcept { return _hash == other._hash; }

 private:
  lto_fragments _fragments{};
  __uint128_t _fragments_hash{};
  std::optional<std::string> _encode{};
  std::vector<codec_tiling> _tilings{};
  int64_t _encode_lookahead_rows{};
  __uint128_t _hash{};
};

}  // namespace CUDF_EXPORT cudf
