/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cudf/detail/utilities/getenv_or.hpp>

#include <charconv>
#include <string>
#include <string_view>

namespace cudf::detail {

/**
 * @brief Single-column string sort implementations.
 *
 * `PREFIX` is the cached-prefix merge sort. The segmented modes sort 8-byte big-endian keys with
 * radix passes over tied runs and finish the remaining runs with comparison sorts; `SEGMENTED_RLE`
 * also detects exact duplicates among those runs and `SEGMENTED_COMPACT_RLE` collapses adjacent
 * duplicates before finishing.
 */
enum class string_sort_algorithm { PREFIX, SEGMENTED, SEGMENTED_RLE, SEGMENTED_COMPACT_RLE };

struct segmented_string_sort_config {
  // Zero selects the average valid string length rounded down to whole radix words for each sort.
  int lexic_precision{0};
  bool eliminate_exact_duplicates{false};
  bool rle_compact_finish{false};
};

/**
 * @brief Parses a `LIBCUDF_STRING_SORT_ALGORITHM` value.
 *
 * `0` to `3` select `PREFIX`, `SEGMENTED`, `SEGMENTED_RLE` and `SEGMENTED_COMPACT_RLE`. Any other
 * value selects `SEGMENTED_COMPACT_RLE`.
 */
[[nodiscard]] inline string_sort_algorithm parse_string_sort_algorithm(std::string_view value)
{
  if (value == "0") { return string_sort_algorithm::PREFIX; }
  if (value == "1") { return string_sort_algorithm::SEGMENTED; }
  if (value == "2") { return string_sort_algorithm::SEGMENTED_RLE; }
  return string_sort_algorithm::SEGMENTED_COMPACT_RLE;
}

/**
 * @brief Parses a `LIBCUDF_SEGMENTED_STRING_SORT_LEXIC_PRECISION` value into a segmented config.
 *
 * The precision is the maximum number of 8-byte radix passes, `1` to `255`. `avg` and any other
 * value select the average valid string length rounded down to whole 8-byte words.
 */
[[nodiscard]] inline segmented_string_sort_config parse_segmented_string_sort_config(
  string_sort_algorithm algorithm, std::string_view lexic_precision)
{
  auto config             = segmented_string_sort_config{};
  auto parsed             = 0;
  auto const [end, error] = std::from_chars(
    lexic_precision.data(), lexic_precision.data() + lexic_precision.size(), parsed);
  if (error == std::errc{} && end == lexic_precision.data() + lexic_precision.size() &&
      parsed >= 1 && parsed <= 255) {
    config.lexic_precision = parsed;
  }
  config.eliminate_exact_duplicates = algorithm == string_sort_algorithm::SEGMENTED_RLE;
  config.rle_compact_finish         = algorithm == string_sort_algorithm::SEGMENTED_COMPACT_RLE;
  return config;
}

/**
 * @brief Returns the string sort implementation selected by `LIBCUDF_STRING_SORT_ALGORITHM`.
 *
 * The environment is read once, so it must be set before the first libcudf sort call.
 */
[[nodiscard]] inline string_sort_algorithm configured_string_sort_algorithm()
{
  static auto const selected =
    parse_string_sort_algorithm(getenv_or("LIBCUDF_STRING_SORT_ALGORITHM", std::string{"3"}));
  return selected;
}

/**
 * @brief Returns the segmented sort configuration for the selected algorithm and
 * `LIBCUDF_SEGMENTED_STRING_SORT_LEXIC_PRECISION`.
 *
 * The environment is read once, so it must be set before the first libcudf sort call.
 */
[[nodiscard]] inline segmented_string_sort_config const& configured_segmented_string_sort()
{
  static auto const config = parse_segmented_string_sort_config(
    configured_string_sort_algorithm(),
    getenv_or("LIBCUDF_SEGMENTED_STRING_SORT_LEXIC_PRECISION", std::string{"avg"}));
  return config;
}

}  // namespace cudf::detail
