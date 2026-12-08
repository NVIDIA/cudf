/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <benchmarks/io/cuio_common.hpp>

#include <cudf/io/types.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>

#include <nvbench/nvbench.cuh>

#include <cstdint>
#include <optional>
#include <span>

constexpr cudf::size_type num_cols = 64;

/**
 * @brief Map a `null_percent` axis value to a null probability.
 *
 * `-1` produces no validity mask at all, so the column is written `required`. `0` still produces
 * a mask, so the column is written `optional` -- the distinction matters because a decoder's
 * null handling keys off the definition levels a mask implies, not off the null count.
 */
std::optional<double> null_probability_from_percent(int64_t null_percent);

// Reads the file in `num_slices` row slices, each with `skip_rows`/`num_rows`
void parquet_read_common(cudf::size_type num_rows_to_read,
                         cudf::size_type num_cols_to_read,
                         cuio_source_sink_pair& source_sink,
                         nvbench::state& state,
                         cudf::size_type num_slices = 1);

// Writes `table` as `num_row_groups` row groups of `pages_per_row_group` pages each. The layout
// is exact only if the number of rows is a multiple of `num_row_groups * pages_per_row_group`.
// `encodings`, if not empty, holds the requested encoding of each column of `table`
[[nodiscard]] cuio_source_sink_pair write_file_shape_parquet_file(
  cudf::table_view const& table,
  cudf::size_type num_row_groups,
  cudf::size_type pages_per_row_group,
  io_type source_type,
  bool write_page_index,
  std::span<cudf::io::column_encoding const> encodings = {},
  cudf::io::dictionary_policy dictionary_policy        = cudf::io::dictionary_policy::ADAPTIVE);
