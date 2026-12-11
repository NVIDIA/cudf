/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cudf_test/table_utilities.hpp>

#include <cudf/concatenate.hpp>
#include <cudf/io/orc.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <gtest/gtest.h>

#include <cstddef>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace orc_chunked_test {

enum class output_limit : std::size_t {};
enum class input_limit : std::size_t {};
enum class output_row_granularity : cudf::size_type {};

// NOTE: By default, output_row_granularity=10'000 rows.
// This means if the input file has more than 10k rows then the output chunk will never
// have less than 10k rows.
inline auto chunked_read(std::string const& filepath,
                         output_limit output_limit_bytes,
                         input_limit input_limit_bytes             = input_limit{0},
                         output_row_granularity output_granularity = output_row_granularity{10'000})
{
  auto const read_opts =
    cudf::io::orc_reader_options::builder(cudf::io::source_info{filepath}).build();
  auto reader = cudf::io::chunked_orc_reader(static_cast<std::size_t>(output_limit_bytes),
                                             static_cast<std::size_t>(input_limit_bytes),
                                             static_cast<cudf::size_type>(output_granularity),
                                             read_opts);

  auto num_chunks = 0;
  auto out_tables = std::vector<std::unique_ptr<cudf::table>>{};

  // TODO: remove this scope, when we get rid of mem stat in the reader.
  // This is to avoid use-after-free of memory resource created by the mem stat object.
  auto mr = cudf::get_current_device_resource_ref();

  do {
    auto chunk = reader.read_chunk();
    // If the input file is empty, the first call to `read_chunk` will return an empty table.
    // Thus, we only check for non-empty output table from the second call.
    if (num_chunks > 0) {
      CUDF_EXPECTS(chunk.tbl->num_rows() != 0, "Number of rows in the new chunk is zero.");
    }
    ++num_chunks;
    out_tables.emplace_back(std::move(chunk.tbl));
  } while (reader.has_next());

  if (num_chunks > 1) {
    CUDF_EXPECTS(out_tables.front()->num_rows() != 0, "Number of rows in the new chunk is zero.");
  }

  auto out_tviews = std::vector<cudf::table_view>{};
  for (auto const& tbl : out_tables) {
    out_tviews.emplace_back(tbl->view());
  }

  // return std::pair(cudf::concatenate(out_tviews), num_chunks);

  // TODO: remove this
  return std::pair(cudf::concatenate(out_tviews, cudf::get_default_stream(), mr), num_chunks);
}

inline auto chunked_read(std::string const& filepath,
                         output_limit output_limit_bytes,
                         output_row_granularity output_granularity)
{
  return chunked_read(filepath, output_limit_bytes, input_limit{0UL}, output_granularity);
}

std::size_t constexpr input_limit_expected_file_count = 3;

inline std::vector<std::string> input_limit_get_test_names(std::string const& base_filename)
{
  return {base_filename + "_a.orc", base_filename + "_b.orc", base_filename + "_c.orc"};
}

inline void input_limit_test_write_one(std::string const& filepath,
                                       cudf::table_view const& input,
                                       cudf::size_type stripe_size_rows,
                                       cudf::io::compression_type compression)
{
  auto const out_opts = cudf::io::orc_writer_options::builder(cudf::io::sink_info{filepath}, input)
                          .compression(compression)
                          .stripe_size_rows(stripe_size_rows)
                          .build();
  cudf::io::write_orc(out_opts);
}

inline void input_limit_test_write(
  std::vector<std::string> const& test_files,
  cudf::table_view const& input,
  cudf::size_type stripe_size_rows = 20'000 /*write relatively small stripes by default*/)
{
  CUDF_EXPECTS(test_files.size() == input_limit_expected_file_count,
               "Unexpected count of test filenames.");

  // ZSTD yields a very small decompression size, can be much smaller than SNAPPY.
  // However, ORC reader typically over-estimates the decompression size of data
  // compressed by ZSTD to be very large, can be much larger than that of SNAPPY.
  // That is because ZSTD may use a lot of scratch space at decode time
  // (2.5x the total decompressed buffer size).
  // As such, we may see smaller output chunks for the input data compressed by ZSTD.
  input_limit_test_write_one(
    test_files[0], input, stripe_size_rows, cudf::io::compression_type::NONE);
  input_limit_test_write_one(
    test_files[1], input, stripe_size_rows, cudf::io::compression_type::ZSTD);
  input_limit_test_write_one(
    test_files[2], input, stripe_size_rows, cudf::io::compression_type::SNAPPY);
}

inline void input_limit_test_read(int test_location,
                                  std::vector<std::string> const& test_files,
                                  cudf::table_view const& input,
                                  output_limit output_limit_bytes,
                                  input_limit input_limit_bytes,
                                  int const* expected_chunk_counts,
                                  bool require_multiple_chunks = false)
{
  CUDF_EXPECTS(test_files.size() == input_limit_expected_file_count,
               "Unexpected count of test filenames.");

  for (size_t idx = 0; idx < test_files.size(); ++idx) {
    SCOPED_TRACE("Original line of failure: " + std::to_string(test_location) +
                 ", file idx: " + std::to_string(idx));
    auto const [result, num_chunks] =
      chunked_read(test_files[idx], output_limit_bytes, input_limit_bytes);
    // Skipping the chunk count check because compression can impact it
    // EXPECT_EQ(expected_chunk_counts[idx], num_chunks);
    // TODO: equal
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(*result, input);
    if (require_multiple_chunks) { EXPECT_GT(num_chunks, 1); }
  }
}

}  // namespace orc_chunked_test
