/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "reader_impl.hpp"

#include <cudf/detail/nvtx/ranges.hpp>
#include <cudf/io/datasource.hpp>
#include <cudf/io/detail/feather.hpp>
#include <cudf/utilities/error.hpp>

#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cudf::io::feather::detail {

table_with_metadata read_feather(feather_reader_options const& options,
                                 cuda::stream_ref stream,
                                 memory_resources mr)
{
  CUDF_FUNC_RANGE();
  auto sources = make_datasources(options.get_source());
  CUDF_EXPECTS(sources.size() == 1, "Feather format only supports single source");
  auto& input = *sources.front();
  // Metadata reads use datasource-owned streams. Wait for the caller to finish
  // producing a device buffer before reading even its signature.
  if (options.get_source().type() == io_type::DEVICE_BUFFER) { stream.sync(); }
  auto const file     = read_footer(input);
  auto const batches  = read_batch_metadata(input, file);
  auto const& columns = options.get_columns();
  // Preserve the distinction between an omitted projection and an explicit empty projection.
  if (!columns || !columns->empty()) {
    std::vector<std::string> const all_columns;
    if (auto plan = make_fixed_width_plan(file, batches, columns ? *columns : all_columns)) {
      return read_fixed_width(input, std::move(*plan), stream, mr);
    }
  }
  CUDF_FAIL("Unsupported Feather type, projection or compression", unsupported_feather);
}

}  // namespace cudf::io::feather::detail
