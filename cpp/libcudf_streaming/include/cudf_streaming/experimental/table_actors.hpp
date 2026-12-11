/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>

#include <cudf_streaming/channel_metadata.hpp>
#include <cudf_streaming/experimental/actor_graph.hpp>

#include <rmm/resource_ref.hpp>

#include <cuda/stream>

#include <cstddef>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace cudf_streaming::experimental {

using table_udf                 = std::function<std::unique_ptr<cudf::table>(
  cudf::table_view, cuda::stream_ref, rmm::device_async_resource_ref)>;
using table_udf_memory_estimate = std::function<std::size_t(std::size_t input_bytes)>;
using metadata_transform        = std::function<channel_metadata(channel_metadata)>;

[[nodiscard]] source_actor parquet_scan(std::vector<std::string> paths,
                                        std::vector<std::string> columns = {});
// A UDF enqueues work on the supplied stream and does not retain the input view.
// The estimate covers output and temporary storage. The actor adds the cost of reloading input.
// In metadata-first mode, transform the incoming metadata before running the UDF.
[[nodiscard]] transform_actor map(table_udf udf,
                                  table_udf_memory_estimate estimate,
                                  metadata_transform transform_metadata = {});
[[nodiscard]] sink_actor parquet_directory_sink(std::filesystem::path directory,
                                                std::vector<std::string> column_names);
[[nodiscard]] sink_actor discard_sink();

}  // namespace cudf_streaming::experimental
