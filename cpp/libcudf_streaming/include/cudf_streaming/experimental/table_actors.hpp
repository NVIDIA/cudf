/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>

#include <cudf_streaming/channel_metadata.hpp>
#include <cudf_streaming/experimental/actor_graph.hpp>
#include <cudf_streaming/table_chunk.hpp>

#include <rmm/resource_ref.hpp>

#include <cuda/stream>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace cudf_streaming::experimental {

using table_udf                 = std::function<std::unique_ptr<cudf::table>(
  cudf::table_view, cuda::stream_ref, rmm::device_async_resource_ref)>;
using table_udf_memory_estimate = std::function<std::size_t(std::size_t input_bytes)>;
using metadata_transform        = std::function<channel_metadata(channel_metadata)>;

struct received_chunk {
  std::uint64_t sequence;
  table_chunk chunk;
};

// A received chunk may be spilled. The coroutine can decide when to reload it.
[[nodiscard]] coro::task<std::optional<received_chunk>> receive_chunk(
  rapidsmpf::streaming::Channel& input);
[[nodiscard]] coro::task<bool> send_chunk(rapidsmpf::streaming::Channel& output,
                                          std::uint64_t sequence,
                                          table_chunk chunk);

[[nodiscard]] source_actor parquet_scan(std::vector<std::string> paths,
                                        std::vector<std::string> columns = {});
// A UDF enqueues work on the supplied stream without retaining the input view or
// waiting on other graph channels. The map applies the same rule to metadata transforms.
// The estimate covers output and temporary storage. The actor adds the cost of reloading input.
// In metadata-first mode, transform the incoming metadata before running the UDF.
[[nodiscard]] transform_actor map(table_udf udf,
                                  table_udf_memory_estimate estimate,
                                  metadata_transform transform_metadata = {});
[[nodiscard]] sink_actor parquet_directory_sink(std::filesystem::path directory,
                                                std::vector<std::string> column_names);
[[nodiscard]] sink_actor discard_sink();

}  // namespace cudf_streaming::experimental
