/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cudf_streaming/experimental/graph_tracing.hpp>
#include <cudf_streaming/table_chunk.hpp>

namespace cudf_streaming::experimental::detail {

inline chunk_statistics trace_statistics(table_chunk const& chunk)
{
  auto const [rows, columns] = chunk.shape();
  return {chunk.data_alloc_size(rapidsmpf::MemoryType::DEVICE),
          static_cast<std::uint64_t>(rows),
          static_cast<std::uint64_t>(columns)};
}

class chunk_trace {
 public:
  chunk_trace(actor_io const& io,
              std::uint64_t sequence,
              bool is_io                            = false,
              std::optional<chunk_statistics> input = {},
              std::optional<std::string> scan_task  = {})
    : _io{io}
  {
    if (_io.observer) {
      _io.observer->chunk_started(_io.actor_index, sequence, is_io, input, std::move(scan_task));
    }
  }

  void finish(chunk_statistics output, std::exception_ptr error = {}) const noexcept
  {
    if (_io.observer) { _io.observer->chunk_finished(_io.actor_index, output, error); }
  }

 private:
  actor_io const& _io;
};

}  // namespace cudf_streaming::experimental::detail
