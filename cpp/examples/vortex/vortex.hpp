/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cudf/interop.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/utilities/default_stream.hpp>

#include <rmm/cuda_device.hpp>

#include <cuda/stream>
#include <cuda_runtime_api.h>

#include <vortex_cuda.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace vortex_example {

// Pair a Vortex handle with the function that frees it.
template <typename T>
auto own(T* handle, auto destroy)
{
  return std::unique_ptr<T, decltype(destroy)>{handle, destroy};
}

// Copy the error message into an exception before freeing the Vortex error.
inline void check_vortex(vx_error* error)
{
  if (!error) { return; }
  auto const owner   = own(error, vx_error_free);
  auto const message = vx_error_message(error);
  throw std::runtime_error(std::string{message.ptr, message.len});
}

// Let Arrow release the buffers without freeing the stack-allocated struct.
template <typename T>
struct arrow_guard {
  T& object;

  // Arrow clears the release callback when ownership moves elsewhere.
  ~arrow_guard()
  {
    if (object.release) { object.release(&object); }
  }
};

// Reuse the session across scans to keep Vortex's CUDA state and pinned buffers.
inline auto make_session()
{
  vx_error* error = nullptr;
  auto session    = own(vx_cuda_session_new(&error), vx_session_free);
  check_vortex(error);
  return session;
}

// Read GPU batches in file order and return the column names.
//
// An empty column list reads all columns. Use the borrowed view on cuDF's
// default stream. To keep a batch, copy it before the callback returns.
std::vector<std::string> scan(vx_session const* session,
                              std::filesystem::path const& path,
                              auto&& consume,
                              std::span<vx_view const> columns = {})
{
  ArrowDeviceArrayStream reader{};
  arrow_guard const release_reader{reader};
  vx_error* error = nullptr;
  auto const file = vx_view_from_cstr(path.c_str());

  vx_cuda_scan_path_arrow_device_stream_projected(
    session, file, nullptr, columns.data(), columns.size(), &reader, &error);
  check_vortex(error);

  // Capture the stream's error message before another call can replace it.
  auto check_stream = [&](int status) {
    if (status == 0) { return; }
    auto const* message = reader.get_last_error(&reader);
    throw std::runtime_error(message ? message : "Vortex stream error");
  };

  ArrowSchema schema{};
  arrow_guard const release_schema{schema};
  check_stream(reader.get_schema(&reader, &schema));

  auto const device             = rmm::get_current_cuda_device().value();
  cuda::stream_ref const stream = cudf::get_default_stream();
  while (true) {
    ArrowDeviceArray batch{};
    arrow_guard const release_batch{batch.array};
    check_stream(reader.get_next(&reader, &batch));

    // Arrow signals the end of the stream with a null release callback.
    if (!batch.array.release) { break; }
    if (batch.device_id != device) {
      throw std::runtime_error("Vortex batch is not on the current CUDA device");
    }

    // Wait for GPU work to finish even if the callback throws.
    //
    // The batch owns the Arrow buffers. Keep the view outside the try block
    // so its converted columns, such as unpacked booleans, survive until sync.
    std::optional<cudf::unique_table_view_t> view;
    try {
      view.emplace(cudf::from_arrow_device(&schema, &batch, stream));
      consume(**view);
    } catch (...) {
      static_cast<void>(cudaStreamSynchronize(stream.get()));
      throw;
    }
    stream.sync();
  }

  std::vector<std::string> names;
  for (int64_t i = 0; i < schema.n_children; ++i) {
    auto const* name = schema.children[i]->name;
    names.emplace_back(name ? name : "");
  }
  return names;
}

// Write a Vortex file with the CUDA compression preset.
//
// The CPU encoder chooses only schemes with GPU decoders. Opening the sink
// truncates the file, so the CLI writes to a staging path.
inline void write(vx_session const* session,
                  std::filesystem::path const& path,
                  cudf::table_view table,
                  std::span<std::string const> names)
{
  std::vector<cudf::column_metadata> metadata(names.begin(), names.end());
  auto schema = cudf::to_arrow_schema(table, metadata);
  auto host   = cudf::to_arrow_host(table);

  // Vortex takes ownership of the Arrow array and schema.
  //
  // Passing false rules out null rows, not nulls in individual columns.
  vx_error* error = nullptr;
  auto array =
    own(vx_array_from_arrow(session, &host->array, schema.get(), false, &error), vx_array_free);
  check_vortex(error);

  auto const file = vx_view_from_cstr(path.c_str());
  auto dtype      = own(vx_array_dtype(array.get()), vx_dtype_free);
  auto sink =
    own(vx_cuda_array_sink_open_file(session, file, dtype.get(), &error), vx_array_sink_abort);
  check_vortex(error);

  // Split the input so CPU workers can compute statistics in parallel.
  //
  // Slices share host buffers without changing the block size on disk.
  constexpr std::size_t slice_rows = 256 * 1024;
  auto const rows                  = vx_array_len(array.get());
  for (std::size_t start = 0; start < rows; start += slice_rows) {
    auto const end = std::min(start + slice_rows, rows);
    auto slice     = own(vx_array_slice(array.get(), start, end, &error), vx_array_free);
    check_vortex(error);
    vx_array_sink_push(sink.get(), slice.get(), &error);
    check_vortex(error);
  }

  // Closing the sink takes ownership even if the call fails.
  vx_array_sink_close(sink.release(), &error);
  check_vortex(error);
}

}  // namespace vortex_example
