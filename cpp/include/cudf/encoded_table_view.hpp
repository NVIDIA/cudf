/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cudf/detail/encoded_column_device_view.cuh>
#include <cudf/encoded_column_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/span.hpp>

#include <cuda/buffer>
#include <cuda/std/cstdint>

#include <cstddef>
#include <span>
#include <vector>

namespace CUDF_EXPORT cudf {

class table_view;

struct [[nodiscard]] encoded_table_view {
  struct device_buffer;

  encoded_table_view() = default;

  explicit encoded_table_view(table_view const& table);

  explicit encoded_table_view(std::vector<encoded_column_view> columns);

  explicit encoded_table_view(std::span<encoded_column_view const> columns);

  [[nodiscard]] device_buffer to_device(
    cuda::stream_ref stream = get_default_stream(),
    memory_resources mr     = get_current_device_resource_ref()) const;

  [[nodiscard]] auto begin() const noexcept { return _columns.begin(); }

  [[nodiscard]] auto end() const noexcept { return _columns.end(); }

  [[nodiscard]] encoded_column_view const& column(int64_t index) const
  {
    return _columns.at(index);
  }

  [[nodiscard]] int64_t num_rows() const noexcept { return _num_rows; }

  [[nodiscard]] int64_t num_columns() const noexcept { return _columns.size(); }

  [[nodiscard]] bool is_empty() const noexcept { return _columns.empty(); }

 private:
  void validate() const;

  std::vector<encoded_column_view> _columns;
  int64_t _num_rows = 0;
};

struct [[nodiscard]] encoded_table_view::device_buffer {
  ~device_buffer();

  device_buffer(device_buffer const&) = delete;

  device_buffer& operator=(device_buffer const&) = delete;

  device_buffer(device_buffer&& other) noexcept;

  device_buffer& operator=(device_buffer&&) = delete;

  [[nodiscard]] device_span<encoded_column_device_view const> columns() const noexcept;

  [[nodiscard]] device_span<bitmask_type const> varying() const noexcept;

 private:
  friend struct encoded_table_view;

  device_buffer(encoded_table_view const& input, cuda::stream_ref stream, memory_resources mr);

  cuda::stream_ref _stream;
  cuda::device_buffer<encoded_column_device_view> _columns;
  cuda::host_buffer<encoded_column_device_view> _host_columns;
  cuda::device_buffer<bitmask_type> _varying;
  cuda::host_buffer<bitmask_type> _host_varying;
  cuda::device_buffer<std::byte> _inline_components;
  cuda::host_buffer<std::byte> _host_inline_components;
  int64_t _num_columns;
};

}  // namespace CUDF_EXPORT cudf
