/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cudf/io/datasource.hpp>
#include <cudf/io/detail/feather.hpp>
#include <cudf/io/types.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace cudf::io::arrow_ipc::flatbuf {
struct Message;
}

namespace cudf::io::feather::detail {

struct buffer_range {
  std::size_t offset{};
  std::size_t bytes{};
};

struct field {
  std::string name;
  cudf::data_type value_type;
  bool nullable;
};

struct array_layout {
  cudf::size_type size;
  cudf::size_type null_count;
  buffer_range validity;
  buffer_range data;
};

struct record_batch {
  std::vector<array_layout> arrays;
};

struct read_plan {
  std::vector<field> fields;
  std::vector<record_batch> batches;
  std::unordered_map<std::string, std::string> user_metadata;
  cudf::size_type rows{};
};

struct file_footer {
  std::unique_ptr<datasource::buffer> storage;
  std::size_t offset;          ///< Start of the footer in the file.
  std::size_t storage_offset;  ///< Start of the footer within the retained suffix.

  [[nodiscard]] uint8_t const* data() const { return storage->data() + storage_offset; }
};

file_footer read_footer(datasource& source);

struct batch_message {
  arrow_ipc::flatbuf::Message const* message;
  buffer_range body;
};

// Keep the verified messages alive while the read plan references them.
struct batch_metadata {
  std::vector<std::unique_ptr<uint8_t[]>> storage;
  std::vector<batch_message> dictionaries;
  std::vector<batch_message> records;
};

batch_metadata read_batch_metadata(datasource& source, file_footer const& file);

std::optional<read_plan> make_fixed_width_plan(file_footer const& file,
                                               batch_metadata const& metadata,
                                               std::vector<std::string> const& columns);

table_with_metadata read_fixed_width(datasource& source,
                                     read_plan plan,
                                     cuda::stream_ref stream,
                                     memory_resources mr);

}  // namespace cudf::io::feather::detail
