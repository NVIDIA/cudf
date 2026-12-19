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
enum MessageHeader : uint8_t;
enum MetadataVersion : int16_t;
}  // namespace cudf::io::arrow_ipc::flatbuf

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

struct block_range {
  buffer_range metadata;
  buffer_range body;
};

// Retain only the group containing the requested message. A reader that switches
// paths can reuse the current group or restart from the footer's block offsets.
class batch_messages {
 public:
  batch_messages(datasource& source,
                 std::vector<block_range> blocks,
                 arrow_ipc::flatbuf::MessageHeader header,
                 arrow_ipc::flatbuf::MetadataVersion version);

  [[nodiscard]] std::size_t size() const { return _blocks.size(); }
  // The returned message is valid until the next group is loaded.
  [[nodiscard]] batch_message at(std::size_t index) const;

 private:
  datasource& _source;
  std::vector<block_range> _blocks;
  arrow_ipc::flatbuf::MessageHeader _header;
  arrow_ipc::flatbuf::MetadataVersion _version;
  mutable std::size_t _first{};
  mutable std::vector<std::unique_ptr<uint8_t[]>> _storage;
  mutable std::vector<batch_message> _messages;
};

struct batch_metadata {
  batch_messages dictionaries;
  batch_messages records;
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
