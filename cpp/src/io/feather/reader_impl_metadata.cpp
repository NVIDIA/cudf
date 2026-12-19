/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "io/arrow_ipc/File_generated.h"
#include "io/arrow_ipc/Message_generated.h"
#include "reader_impl.hpp"

#include <cudf/detail/nvtx/ranges.hpp>
#include <cudf/detail/utilities/host_worker_pool.hpp>
#include <cudf/io/datasource.hpp>
#include <cudf/io/detail/feather.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/span.hpp>

#include <algorithm>
#include <cstring>
#include <future>
#include <limits>
#include <memory>
#include <string_view>
#include <unordered_set>
#include <utility>

namespace cudf::io::feather::detail {
namespace {

namespace fb                    = cudf::io::arrow_ipc::flatbuf;
auto constexpr magic            = std::string_view{"ARROW1"};
auto constexpr file_header_size = std::size_t{8};
auto constexpr continuation     = std::numeric_limits<std::uint32_t>::max();

std::unique_ptr<datasource::buffer> read_exact(datasource& source,
                                               std::size_t offset,
                                               std::size_t count)
{
  auto result = source.host_read(offset, count);
  CUDF_EXPECTS(result && result->size() == count, "Short read from Feather source");
  return result;
}

std::uint32_t read_uint32(std::uint8_t const* address)
{
  std::uint32_t value{};
  std::memcpy(&value, address, sizeof(value));
  return flatbuffers::EndianScalar(value);
}

bool has_magic(std::uint8_t const* data)
{
  return std::memcmp(data, magic.data(), magic.size()) == 0;
}

std::optional<data_type> integer_type(fb::Int const* input)
{
  CUDF_EXPECTS(input != nullptr, "Missing Arrow integer type");
  switch (input->bitWidth()) {
    case 8: return data_type{input->is_signed() ? type_id::INT8 : type_id::UINT8};
    case 16: return data_type{input->is_signed() ? type_id::INT16 : type_id::UINT16};
    case 32: return data_type{input->is_signed() ? type_id::INT32 : type_id::UINT32};
    case 64: return data_type{input->is_signed() ? type_id::INT64 : type_id::UINT64};
    default: return std::nullopt;
  }
}

std::optional<data_type> value_type(fb::Field const& input)
{
  switch (input.type_type()) {
    case fb::Type_Int: return integer_type(input.type_as_Int());
    case fb::Type_Bool: return data_type{type_id::BOOL8};
    case fb::Type_FloatingPoint: {
      auto const* type = input.type_as_FloatingPoint();
      CUDF_EXPECTS(type != nullptr, "Missing Arrow floating-point type");
      switch (type->precision()) {
        case fb::Precision_SINGLE: return data_type{type_id::FLOAT32};
        case fb::Precision_DOUBLE: return data_type{type_id::FLOAT64};
        default: return std::nullopt;
      }
    }
    default: return std::nullopt;
  }
}

size_type checked_rows(std::int64_t rows)
{
  CUDF_EXPECTS(rows >= 0 && rows <= std::numeric_limits<size_type>::max(),
               "Feather row count exceeds libcudf limits");
  return static_cast<size_type>(rows);
}

std::size_t mask_bytes(size_type rows) { return (static_cast<std::size_t>(rows) + 7) / 8; }

std::size_t data_bytes(data_type type, size_type rows)
{
  return type.id() == type_id::BOOL8 ? mask_bytes(rows)
                                     : static_cast<std::size_t>(rows) * cudf::size_of(type);
}

block_range check_block(fb::Block const& block, std::size_t footer_offset)
{
  CUDF_EXPECTS(block.offset() >= 0 && block.metaDataLength() >= 4 && block.bodyLength() >= 0,
               "Invalid Feather block length or offset");
  auto const start    = static_cast<std::size_t>(block.offset());
  auto const metadata = static_cast<std::size_t>(block.metaDataLength());
  auto const body     = static_cast<std::size_t>(block.bodyLength());
  CUDF_EXPECTS(metadata < FLATBUFFERS_MAX_BUFFER_SIZE && start >= file_header_size &&
                 start % 8 == 0 && start <= footer_offset && metadata <= footer_offset - start &&
                 body <= footer_offset - start - metadata && (start + metadata) % 8 == 0,
               "Feather block is outside the IPC file body or is unaligned");
  return {{start, metadata}, {start + metadata, body}};
}

fb::Message const& verify_message(host_span<uint8_t> storage,
                                  buffer_range body,
                                  fb::MessageHeader header,
                                  fb::MetadataVersion version)
{
  auto const* data    = storage.data();
  auto const prefixed = read_uint32(data) == continuation;
  auto const prefix   = prefixed ? 8U : 4U;
  CUDF_EXPECTS(storage.size() > prefix, "Truncated Arrow IPC message");
  auto const length = read_uint32(data + prefix - 4);
  CUDF_EXPECTS(length == storage.size() - prefix && length < FLATBUFFERS_MAX_BUFFER_SIZE,
               "Invalid Arrow IPC message length");
  auto const* payload = data + prefix;
  // Each message starts on an 8-byte boundary in our allocation. A legacy
  // 4-byte prefix can misalign its FlatBuffer. Reuse the prefix as scratch.
  if (reinterpret_cast<std::uintptr_t>(payload) % alignof(std::uint64_t) != 0) {
    std::memmove(storage.data(), payload, length);
    payload = storage.data();
  }
  flatbuffers::Verifier verifier(payload, length);
  CUDF_EXPECTS(fb::VerifyMessageBuffer(verifier), "Invalid Arrow IPC message");
  auto const* message = fb::GetMessage(payload);
  CUDF_EXPECTS(message->header_type() == header &&
                 message->bodyLength() == static_cast<std::int64_t>(body.bytes),
               "Arrow IPC message disagrees with its footer");
  CUDF_EXPECTS(message->version() == version, "Inconsistent Feather metadata versions");
  return *message;
}

// Small dictionaries place many metadata messages close together. Read ahead over small
// gaps, and issue nearby and scattered reads in bounded groups. Consume in footer order
// so dictionary deltas retain their order regardless of physical placement.
void read_message_group(datasource& source,
                        host_span<block_range const> blocks,
                        std::vector<batch_message>& messages,
                        fb::MessageHeader header,
                        fb::MetadataVersion version,
                        std::vector<std::unique_ptr<uint8_t[]>>& storage)
{
  struct metadata_read {
    size_t first;
    size_t last;
    size_t offset;
    size_t size;
    std::unique_ptr<uint8_t[]> bytes;
  };
  constexpr size_t read_ahead_gap   = 4096;
  constexpr size_t read_ahead_limit = 128 * 1024;
  constexpr size_t max_in_flight    = 16;
  size_t first                      = 0;
  std::vector<metadata_read> reads;
  auto budget = read_ahead_limit;
  while (first < blocks.size() && reads.size() < max_in_flight) {
    auto const range = blocks[first].metadata;
    auto end         = range.offset + range.bytes;
    auto last        = first + 1;
    for (; last < blocks.size(); ++last) {
      auto const next     = blocks[last].metadata;
      auto const next_end = next.offset + next.bytes;
      if (next.offset < end || next.offset - end > read_ahead_gap ||
          next_end - range.offset > budget) {
        break;
      }
      end = next_end;
    }
    auto const size = end - range.offset;
    // Check a large standalone message's prefix before allocating its declared extent.
    if (!reads.empty() && size > budget) { break; }
    if (size > read_ahead_limit) {
      auto const prefix   = read_exact(source, range.offset, 8);
      auto const extended = read_uint32(prefix->data()) == continuation;
      auto const length   = read_uint32(prefix->data() + (extended ? 4 : 0));
      CUDF_EXPECTS(length == size - (extended ? 8 : 4), "Invalid Arrow IPC message length");
    }
    reads.push_back(
      {first, last, range.offset, size, std::make_unique_for_overwrite<uint8_t[]>(size)});
    budget -= std::min(size, budget);
    first = last;
  }

  std::vector<std::future<size_t>> pending;
  pending.reserve(reads.size());
  cudf::detail::futures_wait_guard guard{pending};
  for (auto& read : reads) {
    pending.push_back(source.host_read_async(read.offset, read.size, read.bytes.get()));
  }
  for (size_t i = 0; i < reads.size(); ++i) {
    auto& read = reads[i];
    CUDF_EXPECTS(pending[i].get() == read.size, "Short read from Feather source");
    for (auto j = read.first; j < read.last; ++j) {
      auto const& block  = blocks[j];
      auto const message = host_span<uint8_t>{
        read.bytes.get() + (block.metadata.offset - read.offset), block.metadata.bytes};
      messages.push_back({&verify_message(message, block.body, header, version), block.body});
    }
    storage.push_back(std::move(read.bytes));
  }
}

buffer_range check_buffer(std::vector<buffer_range>& ranges,
                          fb::Buffer const& buffer,
                          buffer_range body,
                          std::size_t minimum)
{
  CUDF_EXPECTS(buffer.offset() >= 0 && buffer.length() >= 0, "Negative IPC buffer range");
  auto const start = static_cast<std::size_t>(buffer.offset());
  auto const bytes = static_cast<std::size_t>(buffer.length());
  CUDF_EXPECTS(start % 8 == 0 && start <= body.bytes && bytes <= body.bytes - start,
               "Arrow IPC buffer lies outside its record batch");
  CUDF_EXPECTS(bytes >= minimum, "Arrow IPC buffer is shorter than its declared array");
  // Validate overlap using the full declared extent, but do not stage unused padding.
  if (bytes != 0) { ranges.push_back({body.offset + start, bytes}); }
  return {body.offset + start, minimum};
}

std::optional<record_batch> read_batch(fb::RecordBatch const* input,
                                       buffer_range body,
                                       std::vector<data_type> const& types)
{
  CUDF_EXPECTS(input != nullptr, "Missing Arrow IPC RecordBatch");
  auto const rows = checked_rows(input->length());
  if (input->compression() != nullptr) { return std::nullopt; }
  auto const* nodes    = input->nodes();
  auto const* buffers  = input->buffers();
  auto const* variadic = input->variadicBufferCounts();
  CUDF_EXPECTS(nodes && buffers && nodes->size() == types.size() &&
                 buffers->size() == 2 * types.size() &&
                 (variadic == nullptr || variadic->size() == 0),
               "IPC batch layout does not match its fixed-width schema");
  record_batch result;
  result.arrays.reserve(types.size());
  std::vector<buffer_range> ranges;
  ranges.reserve(2 * types.size());
  for (flatbuffers::uoffset_t i = 0; i < nodes->size(); ++i) {
    auto const* node = nodes->Get(i);
    CUDF_EXPECTS(node->length() == rows && node->null_count() >= 0 && node->null_count() <= rows,
                 "Invalid Arrow FieldNode length or null count");
    auto const nulls   = static_cast<size_type>(node->null_count());
    auto const* bitmap = buffers->Get(2 * i);
    auto const validity =
      check_buffer(ranges, *bitmap, body, nulls || bitmap->length() ? mask_bytes(rows) : 0);
    auto const data =
      check_buffer(ranges, *buffers->Get(2 * i + 1), body, data_bytes(types[i], rows));
    result.arrays.push_back({rows, nulls, validity, data});
  }
  std::ranges::sort(ranges, {}, &buffer_range::offset);
  for (std::size_t i = 1; i < ranges.size(); ++i) {
    CUDF_EXPECTS(ranges[i - 1].offset + ranges[i - 1].bytes <= ranges[i].offset,
                 "Overlapping Arrow IPC buffers");
  }
  return result;
}

}  // namespace

batch_messages::batch_messages(datasource& source,
                               std::vector<block_range> blocks,
                               fb::MessageHeader header,
                               fb::MetadataVersion version)
  : _source{source}, _blocks{std::move(blocks)}, _header{header}, _version{version}
{
}

batch_message batch_messages::at(std::size_t index) const
{
  if (index < _first || index - _first >= _messages.size()) {
    CUDF_EXPECTS(index < size(), "Invalid Feather batch index");
    _messages.clear();
    _storage.clear();
    _first = index;
    read_message_group(_source,
                       host_span<block_range const>{_blocks}.subspan(index, size() - index),
                       _messages,
                       _header,
                       _version,
                       _storage);
  }
  return _messages[index - _first];
}

file_footer read_footer(datasource& source)
{
  CUDF_FUNC_RANGE();
  auto const file_size = source.size();
  CUDF_EXPECTS(file_size >= magic.size(), "Truncated Feather file signature");
  auto const signature = read_exact(source, 0, magic.size());
  CUDF_EXPECTS(std::memcmp(signature->data(), "FEA1", 4) != 0,
               "Feather V1 requires a V1 reader",
               unsupported_feather);
  CUDF_EXPECTS(has_magic(signature->data()), "Invalid Feather file signature");
  auto constexpr trailer_bytes = sizeof(std::uint32_t) + magic.size();
  CUDF_EXPECTS(file_size > file_header_size + trailer_bytes, "Truncated Feather IPC file");
  // Most footers fit in one bounded suffix read. Keep large footers on the exact-read path.
  constexpr auto suffix_bytes = std::size_t{16} << 10;
  constexpr auto alignment    = alignof(std::uint64_t);
  auto const suffix_offset    = (file_size - std::min(file_size, suffix_bytes)) & ~(alignment - 1);
  auto suffix                 = read_exact(source, suffix_offset, file_size - suffix_offset);
  auto const* trailer         = suffix->data() + suffix->size() - trailer_bytes;
  CUDF_EXPECTS(has_magic(trailer + sizeof(std::uint32_t)), "Missing Feather footer magic");
  auto const footer_size = read_uint32(trailer);
  CUDF_EXPECTS(footer_size > 0 && footer_size < FLATBUFFERS_MAX_BUFFER_SIZE &&
                 footer_size <= file_size - trailer_bytes - file_header_size,
               "Invalid Feather footer length");
  auto const footer_offset = file_size - trailer_bytes - footer_size;
  auto footer              = footer_offset >= suffix_offset && footer_offset % alignment == 0
                               ? file_footer{std::move(suffix), footer_offset, footer_offset - suffix_offset}
                               : file_footer{read_exact(source, footer_offset, footer_size), footer_offset, 0};
  // A host span may itself start at an unaligned address, regardless of file offset.
  if (reinterpret_cast<std::uintptr_t>(footer.data()) % alignment != 0) {
    auto const* begin = footer.data();
    footer.storage = datasource::buffer::create(std::vector<uint8_t>(begin, begin + footer_size));
    footer.storage_offset = 0;
  }
  flatbuffers::Verifier verifier(footer.data(), footer_size);
  CUDF_EXPECTS(fb::VerifyFooterBuffer(verifier), "Invalid Feather footer");
  auto const* schema = fb::GetFooter(footer.data())->schema();
  CUDF_EXPECTS(schema != nullptr && schema->fields() != nullptr, "Missing Feather schema");
  return footer;
}

batch_metadata read_batch_metadata(datasource& source, file_footer const& file)
{
  CUDF_FUNC_RANGE();
  auto const footer_offset = file.offset;
  auto const* footer       = fb::GetFooter(file.data());
  std::vector<buffer_range> blocks;
  auto collect = [&](auto const* entries) {
    std::vector<block_range> ranges;
    if (entries == nullptr) { return ranges; }
    ranges.reserve(entries->size());
    for (auto const* block : *entries) {
      auto const range = check_block(*block, footer_offset);
      blocks.push_back({range.metadata.offset, range.metadata.bytes + range.body.bytes});
      ranges.push_back(range);
    }
    return ranges;
  };
  auto dictionaries = collect(footer->dictionaries());
  auto records      = collect(footer->recordBatches());
  std::ranges::sort(blocks, {}, &buffer_range::offset);
  for (std::size_t i = 1; i < blocks.size(); ++i) {
    CUDF_EXPECTS(blocks[i - 1].offset + blocks[i - 1].bytes <= blocks[i].offset,
                 "Overlapping Feather IPC blocks");
  }

  return {{source, std::move(dictionaries), fb::MessageHeader_DictionaryBatch, footer->version()},
          {source, std::move(records), fb::MessageHeader_RecordBatch, footer->version()}};
}

std::optional<read_plan> make_fixed_width_plan(file_footer const& file,
                                               batch_metadata const& metadata,
                                               std::vector<std::string> const& columns)
{
  auto const* footer = fb::GetFooter(file.data());
  auto const* schema = footer->schema();
  if (footer->version() != fb::MetadataVersion_V5 ||
      schema->endianness() != fb::Endianness_Little || schema->fields()->size() == 0) {
    return std::nullopt;
  }

  std::vector<field> fields;
  std::vector<data_type> physical_types;
  std::unordered_map<std::string, std::optional<std::size_t>> field_indices;
  fields.reserve(schema->fields()->size());
  physical_types.reserve(schema->fields()->size());
  for (auto const* raw : *schema->fields()) {
    CUDF_EXPECTS(raw && raw->name(), "Missing Feather field name");
    auto const type = value_type(*raw);
    if (raw->dictionary() || !type || (raw->children() && raw->children()->size() != 0)) {
      return std::nullopt;
    }
    if (auto const* metadata = raw->custom_metadata(); metadata != nullptr) {
      for (auto const* pair : *metadata) {
        if (pair && pair->key() && pair->key()->string_view() == "ARROW:extension:name") {
          return std::nullopt;
        }
      }
    }
    auto name = raw->name()->str();
    if (!columns.empty()) {
      auto [it, inserted] = field_indices.emplace(name, fields.size());
      if (!inserted) { it->second.reset(); }
    }
    fields.push_back({std::move(name), *type, raw->nullable()});
    physical_types.push_back(*type);
  }

  read_plan plan;
  std::vector<std::size_t> selected;
  if (columns.empty()) {
    for (std::size_t i = 0; i < fields.size(); ++i) {
      selected.push_back(i);
    }
  } else {
    std::unordered_set<std::size_t> seen;
    for (auto const& name : columns) {
      auto const found = field_indices.find(name);
      if (found == field_indices.end()) { return std::nullopt; }
      CUDF_EXPECTS(found->second.has_value(), "Ambiguous Feather column name: " + name);
      if (!seen.insert(*found->second).second) { return std::nullopt; }
      selected.push_back(*found->second);
    }
  }
  for (auto const i : selected) {
    auto const& column = fields[i];
    plan.fields.push_back(column);
  }
  if (auto const* metadata = schema->custom_metadata(); metadata != nullptr) {
    for (auto const* pair : *metadata) {
      CUDF_EXPECTS(pair && pair->key(), "Invalid Arrow schema metadata");
      plan.user_metadata.emplace(pair->key()->str(), pair->value() ? pair->value()->str() : "");
    }
  }

  for (std::size_t index = 0; index < metadata.records.size(); ++index) {
    auto const [message, body] = metadata.records.at(index);
    auto const* record         = message->header_as_RecordBatch();
    auto const batch           = read_batch(record, body, physical_types);
    if (!batch) { return std::nullopt; }
    plan.rows = checked_rows(static_cast<std::int64_t>(plan.rows) + record->length());
    record_batch selected_batch;
    selected_batch.arrays.reserve(selected.size());
    for (auto const i : selected) {
      CUDF_EXPECTS(fields[i].nullable || batch->arrays[i].null_count == 0,
                   "Non-nullable Feather field contains nulls");
      selected_batch.arrays.push_back(batch->arrays[i]);
    }
    plan.batches.push_back(std::move(selected_batch));
  }
  return plan;
}

}  // namespace cudf::io::feather::detail
