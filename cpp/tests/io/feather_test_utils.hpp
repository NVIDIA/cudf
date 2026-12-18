/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "io/arrow_ipc/File_generated.h"
#include "io/arrow_ipc/Message_generated.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace cudf::test::feather {
namespace ipc = cudf::io::arrow_ipc::flatbuf;

inline void append_uint32(std::vector<uint8_t>& output, uint32_t value)
{
  for (int shift = 0; shift < 32; shift += 8) {
    output.push_back(static_cast<uint8_t>(value >> shift));
  }
}

struct record_batch {
  int64_t rows;
  std::vector<ipc::FieldNode> nodes;
  std::vector<ipc::Buffer> buffers;
  std::vector<uint8_t> body;
};

template <typename SchemaBuilder>
std::vector<uint8_t> make_file(SchemaBuilder build_schema,
                               std::span<record_batch const> batches,
                               bool legacy_prefix = false)
{
  constexpr std::array<uint8_t, 6> magic{'A', 'R', 'R', 'O', 'W', '1'};
  std::vector<uint8_t> output(magic.begin(), magic.end());
  output.resize(8, 0);

  auto append_message = [&](flatbuffers::FlatBufferBuilder const& builder) {
    auto const padded_size = (builder.GetSize() + 7) & ~size_t{7};
    if (!legacy_prefix) { append_uint32(output, 0xffffffff); }
    append_uint32(output, padded_size + (legacy_prefix ? 4 : 0));
    output.insert(
      output.end(), builder.GetBufferPointer(), builder.GetBufferPointer() + builder.GetSize());
    output.resize(output.size() + padded_size - builder.GetSize() + (legacy_prefix ? 4 : 0), 0);
    return padded_size + 8;
  };

  flatbuffers::FlatBufferBuilder builder;
  auto const schema = build_schema(builder);
  ipc::FinishMessageBuffer(
    builder,
    ipc::CreateMessage(
      builder, ipc::MetadataVersion_V5, ipc::MessageHeader_Schema, schema.Union()));
  append_message(builder);
  std::vector<ipc::Block> blocks;
  for (auto const& batch : batches) {
    auto const offset = output.size();
    builder.Clear();
    auto const buffer_vector = builder.CreateVectorOfStructs(batch.buffers);
    auto const node_vector   = builder.CreateVectorOfStructs(batch.nodes);
    auto const record = ipc::CreateRecordBatch(builder, batch.rows, node_vector, buffer_vector);
    ipc::FinishMessageBuffer(builder,
                             ipc::CreateMessage(builder,
                                                ipc::MetadataVersion_V5,
                                                ipc::MessageHeader_RecordBatch,
                                                record.Union(),
                                                batch.body.size()));
    auto const record_bytes = append_message(builder);
    output.insert(output.end(), batch.body.begin(), batch.body.end());
    blocks.emplace_back(offset, record_bytes, batch.body.size());
  }
  builder.Clear();
  auto const footer_schema = build_schema(builder);
  auto const records       = builder.CreateVectorOfStructs(blocks);
  ipc::FinishFooterBuffer(
    builder, ipc::CreateFooter(builder, ipc::MetadataVersion_V5, footer_schema, 0, records));
  output.insert(
    output.end(), builder.GetBufferPointer(), builder.GetBufferPointer() + builder.GetSize());
  append_uint32(output, builder.GetSize());
  output.insert(output.end(), magic.begin(), magic.end());
  return output;
}

// Start the final batch partway through a validity word.
inline std::vector<uint8_t> make_boolean_file(int64_t total_rows = 40, bool legacy_prefix = false)
{
  auto const schema = [](flatbuffers::FlatBufferBuilder& builder) {
    auto const boolean = ipc::CreateBool(builder);
    std::array const fields{
      ipc::CreateField(builder, builder.CreateString("a"), true, ipc::Type_Bool, boolean.Union()),
      ipc::CreateField(builder, builder.CreateString("b"), false, ipc::Type_Bool, boolean.Union())};
    return ipc::CreateSchema(
      builder, ipc::Endianness_Little, builder.CreateVector(fields.data(), fields.size()));
  };
  auto const make_batch = [](int64_t rows) {
    auto const bytes  = (rows + 7) / 8;
    auto const stride = (bytes + 7) & ~int64_t{7};
    record_batch batch{rows,
                       {{rows, rows == 0 ? 0 : 1}, {rows, 0}},
                       {{0, bytes}, {stride, bytes}, {2 * stride, 0}, {2 * stride, bytes}},
                       {}};
    if (rows != 0) {
      // Column a alternates true/false with a null at local row 1. Column b is all true.
      batch.body.resize(3 * stride, 0xff);
      batch.body[0] = 0xfd;
      std::fill_n(batch.body.begin() + stride, bytes, 0x55);
    }
    return batch;
  };
  std::array const batches{make_batch(0), make_batch(19), make_batch(total_rows - 19)};
  return make_file(schema, batches, legacy_prefix);
}

}  // namespace cudf::test::feather
