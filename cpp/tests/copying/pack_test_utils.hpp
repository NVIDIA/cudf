/*
 * SPDX-FileCopyrightText: Copyright (c) 2021-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cudf_test/memory_resource_utilities.hpp>
#include <cudf_test/table_utilities.hpp>

#include <cudf/contiguous_split.hpp>
#include <cudf/detail/utilities/host_vector.hpp>
#include <cudf/detail/utilities/vector_factories.hpp>
#include <cudf/utilities/default_stream.hpp>

#include <rmm/device_buffer.hpp>

#include <array>
#include <cstdint>
#include <cstring>
#include <span>
#include <vector>

namespace cudf::test::pack_test {

namespace cx = cudf::experimental;

// Must match `compression_metadata_entry` in cpp/src/copying/contiguous_split.cu.
struct compressed_region_entry {
  uint64_t uncompressed_offset;
  uint64_t uncompressed_bytes;
  uint64_t data_bytes;
  uint64_t block_bytes;
  uint64_t block_begin;
  uint64_t num_blocks;
  int32_t type;
  uint32_t is_validity;
  int32_t compression;
  uint32_t reserved;
};

// The entries follow a 32-byte header whose second field is the region count.
inline std::vector<compressed_region_entry> read_region_entries(
  std::vector<uint8_t> const& metadata)
{
  uint32_t num_regions = 0;
  std::memcpy(&num_regions, metadata.data() + sizeof(int32_t), sizeof(num_regions));
  std::vector<compressed_region_entry> entries(num_regions);
  std::memcpy(entries.data(), metadata.data() + 32, num_regions * sizeof(compressed_region_entry));
  return entries;
}

inline constexpr std::array all_codecs{cx::pack_compression::none,
                                       cx::pack_compression::cascaded,
                                       cx::pack_compression::zstd,
                                       cx::pack_compression::snappy};

inline cx::pack_options make_options(cx::pack_compression compression)
{
  cx::pack_options options;
  options.compression = compression;
  return options;
}

enum class destination_kind { device, pinned, pageable };

inline std::span<uint8_t> as_span(rmm::device_buffer& buffer)
{
  return {static_cast<uint8_t*>(buffer.data()), buffer.size()};
}

struct packed_output {
  rmm::device_buffer buffer;
  cudf::detail::host_vector<uint8_t> pinned;
  std::vector<uint8_t> pageable;
  cx::pack_result result;
  uint8_t const* data;

  [[nodiscard]] cx::packed_data_view view() const
  {
    return {result.metadata, {data, result.payload_bytes}};
  }
};

/// Runs `work` while the current device resource throws, so it may only allocate from the harness
/// resources it is given.
template <typename Work>
auto without_current_resource(cudf::test::memory_resource_test_harness& harness, Work&& work)
{
  auto const scope = harness.fail_on_current_device_resource_use();
  auto result      = work(harness.resources());
  harness.synchronize(cudf::get_default_stream());
  return result;
}

inline packed_output pack_to(cx::pack_plan const& plan,
                             destination_kind kind,
                             cudf::test::memory_resource_test_harness* harness = nullptr)
{
  auto const stream = cudf::get_default_stream();
  auto const bytes  = plan.sizes().payload_bytes;
  auto const align  = plan.sizes().payload_alignment;
  packed_output output{rmm::device_buffer(kind == destination_kind::device ? bytes : 0, stream),
                       cudf::detail::make_pinned_vector_async<uint8_t>(
                         kind == destination_kind::pinned ? bytes : 0, stream),
                       std::vector<uint8_t>(kind == destination_kind::pageable ? bytes + align : 0),
                       {},
                       nullptr};
  std::span<uint8_t> destination;
  switch (kind) {
    case destination_kind::device: destination = as_span(output.buffer); break;
    case destination_kind::pinned:
      destination = {output.pinned.data(), output.pinned.size()};
      break;
    case destination_kind::pageable: {
      auto const base = reinterpret_cast<std::uintptr_t>(output.pageable.data());
      destination     = {reinterpret_cast<uint8_t*>((base + align - 1) / align * align), bytes};
      break;
    }
  }
  output.result =
    harness != nullptr
      ? without_current_resource(
          *harness, [&](cudf::memory_resources mr) { return cx::pack_into(plan, destination, mr); })
      : cx::pack_into(plan, destination);
  output.data = destination.data();
  stream.sync();
  return output;
}

inline packed_output pack_to_device(cx::pack_plan const& plan)
{
  return pack_to(plan, destination_kind::device);
}

inline void expect_materializes_to(cudf::table_view const& expected,
                                   cx::packed_data_view packed,
                                   cudf::test::memory_resource_test_harness* harness = nullptr)
{
  auto const materialized =
    harness != nullptr
      ? without_current_resource(*harness,
                                 [&](cudf::memory_resources mr) {
                                   return cx::materialize(packed, cudf::get_default_stream(), mr);
                                 })
      : cx::materialize(packed);
  EXPECT_EQ(materialized->num_rows(), expected.num_rows());
  CUDF_TEST_EXPECT_TABLES_EQUAL(expected, materialized->view());
}

}  // namespace cudf::test::pack_test
