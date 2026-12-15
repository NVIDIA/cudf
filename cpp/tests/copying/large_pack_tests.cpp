/*
 * SPDX-FileCopyrightText: Copyright (c) 2021-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <tests/copying/pack_test_utils.hpp>

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/iterator_utilities.hpp>

#include <cudf/column/column_factories.hpp>
#include <cudf/contiguous_split.hpp>
#include <cudf/copying.hpp>
#include <cudf/detail/iterator.cuh>
#include <cudf/scalar/scalar.hpp>
#include <cudf/utilities/error.hpp>

#include <rmm/mr/statistics_resource_adaptor.hpp>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace cx = cudf::experimental;

using cudf::test::pack_test::all_codecs;
using cudf::test::pack_test::as_span;
using cudf::test::pack_test::destination_kind;
using cudf::test::pack_test::expect_materializes_to;
using cudf::test::pack_test::make_options;
using cudf::test::pack_test::pack_to;
using cudf::test::pack_test::pack_to_device;
using cudf::test::pack_test::read_region_entries;
using cudf::test::pack_test::without_current_resource;

struct ExperimentalPackUnpackTest : public cudf::test::BaseFixture {};

TEST_F(ExperimentalPackUnpackTest, PreparedPackInto)
{
  std::vector<int32_t> values(64 * 1024, 7);
  cudf::test::fixed_width_column_wrapper<int32_t> numbers(
    values.begin(), values.end(), cudf::test::iterators::null_at(3));
  auto const input = cudf::table_view{{numbers}};

  for (auto const compression : all_codecs) {
    SCOPED_TRACE(static_cast<int>(compression));
    auto const plan = cx::prepare_pack(input, make_options(compression));
    EXPECT_EQ(plan.sizes().uncompressed_payload_bytes, cudf::packed_size(input));

    // A plan may be reused while the input remains alive and unchanged.
    for (int execution = 0; execution < 2; ++execution) {
      auto const packed = pack_to_device(plan);
      EXPECT_EQ(packed.result.metadata.size(), plan.sizes().metadata_bytes);
      if (compression == cx::pack_compression::none) {
        EXPECT_EQ(packed.result.payload_bytes, plan.sizes().payload_bytes);
        CUDF_TEST_EXPECT_TABLES_EQUAL(input, cx::unpack_view(packed.view()));
      } else {
        EXPECT_LT(packed.result.payload_bytes, plan.sizes().uncompressed_payload_bytes);
        EXPECT_THROW(cx::unpack_view(packed.view()), std::invalid_argument);
      }
      expect_materializes_to(input, packed.view());
    }
  }
}

TEST_F(ExperimentalPackUnpackTest, PackIntoHostBufferLargerThanStaging)
{
  constexpr cudf::size_type num_rows = 256 * 1024;
  auto const values =
    cudf::detail::make_counting_transform_iterator(0, [](int64_t i) { return i; });
  cudf::test::fixed_width_column_wrapper<int64_t> numbers(
    values, values + num_rows, cudf::test::iterators::null_at(7));
  auto const input = cudf::table_view{{numbers}};

  // The smallest staging buffer forces the 2 MiB data buffer through several staging windows.
  auto options                 = make_options(cx::pack_compression::none);
  options.staging_buffer_bytes = 1024 * 1024 - 1;
  EXPECT_THROW(cx::prepare_pack(input, options), std::invalid_argument);
  options.staging_buffer_bytes = 1024 * 1024;
  for (auto const compression : all_codecs) {
    options.compression = compression;
    auto const plan     = cx::prepare_pack(input, options);
    for (auto const kind : {destination_kind::pinned, destination_kind::pageable}) {
      SCOPED_TRACE(static_cast<int>(compression));
      SCOPED_TRACE(static_cast<int>(kind));
      expect_materializes_to(input, pack_to(plan, kind).view());
    }
  }

  // A builder whose regions all end up uncompressed stages output through copy windows.
  options.compression = cx::pack_compression::automatic;
  auto builder        = cx::make_pack_plan_builder(input, options);
  for (auto& region : builder.regions()) {
    region.codec = cx::pack_compression::none;
  }
  auto const built = std::move(builder).build();
  for (auto const kind : {destination_kind::pinned, destination_kind::pageable}) {
    SCOPED_TRACE(static_cast<int>(kind));
    expect_materializes_to(input, pack_to(built, kind).view());
  }
}

TEST_F(ExperimentalPackUnpackTest, CompressMisalignedSlices)
{
  constexpr cudf::size_type rows = 64 * 1024;
  auto const values =
    cudf::detail::make_counting_transform_iterator(0, [](auto i) { return i % 7; });
  cudf::test::fixed_width_column_wrapper<int8_t> bytes(values, values + rows);
  cudf::test::fixed_width_column_wrapper<int16_t> shorts(values, values + rows);
  cudf::test::fixed_width_column_wrapper<int32_t> ints(values, values + rows);
  auto const table = cudf::table_view{{bytes, shorts, ints}};
  // Odd offsets leave the sliced data unaligned for every codec.
  auto const input = cudf::slice(table, {3, rows - 1}).front();

  for (auto const compression : {cx::pack_compression::automatic,
                                 cx::pack_compression::cascaded,
                                 cx::pack_compression::cascaded_symmetric,
                                 cx::pack_compression::zstd,
                                 cx::pack_compression::snappy}) {
    SCOPED_TRACE(static_cast<int>(compression));
    auto const plan = cx::prepare_pack(input, make_options(compression));
    expect_materializes_to(input, pack_to_device(plan).view());
  }
}

TEST_F(ExperimentalPackUnpackTest, StagingIsBoundedByStagingBudget)
{
  constexpr cudf::size_type rows = 1024 * 1024;
  auto const values =
    cudf::detail::make_counting_transform_iterator(0, [](auto i) { return i % 1000; });
  cudf::test::fixed_width_column_wrapper<int32_t> numbers(
    values, values + rows, cudf::test::iterators::null_at(5));
  cudf::test::fixed_width_column_wrapper<int64_t> wide(values, values + rows);
  // From row 1, the INT32 data starts 4 bytes past an 8-byte boundary and the validity bits need a
  // shift, so both regions are staged, over several windows.
  auto const input = cudf::slice(cudf::table_view{{numbers, wide}}, {1, rows}).front();

  // A small budget spreads the blocks over several windows; the default fits them in one.
  for (auto const staging_buffer_bytes :
       {std::size_t{1024 * 1024}, cx::pack_options{}.staging_buffer_bytes}) {
    for (auto const compression : {cx::pack_compression::none,
                                   cx::pack_compression::automatic,
                                   cx::pack_compression::cascaded,
                                   cx::pack_compression::zstd,
                                   cx::pack_compression::snappy}) {
      SCOPED_TRACE(std::to_string(staging_buffer_bytes) + " " +
                   std::to_string(static_cast<int>(compression)));
      auto options                 = make_options(compression);
      options.staging_buffer_bytes = staging_buffer_bytes;
      cudf::test::memory_resource_test_harness harness;
      auto const plan = without_current_resource(harness, [&](cudf::memory_resources mr) {
        return cx::prepare_pack(input, options, cudf::get_default_stream(), mr);
      });
      EXPECT_LE(harness.output_mr().get_bytes_counter().value, options.staging_buffer_bytes);
      for (auto const kind :
           {destination_kind::device, destination_kind::pinned, destination_kind::pageable}) {
        cudf::test::memory_resource_test_harness pack_harness;
        auto const packed = pack_to(plan, kind, &pack_harness);
        EXPECT_LE(pack_harness.temporary_mr().get_bytes_counter().peak, plan.sizes().scratch_bytes);
        cudf::test::memory_resource_test_harness materialize_harness;
        expect_materializes_to(input, packed.view(), &materialize_harness);
        EXPECT_LE(materialize_harness.temporary_mr().get_bytes_counter().peak,
                  cx::materialize_scratch_bytes(packed.view()));
        // A column selection stages only the bytes of the selected columns.
        std::vector<cudf::size_type> const selection{1};
        cudf::test::memory_resource_test_harness subset_harness;
        std::ignore = without_current_resource(subset_harness, [&](cudf::memory_resources mr) {
          return cx::materialize(packed.view(), selection, cudf::get_default_stream(), mr);
        });
        EXPECT_LE(subset_harness.temporary_mr().get_bytes_counter().peak,
                  cx::materialize_scratch_bytes(packed.view(), selection));
      }
    }
  }

  // Raw blocks are compacted straight from their source, so 64 MiB of uncompressed characters
  // take no staging space with a device destination.
  auto const words = cudf::make_column_from_scalar(
    cudf::string_scalar(std::string(64 * 1024, 'a')), 1024, cudf::get_default_stream());
  auto const strings           = cudf::table_view{{*words}};
  auto options                 = make_options(cx::pack_compression::automatic);
  options.staging_buffer_bytes = 8 * 1024 * 1024;
  auto const plan              = cx::prepare_pack(strings, options);
  rmm::device_buffer destination(plan.sizes().payload_bytes, cudf::get_default_stream());
  rmm::mr::statistics_resource_adaptor temp_mr(cudf::get_current_device_resource_ref());
  auto const result =
    cx::pack_into(plan, as_span(destination), {cudf::get_current_device_resource_ref(), temp_mr});
  EXPECT_LT(temp_mr.get_bytes_counter().peak, 1024 * 1024);
  expect_materializes_to(
    strings,
    {result.metadata, {static_cast<uint8_t const*>(destination.data()), result.payload_bytes}});
}

TEST_F(ExperimentalPackUnpackTest, PerRegionCompression)
{
  std::vector<int32_t> values(4096, 17);
  std::vector<bool> validity(4096, true);
  validity[3] = false;
  std::vector<std::string> words(4096, "per-region-selection");
  cudf::test::fixed_width_column_wrapper<int32_t> numbers(
    values.begin(), values.end(), validity.begin());
  cudf::test::strings_column_wrapper strings(words.begin(), words.end());
  auto const input  = cudf::table_view{{numbers, strings}};
  auto const packed = cudf::pack(input);

  for (auto const from_packed : {false, true}) {
    SCOPED_TRACE(from_packed);
    auto const options = make_options(cx::pack_compression::automatic);
    auto builder       = from_packed ? cx::make_pack_plan_builder(packed, options)
                                     : cx::make_pack_plan_builder(input, options);
    for (auto& region : builder.regions()) {
      switch (region.info().kind) {
        case cx::pack_region_kind::validity: region.codec = cx::pack_compression::none; break;
        case cx::pack_region_kind::offsets: region.codec = cx::pack_compression::cascaded; break;
        case cx::pack_region_kind::string_characters:
          region.codec = cx::pack_compression::zstd;
          break;
        case cx::pack_region_kind::data: region.codec = cx::pack_compression::snappy; break;
      }
    }
    auto const result  = pack_to_device(std::move(builder).build());
    auto const entries = read_region_entries(result.result.metadata);
    ASSERT_EQ(entries.size(), 4);
    for (auto const compression : all_codecs) {
      EXPECT_EQ(std::count_if(entries.begin(),
                              entries.end(),
                              [&](auto const& entry) {
                                return static_cast<cx::pack_compression>(entry.compression) ==
                                       compression;
                              }),
                1)
        << static_cast<int>(compression);
    }
    expect_materializes_to(input, result.view());
  }
}

TEST_F(ExperimentalPackUnpackTest, CompressedInputValidation)
{
  std::vector<int32_t> values(32 * 1024, 23);
  cudf::test::fixed_width_column_wrapper<int32_t> numbers(values.begin(), values.end());
  auto const input = cudf::table_view{{numbers}};

  auto const plan   = cx::prepare_pack(input, make_options(cx::pack_compression::zstd));
  auto const packed = pack_to_device(plan);

  ASSERT_GT(packed.result.payload_bytes, 1);
  auto truncated    = packed.view();
  truncated.payload = truncated.payload.first(truncated.payload.size() - 1);
  EXPECT_THROW(cx::materialize(truncated), cudf::logic_error);

  // Shrink the only region to its first 64 KiB block, half of what the column needs. The 32-byte
  // header is followed by the region entry, whose data size and block count are its third and
  // sixth fields.
  auto short_metadata = packed.result.metadata;
  auto const shrink   = [&](std::size_t field_offset, uint64_t value) {
    std::memcpy(short_metadata.data() + 32 + field_offset, &value, sizeof(value));
  };
  shrink(2 * sizeof(uint64_t), 64 * 1024);
  shrink(5 * sizeof(uint64_t), 1);
  EXPECT_THROW(cx::materialize({short_metadata, packed.view().payload}), cudf::logic_error);

  // A block size that is not a whole number of values, with the block count it implies. The block
  // size is the fourth field.
  auto odd_block_metadata        = packed.result.metadata;
  uint64_t const odd_block_bytes = 64 * 1024 + 1;
  std::memcpy(odd_block_metadata.data() + 32 + 3 * sizeof(uint64_t),
              &odd_block_bytes,
              sizeof(odd_block_bytes));
  EXPECT_THROW(cx::materialize({odd_block_metadata, packed.view().payload}), cudf::logic_error);

  // Shift the first block by one byte. The block offsets follow the 64-byte region entry.
  auto shifted_metadata         = packed.result.metadata;
  auto const first_offset_field = 32 + 64;
  uint64_t first_offset         = 0;
  std::memcpy(&first_offset, shifted_metadata.data() + first_offset_field, sizeof(first_offset));
  ++first_offset;
  std::memcpy(shifted_metadata.data() + first_offset_field, &first_offset, sizeof(first_offset));
  EXPECT_THROW(cx::materialize({shifted_metadata, packed.view().payload}), cudf::logic_error);

  // The same payload behind a 4-byte header, as a transport layer might frame it.
  auto const stream = cudf::get_default_stream();
  rmm::device_buffer framed(packed.result.payload_bytes + 4, stream);
  auto* const payload = static_cast<uint8_t*>(framed.data()) + 4;
  CUDF_CUDA_TRY(cudaMemcpyAsync(
    payload, packed.data, packed.result.payload_bytes, cudaMemcpyDefault, stream.get()));
  EXPECT_THROW(cx::materialize({packed.result.metadata, {payload, packed.result.payload_bytes}}),
               std::invalid_argument);

  // A pageable payload is staged at aligned offsets, so it may be framed anywhere.
  std::vector<uint8_t> host_framed(packed.result.payload_bytes + 64 + 16);
  auto const base          = reinterpret_cast<std::uintptr_t>(host_framed.data());
  auto* const host_payload = reinterpret_cast<uint8_t*>((base + 63) / 64 * 64 + 16);
  CUDF_CUDA_TRY(cudaMemcpyAsync(
    host_payload, packed.data, packed.result.payload_bytes, cudaMemcpyDefault, stream.get()));
  stream.sync();
  auto const unaligned =
    cx::packed_data_view{packed.result.metadata, {host_payload, packed.result.payload_bytes}};
  expect_materializes_to(input, unaligned);
  CUDF_TEST_EXPECT_TABLES_EQUAL(
    input, cx::materialize(unaligned, std::vector<cudf::size_type>{0})->view());
}
