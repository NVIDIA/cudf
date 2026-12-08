/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/table_utilities.hpp>

#include <cudf/column/column_factories.hpp>
#include <cudf/contiguous_split.hpp>
#include <cudf/copying.hpp>
#include <cudf/detail/fused_for.hpp>
#include <cudf/detail/utilities/integer_utils.hpp>
#include <cudf/dictionary/encode.hpp>
#include <cudf/filling.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/table/table.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <rmm/cuda_stream.hpp>
#include <rmm/mr/callback_memory_resource.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <climits>
#include <cstdint>
#include <iterator>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <type_traits>
#include <vector>

namespace {

constexpr std::size_t expected_wire_alignment      = 16;
constexpr std::size_t largest_supported_tile_bytes = 32 * 1024;
constexpr std::size_t too_small_tile_bytes         = 512;
constexpr std::size_t non_power_of_two_tile_bytes  = 1536;
constexpr std::size_t too_large_tile_bytes         = 64 * 1024;

}  // namespace

struct FusedForSplitTest : public cudf::test::BaseFixture {};

std::vector<cudf::detail::fused_for_segment> copy_descriptors_to_host(
  cudf::detail::fused_for_packed_columns const& input, cuda::stream_ref stream)
{
  std::vector<cudf::detail::fused_for_segment> result(input.segment_count);
  if (result.empty()) { return result; }

  CUDF_CUDA_TRY(cudaMemcpyAsync(result.data(),
                                input.wire_data->data(),
                                result.size() * sizeof(result.front()),
                                cudaMemcpyDefault,
                                stream.get()));
  CUDF_CUDA_TRY(cudaStreamSynchronize(stream.get()));
  return result;
}

/**
 * @brief Expects two byte sequences to be equal, reporting the first differing byte instead of
 * printing both.
 */
void expect_same_bytes(std::vector<std::uint8_t> const& actual,
                       std::vector<std::uint8_t> const& expected)
{
  ASSERT_EQ(actual.size(), expected.size());
  auto const [mismatch, unused] = std::mismatch(actual.begin(), actual.end(), expected.begin());
  EXPECT_EQ(mismatch, actual.end())
    << "first differing byte " << std::distance(actual.begin(), mismatch);
}

/**
 * @brief The host copy of a fused FOR payload: its metadata, counts, and wire bytes.
 */
struct payload_bytes {
  std::vector<std::uint8_t> metadata;
  std::size_t segment_count;
  std::size_t logical_data_size;
  std::vector<std::uint8_t> wire;
};

payload_bytes bytes_of(cudf::detail::fused_for_packed_columns const& payload,
                       cuda::stream_ref stream)
{
  std::vector<std::uint8_t> wire(payload.wire_data->size());
  if (!wire.empty()) {
    CUDF_CUDA_TRY(cudaMemcpyAsync(
      wire.data(), payload.wire_data->data(), wire.size(), cudaMemcpyDefault, stream.get()));
    CUDF_CUDA_TRY(cudaStreamSynchronize(stream.get()));
  }
  return payload_bytes{
    *payload.metadata, payload.segment_count, payload.logical_data_size, std::move(wire)};
}

/**
 * @brief Expects two payloads to hold the same bytes. Segments are placed in tile order, so equal
 * payloads are equal byte for byte.
 */
void expect_same_payload(payload_bytes const& actual, payload_bytes const& expected)
{
  EXPECT_EQ(actual.segment_count, expected.segment_count);
  EXPECT_EQ(actual.logical_data_size, expected.logical_data_size);
  expect_same_bytes(actual.metadata, expected.metadata);
  expect_same_bytes(actual.wire, expected.wire);
}

void expect_packed_equivalent(cudf::packed_columns const& expected,
                              cudf::packed_columns const& actual,
                              cuda::stream_ref stream)
{
  ASSERT_NE(expected.metadata, nullptr);
  ASSERT_NE(actual.metadata, nullptr);
  ASSERT_NE(expected.gpu_data, nullptr);
  ASSERT_NE(actual.gpu_data, nullptr);
  EXPECT_EQ(*expected.metadata, *actual.metadata);
  EXPECT_EQ(expected.gpu_data->size(), actual.gpu_data->size());
  auto const expected_table = cudf::unpack(expected);
  auto const actual_table   = cudf::unpack(actual);
  CUDF_TEST_EXPECT_TABLES_EQUAL(expected_table, actual_table, stream);
}

void expect_fused_for_round_trip(cudf::table_view const& input,
                                 std::vector<cudf::size_type> const& splits)
{
  auto const stream = cudf::get_default_stream();
  auto const mr     = cudf::get_current_device_resource_ref();
  auto expected =
    cudf::contiguous_split(input, std::span<cudf::size_type const>{splits}, stream, mr);
  auto packed = cudf::detail::contiguous_split_fused_for(input, splits, stream, mr);

  ASSERT_EQ(expected.size(), packed.size());
  for (std::size_t i = 0; i < packed.size(); ++i) {
    auto decoded = cudf::detail::decode_fused_for(std::move(packed[i]), stream, mr);
    expect_packed_equivalent(expected[i].data, decoded, stream);
  }
}

TEST_F(FusedForSplitTest, UsesAllByteAlignedWidthsAndPreservesRawColumns)
{
  constexpr cudf::size_type rows = 10'000;
  std::vector<std::int16_t> one_byte(rows);
  std::vector<std::int16_t> int16_raw(rows);
  std::vector<std::int32_t> two_bytes(rows);
  std::vector<std::int64_t> four_bytes(rows);
  std::vector<std::int64_t> eight_bytes(rows);
  std::vector<float> floating(rows);
  std::vector<std::string> strings(rows);
  std::vector<bool> valid(rows);

  for (cudf::size_type i = 0; i < rows; ++i) {
    one_byte[i]    = i % 2 == 0 ? -100 : 100;
    int16_raw[i]   = i % 2 == 0 ? -30'000 : 30'000;
    two_bytes[i]   = i % 2 == 0 ? -30'000 : 30'000;
    four_bytes[i]  = i % 2 == 0 ? -1'000'000'000LL : 1'000'000'000LL;
    eight_bytes[i] = i % 2 == 0 ? std::numeric_limits<std::int64_t>::lowest()
                                : std::numeric_limits<std::int64_t>::max();
    floating[i]    = static_cast<float>(i) * 0.25F;
    strings[i]     = i % 2 == 0 ? "alpha" : "beta-value";
    valid[i]       = i % 7 != 0;
  }

  cudf::test::fixed_width_column_wrapper<std::int16_t> byte_col(one_byte.begin(), one_byte.end());
  cudf::test::fixed_width_column_wrapper<std::int16_t> int16_raw_col(int16_raw.begin(),
                                                                     int16_raw.end());
  cudf::test::fixed_width_column_wrapper<std::int32_t> short_col(two_bytes.begin(),
                                                                 two_bytes.end());
  cudf::test::fixed_width_column_wrapper<std::int64_t> word_col(four_bytes.begin(),
                                                                four_bytes.end());
  cudf::test::fixed_width_column_wrapper<std::int64_t> raw_col(
    eight_bytes.begin(), eight_bytes.end(), valid.begin());
  cudf::test::fixed_width_column_wrapper<float> float_col(floating.begin(), floating.end());
  cudf::test::strings_column_wrapper string_col(strings.begin(), strings.end());
  cudf::table_view input{
    {byte_col, int16_raw_col, short_col, word_col, raw_col, float_col, string_col}};

  auto const stream = cudf::get_default_stream();
  auto const mr     = cudf::get_current_device_resource_ref();
  auto packed       = cudf::detail::pack_fused_for(input, stream, mr);
  auto descriptors  = copy_descriptors_to_host(packed, stream);

  auto has_width = [&descriptors](std::uint8_t logical, std::uint8_t wire) {
    return std::any_of(descriptors.begin(), descriptors.end(), [=](auto const& segment) {
      return segment.logical_width == logical && segment.wire_width == wire;
    });
  };
  EXPECT_TRUE(has_width(sizeof(std::int16_t), sizeof(std::uint8_t)));
  EXPECT_TRUE(has_width(sizeof(std::int32_t), sizeof(std::uint16_t)));
  EXPECT_TRUE(has_width(sizeof(std::int64_t), sizeof(std::uint32_t)));
  EXPECT_TRUE(has_width(sizeof(std::int16_t), sizeof(std::int16_t)));
  EXPECT_TRUE(has_width(sizeof(std::int64_t), sizeof(std::int64_t)));
  EXPECT_LT(packed.wire_data->size(), packed.logical_data_size);

  auto expected = cudf::pack(input, stream, mr);
  auto decoded  = cudf::detail::decode_fused_for(std::move(packed), stream, mr);
  expect_packed_equivalent(expected, decoded, stream);
}

TEST_F(FusedForSplitTest, BitpackedNonByteWidthsRoundTrip)
{
  constexpr cudf::size_type rows = 10'000;
  std::vector<std::int16_t> five_bit(rows);
  std::vector<std::int32_t> seventeen_bit(rows);
  std::vector<std::int64_t> forty_bit(rows);
  std::vector<std::int64_t> constants(rows, -8'000'000'000'000LL);
  std::vector<std::int64_t> raw(rows);
  for (cudf::size_type i = 0; i < rows; ++i) {
    five_bit[i]      = i % 2 == 0 ? -10 : 21;
    seventeen_bit[i] = i % 2 == 0 ? -50'000 : 50'000;
    forty_bit[i]     = i % 2 == 0 ? -2'000'000'000'000LL : -900'488'372'225LL;
    raw[i]           = i % 2 == 0 ? std::numeric_limits<std::int64_t>::lowest()
                                  : std::numeric_limits<std::int64_t>::max();
  }

  cudf::test::fixed_width_column_wrapper<std::int16_t> five_bit_col(five_bit.begin(),
                                                                    five_bit.end());
  cudf::test::fixed_width_column_wrapper<std::int32_t> seventeen_bit_col(seventeen_bit.begin(),
                                                                         seventeen_bit.end());
  cudf::test::fixed_width_column_wrapper<std::int64_t> forty_bit_col(forty_bit.begin(),
                                                                     forty_bit.end());
  cudf::test::fixed_width_column_wrapper<std::int64_t> constant_col(constants.begin(),
                                                                    constants.end());
  cudf::test::fixed_width_column_wrapper<std::int64_t> raw_col(raw.begin(), raw.end());
  cudf::table_view input{{five_bit_col, seventeen_bit_col, forty_bit_col, constant_col, raw_col}};

  auto const stream = cudf::get_default_stream();
  auto const mr     = cudf::get_current_device_resource_ref();
  auto packed       = cudf::detail::pack_fused_for(
    input,
    stream,
    mr,
    cudf::detail::fused_for_options{largest_supported_tile_bytes,
                                    cudf::detail::fused_for_layout::bitpacked});
  auto descriptors = copy_descriptors_to_host(packed, stream);

  auto has_bits = [&descriptors](std::uint8_t logical_width, std::uint8_t bits) {
    return std::any_of(descriptors.begin(), descriptors.end(), [=](auto const& segment) {
      return segment.is_bitpacked() && segment.logical_width == logical_width &&
             segment.wire_width == bits;
    });
  };
  constexpr std::uint8_t five_bit_width      = 5;
  constexpr std::uint8_t seventeen_bit_width = 17;
  constexpr std::uint8_t forty_bit_width     = 40;
  constexpr std::uint8_t constant_bit_width  = 0;
  EXPECT_TRUE(has_bits(sizeof(std::int16_t), five_bit_width));
  EXPECT_TRUE(has_bits(sizeof(std::int32_t), seventeen_bit_width));
  EXPECT_TRUE(has_bits(sizeof(std::int64_t), forty_bit_width));
  EXPECT_TRUE(has_bits(sizeof(std::int64_t), constant_bit_width));
  EXPECT_TRUE(std::any_of(descriptors.begin(), descriptors.end(), [](auto const& segment) {
    return !segment.is_bitpacked() && segment.logical_width == sizeof(std::int64_t) &&
           segment.wire_width == sizeof(std::int64_t);
  }));

  auto expected = cudf::pack(input, stream, mr);
  auto decoded  = cudf::detail::decode_fused_for(std::move(packed), stream, mr);
  expect_packed_equivalent(expected, decoded, stream);
}

TEST_F(FusedForSplitTest, RawSegmentsReserveWireSpaceOncePerTile)
{
  constexpr cudf::size_type rows = 65'536;
  std::vector<float> values(rows);
  for (cudf::size_type i = 0; i < rows; ++i) {
    values[i] = static_cast<float>(i) * 0.25F;
  }

  cudf::test::fixed_width_column_wrapper<float> column(values.begin(), values.end());
  cudf::table_view input{{column}};
  auto const stream = cudf::get_default_stream();
  auto const mr     = cudf::get_current_device_resource_ref();
  auto packed       = cudf::detail::pack_fused_for(input, stream, mr);
  auto descriptors  = copy_descriptors_to_host(packed, stream);

  ASSERT_GT(descriptors.size(), 1);
  auto expected_wire_size = cudf::detail::round_up_safe(
    descriptors.size() * sizeof(cudf::detail::fused_for_segment), expected_wire_alignment);
  for (auto const& segment : descriptors) {
    EXPECT_EQ(segment.logical_width, sizeof(std::uint8_t));
    EXPECT_EQ(segment.wire_width, sizeof(std::uint8_t));
    auto const segment_bytes = static_cast<std::size_t>(segment.element_count);
    ASSERT_LE(segment.wire_offset, packed.wire_data->size());
    EXPECT_LE(segment_bytes, packed.wire_data->size() - segment.wire_offset);
    expected_wire_size += cudf::detail::round_up_safe(segment_bytes, expected_wire_alignment);
  }
  EXPECT_EQ(packed.wire_data->size(), expected_wire_size);

  auto expected = cudf::pack(input, stream, mr);
  auto decoded  = cudf::detail::decode_fused_for(std::move(packed), stream, mr);
  expect_packed_equivalent(expected, decoded, stream);
}

TEST_F(FusedForSplitTest, WireBytesOutsideSegmentValuesAreZero)
{
  // Every allocation starts filled with `poison`, so a wire byte the pack does not write keeps it.
  constexpr int poison = 0xAB;
  auto upstream        = cudf::get_current_device_resource_ref();
  rmm::mr::callback_memory_resource poisoned_mr{
    [upstream](
      cuda::stream_ref stream, std::size_t bytes, std::size_t alignment, void*) mutable -> void* {
      auto* ptr = upstream.allocate(stream, bytes, alignment);
      CUDF_CUDA_TRY(cudaMemsetAsync(ptr, poison, bytes, stream.get()));
      return ptr;
    },
    [upstream](
      cuda::stream_ref stream, void* ptr, std::size_t bytes, std::size_t alignment, void*) mutable {
      upstream.deallocate(stream, ptr, bytes, alignment);
    }};

  // Segments whose values do not end on the wire alignment: two-byte offsets, an odd number of
  // bitpacked offsets, and raw tiles of floats and of a validity mask.
  constexpr cudf::size_type rows = 1'001;
  std::vector<std::int64_t> wide(rows);
  std::vector<std::int32_t> narrow(rows);
  std::vector<float> floating(rows);
  std::vector<bool> valid(rows);
  for (cudf::size_type i = 0; i < rows; ++i) {
    wide[i]     = -9'000'000'000LL + std::int64_t{200} * i;
    narrow[i]   = 5 + (i * 23) % 101;
    floating[i] = static_cast<float>(i) * 0.25F;
    valid[i]    = i % 7 != 0;
  }
  cudf::test::fixed_width_column_wrapper<std::int64_t> wide_col(wide.begin(), wide.end());
  cudf::test::fixed_width_column_wrapper<std::int32_t> narrow_col(
    narrow.begin(), narrow.end(), valid.begin());
  cudf::test::fixed_width_column_wrapper<float> float_col(floating.begin(), floating.end());
  cudf::table_view const input{{wide_col, narrow_col, float_col}};

  auto const stream = cudf::get_default_stream();
  for (auto const layout :
       {cudf::detail::fused_for_layout::byte_aligned, cudf::detail::fused_for_layout::bitpacked}) {
    SCOPED_TRACE(layout == cudf::detail::fused_for_layout::bitpacked ? "bitpacked"
                                                                     : "byte_aligned");
    auto const options = cudf::detail::fused_for_options{1024, layout};
    std::vector<cudf::detail::fused_for_packed_columns> payloads;
    payloads.push_back(cudf::detail::pack_fused_for(input, stream, poisoned_mr, options));
    std::vector<cudf::size_type> const splits{rows / 3};
    for (auto& partition :
         cudf::detail::contiguous_split_fused_for(input, splits, stream, poisoned_mr, options)) {
      payloads.push_back(std::move(partition));
    }

    for (auto const& payload : payloads) {
      std::vector<std::uint8_t> wire(payload.wire_data->size());
      CUDF_CUDA_TRY(cudaMemcpyAsync(
        wire.data(), payload.wire_data->data(), wire.size(), cudaMemcpyDefault, stream.get()));
      CUDF_CUDA_TRY(cudaStreamSynchronize(stream.get()));

      // Bytes holding descriptors or a segment's values.
      std::vector<bool> holds_data(wire.size(), false);
      std::fill_n(
        holds_data.begin(), payload.segment_count * sizeof(cudf::detail::fused_for_segment), true);
      for (auto const& segment : copy_descriptors_to_host(payload, stream)) {
        auto const value_bits = static_cast<std::size_t>(segment.element_count) *
                                segment.wire_width * (segment.is_bitpacked() ? 1 : CHAR_BIT);
        auto const value_bytes =
          cudf::detail::div_rounding_up_safe(value_bits, std::size_t{CHAR_BIT});
        ASSERT_LE(segment.wire_offset + value_bytes, wire.size());
        std::fill_n(holds_data.begin() + segment.wire_offset, value_bytes, true);
      }
      for (std::size_t i = 0; i < wire.size(); ++i) {
        if (!holds_data[i]) { ASSERT_EQ(wire[i], 0) << "wire byte " << i; }
      }
    }
  }
}

TEST_F(FusedForSplitTest, PackingTheSameInputGivesIdenticalWireBytes)
{
  // Enough tiles that blocks finish in a different order from one launch to the next.
  constexpr cudf::size_type rows = 1'048'576;
  std::vector<std::int64_t> values(rows);
  std::vector<float> floating(rows);
  for (cudf::size_type i = 0; i < rows; ++i) {
    values[i]   = std::int64_t{1} << (i % 40);
    floating[i] = static_cast<float>(i) * 0.5F;
  }
  cudf::test::fixed_width_column_wrapper<std::int64_t> encoded_col(values.begin(), values.end());
  cudf::test::fixed_width_column_wrapper<float> raw_col(floating.begin(), floating.end());
  cudf::table_view const input{{encoded_col, raw_col}};

  auto const stream = cudf::get_default_stream();
  auto const mr     = cudf::get_current_device_resource_ref();
  auto const options =
    cudf::detail::fused_for_options{1024, cudf::detail::fused_for_layout::bitpacked};
  std::vector<cudf::size_type> const splits{rows / 4, rows / 2};
  auto wire_bytes = [&](cudf::detail::fused_for_packed_columns const& payload) {
    std::vector<std::uint8_t> wire(payload.wire_data->size());
    CUDF_CUDA_TRY(cudaMemcpyAsync(
      wire.data(), payload.wire_data->data(), wire.size(), cudaMemcpyDefault, stream.get()));
    CUDF_CUDA_TRY(cudaStreamSynchronize(stream.get()));
    return wire;
  };

  auto const first_pack = wire_bytes(cudf::detail::pack_fused_for(input, stream, mr, options));
  auto const first_split =
    cudf::detail::contiguous_split_fused_for(input, splits, stream, mr, options);
  for (int repeat = 0; repeat < 3; ++repeat) {
    SCOPED_TRACE(repeat);
    expect_same_bytes(wire_bytes(cudf::detail::pack_fused_for(input, stream, mr, options)),
                      first_pack);
    auto const split = cudf::detail::contiguous_split_fused_for(input, splits, stream, mr, options);
    ASSERT_EQ(split.size(), first_split.size());
    for (std::size_t partition = 0; partition < split.size(); ++partition) {
      SCOPED_TRACE(partition);
      expect_same_bytes(wire_bytes(split[partition]), wire_bytes(first_split[partition]));
    }
  }
}

TEST_F(FusedForSplitTest, NonDefaultStreamPreservesAsyncDecodeLifetime)
{
  rmm::cuda_stream producer_stream;
  rmm::cuda_stream consumer_stream;
  cuda::stream_ref const producer_stream_view = producer_stream;
  cuda::stream_ref const consumer_stream_view = consumer_stream;
  auto const mr                               = cudf::get_current_device_resource_ref();

  constexpr cudf::size_type rows = 16'384;
  std::vector<std::int64_t> values(rows);
  for (cudf::size_type i = 0; i < rows; ++i) {
    values[i] = -500'000 + (i % 2'048);
  }

  cudf::test::fixed_width_column_wrapper<std::int64_t> column(values.begin(), values.end());
  cudf::table_view input{{column}};
  auto expected = cudf::pack(input, consumer_stream_view, mr);
  auto packed   = cudf::detail::pack_fused_for(input, producer_stream_view, mr);
  producer_stream.synchronize();

  // decode_fused_for launches asynchronously on a stream other than the one
  // that allocated the moved wire buffer. Its deallocation must follow the
  // decode on the consumer stream.
  auto decoded = cudf::detail::decode_fused_for(std::move(packed), consumer_stream_view, mr);
  expect_packed_equivalent(expected, decoded, consumer_stream_view);
}

TEST_F(FusedForSplitTest, DecodeReleasesWireBuffer)
{
  auto const stream = cudf::get_default_stream();
  auto const mr     = cudf::get_current_device_resource_ref();

  constexpr cudf::size_type rows = 16'384;
  std::vector<std::int64_t> values(rows);
  for (cudf::size_type i = 0; i < rows; ++i) {
    values[i] = 7'000'000 + (i % 1'024);
  }

  cudf::test::fixed_width_column_wrapper<std::int64_t> column(values.begin(), values.end());
  cudf::table_view input{{column}};
  rmm::mr::statistics_resource_adaptor wire_mr(mr);
  auto expected = cudf::pack(input, stream, mr);
  auto packed   = cudf::detail::pack_fused_for(input, stream, wire_mr);
  // The wire buffer is the only allocation from `wire_mr` that is still live.
  ASSERT_EQ(static_cast<std::size_t>(wire_mr.get_bytes_counter().value),
            packed.wire_data->capacity());

  // The decode consumes the payload, so the caller is not left holding a wire
  // buffer whose deallocation is tied to the decode stream.
  auto decoded = cudf::detail::decode_fused_for(std::move(packed), stream, mr);
  EXPECT_EQ(wire_mr.get_bytes_counter().value, 0);
  expect_packed_equivalent(expected, decoded, stream);
}

TEST_F(FusedForSplitTest, SplitTakesTemporariesFromTemporaryResource)
{
  auto const stream = cudf::get_default_stream();
  auto const mr     = cudf::get_current_device_resource_ref();

  constexpr cudf::size_type rows = 16'384;
  std::vector<std::int64_t> values(rows);
  for (cudf::size_type i = 0; i < rows; ++i) {
    values[i] = 7'000'000 + (i % 1'024);
  }

  cudf::test::fixed_width_column_wrapper<std::int64_t> column(values.begin(), values.end());
  cudf::table_view input{{column}};
  rmm::mr::statistics_resource_adaptor output_mr(mr);
  rmm::mr::statistics_resource_adaptor temp_mr(mr);
  std::vector<cudf::size_type> const splits{rows / 2};
  auto packed = cudf::detail::contiguous_split_fused_for(
    input, splits, stream, cudf::memory_resources{output_mr, temp_mr});
  ASSERT_EQ(packed.size(), 2);

  // The wire buffers are the only allocations from the output resource that are still live.
  std::size_t wire_capacity = 0;
  for (auto const& partition : packed) {
    wire_capacity += partition.wire_data->capacity();
  }
  EXPECT_EQ(static_cast<std::size_t>(output_mr.get_bytes_counter().value), wire_capacity);
  // The temporaries came from the temporary resource and were all released.
  EXPECT_GT(temp_mr.get_bytes_counter().total, 0);
  EXPECT_EQ(temp_mr.get_bytes_counter().value, 0);
}

TEST_F(FusedForSplitTest, RoundTripsNullableSliceAcrossPartitions)
{
  constexpr cudf::size_type rows = 25'000;
  std::vector<std::int64_t> values(rows);
  std::vector<bool> valid(rows);
  for (cudf::size_type i = 0; i < rows; ++i) {
    values[i] = -4'000'000 + (i % 4'000);
    valid[i]  = i % 11 != 0;
  }

  cudf::test::fixed_width_column_wrapper<std::int64_t> column(
    values.begin(), values.end(), valid.begin());
  cudf::table_view original{{column}};
  auto sliced = cudf::slice(original, {17, rows - 19});
  ASSERT_EQ(sliced.size(), 1);

  expect_fused_for_round_trip(sliced.front(), {4'000, 12'000, 20'000});
}

TEST_F(FusedForSplitTest, Decimal32And64PreserveScale)
{
  constexpr cudf::size_type rows = 16'384;
  std::vector<std::int32_t> decimal32_values(rows);
  std::vector<std::int64_t> decimal64_values(rows);
  for (cudf::size_type i = 0; i < rows; ++i) {
    decimal32_values[i] = -50'000 + (i % 4'000);
    decimal64_values[i] = -5'000'000'000'000LL + (i % 20'000);
  }

  cudf::test::fixed_point_column_wrapper<std::int32_t> decimal32(
    decimal32_values.begin(), decimal32_values.end(), numeric::scale_type{-2});
  cudf::test::fixed_point_column_wrapper<std::int64_t> decimal64(
    decimal64_values.begin(), decimal64_values.end(), numeric::scale_type{-4});
  cudf::table_view input{{decimal32, decimal64}};

  auto const stream = cudf::get_default_stream();
  auto const mr     = cudf::get_current_device_resource_ref();
  auto packed       = cudf::detail::pack_fused_for(input, stream, mr);
  auto descriptors  = copy_descriptors_to_host(packed, stream);
  EXPECT_TRUE(std::any_of(descriptors.begin(), descriptors.end(), [](auto const& segment) {
    return segment.logical_width == sizeof(std::int32_t) && segment.is_encoded();
  }));
  EXPECT_TRUE(std::any_of(descriptors.begin(), descriptors.end(), [](auto const& segment) {
    return segment.logical_width == sizeof(std::int64_t) && segment.is_encoded();
  }));

  auto expected = cudf::pack(input, stream, mr);
  auto decoded  = cudf::detail::decode_fused_for(std::move(packed), stream, mr);
  expect_packed_equivalent(expected, decoded, stream);
}

TEST_F(FusedForSplitTest, ConstantsAndSignedExtremaRoundTrip)
{
  constexpr cudf::size_type rows = 4'096;
  std::vector<std::int64_t> constants(rows, -9'223'372'036'854'000'000LL);
  std::vector<std::int64_t> extrema(rows);
  for (cudf::size_type i = 0; i < rows; ++i) {
    extrema[i] = i % 2 == 0 ? std::numeric_limits<std::int64_t>::lowest()
                            : std::numeric_limits<std::int64_t>::max();
  }

  cudf::test::fixed_width_column_wrapper<std::int64_t> constant_col(constants.begin(),
                                                                    constants.end());
  cudf::test::fixed_width_column_wrapper<std::int64_t> extrema_col(extrema.begin(), extrema.end());
  cudf::table_view input{{constant_col, extrema_col}};
  expect_fused_for_round_trip(input, {});
}

TEST_F(FusedForSplitTest, UnsignedAndChronoTypesUseNumericPath)
{
  cudf::test::fixed_width_column_wrapper<std::uint16_t> uint16_col({1, 2, 3, 4});
  cudf::test::fixed_width_column_wrapper<std::uint32_t> uint32_col({1, 2, 3, 4});
  cudf::test::fixed_width_column_wrapper<std::uint64_t> uint64_col({1, 2, 3, 4});
  cudf::test::fixed_width_column_wrapper<cudf::timestamp_D, cudf::timestamp_D::rep> timestamp_days(
    {-2, -1, 0, 1});
  cudf::test::fixed_width_column_wrapper<cudf::timestamp_s, cudf::timestamp_s::rep>
    timestamp_seconds({-2, -1, 0, 1});
  cudf::test::fixed_width_column_wrapper<cudf::timestamp_ms, cudf::timestamp_ms::rep>
    timestamp_milliseconds({-2, -1, 0, 1});
  cudf::test::fixed_width_column_wrapper<cudf::timestamp_us, cudf::timestamp_us::rep>
    timestamp_microseconds({-2, -1, 0, 1});
  cudf::test::fixed_width_column_wrapper<cudf::timestamp_ns, cudf::timestamp_ns::rep>
    timestamp_nanoseconds({-2, -1, 0, 1});
  cudf::test::fixed_width_column_wrapper<cudf::duration_D, cudf::duration_D::rep> duration_days(
    {-2, -1, 0, 1});
  cudf::test::fixed_width_column_wrapper<cudf::duration_s, cudf::duration_s::rep> duration_seconds(
    {-2, -1, 0, 1});
  cudf::test::fixed_width_column_wrapper<cudf::duration_ms, cudf::duration_ms::rep>
    duration_milliseconds({-2, -1, 0, 1});
  cudf::test::fixed_width_column_wrapper<cudf::duration_us, cudf::duration_us::rep>
    duration_microseconds({-2, -1, 0, 1});
  cudf::test::fixed_width_column_wrapper<cudf::duration_ns, cudf::duration_ns::rep>
    duration_nanoseconds({-2, -1, 0, 1});

  cudf::table_view input{{uint16_col,
                          uint32_col,
                          uint64_col,
                          timestamp_days,
                          timestamp_seconds,
                          timestamp_milliseconds,
                          timestamp_microseconds,
                          timestamp_nanoseconds,
                          duration_days,
                          duration_seconds,
                          duration_milliseconds,
                          duration_microseconds,
                          duration_nanoseconds}};

  auto const stream = cudf::get_default_stream();
  auto const mr     = cudf::get_current_device_resource_ref();
  auto packed       = cudf::detail::pack_fused_for(input, stream, mr);
  auto descriptors  = copy_descriptors_to_host(packed, stream);

  ASSERT_EQ(descriptors.size(), input.num_columns());
  EXPECT_TRUE(std::all_of(descriptors.begin(), descriptors.end(), [](auto const& segment) {
    return segment.is_encoded();
  }));

  auto expected = cudf::pack(input, stream, mr);
  auto decoded  = cudf::detail::decode_fused_for(std::move(packed), stream, mr);
  expect_packed_equivalent(expected, decoded, stream);
}

TEST_F(FusedForSplitTest, PreservesMetadataOnlyZeroColumnTable)
{
  cudf::table_view input{std::vector<cudf::column_view>{}, 7};
  auto const stream = cudf::get_default_stream();
  auto const mr     = cudf::get_current_device_resource_ref();
  std::vector<cudf::size_type> const splits{3};
  auto expected =
    cudf::contiguous_split(input, std::span<cudf::size_type const>{splits}, stream, mr);
  auto packed = cudf::detail::contiguous_split_fused_for(input, splits, stream, mr);

  ASSERT_EQ(packed.size(), 2);
  for (std::size_t i = 0; i < packed.size(); ++i) {
    EXPECT_EQ(packed[i].segment_count, 0);
    EXPECT_EQ(packed[i].logical_data_size, 0);
    auto decoded = cudf::detail::decode_fused_for(std::move(packed[i]), stream, mr);
    expect_packed_equivalent(expected[i].data, decoded, stream);
  }
}

TEST_F(FusedForSplitTest, RejectsInvalidOptions)
{
  cudf::test::fixed_width_column_wrapper<std::int64_t> column({1, 2, 3, 4, 5});
  cudf::table_view input{{column}};
  auto const stream = cudf::get_default_stream();
  auto const mr     = cudf::get_current_device_resource_ref();

  auto options       = cudf::detail::fused_for_options{};
  options.tile_bytes = too_small_tile_bytes;
  EXPECT_THROW(cudf::detail::pack_fused_for(input, stream, mr, options), cudf::logic_error);

  options.tile_bytes = non_power_of_two_tile_bytes;
  EXPECT_THROW(cudf::detail::pack_fused_for(input, stream, mr, options), cudf::logic_error);

  options.tile_bytes = too_large_tile_bytes;
  EXPECT_THROW(cudf::detail::pack_fused_for(input, stream, mr, options), cudf::logic_error);

  options = cudf::detail::fused_for_options{};
  options.layout =
    static_cast<cudf::detail::fused_for_layout>(std::numeric_limits<std::uint8_t>::max());
  EXPECT_THROW(cudf::detail::pack_fused_for(input, stream, mr, options), cudf::logic_error);
}

TEST_F(FusedForSplitTest, RejectsMalformedEnvelope)
{
  cudf::test::fixed_width_column_wrapper<std::int64_t> column({1, 2, 3, 4, 5});
  cudf::table_view input{{column}};
  auto const stream = cudf::get_default_stream();
  auto const mr     = cudf::get_current_device_resource_ref();

  {
    auto packed          = cudf::detail::pack_fused_for(input, stream, mr);
    packed.segment_count = packed.wire_data->size() / sizeof(cudf::detail::fused_for_segment) + 1;
    EXPECT_THROW(cudf::detail::decode_fused_for(std::move(packed), stream, mr), cudf::logic_error);
  }
  {
    auto packed = cudf::detail::pack_fused_for(input, stream, mr);
    ASSERT_NE(packed.logical_data_size, 0);
    packed.segment_count = 0;
    EXPECT_THROW(cudf::detail::decode_fused_for(std::move(packed), stream, mr), cudf::logic_error);
  }
}

namespace {

constexpr cudf::size_type payload_case_rows = 5'000;

/**
 * @brief A table to pack, and the table that owns its columns.
 */
struct payload_case {
  std::string name;
  std::shared_ptr<cudf::table> owner;
  cudf::table_view view;
};

/**
 * @brief Returns a column of `rows` values `first + i % period`, with every `null_every`-th row
 * null when `null_every` is positive.
 */
template <typename T, typename Rep = T>
std::unique_ptr<cudf::column> sequence_column(cudf::size_type rows,
                                              std::type_identity_t<Rep> first,
                                              std::type_identity_t<Rep> period,
                                              cudf::size_type null_every = 0)
{
  std::vector<Rep> values(rows);
  std::vector<bool> valid(rows);
  for (cudf::size_type i = 0; i < rows; ++i) {
    values[i] = static_cast<Rep>(first + static_cast<Rep>(i % period));
    valid[i]  = null_every <= 0 || i % null_every != 0;
  }
  if (null_every <= 0) {
    return cudf::test::fixed_width_column_wrapper<T, Rep>(values.begin(), values.end()).release();
  }
  return cudf::test::fixed_width_column_wrapper<T, Rep>(values.begin(), values.end(), valid.begin())
    .release();
}

template <typename Rep>
std::unique_ptr<cudf::column> decimal_column(cudf::size_type rows,
                                             Rep first,
                                             Rep period,
                                             numeric::scale_type scale,
                                             cudf::size_type null_every)
{
  std::vector<Rep> values(rows);
  std::vector<bool> valid(rows);
  for (cudf::size_type i = 0; i < rows; ++i) {
    values[i] = first + static_cast<Rep>(i % period);
    valid[i]  = i % null_every != 0;
  }
  return cudf::test::fixed_point_column_wrapper<Rep>(
           values.begin(), values.end(), valid.begin(), scale)
    .release();
}

std::unique_ptr<cudf::column> strings_column(cudf::size_type rows, cudf::size_type null_every)
{
  std::vector<std::string> values(rows);
  std::vector<bool> valid(rows);
  for (cudf::size_type i = 0; i < rows; ++i) {
    values[i] = std::string(i % 13, static_cast<char>('a' + i % 26));
    valid[i]  = i % null_every != 0;
  }
  return cudf::test::strings_column_wrapper(values.begin(), values.end(), valid.begin()).release();
}

/**
 * @brief Returns a strings column whose row `r` holds the bytes of lanes `[r * lanes, (r + 1) *
 * lanes)` of `lane_values`, as a fixed-width aggregation state travels.
 */
std::unique_ptr<cudf::column> lanes_strings_column(std::vector<std::int64_t> const& lane_values,
                                                   int lanes)
{
  auto const rows = static_cast<cudf::size_type>(lane_values.size() / lanes);
  std::vector<std::int32_t> offsets(rows + 1);
  for (cudf::size_type i = 0; i <= rows; ++i) {
    offsets[i] = i * lanes * static_cast<std::int32_t>(sizeof(std::int64_t));
  }
  auto const stream       = cudf::get_default_stream();
  auto const* const chars = reinterpret_cast<char const*>(lane_values.data());
  auto column             = cudf::make_strings_column(
    rows,
    cudf::test::fixed_width_column_wrapper<std::int32_t>(offsets.begin(), offsets.end()).release(),
    cuda::device_buffer<char>(stream,
                              cudf::get_current_device_resource_ref(),
                              chars,
                              chars + lane_values.size() * sizeof(std::int64_t)),
    0,
    cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
  stream.sync();
  return column;
}

/**
 * @brief Returns `rows` rows of an average's aggregation state, `{count, overflow, lower 64 bits
 * of the sum, upper 64 bits of the sum}`, with every seventh sum negative.
 */
std::vector<std::int64_t> average_states(std::size_t rows)
{
  std::vector<std::int64_t> lanes;
  lanes.reserve(rows * 4);
  for (std::size_t r = 0; r < rows; ++r) {
    auto const count = static_cast<std::int64_t>(1 + r % 30);
    auto const sum   = static_cast<std::int64_t>(100 * (r % 5'000)) * (r % 7 == 0 ? -1 : 1);
    lanes.insert(lanes.end(), {count, 0, sum, sum < 0 ? -1 : 0});
  }
  return lanes;
}

payload_case make_case(std::string name, std::vector<std::unique_ptr<cudf::column>>&& columns)
{
  auto owner      = std::make_shared<cudf::table>(std::move(columns));
  auto const view = owner->view();
  return payload_case{std::move(name), std::move(owner), view};
}

payload_case sliced_case(std::string name, payload_case const& source)
{
  auto const rows   = source.view.num_rows();
  auto const sliced = cudf::slice(source.view, {17, rows - 19});
  return payload_case{std::move(name), source.owner, sliced.front()};
}

/**
 * @brief Tables that cover each kind of buffer a pack plans: encodable and raw fixed-width data,
 * validity with and without a bit shift, strings and lists (offsets), struct and dictionary
 * children, and empty, single-row and all-null columns.
 */
std::vector<payload_case> payload_cases()
{
  constexpr auto rows = payload_case_rows;
  std::vector<payload_case> cases;
  {
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(sequence_column<std::int16_t>(rows, -100, 200));
    columns.push_back(sequence_column<std::int32_t>(rows, -30'000, 60'000));
    columns.push_back(sequence_column<std::int64_t>(rows, 4'000'000'000LL, 1'000));
    columns.push_back(sequence_column<std::uint16_t>(rows, 7, 50));
    columns.push_back(sequence_column<std::uint32_t>(rows, 70'000, 300));
    columns.push_back(sequence_column<std::uint64_t>(rows, 1ULL << 40, 5'000));
    columns.push_back(
      sequence_column<cudf::timestamp_ms, cudf::timestamp_ms::rep>(rows, 1'700'000'000'000LL, 86));
    columns.push_back(sequence_column<cudf::duration_D, cudf::duration_D::rep>(rows, -3, 9));
    columns.push_back(sequence_column<float, std::int32_t>(rows, -500, 1'000));
    columns.push_back(sequence_column<bool, std::int8_t>(rows, 0, 2));
    cases.push_back(make_case("fixed_width", std::move(columns)));
  }
  {
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(sequence_column<std::int64_t>(rows, -4'000'000, 4'000, 7));
    columns.push_back(sequence_column<std::int32_t>(rows, 10, 100, 3));
    columns.push_back(sequence_column<std::int64_t>(rows, 5, 10, 1));
    columns.push_back(
      decimal_column<std::int32_t>(rows, -50'000, 4'000, numeric::scale_type{-2}, 5));
    columns.push_back(
      decimal_column<std::int64_t>(rows, -5'000'000'000'000LL, 20'000, numeric::scale_type{-4}, 9));
    columns.push_back(decimal_column<__int128_t>(rows, 1, 77, numeric::scale_type{-10}, 4));
    cases.push_back(make_case("nullable_and_decimal", std::move(columns)));
    cases.push_back(sliced_case("sliced_nullable_and_decimal", cases.back()));
  }
  {
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(strings_column(rows, 6));
    columns.push_back(sequence_column<std::int64_t>(rows, 123'456'789LL, 2'048, 10));
    cases.push_back(make_case("strings", std::move(columns)));
    cases.push_back(sliced_case("sliced_strings", cases.back()));
  }
  {
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(lanes_strings_column(average_states(rows), 4));
    // The same states as rows of two lanes.
    columns.push_back(lanes_strings_column(average_states(rows / 2), 2));
    columns.push_back(sequence_column<std::int64_t>(rows, 77, 1'000));
    cases.push_back(make_case("fixed_width_strings", std::move(columns)));
    cases.push_back(sliced_case("sliced_fixed_width_strings", cases.back()));
  }
  {
    cudf::test::lists_column_wrapper<std::int32_t> lists{{1, 2, 3}, {}, {4}, {5, 6}, {70'000}};
    auto repeated = cudf::repeat(cudf::table_view{{lists}}, rows / 5)->release();
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(std::move(repeated.front()));
    columns.push_back(sequence_column<std::int32_t>(rows, 1, 3));
    cases.push_back(make_case("lists", std::move(columns)));
    cases.push_back(sliced_case("sliced_lists", cases.back()));
  }
  {
    std::vector<std::unique_ptr<cudf::column>> children;
    children.push_back(sequence_column<std::int64_t>(rows, 9'000'000'000LL, 512));
    children.push_back(sequence_column<std::int32_t>(rows, -5, 11, 4));
    std::vector<bool> valid(rows);
    for (cudf::size_type i = 0; i < rows; ++i) {
      valid[i] = i % 8 != 0;
    }
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(cudf::test::structs_column_wrapper(std::move(children), valid).release());
    columns.push_back(sequence_column<std::int16_t>(rows, 1'000, 30));
    cases.push_back(make_case("struct", std::move(columns)));
    cases.push_back(sliced_case("sliced_struct", cases.back()));
  }
  {
    auto const keys = sequence_column<std::int64_t>(rows, 1'000'000, 50, 12);
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(cudf::dictionary::encode(keys->view()));
    columns.push_back(sequence_column<std::int32_t>(rows, 0, 5));
    cases.push_back(make_case("dictionary", std::move(columns)));
    cases.push_back(sliced_case("sliced_dictionary", cases.back()));
  }
  {
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(sequence_column<std::int64_t>(1, 42, 1));
    columns.push_back(strings_column(1, 2));
    cases.push_back(make_case("single_row", std::move(columns)));
  }
  {
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(sequence_column<std::int64_t>(0, 0, 1));
    columns.push_back(strings_column(0, 2));
    cases.push_back(make_case("empty", std::move(columns)));
  }
  return cases;
}

std::string layout_name(cudf::detail::fused_for_layout layout)
{
  return layout == cudf::detail::fused_for_layout::bitpacked ? "bitpacked" : "byte_aligned";
}

}  // namespace

TEST_F(FusedForSplitTest, PackMatchesTheSamePartitionOfASplit)
{
  auto const stream = cudf::get_default_stream();
  auto const mr     = cudf::get_current_device_resource_ref();
  for (auto const& test_case : payload_cases()) {
    for (auto const layout : {cudf::detail::fused_for_layout::byte_aligned,
                              cudf::detail::fused_for_layout::bitpacked}) {
      for (std::size_t const tile_bytes : {std::size_t{1024},
                                           cudf::detail::fused_for_options::default_tile_bytes,
                                           largest_supported_tile_bytes}) {
        auto const label =
          test_case.name + "/" + layout_name(layout) + "/" + std::to_string(tile_bytes);
        SCOPED_TRACE(label);
        auto const options = cudf::detail::fused_for_options{tile_bytes, layout};

        auto packed = cudf::detail::pack_fused_for(test_case.view, stream, mr, options);
        // A split at the last row keeps every row in its first partition.
        std::vector<cudf::size_type> const all_rows{test_case.view.num_rows()};
        auto split =
          cudf::detail::contiguous_split_fused_for(test_case.view, all_rows, stream, mr, options);
        ASSERT_EQ(split.size(), 2);

        expect_same_payload(bytes_of(packed, stream), bytes_of(split.front(), stream));

        auto expected = cudf::pack(test_case.view, stream, mr);
        auto decoded  = cudf::detail::decode_fused_for(std::move(packed), stream, mr);
        expect_packed_equivalent(expected, decoded, stream);
      }
    }
  }
}

TEST_F(FusedForSplitTest, PackOfFixedWidthColumnsTakesOneTemporaryAllocation)
{
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(sequence_column<std::int64_t>(100'000, -4'000'000, 4'000, 7));
  columns.push_back(sequence_column<std::int32_t>(100'000, 10, 100));
  columns.push_back(decimal_column<std::int64_t>(100'000, 1, 999, numeric::scale_type{-2}, 3));
  cudf::table const owner{std::move(columns)};
  auto const input = cudf::slice(owner.view(), {33, 99'000}).front();

  auto const stream = cudf::get_default_stream();
  auto const mr     = cudf::get_current_device_resource_ref();
  rmm::mr::statistics_resource_adaptor output_mr(mr);
  rmm::mr::statistics_resource_adaptor temp_mr(mr);
  auto packed =
    cudf::detail::pack_fused_for(input, stream, cudf::memory_resources{output_mr, temp_mr});

  // The partition is planned on the host: its only temporary is the device copy of the plan, and
  // its only output is the wire buffer.
  EXPECT_EQ(temp_mr.get_allocations_counter().total, 1);
  EXPECT_EQ(output_mr.get_allocations_counter().total, 1);

  auto expected = cudf::pack(input, stream, mr);
  auto decoded  = cudf::detail::decode_fused_for(std::move(packed), stream, mr);
  expect_packed_equivalent(expected, decoded, stream);
}

namespace {

/**
 * @brief Counts the segments of `payload` with `layout`, and, for lanes, `lanes` lanes per row.
 */
std::size_t count_segments(cudf::detail::fused_for_packed_columns const& payload,
                           cudf::detail::fused_for_layout layout,
                           int lanes,
                           cuda::stream_ref stream)
{
  auto const descriptors = copy_descriptors_to_host(payload, stream);
  return std::count_if(descriptors.begin(), descriptors.end(), [=](auto const& segment) {
    return segment.layout == layout &&
           (layout != cudf::detail::fused_for_layout::lanes || segment.lane_count == lanes);
  });
}

}  // namespace

TEST_F(FusedForSplitTest, StringOffsetsAreNarrowed)
{
  constexpr cudf::size_type rows = 20'000;
  // Rows of one width give offsets that grow by that width. Rows of 0 to 12 bytes give offsets
  // whose range within a tile needs far fewer than 32 bits.
  auto const one_width = lanes_strings_column(average_states(rows), 4);
  auto const varying   = strings_column(rows, 9);
  auto const stream    = cudf::get_default_stream();
  auto const mr        = cudf::get_current_device_resource_ref();

  for (auto const layout :
       {cudf::detail::fused_for_layout::byte_aligned, cudf::detail::fused_for_layout::bitpacked}) {
    SCOPED_TRACE(layout_name(layout));
    auto const options = cudf::detail::fused_for_options{largest_supported_tile_bytes, layout};

    cudf::table_view const one_width_input{{one_width->view()}};
    auto packed = cudf::detail::pack_fused_for(one_width_input, stream, mr, options);
    EXPECT_GT(count_segments(packed, cudf::detail::fused_for_layout::linear, 0, stream), 0);
    auto expected = cudf::pack(one_width_input, stream, mr);
    auto decoded  = cudf::detail::decode_fused_for(std::move(packed), stream, mr);
    expect_packed_equivalent(expected, decoded, stream);

    cudf::table_view const varying_input{{varying->view()}};
    packed                 = cudf::detail::pack_fused_for(varying_input, stream, mr, options);
    auto const descriptors = copy_descriptors_to_host(packed, stream);
    EXPECT_TRUE(std::any_of(descriptors.begin(), descriptors.end(), [](auto const& segment) {
      return segment.logical_width == sizeof(std::int32_t) && segment.is_encoded() &&
             segment.layout != cudf::detail::fused_for_layout::linear;
    }));
    expected = cudf::pack(varying_input, stream, mr);
    decoded  = cudf::detail::decode_fused_for(std::move(packed), stream, mr);
    expect_packed_equivalent(expected, decoded, stream);
  }
  // Each partition's offsets start at zero.
  expect_fused_for_round_trip(cudf::table_view{{one_width->view(), varying->view()}},
                              {rows / 3, rows / 2 + 7, rows / 2 + 7});
}

TEST_F(FusedForSplitTest, FixedWidthStringRowsAreEncodedAsLanes)
{
  constexpr std::size_t rows = 20'000;
  auto const column          = lanes_strings_column(average_states(rows), 4);
  cudf::table_view const input{{column->view()}};
  auto const stream = cudf::get_default_stream();
  auto const mr     = cudf::get_current_device_resource_ref();

  std::size_t byte_aligned_wire = 0;
  for (auto const layout :
       {cudf::detail::fused_for_layout::byte_aligned, cudf::detail::fused_for_layout::bitpacked}) {
    SCOPED_TRACE(layout_name(layout));
    auto const options = cudf::detail::fused_for_options{largest_supported_tile_bytes, layout};
    auto packed        = cudf::detail::pack_fused_for(input, stream, mr, options);
    EXPECT_GT(count_segments(packed, cudf::detail::fused_for_layout::lanes, 4, stream), 0);
    // Rows of one width give offsets that grow by that width.
    EXPECT_GT(count_segments(packed, cudf::detail::fused_for_layout::linear, 0, stream), 0);
    // Count, overflow, and sign lanes need at most 5, 0, and 1 bits, the sum at most 20.
    EXPECT_LT(packed.wire_data->size() * 4, packed.logical_data_size);
    if (layout == cudf::detail::fused_for_layout::byte_aligned) {
      byte_aligned_wire = packed.wire_data->size();
    } else {
      EXPECT_LT(packed.wire_data->size(), byte_aligned_wire);
    }

    auto expected = cudf::pack(input, stream, mr);
    auto decoded  = cudf::detail::decode_fused_for(std::move(packed), stream, mr);
    expect_packed_equivalent(expected, decoded, stream);
  }
  expect_fused_for_round_trip(input, {rows / 3, rows / 2 + 7, rows / 2 + 7});
}

TEST_F(FusedForSplitTest, LaneCountsAndRawLanesRoundTrip)
{
  constexpr std::size_t rows = 3'000;
  auto const stream          = cudf::get_default_stream();
  auto const mr              = cudf::get_current_device_resource_ref();
  // Rows of 8 to 64 bytes become lanes. 24-byte rows do not divide a tile, and 72-byte rows are
  // wider than eight lanes, so both stay raw. Lane 0 spans every 64-bit value, so it is stored raw.
  for (int const lanes : {1, 2, 3, 4, 8, 9}) {
    SCOPED_TRACE(lanes);
    std::vector<std::int64_t> values(rows * lanes);
    for (std::size_t i = 0; i < values.size(); ++i) {
      auto const lane = static_cast<int>(i % lanes);
      if (lane == 0) {
        values[i] = (i / lanes) % 2 == 0 ? std::numeric_limits<std::int64_t>::lowest()
                                         : std::numeric_limits<std::int64_t>::max();
      } else {
        values[i] = static_cast<std::int64_t>((i * 2'654'435'761ULL) % (1ULL << (lane * 6)));
      }
    }
    auto const column = lanes_strings_column(values, lanes);
    cudf::table_view const input{{column->view()}};
    for (auto const layout : {cudf::detail::fused_for_layout::byte_aligned,
                              cudf::detail::fused_for_layout::bitpacked}) {
      SCOPED_TRACE(layout_name(layout));
      auto packed = cudf::detail::pack_fused_for(
        input, stream, mr, cudf::detail::fused_for_options{1024, layout});
      auto const lanes_segments =
        count_segments(packed, cudf::detail::fused_for_layout::lanes, lanes, stream);
      if (lanes == 3 || lanes == 9 || lanes == 1) {
        // A single raw lane cannot be narrowed, so its rows stay raw too.
        EXPECT_EQ(lanes_segments, 0);
      } else {
        EXPECT_GT(lanes_segments, 0);
      }
      auto expected = cudf::pack(input, stream, mr);
      auto decoded  = cudf::detail::decode_fused_for(std::move(packed), stream, mr);
      expect_packed_equivalent(expected, decoded, stream);
    }
  }
}

TEST_F(FusedForSplitTest, LanesAreCheckedForEveryTile)
{
  // Row 2'000 is 8 bytes longer than the others: the tile that holds it, and every later tile,
  // whose rows no longer start one width apart from the partition's first byte, stay raw.
  constexpr cudf::size_type rows     = 4'000;
  constexpr cudf::size_type long_row = 2'000;
  std::vector<std::int32_t> offsets(rows + 1);
  for (cudf::size_type i = 0; i < rows; ++i) {
    offsets[i + 1] = offsets[i] + (i == long_row ? 40 : 32);
  }
  std::vector<std::int8_t> chars(offsets.back());
  for (std::size_t i = 0; i < chars.size(); ++i) {
    chars[i] = static_cast<std::int8_t>((i % 32) < 4 ? i / 32 : 0);
  }
  auto const stream = cudf::get_default_stream();
  auto const mr     = cudf::get_current_device_resource_ref();
  auto const column = cudf::make_strings_column(
    rows,
    cudf::test::fixed_width_column_wrapper<std::int32_t>(offsets.begin(), offsets.end()).release(),
    cuda::device_buffer<char>(stream,
                              mr,
                              reinterpret_cast<char const*>(chars.data()),
                              reinterpret_cast<char const*>(chars.data()) + chars.size()),
    0,
    cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
  cudf::table_view const input{{column->view()}};

  auto packed = cudf::detail::pack_fused_for(
    input,
    stream,
    mr,
    cudf::detail::fused_for_options{1024, cudf::detail::fused_for_layout::bitpacked});
  auto const descriptors = copy_descriptors_to_host(packed, stream);
  auto const lanes_segments =
    count_segments(packed, cudf::detail::fused_for_layout::lanes, 4, stream);
  EXPECT_GT(lanes_segments, 0);
  // 1024-byte tiles hold 32 rows, so the rows before the long one fill 62 lanes tiles.
  EXPECT_EQ(lanes_segments, long_row / 32);

  auto expected = cudf::pack(input, stream, mr);
  auto decoded  = cudf::detail::decode_fused_for(std::move(packed), stream, mr);
  expect_packed_equivalent(expected, decoded, stream);
  expect_fused_for_round_trip(input, {long_row - 5, long_row + 3});
}

TEST_F(FusedForSplitTest, LanesReadCharactersAtAnyAlignment)
{
  constexpr cudf::size_type rows = 2'000;
  auto const lane_values         = average_states(rows);
  auto const stream              = cudf::get_default_stream();
  auto const mr                  = cudf::get_current_device_resource_ref();
  std::vector<std::int32_t> offsets(rows + 1);
  for (cudf::size_type i = 0; i <= rows; ++i) {
    offsets[i] = i * 32;
  }
  auto const offsets_column =
    cudf::test::fixed_width_column_wrapper<std::int32_t>(offsets.begin(), offsets.end()).release();
  for (std::size_t const misalignment : {1, 3, 4}) {
    SCOPED_TRACE(misalignment);
    // The characters begin `misalignment` bytes into an allocation, as a view may point them.
    rmm::device_buffer chars(lane_values.size() * sizeof(std::int64_t) + misalignment, stream);
    CUDF_CUDA_TRY(cudaMemcpyAsync(static_cast<std::uint8_t*>(chars.data()) + misalignment,
                                  lane_values.data(),
                                  lane_values.size() * sizeof(std::int64_t),
                                  cudaMemcpyDefault,
                                  stream.get()));
    cudf::column_view const strings{cudf::data_type{cudf::type_id::STRING},
                                    rows,
                                    static_cast<std::uint8_t const*>(chars.data()) + misalignment,
                                    nullptr,
                                    0,
                                    0,
                                    {offsets_column->view()}};
    cudf::table_view const input{{strings}};
    auto packed = cudf::detail::pack_fused_for(input, stream, mr);
    EXPECT_GT(count_segments(packed, cudf::detail::fused_for_layout::lanes, 4, stream), 0);
    auto expected = cudf::pack(input, stream, mr);
    auto decoded  = cudf::detail::decode_fused_for(std::move(packed), stream, mr);
    expect_packed_equivalent(expected, decoded, stream);
  }
}

TEST_F(FusedForSplitTest, LanesAndLinearWireBytesOutsideValuesAreZero)
{
  constexpr int poison = 0xAB;
  auto upstream        = cudf::get_current_device_resource_ref();
  rmm::mr::callback_memory_resource poisoned_mr{
    [upstream](
      cuda::stream_ref stream, std::size_t bytes, std::size_t alignment, void*) mutable -> void* {
      auto* ptr = upstream.allocate(stream, bytes, alignment);
      CUDF_CUDA_TRY(cudaMemsetAsync(ptr, poison, bytes, stream.get()));
      return ptr;
    },
    [upstream](
      cuda::stream_ref stream, void* ptr, std::size_t bytes, std::size_t alignment, void*) mutable {
      upstream.deallocate(stream, ptr, bytes, alignment);
    }};

  // 1'001 rows: odd stream lengths, and lanes of 0, 1, 5, and about 20 bits plus one raw lane.
  constexpr std::size_t rows = 1'001;
  auto lane_values           = average_states(rows);
  std::vector<std::int64_t> with_raw_lane;
  for (std::size_t r = 0; r < rows; ++r) {
    with_raw_lane.push_back(r % 2 == 0 ? std::numeric_limits<std::int64_t>::lowest()
                                       : std::numeric_limits<std::int64_t>::max());
    with_raw_lane.push_back(static_cast<std::int64_t>(r % 3));
  }
  auto const state_column = lanes_strings_column(lane_values, 4);
  auto const raw_column   = lanes_strings_column(with_raw_lane, 2);
  cudf::table_view const input{{state_column->view(), raw_column->view()}};
  auto const stream = cudf::get_default_stream();

  for (auto const layout :
       {cudf::detail::fused_for_layout::byte_aligned, cudf::detail::fused_for_layout::bitpacked}) {
    SCOPED_TRACE(layout_name(layout));
    auto const options = cudf::detail::fused_for_options{1024, layout};
    std::vector<cudf::detail::fused_for_packed_columns> payloads;
    payloads.push_back(cudf::detail::pack_fused_for(input, stream, poisoned_mr, options));
    std::vector<cudf::size_type> const splits{static_cast<cudf::size_type>(rows / 3)};
    for (auto& partition :
         cudf::detail::contiguous_split_fused_for(input, splits, stream, poisoned_mr, options)) {
      payloads.push_back(std::move(partition));
    }

    for (auto const& payload : payloads) {
      auto const wire = bytes_of(payload, stream).wire;
      std::vector<bool> holds_data(wire.size(), false);
      std::fill_n(
        holds_data.begin(), payload.segment_count * sizeof(cudf::detail::fused_for_segment), true);
      std::size_t lanes_segments = 0;
      for (auto const& segment : copy_descriptors_to_host(payload, stream)) {
        auto mark = [&](std::size_t offset, std::size_t bytes) {
          ASSERT_LE(segment.wire_offset + offset + bytes, wire.size());
          std::fill_n(holds_data.begin() + segment.wire_offset + offset, bytes, true);
        };
        if (segment.layout == cudf::detail::fused_for_layout::lanes) {
          ++lanes_segments;
          auto const lanes  = static_cast<std::size_t>(segment.lane_count);
          auto const header = lanes * sizeof(std::uint64_t) +
                              cudf::detail::round_up_safe(lanes, sizeof(std::uint64_t));
          mark(0, lanes * sizeof(std::uint64_t) + lanes);
          auto stream_offset = header;
          for (std::size_t lane = 0; lane < lanes; ++lane) {
            auto const bits = static_cast<std::size_t>(
              wire[segment.wire_offset + lanes * sizeof(std::uint64_t) + lane]);
            auto const value_bytes = cudf::detail::div_rounding_up_safe(
              static_cast<std::size_t>(segment.element_count) * bits, std::size_t{CHAR_BIT});
            mark(stream_offset, value_bytes);
            stream_offset += cudf::detail::round_up_safe(value_bytes, sizeof(std::uint64_t));
          }
        } else if (segment.layout == cudf::detail::fused_for_layout::linear) {
          mark(0, sizeof(std::uint64_t));
        } else {
          auto const value_bits = static_cast<std::size_t>(segment.element_count) *
                                  segment.wire_width * (segment.is_bitpacked() ? 1 : CHAR_BIT);
          mark(0, cudf::detail::div_rounding_up_safe(value_bits, std::size_t{CHAR_BIT}));
        }
      }
      EXPECT_GT(lanes_segments, 0);
      for (std::size_t i = 0; i < wire.size(); ++i) {
        if (!holds_data[i]) { ASSERT_EQ(wire[i], 0) << "wire byte " << i; }
      }
    }
  }
}
