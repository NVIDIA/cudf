/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/iterator_utilities.hpp>
#include <cudf_test/memory_resource_utilities.hpp>
#include <cudf_test/table_utilities.hpp>
#include <cudf_test/type_lists.hpp>

#include <cudf/column/column_factories.hpp>
#include <cudf/contiguous_split.hpp>
#include <cudf/copying.hpp>
#include <cudf/detail/fused_for.hpp>
#include <cudf/detail/utilities/integer_utils.hpp>
#include <cudf/detail/utilities/vector_factories.hpp>
#include <cudf/dictionary/encode.hpp>
#include <cudf/filling.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/table/table.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/traits.hpp>

#include <rmm/cuda_stream.hpp>
#include <rmm/mr/callback_memory_resource.hpp>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <climits>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <type_traits>
#include <vector>

namespace {

using cudf::detail::fused_for_layout;
using cudf::detail::fused_for_options;
using cudf::detail::fused_for_packed_columns;
using cudf::detail::fused_for_segment;

constexpr std::size_t wire_alignment = 16;
constexpr std::array layouts{fused_for_layout::byte_aligned, fused_for_layout::bitpacked};
constexpr std::array tile_sizes{
  std::size_t{1024}, fused_for_options::default_tile_bytes, std::size_t{32 * 1024}};

std::string layout_name(fused_for_layout layout)
{
  return layout == fused_for_layout::bitpacked ? "bitpacked" : "byte_aligned";
}

std::vector<fused_for_segment> descriptors_of(fused_for_packed_columns const& payload,
                                              cuda::stream_ref stream)
{
  return cudf::detail::make_std_vector(
    cudf::device_span<fused_for_segment const>{
      static_cast<fused_for_segment const*>(payload.wire_data->data()), payload.segment_count},
    stream);
}

std::vector<std::uint8_t> wire_of(fused_for_packed_columns const& payload, cuda::stream_ref stream)
{
  return cudf::detail::make_std_vector(
    cudf::device_span<std::uint8_t const>{
      static_cast<std::uint8_t const*>(payload.wire_data->data()), payload.wire_data->size()},
    stream);
}

std::size_t count_segments(fused_for_packed_columns const& payload,
                           cuda::stream_ref stream,
                           std::function<bool(fused_for_segment const&)> predicate)
{
  auto const descriptors = descriptors_of(payload, stream);
  return std::count_if(descriptors.begin(), descriptors.end(), predicate);
}

auto has_layout(fused_for_layout layout, int lanes = 0)
{
  return [=](fused_for_segment const& segment) {
    return segment.layout == layout && segment.lane_count == lanes;
  };
}

// Segments are placed in tile order, so equal payloads are equal byte for byte.
void expect_same_payload(fused_for_packed_columns const& actual,
                         fused_for_packed_columns const& expected,
                         cuda::stream_ref stream)
{
  EXPECT_EQ(actual.segment_count, expected.segment_count);
  EXPECT_EQ(actual.logical_data_size, expected.logical_data_size);
  EXPECT_EQ(*actual.metadata, *expected.metadata);
  EXPECT_TRUE(wire_of(actual, stream) == wire_of(expected, stream));
}

// Expects the segments to follow the descriptors in tile order, each at the wire alignment, and
// every wire byte that holds neither a descriptor nor a segment's values to be zero.
void expect_wire_layout(fused_for_packed_columns const& payload, cuda::stream_ref stream)
{
  auto const wire = wire_of(payload, stream);
  std::vector<bool> holds_data(wire.size(), false);
  auto next = payload.segment_count * sizeof(fused_for_segment);
  std::fill_n(holds_data.begin(), next, true);
  next = cudf::detail::round_up_safe(next, wire_alignment);
  for (auto const& segment : descriptors_of(payload, stream)) {
    ASSERT_EQ(segment.wire_offset, next);
    // Marks `bytes` bytes at `offset` in the segment and returns the offset that follows them.
    auto const mark = [&](std::size_t offset, std::size_t bits) {
      auto const bytes = cudf::detail::div_rounding_up_safe(bits, std::size_t{CHAR_BIT});
      if (segment.wire_offset + offset + bytes > wire.size()) {
        ADD_FAILURE() << "segment at " << segment.wire_offset << " exceeds the wire buffer";
        return offset;
      }
      std::fill_n(holds_data.begin() + segment.wire_offset + offset, bytes, true);
      return offset + bytes;
    };
    std::size_t reserved = 0;
    if (segment.layout == fused_for_layout::lanes) {
      // One reference and one bit width per lane, then one stream per lane, each 8-byte aligned.
      auto const lanes = static_cast<std::size_t>(segment.lane_count);
      mark(0, lanes * (sizeof(std::uint64_t) + 1) * CHAR_BIT);
      reserved = lanes * sizeof(std::uint64_t) + cudf::detail::round_up_safe(lanes, std::size_t{8});
      for (std::size_t lane = 0; lane < lanes; ++lane) {
        auto const bits = wire[segment.wire_offset + lanes * sizeof(std::uint64_t) + lane];
        reserved =
          cudf::detail::round_up_safe(mark(reserved, segment.element_count * bits), std::size_t{8});
      }
    } else if (segment.layout == fused_for_layout::linear) {
      reserved = mark(0, sizeof(std::uint64_t) * CHAR_BIT);
    } else {
      auto const bits_per_value =
        segment.wire_width * (segment.layout == fused_for_layout::bitpacked ? 1 : CHAR_BIT);
      reserved = mark(0, std::size_t{segment.element_count} * bits_per_value);
    }
    next += cudf::detail::round_up_safe(reserved, wire_alignment);
  }
  EXPECT_EQ(next, wire.size());
  for (std::size_t i = 0; i < wire.size(); ++i) {
    if (!holds_data[i]) { ASSERT_EQ(wire[i], 0) << "wire byte " << i; }
  }
}

void expect_decodes_to(cudf::packed_columns const& expected,
                       fused_for_packed_columns&& payload,
                       cuda::stream_ref stream)
{
  auto const decoded = cudf::detail::decode_fused_for(
    std::move(payload), stream, cudf::get_current_device_resource_ref());
  EXPECT_EQ(*expected.metadata, *decoded.metadata);
  EXPECT_EQ(expected.gpu_data->size(), decoded.gpu_data->size());
  CUDF_TEST_EXPECT_TABLES_EQUAL(cudf::unpack(expected), cudf::unpack(decoded), stream);
}

void expect_split_round_trip(cudf::table_view const& input,
                             std::vector<cudf::size_type> const& splits,
                             fused_for_options const& options,
                             cudf::memory_resources mr,
                             cuda::stream_ref stream)
{
  auto const expected =
    cudf::contiguous_split(input, std::span<cudf::size_type const>{splits}, stream);
  auto parts = cudf::detail::contiguous_split_fused_for(input, splits, stream, mr, options);
  ASSERT_EQ(parts.size(), expected.size());
  for (std::size_t i = 0; i < parts.size(); ++i) {
    expect_wire_layout(parts[i], stream);
    expect_decodes_to(expected[i].data, std::move(parts[i]), stream);
  }
}

// Allocations start filled with 0xAB, so a wire byte that the pack does not write keeps it.
rmm::mr::callback_memory_resource poisoned_resource(rmm::device_async_resource_ref upstream)
{
  return rmm::mr::callback_memory_resource{
    [upstream](
      cuda::stream_ref stream, std::size_t bytes, std::size_t alignment, void*) mutable -> void* {
      auto* ptr = upstream.allocate(stream, bytes, alignment);
      CUDF_CUDA_TRY(cudaMemsetAsync(ptr, 0xAB, bytes, stream.get()));
      return ptr;
    },
    [upstream](
      cuda::stream_ref stream, void* ptr, std::size_t bytes, std::size_t alignment, void*) mutable {
      upstream.deallocate(stream, ptr, bytes, alignment);
    }};
}

// Returns `rows` values `first + i % period`, with every `null_every`-th row null if positive.
template <typename T, typename Rep = T>
std::unique_ptr<cudf::column> sequence_column(cudf::size_type rows,
                                              std::type_identity_t<Rep> first,
                                              std::type_identity_t<Rep> period,
                                              cudf::size_type null_every = 0)
{
  auto const values = cudf::detail::make_counting_transform_iterator(
    0, [=](cudf::size_type i) { return static_cast<Rep>(first + static_cast<Rep>(i % period)); });
  if (null_every <= 0) {
    return cudf::test::fixed_width_column_wrapper<T, Rep>(values, values + rows).release();
  }
  return cudf::test::fixed_width_column_wrapper<T, Rep>(
           values, values + rows, cudf::test::iterators::nulls_at_multiples_of(null_every))
    .release();
}

template <typename Rep>
std::unique_ptr<cudf::column> decimal_column(
  cudf::size_type rows, Rep first, Rep period, int scale, cudf::size_type null_every)
{
  auto const values = cudf::detail::make_counting_transform_iterator(
    0, [=](cudf::size_type i) { return first + static_cast<Rep>(i % period); });
  return cudf::test::fixed_point_column_wrapper<Rep>(
           values,
           values + rows,
           cudf::test::iterators::nulls_at_multiples_of(null_every),
           numeric::scale_type{scale})
    .release();
}

// Returns rows of 0 to 12 bytes, with every `null_every`-th row null.
std::unique_ptr<cudf::column> strings_column(cudf::size_type rows, cudf::size_type null_every)
{
  auto const values = cudf::detail::make_counting_transform_iterator(
    0, [](cudf::size_type i) { return std::string(i % 13, static_cast<char>('a' + i % 26)); });
  return cudf::test::strings_column_wrapper(
           values, values + rows, cudf::test::iterators::nulls_at_multiples_of(null_every))
    .release();
}

std::unique_ptr<cudf::column> strings_from(std::vector<std::int32_t> const& offsets,
                                           void const* chars,
                                           std::size_t bytes)
{
  auto const stream       = cudf::get_default_stream();
  auto const* const begin = static_cast<char const*>(chars);
  auto column             = cudf::make_strings_column(
    static_cast<cudf::size_type>(offsets.size() - 1),
    cudf::test::fixed_width_column_wrapper<std::int32_t>(offsets.begin(), offsets.end()).release(),
    cuda::device_buffer<char>(
      stream, cudf::get_current_device_resource_ref(), begin, begin + bytes),
    0,
    cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
  stream.sync();  // The characters are copied from host memory that the caller may release.
  return column;
}

std::vector<std::int32_t> row_offsets(cudf::size_type rows, std::int32_t row_bytes)
{
  std::vector<std::int32_t> offsets(rows + 1);
  for (cudf::size_type i = 0; i <= rows; ++i) {
    offsets[i] = i * row_bytes;
  }
  return offsets;
}

// Returns a strings column whose row `r` holds lanes `[r * lanes, (r + 1) * lanes)` of
// `lane_values`, as a fixed-width aggregation state travels.
std::unique_ptr<cudf::column> lanes_strings_column(std::vector<std::int64_t> const& lane_values,
                                                   int lanes)
{
  auto const rows = static_cast<cudf::size_type>(lane_values.size() / lanes);
  return strings_from(row_offsets(rows, lanes * static_cast<std::int32_t>(sizeof(std::int64_t))),
                      lane_values.data(),
                      lane_values.size() * sizeof(std::int64_t));
}

// Returns `rows` states of an average, `{count, overflow, lower and upper 64 bits of the sum}`,
// with every seventh sum negative.
std::vector<std::int64_t> average_states(std::size_t rows)
{
  std::vector<std::int64_t> lanes;
  for (std::size_t r = 0; r < rows; ++r) {
    auto const count = static_cast<std::int64_t>(1 + r % 30);
    auto const sum   = static_cast<std::int64_t>(100 * (r % 5'000)) * (r % 7 == 0 ? -1 : 1);
    lanes.insert(lanes.end(), {count, 0, sum, sum < 0 ? -1 : 0});
  }
  return lanes;
}

// Returns `rows` rows of two lanes: one that spans every 64-bit value, so it is stored raw, and
// one of 2 bits.
std::vector<std::int64_t> raw_lane_states(std::size_t rows)
{
  std::vector<std::int64_t> lanes;
  for (std::size_t r = 0; r < rows; ++r) {
    lanes.push_back(r % 2 == 0 ? std::numeric_limits<std::int64_t>::lowest()
                               : std::numeric_limits<std::int64_t>::max());
    lanes.push_back(static_cast<std::int64_t>(r % 3));
  }
  return lanes;
}

struct payload_case {
  std::string name;
  std::shared_ptr<cudf::table> owner;
  cudf::table_view view;
};

template <typename... Columns>
payload_case make_case(std::string name, Columns&&... columns)
{
  std::vector<std::unique_ptr<cudf::column>> list;
  (list.push_back(std::move(columns)), ...);
  auto owner = std::make_shared<cudf::table>(std::move(list));
  return payload_case{std::move(name), owner, owner->view()};
}

payload_case sliced_case(payload_case const& source)
{
  auto const rows = source.view.num_rows();
  return payload_case{
    "sliced_" + source.name, source.owner, cudf::slice(source.view, {17, rows - 19}).front()};
}

// Tables that cover each kind of buffer a pack plans: encodable and raw fixed-width data, validity
// with and without a bit shift, strings and lists (offsets), struct and dictionary children, and
// tables without columns, rows, or more than one row.
std::vector<payload_case> payload_cases()
{
  // An odd row count leaves odd value counts in the last tiles.
  constexpr cudf::size_type rows = 5'001;
  std::vector<payload_case> cases;
  cases.push_back(make_case(
    "fixed_width",
    sequence_column<std::int16_t>(rows, -100, 200),
    sequence_column<std::int32_t>(rows, -30'000, 60'000),
    sequence_column<std::int64_t>(rows, 4'000'000'000LL, 1'000),
    sequence_column<std::uint16_t>(rows, 7, 50),
    sequence_column<std::uint32_t>(rows, 70'000, 300),
    sequence_column<std::uint64_t>(rows, 1ULL << 40, 5'000),
    sequence_column<cudf::timestamp_ms, cudf::timestamp_ms::rep>(rows, 1'700'000'000'000LL, 86),
    sequence_column<cudf::duration_D, cudf::duration_D::rep>(rows, -3, 9),
    sequence_column<float, std::int32_t>(rows, -500, 1'000),
    sequence_column<bool, std::int8_t>(rows, 0, 2),
    sequence_column<std::int64_t>(rows, -9'000'000'000LL, rows),
    sequence_column<std::int64_t>(rows, std::numeric_limits<std::int64_t>::lowest(), 1),
    // The largest value, then the lowest, which span every 64-bit value.
    sequence_column<std::int64_t, std::uint64_t>(
      rows, std::numeric_limits<std::int64_t>::max(), 2)));
  cases.push_back(make_case("nullable_and_decimal",
                            sequence_column<std::int64_t>(rows, -4'000'000, 4'000, 7),
                            sequence_column<std::int32_t>(rows, 10, 100, 3),
                            sequence_column<std::int64_t>(rows, 5, 10, 1),
                            decimal_column<std::int32_t>(rows, -50'000, 4'000, -2, 5),
                            decimal_column<std::int64_t>(rows, -5'000'000'000'000LL, 20'000, -4, 9),
                            decimal_column<__int128_t>(rows, 1, 77, -10, 4)));
  cases.push_back(sliced_case(cases.back()));
  cases.push_back(make_case("strings",
                            strings_column(rows, 6),
                            sequence_column<std::int64_t>(rows, 123'456'789LL, 2'048, 10)));
  cases.push_back(sliced_case(cases.back()));
  cases.push_back(make_case("fixed_width_strings",
                            lanes_strings_column(average_states(rows), 4),
                            lanes_strings_column(raw_lane_states(rows), 2),
                            sequence_column<std::int64_t>(rows, 77, 1'000)));
  cases.push_back(sliced_case(cases.back()));
  {
    constexpr auto list_rows = rows / 5 * 5;
    cudf::test::lists_column_wrapper<std::int32_t> lists{{1, 2, 3}, {}, {4}, {5, 6}, {70'000}};
    auto repeated = cudf::repeat(cudf::table_view{{lists}}, list_rows / 5)->release();
    cases.push_back(make_case(
      "lists", std::move(repeated.front()), sequence_column<std::int32_t>(list_rows, 1, 3)));
    cases.push_back(sliced_case(cases.back()));
  }
  {
    std::vector<std::unique_ptr<cudf::column>> children;
    children.push_back(sequence_column<std::int64_t>(rows, 9'000'000'000LL, 512));
    children.push_back(sequence_column<std::int32_t>(rows, -5, 11, 4));
    auto const valid = cudf::test::iterators::nulls_at_multiples_of(8);
    cases.push_back(make_case("struct",
                              cudf::test::structs_column_wrapper(
                                std::move(children), std::vector<bool>(valid, valid + rows))
                                .release(),
                              sequence_column<std::int16_t>(rows, 1'000, 30)));
    cases.push_back(sliced_case(cases.back()));
  }
  auto const keys = sequence_column<std::int64_t>(rows, 1'000'000, 50, 12);
  cases.push_back(make_case("dictionary",
                            cudf::dictionary::encode(keys->view()),
                            sequence_column<std::int32_t>(rows, 0, 5)));
  cases.push_back(sliced_case(cases.back()));
  cases.push_back(
    make_case("single_row", sequence_column<std::int64_t>(1, 42, 1), strings_column(1, 2)));
  cases.push_back(make_case("empty", sequence_column<std::int64_t>(0, 0, 1), strings_column(0, 2)));
  cases.push_back(
    payload_case{"no_columns", nullptr, cudf::table_view{std::vector<cudf::column_view>{}, 7}});
  return cases;
}

}  // namespace

struct FusedForTest : public cudf::test::BaseFixtureWithHarness {};

TEST_F(FusedForTest, RoundTripsEveryKindOfBuffer)
{
  auto poisoned = poisoned_resource(cudf::get_current_device_resource_ref());
  for (auto const& test_case : payload_cases()) {
    auto const rows = test_case.view.num_rows();
    for (auto const layout : layouts) {
      for (auto const tile_bytes : tile_sizes) {
        SCOPED_TRACE(test_case.name + "/" + layout_name(layout) + "/" + std::to_string(tile_bytes));
        auto const options = fused_for_options{tile_bytes, layout};
        auto packed = cudf::detail::pack_fused_for(test_case.view, stream(), poisoned, options);
        expect_wire_layout(packed, stream());
        // A split at the last row keeps every row in its first partition, which equals the pack.
        std::vector<cudf::size_type> const all_rows{rows};
        auto split = cudf::detail::contiguous_split_fused_for(
          test_case.view, all_rows, stream(), poisoned, options);
        expect_same_payload(packed, split.front(), stream());
        expect_decodes_to(cudf::pack(test_case.view, stream()), std::move(packed), stream());
        // Each partition's offsets start at zero, and the last partition is empty.
        expect_split_round_trip(
          test_case.view, {rows / 3, rows / 2, rows / 2}, options, poisoned, stream());
      }
    }
  }
}

TEST_F(FusedForTest, NarrowsEachTileToItsRange)
{
  // Each column alternates two values, so every tile needs `bits` bits, or `bytes` whole bytes.
  struct width_case {
    std::unique_ptr<cudf::column> column;
    int bits;
    int bytes;
  };
  std::vector<width_case> cases;
  auto const add = [&](auto first, auto second, int bits, int bytes) {
    auto const values = cudf::detail::make_counting_transform_iterator(
      0, [=](cudf::size_type i) { return i % 2 == 0 ? first : second; });
    cases.push_back(
      {cudf::test::fixed_width_column_wrapper<decltype(first)>(values, values + 10'000).release(),
       bits,
       bytes});
  };
  add(std::int16_t{-10}, std::int16_t{21}, 5, 1);
  add(std::int16_t{-30'000}, std::int16_t{30'000}, 16, 2);
  add(std::int32_t{-30'000}, std::int32_t{30'000}, 16, 2);
  add(std::int32_t{-50'000}, std::int32_t{50'000}, 17, 4);
  add(std::int64_t{-1'000'000'000}, std::int64_t{1'000'000'000}, 31, 4);
  add(std::int64_t{-2'000'000'000'000}, std::int64_t{-900'488'372'225}, 40, 8);
  add(std::int64_t{-8'000'000'000'000}, std::int64_t{-8'000'000'000'000}, 0, 1);
  add(std::numeric_limits<std::int64_t>::lowest(), std::numeric_limits<std::int64_t>::max(), 64, 8);

  for (auto const& test_case : cases) {
    cudf::table_view const input{{test_case.column->view()}};
    auto const value_bytes = static_cast<int>(cudf::size_of(test_case.column->type()));
    for (auto const layout : layouts) {
      SCOPED_TRACE(std::to_string(test_case.bits) + " bits/" + layout_name(layout));
      auto packed = cudf::detail::pack_fused_for(
        input, stream(), cudf::get_current_device_resource_ref(), {32 * 1024, layout});
      auto const bitpacked =
        layout == fused_for_layout::bitpacked && test_case.bits < value_bytes * CHAR_BIT;
      for (auto const& segment : descriptors_of(packed, stream())) {
        EXPECT_EQ(segment.logical_width, value_bytes);
        EXPECT_EQ(segment.layout, bitpacked ? layout : fused_for_layout::byte_aligned);
        auto const bytes = layout == fused_for_layout::bitpacked ? value_bytes : test_case.bytes;
        EXPECT_EQ(segment.wire_width, bitpacked ? test_case.bits : bytes);
      }
      expect_decodes_to(cudf::pack(input, stream()), std::move(packed), stream());
    }
  }
}

template <typename T>
struct FusedForTypedTest : public cudf::test::BaseFixture {};

TYPED_TEST_SUITE(FusedForTypedTest, cudf::test::FixedWidthTypes);

TYPED_TEST(FusedForTypedTest, NarrowsIntegerBackedTypes)
{
  // Integer storage of two to eight bytes is narrowed. Bytes, booleans, floating point, and
  // 128-bit decimals stay raw.
  auto const values = cudf::detail::make_counting_transform_iterator(
    0, [](cudf::size_type i) { return static_cast<std::int32_t>(i % 100); });
  auto const column =
    cudf::test::fixed_width_column_wrapper<TypeParam, std::int32_t>(values, values + 1'000)
      .release();
  auto const type = column->type();
  auto const narrowed =
    cudf::size_of(type) >= 2 && cudf::size_of(type) <= 8 && !cudf::is_floating_point(type);
  auto const stream = cudf::test::get_default_stream();
  cudf::table_view const input{{column->view()}};
  for (auto const layout : layouts) {
    SCOPED_TRACE(layout_name(layout));
    auto packed = cudf::detail::pack_fused_for(
      input, stream, cudf::get_current_device_resource_ref(), {1024, layout});
    auto const encoded =
      count_segments(packed, stream, [](auto const& segment) { return segment.is_encoded(); });
    EXPECT_EQ(encoded, narrowed ? packed.segment_count : 0);
    expect_decodes_to(cudf::pack(input, stream), std::move(packed), stream);
  }
}

TEST_F(FusedForTest, PackingTheSameInputGivesIdenticalWireBytes)
{
  // Enough tiles that blocks finish in a different order from one launch to the next.
  constexpr cudf::size_type rows = 1'048'576;
  auto const values              = cudf::detail::make_counting_transform_iterator(
    0, [](cudf::size_type i) { return std::int64_t{1} << (i % 40); });
  cudf::test::fixed_width_column_wrapper<std::int64_t> const encoded(values, values + rows);
  auto const raw = sequence_column<float, std::int32_t>(rows, 0, rows);
  cudf::table_view const input{{encoded, raw->view()}};
  auto const options = fused_for_options{1024, fused_for_layout::bitpacked};
  auto const mr      = cudf::get_current_device_resource_ref();
  std::vector<cudf::size_type> const splits{rows / 4, rows / 2};

  auto const first_pack = cudf::detail::pack_fused_for(input, stream(), mr, options);
  auto const first_split =
    cudf::detail::contiguous_split_fused_for(input, splits, stream(), mr, options);
  for (int repeat = 0; repeat < 3; ++repeat) {
    SCOPED_TRACE(repeat);
    expect_same_payload(
      cudf::detail::pack_fused_for(input, stream(), mr, options), first_pack, stream());
    auto const split =
      cudf::detail::contiguous_split_fused_for(input, splits, stream(), mr, options);
    ASSERT_EQ(split.size(), first_split.size());
    for (std::size_t partition = 0; partition < split.size(); ++partition) {
      expect_same_payload(split[partition], first_split[partition], stream());
    }
  }
}

TEST_F(FusedForTest, DecodeReleasesTheWireBufferOnItsStream)
{
  rmm::cuda_stream producer;
  rmm::cuda_stream consumer;
  cuda::stream_ref const producer_ref = producer;
  cuda::stream_ref const consumer_ref = consumer;
  auto const column                   = sequence_column<std::int64_t>(16'384, 7'000'000, 1'024);
  cudf::table_view const input{{column->view()}};
  auto packed = cudf::detail::pack_fused_for(input, producer_ref, resources());
  producer.synchronize();
  EXPECT_EQ(static_cast<std::size_t>(harness().output_mr().get_bytes_counter().value),
            packed.wire_data->capacity());

  // The decode takes the payload, so its wire buffer is released after the decode on the decode's
  // stream instead of staying with the caller.
  auto const expected = cudf::pack(input, consumer_ref);
  expect_decodes_to(expected, std::move(packed), consumer_ref);
  consumer.synchronize();
  EXPECT_EQ(harness().output_mr().get_bytes_counter().value, 0);
}

TEST_F(FusedForTest, UsesTheGivenResources)
{
  constexpr cudf::size_type rows = 100'000;
  cudf::table const owner{[] {
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(sequence_column<std::int64_t>(rows, -4'000'000, 4'000, 7));
    columns.push_back(sequence_column<std::int32_t>(rows, 10, 100));
    columns.push_back(decimal_column<std::int64_t>(rows, 1, 999, -2, 3));
    return columns;
  }()};
  auto const input = cudf::slice(owner.view(), {33, 99'000}).front();
  {
    auto packed = cudf::detail::pack_fused_for(input, stream(), resources());
    // The partition is planned on the host: its only temporary is the device copy of the plan, and
    // its only output is the wire buffer.
    EXPECT_EQ(harness().temporary_mr().get_allocations_counter().total, 1);
    EXPECT_EQ(harness().output_mr().get_allocations_counter().total, 1);
    expect_decodes_to(cudf::pack(input, stream()), std::move(packed), stream());
  }
  std::vector<cudf::size_type> const splits{rows / 2};
  auto const parts = cudf::detail::contiguous_split_fused_for(input, splits, stream(), resources());
  std::size_t wire_capacity = 0;
  for (auto const& part : parts) {
    wire_capacity += part.wire_data->capacity();
  }
  harness().expect_resource_usage(wire_capacity,
                                  {cudf::test::output_allocation_expectation::AT_LEAST_LIVE,
                                   cudf::test::temporary_allocation_expectation::SOME},
                                  stream());
}

TEST_F(FusedForTest, PacksATableWithoutColumnsOrRows)
{
  auto const packed = cudf::detail::pack_fused_for(cudf::table_view{}, stream(), mr());
  EXPECT_EQ(packed.segment_count, 0);
  EXPECT_EQ(packed.logical_data_size, 0);
  EXPECT_EQ(packed.wire_data->size(), 0);
}

TEST_F(FusedForTest, RejectsInvalidOptions)
{
  cudf::test::fixed_width_column_wrapper<std::int64_t> column({1, 2, 3, 4, 5});
  cudf::table_view const input{{column}};
  for (std::size_t const tile_bytes : {512, 1536, 64 * 1024}) {
    EXPECT_THROW(cudf::detail::pack_fused_for(input, stream(), mr(), {tile_bytes}),
                 cudf::logic_error);
  }
  auto options   = fused_for_options{};
  options.layout = static_cast<fused_for_layout>(std::numeric_limits<std::uint8_t>::max());
  EXPECT_THROW(cudf::detail::pack_fused_for(input, stream(), mr(), options), cudf::logic_error);
}

TEST_F(FusedForTest, RejectsMalformedEnvelope)
{
  cudf::test::fixed_width_column_wrapper<std::int64_t> column({1, 2, 3, 4, 5});
  cudf::table_view const input{{column}};
  std::vector<std::function<void(fused_for_packed_columns&)>> const corruptions{
    [](auto& payload) {
      payload.segment_count = payload.wire_data->size() / sizeof(fused_for_segment) + 1;
    },
    [](auto& payload) { payload.segment_count = 0; },
    [](auto& payload) { payload.metadata.reset(); },
    [](auto& payload) { payload.wire_data.reset(); }};
  for (auto const& corrupt : corruptions) {
    auto packed = cudf::detail::pack_fused_for(input, stream(), mr());
    corrupt(packed);
    EXPECT_THROW(cudf::detail::decode_fused_for(std::move(packed), stream(), mr()),
                 cudf::logic_error);
  }
}

TEST_F(FusedForTest, NarrowsStringsColumns)
{
  constexpr cudf::size_type rows = 20'000;
  auto const one_width           = lanes_strings_column(average_states(rows), 4);
  auto const varying             = strings_column(rows, 9);
  std::size_t byte_aligned_wire  = 0;
  for (auto const layout : layouts) {
    SCOPED_TRACE(layout_name(layout));
    auto const options = fused_for_options{32 * 1024, layout};
    // Rows of one width are stored as lanes, and their offsets, which grow by that width, as a
    // step.
    auto packed =
      cudf::detail::pack_fused_for(cudf::table_view{{one_width->view()}}, stream(), mr(), options);
    EXPECT_GT(count_segments(packed, stream(), has_layout(fused_for_layout::lanes, 4)), 0);
    EXPECT_GT(count_segments(packed, stream(), has_layout(fused_for_layout::linear)), 0);
    // The count, overflow, and sign lanes need at most 5, 0, and 1 bits, and the sum at most 20.
    EXPECT_LT(packed.wire_data->size() * 4, packed.logical_data_size);
    if (layout == fused_for_layout::byte_aligned) {
      byte_aligned_wire = packed.wire_data->size();
    } else {
      EXPECT_LT(packed.wire_data->size(), byte_aligned_wire);
    }
    // The offsets of rows of 0 to 12 bytes need far fewer than 32 bits within a tile.
    packed =
      cudf::detail::pack_fused_for(cudf::table_view{{varying->view()}}, stream(), mr(), options);
    EXPECT_GT(count_segments(packed,
                             stream(),
                             [](auto const& segment) {
                               return segment.logical_width == sizeof(std::int32_t) &&
                                      segment.is_encoded() &&
                                      segment.layout != fused_for_layout::linear;
                             }),
              0);
  }
}

TEST_F(FusedForTest, LaneCountsAndRawLanesRoundTrip)
{
  constexpr std::size_t rows = 3'000;
  // Rows of 8, 16, 32, or 64 bytes become lanes. 24-byte rows do not divide a tile, and 72-byte
  // rows are wider than eight lanes, so both stay raw. Lane 0 spans every 64-bit value, so it is
  // stored raw, and rows of that lane alone stay raw.
  for (int const lanes : {1, 2, 3, 4, 8, 9}) {
    std::vector<std::int64_t> values(rows * lanes);
    for (std::size_t i = 0; i < values.size(); ++i) {
      auto const lane = static_cast<int>(i % lanes);
      values[i]       = lane != 0
                          ? static_cast<std::int64_t>((i * 2'654'435'761ULL) % (1ULL << (lane * 6)))
                        : (i / lanes) % 2 == 0 ? std::numeric_limits<std::int64_t>::lowest()
                                               : std::numeric_limits<std::int64_t>::max();
    }
    auto const column = lanes_strings_column(values, lanes);
    cudf::table_view const input{{column->view()}};
    for (auto const layout : layouts) {
      SCOPED_TRACE(std::to_string(lanes) + " lanes/" + layout_name(layout));
      auto packed = cudf::detail::pack_fused_for(input, stream(), mr(), {1024, layout});
      auto const lanes_segments =
        count_segments(packed, stream(), has_layout(fused_for_layout::lanes, lanes));
      EXPECT_EQ(lanes_segments > 0, lanes == 2 || lanes == 4 || lanes == 8);
      expect_decodes_to(cudf::pack(input, stream()), std::move(packed), stream());
    }
  }
}

TEST_F(FusedForTest, LanesAreCheckedForEveryTile)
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
  auto const column = strings_from(offsets, chars.data(), chars.size());
  cudf::table_view const input{{column->view()}};
  auto const options = fused_for_options{1024, fused_for_layout::bitpacked};
  auto packed        = cudf::detail::pack_fused_for(input, stream(), mr(), options);
  // 1024-byte tiles hold 32 rows, so the rows before the long one fill 62 lanes tiles.
  EXPECT_EQ(count_segments(packed, stream(), has_layout(fused_for_layout::lanes, 4)),
            long_row / 32);
  expect_decodes_to(cudf::pack(input, stream()), std::move(packed), stream());
  expect_split_round_trip(input, {long_row - 5, long_row + 3}, options, mr(), stream());
}

TEST_F(FusedForTest, LanesReadCharactersAtAnyAlignment)
{
  constexpr cudf::size_type rows = 2'000;
  auto const lane_values         = average_states(rows);
  auto const offsets             = row_offsets(rows, 32);
  cudf::test::fixed_width_column_wrapper<std::int32_t> const offsets_column(offsets.begin(),
                                                                            offsets.end());
  for (std::size_t const misalignment : {1, 3, 4}) {
    SCOPED_TRACE(misalignment);
    // The characters begin `misalignment` bytes into an allocation, as a view may point them.
    rmm::device_buffer chars(lane_values.size() * sizeof(std::int64_t) + misalignment, stream());
    CUDF_CUDA_TRY(cudaMemcpyAsync(static_cast<std::uint8_t*>(chars.data()) + misalignment,
                                  lane_values.data(),
                                  lane_values.size() * sizeof(std::int64_t),
                                  cudaMemcpyDefault,
                                  stream().get()));
    cudf::column_view const strings{cudf::data_type{cudf::type_id::STRING},
                                    rows,
                                    static_cast<std::uint8_t const*>(chars.data()) + misalignment,
                                    nullptr,
                                    0,
                                    0,
                                    {offsets_column}};
    cudf::table_view const input{{strings}};
    auto packed = cudf::detail::pack_fused_for(input, stream(), mr());
    EXPECT_GT(count_segments(packed, stream(), has_layout(fused_for_layout::lanes, 4)), 0);
    expect_decodes_to(cudf::pack(input, stream()), std::move(packed), stream());
  }
}
