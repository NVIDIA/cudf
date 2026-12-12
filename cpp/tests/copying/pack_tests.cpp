/*
 * SPDX-FileCopyrightText: Copyright (c) 2021-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <tests/copying/slice_tests.cuh>
#include <tests/io/compression_common.hpp>

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/iterator_utilities.hpp>
#include <cudf_test/memory_resource_utilities.hpp>
#include <cudf_test/table_utilities.hpp>

#include <cudf/column/column_factories.hpp>
#include <cudf/contiguous_split.hpp>
#include <cudf/copying.hpp>
#include <cudf/detail/utilities/host_vector.hpp>
#include <cudf/detail/utilities/vector_factories.hpp>
#include <cudf/dictionary/encode.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/utilities/pinned_memory.hpp>

#include <rmm/mr/statistics_resource_adaptor.hpp>

#include <cuda/memory_resource>
#include <cuda/stream>

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <vector>

// Size of the serialized table header that precedes the column entries in the
// packed metadata buffer: version + num_columns + num_rows + pad, four 4-byte fields.
// Must match `serialized_table_header` in cpp/src/copying/pack.cpp.
auto constexpr metadata_header_size = 4 * sizeof(cudf::size_type);

namespace cx = cudf::experimental;

namespace {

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
std::vector<compressed_region_entry> read_region_entries(std::vector<uint8_t> const& metadata)
{
  uint32_t num_regions = 0;
  std::memcpy(&num_regions, metadata.data() + sizeof(int32_t), sizeof(num_regions));
  std::vector<compressed_region_entry> entries(num_regions);
  std::memcpy(entries.data(), metadata.data() + 32, num_regions * sizeof(compressed_region_entry));
  return entries;
}

constexpr std::array all_codecs{cx::pack_compression::none,
                                cx::pack_compression::cascaded,
                                cx::pack_compression::zstd,
                                cx::pack_compression::snappy};

cx::pack_options make_options(cx::pack_compression compression)
{
  cx::pack_options options;
  options.compression = compression;
  return options;
}

enum class destination_kind { device, pinned, pageable };

std::span<uint8_t> as_span(rmm::device_buffer& buffer)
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

packed_output pack_to(cx::pack_plan const& plan,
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

packed_output pack_to_device(cx::pack_plan const& plan)
{
  return pack_to(plan, destination_kind::device);
}

void expect_materializes_to(cudf::table_view const& expected,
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

}  // namespace

struct PackUnpackTest : public cudf::test::BaseFixture {
  void verify_column_metadata(cudf::column_view const& col,
                              cudf::packed_metadata_view::column_view const& meta)
  {
    EXPECT_EQ(meta.type(), col.type());
    EXPECT_EQ(meta.num_rows(), col.size());
    EXPECT_EQ(meta.null_count(), col.null_count());
    EXPECT_EQ(meta.num_children(), col.num_children());
    for (cudf::size_type i = 0; i < col.num_children(); i++) {
      verify_column_metadata(col.child(i), meta.child(i));
    }
  }

  void verify_metadata(cudf::table_view const& t, cudf::packed_columns const& packed)
  {
    auto view = cudf::packed_metadata_view(*packed.metadata);
    EXPECT_EQ(view.num_columns(), t.num_columns());
    EXPECT_EQ(view.num_rows(), t.num_rows());
    for (cudf::size_type i = 0; i < t.num_columns(); i++) {
      verify_column_metadata(t.column(i), view.column(i));
    }
  }

  void verify_prepared_round_trip(cudf::table_view const& input,
                                  std::vector<uint8_t> const& expected_metadata)
  {
    cx::pack_options options;
    options.staging_buffer_bytes = 1024 * 1024;
    for (auto const compression : {cx::pack_compression::none,
                                   cx::pack_compression::automatic,
                                   cx::pack_compression::cascaded,
                                   cx::pack_compression::zstd,
                                   cx::pack_compression::snappy}) {
      options.compression = compression;
      auto const plan     = cx::prepare_pack(input, options);
      for (auto const kind :
           {destination_kind::device, destination_kind::pinned, destination_kind::pageable}) {
        SCOPED_TRACE(static_cast<int>(compression));
        SCOPED_TRACE(static_cast<int>(kind));
        cudf::test::memory_resource_test_harness pack_harness;
        auto const packed = pack_to(plan, kind, &pack_harness);
        EXPECT_LE(packed.result.payload_bytes, plan.sizes().payload_bytes);
        EXPECT_LE(pack_harness.temporary_mr().get_bytes_counter().peak, plan.sizes().scratch_bytes);
        // Table comparisons do not check the null counts of children, but the metadata records
        // them.
        if (compression == cx::pack_compression::none) {
          EXPECT_EQ(packed.result.metadata, expected_metadata);
        }
        cudf::test::memory_resource_test_harness materialize_harness;
        expect_materializes_to(input, packed.view(), &materialize_harness);
        EXPECT_LE(materialize_harness.temporary_mr().get_bytes_counter().peak,
                  cx::materialize_scratch_bytes(packed.view()));
      }
    }
  }

  void run_test(cudf::table_view const& t)
  {
    // verify pack/unpack works
    auto packed   = cudf::pack(t);
    auto unpacked = cudf::unpack(packed);
    CUDF_TEST_EXPECT_TABLES_EQUAL(t, unpacked);

    // verify packed_metadata_view matches the unpacked table (which reflects
    // the compacted sizes stored in the packed metadata, not the original sliced sizes)
    verify_metadata(unpacked, packed);

    // verify packed_size returns the correct size
    EXPECT_EQ(cudf::packed_size(t), packed.gpu_data->size());

    // verify pack_metadata itself works
    auto metadata = cudf::pack_metadata(
      unpacked, reinterpret_cast<uint8_t const*>(packed.gpu_data->data()), packed.gpu_data->size());
    EXPECT_EQ(metadata.size(), packed.metadata->size());
    EXPECT_EQ(
      std::equal(metadata.data(), metadata.data() + metadata.size(), packed.metadata->data()),
      true);

    if (auto const chunked_metadata = cudf::chunked_pack::create(t, 1024 * 1024)->build_metadata();
        chunked_metadata != nullptr) {
      EXPECT_EQ(*chunked_metadata, *packed.metadata);
    }
    verify_prepared_round_trip(t, *packed.metadata);
  }
  void run_test(std::vector<cudf::column_view> const& t) { run_test(cudf::table_view{t}); }
};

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

TEST_F(ExperimentalPackUnpackTest, PackIntoHost)
{
  cudf::test::fixed_width_column_wrapper<int64_t> numbers({10, 20, 30, 40, 50},
                                                          {true, true, false, true, true});
  cudf::test::strings_column_wrapper strings({"mapped", "pinned", "host", "destination", "buffer"});
  auto const input = cudf::table_view{{numbers, strings}};

  for (auto const compression : all_codecs) {
    auto const plan = cx::prepare_pack(input, make_options(compression));
    for (auto const kind : {destination_kind::pinned, destination_kind::pageable}) {
      SCOPED_TRACE(static_cast<int>(compression));
      SCOPED_TRACE(static_cast<int>(kind));
      auto packed = pack_to(plan, kind);
      if (compression == cx::pack_compression::none && kind == destination_kind::pinned) {
        CUDF_TEST_EXPECT_TABLES_EQUAL(input, cx::unpack_view(packed.view()));
      }
      auto const materialized = cx::materialize(packed.view());
      // A pageable payload may be released as soon as materialize returns.
      std::fill(packed.pageable.begin(), packed.pageable.end(), 0xff);
      CUDF_TEST_EXPECT_TABLES_EQUAL(input, materialized->view());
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

TEST_F(ExperimentalPackUnpackTest, UnpackViewPageablePayload)
{
  cudf::test::fixed_width_column_wrapper<int32_t> numbers({1, 2, 3});
  auto const input  = cudf::table_view{{numbers}};
  auto const packed = pack_to(cx::prepare_pack(input, make_options(cx::pack_compression::none)),
                              destination_kind::pageable);
  int device        = 0;
  int access        = 0;
  CUDF_CUDA_TRY(cudaGetDevice(&device));
  CUDF_CUDA_TRY(cudaDeviceGetAttribute(&access, cudaDevAttrPageableMemoryAccess, device));
  if (access != 0) {
    CUDF_TEST_EXPECT_TABLES_EQUAL(input, cx::unpack_view(packed.view()));
  } else {
    EXPECT_THROW(cx::unpack_view(packed.view()), cudf::logic_error);
  }
}

TEST_F(ExperimentalPackUnpackTest, UnpackViewTruncatedPayload)
{
  cudf::test::fixed_width_column_wrapper<int32_t> numbers({1, 2, 3, 4, 5});
  cudf::test::strings_column_wrapper strings({"a", "truncated", "payload"});
  for (auto const& input : {cudf::table_view{{numbers}}, cudf::table_view{{strings}}}) {
    auto const packed =
      pack_to_device(cx::prepare_pack(input, make_options(cx::pack_compression::none)));
    auto view = packed.view();
    CUDF_TEST_EXPECT_TABLES_EQUAL(input, cx::unpack_view(view));
    view.payload = view.payload.first(view.payload.size() / 4);
    EXPECT_THROW(cx::unpack_view(view), cudf::logic_error);
  }
}

TEST_F(ExperimentalPackUnpackTest, MaterializeOversizedUncompressedPayload)
{
  cudf::test::fixed_width_column_wrapper<int32_t> numbers({1, 2, 3, 4, 5});
  auto const input  = cudf::table_view{{numbers}};
  auto const plan   = cx::prepare_pack(input, make_options(cx::pack_compression::none));
  auto const stream = cudf::get_default_stream();
  rmm::device_buffer buffer(plan.sizes().payload_bytes + 4096, stream);
  auto const result = cx::pack_into(plan, as_span(buffer));
  auto const view   = cx::packed_data_view{
    result.metadata, {static_cast<uint8_t const*>(buffer.data()), buffer.size()}};
  auto materialized = cx::materialize(view);
  CUDF_TEST_EXPECT_TABLES_EQUAL(input, materialized->view());
  auto columns = materialized->release();
  EXPECT_EQ(columns.front()->release().data->size(), 5 * sizeof(int32_t));
}

TEST_F(ExperimentalPackUnpackTest, MaterializeColumnSubset)
{
  cudf::test::fixed_width_column_wrapper<int32_t> numbers({1, 2, 3, 4, 5, 6},
                                                          {true, false, true, true, true, true});
  cudf::test::strings_column_wrapper strings({"a", "", "ccc", "dddd", "e", "ff"},
                                             {true, true, false, true, true, true});
  cudf::test::lists_column_wrapper<int64_t> lists{{1, 2}, {}, {3}, {4, 5, 6}, {7}, {8}};
  cudf::test::fixed_width_column_wrapper<int16_t> member({1, 2, 3, 4, 5, 6});
  cudf::test::structs_column_wrapper structs({member});
  auto const input = cudf::table_view{{numbers, strings, lists, structs}};
  std::vector<std::vector<cudf::size_type>> const selections{{2, 0}, {1, 1}, {3}, {}};
  // Kernel copies of small transfers must not read pageable payloads, which some devices cannot.
  auto const previous_threshold = cudf::get_kernel_pinned_copy_threshold();
  cudf::set_kernel_pinned_copy_threshold(1024 * 1024);

  // Zstd decompresses like Snappy, and pinned payloads are read in place like device ones.
  for (auto const compression :
       {cx::pack_compression::none, cx::pack_compression::cascaded, cx::pack_compression::snappy}) {
    auto const plan = cx::prepare_pack(input, make_options(compression));
    for (auto const kind : {destination_kind::device, destination_kind::pageable}) {
      SCOPED_TRACE(static_cast<int>(compression));
      SCOPED_TRACE(static_cast<int>(kind));
      auto const packed = pack_to(plan, kind);
      for (auto const& selection : selections) {
        auto const materialized = cx::materialize(packed.view(), selection);
        ASSERT_EQ(materialized->num_columns(), static_cast<cudf::size_type>(selection.size()));
        EXPECT_EQ(materialized->num_rows(), input.num_rows());
        if (!selection.empty()) {
          CUDF_TEST_EXPECT_TABLES_EQUAL(input.select(selection), materialized->view());
        }
      }
      if (kind != destination_kind::device) { continue; }
      for (auto const index : {-1, input.num_columns()}) {
        EXPECT_THROW(cx::materialize(packed.view(), std::vector<cudf::size_type>{index}),
                     std::out_of_range);
      }
    }
  }
  cudf::set_kernel_pinned_copy_threshold(previous_threshold);
}

TEST_F(ExperimentalPackUnpackTest, MaterializeSparseColumnSubset)
{
  // An incompressible middle column makes a pageable subset upload disjoint byte ranges. The first
  // column is stored raw with an odd length, and Cascaded requires aligned input for the last one.
  constexpr cudf::size_type num_rows = 512 * 1024 + 3;
  auto const noise                   = cudf::detail::make_counting_transform_iterator(
    0, [](int64_t i) { return (i * 2654435761) ^ (i << 17) ^ (i >> 5); });
  auto const runs = cudf::detail::make_counting_transform_iterator(
    0, [](int64_t i) { return (i / 3) % 7 + (i / 1000) * 1000; });
  cudf::test::fixed_width_column_wrapper<int8_t> first(noise, noise + num_rows);
  cudf::test::fixed_width_column_wrapper<int64_t> second(noise, noise + num_rows);
  cudf::test::fixed_width_column_wrapper<int64_t> third(runs, runs + num_rows);
  auto const input = cudf::table_view{{first, second, third}};
  std::vector<cudf::size_type> const selection{2, 0};

  for (auto const compression :
       {cx::pack_compression::none, cx::pack_compression::cascaded, cx::pack_compression::snappy}) {
    SCOPED_TRACE(static_cast<int>(compression));
    auto packed =
      pack_to(cx::prepare_pack(input, make_options(compression)), destination_kind::pageable);
    auto const materialized = cx::materialize(packed.view(), selection);
    std::fill(packed.pageable.begin(), packed.pageable.end(), 0xff);
    CUDF_TEST_EXPECT_TABLES_EQUAL(input.select(selection), materialized->view());
  }
}

TEST_F(ExperimentalPackUnpackTest, PackIntoRejectsInvalidDestination)
{
  cudf::test::fixed_width_column_wrapper<int32_t> col({1, 2, 3, 4});
  auto const plan  = cx::prepare_pack(cudf::table_view{{col}});
  auto const sizes = plan.sizes();
  ASSERT_GT(sizes.payload_bytes, 0);
  rmm::device_buffer destination(sizes.payload_bytes + sizes.payload_alignment,
                                 cudf::get_default_stream());
  auto const span = as_span(destination);
  EXPECT_THROW(cx::pack_into(plan, span.first(sizes.payload_bytes - 1)), std::invalid_argument);
  EXPECT_THROW(cx::pack_into(plan, span.subspan(1, sizes.payload_bytes)), std::invalid_argument);
}

TEST_F(ExperimentalPackUnpackTest, CompressExistingPackedColumns)
{
  cudf::test::fixed_width_column_wrapper<int32_t> numbers({31, 31, 31, 31, 31},
                                                          {true, false, true, true, true});
  cudf::test::strings_column_wrapper strings({"late", "compression", "after", "ordinary", "pack"});
  auto const input  = cudf::table_view{{numbers, strings}};
  auto const packed = cudf::pack(input);

  for (auto const compression : all_codecs) {
    SCOPED_TRACE(static_cast<int>(compression));
    auto const plan = cx::make_pack_plan_builder(packed, make_options(compression)).build();
    EXPECT_EQ(plan.sizes().uncompressed_payload_bytes, packed.gpu_data->size());
    auto const result = pack_to_device(plan);
    if (compression == cx::pack_compression::none) {
      EXPECT_EQ(result.result.payload_bytes, packed.gpu_data->size());
      CUDF_TEST_EXPECT_TABLES_EQUAL(input, cx::unpack_view(result.view()));
    }
    expect_materializes_to(input, result.view());
  }
}

TEST_F(ExperimentalPackUnpackTest, CompressContiguousSplitPartitions)
{
  constexpr cudf::size_type num_rows = 64 * 1024;
  auto const values =
    cudf::detail::make_counting_transform_iterator(0, [](int64_t i) { return (i / 16) % 1000; });
  cudf::test::fixed_width_column_wrapper<int64_t> numbers(
    values, values + num_rows, cudf::test::iterators::null_at(5));
  // Strings and lists are all empty in the partition [1000, 20000).
  auto const is_empty_row = [](cudf::size_type i) { return i >= 1000 && i < 20000; };
  auto const words        = cudf::detail::make_counting_transform_iterator(
    0, [&](int32_t i) { return is_empty_row(i) ? std::string{} : std::to_string(i % 100); });
  cudf::test::strings_column_wrapper strings(words, words + num_rows);
  std::vector<cudf::size_type> list_offsets(num_rows + 1, 0);
  for (cudf::size_type i = 0; i < num_rows; ++i) {
    list_offsets[i + 1] = list_offsets[i] + (is_empty_row(i) ? 0 : 2);
  }
  auto const elements =
    cudf::detail::make_counting_transform_iterator(0, [](int32_t i) { return i % 7; });
  auto lists = cudf::make_lists_column(
    num_rows,
    cudf::test::fixed_width_column_wrapper<cudf::size_type>(list_offsets.begin(),
                                                            list_offsets.end())
      .release(),
    cudf::test::fixed_width_column_wrapper<int32_t>(elements, elements + list_offsets.back())
      .release(),
    0,
    cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
  auto const members = cudf::detail::make_counting_transform_iterator(
    0, [](int32_t i) { return static_cast<int16_t>(i % 300); });
  cudf::test::fixed_width_column_wrapper<int16_t> member(members, members + num_rows);
  cudf::test::structs_column_wrapper structs({member}, cudf::test::iterators::null_at(30000));
  // contiguous_split copies the keys into every partition, including the empty one.
  auto const dictionary = cudf::dictionary::encode(strings);
  auto const input =
    cudf::table_view{{numbers, strings, lists->view(), structs, dictionary->view()}};

  std::vector<cudf::size_type> const splits{0, 1000, 20000, 20001, 50000};
  auto const partitions = cudf::contiguous_split(input, std::span<cudf::size_type const>{splits});
  auto const expected   = cudf::split(input, splits);
  ASSERT_EQ(partitions.size(), expected.size());
  for (std::size_t i = 0; i < partitions.size(); ++i) {
    SCOPED_TRACE(i);
    auto const plan =
      cx::make_pack_plan_builder(partitions[i].data, make_options(cx::pack_compression::cascaded))
        .build();
    auto const packed = pack_to_device(plan);
    if (expected[i].num_rows() > 0) {
      expect_materializes_to(expected[i], packed.view());
    } else {
      // Like cudf::pack, the empty partition packs no buffers, so its empty columns lose children.
      CUDF_TEST_EXPECT_TABLES_EQUIVALENT(expected[i], cx::materialize(packed.view())->view());
    }
  }

  // The strings of [1000, 20000) have no chars, so nothing may be copied into them.
  for (auto const compression : {cx::pack_compression::none, cx::pack_compression::cascaded}) {
    SCOPED_TRACE(static_cast<int>(compression));
    auto const plan =
      cx::make_pack_plan_builder(partitions[2].data, make_options(compression)).build();
    auto columns = cx::materialize(pack_to_device(plan).view())->release();
    EXPECT_EQ(columns[1]->release().data->size(), 0);
  }
}

TEST_F(ExperimentalPackUnpackTest, ExistingPackedColumnsRequireMatchingLayout)
{
  // Two columns stored in reverse order: the total size matches the planned layout, but the
  // buffer offsets do not.
  constexpr cudf::size_type num_rows = 64;
  constexpr std::size_t column_bytes = num_rows * sizeof(int32_t);
  auto const stream                  = cudf::get_default_stream();
  auto data = std::make_unique<rmm::device_buffer>(2 * column_bytes, stream);
  CUDF_CUDA_TRY(cudaMemsetAsync(data->data(), 0, data->size(), stream.get()));
  auto const* const base = static_cast<uint8_t const*>(data->data());
  auto const type        = cudf::data_type{cudf::type_id::INT32};
  auto const input =
    cudf::table_view{{cudf::column_view{type, num_rows, base + column_bytes, nullptr, 0},
                      cudf::column_view{type, num_rows, base, nullptr, 0}}};
  auto metadata =
    std::make_unique<std::vector<uint8_t>>(cudf::pack_metadata(input, base, data->size()));
  cudf::packed_columns const packed{std::move(metadata), std::move(data)};
  EXPECT_THROW(cx::make_pack_plan_builder(packed, make_options(cx::pack_compression::cascaded)),
               std::invalid_argument);

  // A quarter of the allocation ends before the second of the two padded string buffers, which
  // planning would read.
  cudf::test::strings_column_wrapper strings({"metadata", "past", "the", "allocation"});
  auto const full = cudf::pack(cudf::table_view{{strings}});
  cudf::packed_columns const truncated{
    std::make_unique<std::vector<uint8_t>>(*full.metadata),
    std::make_unique<rmm::device_buffer>(full.gpu_data->data(), full.gpu_data->size() / 4, stream)};
  EXPECT_THROW(cx::make_pack_plan_builder(truncated, make_options(cx::pack_compression::cascaded)),
               std::invalid_argument);
}

TEST_F(ExperimentalPackUnpackTest, CascadedUsesNativeTypedRegions)
{
  // One column of each type family Cascaded reinterprets as an integer type.
  constexpr cudf::size_type rows = 4096;
  auto const values =
    cudf::detail::make_counting_transform_iterator(0, [](int32_t i) { return i / 8 % 7; });
  auto const words = cudf::detail::make_counting_transform_iterator(
    0, [](int32_t i) { return std::to_string(i % 7); });
  cudf::test::fixed_width_column_wrapper<int16_t> small(
    values, values + rows, cudf::test::iterators::null_at(1));
  cudf::test::fixed_width_column_wrapper<int64_t> large(values, values + rows);
  cudf::test::fixed_width_column_wrapper<float> reals(values, values + rows);
  cudf::test::strings_column_wrapper strings(words, words + rows);
  cudf::test::fixed_width_column_wrapper<double> doubles(values, values + rows);
  cudf::test::fixed_width_column_wrapper<bool> bools(values, values + rows);
  cudf::test::fixed_width_column_wrapper<uint8_t> uint8s(values, values + rows);
  cudf::test::fixed_width_column_wrapper<uint16_t> uint16s(values, values + rows);
  cudf::test::fixed_width_column_wrapper<uint32_t> uint32s(values, values + rows);
  cudf::test::fixed_width_column_wrapper<uint64_t> uint64s(values, values + rows);
  cudf::test::fixed_width_column_wrapper<cudf::timestamp_D, int32_t> days(values, values + rows);
  cudf::test::fixed_width_column_wrapper<cudf::timestamp_ms, int64_t> millis(values, values + rows);
  cudf::test::fixed_width_column_wrapper<cudf::duration_D, int32_t> day_spans(values,
                                                                              values + rows);
  cudf::test::fixed_width_column_wrapper<cudf::duration_ns, int64_t> nano_spans(values,
                                                                                values + rows);
  cudf::test::fixed_point_column_wrapper<int32_t> decimal32s(
    values, values + rows, numeric::scale_type{-2});
  cudf::test::fixed_point_column_wrapper<int64_t> decimal64s(
    values, values + rows, numeric::scale_type{-2});
  cudf::test::fixed_point_column_wrapper<__int128_t> decimal128s(
    values, values + rows, numeric::scale_type{-2});
  auto const input = cudf::table_view{{small,
                                       large,
                                       reals,
                                       strings,
                                       doubles,
                                       bools,
                                       uint8s,
                                       uint16s,
                                       uint32s,
                                       uint64s,
                                       days,
                                       millis,
                                       day_spans,
                                       nano_spans,
                                       decimal32s,
                                       decimal64s,
                                       decimal128s}};

  // Asymmetric mode encodes every region; symmetric mode only those of 32- and 64-bit values.
  std::set<cudf::type_id> const narrow{cudf::type_id::INT16,
                                       cudf::type_id::STRING,
                                       cudf::type_id::BOOL8,
                                       cudf::type_id::UINT8,
                                       cudf::type_id::UINT16,
                                       cudf::type_id::DECIMAL128};
  for (auto const compression :
       {cx::pack_compression::cascaded, cx::pack_compression::cascaded_symmetric}) {
    SCOPED_TRACE(static_cast<int>(compression));
    auto const plan   = cx::prepare_pack(input, make_options(compression));
    auto const packed = pack_to_device(plan);
    ASSERT_EQ(packed.result.metadata.size(), plan.sizes().metadata_bytes);
    auto const entries = read_region_entries(packed.result.metadata);
    ASSERT_GE(entries.size(), 6);
    for (auto const type : {cudf::type_id::INT16,
                            cudf::type_id::INT64,
                            cudf::type_id::FLOAT32,
                            cudf::type_id::STRING}) {
      EXPECT_TRUE(std::any_of(entries.begin(),
                              entries.end(),
                              [type](auto const& entry) {
                                return entry.is_validity == 0 &&
                                       static_cast<cudf::type_id>(entry.type) == type;
                              }))
        << static_cast<int>(type);
    }
    EXPECT_TRUE(std::any_of(
      entries.begin(), entries.end(), [](auto const& entry) { return entry.is_validity != 0; }));
    for (auto const& entry : entries) {
      auto const type     = static_cast<cudf::type_id>(entry.type);
      auto const expected = compression == cx::pack_compression::cascaded_symmetric &&
                                entry.is_validity == 0 && narrow.contains(type)
                              ? cx::pack_compression::none
                              : compression;
      EXPECT_EQ(static_cast<cx::pack_compression>(entry.compression), expected)
        << static_cast<int>(type);
    }

    expect_materializes_to(input, packed.view());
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

TEST_F(ExperimentalPackUnpackTest, AutomaticPerRegionCompression)
{
  // The INT64 column ends with a short block.
  constexpr cudf::size_type rows = 256 * 1024 + 1000;
  std::vector<int32_t> values(rows, 7);
  std::vector<std::string> words(rows, "automatic-region-selection");
  // Each 64 KiB block of INT64 values alternates between one repeated value and full-width hashed
  // values, which leave no codec anything to save.
  constexpr int64_t block_values = 64 * 1024 / sizeof(int64_t);
  auto const mixed               = cudf::detail::make_counting_transform_iterator(0, [](int64_t i) {
    if ((i / block_values) % 2 == 0) { return int64_t{42}; }
    auto x = static_cast<uint64_t>(i) * 0x9E3779B97F4A7C15ULL;
    x      = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x      = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return static_cast<int64_t>(x ^ (x >> 31));
  });
  cudf::test::fixed_width_column_wrapper<int32_t> numbers(values.begin(), values.end());
  cudf::test::fixed_width_column_wrapper<int16_t> shorts(values.begin(), values.end());
  cudf::test::strings_column_wrapper strings(words.begin(), words.end());
  cudf::test::fixed_width_column_wrapper<int64_t> hashes(mixed, mixed + rows);
  cudf::test::fixed_point_column_wrapper<__int128_t> decimals(
    values.begin(), values.end(), numeric::scale_type{-2});
  auto const input = cudf::table_view{{numbers, shorts, strings, hashes, decimals}};

  // A 1 MiB staging budget spreads the 33 INT64 blocks over several windows.
  auto options                 = make_options(cx::pack_compression::automatic);
  options.staging_buffer_bytes = 1024 * 1024;
  auto const packed            = pack_to_device(cx::prepare_pack(input, options));
  auto const entries           = read_region_entries(packed.result.metadata);
  // Data and string offsets are INT32 regions.
  for (auto const& entry : entries) {
    auto const expected =
      std::map<cudf::type_id, cx::pack_compression>{
        {cudf::type_id::INT32, cx::pack_compression::cascaded_symmetric},
        {cudf::type_id::INT16, cx::pack_compression::none},
        {cudf::type_id::STRING, cx::pack_compression::none},
        {cudf::type_id::INT64, cx::pack_compression::cascaded_symmetric},
        {cudf::type_id::DECIMAL128, cx::pack_compression::none}}
        .at(static_cast<cudf::type_id>(entry.type));
    EXPECT_EQ(static_cast<cx::pack_compression>(entry.compression), expected)
      << static_cast<int>(entry.type);
  }

  // The payload starts with the block size table; raw blocks have the top bit set.
  auto const num_blocks = std::accumulate(
    entries.begin(), entries.end(), std::size_t{0}, [](auto sum, auto const& entry) {
      return sum + entry.num_blocks;
    });
  std::vector<uint64_t> table(num_blocks);
  CUDF_CUDA_TRY(cudaMemcpy(
    table.data(), packed.view().payload.data(), num_blocks * sizeof(uint64_t), cudaMemcpyDefault));
  auto const int64_entry = std::ranges::find_if(entries, [](auto const& entry) {
    return static_cast<cudf::type_id>(entry.type) == cudf::type_id::INT64;
  });
  ASSERT_NE(int64_entry, entries.end());
  ASSERT_EQ(int64_entry->num_blocks, rows / block_values + 1);
  for (std::size_t block = 0; block < int64_entry->num_blocks; ++block) {
    auto const is_raw = (table[int64_entry->block_begin + block] >> 63) != 0;
    EXPECT_EQ(is_raw, block % 2 == 1) << block;
  }
  expect_materializes_to(input, packed.view());

  // Regions under 4 KiB all stay uncompressed, so the plan uses the uncompressed format.
  auto const small        = cudf::slice(input, {0, 256}).front();
  auto const small_plan   = cx::prepare_pack(small, make_options(cx::pack_compression::automatic));
  auto const small_packed = pack_to_device(small_plan);
  EXPECT_EQ(small_packed.result.metadata, *cudf::pack(small).metadata);
  EXPECT_EQ(small_plan.sizes().payload_bytes, small_plan.sizes().uncompressed_payload_bytes);
  expect_materializes_to(small, small_packed.view());

  // With nvCOMP disabled, automatic keeps every region uncompressed and forced Cascaded throws.
  tmp_env_var const nvcomp_off{nvcomp_policy_env_var, "OFF"};
  auto const off_packed = pack_to_device(cx::prepare_pack(input, options));
  EXPECT_EQ(off_packed.result.metadata, *cudf::pack(input).metadata);
  expect_materializes_to(input, off_packed.view());
  EXPECT_THROW(cx::prepare_pack(input, make_options(cx::pack_compression::cascaded)),
               cudf::logic_error);
  EXPECT_THROW(cx::materialize(packed.view()), cudf::logic_error);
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

TEST_F(ExperimentalPackUnpackTest, RegionColumnPaths)
{
  cudf::test::fixed_width_column_wrapper<int32_t> first({1, 2, 3});
  cudf::test::fixed_width_column_wrapper<int32_t> second({4, 5, 6});
  cudf::test::structs_column_wrapper structs({first, second}, {true, false, true});
  using lcw = cudf::test::lists_column_wrapper<int32_t>;
  lcw lists{{{1, 2}, {3}}, {{4}}, {{5, 6}}};
  cudf::test::dictionary_column_wrapper<std::string> dictionary({"a", "bb", "a"});
  auto const input = cudf::table_view{{structs, lists, dictionary}};

  auto builder = cx::make_pack_plan_builder(input, make_options(cx::pack_compression::none));
  auto const has_region = [&](std::vector<cudf::size_type> const& path, cx::pack_region_kind kind) {
    return std::any_of(builder.regions().begin(), builder.regions().end(), [&](auto const& region) {
      return region.info().column_path == path && region.info().kind == kind;
    });
  };
  EXPECT_TRUE(has_region({0}, cx::pack_region_kind::validity));
  EXPECT_TRUE(has_region({0, 0}, cx::pack_region_kind::data));
  EXPECT_TRUE(has_region({0, 1}, cx::pack_region_kind::data));
  EXPECT_TRUE(has_region({1}, cx::pack_region_kind::offsets));
  EXPECT_TRUE(has_region({1, 1}, cx::pack_region_kind::offsets));
  EXPECT_TRUE(has_region({1, 1, 1}, cx::pack_region_kind::data));
  EXPECT_TRUE(has_region({2, 0}, cx::pack_region_kind::data));
  EXPECT_TRUE(has_region({2, 1}, cx::pack_region_kind::offsets));
  EXPECT_TRUE(has_region({2, 1}, cx::pack_region_kind::string_characters));

  expect_materializes_to(input, pack_to_device(std::move(builder).build()).view());
}

TEST_F(ExperimentalPackUnpackTest, GetPackedRegionInfo)
{
  cudf::test::fixed_width_column_wrapper<int32_t> first({1, 2, 3, 4}, {true, false, true, true});
  cudf::test::strings_column_wrapper words({"a", "", "ccc", "dd"}, {true, false, true, true});
  cudf::test::structs_column_wrapper structs({first, words}, {true, true, false, true});
  using lcw = cudf::test::lists_column_wrapper<int32_t>;
  lcw lists{{{1, 2}, {3}}, {{4}}, {}, {{5, 6}}};
  cudf::test::strings_column_wrapper empty_words({"", "", "", ""});
  cudf::test::fixed_width_column_wrapper<double> doubles({1.5, 2.5, 3.5, 4.5});
  cudf::test::dictionary_column_wrapper<std::string> dictionary({"a", "bb", "a", "ccc"});
  auto const table = cudf::table_view{{structs, lists, empty_words, doubles, dictionary}};

  auto const expect_regions = [](std::vector<cx::pack_region> const& actual,
                                 std::span<cx::pack_region const> expected,
                                 cx::pack_compression codec) {
    ASSERT_EQ(actual.size(), expected.size());
    for (std::size_t i = 0; i < actual.size(); ++i) {
      auto const& got  = actual[i].info();
      auto const& info = expected[i].info();
      EXPECT_EQ(got.region_index, info.region_index);
      EXPECT_EQ(got.column_path, info.column_path);
      EXPECT_EQ(got.kind, info.kind);
      EXPECT_EQ(got.type, info.type);
      EXPECT_EQ(got.uncompressed_bytes, info.uncompressed_bytes) << i;
      EXPECT_EQ(got.uncompressed_offset, info.uncompressed_offset) << i;
      // Uncompressed metadata does not record the size of string characters.
      auto const knows_size =
        codec != cx::pack_compression::none || info.kind != cx::pack_region_kind::string_characters;
      EXPECT_EQ(got.data_bytes, knows_size ? info.data_bytes : std::nullopt) << i;
      EXPECT_EQ(actual[i].codec, codec) << i;
    }
  };

  for (auto const& input : {table, cudf::slice(table, {1, 3}).front()}) {
    auto const builder =
      cx::make_pack_plan_builder(input, make_options(cx::pack_compression::none));
    for (auto const compression : {cx::pack_compression::none, cx::pack_compression::cascaded}) {
      auto const packed = pack_to_device(cx::prepare_pack(input, make_options(compression)));
      expect_regions(
        cx::get_packed_region_info(packed.result.metadata), builder.regions(), compression);
    }
    auto const legacy = cudf::pack(input);
    expect_regions(
      cx::get_packed_region_info(*legacy.metadata), builder.regions(), cx::pack_compression::none);
  }
  EXPECT_TRUE(cx::get_packed_region_info({}).empty());
}

TEST_F(ExperimentalPackUnpackTest, GetPackedRegionInfoLocatesHostBuffers)
{
  // The region info alone locates every buffer of a payload copied to host memory.
  cudf::test::fixed_width_column_wrapper<int32_t> numbers({1, 2, 3, 4}, {true, false, true, true});
  cudf::test::strings_column_wrapper words({"a", "bb", "", "dddd"});
  auto const input  = cudf::table_view{{numbers, words}};
  auto const packed = cudf::pack(input);
  std::vector<uint8_t> payload(packed.gpu_data->size());
  CUDF_CUDA_TRY(
    cudaMemcpy(payload.data(), packed.gpu_data->data(), payload.size(), cudaMemcpyDefault));

  auto const regions = cx::get_packed_region_info(*packed.metadata);
  auto const find    = [&](std::vector<cudf::size_type> const& path, cx::pack_region_kind kind) {
    auto const iter = std::find_if(regions.begin(), regions.end(), [&](auto const& region) {
      return region.info().column_path == path && region.info().kind == kind;
    });
    EXPECT_NE(iter, regions.end());
    return iter->info();
  };
  auto const read = [&](cx::pack_region_info const& info, std::size_t index, auto value) {
    EXPECT_LE(info.uncompressed_offset + (index + 1) * sizeof(value), payload.size());
    std::memcpy(
      &value, payload.data() + info.uncompressed_offset + index * sizeof(value), sizeof(value));
    return value;
  };

  auto const values = find({0}, cx::pack_region_kind::data);
  EXPECT_EQ(values.data_bytes, 4 * sizeof(int32_t));
  EXPECT_EQ(read(values, 0, int32_t{}), 1);
  EXPECT_EQ(read(values, 3, int32_t{}), 4);
  auto const mask = find({0}, cx::pack_region_kind::validity);
  EXPECT_EQ(read(mask, 0, cudf::bitmask_type{}) & 0xf, 0b1101);

  // The size of the characters is the last string offset.
  auto const offsets = find({1}, cx::pack_region_kind::offsets);
  auto const chars   = find({1}, cx::pack_region_kind::string_characters);
  EXPECT_FALSE(chars.data_bytes.has_value());
  auto const chars_size = read(offsets, 4, int32_t{});
  ASSERT_EQ(chars_size, 7);
  EXPECT_LE(static_cast<std::size_t>(chars_size), chars.uncompressed_bytes);
  EXPECT_EQ(std::string(reinterpret_cast<char const*>(payload.data()) + chars.uncompressed_offset,
                        chars_size),
            "abbdddd");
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

TEST_F(PackUnpackTest, SingleColumnFixedWidth)
{
  cudf::test::fixed_width_column_wrapper<int64_t> col1(
    {1, 2, 3, 4, 5, 6, 7}, {true, true, true, false, true, false, true});

  this->run_test({col1});
}

TEST_F(PackUnpackTest, SingleColumnFixedWidthNonNullable)
{
  cudf::test::fixed_width_column_wrapper<int64_t> col1({1, 2, 3, 4, 5, 6, 7});

  this->run_test({col1});
}

TEST_F(PackUnpackTest, MultiColumnFixedWidth)
{
  cudf::test::fixed_width_column_wrapper<int16_t> col1(
    {1, 2, 3, 4, 5, 6, 7}, {true, true, true, false, true, false, true});
  cudf::test::fixed_width_column_wrapper<float> col2({7, 8, 6, 5, 4, 3, 2},
                                                     {true, false, true, true, true, true, true});
  cudf::test::fixed_width_column_wrapper<double> col3({8, 4, 2, 0, 7, 1, 3},
                                                      {false, true, true, true, true, true, true});

  this->run_test({col1, col2, col3});
}

TEST_F(PackUnpackTest, MultiColumnWithStrings)
{
  cudf::test::fixed_width_column_wrapper<int16_t> col1(
    {1, 2, 3, 4, 5, 6, 7}, {true, true, true, false, true, false, true});
  cudf::test::strings_column_wrapper col2({"Lorem", "ipsum", "dolor", "sit", "amet", "ort", "ral"},
                                          {true, false, true, true, true, false, true});
  cudf::test::strings_column_wrapper col3({"", "this", "is", "a", "column", "of", "strings"});

  this->run_test({col1, col2, col3});
}
// clang-format on

TEST_F(PackUnpackTest, EmptyColumns)
{
  {
    auto empty_string = cudf::make_empty_column(cudf::data_type{cudf::type_id::STRING});
    cudf::table_view src_table({static_cast<cudf::column_view>(*empty_string)});
    this->run_test(src_table);
  }

  {
    cudf::test::strings_column_wrapper str{"abc"};
    auto empty_string = cudf::empty_like(str);
    cudf::table_view src_table({static_cast<cudf::column_view>(*empty_string)});
    this->run_test(src_table);
  }

  {
    cudf::test::fixed_width_column_wrapper<int> col0;
    cudf::test::dictionary_column_wrapper<int> col1;
    cudf::test::strings_column_wrapper col2;
    cudf::test::lists_column_wrapper<int> col3;
    cudf::test::structs_column_wrapper col4({});

    cudf::table_view src_table({col0, col1, col2, col3, col4});
    this->run_test(src_table);
  }
}

std::vector<std::unique_ptr<cudf::column>> generate_lists(bool include_validity)
{
  if (include_validity) {
    auto valids = cudf::test::iterators::valids_at_multiples_of(2);
    cudf::test::lists_column_wrapper<int> list0{{1, 2, 3},
                                                {4, 5},
                                                {6},
                                                {{7, 8}, valids},
                                                {9, 10, 11},
                                                {},
                                                {},
                                                {{-1, -2, -3, -4, -5}, valids},
                                                {{100, -200}, valids}};

    cudf::test::lists_column_wrapper<int> list1{{{{1, 2, 3}, valids}, {4, 5}},
                                                {{{}, {}, {7, 8}, {}}, valids},
                                                {{6}},
                                                {{{7, 8}, {{9, 10, 11}, valids}, {}}, valids},
                                                {{{}, {-1, -2, -3, -4, -5}}, valids},
                                                {{}},
                                                {{-10}, {-100, -200}},
                                                {{-10, -200}, {}, {8, 9}},
                                                {{8}, {}, {9}, {5, 6}}};

    std::vector<std::unique_ptr<cudf::column>> out;
    out.push_back(list0.release());
    out.push_back(list1.release());
    return out;
  }

  cudf::test::lists_column_wrapper<int> list0{
    {1, 2, 3}, {4, 5}, {6}, {7, 8}, {9, 10, 11}, {}, {}, {-1, -2, -3, -4, -5}, {-100, -200}};

  cudf::test::lists_column_wrapper<int> list1{{{1, 2, 3}, {4, 5}},
                                              {{}, {}, {7, 8}, {}},
                                              {{6}},
                                              {{7, 8}, {9, 10, 11}, {}},
                                              {{}, {-1, -2, -3, -4, -5}},
                                              {{}},
                                              {{-10}, {-100, -200}},
                                              {{-10, -200}, {}, {8, 9}},
                                              {{8}, {}, {9}, {5, 6}}};

  std::vector<std::unique_ptr<cudf::column>> out;
  out.push_back(list0.release());
  out.push_back(list1.release());
  return out;
}

std::vector<std::unique_ptr<cudf::column>> generate_structs(bool include_validity)
{
  // 1. String "names" column.
  std::vector<std::string> names{
    "Vimes", "Carrot", "Angua", "Cheery", "Detritus", "Slant", "Fred", "Todd", "Kevin"};
  cudf::test::strings_column_wrapper names_column(names.begin(), names.end());

  // 2. Numeric "ages" column.
  std::vector<int> ages{5, 10, 15, 20, 25, 30, 100, 101, 102};
  std::vector<bool> ages_validity = {true, true, true, true, false, true, false, false, true};
  auto ages_column =
    include_validity
      ? cudf::test::fixed_width_column_wrapper<int>(ages.begin(), ages.end(), ages_validity.begin())
      : cudf::test::fixed_width_column_wrapper<int>(ages.begin(), ages.end());

  // 3. Boolean "is_human" column.
  std::vector<bool> is_human{true, true, false, false, false, false, true, true, true};
  std::vector<bool> is_human_validity{true, true, true, false, true, true, true, true, false};
  auto is_human_col =
    include_validity
      ? cudf::test::fixed_width_column_wrapper<bool>(
          is_human.begin(), is_human.end(), is_human_validity.begin())
      : cudf::test::fixed_width_column_wrapper<bool>(is_human.begin(), is_human.end());

  // Assemble struct column.
  auto const struct_validity =
    std::vector<bool>{true, true, true, true, true, false, false, true, false};
  auto struct_column =
    include_validity
      ? cudf::test::structs_column_wrapper({names_column, ages_column, is_human_col},
                                           struct_validity.begin())
      : cudf::test::structs_column_wrapper({names_column, ages_column, is_human_col});

  std::vector<std::unique_ptr<cudf::column>> out;
  out.push_back(struct_column.release());
  return out;
}

std::vector<std::unique_ptr<cudf::column>> generate_struct_of_list()
{
  // 1. String "names" column.
  std::vector<std::string> names{
    "Vimes", "Carrot", "Angua", "Cheery", "Detritus", "Slant", "Fred", "Todd", "Kevin"};
  cudf::test::strings_column_wrapper names_column(names.begin(), names.end());

  // 2. Numeric "ages" column.
  std::vector<int> ages{5, 10, 15, 20, 25, 30, 100, 101, 102};
  std::vector<bool> ages_validity = {true, true, true, true, false, true, false, false, true};
  auto ages_column =
    cudf::test::fixed_width_column_wrapper<int>(ages.begin(), ages.end(), ages_validity.begin());

  // 3. List column
  std::vector<bool> list_validity{true, true, true, true, true, false, true, false, true};
  cudf::test::lists_column_wrapper<cudf::string_view> list(
    {{{"abc", "d", "edf"}, {"jjj"}},
     {{"dgaer", "-7"}, {}},
     {{}},
     {{"qwerty"}, {"ral", "ort", "tal"}, {"five", "six"}},
     {{}, {}, {"eight", "nine"}},
     {{}},
     {{"fun"}, {"a", "bc", "def", "ghij", "klmno", "pqrstu"}},
     {{"seven", "zz"}, {}, {"xyzzy"}},
     {{"negative 3", "  ", "cleveland"}}},
    list_validity.begin());

  // Assemble struct column.
  auto const struct_validity =
    std::vector<bool>{true, true, true, true, true, false, false, true, false};
  auto struct_column =
    cudf::test::structs_column_wrapper({names_column, ages_column, list}, struct_validity.begin());

  std::vector<std::unique_ptr<cudf::column>> out;
  out.push_back(struct_column.release());
  return out;
}

std::vector<std::unique_ptr<cudf::column>> generate_list_of_struct()
{
  // 1. String "names" column.
  std::vector<std::string> names{"Vimes",
                                 "Carrot",
                                 "Angua",
                                 "Cheery",
                                 "Detritus",
                                 "Slant",
                                 "Fred",
                                 "Todd",
                                 "Kevin",
                                 "Abc",
                                 "Def",
                                 "Xyz",
                                 "Five",
                                 "Seventeen",
                                 "Dol",
                                 "Est"};
  cudf::test::strings_column_wrapper names_column(names.begin(), names.end());

  // 2. Numeric "ages" column.
  std::vector<int> ages{5, 10, 15, 20, 25, 30, 100, 101, 102, -1, -2, -3, -4, -5, -6, -7};
  std::vector<bool> ages_validity = {true,
                                     true,
                                     true,
                                     true,
                                     false,
                                     true,
                                     false,
                                     false,
                                     true,
                                     false,
                                     false,
                                     false,
                                     false,
                                     true,
                                     true,
                                     true};
  auto ages_column =
    cudf::test::fixed_width_column_wrapper<int>(ages.begin(), ages.end(), ages_validity.begin());

  // Assemble struct column.
  auto const struct_validity = std::vector<bool>{true,
                                                 true,
                                                 true,
                                                 true,
                                                 true,
                                                 false,
                                                 false,
                                                 true,
                                                 false,
                                                 true,
                                                 true,
                                                 true,
                                                 true,
                                                 true,
                                                 true,
                                                 true};
  auto struct_column =
    cudf::test::structs_column_wrapper({names_column, ages_column}, struct_validity.begin());

  // 3. List column
  std::vector<bool> list_validity{true, true, true, true, true, false, true, false, true};

  cudf::test::fixed_width_column_wrapper<int> offsets{0, 1, 4, 5, 7, 7, 10, 13, 14, 16};
  auto [null_mask, null_count] =
    cudf::test::detail::make_null_mask(list_validity.begin(), list_validity.begin() + 9);
  auto list = [&] {
    auto tmp = cudf::make_lists_column(
      9, offsets.release(), struct_column.release(), null_count, std::move(null_mask));
    return cudf::purge_nonempty_nulls(tmp->view());
  }();

  std::vector<std::unique_ptr<cudf::column>> out;
  out.push_back(std::move(list));
  return out;
}

TEST_F(PackUnpackTest, Lists)
{
  // lists
  {
    auto cols = generate_lists(false);
    std::vector<cudf::column_view> col_views;
    std::transform(cols.begin(),
                   cols.end(),
                   std::back_inserter(col_views),
                   [](std::unique_ptr<cudf::column> const& col) {
                     return static_cast<cudf::column_view>(*col);
                   });
    cudf::table_view src_table(col_views);
    this->run_test(src_table);
  }

  // lists with validity
  {
    auto cols = generate_lists(true);
    std::vector<cudf::column_view> col_views;
    std::transform(cols.begin(),
                   cols.end(),
                   std::back_inserter(col_views),
                   [](std::unique_ptr<cudf::column> const& col) {
                     return static_cast<cudf::column_view>(*col);
                   });
    cudf::table_view src_table(col_views);
    this->run_test(src_table);
  }
}

TEST_F(PackUnpackTest, Structs)
{
  // structs
  {
    auto cols = generate_structs(false);
    std::vector<cudf::column_view> col_views;
    std::transform(cols.begin(),
                   cols.end(),
                   std::back_inserter(col_views),
                   [](std::unique_ptr<cudf::column> const& col) {
                     return static_cast<cudf::column_view>(*col);
                   });
    cudf::table_view src_table(col_views);
    this->run_test(src_table);
  }

  // structs with validity
  {
    auto cols = generate_structs(true);
    std::vector<cudf::column_view> col_views;
    std::transform(cols.begin(),
                   cols.end(),
                   std::back_inserter(col_views),
                   [](std::unique_ptr<cudf::column> const& col) {
                     return static_cast<cudf::column_view>(*col);
                   });
    cudf::table_view src_table(col_views);
    this->run_test(src_table);
  }
}

TEST_F(PackUnpackTest, NestedTypes)
{
  // build one big table containing, lists, structs, structs<list>, list<struct>
  std::vector<cudf::column_view> col_views;

  auto lists = generate_lists(true);
  std::transform(
    lists.begin(),
    lists.end(),
    std::back_inserter(col_views),
    [](std::unique_ptr<cudf::column> const& col) { return static_cast<cudf::column_view>(*col); });

  auto structs = generate_structs(true);
  std::transform(
    structs.begin(),
    structs.end(),
    std::back_inserter(col_views),
    [](std::unique_ptr<cudf::column> const& col) { return static_cast<cudf::column_view>(*col); });

  auto struct_of_list = generate_struct_of_list();
  std::transform(
    struct_of_list.begin(),
    struct_of_list.end(),
    std::back_inserter(col_views),
    [](std::unique_ptr<cudf::column> const& col) { return static_cast<cudf::column_view>(*col); });

  auto list_of_struct = generate_list_of_struct();
  std::transform(
    list_of_struct.begin(),
    list_of_struct.end(),
    std::back_inserter(col_views),
    [](std::unique_ptr<cudf::column> const& col) { return static_cast<cudf::column_view>(*col); });

  cudf::table_view src_table(col_views);
  this->run_test(src_table);
}

TEST_F(PackUnpackTest, NestedEmpty)
{
  // this produces an empty strings column with no children,
  // nested inside a list
  {
    auto empty_string = cudf::make_empty_column(cudf::data_type{cudf::type_id::STRING});
    auto offsets      = cudf::test::fixed_width_column_wrapper<int>({0, 0});
    auto list         = cudf::make_lists_column(1,
                                        offsets.release(),
                                        std::move(empty_string),
                                        0,
                                        cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

    cudf::table_view src_table({static_cast<cudf::column_view>(*list)});
    this->run_test(src_table);
  }

  // this produces an empty strings column with children that have no data,
  // nested inside a list
  {
    cudf::test::strings_column_wrapper str{"abc"};
    auto empty_string = cudf::empty_like(str);
    auto offsets      = cudf::test::fixed_width_column_wrapper<int>({0, 0});
    auto list         = cudf::make_lists_column(1,
                                        offsets.release(),
                                        std::move(empty_string),
                                        0,
                                        cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

    cudf::table_view src_table({static_cast<cudf::column_view>(*list)});
    this->run_test(src_table);
  }

  // this produces an empty lists column with children that have no data,
  // nested inside a list
  {
    cudf::test::lists_column_wrapper<float> listw{{1.0f, 2.0f}, {3.0f, 4.0f}};
    auto empty_list = cudf::empty_like(listw);
    auto offsets    = cudf::test::fixed_width_column_wrapper<int>({0, 0});
    auto list       = cudf::make_lists_column(1,
                                        offsets.release(),
                                        std::move(empty_list),
                                        0,
                                        cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

    cudf::table_view src_table({static_cast<cudf::column_view>(*list)});
    this->run_test(src_table);
  }

  // this produces an empty lists column with children that have no data,
  // nested inside a list
  {
    cudf::test::lists_column_wrapper<float> listw{{1.0f, 2.0f}, {3.0f, 4.0f}};
    auto empty_list = cudf::empty_like(listw);
    auto offsets    = cudf::test::fixed_width_column_wrapper<int>({0, 0});
    auto list       = cudf::make_lists_column(1,
                                        offsets.release(),
                                        std::move(empty_list),
                                        0,
                                        cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

    cudf::table_view src_table({static_cast<cudf::column_view>(*list)});
    this->run_test(src_table);
  }

  // this produces an empty struct column with children that have no data,
  // nested inside a list
  {
    cudf::test::fixed_width_column_wrapper<int> ints{0, 1, 2, 3, 4};
    cudf::test::fixed_width_column_wrapper<float> floats{4, 3, 2, 1, 0};
    auto struct_column = cudf::test::structs_column_wrapper({ints, floats});
    auto empty_struct  = cudf::empty_like(struct_column);
    auto offsets       = cudf::test::fixed_width_column_wrapper<int>({0, 0});
    auto list          = cudf::make_lists_column(1,
                                        offsets.release(),
                                        std::move(empty_struct),
                                        0,
                                        cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

    cudf::table_view src_table({static_cast<cudf::column_view>(*list)});
    this->run_test(src_table);
  }
}

TEST_F(PackUnpackTest, NestedSliced)
{
  // list
  {
    auto valids = cudf::test::iterators::valids_at_multiples_of(2);

    cudf::test::lists_column_wrapper<int> col0{{{{1, 2, 3}, valids}, {4, 5}},
                                               {{{}, {}, {7, 8}, {}}, valids},
                                               {{6, 12}},
                                               {{{7, 8}, {{9, 10, 11}, valids}, {}}, valids},
                                               {{{}, {-1, -2, -3, -4, -5}}, valids},
                                               {{}},
                                               {{-10}, {-100, -200}}};

    cudf::test::strings_column_wrapper col1{
      "Vimes", "Carrot", "Angua", "Cheery", "Detritus", "Slant", "Fred"};
    cudf::test::fixed_width_column_wrapper<float> col2{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f};

    std::vector<std::unique_ptr<cudf::column>> children;
    children.push_back(std::make_unique<cudf::column>(col2));
    children.push_back(std::make_unique<cudf::column>(col0));
    children.push_back(std::make_unique<cudf::column>(col1));
    auto col3 = cudf::make_structs_column(static_cast<cudf::column_view>(col0).size(),
                                          std::move(children),
                                          0,
                                          cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

    cudf::table_view t({col0, col1, col2, *col3});
    this->run_test(t);
  }

  // struct
  {
    cudf::test::fixed_width_column_wrapper<int> a{0, 1, 2, 3, 4, 5, 6, 7};
    cudf::test::fixed_width_column_wrapper<float> b{
      {0, -1, -2, -3, -4, -5, -6, -7}, {true, true, true, false, false, false, false, true}};
    cudf::test::strings_column_wrapper c{{"abc", "def", "ghi", "jkl", "mno", "", "st", "uvwx"},
                                         {false, false, true, true, true, true, true, true}};
    std::vector<bool> list_validity{true, false, true, false, true, false, true, true};
    cudf::test::lists_column_wrapper<int16_t> d{
      {{0, 1}, {2, 3, 4}, {5, 6}, {7}, {8, 9, 10}, {11, 12}, {}, {15, 16, 17}},
      list_validity.begin()};
    cudf::test::fixed_width_column_wrapper<int> _a{10, 20, 30, 40, 50, 60, 70, 80};
    cudf::test::fixed_width_column_wrapper<float> _b{-10, -20, -30, -40, -50, -60, -70, -80};
    cudf::test::strings_column_wrapper _c{"aa", "", "ccc", "dddd", "eeeee", "f", "gg", "hhh"};
    cudf::test::structs_column_wrapper e({_a, _b, _c},
                                         {true, true, true, false, true, true, true, false});
    cudf::test::structs_column_wrapper s({a, b, c, d, e},
                                         {true, true, false, true, true, true, true, true});

    auto split = cudf::split(s, {2, 5});

    this->run_test(cudf::table_view({split[0]}));
    this->run_test(cudf::table_view({split[1]}));
    this->run_test(cudf::table_view({split[2]}));
  }

  // list whose sliced rows are empty, so its child has no rows while the whole child has a null
  {
    cudf::test::lists_column_wrapper<int32_t> lists{
      {{1, 2}, cudf::test::iterators::null_at(1)}, {}, {}};
    this->run_test(cudf::slice(cudf::table_view{{lists}}, {1, 3}).front());
  }
}

TEST_F(PackUnpackTest, EmptyTable)
{
  // no columns
  {
    cudf::table_view t;
    this->run_test(t);
  }

  // no rows
  {
    cudf::test::fixed_width_column_wrapper<int> a;
    cudf::test::strings_column_wrapper b;
    cudf::test::lists_column_wrapper<float> c;
    cudf::table_view t({a, b, c});
    this->run_test(t);
  }
}

TEST_F(PackUnpackTest, ZeroColumnsWithRows)
{
  // A zero-column table with rows survives a pack/unpack round-trip.
  cudf::table_view t{std::vector<cudf::column_view>{}, 7};
  auto const packed = cudf::pack(t);
  auto unpacked     = cudf::unpack(packed);
  EXPECT_EQ(unpacked.num_columns(), 0);
  EXPECT_EQ(unpacked.num_rows(), 7);
  verify_prepared_round_trip(t, *packed.metadata);

  // A genuinely empty (0, 0) table round-trips to (0, 0).
  cudf::table_view empty{std::vector<cudf::column_view>{}, 0};
  auto unpacked_empty = cudf::unpack(cudf::pack(empty));
  EXPECT_EQ(unpacked_empty.num_columns(), 0);
  EXPECT_EQ(unpacked_empty.num_rows(), 0);
}

TEST_F(PackUnpackTest, EmptyBuffersPreserveStreamAndResource)
{
  int device{};
  CUDF_CUDA_TRY(cudaGetDevice(&device));
  cuda::stream stream{cuda::device_ref{device}};
  auto output_mr  = rmm::mr::statistics_resource_adaptor{cudf::get_current_device_resource_ref()};
  auto output_ref = cuda::mr::device_resource_ref{output_mr};

  auto const verify_buffer = [&](cudf::packed_columns const& packed) {
    EXPECT_EQ(packed.gpu_data->size(), 0);
    EXPECT_EQ(packed.gpu_data->stream().get(), stream.get());
    EXPECT_TRUE(packed.gpu_data->memory_resource() == output_ref);
  };

  cudf::test::fixed_width_column_wrapper<int> column;
  for (auto const& input : {cudf::table_view{{column}},
                            cudf::table_view{std::vector<cudf::column_view>{}, 7},
                            cudf::table_view{}}) {
    verify_buffer(cudf::pack(input, stream, output_ref));
    if (input.num_columns() == 0 && input.num_rows() == 0) { continue; }

    auto partitions = cudf::contiguous_split(
      input,
      std::span<cudf::size_type const>{std::vector<cudf::size_type>{input.num_rows() / 2}},
      stream,
      output_ref);
    ASSERT_EQ(partitions.size(), 2);
    for (auto const& partition : partitions) {
      verify_buffer(partition.data);
    }
  }
}

TEST_F(PackUnpackTest, PackedSizeUsesTemporaryResource)
{
  auto harness = cudf::test::memory_resource_test_harness{};
  auto stream  = cudf::test::get_default_stream();
  auto setup   = cudf::memory_resources{harness.setup_mr(), harness.setup_mr()};
  cudf::test::fixed_width_column_wrapper<int32_t> values{
    {1, 2, 3, 4}, {true, false, true, true}, stream, setup};
  cudf::test::strings_column_wrapper strings{
    {"one", "two", "three", "four"}, {true, false, true, true}, stream, setup};
  cudf::table_view input{{values, strings}};
  auto const expected = cudf::pack(input, stream, setup).gpu_data->size();

  std::size_t result{};
  {
    auto const scope = harness.fail_on_current_device_resource_use();
    result           = cudf::packed_size(input, stream, harness.resources());
    harness.synchronize(stream);
  }

  EXPECT_EQ(result, expected);
  harness.expect_resource_usage(0,
                                {cudf::test::output_allocation_expectation::EXACT,
                                 cudf::test::temporary_allocation_expectation::SOME},
                                stream);
}

TEST_F(PackUnpackTest, UnpackMetadataSpan)
{
  auto const unpack_and_test = [](cudf::table_view const& input,
                                  cudf::packed_columns const packed) {
    auto unpacked =
      cudf::unpack(*packed.metadata, reinterpret_cast<uint8_t const*>(packed.gpu_data->data()));
    CUDF_TEST_EXPECT_TABLES_EQUAL(input, unpacked);
  };

  cudf::table_view only_rows{std::vector<cudf::column_view>{}, 7};
  unpack_and_test(only_rows, cudf::pack(only_rows));

  cudf::table_view empty{};
  auto empty_packed = cudf::pack(empty);
  ASSERT_TRUE(empty_packed.metadata->empty());
  unpack_and_test(empty, std::move(empty_packed));
}

TEST_F(PackUnpackTest, UnpackMetadataSpanRejectsTruncatedBuffer)
{
  std::vector<uint8_t> truncated_header(1);
  EXPECT_THROW(cudf::unpack(truncated_header, nullptr), cudf::logic_error);

  cudf::test::fixed_width_column_wrapper<int> column{1, 2, 3};
  auto packed = cudf::pack(cudf::table_view({column}));
  auto truncated_column =
    std::span<uint8_t const>{packed.metadata->data(), packed.metadata->size() - 1};
  EXPECT_THROW(
    cudf::unpack(truncated_column, reinterpret_cast<uint8_t const*>(packed.gpu_data->data())),
    cudf::logic_error);
}

TEST_F(PackUnpackTest, SlicedEmpty)
{
  // empty sliced column. this is specifically testing the corner case:
  // - a sliced column of size 0
  // - having children that are of size > 0
  //
  cudf::test::strings_column_wrapper a{"abc", "def", "ghi", "jkl", "mno", "", "st", "uvwx"};
  cudf::test::lists_column_wrapper<int> b{
    {0, 1}, {2}, {3, 4, 5}, {6, 7}, {8, 9}, {10}, {11, 12}, {13, 14}};
  cudf::test::fixed_width_column_wrapper<float> c{0, 1, 2, 3, 4, 5, 6, 7};
  cudf::test::strings_column_wrapper _a{"abc", "def", "ghi", "jkl", "mno", "", "st", "uvwx"};
  cudf::test::lists_column_wrapper<float> _b{
    {0, 1}, {2}, {3, 4, 5}, {6, 7}, {8, 9}, {10}, {11, 12}, {13, 14}};
  cudf::test::fixed_width_column_wrapper<float> _c{0, 1, 2, 3, 4, 5, 6, 7};
  cudf::test::structs_column_wrapper d({_a, _b, _c});

  cudf::table_view t({a, b, c, d});

  auto sliced   = cudf::split(t, {0});
  auto packed   = cudf::pack(t);
  auto unpacked = cudf::unpack(packed);
  CUDF_TEST_EXPECT_TABLES_EQUIVALENT(t, unpacked);
}

TEST_F(PackUnpackTest, LongOffsets)
{
  auto str = make_long_offsets_string_column();
  cudf::table_view tbl({*str});
  this->run_test(tbl);
}

TEST_F(PackUnpackTest, DISABLED_LongOffsetsAndChars)
{
  auto str = make_long_offsets_and_chars_string_column();
  cudf::table_view tbl({*str});
  this->run_test(tbl);
}

TEST_F(PackUnpackTest, MetadataViewEmptyBuffer)
{
  auto packed = cudf::pack(cudf::table_view{});
  ASSERT_TRUE(packed.metadata->empty());
  auto view = cudf::packed_metadata_view(*packed.metadata);
  EXPECT_EQ(view.num_columns(), 0);
  EXPECT_EQ(view.num_rows(), 0);
  EXPECT_THROW(std::ignore = view.column(0), std::out_of_range);
}

TEST_F(PackUnpackTest, MetadataViewRejectsNonMultipleSize)
{
  // Pack a valid table, then present its metadata with one byte chopped off
  // so the size is not a multiple of the serialized entry size.
  cudf::test::fixed_width_column_wrapper<int> col{1, 2, 3};
  auto packed = cudf::pack(cudf::table_view({col}));
  ASSERT_GT(packed.metadata->size(), 1);
  auto truncated = std::span<uint8_t const>(packed.metadata->data(), packed.metadata->size() - 1);
  EXPECT_THROW(cudf::packed_metadata_view{truncated}, cudf::logic_error);
}

TEST_F(PackUnpackTest, MetadataViewRejectsTruncatedBuffer)
{
  // Pack a multi-column table, then lop off one serialized entry so
  // the header claims more columns than the buffer actually contains.
  cudf::test::fixed_width_column_wrapper<int> col1{1, 2, 3};
  cudf::test::fixed_width_column_wrapper<float> col2{4.0f, 5.0f, 6.0f};
  cudf::test::fixed_width_column_wrapper<double> col3{7.0, 8.0, 9.0};
  auto packed = cudf::pack(cudf::table_view({col1, col2, col3}));

  // Metadata has a table header plus 3 column entries. Remove the last entry so
  // the header still says "3 columns" but only 2 column entries remain.
  auto const entry_size     = (packed.metadata->size() - metadata_header_size) / 3;
  auto const truncated_size = packed.metadata->size() - entry_size;

  auto truncated = std::span<uint8_t const>(packed.metadata->data(), truncated_size);
  EXPECT_THROW(cudf::packed_metadata_view{truncated}, cudf::logic_error);
}

TEST_F(PackUnpackTest, MetadataViewRejectsTooLongBuffer)
{
  // Pack a valid table, then extend the buffer by one entry so the tree
  // doesn't consume the entire buffer.
  cudf::test::fixed_width_column_wrapper<int> col{1, 2, 3};
  auto packed = cudf::pack(cudf::table_view({col}));

  auto const entry_size = packed.metadata->size() - metadata_header_size;  // 1 column entry
  auto extended         = *packed.metadata;
  extended.resize(packed.metadata->size() + entry_size, 0);

  EXPECT_THROW(cudf::packed_metadata_view{extended}, cudf::logic_error);
}

TEST_F(PackUnpackTest, MetadataViewRejectsCorruptedChildCount)
{
  // Pack a table with a struct column, then corrupt the struct's num_children
  // field so traversal would read past the buffer.
  cudf::test::fixed_width_column_wrapper<int> ints{1, 2, 3};
  cudf::test::fixed_width_column_wrapper<float> floats{4.0f, 5.0f, 6.0f};
  auto struct_col = cudf::test::structs_column_wrapper({ints, floats});
  auto packed     = cudf::pack(cudf::table_view({struct_col}));

  // The metadata layout is: [header, struct, ints_child, floats_child].
  // The struct entry is the first column entry. We corrupt its num_children from 2 to
  // something larger so the tree claims more entries than exist.
  auto corrupted = *packed.metadata;

  // The num_children field is the
  // second-to-last 4-byte value in each entry (before the trailing pad).
  auto const entry_size = (corrupted.size() - metadata_header_size) / 3;  // 3 column entries
  auto const num_children_offset = metadata_header_size                   // skip table header
                                   + entry_size - 2 * sizeof(int32_t);    // num_children in struct
  cudf::size_type bad_children = 10;
  std::memcpy(corrupted.data() + num_children_offset, &bad_children, sizeof(bad_children));

  EXPECT_THROW(cudf::packed_metadata_view{corrupted}, cudf::logic_error);
}

TEST_F(PackUnpackTest, MetadataRejectsInvalidColumnCount)
{
  cudf::test::fixed_width_column_wrapper<int> col{1, 2, 3};
  auto packed = cudf::pack(cudf::table_view({col}));

  // A count beyond the serialized entries must fail validation before anything is sized by it.
  for (cudf::size_type const num_columns : {-1, std::numeric_limits<cudf::size_type>::max()}) {
    SCOPED_TRACE(num_columns);
    auto corrupted = *packed.metadata;
    // num_columns follows the leading version field in the header.
    auto constexpr num_columns_offset = sizeof(std::int32_t);
    std::memcpy(corrupted.data() + num_columns_offset, &num_columns, sizeof(num_columns));

    EXPECT_THROW(cudf::packed_metadata_view{corrupted}, cudf::logic_error);
    EXPECT_THROW(
      cudf::unpack(corrupted.data(), reinterpret_cast<uint8_t const*>(packed.gpu_data->data())),
      cudf::logic_error);
  }
}

// num_rows follows the leading version and num_columns fields in the header.
auto constexpr num_rows_offset = 2 * sizeof(std::int32_t);

TEST_F(PackUnpackTest, MetadataRejectsNegativeRowCount)
{
  cudf::test::fixed_width_column_wrapper<int> col{1, 2, 3};
  auto packed = cudf::pack(cudf::table_view({col}));

  auto corrupted                 = *packed.metadata;
  cudf::size_type const negative = -1;
  std::memcpy(corrupted.data() + num_rows_offset, &negative, sizeof(negative));

  EXPECT_THROW(cudf::packed_metadata_view{corrupted}, cudf::logic_error);
  EXPECT_THROW(
    cudf::unpack(corrupted.data(), reinterpret_cast<uint8_t const*>(packed.gpu_data->data())),
    cudf::logic_error);
}

TEST_F(PackUnpackTest, MetadataRejectsRowCountInconsistentWithColumns)
{
  cudf::test::fixed_width_column_wrapper<int> col{1, 2, 3};
  auto packed = cudf::pack(cudf::table_view({col}));

  // The column has 3 rows; a header row count that disagrees must be rejected.
  auto corrupted              = *packed.metadata;
  cudf::size_type const wrong = 99;
  std::memcpy(corrupted.data() + num_rows_offset, &wrong, sizeof(wrong));

  EXPECT_THROW(cudf::packed_metadata_view{corrupted}, cudf::logic_error);
  EXPECT_THROW(
    cudf::unpack(corrupted.data(), reinterpret_cast<uint8_t const*>(packed.gpu_data->data())),
    cudf::logic_error);
}

TEST_F(PackUnpackTest, MetadataRejectsRowCountInconsistentAcrossColumns)
{
  cudf::test::fixed_width_column_wrapper<int> col1{1, 2, 3};
  cudf::test::fixed_width_column_wrapper<int> col2{4, 5, 6};
  auto packed = cudf::pack(cudf::table_view({col1, col2}));

  // Leave the header and column 0 at 3 rows but corrupt column 1's size to 4. Validating only
  // the first column would miss this; every top-level column must match the recorded row count.
  auto corrupted        = *packed.metadata;
  auto const entry_size = (corrupted.size() - metadata_header_size) / 2;  // 2 column entries
  // size is the first field after the 8-byte data_type (two int32s) in each entry.
  auto const col1_size_offset = metadata_header_size + entry_size + 2 * sizeof(std::int32_t);
  cudf::size_type const wrong = 4;
  std::memcpy(corrupted.data() + col1_size_offset, &wrong, sizeof(wrong));

  EXPECT_THROW(cudf::packed_metadata_view{corrupted}, cudf::logic_error);
  EXPECT_THROW(
    cudf::unpack(corrupted.data(), reinterpret_cast<uint8_t const*>(packed.gpu_data->data())),
    cudf::logic_error);
}

TEST_F(PackUnpackTest, MetadataRejectsUnsupportedVersion)
{
  cudf::test::fixed_width_column_wrapper<int> col{1, 2, 3};
  auto packed = cudf::pack(cudf::table_view({col}));

  auto corrupted = *packed.metadata;
  // The version is the leading value of the header.
  std::int32_t const unknown_version = 999;
  std::memcpy(corrupted.data(), &unknown_version, sizeof(unknown_version));

  EXPECT_THROW(cudf::packed_metadata_view{corrupted}, cudf::logic_error);
  EXPECT_THROW(
    cudf::unpack(corrupted.data(), reinterpret_cast<uint8_t const*>(packed.gpu_data->data())),
    cudf::logic_error);
}

TEST_F(PackUnpackTest, MetadataRejectsNegativeChildCount)
{
  cudf::test::fixed_width_column_wrapper<int> ints{1, 2, 3};
  cudf::test::fixed_width_column_wrapper<float> floats{4.0f, 5.0f, 6.0f};
  auto struct_col = cudf::test::structs_column_wrapper({ints, floats});
  auto packed     = cudf::pack(cudf::table_view({struct_col}));

  auto corrupted        = *packed.metadata;
  auto const entry_size = (corrupted.size() - metadata_header_size) / 3;  // 3 column entries
  auto const num_children_offset = metadata_header_size + entry_size - 2 * sizeof(int32_t);
  cudf::size_type const negative = -1;
  std::memcpy(corrupted.data() + num_children_offset, &negative, sizeof(negative));

  EXPECT_THROW(cudf::packed_metadata_view{corrupted}, cudf::logic_error);
  EXPECT_THROW(
    cudf::unpack(corrupted.data(), reinterpret_cast<uint8_t const*>(packed.gpu_data->data())),
    cudf::logic_error);
}

TEST_F(PackUnpackTest, MetadataViewColumnIndexOutOfRange)
{
  cudf::test::fixed_width_column_wrapper<int> col{1, 2, 3};
  auto packed = cudf::pack(cudf::table_view({col}));
  auto view   = cudf::packed_metadata_view(*packed.metadata);

  EXPECT_THROW(std::ignore = view.column(-1), std::out_of_range);
  EXPECT_THROW(std::ignore = view.column(view.num_columns()), std::out_of_range);
}

TEST_F(PackUnpackTest, MetadataViewChildIndexOutOfRange)
{
  cudf::test::fixed_width_column_wrapper<int> ints{1, 2, 3};
  cudf::test::fixed_width_column_wrapper<float> floats{4.0f, 5.0f, 6.0f};
  auto struct_col = cudf::test::structs_column_wrapper({ints, floats});
  auto packed     = cudf::pack(cudf::table_view({struct_col}));
  auto view       = cudf::packed_metadata_view(*packed.metadata);
  auto col_meta   = view.column(0);

  EXPECT_THROW(std::ignore = col_meta.child(-1), std::out_of_range);
  EXPECT_THROW(std::ignore = col_meta.child(col_meta.num_children()), std::out_of_range);
}
