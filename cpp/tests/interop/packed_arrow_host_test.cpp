/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/default_stream.hpp>
#include <cudf_test/iterator_utilities.hpp>
#include <cudf_test/memory_resource_utilities.hpp>
#include <cudf_test/table_utilities.hpp>

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/contiguous_split.hpp>
#include <cudf/copying.hpp>
#include <cudf/detail/iterator.cuh>
#include <cudf/detail/utilities/vector_factories.hpp>
#include <cudf/dictionary/encode.hpp>
#include <cudf/interop.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/span.hpp>

#include <cuda/buffer>
#include <cuda/stream>

#include <nanoarrow/nanoarrow.h>
#include <nanoarrow/nanoarrow.hpp>
#include <nanoarrow/nanoarrow_device.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iterator>
#include <limits>
#include <memory>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

namespace {

using cudf::test::iterators::null_at;
using cudf::test::iterators::nulls_at;

template <typename T>
using fwcw  = cudf::test::fixed_width_column_wrapper<T>;
using strcw = cudf::test::strings_column_wrapper;
template <typename T>
using lcw     = cudf::test::lists_column_wrapper<T>;
using structs = cudf::test::structs_column_wrapper;

/**
 * @brief A dictionary column of `num_rows` rows with the given children.
 */
cudf::column_view make_dictionary(cudf::size_type num_rows,
                                  std::vector<cudf::column_view> const& children)
{
  return cudf::column_view{
    cudf::data_type{cudf::type_id::DICTIONARY32}, num_rows, nullptr, nullptr, 0, 0, children};
}

/**
 * @brief A lists column of `num_rows` rows with the given offsets and child.
 */
cudf::column_view make_list(cudf::size_type num_rows,
                            std::vector<cudf::column_view> const& children)
{
  return cudf::column_view{
    cudf::data_type{cudf::type_id::LIST}, num_rows, nullptr, nullptr, 0, 0, children};
}

/**
 * @brief Column names for `cudf::to_arrow_schema`, matching the nesting of `col`.
 */
cudf::column_metadata make_metadata(cudf::column_view const& col, std::string name)
{
  auto meta = cudf::column_metadata{std::move(name)};
  switch (col.type().id()) {
    case cudf::type_id::LIST:
      meta.children_meta.emplace_back("offsets");
      meta.children_meta.push_back(
        make_metadata(col.child(cudf::lists_column_view::child_column_index), "element"));
      break;
    case cudf::type_id::STRUCT:
      for (cudf::size_type i = 0; i < col.num_children(); ++i) {
        meta.children_meta.push_back(make_metadata(col.child(i), "f" + std::to_string(i)));
      }
      break;
    case cudf::type_id::DICTIONARY32:
      if (col.num_children() == 2) {
        meta.children_meta.push_back(make_metadata(col.child(1), "keys"));
      }
      break;
    default: break;
  }
  return meta;
}

/**
 * @brief Column names for `cudf::to_arrow_schema` of `table`.
 */
std::vector<cudf::column_metadata> make_columns_metadata(cudf::table_view const& table)
{
  std::vector<cudf::column_metadata> meta;
  for (cudf::size_type i = 0; i < table.num_columns(); ++i) {
    meta.push_back(make_metadata(table.column(i), "c" + std::to_string(i)));
  }
  return meta;
}

/**
 * @brief A view of `array` interpreted with `schema`, released on destruction.
 */
struct array_view {
  ArrowArrayView view{};
  array_view(ArrowSchema const* schema, ArrowArray const* array)
  {
    NANOARROW_THROW_NOT_OK(ArrowArrayViewInitFromSchema(&view, schema, nullptr));
    ArrowError error;
    if (ArrowArrayViewSetArray(&view, array, &error) != NANOARROW_OK) {
      throw std::runtime_error(error.message);
    }
  }
  ~array_view() { ArrowArrayViewReset(&view); }
  array_view(array_view const&)            = delete;
  array_view& operator=(array_view const&) = delete;
};

/**
 * @brief Compare `n` logical rows of two Arrow arrays, starting at row `e` of `expected` and
 * row `a` of `actual`.
 *
 * Compares values and nulls, not the physical layout, since `cudf::to_arrow_host` keeps
 * slicing offsets that packed data does not have.
 */
void compare_rows(
  ArrowArrayView const* expected, int64_t e, ArrowArrayView const* actual, int64_t a, int64_t n)
{
  ASSERT_EQ(expected->storage_type, actual->storage_type);
  for (int64_t i = 0; i < n; ++i) {
    auto const ei      = e + i;
    auto const ai      = a + i;
    auto const is_null = ArrowArrayViewIsNull(expected, ei);
    ASSERT_EQ(is_null, ArrowArrayViewIsNull(actual, ai)) << "row " << i;
    if (is_null) { continue; }
    switch (expected->storage_type) {
      case NANOARROW_TYPE_BOOL:
        ASSERT_EQ(ArrowArrayViewGetIntUnsafe(expected, ei), ArrowArrayViewGetIntUnsafe(actual, ai));
        break;
      case NANOARROW_TYPE_STRING:
      case NANOARROW_TYPE_LARGE_STRING: {
        auto const ev = ArrowArrayViewGetBytesUnsafe(expected, ei);
        auto const av = ArrowArrayViewGetBytesUnsafe(actual, ai);
        ASSERT_EQ(std::string(ev.data.as_char, ev.size_bytes),
                  std::string(av.data.as_char, av.size_bytes));
        break;
      }
      case NANOARROW_TYPE_LIST: {
        auto const e_begin = ArrowArrayViewListChildOffset(expected, expected->offset + ei);
        auto const e_end   = ArrowArrayViewListChildOffset(expected, expected->offset + ei + 1);
        auto const a_begin = ArrowArrayViewListChildOffset(actual, actual->offset + ai);
        auto const a_end   = ArrowArrayViewListChildOffset(actual, actual->offset + ai + 1);
        ASSERT_EQ(e_end - e_begin, a_end - a_begin);
        compare_rows(expected->children[0], e_begin, actual->children[0], a_begin, e_end - e_begin);
        break;
      }
      case NANOARROW_TYPE_STRUCT:
        ASSERT_EQ(expected->n_children, actual->n_children);
        for (int64_t c = 0; c < expected->n_children; ++c) {
          compare_rows(expected->children[c],
                       expected->offset + ei,
                       actual->children[c],
                       actual->offset + ai,
                       1);
        }
        break;
      default: {
        if (expected->dictionary != nullptr) {
          ASSERT_NE(actual->dictionary, nullptr);
          compare_rows(expected->dictionary,
                       ArrowArrayViewGetIntUnsafe(expected, ei),
                       actual->dictionary,
                       ArrowArrayViewGetIntUnsafe(actual, ai),
                       1);
          break;
        }
        auto const size = expected->layout.element_size_bits[1] / 8;
        ASSERT_EQ(size, actual->layout.element_size_bits[1] / 8);
        auto const* ev = expected->buffer_views[1].data.as_uint8 + (expected->offset + ei) * size;
        auto const* av = actual->buffer_views[1].data.as_uint8 + (actual->offset + ai) * size;
        ASSERT_EQ(std::memcmp(ev, av, size), 0) << "row " << i;
      }
    }
  }
}

/**
 * @brief Recursively compare the formats, names and flags of two schemas.
 */
void expect_same_schema(ArrowSchema const* expected, ArrowSchema const* actual)
{
  ASSERT_EQ(std::string(expected->format), std::string(actual->format));
  EXPECT_EQ(std::string(expected->name ? expected->name : ""),
            std::string(actual->name ? actual->name : ""));
  EXPECT_EQ(expected->flags, actual->flags);
  ASSERT_EQ(expected->n_children, actual->n_children);
  for (int64_t i = 0; i < expected->n_children; ++i) {
    expect_same_schema(expected->children[i], actual->children[i]);
  }
  ASSERT_EQ(expected->dictionary == nullptr, actual->dictionary == nullptr);
  if (expected->dictionary != nullptr) {
    expect_same_schema(expected->dictionary, actual->dictionary);
  }
}

/**
 * @brief The metadata and payload of a packed table, with the payload copied to host memory.
 */
struct host_packed {
  std::vector<uint8_t> metadata;
  std::vector<uint8_t> data;
};

/**
 * @brief A function that packs a table and copies the result to host memory.
 */
using packer = host_packed (*)(cudf::table_view const&);

/**
 * @brief Copy `bytes` bytes of device memory at `ptr` to host memory.
 */
std::vector<uint8_t> copy_to_host(void const* ptr, std::size_t bytes, cuda::stream_ref stream)
{
  return cudf::detail::make_std_vector(
    cudf::device_span<uint8_t const>{static_cast<uint8_t const*>(ptr), bytes}, stream);
}

/**
 * @brief Pack `table` with `cudf::pack` and copy the payload to host memory.
 */
host_packed pack_to_host(cudf::table_view const& table)
{
  auto const stream = cudf::test::get_default_stream();
  auto packed       = cudf::pack(table, stream);
  return {packed.metadata ? *packed.metadata : std::vector<uint8_t>{},
          copy_to_host(packed.gpu_data->data(), packed.gpu_data->size(), stream)};
}

/**
 * @brief Pack `table` with `pack_into` and the given codec, and copy the payload to host memory.
 */
host_packed pack_into_host(cudf::table_view const& table,
                           cudf::experimental::pack_compression compression)
{
  namespace cx      = cudf::experimental;
  auto const stream = cudf::test::get_default_stream();
  auto const plan   = cx::prepare_pack(table, cx::pack_options{compression}, stream);
  auto buffer       = cuda::device_buffer<uint8_t>(
    stream, cudf::get_current_device_resource_ref(), plan.sizes().payload_bytes, cuda::no_init);
  auto result = cx::pack_into(plan, std::span<uint8_t>{buffer.data(), buffer.size()});
  return {std::move(result.metadata), copy_to_host(buffer.data(), result.payload_bytes, stream)};
}

/**
 * @brief Pack `table` with `pack_into`, uncompressed, and copy the payload to host memory.
 */
host_packed pack_into_host_uncompressed(cudf::table_view const& table)
{
  return pack_into_host(table, cudf::experimental::pack_compression::none);
}

/**
 * @brief Pack `table` with `chunked_pack` and copy the payload to host memory, chunk by chunk.
 */
host_packed chunked_pack_to_host(cudf::table_view const& table)
{
  auto const stream = cudf::test::get_default_stream();
  auto bounce       = cuda::device_buffer<uint8_t>(
    stream, cudf::get_current_device_resource_ref(), 1024 * 1024, cuda::no_init);
  auto packer = cudf::chunked_pack::create(table, bounce.size(), stream);
  host_packed out{*packer->build_metadata(), {}};
  out.data.reserve(packer->get_total_contiguous_size());
  while (packer->has_next()) {
    auto const bytes = packer->next(cudf::device_span<uint8_t>{bounce.data(), bounce.size()});
    auto const chunk = copy_to_host(bounce.data(), bytes, stream);
    out.data.insert(out.data.end(), chunk.begin(), chunk.end());
  }
  return out;
}

/**
 * @brief Tests of `unpack_to_arrow_host` and `unpack_to_arrow_schema`.
 */
struct PackedArrowHostTest : public cudf::test::BaseFixture {
  /**
   * @brief Check that `unpack_to_arrow_host` on the output of `pack_with` matches
   * `cudf::to_arrow_host`.
   */
  void expect_unpack_matches_to_arrow_host(cudf::table_view const& table,
                                           packer pack_with = pack_to_host)
  {
    auto const packed = pack_with(table);
    auto const meta   = make_columns_metadata(table);

    auto harness = cudf::test::memory_resource_test_harness{};
    cudf::unique_device_array_t got{nullptr, nullptr};
    cudf::unique_schema_t got_schema{nullptr, nullptr};
    {
      auto const scope = harness.fail_on_current_device_resource_use();
      got              = cudf::experimental::unpack_to_arrow_host(packed.metadata, packed.data);
      got_schema       = cudf::experimental::unpack_to_arrow_schema(packed.metadata, meta);
    }
    ASSERT_EQ(got->device_type, ARROW_DEVICE_CPU);

    // `unpack_to_arrow_schema` matches `cudf::to_arrow_schema` of the unpacked table.
    // The reference schema comes from the payload unpacked on the device.
    auto const stream          = cudf::test::get_default_stream();
    auto const d_data          = cuda::device_buffer<uint8_t>(stream,
                                                     cudf::get_current_device_resource_ref(),
                                                     packed.data.data(),
                                                     packed.data.data() + packed.data.size());
    auto const unpacked        = cudf::unpack(std::span<uint8_t const>{packed.metadata},
                                       packed.data.empty() ? nullptr : d_data.data());
    auto const expected_schema = cudf::to_arrow_schema(unpacked, meta);
    expect_same_schema(expected_schema.get(), got_schema.get());

    auto const expected = cudf::to_arrow_host(table, stream);
    auto const e        = array_view{expected_schema.get(), &expected->array};
    auto a              = array_view{got_schema.get(), &got->array};
    ASSERT_EQ(e.view.length, a.view.length);
    compare_rows(&e.view, 0, &a.view, 0, e.view.length);

    // The result is a valid Arrow array on its own.
    ArrowError error;
    EXPECT_EQ(ArrowArrayViewValidate(&a.view, NANOARROW_VALIDATION_LEVEL_FULL, &error),
              NANOARROW_OK)
      << error.message;
  }
};

/**
 * @brief A table with a column of every fixed-width type, some with nulls.
 */
std::unique_ptr<cudf::table> make_fixed_width_table()
{
  std::vector<std::unique_ptr<cudf::column>> cols;
  cols.push_back(fwcw<int8_t>({1, -2, 3, 4, 5}, null_at(1)).release());
  cols.push_back(fwcw<int16_t>({1, 2, 3, 4, 5}).release());
  cols.push_back(fwcw<int32_t>({1, 2, 3, 4, 5}, nulls_at({0, 4})).release());
  cols.push_back(fwcw<int64_t>({1, 2, 3, 4, 5}).release());
  cols.push_back(fwcw<uint8_t>({1, 2, 3, 4, 5}).release());
  cols.push_back(fwcw<uint16_t>({1, 2, 3, 4, 5}, null_at(2)).release());
  cols.push_back(fwcw<uint32_t>({1, 2, 3, 4, 5}).release());
  cols.push_back(fwcw<uint64_t>({1, 2, 3, 4, 5}).release());
  cols.push_back(fwcw<float>({1.5f, 2.f, 3.f, 4.f, 5.f}, null_at(3)).release());
  cols.push_back(fwcw<double>({1.5, 2., 3., 4., 5.}).release());
  cols.push_back(fwcw<bool>({true, false, true, true, false}, null_at(4)).release());
  cols.push_back(fwcw<bool>({true, false, true, true, false}).release());
  cols.push_back(cudf::test::fixed_width_column_wrapper<cudf::timestamp_D, cudf::timestamp_D::rep>(
                   {1, 2, 3, 4, 5})
                   .release());
  cols.push_back(cudf::test::fixed_width_column_wrapper<cudf::timestamp_s, cudf::timestamp_s::rep>(
                   {1, 2, 3, 4, 5}, null_at(0))
                   .release());
  cols.push_back(
    cudf::test::fixed_width_column_wrapper<cudf::timestamp_ms, cudf::timestamp_ms::rep>(
      {1, 2, 3, 4, 5})
      .release());
  cols.push_back(
    cudf::test::fixed_width_column_wrapper<cudf::timestamp_us, cudf::timestamp_us::rep>(
      {1, 2, 3, 4, 5})
      .release());
  cols.push_back(
    cudf::test::fixed_width_column_wrapper<cudf::timestamp_ns, cudf::timestamp_ns::rep>(
      {1, 2, 3, 4, 5})
      .release());
  cols.push_back(
    cudf::test::fixed_width_column_wrapper<cudf::duration_s, cudf::duration_s::rep>({1, 2, 3, 4, 5})
      .release());
  cols.push_back(cudf::test::fixed_width_column_wrapper<cudf::duration_ms, cudf::duration_ms::rep>(
                   {1, 2, 3, 4, 5})
                   .release());
  cols.push_back(cudf::test::fixed_width_column_wrapper<cudf::duration_us, cudf::duration_us::rep>(
                   {1, 2, 3, 4, 5})
                   .release());
  cols.push_back(cudf::test::fixed_width_column_wrapper<cudf::duration_ns, cudf::duration_ns::rep>(
                   {1, 2, 3, 4, 5}, null_at(1))
                   .release());
  cols.push_back(cudf::test::fixed_point_column_wrapper<int32_t>(
                   {1, 2, 3, 4, 5}, null_at(2), numeric::scale_type{-2})
                   .release());
  cols.push_back(
    cudf::test::fixed_point_column_wrapper<int64_t>({1, 2, 3, 4, 5}, numeric::scale_type{3})
      .release());
  cols.push_back(
    cudf::test::fixed_point_column_wrapper<__int128_t>({1, 2, 3, 4, 5}, numeric::scale_type{-10})
      .release());
  return std::make_unique<cudf::table>(std::move(cols));
}

/**
 * @brief A table of strings, lists, a struct and dictionaries, some with nulls.
 */
std::unique_ptr<cudf::table> make_nested_table()
{
  std::vector<std::unique_ptr<cudf::column>> cols;
  cols.push_back(strcw({"a", "", "bcd", "efghijklmnop", "q"}, null_at(1)).release());
  cols.push_back(strcw({"", "", "", "", ""}).release());
  cols.push_back(lcw<int32_t>{{{1, 2}, {}, {3}, {4, 5, 6}, {7}}, null_at(1)}.release());
  cols.push_back(lcw<cudf::string_view>{{"a", "b"}, {}, {"c"}, {"", "d"}, {"e"}}.release());
  cols.push_back(lcw<int64_t>{{{1}, {2, 3}}, {}, {{}}, {{4}, {}, {5}}, {{6}}}.release());
  {
    auto ints = fwcw<int32_t>({1, 2, 3, 4, 5}, null_at(3));
    auto strs = strcw({"x", "y", "z", "w", "v"}, null_at(0));
    auto list = lcw<int32_t>{{1}, {2, 3}, {}, {4}, {5}};
    cols.push_back(structs({ints, strs, list}, null_at(2)).release());
  }
  {
    auto keys = strcw({"b", "a", "b", "c", "a"}, null_at(2));
    cols.push_back(cudf::dictionary::encode(keys));
  }
  {
    auto values = fwcw<int64_t>({10, 20, 10, 30, 20});
    cols.push_back(cudf::dictionary::encode(values, cudf::data_type{cudf::type_id::INT8}));
  }
  return std::make_unique<cudf::table>(std::move(cols));
}

}  // namespace

TEST_F(PackedArrowHostTest, UnpackFixedWidth)
{
  expect_unpack_matches_to_arrow_host(make_fixed_width_table()->view());
}

TEST_F(PackedArrowHostTest, UnpackNested)
{
  expect_unpack_matches_to_arrow_host(make_nested_table()->view());
}

TEST_F(PackedArrowHostTest, UnpackSliced)
{
  // Packing a slice rebases offsets to zero and shifts null masks to bit zero.
  auto const fixed  = make_fixed_width_table();
  auto const nested = make_nested_table();
  for (auto [begin, end] : {std::pair{1, 4}, std::pair{3, 5}, std::pair{2, 2}}) {
    expect_unpack_matches_to_arrow_host(cudf::slice(fixed->view(), {begin, end})[0]);
    expect_unpack_matches_to_arrow_host(cudf::slice(nested->view(), {begin, end})[0]);
  }
}

TEST_F(PackedArrowHostTest, UnpackManyRows)
{
  // More than one null mask word and a row count that is not a multiple of 32
  auto constexpr num_rows = 1000;
  auto const seq = cudf::detail::make_counting_transform_iterator(0, [](auto i) { return i; });
  auto const validity =
    cudf::detail::make_counting_transform_iterator(0, [](auto i) { return i % 7 != 0; });
  auto const ints = fwcw<int32_t>(seq, seq + num_rows, validity);
  auto const bool_iter =
    cudf::detail::make_counting_transform_iterator(0, [](auto i) { return i % 3 == 0; });
  auto const bools        = fwcw<bool>(bool_iter, bool_iter + num_rows, validity);
  auto const strings_iter = cudf::detail::make_counting_transform_iterator(
    0, [](auto i) { return std::string(i % 17, 'a' + i % 26); });
  auto const strs  = strcw(strings_iter, strings_iter + num_rows, validity);
  auto const table = cudf::table_view{{ints, bools, strs}};
  expect_unpack_matches_to_arrow_host(table);
  expect_unpack_matches_to_arrow_host(cudf::slice(table, {37, 999})[0]);
}

TEST_F(PackedArrowHostTest, UnpackLargeStrings)
{
  auto offsets = fwcw<int64_t>({0, 1, 3, 3, 6}).release();
  std::string const chars{"abcdef"};
  auto const stream = cudf::test::get_default_stream();
  auto strings      = cudf::make_strings_column(
    4,
    std::move(offsets),
    cuda::device_buffer<char>{
      stream, cudf::get_current_device_resource_ref(), chars.begin(), chars.end()},
    1,
    cudf::test::detail::make_null_mask(null_at(2), null_at(2) + 4).first);
  expect_unpack_matches_to_arrow_host(cudf::table_view{{strings->view()}});
}

TEST_F(PackedArrowHostTest, UnpackEmpty)
{
  // Zero rows
  auto const zero_rows = make_nested_table();
  expect_unpack_matches_to_arrow_host(cudf::slice(zero_rows->view(), {0, 0})[0]);
  // Zero columns, with and without rows
  expect_unpack_matches_to_arrow_host(cudf::table_view{std::vector<cudf::column_view>{}, 7});
  expect_unpack_matches_to_arrow_host(cudf::table_view{});
}

TEST_F(PackedArrowHostTest, UnpackEmptyDictionary)
{
  // A dictionary without children, as `make_empty_column` creates
  auto const dictionary = cudf::make_empty_column(cudf::data_type{cudf::type_id::DICTIONARY32});
  expect_unpack_matches_to_arrow_host(cudf::table_view{{dictionary->view()}});
}

TEST_F(PackedArrowHostTest, UnpackPackInto)
{
  expect_unpack_matches_to_arrow_host(make_fixed_width_table()->view(),
                                      pack_into_host_uncompressed);
  expect_unpack_matches_to_arrow_host(make_nested_table()->view(), pack_into_host_uncompressed);
}

TEST_F(PackedArrowHostTest, UnpackChunkedPack)
{
  expect_unpack_matches_to_arrow_host(make_fixed_width_table()->view(), chunked_pack_to_host);
  expect_unpack_matches_to_arrow_host(make_nested_table()->view(), chunked_pack_to_host);
  // Larger than the 1 MB bounce buffer, so the payload is copied in several chunks
  auto const seq  = cudf::detail::make_counting_transform_iterator(0, [](auto i) { return i; });
  auto const ints = fwcw<int32_t>(seq, seq + 300'000);
  expect_unpack_matches_to_arrow_host(cudf::table_view{{ints}}, chunked_pack_to_host);
}

TEST_F(PackedArrowHostTest, UnpackCompressed)
{
  auto const seq    = cudf::detail::make_counting_transform_iterator(0, [](auto i) { return i; });
  auto const ints   = fwcw<int64_t>(seq, seq + 100'000);
  auto const table  = cudf::table_view{{ints}};
  auto const packed = pack_into_host(table, cudf::experimental::pack_compression::cascaded);
  EXPECT_THROW(cudf::experimental::unpack_to_arrow_host(packed.metadata, packed.data),
               std::invalid_argument);
  EXPECT_THROW(
    cudf::experimental::unpack_to_arrow_schema(packed.metadata, make_columns_metadata(table)),
    std::invalid_argument);
}

TEST_F(PackedArrowHostTest, UnpackOutOfBounds)
{
  auto const table      = make_fixed_width_table();
  auto const packed     = pack_to_host(table->view());
  auto const short_data = std::span<uint8_t const>{packed.data.data(), packed.data.size() / 2};
  EXPECT_THROW(cudf::experimental::unpack_to_arrow_host(packed.metadata, short_data),
               std::out_of_range);
  auto const short_metadata =
    std::span<uint8_t const>{packed.metadata.data(), packed.metadata.size() - 1};
  EXPECT_THROW(cudf::experimental::unpack_to_arrow_host(short_metadata, packed.data),
               cudf::logic_error);
}

TEST_F(PackedArrowHostTest, SchemaMetadataErrors)
{
  auto const table  = make_nested_table();
  auto const packed = pack_to_host(table->view());
  auto const meta   = make_columns_metadata(table->view());

  auto const too_few = std::span<cudf::column_metadata const>{meta}.first(meta.size() - 1);
  EXPECT_THROW(cudf::experimental::unpack_to_arrow_schema(packed.metadata, too_few),
               cudf::logic_error);
  std::vector<cudf::column_metadata> too_many{meta};
  too_many.emplace_back("extra");
  EXPECT_THROW(cudf::experimental::unpack_to_arrow_schema(packed.metadata, too_many),
               cudf::logic_error);
  auto const short_metadata =
    std::span<uint8_t const>{packed.metadata.data(), packed.metadata.size() - 1};
  EXPECT_THROW(cudf::experimental::unpack_to_arrow_schema(short_metadata, meta), cudf::logic_error);

  // The metadata of the list column names only its offsets
  auto one_child        = meta;
  auto const list_index = std::ranges::find_if(meta,
                                               [](auto const& m) {
                                                 return m.children_meta.size() == 2 &&
                                                        m.children_meta[0].name == "offsets";
                                               }) -
                          meta.begin();
  ASSERT_LT(list_index, static_cast<std::ptrdiff_t>(meta.size()));
  one_child[list_index].children_meta.pop_back();
  EXPECT_THROW(cudf::experimental::unpack_to_arrow_schema(packed.metadata, one_child),
               cudf::logic_error);
}

/**
 * @brief Pack the metadata of the views made by `make_views` from the unpacked columns of `table`.
 */
template <typename MakeViews>
host_packed repack_metadata(cudf::table_view const& table, MakeViews make_views)
{
  auto const stream   = cudf::test::get_default_stream();
  auto packed         = cudf::pack(table, stream);
  auto const unpacked = cudf::unpack(packed);
  auto const views    = make_views(unpacked);
  return {cudf::pack_metadata(cudf::table_view{views},
                              static_cast<uint8_t const*>(packed.gpu_data->data()),
                              packed.gpu_data->size()),
          copy_to_host(packed.gpu_data->data(), packed.gpu_data->size(), stream)};
}

/**
 * @brief Expect both `unpack_to_arrow_host` and `unpack_to_arrow_schema` to reject `packed`.
 */
void expect_malformed(host_packed const& packed)
{
  EXPECT_THROW(cudf::experimental::unpack_to_arrow_host(packed.metadata, packed.data),
               std::invalid_argument);
  EXPECT_THROW(cudf::experimental::unpack_to_arrow_schema(
                 packed.metadata, std::vector<cudf::column_metadata>{cudf::column_metadata{"a"}}),
               std::invalid_argument);
}

TEST_F(PackedArrowHostTest, NullCountExceedsRows)
{
  auto const ints   = fwcw<int32_t>({1, 2, 3}, {1, 0, 1});
  auto const packed = repack_metadata(cudf::table_view{{ints}}, [](cudf::table_view const& t) {
    auto const col = t.column(0);
    return std::vector<cudf::column_view>{
      cudf::column_view{col.type(), col.size(), col.head(), col.null_mask(), 4}};
  });
  expect_malformed(packed);
}

TEST_F(PackedArrowHostTest, DictionaryWithOneChild)
{
  auto const ints   = fwcw<int32_t>({0, 1, 0});
  auto const packed = repack_metadata(cudf::table_view{{ints}}, [](cudf::table_view const& t) {
    return std::vector<cudf::column_view>{make_dictionary(t.num_rows(), {t.column(0)})};
  });
  expect_malformed(packed);
}

TEST_F(PackedArrowHostTest, DictionaryWithNonIndexIndices)
{
  auto const indices = fwcw<float>({0, 1, 0});
  auto const keys    = strcw({"a", "b", "c"});
  expect_malformed(
    repack_metadata(cudf::table_view{{indices, keys}}, [](cudf::table_view const& t) {
      return std::vector<cudf::column_view>{make_dictionary(3, {t.column(0), t.column(1)})};
    }));
}

TEST_F(PackedArrowHostTest, DictionaryWithTooFewIndices)
{
  auto const indices = fwcw<int32_t>({0, 1});
  auto const keys    = strcw({"a", "b"});
  expect_malformed(
    repack_metadata(cudf::table_view{{indices, keys}}, [](cudf::table_view const& t) {
      return std::vector<cudf::column_view>{make_dictionary(3, {t.column(0), t.column(1)})};
    }));
}

TEST_F(PackedArrowHostTest, DictionaryIndexOutsideKeys)
{
  auto const indices = fwcw<int32_t>({0, 3, 1});
  auto const keys    = strcw({"a", "b", "c"});
  auto const packed =
    repack_metadata(cudf::table_view{{indices, keys}}, [](cudf::table_view const& t) {
      return std::vector<cudf::column_view>{make_dictionary(3, {t.column(0), t.column(1)})};
    });
  EXPECT_THROW(cudf::experimental::unpack_to_arrow_host(packed.metadata, packed.data),
               std::invalid_argument);
}

TEST_F(PackedArrowHostTest, DictionaryNullIndexOutsideKeys)
{
  // The index of a null row is not checked. As in a cudf dictionary, the null mask belongs to the
  // dictionary and the indices have none.
  auto const indices = fwcw<int32_t>({0, 3, 1}, {1, 0, 1});
  auto const keys    = strcw({"a", "b", "c"});
  auto const packed =
    repack_metadata(cudf::table_view{{indices, keys}}, [](cudf::table_view const& t) {
      auto const idx = t.column(0);
      return std::vector<cudf::column_view>{cudf::column_view{
        cudf::data_type{cudf::type_id::DICTIONARY32},
        3,
        nullptr,
        idx.null_mask(),
        1,
        0,
        {cudf::column_view{idx.type(), idx.size(), idx.head(), nullptr, 0}, t.column(1)}}};
    });
  EXPECT_NO_THROW(std::ignore =
                    cudf::experimental::unpack_to_arrow_host(packed.metadata, packed.data));
}

TEST_F(PackedArrowHostTest, StringsWithInt16Offsets)
{
  // Both columns of the packed table have three rows
  auto const strings = strcw({"a", "b", "c"});
  auto const offsets = fwcw<int16_t>({0, 2, 3});
  expect_malformed(
    repack_metadata(cudf::table_view{{strings, offsets}}, [](cudf::table_view const& t) {
      auto const s = t.column(0);
      return std::vector<cudf::column_view>{
        cudf::column_view{s.type(), s.size(), s.head(), nullptr, 0, 0, {t.column(1)}}};
    }));
}

TEST_F(PackedArrowHostTest, ListWithInt64Offsets)
{
  auto const offsets = fwcw<int64_t>({0, 1, 2});
  auto const child   = fwcw<int32_t>({10, 20, 30});
  expect_malformed(
    repack_metadata(cudf::table_view{{offsets, child}}, [](cudf::table_view const& t) {
      return std::vector<cudf::column_view>{make_list(2, {t.column(0), t.column(1)})};
    }));
}

TEST_F(PackedArrowHostTest, ListWithThreeChildren)
{
  auto const offsets = fwcw<int32_t>({0, 1, 2});
  auto const child   = fwcw<int32_t>({10, 20, 30});
  auto const extra   = fwcw<int32_t>({1, 2, 3});
  expect_malformed(
    repack_metadata(cudf::table_view{{offsets, child, extra}}, [](cudf::table_view const& t) {
      return std::vector<cudf::column_view>{make_list(2, {t.column(0), t.column(1), t.column(2)})};
    }));
}

TEST_F(PackedArrowHostTest, ListOffsetPastChild)
{
  auto const offsets = fwcw<int32_t>({0, 2, 5});
  auto const child   = fwcw<int32_t>({1, 2, 3});
  auto const packed =
    repack_metadata(cudf::table_view{{offsets, child}}, [](cudf::table_view const& t) {
      return std::vector<cudf::column_view>{make_list(2, {t.column(0), t.column(1)})};
    });
  EXPECT_THROW(cudf::experimental::unpack_to_arrow_host(packed.metadata, packed.data),
               std::invalid_argument);
}

TEST_F(PackedArrowHostTest, StringsOffsetsWithNulls)
{
  // Both columns of the packed table have three rows
  auto const strings = strcw({"a", "b", "c"});
  auto const offsets = fwcw<int32_t>({0, 1, 2}, {1, 0, 1});
  expect_malformed(
    repack_metadata(cudf::table_view{{strings, offsets}}, [](cudf::table_view const& t) {
      return std::vector<cudf::column_view>{
        cudf::column_view{cudf::data_type{cudf::type_id::STRING},
                          2,
                          t.column(0).head(),
                          nullptr,
                          0,
                          0,
                          {t.column(1)}}};
    }));
}

TEST_F(PackedArrowHostTest, NullCountDisagreesWithMask)
{
  // The null mask has one null, the metadata records two
  auto const ints   = fwcw<int32_t>({1, 2, 3}, {1, 0, 1});
  auto const packed = repack_metadata(cudf::table_view{{ints}}, [](cudf::table_view const& t) {
    auto const col = t.column(0);
    return std::vector<cudf::column_view>{
      cudf::column_view{col.type(), col.size(), col.head(), col.null_mask(), 2}};
  });
  EXPECT_THROW(cudf::experimental::unpack_to_arrow_host(packed.metadata, packed.data),
               std::invalid_argument);
}

TEST_F(PackedArrowHostTest, StringsWithDecreasingOffsets)
{
  // Both columns of the packed table have three rows
  auto const strings = strcw({"a", "b", "c"});
  auto const offsets = fwcw<int32_t>({0, 3, 2});
  auto const packed =
    repack_metadata(cudf::table_view{{strings, offsets}}, [](cudf::table_view const& t) {
      return std::vector<cudf::column_view>{
        cudf::column_view{cudf::data_type{cudf::type_id::STRING},
                          2,
                          t.column(0).head(),
                          nullptr,
                          0,
                          0,
                          {t.column(1)}}};
    });
  EXPECT_THROW(cudf::experimental::unpack_to_arrow_host(packed.metadata, packed.data),
               std::invalid_argument);
}

TEST_F(PackedArrowHostTest, ListWithDecreasingOffsets)
{
  auto const offsets = fwcw<int32_t>({0, 3, 2});
  auto const child   = fwcw<int32_t>({1, 2, 3});
  auto const packed =
    repack_metadata(cudf::table_view{{offsets, child}}, [](cudf::table_view const& t) {
      return std::vector<cudf::column_view>{make_list(2, {t.column(0), t.column(1)})};
    });
  EXPECT_THROW(cudf::experimental::unpack_to_arrow_host(packed.metadata, packed.data),
               std::invalid_argument);
}

TEST_F(PackedArrowHostTest, StructChildRowsDiffer)
{
  auto const child = fwcw<int32_t>({1, 2, 3});
  expect_malformed(repack_metadata(cudf::table_view{{child}}, [](cudf::table_view const& t) {
    return std::vector<cudf::column_view>{cudf::column_view{
      cudf::data_type{cudf::type_id::STRUCT}, 2, nullptr, nullptr, 0, 0, {t.column(0)}}};
  }));
}

namespace {

/**
 * @brief An Arrow table in host memory, with its schema.
 */
struct host_arrow {
  cudf::unique_schema_t schema;       ///< The Arrow schema
  cudf::unique_device_array_t array;  ///< The Arrow data, with a device type of CPU
};

/**
 * @brief The Arrow schema of `table`, with the column names of `make_columns_metadata`.
 */
cudf::unique_schema_t make_schema(cudf::table_view const& table)
{
  return cudf::to_arrow_schema(table, make_columns_metadata(table));
}

/**
 * @brief Copy `table` to Arrow host data with `cudf::to_arrow_host`.
 */
host_arrow to_host_arrow(cudf::table_view const& table)
{
  return {make_schema(table), cudf::to_arrow_host(table, cudf::test::get_default_stream())};
}

/**
 * @brief Remove the null masks of `col` and its children that have no nulls.
 */
void drop_all_valid_masks(cudf::column& col)
{
  if (col.nullable() && col.null_count() == 0) {
    col.set_null_mask(cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED), 0);
  }
  std::ranges::for_each(std::views::iota(0, col.num_children()),
                        [&](cudf::size_type i) { drop_all_valid_masks(col.child(i)); });
}

/**
 * @brief A shallow copy of `array` showing `length` rows from `offset`, without a release callback.
 */
ArrowArray slice_batch(ArrowArray const& array, int64_t offset, int64_t length)
{
  ArrowArray result = array;
  result.offset     = array.offset + offset;
  result.length     = length;
  // Unknown for the slice, unless there is no validity, which then means no nulls
  result.null_count = array.buffers[0] == nullptr ? 0 : -1;
  result.release    = nullptr;
  return result;
}

/**
 * @brief The same rows as `slice_batch`, with the offset applied to the children of the struct.
 */
struct sliced_children {
  std::vector<ArrowArray> children;   ///< The sliced children
  std::vector<ArrowArray*> pointers;  ///< Pointers to `children`, for `array`
  ArrowArray array{};                 ///< The struct array, with offset zero

  /**
   * @brief Slice `length` rows from `offset` of the children of `input`.
   */
  sliced_children(ArrowArray const& input, int64_t offset, int64_t length)
  {
    std::ranges::transform(
      std::span{input.children, static_cast<std::size_t>(input.n_children)},
      std::back_inserter(children),
      [&](ArrowArray const* child) { return slice_batch(*child, input.offset + offset, length); });
    std::ranges::transform(
      children, std::back_inserter(pointers), [](ArrowArray& child) { return &child; });
    array          = slice_batch(input, 0, length);
    array.offset   = 0;
    array.children = pointers.data();
  }
};

/**
 * @brief Append the string `value` to `array`.
 */
void append_string(ArrowArray* array, std::string_view value)
{
  NANOARROW_THROW_NOT_OK(ArrowArrayAppendString(
    array, ArrowStringView{value.data(), static_cast<int64_t>(value.size())}));
}

/**
 * @brief Arrow host data built with nanoarrow, a struct with one child per column.
 */
struct nanoarrow_table {
  nanoarrow::UniqueSchema schema;  ///< The struct schema
  nanoarrow::UniqueArray array;    ///< The struct array

  /**
   * @brief `packed_size_from_arrow_host` of `input`, by default the table itself.
   */
  [[nodiscard]] std::size_t packed_size(ArrowArray const* input = nullptr) const
  {
    return cudf::experimental::packed_size_from_arrow_host(schema.get(),
                                                           input != nullptr ? input : array.get());
  }
};

/**
 * @brief Build a struct of `num_columns` columns and `num_rows` rows with nanoarrow.
 *
 * @param set_types Sets the types of the columns, the children of the struct schema
 * @param append_row Appends row `i` to the columns, the children of the struct array
 * @param finish Called before the array is finished, for example to append dictionary keys
 */
nanoarrow_table make_table(int64_t num_columns,
                           std::function<void(ArrowSchema*)> const& set_types,
                           int num_rows,
                           std::function<void(ArrowArray*, int)> const& append_row,
                           std::function<void(ArrowArray*)> const& finish = {})
{
  nanoarrow_table table;
  ArrowSchemaInit(table.schema.get());
  NANOARROW_THROW_NOT_OK(ArrowSchemaSetTypeStruct(table.schema.get(), num_columns));
  set_types(table.schema.get());
  NANOARROW_THROW_NOT_OK(ArrowArrayInitFromSchema(table.array.get(), table.schema.get(), nullptr));
  NANOARROW_THROW_NOT_OK(ArrowArrayStartAppending(table.array.get()));
  for (int i = 0; i < num_rows; ++i) {
    append_row(table.array.get(), i);
    NANOARROW_THROW_NOT_OK(ArrowArrayFinishElement(table.array.get()));
  }
  if (finish) { finish(table.array.get()); }
  NANOARROW_THROW_NOT_OK(ArrowArrayFinishBuildingDefault(table.array.get(), nullptr));
  return table;
}

/**
 * @brief Set the type of the only column of a struct schema to `type`.
 */
std::function<void(ArrowSchema*)> one_column(ArrowType type)
{
  return [type](ArrowSchema* schema) {
    NANOARROW_THROW_NOT_OK(ArrowSchemaSetType(schema->children[0], type));
  };
}

/**
 * @brief A table packed with `pack_from_arrow_host` and unpacked on the device.
 */
struct unpacked_table {
  std::vector<uint8_t> metadata;         ///< The packed metadata
  cuda::device_buffer<uint8_t> payload;  ///< The packed payload, copied to the device
  cudf::table_view view;                 ///< The unpacked table, which points into `payload`
};

/**
 * @brief Pack `input` with `pack_from_arrow_host` and unpack it on the device.
 */
unpacked_table pack_and_unpack(ArrowSchema const* schema, ArrowArray const* input)
{
  auto const stream = cudf::test::get_default_stream();
  std::vector<uint8_t> data(cudf::experimental::packed_size_from_arrow_host(schema, input));
  auto metadata = cudf::experimental::pack_from_arrow_host(schema, input, data);
  auto payload  = cuda::device_buffer<uint8_t>(
    stream, cudf::get_current_device_resource_ref(), data.data(), data.data() + data.size());
  // The copy reads `data`, which is freed on return
  stream.sync();
  auto const view = cudf::unpack(std::span<uint8_t const>{metadata}, payload.data());
  return {std::move(metadata), std::move(payload), view};
}

}  // namespace

struct PackFromArrowHostTest : public PackedArrowHostTest {
  /**
   * @brief Pack `input` with `pack_from_arrow_host` and compare with `cudf::pack` of the
   * table that `cudf::from_arrow_host` builds from `expected`.
   */
  void expect_pack_matches_from_arrow_host(ArrowSchema const* schema,
                                           ArrowArray const* input,
                                           ArrowArray const* expected)
  {
    auto const stream = cudf::test::get_default_stream();

    auto harness = cudf::test::memory_resource_test_harness{};
    std::vector<uint8_t> data;
    std::vector<uint8_t> metadata;
    {
      auto const scope = harness.fail_on_current_device_resource_use();
      data.assign(cudf::experimental::packed_size_from_arrow_host(schema, input), uint8_t{0xAA});
      metadata = cudf::experimental::pack_from_arrow_host(schema, input, data);
    }

    ArrowDeviceArray const device_expected{*expected, -1, ARROW_DEVICE_CPU};
    // `pack_from_arrow_host` creates a null mask only for columns with nulls
    auto const from_arrow = [&] {
      auto result = cudf::from_arrow_host(schema, &device_expected, stream);
      if (result->num_columns() == 0) { return result; }
      auto columns = result->release();
      for (auto& col : columns) {
        drop_all_valid_masks(*col);
      }
      return std::make_unique<cudf::table>(std::move(columns));
    }();

    // The payload unpacks on the device to the same table
    auto const d_data = cuda::device_buffer<uint8_t>(
      stream, cudf::get_current_device_resource_ref(), data.data(), data.data() + data.size());
    auto const got = cudf::unpack(std::span<uint8_t const>{metadata}, d_data.data());
    // `pack_from_arrow_host` keeps non-empty nulls, which `from_arrow_host` purges, so the
    // layouts match only without them
    // TODO: Purge non-empty nulls in `pack_from_arrow_host` as well
    if (std::ranges::none_of(
          got, [&](auto const& col) { return cudf::has_nonempty_nulls(col, stream); })) {
      auto const packed            = cudf::pack(from_arrow->view(), stream);
      auto const expected_metadata = packed.metadata ? *packed.metadata : std::vector<uint8_t>{};
      EXPECT_EQ(expected_metadata, metadata);
      EXPECT_EQ(packed.gpu_data->size(), data.size());
    }
    // A null row of a fixed-size list keeps its elements, which the comparison does not accept
    auto const purged = [&](cudf::table_view const& table) {
      std::vector<std::unique_ptr<cudf::column>> columns;
      std::ranges::transform(table, std::back_inserter(columns), [&](auto const& col) {
        return cudf::purge_nonempty_nulls(col, stream);
      });
      return std::make_unique<cudf::table>(std::move(columns), table.num_rows());
    };
    auto const expected_table = purged(from_arrow->view());
    CUDF_TEST_EXPECT_TABLES_EQUAL(expected_table->view(), purged(got)->view());
    auto const materialized = cudf::experimental::materialize(
      cudf::experimental::packed_data_view{metadata, {d_data.data(), d_data.size()}}, stream);
    CUDF_TEST_EXPECT_TABLES_EQUAL(expected_table->view(), purged(materialized->view())->view());

    // and back to the same Arrow data as `cudf::to_arrow_host`, on the host
    auto const back            = cudf::experimental::unpack_to_arrow_host(metadata, data);
    auto const device_arrow    = cudf::to_arrow_host(from_arrow->view(), stream);
    auto const expected_schema = make_schema(from_arrow->view());
    auto const got_schema      = make_schema(got);
    auto const e               = array_view{expected_schema.get(), &device_arrow->array};
    auto const a               = array_view{got_schema.get(), &back->array};
    ASSERT_EQ(e.view.length, a.view.length);
    compare_rows(&e.view, 0, &a.view, 0, e.view.length);
  }

  /**
   * @brief Pack the Arrow host data of `table` and compare as above.
   */
  void expect_pack_matches_from_arrow_host(cudf::table_view const& table)
  {
    auto const arrow = to_host_arrow(table);
    expect_pack_matches_from_arrow_host(
      arrow.schema.get(), &arrow.array->array, &arrow.array->array);
  }
};

TEST_F(PackFromArrowHostTest, FixedWidth)
{
  expect_pack_matches_from_arrow_host(make_fixed_width_table()->view());
}

TEST_F(PackFromArrowHostTest, Nested)
{
  expect_pack_matches_from_arrow_host(make_nested_table()->view());
}

TEST_F(PackFromArrowHostTest, NullableFieldsWithoutNulls)
{
  // Polars marks every field as nullable. Only columns with nulls get a null mask.
  auto const table    = make_nested_table();
  auto const arrow    = to_host_arrow(table->view());
  auto const children = [](ArrowSchema* schema) {
    return std::span{schema->children, static_cast<std::size_t>(schema->n_children)};
  };
  std::function<void(ArrowSchema*)> set_nullable = [&](ArrowSchema* schema) {
    schema->flags |= ARROW_FLAG_NULLABLE;
    std::ranges::for_each(children(schema), set_nullable);
  };
  std::ranges::for_each(children(arrow.schema.get()), set_nullable);
  expect_pack_matches_from_arrow_host(arrow.schema.get(), &arrow.array->array, &arrow.array->array);

  // A column with a validity buffer but no nulls gets no null mask either, also when the producer
  // leaves the null count unknown
  auto all_valid = make_table(1, one_column(NANOARROW_TYPE_INT32), 3, [](ArrowArray* a, int i) {
    NANOARROW_THROW_NOT_OK(i == 1 ? ArrowArrayAppendNull(a->children[0], 1)
                                  : ArrowArrayAppendInt(a->children[0], i));
  });
  auto* col      = all_valid.array->children[0];
  ASSERT_NE(col->buffers[0], nullptr);
  ArrowBitSet(static_cast<uint8_t*>(const_cast<void*>(col->buffers[0])), 1);
  col->null_count = -1;
  expect_pack_matches_from_arrow_host(
    all_valid.schema.get(), all_valid.array.get(), all_valid.array.get());
  EXPECT_FALSE(
    pack_and_unpack(all_valid.schema.get(), all_valid.array.get()).view.column(0).nullable());
}

TEST_F(PackFromArrowHostTest, Sliced)
{
  // `cudf::to_arrow_host` of a slice keeps list offsets that do not start at zero
  auto const fixed  = make_fixed_width_table();
  auto const nested = make_nested_table();
  for (auto [begin, end] : {std::pair{1, 4}, std::pair{3, 5}}) {
    expect_pack_matches_from_arrow_host(cudf::slice(fixed->view(), {begin, end})[0]);
    expect_pack_matches_from_arrow_host(cudf::slice(nested->view(), {begin, end})[0]);
  }
}

TEST_F(PackFromArrowHostTest, ArrayOffsets)
{
  // Arrays that start inside a byte of the validity and boolean bitmaps
  for (auto const& table : {make_fixed_width_table(), make_nested_table()}) {
    auto const arrow = to_host_arrow(table->view());
    auto const& full = arrow.array->array;
    for (auto [offset, length] : {std::pair{1, 3}, std::pair{3, 2}, std::pair{2, 0}}) {
      auto const batch          = slice_batch(full, offset, length);
      auto const expected_table = cudf::slice(
        table->view(),
        {static_cast<cudf::size_type>(offset), static_cast<cudf::size_type>(offset + length)})[0];
      auto const expected = to_host_arrow(expected_table);
      expect_pack_matches_from_arrow_host(arrow.schema.get(), &batch, &expected.array->array);
    }
  }
}

TEST_F(PackFromArrowHostTest, ArrayAndChildOffsets)
{
  // A batch with an offset over a child with its own offset: rows 1 and 2 of a child that starts
  // at row 1 of [10, 20, 30, 40], so [30, 40]
  auto table = make_table(1, one_column(NANOARROW_TYPE_INT32), 4, [](ArrowArray* a, int i) {
    NANOARROW_THROW_NOT_OK(ArrowArrayAppendInt(a->children[0], (i + 1) * 10));
  });
  auto child = slice_batch(*table.array->children[0], 1, 3);
  ArrowArray* children[] = {&child};
  auto batch             = slice_batch(*table.array.get(), 1, 2);
  batch.children         = children;
  auto const expected    = sliced_children(batch, 0, 2);
  expect_pack_matches_from_arrow_host(table.schema.get(), &batch, &expected.array);
}

TEST_F(PackFromArrowHostTest, NullTopLevelRow)
{
  // The validity of the top-level struct is ignored, as in `cudf::from_arrow_host`: a null row of
  // it is a row of its columns' values, here [10, 20] under validity [false, true]
  nanoarrow::UniqueSchema schema;
  ArrowSchemaInit(schema.get());
  NANOARROW_THROW_NOT_OK(ArrowSchemaSetTypeStruct(schema.get(), 1));
  one_column(NANOARROW_TYPE_INT32)(schema.get());
  nanoarrow::UniqueArray array;
  NANOARROW_THROW_NOT_OK(ArrowArrayInitFromSchema(array.get(), schema.get(), nullptr));
  NANOARROW_THROW_NOT_OK(ArrowArrayStartAppending(array.get()));
  NANOARROW_THROW_NOT_OK(ArrowArrayAppendInt(array->children[0], 10));
  // A null top-level row over a valid value, which `ArrowArrayAppendNull` cannot build
  NANOARROW_THROW_NOT_OK(ArrowBitmapAppend(ArrowArrayValidityBitmap(array.get()), 0, 1));
  ++array->length;
  ++array->null_count;
  NANOARROW_THROW_NOT_OK(ArrowArrayAppendInt(array->children[0], 20));
  NANOARROW_THROW_NOT_OK(ArrowArrayFinishElement(array.get()));
  NANOARROW_THROW_NOT_OK(ArrowArrayFinishBuildingDefault(array.get(), nullptr));

  expect_pack_matches_from_arrow_host(schema.get(), array.get(), array.get());
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(pack_and_unpack(schema.get(), array.get()).view.column(0),
                                 fwcw<int32_t>({10, 20}));
}

TEST_F(PackFromArrowHostTest, ManyRows)
{
  auto constexpr num_rows = 1000;
  auto const seq = cudf::detail::make_counting_transform_iterator(0, [](auto i) { return i; });
  auto const validity =
    cudf::detail::make_counting_transform_iterator(0, [](auto i) { return i % 7 != 0; });
  auto const ints = fwcw<int32_t>(seq, seq + num_rows, validity);
  auto const bool_iter =
    cudf::detail::make_counting_transform_iterator(0, [](auto i) { return i % 3 == 0; });
  auto const bools        = fwcw<bool>(bool_iter, bool_iter + num_rows, validity);
  auto const strings_iter = cudf::detail::make_counting_transform_iterator(
    0, [](auto i) { return std::string(i % 17, 'a' + i % 26); });
  auto const strs  = strcw(strings_iter, strings_iter + num_rows, validity);
  auto const table = cudf::table_view{{ints, bools, strs}};
  expect_pack_matches_from_arrow_host(table);

  // Arrays that start inside a byte of the bitmaps, and at a later byte
  auto const arrow = to_host_arrow(table);
  for (auto offset : {37, 64}) {
    auto const batch    = slice_batch(arrow.array->array, offset, 500);
    auto const expected = to_host_arrow(cudf::slice(table, {offset, offset + 500})[0]);
    expect_pack_matches_from_arrow_host(arrow.schema.get(), &batch, &expected.array->array);
  }
}

TEST_F(PackFromArrowHostTest, LargeStrings)
{
  auto offsets = fwcw<int64_t>({0, 1, 3, 3, 6}).release();
  std::string const chars{"abcdef"};
  auto const stream = cudf::test::get_default_stream();
  auto strings      = cudf::make_strings_column(
    4,
    std::move(offsets),
    cuda::device_buffer<char>(
      stream, cudf::get_current_device_resource_ref(), chars.data(), chars.data() + chars.size()),
    1,
    cudf::test::detail::make_null_mask(null_at(2), null_at(2) + 4).first);
  expect_pack_matches_from_arrow_host(cudf::table_view{{strings->view()}});
}

TEST_F(PackFromArrowHostTest, Empty)
{
  expect_pack_matches_from_arrow_host(cudf::slice(make_nested_table()->view(), {0, 0})[0]);
  expect_pack_matches_from_arrow_host(cudf::slice(make_fixed_width_table()->view(), {0, 0})[0]);
  expect_pack_matches_from_arrow_host(cudf::table_view{std::vector<cudf::column_view>{}, 7});
  expect_pack_matches_from_arrow_host(cudf::table_view{});
}

TEST_F(PackFromArrowHostTest, ArrowOnlyLayouts)
{
  // Layouts that `cudf::to_arrow_host` does not produce: string views, large lists,
  // fixed-size lists and unsigned dictionary indices, with null rows.
  auto const repeat = [](std::string const& value, int n) {
    std::string out;
    for (int i = 0; i < n; ++i) {
      out += value;
    }
    return out;
  };
  auto const n = 300;  // more than 255 keys needs wider indices
  auto table   = make_table(
    4,
    [](ArrowSchema* schema) {
      auto** columns = schema->children;
      NANOARROW_THROW_NOT_OK(ArrowSchemaSetType(columns[0], NANOARROW_TYPE_STRING_VIEW));
      NANOARROW_THROW_NOT_OK(ArrowSchemaSetType(columns[1], NANOARROW_TYPE_LARGE_LIST));
      NANOARROW_THROW_NOT_OK(ArrowSchemaSetType(columns[1]->children[0], NANOARROW_TYPE_INT32));
      NANOARROW_THROW_NOT_OK(
        ArrowSchemaSetTypeFixedSize(columns[2], NANOARROW_TYPE_FIXED_SIZE_LIST, 2));
      NANOARROW_THROW_NOT_OK(ArrowSchemaSetType(columns[2]->children[0], NANOARROW_TYPE_INT16));
      NANOARROW_THROW_NOT_OK(ArrowSchemaSetType(columns[3], NANOARROW_TYPE_UINT8));
      NANOARROW_THROW_NOT_OK(ArrowSchemaAllocateDictionary(columns[3]));
      NANOARROW_THROW_NOT_OK(
        ArrowSchemaInitFromType(columns[3]->dictionary, NANOARROW_TYPE_STRING));
    },
    n,
    [&](ArrowArray* a, int i) {
      auto** columns = a->children;
      if (i % 5 == 0) {
        NANOARROW_THROW_NOT_OK(ArrowArrayAppendNull(columns[0], 1));
      } else {
        // Some multibyte UTF-8 strings, stored inline or out of line
        append_string(columns[0],
                      i % 7 == 3 ? repeat("é", i % 10) : std::string(i % 30, 'a' + i % 26));
      }
      for (int j = 0; j < i % 4; ++j) {
        NANOARROW_THROW_NOT_OK(ArrowArrayAppendInt(columns[1]->children[0], i + j));
      }
      NANOARROW_THROW_NOT_OK(i % 9 == 0 ? ArrowArrayAppendNull(columns[1], 1)
                                        : ArrowArrayFinishElement(columns[1]));
      if (i % 7 == 3) {
        // A null row, whose two child values are empty
        NANOARROW_THROW_NOT_OK(ArrowArrayAppendNull(columns[2], 1));
      } else {
        NANOARROW_THROW_NOT_OK(ArrowArrayAppendInt(columns[2]->children[0], i));
        NANOARROW_THROW_NOT_OK(ArrowArrayAppendInt(columns[2]->children[0], -i));
        NANOARROW_THROW_NOT_OK(ArrowArrayFinishElement(columns[2]));
      }
      NANOARROW_THROW_NOT_OK(i % 11 == 0 ? ArrowArrayAppendNull(columns[3], 1)
                                         : ArrowArrayAppendInt(columns[3], (i * 7) % 200));
    },
    [](ArrowArray* a) {
      for (int k = 0; k < 200; ++k) {
        append_string(a->children[3]->dictionary, "key" + std::to_string(k));
      }
    });

  expect_pack_matches_from_arrow_host(table.schema.get(), table.array.get(), table.array.get());

  // A sliced array, compared with the same slice of its children
  auto const batch    = slice_batch(*table.array.get(), 101, n - 150);
  auto const expected = sliced_children(*table.array.get(), 101, n - 150);
  expect_pack_matches_from_arrow_host(table.schema.get(), &batch, &expected.array);
}

TEST_F(PackFromArrowHostTest, StructNullsOverValidChildren)
{
  // Arrow allows a valid child under a null struct row, and the children get the struct's nulls
  // as in `cudf::make_structs_column`. Here the nested children are a nullable int, a string and
  // a struct, and the null struct rows have an empty string.
  auto const n = 20;
  auto table   = make_table(
    1,
    [](ArrowSchema* schema) {
      auto* s = schema->children[0];
      NANOARROW_THROW_NOT_OK(ArrowSchemaSetTypeStruct(s, 3));
      NANOARROW_THROW_NOT_OK(ArrowSchemaSetType(s->children[0], NANOARROW_TYPE_INT32));
      NANOARROW_THROW_NOT_OK(ArrowSchemaSetType(s->children[1], NANOARROW_TYPE_STRING));
      NANOARROW_THROW_NOT_OK(ArrowSchemaSetTypeStruct(s->children[2], 1));
      NANOARROW_THROW_NOT_OK(ArrowSchemaSetType(s->children[2]->children[0], NANOARROW_TYPE_INT64));
    },
    n,
    [](ArrowArray* a, int i) {
      auto* col = a->children[0];
      if (i % 3 == 1) {
        // The children get valid, empty values
        NANOARROW_THROW_NOT_OK(ArrowArrayAppendNull(col, 1));
        return;
      }
      NANOARROW_THROW_NOT_OK(i % 4 == 0 ? ArrowArrayAppendNull(col->children[0], 1)
                                        : ArrowArrayAppendInt(col->children[0], i));
      append_string(col->children[1], std::string(i % 5, 'x'));
      NANOARROW_THROW_NOT_OK(ArrowArrayAppendInt(col->children[2]->children[0], -i));
      NANOARROW_THROW_NOT_OK(ArrowArrayFinishElement(col->children[2]));
      NANOARROW_THROW_NOT_OK(ArrowArrayFinishElement(col));
    });

  expect_pack_matches_from_arrow_host(table.schema.get(), table.array.get(), table.array.get());

  // A slice that starts inside a byte of the bitmaps
  auto const batch    = slice_batch(*table.array.get(), 5, n - 8);
  auto const expected = sliced_children(*table.array.get(), 5, n - 8);
  expect_pack_matches_from_arrow_host(table.schema.get(), &batch, &expected.array);
}

TEST_F(PackFromArrowHostTest, StructChildKeepsNullData)
{
  // Strings and lists under a null struct row keep their data, which `cudf::from_arrow_host`
  // empties. The children are a string, a string view long enough to be stored out of line and a
  // list.
  struct row {
    std::string value;
    std::vector<int32_t> list;
    bool valid;
  };
  std::vector<row> const rows{{"abc", {1, 2}, false}, {"x", {3}, true}};
  auto table = make_table(
    1,
    [](ArrowSchema* schema) {
      auto* s = schema->children[0];
      NANOARROW_THROW_NOT_OK(ArrowSchemaSetTypeStruct(s, 3));
      NANOARROW_THROW_NOT_OK(ArrowSchemaSetType(s->children[0], NANOARROW_TYPE_STRING));
      NANOARROW_THROW_NOT_OK(ArrowSchemaSetType(s->children[1], NANOARROW_TYPE_STRING_VIEW));
      NANOARROW_THROW_NOT_OK(ArrowSchemaSetType(s->children[2], NANOARROW_TYPE_LIST));
      NANOARROW_THROW_NOT_OK(ArrowSchemaSetType(s->children[2]->children[0], NANOARROW_TYPE_INT32));
    },
    static_cast<int>(rows.size()),
    [&](ArrowArray* a, int i) {
      auto* col = a->children[0];
      append_string(col->children[0], rows[i].value);
      append_string(col->children[1], rows[i].value + " as a longer string view");
      for (auto v : rows[i].list) {
        NANOARROW_THROW_NOT_OK(ArrowArrayAppendInt(col->children[2]->children[0], v));
      }
      NANOARROW_THROW_NOT_OK(ArrowArrayFinishElement(col->children[2]));
      if (rows[i].valid) {
        NANOARROW_THROW_NOT_OK(ArrowArrayFinishElement(col));
      } else {
        // A null struct row over the valid string, which `ArrowArrayAppendNull` cannot build
        NANOARROW_THROW_NOT_OK(ArrowBitmapAppend(ArrowArrayValidityBitmap(col), 0, 1));
        ++col->length;
        ++col->null_count;
      }
    });

  auto const stream   = cudf::test::get_default_stream();
  auto const unpacked = pack_and_unpack(table.schema.get(), table.array.get());
  auto const& got     = unpacked.view;
  ArrowDeviceArray const input{*table.array.get(), -1, ARROW_DEVICE_CPU};
  auto const expected = cudf::from_arrow_host(table.schema.get(), &input, stream);
  // The strings under the null struct row keep their chars
  EXPECT_TRUE(cudf::has_nonempty_nulls(got.column(0), stream));
  // Every child is null in the first row and valid in the second, before the purge reapplies the
  // struct's nulls
  for (cudf::size_type i = 0; i < got.column(0).num_children(); ++i) {
    auto const child = got.column(0).child(i);
    ASSERT_TRUE(child.nullable()) << "child " << i;
    EXPECT_EQ(copy_to_host(child.null_mask(), 1, stream)[0] & 3, 2) << "child " << i;
  }
  auto const chars = [&](cudf::column_view const& col) {
    auto const strings = cudf::strings_column_view{col};
    auto const bytes   = copy_to_host(
      strings.chars_begin(stream), static_cast<std::size_t>(strings.chars_size(stream)), stream);
    return std::string(bytes.begin(), bytes.end());
  };
  EXPECT_EQ(chars(got.column(0).child(0)), "abcx");
  EXPECT_EQ(chars(got.column(0).child(1)), "abc as a longer string viewx as a longer string view");
  EXPECT_EQ(chars(expected->get_column(0).child(0)), "x");
  EXPECT_EQ(chars(expected->get_column(0).child(1)), "x as a longer string view");
  // and so does the list
  auto const got_list      = cudf::lists_column_view{got.column(0).child(2)};
  auto const expected_list = cudf::lists_column_view{expected->get_column(0).child(2)};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(got_list.offsets(), fwcw<int32_t>({0, 2, 3}));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(got_list.child(), fwcw<int32_t>({1, 2, 3}));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected_list.offsets(), fwcw<int32_t>({0, 0, 1}));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected_list.child(), fwcw<int32_t>({3}));
  // and the values and nulls are the same once they are purged
  auto const purged = cudf::purge_nonempty_nulls(got.column(0), stream);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(expected->get_column(0), *purged);
}

TEST_F(PackFromArrowHostTest, DictionaryWithManyKeys)
{
  // UINT16 indices of more than 32768 keys are widened to INT32
  auto constexpr num_keys = 40000;
  auto const table        = make_table(
    1,
    [](ArrowSchema* schema) {
      NANOARROW_THROW_NOT_OK(ArrowSchemaSetType(schema->children[0], NANOARROW_TYPE_UINT16));
      NANOARROW_THROW_NOT_OK(ArrowSchemaAllocateDictionary(schema->children[0]));
      NANOARROW_THROW_NOT_OK(
        ArrowSchemaInitFromType(schema->children[0]->dictionary, NANOARROW_TYPE_STRING));
    },
    100,
    [](ArrowArray* a, int i) {
      NANOARROW_THROW_NOT_OK(i % 9 == 0
                               ? ArrowArrayAppendNull(a->children[0], 1)
                               : ArrowArrayAppendInt(a->children[0], (i * 397) % num_keys));
    },
    [](ArrowArray* a) {
      for (int k = 0; k < num_keys; ++k) {
        append_string(a->children[0]->dictionary, std::to_string(k));
      }
    });
  expect_pack_matches_from_arrow_host(table.schema.get(), table.array.get(), table.array.get());
}

TEST_F(PackFromArrowHostTest, Errors)
{
  auto const arrow  = to_host_arrow(make_fixed_width_table()->view());
  auto const* input = &arrow.array->array;
  auto const size   = cudf::experimental::packed_size_from_arrow_host(arrow.schema.get(), input);
  auto const pack   = [&](ArrowArray const* array, std::span<uint8_t> destination) {
    return cudf::experimental::pack_from_arrow_host(arrow.schema.get(), array, destination);
  };
  std::vector<uint8_t> data(size - 1);
  EXPECT_THROW(std::ignore = pack(input, data), std::invalid_argument);

  // The destination must be aligned to 8 bytes, also when there is no payload
  std::vector<uint8_t> unaligned(size + 1);
  EXPECT_THROW(std::ignore = pack(input, std::span{unaligned}.subspan(1)), std::invalid_argument);
  auto const no_rows = slice_batch(*input, 0, 0);
  EXPECT_THROW(std::ignore = pack(&no_rows, std::span{unaligned}.subspan(1)),
               std::invalid_argument);
  EXPECT_NO_THROW(std::ignore = pack(&no_rows, std::span<uint8_t>{}));

  // The schema must be a struct
  EXPECT_THROW(std::ignore = cudf::experimental::packed_size_from_arrow_host(
                 arrow.schema->children[0], arrow.array->array.children[0]),
               cudf::data_type_error);

  // The array must be valid: here, longer than its children
  auto const too_long = slice_batch(*input, 0, input->length + 1);
  EXPECT_THROW(
    std::ignore = cudf::experimental::packed_size_from_arrow_host(arrow.schema.get(), &too_long),
    std::invalid_argument);
}

TEST_F(PackFromArrowHostTest, MalformedSchemas)
{
  auto const arrow  = to_host_arrow(make_fixed_width_table()->view());
  auto const* input = &arrow.array->array;
  auto const size   = [&](ArrowSchema const* schema) {
    return cudf::experimental::packed_size_from_arrow_host(schema, input);
  };
  auto const schema_of = [](std::function<void(ArrowSchema*)> const& set_types) {
    nanoarrow::UniqueSchema schema;
    ArrowSchemaInit(schema.get());
    NANOARROW_THROW_NOT_OK(ArrowSchemaSetTypeStruct(schema.get(), 1));
    set_types(schema.get());
    return schema;
  };

  // A child with an unknown format
  auto const unknown = schema_of([](ArrowSchema* s) {
    NANOARROW_THROW_NOT_OK(ArrowSchemaSetFormat(s->children[0], "not a format"));
  });
  EXPECT_THROW(std::ignore = size(unknown.get()), std::invalid_argument);

  // Children it does not have
  auto* children         = arrow.schema->children;
  arrow.schema->children = nullptr;
  EXPECT_THROW(std::ignore = size(arrow.schema.get()), std::invalid_argument);
  arrow.schema->children = children;

  // A dictionary's key schema without the children it claims, which nanoarrow reads while
  // reading the dictionary
  auto keys_schema = schema_of([](ArrowSchema* s) {
    NANOARROW_THROW_NOT_OK(ArrowSchemaSetType(s->children[0], NANOARROW_TYPE_INT8));
    NANOARROW_THROW_NOT_OK(ArrowSchemaAllocateDictionary(s->children[0]));
    NANOARROW_THROW_NOT_OK(
      ArrowSchemaInitFromType(s->children[0]->dictionary, NANOARROW_TYPE_STRUCT));
  });
  auto* keys       = keys_schema->children[0]->dictionary;
  keys->n_children = 1;
  EXPECT_THROW(std::ignore = size(keys_schema.get()), std::invalid_argument);
  keys->n_children = 0;

  // A struct child whose child is the struct itself
  auto cycle = schema_of(
    [](ArrowSchema* s) { NANOARROW_THROW_NOT_OK(ArrowSchemaSetTypeStruct(s->children[0], 1)); });
  auto* child        = cycle->children[0];
  auto* grandchild   = child->children[0];
  child->children[0] = child;
  EXPECT_THROW(std::ignore = size(cycle.get()), std::invalid_argument);
  child->children[0] = grandchild;
}

TEST_F(PackFromArrowHostTest, InvalidArrays)
{
  // Dictionary keys must not be null
  auto const null_key = make_table(
    1,
    [](ArrowSchema* schema) {
      NANOARROW_THROW_NOT_OK(ArrowSchemaSetType(schema->children[0], NANOARROW_TYPE_INT8));
      NANOARROW_THROW_NOT_OK(ArrowSchemaAllocateDictionary(schema->children[0]));
      NANOARROW_THROW_NOT_OK(
        ArrowSchemaInitFromType(schema->children[0]->dictionary, NANOARROW_TYPE_STRING_VIEW));
    },
    1,
    [](ArrowArray* a, int) { NANOARROW_THROW_NOT_OK(ArrowArrayAppendInt(a->children[0], 1)); },
    [](ArrowArray* a) {
      append_string(a->children[0]->dictionary, "key");
      NANOARROW_THROW_NOT_OK(ArrowArrayAppendNull(a->children[0]->dictionary, 1));
    });
  EXPECT_THROW(std::ignore = null_key.packed_size(), std::invalid_argument);

  // The array must match the schema: here, a child without buffers, which a producer may leave
  // null, for an INT32 schema
  auto no_buffers = make_table(1, one_column(NANOARROW_TYPE_NA), 1, [](ArrowArray* a, int) {
    NANOARROW_THROW_NOT_OK(ArrowArrayAppendNull(a->children[0], 1));
  });
  auto const int_schema =
    make_table(1, one_column(NANOARROW_TYPE_INT32), 0, [](ArrowArray*, int) {});
  ASSERT_EQ(no_buffers.array->children[0]->n_buffers, 0);
  auto* buffers                          = no_buffers.array->children[0]->buffers;
  no_buffers.array->children[0]->buffers = nullptr;
  EXPECT_THROW(std::ignore = int_schema.packed_size(no_buffers.array.get()), std::invalid_argument);
  no_buffers.array->children[0]->buffers = buffers;

  // String views must stay within their data buffers, which must be there
  auto views = make_table(1, one_column(NANOARROW_TYPE_STRING_VIEW), 1, [](ArrowArray* a, int) {
    append_string(a->children[0], "longer than twelve bytes");
  });
  EXPECT_NO_THROW(std::ignore = views.packed_size());
  auto* view =
    reinterpret_cast<ArrowBinaryView*>(ArrowArrayBuffer(views.array->children[0], 1)->data);
  auto const good        = *view;
  view->ref.buffer_index = 5;
  EXPECT_THROW(std::ignore = views.packed_size(), std::invalid_argument);
  *view            = good;
  view->ref.offset = 1000;
  EXPECT_THROW(std::ignore = views.packed_size(), std::invalid_argument);
  *view                                = good;
  auto* data_buffer                    = views.array->children[0]->buffers[2];
  views.array->children[0]->buffers[2] = nullptr;
  EXPECT_THROW(std::ignore = views.packed_size(), std::invalid_argument);
  views.array->children[0]->buffers[2] = data_buffer;

  // A fixed-size list must not have a negative width, which nanoarrow does not check
  auto const fixed_size_list = [](ArrowSchema* schema) {
    NANOARROW_THROW_NOT_OK(
      ArrowSchemaSetTypeFixedSize(schema->children[0], NANOARROW_TYPE_FIXED_SIZE_LIST, 2));
    NANOARROW_THROW_NOT_OK(
      ArrowSchemaSetType(schema->children[0]->children[0], NANOARROW_TYPE_INT8));
  };
  auto const one_list = [](ArrowArray* a, int) {
    NANOARROW_THROW_NOT_OK(ArrowArrayAppendInt(a->children[0]->children[0], 1));
    NANOARROW_THROW_NOT_OK(ArrowArrayAppendInt(a->children[0]->children[0], 2));
    NANOARROW_THROW_NOT_OK(ArrowArrayFinishElement(a->children[0]));
  };
  auto negative = make_table(1, fixed_size_list, 1, one_list);
  EXPECT_NO_THROW(std::ignore = negative.packed_size());
  NANOARROW_THROW_NOT_OK(ArrowSchemaSetFormat(negative.schema->children[0], "+w:-2"));
  EXPECT_THROW(std::ignore = negative.packed_size(), std::invalid_argument);

  // A decimal scale whose negation, the cudf scale, does not fit in `int32_t`
  auto const decimal = make_table(
    1,
    [](ArrowSchema* schema) {
      NANOARROW_THROW_NOT_OK(ArrowSchemaSetFormat(schema->children[0], "d:9,-2147483648,32"));
    },
    0,
    [](ArrowArray*, int) {});
  EXPECT_THROW(std::ignore = decimal.packed_size(), cudf::data_type_error);

  // Lengths whose buffer sizes would overflow `int64_t`: an INT64 column's data in bits, and a
  // fixed-size list's child
  auto int64s = make_table(1, one_column(NANOARROW_TYPE_INT64), 1, [](ArrowArray* a, int) {
    NANOARROW_THROW_NOT_OK(ArrowArrayAppendInt(a->children[0], 1));
  });
  int64s.array->children[0]->length = std::numeric_limits<int64_t>::max() / 64 + 1;
  EXPECT_THROW(std::ignore = int64s.packed_size(), std::overflow_error);
  int64s.array->children[0]->length = 1;
  auto lists                        = make_table(1, fixed_size_list, 1, one_list);
  lists.array->children[0]->length  = std::numeric_limits<int64_t>::max() / 2 + 1;
  EXPECT_THROW(std::ignore = lists.packed_size(), std::overflow_error);
  lists.array->children[0]->length = 1;

  // More dictionary keys than cudf supports, also in a table without rows
  auto keys = make_table(
    1,
    [](ArrowSchema* schema) {
      NANOARROW_THROW_NOT_OK(ArrowSchemaSetType(schema->children[0], NANOARROW_TYPE_INT32));
      NANOARROW_THROW_NOT_OK(ArrowSchemaAllocateDictionary(schema->children[0]));
      NANOARROW_THROW_NOT_OK(
        ArrowSchemaInitFromType(schema->children[0]->dictionary, NANOARROW_TYPE_INT32));
    },
    0,
    [](ArrowArray*, int) {},
    [](ArrowArray* a) {
      NANOARROW_THROW_NOT_OK(ArrowArrayAppendInt(a->children[0]->dictionary, 1));
    });
  EXPECT_NO_THROW(std::ignore = keys.packed_size());
  keys.array->children[0]->dictionary->length =
    int64_t{std::numeric_limits<cudf::size_type>::max()} + 1;
  EXPECT_THROW(std::ignore = keys.packed_size(), std::overflow_error);
}

TEST_F(PackFromArrowHostTest, UnsupportedArrowTypes)
{
  // Arrow types without a packed layout, also as the child of a list, are rejected
  for (auto type : {NANOARROW_TYPE_NA, NANOARROW_TYPE_BINARY}) {
    for (bool in_list : {false, true}) {
      SCOPED_TRACE(std::string{ArrowTypeString(type)} + (in_list ? " in a list" : ""));
      auto const table = make_table(
        1,
        [&](ArrowSchema* schema) {
          auto* column = schema->children[0];
          if (in_list) {
            NANOARROW_THROW_NOT_OK(ArrowSchemaSetType(column, NANOARROW_TYPE_LIST));
            column = column->children[0];
          }
          NANOARROW_THROW_NOT_OK(ArrowSchemaSetType(column, type));
        },
        0,
        [](ArrowArray*, int) {});
      try {
        std::ignore = table.packed_size();
        ADD_FAILURE() << "expected cudf::data_type_error";
      } catch (cudf::data_type_error const& e) {
        EXPECT_NE(std::string{e.what()}.find("Unsupported Arrow type for pack_from_arrow_host"),
                  std::string::npos)
          << e.what();
      }
    }
  }
}

TEST_F(PackFromArrowHostTest, InvalidListOffsets)
{
  // A list of three rows over a child of two values, with offsets [0, 1, 1, 2]. nanoarrow checks
  // only the first and last offsets of the whole array, so the offsets where a slice starts and
  // ends are checked when planning.
  auto table = make_table(
    1,
    [](ArrowSchema* schema) {
      NANOARROW_THROW_NOT_OK(ArrowSchemaSetType(schema->children[0], NANOARROW_TYPE_LIST));
      NANOARROW_THROW_NOT_OK(
        ArrowSchemaSetType(schema->children[0]->children[0], NANOARROW_TYPE_INT32));
    },
    3,
    [](ArrowArray* a, int i) {
      if (i != 1) { NANOARROW_THROW_NOT_OK(ArrowArrayAppendInt(a->children[0]->children[0], i)); }
      NANOARROW_THROW_NOT_OK(ArrowArrayFinishElement(a->children[0]));
    });
  EXPECT_NO_THROW(std::ignore = table.packed_size());
  auto* offsets = reinterpret_cast<int32_t*>(ArrowArrayBuffer(table.array->children[0], 1)->data);
  auto const middle = slice_batch(*table.array.get(), 1, 1);
  offsets[1]        = 3;
  offsets[2]        = 4;
  EXPECT_THROW(std::ignore = table.packed_size(&middle), std::invalid_argument);
  offsets[1] = 2;
  offsets[2] = 1;
  EXPECT_THROW(std::ignore = table.packed_size(&middle), std::invalid_argument);
}

TEST_F(PackFromArrowHostTest, InvalidStringOffsets)
{
  // Strings "a", "" and "b", with offsets [0, 1, 1, 2]: the end offset of a slice must be within
  // the chars that nanoarrow checked for the whole array
  auto table        = make_table(1, one_column(NANOARROW_TYPE_STRING), 3, [](ArrowArray* a, int i) {
    append_string(a->children[0], std::array<std::string_view, 3>{"a", "", "b"}[i]);
  });
  auto const middle = slice_batch(*table.array.get(), 1, 1);
  EXPECT_NO_THROW(std::ignore = table.packed_size(&middle));
  reinterpret_cast<int32_t*>(ArrowArrayBuffer(table.array->children[0], 1)->data)[2] = 5;
  EXPECT_THROW(std::ignore = table.packed_size(&middle), std::invalid_argument);
}
