/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "apache_variant_fixtures.hpp"

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/testing_main.hpp>
#include <cudf_test/type_lists.hpp>

#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/io/experimental/variant.hpp>
#include <cudf/io/experimental/variant_spec.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/structs/structs_column_view.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/span.hpp>

#include <array>
#include <bit>
#include <cstdio>
#include <cstring>
#include <format>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace avf = cudf::test::apache_variant_fixtures;

namespace {

// VARIANT value-header factory helpers.
//
// Every VARIANT value begins with a one-byte "value metadata" header. Its bits
// are (per the Apache Parquet variant spec [1]):
//
//   bit index:  7  6  5  4  3  2 | 1  0
//   field:      <- value_header ->|basic
//
//   - basic_type (low 2 bits): 0=primitive, 1=short_string, 2=object, 3=array
//   - value_header (high 6 bits): meaning depends on basic_type
//       * primitive    -> physical type id (variant_primitive_type below)
//       * short_string -> string length in bytes (0..63)
//       * object/array -> field-id / field-offset size flags
//
// The enums below let tests spell header bytes out by name (and avoid
// endianness ambiguity in the bit layout) instead of using magic numbers.
//
// [1] https://github.com/apache/parquet-format/blob/master/VariantEncoding.md
using cudf::io::parquet::experimental::variant_basic_type;
using cudf::io::parquet::experimental::variant_primitive_type;

// Compose a value-metadata header byte from a basic type and its 6-bit value_header.
constexpr uint8_t make_variant_header(variant_basic_type basic, uint8_t value_header)
{
  CUDF_EXPECTS(value_header <= 0x3F, "VARIANT value_header must fit in 6 bits");
  return static_cast<uint8_t>(static_cast<uint8_t>(basic) | (value_header << 2));
}

// Header byte for a primitive value of the given physical type.
constexpr uint8_t make_variant_primitive(variant_primitive_type type)
{
  return make_variant_header(variant_basic_type::PRIMITIVE, static_cast<uint8_t>(type));
}

// Header byte for a short string of the given length (must fit in 6 bits: 0..63).
constexpr uint8_t make_variant_short_string_header(std::size_t length)
{
  CUDF_EXPECTS(length <= 0x3F, "VARIANT short string length must fit in 6 bits");
  return make_variant_header(variant_basic_type::SHORT_STRING, static_cast<uint8_t>(length));
}

// Header byte for an object value with 1-byte field ids and 1-byte offsets
// (is_large=false), i.e. value_header == 0.
constexpr uint8_t make_variant_object_header()
{
  return make_variant_header(variant_basic_type::OBJECT, 0);
}

// Build a struct `column_view` over (metadata, value) without copying.
inline cudf::column_view wrap_variant_view(cudf::column_view const& metadata,
                                           cudf::column_view const& value)
{
  CUDF_EXPECTS(metadata.size() == value.size(),
               "metadata and value columns must have the same number of rows");
  return cudf::column_view{cudf::data_type{cudf::type_id::STRUCT},
                           value.size(),
                           nullptr,
                           nullptr,
                           0,
                           0,
                           {metadata, value}};
}

// Wrap a single-row (metadata, value) pair as a VARIANT struct column.
inline cudf::test::structs_column_wrapper wrap_single_variant(std::vector<uint8_t> const& meta,
                                                              std::vector<uint8_t> const& val)
{
  cudf::test::lists_column_wrapper<uint8_t> m(meta.begin(), meta.end());
  cudf::test::lists_column_wrapper<uint8_t> v(val.begin(), val.end());
  return cudf::test::structs_column_wrapper{{m, v}};
}

// Wrap an Apache parquet-testing fixture into a single-row VARIANT struct column.
template <std::size_t M, std::size_t V>
cudf::test::structs_column_wrapper make_apache_variant(avf::fixture<M, V> const& f)
{
  cudf::test::lists_column_wrapper<uint8_t> m(f.metadata.begin(), f.metadata.end());
  cudf::test::lists_column_wrapper<uint8_t> v(f.value.begin(), f.value.end());
  return cudf::test::structs_column_wrapper{{m, v}};
}

// Three-row VARIANT fixture reused by multiple multi-row tests below.
//   Row 0: dict {x,y}, value { x: INT32(7),  y: "hi"  }
//   Row 1: dict {x,z}, value { x: INT32(42), z: INT32(99) }
//   Row 2: dict {y},   value { y: "zzz" }
inline cudf::test::structs_column_wrapper make_xyz_three_row_variant()
{
  std::vector<uint8_t> const m1 = {0x01, 0x02, 0x00, 0x01, 0x02, 'x', 'y'};
  std::vector<uint8_t> const v1 = {
    0x02, 0x02, 0x00, 0x01, 0x00, 0x05, 0x08, 0x14, 0x07, 0x00, 0x00, 0x00, 0x09, 'h', 'i'};
  std::vector<uint8_t> const m2 = {0x01, 0x02, 0x00, 0x01, 0x02, 'x', 'z'};
  // clang-format off
  std::vector<uint8_t> const v2 = {
    0x02, 0x02, 0x00, 0x01, 0x00, 0x05, 0x0a,
    0x14, 0x2a, 0x00, 0x00, 0x00,
    0x14, 0x63, 0x00, 0x00, 0x00};
  // clang-format on
  std::vector<uint8_t> const m3 = {0x01, 0x01, 0x00, 0x01, 'y'};
  std::vector<uint8_t> const v3 = {0x02, 0x01, 0x00, 0x00, 0x04, 0x0d, 'z', 'z', 'z'};

  cudf::test::lists_column_wrapper<uint8_t> meta{
    {m1.begin(), m1.end()}, {m2.begin(), m2.end()}, {m3.begin(), m3.end()}};
  cudf::test::lists_column_wrapper<uint8_t> val{
    {v1.begin(), v1.end()}, {v2.begin(), v2.end()}, {v3.begin(), v3.end()}};
  return cudf::test::structs_column_wrapper{{meta, val}};
}

}  // namespace

using op_status = cudf::io::parquet::experimental::variant_operation_status;
namespace expns = cudf::io::parquet::experimental;
auto const& cmr = cudf::get_current_device_resource_ref;

/**
 * @brief Helper using fixed_width_column_wrapper comparison for the common case where the status
 * column has no nulls.
 */
static void expect_status_values(cudf::column_view const& status,
                                 std::vector<uint8_t> const& expected)
{
  cudf::test::fixed_width_column_wrapper<uint8_t> exp(expected.begin(), expected.end());
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(status, exp);
}

/**
 * @brief Allocates a non-nullable UINT8 column of `num_rows` rows, pre-filled with
 * `variant_operation_status::SUCCESS`, for callers to pass as the in-out `status` parameter of
 * `get_variant_field`/`cast_variant`/`extract_variant_field`. `cast_variant` reads `status`'s
 * existing values as incoming status, so a fresh buffer (no real incoming status to propagate)
 * must be seeded with `SUCCESS` before use.
 */
static std::unique_ptr<cudf::column> make_status_buffer(cudf::size_type num_rows)
{
  auto col = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::UINT8}, num_rows, cudf::mask_state::UNALLOCATED);
  if (num_rows > 0) {
    CUDF_CUDA_TRY(cudaMemsetAsync(col->mutable_view().data<uint8_t>(),
                                  0,
                                  static_cast<std::size_t>(num_rows),
                                  cudf::test::get_default_stream().get()));
  }
  return col;
}

constexpr uint8_t ST_SUCCESS   = static_cast<uint8_t>(op_status::SUCCESS);
constexpr uint8_t ST_ROW_NULL  = static_cast<uint8_t>(op_status::ROW_NULL);
constexpr uint8_t ST_MISSING   = static_cast<uint8_t>(op_status::MISSING_PATH);
constexpr uint8_t ST_VNULL     = static_cast<uint8_t>(op_status::VARIANT_NULL);
constexpr uint8_t ST_MISMATCH  = static_cast<uint8_t>(op_status::TYPE_MISMATCH);
constexpr uint8_t ST_MALFORMED = static_cast<uint8_t>(op_status::MALFORMED_VARIANT);
constexpr uint8_t ST_OVERFLOW  = static_cast<uint8_t>(op_status::OVERFLOW);

struct ExtractVariantFieldTest : public cudf::test::BaseFixture {};

TEST_F(ExtractVariantFieldTest, NullStructRow)
{
  std::vector<uint8_t> const m = {0x01, 0x01, 0x00, 0x01, 'x'};
  // Row 0 object also exercises a mismatched field_id_size (2 bytes) vs field_offset_size (1 byte)
  std::vector<uint8_t> const v = {0x12, 0x01, 0x00, 0x00, 0x00, 0x05, 0x14, 0x07, 0x00, 0x00, 0x00};
  cudf::test::lists_column_wrapper<uint8_t> meta{{m.begin(), m.end()}, {0x00}};
  cudf::test::lists_column_wrapper<uint8_t> val{{v.begin(), v.end()}, {0x00}};
  // Use the validity vector to mask the second row null.
  cudf::test::structs_column_wrapper col{{meta, val}, std::vector<bool>{true, false}};

  auto got =
    cudf::io::parquet::experimental::extract_variant_field(col,
                                                           "x",
                                                           cudf::data_type{cudf::type_id::INT32},
                                                           std::nullopt,
                                                           cudf::test::get_default_stream());

  cudf::test::fixed_width_column_wrapper<int32_t> expected({7, 0}, {true, false});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
}

TEST_F(ExtractVariantFieldTest, NonObjectValueYieldsNull)
{
  std::vector<uint8_t> const metab = {0x01, 0x01, 0x00, 0x01, static_cast<uint8_t>('x')};
  // Primitive int32 only (not wrapped in object)
  std::vector<uint8_t> const valb = {0x14, 0x07, 0x00, 0x00, 0x00};
  auto col                        = wrap_single_variant(metab, valb);

  auto got =
    cudf::io::parquet::experimental::extract_variant_field(col,
                                                           "x",
                                                           cudf::data_type{cudf::type_id::INT32},
                                                           std::nullopt,
                                                           cudf::test::get_default_stream());

  cudf::test::fixed_width_column_wrapper<int32_t> expected({0}, {false});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
}

TEST_F(ExtractVariantFieldTest, InvalidMetadataYieldsNull)
{
  // Too short to be valid VARIANT metadata V1
  std::vector<uint8_t> const metab = {0x02};
  std::vector<uint8_t> const valb  = {0x02, 0x01, 0x00, 0x00, 0x05, 0x14, 0x07, 0x00, 0x00, 0x00};
  auto col                         = wrap_single_variant(metab, valb);

  auto got =
    cudf::io::parquet::experimental::extract_variant_field(col,
                                                           "x",
                                                           cudf::data_type{cudf::type_id::INT32},
                                                           std::nullopt,
                                                           cudf::test::get_default_stream());

  cudf::test::fixed_width_column_wrapper<int32_t> expected({0}, {false});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
}

TEST_F(ExtractVariantFieldTest, UnsupportedMetadataVersionYieldsNull)
{
  // Variant version != v1 must produce null on field lookup.
  std::vector<uint8_t> const metab = {0x02, 0x01, 0x00, 0x01, static_cast<uint8_t>('x')};
  std::vector<uint8_t> const valb  = {0x02, 0x01, 0x00, 0x00, 0x05, 0x14, 0x07, 0x00, 0x00, 0x00};
  auto col                         = wrap_single_variant(metab, valb);

  auto got =
    cudf::io::parquet::experimental::extract_variant_field(col,
                                                           "x",
                                                           cudf::data_type{cudf::type_id::INT32},
                                                           std::nullopt,
                                                           cudf::test::get_default_stream());

  cudf::test::fixed_width_column_wrapper<int32_t> expected({0}, {false});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
}

TEST_F(ExtractVariantFieldTest, TruncatedObjectValueYieldsNull)
{
  std::vector<uint8_t> const metab = {0x01, 0x01, 0x00, 0x01, static_cast<uint8_t>('x')};
  // Object header only (truncated)
  std::vector<uint8_t> const valb = {0x02};
  auto col                        = wrap_single_variant(metab, valb);

  auto got =
    cudf::io::parquet::experimental::extract_variant_field(col,
                                                           "x",
                                                           cudf::data_type{cudf::type_id::INT32},
                                                           std::nullopt,
                                                           cudf::test::get_default_stream());

  cudf::test::fixed_width_column_wrapper<int32_t> expected({0}, {false});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
}

TEST_F(ExtractVariantFieldTest, MultiRow)
{
  auto col    = make_xyz_three_row_variant();
  auto stream = cudf::test::get_default_stream();
  auto x      = cudf::io::parquet::experimental::extract_variant_field(
    col, "x", cudf::data_type{cudf::type_id::INT32}, std::nullopt, stream);
  cudf::test::fixed_width_column_wrapper<int32_t> x_exp({7, 42, 0}, {true, true, false});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*x, x_exp);

  auto y = cudf::io::parquet::experimental::extract_variant_field(
    col, "y", cudf::data_type{cudf::type_id::STRING}, std::nullopt, stream);
  cudf::test::strings_column_wrapper y_exp({"hi", "", "zzz"}, {true, false, true});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*y, y_exp);

  auto z = cudf::io::parquet::experimental::extract_variant_field(
    col, "z", cudf::data_type{cudf::type_id::INT32}, std::nullopt, stream);
  cudf::test::fixed_width_column_wrapper<int32_t> z_exp({0, 99, 0}, {false, true, false});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*z, z_exp);
}

TEST_F(ExtractVariantFieldTest, SlicedInput)
{
  // Slice rows [1, 3); extracted column must reflect the slice, not the underlying child rows.
  auto const col    = make_xyz_three_row_variant();
  auto const sliced = cudf::slice(col, {1, 3}).front();

  auto got =
    cudf::io::parquet::experimental::extract_variant_field(sliced,
                                                           "x",
                                                           cudf::data_type{cudf::type_id::INT32},
                                                           std::nullopt,
                                                           cudf::test::get_default_stream());

  cudf::test::fixed_width_column_wrapper<int32_t> expected({42, 0}, {true, false});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
}

TEST_F(ExtractVariantFieldTest, ApacheObjectPrimitiveStringFields)
{
  auto col     = make_apache_variant(avf::object_primitive);
  auto stream  = cudf::test::get_default_stream();
  auto const s = cudf::data_type{cudf::type_id::STRING};

  for (auto const& [field, expected_str] :
       {std::pair{"string_field", "Apache Parquet"},
        std::pair{"timestamp_field", "2025-04-16T12:34:56.78"}}) {
    SCOPED_TRACE(std::string{"field: "} + field);
    auto got =
      cudf::io::parquet::experimental::extract_variant_field(col, field, s, std::nullopt, stream);
    cudf::test::strings_column_wrapper expected({expected_str});
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
  }
}

TEST_F(ExtractVariantFieldTest, ApacheObjectPrimitiveNullCases)
{
  auto col     = make_apache_variant(avf::object_primitive);
  auto stream  = cudf::test::get_default_stream();
  auto const s = cudf::data_type{cudf::type_id::STRING};

  for (auto const& field : {"no_such_field", "null_field"}) {
    SCOPED_TRACE(std::string{"field: "} + field);
    auto got =
      cudf::io::parquet::experimental::extract_variant_field(col, field, s, std::nullopt, stream);
    ASSERT_EQ(got->size(), 1);
    EXPECT_EQ(got->null_count(), 1);
  }
}

TEST_F(ExtractVariantFieldTest, ApacheObjectPrimitiveIntField)
{
  auto col = make_apache_variant(avf::object_primitive);
  auto got =
    cudf::io::parquet::experimental::extract_variant_field(col,
                                                           "int_field",
                                                           cudf::data_type{cudf::type_id::INT8},
                                                           std::nullopt,
                                                           cudf::test::get_default_stream());
  cudf::test::fixed_width_column_wrapper<int8_t> expected{int8_t{1}};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
}

TEST_F(ExtractVariantFieldTest, ApacheObjectNested)
{
  auto col         = make_apache_variant(avf::object_nested);
  auto stream      = cudf::test::get_default_stream();
  auto const check = [&](char const* path, auto expected_val) {
    using T = decltype(expected_val);
    SCOPED_TRACE(std::string{"path: "} + path);
    if constexpr (std::is_same_v<T, char const*>) {
      auto got = cudf::io::parquet::experimental::extract_variant_field(
        col, path, cudf::data_type{cudf::type_id::STRING}, std::nullopt, stream);
      cudf::test::strings_column_wrapper expected({expected_val});
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
    } else {
      auto got = cudf::io::parquet::experimental::extract_variant_field(
        col, path, cudf::data_type{cudf::type_to_id<T>()}, std::nullopt, stream);
      cudf::test::fixed_width_column_wrapper<T> expected{expected_val};
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
    }
  };

  check("$.observation.location", "In the Volcano");
  check("$.observation.time", "12:34:56");
  check("$.observation.value.temperature", int8_t{123});
  check("$.species.name", "lava monster");
  check("$.species.population", int16_t{6789});
  check("$.species.population", int64_t{6789});
  check("$.id", int8_t{1});
  check("$.id", int32_t{1});
}

TEST_F(ExtractVariantFieldTest, ApacheObjectEmpty)
{
  auto col = make_apache_variant(avf::object_empty);
  auto got =
    cudf::io::parquet::experimental::extract_variant_field(col,
                                                           "foo",
                                                           cudf::data_type{cudf::type_id::STRING},
                                                           std::nullopt,
                                                           cudf::test::get_default_stream());
  ASSERT_EQ(got->size(), 1);
  EXPECT_EQ(got->null_count(), 1);
}

TEST_F(ExtractVariantFieldTest, ApacheObjectNestedChainedCalls)
{
  auto col    = make_apache_variant(avf::object_nested);
  auto stream = cudf::test::get_default_stream();

  auto single = cudf::io::parquet::experimental::get_variant_field(
    col, "$.observation.value.temperature", std::nullopt, stream);

  auto const meta_v = cudf::structs_column_view{col}.get_sliced_child(0, stream);
  auto obs =
    cudf::io::parquet::experimental::get_variant_field(col, "observation", std::nullopt, stream);
  auto vobj = cudf::io::parquet::experimental::get_variant_field(
    wrap_variant_view(meta_v, obs->view()), "value", std::nullopt, stream);
  auto chained = cudf::io::parquet::experimental::get_variant_field(
    wrap_variant_view(meta_v, vobj->view()), "temperature", std::nullopt, stream);

  EXPECT_EQ(single->type().id(), cudf::type_id::LIST);
  EXPECT_EQ(chained->type().id(), cudf::type_id::LIST);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*single, *chained);
}

TEST_F(ExtractVariantFieldTest, ApacheObjectNestedMissingIntermediate)
{
  auto col    = make_apache_variant(avf::object_nested);
  auto stream = cudf::test::get_default_stream();

  auto got = cudf::io::parquet::experimental::extract_variant_field(
    col, "$.species.nope", cudf::data_type{cudf::type_id::STRING}, std::nullopt, stream);

  cudf::test::strings_column_wrapper expected({"donotread"}, {false});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
}

TEST_F(ExtractVariantFieldTest, NestedPathNonObjectIntermediate)
{
  // Dict = {a, b}; value = { a: INT32(5), b: "hi" }
  std::vector<uint8_t> const metab = {0x01, 0x02, 0x00, 0x01, 0x02, 'a', 'b'};
  std::vector<uint8_t> const valb  = {
    0x02, 0x02, 0x00, 0x01, 0x00, 0x05, 0x08, 0x14, 0x05, 0x00, 0x00, 0x00, 0x09, 'h', 'i'};

  auto col = wrap_single_variant(metab, valb);
  // Descending into "a" fails because it is a primitive, not an object.
  auto got =
    cudf::io::parquet::experimental::extract_variant_field(col,
                                                           "$.a.b",
                                                           cudf::data_type{cudf::type_id::INT32},
                                                           std::nullopt,
                                                           cudf::test::get_default_stream());

  cudf::test::fixed_width_column_wrapper<int32_t> expected({0}, {false});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
}

TEST_F(ExtractVariantFieldTest, BareNameEqualsDollarPath)
{
  auto col    = make_xyz_three_row_variant();
  auto stream = cudf::test::get_default_stream();

  auto bare = cudf::io::parquet::experimental::get_variant_field(col, "x", std::nullopt, stream);
  auto dollar =
    cudf::io::parquet::experimental::get_variant_field(col, "$.x", std::nullopt, stream);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*bare, *dollar);
}

namespace {

// INT32 primitive blob: primitive int32 header + little-endian 4-byte payload.
inline std::vector<uint8_t> enc_int32(int32_t v)
{
  auto const u = static_cast<uint32_t>(v);
  return {make_variant_primitive(variant_primitive_type::INT32),
          static_cast<uint8_t>(u & 0xff),
          static_cast<uint8_t>((u >> 8) & 0xff),
          static_cast<uint8_t>((u >> 16) & 0xff),
          static_cast<uint8_t>((u >> 24) & 0xff)};
}

// Short-string primitive blob (single-byte header).
inline std::vector<uint8_t> enc_short_string(std::string_view s)
{
  CUDF_EXPECTS(s.size() < 64, "short-string length must fit in 6 bits of the single-byte header");
  std::vector<uint8_t> out{make_variant_short_string_header(s.size())};
  out.insert(out.end(), s.begin(), s.end());
  return out;
}

// Append `width` little-endian bytes of `bits` to `out`.
inline void append_le(std::vector<uint8_t>& out, uint64_t bits, int width)
{
  for (int i = 0; i < width; ++i) {
    out.push_back(static_cast<uint8_t>((bits >> (8 * i)) & 0xff));
  }
}

// Primitive value blobs (header + fixed payload) for every physical type the cast matrix exercises.
inline std::vector<uint8_t> enc_null()
{
  return {make_variant_primitive(variant_primitive_type::NULLVAL)};
}

inline std::vector<uint8_t> enc_bool(bool b)
{
  return {make_variant_primitive(b ? variant_primitive_type::BOOLEAN_TRUE
                                   : variant_primitive_type::BOOLEAN_FALSE)};
}

inline std::vector<uint8_t> enc_int8(int8_t v)
{
  return {make_variant_primitive(variant_primitive_type::INT8), static_cast<uint8_t>(v)};
}

inline std::vector<uint8_t> enc_int16(int16_t v)
{
  std::vector<uint8_t> out{make_variant_primitive(variant_primitive_type::INT16)};
  append_le(out, static_cast<uint16_t>(v), 2);
  return out;
}

inline std::vector<uint8_t> enc_int64(int64_t v)
{
  std::vector<uint8_t> out{make_variant_primitive(variant_primitive_type::INT64)};
  append_le(out, static_cast<uint64_t>(v), 8);
  return out;
}

inline std::vector<uint8_t> enc_float64(double v)
{
  std::vector<uint8_t> out{make_variant_primitive(variant_primitive_type::FLOAT64)};
  append_le(out, std::bit_cast<uint64_t>(v), 8);
  return out;
}

// Decimal primitive blobs: header + 1-byte scale + little-endian two's-complement unscaled integer.
inline std::vector<uint8_t> enc_decimal4(int32_t unscaled, uint8_t scale)
{
  std::vector<uint8_t> out{make_variant_primitive(variant_primitive_type::DECIMAL4), scale};
  append_le(out, static_cast<uint32_t>(unscaled), 4);
  return out;
}

inline std::vector<uint8_t> enc_decimal8(int64_t unscaled, uint8_t scale)
{
  std::vector<uint8_t> out{make_variant_primitive(variant_primitive_type::DECIMAL8), scale};
  append_le(out, static_cast<uint64_t>(unscaled), 8);
  return out;
}

inline std::vector<uint8_t> enc_decimal16(__int128_t unscaled, uint8_t scale)
{
  std::vector<uint8_t> out{make_variant_primitive(variant_primitive_type::DECIMAL16), scale};
  auto const bits = static_cast<__uint128_t>(unscaled);
  append_le(out, static_cast<uint64_t>(bits), 8);
  append_le(out, static_cast<uint64_t>(bits >> 64), 8);
  return out;
}

// Long-string primitive blob: header + 4-byte LE length + payload.
inline std::vector<uint8_t> enc_long_string(std::string_view s)
{
  std::vector<uint8_t> out{make_variant_primitive(variant_primitive_type::LONG_STRING)};
  append_le(out, s.size(), 4);
  out.insert(out.end(),
             reinterpret_cast<uint8_t const*>(s.begin()),
             reinterpret_cast<uint8_t const*>(s.end()));
  return out;
}

// Build a single-field object value wrapping `inner` under field id `fid`.
// field_off_size=1, field_id_size=1, is_large=false.
inline std::vector<uint8_t> build_single_field_object(uint8_t fid,
                                                      std::vector<uint8_t> const& inner)
{
  CUDF_EXPECTS(inner.size() < 256, "inner blob too large for 1-byte offset header");
  // Header, num_elements, field_id, offset 0, sentinel = inner.size().
  std::vector<uint8_t> out{
    make_variant_object_header(), 0x01, fid, 0x00, static_cast<uint8_t>(inner.size())};
  out.insert(out.end(), inner.begin(), inner.end());
  return out;
}

// Build a VARIANT object blob with `n_fields` fields, each holding a bare INT32 equal to its own
// field id.
inline std::vector<uint8_t> build_sequential_int32_object(int n_fields, bool descending_ids = false)
{
  CUDF_EXPECTS(n_fields <= 51, "n_fields too large for 1-byte offset header");
  auto const id_at = [&](int i) { return descending_ids ? (n_fields - 1 - i) : i; };
  std::vector<uint8_t> out{make_variant_object_header(), static_cast<uint8_t>(n_fields)};
  for (int i = 0; i < n_fields; ++i) {
    out.push_back(static_cast<uint8_t>(id_at(i)));
  }
  for (int i = 0; i <= n_fields; ++i) {
    out.push_back(static_cast<uint8_t>(i * 5));
  }
  for (int i = 0; i < n_fields; ++i) {
    auto const v = enc_int32(id_at(i));
    out.insert(out.end(), v.begin(), v.end());
  }
  return out;
}

// Lexicographically ordered dictionary of N zero-padded two-digit keys "k<NN>".
inline std::vector<std::string> make_numeric_keys(int n)
{
  std::vector<std::string> out;
  out.reserve(n);
  for (int i = 0; i < n; ++i) {
    std::array<char, 8> buf{};
    std::snprintf(buf.data(), buf.size(), "k%02d", i);
    out.emplace_back(buf.data());
  }
  return out;
}

// Wrap per-row (metadata, value) byte vectors into a VARIANT struct column.  Built
// with make_lists_column + structs_column_wrapper directly so the helper stays
// self-contained within this test file for dynamic row counts.
inline cudf::test::structs_column_wrapper wrap_multi_row_variant(
  std::vector<std::vector<uint8_t>> const& meta_rows,
  std::vector<std::vector<uint8_t>> const& val_rows,
  std::vector<bool> const& validity = {})
{
  auto build_list = [](std::vector<std::vector<uint8_t>> const& rows) {
    auto const n = static_cast<cudf::size_type>(rows.size());
    std::vector<int32_t> offsets(n + 1, 0);
    std::vector<uint8_t> flat;
    for (cudf::size_type i = 0; i < n; ++i) {
      flat.insert(flat.end(), rows[i].begin(), rows[i].end());
      offsets[i + 1] = static_cast<int32_t>(flat.size());
    }
    auto offs =
      cudf::test::fixed_width_column_wrapper<int32_t>(offsets.begin(), offsets.end()).release();
    auto data = cudf::test::fixed_width_column_wrapper<uint8_t>(flat.begin(), flat.end()).release();
    return cudf::make_lists_column(n,
                                   std::move(offs),
                                   std::move(data),
                                   0,
                                   cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
  };
  std::vector<std::unique_ptr<cudf::column>> children;
  children.emplace_back(build_list(meta_rows));
  children.emplace_back(build_list(val_rows));
  return cudf::test::structs_column_wrapper{std::move(children), validity};
}

// Build a V1 VARIANT metadata blob for the given ordered string dictionary.
// Uses 2-byte offsets when total string length exceeds 255 bytes; 1-byte otherwise.
// Header bits [7:6] = offset_size_minus_one; bit [4] = sorted-strings flag; bits [3:0] = version
// (1). `sorted` must only be set to true when `keys` is actually in ascending byte order, since
// the sorted-dictionary binary search assumes that invariant.
inline std::vector<uint8_t> build_metadata(std::vector<std::string> const& keys,
                                           bool sorted = false)
{
  constexpr uint8_t kVariantMetadataVersion   = 0x01;
  constexpr uint8_t kVariantMetadataSortedBit = 0x10;
  constexpr int kMetadataOffsetSizeShift      = 6;
  constexpr uint32_t kMaxSingleByteOffsetSum  = 255u;
  constexpr uint32_t kMaxSingleByteCount      = 255u;

  uint32_t total_key_bytes = 0;
  for (auto const& key : keys) {
    total_key_bytes += static_cast<uint32_t>(key.size());
  }

  // The dictionary size (keys.size()) is itself written using offset_size bytes, so it must also
  // be accounted for when choosing the offset width -- otherwise a large all-empty-string
  // dictionary (small total_key_bytes, but >255 entries) would have its entry count truncated.
  int const offset_size =
    (total_key_bytes > kMaxSingleByteOffsetSum || keys.size() > kMaxSingleByteCount) ? 2 : 1;
  std::vector<uint8_t> out{static_cast<uint8_t>(kVariantMetadataVersion |
                                                (sorted ? kVariantMetadataSortedBit : 0) |
                                                ((offset_size - 1) << kMetadataOffsetSizeShift))};

  auto write_little_endian_offset = [&](uint32_t value) {
    for (int byte_index = 0; byte_index < offset_size; ++byte_index) {
      out.push_back(static_cast<uint8_t>(value >> (8 * byte_index)));
    }
  };
  write_little_endian_offset(static_cast<uint32_t>(keys.size()));

  uint32_t running_offset = 0;
  write_little_endian_offset(0u);
  for (auto const& key : keys) {
    running_offset += static_cast<uint32_t>(key.size());
    write_little_endian_offset(running_offset);
  }

  for (auto const& key : keys) {
    out.insert(out.end(), key.begin(), key.end());
  }
  return out;
}

}  // namespace

TEST_F(ExtractVariantFieldTest, NestedPathMultiRowMixedNulls)
{
  // Row 0: { 1st: { foo-bar: INT32(1) } } -> path "$.1st.foo-bar" = 1.  Dictionary strings are
  // stored in non-lexicographic order ({"foo-bar", "1st"})
  auto const m0 = build_metadata({"foo-bar", "1st"});
  auto const v0 = build_single_field_object(
    /*fid=1st*/ 1, build_single_field_object(/*fid=foo-bar*/ 0, enc_int32(1)));
  // Row 1: { 1st: INT32(5) } -> non-object intermediate at "1st" -> null
  auto const m1 = build_metadata({"1st"});
  auto const v1 = build_single_field_object(/*fid=1st*/ 0, enc_int32(5));
  // Row 2: { q: INT32(7) } -> key "1st" missing from dict -> null
  auto const m2 = build_metadata({"q"});
  auto const v2 = build_single_field_object(/*fid=q*/ 0, enc_int32(7));

  cudf::test::lists_column_wrapper<uint8_t> meta{
    {m0.begin(), m0.end()}, {m1.begin(), m1.end()}, {m2.begin(), m2.end()}};
  cudf::test::lists_column_wrapper<uint8_t> val{
    {v0.begin(), v0.end()}, {v1.begin(), v1.end()}, {v2.begin(), v2.end()}};
  cudf::test::structs_column_wrapper col{{meta, val}};

  auto got =
    cudf::io::parquet::experimental::extract_variant_field(col,
                                                           "$.1st.foo-bar",
                                                           cudf::data_type{cudf::type_id::INT32},
                                                           std::nullopt,
                                                           cudf::test::get_default_stream());

  cudf::test::fixed_width_column_wrapper<int32_t> expected({1, 0, 0}, {true, false, false});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
}

TEST_F(ExtractVariantFieldTest, NestedDecimalField)
{
  constexpr auto expected_scale = numeric::scale_type{-2};
  // Row 0: { price: DECIMAL8(123456, scale 3) } -> 123.456 -> 123.45 at scale -2 (truncated)
  auto const m0 = build_metadata({"price"});
  auto const v0 = build_single_field_object(/*fid=price*/ 0, enc_decimal8(123456, 3));
  // Row 1: { price: DECIMAL4(-5, scale 1) } -> -0.5
  auto const m1 = build_metadata({"price"});
  auto const v1 = build_single_field_object(/*fid=price*/ 0, enc_decimal4(-5, 1));
  // Row 2: { other: DECIMAL4(1, scale 0) } -> key "price" missing from dict -> null
  auto const m2 = build_metadata({"other"});
  auto const v2 = build_single_field_object(/*fid=other*/ 0, enc_decimal4(1, 0));

  auto col = wrap_multi_row_variant({m0, m1, m2}, {v0, v1, v2});

  auto got = cudf::io::parquet::experimental::extract_variant_field(
    col,
    "price",
    cudf::data_type{cudf::type_id::DECIMAL64, expected_scale},
    std::nullopt,
    cudf::test::get_default_stream());

  cudf::test::fixed_point_column_wrapper<int64_t> expected{
    {12345, -50, 0}, {true, true, false}, expected_scale};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
}

TEST_F(ExtractVariantFieldTest, EmptyPathRejected)
{
  auto col    = wrap_single_variant(build_metadata({}), enc_int32(1));
  auto stream = cudf::test::get_default_stream();
  EXPECT_THROW(static_cast<void>(
                 cudf::io::parquet::experimental::get_variant_field(col, "", std::nullopt, stream)),
               std::invalid_argument);
  EXPECT_THROW(static_cast<void>(cudf::io::parquet::experimental::get_variant_field(
                 col, "$", std::nullopt, stream)),
               std::invalid_argument);
  EXPECT_THROW(static_cast<void>(cudf::io::parquet::experimental::extract_variant_field(
                 col, "", cudf::data_type{cudf::type_id::INT32}, std::nullopt, stream)),
               std::invalid_argument);
}

TEST_F(ExtractVariantFieldTest, SyntaxErrors)
{
  auto col    = wrap_single_variant(build_metadata({}), enc_int32(1));
  auto stream = cudf::test::get_default_stream();
  // Object-key descent and array-index steps are supported; wildcards, quoted keys, negative
  // indices, out-of-range indices, and other malformed bracket forms must throw.
  for (auto const* bad : {"$..a",
                          "$.a[",
                          "$.a[]",
                          "$.",
                          "$['x']",
                          "$.a[*]",
                          "$.a[-1]",
                          "$.a[+1]",
                          "$.a[ 1]",
                          "$.a[01x]",
                          "$.a[1",
                          "$.a[99999999999999999999]"}) {
    EXPECT_THROW(static_cast<void>(cudf::io::parquet::experimental::get_variant_field(
                   col, bad, std::nullopt, stream)),
                 std::invalid_argument)
      << "path that should have thrown: " << bad;
  }
}

TEST_F(ExtractVariantFieldTest, ApacheArrayPrimitiveIndexing)
{
  // array_primitive encodes the int8 array [2, 1, 5, 9]; index into it via "[N]" steps.
  auto col       = make_apache_variant(avf::array_primitive);
  auto stream    = cudf::test::get_default_stream();
  auto const i8  = cudf::data_type{cudf::type_id::INT8};
  auto const get = [&](char const* path) {
    return cudf::io::parquet::experimental::extract_variant_field(
      col, path, i8, std::nullopt, stream);
  };

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*get("$[0]"),
                                 cudf::test::fixed_width_column_wrapper<int8_t>{int8_t{2}});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*get("$[2]"),
                                 cudf::test::fixed_width_column_wrapper<int8_t>{int8_t{5}});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*get("$[3]"),
                                 cudf::test::fixed_width_column_wrapper<int8_t>{int8_t{9}});

  // Leading zeros are allowed
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*get("$[00]"),
                                 cudf::test::fixed_width_column_wrapper<int8_t>{int8_t{2}});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*get("$[01]"),
                                 cudf::test::fixed_width_column_wrapper<int8_t>{int8_t{1}});

  // Out-of-bounds index resolves to null.
  cudf::test::fixed_width_column_wrapper<int8_t> const null_expected({0}, {false});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*get("$[4]"), null_expected);

  // Exercise 2-, 3-, and 4-byte offsets with a four-byte element count.
  for (uint8_t offset_size = 2; offset_size <= 4; ++offset_size) {
    auto const value_header = static_cast<uint8_t>(0x04 | (offset_size - 1));
    std::vector<uint8_t> value{static_cast<uint8_t>(0x03 | (value_header << 2)), 1, 0, 0, 0};
    value.insert(value.end(), offset_size, 0);  // offsets[0]
    value.push_back(2);                         // offsets[1]
    value.insert(value.end(), offset_size - 1, 0);
    value.insert(value.end(), {0x0c, 42});  // INT8(42)

    auto wide_col = wrap_single_variant(build_metadata({}), value);
    auto got      = cudf::io::parquet::experimental::extract_variant_field(
      wide_col, "$[0]", i8, std::nullopt, stream);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got,
                                   cudf::test::fixed_width_column_wrapper<int8_t>{int8_t{42}});
  }
}

TEST_F(ExtractVariantFieldTest, ArrayIndexingTypeMismatchAndBounds)
{
  // array_primitive is the int8 array [2, 1, 5, 9]. An object-key step against an array, an
  // out-of-bounds index, and an index step against a non-array element all resolve to null.
  auto col      = make_apache_variant(avf::array_primitive);
  auto stream   = cudf::test::get_default_stream();
  auto const i8 = cudf::data_type{cudf::type_id::INT8};
  cudf::test::fixed_width_column_wrapper<int8_t> const null_expected({0}, {false});

  // Object-key descent into an array value: no such key -> null.
  auto key_on_array =
    cudf::io::parquet::experimental::extract_variant_field(col, "$.foo", i8, std::nullopt, stream);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*key_on_array, null_expected);

  // Index step against a primitive element (after first descending into it): non-array -> null.
  auto index_on_primitive = cudf::io::parquet::experimental::extract_variant_field(
    col, "$[0][0]", i8, std::nullopt, stream);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*index_on_primitive, null_expected);
}

TEST_F(ExtractVariantFieldTest, EmptyArrayIndexing)
{
  auto col      = make_apache_variant(avf::array_empty);
  auto stream   = cudf::test::get_default_stream();
  auto const i8 = cudf::data_type{cudf::type_id::INT8};
  cudf::test::fixed_width_column_wrapper<int8_t> const null_expected({0}, {false});

  for (auto const* path : {"$[0]", "$[1]"}) {
    SCOPED_TRACE(std::string{"path: "} + path);
    auto got =
      cudf::io::parquet::experimental::extract_variant_field(col, path, i8, std::nullopt, stream);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, null_expected);
  }

  // Truncated counts/tables, decreasing offsets, offsets beyond the values region, and an
  // element end that escapes the terminal offset all yield null.
  for (auto const& value : std::vector<std::vector<uint8_t>>{
         {0x13},
         {0x03, 0x01, 0x00},
         {0x03, 0x01, 0x02, 0x01, 0x0c, 42},
         {0x03, 0x01, 0x00, 0x03, 0x0c, 42},
         // 2-element array: offsets[0]=0, offsets[1]=5, terminal offsets[2]=1.
         // 5 physical value bytes are present (passes the old physical-extent check),
         // but the terminal offset declares only 1 value byte, so element 0's end (5)
         // escapes the declared boundary → malformed.
         {0x03, 0x02, 0x00, 0x05, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00},
         // 1-element array where offsets[0]=1 (must be 0 per spec).
         // offsets: [1, 2], values: [0x0c, 0x2a] (an int8 variant for 42).
         // terminal_off=2 <= values_extent=2 so the terminal check passes; the
         // nonzero first offset is caught by the new offsets[0]==0 guard.
         {0x03, 0x01, 0x01, 0x02, 0x0c, 0x2a}}) {
    auto malformed_col = wrap_single_variant(build_metadata({}), value);
    auto got           = cudf::io::parquet::experimental::extract_variant_field(
      malformed_col, "$[0]", i8, std::nullopt, stream);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, null_expected);
  }
}

TEST_F(ExtractVariantFieldTest, MixedObjectArrayTraversal)
{
  // array_nested encodes:
  //   [ {id:1, thing:{names:["Contrarian","Spider"]}},
  //     null,
  //     {id:2, names:["Apple","Ray",null], type:"if"} ]
  auto col    = make_apache_variant(avf::array_nested);
  auto stream = cudf::test::get_default_stream();

  auto const check_str = [&](char const* path, char const* expected) {
    SCOPED_TRACE(std::string{"path: "} + path);
    auto got = cudf::io::parquet::experimental::extract_variant_field(
      col, path, cudf::data_type{cudf::type_id::STRING}, std::nullopt, stream);
    cudf::test::strings_column_wrapper const expected_col({expected});
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected_col);
  };
  auto const check_null = [&](char const* path) {
    SCOPED_TRACE(std::string{"path: "} + path);
    auto got = cudf::io::parquet::experimental::extract_variant_field(
      col, path, cudf::data_type{cudf::type_id::STRING}, std::nullopt, stream);
    cudf::test::strings_column_wrapper const null_col({""}, {false});
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, null_col);
  };

  check_str("$[2].type", "if");
  check_str("$[0].thing.names[0]", "Contrarian");
  check_str("$[0].thing.names[1]", "Spider");
  check_str("$[2].names[0]", "Apple");
  check_str("$[2].names[1]", "Ray");

  check_null("$[1].id");        // element 1 is a JSON null
  check_null("$[0].name");      // element 0 has no "name" key (it has "thing")
  check_null("$[2].names[2]");  // third name is null
  check_null("$[2].names[3]");  // out-of-bounds array index
}

TEST_F(ExtractVariantFieldTest, LargeDictionaryAndObjectScan)
{
  // Dictionary keys are inserted in descending name order
  auto const ascending_keys = make_numeric_keys(50);
  std::vector<std::string> const keys(ascending_keys.rbegin(), ascending_keys.rend());
  auto const meta        = build_metadata(keys);
  auto const val         = build_sequential_int32_object(50, /*descending_ids=*/true);
  auto col               = wrap_single_variant(meta, val);
  auto stream            = cudf::test::get_default_stream();
  auto const int32_dtype = cudf::data_type{cudf::type_id::INT32};

  // First, middle, and last keys (by name) now decode to the last, middle, and first
  // dictionary/field ids respectively.
  auto first = cudf::io::parquet::experimental::extract_variant_field(
    col, "k00", int32_dtype, std::nullopt, stream);
  auto mid = cudf::io::parquet::experimental::extract_variant_field(
    col, "k24", int32_dtype, std::nullopt, stream);
  auto last = cudf::io::parquet::experimental::extract_variant_field(
    col, "k49", int32_dtype, std::nullopt, stream);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*first, cudf::test::fixed_width_column_wrapper<int32_t>{49});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*mid, cudf::test::fixed_width_column_wrapper<int32_t>{25});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*last, cudf::test::fixed_width_column_wrapper<int32_t>{0});
}

TEST_F(ExtractVariantFieldTest, LargeDictionary100FieldsExtractLast)
{
  // 100-key dictionary "k00"..."k99" totals 300 string bytes (> 255), so build_metadata must emit
  // 2-byte offsets. The value is a flat 100-field object where field 99 ("k99") holds INT32(99)
  // and all other fields hold BOOLEAN_TRUE (1 byte), keeping value offsets within 1-byte range
  // (99 * 1 + 5 = 104 bytes).
  auto const keys = make_numeric_keys(100);
  auto const meta = build_metadata(keys);

  constexpr int field_count = 100;
  constexpr int target_fid  = 99;
  auto const target_val     = enc_int32(target_fid);

  std::vector<uint8_t> val{make_variant_object_header(), static_cast<uint8_t>(field_count)};
  for (int fid = 0; fid < field_count; ++fid) {
    val.push_back(static_cast<uint8_t>(fid));
  }
  uint8_t field_offset = 0;
  for (int fid = 0; fid < field_count; ++fid) {
    val.push_back(field_offset);
    field_offset =
      static_cast<uint8_t>(field_offset + (fid == target_fid ? target_val.size() : 1u));
  }
  val.push_back(field_offset);
  for (int fid = 0; fid < field_count; ++fid) {
    if (fid == target_fid) {
      val.insert(val.end(), target_val.begin(), target_val.end());
    } else {
      val.push_back(make_variant_primitive(variant_primitive_type::BOOLEAN_TRUE));
    }
  }

  auto col = wrap_single_variant(meta, val);
  auto got =
    cudf::io::parquet::experimental::extract_variant_field(col,
                                                           "k99",
                                                           cudf::data_type{cudf::type_id::INT32},
                                                           std::nullopt,
                                                           cudf::test::get_default_stream());

  cudf::test::fixed_width_column_wrapper<int32_t> expected{int32_t{99}};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
}

TEST_F(ExtractVariantFieldTest, SortedDictionaryBinarySearch)
{
  // 50-entry sorted dictionary ("k00".."k49"); the binary search must find a key beyond the
  // midpoint and correctly report a miss for a key that is present in the dictionary but has no
  // corresponding field id in the object (as opposed to a key absent from the dictionary
  // altogether).
  auto const keys = make_numeric_keys(50);
  auto const meta = build_metadata(keys);
  // Only 49 fields (ids 0..48); dictionary index 49 ("k49") has no matching field id.
  auto const val         = build_sequential_int32_object(49);
  auto col               = wrap_single_variant(meta, val);
  auto stream            = cudf::test::get_default_stream();
  auto const int32_dtype = cudf::data_type{cudf::type_id::INT32};

  auto hit = cudf::io::parquet::experimental::extract_variant_field(
    col, "k37", int32_dtype, std::nullopt, stream);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*hit, cudf::test::fixed_width_column_wrapper<int32_t>{37});

  auto miss = cudf::io::parquet::experimental::extract_variant_field(
    col, "k49", int32_dtype, std::nullopt, stream);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*miss,
                                 cudf::test::fixed_width_column_wrapper<int32_t>({0}, {false}));
}

TEST_F(ExtractVariantFieldTest, MetadataOffsetSizeThresholdBoundary)
{
  // Verifies build_metadata selects 1-byte offsets when total string bytes == 255 (still fits)
  // and 2-byte offsets when total == 256 (first value that overflows a uint8_t accumulator).
  auto stream                 = cudf::test::get_default_stream();
  auto const int32_dtype      = cudf::data_type{cudf::type_id::INT32};
  constexpr int32_t kExpected = 42;

  // Build a flat field_count-field object with 1-byte value offsets where field `target_fid`
  // holds INT32(kExpected) and all others hold BOOLEAN_TRUE.
  auto build_flat = [&](int field_count, int target_fid) {
    auto const payload = enc_int32(kExpected);
    std::vector<uint8_t> val{make_variant_object_header(), static_cast<uint8_t>(field_count)};
    for (int fid = 0; fid < field_count; ++fid) {
      val.push_back(static_cast<uint8_t>(fid));
    }
    uint8_t field_offset = 0;
    for (int fid = 0; fid < field_count; ++fid) {
      val.push_back(field_offset);
      field_offset = static_cast<uint8_t>(field_offset + (fid == target_fid ? payload.size() : 1u));
    }
    val.push_back(field_offset);
    for (int fid = 0; fid < field_count; ++fid) {
      if (fid == target_fid) {
        val.insert(val.end(), payload.begin(), payload.end());
      } else {
        val.push_back(make_variant_primitive(variant_primitive_type::BOOLEAN_TRUE));
      }
    }
    return val;
  };

  // Case 1: total == 255 (85 keys × 3 bytes). Stays at 1-byte offsets.
  // Extract the first key "k00" (field ID 0).
  {
    SCOPED_TRACE("total=255, 1-byte offsets");
    auto const keys = make_numeric_keys(85);
    auto col        = wrap_single_variant(build_metadata(keys), build_flat(85, /*target_fid=*/0));
    auto got        = cudf::io::parquet::experimental::extract_variant_field(
      col, "k00", int32_dtype, std::nullopt, stream);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got,
                                   cudf::test::fixed_width_column_wrapper<int32_t>{kExpected});
  }

  // Case 2: total == 256 (84 keys × 3 bytes + "long" at 4 bytes). Switches to 2-byte offsets.
  // "long" sorts after all "kXX" keys ('l' > 'k'), so it becomes field ID 84.
  {
    SCOPED_TRACE("total=256, 2-byte offsets");
    auto keys = make_numeric_keys(84);
    keys.emplace_back("long");
    auto col = wrap_single_variant(build_metadata(keys), build_flat(85, /*target_fid=*/84));
    auto got = cudf::io::parquet::experimental::extract_variant_field(
      col, "long", int32_dtype, std::nullopt, stream);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got,
                                   cudf::test::fixed_width_column_wrapper<int32_t>{kExpected});
  }
}

TEST_F(ExtractVariantFieldTest, MetadataOffsetSizeEntryCountBoundary)
{
  // Verifies build_metadata selects 2-byte offsets once the *entry count* crosses 255, even when
  // total_key_bytes stays tiny -- the dictionary size (keys.size()) is itself written using
  // offset_size bytes, so a 256-entry dictionary of mostly-empty keys must not have its count
  // truncated by staying at 1-byte offsets.
  auto stream                 = cudf::test::get_default_stream();
  auto const int32_dtype      = cudf::data_type{cudf::type_id::INT32};
  constexpr int32_t kExpected = 42;

  // Dictionary of `entry_count` keys, all empty except the last, which is "target" at field id
  // `entry_count - 1`. The value object references only that single field, so field_count / field
  // ids stay within the 1-byte encoding used by make_variant_object_header() regardless of
  // dictionary size.
  auto const test_entry_count = [&](int entry_count, int expected_offset_size) {
    std::vector<std::string> keys(entry_count - 1, std::string{});
    keys.emplace_back("target");
    auto const meta = build_metadata(keys);
    // Header bits [7:6] encode offset_size_minus_one; verify build_metadata actually picked the
    // offset width this test case is exercising, rather than relying solely on successful
    // extraction to imply it.
    int const actual_offset_size = ((meta[0] >> 6) & 0x03) + 1;
    EXPECT_EQ(actual_offset_size, expected_offset_size);

    auto const val =
      build_single_field_object(static_cast<uint8_t>(entry_count - 1), enc_int32(kExpected));
    auto col = wrap_single_variant(meta, val);
    auto got = cudf::io::parquet::experimental::extract_variant_field(
      col, "target", int32_dtype, std::nullopt, stream);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got,
                                   cudf::test::fixed_width_column_wrapper<int32_t>{kExpected});
  };

  {
    SCOPED_TRACE("count=255, 1-byte offsets");
    test_entry_count(255, /*expected_offset_size=*/1);
  }
  {
    SCOPED_TRACE("count=256, 2-byte offsets");
    test_entry_count(256, /*expected_offset_size=*/2);
  }
}

TEST_F(ExtractVariantFieldTest, MalformedVariantDataYieldsNull)
{
  // The column shape is a valid STRUCT<list<uint8>, list<uint8>>, but the VARIANT bytes are
  // internally inconsistent. Each such row must resolve to a null result rather than throwing or
  // reading out of bounds.
  auto stream            = cudf::test::get_default_stream();
  auto const int32_dtype = cudf::data_type{cudf::type_id::INT32};

  struct data_case {
    std::string label;
    std::vector<uint8_t> meta;
    std::vector<uint8_t> val;
  };
  auto const valid_object = build_single_field_object(/*fid=*/0, enc_int32(1));
  std::vector<data_case> const cases{
    // Metadata claims 5 dictionary entries but carries no offset/string bytes for them.
    {"metadata dictionary size overruns the buffer", {0x01, 0x05}, valid_object},
    // Single-key dict whose trailing offset (0xFF) points far past the string payload.
    {"metadata offset points past the string payload", {0x01, 0x01, 0x00, 0xFF, 'x'}, valid_object},
    // Object header declares 255 fields but carries no field-id/offset bytes.
    {"object declares more fields than the value buffer holds",
     build_metadata({"x"}),
     {make_variant_object_header(), 0xFF}},
    // Two-key dict: offsets[0]=0, offsets[1]=1 ("x" is key 0), terminal offsets[2]=0.
    // 2 physical string bytes are present so the old per-entry check passes (1 <= 2),
    // but the terminal offset declares the string region as 0 bytes.  The key "x"
    // matches at i=0 before the terminal is consulted → must be malformed.
    {"metadata terminal offset below first key's declared end",
     {0x01, 0x02, 0x00, 0x01, 0x00, 'x', 'y'},
     build_single_field_object(0, enc_int32(42))},
    // Single-key dict where offsets[0] != 0. The Parquet VARIANT spec requires offsets[0] == 0;
    // a non-zero first offset makes the string region ill-defined.
    // Layout: num_entries=1, offsets[0]=1 (invalid), offsets[1]=2, string bytes "x".
    {"metadata first offset non-zero", {0x01, 0x01, 0x01, 0x02, 'x'}, valid_object},
  };

  for (auto const& c : cases) {
    SCOPED_TRACE(c.label);
    auto col = wrap_single_variant(c.meta, c.val);
    auto got = cudf::io::parquet::experimental::extract_variant_field(
      col, "x", int32_dtype, std::nullopt, stream);
    ASSERT_EQ(got->size(), 1);
    EXPECT_EQ(got->null_count(), 1);
  }
}

TEST_F(ExtractVariantFieldTest, ObjectFieldIdBeyondDictionarySizeIsRejected)
{
  auto const meta = build_metadata({"x"});

  // Object header: field_id_size = 4 bytes, field_offset_size = 1 byte, is_large = false.
  auto const object_header = make_variant_header(variant_basic_type::OBJECT, 0x0C);
  auto const payload       = enc_int32(1);
  std::vector<uint8_t> val{object_header, 0x01};  // num_elements = 1
  constexpr uint32_t huge_fid = 0x7FFFFFFFu;      // INT32_MAX: in-range for size_type, out of
                                                  // range for the 1-entry dictionary.
  for (int i = 0; i < 4; ++i) {
    val.push_back(static_cast<uint8_t>((huge_fid >> (8 * i)) & 0xFF));
  }
  val.push_back(0x00);                                  // offsets[0]
  val.push_back(static_cast<uint8_t>(payload.size()));  // offsets[1] (sentinel)
  val.insert(val.end(), payload.begin(), payload.end());

  auto col    = wrap_single_variant(meta, val);
  auto stream = cudf::test::get_default_stream();
  auto status = make_status_buffer(cudf::column_view{col}.size());
  auto got    = cudf::io::parquet::experimental::extract_variant_field(
    col, "x", cudf::data_type{cudf::type_id::INT32}, status->mutable_view(), stream);

  // Check the specific rejection reason (malformed, from the out-of-range field id), not just
  // that the row happens to be null -- a null row alone wouldn't distinguish this from any other
  // null-producing failure.
  expect_status_values(*status, {ST_MALFORMED});
  ASSERT_EQ(got->size(), 1);
  EXPECT_EQ(got->null_count(), 1);
}

TEST_F(ExtractVariantFieldTest, NullsAtDifferentDepths)
{
  std::vector<std::string> const dict = {"a", "b", "c", "d"};  // fids: a=0,b=1,c=2,d=3
  auto const meta                     = build_metadata(dict);

  // Shape 0: intact — {a:{b:{c:{d:"leaf"}}}}
  auto const s0_d    = enc_short_string("leaf");
  auto const s0_cd   = build_single_field_object(/*fid=d*/ 3, s0_d);
  auto const s0_bc   = build_single_field_object(/*fid=c*/ 2, s0_cd);
  auto const s0_ab   = build_single_field_object(/*fid=b*/ 1, s0_bc);
  auto const s0_root = build_single_field_object(/*fid=a*/ 0, s0_ab);

  // Shape 1: missing key at depth 1 — root has "b" but no "a".
  auto const s1_b    = enc_int32(0);
  auto const s1_root = build_single_field_object(/*fid=b*/ 1, s1_b);

  // Shape 2: kind mismatch at depth 3 — {a:{b:INT32(7)}} so descending into "c" fails.
  auto const s2_bval = enc_int32(7);
  auto const s2_ab   = build_single_field_object(/*fid=b*/ 1, s2_bval);
  auto const s2_root = build_single_field_object(/*fid=a*/ 0, s2_ab);

  // Shape 3: missing key at depth 4 — {a:{b:{c:INT32(9)}}} so the final ".d" misses.
  auto const s3_cval = enc_int32(9);
  auto const s3_bc   = build_single_field_object(/*fid=c*/ 2, s3_cval);
  auto const s3_ab   = build_single_field_object(/*fid=b*/ 1, s3_bc);
  auto const s3_root = build_single_field_object(/*fid=a*/ 0, s3_ab);

  std::vector<std::vector<uint8_t> const*> const shapes{&s0_root, &s1_root, &s2_root, &s3_root};

  constexpr int num_rows = 128;
  std::vector<std::vector<uint8_t>> meta_rows(num_rows, meta);
  std::vector<std::vector<uint8_t>> val_rows(num_rows);
  std::vector<char const*> exp_strs(num_rows);
  std::vector<bool> exp_valid(num_rows);
  for (int i = 0; i < num_rows; ++i) {
    int const shape = i % 4;
    val_rows[i]     = *shapes[shape];
    exp_strs[i]     = (shape == 0) ? "leaf" : "";
    exp_valid[i]    = (shape == 0);
  }

  auto col = wrap_multi_row_variant(meta_rows, val_rows);

  auto got =
    cudf::io::parquet::experimental::extract_variant_field(col,
                                                           "$.a.b.c.d",
                                                           cudf::data_type{cudf::type_id::STRING},
                                                           std::nullopt,
                                                           cudf::test::get_default_stream());

  cudf::test::strings_column_wrapper expected(exp_strs.begin(), exp_strs.end(), exp_valid.begin());
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*got, expected);
}

TEST_F(ExtractVariantFieldTest, EmptyInput)
{
  auto const stream  = cudf::test::get_default_stream();
  auto const variant = cudf::empty_like(make_xyz_three_row_variant());

  auto got = cudf::io::parquet::experimental::extract_variant_field(
    *variant, "x", cudf::data_type{cudf::type_id::INT32}, std::nullopt, stream);
  EXPECT_EQ(got->type().id(), cudf::type_id::INT32);
  EXPECT_EQ(got->size(), 0);
  EXPECT_EQ(got->null_count(), 0);
}

struct GetVariantFieldTest : public cudf::test::BaseFixture {};

TEST_F(GetVariantFieldTest, ApacheObjectPrimitive)
{
  auto col    = make_apache_variant(avf::object_primitive);
  auto stream = cudf::test::get_default_stream();

  auto got =
    cudf::io::parquet::experimental::get_variant_field(col, "int_field", std::nullopt, stream);

  EXPECT_EQ(got->type().id(), cudf::type_id::LIST);
  EXPECT_EQ(got->size(), 1);
  EXPECT_EQ(cudf::lists_column_view{got->view()}.child().type().id(), cudf::type_id::UINT8);

  auto casted = cudf::io::parquet::experimental::cast_variant(
    got->view(), cudf::data_type{cudf::type_id::INT8}, std::nullopt, stream);
  cudf::test::fixed_width_column_wrapper<int8_t> expected{int8_t{1}};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*casted, expected);
}

TEST_F(GetVariantFieldTest, ApacheObjectPrimitiveMissingKeyAllNull)
{
  auto col = make_apache_variant(avf::object_primitive);
  auto got = cudf::io::parquet::experimental::get_variant_field(
    col, "no_such_field", std::nullopt, cudf::test::get_default_stream());

  EXPECT_EQ(got->type().id(), cudf::type_id::LIST);
  EXPECT_EQ(got->size(), 1);
  EXPECT_EQ(got->null_count(), 1);
}

TEST_F(GetVariantFieldTest, GetAndCastMatchesExtract)
{
  auto col    = make_xyz_three_row_variant();
  auto stream = cudf::test::get_default_stream();

  auto extract_x = cudf::io::parquet::experimental::extract_variant_field(
    col, "x", cudf::data_type{cudf::type_id::INT32}, std::nullopt, stream);

  auto intermediate =
    cudf::io::parquet::experimental::get_variant_field(col, "x", std::nullopt, stream);
  auto two_step_x = cudf::io::parquet::experimental::cast_variant(
    intermediate->view(), cudf::data_type{cudf::type_id::INT32}, std::nullopt, stream);

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*extract_x, *two_step_x);
}

TEST_F(GetVariantFieldTest, EmptyInput)
{
  auto const stream  = cudf::test::get_default_stream();
  auto const variant = cudf::empty_like(make_xyz_three_row_variant());

  auto got =
    cudf::io::parquet::experimental::get_variant_field(*variant, "x", std::nullopt, stream);
  EXPECT_EQ(got->type().id(), cudf::type_id::LIST);
  EXPECT_EQ(got->size(), 0);
  EXPECT_EQ(got->null_count(), 0);
  EXPECT_EQ(cudf::lists_column_view{got->view()}.child().type().id(), cudf::type_id::UINT8);
}

namespace {

// One status buffer per path, kept alongside the views handed to the batched APIs
struct status_buffers {
  std::vector<std::unique_ptr<cudf::column>> columns;
  std::vector<cudf::mutable_column_view> views;

  status_buffers(std::size_t num_paths, cudf::size_type num_rows)
  {
    columns.reserve(num_paths);
    views.reserve(num_paths);
    for (std::size_t path_idx = 0; path_idx < num_paths; ++path_idx) {
      columns.push_back(make_status_buffer(num_rows));
      views.push_back(columns.back()->mutable_view());
    }
  }
};

// Checks each path's status column against its expected values, naming the path on a mismatch
void expect_path_statuses(std::span<std::string_view const> paths,
                          status_buffers const& status,
                          std::vector<std::vector<uint8_t>> const& expected)
{
  ASSERT_EQ(status.columns.size(), expected.size());
  for (std::size_t path_idx = 0; path_idx < expected.size(); ++path_idx) {
    SCOPED_TRACE("path: " + std::string{paths[path_idx]});
    expect_status_values(*status.columns[path_idx], expected[path_idx]);
  }
}

// The batched APIs must agree with the single-path API applied to each path in turn, which is what
// most of the tests below check: the single-path behavior is the specification. Both the values and
// the per-row statuses are compared, since the batched walk derives a status for a whole subtree
// from its prefix rather than resolving each path on its own
void expect_matches_looped_get(cudf::column_view const& variant,
                               std::vector<std::string> const& paths)
{
  auto const stream = cudf::test::get_default_stream();
  std::vector<std::string_view> const path_views(paths.begin(), paths.end());

  status_buffers status{paths.size(), variant.size()};
  auto const got =
    cudf::io::parquet::experimental::get_variant_fields(variant, path_views, status.views, stream);
  ASSERT_EQ(got->num_columns(), static_cast<cudf::size_type>(paths.size()));

  for (std::size_t path_idx = 0; path_idx < paths.size(); ++path_idx) {
    SCOPED_TRACE(std::string{"path: "} + paths[path_idx]);
    auto const expected_status = make_status_buffer(variant.size());
    auto const expected        = cudf::io::parquet::experimental::get_variant_field(
      variant, paths[path_idx], expected_status->mutable_view(), stream);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(got->get_column(static_cast<cudf::size_type>(path_idx)),
                                   *expected);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*status.columns[path_idx], *expected_status);
  }
}

}  // namespace

struct GetVariantFieldsTest : public cudf::test::BaseFixture {};

TEST_F(GetVariantFieldsTest, DuplicateAndPrefixPaths)
{
  // "$.observation" is both a requested output and the prefix of another path, and appears twice
  auto const col = make_apache_variant(avf::object_nested);
  expect_matches_looped_get(
    col, {"$.observation", "$.observation.time", "$.observation", "$.observation.value"});
}

TEST_F(GetVariantFieldsTest, TrieTooLargeForSharedMemory)
{
  // Enough paths that the trie arrays no longer fit the shared memory the walk stages them in, so
  // they are read from global memory instead. The fields that resolve sit at both ends, so the
  // output mapping is checked across the whole of the larger arrays
  constexpr int num_missing_paths = 4000;
  auto paths                      = std::vector<std::string>{"x", "y", "z"};
  auto const first_missing        = paths.size();
  for (int i = 0; i < num_missing_paths; ++i) {
    paths.push_back(std::format("$.field_{}", i));
  }
  auto const last_missing = paths.size();
  paths.push_back("$.y");

  auto const variant = make_xyz_three_row_variant();
  auto const stream  = cudf::test::get_default_stream();
  auto const nrows   = cudf::column_view{variant}.size();
  std::vector<std::string_view> const path_views(paths.begin(), paths.end());
  status_buffers status{paths.size(), nrows};
  auto const got = expns::get_variant_fields(variant, path_views, status.views, stream);
  ASSERT_EQ(got->num_columns(), static_cast<cudf::size_type>(paths.size()));
  ASSERT_EQ(got->num_rows(), nrows);

  // The filler keys are absent from every row. Check them together to avoid thousands of
  // single-path reference reads and GPU comparisons.
  std::vector<cudf::column_view> missing_statuses;
  missing_statuses.reserve(num_missing_paths);
  for (std::size_t i = first_missing; i < last_missing; ++i) {
    EXPECT_EQ(got->get_column(static_cast<cudf::size_type>(i)).null_count(), nrows) << paths[i];
    missing_statuses.push_back(status.columns[i]->view());
  }
  auto const actual_statuses = cudf::concatenate(missing_statuses, stream);
  expect_status_values(*actual_statuses,
                       std::vector<uint8_t>(num_missing_paths * nrows, ST_MISSING));

  for (auto const i : {std::size_t{0}, std::size_t{1}, std::size_t{2}, last_missing}) {
    SCOPED_TRACE(paths[i]);
    auto const expected_status = make_status_buffer(nrows);
    auto const expected =
      expns::get_variant_field(variant, paths[i], expected_status->mutable_view(), stream);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(got->get_column(static_cast<cudf::size_type>(i)), *expected);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*status.columns[i], *expected_status);
  }
}

TEST_F(GetVariantFieldsTest, WideAndDeepTrieUsesGlobalScratch)
{
  // Global scratch over a trie whose slots mostly resolve: a 20-level nest of
  // single-field objects, where each level is both a requested output and the parent of a sibling
  // path that misses. Several slots therefore share a depth and each has to find its own parent,
  // which the chain in LargeMixedInputUsesGlobalScratch cannot check because none of it resolves
  constexpr int depth = 20;
  auto const keys     = make_numeric_keys(depth + 1);
  auto value          = enc_int32(7);
  for (int level = depth - 1; level >= 0; --level) {
    value = build_single_field_object(/*fid=*/static_cast<uint8_t>(level), value);
  }
  auto const col = wrap_single_variant(build_metadata(keys, /*sorted=*/true), value);

  // The last key is in the dictionary but in no object, so the sibling paths fail at their own
  // step rather than inheriting a failed prefix
  auto const missing_key = std::format(".k{:02}", depth);
  std::vector<std::string> paths;
  std::string prefix = "$";
  for (int level = 0; level < depth; ++level) {
    prefix += std::format(".k{:02}", level);
    paths.push_back(prefix);
    paths.push_back(prefix + missing_key);
  }
  expect_matches_looped_get(col, paths);
}

namespace {

// Kinds of rows in the large mixed input: a null row, an empty value blob, `{k00: row}`, and
// `{k00: row, k01: {k02: -row}}`
enum class row_kind { NULL_ROW, EMPTY_ROW, ONE_KEY, TWO_KEYS };

[[nodiscard]] row_kind kind_of(cudf::size_type row)
{
  constexpr std::array kinds{row_kind::NULL_ROW,
                             row_kind::EMPTY_ROW,
                             row_kind::ONE_KEY,
                             row_kind::TWO_KEYS,
                             row_kind::TWO_KEYS};
  return kinds[row % kinds.size()];
}

// Checks the batched outputs against values derived on the host, over enough rows that the walk,
// the valid-row count and the fused copy all span many blocks and bitmask words. The row count is
// not a multiple of 32, and it exceeds both one counting block's share of a mask and the thread
// count of the capped global-scratch grid. Every path in `chain` extends `$.k01.k02`, which holds
// an INT32, so none of them resolves. The paths are listed out of trie order, so outputs are not
// in slot order
void expect_large_mixed_input(std::vector<std::string> const& chain)
{
  constexpr cudf::size_type num_rows = 100'003;
  auto const stream                  = cudf::test::get_default_stream();

  auto const meta = build_metadata(make_numeric_keys(4), /*sorted=*/true);
  std::vector<std::vector<uint8_t>> val_rows(num_rows);
  std::vector<bool> row_valid(num_rows, true);
  for (cudf::size_type row = 0; row < num_rows; ++row) {
    auto const k00 = enc_int32(row);
    switch (kind_of(row)) {
      case row_kind::NULL_ROW: row_valid[row] = false; break;
      case row_kind::EMPTY_ROW: break;
      case row_kind::ONE_KEY: val_rows[row] = build_single_field_object(/*fid=*/0, k00); break;
      case row_kind::TWO_KEYS: {
        auto const k01 = build_single_field_object(/*fid=*/2, enc_int32(-row));
        auto& out      = val_rows[row];
        out            = {make_variant_object_header(),
                          0x02,
                          0x00,
                          0x01,
                          0x00,
                          static_cast<uint8_t>(k00.size()),
                          static_cast<uint8_t>(k00.size() + k01.size())};
        out.insert(out.end(), k00.begin(), k00.end());
        out.insert(out.end(), k01.begin(), k01.end());
      }
    }
  }
  auto const col =
    wrap_multi_row_variant(std::vector<std::vector<uint8_t>>(num_rows, meta), val_rows, row_valid);

  constexpr std::size_t k02_path = 1;
  constexpr std::size_t k00_path = 2;
  std::vector<std::string> paths{"$.k01.k03", "$.k01.k02", "k00"};
  paths.insert(paths.end(), chain.begin(), chain.end());

  // The value `path_idx` locates in a row of `kind`, if any
  auto const expected_value =
    [](std::size_t path_idx, row_kind kind, cudf::size_type row) -> std::optional<int32_t> {
    if (path_idx == k00_path && (kind == row_kind::ONE_KEY || kind == row_kind::TWO_KEYS)) {
      return row;
    }
    if (path_idx == k02_path && kind == row_kind::TWO_KEYS) { return -row; }
    return std::nullopt;
  };
  std::vector<std::string_view> const path_views(paths.begin(), paths.end());
  status_buffers status{paths.size(), num_rows};
  auto const got =
    cudf::io::parquet::experimental::get_variant_fields(col, path_views, status.views, stream);

  for (std::size_t path_idx = 0; path_idx < paths.size(); ++path_idx) {
    SCOPED_TRACE(std::string{"path: "} + paths[path_idx]);
    std::vector<int32_t> values(num_rows);
    std::vector<bool> valid(num_rows);
    std::vector<uint8_t> statuses(num_rows);
    for (cudf::size_type row = 0; row < num_rows; ++row) {
      auto const kind  = kind_of(row);
      auto const value = expected_value(path_idx, kind, row);
      values[row]      = value.value_or(0);
      valid[row]       = value.has_value();
      switch (kind) {
        case row_kind::NULL_ROW: statuses[row] = ST_ROW_NULL; break;
        case row_kind::EMPTY_ROW: statuses[row] = ST_MALFORMED; break;
        default: statuses[row] = value.has_value() ? ST_SUCCESS : ST_MISSING;
      }
    }
    auto const got_column = got->get_column(static_cast<cudf::size_type>(path_idx)).view();
    EXPECT_EQ(got_column.null_count(), std::count(valid.begin(), valid.end(), false));
    auto const casted = cudf::io::parquet::experimental::cast_variant(
      got_column, cudf::data_type{cudf::type_id::INT32}, std::nullopt, stream);
    cudf::test::fixed_width_column_wrapper<int32_t> const expected(
      values.begin(), values.end(), valid.begin());
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*casted, expected);
    expect_status_values(*status.columns[path_idx], statuses);
  }
}

}  // namespace

TEST_F(GetVariantFieldsTest, LargeMixedInput) { expect_large_mixed_input({}); }

TEST_F(GetVariantFieldsTest, LargeMixedInputUsesGlobalScratch)
{
  // A chain deeper than the per-thread stack, so the walk runs on the capped global-scratch grid
  std::vector<std::string> chain{"$.k01.k02.s0"};
  for (int i = 1; i < 20; ++i) {
    chain.push_back(std::format("{}.s{}", chain.back(), i));
  }
  expect_large_mixed_input(chain);
}

TEST_F(GetVariantFieldsTest, NoPathsYieldsNoColumns)
{
  auto const col = make_xyz_three_row_variant();
  auto const got = cudf::io::parquet::experimental::get_variant_fields(
    col, std::vector<std::string_view>{}, {}, cudf::test::get_default_stream());
  EXPECT_EQ(got->num_columns(), 0);
}

TEST_F(GetVariantFieldsTest, EmptyInput)
{
  auto const stream  = cudf::test::get_default_stream();
  auto const variant = cudf::empty_like(make_xyz_three_row_variant());

  std::vector<std::string_view> const paths{"x", "$.y.z"};
  auto const got = cudf::io::parquet::experimental::get_variant_fields(*variant, paths, {}, stream);

  ASSERT_EQ(got->num_columns(), 2);
  for (auto const& column : got->view()) {
    EXPECT_EQ(column.type().id(), cudf::type_id::LIST);
    EXPECT_EQ(column.size(), 0);
    EXPECT_EQ(cudf::lists_column_view{column}.child().type().id(), cudf::type_id::UINT8);
  }

  status_buffers status{paths.size(), variant->size()};
  auto const with_status =
    cudf::io::parquet::experimental::get_variant_fields(*variant, paths, status.views, stream);
  ASSERT_EQ(with_status->num_columns(), 2);
  for (auto const& column : status.columns) {
    EXPECT_EQ(column->size(), 0);
  }
}

TEST_F(GetVariantFieldsTest, MalformedPathThrows)
{
  auto const col = make_xyz_three_row_variant();
  auto const bad = std::vector<std::string_view>{"x", "$.a[", "y"};
  EXPECT_THROW(static_cast<void>(cudf::io::parquet::experimental::get_variant_fields(
                 col, bad, {}, cudf::test::get_default_stream())),
               std::invalid_argument);
}

struct ExtractVariantFieldsTest : public cudf::test::BaseFixture {};

TEST_F(ExtractVariantFieldsTest, SharedPrefixesTypedValues)
{
  auto const col = make_apache_variant(avf::object_nested);
  std::vector<std::string_view> const paths{"$.observation.location",
                                            "$.observation.value.temperature",
                                            "$.species.population",
                                            "$.species.nope"};
  std::vector<cudf::data_type> const types{cudf::data_type{cudf::type_id::STRING},
                                           cudf::data_type{cudf::type_id::INT8},
                                           cudf::data_type{cudf::type_id::INT16},
                                           cudf::data_type{cudf::type_id::STRING}};

  auto const got = cudf::io::parquet::experimental::extract_variant_fields(
    col, paths, types, {}, cudf::test::get_default_stream());

  ASSERT_EQ(got->num_columns(), 4);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(got->get_column(0),
                                 cudf::test::strings_column_wrapper({"In the Volcano"}));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(got->get_column(1),
                                 cudf::test::fixed_width_column_wrapper<int8_t>{int8_t{123}});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(got->get_column(2),
                                 cudf::test::fixed_width_column_wrapper<int16_t>{int16_t{6789}});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(got->get_column(3),
                                 cudf::test::strings_column_wrapper({"donotread"}, {false}));
}

TEST_F(ExtractVariantFieldsTest, InvalidDesiredTypesThrow)
{
  auto const col = make_xyz_three_row_variant();
  std::vector<std::string_view> const paths{"x", "y"};
  auto const extract = [&](std::vector<cudf::data_type> const& types) {
    return cudf::io::parquet::experimental::extract_variant_fields(
      col, paths, types, {}, cudf::test::get_default_stream());
  };

  EXPECT_THROW(static_cast<void>(extract({cudf::data_type{cudf::type_id::INT32}})),
               std::invalid_argument);
  // Only the last path's type is unsupported
  EXPECT_THROW(static_cast<void>(extract({cudf::data_type{cudf::type_id::INT32},
                                          cudf::data_type{cudf::type_id::TIMESTAMP_DAYS}})),
               std::invalid_argument);
}

template <typename T, std::size_t M, std::size_t V>
std::unique_ptr<cudf::column> cast_apache_primitive(avf::fixture<M, V> const& fixture)
{
  auto const stream = cudf::test::get_default_stream();
  auto col          = make_apache_variant(fixture);
  auto const value  = cudf::structs_column_view{col}.get_sliced_child(1, stream);
  return cudf::io::parquet::experimental::cast_variant(
    value, cudf::data_type{cudf::type_to_id<T>()}, std::nullopt, stream);
}

struct CastVariantTest : public cudf::test::BaseFixture {};

TEST_F(CastVariantTest, ApachePrimitiveInts)
{
  {
    auto got = cast_apache_primitive<int8_t>(avf::primitive_int8);
    cudf::test::fixed_width_column_wrapper<int8_t> expected{int8_t{42}};
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
  }
  {
    auto got = cast_apache_primitive<int16_t>(avf::primitive_int16);
    cudf::test::fixed_width_column_wrapper<int16_t> expected{int16_t{1234}};
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
  }
  {
    auto got = cast_apache_primitive<int32_t>(avf::primitive_int32);
    cudf::test::fixed_width_column_wrapper<int32_t> expected{int32_t{123456}};
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
  }
  {
    auto got = cast_apache_primitive<int64_t>(avf::primitive_int64);
    cudf::test::fixed_width_column_wrapper<int64_t> expected{int64_t{1234567890123456789LL}};
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
  }
}

TEST_F(CastVariantTest, ApachePrimitiveFloats)
{
  auto stream     = cudf::test::get_default_stream();
  auto const cast = [&](auto const& fixture, auto expected_val) {
    using T          = decltype(expected_val);
    auto col         = make_apache_variant(fixture);
    auto const value = cudf::structs_column_view{col}.get_sliced_child(1, stream);
    auto got         = cudf::io::parquet::experimental::cast_variant(
      value, cudf::data_type{cudf::type_to_id<T>()}, std::nullopt, stream);
    cudf::test::fixed_width_column_wrapper<T> expected{expected_val};
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
  };

  cast(avf::primitive_float, float{1234567936.0f});
  cast(avf::primitive_double, double{1234567890.1234});
}

TEST_F(CastVariantTest, ApachePrimitiveTimestamps)
{
  using us          = cudf::timestamp_us;
  using ns          = cudf::timestamp_ns;
  auto const expect = [](auto got, auto expected) {
    cudf::test::fixed_width_column_wrapper<decltype(expected)> col{expected};
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, col);
  };
  // The timezone-adjusted and NTZ encodings both decode into the timestamp of the same unit.
  expect(cast_apache_primitive<us>(avf::primitive_timestamp), us{us::duration{0x000632E7DD9752E0}});
  expect(cast_apache_primitive<us>(avf::primitive_timestampntz),
         us{us::duration{0x000632E48348C2E0}});
  expect(cast_apache_primitive<ns>(avf::primitive_timestamp_nanos),
         ns{ns::duration{0x1805AFB76C3A4115}});
  expect(cast_apache_primitive<ns>(avf::primitive_timestampntz_nanos),
         ns{ns::duration{0x1805AFB76C3A4115}});
  // No unit conversion: a mismatched unit or a plain int64 yields null with TYPE_MISMATCH.
  auto const expect_mismatch = [](cudf::type_id target, auto const& fixture) {
    auto const stream = cudf::test::get_default_stream();
    auto col          = make_apache_variant(fixture);
    auto const value  = cudf::structs_column_view{col}.get_sliced_child(1, stream);
    auto status       = make_status_buffer(value.size());
    auto got          = cudf::io::parquet::experimental::cast_variant(
      value, cudf::data_type{target}, status->mutable_view(), stream);
    EXPECT_EQ(got->null_count(), 1);
    expect_status_values(*status, {ST_MISMATCH});
  };
  expect_mismatch(cudf::type_id::TIMESTAMP_NANOSECONDS, avf::primitive_timestamp);
  expect_mismatch(cudf::type_id::TIMESTAMP_MICROSECONDS, avf::primitive_timestamp_nanos);
  expect_mismatch(cudf::type_id::TIMESTAMP_MICROSECONDS, avf::primitive_int64);
}

TEST_F(CastVariantTest, ApachePrimitiveBooleans)
{
  auto stream     = cudf::test::get_default_stream();
  auto const cast = [&](auto const& fixture, bool expected_val) {
    auto col         = make_apache_variant(fixture);
    auto const value = cudf::structs_column_view{col}.get_sliced_child(1, stream);
    auto got         = cudf::io::parquet::experimental::cast_variant(
      value, cudf::data_type{cudf::type_id::BOOL8}, std::nullopt, stream);
    cudf::test::fixed_width_column_wrapper<bool> expected{expected_val};
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
  };

  cast(avf::primitive_boolean_true, true);
  cast(avf::primitive_boolean_false, false);

  // Null variant value must cast to a null BOOL8, not false.
  {
    auto col         = make_apache_variant(avf::primitive_null);
    auto const value = cudf::structs_column_view{col}.get_sliced_child(1, stream);
    auto got         = cudf::io::parquet::experimental::cast_variant(
      value, cudf::data_type{cudf::type_id::BOOL8}, std::nullopt, stream);
    cudf::test::fixed_width_column_wrapper<bool> expected({false}, {false});
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
  }

  // A 512-row sliced window at a non-zero offset, covering the row-to-blob mapping of the decode
  {
    constexpr int num_rows  = 516;
    constexpr int slice_beg = 3;
    constexpr int slice_end = 515;

    std::vector<uint8_t> const true_bytes{avf::primitive_boolean_true.value.begin(),
                                          avf::primitive_boolean_true.value.end()};
    std::vector<uint8_t> const false_bytes{avf::primitive_boolean_false.value.begin(),
                                           avf::primitive_boolean_false.value.end()};
    std::vector<uint8_t> const null_bytes{avf::primitive_null.value.begin(),
                                          avf::primitive_null.value.end()};
    std::vector<uint8_t> const meta_bytes{avf::primitive_boolean_true.metadata.begin(),
                                          avf::primitive_boolean_true.metadata.end()};

    std::vector<std::vector<uint8_t>> metas(num_rows, meta_bytes);
    std::vector<std::vector<uint8_t>> vals(num_rows);
    std::vector<bool> exp_vals(num_rows);
    std::vector<bool> exp_valid(num_rows);

    for (int i = 0; i < num_rows; ++i) {
      int const pat = i % 3;
      if (pat == 0) {
        vals[i]      = true_bytes;
        exp_vals[i]  = true;
        exp_valid[i] = true;
      } else if (pat == 1) {
        vals[i]      = false_bytes;
        exp_vals[i]  = false;
        exp_valid[i] = true;
      } else {
        vals[i]      = null_bytes;
        exp_vals[i]  = false;
        exp_valid[i] = false;
      }
    }

    auto col          = wrap_multi_row_variant(metas, vals);
    auto const sliced = cudf::slice(col, {slice_beg, slice_end}).front();
    auto const value  = cudf::structs_column_view{sliced}.get_sliced_child(1, stream);
    auto got          = cudf::io::parquet::experimental::cast_variant(
      value, cudf::data_type{cudf::type_id::BOOL8}, std::nullopt, stream);

    cudf::test::fixed_width_column_wrapper<bool> expected(
      exp_vals.begin() + slice_beg, exp_vals.begin() + slice_end, exp_valid.begin() + slice_beg);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
  }
}

TEST_F(CastVariantTest, ApachePrimitiveDecimals)
{
  // The Apache fixtures all encode a scale of 2, so they decode exactly into this column scale.
  constexpr auto expected_scale = numeric::scale_type{-2};
  auto const stream             = cudf::test::get_default_stream();
  auto const cast               = [&](auto const& fixture, cudf::type_id id) {
    auto col         = make_apache_variant(fixture);
    auto const value = cudf::structs_column_view{col}.get_sliced_child(1, stream);
    return cudf::io::parquet::experimental::cast_variant(
      value, cudf::data_type{id, expected_scale}, std::nullopt, stream);
  };

  {
    auto got = cast(avf::primitive_decimal4, cudf::type_id::DECIMAL32);
    cudf::test::fixed_point_column_wrapper<int32_t> expected{{1234}, expected_scale};
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
  }
  {
    auto got = cast(avf::primitive_decimal8, cudf::type_id::DECIMAL64);
    cudf::test::fixed_point_column_wrapper<int64_t> expected{{1234567890}, expected_scale};
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
  }
  {
    auto got = cast(avf::primitive_decimal16, cudf::type_id::DECIMAL128);
    cudf::test::fixed_point_column_wrapper<__int128_t> expected{{1234567891234567890},
                                                                expected_scale};
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
  }
}

template <typename T>
struct CastVariantDecimalTest : public cudf::test::BaseFixture {};
TYPED_TEST_SUITE(CastVariantDecimalTest, cudf::test::FixedPointTypes);

// Writers pick the narrowest width per value, so one column can mix all three, and every encoded
// width decodes into whichever decimal target was asked for.
TYPED_TEST(CastVariantDecimalTest, WidthsAreInterchangeable)
{
  using Rep                     = typename TypeParam::rep;
  constexpr auto expected_scale = numeric::scale_type{-2};
  auto const stream             = cudf::test::get_default_stream();
  std::vector<std::vector<uint8_t>> const val_rows{
    enc_decimal4(1234, 2), enc_decimal8(1234, 2), enc_decimal16(1234, 2)};
  auto col =
    wrap_multi_row_variant(std::vector<std::vector<uint8_t>>(3, build_metadata({})), val_rows);
  auto const values = cudf::structs_column_view{col}.get_sliced_child(1, stream);

  auto got = cudf::io::parquet::experimental::cast_variant(
    values, cudf::data_type{cudf::type_to_id<TypeParam>(), expected_scale}, std::nullopt, stream);

  cudf::test::fixed_point_column_wrapper<Rep> expected{{1234, 1234, 1234}, expected_scale};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
}

template <typename T>
struct CastVariantIntegerTest : public cudf::test::BaseFixture {};
using VariantIntegerTypes = cudf::test::Types<int8_t, int16_t, int32_t, int64_t>;
TYPED_TEST_SUITE(CastVariantIntegerTest, VariantIntegerTypes);

// Writers pick the narrowest width per value, so one column can mix all four, and every encoded
// width decodes into whichever integer target was asked for while the value fits.
TYPED_TEST(CastVariantIntegerTest, WidthsAreInterchangeable)
{
  using T            = TypeParam;
  constexpr auto min = std::numeric_limits<T>::min();
  constexpr auto max = std::numeric_limits<T>::max();
  auto const stream  = cudf::test::get_default_stream();

  std::vector<std::vector<uint8_t>> val_rows{
    enc_int8(-5), enc_int16(-5), enc_int32(-5), enc_int64(-5), enc_int64(min), enc_int64(max)};
  std::vector<T> expected_values{-5, -5, -5, -5, min, max};
  std::vector<bool> expected_validity(val_rows.size(), true);
  std::vector<uint8_t> expected_status(val_rows.size(), ST_SUCCESS);
  if constexpr (!std::is_same_v<T, int64_t>) {
    val_rows.insert(val_rows.end(), {enc_int64(int64_t{min} - 1), enc_int64(int64_t{max} + 1)});
    expected_values.insert(expected_values.end(), {0, 0});
    expected_validity.insert(expected_validity.end(), {false, false});
    expected_status.insert(expected_status.end(), {ST_OVERFLOW, ST_OVERFLOW});
  }
  auto col = wrap_multi_row_variant(
    std::vector<std::vector<uint8_t>>(val_rows.size(), build_metadata({})), val_rows);
  auto const values = cudf::structs_column_view{col}.get_sliced_child(1, stream);

  auto status = make_status_buffer(values.size());
  auto got    = cudf::io::parquet::experimental::cast_variant(
    values, cudf::data_type{cudf::type_to_id<T>()}, status->mutable_view(), stream, cmr());

  cudf::test::fixed_width_column_wrapper<T> expected(
    expected_values.begin(), expected_values.end(), expected_validity.begin());
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*got, expected);
  expect_status_values(*status, expected_status);
}

TEST_F(CastVariantTest, Decimal16FullRange)
{
  // Exercises the high half of a 16-byte payload, which every other decimal case here leaves
  // zeroed.
  auto const stream = cudf::test::get_default_stream();
  constexpr auto int128_max =
    static_cast<__int128_t>((~static_cast<__uint128_t>(0)) >> 1);  // 2^127 - 1
  constexpr __int128_t int128_min = -int128_max - 1;

  std::vector<std::vector<uint8_t>> const val_rows{enc_decimal16(int128_max, 0),
                                                   enc_decimal16(int128_min, 0),
                                                   enc_decimal16(int128_max, 38),
                                                   enc_decimal16(int128_min, 38)};
  auto col =
    wrap_multi_row_variant(std::vector<std::vector<uint8_t>>(4, build_metadata({})), val_rows);
  auto const values = cudf::structs_column_view{col}.get_sliced_child(1, stream);

  // The scale-38 rows lose every fractional digit; |int128_max| is just over 1.7e38.
  {
    constexpr auto expected_scale = numeric::scale_type{0};
    auto got                      = cudf::io::parquet::experimental::cast_variant(
      values, cudf::data_type{cudf::type_id::DECIMAL128, expected_scale}, std::nullopt, stream);
    cudf::test::fixed_point_column_wrapper<__int128_t> expected{{int128_max, int128_min, 1, -1},
                                                                expected_scale};
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
  }

  // The scale-0 rows would need 10^38 more digits than the representation holds.
  {
    constexpr auto expected_scale = numeric::scale_type{-38};
    auto got                      = cudf::io::parquet::experimental::cast_variant(
      values, cudf::data_type{cudf::type_id::DECIMAL128, expected_scale}, std::nullopt, stream);
    cudf::test::fixed_point_column_wrapper<__int128_t> expected{
      {0, 0, int128_max, int128_min}, {false, false, true, true}, expected_scale};
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
  }
}

TEST_F(CastVariantTest, DecimalRescaledToRequestedScale)
{
  // Digits below the requested scale are truncated toward zero, never rounded.
  constexpr auto expected_scale = numeric::scale_type{-1};
  auto const stream             = cudf::test::get_default_stream();
  std::vector<std::vector<uint8_t>> const val_rows{
    enc_decimal4(125, 2),   // 1.25 -> 1.2 at scale -1 (truncated, not rounded to 1.3)
    enc_decimal4(-125, 2),  // -1.25 -> -1.2, truncation is toward zero for negatives too
    enc_decimal4(199, 2),   // 1.99 -> 1.9
    enc_decimal4(-199, 2),  // -1.99 -> -1.9
    enc_decimal4(7, 0),     // 7 -> 7.0
    enc_decimal8(30, 3),    // 0.030 -> 0.0
    enc_decimal16(1, 38)};  // 1e-38 -> 0.0
  auto col =
    wrap_multi_row_variant(std::vector<std::vector<uint8_t>>(7, build_metadata({})), val_rows);
  auto const values = cudf::structs_column_view{col}.get_sliced_child(1, stream);

  auto got = cudf::io::parquet::experimental::cast_variant(
    values, cudf::data_type{cudf::type_id::DECIMAL32, expected_scale}, std::nullopt, stream);

  cudf::test::fixed_point_column_wrapper<int32_t> expected{{12, -12, 19, -19, 70, 0, 0},
                                                           expected_scale};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
}

TEST_F(CastVariantTest, DecimalOverflowYieldsNull)
{
  // A value that does not fit the target representation after rescaling becomes a null row.
  auto const stream = cudf::test::get_default_stream();
  auto const cast   = [&](std::vector<std::vector<uint8_t>> const& rows, cudf::data_type target) {
    auto col = wrap_multi_row_variant(
      std::vector<std::vector<uint8_t>>(rows.size(), build_metadata({})), rows);
    auto const values = cudf::structs_column_view{col}.get_sliced_child(1, stream);
    return cudf::io::parquet::experimental::cast_variant(values, target, std::nullopt, stream);
  };

  {
    constexpr auto expected_scale = numeric::scale_type{-3};
    constexpr auto int32_max      = std::numeric_limits<int32_t>::max();
    auto got =
      cast({enc_decimal8(int64_t{int32_max} + 1, 2),  // past the int32 representation as encoded
            enc_decimal4(int32_max / 1000 + 1, 0),    // fits as encoded, but not after the 10^3
                                                      // scale-up
            enc_decimal4(1234, 2)},                   // fits, to show the overflow is per row
           cudf::data_type{cudf::type_id::DECIMAL32, expected_scale});
    cudf::test::fixed_point_column_wrapper<int32_t> expected{
      {0, 0, 12340}, {false, false, true}, expected_scale};
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
  }

  // The int64 representation has its own bound, reachable only from a 16-byte encoded value.
  {
    constexpr auto expected_scale = numeric::scale_type{0};
    // 2^64 rather than 2^63, so that the negated row is out of range too: -2^63 is int64_min.
    constexpr auto out_of_int64_range = static_cast<__int128_t>(1) << 64;
    auto got                          = cast({enc_decimal16(out_of_int64_range, 0),
                                              enc_decimal16(-out_of_int64_range, 0),
                                              enc_decimal8(1234, 2)},
                    cudf::data_type{cudf::type_id::DECIMAL64, expected_scale});
    cudf::test::fixed_point_column_wrapper<int64_t> expected{
      {0, 0, 12}, {false, false, true}, expected_scale};
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
  }
}

TEST_F(CastVariantTest, DecimalSlicedMultiBlock)
{
  // The 512-row sliced window spans several kernel blocks (block_size = 256) at a non-zero offset.
  // Values and encoded widths differ per row, so a row-indexing mistake cannot pass by coincidence.
  constexpr auto expected_scale = numeric::scale_type{-2};
  auto const stream             = cudf::test::get_default_stream();
  constexpr int num_rows        = 516;
  constexpr int slice_beg       = 3;
  constexpr int slice_end       = 515;

  std::vector<std::vector<uint8_t>> val_rows(num_rows);
  std::vector<int32_t> exp_reps(num_rows);
  std::vector<bool> exp_valid(num_rows);
  for (int i = 0; i < num_rows; ++i) {
    switch (i % 3) {
      case 0:
        val_rows[i]  = enc_decimal4(i, 2);
        exp_reps[i]  = i;
        exp_valid[i] = true;
        break;
      case 1:
        val_rows[i]  = enc_decimal8(i, 2);
        exp_reps[i]  = i;
        exp_valid[i] = true;
        break;
      default:
        val_rows[i]  = enc_int32(i);  // not a decimal encoding, so the row casts to null
        exp_reps[i]  = 0;
        exp_valid[i] = false;
        break;
    }
  }

  auto col = wrap_multi_row_variant(std::vector<std::vector<uint8_t>>(num_rows, build_metadata({})),
                                    val_rows);
  auto const sliced = cudf::slice(col, {slice_beg, slice_end}).front();
  auto const values = cudf::structs_column_view{sliced}.get_sliced_child(1, stream);

  auto got = cudf::io::parquet::experimental::cast_variant(
    values, cudf::data_type{cudf::type_id::DECIMAL32, expected_scale}, std::nullopt, stream);

  cudf::test::fixed_point_column_wrapper<int32_t> expected(exp_reps.begin() + slice_beg,
                                                           exp_reps.begin() + slice_end,
                                                           exp_valid.begin() + slice_beg,
                                                           expected_scale);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
}

TEST_F(CastVariantTest, ApacheShortString)
{
  auto col         = make_apache_variant(avf::short_string);
  auto stream      = cudf::test::get_default_stream();
  auto const value = cudf::structs_column_view{col}.get_sliced_child(1, stream);

  auto got = cudf::io::parquet::experimental::cast_variant(
    value, cudf::data_type{cudf::type_id::STRING}, std::nullopt, stream);

  // Decoded from short_string.value: skip the 1-byte header, take the rest.
  std::string const expected_str(reinterpret_cast<char const*>(avf::short_string.value.data() + 1),
                                 avf::short_string.value.size() - 1);
  cudf::test::strings_column_wrapper expected({expected_str});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
}

TEST_F(CastVariantTest, ApachePrimitiveString)
{
  auto col         = make_apache_variant(avf::primitive_string);
  auto stream      = cudf::test::get_default_stream();
  auto const value = cudf::structs_column_view{col}.get_sliced_child(1, stream);

  auto got = cudf::io::parquet::experimental::cast_variant(
    value, cudf::data_type{cudf::type_id::STRING}, std::nullopt, stream);

  // Long-string layout: 1 header byte + 4-byte LE length + payload.
  std::string const expected_str(
    reinterpret_cast<char const*>(avf::primitive_string.value.data() + 5),
    avf::primitive_string.value.size() - 5);
  cudf::test::strings_column_wrapper expected({expected_str});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
}

TEST_F(CastVariantTest, MismatchedTypeYieldsNull)
{
  // Casting an object value to a primitive must produce null, not throw
  auto stream      = cudf::test::get_default_stream();
  auto col         = make_apache_variant(avf::object_primitive);
  auto const value = cudf::structs_column_view{col}.get_sliced_child(1, stream);
  auto got         = cudf::io::parquet::experimental::cast_variant(
    value, cudf::data_type{cudf::type_id::INT32}, std::nullopt, stream);
  ASSERT_EQ(got->size(), 1);
  EXPECT_EQ(got->null_count(), 1);
}

TEST_F(CastVariantTest, EmptyInput)
{
  auto const stream = cudf::test::get_default_stream();
  auto const values =
    cudf::empty_like(cudf::structs_column_view{make_xyz_three_row_variant()}.child(1));

  for (auto const target : {cudf::data_type{cudf::type_id::INT32},
                            cudf::data_type{cudf::type_id::STRING},
                            cudf::data_type{cudf::type_id::FLOAT32},
                            cudf::data_type{cudf::type_id::FLOAT64},
                            cudf::data_type{cudf::type_id::BOOL8},
                            cudf::data_type{cudf::type_id::DECIMAL32, -2},
                            cudf::data_type{cudf::type_id::DECIMAL64, -2},
                            cudf::data_type{cudf::type_id::DECIMAL128, -2}}) {
    SCOPED_TRACE(static_cast<int32_t>(target.id()));
    auto got = cudf::io::parquet::experimental::cast_variant(*values, target, std::nullopt, stream);
    EXPECT_EQ(got->type().id(), target.id());
    EXPECT_EQ(got->type().scale(), target.scale());
    EXPECT_EQ(got->size(), 0);
    EXPECT_EQ(got->null_count(), 0);
  }
}

TEST_F(CastVariantTest, UnsupportedTypeThrows)
{
  // Unsupported target types must throw regardless of whether the input is empty or non-empty.
  auto stream = cudf::test::get_default_stream();

  std::vector<cudf::type_id> const ids{cudf::type_id::UINT8,
                                       cudf::type_id::UINT16,
                                       cudf::type_id::UINT32,
                                       cudf::type_id::UINT64,
                                       cudf::type_id::TIMESTAMP_DAYS,
                                       cudf::type_id::TIMESTAMP_SECONDS,
                                       cudf::type_id::TIMESTAMP_MILLISECONDS,
                                       cudf::type_id::DURATION_SECONDS};

  // Empty input: the early-return path must still validate the type.
  auto const empty_values =
    cudf::empty_like(cudf::structs_column_view{make_xyz_three_row_variant()}.child(1));
  for (auto const id : ids) {
    EXPECT_THROW(static_cast<void>(cudf::io::parquet::experimental::cast_variant(
                   *empty_values, cudf::data_type{id}, std::nullopt, stream)),
                 std::invalid_argument)
      << std::format("expected throw for type_id {} on empty input", static_cast<int>(id));
  }

  // Non-empty input: the dispatch path must also throw for unsupported types.
  auto col         = make_apache_variant(avf::primitive_int32);
  auto const value = cudf::structs_column_view{col}.get_sliced_child(1, stream);
  for (auto const id : ids) {
    EXPECT_THROW(static_cast<void>(cudf::io::parquet::experimental::cast_variant(
                   value, cudf::data_type{id}, std::nullopt, stream)),
                 std::invalid_argument)
      << std::format("expected throw for type_id {} on non-empty input", static_cast<int>(id));
  }
}

TEST_F(CastVariantTest, CastSourceTargetMatrix)
{
  // Exhaustively covers (source physical type) x (supported target) casts. Expected behaviour:
  //   - integer targets: an integer source of any width decodes when its value fits the target;
  //     every other source (including the decimals) yields null.
  //   - STRING target: short_string and long_string sources decode; every other source yields null.
  //   - decimal target: every decimal width decodes; every other source yields null.
  auto const stream = cudf::test::get_default_stream();

  struct source_blob {
    std::string label;
    std::vector<uint8_t> bytes;
  };
  std::vector<source_blob> const sources{
    {"null", enc_null()},
    {"bool_true", enc_bool(true)},
    {"bool_false", enc_bool(false)},
    {"int8", enc_int8(42)},
    {"int16", enc_int16(1234)},
    {"int32", enc_int32(123456)},
    {"int64", enc_int64(1234567890123456789LL)},
    {"float64", enc_float64(2.5)},
    {"short_string", enc_short_string("hi")},
    {"long_string", enc_long_string(std::string(70, 'a'))},
    {"decimal4", enc_decimal4(1234, 2)},
    {"decimal8", enc_decimal8(1234, 2)},
    {"decimal16", enc_decimal16(1234, 2)},
    {"object", build_single_field_object(0, enc_int32(1234))},
  };

  auto values_of = [](std::vector<uint8_t> const& b) {
    return cudf::test::lists_column_wrapper<uint8_t>(b.begin(), b.end());
  };

  // Integer targets: each integer source decodes to its value when it fits; the rest are null.
  std::map<std::string, int64_t> const int_source_values{
    {"int8", 42}, {"int16", 1234}, {"int32", 123456}, {"int64", 1234567890123456789LL}};
  auto check_int_target = [&]<typename T>() {
    auto const target = cudf::data_type{cudf::type_to_id<T>()};
    for (auto const& src : sources) {
      SCOPED_TRACE(std::format("int{} target, source {}", sizeof(T) * 8, src.label));
      auto values = values_of(src.bytes);
      auto got =
        cudf::io::parquet::experimental::cast_variant(values, target, std::nullopt, stream);
      auto const it = int_source_values.find(src.label);
      if (it != int_source_values.end() && std::in_range<T>(it->second)) {
        cudf::test::fixed_width_column_wrapper<T> const expected{static_cast<T>(it->second)};
        CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
      } else {
        ASSERT_EQ(got->size(), 1);
        EXPECT_EQ(got->null_count(), 1);
      }
    }
  };
  check_int_target.template operator()<int8_t>();
  check_int_target.template operator()<int16_t>();
  check_int_target.template operator()<int32_t>();
  check_int_target.template operator()<int64_t>();

  // STRING target: short_string and long_string decode; every other source is null.
  auto const string_type = cudf::data_type{cudf::type_id::STRING};
  for (auto const& src : sources) {
    SCOPED_TRACE(std::string{"string target, source "} + src.label);
    auto values = values_of(src.bytes);
    auto got =
      cudf::io::parquet::experimental::cast_variant(values, string_type, std::nullopt, stream);
    std::string_view const label{src.label};
    if (label == "short_string" || label == "long_string") {
      std::string const expected_str = (label == "short_string") ? "hi" : std::string(70, 'a');
      cudf::test::strings_column_wrapper const expected({expected_str});
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
    } else {
      ASSERT_EQ(got->size(), 1);
      EXPECT_EQ(got->null_count(), 1);
    }
  }

  auto const decimal_type = cudf::data_type{cudf::type_id::DECIMAL32, -2};
  for (auto const& src : sources) {
    SCOPED_TRACE(std::string{"decimal target, source "} + src.label);
    auto values = values_of(src.bytes);
    auto got =
      cudf::io::parquet::experimental::cast_variant(values, decimal_type, std::nullopt, stream);
    // Decimal target: all three encoded widths decode, since the sources share the encoded scale.
    if (src.label.starts_with("decimal")) {
      cudf::test::fixed_point_column_wrapper<int32_t> const expected{
        {1234}, numeric::scale_type{decimal_type.scale()}};
      CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
    } else {
      ASSERT_EQ(got->size(), 1);
      EXPECT_EQ(got->null_count(), 1);
    }
  }
}

TEST_F(CastVariantTest, ShortStringLengthZero)
{
  // Short string with length 0 (lower boundary of the 6-bit length field): header only, no payload.
  auto stream = cudf::test::get_default_stream();
  std::vector<uint8_t> const val{make_variant_short_string_header(0)};
  cudf::test::lists_column_wrapper<uint8_t> values(val.begin(), val.end());
  auto got = cudf::io::parquet::experimental::cast_variant(
    values, cudf::data_type{cudf::type_id::STRING}, std::nullopt, stream);
  cudf::test::strings_column_wrapper expected({""});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
}

TEST_F(CastVariantTest, ShortStringMaxLength)
{
  // Short string with length 63, the max value a 6-bit length field can hold, then 63 bytes.
  auto stream = cudf::test::get_default_stream();
  std::vector<uint8_t> val;
  val.push_back(make_variant_short_string_header(63));
  std::string const payload(63, 'z');
  val.insert(val.end(), payload.begin(), payload.end());
  cudf::test::lists_column_wrapper<uint8_t> values(val.begin(), val.end());
  auto got = cudf::io::parquet::experimental::cast_variant(
    values, cudf::data_type{cudf::type_id::STRING}, std::nullopt, stream);
  cudf::test::strings_column_wrapper expected({payload});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
}

TEST_F(CastVariantTest, LongStringLengthZero)
{
  // Long string: primitive long_string header, 4-byte LE length = 0, no payload.
  auto stream = cudf::test::get_default_stream();
  std::vector<uint8_t> const val{
    make_variant_primitive(variant_primitive_type::LONG_STRING), 0x00, 0x00, 0x00, 0x00};
  cudf::test::lists_column_wrapper<uint8_t> values(val.begin(), val.end());
  auto got = cudf::io::parquet::experimental::cast_variant(
    values, cudf::data_type{cudf::type_id::STRING}, std::nullopt, stream);
  cudf::test::strings_column_wrapper expected({""});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
}

TEST_F(CastVariantTest, LongStringDeclaredLengthExceedsPayloadYieldsNull)
{
  // decode_string rejects any long string whose declared LE length exceeds the payload bytes
  // actually present, whether the payload is partially present or entirely absent. Both shapes
  // below declare length=10 (0x0000000A).
  auto stream    = cudf::test::get_default_stream();
  auto const hdr = make_variant_primitive(variant_primitive_type::LONG_STRING);
  std::vector<std::vector<uint8_t>> const cases{
    {hdr, 0x0A, 0x00, 0x00, 0x00, 'a', 'b', 'c'},  // 3 of 10 payload bytes present
    {hdr, 0x0A, 0x00, 0x00, 0x00},                 // 0 of 10 payload bytes present
  };
  for (auto const& val : cases) {
    SCOPED_TRACE(std::string{"payload bytes present: "} + std::to_string(val.size() - 5));
    cudf::test::lists_column_wrapper<uint8_t> values(val.begin(), val.end());
    auto got = cudf::io::parquet::experimental::cast_variant(
      values, cudf::data_type{cudf::type_id::STRING}, std::nullopt, stream);
    ASSERT_EQ(got->size(), 1);
    EXPECT_EQ(got->null_count(), 1);
  }
}

TEST_F(CastVariantTest, LongStringPayloadExceedsDeclaredLength)
{
  // When more bytes are present than the declared length, decode_string should read exactly the
  // declared number of bytes and ignore the trailing ones.
  auto stream    = cudf::test::get_default_stream();
  auto const hdr = make_variant_primitive(variant_primitive_type::LONG_STRING);
  // Declared length = 3 ("abc"), followed by 5 extra bytes that must be ignored.
  std::vector<uint8_t> const val{
    hdr, 0x03, 0x00, 0x00, 0x00, 'a', 'b', 'c', 'x', 'x', 'x', 'x', 'x'};
  cudf::test::lists_column_wrapper<uint8_t> values(val.begin(), val.end());
  auto got = cudf::io::parquet::experimental::cast_variant(
    values, cudf::data_type{cudf::type_id::STRING}, std::nullopt, stream);
  cudf::test::strings_column_wrapper expected({"abc"});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
}

TEST_F(CastVariantTest, SlicedStrings)
{
  // Short and long strings of varied lengths, Variant nulls and non-strings, so that each row's
  // characters are copied from its own offset in a window that starts mid-column
  auto const stream = cudf::test::get_default_stream();
  std::vector<std::vector<uint8_t>> vals;
  for (int i = 0; i < 516; ++i) {
    auto const str = std::string(i % 70, static_cast<char>('a' + i % 26));
    if (i % 4 == 0) { vals.push_back(enc_short_string(str.substr(0, 63))); }
    if (i % 4 == 1) { vals.push_back(enc_long_string(str)); }
    if (i % 4 == 2) { vals.push_back(enc_null()); }
    if (i % 4 == 3) { vals.push_back(enc_int32(i)); }
  }
  auto const col = wrap_multi_row_variant(
    std::vector<std::vector<uint8_t>>(vals.size(), build_metadata({})), vals);
  auto const values = cudf::structs_column_view{col}.get_sliced_child(1, stream);
  auto const cast   = [&](cudf::column_view const& v) {
    return expns::cast_variant(v, cudf::data_type{cudf::type_id::STRING}, std::nullopt, stream);
  };
  auto const got      = cast(cudf::slice(values, {3, 515}).front());
  auto const expected = cast(values);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, cudf::slice(*expected, {3, 515}).front());
}

struct InvalidInputShapeTest : public cudf::test::BaseFixture {};

namespace {

// A well-formed VARIANT child: a single-row list<uint8> holding `bytes`.
inline std::unique_ptr<cudf::column> list_u8(std::vector<uint8_t> const& bytes)
{
  return cudf::test::lists_column_wrapper<uint8_t>(bytes.begin(), bytes.end()).release();
}

// A single-row list<int32> (wrong element type for a VARIANT child).
inline std::unique_ptr<cudf::column> list_i32(std::vector<int32_t> const& values)
{
  return cudf::test::lists_column_wrapper<int32_t>(values.begin(), values.end()).release();
}

// A single-row fixed-width int32 column (a non-list child).
inline std::unique_ptr<cudf::column> scalar_i32()
{
  return cudf::test::fixed_width_column_wrapper<int32_t>{42}.release();
}

// A single-row STRUCT column adopting `children`.
inline std::unique_ptr<cudf::column> struct_of(std::vector<std::unique_ptr<cudf::column>> children)
{
  return cudf::make_structs_column(
    1, std::move(children), 0, cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
}

inline std::vector<std::unique_ptr<cudf::column>> two_children(std::unique_ptr<cudf::column> a,
                                                               std::unique_ptr<cudf::column> b)
{
  std::vector<std::unique_ptr<cudf::column>> v;
  v.push_back(std::move(a));
  v.push_back(std::move(b));
  return v;
}

// A malformed-shape case: a human-readable label plus the offending column.
struct broken_shape {
  std::string label;
  std::unique_ptr<cudf::column> column;
};

}  // namespace

TEST_F(InvalidInputShapeTest, GetVariantFieldRejectsMalformedInput)
{
  // A VARIANT column must be a STRUCT whose first two children are each a list<uint8>. Enumerate
  // the distinct ways that column-shape contract can be broken; get_variant_field must reject every
  // one with std::invalid_argument.
  auto stream = cudf::test::get_default_stream();

  std::vector<broken_shape> cases;
  cases.push_back({"input column is not a struct", scalar_i32()});
  {
    std::vector<std::unique_ptr<cudf::column>> one;
    one.push_back(list_u8({0x01, 0x00, 0x00}));
    cases.push_back({"struct has fewer than two children", struct_of(std::move(one))});
  }
  cases.push_back({"metadata child has wrong column type (not a list)",
                   struct_of(two_children(scalar_i32(), list_u8({0x00})))});
  cases.push_back({"metadata child has wrong list element type (not uint8)",
                   struct_of(two_children(list_i32({1, 2, 3}), list_u8({0x00})))});
  cases.push_back({"value child has wrong column type (not a list)",
                   struct_of(two_children(list_u8({0x01, 0x00, 0x00}), scalar_i32()))});
  cases.push_back({"value child has wrong list element type (not uint8)",
                   struct_of(two_children(list_u8({0x01, 0x00, 0x00}), list_i32({1, 2, 3})))});

  for (auto const& c : cases) {
    SCOPED_TRACE(c.label);
    EXPECT_THROW(static_cast<void>(cudf::io::parquet::experimental::get_variant_field(
                   c.column->view(), "x", std::nullopt, stream)),
                 std::invalid_argument);
  }
}

TEST_F(InvalidInputShapeTest, CastVariantRejectsMalformedInput)
{
  // cast_variant requires a list<uint8> input; every other shape must be rejected with
  // std::invalid_argument.
  auto stream = cudf::test::get_default_stream();

  std::vector<broken_shape> cases;
  cases.push_back({"input is not a list", scalar_i32()});
  cases.push_back({"input list has wrong element type (not uint8)", list_i32({1, 2, 3})});

  for (auto const& c : cases) {
    SCOPED_TRACE(c.label);
    EXPECT_THROW(static_cast<void>(cudf::io::parquet::experimental::cast_variant(
                   c.column->view(), cudf::data_type{cudf::type_id::INT32}, std::nullopt, stream)),
                 std::invalid_argument);
  }
}

TEST_F(InvalidInputShapeTest, CastVariantRejectsNullableStatus)
{
  // cast_variant must reject a nullable status column (SQL-null rows must be represented
  // by the row_null enum value, not by null bits).
  auto stream = cudf::test::get_default_stream();
  // One-row valid values column.
  auto values =
    list_u8({make_variant_primitive(variant_primitive_type::INT32), 0x01, 0x00, 0x00, 0x00});
  // Status with a null entry (row 0 is null) — must be rejected.
  // Use uint8_t{0} (== op_status::SUCCESS) directly; ST_SUCCESS is not in scope here.
  std::vector<uint8_t> const sv{uint8_t{0}};
  std::vector<bool> const sv_valid{false};
  cudf::test::fixed_width_column_wrapper<uint8_t> nullable_status(
    sv.begin(), sv.end(), sv_valid.begin());
  auto status_col = nullable_status.release();
  EXPECT_THROW(
    static_cast<void>(cudf::io::parquet::experimental::cast_variant(
      values->view(), cudf::data_type{cudf::type_id::INT32}, status_col->mutable_view(), stream)),
    std::invalid_argument);
}

TEST_F(InvalidInputShapeTest, CastVariantRejectsInvalidStatusOnEmptyValues)
{
  // Regression: status validation must fire even when values is empty (zero rows). Prior to the
  // fix, the empty-values fast path returned before the validation block, so a nullable,
  // non-UINT8, or row-count-mismatched status column was silently accepted.
  auto stream = cudf::test::get_default_stream();
  // Build a zero-row list<uint8> values column.
  auto const empty_values =
    cudf::empty_like(cudf::structs_column_view{make_xyz_three_row_variant()}.child(1));

  // Case 1: nullable status (one row, but values has zero rows — catch nullable first).
  {
    std::vector<uint8_t> const sv{uint8_t{0}};
    std::vector<bool> const sv_valid{false};
    cudf::test::fixed_width_column_wrapper<uint8_t> nullable_status(
      sv.begin(), sv.end(), sv_valid.begin());
    auto status_col = nullable_status.release();
    EXPECT_THROW(
      static_cast<void>(cudf::io::parquet::experimental::cast_variant(
        *empty_values, cudf::data_type{cudf::type_id::INT32}, status_col->mutable_view(), stream)),
      std::invalid_argument)
      << "nullable status must be rejected even when values is empty";
  }

  // Case 2: non-UINT8 status (zero-row INT32 column, non-nullable).
  {
    cudf::test::fixed_width_column_wrapper<int32_t> wrong_type_status{};
    auto status_col = wrong_type_status.release();
    EXPECT_THROW(
      static_cast<void>(cudf::io::parquet::experimental::cast_variant(
        *empty_values, cudf::data_type{cudf::type_id::INT32}, status_col->mutable_view(), stream)),
      std::invalid_argument)
      << "non-UINT8 status must be rejected even when values is empty";
  }

  // Case 3: row-count mismatch (one-row status vs zero-row values).
  {
    cudf::test::fixed_width_column_wrapper<uint8_t> mismatched_status({uint8_t{0}});
    auto status_col = mismatched_status.release();
    EXPECT_THROW(
      static_cast<void>(cudf::io::parquet::experimental::cast_variant(
        *empty_values, cudf::data_type{cudf::type_id::INT32}, status_col->mutable_view(), stream)),
      std::invalid_argument)
      << "row-count-mismatched status must be rejected even when values is empty";
  }
}

TEST_F(InvalidInputShapeTest, GetVariantTypeIdRejectsMalformedInput)
{
  // get_variant_type_id requires a list<uint8> input; every other shape must be rejected with
  // std::invalid_argument.
  auto stream = cudf::test::get_default_stream();

  std::vector<broken_shape> cases;
  cases.push_back({"input is not a list", scalar_i32()});
  cases.push_back({"input list has wrong element type (not uint8)", list_i32({1, 2, 3})});

  for (auto const& c : cases) {
    SCOPED_TRACE(c.label);
    EXPECT_THROW(static_cast<void>(
                   cudf::io::parquet::experimental::get_variant_type_id(c.column->view(), stream)),
                 std::invalid_argument);
  }
}

namespace {

/**
 * @brief Helper: run get_variant_type_id on the value child of an apache fixture.
 */
template <std::size_t M, std::size_t V>
[[nodiscard]] std::unique_ptr<cudf::column> apache_type_id(avf::fixture<M, V> const& fixture)
{
  auto const stream = cudf::test::get_default_stream();
  auto col          = make_apache_variant(fixture);
  auto const value  = cudf::structs_column_view{col}.get_sliced_child(1, stream);
  return cudf::io::parquet::experimental::get_variant_type_id(value, stream);
}

/**
 * @brief Build a list<uint8> column from blobs with per-row validity. Rows where valid[i] is false
 * are null at the list level (not an encoded Variant null — those are valid rows with a NULLVAL
 * blob).
 */
[[nodiscard]] std::unique_ptr<cudf::column> make_nullable_list_u8(
  cudf::host_span<std::vector<uint8_t> const> blobs, cudf::host_span<uint8_t const> valid)
{
  auto const num_rows = static_cast<cudf::size_type>(blobs.size());
  std::vector<int32_t> offsets(num_rows + 1, 0);
  std::vector<uint8_t> flat;
  for (cudf::size_type i = 0; i < num_rows; ++i) {
    flat.insert(flat.end(), blobs[i].begin(), blobs[i].end());
    offsets[i + 1] = static_cast<int32_t>(flat.size());
  }
  auto off_col =
    cudf::test::fixed_width_column_wrapper<int32_t>(offsets.begin(), offsets.end()).release();
  auto dat_col =
    cudf::test::fixed_width_column_wrapper<uint8_t>(flat.begin(), flat.end()).release();
  auto [d_mask, null_count] = cudf::test::detail::make_null_mask(valid.begin(), valid.end());
  return cudf::make_lists_column(
    num_rows, std::move(off_col), std::move(dat_col), null_count, std::move(d_mask));
}

}  // namespace

struct GetVariantTypeIdTest : public cudf::test::BaseFixture {};

using LT = cudf::io::parquet::experimental::variant_logical_type;

// Apache fixtures: one test per logical-type category.

TEST_F(GetVariantTypeIdTest, NullValue)
{
  auto got = apache_type_id(avf::primitive_null);
  cudf::test::fixed_width_column_wrapper<uint8_t> expected{static_cast<uint8_t>(LT::NULL_VALUE)};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
}

TEST_F(GetVariantTypeIdTest, Boolean)
{
  cudf::test::fixed_width_column_wrapper<uint8_t> const expected{static_cast<uint8_t>(LT::BOOLEAN)};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*apache_type_id(avf::primitive_boolean_true), expected);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*apache_type_id(avf::primitive_boolean_false), expected);
}

TEST_F(GetVariantTypeIdTest, LongValueAllIntWidths)
{
  // INT8, INT16, INT32, INT64 all map to long_value regardless of physical width.
  cudf::test::fixed_width_column_wrapper<uint8_t> const expected{
    static_cast<uint8_t>(LT::LONG_VALUE)};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*apache_type_id(avf::primitive_int8), expected);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*apache_type_id(avf::primitive_int16), expected);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*apache_type_id(avf::primitive_int32), expected);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*apache_type_id(avf::primitive_int64), expected);
}

TEST_F(GetVariantTypeIdTest, StringBothEncodings)
{
  // SHORT_STRING and primitive LONG_STRING both map to string.
  cudf::test::fixed_width_column_wrapper<uint8_t> const expected{static_cast<uint8_t>(LT::STRING)};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*apache_type_id(avf::short_string), expected);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*apache_type_id(avf::primitive_string), expected);
}

TEST_F(GetVariantTypeIdTest, FloatTypes)
{
  {
    auto got = apache_type_id(avf::primitive_float);
    cudf::test::fixed_width_column_wrapper<uint8_t> expected{static_cast<uint8_t>(LT::FLOAT_VALUE)};
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
  }
  {
    auto got = apache_type_id(avf::primitive_double);
    cudf::test::fixed_width_column_wrapper<uint8_t> expected{
      static_cast<uint8_t>(LT::DOUBLE_VALUE)};
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
  }
}

TEST_F(GetVariantTypeIdTest, Decimal)
{
  cudf::test::fixed_width_column_wrapper<uint8_t> const expected{static_cast<uint8_t>(LT::DECIMAL)};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*apache_type_id(avf::primitive_decimal4), expected);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*apache_type_id(avf::primitive_decimal8), expected);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*apache_type_id(avf::primitive_decimal16), expected);
}

TEST_F(GetVariantTypeIdTest, Date)
{
  auto got = apache_type_id(avf::primitive_date);
  cudf::test::fixed_width_column_wrapper<uint8_t> expected{static_cast<uint8_t>(LT::DATE)};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
}

TEST_F(GetVariantTypeIdTest, TimestampBothNanos)
{
  // TIMESTAMP_MICROS and TIMESTAMP_NANOS both map to timestamp.
  cudf::test::fixed_width_column_wrapper<uint8_t> const expected{
    static_cast<uint8_t>(LT::TIMESTAMP)};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*apache_type_id(avf::primitive_timestamp), expected);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*apache_type_id(avf::primitive_timestamp_nanos), expected);
}

TEST_F(GetVariantTypeIdTest, TimestampNtzBothNanos)
{
  // TIMESTAMP_NTZ_MICROS and TIMESTAMP_NTZ_NANOS both map to timestamp_ntz.
  cudf::test::fixed_width_column_wrapper<uint8_t> const expected{
    static_cast<uint8_t>(LT::TIMESTAMP_NTZ)};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*apache_type_id(avf::primitive_timestampntz), expected);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*apache_type_id(avf::primitive_timestampntz_nanos), expected);
}

TEST_F(GetVariantTypeIdTest, Binary)
{
  auto got = apache_type_id(avf::primitive_binary);
  cudf::test::fixed_width_column_wrapper<uint8_t> expected{static_cast<uint8_t>(LT::BINARY)};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
}

TEST_F(GetVariantTypeIdTest, Uuid)
{
  auto got = apache_type_id(avf::primitive_uuid);
  cudf::test::fixed_width_column_wrapper<uint8_t> expected{static_cast<uint8_t>(LT::UUID)};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
}

TEST_F(GetVariantTypeIdTest, TimeNtz)
{
  auto got = apache_type_id(avf::primitive_time);
  cudf::test::fixed_width_column_wrapper<uint8_t> expected{static_cast<uint8_t>(LT::TIME_NTZ)};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
}

TEST_F(GetVariantTypeIdTest, ObjectAndArray)
{
  {
    cudf::test::fixed_width_column_wrapper<uint8_t> const expected{
      static_cast<uint8_t>(LT::OBJECT)};
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*apache_type_id(avf::object_primitive), expected);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*apache_type_id(avf::object_nested), expected);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*apache_type_id(avf::object_empty), expected);
  }
  {
    cudf::test::fixed_width_column_wrapper<uint8_t> const expected{static_cast<uint8_t>(LT::ARRAY)};
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*apache_type_id(avf::array_primitive), expected);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*apache_type_id(avf::array_nested), expected);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*apache_type_id(avf::array_empty), expected);
  }
}

// Null and unknown-type behavior.

TEST_F(GetVariantTypeIdTest, UnknownPhysicalTypeProducesNull)
{
  // Primitive header byte 0xFC = (63 << 2) | 0: type_id 63 is not in the spec.
  auto const stream = cudf::test::get_default_stream();
  auto values =
    make_nullable_list_u8(std::vector<std::vector<uint8_t>>{{0xFC}}, std::vector<uint8_t>{1});
  auto got = cudf::io::parquet::experimental::get_variant_type_id(*values, stream);
  ASSERT_EQ(got->size(), 1);
  EXPECT_EQ(got->null_count(), 1);
}

TEST_F(GetVariantTypeIdTest, InputNullRowPropagates)
{
  // A null row in the input list<uint8> column propagates to the output.
  auto const stream = cudf::test::get_default_stream();
  auto values       = make_nullable_list_u8(
    std::vector<std::vector<uint8_t>>{enc_int32(1), enc_int32(2), enc_int32(3)},
    std::vector<uint8_t>{1, 0, 1});

  auto got = cudf::io::parquet::experimental::get_variant_type_id(*values, stream);

  std::initializer_list<uint8_t> expected_vals1{
    static_cast<uint8_t>(LT::LONG_VALUE), 0, static_cast<uint8_t>(LT::LONG_VALUE)};
  std::initializer_list<bool> validity1{true, false, true};
  cudf::test::fixed_width_column_wrapper<uint8_t> expected(expected_vals1, validity1);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
}

TEST_F(GetVariantTypeIdTest, EncodedNullIsNotInputNull)
{
  // An encoded Variant NULLVAL blob is a valid row whose type is null_value, not a null row.
  auto const stream = cudf::test::get_default_stream();
  auto val          = enc_null();
  cudf::test::lists_column_wrapper<uint8_t> values(val.begin(), val.end());
  auto got = cudf::io::parquet::experimental::get_variant_type_id(values, stream);

  ASSERT_EQ(got->size(), 1);
  EXPECT_EQ(got->null_count(), 0);
  cudf::test::fixed_width_column_wrapper<uint8_t> expected{static_cast<uint8_t>(LT::NULL_VALUE)};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
}

TEST_F(GetVariantTypeIdTest, EmptyValueBlobProducesNull)
{
  // An empty list row (zero bytes) has no header byte to decode → null.
  auto const stream = cudf::test::get_default_stream();
  auto values =
    make_nullable_list_u8(std::vector<std::vector<uint8_t>>{enc_int32(1), {}, enc_int32(3)},
                          std::vector<uint8_t>{1, 1, 1});

  auto got = cudf::io::parquet::experimental::get_variant_type_id(*values, stream);

  std::initializer_list<uint8_t> expected_vals2{
    static_cast<uint8_t>(LT::LONG_VALUE), 0, static_cast<uint8_t>(LT::LONG_VALUE)};
  std::initializer_list<bool> validity2{true, false, true};
  cudf::test::fixed_width_column_wrapper<uint8_t> expected(expected_vals2, validity2);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
}

// Multi-row and structural tests.

TEST_F(GetVariantTypeIdTest, MixedTypesColumn)
{
  auto const stream = cudf::test::get_default_stream();

  auto null_val = enc_null();
  auto bool_val = enc_bool(true);
  auto int_val  = enc_int64(999);
  auto str_val  = enc_short_string("hi");
  auto dbl_val  = enc_float64(3.14);

  cudf::test::lists_column_wrapper<uint8_t> values{
    {null_val.begin(), null_val.end()},
    {bool_val.begin(), bool_val.end()},
    {int_val.begin(), int_val.end()},
    {str_val.begin(), str_val.end()},
    {dbl_val.begin(), dbl_val.end()},
  };
  auto got = cudf::io::parquet::experimental::get_variant_type_id(values, stream);

  cudf::test::fixed_width_column_wrapper<uint8_t> expected{
    static_cast<uint8_t>(LT::NULL_VALUE),
    static_cast<uint8_t>(LT::BOOLEAN),
    static_cast<uint8_t>(LT::LONG_VALUE),
    static_cast<uint8_t>(LT::STRING),
    static_cast<uint8_t>(LT::DOUBLE_VALUE),
  };
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
}

TEST_F(GetVariantTypeIdTest, AllNullInputColumn)
{
  // All rows are null at the list level → all output rows are null.
  auto const stream = cudf::test::get_default_stream();
  auto values       = make_nullable_list_u8(
    std::vector<std::vector<uint8_t>>{enc_int32(1), enc_int32(2), enc_int32(3)},
    std::vector<uint8_t>{0, 0, 0});

  auto got = cudf::io::parquet::experimental::get_variant_type_id(*values, stream);

  ASSERT_EQ(got->size(), 3);
  EXPECT_EQ(got->null_count(), 3);
}

TEST_F(GetVariantTypeIdTest, EmptyInput)
{
  auto const stream = cudf::test::get_default_stream();
  auto const values =
    cudf::empty_like(cudf::structs_column_view{make_xyz_three_row_variant()}.child(1));

  auto got = cudf::io::parquet::experimental::get_variant_type_id(*values, stream);
  EXPECT_EQ(got->type().id(), cudf::type_id::UINT8);
  EXPECT_EQ(got->size(), 0);
  EXPECT_EQ(got->null_count(), 0);
}

TEST_F(GetVariantTypeIdTest, SlicedValuesColumn)
{
  // Verify that a sliced input produces correct results for the slice only.
  auto const stream      = cudf::test::get_default_stream();
  auto col               = make_xyz_three_row_variant();
  auto const value_child = cudf::structs_column_view{col}.get_sliced_child(1, stream);

  // The xyz variant has object rows; slicing [1,3) gives 2 object rows.
  auto const sliced_values = cudf::slice(value_child, {1, 3}).front();
  auto got = cudf::io::parquet::experimental::get_variant_type_id(sliced_values, stream);

  cudf::test::fixed_width_column_wrapper<uint8_t> expected{static_cast<uint8_t>(LT::OBJECT),
                                                           static_cast<uint8_t>(LT::OBJECT)};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
}

TEST_F(GetVariantTypeIdTest, MultiWordNullMask)
{
  // 600 rows cycling through recognized types, with invalid rows scattered across null-mask word
  // boundaries (32-bit words: the 31/32 and 63/64 boundaries) and within the trailing partial
  // word (rows 576..599), mixing list-level nulls with valid rows that carry an unrecognized
  // primitive header (0xFC).
  auto const stream = cudf::test::get_default_stream();

  struct row_spec {
    std::vector<uint8_t> blob;
    uint8_t expected_id;
  };

  std::vector<row_spec> const types{
    {enc_null(), static_cast<uint8_t>(LT::NULL_VALUE)},
    {enc_bool(false), static_cast<uint8_t>(LT::BOOLEAN)},
    {enc_int8(1), static_cast<uint8_t>(LT::LONG_VALUE)},
    {enc_int16(2), static_cast<uint8_t>(LT::LONG_VALUE)},
    {enc_int32(3), static_cast<uint8_t>(LT::LONG_VALUE)},
    {enc_int64(4), static_cast<uint8_t>(LT::LONG_VALUE)},
    {enc_float64(5.0), static_cast<uint8_t>(LT::DOUBLE_VALUE)},
    {enc_short_string("x"), static_cast<uint8_t>(LT::STRING)},
    {enc_long_string(std::string(70, 'z')), static_cast<uint8_t>(LT::STRING)},
  };
  constexpr int num_rows = 600;

  // Rows null at the list level (not an encoded Variant null).
  std::array<int, 4> const list_null_rows{31, 63, 585, 599};
  // Rows with a valid list but an unrecognized primitive header, which also produce a null
  // output row.
  std::array<int, 3> const unknown_header_rows{32, 64, 590};

  std::vector<std::vector<uint8_t>> blobs(num_rows);
  std::vector<uint8_t> list_valid(num_rows, 1);
  std::vector<uint8_t> expected_ids(num_rows, 0);
  std::vector<bool> expected_valid(num_rows, true);

  for (int i = 0; i < num_rows; ++i) {
    auto const& spec = types[i % types.size()];
    blobs[i]         = spec.blob;
    expected_ids[i]  = spec.expected_id;

    if (std::find(unknown_header_rows.begin(), unknown_header_rows.end(), i) !=
        unknown_header_rows.end()) {
      blobs[i]          = {0xFC};
      expected_ids[i]   = 0;
      expected_valid[i] = false;
    } else if (std::find(list_null_rows.begin(), list_null_rows.end(), i) != list_null_rows.end()) {
      list_valid[i]     = 0;
      expected_ids[i]   = 0;
      expected_valid[i] = false;
    }
  }

  auto values = make_nullable_list_u8(blobs, list_valid);
  auto got    = cudf::io::parquet::experimental::get_variant_type_id(*values, stream);

  cudf::test::fixed_width_column_wrapper<uint8_t> expected(
    expected_ids.begin(), expected_ids.end(), expected_valid.begin());
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
  EXPECT_EQ(got->null_count(),
            static_cast<cudf::size_type>(list_null_rows.size() + unknown_header_rows.size()));
}

struct GetVariantFieldStatusTest : public cudf::test::BaseFixture {};

TEST_F(GetVariantFieldStatusTest, SqlNullInputProducesRowNullStatus)
{
  // SQL-null input row → null output + row_null status (status column is always non-nullable)
  cudf::test::lists_column_wrapper<uint8_t> meta{{0x01, 0x01, 0x00, 0x01, 'x'}};
  cudf::test::lists_column_wrapper<uint8_t> val{{0x14, 0x07, 0x00, 0x00, 0x00}};
  cudf::test::structs_column_wrapper col{{meta, val}, std::vector<bool>{false}};

  auto stream = cudf::test::get_default_stream();
  auto status = make_status_buffer(cudf::column_view{col}.size());
  auto got    = cudf::io::parquet::experimental::get_variant_field(
    col, "x", status->mutable_view(), stream, cmr());

  ASSERT_EQ(status->null_count(), 0);
  expect_status_values(*status, {ST_ROW_NULL});
  ASSERT_EQ(got->null_count(), 1);
}

TEST_F(GetVariantFieldStatusTest, SuccessStatus)
{
  // Successful extraction → success status
  auto col    = make_xyz_three_row_variant();
  auto stream = cudf::test::get_default_stream();

  auto status = make_status_buffer(cudf::column_view{col}.size());
  auto got    = cudf::io::parquet::experimental::get_variant_field(
    col, "x", status->mutable_view(), stream, cmr());

  // Row 0: x=INT32(7) → success; Row 1: x=INT32(42) → success; Row 2: no x → missing_path
  expect_status_values(*status, {ST_SUCCESS, ST_SUCCESS, ST_MISSING});
  // Output rows 0,1 valid; row 2 null
  EXPECT_EQ(got->null_count(), 1);
}

TEST_F(GetVariantFieldStatusTest, MissingKeyProducesMissingPathStatus)
{
  // Missing key → missing_path status
  auto col    = make_apache_variant(avf::object_primitive);
  auto stream = cudf::test::get_default_stream();

  auto status = make_status_buffer(cudf::column_view{col}.size());
  auto got    = cudf::io::parquet::experimental::get_variant_field(
    col, "no_such_field", status->mutable_view(), stream, cmr());

  expect_status_values(*status, {ST_MISSING});
  EXPECT_EQ(got->null_count(), 1);
}

TEST_F(GetVariantFieldStatusTest, VariantNullPreservedWithStatus)
{
  // VARIANT null terminal value → variant_null status, preserved bytes (non-null output)
  // Build a single-row VARIANT: object {null_field: VARIANT_NULL}
  // metadata: {null_field}, value: object wrapping NULLVAL primitive
  auto const m = build_metadata({"null_field"});
  auto const v = build_single_field_object(/*fid=*/0, enc_null());
  auto col     = wrap_single_variant(m, v);
  auto stream  = cudf::test::get_default_stream();

  auto status = make_status_buffer(cudf::column_view{col}.size());
  auto got    = cudf::io::parquet::experimental::get_variant_field(
    col, "null_field", status->mutable_view(), stream, cmr());

  expect_status_values(*status, {ST_VNULL});
  // With status requested, the VARIANT null bytes are preserved (output is NOT SQL null)
  EXPECT_EQ(got->null_count(), 0);
  auto const null_bytes = enc_null();
  cudf::test::lists_column_wrapper<uint8_t> expected_bytes{{null_bytes.begin(), null_bytes.end()}};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected_bytes);
}

TEST_F(GetVariantFieldStatusTest, VariantNullReturnedAsBytesWithoutStatus)
{
  // Without status_out, VARIANT null is returned as bytes (non-null list row), same as with status.
  // Only cast_variant turns a VARIANT null blob into a SQL null.
  auto const m = build_metadata({"null_field"});
  auto const v = build_single_field_object(/*fid=*/0, enc_null());
  auto col     = wrap_single_variant(m, v);
  auto stream  = cudf::test::get_default_stream();

  // No status_out: get_variant_field returns the VARIANT null bytes as a non-null list row.
  auto got =
    cudf::io::parquet::experimental::get_variant_field(col, "null_field", std::nullopt, stream);
  EXPECT_EQ(got->null_count(), 0);
  EXPECT_EQ(got->size(), 1);
  auto const null_bytes = enc_null();
  cudf::test::lists_column_wrapper<uint8_t> expected_bytes{{null_bytes.begin(), null_bytes.end()}};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected_bytes);
}

TEST_F(GetVariantFieldStatusTest, MalformedMetadataProducesMalformedStatus)
{
  // Malformed metadata → malformed_variant status
  std::vector<uint8_t> const bad_meta = {0x02};  // too short / version ≠ 1
  std::vector<uint8_t> const val      = {0x14, 0x07, 0x00, 0x00, 0x00};
  auto col                            = wrap_single_variant(bad_meta, val);
  auto stream                         = cudf::test::get_default_stream();

  auto status = make_status_buffer(cudf::column_view{col}.size());
  auto got    = cudf::io::parquet::experimental::get_variant_field(
    col, "x", status->mutable_view(), stream, cmr());

  expect_status_values(*status, {ST_MALFORMED});
  EXPECT_EQ(got->null_count(), 1);
}

TEST_F(GetVariantFieldStatusTest, VariantNullBeforeEndIsMissingPath)
{
  // VARIANT null before end of a nested path → missing_path
  // Object {a: VARIANT_NULL}; path "$.a.b" should be missing_path (null intermediate)
  auto const m = build_metadata({"a"});
  auto const v = build_single_field_object(/*fid=*/0, enc_null());
  auto col     = wrap_single_variant(m, v);
  auto stream  = cudf::test::get_default_stream();

  auto status = make_status_buffer(cudf::column_view{col}.size());
  auto got    = cudf::io::parquet::experimental::get_variant_field(
    col, "$.a.b", status->mutable_view(), stream, cmr());

  expect_status_values(*status, {ST_MISSING});
  EXPECT_EQ(got->null_count(), 1);
}

TEST_F(GetVariantFieldStatusTest, MixedRows)
{
  // Mixed rows: success / variant_null / malformed / SQL null
  auto stream = cudf::test::get_default_stream();

  auto const dict = build_metadata({"x"});

  // Row 0: {x: INT32(5)}  → success
  auto const v0 = build_single_field_object(/*fid=*/0, enc_int32(5));
  // Row 1: {x: NULLVAL}   → variant_null
  auto const v1 = build_single_field_object(/*fid=*/0, enc_null());
  // Row 2: object references field id 0, but the dictionary is empty → malformed_variant.
  // locate_object_field resolves field ids to names directly (no separate dictionary lookup for
  // "x" up front), so an out-of-range id is caught while parsing the object itself, rather than
  // short-circuiting to missing_path before the object is ever examined.
  auto const m2 = build_metadata({});
  auto const v2 = build_single_field_object(/*fid=*/0, enc_int32(0));  // fid 0 but dict empty
  // Row 3: SQL null        → row_null status (status column is always non-nullable)
  auto const v3 = enc_int32(0);

  cudf::test::lists_column_wrapper<uint8_t> meta{{dict.begin(), dict.end()},
                                                 {dict.begin(), dict.end()},
                                                 {m2.begin(), m2.end()},
                                                 {dict.begin(), dict.end()}};
  cudf::test::lists_column_wrapper<uint8_t> val{
    {v0.begin(), v0.end()}, {v1.begin(), v1.end()}, {v2.begin(), v2.end()}, {v3.begin(), v3.end()}};
  // Row 3 is SQL null
  cudf::test::structs_column_wrapper col{{meta, val}, std::vector<bool>{true, true, true, false}};

  auto status = make_status_buffer(cudf::column_view{col}.size());
  auto got    = cudf::io::parquet::experimental::get_variant_field(
    col, "x", status->mutable_view(), stream, cmr());

  ASSERT_EQ(status->null_count(), 0);
  expect_status_values(*status, {ST_SUCCESS, ST_VNULL, ST_MALFORMED, ST_ROW_NULL});

  // Row 0: valid (INT32 bytes), Row 1: valid (VARIANT null bytes preserved), Row 2+3: null
  EXPECT_EQ(got->null_count(), 2);
}

TEST_F(GetVariantFieldStatusTest, EmptyInput)
{
  // Empty input → empty status column
  auto const stream  = cudf::test::get_default_stream();
  auto const variant = cudf::empty_like(make_xyz_three_row_variant());

  auto status = make_status_buffer(variant->size());
  auto got    = cudf::io::parquet::experimental::get_variant_field(
    *variant, "x", status->mutable_view(), stream, cmr());

  EXPECT_EQ(status->size(), 0);
  EXPECT_EQ(got->size(), 0);
}

struct CastVariantStatusTest : public cudf::test::BaseFixture {};

namespace {

inline cudf::test::lists_column_wrapper<uint8_t> make_value_col(std::vector<uint8_t> const& bytes)
{
  return cudf::test::lists_column_wrapper<uint8_t>(bytes.begin(), bytes.end());
}

}  // namespace

TEST_F(CastVariantStatusTest, SuccessProducesSuccessStatus)
{
  // Success → success status
  auto stream = cudf::test::get_default_stream();
  auto values = make_value_col(enc_int32(42));
  auto status = make_status_buffer(cudf::column_view{values}.size());
  auto got    = cudf::io::parquet::experimental::cast_variant(
    values, cudf::data_type{cudf::type_id::INT32}, status->mutable_view(), stream, cmr());

  expect_status_values(*status, {ST_SUCCESS});
  cudf::test::fixed_width_column_wrapper<int32_t> expected{42};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
}

TEST_F(CastVariantStatusTest, VariantNullProducesVariantNullStatus)
{
  // VARIANT null → variant_null status
  auto stream = cudf::test::get_default_stream();
  auto values = make_value_col(enc_null());
  auto status = make_status_buffer(cudf::column_view{values}.size());
  auto got    = cudf::io::parquet::experimental::cast_variant(
    values, cudf::data_type{cudf::type_id::INT32}, status->mutable_view(), stream, cmr());

  expect_status_values(*status, {ST_VNULL});
  EXPECT_EQ(got->null_count(), 1);
}

TEST_F(CastVariantStatusTest, TypeMismatchStatus)
{
  // Type mismatch → type_mismatch status
  auto stream = cudf::test::get_default_stream();
  auto values = make_value_col(enc_float64(5.0));  // FLOAT64 cast to INT32 target → mismatch
  auto status = make_status_buffer(cudf::column_view{values}.size());
  auto got    = cudf::io::parquet::experimental::cast_variant(
    values, cudf::data_type{cudf::type_id::INT32}, status->mutable_view(), stream, cmr());

  expect_status_values(*status, {ST_MISMATCH});
  EXPECT_EQ(got->null_count(), 1);
}

TEST_F(CastVariantStatusTest, SqlNullInputProducesRowNullStatus)
{
  // SQL-null input (null list row) → row_null status (status column is always non-nullable)
  auto stream = cudf::test::get_default_stream();

  // Build the values list<uint8> column directly (two rows), then mask row 1 null.
  auto b0 = enc_int32(42);
  auto b1 = enc_int32(0);
  // offsets: 0, b0.size(), b0.size()+b1.size()
  std::vector<int32_t> offsets{
    0, static_cast<int32_t>(b0.size()), static_cast<int32_t>(b0.size() + b1.size())};
  std::vector<uint8_t> flat;
  flat.insert(flat.end(), b0.begin(), b0.end());
  flat.insert(flat.end(), b1.begin(), b1.end());
  auto offs_col =
    cudf::test::fixed_width_column_wrapper<int32_t>(offsets.begin(), offsets.end()).release();
  auto data_col =
    cudf::test::fixed_width_column_wrapper<uint8_t>(flat.begin(), flat.end()).release();
  auto values_col =
    cudf::make_lists_column(2,
                            std::move(offs_col),
                            std::move(data_col),
                            0,
                            cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
  // Mask row 1 SQL null
  auto null_mask = cudf::create_null_mask(2, cudf::mask_state::ALL_VALID, stream, cmr());
  cudf::set_null_mask(null_mask.data(), 1, 2, false);
  stream.sync();
  values_col->set_null_mask(std::move(null_mask), 1);

  auto status = make_status_buffer(values_col->size());
  auto got    = cudf::io::parquet::experimental::cast_variant(values_col->view(),
                                                           cudf::data_type{cudf::type_id::INT32},
                                                           status->mutable_view(),
                                                           stream,
                                                           cmr());

  // Row 0: success; row 1: row_null (status column is always non-nullable)
  ASSERT_EQ(status->null_count(), 0);
  expect_status_values(*status, {ST_SUCCESS, ST_ROW_NULL});
  EXPECT_EQ(got->null_count(), 1);
}

TEST_F(CastVariantStatusTest, IncomingStatusPropagation)
{
  // Incoming status propagation: non-success upstream → propagated status. `status` is an in-out
  // parameter, so the incoming values (as if from a prior get_variant_field call) are seeded into
  // the same buffer that receives the final per-row status.
  auto stream = cudf::test::get_default_stream();

  // 3 rows: success, missing_path, variant_null (from a prior get_variant_field)
  // The values column: row 0 = INT32(7), rows 1+2 = anything (won't be decoded for non-success)
  std::vector<std::vector<uint8_t>> const val_rows{enc_int32(7), enc_int32(0), enc_null()};
  auto col =
    wrap_multi_row_variant(std::vector<std::vector<uint8_t>>(3, build_metadata({})), val_rows);
  auto const values = cudf::structs_column_view{col}.get_sliced_child(1, stream);

  // Seed the in-out status buffer with the incoming values: {success, missing_path, variant_null}
  cudf::test::fixed_width_column_wrapper<uint8_t> status_w({ST_SUCCESS, ST_MISSING, ST_VNULL});
  auto status = status_w.release();

  auto got = cudf::io::parquet::experimental::cast_variant(
    values, cudf::data_type{cudf::type_id::INT32}, status->mutable_view(), stream, cmr());

  // Row 0: success (decoded), Row 1: missing_path (propagated), Row 2: variant_null (propagated)
  expect_status_values(*status, {ST_SUCCESS, ST_MISSING, ST_VNULL});
  cudf::test::fixed_width_column_wrapper<int32_t> expected({7, 0, 0}, {true, false, false});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
}

TEST_F(CastVariantStatusTest, IncomingRowNullStatusProducesRowNullStatus)
{
  // Incoming row_null status → null output and row_null status for that row.
  // The status column produced by get_variant_field is non-nullable; SQL-null rows carry row_null.
  auto stream = cudf::test::get_default_stream();

  std::vector<std::vector<uint8_t>> const val_rows{enc_int32(7), enc_int32(1)};
  auto col =
    wrap_multi_row_variant(std::vector<std::vector<uint8_t>>(2, build_metadata({})), val_rows);
  auto const values = cudf::structs_column_view{col}.get_sliced_child(1, stream);

  // Seed the in-out status buffer: row 0 = success, row 1 = row_null (as produced by
  // get_variant_field; the status column is always non-nullable).
  cudf::test::fixed_width_column_wrapper<uint8_t> status_w({ST_SUCCESS, ST_ROW_NULL});
  auto status = status_w.release();

  auto got = cudf::io::parquet::experimental::cast_variant(
    values, cudf::data_type{cudf::type_id::INT32}, status->mutable_view(), stream, cmr());

  ASSERT_EQ(status->null_count(), 0);
  expect_status_values(*status, {ST_SUCCESS, ST_ROW_NULL});

  cudf::test::fixed_width_column_wrapper<int32_t> expected({7, 0}, {true, false});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
}

TEST_F(CastVariantStatusTest, BoolStatusTracking)
{
  // Status for bool target
  auto stream = cudf::test::get_default_stream();

  // 3 rows: bool_true (success), null (variant_null), int32 (type_mismatch)
  std::vector<std::vector<uint8_t>> const val_rows{enc_bool(true), enc_null(), enc_int32(1)};
  auto col =
    wrap_multi_row_variant(std::vector<std::vector<uint8_t>>(3, build_metadata({})), val_rows);
  auto values = cudf::structs_column_view{col}.get_sliced_child(1, stream);

  auto status = make_status_buffer(values.size());
  auto got    = cudf::io::parquet::experimental::cast_variant(
    values, cudf::data_type{cudf::type_id::BOOL8}, status->mutable_view(), stream, cmr());

  expect_status_values(*status, {ST_SUCCESS, ST_VNULL, ST_MISMATCH});
  cudf::test::fixed_width_column_wrapper<bool> expected({true, false, false}, {true, false, false});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
}

TEST_F(CastVariantStatusTest, DecimalStatusTracking)
{
  // A decode, a variant null, a non-decimal primitive, an overflow, and the two malformed forms.
  constexpr auto expected_scale = numeric::scale_type{-2};
  auto stream                   = cudf::test::get_default_stream();

  auto truncated_payload = enc_decimal8(1234, 2);
  truncated_payload.pop_back();

  std::vector<std::vector<uint8_t>> const val_rows{
    enc_decimal4(1234, 2),           // success
    enc_null(),                      // variant_null
    enc_int32(1234),                 // type_mismatch (recognized non-decimal primitive)
    enc_decimal8(1234567890123, 2),  // overflow (does not fit an int32 representation)
    enc_decimal4(1234, 39),          // malformed (scale above the spec maximum)
    truncated_payload};              // malformed (unscaled payload shorter than the width implies)
  auto col =
    wrap_multi_row_variant(std::vector<std::vector<uint8_t>>(6, build_metadata({})), val_rows);
  auto values = cudf::structs_column_view{col}.get_sliced_child(1, stream);

  auto status = make_status_buffer(values.size());
  auto got    = cudf::io::parquet::experimental::cast_variant(
    values,
    cudf::data_type{cudf::type_id::DECIMAL32, expected_scale},
    status->mutable_view(),
    stream,
    cmr());

  expect_status_values(
    *status, {ST_SUCCESS, ST_VNULL, ST_MISMATCH, ST_OVERFLOW, ST_MALFORMED, ST_MALFORMED});
  cudf::test::fixed_point_column_wrapper<int32_t> expected{
    {1234, 0, 0, 0, 0, 0}, {true, false, false, false, false, false}, expected_scale};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
}

TEST_F(CastVariantStatusTest, IntegerStatusTracking)
{
  // A narrowing decode, a variant null, a non-integer primitive, an overflow, and the malformed
  // forms.
  auto stream = cudf::test::get_default_stream();

  auto truncated_payload = enc_int32(1234);
  truncated_payload.pop_back();

  std::vector<std::vector<uint8_t>> const val_rows{
    enc_int64(-100),       // success (fits an int8)
    enc_null(),            // variant_null
    enc_decimal4(100, 0),  // type_mismatch (recognized non-integer primitive)
    enc_int16(300),        // overflow (does not fit an int8)
    {},                    // malformed (empty blob)
    truncated_payload};    // malformed (payload shorter than the width implies)
  auto col =
    wrap_multi_row_variant(std::vector<std::vector<uint8_t>>(6, build_metadata({})), val_rows);
  auto values = cudf::structs_column_view{col}.get_sliced_child(1, stream);

  auto status = make_status_buffer(values.size());
  auto got    = cudf::io::parquet::experimental::cast_variant(
    values, cudf::data_type{cudf::type_id::INT8}, status->mutable_view(), stream, cmr());

  expect_status_values(
    *status, {ST_SUCCESS, ST_VNULL, ST_MISMATCH, ST_OVERFLOW, ST_MALFORMED, ST_MALFORMED});
  cudf::test::fixed_width_column_wrapper<int8_t> expected{
    {-100, 0, 0, 0, 0, 0}, {true, false, false, false, false, false}};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
}

TEST_F(CastVariantStatusTest, StringStatusTracking)
{
  // Status for string target: short_string, variant_null, type_mismatch, malformed long_string,
  // truncated short_string, and unrecognized primitive id.
  auto stream = cudf::test::get_default_stream();

  // A SHORT_STRING header that claims 5 bytes of content but provides none.
  std::vector<uint8_t> const truncated_short_string{make_variant_short_string_header(5)};

  // An unrecognized primitive type id (0x3F maps to the value_header field of a PRIMITIVE byte
  // and does not correspond to any defined primitive_type enum value).
  std::vector<uint8_t> const unknown_primitive_id{
    make_variant_header(variant_basic_type::PRIMITIVE, 0x3F)};

  std::vector<std::vector<uint8_t>> const val_rows{
    enc_short_string("hi"),  // success
    enc_null(),              // variant_null
    enc_int32(5),            // type_mismatch (recognized non-string primitive)
    // malformed long_string: header + declares 10 bytes but only 2 present
    {make_variant_primitive(cudf::io::parquet::experimental::variant_primitive_type::LONG_STRING),
     0x0A,
     0x00,
     0x00,
     0x00,
     'a',
     'b'},
    truncated_short_string,  // malformed: SHORT_STRING with truncated payload
    unknown_primitive_id,    // malformed: unrecognized primitive id
  };
  auto col =
    wrap_multi_row_variant(std::vector<std::vector<uint8_t>>(6, build_metadata({})), val_rows);
  auto values = cudf::structs_column_view{col}.get_sliced_child(1, stream);

  auto status = make_status_buffer(values.size());
  auto got    = cudf::io::parquet::experimental::cast_variant(
    values, cudf::data_type{cudf::type_id::STRING}, status->mutable_view(), stream, cmr());

  expect_status_values(
    *status, {ST_SUCCESS, ST_VNULL, ST_MISMATCH, ST_MALFORMED, ST_MALFORMED, ST_MALFORMED});
  EXPECT_EQ(got->null_count(), 5);  // all but row 0 are null
}

TEST_F(CastVariantStatusTest, EmptyInput)
{
  // Empty input → empty status column
  auto const stream = cudf::test::get_default_stream();
  auto const values =
    cudf::empty_like(cudf::structs_column_view{make_xyz_three_row_variant()}.child(1));
  auto status = make_status_buffer(values->size());
  auto got    = cudf::io::parquet::experimental::cast_variant(
    *values, cudf::data_type{cudf::type_id::INT32}, status->mutable_view(), stream, cmr());

  EXPECT_EQ(status->size(), 0);
  EXPECT_EQ(got->size(), 0);
}

struct ExtractVariantFieldStatusTest : public cudf::test::BaseFixture {};

TEST_F(ExtractVariantFieldStatusTest, SuccessStatus)
{
  // Success path: object {x: INT32(7)} extracted as INT32
  auto col    = make_xyz_three_row_variant();
  auto stream = cudf::test::get_default_stream();

  auto status = make_status_buffer(cudf::column_view{col}.size());
  auto got    = cudf::io::parquet::experimental::extract_variant_field(
    col, "x", cudf::data_type{cudf::type_id::INT32}, status->mutable_view(), stream, cmr());

  // Rows 0,1 have x as INT32 → success; row 2 has no x → missing_path
  expect_status_values(*status, {ST_SUCCESS, ST_SUCCESS, ST_MISSING});
  cudf::test::fixed_width_column_wrapper<int32_t> expected({7, 42, 0}, {true, true, false});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*got, expected);
}

TEST_F(ExtractVariantFieldStatusTest, SqlNullInputProducesRowNullStatus)
{
  // SQL null input → row_null status (status column is always non-nullable)
  cudf::test::lists_column_wrapper<uint8_t> meta{{0x01, 0x01, 0x00, 0x01, 'x'}};
  cudf::test::lists_column_wrapper<uint8_t> val{{0x14, 0x07, 0x00, 0x00, 0x00}};
  cudf::test::structs_column_wrapper col{{meta, val}, std::vector<bool>{false}};

  auto stream = cudf::test::get_default_stream();
  auto status = make_status_buffer(cudf::column_view{col}.size());
  auto got    = cudf::io::parquet::experimental::extract_variant_field(
    col, "x", cudf::data_type{cudf::type_id::INT32}, status->mutable_view(), stream, cmr());

  expect_status_values(*status, {ST_ROW_NULL});
  EXPECT_EQ(got->null_count(), 1);
}

TEST_F(ExtractVariantFieldStatusTest, VariantNullStatus)
{
  // VARIANT null → variant_null status (from extraction phase)
  auto const m = build_metadata({"f"});
  auto const v = build_single_field_object(/*fid=*/0, enc_null());
  auto col     = wrap_single_variant(m, v);
  auto stream  = cudf::test::get_default_stream();

  auto status = make_status_buffer(cudf::column_view{col}.size());
  auto got    = cudf::io::parquet::experimental::extract_variant_field(
    col, "f", cudf::data_type{cudf::type_id::INT32}, status->mutable_view(), stream, cmr());

  expect_status_values(*status, {ST_VNULL});
  EXPECT_EQ(got->null_count(), 1);
}

TEST_F(ExtractVariantFieldStatusTest, TypeMismatchStatus)
{
  // Type mismatch: field exists but is a string, requested as INT32
  auto const m = build_metadata({"s"});
  auto const v = build_single_field_object(/*fid=*/0, enc_short_string("hello"));
  auto col     = wrap_single_variant(m, v);
  auto stream  = cudf::test::get_default_stream();

  auto status = make_status_buffer(cudf::column_view{col}.size());
  auto got    = cudf::io::parquet::experimental::extract_variant_field(
    col, "s", cudf::data_type{cudf::type_id::INT32}, status->mutable_view(), stream, cmr());

  expect_status_values(*status, {ST_MISMATCH});
  EXPECT_EQ(got->null_count(), 1);
}

TEST_F(ExtractVariantFieldStatusTest, MissingNestedPathStatus)
{
  // Missing path for a multi-step path
  auto col    = make_apache_variant(avf::object_nested);
  auto stream = cudf::test::get_default_stream();

  auto status = make_status_buffer(cudf::column_view{col}.size());
  auto got =
    cudf::io::parquet::experimental::extract_variant_field(col,
                                                           "$.species.nope",
                                                           cudf::data_type{cudf::type_id::STRING},
                                                           status->mutable_view(),
                                                           stream,
                                                           cmr());

  expect_status_values(*status, {ST_MISSING});
  EXPECT_EQ(got->null_count(), 1);
}

// The batched status columns are checked against the single-path ones for every path of every case
// in expect_matches_looped_get; the cases here pin down the values that agreement rests on

struct GetVariantFieldsStatusTest : public cudf::test::BaseFixture {};

TEST_F(GetVariantFieldsStatusTest, FailedPrefixReasonReachesItsWholeSubtree)
{
  // "$.a" is a VARIANT null, so the paths below it are missing_path rather than the malformed
  // status that probing the empty value they inherit would give
  auto const m      = build_metadata({"a"});
  auto const v      = build_single_field_object(/*fid=*/0, enc_null());
  auto const col    = wrap_single_variant(m, v);
  auto const stream = cudf::test::get_default_stream();

  std::vector<std::string_view> const paths{"$.a", "$.a.b", "$.a.b.c", "$.a[0]"};
  status_buffers status{paths.size(), cudf::column_view{col}.size()};
  auto const got = expns::get_variant_fields(col, paths, status.views, stream, cmr());

  ASSERT_EQ(got->num_columns(), 4);
  expect_path_statuses(paths, status, {{ST_VNULL}, {ST_MISSING}, {ST_MISSING}, {ST_MISSING}});
}

TEST_F(GetVariantFieldsStatusTest, StatusColumnCountMismatchThrows)
{
  auto const col = make_xyz_three_row_variant();
  std::vector<std::string_view> const paths{"x", "y"};
  status_buffers too_few{1, cudf::column_view{col}.size()};
  EXPECT_THROW(static_cast<void>(expns::get_variant_fields(
                 col, paths, too_few.views, cudf::test::get_default_stream(), cmr())),
               std::invalid_argument);
}

struct ExtractVariantFieldsStatusTest : public cudf::test::BaseFixture {};

TEST_F(ExtractVariantFieldsStatusTest, CastStatusReachesBatchedOutput)
{
  auto const col    = make_xyz_three_row_variant();
  auto const stream = cudf::test::get_default_stream();

  // "y" as INT32 is a type mismatch where it resolves, so the cast's own status has to reach the
  // batched output too. "x" holds INT32 values, which an INT64 target accepts.
  std::vector<std::string_view> const paths{"x", "y", "nope"};
  std::vector<cudf::data_type> const types{cudf::data_type{cudf::type_id::INT64},
                                           cudf::data_type{cudf::type_id::INT32},
                                           cudf::data_type{cudf::type_id::STRING}};

  status_buffers status{paths.size(), cudf::column_view{col}.size()};
  auto const got = expns::extract_variant_fields(col, paths, types, status.views, stream, cmr());

  ASSERT_EQ(got->num_columns(), 3);
  expect_path_statuses(paths,
                       status,
                       {{ST_SUCCESS, ST_SUCCESS, ST_MISSING},
                        {ST_MISMATCH, ST_MISSING, ST_MISMATCH},
                        {ST_MISSING, ST_MISSING, ST_MISSING}});
}

TEST_F(ExtractVariantFieldsStatusTest, MatchesGetThenCastForEveryType)
{
  auto const stream    = cudf::test::get_default_stream();
  auto const enc_fixed = [](variant_primitive_type type, uint64_t bits, int width) {
    std::vector<uint8_t> out{make_variant_primitive(type)};
    append_le(out, bits, width);
    return out;
  };
  // Every kind of value a decode can meet, each one decoding into some of the types below
  std::vector<std::vector<uint8_t>> const leaves{
    enc_int8(-7),
    enc_int16(-300),
    enc_int32(70'000),
    enc_int64(int64_t{1} << 40),
    enc_fixed(variant_primitive_type::FLOAT32, std::bit_cast<uint32_t>(1.5f), 4),
    enc_float64(2.25),
    enc_fixed(variant_primitive_type::TIMESTAMP_MICROS, 123, 8),
    enc_fixed(variant_primitive_type::TIMESTAMP_NANOS, 789, 8),
    enc_bool(true),
    enc_bool(false),
    enc_decimal4(12'345, 2),
    enc_decimal8(-987'654'321, 3),
    enc_decimal16(static_cast<__int128_t>(1'000'000'000'000'000'000) * 1'000'000'000'000, 0),
    enc_short_string("hi"),
    enc_long_string("a longer string"),
    enc_null(),
    build_single_field_object(1, enc_int32(1)),
    {make_variant_primitive(variant_primitive_type::INT32), 0x01},
    {make_variant_primitive(variant_primitive_type::LONG_STRING), 0x05, 0x00, 0x00, 0x00, 'a'}};

  // `{k00: leaf}` rows, plus a row without k00 and an empty value, repeated so that the decode
  // spans many blocks and bitmask words. Every fifth row is null, which lands on each kind of row
  // in turn
  auto const meta = build_metadata(make_numeric_keys(2), /*sorted=*/true);
  std::vector<std::vector<uint8_t>> val_rows;
  for (int rep = 0; rep < 50; ++rep) {
    for (auto const& leaf : leaves) {
      val_rows.push_back(build_single_field_object(0, leaf));
    }
    val_rows.push_back(build_single_field_object(1, enc_int32(rep)));
    val_rows.emplace_back();
  }
  std::vector<bool> row_valid(val_rows.size());
  for (std::size_t i = 0; i < row_valid.size(); ++i) {
    row_valid[i] = i % 5 != 0;
  }
  auto const col = wrap_multi_row_variant(
    std::vector<std::vector<uint8_t>>(val_rows.size(), meta), val_rows, row_valid);
  auto const num_rows = cudf::column_view{col}.size();

  std::vector<cudf::data_type> const types{cudf::data_type{cudf::type_id::INT8},
                                           cudf::data_type{cudf::type_id::INT16},
                                           cudf::data_type{cudf::type_id::INT32},
                                           cudf::data_type{cudf::type_id::INT64},
                                           cudf::data_type{cudf::type_id::FLOAT32},
                                           cudf::data_type{cudf::type_id::FLOAT64},
                                           cudf::data_type{cudf::type_id::TIMESTAMP_MICROSECONDS},
                                           cudf::data_type{cudf::type_id::TIMESTAMP_NANOSECONDS},
                                           cudf::data_type{cudf::type_id::BOOL8},
                                           cudf::data_type{cudf::type_id::DECIMAL32, -2},
                                           cudf::data_type{cudf::type_id::DECIMAL64, -1},
                                           cudf::data_type{cudf::type_id::DECIMAL128, 0},
                                           cudf::data_type{cudf::type_id::STRING}};
  std::vector<std::string_view> const paths(types.size(), "k00");

  status_buffers status{paths.size(), num_rows};
  auto const got = expns::extract_variant_fields(col, paths, types, status.views, stream, cmr());
  auto const got_without_status =
    expns::extract_variant_fields(col, paths, types, {}, stream, cmr());
  ASSERT_EQ(got->num_columns(), static_cast<cudf::size_type>(types.size()));

  for (cudf::size_type i = 0; i < got->num_columns(); ++i) {
    SCOPED_TRACE("type: " + cudf::type_to_name(types[i]));
    auto const expected_status = make_status_buffer(num_rows);
    auto const value =
      expns::get_variant_field(col, "k00", expected_status->mutable_view(), stream, cmr());
    auto const expected =
      expns::cast_variant(value->view(), types[i], expected_status->mutable_view(), stream, cmr());
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(got->get_column(i), *expected);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(got_without_status->get_column(i), *expected);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(*status.columns[i], *expected_status);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(
      *expns::extract_variant_field(col, "k00", types[i], std::nullopt, stream, cmr()), *expected);
  }
}

CUDF_TEST_PROGRAM_MAIN()
