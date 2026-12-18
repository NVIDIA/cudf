/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "feather_test_utils.hpp"

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/cudf_gtest.hpp>
#include <cudf_test/default_stream.hpp>
#include <cudf_test/file_utilities.hpp>
#include <cudf_test/testing_main.hpp>

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/detail/utilities/buffer_factories.hpp>
#include <cudf/detail/utilities/vector_factories.hpp>
#include <cudf/io/datasource.hpp>
#include <cudf/io/feather.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/table/table.hpp>
#include <cudf/utilities/error.hpp>

#include <rmm/cuda_stream.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <future>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace ipc = cudf::io::arrow_ipc::flatbuf;
using cudf::io::feather_reader_options;
using cudf::io::read_feather;

struct FeatherReaderTest : cudf::test::BaseFixtureWithHarness {};

auto const temp_env = static_cast<cudf::test::TempDirTestEnvironment*>(
  ::testing::AddGlobalTestEnvironment(new cudf::test::TempDirTestEnvironment));

using cudf::test::feather::append_uint32;

std::vector<uint8_t> make_ipc_file(uint8_t validity               = 1,
                                   int64_t value_offset           = 8,
                                   std::string const& column_name = "values",
                                   bool nullable                  = true,
                                   size_t padding                 = 0)
{
  std::vector<uint8_t> body;
  body.push_back(validity);
  auto const validity_bytes = body.size();
  body.resize((body.size() + 7) & ~size_t{7}, 0);
  auto const data_start = body.size();
  append_uint32(body, 5);
  append_uint32(body, 11);
  body.resize(body.size() + padding);
  auto const value_bytes = body.size() - data_start;
  body.resize((body.size() + 7) & ~size_t{7}, 0);

  constexpr int64_t rows = 2;
  auto const schema      = [&](flatbuffers::FlatBufferBuilder& builder) {
    auto const type  = ipc::CreateInt(builder, 32, true);
    auto const field = ipc::CreateField(
      builder, builder.CreateString(column_name), nullable, ipc::Type_Int, type.Union());
    return ipc::CreateSchema(builder, ipc::Endianness_Little, builder.CreateVector(&field, 1));
  };
  cudf::test::feather::record_batch const batch{
    rows,
    {{rows, 1}},
    {{0, static_cast<int64_t>(validity_bytes)}, {value_offset, static_cast<int64_t>(value_bytes)}},
    std::move(body)};
  return cudf::test::feather::make_file(schema, {&batch, 1});
}

class test_source : public cudf::io::datasource {
 public:
  explicit test_source(cudf::host_span<uint8_t const> input)
    : _source{cudf::io::datasource::create(cudf::host_span<std::byte const>{
        reinterpret_cast<std::byte const*>(input.data()), input.size()})}
  {
  }

  [[nodiscard]] size_t size() const override { return _source->size(); }

  std::unique_ptr<buffer> host_read(size_t offset, size_t size) override
  {
    return _source->host_read(offset, size);
  }

  size_t host_read(size_t offset, size_t size, uint8_t* dst) override
  {
    return _source->host_read(offset, size, dst);
  }

 protected:
  std::unique_ptr<datasource> _source;
};

}  // namespace

TEST_F(FeatherReaderTest, ReadsHostSourceWithValidity)
{
  auto const input  = make_ipc_file();
  auto const result = read_feather(
    feather_reader_options::builder(cudf::io::source_info(cudf::host_span<uint8_t const>{input}))
      .columns({"values"})
      .build(),
    stream(),
    resources());
  EXPECT_EQ(result.metadata.schema_info.front().name, "values");
  EXPECT_EQ(result.metadata.num_rows_per_source, (std::vector<size_t>{2}));
  cudf::test::fixed_width_column_wrapper<int32_t> const expected{{5, 0}, {true, false}};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result.tbl->view().column(0));
}

TEST_F(FeatherReaderTest, ReadsFooterLargerThanSuffix)
{
  std::string const column_name(20'000, 'x');
  auto const input  = make_ipc_file(1, 8, column_name);
  auto const result = read_feather(
    feather_reader_options::builder(cudf::io::source_info(cudf::host_span<uint8_t const>{input}))
      .columns({column_name})
      .build(),
    stream(),
    resources());
  EXPECT_EQ(result.metadata.schema_info.front().name, column_name);
  cudf::test::fixed_width_column_wrapper<int32_t> const expected{{5, 0}, {true, false}};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result.tbl->view().column(0));
}

TEST_F(FeatherReaderTest, RejectsNullsInNonNullableField)
{
  auto const input = make_ipc_file(1, 8, "values", false);
  auto const options =
    feather_reader_options::builder(cudf::io::source_info(cudf::host_span<uint8_t const>{input}))
      .build();
  EXPECT_THAT([&] { read_feather(options, stream(), resources()); },
              ::testing::ThrowsMessage<cudf::logic_error>(
                ::testing::HasSubstr("Non-nullable Feather field contains nulls")));
}

TEST_F(FeatherReaderTest, ReadsOnlyRequiredBytesFromPaddedBuffer)
{
  class bounded_source final : public test_source {
   public:
    using test_source::host_read;
    using test_source::test_source;
    std::unique_ptr<buffer> host_read(size_t offset, size_t size) override
    {
      EXPECT_LT(size, 1U << 20);
      return _source->host_read(offset, size);
    }
  };

  auto const input = make_ipc_file(1, 8, "values", true, 1U << 20);
  bounded_source source{input};
  auto const options = feather_reader_options::builder(cudf::io::source_info(&source)).build();
  auto const result  = read_feather(options, stream(), resources());
  cudf::test::fixed_width_column_wrapper<int32_t> const expected{{5, 0}, {true, false}};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result.tbl->view().column(0));
}

TEST_F(FeatherReaderTest, ProjectsBooleanColumnsAcrossBatches)
{
  for (int const rows : {31, 32, 33, 63, 64, 65, 4095, 4096, 4097, 8193}) {
    SCOPED_TRACE(rows);
    auto const input = cudf::test::feather::make_boolean_file(rows);
    auto const device_input =
      cudf::detail::make_device_uvector(input, stream(), resources().get_temporary_mr());
    auto const source  = cudf::io::source_info(cudf::device_span<std::byte const>{
      reinterpret_cast<std::byte const*>(device_input.data()), device_input.size()});
    auto const options = feather_reader_options::builder(source).columns({"b", "a"}).build();
    auto const result  = read_feather(options, stream(), resources());
    ASSERT_EQ(result.metadata.schema_info.size(), 2);
    EXPECT_EQ(result.metadata.schema_info[0].name, "b");
    EXPECT_EQ(result.metadata.schema_info[1].name, "a");
    std::vector<int> a(rows), valid(rows), b(rows, 1);
    for (int i = 0; i < rows; ++i) {
      auto const local = i < 19 ? i : i - 19;
      a[i]             = local % 2 == 0;
      valid[i]         = local != 1;
    }
    cudf::test::fixed_width_column_wrapper<bool> const expected_a(
      a.begin(), a.end(), valid.begin());
    cudf::test::fixed_width_column_wrapper<bool> const expected_b(b.begin(), b.end());
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected_b, result.tbl->view().column(0));
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected_a, result.tbl->view().column(1));
  }
}

TEST_F(FeatherReaderTest, ProjectsColumnFromPyArrowFile)
{
  // Generated with PyArrow 20.0.0 independently of the reader's IPC definitions.
  // table = pa.table({"id": [1, 2, 3], "value": pa.array([17, None, -9], pa.int32()),
  //                   "flag": [True, False, True]})
  // feather.write_feather(table, path, compression="uncompressed", version=2)
  static constexpr uint8_t data[]{
    65,  82,  82,  79,  87,  49,  0,   0,   255, 255, 255, 255, 224, 0,   0,   0,   16,  0,   0,
    0,   0,   0,   10,  0,   12,  0,   6,   0,   5,   0,   8,   0,   10,  0,   0,   0,   0,   1,
    4,   0,   12,  0,   0,   0,   8,   0,   8,   0,   0,   0,   4,   0,   8,   0,   0,   0,   4,
    0,   0,   0,   3,   0,   0,   0,   120, 0,   0,   0,   52,  0,   0,   0,   4,   0,   0,   0,
    164, 255, 255, 255, 0,   0,   1,   6,   16,  0,   0,   0,   28,  0,   0,   0,   4,   0,   0,
    0,   0,   0,   0,   0,   4,   0,   0,   0,   102, 108, 97,  103, 0,   0,   0,   0,   4,   0,
    4,   0,   4,   0,   0,   0,   208, 255, 255, 255, 0,   0,   1,   2,   16,  0,   0,   0,   24,
    0,   0,   0,   4,   0,   0,   0,   0,   0,   0,   0,   5,   0,   0,   0,   118, 97,  108, 117,
    101, 0,   0,   0,   196, 255, 255, 255, 0,   0,   0,   1,   32,  0,   0,   0,   16,  0,   20,
    0,   8,   0,   6,   0,   7,   0,   12,  0,   0,   0,   16,  0,   16,  0,   0,   0,   0,   0,
    1,   2,   16,  0,   0,   0,   28,  0,   0,   0,   4,   0,   0,   0,   0,   0,   0,   0,   2,
    0,   0,   0,   105, 100, 0,   0,   8,   0,   12,  0,   8,   0,   7,   0,   8,   0,   0,   0,
    0,   0,   0,   1,   64,  0,   0,   0,   0,   0,   0,   0,   255, 255, 255, 255, 232, 0,   0,
    0,   20,  0,   0,   0,   0,   0,   0,   0,   12,  0,   22,  0,   6,   0,   5,   0,   8,   0,
    12,  0,   12,  0,   0,   0,   0,   3,   4,   0,   24,  0,   0,   0,   56,  0,   0,   0,   0,
    0,   0,   0,   0,   0,   10,  0,   24,  0,   12,  0,   4,   0,   8,   0,   10,  0,   0,   0,
    124, 0,   0,   0,   16,  0,   0,   0,   3,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
    0,   6,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
    0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   24,  0,   0,   0,   0,   0,   0,   0,   24,
    0,   0,   0,   0,   0,   0,   0,   1,   0,   0,   0,   0,   0,   0,   0,   32,  0,   0,   0,
    0,   0,   0,   0,   12,  0,   0,   0,   0,   0,   0,   0,   48,  0,   0,   0,   0,   0,   0,
    0,   0,   0,   0,   0,   0,   0,   0,   0,   48,  0,   0,   0,   0,   0,   0,   0,   1,   0,
    0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   3,   0,   0,   0,   3,   0,   0,   0,   0,
    0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   3,   0,   0,   0,   0,   0,   0,   0,
    1,   0,   0,   0,   0,   0,   0,   0,   3,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
    0,   0,   0,   0,   0,   1,   0,   0,   0,   0,   0,   0,   0,   2,   0,   0,   0,   0,   0,
    0,   0,   3,   0,   0,   0,   0,   0,   0,   0,   5,   0,   0,   0,   0,   0,   0,   0,   17,
    0,   0,   0,   0,   0,   0,   0,   247, 255, 255, 255, 0,   0,   0,   0,   5,   0,   0,   0,
    0,   0,   0,   0,   255, 255, 255, 255, 0,   0,   0,   0,   16,  0,   0,   0,   12,  0,   20,
    0,   6,   0,   8,   0,   12,  0,   16,  0,   12,  0,   0,   0,   0,   0,   4,   0,   56,  0,
    0,   0,   40,  0,   0,   0,   4,   0,   0,   0,   1,   0,   0,   0,   240, 0,   0,   0,   0,
    0,   0,   0,   240, 0,   0,   0,   0,   0,   0,   0,   56,  0,   0,   0,   0,   0,   0,   0,
    0,   0,   0,   0,   0,   0,   0,   0,   8,   0,   8,   0,   0,   0,   4,   0,   8,   0,   0,
    0,   4,   0,   0,   0,   3,   0,   0,   0,   120, 0,   0,   0,   52,  0,   0,   0,   4,   0,
    0,   0,   164, 255, 255, 255, 0,   0,   1,   6,   16,  0,   0,   0,   28,  0,   0,   0,   4,
    0,   0,   0,   0,   0,   0,   0,   4,   0,   0,   0,   102, 108, 97,  103, 0,   0,   0,   0,
    4,   0,   4,   0,   4,   0,   0,   0,   208, 255, 255, 255, 0,   0,   1,   2,   16,  0,   0,
    0,   24,  0,   0,   0,   4,   0,   0,   0,   0,   0,   0,   0,   5,   0,   0,   0,   118, 97,
    108, 117, 101, 0,   0,   0,   196, 255, 255, 255, 0,   0,   0,   1,   32,  0,   0,   0,   16,
    0,   20,  0,   8,   0,   6,   0,   7,   0,   12,  0,   0,   0,   16,  0,   16,  0,   0,   0,
    0,   0,   1,   2,   16,  0,   0,   0,   28,  0,   0,   0,   4,   0,   0,   0,   0,   0,   0,
    0,   2,   0,   0,   0,   105, 100, 0,   0,   8,   0,   12,  0,   8,   0,   7,   0,   8,   0,
    0,   0,   0,   0,   0,   1,   64,  0,   0,   0,   8,   1,   0,   0,   65,  82,  82,  79,  87,
    49};
  auto const filename = temp_env->get_temp_filepath("pyarrow.feather");
  std::ofstream file(filename, std::ios::binary);
  file.write(reinterpret_cast<char const*>(data), sizeof(data));
  file.close();
  ASSERT_TRUE(file.good());

  auto const options =
    feather_reader_options::builder(cudf::io::source_info{filename}).columns({"value"}).build();
  auto const result = read_feather(options, stream(), resources());
  ASSERT_EQ(result.tbl->num_columns(), 1);
  ASSERT_EQ(result.metadata.schema_info.size(), 1);
  auto const& field = result.metadata.schema_info.front();
  EXPECT_EQ(field.name, "value");
  EXPECT_EQ(field.is_nullable, true);
  auto const column = result.tbl->view().column(0);
  EXPECT_EQ(column.type().id(), cudf::type_id::INT32);
  EXPECT_EQ(column.null_count(), 1);
  cudf::test::fixed_width_column_wrapper<int32_t> const expected{{17, 0, -9}, {true, false, true}};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, column);
}

TEST_F(FeatherReaderTest, ProjectsOnlyRequestedColumn)
{
  auto const input = cudf::test::feather::make_boolean_file();
  auto const options =
    feather_reader_options::builder(cudf::io::source_info(cudf::host_span<uint8_t const>{input}))
      .columns({"b"})
      .build();
  auto const result = read_feather(options, stream(), resources());
  ASSERT_EQ(result.tbl->num_columns(), 1);
  ASSERT_EQ(result.metadata.schema_info.size(), 1);
  EXPECT_EQ(result.metadata.schema_info.front().name, "b");
  std::vector<int> values(40, 1);
  cudf::test::fixed_width_column_wrapper<bool> const expected(values.begin(), values.end());
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result.tbl->view().column(0));
}

TEST_F(FeatherReaderTest, ReadsUnalignedHostInputAndLegacyMessages)
{
  for (bool legacy : {false, true}) {
    auto const file = cudf::test::feather::make_boolean_file(40, legacy);
    std::vector<uint8_t> storage{0};
    storage.insert(storage.end(), file.begin(), file.end());
    auto const options =
      feather_reader_options::builder(
        cudf::io::source_info(cudf::host_span<uint8_t const>{storage.data() + 1, file.size()}))
        .build();
    auto const result = read_feather(options, stream(), resources());
    EXPECT_EQ(result.tbl->num_rows(), 40);
    ASSERT_EQ(result.tbl->num_columns(), 2);
    EXPECT_EQ(result.tbl->view().column(0).null_count(), 2);
  }
}

TEST_F(FeatherReaderTest, RejectsOnlyAmbiguousProjections)
{
  auto const schema = [](flatbuffers::FlatBufferBuilder& builder) {
    auto const type  = ipc::CreateInt(builder, 32, true);
    auto const field = [&](char const* name) {
      return ipc::CreateField(
        builder, builder.CreateString(name), false, ipc::Type_Int, type.Union());
    };
    std::array const fields{field("x"), field("x"), field("y")};
    return ipc::CreateSchema(
      builder, ipc::Endianness_Little, builder.CreateVector(fields.data(), fields.size()));
  };
  cudf::test::feather::record_batch batch{
    1, {{1, 0}, {1, 0}, {1, 0}}, {{0, 0}, {0, 4}, {8, 0}, {8, 4}, {16, 0}, {16, 4}}, {}};
  for (int i = 1; i <= 3; ++i) {
    append_uint32(batch.body, i);
    append_uint32(batch.body, 0);
  }
  auto const input  = cudf::test::feather::make_file(schema, {&batch, 1});
  auto const source = cudf::io::source_info(cudf::host_span<uint8_t const>{input});
  auto const all =
    read_feather(feather_reader_options::builder(source).build(), stream(), resources());
  ASSERT_EQ(all.tbl->num_columns(), 3);
  for (int i = 0; i < 3; ++i) {
    cudf::test::fixed_width_column_wrapper<int32_t> const expected{i + 1};
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, all.tbl->view().column(i));
  }
  auto const selected = read_feather(
    feather_reader_options::builder(source).columns({"y"}).build(), stream(), resources());
  ASSERT_EQ(selected.tbl->num_columns(), 1);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(all.tbl->view().column(2), selected.tbl->view().column(0));
  auto const ambiguous = feather_reader_options::builder(source).columns({"x"}).build();
  EXPECT_THAT(
    [&] { read_feather(ambiguous, stream(), resources()); },
    ::testing::ThrowsMessage<cudf::logic_error>(::testing::HasSubstr("Ambiguous Feather column")));
}

TEST_F(FeatherReaderTest, ReadsAcrossMetadataGroups)
{
  auto const schema = [](flatbuffers::FlatBufferBuilder& builder) {
    auto const type = ipc::CreateInt(builder, 32, true);
    auto const field =
      ipc::CreateField(builder, builder.CreateString("a"), false, ipc::Type_Int, type.Union());
    return ipc::CreateSchema(builder, ipc::Endianness_Little, builder.CreateVector(&field, 1));
  };
  // Empty batches exercise multiple metadata groups without launching a kernel per batch.
  std::vector<cudf::test::feather::record_batch> batches(
    1024, cudf::test::feather::record_batch{0, {{0, 0}}, {{0, 0}, {0, 0}}, {}});
  batches.push_back({1, {{1, 0}}, {{0, 0}, {0, 4}}, {42, 0, 0, 0, 0, 0, 0, 0}});
  auto const input = cudf::test::feather::make_file(schema, batches);
  auto const options =
    feather_reader_options::builder(cudf::io::source_info(cudf::host_span<uint8_t const>{input}))
      .build();
  auto const result = read_feather(options, stream(), resources());
  cudf::test::fixed_width_column_wrapper<int32_t> const expected{42};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, result.tbl->view().column(0));
}

TEST_F(FeatherReaderTest, RejectsShortDataReads)
{
  class short_data_source final : public test_source {
   public:
    using test_source::host_read;
    using test_source::test_source;
    bool device = false;
    [[nodiscard]] bool supports_device_read() const override { return device; }
    std::unique_ptr<buffer> host_read(size_t offset, size_t size) override
    {
      // The single data range spans the validity byte, padding and two int32 values.
      return _source->host_read(offset, size == 16 ? size - 1 : size);
    }
    std::future<size_t> device_read_async(size_t, size_t size, uint8_t*, cuda::stream_ref) override
    {
      return std::async(std::launch::deferred, [size] { return size - 1; });
    }
  };
  auto const input = make_ipc_file();
  short_data_source source{input};
  auto const options = feather_reader_options::builder(cudf::io::source_info(&source)).build();
  for (bool device : {false, true}) {
    source.device = device;
    EXPECT_THAT(
      [&] { read_feather(options, stream(), resources()); },
      ::testing::ThrowsMessage<cudf::logic_error>(::testing::HasSubstr(
        device ? "Short device read from Feather source" : "Short read from Feather source")));
  }
}

TEST_F(FeatherReaderTest, RejectsOverlappingBuffers)
{
  auto const input = make_ipc_file(1, 0);
  auto const options =
    feather_reader_options::builder(cudf::io::source_info(cudf::host_span<uint8_t const>{input}))
      .build();
  EXPECT_THAT([&] { read_feather(options, stream(), resources()); },
              ::testing::ThrowsMessage<cudf::logic_error>(
                ::testing::HasSubstr("Overlapping Arrow IPC buffers")));
}

TEST_F(FeatherReaderTest, RejectsShortMetadataRead)
{
  class short_metadata_source final : public test_source {
   public:
    using test_source::host_read;
    using test_source::test_source;
    size_t host_read(size_t offset, size_t size, uint8_t* dst) override
    {
      return _source->host_read(offset, size == 0 ? 0 : size - 1, dst);
    }
  };

  auto const input = make_ipc_file();
  short_metadata_source source{input};
  auto const options = feather_reader_options::builder(cudf::io::source_info(&source)).build();
  EXPECT_THAT([&] { read_feather(options, stream(), resources()); },
              ::testing::ThrowsMessage<cudf::logic_error>(
                ::testing::HasSubstr("Short read from Feather source")));
}

TEST_F(FeatherReaderTest, RejectsInconsistentNullCount)
{
  auto const input = make_ipc_file(0);
  auto const options =
    feather_reader_options::builder(cudf::io::source_info(cudf::host_span<uint8_t const>{input}))
      .build();
  EXPECT_THAT([&] { read_feather(options, stream(), resources()); },
              ::testing::ThrowsMessage<cudf::logic_error>(
                ::testing::HasSubstr("Arrow validity bitmap disagrees with its null count")));
}

TEST_F(FeatherReaderTest, ConcurrentReadsOnSeparateStreams)
{
  auto const input = make_ipc_file();
  rmm::cuda_stream first_stream;
  rmm::cuda_stream second_stream;
  auto read = [&](cuda::stream_ref stream) {
    auto result = read_feather(
      feather_reader_options::builder(cudf::io::source_info(cudf::host_span<uint8_t const>{input}))
        .columns({"values"})
        .build(),
      stream);
    stream.sync();
    return result;
  };
  auto first_future  = std::async(std::launch::async, read, cuda::stream_ref{first_stream});
  auto second_future = std::async(std::launch::async, read, cuda::stream_ref{second_stream});
  auto const first   = first_future.get();
  auto const second  = second_future.get();
  cudf::test::fixed_width_column_wrapper<int32_t> const expected{{5, 0}, {true, false}};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, first.tbl->view().column(0));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, second.tbl->view().column(0));
}

CUDF_TEST_PROGRAM_MAIN()
