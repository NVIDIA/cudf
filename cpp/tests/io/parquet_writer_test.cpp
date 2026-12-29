/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "compression_common.hpp"
#include "io_test_utils.hpp"
#include "parquet_common.hpp"

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/io_metadata_utilities.hpp>
#include <cudf_test/iterator_utilities.hpp>
#include <cudf_test/table_utilities.hpp>

#include <cudf/ast/expressions.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/detail/utilities/buffer_factories.hpp>
#include <cudf/filling.hpp>
#include <cudf/io/data_sink.hpp>
#include <cudf/io/detail/codec.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/io/parquet_metadata.hpp>
#include <cudf/io/parquet_schema.hpp>
#include <cudf/io/types.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/concepts.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <cuda/cmath>
#include <cuda/iterator>

#include <src/io/parquet/parquet_common.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <fstream>
#include <functional>
#include <iterator>
#include <limits>
#include <optional>
#include <random>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>

using cudf::test::iterators::no_nulls;

namespace {

// Only the `Nvcomp` instantiation requires device GZIP support (nvCOMP 5.3+). The host
// instantiations must keep running on older nvCOMP: `LIBCUDF_HOST_COMPRESSION=OFF` cannot force a
// device path that does not exist, so those cases would silently compress on the host instead.
#define SKIP_IF_NVCOMP_GZIP_UNSUPPORTED()                                     \
  do {                                                                        \
    auto const [impl, comp] = GetParam();                                     \
    if (comp == cudf::io::compression_type::GZIP && impl == "NVCOMP" &&       \
        not cudf::io::detail::is_device_compression_supported(comp)) {        \
      GTEST_SKIP() << "Device GZIP compression requires nvCOMP 5.3 or later"; \
    }                                                                         \
  } while (0)

template <typename mask_op_t>
void test_durations(mask_op_t mask_op, bool use_byte_stream_split, bool arrow_schema)
{
  std::default_random_engine generator;
  std::uniform_int_distribution<int> distribution_d(0, 30);
  auto sequence_d = cudf::detail::make_counting_transform_iterator(
    0, [&](auto i) { return distribution_d(generator); });

  std::uniform_int_distribution<int> distribution_s(0, 86400);
  auto sequence_s = cudf::detail::make_counting_transform_iterator(
    0, [&](auto i) { return distribution_s(generator); });

  std::uniform_int_distribution<int> distribution(0, 86400 * 1000);
  auto sequence = cudf::detail::make_counting_transform_iterator(
    0, [&](auto i) { return distribution(generator); });

  auto mask = cudf::detail::make_counting_transform_iterator(0, mask_op);

  constexpr auto num_rows = 100;
  // Durations longer than a day are not exactly valid, but cudf should be able to round trip
  auto durations_d = cudf::test::fixed_width_column_wrapper<cudf::duration_D, int64_t>(
    sequence_d, sequence_d + num_rows, mask);
  auto durations_s = cudf::test::fixed_width_column_wrapper<cudf::duration_s, int64_t>(
    sequence_s, sequence_s + num_rows, mask);
  auto durations_ms = cudf::test::fixed_width_column_wrapper<cudf::duration_ms, int64_t>(
    sequence, sequence + num_rows, mask);
  auto durations_us = cudf::test::fixed_width_column_wrapper<cudf::duration_us, int64_t>(
    sequence, sequence + num_rows, mask);
  auto durations_ns = cudf::test::fixed_width_column_wrapper<cudf::duration_ns, int64_t>(
    sequence, sequence + num_rows, mask);

  auto expected = table_view{{durations_d, durations_s, durations_ms, durations_us, durations_ns}};

  if (use_byte_stream_split) {
    cudf::io::table_input_metadata expected_metadata(expected);
    for (auto& col_meta : expected_metadata.column_metadata) {
      col_meta.set_encoding(cudf::io::column_encoding::BYTE_STREAM_SPLIT);
    }
  }

  auto filepath = temp_env->get_temp_filepath("Durations.parquet");
  cudf::io::parquet_writer_options out_opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, expected)
      .write_arrow_schema(arrow_schema);

  cudf::io::write_parquet(out_opts);

  cudf::io::parquet_reader_options in_opts =
    cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
      .use_arrow_schema(arrow_schema);
  auto result = cudf::io::read_parquet(in_opts);

  auto durations_d_got =
    cudf::cast(result.tbl->view().column(0), cudf::data_type{cudf::type_id::DURATION_DAYS});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(durations_d, durations_d_got->view());

  if (arrow_schema) {
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(durations_s, result.tbl->view().column(1));
  } else {
    auto durations_s_got =
      cudf::cast(result.tbl->view().column(1), cudf::data_type{cudf::type_id::DURATION_SECONDS});
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(durations_s, durations_s_got->view());
  }

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(durations_ms, result.tbl->view().column(2));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(durations_us, result.tbl->view().column(3));
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(durations_ns, result.tbl->view().column(4));
}

}  // namespace

TEST_F(ParquetWriterTest, Durations)
{
  test_durations([](auto i) { return true; }, false, false);
  test_durations([](auto i) { return (i % 2) != 0; }, false, false);
  test_durations([](auto i) { return (i % 3) != 0; }, false, false);
  test_durations([](auto i) { return false; }, false, false);

  test_durations([](auto i) { return true; }, false, true);
  test_durations([](auto i) { return (i % 2) != 0; }, false, true);
  test_durations([](auto i) { return (i % 3) != 0; }, false, true);
  test_durations([](auto i) { return false; }, false, true);
}

TEST_F(ParquetWriterTest, MultiIndex)
{
  constexpr auto num_rows = 100;

  auto col0_data = random_values<int8_t>(num_rows);
  auto col1_data = random_values<int16_t>(num_rows);
  auto col2_data = random_values<int32_t>(num_rows);
  auto col3_data = random_values<float>(num_rows);
  auto col4_data = random_values<double>(num_rows);

  column_wrapper<int8_t> col0{col0_data.begin(), col0_data.end(), no_nulls()};
  column_wrapper<int16_t> col1{col1_data.begin(), col1_data.end(), no_nulls()};
  column_wrapper<int32_t> col2{col2_data.begin(), col2_data.end(), no_nulls()};
  column_wrapper<float> col3{col3_data.begin(), col3_data.end(), no_nulls()};
  column_wrapper<double> col4{col4_data.begin(), col4_data.end(), no_nulls()};

  auto expected = table_view{{col0, col1, col2, col3, col4}};

  cudf::io::table_input_metadata expected_metadata(expected);
  expected_metadata.column_metadata[0].set_name("int8s");
  expected_metadata.column_metadata[1].set_name("int16s");
  expected_metadata.column_metadata[2].set_name("int32s");
  expected_metadata.column_metadata[3].set_name("floats");
  expected_metadata.column_metadata[4].set_name("doubles");

  auto filepath = temp_env->get_temp_filepath("MultiIndex.parquet");
  cudf::io::parquet_writer_options out_opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, expected)
      .metadata(expected_metadata)
      .key_value_metadata(
        {{{"pandas", R"("index_columns": ["int8s", "int16s"], "column1": ["int32s"])"}}});
  cudf::io::write_parquet(out_opts);

  cudf::io::parquet_reader_options in_opts =
    cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
      .use_pandas_metadata(true)
      .column_names({"int32s", "floats", "doubles"});
  auto result = cudf::io::read_parquet(in_opts);

  CUDF_TEST_EXPECT_TABLES_EQUAL(expected, result.tbl->view());
  cudf::test::expect_metadata_equal(expected_metadata, result.metadata);
}

TEST_F(ParquetWriterTest, BufferSource)
{
  constexpr auto num_rows = 100 << 10;
  auto const seq_col      = random_values<int>(num_rows);
  column_wrapper<int> col{seq_col.begin(), seq_col.end(), no_nulls()};

  auto const expected = table_view{{col}};

  cudf::io::table_input_metadata expected_metadata(expected);
  expected_metadata.column_metadata[0].set_name("col_other");

  std::vector<char> out_buffer;
  cudf::io::parquet_writer_options out_opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info(&out_buffer), expected)
      .metadata(expected_metadata);
  cudf::io::write_parquet(out_opts);

  // host buffer
  {
    cudf::io::parquet_reader_options in_opts =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{
        cudf::host_span{reinterpret_cast<std::byte const*>(out_buffer.data()), out_buffer.size()}});
    auto const result = cudf::io::read_parquet(in_opts);

    CUDF_TEST_EXPECT_TABLES_EQUAL(expected, result.tbl->view());
    cudf::test::expect_metadata_equal(expected_metadata, result.metadata);
  }

  // device buffer
  {
    auto const d_input = cudf::detail::make_device_buffer(
      cudf::host_span<uint8_t const>{reinterpret_cast<uint8_t const*>(out_buffer.data()),
                                     out_buffer.size()},
      cudf::get_default_stream(),
      cudf::get_current_device_resource_ref());
    auto const d_buffer = cudf::device_span<std::byte const>(
      reinterpret_cast<std::byte const*>(d_input.data()), d_input.size());
    cudf::io::parquet_reader_options in_opts =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info(d_buffer));
    auto const result = cudf::io::read_parquet(in_opts);

    CUDF_TEST_EXPECT_TABLES_EQUAL(expected, result.tbl->view());
    cudf::test::expect_metadata_equal(expected_metadata, result.metadata);
  }
}

TEST_F(ParquetWriterTest, ManyFragments)
{
  srand(31337);
  auto const expected = create_random_fixed_table<int>(1, 700'000, false);

  auto const filepath = temp_env->get_temp_filepath("ManyFragments.parquet");
  cudf::io::parquet_writer_options const args =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, *expected)
      .max_page_size_bytes(8 * 1024)
      .max_page_fragment_size(10);
  cudf::io::write_parquet(args);

  cudf::io::parquet_reader_options const read_opts =
    cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath});
  auto const result = cudf::io::read_parquet(read_opts);

  CUDF_TEST_EXPECT_TABLES_EQUAL(*result.tbl, *expected);
}

TEST_F(ParquetWriterTest, NonNullable)
{
  srand(31337);
  auto expected = create_random_fixed_table<int>(9, 9, false);

  auto filepath = temp_env->get_temp_filepath("NonNullable.parquet");
  cudf::io::parquet_writer_options args =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, *expected);
  cudf::io::write_parquet(args);

  cudf::io::parquet_reader_options read_opts =
    cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath});
  auto result = cudf::io::read_parquet(read_opts);

  CUDF_TEST_EXPECT_TABLES_EQUAL(*result.tbl, *expected);
}

TEST_F(ParquetWriterTest, Struct)
{
  // Struct<is_human:bool, Struct<names:string, ages:int>>

  auto names = {"Samuel Vimes",
                "Carrot Ironfoundersson",
                "Angua von Uberwald",
                "Cheery Littlebottom",
                "Detritus",
                "Mr Slant"};

  // `Name` column has all valid values.
  auto names_col = cudf::test::strings_column_wrapper{names.begin(), names.end()};

  auto ages_col = cudf::test::fixed_width_column_wrapper<int32_t>{
    {48, 27, 25, 31, 351, 351}, {true, true, true, true, true, false}};

  auto struct_1 = cudf::test::structs_column_wrapper{{names_col, ages_col},
                                                     {true, true, true, true, false, true}};

  auto is_human_col = cudf::test::fixed_width_column_wrapper<bool>{
    {true, true, false, false, false, false}, {true, true, false, true, true, false}};

  auto struct_2 = cudf::test::structs_column_wrapper{{is_human_col, struct_1},
                                                     {false, true, true, true, true, true}}
                    .release();

  auto expected = table_view({*struct_2});

  auto filepath = temp_env->get_temp_filepath("Struct.parquet");
  cudf::io::parquet_writer_options args =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, expected);
  cudf::io::write_parquet(args);

  cudf::io::parquet_reader_options read_args =
    cudf::io::parquet_reader_options::builder(cudf::io::source_info(filepath));
  auto const result = cudf::io::read_parquet(read_args);

  CUDF_TEST_EXPECT_TABLES_EQUAL(expected, result.tbl->view());
}

// custom data sink that supports device writes. uses plain file io.
class custom_test_data_sink : public cudf::io::data_sink {
 public:
  explicit custom_test_data_sink(std::string const& filepath)
  {
    outfile_.open(filepath, std::ios::out | std::ios::binary | std::ios::trunc);
    CUDF_EXPECTS(outfile_.is_open(), "Cannot open output file");
  }

  // Marked as NOLINT because we are calling a virtual method in the destructor
  ~custom_test_data_sink() override { flush(); }  // NOLINT

  void host_write(void const* data, size_t size) override
  {
    outfile_.write(static_cast<char const*>(data), size);
  }

  [[nodiscard]] bool supports_device_write() const override { return true; }

  void device_write(void const* gpu_data, size_t size, cuda::stream_ref stream) override
  {
    this->device_write_async(gpu_data, size, stream).get();
  }

  std::future<void> device_write_async(void const* gpu_data,
                                       size_t size,
                                       cuda::stream_ref stream) override
  {
    return std::async(std::launch::deferred, [=, this] {
      char* ptr = nullptr;
      CUDF_CUDA_TRY(cudaMallocHost(&ptr, size));
      CUDF_CUDA_TRY(cudaMemcpyAsync(ptr, gpu_data, size, cudaMemcpyDefault, stream.get()));
      stream.sync();
      outfile_.write(ptr, size);
      CUDF_CUDA_TRY(cudaFreeHost(ptr));
    });
  }

  void flush() override { outfile_.flush(); }

  size_t bytes_written() override { return outfile_.tellp(); }

 private:
  std::ofstream outfile_;
};

TEST_F(ParquetWriterTest, CustomDataSink)
{
  auto filepath = temp_env->get_temp_filepath("CustomDataSink.parquet");
  custom_test_data_sink custom_sink(filepath);

  srand(31337);
  auto expected = create_random_fixed_table<int>(5, 10, false);

  // write out using the custom sink
  {
    cudf::io::parquet_writer_options args =
      cudf::io::parquet_writer_options::builder(cudf::io::sink_info{&custom_sink}, *expected);
    cudf::io::write_parquet(args);
  }

  // write out using a memmapped sink
  std::vector<char> buf_sink;
  {
    cudf::io::parquet_writer_options args =
      cudf::io::parquet_writer_options::builder(cudf::io::sink_info{&buf_sink}, *expected);
    cudf::io::write_parquet(args);
  }

  // read them back in and make sure everything matches

  cudf::io::parquet_reader_options custom_args =
    cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath});
  auto custom_tbl = cudf::io::read_parquet(custom_args);
  CUDF_TEST_EXPECT_TABLES_EQUAL(custom_tbl.tbl->view(), expected->view());

  cudf::io::parquet_reader_options buf_args =
    cudf::io::parquet_reader_options::builder(cudf::io::source_info{
      cudf::host_span{reinterpret_cast<std::byte const*>(buf_sink.data()), buf_sink.size()}});
  auto buf_tbl = cudf::io::read_parquet(buf_args);
  CUDF_TEST_EXPECT_TABLES_EQUAL(buf_tbl.tbl->view(), expected->view());
}

TEST_F(ParquetWriterTest, DeviceWriteLargeishFile)
{
  auto filepath = temp_env->get_temp_filepath("DeviceWriteLargeishFile.parquet");
  custom_test_data_sink custom_sink(filepath);

  // exercises multiple rowgroups
  srand(31337);
  auto expected = create_random_fixed_table<int>(4, 1024 * 1024, false);

  // write out using the custom sink (which uses device writes)
  cudf::io::parquet_writer_options args =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{&custom_sink}, *expected)
      .row_group_size_rows(128 * 1024);
  cudf::io::write_parquet(args);

  cudf::io::parquet_reader_options custom_args =
    cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath});
  auto custom_tbl = cudf::io::read_parquet(custom_args);
  CUDF_TEST_EXPECT_TABLES_EQUAL(custom_tbl.tbl->view(), expected->view());
}

TEST_F(ParquetWriterTest, PartitionedWrite)
{
  auto source = create_compressible_fixed_table<int>(16, 4 * 1024 * 1024, 1000, false);

  auto filepath1 = temp_env->get_temp_filepath("PartitionedWrite1.parquet");
  auto filepath2 = temp_env->get_temp_filepath("PartitionedWrite2.parquet");

  auto partition1 = cudf::io::partition_info{10, 1024 * 1024};
  auto partition2 = cudf::io::partition_info{20 * 1024 + 7, 3 * 1024 * 1024};

  auto expected1 =
    cudf::slice(*source, {partition1.start_row, partition1.start_row + partition1.num_rows});
  auto expected2 =
    cudf::slice(*source, {partition2.start_row, partition2.start_row + partition2.num_rows});

  cudf::io::parquet_writer_options args =
    cudf::io::parquet_writer_options::builder(
      cudf::io::sink_info(std::vector<std::string>{filepath1, filepath2}), *source)
      .partitions({partition1, partition2})
      .compression(cudf::io::compression_type::NONE);
  cudf::io::write_parquet(args);

  auto result1 = cudf::io::read_parquet(
    cudf::io::parquet_reader_options::builder(cudf::io::source_info(filepath1)));
  CUDF_TEST_EXPECT_TABLES_EQUAL(expected1, result1.tbl->view());

  auto result2 = cudf::io::read_parquet(
    cudf::io::parquet_reader_options::builder(cudf::io::source_info(filepath2)));
  CUDF_TEST_EXPECT_TABLES_EQUAL(expected2, result2.tbl->view());
}

template <typename T>
std::string create_parquet_file(int num_cols)
{
  srand(31337);
  auto const table = create_random_fixed_table<T>(num_cols, 10, true);
  auto const filepath =
    temp_env->get_temp_filepath(typeid(T).name() + std::to_string(num_cols) + ".parquet");
  cudf::io::parquet_writer_options const out_opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, table->view());
  cudf::io::write_parquet(out_opts);
  return filepath;
}

TEST_F(ParquetWriterTest, MultipleMismatchedSources)
{
  auto const int5file = create_parquet_file<int>(5);
  {
    auto const float5file = create_parquet_file<float>(5);
    std::vector<std::string> files{int5file, float5file};
    cudf::io::parquet_reader_options const read_opts =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{files});
    EXPECT_THROW(cudf::io::read_parquet(read_opts), cudf::logic_error);
  }
  {
    auto const int10file = create_parquet_file<int>(10);
    std::vector<std::string> files{int5file, int10file};
    cudf::io::parquet_reader_options const read_opts =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{files});
    EXPECT_THROW(cudf::io::read_parquet(read_opts), cudf::logic_error);
  }
}

TEST_F(ParquetWriterTest, Slice)
{
  auto col =
    cudf::test::fixed_width_column_wrapper<int>{{1, 2, 3, 4, 5}, {true, true, true, false, true}};
  std::vector<cudf::size_type> indices{2, 5};
  std::vector<cudf::column_view> result = cudf::slice(col, indices);
  cudf::table_view tbl{result};

  auto filepath = temp_env->get_temp_filepath("Slice.parquet");
  cudf::io::parquet_writer_options out_opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, tbl);
  cudf::io::write_parquet(out_opts);

  cudf::io::parquet_reader_options in_opts =
    cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath});
  auto read_table = cudf::io::read_parquet(in_opts);

  CUDF_TEST_EXPECT_TABLES_EQUIVALENT(read_table.tbl->view(), tbl);
}

TEST_F(ParquetWriterTest, DecimalWrite)
{
  constexpr cudf::size_type num_rows = 500;
  auto seq_col0                      = random_values<int32_t>(num_rows);
  auto seq_col1                      = random_values<int64_t>(num_rows);

  auto valids = cudf::test::iterators::valids_at_multiples_of(2);

  auto col0 = cudf::test::fixed_point_column_wrapper<int32_t>{
    seq_col0.begin(), seq_col0.end(), valids, numeric::scale_type{5}};
  auto col1 = cudf::test::fixed_point_column_wrapper<int64_t>{
    seq_col1.begin(), seq_col1.end(), valids, numeric::scale_type{-9}};

  auto table = table_view({col0, col1});

  auto const test_decimal_write = [&](bool is_write_arrow_schema) {
    auto filepath = temp_env->get_temp_filepath("DecimalWrite.parquet");
    cudf::io::parquet_writer_options args =
      cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, table)
        .write_arrow_schema(is_write_arrow_schema);

    cudf::io::table_input_metadata expected_metadata(table);

    // verify failure if too small a precision is given
    expected_metadata.column_metadata[0].set_decimal_precision(7);
    expected_metadata.column_metadata[1].set_decimal_precision(1);
    args.set_metadata(expected_metadata);
    EXPECT_THROW(cudf::io::write_parquet(args), cudf::logic_error);

    // verify success if equal precision is given
    expected_metadata.column_metadata[0].set_decimal_precision(7);
    expected_metadata.column_metadata[1].set_decimal_precision(9);

    // just plain encoding
    expected_metadata.column_metadata[0].set_encoding(cudf::io::column_encoding::PLAIN);
    expected_metadata.column_metadata[1].set_encoding(cudf::io::column_encoding::PLAIN);

    args.set_metadata(std::move(expected_metadata));
    EXPECT_CUDF_LOG_WARN(cudf::io::write_parquet(args));

    cudf::io::parquet_reader_options read_opts =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
        .use_arrow_schema(true);
    auto result = cudf::io::read_parquet(read_opts);

    CUDF_TEST_EXPECT_TABLES_EQUAL(*result.tbl, table);
  };

  // Test decimal write with and without arrow schema
  test_decimal_write(true);
  test_decimal_write(false);
}

TEST_F(ParquetWriterTest, RowGroupSizeInvalid)
{
  auto const unused_table = std::make_unique<table>();
  std::vector<char> out_buffer;

  EXPECT_THROW(cudf::io::parquet_writer_options::builder(cudf::io::sink_info(&out_buffer),
                                                         unused_table->view())
                 .row_group_size_rows(0),
               cudf::logic_error);
  EXPECT_THROW(cudf::io::parquet_writer_options::builder(cudf::io::sink_info(&out_buffer),
                                                         unused_table->view())
                 .max_page_size_rows(0),
               cudf::logic_error);
  EXPECT_THROW(cudf::io::parquet_writer_options::builder(cudf::io::sink_info(&out_buffer),
                                                         unused_table->view())
                 .row_group_size_bytes(3 << 8),
               cudf::logic_error);
  EXPECT_THROW(cudf::io::parquet_writer_options::builder(cudf::io::sink_info(&out_buffer),
                                                         unused_table->view())
                 .max_page_size_bytes(3 << 8),
               cudf::logic_error);
  EXPECT_THROW(cudf::io::parquet_writer_options::builder(cudf::io::sink_info(&out_buffer),
                                                         unused_table->view())
                 .max_page_size_bytes(0xFFFF'FFFFUL),
               cudf::logic_error);

  EXPECT_THROW(cudf::io::chunked_parquet_writer_options::builder(cudf::io::sink_info(&out_buffer))
                 .row_group_size_rows(0),
               cudf::logic_error);
  EXPECT_THROW(cudf::io::chunked_parquet_writer_options::builder(cudf::io::sink_info(&out_buffer))
                 .max_page_size_rows(0),
               cudf::logic_error);
  EXPECT_THROW(cudf::io::chunked_parquet_writer_options::builder(cudf::io::sink_info(&out_buffer))
                 .row_group_size_bytes(3 << 8),
               cudf::logic_error);
  EXPECT_THROW(cudf::io::chunked_parquet_writer_options::builder(cudf::io::sink_info(&out_buffer))
                 .max_page_size_bytes(3 << 8),
               cudf::logic_error);
  EXPECT_THROW(cudf::io::chunked_parquet_writer_options::builder(cudf::io::sink_info(&out_buffer))
                 .max_page_size_bytes(0xFFFF'FFFFUL),
               cudf::logic_error);
}

TEST_F(ParquetWriterTest, RowGroupPageSizeMatch)
{
  auto const unused_table = std::make_unique<table>();
  std::vector<char> out_buffer;

  auto options = cudf::io::parquet_writer_options::builder(cudf::io::sink_info(&out_buffer),
                                                           unused_table->view())
                   .row_group_size_bytes(128 * 1024)
                   .max_page_size_bytes(512 * 1024)
                   .row_group_size_rows(10000)
                   .max_page_size_rows(20000)
                   .build();
  EXPECT_EQ(options.get_row_group_size_bytes(), options.get_max_page_size_bytes());
  EXPECT_EQ(options.get_row_group_size_rows(), options.get_max_page_size_rows());
}

TEST_F(ParquetWriterTest, EmptyList)
{
  auto L1 = cudf::make_lists_column(0,
                                    cudf::make_empty_column(cudf::data_type(cudf::type_id::INT32)),
                                    cudf::make_empty_column(cudf::data_type{cudf::type_id::INT64}),
                                    0,
                                    cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
  auto L0 =
    cudf::make_lists_column(3,
                            cudf::test::fixed_width_column_wrapper<int32_t>{0, 0, 0, 0}.release(),
                            std::move(L1),
                            0,
                            cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

  auto filepath = temp_env->get_temp_filepath("EmptyList.parquet");
  cudf::io::write_parquet(cudf::io::parquet_writer_options_builder(cudf::io::sink_info(filepath),
                                                                   cudf::table_view({*L0})));

  auto result = cudf::io::read_parquet(
    cudf::io::parquet_reader_options_builder(cudf::io::source_info(filepath)));

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result.tbl->view().column(0), L0->view());
}

TEST_F(ParquetWriterTest, DeepEmptyList)
{
  // Make a list column LLLi st only L is valid and LLi are all null. This tests whether we can
  // handle multiple nullptr offsets

  auto L2 = cudf::make_lists_column(0,
                                    cudf::make_empty_column(cudf::data_type(cudf::type_id::INT32)),
                                    cudf::make_empty_column(cudf::data_type{cudf::type_id::INT64}),
                                    0,
                                    cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
  auto L1 = cudf::make_lists_column(0,
                                    cudf::make_empty_column(cudf::data_type(cudf::type_id::INT32)),
                                    std::move(L2),
                                    0,
                                    cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
  auto L0 =
    cudf::make_lists_column(3,
                            cudf::test::fixed_width_column_wrapper<int32_t>{0, 0, 0, 0}.release(),
                            std::move(L1),
                            0,
                            cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

  auto filepath = temp_env->get_temp_filepath("DeepEmptyList.parquet");
  cudf::io::write_parquet(cudf::io::parquet_writer_options_builder(cudf::io::sink_info(filepath),
                                                                   cudf::table_view({*L0})));

  auto result = cudf::io::read_parquet(
    cudf::io::parquet_reader_options_builder(cudf::io::source_info(filepath)));

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result.tbl->view().column(0), *L0);
}

TEST_F(ParquetWriterTest, EmptyListWithStruct)
{
  auto L2 = cudf::make_lists_column(0,
                                    cudf::make_empty_column(cudf::data_type(cudf::type_id::INT32)),
                                    cudf::make_empty_column(cudf::data_type{cudf::type_id::INT64}),
                                    0,
                                    cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

  auto children = std::vector<std::unique_ptr<cudf::column>>{};
  children.push_back(std::move(L2));
  auto S2 = cudf::make_structs_column(
    0, std::move(children), 0, cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
  auto L1 = cudf::make_lists_column(0,
                                    cudf::make_empty_column(cudf::data_type(cudf::type_id::INT32)),
                                    std::move(S2),
                                    0,
                                    cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
  auto L0 =
    cudf::make_lists_column(3,
                            cudf::test::fixed_width_column_wrapper<int32_t>{0, 0, 0, 0}.release(),
                            std::move(L1),
                            0,
                            cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

  auto filepath = temp_env->get_temp_filepath("EmptyListWithStruct.parquet");
  cudf::io::write_parquet(cudf::io::parquet_writer_options_builder(cudf::io::sink_info(filepath),
                                                                   cudf::table_view({*L0})));
  auto result = cudf::io::read_parquet(
    cudf::io::parquet_reader_options_builder(cudf::io::source_info(filepath)));

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result.tbl->view().column(0), *L0);
}

TEST_F(ParquetWriterTest, CheckPageRows)
{
  auto sequence = cuda::counting_iterator<int>{0};

  constexpr auto page_rows = 5000;
  constexpr auto num_rows  = 2 * page_rows;
  column_wrapper<int> col(sequence, sequence + num_rows, no_nulls());

  auto expected = table_view{{col}};

  auto const filepath = temp_env->get_temp_filepath("CheckPageRows.parquet");
  cudf::io::parquet_writer_options const out_opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, expected)
      .max_page_size_rows(page_rows);
  cudf::io::write_parquet(out_opts);

  // check first page header and make sure it has only page_rows values
  auto const source = cudf::io::datasource::create(filepath);
  cudf::io::parquet::FileMetaData fmd;

  read_footer(source, &fmd);
  ASSERT_GT(fmd.row_groups.size(), 0);
  ASSERT_EQ(fmd.row_groups[0].columns.size(), 1);
  auto const& first_chunk = fmd.row_groups[0].columns[0].meta_data;
  ASSERT_GT(first_chunk.data_page_offset, 0);

  // read first data page header.  sizeof(PageHeader) is not exact, but the thrift encoded
  // version should be smaller than size of the struct.
  auto const ph = read_page_header(
    source, {first_chunk.data_page_offset, sizeof(cudf::io::parquet::PageHeader), 0});

  EXPECT_EQ(ph.data_page_header.num_values, page_rows);
}

TEST_F(ParquetWriterTest, CheckPageRowsAdjusted)
{
  // enough for a few pages with the default 20'000 rows/page
  constexpr auto rows_per_page = 20'000;
  constexpr auto num_rows      = 3 * rows_per_page;
  std::string const s1(32, 'a');
  auto col0_elements =
    cudf::detail::make_counting_transform_iterator(0, [&](auto i) { return s1; });
  auto col0 = cudf::test::strings_column_wrapper(col0_elements, col0_elements + num_rows);

  auto const expected = table_view{{col0}};

  auto const filepath = temp_env->get_temp_filepath("CheckPageRowsAdjusted.parquet");
  cudf::io::parquet_writer_options const out_opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, expected)
      .max_page_size_rows(rows_per_page);
  cudf::io::write_parquet(out_opts);

  // check first page header and make sure it has only page_rows values
  auto const source = cudf::io::datasource::create(filepath);
  cudf::io::parquet::FileMetaData fmd;

  read_footer(source, &fmd);
  ASSERT_GT(fmd.row_groups.size(), 0);
  ASSERT_EQ(fmd.row_groups[0].columns.size(), 1);
  auto const& first_chunk = fmd.row_groups[0].columns[0].meta_data;
  ASSERT_GT(first_chunk.data_page_offset, 0);

  // read first data page header.  sizeof(PageHeader) is not exact, but the thrift encoded
  // version should be smaller than size of the struct.
  auto const ph = read_page_header(
    source, {first_chunk.data_page_offset, sizeof(cudf::io::parquet::PageHeader), 0});

  EXPECT_LE(ph.data_page_header.num_values, rows_per_page);
}

TEST_F(ParquetWriterTest, CheckPageRowsTooSmall)
{
  constexpr auto rows_per_page = 1'000;
  constexpr auto fragment_size = 5'000;
  constexpr auto num_rows      = 3 * rows_per_page;
  std::string const s1(32, 'a');
  auto col0_elements =
    cudf::detail::make_counting_transform_iterator(0, [&](auto i) { return s1; });
  auto col0 = cudf::test::strings_column_wrapper(col0_elements, col0_elements + num_rows);

  auto const expected = table_view{{col0}};

  auto const filepath = temp_env->get_temp_filepath("CheckPageRowsTooSmall.parquet");
  cudf::io::parquet_writer_options const out_opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, expected)
      .max_page_fragment_size(fragment_size)
      .max_page_size_rows(rows_per_page);
  cudf::io::write_parquet(out_opts);

  // check that file is written correctly when rows/page < fragment size
  auto const source = cudf::io::datasource::create(filepath);
  cudf::io::parquet::FileMetaData fmd;

  read_footer(source, &fmd);
  ASSERT_TRUE(fmd.row_groups.size() > 0);
  ASSERT_TRUE(fmd.row_groups[0].columns.size() == 1);
  auto const& first_chunk = fmd.row_groups[0].columns[0].meta_data;
  ASSERT_TRUE(first_chunk.data_page_offset > 0);

  // read first data page header.  sizeof(PageHeader) is not exact, but the thrift encoded
  // version should be smaller than size of the struct.
  auto const ph = read_page_header(
    source, {first_chunk.data_page_offset, sizeof(cudf::io::parquet::PageHeader), 0});

  // there should be only one page since the fragment size is larger than rows_per_page
  EXPECT_EQ(ph.data_page_header.num_values, num_rows);
}

TEST_F(ParquetWriterTest, Decimal32Stats)
{
  // check that decimal64 min and max statistics are written properly
  std::vector<uint8_t> expected_min{0, 0, 0xb2, 0xa1};
  std::vector<uint8_t> expected_max{0xb2, 0xa1, 0, 0};

  int32_t val0 = 0xa1b2;
  int32_t val1 = val0 << 16;
  column_wrapper<numeric::decimal32> col0{{numeric::decimal32(val0, numeric::scale_type{0}),
                                           numeric::decimal32(val1, numeric::scale_type{0})}};

  auto expected = table_view{{col0}};

  auto const filepath = temp_env->get_temp_filepath("Decimal32Stats.parquet");
  cudf::io::parquet_writer_options const out_opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, expected);
  cudf::io::write_parquet(out_opts);

  auto const source = cudf::io::datasource::create(filepath);
  cudf::io::parquet::FileMetaData fmd;

  read_footer(source, &fmd);

  auto const stats = get_statistics(fmd.row_groups[0].columns[0]);

  EXPECT_EQ(expected_min, stats.min_value);
  EXPECT_EQ(expected_max, stats.max_value);
}

TEST_F(ParquetWriterTest, Decimal64Stats)
{
  // check that decimal64 min and max statistics are written properly
  std::vector<uint8_t> expected_min{0, 0, 0, 0, 0xd4, 0xc3, 0xb2, 0xa1};
  std::vector<uint8_t> expected_max{0xd4, 0xc3, 0xb2, 0xa1, 0, 0, 0, 0};

  int64_t val0 = 0xa1b2'c3d4UL;
  int64_t val1 = val0 << 32;
  column_wrapper<numeric::decimal64> col0{{numeric::decimal64(val0, numeric::scale_type{0}),
                                           numeric::decimal64(val1, numeric::scale_type{0})}};

  auto expected = table_view{{col0}};

  auto const filepath = temp_env->get_temp_filepath("Decimal64Stats.parquet");
  cudf::io::parquet_writer_options const out_opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, expected);
  cudf::io::write_parquet(out_opts);

  auto const source = cudf::io::datasource::create(filepath);
  cudf::io::parquet::FileMetaData fmd;

  read_footer(source, &fmd);

  auto const stats = get_statistics(fmd.row_groups[0].columns[0]);

  EXPECT_EQ(expected_min, stats.min_value);
  EXPECT_EQ(expected_max, stats.max_value);
}

TEST_F(ParquetWriterTest, Decimal128Stats)
{
  // check that decimal128 min and max statistics are written in network byte order
  // this is negative, so should be the min
  std::vector<uint8_t> expected_min{
    0xa1, 0xb2, 0xc3, 0xd4, 0xe5, 0xf6, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  std::vector<uint8_t> expected_max{
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xa1, 0xb2, 0xc3, 0xd4, 0xe5, 0xf6};

  __int128_t val0 = 0xa1b2'c3d4'e5f6ULL;
  __int128_t val1 = val0 << 80;
  column_wrapper<numeric::decimal128> col0{{numeric::decimal128(val0, numeric::scale_type{0}),
                                            numeric::decimal128(val1, numeric::scale_type{0})}};

  auto expected = table_view{{col0}};

  auto const filepath = temp_env->get_temp_filepath("Decimal128Stats.parquet");
  cudf::io::parquet_writer_options const out_opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, expected);
  cudf::io::write_parquet(out_opts);

  auto const source = cudf::io::datasource::create(filepath);
  cudf::io::parquet::FileMetaData fmd;

  read_footer(source, &fmd);

  auto const stats = get_statistics(fmd.row_groups[0].columns[0]);

  EXPECT_EQ(expected_min, stats.min_value);
  EXPECT_EQ(expected_max, stats.max_value);
}

TEST_F(ParquetWriterTest, FloatingPointWithNaNStatsOmitted)
{
  // PARQUET-1246: a float/double column containing a NaN must not expose min/max, or a
  // reader doing `= NaN` predicate pushdown skips the row group. NVIDIA/spark-rapids#15004.
  auto constexpr nanf = std::numeric_limits<float>::quiet_NaN();
  auto constexpr nand = std::numeric_limits<double>::quiet_NaN();

  column_wrapper<float> col_f_nan{{1.0f, nanf, 3.0f, 2.0f}};     // NaN mixed with non-NaN
  column_wrapper<double> col_d_nan{{1.0, 2.0, nand, 4.0}};       // double variant
  column_wrapper<float> col_f_allnan{{nanf, nanf, nanf, nanf}};  // all NaN
  column_wrapper<float> col_f_nonan{{1.0f, 2.0f, 3.0f, 4.0f}};   // control: no NaN
  column_wrapper<float> col_f_nan_null{{1.0f, nanf, 3.0f, 5.0f},
                                       {true, true, true, false}};  // NaN alongside a null

  auto const expected =
    table_view{{col_f_nan, col_d_nan, col_f_allnan, col_f_nonan, col_f_nan_null}};

  auto const filepath = temp_env->get_temp_filepath("FloatingPointWithNaNStats.parquet");
  cudf::io::parquet_writer_options const out_opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, expected)
      .stats_level(cudf::io::statistics_freq::STATISTICS_COLUMN);
  cudf::io::write_parquet(out_opts);

  auto const source = cudf::io::datasource::create(filepath);
  cudf::io::parquet::FileMetaData fmd;
  read_footer(source, &fmd);

  auto const stats_f_nan      = get_statistics(fmd.row_groups[0].columns[0]);
  auto const stats_d_nan      = get_statistics(fmd.row_groups[0].columns[1]);
  auto const stats_f_allnan   = get_statistics(fmd.row_groups[0].columns[2]);
  auto const stats_f_nonan    = get_statistics(fmd.row_groups[0].columns[3]);
  auto const stats_f_nan_null = get_statistics(fmd.row_groups[0].columns[4]);

  // any column containing a NaN must not expose min/max
  EXPECT_FALSE(stats_f_nan.min_value.has_value());
  EXPECT_FALSE(stats_f_nan.max_value.has_value());
  EXPECT_FALSE(stats_d_nan.min_value.has_value());
  EXPECT_FALSE(stats_d_nan.max_value.has_value());
  EXPECT_FALSE(stats_f_allnan.min_value.has_value());
  EXPECT_FALSE(stats_f_allnan.max_value.has_value());

  // a column with no NaN is unaffected and still carries min/max
  EXPECT_TRUE(stats_f_nonan.min_value.has_value());
  EXPECT_TRUE(stats_f_nonan.max_value.has_value());

  // a null alongside the NaN does not interfere with NaN detection
  EXPECT_FALSE(stats_f_nan_null.min_value.has_value());
  EXPECT_FALSE(stats_f_nan_null.max_value.has_value());

  // NaNs are counted, and chunks with NaNs have no column index
  std::array<int64_t, 5> const expected_nan_counts{1, 1, 4, 0, 1};
  for (std::size_t c = 0; c < expected_nan_counts.size(); ++c) {
    auto const& chunk = fmd.row_groups[0].columns[c];
    EXPECT_EQ(get_statistics(chunk).nan_count, expected_nan_counts[c]);
    if (expected_nan_counts[c] == 0) {
      EXPECT_EQ(read_column_index(source, chunk).nan_counts, std::vector<int64_t>{0});
    } else {
      EXPECT_EQ(chunk.column_index_length, 0);
    }
  }

  // Round trip: `col != 1` prunes the NaN-free constant row group, keeping only the one with a NaN
  column_wrapper<float> col_rt{{1.0f, 1.0f, 1.0f, 1.0f, 1.0f, nanf, 3.0f, 2.0f}};
  auto const rt_filepath =
    temp_env->get_temp_filepath("FloatingPointWithNaNStatsRoundTrip.parquet");
  cudf::io::write_parquet(cudf::io::parquet_writer_options::builder(
                            cudf::io::sink_info{rt_filepath}, table_view{{col_rt}})
                            .row_group_size_rows(4)
                            .max_page_size_rows(4)
                            .max_page_fragment_size(4));
  auto one_value     = cudf::numeric_scalar<float>(1.0f);
  auto const one     = cudf::ast::literal(one_value);
  auto const col_ref = cudf::ast::column_reference(0);
  auto const filter  = cudf::ast::operation(cudf::ast::ast_operator::NOT_EQUAL, col_ref, one);
  auto const result  = cudf::io::read_parquet(
    cudf::io::parquet_reader_options::builder(cudf::io::source_info{rt_filepath}).filter(filter));
  EXPECT_EQ(result.metadata.num_row_groups_after_stats_filter.value(), 1);
  column_wrapper<float> expected_rt{{nanf, 3.0f, 2.0f}};
  CUDF_TEST_EXPECT_TABLES_EQUAL(table_view{{expected_rt}}, result.tbl->view());
}

TEST_F(ParquetWriterTest, FloatingPointWithNaNStatsOmittedAcrossFragments)
{
  // A NaN in any page fragment must propagate through the fragment -> column-chunk statistics
  // merge, so a multi-fragment column chunk with a single NaN still omits min/max.
  // NVIDIA/spark-rapids#15004.
  auto constexpr nanf     = std::numeric_limits<float>::quiet_NaN();
  auto constexpr num_rows = 20000;  // > default 5000-row page fragment -> multiple fragments merged
  std::vector<float> data(num_rows);
  for (int i = 0; i < num_rows; ++i) {
    data[i] = static_cast<float>(i);
  }
  data[num_rows / 2] = nanf;  // a single NaN in a middle fragment
  column_wrapper<float> col(data.begin(), data.end());
  auto const expected = table_view{{col}};

  auto const filepath = temp_env->get_temp_filepath("FloatingPointNaNStatsFragments.parquet");
  cudf::io::parquet_writer_options const out_opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, expected);
  cudf::io::write_parquet(out_opts);

  auto const source = cudf::io::datasource::create(filepath);
  cudf::io::parquet::FileMetaData fmd;
  read_footer(source, &fmd);

  ASSERT_EQ(fmd.row_groups.size(), 1);
  auto const stats = get_statistics(fmd.row_groups[0].columns[0]);
  EXPECT_FALSE(stats.min_value.has_value());
  EXPECT_FALSE(stats.max_value.has_value());
}

TEST_F(ParquetWriterTest, FloatingPointWithNaNStatsOmittedNested)
{
  // NaN detection must reach a float leaf nested in a LIST column (NVIDIA/cudf#22817).
  auto constexpr nanf = std::numeric_limits<float>::quiet_NaN();
  cudf::test::lists_column_wrapper<float> list_col{{1.0f, nanf, 3.0f}, {4.0f, 5.0f}};
  auto const expected = table_view{{list_col}};

  auto const filepath = temp_env->get_temp_filepath("FloatingPointNaNStatsNested.parquet");
  cudf::io::parquet_writer_options const out_opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, expected);
  cudf::io::write_parquet(out_opts);

  auto const source = cudf::io::datasource::create(filepath);
  cudf::io::parquet::FileMetaData fmd;
  read_footer(source, &fmd);

  // the leaf float column (list element) contains a NaN -> min/max omitted
  auto const stats = get_statistics(fmd.row_groups[0].columns[0]);
  EXPECT_FALSE(stats.min_value.has_value());
  EXPECT_FALSE(stats.max_value.has_value());
}

TEST_F(ParquetWriterTest, FloatingPointNaNInfStatistics)
{
  auto const nan   = std::numeric_limits<double>::quiet_NaN();
  auto const inf   = std::numeric_limits<double>::infinity();
  auto const nan_f = std::numeric_limits<float>::quiet_NaN();
  auto const inf_f = std::numeric_limits<float>::infinity();

  column_wrapper<double> finite_col{{1.0, 2.0, 3.0, 4.0}};
  column_wrapper<double> mixed_col{{1.0, nan, 3.0, 4.0}};
  column_wrapper<double> all_nan_col{{nan, nan, nan, nan}};
  column_wrapper<float> all_nan_f_col{{nan_f, nan_f, nan_f, nan_f}};
  column_wrapper<double> pos_inf_col{{inf, inf, inf, inf}};
  column_wrapper<double> neg_inf_col{{-inf, -inf, -inf, -inf}};
  column_wrapper<float> pos_inf_f_col{{inf_f, inf_f, inf_f, inf_f}};
  column_wrapper<double> null_col({1.0, 2.0, 3.0, 4.0}, cudf::test::iterators::all_nulls());
  // Page 0 is all NaN, page 1 is +/-Inf (max_page_fragment_size=2, max_page_size_rows=2 below)
  column_wrapper<double> page_mixed_col{{nan, nan, inf, -inf}};
  table_view const expected({finite_col,
                             mixed_col,
                             all_nan_col,
                             all_nan_f_col,
                             pos_inf_col,
                             neg_inf_col,
                             pos_inf_f_col,
                             null_col,
                             page_mixed_col});

  auto const filepath = temp_env->get_temp_filepath("FloatingPointNaNInfStats.parquet");
  cudf::io::parquet_writer_options const out_opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, expected)
      .stats_level(cudf::io::statistics_freq::STATISTICS_COLUMN)
      .max_page_fragment_size(2)
      .max_page_size_rows(2);
  cudf::io::write_parquet(out_opts);

  auto const source = cudf::io::datasource::create(filepath);
  cudf::io::parquet::FileMetaData fmd;
  read_footer(source, &fmd);
  ASSERT_EQ(fmd.row_groups.size(), 1ul);
  ASSERT_EQ(fmd.row_groups[0].columns.size(), expected.num_columns());

  auto expect_double = [](std::optional<std::vector<uint8_t>> const& bytes, double expected) {
    ASSERT_TRUE(bytes.has_value());
    ASSERT_EQ(bytes->size(), sizeof(double));
    double value;
    std::memcpy(&value, bytes->data(), sizeof(double));
    EXPECT_EQ(value, expected);
  };
  auto expect_float = [](std::optional<std::vector<uint8_t>> const& bytes, float expected) {
    ASSERT_TRUE(bytes.has_value());
    ASSERT_EQ(bytes->size(), sizeof(float));
    float value;
    std::memcpy(&value, bytes->data(), sizeof(float));
    EXPECT_EQ(value, expected);
  };

  // Pure finite values: exact bounds
  auto const& finite_stats = get_statistics(fmd.row_groups[0].columns[0]);
  expect_double(finite_stats.min_value, 1.0);
  expect_double(finite_stats.max_value, 4.0);

  // Any NaN in a Parquet column omits min/max (PARQUET-1246)
  auto const& mixed_stats = get_statistics(fmd.row_groups[0].columns[1]);
  EXPECT_FALSE(mixed_stats.min_value.has_value());
  EXPECT_FALSE(mixed_stats.max_value.has_value());

  // All NaN (double and float): min/max must be omitted
  auto const& all_nan_stats = get_statistics(fmd.row_groups[0].columns[2]);
  EXPECT_FALSE(all_nan_stats.min_value.has_value());
  EXPECT_FALSE(all_nan_stats.max_value.has_value());
  auto const& all_nan_f_stats = get_statistics(fmd.row_groups[0].columns[3]);
  EXPECT_FALSE(all_nan_f_stats.min_value.has_value());
  EXPECT_FALSE(all_nan_f_stats.max_value.has_value());

  // Pure infinities: bounds must be the infinities, not the finite reduction identities
  auto const& pos_inf_stats = get_statistics(fmd.row_groups[0].columns[4]);
  expect_double(pos_inf_stats.min_value, inf);
  expect_double(pos_inf_stats.max_value, inf);
  auto const& neg_inf_stats = get_statistics(fmd.row_groups[0].columns[5]);
  expect_double(neg_inf_stats.min_value, -inf);
  expect_double(neg_inf_stats.max_value, -inf);
  auto const& pos_inf_f_stats = get_statistics(fmd.row_groups[0].columns[6]);
  expect_float(pos_inf_f_stats.min_value, inf_f);
  expect_float(pos_inf_f_stats.max_value, inf_f);

  // Pure infinities have no NaN, so unlike page_mixed_col below they still get a column index,
  // with every page's bounds and nan_count reflecting the infinity rather than the finite
  // reduction identity.
  auto const expect_double_bytes = [](std::vector<uint8_t> const& bytes, double expected) {
    ASSERT_EQ(bytes.size(), sizeof(double));
    double value;
    std::memcpy(&value, bytes.data(), sizeof(double));
    EXPECT_EQ(value, expected);
  };
  auto const pos_inf_column_index = read_column_index(source, fmd.row_groups[0].columns[4]);
  ASSERT_GT(pos_inf_column_index.min_values.size(), 0u);
  ASSERT_EQ(pos_inf_column_index.min_values.size(), pos_inf_column_index.max_values.size());
  for (std::size_t page = 0; page < pos_inf_column_index.min_values.size(); ++page) {
    expect_double_bytes(pos_inf_column_index.min_values[page], inf);
    expect_double_bytes(pos_inf_column_index.max_values[page], inf);
  }
  ASSERT_TRUE(pos_inf_column_index.nan_counts.has_value());
  for (auto const nan_count : *pos_inf_column_index.nan_counts) {
    EXPECT_EQ(nan_count, 0);
  }

  // All null: min/max omitted
  auto const& null_stats = get_statistics(fmd.row_groups[0].columns[7]);
  EXPECT_FALSE(null_stats.min_value.has_value());
  EXPECT_FALSE(null_stats.max_value.has_value());

  // Page 0 (all NaN) merged with page 1 (+/-Inf): NaN in the column omits chunk min/max
  auto const& page_mixed_stats = get_statistics(fmd.row_groups[0].columns[8]);
  EXPECT_FALSE(page_mixed_stats.min_value.has_value());
  EXPECT_FALSE(page_mixed_stats.max_value.has_value());

  // Verify the column actually spans two pages so the assertion above exercises a page merge.
  auto const page_mixed_offset_index = read_offset_index(source, fmd.row_groups[0].columns[8]);
  ASSERT_EQ(page_mixed_offset_index.page_locations.size(), 2u);

  // A NaN-only page (page 0) disables the column index for the whole chunk, even though page 1
  // (+/-Inf, no NaN) would otherwise have valid min/max/nan_count of its own.
  EXPECT_EQ(fmd.row_groups[0].columns[8].column_index_length, 0);
}

TEST_F(ParquetWriterTest, CheckColumnIndexTruncation)
{
  struct truncation_case {
    char const* value;
    char const* min;
    char const* max;  // nullptr: the max is dropped and the chunk has no column index
    bool is_exact;    // whether the min (and max if any) are not truncated
  };

  // NOTE: UTF8 min is initialized with 0xf7bfbfbf. Binary values larger
  // than that will not become minimum value (when written as UTF-8).
  constexpr auto cases = std::to_array<truncation_case>(
    {// in-range 7 bit
     {"yyyyyyyyy", "yyyyyyyy", "yyyyyyyz", false},
     // max 7 bit. no valid max, since a byte past 0x7f would not be UTF-8
     {"\x7f\x7f\x7f\x7f\x7f\x7f\x7f\x7f\x7f", "\x7f\x7f\x7f\x7f\x7f\x7f\x7f\x7f", nullptr, false},
     // 0x7e is the largest 7 bit byte that can be incremented
     {"~~~~~~~~~", "~~~~~~~~", "~~~~~~~\x7f", false},
     // max binary. no valid max, and the min is the sentinel so is not exact
     {"\xff\xff\xff\xff\xff\xff\xff\xff\xff", "\xf7\xbf\xbf\xbf", nullptr, false},
     // in-range 2-byte UTF8 (U+00E9)
     {"ééééé", "éééé", "éééê", false},
     // exactly the truncate length, so not truncated
     {"éééé", "éééé", "éééé", true},
     // max 2-byte UTF8 (U+07FF). no valid max
     {"߿߿߿߿߿", "߿߿߿߿", nullptr, false},
     // U+00BF carries into its 2-byte lead, keeping the reset continuation byte
     {"aaaaa\xc2\xbf\xc2\xbf", "aaaaa\xc2\xbf", "aaaaa\xc3\x80", false},
     // in-range 3-byte UTF8 (U+0800)
     {"ࠀࠀࠀ", "ࠀࠀ", "ࠀࠁ", false},
     // U+0FFF carries into its 3-byte lead
     {"aa\xe0\xbf\xbf\xe0\xbf\xbfx",
      "aa\xe0\xbf\xbf\xe0\xbf\xbf",
      "aa\xe0\xbf\xbf\xe1\x80\x80",
      false},
     // U+CFFF carries into its 3-byte lead, giving the valid U+D000
     {"aa\xec\xbf\xbf\xec\xbf\xbfx",
      "aa\xec\xbf\xbf\xec\xbf\xbf",
      "aa\xec\xbf\xbf\xed\x80\x80",
      false},
     // max 3-byte UTF8 (U+FFFF). no valid max
     {"\xef\xbf\xbf\xef\xbf\xbf\xef\xbf\xbf", "\xef\xbf\xbf\xef\xbf\xbf", nullptr, false},
     // in-range 4-byte UTF8 (U+10000)
     {"𐀀𐀀𐀀", "𐀀𐀀", "𐀀𐀁", false},
     // U+FFFFF carries into its 4-byte lead, giving the valid U+100000
     {"\xf3\xbf\xbf\xbf\xf3\xbf\xbf\xbfx",
      "\xf3\xbf\xbf\xbf\xf3\xbf\xbf\xbf",
      "\xf3\xbf\xbf\xbf\xf4\x80\x80\x80",
      false},
     // max unicode (U+10FFFF). no valid max, since incrementing goes past U+10FFFF
     {"\xf4\x8f\xbf\xbf\xf4\x8f\xbf\xbf\xf4\x8f\xbf\xbf",
      "\xf4\x8f\xbf\xbf\xf4\x8f\xbf\xbf",
      nullptr,
      false},
     // U+10FFFF after ASCII. the character that goes past U+10FFFF is dropped
     {"ab\xf4\x8f\xbf\xbf\xf4\x8f\xbf\xbf", "ab\xf4\x8f\xbf\xbf", "ac", false},
     // max 4-byte UTF8 (U+1FFFFF). no valid max, and the min is the sentinel so is not exact
     {"\xf7\xbf\xbf\xbf\xf7\xbf\xbf\xbf\xf7\xbf\xbf\xbf", "\xf7\xbf\xbf\xbf", nullptr, false},
     // max 2-byte UTF8 (U+07FF) after ASCII. the overflowed character is dropped rather than left
     // as overlong "\xc0\x80"
     {"aaaaaa\xdf\xbf\xdf\xbf", "aaaaaa\xdf\xbf", "aaaaab", false},
     // several overflowed characters dropped, then a carry into a 2-byte character
     {"a\xc3\xa9\xdf\xbf\xdf\xbf\xdf\xbf", "a\xc3\xa9\xdf\xbf\xdf\xbf", "a\xc3\xaa", false},
     // U+D7FF after ASCII. incrementing skips the surrogates U+D800-U+DFFF to U+E000
     {"aaaaa\xed\x9f\xbf\xed\x9f\xbf", "aaaaa\xed\x9f\xbf", "aaaaa\xee\x80\x80", false},
     // U+D7FF with no ASCII byte to fall back on
     {"\xc3\xa9\xed\x9f\xbf\xed\x9f\xbf\xed\x9f\xbf",
      "\xc3\xa9\xed\x9f\xbf\xed\x9f\xbf",
      "\xc3\xa9\xed\x9f\xbf\xee\x80\x80",
      false},
     // a surrogate already in the input falls back to incrementing the last ASCII byte
     {"a\xed\xa0\x80x\xc3\xa9\xc3\xa9", "a\xed\xa0\x80x\xc3\xa9", "a\xed\xa0\x80y", false}});

  // truncate length shorter than the first character. the min is empty and there is no valid max
  constexpr auto short_cases = std::to_array<truncation_case>({{"𐀀𐀀", "", nullptr, false}});

  auto const as_string = [](auto const& bytes) { return std::string(bytes.begin(), bytes.end()); };
  auto const check     = [&](std::span<truncation_case const> test_cases,
                         int32_t truncate_length,
                         cudf::io::statistics_freq stats_level) {
    SCOPED_TRACE("truncate_length=" + std::to_string(truncate_length) +
                 ", stats_level=" + std::to_string(static_cast<int>(stats_level)));
    std::vector<std::unique_ptr<column>> cols;
    for (auto const& tc : test_cases) {
      cols.push_back(column_wrapper<cudf::string_view>{tc.value}.release());
    }
    auto const expected = std::make_unique<table>(std::move(cols));

    auto const filepath = temp_env->get_temp_filepath("CheckColumnIndexTruncation.parquet");
    cudf::io::write_parquet(
      cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, expected->view())
        .stats_level(stats_level)
        .column_index_truncate_length(truncate_length)
        .statistics_truncate_length(truncate_length));

    // A round trip read checks that no chunk or page statistics overflowed their reserved space
    auto const result = cudf::io::read_parquet(
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath}));
    CUDF_TEST_EXPECT_TABLES_EQUAL(expected->view(), result.tbl->view());

    auto const source = cudf::io::datasource::create(filepath);
    cudf::io::parquet::FileMetaData fmd;
    read_footer(source, &fmd);
    ASSERT_EQ(fmd.row_groups.size(), 1);

    auto const& rg = fmd.row_groups[0];
    for (size_t c = 0; c < rg.columns.size(); c++) {
      SCOPED_TRACE("column=" + std::to_string(c));
      auto const& tc    = test_cases[c];
      auto const& chunk = rg.columns[c];
      auto const stats  = get_statistics(chunk);

      // the chunk statistics are truncated the same way as the column index
      ASSERT_TRUE(stats.min_value.has_value());
      EXPECT_EQ(as_string(stats.min_value.value()), tc.min);
      ASSERT_TRUE(stats.is_min_value_exact.has_value());
      EXPECT_EQ(stats.is_min_value_exact.value(), tc.is_exact);

      if (tc.max == nullptr) {
        EXPECT_FALSE(stats.max_value.has_value());
        EXPECT_FALSE(stats.is_max_value_exact.has_value());
        EXPECT_EQ(chunk.column_index_length, 0);
        continue;
      }
      ASSERT_TRUE(stats.max_value.has_value());
      EXPECT_EQ(as_string(stats.max_value.value()), tc.max);
      ASSERT_TRUE(stats.is_max_value_exact.has_value());
      EXPECT_EQ(stats.is_max_value_exact.value(), tc.is_exact);

      // check that truncated values == expected
      if (stats_level == cudf::io::statistics_freq::STATISTICS_COLUMN) {
        auto const ci = read_column_index(source, chunk);
        EXPECT_EQ(as_string(ci.min_values[0]), tc.min);
        EXPECT_EQ(as_string(ci.max_values[0]), tc.max);
      }
    }
  };

  for (auto const stats_level :
       {cudf::io::statistics_freq::STATISTICS_COLUMN, cudf::io::statistics_freq::STATISTICS_PAGE}) {
    check(cases, 8, stats_level);
    check(short_cases, 2, stats_level);
  }
}

TEST_F(ParquetWriterTest, TruncatedColumnIndexBoundaryOrder)
{
  // Page maxes "a\u07FF\u07FF" and "a\u0800x" ascend but are truncated to "b" and "a\u0801", which
  // do not, so the column index must not be marked ascending
  column_wrapper<cudf::string_view> col{"a\xdf\xbf\xdf\xbf", "a\xe0\xa0\x80x"};
  auto const expected = table_view{{col}};

  auto const filepath = temp_env->get_temp_filepath("TruncatedColumnIndexBoundaryOrder.parquet");
  cudf::io::write_parquet(
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, expected)
      .stats_level(cudf::io::statistics_freq::STATISTICS_COLUMN)
      .column_index_truncate_length(4)
      .max_page_size_rows(1)
      .max_page_fragment_size(1));

  auto const source = cudf::io::datasource::create(filepath);
  cudf::io::parquet::FileMetaData fmd;
  read_footer(source, &fmd);
  auto const ci = read_column_index(source, fmd.row_groups[0].columns[0]);
  ASSERT_EQ(ci.max_values.size(), 2);
  EXPECT_EQ(ci.boundary_order, cudf::io::parquet::BoundaryOrder::UNORDERED);
}

TEST_F(ParquetWriterTest, TruncatedStatisticsLengths)
{
  // Long strings with two rows per page and four per row group, written with various statistics
  // and column index truncate lengths. The second row group's max ("\x7f"s) cannot be truncated to
  // a valid upper bound, so it is dropped from the chunk statistics when truncated, and the column
  // index keeps it in full if it fits `statistics_truncate_length`, else is omitted for the chunk.
  auto constexpr str_bytes = 100;
  std::vector<std::string> strings;
  for (auto const c : {'a', 'b', 'c', 'd', 'e', 'f', '\x7f', '\x7f'}) {
    strings.emplace_back(str_bytes, c);
  }
  column_wrapper<cudf::string_view> col(strings.begin(), strings.end());
  auto const expected = table_view{{col}};

  struct config {
    cudf::io::statistics_freq stats_level;
    int32_t stats_length;
    int32_t column_index_length;
    bool has_column_index;  // whether the second row group has a column index
  };
  auto constexpr page   = cudf::io::statistics_freq::STATISTICS_PAGE;
  auto constexpr column = cudf::io::statistics_freq::STATISTICS_COLUMN;
  for (auto const& [stats_level, stats_length, column_index_length, has_column_index] :
       {config{page, 64, 64, false},
        config{page, 0, 64, false},
        config{column, cudf::io::default_statistics_truncate_length, 8, true},
        config{column, 8, 64, false}}) {
    SCOPED_TRACE("stats_level=" + std::to_string(static_cast<int>(stats_level)) +
                 ", stats_length=" + std::to_string(stats_length) +
                 ", column_index_length=" + std::to_string(column_index_length));
    auto const filepath = temp_env->get_temp_filepath("TruncatedStatisticsLengths.parquet");
    cudf::io::write_parquet(
      cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, expected)
        .stats_level(stats_level)
        .statistics_truncate_length(stats_length)
        .column_index_truncate_length(column_index_length)
        .row_group_size_rows(4)
        .max_page_size_rows(2)
        .max_page_fragment_size(2));

    // A round trip read checks that no statistics overflowed the space reserved for them
    auto const result = cudf::io::read_parquet(
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath}));
    CUDF_TEST_EXPECT_TABLES_EQUAL(expected, result.tbl->view());

    // Chunk min/max are truncated to `stats_length` (0 = no truncation) and exact if not truncated
    auto const source = cudf::io::datasource::create(filepath);
    cudf::io::parquet::FileMetaData fmd;
    read_footer(source, &fmd);
    auto const is_truncated = stats_length != 0 and stats_length < str_bytes;
    auto const stats_bytes  = is_truncated ? stats_length : str_bytes;
    for (auto const& rg : fmd.row_groups) {
      auto const& stats = get_statistics(rg.columns[0]);
      EXPECT_EQ(stats.min_value->size(), stats_bytes);
      EXPECT_EQ(stats.is_min_value_exact.value(), not is_truncated);
    }
    EXPECT_EQ(get_statistics(fmd.row_groups[0].columns[0]).max_value->size(), stats_bytes);
    EXPECT_EQ(get_statistics(fmd.row_groups[1].columns[0]).max_value.has_value(), not is_truncated);

    // Column index bounds are truncated to `column_index_length`
    if (stats_level == column) {
      auto const ci = read_column_index(source, fmd.row_groups[0].columns[0]);
      EXPECT_EQ(ci.min_values[0].size(), column_index_length);
      EXPECT_EQ(fmd.row_groups[1].columns[0].column_index_length > 0, has_column_index);
    }
  }
}

TEST_F(ParquetWriterTest, BinaryColumnIndexTruncation)
{
  std::array<std::vector<uint8_t>, 3> truncated_min{
    {{0xfe, 0xfe, 0xfe, 0xfe, 0xfe, 0xfe, 0xfe, 0xfe},
     {0xfe, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff},
     {0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff}}};

  // nullopt: the max is dropped from the chunk statistics and the chunk has no column index
  std::array<std::optional<std::vector<uint8_t>>, 3> truncated_max{
    {std::vector<uint8_t>{0xfe, 0xfe, 0xfe, 0xfe, 0xfe, 0xfe, 0xfe, 0xff},
     std::vector<uint8_t>{0xff},
     std::nullopt}};

  cudf::test::lists_column_wrapper<uint8_t> col0{
    {0xfe, 0xfe, 0xfe, 0xfe, 0xfe, 0xfe, 0xfe, 0xfe, 0xfe}};
  cudf::test::lists_column_wrapper<uint8_t> col1{
    {0xfe, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff}};
  cudf::test::lists_column_wrapper<uint8_t> col2{
    {0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff}};

  auto expected = table_view{{col0, col1, col2}};

  cudf::io::table_input_metadata output_metadata(expected);
  output_metadata.column_metadata[0].set_name("col_binary0").set_output_as_binary(true);
  output_metadata.column_metadata[1].set_name("col_binary1").set_output_as_binary(true);
  output_metadata.column_metadata[2].set_name("col_binary2").set_output_as_binary(true);

  auto const filepath = temp_env->get_temp_filepath("BinaryColumnIndexTruncation.parquet");
  cudf::io::parquet_writer_options out_opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, expected)
      .metadata(std::move(output_metadata))
      .stats_level(cudf::io::statistics_freq::STATISTICS_COLUMN)
      .column_index_truncate_length(8)
      .statistics_truncate_length(8);
  cudf::io::write_parquet(out_opts);

  auto const source = cudf::io::datasource::create(filepath);
  cudf::io::parquet::FileMetaData fmd;

  read_footer(source, &fmd);

  for (size_t r = 0; r < fmd.row_groups.size(); r++) {
    auto const& rg = fmd.row_groups[r];
    for (size_t c = 0; c < rg.columns.size(); c++) {
      auto const& chunk = rg.columns[c];
      auto const stats  = get_statistics(chunk);

      // the chunk statistics are truncated the same way as the column index
      ASSERT_TRUE(stats.min_value.has_value());
      EXPECT_EQ(stats.min_value.value(), truncated_min[c]);
      EXPECT_FALSE(stats.is_min_value_exact.value());
      EXPECT_EQ(stats.max_value, truncated_max[c]);
      if (not truncated_max[c].has_value()) {
        EXPECT_FALSE(stats.is_max_value_exact.has_value());
        EXPECT_EQ(chunk.column_index_length, 0);
        continue;
      }
      EXPECT_FALSE(stats.is_max_value_exact.value());

      // check that truncated values == expected
      auto const ci = read_column_index(source, chunk);
      EXPECT_EQ(ci.min_values[0], truncated_min[c]);
      EXPECT_EQ(ci.max_values[0], truncated_max[c].value());
    }
  }
}

TEST_F(ParquetWriterTest, ByteArrayStats)
{
  // check that byte array min and max statistics are written as expected. If a byte array is
  // written as a string, max utf8 is 0xf7bfbfbf and so the minimum value will be set to that value
  // instead of a potential minimum higher than that.
  std::vector<uint8_t> expected_col0_min{0xf0};
  std::vector<uint8_t> expected_col0_max{0xf0, 0xf5, 0xf5};
  std::vector<uint8_t> expected_col1_min{0xfe, 0xfe, 0xfe};
  std::vector<uint8_t> expected_col1_max{0xfe, 0xfe, 0xfe};

  cudf::test::lists_column_wrapper<uint8_t> list_int_col0{
    {0xf0}, {0xf0, 0xf5, 0xf3}, {0xf0, 0xf5, 0xf5}};
  cudf::test::lists_column_wrapper<uint8_t> list_int_col1{
    {0xfe, 0xfe, 0xfe}, {0xfe, 0xfe, 0xfe}, {0xfe, 0xfe, 0xfe}};

  auto expected = table_view{{list_int_col0, list_int_col1}};
  cudf::io::table_input_metadata output_metadata(expected);
  output_metadata.column_metadata[0].set_name("col_binary0").set_output_as_binary(true);
  output_metadata.column_metadata[1].set_name("col_binary1").set_output_as_binary(true);

  auto filepath = temp_env->get_temp_filepath("ByteArrayStats.parquet");
  cudf::io::parquet_writer_options out_opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, expected)
      .metadata(std::move(output_metadata));
  cudf::io::write_parquet(out_opts);

  cudf::io::parquet_reader_options in_opts =
    cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
      .set_column_schema({{}, {}});
  auto result = cudf::io::read_parquet(in_opts);

  auto source = cudf::io::datasource::create(filepath);
  cudf::io::parquet::FileMetaData fmd;

  read_footer(source, &fmd);

  EXPECT_EQ(fmd.schema[1].type, cudf::io::parquet::Type::BYTE_ARRAY);
  EXPECT_EQ(fmd.schema[2].type, cudf::io::parquet::Type::BYTE_ARRAY);

  auto const stats0 = get_statistics(fmd.row_groups[0].columns[0]);
  auto const stats1 = get_statistics(fmd.row_groups[0].columns[1]);

  EXPECT_EQ(expected_col0_min, stats0.min_value);
  EXPECT_EQ(expected_col0_max, stats0.max_value);
  EXPECT_EQ(expected_col1_min, stats1.min_value);
  EXPECT_EQ(expected_col1_max, stats1.max_value);
}

TEST_F(ParquetWriterTest, SingleValueDictionaryTest)
{
  constexpr unsigned int expected_bits = 1;
  constexpr unsigned int nrows         = 1'000'000U;

  auto elements = cudf::detail::make_counting_transform_iterator(
    0, [](auto i) { return "a unique string value suffixed with 1"; });
  auto const col0     = cudf::test::strings_column_wrapper(elements, elements + nrows);
  auto const expected = table_view{{col0}};

  auto const filepath = temp_env->get_temp_filepath("SingleValueDictionaryTest.parquet");
  // set row group size so that there will be only one row group
  // no compression so we can easily read page data
  cudf::io::parquet_writer_options out_opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, expected)
      .compression(cudf::io::compression_type::NONE)
      .stats_level(cudf::io::statistics_freq::STATISTICS_COLUMN)
      .row_group_size_rows(nrows);
  cudf::io::write_parquet(out_opts);

  cudf::io::parquet_reader_options default_in_opts =
    cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath});
  auto const result = cudf::io::read_parquet(default_in_opts);

  CUDF_TEST_EXPECT_TABLES_EQUAL(expected, result.tbl->view());

  // make sure dictionary was used
  auto const source = cudf::io::datasource::create(filepath);
  cudf::io::parquet::FileMetaData fmd;

  read_footer(source, &fmd);
  auto used_dict = [&fmd]() {
    for (auto enc : fmd.row_groups[0].columns[0].meta_data.encodings) {
      if (enc == cudf::io::parquet::Encoding::PLAIN_DICTIONARY or
          enc == cudf::io::parquet::Encoding::RLE_DICTIONARY) {
        return true;
      }
    }
    return false;
  };
  EXPECT_TRUE(used_dict());

  // and check that the correct number of bits was used
  auto const oi    = read_offset_index(source, fmd.row_groups[0].columns[0]);
  auto const nbits = read_dict_bits(source, oi.page_locations[0]);
  EXPECT_EQ(nbits, expected_bits);
}

TEST_F(ParquetWriterTest, VariableBitWidthDictEncoding)
{
  constexpr auto num_rows          = 100'000;
  constexpr auto num_pages         = 10;
  constexpr auto page_size         = num_rows / num_pages;
  constexpr auto freq_pages        = num_pages - 2;
  constexpr auto cardinality       = 64'000;
  constexpr auto frequent_set_size = 64;

  auto const filepath = temp_env->get_temp_filepath("VariableBitWidthDictEncoding.parquet");
  {
    std::mt19937 rng{0xACAD1A};
    using ColumnType = cudf::test::fixed_width_column_wrapper<int64_t>;

    // Hot pages contain values in [0, frequent_set_size - 1], (first `freq_pages` pages in the
    // chunk). Rare pages contain values in [frequent_set_size, cardinality - 1], (last `num_pages -
    // freq_pages` pages in the chunk)
    std::uniform_int_distribution<int64_t> freq_dist(0, frequent_set_size - 1);
    std::uniform_int_distribution<int64_t> rare_dist(frequent_set_size, cardinality - 1);
    auto constexpr threshold = freq_pages * page_size;
    auto values              = std::vector<int64_t>{};
    values.reserve(num_rows);
    std::transform(
      cuda::counting_iterator(0),
      cuda::counting_iterator(num_rows),
      std::back_inserter(values),
      [&](auto row_idx) { return row_idx < threshold ? freq_dist(rng) : rare_dist(rng); });
    auto const col = ColumnType(values.begin(), values.end());

    auto writer_opts =
      cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, table_view{{col}})
        .compression(cudf::io::compression_type::NONE)              // No compression
        .stats_level(cudf::io::statistics_freq::STATISTICS_COLUMN)  // Write page index
        .dictionary_policy(cudf::io::dictionary_policy::ALWAYS)     // Always dictionary encode
        .row_group_size_rows(num_rows)                              // Single row group only
        .max_page_size_rows(page_size)               // Max page size is set to the page size
        .max_page_size_bytes(std::size_t{64} << 20)  // Unlimited page size
        .build();
    cudf::io::write_parquet(writer_opts);
  }

  auto datasource = cudf::io::datasource::create(filepath);

  // Extract dictionary bit width for each data page from page index
  std::vector<int> page_dict_bits;
  {
    // Read file metadata
    cudf::io::parquet::FileMetaData file_metadata;
    read_footer(datasource, &file_metadata);

    // Check dictionary encoded pages
    auto const& colchunk = file_metadata.row_groups.front().columns.front();
    EXPECT_TRUE(std::any_of(colchunk.meta_data.encodings.begin(),
                            colchunk.meta_data.encodings.end(),
                            [](auto const encoding) {
                              return encoding == cudf::io::parquet::Encoding::PLAIN_DICTIONARY or
                                     encoding == cudf::io::parquet::Encoding::RLE_DICTIONARY;
                            }));

    auto const oi = read_offset_index(datasource, colchunk);
    page_dict_bits.reserve(oi.page_locations.size());
    std::transform(oi.page_locations.begin(),
                   oi.page_locations.end(),
                   std::back_inserter(page_dict_bits),
                   [&datasource](auto const& page_location) {
                     return read_dict_bits(datasource, page_location);
                   });

    // Check page count
    EXPECT_EQ(oi.page_locations.size(), static_cast<std::size_t>(num_pages));
  }

  // Checks
  {
    // Check min and max bit widths
    auto const [min_bits_iter, max_bits_iter] = std::ranges::minmax_element(page_dict_bits);
    auto const chunk_wide_max_bits            = std::bit_width<uint32_t>(cardinality - 1);
    auto const frequent_max_bits              = std::bit_width<uint32_t>(frequent_set_size - 1);

    ASSERT_FALSE(page_dict_bits.empty());
    EXPECT_GT(*min_bits_iter, 1);
    EXPECT_GT(*max_bits_iter, frequent_max_bits);
    EXPECT_LE(*max_bits_iter, chunk_wide_max_bits);

    // Check expected number of freq and rare pages
    // TODO(mh): Race-dependent checks. Enable these along with cuDF PR #22323.

    // auto const total_page_count = static_cast<int>(page_dict_bits.size());
    // auto const freq_page_count  = static_cast<int>(
    //   std::ranges::count_if(page_dict_bits, [&](int nbits) { return nbits <= frequent_max_bits;
    //   }));
    // EXPECT_EQ(freq_page_count, freq_pages);
    // EXPECT_EQ(total_page_count - freq_page_count, num_pages - freq_pages);
  }
}

TEST_F(ParquetWriterTest, DictionaryPageSizeBound)
{
  // The dictionary index page size bound must cover the padding of the last bit-packed run

  constexpr int page_size = 20'000;

  // Bit width, rows in the last page as indices past the base values, and nullability
  using test_case = std::tuple<int, std::vector<int>, bool>;
  // The tail holds fresh values so that the last page is the only one at the full bit width. The
  // second case ends in repeat runs of 2 values (13 is the smallest width where they are used)
  // before the final bit-packed run.
  for (auto const& [bit_width, tail, nullable] : {test_case{11, {0}, false},
                                                  test_case{13, {0, 0, 1, 1, 2, 2, 3}, false},
                                                  test_case{15, {0}, true}}) {
    SCOPED_TRACE("bit_width=" + std::to_string(bit_width));

    // Base rows fill whole pages and repeat each value ~3 times, or the dictionary is dropped as
    // not smaller than plain encoding.
    auto const num_distinct = (1 << bit_width) - 1 - (*std::ranges::max_element(tail) + 1);
    auto const num_base     = cuda::round_up(3 * num_distinct, page_size);
    std::vector<int64_t> values;
    values.reserve(num_base + tail.size());
    std::ranges::copy(std::views::iota(0, num_base) |
                        std::views::transform([&](int i) { return int64_t{i % num_distinct}; }),
                      std::back_inserter(values));
    std::ranges::transform(
      tail, std::back_inserter(values), [&](int t) { return int64_t{num_distinct + t}; });

    auto const col =
      nullable
        ? cudf::test::fixed_width_column_wrapper<int64_t>(values.begin(), values.end(), no_nulls())
        : cudf::test::fixed_width_column_wrapper<int64_t>(values.begin(), values.end());
    auto const expected = table_view{{col}};

    auto const filepath = temp_env->get_temp_filepath("DictionaryPageSizeBound.parquet");
    auto writer_opts =
      cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, expected)
        .compression(cudf::io::compression_type::NONE)
        .stats_level(cudf::io::statistics_freq::STATISTICS_COLUMN)  // Write page index
        .dictionary_policy(cudf::io::dictionary_policy::ALWAYS)
        // Pages only break at fragment boundaries, so the last page holds just the tail
        .max_page_size_rows(page_size)
        .max_page_fragment_size(page_size / 4)
        // Keep all rows in one chunk with a dictionary
        .row_group_size_rows(std::numeric_limits<cudf::size_type>::max())
        .row_group_size_bytes(std::numeric_limits<size_t>::max())
        .build();
    cudf::io::write_parquet(writer_opts);

    auto datasource = cudf::io::datasource::create(filepath);
    cudf::io::parquet::FileMetaData file_metadata;
    read_footer(datasource, &file_metadata);
    auto const oi = read_offset_index(datasource, file_metadata.row_groups.front().columns.front());
    // `read_dict_bits` reads the first data byte, which is the bit width only without def levels
    if (!nullable) { EXPECT_EQ(read_dict_bits(datasource, oi.page_locations.back()), bit_width); }

    auto const result = cudf::io::read_parquet(
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{datasource.get()}));
    CUDF_TEST_EXPECT_TABLES_EQUAL(expected, result.tbl->view());
  }
}

TEST_F(ParquetWriterTest, DefinitionLevelPageSizeBound)
{
  // The def level page size bound must cover the padding of the last bit-packed run

  constexpr int num_rows = 9;
  constexpr int depth    = 31;  // Max def level 32, so levels take 6 bits

  // Nullable int32 leaf wrapped in `depth` nullable structs
  std::unique_ptr<cudf::column> col =
    cudf::test::fixed_width_column_wrapper<int32_t>(
      cuda::counting_iterator(0), cuda::counting_iterator(num_rows), no_nulls())
      .release();
  for (int i = 0; i < depth; ++i) {
    std::vector<std::unique_ptr<cudf::column>> children;
    children.push_back(std::move(col));
    col = cudf::make_structs_column(num_rows,
                                    std::move(children),
                                    0,
                                    cudf::create_null_mask(num_rows, cudf::mask_state::ALL_VALID));
  }
  auto const expected = table_view{{col->view()}};

  std::vector<char> buffer;
  // The last page has a single row. V1 headers prefix the levels with their length, which the
  // bound must also cover.
  auto writer_opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{&buffer}, expected)
      .max_page_size_rows(8)
      .max_page_fragment_size(8)
      .write_v2_headers(false)
      .build();
  cudf::io::write_parquet(writer_opts);

  auto const result = cudf::io::read_parquet(cudf::io::parquet_reader_options::builder(
    cudf::io::source_info{cudf::host_span<std::byte const>(
      reinterpret_cast<std::byte const*>(buffer.data()), buffer.size())}));
  CUDF_TEST_EXPECT_TABLES_EQUAL(expected, result.tbl->view());
}

TEST_F(ParquetWriterTest, DictionaryNeverTest)
{
  constexpr unsigned int nrows = 1'000U;

  // only one value, so would normally use dictionary
  auto elements = cudf::detail::make_counting_transform_iterator(
    0, [](auto i) { return "a unique string value suffixed with 1"; });
  auto const col0     = cudf::test::strings_column_wrapper(elements, elements + nrows);
  auto const expected = table_view{{col0}};

  auto const filepath = temp_env->get_temp_filepath("DictionaryNeverTest.parquet");
  // no compression so we can easily read page data
  cudf::io::parquet_writer_options out_opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, expected)
      .compression(cudf::io::compression_type::NONE)
      .dictionary_policy(cudf::io::dictionary_policy::NEVER);
  cudf::io::write_parquet(out_opts);

  cudf::io::parquet_reader_options default_in_opts =
    cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath});
  auto const result = cudf::io::read_parquet(default_in_opts);

  CUDF_TEST_EXPECT_TABLES_EQUAL(expected, result.tbl->view());

  // make sure dictionary was not used
  auto const source = cudf::io::datasource::create(filepath);
  cudf::io::parquet::FileMetaData fmd;

  read_footer(source, &fmd);
  auto used_dict = [&fmd]() {
    for (auto enc : fmd.row_groups[0].columns[0].meta_data.encodings) {
      if (enc == cudf::io::parquet::Encoding::PLAIN_DICTIONARY or
          enc == cudf::io::parquet::Encoding::RLE_DICTIONARY) {
        return true;
      }
    }
    return false;
  };
  EXPECT_FALSE(used_dict());
}

TEST_F(ParquetWriterTest, DictionaryEntryLimitListTest)
{
  // Create list column smaller and larger than the max dictionary size under the ADAPTIVE policy. A
  // column chunk larger than the max dictionary size must fall back to plain encoding.
  constexpr size_t max_dict_size = 1024 * 1024;

  // Each distinct value repeats 10 times, so plain encoding stays larger than dictionary encoding
  auto const make_list_col = [](cudf::size_type vals_per_row, cudf::size_type cardinality) {
    constexpr cudf::size_type num_rows = 100'000;

    auto const num_leaves = num_rows * vals_per_row;
    auto leaf_values      = cudf::detail::make_counting_transform_iterator(
      0, [cardinality](auto i) { return static_cast<int32_t>(i % cardinality); });
    cudf::test::fixed_width_column_wrapper<int32_t> leaves(leaf_values, leaf_values + num_leaves);
    auto offset_values = cudf::detail::make_counting_transform_iterator(
      0, [vals_per_row](auto i) { return static_cast<cudf::size_type>(i * vals_per_row); });
    cudf::test::fixed_width_column_wrapper<cudf::size_type> offsets(offset_values,
                                                                    offset_values + num_rows + 1);
    return cudf::make_lists_column(num_rows,
                                   offsets.release(),
                                   leaves.release(),
                                   0,
                                   cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
  };

  constexpr cudf::size_type max_dict_entries = max_dict_size / sizeof(int32_t);

  constexpr cudf::size_type vals_per_row_under = 20;
  auto const col0                             = make_list_col(vals_per_row_under, max_dict_entries);
  constexpr cudf::size_type vals_per_row_over = 40;
  auto const col1 = make_list_col(vals_per_row_over, max_dict_entries + 1);

  auto const expected = table_view{{*col0, *col1}};

  // Helper to test dictionary selection with different fragment sizes under ADAPTIVE policy.
  auto const test_dictionary_selection = [&](table_view const& input,
                                             std::vector<bool> const& expected_dictionary,
                                             std::string tag,
                                             std::optional<cudf::size_type> frag_size =
                                               std::nullopt) {
    SCOPED_TRACE(tag);

    if (input.num_rows() == 0) { return; }

    auto const filepath =
      temp_env->get_temp_filepath("DictionaryEntryLimitListTest-" + tag + ".parquet");
    {
      auto out_opts =
        cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, input)
          .compression(cudf::io::compression_type::NONE)
          .dictionary_policy(cudf::io::dictionary_policy::ADAPTIVE)
          .max_dictionary_size(max_dict_size)
          .build();
      if (frag_size.has_value()) { out_opts.set_max_page_fragment_size(frag_size.value()); }
      cudf::io::write_parquet(out_opts);
    }

    auto const source = cudf::io::datasource::create(filepath);
    cudf::io::parquet::FileMetaData fmd;
    read_footer(source, &fmd);

    // Both columns must land in a single chunk for the cardinalities above to be the per-chunk
    // dictionary entry counts.
    ASSERT_EQ(fmd.row_groups.size(), 1);

    ASSERT_EQ(fmd.row_groups[0].columns.size(), expected_dictionary.size());
    auto used_dict = [&fmd](size_t col_idx) {
      auto const& encodings = fmd.row_groups[0].columns[col_idx].meta_data.encodings;
      return std::any_of(encodings.cbegin(), encodings.cend(), [](auto enc) {
        return enc == cudf::io::parquet::Encoding::PLAIN_DICTIONARY or
               enc == cudf::io::parquet::Encoding::RLE_DICTIONARY;
      });
    };

    std::ranges::for_each(std::views::iota(size_t{0}, expected_dictionary.size()),
                          [&](size_t i) { EXPECT_EQ(used_dict(i), expected_dictionary[i]); });
  };

  test_dictionary_selection(expected, {true, false}, "DefaultFragments");
  test_dictionary_selection(expected, {true, false}, "SmallFragments", 50);

  std::vector<bool> const valid{true, true, false, true, true};
  auto [null_mask, null_count] = cudf::test::detail::make_null_mask(valid.begin(), valid.end());
  constexpr auto num_repeated_leaves = cudf::size_type{1'000};
  auto const repeated_leaves         = cuda::make_constant_iterator<int32_t>(1);
  auto offsets_col =
    cudf::test::fixed_width_column_wrapper<cudf::size_type>{0, 2, 2, 2, 2, num_repeated_leaves + 2}
      .release();
  auto values_col = cudf::test::fixed_width_column_wrapper<int32_t>(
                      repeated_leaves, repeated_leaves + num_repeated_leaves + 2)
                      .release();
  auto null_and_empty_lists = cudf::make_lists_column(
    5, std::move(offsets_col), std::move(values_col), null_count, std::move(null_mask));
  auto const sliced_input = cudf::slice(null_and_empty_lists->view(), {1, 5}).front();
  test_dictionary_selection(table_view{{sliced_input}}, {true}, "SlicedInput");
}

TEST_F(ParquetWriterTest, DictionaryAdaptiveTest)
{
  constexpr unsigned int nrows = 65'536U;
  // cardinality is chosen to result in a dictionary > 1MB in size
  constexpr unsigned int cardinality = 32'768U;

  // single value will have a small dictionary
  auto const elements0 = cuda::make_constant_iterator("a unique string value suffixed with 1");
  auto const col0      = cudf::test::strings_column_wrapper(elements0, elements0 + nrows);

  // high cardinality will have a large dictionary
  auto elements1  = cudf::detail::make_counting_transform_iterator(0, [cardinality](auto i) {
    return "a unique string value suffixed with " + std::to_string(i % cardinality);
  });
  auto const col1 = cudf::test::strings_column_wrapper(elements1, elements1 + nrows);

  auto const expected = table_view{{col0, col1}};

  auto const filepath = temp_env->get_temp_filepath("DictionaryAdaptiveTest.parquet");
  cudf::io::parquet_writer_options out_opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, expected)
      .compression(cudf::io::compression_type::ZSTD)
      .dictionary_policy(cudf::io::dictionary_policy::ADAPTIVE);
  cudf::io::write_parquet(out_opts);

  cudf::io::parquet_reader_options default_in_opts =
    cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath});
  auto const result = cudf::io::read_parquet(default_in_opts);

  CUDF_TEST_EXPECT_TABLES_EQUAL(expected, result.tbl->view());

  // make sure dictionary was used as expected. col0 should use one,
  // col1 should not.
  auto const source = cudf::io::datasource::create(filepath);
  cudf::io::parquet::FileMetaData fmd;

  read_footer(source, &fmd);
  auto used_dict = [&fmd](int col) {
    for (auto enc : fmd.row_groups[0].columns[col].meta_data.encodings) {
      if (enc == cudf::io::parquet::Encoding::PLAIN_DICTIONARY or
          enc == cudf::io::parquet::Encoding::RLE_DICTIONARY) {
        return true;
      }
    }
    return false;
  };
  EXPECT_TRUE(used_dict(0));
  EXPECT_FALSE(used_dict(1));
}

TEST_F(ParquetWriterTest, DictionaryAlwaysTest)
{
  constexpr unsigned int nrows = 65'536U;
  // cardinality is chosen to result in a dictionary > 1MB in size
  constexpr unsigned int cardinality = 32'768U;

  // single value will have a small dictionary
  auto elements0 = cudf::detail::make_counting_transform_iterator(
    0, [](auto i) { return "a unique string value suffixed with 1"; });
  auto const col0 = cudf::test::strings_column_wrapper(elements0, elements0 + nrows);

  // high cardinality will have a large dictionary
  auto elements1  = cudf::detail::make_counting_transform_iterator(0, [cardinality](auto i) {
    return "a unique string value suffixed with " + std::to_string(i % cardinality);
  });
  auto const col1 = cudf::test::strings_column_wrapper(elements1, elements1 + nrows);

  auto const expected = table_view{{col0, col1}};

  auto const filepath = temp_env->get_temp_filepath("DictionaryAlwaysTest.parquet");
  cudf::io::parquet_writer_options out_opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, expected)
      .compression(cudf::io::compression_type::ZSTD)
      .dictionary_policy(cudf::io::dictionary_policy::ALWAYS);
  cudf::io::write_parquet(out_opts);

  cudf::io::parquet_reader_options default_in_opts =
    cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath});
  auto const result = cudf::io::read_parquet(default_in_opts);

  CUDF_TEST_EXPECT_TABLES_EQUAL(expected, result.tbl->view());

  // make sure dictionary was used for both columns
  auto const source = cudf::io::datasource::create(filepath);
  cudf::io::parquet::FileMetaData fmd;

  read_footer(source, &fmd);
  auto used_dict = [&fmd](int col) {
    for (auto enc : fmd.row_groups[0].columns[col].meta_data.encodings) {
      if (enc == cudf::io::parquet::Encoding::PLAIN_DICTIONARY or
          enc == cudf::io::parquet::Encoding::RLE_DICTIONARY) {
        return true;
      }
    }
    return false;
  };
  EXPECT_TRUE(used_dict(0));
  EXPECT_TRUE(used_dict(1));
}

TEST_F(ParquetWriterTest, DISABLED_DictionaryMoreColumnsThanMaxGridY)
{
  // More columns than the CUDA grid y-dimension limit (65535)
  constexpr cudf::size_type num_cols = 70'000;

  auto const col      = cudf::test::strings_column_wrapper({"a", "b", "a", "c"});
  auto const expected = table_view{std::vector<cudf::column_view>(num_cols, col)};

  auto const filepath = temp_env->get_temp_filepath("DictionaryMoreColumnsThanMaxGridY.parquet");
  cudf::io::parquet_writer_options out_opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, expected)
      .dictionary_policy(cudf::io::dictionary_policy::ALWAYS);
  cudf::io::write_parquet(out_opts);

  cudf::io::parquet_reader_options in_opts =
    cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath});
  auto const result = cudf::io::read_parquet(in_opts);

  CUDF_TEST_EXPECT_TABLES_EQUAL(expected, result.tbl->view());
}

TEST_F(ParquetWriterTest, DictionaryPageSizeEst)
{
  // one page
  constexpr unsigned int nrows = 20'000U;

  // this test is creating a pattern of repeating then non-repeating values to trigger
  // a "worst-case" for page size estimation in the presence of a dictionary. have confirmed
  // that this fails for values over 16 in the final term of `max_RLE_page_size()`.
  // The output of the iterator will be 'CCCCCRRRRRCCCCCRRRRR...` where 'C' is a changing
  // value, and 'R' repeats. The encoder will turn this into a literal run of 8 values
  // (`CCCCCRRR`) followed by a repeated run of 2 (`RR`). This pattern then repeats, getting
  // as close as possible to a condition of repeated 8 value literal runs.
  auto elements0  = cudf::detail::make_counting_transform_iterator(0, [](auto i) {
    if ((i / 5) % 2 == 1) {
      return std::string("non-unique string");
    } else {
      return "a unique string value suffixed with " + std::to_string(i);
    }
  });
  auto const col0 = cudf::test::strings_column_wrapper(elements0, elements0 + nrows);

  auto const expected = table_view{{col0}};

  auto const filepath = temp_env->get_temp_filepath("DictionaryPageSizeEst.parquet");
  cudf::io::parquet_writer_options out_opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, expected)
      .compression(cudf::io::compression_type::ZSTD)
      .dictionary_policy(cudf::io::dictionary_policy::ALWAYS);
  cudf::io::write_parquet(out_opts);

  cudf::io::parquet_reader_options default_in_opts =
    cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath});
  auto const result = cudf::io::read_parquet(default_in_opts);

  CUDF_TEST_EXPECT_TABLES_EQUAL(expected, result.tbl->view());
}

TEST_F(ParquetWriterTest, UserNullability)
{
  auto weight_col = cudf::test::fixed_width_column_wrapper<float>{{57.5, 51.1, 15.3}};
  auto ages_col   = cudf::test::fixed_width_column_wrapper<int32_t>{{30, 27, 5}};
  auto struct_col = cudf::test::structs_column_wrapper{weight_col, ages_col};

  auto expected = table_view({struct_col});

  cudf::io::table_input_metadata expected_metadata(expected);
  expected_metadata.column_metadata[0].set_nullability(false);
  expected_metadata.column_metadata[0].child(0).set_nullability(true);

  auto filepath = temp_env->get_temp_filepath("SingleWriteNullable.parquet");
  cudf::io::parquet_writer_options write_opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, expected)
      .metadata(std::move(expected_metadata));
  cudf::io::write_parquet(write_opts);

  cudf::io::parquet_reader_options read_opts =
    cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath});
  auto result = cudf::io::read_parquet(read_opts);

  EXPECT_FALSE(result.tbl->view().column(0).nullable());
  EXPECT_TRUE(result.tbl->view().column(0).child(0).nullable());
  EXPECT_FALSE(result.tbl->view().column(0).child(1).nullable());
}

TEST_F(ParquetWriterTest, UserNullabilityInvalid)
{
  auto valids =
    cudf::detail::make_counting_transform_iterator(0, [&](int index) { return index % 2; });
  auto col      = cudf::test::fixed_width_column_wrapper<double>{{57.5, 51.1, 15.3}, valids};
  auto expected = table_view({col});

  auto filepath = temp_env->get_temp_filepath("SingleWriteNullableInvalid.parquet");
  cudf::io::parquet_writer_options write_opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, expected);
  // Should work without the nullability option
  EXPECT_NO_THROW(cudf::io::write_parquet(write_opts));

  cudf::io::table_input_metadata expected_metadata(expected);
  expected_metadata.column_metadata[0].set_nullability(false);
  write_opts.set_metadata(std::move(expected_metadata));
  // Can't write a column with nulls as not nullable
  EXPECT_THROW(cudf::io::write_parquet(write_opts), cudf::logic_error);
}

using ParquetCompressionTest = CompressionTest<ParquetWriterTest>;

TEST_P(ParquetCompressionTest, CompStats)
{
  auto const compression_type = std::get<1>(GetParam());
  SKIP_IF_NVCOMP_GZIP_UNSUPPORTED();

  auto table = create_random_fixed_table<int>(1, 55000, true);

  auto const stats = std::make_shared<cudf::io::writer_compression_statistics>();

  std::vector<char> buffer;
  cudf::io::parquet_writer_options opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{&buffer}, table->view())
      .compression(compression_type)
      .compression_statistics(stats);
  cudf::io::write_parquet(opts);

  EXPECT_NE(stats->num_compressed_bytes(), 0);
  EXPECT_EQ(stats->num_failed_bytes(), 0);
  EXPECT_EQ(stats->num_skipped_bytes(), 0);
  EXPECT_FALSE(std::isnan(stats->compression_ratio()));

  cudf::io::parquet_reader_options in_opts =
    cudf::io::parquet_reader_options::builder(cudf::io::source_info{
      cudf::host_span{reinterpret_cast<std::byte const*>(buffer.data()), buffer.size()}});
  auto result = cudf::io::read_parquet(in_opts);

  CUDF_TEST_EXPECT_TABLES_EQUAL(*result.tbl, table->view());
}

TEST_P(ParquetCompressionTest, CompStatsEmptyTable)
{
  auto const compression_type = std::get<1>(GetParam());
  SKIP_IF_NVCOMP_GZIP_UNSUPPORTED();

  auto table_no_rows = create_random_fixed_table<int>(20, 0, false);

  auto const stats = std::make_shared<cudf::io::writer_compression_statistics>();

  std::vector<char> unused_buffer;
  cudf::io::parquet_writer_options opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{&unused_buffer},
                                              table_no_rows->view())
      .compression(compression_type)
      .compression_statistics(stats);
  cudf::io::write_parquet(opts);

  expect_compression_stats_empty(stats);
}

TEST_P(ParquetCompressionTest, RoundTripBasic)
{
  constexpr auto num_rows     = 12000;
  auto const compression_type = std::get<1>(GetParam());
  SKIP_IF_NVCOMP_GZIP_UNSUPPORTED();

  // Generate compressible data
  auto int_sequence =
    cudf::detail::make_counting_transform_iterator(0, [](auto i) { return i % 100; });
  auto float_sequence =
    cudf::detail::make_counting_transform_iterator(0, [](auto i) { return i / 32; });

  cudf::test::fixed_width_column_wrapper<int> int_col(int_sequence, int_sequence + num_rows);
  cudf::test::fixed_width_column_wrapper<float> float_col(float_sequence,
                                                          float_sequence + num_rows);

  table_view expected({int_col, float_col});

  auto const stats = std::make_shared<cudf::io::writer_compression_statistics>();

  std::vector<char> out_buffer;
  cudf::io::parquet_writer_options out_opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{&out_buffer}, expected)
      .compression(compression_type)
      .compression_statistics(stats);
  cudf::io::write_parquet(out_opts);

  cudf::io::parquet_reader_options in_opts =
    cudf::io::parquet_reader_options::builder(cudf::io::source_info{
      cudf::host_span{reinterpret_cast<std::byte const*>(out_buffer.data()), out_buffer.size()}});
  auto result = cudf::io::read_parquet(in_opts);

  CUDF_TEST_EXPECT_TABLES_EQUAL(expected, result.tbl->view());

  EXPECT_NE(stats->num_compressed_bytes(), 0);
  EXPECT_EQ(stats->num_failed_bytes(), 0);
  EXPECT_EQ(stats->num_skipped_bytes(), 0);
  EXPECT_FALSE(std::isnan(stats->compression_ratio()));
}

TEST_P(ParquetCompressionTest, SkipCompression)
{
  constexpr auto page_rows      = 1000;
  constexpr auto row_group_rows = 2 * page_rows;
  constexpr auto num_rows       = 2 * row_group_rows;
  auto const compression_type   = std::get<1>(GetParam());
  SKIP_IF_NVCOMP_GZIP_UNSUPPORTED();

  auto compressible_seq =
    cudf::detail::make_counting_transform_iterator(0, [](auto i) { return i / 4; });
  column_wrapper<float> col(compressible_seq, compressible_seq + num_rows, no_nulls());

  auto expected          = table_view{{col, col}};
  auto expected_metadata = cudf::io::table_input_metadata{expected};
  expected_metadata.column_metadata[0].set_skip_compression(true);

  auto const filepath = temp_env->get_temp_filepath("SkipCompression.parquet");
  cudf::io::parquet_writer_options out_opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, expected)
      .compression(compression_type)
      .max_page_size_rows(page_rows)
      .row_group_size_rows(row_group_rows)
      .max_page_fragment_size(page_rows)
      .dictionary_policy(cudf::io::dictionary_policy::NEVER)
      .metadata(std::move(expected_metadata));

  cudf::io::write_parquet(out_opts);

  cudf::io::parquet_reader_options read_opts =
    cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath});
  auto result = cudf::io::read_parquet(read_opts);

  CUDF_TEST_EXPECT_TABLES_EQUAL(*result.tbl, expected);

  // check metadata to make sure column 0 is not compressed and column 1 is
  auto const source = cudf::io::datasource::create(filepath);
  cudf::io::parquet::FileMetaData fmd;
  read_footer(source, &fmd);

  EXPECT_EQ(fmd.row_groups[0].columns[0].meta_data.codec,
            cudf::io::parquet::Compression::UNCOMPRESSED);
  EXPECT_NE(fmd.row_groups[0].columns[1].meta_data.codec,
            cudf::io::parquet::Compression::UNCOMPRESSED);
}

TEST_P(ParquetCompressionTest, V2AllNullPages)
{
  auto const compression_type = std::get<1>(GetParam());
  SKIP_IF_NVCOMP_GZIP_UNSUPPORTED();

  // One-row V2 pages, so that pages with no data to compress are followed by pages of the same
  // column chunk and of the next one
  column_wrapper<double> all_nulls_col({1., 2.}, cudf::test::iterators::all_nulls());
  column_wrapper<double> first_null_col({1., 2.}, cudf::test::iterators::null_at(0));
  // A repeated value, so that ALWAYS writes a dictionary page
  column_wrapper<double> repeated_col({3., 3.});
  table_view expected({all_nulls_col, first_null_col, repeated_col});

  for (auto const dict_policy :
       {cudf::io::dictionary_policy::NEVER, cudf::io::dictionary_policy::ALWAYS}) {
    SCOPED_TRACE(dict_policy == cudf::io::dictionary_policy::NEVER ? "NEVER" : "ALWAYS");
    std::vector<char> buffer;
    cudf::io::parquet_writer_options out_opts =
      cudf::io::parquet_writer_options::builder(cudf::io::sink_info{&buffer}, expected)
        .compression(compression_type)
        .write_v2_headers(true)
        .dictionary_policy(dict_policy)
        .max_page_size_rows(1)
        .max_page_fragment_size(1);
    cudf::io::write_parquet(out_opts);

    cudf::io::parquet_reader_options in_opts =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{
        cudf::host_span{reinterpret_cast<std::byte const*>(buffer.data()), buffer.size()}});
    auto result = cudf::io::read_parquet(in_opts);

    CUDF_TEST_EXPECT_TABLES_EQUAL(expected, result.tbl->view());
  }
}

INSTANTIATE_TEST_CASE_P(Nvcomp,
                        ParquetCompressionTest,
                        ::testing::Combine(::testing::Values("NVCOMP"),
                                           ::testing::Values(cudf::io::compression_type::AUTO,
                                                             cudf::io::compression_type::SNAPPY,
                                                             cudf::io::compression_type::GZIP,
                                                             cudf::io::compression_type::LZ4,
                                                             cudf::io::compression_type::ZSTD)));

INSTANTIATE_TEST_CASE_P(DeviceInternal,
                        ParquetCompressionTest,
                        ::testing::Combine(::testing::Values("DEVICE_INTERNAL"),
                                           ::testing::Values(cudf::io::compression_type::AUTO,
                                                             cudf::io::compression_type::SNAPPY)));

INSTANTIATE_TEST_CASE_P(Host,
                        ParquetCompressionTest,
                        ::testing::Combine(::testing::Values("HOST", "HYBRID", "AUTO"),
                                           ::testing::Values(cudf::io::compression_type::AUTO,
                                                             cudf::io::compression_type::SNAPPY,
                                                             cudf::io::compression_type::GZIP,
                                                             cudf::io::compression_type::ZSTD)));

TEST_F(ParquetWriterTest, NoNullsAsNonNullable)
{
  column_wrapper<int32_t> col{{1, 2, 3}, no_nulls()};
  table_view expected({col});

  cudf::io::table_input_metadata expected_metadata(expected);
  expected_metadata.column_metadata[0].set_nullability(false);

  auto filepath = temp_env->get_temp_filepath("NonNullable.parquet");
  cudf::io::parquet_writer_options out_opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, expected)
      .metadata(std::move(expected_metadata));
  // Writer should be able to write a column without nulls as non-nullable
  EXPECT_NO_THROW(cudf::io::write_parquet(out_opts));
}

TEST_F(ParquetWriterTest, TimestampMicrosINT96NoOverflow)
{
  using namespace cuda::std::chrono;
  using namespace cudf::io;

  column_wrapper<cudf::timestamp_us> big_ts_col{
    sys_days{year{3023} / month{7} / day{14}} + 7h + 38min + 45s + 418688us,
    sys_days{year{723} / month{3} / day{21}} + 14h + 20min + 13s + microseconds{781ms}};

  table_view expected({big_ts_col});
  auto filepath = temp_env->get_temp_filepath("BigINT96Timestamp.parquet");

  auto const out_opts =
    parquet_writer_options::builder(sink_info{filepath}, expected).int96_timestamps(true).build();
  write_parquet(out_opts);

  auto const in_opts = parquet_reader_options::builder(source_info(filepath))
                         .timestamp_type(cudf::data_type(cudf::type_id::TIMESTAMP_MICROSECONDS))
                         .build();
  auto const result = read_parquet(in_opts);

  CUDF_TEST_EXPECT_TABLES_EQUAL(expected, result.tbl->view());
}

TEST_F(ParquetWriterTest, TimestampINT96RoundTrip)
{
  using namespace cudf::io;
  using rep = int64_t;

  // INT96 stores the Julian day as int32, so the s and ms values stay well within that range
  column_wrapper<cudf::timestamp_s, rep> seconds{
    -6795364578, 12345678901, -99'999'999'999'999, 99'999'999'999'999};
  column_wrapper<cudf::timestamp_ms, rep> millis{
    -6795364578871, 1234567890123, -99'999'999'999'999'999, 99'999'999'999'999'999};
  column_wrapper<cudf::timestamp_us, rep> micros{-6795364578871345,
                                                 1234567890123456,
                                                 std::numeric_limits<rep>::min(),
                                                 std::numeric_limits<rep>::max()};
  // Negative and positive values that are not whole microseconds
  column_wrapper<cudf::timestamp_ns, rep> nanos{-6795364578871345152,
                                                1234567890123456789,
                                                std::numeric_limits<rep>::min(),
                                                std::numeric_limits<rep>::max()};

  table_view expected({seconds, millis, micros, nanos});

  auto filepath = temp_env->get_temp_filepath("INT96Timestamps.parquet");
  auto const out_opts =
    parquet_writer_options::builder(sink_info{filepath}, expected).int96_timestamps(true).build();
  write_parquet(out_opts);

  // INT96 has no time unit, so read each column separately at its own unit
  for (cudf::size_type i = 0; i < expected.num_columns(); ++i) {
    SCOPED_TRACE(cudf::type_to_name(expected.column(i).type()));

    auto const in_opts = parquet_reader_options::builder(source_info(filepath))
                           .column_indices({i})
                           .timestamp_type(expected.column(i).type())
                           .build();
    auto const result = read_parquet(in_opts);

    CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected.column(i), result.tbl->get_column(0));
  }
}

TEST_F(ParquetWriterTest, PreserveNullability)
{
  constexpr auto num_rows = 100;

  auto const col0_data = random_values<int32_t>(num_rows);
  auto const col1_data = random_values<int32_t>(num_rows);

  auto const col0_validity = cudf::test::iterators::no_nulls();
  auto const col1_validity = cudf::test::iterators::valids_at_multiples_of(2);

  column_wrapper<int32_t> col0{col0_data.begin(), col0_data.end(), col0_validity};
  column_wrapper<int32_t> col1{col1_data.begin(), col1_data.end(), col1_validity};
  auto const col2 = make_parquet_list_list_col<int>(0, num_rows, 5, 8, true);

  auto const expected = table_view{{col0, col1, *col2}};

  cudf::io::table_input_metadata expected_metadata(expected);
  expected_metadata.column_metadata[0].set_name("mandatory");
  expected_metadata.column_metadata[0].set_nullability(false);
  expected_metadata.column_metadata[1].set_name("optional");
  expected_metadata.column_metadata[1].set_nullability(true);
  expected_metadata.column_metadata[2].set_name("lists");
  expected_metadata.column_metadata[2].set_nullability(true);
  // offsets is a cudf thing that's not part of the parquet schema so it won't have nullability set
  expected_metadata.column_metadata[2].child(0).set_name("offsets");
  expected_metadata.column_metadata[2].child(1).set_name("element");
  expected_metadata.column_metadata[2].child(1).set_nullability(false);
  expected_metadata.column_metadata[2].child(1).child(0).set_name("offsets");
  expected_metadata.column_metadata[2].child(1).child(1).set_name("element");
  expected_metadata.column_metadata[2].child(1).child(1).set_nullability(true);

  auto const filepath = temp_env->get_temp_filepath("PreserveNullability.parquet");
  cudf::io::parquet_writer_options out_opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, expected)
      .metadata(expected_metadata);

  cudf::io::write_parquet(out_opts);

  cudf::io::parquet_reader_options const in_opts =
    cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath});
  auto const result        = cudf::io::read_parquet(in_opts);
  auto const read_metadata = cudf::io::table_input_metadata{result.metadata};

  // test that expected_metadata matches read_metadata
  std::function<void(cudf::io::column_in_metadata, cudf::io::column_in_metadata)>
    compare_names_and_nullability = [&](auto lhs, auto rhs) {
      EXPECT_EQ(lhs.get_name(), rhs.get_name());
      ASSERT_EQ(lhs.is_nullability_defined(), rhs.is_nullability_defined());
      if (lhs.is_nullability_defined()) { EXPECT_EQ(lhs.nullable(), rhs.nullable()); }
      ASSERT_EQ(lhs.num_children(), rhs.num_children());
      for (int i = 0; i < lhs.num_children(); ++i) {
        compare_names_and_nullability(lhs.child(i), rhs.child(i));
      }
    };

  ASSERT_EQ(expected_metadata.column_metadata.size(), read_metadata.column_metadata.size());

  for (size_t i = 0; i < expected_metadata.column_metadata.size(); ++i) {
    compare_names_and_nullability(expected_metadata.column_metadata[i],
                                  read_metadata.column_metadata[i]);
  }
}

TEST_F(ParquetWriterTest, EmptyMinStringStatistics)
{
  char const* const min_val = "";
  char const* const max_val = "zzz";
  std::vector<char const*> strings{min_val, max_val, "pining", "for", "the", "fjords"};

  column_wrapper<cudf::string_view> string_col{strings.begin(), strings.end()};
  auto const output   = table_view{{string_col}};
  auto const filepath = temp_env->get_temp_filepath("EmptyMinStringStatistics.parquet");
  cudf::io::parquet_writer_options out_opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, output);
  cudf::io::write_parquet(out_opts);

  auto const source = cudf::io::datasource::create(filepath);
  cudf::io::parquet::FileMetaData fmd;
  read_footer(source, &fmd);

  ASSERT_TRUE(fmd.row_groups.size() > 0);
  ASSERT_TRUE(fmd.row_groups[0].columns.size() > 0);
  auto const& chunk = fmd.row_groups[0].columns[0];
  auto const stats  = get_statistics(chunk);

  ASSERT_TRUE(stats.min_value.has_value());
  ASSERT_TRUE(stats.max_value.has_value());
  auto const min_value = std::string{reinterpret_cast<char const*>(stats.min_value.value().data()),
                                     stats.min_value.value().size()};
  auto const max_value = std::string{reinterpret_cast<char const*>(stats.max_value.value().data()),
                                     stats.max_value.value().size()};
  EXPECT_EQ(min_value, std::string(min_val));
  EXPECT_EQ(max_value, std::string(max_val));
}

TEST_F(ParquetWriterTest, RowGroupMetadata)
{
  using column_type      = int;
  constexpr int num_rows = 1'000;
  auto const ones        = cuda::make_constant_iterator(1);
  auto const col =
    cudf::test::fixed_width_column_wrapper<column_type>{ones, ones + num_rows, no_nulls()};
  auto const table = table_view({col});

  auto const filepath = temp_env->get_temp_filepath("RowGroupMetadata.parquet");
  // force PLAIN encoding to make size calculation easier
  cudf::io::parquet_writer_options opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, table)
      .dictionary_policy(cudf::io::dictionary_policy::NEVER)
      .sorting_columns({{0, false, false}})
      .compression(cudf::io::compression_type::ZSTD);
  cudf::io::write_parquet(opts);

  // check row group metadata to make sure total_byte_size is the uncompressed value
  auto const source = cudf::io::datasource::create(filepath);
  cudf::io::parquet::FileMetaData fmd;
  read_footer(source, &fmd);

  ASSERT_GT(fmd.row_groups.size(), 0);
  EXPECT_GE(fmd.row_groups[0].total_byte_size,
            static_cast<int64_t>(num_rows * sizeof(column_type)));

  // row group file offset should be first page location
  EXPECT_EQ(fmd.row_groups[0].file_offset, fmd.row_groups[0].columns[0].meta_data.data_page_offset);

  // ordinal should be set to 0
  ASSERT_TRUE(fmd.row_groups[0].ordinal.has_value());
  EXPECT_EQ(fmd.row_groups[0].ordinal.value(), 0);

  // only one column, so total_compressed_size should equal compressed size of first chunk
  ASSERT_TRUE(fmd.row_groups[0].total_compressed_size.has_value());
  EXPECT_EQ(fmd.row_groups[0].total_compressed_size.value(),
            fmd.row_groups[0].columns[0].meta_data.total_compressed_size);

  // test that sorting order was written correctly
  ASSERT_TRUE(fmd.row_groups[0].sorting_columns.has_value());
  EXPECT_EQ(fmd.row_groups[0].sorting_columns.value()[0].column_idx, 0);
  EXPECT_FALSE(fmd.row_groups[0].sorting_columns.value()[0].descending);
  EXPECT_FALSE(fmd.row_groups[0].sorting_columns.value()[0].nulls_first);
}

TEST_F(ParquetWriterTest, UserRequestedDictFallback)
{
  constexpr int num_rows = 100;
  constexpr char const* big_string =
    "a "
    "very very very very very very very very very very very very very very very very very very "
    "very very very very very very very very very very very very very very very very very very "
    "very very very very very very very very very very very very very very very very very very "
    "very very very very very very very very very very very very very very very very very very "
    "very very very very very very very very very very very very very very very very very very "
    "very very very very very very very very very very very very very very very very very very "
    "long string";

  auto const max_dict_size = strlen(big_string) * num_rows / 2;

  auto elements1 = cudf::detail::make_counting_transform_iterator(
    0, [big_string](auto i) { return big_string + std::to_string(i); });
  auto const col1  = cudf::test::strings_column_wrapper(elements1, elements1 + num_rows);
  auto const table = table_view({col1});

  cudf::io::table_input_metadata table_metadata(table);
  table_metadata.column_metadata[0]
    .set_name("big_strings")
    .set_encoding(cudf::io::column_encoding::DICTIONARY)
    .set_nullability(false);

  auto const filepath = temp_env->get_temp_filepath("UserRequestedDictFallback.parquet");
  cudf::io::parquet_writer_options opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, table)
      .metadata(table_metadata)
      .max_dictionary_size(max_dict_size);
  EXPECT_CUDF_LOG_WARN(cudf::io::write_parquet(opts));

  auto const source = cudf::io::datasource::create(filepath);
  cudf::io::parquet::FileMetaData fmd;
  read_footer(source, &fmd);

  // encoding should have fallen back to PLAIN
  EXPECT_EQ(fmd.row_groups[0].columns[0].meta_data.encodings[0],
            cudf::io::parquet::Encoding::PLAIN);
}

TEST_F(ParquetWriterTest, UserRequestedEncodings)
{
  using cudf::io::column_encoding;
  using cudf::io::parquet::Encoding;
  constexpr int num_rows = 500;
  std::mt19937 engine{31337};

  auto const ones = cuda::make_constant_iterator(1);
  auto const col =
    cudf::test::fixed_width_column_wrapper<int32_t>{ones, ones + num_rows, no_nulls()};

  auto const strings = cuda::make_constant_iterator("string");
  auto const string_col =
    cudf::test::strings_column_wrapper(strings, strings + num_rows, no_nulls());

  // throw in a list to make sure encoding selection works there too
  auto list_col = make_parquet_list_col<int32_t>(engine, num_rows, 5, true);

  auto const table = table_view({col,
                                 col,
                                 col,
                                 col,
                                 col,
                                 col,
                                 string_col,
                                 string_col,
                                 string_col,
                                 string_col,
                                 string_col,
                                 string_col,
                                 *list_col});

  cudf::io::table_input_metadata table_metadata(table);

  auto const set_meta = [&table_metadata](int idx, std::string const& name, column_encoding enc) {
    table_metadata.column_metadata[idx].set_name(name).set_encoding(enc);
  };

  set_meta(0, "int_plain", column_encoding::PLAIN);
  set_meta(1, "int_dict", column_encoding::DICTIONARY);
  set_meta(2, "int_db", column_encoding::DELTA_BINARY_PACKED);
  set_meta(3, "int_dlba", column_encoding::DELTA_LENGTH_BYTE_ARRAY);
  set_meta(4, "int_dba", column_encoding::DELTA_BYTE_ARRAY);
  table_metadata.column_metadata[5].set_name("int_none");

  set_meta(6, "string_plain", column_encoding::PLAIN);
  set_meta(7, "string_dict", column_encoding::DICTIONARY);
  set_meta(8, "string_dlba", column_encoding::DELTA_LENGTH_BYTE_ARRAY);
  set_meta(9, "string_dba", column_encoding::DELTA_BYTE_ARRAY);
  set_meta(10, "string_db", column_encoding::DELTA_BINARY_PACKED);
  table_metadata.column_metadata[11].set_name("string_none");

  for (int i = 0; i < 12; i++) {
    table_metadata.column_metadata[i].set_nullability(false);
  }

  // handle list column separately
  table_metadata.column_metadata[12].set_name("int32_list").set_nullability(true);
  table_metadata.column_metadata[12]
    .child(1)
    .set_encoding(column_encoding::DELTA_BINARY_PACKED)
    .set_nullability(true);

  auto const filepath = temp_env->get_temp_filepath("UserRequestedEncodings.parquet");
  cudf::io::parquet_writer_options opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, table)
      .metadata(table_metadata)
      .stats_level(cudf::io::statistics_freq::STATISTICS_COLUMN)
      .compression(cudf::io::compression_type::ZSTD);
  EXPECT_CUDF_LOG_WARN(cudf::io::write_parquet(opts));

  // check page headers to make sure each column is encoded with the appropriate encoder
  auto const source = cudf::io::datasource::create(filepath);
  cudf::io::parquet::FileMetaData fmd;
  read_footer(source, &fmd);

  // no nulls and no repetition, so the only encoding used should be for the data.
  // since we're writing v1, both dict and data pages should use PLAIN_DICTIONARY.
  auto const expect_enc = [&fmd](int idx, cudf::io::parquet::Encoding enc) {
    auto const& col_meta = fmd.row_groups[0].columns[idx].meta_data;
    EXPECT_EQ(col_meta.encodings[0], enc);

    // also check encoding stats are written properly
    ASSERT_TRUE(col_meta.encoding_stats.has_value());
    auto const& enc_stats = col_meta.encoding_stats.value();
    for (auto const& ec : enc_stats) {
      if (ec.page_type == cudf::io::parquet::PageType::DATA_PAGE) {
        EXPECT_EQ(ec.encoding, enc);
        EXPECT_EQ(ec.count, 1);
      }
    }
  };

  // requested plain
  expect_enc(0, Encoding::PLAIN);
  // requested dictionary
  expect_enc(1, Encoding::PLAIN_DICTIONARY);
  // requested delta_binary_packed
  expect_enc(2, Encoding::DELTA_BINARY_PACKED);
  // requested delta_length_byte_array, but should fall back to dictionary
  expect_enc(3, Encoding::PLAIN_DICTIONARY);
  // requested delta_byte_array, but should fall back to dictionary
  expect_enc(4, Encoding::PLAIN_DICTIONARY);
  // no request, should use dictionary
  expect_enc(5, Encoding::PLAIN_DICTIONARY);

  // requested plain
  expect_enc(6, Encoding::PLAIN);
  // requested dictionary
  expect_enc(7, Encoding::PLAIN_DICTIONARY);
  // requested delta_length_byte_array
  expect_enc(8, Encoding::DELTA_LENGTH_BYTE_ARRAY);
  // requested delta_byte_array
  expect_enc(9, Encoding::DELTA_BYTE_ARRAY);
  // requested delta_binary_packed, but should fall back to dictionary
  expect_enc(10, Encoding::PLAIN_DICTIONARY);
  // no request, should use dictionary
  expect_enc(11, Encoding::PLAIN_DICTIONARY);
  // int list requested delta_binary_packed. it's has level data, so have to search for a match.
  auto const encodings = fmd.row_groups[0].columns[12].meta_data.encodings;
  auto const has_delta = std::any_of(encodings.begin(), encodings.end(), [](Encoding enc) {
    return enc == Encoding::DELTA_BINARY_PACKED;
  });
  EXPECT_TRUE(has_delta);
}

TEST_F(ParquetWriterTest, ListElementFieldIds)
{
  // Field-id overview for the written Parquet schema:
  //
  //   simple_list                           -> id=1
  //   simple_list.list                      -> synthetic repeated group, no id
  //   simple_list.list.element              -> id=2
  //
  //   nested_list                           -> id=3
  //   nested_list.list                      -> synthetic repeated group, no id
  //   nested_list.list.element              -> id=4
  //   nested_list.list.element.list         -> synthetic repeated group, no id
  //   nested_list.list.element.list.element -> id=5
  //
  //   list                                  -> user struct named `list`, id=6
  //   list.list                             -> user leaf named `list`, id=7
  auto simple_values  = cudf::test::fixed_width_column_wrapper<int64_t>{1, 2, 3};
  auto simple_offsets = cudf::test::fixed_width_column_wrapper<int32_t>{0, 2, 3};
  auto simple_list =
    cudf::make_lists_column(2,
                            simple_offsets.release(),
                            simple_values.release(),
                            0,
                            cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

  auto nested_values  = cudf::test::fixed_width_column_wrapper<int32_t>{10, 11, 12, 13};
  auto nested_offsets = cudf::test::fixed_width_column_wrapper<int32_t>{0, 2, 3, 4};
  auto inner_list =
    cudf::make_lists_column(3,
                            nested_offsets.release(),
                            nested_values.release(),
                            0,
                            cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
  auto outer_offsets = cudf::test::fixed_width_column_wrapper<int32_t>{0, 2, 3};
  auto nested_list =
    cudf::make_lists_column(2,
                            outer_offsets.release(),
                            std::move(inner_list),
                            0,
                            cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

  auto list_leaf   = cudf::test::fixed_width_column_wrapper<int64_t>{7, 8};
  auto list_struct = cudf::test::structs_column_wrapper{{list_leaf}};

  auto const expected = cudf::table_view{{*simple_list, *nested_list, list_struct}};

  cudf::io::table_input_metadata expected_metadata(expected);
  expected_metadata.column_metadata[0].set_name("simple_list").set_parquet_field_id(1);
  expected_metadata.column_metadata[0].child(1).set_name("element").set_parquet_field_id(2);
  expected_metadata.column_metadata[1].set_name("nested_list").set_parquet_field_id(3);
  expected_metadata.column_metadata[1].child(1).set_name("element").set_parquet_field_id(4);
  expected_metadata.column_metadata[1].child(1).child(1).set_name("element").set_parquet_field_id(
    5);
  expected_metadata.column_metadata[2].set_name("list").set_parquet_field_id(6);
  expected_metadata.column_metadata[2]
    .child(0)
    .set_name("list")
    .set_parquet_field_id(7)
    .set_encoding(cudf::io::column_encoding::DELTA_BINARY_PACKED);

  auto const filepath = temp_env->get_temp_filepath("ListElementFieldIds.parquet");
  cudf::io::parquet_writer_options out_opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, expected)
      .metadata(expected_metadata);
  cudf::io::write_parquet(out_opts);

  auto const source = cudf::io::datasource::create(filepath);
  cudf::io::parquet::FileMetaData fmd;
  read_footer(source, &fmd);

  // The footer schema is stored in pre-order traversal:
  //   [1] simple_list(id=1), [2] list(no id), [3] element(id=2)
  //   [4] nested_list(id=3), [5] list(no id), [6] element(id=4),
  //   [7] list(no id), [8] element(id=5)
  //   [9] list(id=6), [10] list(id=7)
  ASSERT_GE(fmd.schema.size(), 11);

  ASSERT_TRUE(fmd.schema[1].field_id.has_value());
  EXPECT_EQ(fmd.schema[1].name, "simple_list");
  EXPECT_EQ(fmd.schema[1].field_id.value(), 1);

  EXPECT_EQ(fmd.schema[2].name, "list");
  EXPECT_FALSE(fmd.schema[2].field_id.has_value());

  ASSERT_TRUE(fmd.schema[3].field_id.has_value());
  EXPECT_EQ(fmd.schema[3].name, "element");
  EXPECT_EQ(fmd.schema[3].field_id.value(), 2);

  ASSERT_TRUE(fmd.schema[4].field_id.has_value());
  EXPECT_EQ(fmd.schema[4].name, "nested_list");
  EXPECT_EQ(fmd.schema[4].field_id.value(), 3);

  EXPECT_EQ(fmd.schema[5].name, "list");
  EXPECT_FALSE(fmd.schema[5].field_id.has_value());

  ASSERT_TRUE(fmd.schema[6].field_id.has_value());
  EXPECT_EQ(fmd.schema[6].name, "element");
  EXPECT_EQ(fmd.schema[6].field_id.value(), 4);

  EXPECT_EQ(fmd.schema[7].name, "list");
  EXPECT_FALSE(fmd.schema[7].field_id.has_value());

  ASSERT_TRUE(fmd.schema[8].field_id.has_value());
  EXPECT_EQ(fmd.schema[8].name, "element");
  EXPECT_EQ(fmd.schema[8].field_id.value(), 5);

  // User columns named `list` keep their names, field ids and encodings
  ASSERT_TRUE(fmd.schema[9].field_id.has_value());
  EXPECT_EQ(fmd.schema[9].name, "list");
  EXPECT_EQ(fmd.schema[9].field_id.value(), 6);

  ASSERT_TRUE(fmd.schema[10].field_id.has_value());
  EXPECT_EQ(fmd.schema[10].name, "list");
  EXPECT_EQ(fmd.schema[10].field_id.value(), 7);
  auto const& encodings = fmd.row_groups[0].columns[2].meta_data.encodings;
  EXPECT_NE(std::ranges::find(encodings, cudf::io::parquet::Encoding::DELTA_BINARY_PACKED),
            encodings.end());
}

TEST_F(ParquetWriterTest, Decimal128DeltaByteArray)
{
  // decimal128 in cuDF maps to FIXED_LEN_BYTE_ARRAY, which is allowed by the spec to use
  // DELTA_BYTE_ARRAY encoding. But this use is not implemented in cuDF.
  __int128_t val0 = 0xa1b2'c3d4'e5f6ULL;
  __int128_t val1 = val0 << 80;
  column_wrapper<numeric::decimal128> col0{{numeric::decimal128(val0, numeric::scale_type{0}),
                                            numeric::decimal128(val1, numeric::scale_type{0})}};

  auto expected = table_view{{col0, col0}};
  cudf::io::table_input_metadata table_metadata(expected);
  table_metadata.column_metadata[0]
    .set_name("decimal128")
    .set_encoding(cudf::io::column_encoding::DELTA_BYTE_ARRAY)
    .set_nullability(false);

  auto const filepath = temp_env->get_temp_filepath("Decimal128DeltaByteArray.parquet");
  cudf::io::parquet_writer_options const out_opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, expected)
      .compression(cudf::io::compression_type::NONE)
      .metadata(table_metadata);
  EXPECT_CUDF_LOG_WARN(cudf::io::write_parquet(out_opts));

  auto const source = cudf::io::datasource::create(filepath);
  cudf::io::parquet::FileMetaData fmd;
  read_footer(source, &fmd);

  // make sure DELTA_BYTE_ARRAY was not used
  EXPECT_NE(fmd.row_groups[0].columns[0].meta_data.encodings[0],
            cudf::io::parquet::Encoding::DELTA_BYTE_ARRAY);
}

TEST_F(ParquetWriterTest, DeltaBinaryStartsWithNulls)
{
  // test that the DELTA_BINARY_PACKED writer can properly encode a column that begins with
  // more than 129 nulls
  constexpr int num_rows  = 500;
  constexpr int num_nulls = 150;

  auto const ones = cuda::make_constant_iterator(1);
  auto valids     = cudf::detail::make_counting_transform_iterator(
    0, [num_nulls](auto i) { return i >= num_nulls; });
  auto const col      = cudf::test::fixed_width_column_wrapper<int>{ones, ones + num_rows, valids};
  auto const expected = table_view({col});

  auto const filepath = temp_env->get_temp_filepath("DeltaBinaryStartsWithNulls.parquet");
  cudf::io::parquet_writer_options out_opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, expected)
      .write_v2_headers(true)
      .dictionary_policy(cudf::io::dictionary_policy::NEVER);
  cudf::io::write_parquet(out_opts);

  cudf::io::parquet_reader_options in_opts =
    cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath});
  auto result = cudf::io::read_parquet(in_opts);
  CUDF_TEST_EXPECT_TABLES_EQUAL(expected, result.tbl->view());
}

TEST_F(ParquetWriterTest, DeltaBinaryNzIdxTailIteration33)
{
  // Exercise a non-null DELTA_BINARY_PACKED column whose row count crosses one 32-value
  // non-null index word. This guards the writer tail path from dropping or corrupting the
  // final value after the last full word.
  constexpr int num_rows = 33;

  auto const values = cuda::counting_iterator<int32_t>{0};
  auto const col =
    cudf::test::fixed_width_column_wrapper<int32_t>{values, values + num_rows, no_nulls()};
  auto const expected = table_view({col});

  auto const filepath = temp_env->get_temp_filepath("DeltaBinaryNzIdxTailIteration33.parquet");
  cudf::io::parquet_writer_options out_opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, expected)
      .write_v2_headers(true)
      .dictionary_policy(cudf::io::dictionary_policy::NEVER);
  cudf::io::write_parquet(out_opts);

  cudf::io::parquet_reader_options in_opts =
    cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath});
  auto result = cudf::io::read_parquet(in_opts);
  CUDF_TEST_EXPECT_TABLES_EQUAL(expected, result.tbl->view());
}

TEST_F(ParquetWriterTest, DeltaBinaryMixedMiniBlockWidths)
{
  constexpr int num_rows   = 100'000;
  constexpr int run_length = 96;

  // Runs of small steps separated by jumps wider than 32 bits, so that each block mixes
  // mini-blocks of at most 32 bits and of more than 32 bits
  std::mt19937_64 engine{31337};
  std::uniform_int_distribution<int64_t> jump{int64_t{1} << 40, int64_t{1} << 50};
  std::uniform_int_distribution<int64_t> step{0, (int64_t{1} << 10) - 1};
  std::vector<int64_t> values(num_rows);
  int64_t value = 0;
  for (int i = 0; i < num_rows; ++i) {
    value += (i % run_length == 0) ? jump(engine) : step(engine);
    values[i] = value;
  }
  auto const col      = column_wrapper<int64_t>{values.begin(), values.end(), no_nulls()};
  auto const expected = table_view({col});

  cudf::io::table_input_metadata expected_metadata(expected);
  expected_metadata.column_metadata[0].set_encoding(cudf::io::column_encoding::DELTA_BINARY_PACKED);

  auto const filepath = temp_env->get_temp_filepath("DeltaBinaryMixedMiniBlockWidths.parquet");
  cudf::io::parquet_writer_options out_opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, expected)
      .metadata(expected_metadata);
  cudf::io::write_parquet(out_opts);

  cudf::io::parquet_reader_options in_opts =
    cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath});
  auto result = cudf::io::read_parquet(in_opts);
  CUDF_TEST_EXPECT_TABLES_EQUAL(expected, result.tbl->view());
}

std::pair<std::unique_ptr<cudf::table>, cudf::io::table_input_metadata>
make_byte_stream_split_table(bool as_struct)
{
  constexpr auto num_rows = 100;
  std::mt19937 engine{31337};
  auto col0_data = random_values<int32_t>(num_rows);
  auto col1_data = random_values<int64_t>(num_rows);
  auto col2_data = random_values<float>(num_rows);
  auto col3_data = random_values<double>(num_rows);
  auto col4_data = random_values<int8_t>(num_rows);
  auto col5_data = random_values<int16_t>(num_rows);
  auto col6_data = random_values<uint8_t>(num_rows);
  auto col7_data = random_values<uint16_t>(num_rows);

  column_wrapper<int32_t> col0{col0_data.begin(), col0_data.end(), no_nulls()};
  column_wrapper<int64_t> col1{col1_data.begin(), col1_data.end(), no_nulls()};
  column_wrapper<float> col2{col2_data.begin(), col2_data.end(), no_nulls()};
  column_wrapper<double> col3{col3_data.begin(), col3_data.end(), no_nulls()};
  // 8- and 16-bit integers are stored as INT32
  column_wrapper<int8_t> col4{col4_data.begin(), col4_data.end(), no_nulls()};
  column_wrapper<int16_t> col5{col5_data.begin(), col5_data.end(), no_nulls()};
  column_wrapper<uint8_t> col6{col6_data.begin(), col6_data.end(), no_nulls()};
  column_wrapper<uint16_t> col7{col7_data.begin(), col7_data.end(), no_nulls()};

  // throw in a list to make sure both decoders are working
  auto col8 = make_parquet_list_col<int32_t>(engine, num_rows, 5, true);

  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.reserve(9);
  columns.push_back(col0.release());
  columns.push_back(col1.release());
  columns.push_back(col2.release());
  columns.push_back(col3.release());
  columns.push_back(col4.release());
  columns.push_back(col5.release());
  columns.push_back(col6.release());
  columns.push_back(col7.release());
  columns.push_back(std::move(col8));

  return [&]() -> std::pair<std::unique_ptr<cudf::table>, cudf::io::table_input_metadata> {
    auto const encoding = cudf::io::column_encoding::BYTE_STREAM_SPLIT;

    // make as a nested struct
    if (as_struct) {
      auto valids                  = cudf::test::iterators::valids_at_multiples_of(2);
      auto [null_mask, null_count] = cudf::test::detail::make_null_mask(valids, valids + num_rows);

      std::vector<std::unique_ptr<cudf::column>> table_cols;
      table_cols.push_back(
        cudf::make_structs_column(num_rows, std::move(columns), null_count, std::move(null_mask)));

      auto tbl      = std::make_unique<cudf::table>(std::move(table_cols));
      auto expected = table_view{*tbl};

      cudf::io::table_input_metadata expected_metadata(expected);
      expected_metadata.column_metadata[0].set_name("struct");
      expected_metadata.column_metadata[0].set_encoding(encoding);

      expected_metadata.column_metadata[0].child(0).set_name("int32s");
      expected_metadata.column_metadata[0].child(1).set_name("int64s");
      expected_metadata.column_metadata[0].child(2).set_name("floats");
      expected_metadata.column_metadata[0].child(3).set_name("doubles");
      expected_metadata.column_metadata[0].child(4).set_name("int8s");
      expected_metadata.column_metadata[0].child(5).set_name("int16s");
      expected_metadata.column_metadata[0].child(6).set_name("uint8s");
      expected_metadata.column_metadata[0].child(7).set_name("uint16s");
      expected_metadata.column_metadata[0].child(8).set_name("int32list");
      for (int idx = 0; idx <= 7; idx++) {
        expected_metadata.column_metadata[0].child(idx).set_encoding(encoding);
      }
      expected_metadata.column_metadata[0].child(8).child(1).set_encoding(encoding);

      return {std::move(tbl), expected_metadata};
    }

    // make flat
    auto tbl      = std::make_unique<cudf::table>(std::move(columns));
    auto expected = table_view{*tbl};

    cudf::io::table_input_metadata expected_metadata(expected);
    expected_metadata.column_metadata[0].set_name("int32s");
    expected_metadata.column_metadata[1].set_name("int64s");
    expected_metadata.column_metadata[2].set_name("floats");
    expected_metadata.column_metadata[3].set_name("doubles");
    expected_metadata.column_metadata[4].set_name("int8s");
    expected_metadata.column_metadata[5].set_name("int16s");
    expected_metadata.column_metadata[6].set_name("uint8s");
    expected_metadata.column_metadata[7].set_name("uint16s");
    expected_metadata.column_metadata[8].set_name("int32list");
    for (int idx = 0; idx <= 7; idx++) {
      expected_metadata.column_metadata[idx].set_encoding(encoding);
    }

    expected_metadata.column_metadata[8].child(1).set_encoding(encoding);
    return {std::move(tbl), expected_metadata};
  }();
}

TEST_F(ParquetWriterTest, ByteStreamSplit)
{
  auto [expected, expected_metadata] = make_byte_stream_split_table(false);

  auto const filepath = temp_env->get_temp_filepath("ByteStreamSplit.parquet");
  cudf::io::parquet_writer_options out_opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, *expected)
      .metadata(expected_metadata);
  cudf::io::write_parquet(out_opts);

  cudf::io::parquet_reader_options in_opts =
    cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath});
  auto result = cudf::io::read_parquet(in_opts);

  CUDF_TEST_EXPECT_TABLES_EQUAL(*expected, result.tbl->view());
}

TEST_F(ParquetWriterTest, ByteStreamSplitStruct)
{
  auto [expected, expected_metadata] = make_byte_stream_split_table(true);

  auto const filepath = temp_env->get_temp_filepath("ByteStreamSplitStruct.parquet");
  cudf::io::parquet_writer_options out_opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, *expected)
      .metadata(expected_metadata);
  cudf::io::write_parquet(out_opts);

  cudf::io::parquet_reader_options in_opts =
    cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath});
  auto result = cudf::io::read_parquet(in_opts);

  CUDF_TEST_EXPECT_TABLES_EQUAL(*expected, result.tbl->view());
}

TEST_F(ParquetWriterTest, DecimalByteStreamSplit)
{
  constexpr cudf::size_type num_rows = 100;
  auto seq_col0                      = random_values<int32_t>(num_rows);
  auto seq_col1                      = random_values<int64_t>(num_rows);
  auto seq_col2                      = random_values<__int128_t>(num_rows);

  auto col0 = cudf::test::fixed_point_column_wrapper<int32_t>{
    seq_col0.begin(), seq_col0.end(), no_nulls(), numeric::scale_type{-5}};
  auto col1 = cudf::test::fixed_point_column_wrapper<int64_t>{
    seq_col1.begin(), seq_col1.end(), no_nulls(), numeric::scale_type{-9}};
  auto col2 = cudf::test::fixed_point_column_wrapper<__int128_t>{
    seq_col1.begin(), seq_col1.end(), no_nulls(), numeric::scale_type{-11}};

  auto expected = table_view({col0, col1, col2});
  cudf::io::table_input_metadata expected_metadata(expected);
  expected_metadata.column_metadata[0].set_name("int32s").set_decimal_precision(7);
  expected_metadata.column_metadata[1].set_name("int64s").set_decimal_precision(11);
  expected_metadata.column_metadata[2].set_name("int128s").set_decimal_precision(22);
  for (auto& col_meta : expected_metadata.column_metadata) {
    col_meta.set_encoding(cudf::io::column_encoding::BYTE_STREAM_SPLIT);
  }

  auto const filepath = temp_env->get_temp_filepath("DecimalByteStreamSplit.parquet");
  cudf::io::parquet_writer_options args =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, expected)
      .metadata(expected_metadata);
  cudf::io::write_parquet(args);

  cudf::io::parquet_reader_options read_opts =
    cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath});
  auto result = cudf::io::read_parquet(read_opts);

  CUDF_TEST_EXPECT_TABLES_EQUAL(expected, result.tbl->view());
}

TEST_F(ParquetWriterTest, DurationByteStreamSplit)
{
  test_durations([](auto i) { return true; }, true, false);
  test_durations([](auto i) { return (i % 2) != 0; }, true, false);
  test_durations([](auto i) { return (i % 3) != 0; }, true, false);
  test_durations([](auto i) { return false; }, true, false);

  test_durations([](auto i) { return true; }, true, true);
  test_durations([](auto i) { return (i % 2) != 0; }, true, true);
  test_durations([](auto i) { return (i % 3) != 0; }, true, true);
  test_durations([](auto i) { return false; }, true, true);
}

TEST_F(ParquetWriterTest, WriteFixedLenByteArray)
{
  srand(31337);
  using cudf::io::parquet::Encoding;
  constexpr int fixed_width          = 64;
  constexpr int narrow_width         = sizeof(__int128_t);
  constexpr cudf::size_type num_rows = 200;

  // a num_rows X width list column of random bytes
  auto const make_fixed_len_column = [&](int width) {
    std::vector<uint8_t> data(num_rows * width);
    std::vector<cudf::size_type> offsets(num_rows + 1);
    int cur_offset = 0;
    for (int i = 0; i < num_rows; i++) {
      offsets[i] = cur_offset;
      for (int j = 0; j < width; j++, cur_offset++) {
        data[cur_offset] = rand() & 0xff;
      }
    }
    offsets[num_rows] = cur_offset;

    auto data_child = cudf::test::fixed_width_column_wrapper<uint8_t>(data.begin(), data.end());
    auto off_child =
      cudf::test::fixed_width_column_wrapper<int32_t>(offsets.begin(), offsets.end());
    return cudf::make_lists_column(num_rows,
                                   off_child.release(),
                                   data_child.release(),
                                   0,
                                   cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
  };
  auto const col        = make_fixed_len_column(fixed_width);
  auto const narrow_col = make_fixed_len_column(narrow_width);

  auto expected = table_view{{*col, *col, *col, *col, *narrow_col}};
  cudf::io::table_input_metadata expected_metadata(expected);

  expected_metadata.column_metadata[0]
    .set_name("flba_plain")
    .set_type_length(fixed_width)
    .set_encoding(cudf::io::column_encoding::PLAIN)
    .set_output_as_binary(true);
  expected_metadata.column_metadata[1]
    .set_name("flba_split")
    .set_type_length(fixed_width)
    .set_encoding(cudf::io::column_encoding::BYTE_STREAM_SPLIT)
    .set_output_as_binary(true);
  expected_metadata.column_metadata[2]
    .set_name("flba_delta")
    .set_type_length(fixed_width)
    .set_encoding(cudf::io::column_encoding::DELTA_BYTE_ARRAY)
    .set_output_as_binary(true);
  expected_metadata.column_metadata[3]
    .set_name("flba_dict")
    .set_type_length(fixed_width)
    .set_encoding(cudf::io::column_encoding::DICTIONARY)
    .set_output_as_binary(true);
  expected_metadata.column_metadata[4]
    .set_name("flba_narrow")
    .set_type_length(narrow_width)
    .set_encoding(cudf::io::column_encoding::PLAIN)
    .set_output_as_binary(true);

  // Fixed-length min/max values are never truncated. They are omitted, along with the column
  // index, if wider than both the truncate length and `__int128_t` (0 = no truncation)
  for (auto const truncate_length : {8, fixed_width / 2, fixed_width, 0}) {
    SCOPED_TRACE("truncate_length=" + std::to_string(truncate_length));
    auto filepath = temp_env->get_temp_filepath("WriteFixedLenByteArray.parquet");
    cudf::io::parquet_writer_options out_opts =
      cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, expected)
        .metadata(expected_metadata)
        .stats_level(cudf::io::statistics_freq::STATISTICS_COLUMN)
        .statistics_truncate_length(truncate_length);
    cudf::io::write_parquet(out_opts);

    cudf::io::parquet_reader_options in_opts =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath});
    auto result = cudf::io::read_parquet(in_opts);

    CUDF_TEST_EXPECT_TABLES_EQUAL(expected, result.tbl->view());

    // check page headers to make sure each column is encoded with the appropriate encoder
    auto const source = cudf::io::datasource::create(filepath);
    cudf::io::parquet::FileMetaData fmd;
    read_footer(source, &fmd);

    // check that the schema retains the FIXED_LEN_BYTE_ARRAY type
    for (int i = 1; i <= 5; i++) {
      EXPECT_EQ(fmd.schema[i].type, cudf::io::parquet::Type::FIXED_LEN_BYTE_ARRAY);
      EXPECT_EQ(fmd.schema[i].type_length, i == 5 ? narrow_width : fixed_width);
    }

    auto const& columns = fmd.row_groups[0].columns;
    for (size_t c = 0; c < columns.size(); c++) {
      SCOPED_TRACE("column=" + std::to_string(c));
      auto const& chunk = columns[c];
      auto const& stats = get_statistics(chunk);
      auto const width  = fmd.schema[c + 1].type_length;
      auto const is_omitted =
        truncate_length != 0 and width > std::max(truncate_length, narrow_width);
      if (is_omitted) {
        EXPECT_FALSE(stats.min_value.has_value());
        EXPECT_FALSE(stats.max_value.has_value());
        EXPECT_FALSE(stats.is_min_value_exact.has_value());
        EXPECT_FALSE(stats.is_max_value_exact.has_value());
        EXPECT_EQ(chunk.column_index_length, 0);
        continue;
      }
      EXPECT_EQ(stats.min_value->size(), width);
      EXPECT_EQ(stats.max_value->size(), width);
      EXPECT_TRUE(stats.is_min_value_exact.value());
      EXPECT_TRUE(stats.is_max_value_exact.value());
      auto const ci = read_column_index(source, chunk);
      EXPECT_EQ(ci.min_values[0].size(), width);
      EXPECT_EQ(ci.max_values[0].size(), width);
    }

    // no nulls and no repetition, so the only encoding used should be for the data.
    auto const expect_enc = [&fmd](int idx, cudf::io::parquet::Encoding enc) {
      EXPECT_EQ(fmd.row_groups[0].columns[idx].meta_data.encodings[0], enc);
    };

    // requested plain
    expect_enc(0, Encoding::PLAIN);
    // requested byte_stream_split
    expect_enc(1, Encoding::BYTE_STREAM_SPLIT);
    // requested delta_byte_array
    expect_enc(2, Encoding::DELTA_BYTE_ARRAY);
    // requested dictionary, but should fall back to plain
    // TODO: update if we get FLBA working with dictionary encoding
    expect_enc(3, Encoding::PLAIN);
  }
}

/////////////////////////////////////////////////////////////
// custom mem mapped data sink that supports device writes
template <bool supports_device_writes>
class custom_test_memmap_sink : public cudf::io::data_sink {
 public:
  explicit custom_test_memmap_sink(std::vector<char>* mm_writer_buf)
  {
    mm_writer = cudf::io::data_sink::create(mm_writer_buf);
  }

  ~custom_test_memmap_sink() override { mm_writer->flush(); }

  void host_write(void const* data, size_t size) override { mm_writer->host_write(data, size); }

  [[nodiscard]] bool supports_device_write() const override { return supports_device_writes; }

  void device_write(void const* gpu_data, size_t size, cuda::stream_ref stream) override
  {
    this->device_write_async(gpu_data, size, stream).get();
  }

  std::future<void> device_write_async(void const* gpu_data,
                                       size_t size,
                                       cuda::stream_ref stream) override
  {
    return std::async(std::launch::deferred, [=, this] {
      char* ptr = nullptr;
      CUDF_CUDA_TRY(cudaMallocHost(&ptr, size));
      CUDF_CUDA_TRY(cudaMemcpyAsync(ptr, gpu_data, size, cudaMemcpyDefault, stream.get()));
      stream.sync();
      mm_writer->host_write(ptr, size);
      CUDF_CUDA_TRY(cudaFreeHost(ptr));
    });
  }

  void flush() override { mm_writer->flush(); }

  size_t bytes_written() override { return mm_writer->bytes_written(); }

 private:
  std::unique_ptr<data_sink> mm_writer;
};

////////////////////////
// Numeric type tests

// Typed test fixture for numeric type tests
template <typename T>
struct ParquetWriterNumericTypeTest : public ParquetWriterTest {
  auto type() { return cudf::data_type{cudf::type_to_id<T>()}; }
};

TYPED_TEST_SUITE(ParquetWriterNumericTypeTest, SupportedTypes);

TYPED_TEST(ParquetWriterNumericTypeTest, SingleColumn)
{
  auto sequence =
    cudf::detail::make_counting_transform_iterator(0, [](auto i) { return TypeParam(i % 400); });

  constexpr auto num_rows = 800;
  column_wrapper<TypeParam> col(sequence, sequence + num_rows, no_nulls());

  auto expected = table_view{{col}};

  auto filepath = temp_env->get_temp_filepath("SingleColumn.parquet");
  cudf::io::parquet_writer_options out_opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, expected);
  cudf::io::write_parquet(out_opts);

  cudf::io::parquet_reader_options in_opts =
    cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath});
  auto result = cudf::io::read_parquet(in_opts);

  CUDF_TEST_EXPECT_TABLES_EQUAL(expected, result.tbl->view());
}

TYPED_TEST(ParquetWriterNumericTypeTest, SingleColumnWithNulls)
{
  auto sequence =
    cudf::detail::make_counting_transform_iterator(0, [](auto i) { return TypeParam(i); });
  auto validity = cudf::test::iterators::nulls_at_multiples_of(2);

  constexpr auto num_rows = 100;
  column_wrapper<TypeParam> col(sequence, sequence + num_rows, validity);

  auto expected = table_view{{col}};

  auto filepath = temp_env->get_temp_filepath("SingleColumnWithNulls.parquet");
  cudf::io::parquet_writer_options out_opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, expected);
  cudf::io::write_parquet(out_opts);

  cudf::io::parquet_reader_options in_opts =
    cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath});
  auto result = cudf::io::read_parquet(in_opts);

  CUDF_TEST_EXPECT_TABLES_EQUAL(expected, result.tbl->view());
}

/////////////////////////
// timestamp type tests

// Typed test fixture for timestamp type tests
template <typename T>
struct ParquetWriterTimestampTypeTest : public ParquetWriterTest {
  auto type() { return cudf::data_type{cudf::type_to_id<T>()}; }
};

TYPED_TEST_SUITE(ParquetWriterTimestampTypeTest, SupportedTimestampTypes);

TYPED_TEST(ParquetWriterTimestampTypeTest, Timestamps)
{
  auto sequence = cudf::detail::make_counting_transform_iterator(
    0, [](auto i) { return ((std::rand() / 10000) * 1000); });

  constexpr auto num_rows = 100;
  column_wrapper<TypeParam, typename decltype(sequence)::value_type> col(
    sequence, sequence + num_rows, no_nulls());

  auto expected = table_view{{col}};

  auto filepath = temp_env->get_temp_filepath("Timestamps.parquet");
  cudf::io::parquet_writer_options out_opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, expected);
  cudf::io::write_parquet(out_opts);

  cudf::io::parquet_reader_options in_opts =
    cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
      .timestamp_type(this->type());
  auto result = cudf::io::read_parquet(in_opts);

  CUDF_TEST_EXPECT_TABLES_EQUAL(expected, result.tbl->view());
}

TYPED_TEST(ParquetWriterTimestampTypeTest, TimestampsWithNulls)
{
  auto sequence = cudf::detail::make_counting_transform_iterator(
    0, [](auto i) { return ((std::rand() / 10000) * 1000); });
  auto validity =
    cudf::detail::make_counting_transform_iterator(0, [](auto i) { return (i > 30) && (i < 60); });

  constexpr auto num_rows = 100;
  column_wrapper<TypeParam, typename decltype(sequence)::value_type> col(
    sequence, sequence + num_rows, validity);

  auto expected = table_view{{col}};

  auto filepath = temp_env->get_temp_filepath("TimestampsWithNulls.parquet");
  cudf::io::parquet_writer_options out_opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, expected);
  cudf::io::write_parquet(out_opts);

  cudf::io::parquet_reader_options in_opts =
    cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
      .timestamp_type(this->type());
  auto result = cudf::io::read_parquet(in_opts);

  CUDF_TEST_EXPECT_TABLES_EQUAL(expected, result.tbl->view());
}

TYPED_TEST(ParquetWriterTimestampTypeTest, TimestampOverflow)
{
  constexpr int64_t max = std::numeric_limits<int64_t>::max();
  auto sequence = cudf::detail::make_counting_transform_iterator(0, [](auto i) { return max - i; });

  constexpr auto num_rows = 100;
  column_wrapper<TypeParam, typename decltype(sequence)::value_type> col(
    sequence, sequence + num_rows, no_nulls());
  table_view expected({col});

  auto filepath = temp_env->get_temp_filepath("ParquetTimestampOverflow.parquet");
  cudf::io::parquet_writer_options out_opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, expected);
  cudf::io::write_parquet(out_opts);

  cudf::io::parquet_reader_options in_opts =
    cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
      .timestamp_type(this->type());
  auto result = cudf::io::read_parquet(in_opts);

  CUDF_TEST_EXPECT_TABLES_EQUAL(expected, result.tbl->view());
}

TYPED_TEST(ParquetWriterTimestampTypeTest, TimestampsByteStreamSplit)
{
  srand(42);
  auto sequence = cudf::detail::make_counting_transform_iterator(
    0, [](auto i) { return ((std::rand() / 10000) * 1000); });

  constexpr auto num_rows = 100;
  column_wrapper<TypeParam, typename decltype(sequence)::value_type> col(
    sequence, sequence + num_rows, no_nulls());

  auto expected = table_view{{col}};

  cudf::io::table_input_metadata expected_metadata(expected);
  expected_metadata.column_metadata[0].set_encoding(cudf::io::column_encoding::BYTE_STREAM_SPLIT);

  auto filepath = temp_env->get_temp_filepath("TimestampsByteStreamSplit.parquet");
  cudf::io::parquet_writer_options out_opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, expected)
      .metadata(expected_metadata);
  cudf::io::write_parquet(out_opts);

  cudf::io::parquet_reader_options in_opts =
    cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
      .timestamp_type(this->type());
  auto result = cudf::io::read_parquet(in_opts);

  CUDF_TEST_EXPECT_TABLES_EQUAL(expected, result.tbl->view());
}

//////////////////////////////
// writer stress tests

// Base test fixture for "stress" tests
struct ParquetWriterStressTest : public cudf::test::BaseFixture {};

// Keep row groups aligned with the default 5,000-row page-fragment size.
constexpr cudf::size_type stress_rows_per_row_group = 65'000;
constexpr cudf::size_type stress_num_row_groups     = 4;
constexpr cudf::size_type stress_num_rows = stress_rows_per_row_group * stress_num_row_groups;

template <bool supports_device_writes>
void write_stress_table(std::unique_ptr<cudf::table> const& expected)
{
  std::vector<char> mm_buf;
  mm_buf.reserve(4 * 1024 * 1024 * 16);
  custom_test_memmap_sink<supports_device_writes> custom_sink(&mm_buf);

  // Exercise multiple row groups without depending on the default row-group size.
  cudf::io::parquet_writer_options args =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{&custom_sink}, *expected)
      .row_group_size_rows(stress_rows_per_row_group);
  cudf::io::write_parquet(args);

  auto const source = cudf::io::source_info{
    cudf::host_span{reinterpret_cast<std::byte const*>(mm_buf.data()), mm_buf.size()}};
  EXPECT_EQ(cudf::io::read_parquet_metadata(source).num_rowgroups(), stress_num_row_groups);

  cudf::io::parquet_reader_options custom_args = cudf::io::parquet_reader_options::builder(source);
  auto custom_tbl                              = cudf::io::read_parquet(custom_args);
  CUDF_TEST_EXPECT_TABLES_EQUAL(custom_tbl.tbl->view(), expected->view());
}

TEST_F(ParquetWriterStressTest, LargeTableWeakCompression)
{
  srand(31337);
  write_stress_table<false>(create_random_fixed_table<int>(16, stress_num_rows, false));
}

TEST_F(ParquetWriterStressTest, LargeTableGoodCompression)
{
  srand(31337);
  write_stress_table<false>(
    create_compressible_fixed_table<int>(16, stress_num_rows, 128 * 1024, false));
}

TEST_F(ParquetWriterStressTest, LargeTableWithValids)
{
  srand(31337);
  write_stress_table<false>(create_compressible_fixed_table<int>(16, stress_num_rows, 6, true));
}

TEST_F(ParquetWriterStressTest, DeviceWriteLargeTableWeakCompression)
{
  srand(31337);
  write_stress_table<true>(create_random_fixed_table<int>(16, stress_num_rows, false));
}

TEST_F(ParquetWriterStressTest, DeviceWriteLargeTableGoodCompression)
{
  srand(31337);
  write_stress_table<true>(
    create_compressible_fixed_table<int>(16, stress_num_rows, 128 * 1024, false));
}

TEST_F(ParquetWriterStressTest, DeviceWriteLargeTableWithValids)
{
  srand(31337);
  write_stress_table<true>(create_compressible_fixed_table<int>(16, stress_num_rows, 6, true));
}

TEST_F(ParquetWriterTest, ReturnedFooterMetadata)
{
  auto table    = create_random_fixed_table<int>(5, 10, true);
  auto filepath = temp_env->get_temp_filepath("ReturnedMetadata.parquet");

  // Write the table and get the returned footer buffer
  cudf::io::parquet_writer_options args =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, *table);
  auto footer = cudf::io::write_parquet(args);

  ASSERT_NE(footer, nullptr);
  ASSERT_FALSE(footer->empty());

  // Read file metadata from the returned buffer from the writer
  cudf::io::parquet::FileMetaData fmd_footer;
  auto footer_source = cudf::io::datasource::create(
    cudf::host_span{reinterpret_cast<std::byte const*>(footer->data()), footer->size()});
  read_footer(footer_source, &fmd_footer);

  // Read file metadata from the written parquet file
  auto file_source    = cudf::io::make_datasources(cudf::io::source_info{filepath});
  auto const fmd_file = cudf::io::read_parquet_footers(file_source).front();

  // Compare key metadata fields
  EXPECT_EQ(fmd_footer.num_rows, fmd_file.num_rows);
  EXPECT_EQ(fmd_footer.row_groups.size(), fmd_file.row_groups.size());
  EXPECT_EQ(fmd_footer.schema.size(), fmd_file.schema.size());
  EXPECT_EQ(fmd_footer.created_by, fmd_file.created_by);
  EXPECT_EQ(fmd_footer.column_orders.has_value(), fmd_file.column_orders.has_value());
}

TEST_F(ParquetWriterTest, ReturnedFooterMetadataFilePaths)
{
  auto constexpr nrows = 10;
  auto constexpr ncols = 5;
  auto table           = create_random_fixed_table<int>(ncols, nrows, true);

  std::vector<std::string> filepaths{temp_env->get_temp_filepath("ReturnedMetadataPath1.parquet"),
                                     temp_env->get_temp_filepath("ReturnedMetadataPath2.parquet")};
  cudf::io::parquet_writer_options args =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info(filepaths), *table)
      .partitions(std::vector<cudf::io::partition_info>{{0, nrows / 2}, {nrows / 2, nrows / 2}})
      .column_chunks_file_paths(filepaths);
  auto footer_buffer = cudf::io::write_parquet(args);

  ASSERT_NE(footer_buffer, nullptr);
  ASSERT_FALSE(footer_buffer->empty());
  cudf::io::parquet::FileMetaData fmd_footer;
  auto footer_source = cudf::io::datasource::create(cudf::host_span{
    reinterpret_cast<std::byte const*>(footer_buffer->data()), footer_buffer->size()});
  read_footer(footer_source, &fmd_footer);

  EXPECT_EQ(fmd_footer.num_rows, nrows);
  EXPECT_EQ(fmd_footer.row_groups.size(), 2);
  EXPECT_EQ(fmd_footer.row_groups[0].columns[0].file_path, filepaths[0]);
  EXPECT_EQ(fmd_footer.row_groups[1].columns[0].file_path, filepaths[1]);

  // Read file metadata from the written parquet file
  auto sources         = cudf::io::make_datasources(cudf::io::source_info{filepaths});
  auto const fmd_files = cudf::io::read_parquet_footers(sources);

  EXPECT_EQ(fmd_files.size(), 2);
  EXPECT_EQ(fmd_files[0].num_rows, nrows / 2);
  EXPECT_EQ(fmd_files[1].num_rows, nrows / 2);
}

TEST_F(ParquetWriterTest, DISABLED_SizeTypeOverflow)
{
  constexpr auto num_rows = std::numeric_limits<cudf::size_type>::max();

  auto const val = cudf::numeric_scalar<bool>(true);
  auto const col = cudf::make_column_from_scalar(val, num_rows);
  ASSERT_EQ(col->size(), num_rows);

  std::vector<char> buffer;
  buffer.reserve(num_rows);
  cudf::io::parquet_writer_options const options = cudf::io::parquet_writer_options::builder(
    cudf::io::sink_info{&buffer}, cudf::table_view({col->view()}));
  EXPECT_NO_THROW(cudf::io::write_parquet(options));

  cudf::io::parquet_reader_options const read_opts = cudf::io::parquet_reader_options::builder(
    cudf::io::source_info{cudf::host_span<char const>(buffer.data(), buffer.size())});
  auto const result = cudf::io::read_parquet(read_opts);

  CUDF_TEST_EXPECT_TABLES_EQUAL(cudf::table_view({col->view()}), result.tbl->view());
}

struct ParquetWriterSizeLimitsPageModeTest : public ParquetWriterTest,
                                             public ::testing::WithParamInterface<bool> {};

INSTANTIATE_TEST_CASE_P(PageHeaderVersion,
                        ParquetWriterSizeLimitsPageModeTest,
                        ::testing::Values(false, true));

TEST_P(ParquetWriterSizeLimitsPageModeTest, DISABLED_WideRowsSplitFragmentsAndRowGroups)
{
  auto const write_v2_headers = GetParam();

  // Four rows of 1GB data each. The writer must shrink page fragments to fit them in a page, and
  // then also produce at least two row groups to keep each buffer within `EncColumnChunk`'s
  // addressable range (UINT32_MAX).
  constexpr cudf::size_type num_rows         = 4;
  constexpr cudf::size_type elements_per_row = 250'000'000;

  auto const col      = make_wide_list_column<int32_t>(num_rows, elements_per_row);
  auto const expected = cudf::table_view{{col->view()}};

  auto const filepath = temp_env->get_temp_filepath("WideRowsSplitFragments.parquet");
  cudf::io::parquet_writer_options const out_opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, expected)
      .compression(cudf::io::compression_type::NONE)
      .dictionary_policy(cudf::io::dictionary_policy::NEVER)
      .stats_level(cudf::io::STATISTICS_NONE)
      .write_v2_headers(write_v2_headers)
      .row_group_size_bytes(std::numeric_limits<size_t>::max())
      .row_group_size_rows(1'000'000)
      .max_page_size_bytes(512 * 1024)
      .max_page_size_rows(20'000)
      .max_page_fragment_size(5'000);
  cudf::io::write_parquet(out_opts);

  auto const metadata = cudf::io::read_parquet_metadata(cudf::io::source_info{filepath});
  EXPECT_EQ(metadata.num_rows(), num_rows);
  EXPECT_GT(metadata.num_rowgroups(), 1);

  auto const last_rowgroup = metadata.num_rowgroups() - 1;
  auto const rows_in_last_rowgroup =
    static_cast<cudf::size_type>(metadata.rowgroup_metadata()[last_rowgroup].at("num_rows"));
  cudf::io::parquet_reader_options const in_opts =
    cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath})
      .row_groups({{last_rowgroup}});
  auto const result = cudf::io::read_parquet(in_opts);

  auto const expected_tail =
    cudf::slice(col->view(), {num_rows - rows_in_last_rowgroup, num_rows}).front();
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result.tbl->view().column(0), expected_tail);
}
