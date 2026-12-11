/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "orc_chunked_test_utils.hpp"

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/io_metadata_utilities.hpp>
#include <cudf_test/iterator_utilities.hpp>
#include <cudf_test/table_utilities.hpp>
#include <cudf_test/testing_main.hpp>

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/detail/iterator.cuh>
#include <cudf/io/orc.hpp>
#include <cudf/io/orc_metadata.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/span.hpp>

#include <rmm/exec_policy.hpp>

#include <cuda/buffer>
#include <cuda/iterator>
#include <thrust/transform.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <ranges>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace orc_chunked_test;

using OrcChunkedReaderInputLimitTest = cudf::test::BaseFixture;
using OrcReaderTest                  = cudf::test::BaseFixture;
using cudf::table_view;

template <typename T, typename SourceElement = T>
using column_wrapper = cudf::test::fixed_width_column_wrapper<T, SourceElement>;

auto const temp_env = static_cast<cudf::test::TempDirTestEnvironment*>(
  ::testing::AddGlobalTestEnvironment(new cudf::test::TempDirTestEnvironment));

struct offset_gen {
  int const group_size;
  __device__ int operator()(int i) const { return i * group_size; }
};

template <typename T>
struct value_gen {
  __device__ T operator()(int i) const { return i % 1024; }
};

struct char_values {
  __device__ int8_t operator()(int i) const
  {
    int const index = (i / 2) % 3;
    // Generate repeating 3-runs of 2 values each: "aabbccaabbcc...".
    return index == 0 ? 'a' : (index == 1 ? 'b' : 'c');
  }
};

}  // namespace

TEST_F(OrcChunkedReaderInputLimitTest, ListType)
{
  // this test runs over 3 hours when racecheck is used
  if (getenv("LIBCUDF_RACECHECK_ENABLED")) { GTEST_SKIP() << "Takes over 3 hours under racecheck"; }

  int constexpr num_rows  = 25'000'000;
  int constexpr list_size = 4;

  auto const stream = cudf::get_default_stream();
  auto const iter   = cuda::counting_iterator<int32_t>{0};

  auto offset_col = cudf::make_fixed_width_column(
    cudf::data_type{cudf::type_id::INT32}, num_rows + 1, cudf::mask_state::UNALLOCATED);
  thrust::transform(rmm::exec_policy_nosync(stream),
                    iter,
                    iter + num_rows + 1,
                    offset_col->mutable_view().begin<int>(),
                    offset_gen{list_size});

  int constexpr num_ints = num_rows * list_size;
  auto value_col         = cudf::make_fixed_width_column(
    cudf::data_type{cudf::type_id::INT32}, num_ints, cudf::mask_state::UNALLOCATED);
  thrust::transform(rmm::exec_policy_nosync(stream),
                    iter,
                    iter + num_ints,
                    value_col->mutable_view().begin<int>(),
                    value_gen<int>{});

  auto const lists_col =
    cudf::make_lists_column(num_rows,
                            std::move(offset_col),
                            std::move(value_col),
                            0,
                            cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

  auto const filename   = std::string{"list_type"};
  auto const test_files = input_limit_get_test_names(temp_env->get_temp_filepath(filename));
  auto const input      = cudf::table_view{{*lists_col}};

  // Although we set `stripe_size_rows` to be very large, the writer only write
  // 250k rows (top level) per stripe due to having nested type.
  // Thus, we have 100 stripes in total.
  input_limit_test_write(test_files, input, cudf::io::default_stripe_size_rows);

  {
    int constexpr expected[] = {3, 40, 3};
    input_limit_test_read(__LINE__,
                          test_files,
                          input,
                          output_limit{0UL},
                          input_limit{5 * 1024 * 1024UL},
                          expected,
                          true);
  }

  {
    int constexpr expected[] = {8, 40, 9};
    input_limit_test_read(__LINE__,
                          test_files,
                          input,
                          output_limit{128 * 1024 * 1024UL},
                          input_limit{5 * 1024 * 1024UL},
                          expected);
  }
}

TEST_F(OrcChunkedReaderInputLimitTest, MixedColumnsHavingList)
{
  // this test runs over 3 hours when racecheck is used
  if (getenv("LIBCUDF_RACECHECK_ENABLED")) { GTEST_SKIP() << "Takes over 3 hours under racecheck"; }

  int constexpr num_rows  = 25'000'000;
  int constexpr list_size = 4;
  int constexpr str_size  = 3;

  auto const stream = cudf::get_default_stream();
  auto const iter   = cuda::counting_iterator<int32_t>{0};

  // list<int>
  auto offset_col = cudf::make_fixed_width_column(
    cudf::data_type{cudf::type_id::INT32}, num_rows + 1, cudf::mask_state::UNALLOCATED);
  thrust::transform(rmm::exec_policy_nosync(stream),
                    iter,
                    iter + num_rows + 1,
                    offset_col->mutable_view().begin<int>(),
                    offset_gen{list_size});

  int constexpr num_ints = num_rows * list_size;
  auto value_col         = cudf::make_fixed_width_column(
    cudf::data_type{cudf::type_id::INT32}, num_ints, cudf::mask_state::UNALLOCATED);
  thrust::transform(rmm::exec_policy_nosync(stream),
                    iter,
                    iter + num_ints,
                    value_col->mutable_view().begin<int>(),
                    value_gen<int>{});

  auto const lists_col =
    cudf::make_lists_column(num_rows,
                            std::move(offset_col),
                            std::move(value_col),
                            0,
                            cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

  // strings
  int constexpr num_chars = num_rows * str_size;
  auto str_offset_col     = cudf::make_fixed_width_column(
    cudf::data_type{cudf::type_id::INT32}, num_rows + 1, cudf::mask_state::UNALLOCATED);
  thrust::transform(rmm::exec_policy_nosync(stream),
                    iter,
                    iter + num_rows + 1,
                    str_offset_col->mutable_view().begin<int>(),
                    offset_gen{str_size});
  cuda::device_buffer<char> str_chars(
    stream, cudf::get_current_device_resource_ref(), num_chars, cuda::no_init);
  thrust::transform(rmm::exec_policy_nosync(stream),
                    iter,
                    iter + num_chars,
                    reinterpret_cast<int8_t*>(str_chars.data()),
                    char_values{});
  auto const str_col =
    cudf::make_strings_column(num_rows,
                              std::move(str_offset_col),
                              std::move(str_chars),
                              0,
                              cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

  // doubles
  auto const double_col = cudf::make_fixed_width_column(
    cudf::data_type{cudf::type_id::FLOAT64}, num_rows, cudf::mask_state::UNALLOCATED);
  thrust::transform(rmm::exec_policy_nosync(stream),
                    iter,
                    iter + num_rows,
                    double_col->mutable_view().begin<double>(),
                    value_gen<double>{});

  auto const filename   = std::string{"mixed_cols_having_list"};
  auto const test_files = input_limit_get_test_names(temp_env->get_temp_filepath(filename));
  auto const input      = cudf::table_view{{*lists_col, *str_col, *double_col}};

  // Although we set `stripe_size_rows` to be very large, the writer only write
  // 250k rows (top level) per stripe due to having nested type.
  // Thus, we have 100 stripes in total.
  input_limit_test_write(test_files, input, cudf::io::default_stripe_size_rows);

  {
    int constexpr expected[] = {13, 8, 6};
    input_limit_test_read(__LINE__,
                          test_files,
                          input,
                          output_limit{0UL},
                          input_limit{128 * 1024 * 1024UL},
                          expected,
                          true);
  }

  {
    int constexpr expected[] = {13, 15, 17};
    input_limit_test_read(__LINE__,
                          test_files,
                          input,
                          output_limit{128 * 1024 * 1024UL},
                          input_limit{128 * 1024 * 1024UL},
                          expected);
  }
}

TEST_F(OrcChunkedReaderInputLimitTest, SizeTypeRowsOverflow)
{
  // this test runs over 3 hours when racecheck is used
  if (getenv("LIBCUDF_RACECHECK_ENABLED")) { GTEST_SKIP() << "Takes over 3 hours under racecheck"; }

  using data_type = int16_t;
  using data_col  = cudf::test::fixed_width_column_wrapper<data_type, int64_t>;

  int64_t constexpr num_rows    = 500'000'000l;
  int constexpr rows_per_stripe = 1'000'000;
  int constexpr num_reps        = 5;
  int64_t constexpr total_rows  = num_rows * num_reps;
  static_assert(total_rows > std::numeric_limits<cudf::size_type>::max());

  auto const values =
    std::views::iota(int64_t{0}, num_rows) |
    std::views::transform([num_rows](int64_t i) -> data_type {
      return (i % num_rows) % static_cast<int64_t>(std::numeric_limits<data_type>::max() / 2);
    });
  auto const col         = data_col(values.begin(), values.end());
  auto const chunk_table = cudf::table_view{{col}};

  std::vector<char> data_buffer;
  {
    auto const write_opts =
      cudf::io::chunked_orc_writer_options::builder(cudf::io::sink_info{&data_buffer})
        .stripe_size_rows(rows_per_stripe)
        .build();

    auto writer = cudf::io::orc_chunked_writer(write_opts);
    for (int i = 0; i < num_reps; ++i) {
      writer.write(chunk_table);
    }
  }

  // Verify metadata.
  auto const metadata =
    cudf::io::read_orc_metadata(cudf::io::source_info{cudf::host_span<std::byte const>{
      reinterpret_cast<std::byte const*>(data_buffer.data()), data_buffer.size()}});
  EXPECT_EQ(metadata.num_rows(), total_rows);
  EXPECT_EQ(metadata.num_stripes(), total_rows / rows_per_stripe);

  // Read with row selections and memory limit.
  {
    int64_t constexpr num_rows_to_read = 5'000'000l;
    int64_t const num_rows_to_skip =
      static_cast<int64_t>(metadata.num_rows()) - num_rows_to_read -
      123456l /*just shift the read data region back by a random offset*/;

    // Check validity of the last 5 million rows.
    auto const sequence_start = num_rows_to_skip % num_rows;
    auto const skipped_col =
      data_col(values.begin() + sequence_start, values.begin() + sequence_start + num_rows_to_read);
    auto const expected = cudf::table_view{{skipped_col}};

    auto const read_opts =
      cudf::io::orc_reader_options::builder(
        cudf::io::source_info{cudf::host_span<std::byte const>{
          reinterpret_cast<std::byte const*>(data_buffer.data()), data_buffer.size()}})
        .use_index(false)
        .skip_rows(num_rows_to_skip)
        .num_rows(num_rows_to_read)
        .build();
    auto reader = cudf::io::chunked_orc_reader(
      600'000UL * sizeof(data_type) /* output limit, equal to 600k rows */,
      rows_per_stripe * sizeof(data_type) /* input limit, around size of 1 stripe's decoded data */,
      rows_per_stripe / 2 /* output granularity, or minimum number of rows for the output chunk */,
      read_opts);

    auto num_chunks  = 0;
    auto read_tables = std::vector<std::unique_ptr<cudf::table>>{};
    auto tviews      = std::vector<cudf::table_view>{};

    do {
      auto chunk = reader.read_chunk();
      ++num_chunks;
      tviews.emplace_back(chunk.tbl->view());
      read_tables.emplace_back(std::move(chunk.tbl));
    } while (reader.has_next());

    auto const read_result = cudf::concatenate(tviews);
    // Skipping the chunk count check because compression can impact it
    // EXPECT_EQ(num_chunks, 11);
    CUDF_TEST_EXPECT_TABLES_EQUAL(expected, read_result->view());
  }

  // The test below requires a huge amount of memory, thus it is disabled by default.
#ifdef LOCAL_TEST
  // Read with only output limit -- there is no limit on the memory usage.
  // However, the reader should be able to detect and load only enough stripes each time
  // to avoid decoding a table having number of rows that exceeds the column size limit.
  {
    auto const read_opts =
      cudf::io::orc_reader_options::builder(
        cudf::io::source_info{cudf::host_span<std::byte const>{
          reinterpret_cast<std::byte const*>(data_buffer.data()), data_buffer.size()}})
        .use_index(false)
        .build();
    auto reader = cudf::io::chunked_orc_reader(
      static_cast<std::size_t>(rows_per_stripe * 5.7) *
        sizeof(data_type) /* output limit, equal to 5.7M rows */,
      0UL /* no input limit */,
      rows_per_stripe / 2 /* output granularity, or minimum number of rows for the output chunk */,
      read_opts);

    int num_chunks          = 0;
    int64_t num_read_rows   = 0;
    int64_t test_rows_start = 0;
    auto test_chunk         = std::unique_ptr<cudf::table>{};

    do {
      auto chunk            = reader.read_chunk();
      auto const chunk_rows = chunk.tbl->num_rows();

      // Just randomly select one output chunk to verify.
      if (num_chunks == 123) {
        test_rows_start = num_read_rows;
        test_chunk      = std::move(chunk.tbl);
      }

      ++num_chunks;
      num_read_rows += chunk_rows;
    } while (reader.has_next());

    EXPECT_EQ(num_read_rows, total_rows);

    // Typically, we got a chunk having 5M rows.
    // However, since the reader internally splits file stripes that are not multiple of 5 stripes,
    // we may have some extra chunks that have less than 5M rows.
    // Skipping the chunk count check because compression can impact it
    // EXPECT_EQ(num_chunks, 1002);

    // Verify the selected chunk.
    using namespace cudf::test::iterators;
    auto const skipped_col =
      data_col(it + test_rows_start, it + test_rows_start + test_chunk->num_rows(), no_nulls());
    auto const expected = cudf::table_view{{skipped_col}};
    CUDF_TEST_EXPECT_TABLES_EQUAL(expected, test_chunk->view());
  }

#endif  // LOCAL_TEST
}

TEST_F(OrcReaderTest, SizeTypeRowsOverflow)
{
  // this test runs over 1.5 hours when racecheck is used
  if (getenv("LIBCUDF_RACECHECK_ENABLED")) {
    GTEST_SKIP() << "Takes over 1.5 hours under racecheck";
  }

  using cudf::test::iterators::no_nulls;
  constexpr auto num_rows   = 500'000'000l;
  constexpr auto num_reps   = 5;
  constexpr auto total_rows = num_rows * num_reps;
  static_assert(total_rows > std::numeric_limits<cudf::size_type>::max());

  auto sequence = cudf::detail::make_counting_transform_iterator(0, [](auto i) { return i % 127; });
  column_wrapper<int8_t> col(sequence, sequence + num_rows);
  table_view chunk_table({col});

  std::vector<char> out_buffer;
  {
    cudf::io::chunked_orc_writer_options write_opts =
      cudf::io::chunked_orc_writer_options::builder(cudf::io::sink_info{&out_buffer});

    auto writer = cudf::io::orc_chunked_writer(write_opts);
    for (int i = 0; i < num_reps; i++) {
      writer.write(chunk_table);
    }
  }

  // Test reading the metadata
  auto metadata = read_orc_metadata(cudf::io::source_info{cudf::host_span<std::byte const>{
    reinterpret_cast<std::byte const*>(out_buffer.data()), out_buffer.size()}});
  EXPECT_EQ(metadata.num_rows(), total_rows);
  EXPECT_EQ(metadata.num_stripes(), total_rows / 1'000'000);

  auto const stats =
    cudf::io::read_parsed_orc_statistics(cudf::io::source_info{cudf::host_span<std::byte const>{
      reinterpret_cast<std::byte const*>(out_buffer.data()), out_buffer.size()}});
  ASSERT_FALSE(stats.file_stats.empty());
  ASSERT_TRUE(stats.file_stats.front().number_of_values.has_value());
  EXPECT_EQ(*stats.file_stats.front().number_of_values, static_cast<uint64_t>(total_rows));

  constexpr auto num_rows_to_read = 1'000'000;
  auto const num_rows_to_skip     = metadata.num_rows() - num_rows_to_read;

  // Read the last million rows
  cudf::io::orc_reader_options skip_opts =
    cudf::io::orc_reader_options::builder(
      cudf::io::source_info{cudf::host_span<std::byte const>{
        reinterpret_cast<std::byte const*>(out_buffer.data()), out_buffer.size()}})
      .use_index(false)
      .skip_rows(num_rows_to_skip);
  auto const got_with_skip = cudf::io::read_orc(skip_opts).tbl;

  auto const sequence_start = num_rows_to_skip % num_rows;
  column_wrapper<int8_t, typename decltype(sequence)::value_type> skipped_col(
    sequence + sequence_start, sequence + sequence_start + num_rows_to_read, no_nulls());
  table_view expected({skipped_col});

  CUDF_TEST_EXPECT_TABLES_EQUAL(expected, got_with_skip->view());

  // Read the last stripe (still the last million rows)
  cudf::io::orc_reader_options stripe_opts =
    cudf::io::orc_reader_options::builder(
      cudf::io::source_info{cudf::host_span<std::byte const>{
        reinterpret_cast<std::byte const*>(out_buffer.data()), out_buffer.size()}})
      .use_index(false)
      .stripes({{metadata.num_stripes() - 1}});
  auto const got_with_stripe_selection = cudf::io::read_orc(stripe_opts).tbl;

  CUDF_TEST_EXPECT_TABLES_EQUAL(expected, got_with_stripe_selection->view());
}

CUDF_TEST_PROGRAM_MAIN()
