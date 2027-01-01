/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "large_strings_fixture.hpp"

#include <cudf_test/column_wrapper.hpp>

#include <cudf/io/data_sink.hpp>
#include <cudf/io/orc.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/error.hpp>

#include <cuda/stream>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <future>
#include <limits>
#include <string>
#include <vector>

namespace {

// Discards the output, counting how often `target` appears in the host writes (file metadata).
class counting_sink : public cudf::io::data_sink {
 public:
  explicit counting_sink(char target) : _target{target} {}

  void host_write(void const* data, std::size_t size) override
  {
    auto const chars = static_cast<char const*>(data);
    _count += std::count(chars, chars + size, _target);
    _bytes_written += size;
  }
  [[nodiscard]] bool supports_device_write() const override { return true; }
  void device_write(void const*, std::size_t size, cuda::stream_ref) override
  {
    _bytes_written += size;
  }
  std::future<void> device_write_async(void const* data,
                                       std::size_t size,
                                       cuda::stream_ref stream) override
  {
    device_write(data, size, stream);
    return std::async(std::launch::deferred, [] {});
  }
  void flush() override {}
  std::size_t bytes_written() override { return _bytes_written; }

  [[nodiscard]] int64_t count() const { return _count; }

 private:
  char _target;
  int64_t _count{};
  std::size_t _bytes_written{};
};

}  // namespace

struct OrcStringsTest : public cudf::test::StringsLargeTest {};

TEST_F(OrcStringsTest, ChunkedWriteLargeStatistics)
{
  // One long string per stripe, used by every column, so that the maximum strings of all stripe
  // statistics exceed 2GB while the input stays small.
  constexpr cudf::size_type num_stripes     = 20;
  constexpr cudf::size_type rows_per_stripe = 512;
  constexpr cudf::size_type string_size     = 10'000'000;
  constexpr cudf::size_type num_columns     = 11;
  constexpr int64_t stripe_stats_size       = int64_t{num_stripes} * string_size * num_columns;
  static_assert(stripe_stats_size > std::numeric_limits<int32_t>::max());

  std::vector<std::string> strings(num_stripes * rows_per_stripe);
  for (cudf::size_type i = 0; i < num_stripes; ++i) {
    strings[i * rows_per_stripe].assign(string_size, 'x');
  }
  auto const input = cudf::test::strings_column_wrapper(strings.begin(), strings.end()).release();

  counting_sink sink('x');
  auto const options = cudf::io::chunked_orc_writer_options::builder(cudf::io::sink_info{&sink})
                         .compression(cudf::io::compression_type::NONE)
                         .stripe_size_rows(rows_per_stripe)
                         .row_index_stride(rows_per_stripe)
                         .build();
  cudf::io::orc_chunked_writer writer(options);
  writer.write(cudf::table_view{std::vector<cudf::column_view>(num_columns, input->view())});

  // The writer must not depend on the input after write() returns
  CUDF_CUDA_TRY(cudaMemsetAsync(input->mutable_view().head<char>(),
                                'y',
                                int64_t{num_stripes} * string_size,
                                cudf::get_default_stream().get()));

  // write() also writes these strings to the row index, so only count the footer
  auto const count_before_close = sink.count();
  writer.close();

  constexpr int64_t file_stats_size = int64_t{string_size} * num_columns;
  EXPECT_GE(sink.count() - count_before_close, stripe_stats_size + file_stats_size);
}
