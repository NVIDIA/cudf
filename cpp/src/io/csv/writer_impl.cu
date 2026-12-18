/*
 * SPDX-FileCopyrightText: Copyright (c) 2020-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file writer_impl.cu
 * @brief cuDF-IO CSV writer class implementation
 */

#include "csv_common.hpp"
#include "csv_gpu.hpp"
#include "durations.hpp"
#include "io/comp/compression.hpp"

#include <cudf/column/column_device_view.cuh>
#include <cudf/detail/copy.hpp>
#include <cudf/detail/fill.hpp>
#include <cudf/detail/null_mask.hpp>
#include <cudf/detail/nvtx/ranges.hpp>
#include <cudf/detail/utilities/batched_memcpy.hpp>
#include <cudf/detail/utilities/buffer_factories.hpp>
#include <cudf/detail/utilities/execution_env.hpp>
#include <cudf/detail/utilities/integer_utils.hpp>
#include <cudf/detail/utilities/vector_factories.hpp>
#include <cudf/io/data_sink.hpp>
#include <cudf/io/detail/codec.hpp>
#include <cudf/io/detail/csv.hpp>
#include <cudf/io/detail/utils.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/strings/detail/combine.hpp>
#include <cudf/strings/detail/converters.hpp>
#include <cudf/strings/detail/replace.hpp>
#include <cudf/strings/detail/strings_children.cuh>
#include <cudf/strings/detail/utf8.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/table/table.hpp>
#include <cudf/utilities/concepts.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/span.hpp>

#include <cuda/buffer>
#include <cuda/cmath>
#include <cuda/std/concepts>
#include <cuda/stream>
#include <thrust/execution_policy.h>
#include <thrust/fill.h>
#include <thrust/logical.h>
#include <thrust/tabulate.h>

#include <algorithm>
#include <functional>
#include <iterator>
#include <memory>
#include <numeric>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace cudf {
namespace io {
namespace detail {
namespace csv {

using namespace cudf::io::csv;
using namespace cudf::io;

namespace {

/**
 * @brief Writes a device memory buffer to the sink, from the device if the sink prefers it.
 */
void write_to_sink(data_sink* out_sink, device_span<char const> data, cuda::stream_ref stream)
{
  if (out_sink->is_device_write_preferred(data.size())) {
    out_sink->device_write(data.data(), data.size(), stream);
  } else {
    auto const h_bytes = cudf::detail::make_host_vector(data, stream);
    out_sink->host_write(h_bytes.data(), h_bytes.size());
  }
}

/**
 * @brief Clamps the requested compression block size to what the codec accepts.
 *
 * The result is a multiple of the codec's required alignment, so that every block after the first
 * starts at an offset the codec accepts.
 */
size_t compression_block_size(compression_type compression, size_t requested_size)
{
  auto const codec_limit = io::detail::compress_max_allowed_chunk_size(compression);
  auto const size        = std::min(requested_size, codec_limit.value_or(requested_size));

  auto const alignment = io::detail::compress_required_chunk_alignment(compression);
  return std::max(alignment, cuda::round_down(size, alignment));
}

/**
 * @brief Compresses device data and writes it to the sink.
 *
 * Only ZSTD is supported, because decompressing concatenated frames using standard tools yields the
 * concatenation of their payloads.
 */
void write_compressed_to_sink(data_sink* out_sink,
                              device_span<char const> data,
                              device_span<char const> tail,
                              compression_type compression,
                              size_t requested_block_size,
                              cuda::stream_ref stream,
                              cudf::memory_resources mr)
{
  if (data.empty() and tail.empty()) { return; }

  auto const block_size      = compression_block_size(compression, requested_block_size);
  auto const num_data_blocks = cudf::detail::div_rounding_up_safe(data.size(), block_size);
  auto const num_blocks      = num_data_blocks + (tail.empty() ? 0 : 1);

  auto h_inputs =
    cudf::detail::make_pinned_vector_async<device_span<uint8_t const>>(num_blocks, stream);
  auto h_outputs = cudf::detail::make_pinned_vector_async<device_span<uint8_t>>(num_blocks, stream);

  auto const as_bytes = [](device_span<char const> span) {
    return reinterpret_cast<uint8_t const*>(span.data());
  };
  for (size_t block = 0; block < num_data_blocks; ++block) {
    auto const offset = block * block_size;
    h_inputs[block]   = device_span<uint8_t const>{as_bytes(data) + offset,
                                                   std::min(block_size, data.size() - offset)};
  }
  if (not tail.empty()) {
    h_inputs[num_blocks - 1] = device_span<uint8_t const>{as_bytes(tail), tail.size()};
  }

  // the output buffer is laid out using the maximum compressed size of each block, since the
  // compressed sizes are not known yet, with padding to keep every block aligned for the codec
  auto const alignment = io::detail::compress_required_chunk_alignment(compression);
  auto out_offsets     = std::vector<size_t>(num_blocks + 1);
  out_offsets[0]       = 0;
  std::transform_inclusive_scan(
    h_inputs.begin(), h_inputs.end(), out_offsets.begin() + 1, std::plus{}, [&](auto const& input) {
      return cudf::detail::round_up_safe(io::detail::max_compressed_size(compression, input.size()),
                                         alignment);
    });
  auto const temp_mr = mr.get_temporary_mr();
  cuda::device_buffer<uint8_t> comp_buffer(stream, temp_mr, out_offsets.back(), cuda::no_init);

  for (size_t block = 0; block < num_blocks; ++block) {
    h_outputs[block] = device_span<uint8_t>{comp_buffer.data() + out_offsets[block],
                                            out_offsets[block + 1] - out_offsets[block]};
  }
  auto const d_inputs  = cudf::detail::make_device_buffer_async(h_inputs, stream, temp_mr);
  auto const d_outputs = cudf::detail::make_device_buffer_async(h_outputs, stream, temp_mr);

  cuda::device_buffer<io::detail::codec_exec_result> d_results(
    stream, temp_mr, num_blocks, cuda::no_init);
  thrust::fill(cudf::detail::exec_policy_nosync(stream, mr),
               d_results.begin(),
               d_results.end(),
               io::detail::codec_exec_result{0, io::detail::codec_status::FAILURE});

  io::detail::compress(compression, d_inputs, d_outputs, d_results, stream, mr.as_temporary());

  auto const results = cudf::detail::make_host_vector(d_results, stream);
  CUDF_EXPECTS(std::all_of(results.begin(),
                           results.end(),
                           [](auto const& result) {
                             return result.status == io::detail::codec_status::SUCCESS;
                           }),
               "Error in compression of CSV data");

  // The frames are padded to the maximum compressed block size, so they are packed into a
  // contiguous buffer to be written as a single frame sequence
  auto h_sources = cudf::detail::make_pinned_vector_async<uint8_t const*>(num_blocks, stream);
  auto h_dests   = cudf::detail::make_pinned_vector_async<uint8_t*>(num_blocks, stream);
  auto h_sizes   = cudf::detail::make_pinned_vector_async<size_t>(num_blocks, stream);
  size_t total_comp_size{0};
  cuda::device_buffer<uint8_t> packed_buffer(
    stream,
    mr.get_temporary_mr(),
    std::accumulate(results.begin(),
                    results.end(),
                    size_t{0},
                    [](size_t sum, auto const& result) { return sum + result.bytes_written; }),
    cuda::no_init);
  for (size_t block = 0; block < num_blocks; ++block) {
    h_sources[block] = comp_buffer.data() + out_offsets[block];
    h_dests[block]   = packed_buffer.data() + total_comp_size;
    h_sizes[block]   = results[block].bytes_written;
    total_comp_size += results[block].bytes_written;
  }
  auto const d_sources = cudf::detail::make_device_buffer_async(h_sources, stream, temp_mr);
  auto const d_dests   = cudf::detail::make_device_buffer_async(h_dests, stream, temp_mr);
  auto const d_sizes   = cudf::detail::make_device_buffer_async(h_sizes, stream, temp_mr);
  cudf::detail::batched_memcpy_async(
    d_sources.begin(), d_dests.begin(), d_sizes.begin(), num_blocks, stream, mr.as_temporary());

  write_to_sink(
    out_sink, {reinterpret_cast<char const*>(packed_buffer.data()), total_comp_size}, stream);
}

/**
 * @brief Functor to modify a string column for CSV format.
 *
 * If a row contains specific characters, the entire row must be
 * output in double-quotes. Also, if a double-quote appears it
 * must be escaped using a 2nd double-quote.
 */
struct escape_strings_fn {
  column_device_view const d_column;
  string_view const d_delimiters;  // column delimiter followed by custom line terminators
  size_type* d_sizes{};
  char* d_chars{};
  cudf::detail::input_offsetalator d_offsets;

  __device__ void write_char(char_utf8 chr, char*& d_buffer, size_type& bytes)
  {
    if (d_buffer)
      d_buffer += cudf::strings::detail::from_char_utf8(chr, d_buffer);
    else
      bytes += cudf::strings::detail::bytes_in_char_utf8(chr);
  }

  __device__ void operator()(size_type idx)
  {
    if (d_column.is_null(idx)) {
      if (!d_chars) { d_sizes[idx] = 0; }
      return;
    }

    constexpr char_utf8 const quote    = '\"';  // check for quote
    constexpr char_utf8 const new_line = '\n';  // and for new-line

    auto const d_str = d_column.element<string_view>(idx);

    bool const quote_row = thrust::any_of(
      thrust::seq, d_str.begin(), d_str.end(), [delimiters = d_delimiters](auto chr) {
        return chr == quote || chr == new_line || chr == delimiters[0] ||
               (delimiters.size_bytes() > 1 && delimiters.find(chr) != string_view::npos);
      });

    char* d_buffer  = d_chars ? d_chars + d_offsets[idx] : nullptr;
    size_type bytes = 0;

    if (quote_row) write_char(quote, d_buffer, bytes);
    for (auto chr : d_str) {
      if (chr == quote) write_char(quote, d_buffer, bytes);
      write_char(chr, d_buffer, bytes);
    }
    if (quote_row) write_char(quote, d_buffer, bytes);

    if (!d_chars) { d_sizes[idx] = bytes; }
  }
};

struct column_to_strings_fn {
  explicit column_to_strings_fn(csv_writer_options const& options,
                                cuda::stream_ref stream,
                                cudf::memory_resources mr)
    : options_(options), stream_(stream), mr_(mr)
  {
  }

  ~column_to_strings_fn()                                      = default;
  column_to_strings_fn(column_to_strings_fn const&)            = delete;
  column_to_strings_fn& operator=(column_to_strings_fn const&) = delete;
  column_to_strings_fn(column_to_strings_fn&&)                 = delete;
  column_to_strings_fn& operator=(column_to_strings_fn&&)      = delete;

  // Note: `null` replacement with `na_rep` deferred to `concatenate()`
  // instead of column-wise; might be faster

  // bools:
  //
  template <cudf::concepts::boolean column_type>
  std::unique_ptr<column> operator()(column_view const& column) const
  {
    string_scalar true_string{options_.get_true_value(), true, stream_, mr_.as_temporary()};
    string_scalar false_string{options_.get_false_value(), true, stream_, mr_.as_temporary()};
    return cudf::strings::detail::from_booleans(column, true_string, false_string, stream_, mr_);
  }

  // strings:
  //
  template <cudf::concepts::string_view column_type>
  std::unique_ptr<column> operator()(column_view const& column_v) const
  {
    if (options_.get_quoting() == cudf::io::quote_style::NONE) {
      return std::make_unique<column>(column_v, stream_, mr_);
    }

    std::string delimiters{options_.get_inter_column_delimiter()};
    auto const& terminator = options_.get_line_terminator();
    if (terminator != "\n") { delimiters += terminator; }
    string_scalar separators{delimiters, true, stream_, mr_.as_temporary()};

    auto d_column = column_device_view::create(column_v, stream_, mr_.as_temporary());
    escape_strings_fn fn{*d_column, separators.value(stream_)};
    auto [offsets_column, chars] =
      cudf::strings::detail::make_strings_children(fn, column_v.size(), stream_, mr_);

    return make_strings_column(column_v.size(),
                               std::move(offsets_column),
                               std::move(chars),
                               column_v.null_count(),
                               cudf::detail::copy_bitmask(column_v, stream_, mr_));
  }

  // ints:
  //
  template <cudf::concepts::integral_not_bool column_type>
  std::unique_ptr<column> operator()(column_view const& column) const
  {
    return cudf::strings::detail::from_integers(column, stream_, mr_);
  }

  // floats:
  //
  template <cuda::std::floating_point column_type>
  std::unique_ptr<column> operator()(column_view const& column) const
  {
    return cudf::strings::detail::from_floats(column, stream_, mr_);
  }

  // fixed point:
  //
  template <cudf::concepts::fixed_point column_type>
  std::unique_ptr<column> operator()(column_view const& column) const
  {
    return cudf::strings::detail::from_fixed_point(column, stream_, mr_);
  }

  // timestamps:
  //
  template <cudf::concepts::timestamp column_type>
  std::unique_ptr<column> operator()(column_view const& column) const
  {
    std::string format = [&]() {
      if (std::is_same_v<cudf::timestamp_s, column_type>) {
        return std::string{"%Y-%m-%dT%H:%M:%SZ"};
      } else if (std::is_same_v<cudf::timestamp_ms, column_type>) {
        return std::string{"%Y-%m-%dT%H:%M:%S.%3fZ"};
      } else if (std::is_same_v<cudf::timestamp_us, column_type>) {
        return std::string{"%Y-%m-%dT%H:%M:%S.%6fZ"};
      } else if (std::is_same_v<cudf::timestamp_ns, column_type>) {
        return std::string{"%Y-%m-%dT%H:%M:%S.%9fZ"};
      } else {
        return std::string{"%Y-%m-%d"};
      }
    }();

    // handle the cases where delimiter / line-terminator can be
    // "-" or ":", in which case we need to add quotes to the format
    //
    std::string delimiter{options_.get_inter_column_delimiter()};
    std::string newline{options_.get_line_terminator()};

    constexpr char const* dash{"-"};
    constexpr char const* colon{":"};
    if (delimiter == dash || newline == dash || delimiter == colon || newline == colon) {
      format = "\"" + format + "\"";
    }

    return cudf::strings::detail::from_timestamps(
      column,
      format,
      strings_column_view(make_empty_column(type_id::STRING)->view()),
      stream_,
      mr_);
  }

  template <cudf::concepts::duration column_type>
  std::unique_ptr<column> operator()(column_view const& column) const
  {
    return cudf::io::detail::csv::pandas_format_durations(column, stream_, mr_);
  }

  // unsupported type of column:
  //
  template <typename column_type>
  std::unique_ptr<column> operator()(column_view const&) const
  {
    CUDF_FAIL("Unsupported column type.");
  }

 private:
  csv_writer_options const& options_;
  cuda::stream_ref stream_;
  cudf::memory_resources mr_;
};
}  // unnamed namespace

// write the header: column names:
//
void write_chunked_begin(data_sink* out_sink,
                         table_view const& table,
                         host_span<std::string const> user_column_names,
                         csv_writer_options const& options,
                         cuda::stream_ref stream,
                         cudf::memory_resources mr)
{
  if (options.is_enabled_include_header()) {
    // need to generate column names if names are not provided
    std::vector<std::string> generated_col_names;
    if (user_column_names.empty()) {
      generated_col_names.resize(table.num_columns());
      thrust::tabulate(generated_col_names.begin(), generated_col_names.end(), [](auto idx) {
        return std::to_string(idx);
      });
    }
    auto const& column_names = user_column_names.empty() ? generated_col_names : user_column_names;
    CUDF_EXPECTS(column_names.size() == static_cast<size_t>(table.num_columns()),
                 "Mismatch between number of column headers and table columns.");

    auto const delimiter  = options.get_inter_column_delimiter();
    auto const terminator = options.get_line_terminator();

    auto const contains_terminator_character = [&terminator](std::string const& field) {
      std::string_view remaining{terminator};
      while (!remaining.empty()) {
        auto const width = std::max(1, strings::detail::bytes_in_utf8_byte(remaining.front()));
        auto const ch    = remaining.substr(0, width);
        if (field.find(ch) != std::string::npos) { return true; }
        remaining.remove_prefix(ch.size());
      }
      return false;
    };

    // process header names:
    // - if the header name includes the delimiter or terminator character,
    //   it must be double-quoted
    // - if the header name includes a double-quote, it must be escaped
    //   with a 2nd double-quote
    std::stringstream ss;
    std::transform(column_names.begin(),
                   column_names.end(),
                   std::ostream_iterator<std::string>(ss, std::string{delimiter}.c_str()),
                   [delimiter, &contains_terminator_character](std::string name) {
                     char const quote = '\"';
                     if (name.empty() ||           // no header name
                         name.front() == quote) {  // header already quoted
                       return name;
                     }

                     // escape any quotes
                     size_t pos = 0;
                     while ((pos = name.find(quote, pos)) != name.npos) {
                       name.insert(pos, 1, quote);
                       pos += 2;
                     }

                     // check if overall quotes are required
                     if (name.find(quote) != std::string::npos ||
                         name.find(delimiter) != std::string::npos ||
                         contains_terminator_character(name)) {
                       name.insert(name.begin(), quote);
                       name.insert(name.end(), quote);
                     }
                     return name;
                   });

    // add line terminator
    std::string header = ss.str();
    if (!header.empty()) {
      header.erase(header.end() - 1);  // remove extra final delimiter
    }
    header.append(terminator);

    auto const compression = options.get_compression();

    if (compression != compression_type::NONE) {
      // the compressor operates on device memory, so the header needs to be copied to the device
      auto const d_header = cudf::detail::make_device_buffer_async(
        host_span<char const>{header}, stream, mr.as_temporary());
      write_compressed_to_sink(
        out_sink, d_header, {}, compression, options.get_compression_block_size(), stream, mr);
    } else {
      out_sink->host_write(header.data(), header.size());
    }
  }
}

void write_chunked(data_sink* out_sink,
                   strings_column_view const& str_column_view,
                   csv_writer_options const& options,
                   cuda::stream_ref stream,
                   cudf::memory_resources mr)
{
  // algorithm outline:
  //
  //  for_each(strings_column.begin(), strings_column.end(),
  //           [sink = out_sink](auto str_row) mutable {
  //               auto host_buffer = str_row.host_buffer();
  //               sink->host_write(host_buffer_.data(), host_buffer_.size());
  //           });//or...sink->device_write(device_buffer,...);
  //
  // added line_terminator functionality
  //

  CUDF_EXPECTS(str_column_view.size() > 0, "Unexpected empty strings column.");

  cudf::string_scalar newline{options.get_line_terminator(), true, stream, mr.as_temporary()};

  // use strings concatenate to build the final CSV output in device memory
  auto contents_w_nl = [&] {
    auto const total_size =
      str_column_view.chars_size(stream) + (newline.size() * str_column_view.size());
    auto const empty_str = string_scalar("", true, stream, mr.as_temporary());
    // use join_strings when the output will be less than 2GB
    if (total_size < static_cast<int64_t>(std::numeric_limits<size_type>::max())) {
      return cudf::strings::detail::join_strings(
               str_column_view, newline, empty_str, stream, mr.as_temporary())
        ->release();
    }
    auto nl_col =
      cudf::make_column_from_scalar(newline, str_column_view.size(), stream, mr.as_temporary());
    // convert the last element into an empty string by resetting the last offset value
    auto& offsets     = nl_col->child(strings_column_view::offsets_column_index);
    auto offsets_view = offsets.mutable_view();
    cudf::fill_in_place(
      offsets_view,
      offsets.size() - 1,  // set the last element with
      offsets.size(),      // the value from 2nd to last element
      *cudf::detail::get_element(offsets.view(), offsets.size() - 2, stream, mr.as_temporary()),
      stream);
    auto const nl_tbl = cudf::table_view({str_column_view.parent(), nl_col->view()});
    return cudf::strings::detail::concatenate(nl_tbl,
                                              empty_str,
                                              empty_str,
                                              strings::separator_on_nulls::NO,
                                              stream,
                                              mr.as_temporary())
      ->release();
  }();
  auto const total_num_bytes = contents_w_nl.data->size();
  auto const ptr_all_bytes   = reinterpret_cast<char const*>(contents_w_nl.data->data());

  auto const compression = options.get_compression();
  auto const block_size  = options.get_compression_block_size();

  auto const data = device_span<char const>{ptr_all_bytes, total_num_bytes};
  if (compression != compression_type::NONE) {
    // The trailing newline that separates this chunk from the next one is compressed as an extra
    // block of the same batched call, so it costs neither a copy of the chunk nor a second write.
    return write_compressed_to_sink(
      out_sink,
      data,
      device_span{newline.data(), static_cast<size_t>(newline.size())},
      compression,
      block_size,
      stream,
      mr);
  }

  write_to_sink(out_sink, data, stream);

  // Needs newline at the end, to separate from next chunk
  if (out_sink->is_device_write_preferred(newline.size())) {
    out_sink->device_write(newline.data(), newline.size(), stream);
  } else {
    out_sink->host_write(options.get_line_terminator().data(),
                         options.get_line_terminator().size());
  }
}

void write_csv(data_sink* out_sink,
               table_view const& table,
               host_span<std::string const> user_column_names,
               csv_writer_options const& options,
               cuda::stream_ref stream,
               cudf::memory_resources mr)
{
  // write header: column names separated by delimiter:
  // (even for tables with no rows)
  //
  CUDF_FUNC_RANGE();

  write_chunked_begin(out_sink, table, user_column_names, options, stream, mr.as_temporary());

  if (table.num_rows() > 0) {
    // no need to check same-size columns constraint; auto-enforced by table_view
    auto n_rows_per_chunk = options.get_rows_per_chunk();
    //
    // This outputs the CSV in row chunks to save memory.
    // Maybe we can use the total_rows*count calculation and a memory threshold
    // instead of an arbitrary chunk count.
    // The entire CSV chunk must fit in CPU memory before writing it out.
    //
    if (n_rows_per_chunk % 8)  // must be divisible by 8
      n_rows_per_chunk += 8 - (n_rows_per_chunk % 8);

    CUDF_EXPECTS(n_rows_per_chunk >= 8, "write_csv: invalid chunk_rows; must be at least 8");

    auto num_rows = table.num_rows();
    std::vector<table_view> vector_views;

    if (num_rows <= n_rows_per_chunk) {
      vector_views.push_back(table);
    } else {
      auto const n_chunks = num_rows / n_rows_per_chunk;
      std::vector<size_type> splits(n_chunks);
      thrust::tabulate(splits.begin(), splits.end(), [n_rows_per_chunk](auto idx) {
        return (idx + 1) * n_rows_per_chunk;
      });

      // split table_view into chunks:
      vector_views = cudf::detail::split(table, splits, stream);
    }

    // convert each chunk to CSV:
    //
    column_to_strings_fn converter{options, stream, mr.as_temporary()};
    for (auto&& sub_view : vector_views) {
      // Skip if the table has no rows
      if (sub_view.num_rows() == 0) continue;
      std::vector<std::unique_ptr<column>> str_column_vec;

      // populate vector of string-converted columns:
      //
      std::transform(
        sub_view.begin(),
        sub_view.end(),
        std::back_inserter(str_column_vec),
        [&converter = std::as_const(converter)](auto const& current_col) {
          return cudf::type_dispatcher<cudf::id_to_type_impl, column_to_strings_fn const&>(
            current_col.type(), converter, current_col);
        });

      // create string table view from str_column_vec:
      //
      auto str_table_ptr  = std::make_unique<cudf::table>(std::move(str_column_vec));
      auto str_table_view = str_table_ptr->view();

      // concatenate columns in each row into one big string column
      // (using null representation and delimiter):
      //
      auto str_concat_col = [&] {
        cudf::string_scalar delimiter_str{
          std::string{options.get_inter_column_delimiter()}, true, stream, mr.as_temporary()};
        cudf::string_scalar options_narep{options.get_na_rep(), true, stream, mr.as_temporary()};
        if (str_table_view.num_columns() > 1)
          return cudf::strings::detail::concatenate(str_table_view,
                                                    delimiter_str,
                                                    options_narep,
                                                    strings::separator_on_nulls::YES,
                                                    stream,
                                                    mr.as_temporary());
        return cudf::strings::detail::replace_nulls(
          str_table_view.column(0), options_narep, stream, mr.as_temporary());
      }();

      write_chunked(out_sink, str_concat_col->view(), options, stream, mr.as_temporary());
    }
  }
}

}  // namespace csv
}  // namespace detail
}  // namespace io
}  // namespace cudf
