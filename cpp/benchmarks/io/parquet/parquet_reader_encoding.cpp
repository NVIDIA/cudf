/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "parquet_common.hpp"

#include <benchmarks/common/generate_input.hpp>
#include <benchmarks/io/cuio_common.hpp>
#include <benchmarks/io/nvbench_helpers.hpp>

#include <cudf/column/column_view.hpp>
#include <cudf/copying.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/strings/string_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <nvbench/nvbench.cuh>

#include <algorithm>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// Benchmarks decoding pages written with an explicitly requested column encoding. The writer's
// defaults never choose the DELTA_* encodings, so `parquet_read_decode` does not exercise their
// decode kernels; this benchmark covers them (with PLAIN as the baseline encoding).

namespace {

cudf::io::column_encoding retrieve_column_encoding_enum(std::string_view encoding_string)
{
  if (encoding_string == "PLAIN") { return cudf::io::column_encoding::PLAIN; }
  if (encoding_string == "DELTA_BINARY_PACKED") {
    return cudf::io::column_encoding::DELTA_BINARY_PACKED;
  }
  if (encoding_string == "DELTA_LENGTH_BYTE_ARRAY") {
    return cudf::io::column_encoding::DELTA_LENGTH_BYTE_ARRAY;
  }
  if (encoding_string == "DELTA_BYTE_ARRAY") { return cudf::io::column_encoding::DELTA_BYTE_ARRAY; }
  if (encoding_string == "DICTIONARY") { return cudf::io::column_encoding::DICTIONARY; }
  if (encoding_string == "BYTE_STREAM_SPLIT") {
    return cudf::io::column_encoding::BYTE_STREAM_SPLIT;
  }
  CUDF_FAIL("Unsupported column encoding: " + std::string(encoding_string));
}

// The writer only honours an encoding request on the schema node whose
// physical type matches, and for a LIST the encoded values live on the element
// node, not the top-level column, so this function pushes the request down to
// the leaves. Leafness is decided from the column, not from the metadata node: a cudf STRING
// column carries an offsets child, so `col_meta.num_children()` is non-zero for a string and
// recursing on it would leave the request on the offsets column, which is not a Parquet schema
// node and is silently ignored by the writer.
void set_encoding_recursive(cudf::io::column_in_metadata& col_meta,
                            cudf::column_view const& col,
                            cudf::io::column_encoding encoding)
{
  if (col.num_children() == 0 or col.type().id() == cudf::type_id::STRING) {
    col_meta.set_encoding(encoding);
    return;
  }
  for (cudf::size_type i = 0; i < col.num_children(); i++) {
    set_encoding_recursive(col_meta.child(i), col.child(i), encoding);
  }
}

data_profile make_list_profile(cudf::size_type cardinality,
                               cudf::size_type run_length,
                               cudf::size_type nesting,
                               cudf::type_id leaf_type)
{
  return data_profile_builder()
    .cardinality(cardinality)
    .avg_run_length(run_length)
    .list_depth(nesting)
    .list_type(leaf_type);
}

std::unique_ptr<cudf::table> create_nested_table(std::vector<cudf::type_id> const& leaf_types,
                                                 size_t data_size,
                                                 cudf::size_type cardinality,
                                                 cudf::size_type run_length,
                                                 cudf::size_type nesting)
{
  auto const target_column_size = std::max<size_t>(data_size / leaf_types.size(), 1);
  std::vector<cudf::size_type> row_counts;
  row_counts.reserve(leaf_types.size());

  for (auto const leaf_type : leaf_types) {
    auto const profile = make_list_profile(0, run_length, nesting, leaf_type);
    row_counts.push_back(
      create_random_table({cudf::type_id::LIST}, table_size_bytes{target_column_size}, profile)
        ->num_rows());
  }

  auto const num_rows = *std::min_element(row_counts.cbegin(), row_counts.cend());
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.reserve(leaf_types.size());
  for (std::size_t col_idx = 0; col_idx < leaf_types.size(); col_idx++) {
    // Keep the requested leaf cardinality, but avoid the top-level LIST distinct-row path when
    // small smoke runs have fewer rows than the cardinality axis. That path appends an INT32 list
    // suffix and is only type-compatible with INT32 leaves.
    auto const list_cardinality =
      cardinality == 0 ? 0 : std::min<cudf::size_type>(cardinality, num_rows - 1);
    auto const profile =
      make_list_profile(list_cardinality, run_length, nesting, leaf_types[col_idx]);
    columns.push_back(create_random_column(
      cudf::type_id::LIST, row_count{num_rows}, profile, static_cast<unsigned>(col_idx + 1)));
  }

  return std::make_unique<cudf::table>(std::move(columns));
}

void bench_read_encoding(nvbench::state& state,
                         std::vector<cudf::type_id> const& d_types,
                         bool const use_nullable_page_size_matrix = false)
{
  auto const encoding     = retrieve_column_encoding_enum(state.get_string("encoding"));
  auto const source_type  = retrieve_io_type_enum(state.get_string("io_type"));
  auto const data_size    = static_cast<size_t>(state.get_int64("data_size"));
  auto const cardinality  = static_cast<cudf::size_type>(state.get_int64("cardinality"));
  auto const run_length   = static_cast<cudf::size_type>(state.get_int64("run_length"));
  auto const nesting      = use_nullable_page_size_matrix
                              ? cudf::size_type{0}
                              : static_cast<cudf::size_type>(state.get_int64("nesting"));
  auto const null_percent = state.get_int64("null_percent");
  auto const page_rows    = use_nullable_page_size_matrix
                              ? static_cast<cudf::size_type>(state.get_int64("page_rows"))
                              : cudf::size_type{0};
  // `create_nested_table` builds its own profile with the default 1% null probability, so run the
  // nested configuration once, under the `null_percent` value that describes it.
  if (nesting > 0 and null_percent != 1) {
    state.skip("null_percent does not apply to the nested table builder");
    return;
  }

  cuio_source_sink_pair source_sink(source_type);

  auto const num_rows_written = [&]() {
    // With a `struct_depth` axis, each column is a struct of `d_types` leaves.
    auto const struct_depth =
      static_cast<cudf::size_type>(state.get_int64_or_default("struct_depth", 0));
    // With a `list_depth` axis, each column is a list of `d_types.front()` values nested
    // `list_depth` deep.
    auto const list_depth =
      static_cast<cudf::size_type>(state.get_int64_or_default("list_depth", 0));
    auto const leaf_types = cycle_dtypes(struct_depth > 0 ? std::vector{cudf::type_id::STRUCT}
                                         : list_depth > 0 ? std::vector{cudf::type_id::LIST}
                                                          : d_types,
                                         num_cols);
    // Set the string length distribution so the `max_string_length` axis can raise the maximum
    // string length above the generator's default of 32, which the axis also defaults to. Nested
    // tables do not use this profile.
    auto profile_builder =
      data_profile_builder()
        .cardinality(cardinality)
        .avg_run_length(run_length)
        .distribution(
          cudf::type_id::STRING,
          distribution_id::NORMAL,
          0,
          static_cast<cudf::size_type>(state.get_int64_or_default("max_string_length", 32)))
        .null_probability(null_probability_from_percent(null_percent));
    if (struct_depth > 0) { profile_builder.struct_depth(struct_depth).struct_types(d_types); }
    if (list_depth > 0) { profile_builder.list_depth(list_depth).list_type(d_types.front()); }
    auto const tbl =
      nesting > 0 ? create_nested_table(leaf_types, data_size, cardinality, run_length, nesting)
                  : create_random_table(leaf_types, table_size_bytes{data_size}, profile_builder);
    auto const view = tbl->view();

    cudf::io::table_input_metadata metadata(view);
    for (cudf::size_type col_idx = 0; col_idx < view.num_columns(); col_idx++) {
      set_encoding_recursive(metadata.column_metadata[col_idx], view.column(col_idx), encoding);
    }

    cudf::io::parquet_writer_options write_opts =
      cudf::io::parquet_writer_options::builder(source_sink.make_sink_info(), view)
        .metadata(std::move(metadata))
        .compression(cudf::io::compression_type::NONE)
        .dictionary_policy(encoding == cudf::io::column_encoding::DICTIONARY
                             ? cudf::io::dictionary_policy::ALWAYS
                             : cudf::io::dictionary_policy::NEVER)
        .write_v2_headers(true);
    if (use_nullable_page_size_matrix) {
      // Cap the fragment size too: the writer ends pages only at fragment boundaries (5000 rows by
      // default).
      write_opts.set_max_page_size_rows(page_rows);
      write_opts.set_max_page_fragment_size(page_rows);
    }
    cudf::io::write_parquet(write_opts);
    return view.num_rows();
  }();

  parquet_read_common(num_rows_written, num_cols, source_sink, state);
}

/**
 * @brief Reads a single row group made of `pages_per_row_group` (few, large) pages per column
 *
 * @param state nvbench state
 * @param d_types Column types, cycled over `num_cols` columns
 */
void bench_read_large_pages(nvbench::state& state, std::vector<cudf::type_id> const& d_types)
{
  auto const encoding    = retrieve_column_encoding_enum(state.get_string("encoding"));
  auto const source_type = retrieve_io_type_enum(state.get_string("io_type"));
  auto const data_size   = static_cast<size_t>(state.get_int64("data_size"));
  auto const num_pages   = static_cast<cudf::size_type>(state.get_int64("pages_per_row_group"));
  auto const n_cols      = static_cast<cudf::size_type>(state.get_int64("num_cols"));
  auto const null_prob   = state.get_float64("null_probability");
  auto const cardinality = static_cast<cudf::size_type>(state.get_int64("cardinality"));
  auto const run_length  = static_cast<cudf::size_type>(state.get_int64("run_length"));
  auto const is_dict     = encoding == cudf::io::column_encoding::DICTIONARY;

  if (encoding != cudf::io::column_encoding::PLAIN and not is_dict and
      encoding != cudf::io::column_encoding::BYTE_STREAM_SPLIT) {
    state.skip("large-page benchmarks cover PLAIN, DICTIONARY and BYTE_STREAM_SPLIT only");
    return;
  }
  auto const has_type = [&](cudf::type_id id) {
    return std::ranges::find(d_types, id) != d_types.end();
  };
  if (encoding == cudf::io::column_encoding::BYTE_STREAM_SPLIT and
      (has_type(cudf::type_id::STRING) or has_type(cudf::type_id::BOOL8))) {
    state.skip("BYTE_STREAM_SPLIT applies to fixed-width numeric types only");
    return;
  }
  if (is_dict and has_type(cudf::type_id::BOOL8)) {
    state.skip("booleans are not dictionary encoded");
    return;
  }

  auto const tbl = create_random_table(cycle_dtypes(d_types, n_cols),
                                       table_size_bytes{data_size},
                                       data_profile_builder()
                                         .cardinality(cardinality)
                                         .avg_run_length(run_length)
                                         .null_probability(null_prob));
  // The writer produces the requested layout only for a multiple of `num_pages` rows
  auto const num_rows = tbl->num_rows() / num_pages * num_pages;
  std::vector<cudf::io::column_encoding> const encodings(n_cols, encoding);
  auto source_sink = write_file_shape_parquet_file(
    cudf::slice(tbl->view(), {0, num_rows}).front(),
    1,
    num_pages,
    source_type,
    false,
    encodings,
    is_dict ? cudf::io::dictionary_policy::ALWAYS : cudf::io::dictionary_policy::NEVER);

  parquet_read_common(num_rows, n_cols, source_sink, state);
}

}  // namespace

template <typename DataType>
void BM_parquet_read_large_pages(nvbench::state& state, nvbench::type_list<DataType>)
{
  bench_read_large_pages(state, {cudf::type_to_id<DataType>()});
}

void BM_parquet_read_large_pages_mixed(nvbench::state& state)
{
  bench_read_large_pages(state, {cudf::type_id::STRING, cudf::type_id::INT32});
}

void BM_parquet_read_delta_binary(nvbench::state& state)
{
  bench_read_encoding(state, {cudf::type_id::INT32, cudf::type_id::INT64});
}

void BM_parquet_read_delta_string(nvbench::state& state)
{
  bench_read_encoding(state, {cudf::type_id::STRING});
}

void BM_parquet_read_delta_struct_binary(nvbench::state& state)
{
  bench_read_encoding(state, {cudf::type_id::INT32, cudf::type_id::INT64});
}

void BM_parquet_read_delta_struct_string(nvbench::state& state)
{
  bench_read_encoding(state, {cudf::type_id::STRING, cudf::type_id::STRING});
}

void BM_parquet_read_delta_list_binary(nvbench::state& state)
{
  bench_read_encoding(state, {cudf::type_id::INT64});
}

void BM_parquet_read_delta_list_string(nvbench::state& state)
{
  bench_read_encoding(state, {cudf::type_id::STRING});
}

void BM_parquet_read_delta_binary_nullable_page_sizes(nvbench::state& state)
{
  bench_read_encoding(state, {cudf::type_id::INT32, cudf::type_id::INT64}, true);
}

void BM_parquet_read_delta_string_nullable_page_sizes(nvbench::state& state)
{
  bench_read_encoding(state, {cudf::type_id::STRING}, true);
}

NVBENCH_BENCH(BM_parquet_read_delta_binary)
  .set_name("parquet_read_delta_binary")
  .add_int64_axis("null_percent", {-1, 1, 50})
  .add_string_axis("encoding", {"PLAIN", "DELTA_BINARY_PACKED"})
  .add_string_axis("io_type", {"DEVICE_BUFFER"})
  .set_min_samples(4)
  .add_int64_axis("cardinality", {0, 1000})
  .add_int64_axis("run_length", {1, 32})
  .add_int64_axis("nesting", {0, 1})
  .add_int64_axis("data_size", {512 << 20});

NVBENCH_BENCH(BM_parquet_read_delta_string)
  .set_name("parquet_read_delta_string")
  .add_int64_axis("null_percent", {-1, 1, 50})
  .add_string_axis("encoding", {"PLAIN", "DELTA_LENGTH_BYTE_ARRAY", "DELTA_BYTE_ARRAY"})
  .add_string_axis("io_type", {"DEVICE_BUFFER"})
  .set_min_samples(4)
  .add_int64_axis("cardinality", {0, 1000})
  .add_int64_axis("run_length", {1, 32})
  .add_int64_axis("nesting", {0, 1})
  .add_int64_axis("max_string_length", {32})
  .add_int64_axis("data_size", {512 << 20});

NVBENCH_BENCH(BM_parquet_read_delta_struct_binary)
  .set_name("parquet_read_delta_struct_binary")
  .set_min_samples(4)
  .add_int64_axis("null_percent", {0, 1, 10, 50})
  .add_string_axis("encoding", {"DELTA_BINARY_PACKED"})
  .add_string_axis("io_type", {"DEVICE_BUFFER"})
  .add_int64_axis("cardinality", {0})
  .add_int64_axis("run_length", {1})
  .add_int64_axis("nesting", {0})
  .add_int64_axis("struct_depth", {1, 3})
  .add_int64_axis("data_size", {64 << 20, 512 << 20});

NVBENCH_BENCH(BM_parquet_read_delta_struct_string)
  .set_name("parquet_read_delta_struct_string")
  .set_min_samples(4)
  .add_int64_axis("null_percent", {0, 1, 10, 50})
  .add_string_axis("encoding", {"DELTA_LENGTH_BYTE_ARRAY", "DELTA_BYTE_ARRAY"})
  .add_string_axis("io_type", {"DEVICE_BUFFER"})
  .add_int64_axis("cardinality", {0})
  .add_int64_axis("run_length", {1})
  .add_int64_axis("nesting", {0})
  .add_int64_axis("struct_depth", {1, 3})
  .add_int64_axis("data_size", {64 << 20, 512 << 20});

NVBENCH_BENCH(BM_parquet_read_delta_list_binary)
  .set_name("parquet_read_delta_list_binary")
  .set_min_samples(4)
  .add_int64_axis("null_percent", {0, 1, 10, 50})
  .add_string_axis("encoding", {"DELTA_BINARY_PACKED"})
  .add_string_axis("io_type", {"DEVICE_BUFFER"})
  .add_int64_axis("cardinality", {0})
  .add_int64_axis("run_length", {1})
  .add_int64_axis("nesting", {0})
  .add_int64_axis("list_depth", {1, 3})
  .add_int64_axis("data_size", {64 << 20, 512 << 20});

NVBENCH_BENCH(BM_parquet_read_delta_list_string)
  .set_name("parquet_read_delta_list_string")
  .set_min_samples(4)
  .add_int64_axis("null_percent", {0, 1, 10, 50})
  .add_string_axis("encoding", {"DELTA_LENGTH_BYTE_ARRAY", "DELTA_BYTE_ARRAY"})
  .add_string_axis("io_type", {"DEVICE_BUFFER"})
  .add_int64_axis("cardinality", {0})
  .add_int64_axis("run_length", {1})
  .add_int64_axis("nesting", {0})
  .add_int64_axis("list_depth", {1, 3})
  .add_int64_axis("data_size", {64 << 20, 512 << 20});

NVBENCH_BENCH(BM_parquet_read_delta_binary_nullable_page_sizes)
  .set_name("parquet_read_delta_binary_nullable_page_sizes")
  .add_string_axis("encoding", {"PLAIN", "DELTA_BINARY_PACKED"})
  .add_string_axis("io_type", {"DEVICE_BUFFER"})
  .add_int64_axis("null_percent", {1, 50})
  .set_min_samples(4)
  .add_int64_axis("cardinality", {0})
  .add_int64_axis("run_length", {1})
  .add_int64_axis("page_rows", {31, 32, 33, 255, 256, 257})
  .add_int64_axis("data_size", {8 << 20});

NVBENCH_BENCH(BM_parquet_read_delta_string_nullable_page_sizes)
  .set_name("parquet_read_delta_string_nullable_page_sizes")
  .add_string_axis("encoding", {"PLAIN", "DELTA_LENGTH_BYTE_ARRAY", "DELTA_BYTE_ARRAY"})
  .add_string_axis("io_type", {"DEVICE_BUFFER"})
  .add_int64_axis("null_percent", {1, 50})
  .set_min_samples(4)
  .add_int64_axis("cardinality", {0})
  .add_int64_axis("run_length", {1})
  .add_int64_axis("page_rows", {31, 32, 33, 255, 256, 257})
  .add_int64_axis("data_size", {8 << 20});

NVBENCH_DECLARE_TYPE_STRINGS(cudf::string_view, "string_view", "string_view");

using d_type_list_large_pages = nvbench::type_list<int32_t, double, bool, cudf::string_view>;

NVBENCH_BENCH_TYPES(BM_parquet_read_large_pages, NVBENCH_TYPE_AXES(d_type_list_large_pages))
  .set_name("parquet_read_large_pages")
  .set_type_axes_names({"data_type"})
  .add_string_axis("io_type", {"DEVICE_BUFFER"})
  .add_string_axis("encoding", {"PLAIN", "DICTIONARY"})
  .set_min_samples(4)
  .add_int64_axis("cardinality", {1000})
  .add_int64_axis("run_length", {1})
  .add_float64_axis("null_probability", {0.1})
  .add_int64_axis("data_size", {128 << 20})
  .add_int64_axis("pages_per_row_group", {1})
  .add_int64_axis("num_cols", {1});

// STRING and INT32 columns: decoders of different kinds and costs run concurrently
NVBENCH_BENCH(BM_parquet_read_large_pages_mixed)
  .set_name("parquet_read_large_pages_mixed")
  .add_string_axis("io_type", {"DEVICE_BUFFER"})
  .add_string_axis("encoding", {"PLAIN", "DICTIONARY"})
  .set_min_samples(4)
  .add_int64_axis("cardinality", {1000})
  .add_int64_axis("run_length", {1})
  .add_float64_axis("null_probability", {0.1})
  .add_int64_axis("data_size", {128 << 20})
  .add_int64_axis("pages_per_row_group", {1})
  .add_int64_axis("num_cols", {2});
