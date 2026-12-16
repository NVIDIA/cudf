/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "vortex.hpp"

#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/table/equality.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <rmm/mr/cuda_async_memory_resource.hpp>

#include <cuda/stream>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <iostream>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <vector>

namespace {
namespace fs       = std::filesystem;
using clock_type   = std::chrono::steady_clock;
using milliseconds = std::chrono::duration<double, std::milli>;

// Configure cuDF's memory pool and create a Vortex CUDA session.
//
// Let the pool grow on demand to leave room for Vortex's decode buffers.
auto setup_gpu()
{
  cudf::set_current_device_resource(rmm::mr::cuda_async_memory_resource{std::size_t{0}});
  return vortex_example::make_session();
}

// Format row and column counts for the timing reports.
std::string table_shape(int64_t rows, std::size_t columns)
{
  return std::format(
    "{} row{}, {} column{}", rows, rows == 1 ? "" : "s", columns, columns == 1 ? "" : "s");
}

// Read the same columns from Parquet as from Vortex, in the requested order.
auto parquet_options(fs::path const& path, std::span<char const* const> names = {})
{
  if (path.extension() != ".parquet") {
    throw std::invalid_argument("Expected a .parquet input file: " + path.string());
  }
  auto const source = cudf::io::source_info{path.string()};
  auto options      = cudf::io::parquet_reader_options::builder(source).build();
  if (!names.empty()) { options.set_column_names({names.begin(), names.end()}); }
  return options;
}

// Preserve the Parquet column names when writing or checking a Vortex file.
std::vector<std::string> column_names(cudf::io::table_metadata const& metadata)
{
  std::vector<std::string> names;
  for (auto const& column : metadata.schema_info) {
    names.push_back(column.name);
  }
  return names;
}

// Check that the Vortex file preserves column names, row order, values and nulls.
//
// Compare one batch at a time to avoid a second full table on the GPU.
void verify(vx_session const* session,
            fs::path const& path,
            cudf::table_view reference,
            std::vector<std::string> const& expected_names,
            std::span<vx_view const> columns = {})
{
  cudf::size_type offset = 0;

  // Match each batch to the next unread rows of the input.
  auto check_batch = [&](cudf::table_view batch) {
    if (batch.num_rows() > reference.num_rows() - offset) {
      throw std::runtime_error("Read more rows than the input contains");
    }
    auto const end   = offset + batch.num_rows();
    auto const slice = cudf::slice(reference, {offset, end});
    if (!cudf::tables_equal(slice.front(), batch, cudf::null_equality::EQUAL)) {
      throw std::runtime_error(std::format("Table mismatch in batch starting at row {}", offset));
    }
    offset = end;
  };

  auto const names = vortex_example::scan(session, path, check_batch, columns);
  if (names != expected_names) { throw std::runtime_error("Column names differ"); }
  if (offset != reference.num_rows()) { throw std::runtime_error("Missing rows at end of scan"); }
}

constexpr int scan_runs = 5;

// Warm up each reader, then wait for its GPU work to finish on every timed read.
double mean_read_ms(auto&& read)
{
  cuda::stream_ref const stream = cudf::get_default_stream();
  read();
  stream.sync();
  auto const start = clock_type::now();
  for (int i = 0; i < scan_runs; ++i) {
    read();
    stream.sync();
  }
  return milliseconds(clock_type::now() - start).count() / scan_runs;
}

// Time a Vortex scan, optionally comparing it with the same Parquet columns.
void time_scan(vx_session const* session,
               fs::path const& path,
               std::span<char const* const> names,
               std::optional<fs::path> const& parquet)
{
  if (path.extension() != ".vortex") {
    throw std::invalid_argument("Expected a .vortex input file: " + path.string());
  }
  std::vector<vx_view> columns;
  for (auto const* name : names) {
    columns.push_back(vx_view_from_cstr(name));
  }

  // Count rows without copying the borrowed GPU batches.
  int64_t rows    = 0;
  auto count_rows = [&](cudf::table_view batch) { rows += batch.num_rows(); };

  // An empty projection reads every column, so get the width from the scan.
  std::size_t width = 0;
  auto scan_batches = [&] {
    rows  = 0;
    width = vortex_example::scan(session, path, count_rows, columns).size();
  };

  if (!parquet) {
    auto const elapsed = mean_read_ms(scan_batches);
    std::cout << std::format("Scanned {}. GPU scan: {:.3f} ms (mean of {} warm scans)\n",
                             table_shape(rows, width),
                             elapsed,
                             scan_runs);
    return;
  }

  // Reuse the same Parquet projection for verification and timing.
  auto const options = parquet_options(*parquet, names);
  auto read_parquet  = [&] { return cudf::io::read_parquet(options); };

  // Release the reference table before timing either reader.
  {
    auto const [data, metadata] = read_parquet();
    verify(session, path, data->view(), column_names(metadata), columns);
  }

  // Include the cost of producing one owning table, as read_parquet does.
  auto read_table = [&] {
    std::vector<cudf::table> batches;
    // Copy each batch before Vortex releases its buffers.
    auto keep = [&](cudf::table_view batch) { batches.emplace_back(batch); };
    vortex_example::scan(session, path, keep, columns);
    if (batches.size() > 1) {
      std::vector<cudf::table_view> const views(batches.begin(), batches.end());
      auto const table = cudf::concatenate(views);
    }
  };

  auto const parquet_ms = mean_read_ms(read_parquet);
  auto const scan_ms    = mean_read_ms(scan_batches);
  auto const table_ms   = mean_read_ms(read_table);
  std::cout << std::format(
    "Parquet: {:8.3f} ms | Vortex scan: {:8.3f} ms ({:5.2f}x) | "
    "Vortex table: {:8.3f} ms ({:5.2f}x)\n",
    parquet_ms,
    scan_ms,
    parquet_ms / scan_ms,
    table_ms,
    parquet_ms / table_ms);
}

// Scan each file in the same GPU session, applying the same column selection.
//
// File paths come first. Use --columns to disambiguate a column ending in .vortex.
void scan_files(std::span<char const* const> args, std::optional<fs::path> parquet = std::nullopt)
{
  std::size_t file_count = 1;
  while (!parquet && file_count < args.size() &&
         std::string_view{args[file_count]}.ends_with(".vortex")) {
    ++file_count;
  }
  auto names = args.subspan(file_count);
  if (!names.empty() && std::string_view{names.front()} == "--columns") {
    names = names.subspan(1);
    if (names.empty()) { throw std::invalid_argument("--columns requires a column name"); }
  }

  auto const session = setup_gpu();
  for (auto const* path : args.first(file_count)) {
    if (file_count > 1) { std::cout << path << ": "; }
    time_scan(session.get(), path, names, parquet);
  }
}

// Keep the output private until it passes verification.
struct staged_file {
  // Stage the file beside its destination so both paths support a hard link.
  explicit staged_file(fs::path const& destination)
  {
    auto dir = (destination.parent_path() / ".vortex-XXXXXX").string();
    if (!mkdtemp(dir.data())) {
      throw std::system_error(errno, std::generic_category(), "Cannot create staging directory");
    }
    path = fs::path{dir} / "data.vortex";
  }

  // Remove the staging path even if writing or verification failed.
  ~staged_file()
  {
    std::error_code ec;
    fs::remove(path, ec);
    fs::remove(path.parent_path(), ec);
  }

  fs::path path;
};

// Convert Parquet to Vortex and verify the result on the GPU.
//
// Publish the verified file with an atomic hard link. If another writer
// creates the destination first, the link fails without replacing it.
void convert_parquet(fs::path const& input, fs::path const& output)
{
  auto const options = parquet_options(input);
  if (output.extension() != ".vortex" || fs::exists(fs::symlink_status(output))) {
    throw std::invalid_argument("Output must be a new .vortex file: " + output.string());
  }
  staged_file const staged{output};

  // Without workers, Vortex encodes only on the calling thread.
  auto const cores = std::thread::hardware_concurrency();
  if (cores > 1) { vx_runtime_set_worker_threads(std::min(cores - 1, 4u)); }
  auto session = setup_gpu();

  auto const [data, metadata] = cudf::io::read_parquet(options);
  auto const table            = data->view();
  if (table.num_rows() == 0 || table.num_columns() == 0) {
    throw std::invalid_argument("Expected a nonempty table");
  }
  if (cudf::has_nested_columns(table)) {
    throw std::invalid_argument("Only flat columns are supported");
  }

  auto const names = column_names(metadata);
  auto const start = clock_type::now();
  vortex_example::write(session.get(), staged.path, table, names);
  auto const written = clock_type::now();
  verify(session.get(), staged.path, table, names);
  auto const verified = clock_type::now();
  fs::create_hard_link(staged.path, output);

  std::cout << std::format("Verified {}. Write: {:.3f} ms; GPU scan + check: {:.3f} ms\n",
                           table_shape(table.num_rows(), table.num_columns()),
                           milliseconds(written - start).count(),
                           milliseconds(verified - written).count());
}
}  // namespace

// Convert Parquet, scan Vortex or compare both readers.
int main(int argc, char** argv)
{
  std::string_view const action = argc > 1 ? argv[1] : "";
  try {
    if (action == "--convert" && argc == 4) {
      convert_parquet(argv[2], argv[3]);
    } else if (action == "--scan" && argc >= 3) {
      scan_files({argv + 2, argv + argc});
    } else if (action == "--compare" && argc >= 4) {
      scan_files({argv + 3, argv + argc}, argv[2]);
    } else {
      std::cerr << "Usage: vortex --convert INPUT.parquet NEW_OUTPUT.vortex\n"
                   "       vortex --scan INPUT.vortex [INPUT.vortex ...] [--columns COLUMN ...]\n"
                   "       vortex --compare INPUT.parquet INPUT.vortex [--columns COLUMN ...]\n";
      return action == "--help" || action == "-h" ? EXIT_SUCCESS : EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
  } catch (std::exception const& error) {
    std::cerr << "vortex: " << error.what() << '\n';
    return EXIT_FAILURE;
  }
}
