/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "vortex.hpp"

#include <cudf/copying.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/table/equality.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <rmm/mr/cuda_async_memory_resource.hpp>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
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

// Report the mean GPU scan time for the requested Vortex columns.
//
// An empty column list selects all columns. The first scan warms up the
// session and file cache and doesn't count toward the mean.
void time_scan(fs::path const& path, std::span<char const* const> names)
{
  if (path.extension() != ".vortex") {
    throw std::invalid_argument("--scan expects a .vortex file. Use --convert for Parquet.");
  }

  auto session = setup_gpu();
  std::vector<vx_view> columns;
  for (auto const* name : names) {
    columns.push_back(vx_view_from_cstr(name));
  }

  // Get the table dimensions in one pass through the file.
  auto scan_once = [&] {
    int64_t rows = 0;

    // Count rows without copying the borrowed GPU batches.
    auto count_rows   = [&](cudf::table_view batch) { rows += batch.num_rows(); };
    auto const fields = vortex_example::scan(session.get(), path, count_rows, columns);
    return std::pair{rows, fields.size()};
  };

  auto const [rows, num_columns] = scan_once();
  constexpr int runs             = 5;
  auto const start               = clock_type::now();
  for (int i = 0; i < runs; ++i) {
    scan_once();
  }
  auto const elapsed = milliseconds(clock_type::now() - start).count();
  std::cout << std::format("Scanned {}. GPU scan: {:.3f} ms (mean of {} warm scans)\n",
                           table_shape(rows, num_columns),
                           elapsed / runs,
                           runs);
}

// Check that the Vortex file preserves column names, row order, values and nulls.
//
// Compare one batch at a time to avoid a second full table on the GPU.
void verify(vx_session const* session,
            fs::path const& path,
            cudf::table_view reference,
            std::vector<std::string> const& expected_names)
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

  auto const names = vortex_example::scan(session, path, check_batch);
  if (names != expected_names) { throw std::runtime_error("Column names differ"); }
  if (offset != reference.num_rows()) { throw std::runtime_error("Missing rows at end of scan"); }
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
  if (input.extension() != ".parquet") {
    throw std::invalid_argument("--convert expects a .parquet input file");
  }
  if (output.extension() != ".vortex" || fs::exists(fs::symlink_status(output))) {
    throw std::invalid_argument("Output must be a new .vortex file: " + output.string());
  }
  staged_file const staged{output};

  // Without workers, Vortex encodes only on the calling thread.
  auto const cores = std::thread::hardware_concurrency();
  if (cores > 1) { vx_runtime_set_worker_threads(std::min(cores - 1, 4u)); }
  auto session = setup_gpu();

  auto const source           = cudf::io::source_info{input.string()};
  auto const options          = cudf::io::parquet_reader_options::builder(source).build();
  auto const [data, metadata] = cudf::io::read_parquet(options);
  auto const table            = data->view();
  if (table.num_rows() == 0 || table.num_columns() == 0) {
    throw std::invalid_argument("Expected a nonempty table");
  }
  if (cudf::has_nested_columns(table)) {
    throw std::invalid_argument("Only flat columns are supported");
  }

  std::vector<std::string> names;
  for (auto const& column : metadata.schema_info) {
    names.push_back(column.name);
  }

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

// Convert a Parquet file or time a GPU scan of a Vortex file.
int main(int argc, char** argv)
{
  std::string_view const action = argc > 1 ? argv[1] : "";
  try {
    if (action == "--convert" && argc == 4) {
      convert_parquet(argv[2], argv[3]);
    } else if (action == "--scan" && argc >= 3) {
      time_scan(argv[2], {argv + 3, argv + argc});
    } else {
      std::cerr << "Usage: vortex --convert INPUT.parquet NEW_OUTPUT.vortex\n"
                   "       vortex --scan INPUT.vortex [COLUMN ...]\n";
      return action == "--help" || action == "-h" ? EXIT_SUCCESS : EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
  } catch (std::exception const& error) {
    std::cerr << "vortex: " << error.what() << '\n';
    return EXIT_FAILURE;
  }
}
