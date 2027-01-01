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

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <iostream>
#include <memory>
#include <optional>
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

// Configure the shared Vortex runtime before creating the first session.
auto setup_gpu(unsigned workers, bool preview)
{
  vx_runtime_set_worker_threads(workers);

  // Grow cuDF's pool on demand to leave room for Vortex's decode buffers.
  cudf::set_current_device_resource(rmm::mr::cuda_async_memory_resource{std::size_t{0}});
  auto session = vortex_example::make_session();
  if (preview) {
#ifdef VX_EDITION_DEFAULT_PREVIEW
    vx_error* error = nullptr;
    vx_session_enable_edition(session.get(), vx_view_from_cstr(VX_EDITION_DEFAULT_PREVIEW), &error);
    vortex_example::check_vortex(error);
#else
    throw std::invalid_argument("This Vortex version does not support --preview");
#endif
  }
  return session;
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

struct named_table {
  std::unique_ptr<cudf::table> data;
  std::vector<std::string> names;
};

// Keep the Parquet column names for writing and verification.
named_table read_parquet_table(cudf::io::parquet_reader_options const& options)
{
  auto [data, metadata] = cudf::io::read_parquet(options);
  std::vector<std::string> names;
  for (auto& column : metadata.schema_info) {
    names.push_back(std::move(column.name));
  }
  return {std::move(data), std::move(names)};
}

// Copy directly from Vortex's buffers into one owning cuDF table.
//
// Keep the batches alive until the copy completes, even on failure.
named_table read_vortex_table(vx_session const* session,
                              fs::path const& path,
                              std::span<vx_view const> columns = {})
{
  std::vector<std::unique_ptr<vortex_example::device_batch>> batches;
  std::vector<cudf::table_view> views;
  auto keep = [&](cudf::table_view const& view, auto& batch) {
    views.push_back(view);
    batches.push_back(std::move(batch));
  };

  cuda::stream_ref const stream = cudf::get_default_stream();
  try {
    auto names = vortex_example::scan_batches(session, path, keep, columns);
    auto table = cudf::concatenate(views, stream);
    stream.sync();
    return {std::move(table), std::move(names)};
  } catch (...) {
    static_cast<void>(cudaStreamSynchronize(stream.get()));
    throw;
  }
}

// Check that the Vortex file preserves column names, row order, values and nulls.
//
// Compare one batch at a time to avoid a second full table on the GPU.
void verify(vx_session const* session, fs::path const& path, named_table const& expected)
{
  auto const reference   = expected.data->view();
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
  if (names != expected.names) { throw std::runtime_error("Column names differ"); }
  if (offset != reference.num_rows()) { throw std::runtime_error("Missing rows at end of scan"); }
}

constexpr int scan_runs = 5;

// Evict just the input file, not the system-wide page cache.
//
// Linux can ignore DONTNEED for mapped or dirty pages. Check residency so
// we never report a cached read as cold, for example on a RAM disk.
void evict_file(fs::path const& path)
{
  vx_cuda_release_file_mappings();
  auto file = vortex_example::own(std::fopen(path.c_str(), "rb"), std::fclose);
  if (!file || fdatasync(fileno(file.get())) != 0) {
    throw std::system_error(errno, std::generic_category(), path.string());
  }
  auto const fd        = fileno(file.get());
  auto const size      = fs::file_size(path);
  auto const page_size = static_cast<std::size_t>(getpagesize());
  std::vector<unsigned char> pages((size + page_size - 1) / page_size);
  auto* address = mmap(nullptr, size, PROT_NONE, MAP_PRIVATE, fd, 0);
  if (address == MAP_FAILED) {
    throw std::system_error(errno, std::generic_category(), path.string());
  }
  auto const mapping = vortex_example::own(address, [size](void* p) { munmap(p, size); });

  // Pages still in use by the previous read can survive the first request.
  for (int attempt = 0; attempt < 4; ++attempt) {
    if (attempt != 0) { std::this_thread::sleep_for(std::chrono::milliseconds{10}); }
    if (auto const error = posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED); error != 0) {
      throw std::system_error(error, std::generic_category(), path.string());
    }
    if (mincore(address, size, pages.data()) != 0) {
      throw std::system_error(errno, std::generic_category(), path.string());
    }
    if (std::ranges::none_of(pages, [](auto page) { return page & 1; })) { return; }
  }
  throw std::runtime_error("Cannot evict all cached pages of " + path.string());
}

// Warm up the GPU, then time each read without charging cache eviction to the reader.
double mean_read_ms(auto&& read, fs::path const& path, bool cold)
{
  cuda::stream_ref const stream = cudf::get_default_stream();
  read();
  stream.sync();
  milliseconds elapsed{};
  for (int i = 0; i < scan_runs; ++i) {
    if (cold) { evict_file(path); }
    auto const start = clock_type::now();
    read();
    stream.sync();
    elapsed += clock_type::now() - start;
  }
  return elapsed.count() / scan_runs;
}

// Time a Vortex scan, optionally comparing it with the same Parquet columns.
void time_scan(vx_session const* session,
               fs::path const& path,
               std::span<char const* const> names,
               std::optional<fs::path> const& parquet,
               bool cold)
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
    auto const elapsed = mean_read_ms(scan_batches, path, cold);
    std::cout << std::format("Scanned {}. GPU scan: {:.3f} ms (mean of {} {} scans)\n",
                             table_shape(rows, width),
                             elapsed,
                             scan_runs,
                             cold ? "cold" : "warm");
    return;
  }

  // Reuse the same Parquet projection for verification and timing.
  auto const options = parquet_options(*parquet, names);
  auto read_parquet  = [&] { return cudf::io::read_parquet(options); };
  auto read_table    = [&] { return read_vortex_table(session, path, columns); };

  // Release the Vortex batches before loading the reference table.
  {
    auto const result   = read_table();
    auto const expected = read_parquet_table(options);
    if (expected.names != result.names ||
        !cudf::tables_equal(
          expected.data->view(), result.data->view(), cudf::null_equality::EQUAL)) {
      throw std::runtime_error("Parquet and Vortex tables differ");
    }
  }

  auto const parquet_ms = mean_read_ms(read_parquet, *parquet, cold);
  auto const scan_ms    = mean_read_ms(scan_batches, path, cold);
  auto const table_ms   = mean_read_ms(read_table, path, cold);
  std::cout << std::format(
    "{}Parquet: {:8.3f} ms | Vortex scan: {:8.3f} ms ({:5.2f}x) | "
    "Vortex table: {:8.3f} ms ({:5.2f}x)\n",
    cold ? "Cold | " : "",
    parquet_ms,
    scan_ms,
    parquet_ms / scan_ms,
    table_ms,
    parquet_ms / table_ms);
}

// Keep partial writes and round-trip files private.
struct staged_file {
  // Create a unique directory so the writer can safely truncate its file.
  explicit staged_file(fs::path const& parent)
  {
    auto dir = (parent / ".vortex-XXXXXX").string();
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
    if (!ec) { fs::remove(path.parent_path(), ec); }
    if (ec) {
      std::cerr << "Could not clean up " << path.parent_path() << ": " << ec.message() << '\n';
    }
  }

  fs::path path;
};

// Time the Vortex write separately from reading the input or checking the output.
double write_table(vx_session const* session, fs::path const& path, named_table const& input)
{
  auto const table = input.data->view();
  if (table.num_rows() == 0 || table.num_columns() == 0) {
    throw std::invalid_argument("Expected a nonempty table");
  }
  if (cudf::has_nested_columns(table)) {
    throw std::invalid_argument("Only flat columns are supported");
  }

  auto const start = clock_type::now();
  vortex_example::write(session, path, table, input.names);
  return milliseconds(clock_type::now() - start).count();
}

// Publish the completed file without overwriting an existing destination.
//
// Stage beside the destination so an atomic hard link can publish the file.
void convert_parquet(vx_session const* session, fs::path const& input, fs::path const& output)
{
  if (output.extension() != ".vortex" || fs::exists(fs::symlink_status(output))) {
    throw std::invalid_argument("Output must be a new .vortex file: " + output.string());
  }
  auto const table = read_parquet_table(parquet_options(input));

  staged_file const staged{output.parent_path()};
  auto const write_ms = write_table(session, staged.path, table);
  fs::create_hard_link(staged.path, output);
  std::cout << std::format("Wrote {} in {:.3f} ms\n", output.string(), write_ms);
}

// Write a temporary Vortex file and check it against the input on the GPU.
void round_trip(vx_session const* session, fs::path const& input)
{
  bool const is_parquet = input.extension() == ".parquet";
  if (!is_parquet && input.extension() != ".vortex") {
    throw std::invalid_argument("Expected a .parquet or .vortex input file: " + input.string());
  }
  auto const table =
    is_parquet ? read_parquet_table(parquet_options(input)) : read_vortex_table(session, input);
  staged_file const staged{fs::temp_directory_path()};
  auto const write_ms = write_table(session, staged.path, table);
  auto const start    = clock_type::now();
  verify(session, staged.path, table);
  auto const check_ms = milliseconds(clock_type::now() - start).count();
  std::cout << std::format("Verified {}. Write: {:.3f} ms; GPU scan + check: {:.3f} ms\n",
                           table_shape(table.data->num_rows(), table.data->num_columns()),
                           write_ms,
                           check_ms);
}

// Leave one hardware thread for the caller in auto mode.
unsigned worker_count(std::string_view value)
{
  auto const threads = std::thread::hardware_concurrency();
  if (value == "auto") { return threads > 1 ? threads - 1 : 0; }
  unsigned count{};
  auto const [end, error] = std::from_chars(value.data(), value.data() + value.size(), count);
  if (error != std::errc{} || end != value.data() + value.size() || count > threads) {
    throw std::invalid_argument(std::format("--workers expects auto or 0 to {}", threads));
  }
  return count;
}
}  // namespace

// Convert, round-trip, scan or compare files.
int main(int argc, char** argv)
{
  try {
    std::string_view const action = argc > 1 ? argv[1] : "";
    bool const writing            = action == "--convert" || action == "--roundtrip";
    std::string_view workers      = writing ? "auto" : "0";
    bool preview                  = false;
    bool cold                     = false;
    std::vector<char const*> files;
    std::span<char const* const> columns;
    for (int i = 2; i < argc; ++i) {
      std::string_view const arg = argv[i];
      if (arg == "--columns") {
        columns = {argv + i + 1, argv + argc};
        if (columns.empty()) { throw std::invalid_argument("--columns requires a column name"); }
        break;
      } else if (arg == "--workers") {
        if (++i == argc) { throw std::invalid_argument("--workers needs a count or auto"); }
        workers = argv[i];
      } else if (arg == "--preview") {
        preview = true;
      } else if (arg == "--cold") {
        cold = true;
      } else if (arg.starts_with("--")) {
        throw std::invalid_argument(std::format("Unknown option: {}", arg));
      } else {
        files.push_back(argv[i]);
      }
    }

    if (writing && (cold || !columns.empty())) {
      throw std::invalid_argument("--cold and --columns are for --scan or --compare");
    }
    if (!writing && preview) { throw std::invalid_argument("--preview is a writer option"); }

    // Start the runtime only after validating the command.
    auto make_session = [&] { return setup_gpu(worker_count(workers), preview); };
    if (action == "--convert" && files.size() == 2) {
      convert_parquet(make_session().get(), files[0], files[1]);
    } else if (action == "--roundtrip" && files.size() == 1) {
      round_trip(make_session().get(), files[0]);
    } else if (action == "--compare" && files.size() == 2) {
      time_scan(make_session().get(), files[1], columns, files[0], cold);
    } else if (action == "--scan" && !files.empty()) {
      auto const session = make_session();
      for (auto const* file : files) {
        if (files.size() > 1) { std::cout << file << ": "; }
        time_scan(session.get(), file, columns, std::nullopt, cold);
      }
    } else {
      std::cerr
        << "Usage: vortex --convert INPUT.parquet NEW_OUTPUT.vortex [--preview]\n"
           "       vortex --roundtrip INPUT.{parquet,vortex} [--preview]\n"
           "       vortex --scan INPUT.vortex [INPUT.vortex ...] [--cold] [--columns COLUMN ...]\n"
           "       vortex --compare INPUT.parquet INPUT.vortex [--cold] [--columns COLUMN ...]\n"
           "Add --workers N|auto before --columns to set Vortex background workers.\n";
      return action == "--help" || action == "-h" ? EXIT_SUCCESS : EXIT_FAILURE;
    }

    return EXIT_SUCCESS;
  } catch (std::exception const& error) {
    std::cerr << "vortex: " << error.what() << '\n';
    return EXIT_FAILURE;
  }
}
