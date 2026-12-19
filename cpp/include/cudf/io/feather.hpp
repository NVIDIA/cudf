/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cudf/io/types.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/export.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cuda/stream>

#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace CUDF_EXPORT cudf {
namespace io {

/**
 * @file
 * @brief Feather (Arrow IPC file format, version 2) reader API
 */

/**
 * @addtogroup io_readers
 * @{
 */

class feather_reader_options_builder;

/**
 * @brief Settings for `read_feather()`.
 */
class feather_reader_options {
  source_info _source;
  std::optional<std::vector<std::string>> _columns;

  friend feather_reader_options_builder;

  /**
   * @brief Constructor from source info.
   *
   * @param src source information used to read feather file
   */
  explicit feather_reader_options(source_info src) : _source{std::move(src)} {}

 public:
  /**
   * @brief Default constructor.
   *
   * This has been added since Cython requires a default constructor to create objects on stack.
   */
  explicit feather_reader_options() = default;

  /**
   * @brief Creates a `feather_reader_options_builder` to build `feather_reader_options`.
   *
   * @param src Source information to read feather file
   * @return Builder to build reader options
   */
  static feather_reader_options_builder builder(source_info src = source_info{});

  /**
   * @brief Returns source info.
   *
   * @return Source info
   */
  [[nodiscard]] source_info const& get_source() const noexcept { return _source; }

  /**
   * @brief Returns the names of the columns to read, if set.
   *
   * @return Column names to read; `std::nullopt` reads all columns
   */
  [[nodiscard]] auto const& get_columns() const noexcept { return _columns; }

  /**
   * @brief Sets source info.
   *
   * @param src The source info.
   */
  void set_source(source_info src) { _source = std::move(src); }

  /**
   * @brief Sets the names of the columns to read, in output order.
   *
   * @param col_names Column names
   */
  void set_columns(std::vector<std::string> col_names) { _columns = std::move(col_names); }
};

/**
 * @brief Class to build `feather_reader_options`.
 */
class feather_reader_options_builder {
 public:
  /**
   * @brief Default constructor.
   *
   * This has been added since Cython requires a default constructor to create objects on stack.
   */
  feather_reader_options_builder() = default;

  /**
   * @brief Constructor from source info.
   *
   * @param src source information used to read feather file
   */
  explicit feather_reader_options_builder(source_info src) : _options(std::move(src)) {}

  /**
   * @brief Sets the names of the columns to read, in output order.
   *
   * @param col_names Column names
   * @return this for chaining
   */
  feather_reader_options_builder& columns(std::vector<std::string> col_names)
  {
    _options.set_columns(std::move(col_names));
    return *this;
  }

  /**
   * @brief Build `feather_reader_options`.
   *
   * @return The constructed `feather_reader_options` object
   */
  [[nodiscard]] feather_reader_options build() const { return _options; }

 private:
  feather_reader_options _options;
};

/** @} */  // end of io_readers group

/**
 * @addtogroup io_readers
 * @{
 */

/**
 * @brief Read uncompressed integer, floating-point and boolean Feather columns.
 *
 *
 * @throws cudf::logic_error if the file contains an unsupported column type or encoding
 *
 * @param options Options specifying the source and columns to read
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resources used for the returned table and temporary allocations
 * @return The table and its column names
 */
table_with_metadata read_feather(
  feather_reader_options const& options,
  cuda::stream_ref stream   = cudf::get_default_stream(),
  cudf::memory_resources mr = cudf::get_current_device_resource_ref());

/** @} */  // end of group

}  // namespace io
}  // namespace CUDF_EXPORT cudf
