/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <cudf/column/column.hpp>
#include <cudf/strings/regex/flags.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/table/table.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/export.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

namespace cudf::strings::detail::regex_jit {
enum class span_cache_policy : std::uint8_t {
  AUTO,   ///< Enable caching when input sampling predicts a benefit
  OFF,    ///< Disable caching and rematch rows during materialization
  FORCE,  ///< Enable caching whenever the input fits the bounded cache
};

/**
 * @brief Values embedded in a regex execution request
 */
struct execution_options {
  std::optional<size_type> group{};              ///< Capture group for `extract_single`
  std::optional<std::string> replacement{};      ///< Replacement for replace APIs
  std::optional<size_type> max_replace_count{};  ///< Replacement limit for `replace_re`
  size_type maxsplit{-1};                        ///< Split limit for split APIs
  /// Span-cache selection policy
  regex_jit::span_cache_policy span_cache_policy{regex_jit::span_cache_policy::AUTO};
  /// Compile all applicable kernel variants for the current device during creation.
  /// Otherwise, each kernel variant is compiled once on first use.
  bool eager_compile{false};
};

enum class operation : std::uint8_t {
  CONTAINS,               ///< Testing whether strings contain a match
  MATCHES,                ///< Testing for a match at the start of each string
  COUNT,                  ///< Counting non-overlapping matches
  FIND,                   ///< Finding the starting position of the first match
  EXTRACT,                ///< Extracting the first match's capture groups into separate columns
  EXTRACT_SINGLE,         ///< Extracting one capture group from the first match
  EXTRACT_ALL_RECORD,     ///< Extracting capture-group records for all matches
  FINDALL,                ///< Finding all non-overlapping matches
  REPLACE,                ///< Replacing matches with literal text
  REPLACE_WITH_BACKREFS,  ///< Replacing matches with capture-group back-references
  SPLIT,                  ///< Splitting strings from the beginning into table columns
  RSPLIT,                 ///< Splitting strings from the end into table columns
  SPLIT_RECORD,           ///< Splitting strings from the beginning into lists of fields
  RSPLIT_RECORD,          ///< Splitting strings from the end into lists of fields
  FIND_BYTES,             ///< Finding the byte offset of the first match
};

/** Immutable request specification with lazily retained device kernels. */
struct CUDF_EXPORT execution_spec {
  std::string const pattern;
  operation const op;
  regex_flags const flags;
  capture_groups const captures;
  execution_options const options;

  struct compiled_spec;
  std::unique_ptr<compiled_spec> _impl;
  execution_spec(std::string_view pattern,
                 operation op,
                 execution_options const& options,
                 regex_flags flags,
                 capture_groups captures);
  ~execution_spec();
  [[nodiscard]] size_type groups_count() const;
};

using execution_handle = std::shared_ptr<execution_spec const>;

struct pattern_info {
  int32_t instructions_count;
  int32_t groups_count;
};

/** Validate with the JIT front end without generating or loading device kernels. */
CUDF_EXPORT pattern_info inspect_pattern(std::string_view pattern,
                                         regex_flags flags,
                                         capture_groups captures);

/**
 * Build a call-local spec; RTCX reuses kernels by generated-content identity.
 * No regex-specific cache, serialized metadata, or version tracking is maintained.
 * The handle retains loaded kernel libraries for the duration of execution.
 */
CUDF_EXPORT execution_handle get_spec(std::string_view pattern,
                                      operation op,
                                      execution_options const& options = {},
                                      regex_flags flags                = regex_flags::DEFAULT,
                                      capture_groups captures          = capture_groups::EXTRACT);

CUDF_EXPORT std::unique_ptr<column> execute_column(strings_column_view const& input,
                                                   execution_spec const& spec,
                                                   cuda::stream_ref stream,
                                                   cudf::memory_resources mr);

CUDF_EXPORT std::unique_ptr<table> execute_table(strings_column_view const& input,
                                                 execution_spec const& spec,
                                                 cuda::stream_ref stream,
                                                 cudf::memory_resources mr);
}  // namespace cudf::strings::detail::regex_jit
