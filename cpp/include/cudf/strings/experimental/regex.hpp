/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cudf/column/column.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/strings/regex/flags.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/table/table.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/export.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

namespace CUDF_EXPORT cudf {
namespace experimental {

/**
 * @brief Policy controlling bounded span caching in materializing regex JIT APIs
 */
enum class regex_jit_span_cache_policy : std::uint8_t {
  AUTO,   ///< Enable caching when input sampling predicts a benefit
  OFF,    ///< Disable caching and rematch rows during materialization
  FORCE,  ///< Enable caching whenever the input fits the bounded cache
};

/**
 * @brief Values embedded in an operation-specialized regex JIT program
 */
struct regex_jit_program_options {
  std::optional<size_type> group{};              ///< Capture group for `extract_single`
  std::optional<std::string> replacement{};      ///< Replacement for replace APIs
  std::optional<size_type> max_replace_count{};  ///< Replacement limit for `replace_re`
  size_type maxsplit{-1};                        ///< Split limit for split APIs
  /// Span-cache selection policy
  regex_jit_span_cache_policy span_cache_policy{regex_jit_span_cache_policy::AUTO};
  /// Compile all applicable kernel variants for the current device during creation.
  /// Otherwise, each kernel variant is compiled once on first use.
  bool eager_compile{false};
};

/**
 * @brief Operation-specialized regex program for the experimental JIT APIs
 *
 * The pattern is parsed into Regex IR when the object is created. The resulting
 * API-specific CUDA kernels are compiled on first use and retained by the program.
 * Concurrent calls share the compiled kernels.
 *
 * Only variants requested by execution are compiled.
 * Set `regex_jit_program_options::eager_compile` to prepare all applicable variants on
 * the current device during creation, for example before CUDA graph capture.
 */
struct regex_jit_program {
  /**
   * @brief Regex operation represented by a JIT regex program
   *
   * Regex JIT programs are specialized for the result and control flow required
   * by one API. The discriminator prevents a program from being used by a different
   * API.
   */
  enum class kind : std::uint8_t {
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
  };

  struct regex_jit_program_impl;

  /**
   * @brief Creates a regex JIT program specialized for testing whether strings contain a match
   *
   * @param pattern Regex pattern to compile
   * @param options Operation-specific JIT compilation options
   * @param flags Regex matching flags
   * @param captures Capture-group behavior
   * @return Owning pointer to the compiled regex JIT program
   */
  static std::unique_ptr<regex_jit_program> create_contains(
    std::string_view pattern,
    regex_jit_program_options const& options = {},
    strings::regex_flags flags               = strings::regex_flags::DEFAULT,
    strings::capture_groups captures         = strings::capture_groups::EXTRACT);

  /**
   * @brief Creates a regex JIT program specialized for testing for a match at the start of each
   * string
   *
   * @param pattern Regex pattern to compile
   * @param options Operation-specific JIT compilation options
   * @param flags Regex matching flags
   * @param captures Capture-group behavior
   * @return Owning pointer to the compiled regex JIT program
   */
  static std::unique_ptr<regex_jit_program> create_matches(
    std::string_view pattern,
    regex_jit_program_options const& options = {},
    strings::regex_flags flags               = strings::regex_flags::DEFAULT,
    strings::capture_groups captures         = strings::capture_groups::EXTRACT);

  /**
   * @brief Creates a regex JIT program specialized for counting non-overlapping matches
   *
   * @param pattern Regex pattern to compile
   * @param options Operation-specific JIT compilation options
   * @param flags Regex matching flags
   * @param captures Capture-group behavior
   * @return Owning pointer to the compiled regex JIT program
   */
  static std::unique_ptr<regex_jit_program> create_count(
    std::string_view pattern,
    regex_jit_program_options const& options = {},
    strings::regex_flags flags               = strings::regex_flags::DEFAULT,
    strings::capture_groups captures         = strings::capture_groups::EXTRACT);

  /**
   * @brief Creates a regex JIT program specialized for finding the starting position of the first
   * match
   *
   * @param pattern Regex pattern to compile
   * @param options Operation-specific JIT compilation options
   * @param flags Regex matching flags
   * @param captures Capture-group behavior
   * @return Owning pointer to the compiled regex JIT program
   */
  static std::unique_ptr<regex_jit_program> create_find(
    std::string_view pattern,
    regex_jit_program_options const& options = {},
    strings::regex_flags flags               = strings::regex_flags::DEFAULT,
    strings::capture_groups captures         = strings::capture_groups::EXTRACT);

  /**
   * @brief Creates a regex JIT program specialized for extracting the first match's capture groups
   * into separate columns
   *
   * @param pattern Regex pattern to compile
   * @param options Operation-specific JIT compilation options
   * @param flags Regex matching flags
   * @param captures Capture-group behavior
   * @return Owning pointer to the compiled regex JIT program
   */
  static std::unique_ptr<regex_jit_program> create_extract(
    std::string_view pattern,
    regex_jit_program_options const& options = {},
    strings::regex_flags flags               = strings::regex_flags::DEFAULT,
    strings::capture_groups captures         = strings::capture_groups::EXTRACT);

  /**
   * @brief Creates a regex JIT program specialized for extracting one capture group from the first
   * match
   *
   * @param pattern Regex pattern to compile
   * @param options Operation-specific JIT compilation options
   * @param flags Regex matching flags
   * @param captures Capture-group behavior
   * @return Owning pointer to the compiled regex JIT program
   */
  static std::unique_ptr<regex_jit_program> create_extract_single(
    std::string_view pattern,
    regex_jit_program_options const& options = {},
    strings::regex_flags flags               = strings::regex_flags::DEFAULT,
    strings::capture_groups captures         = strings::capture_groups::EXTRACT);

  /**
   * @brief Creates a regex JIT program specialized for extracting capture-group records for all
   * matches
   *
   * @param pattern Regex pattern to compile
   * @param options Operation-specific JIT compilation options
   * @param flags Regex matching flags
   * @param captures Capture-group behavior
   * @return Owning pointer to the compiled regex JIT program
   */
  static std::unique_ptr<regex_jit_program> create_extract_all_record(
    std::string_view pattern,
    regex_jit_program_options const& options = {},
    strings::regex_flags flags               = strings::regex_flags::DEFAULT,
    strings::capture_groups captures         = strings::capture_groups::EXTRACT);

  /**
   * @brief Creates a regex JIT program specialized for finding all non-overlapping matches
   *
   * @param pattern Regex pattern to compile
   * @param options Operation-specific JIT compilation options
   * @param flags Regex matching flags
   * @param captures Capture-group behavior
   * @return Owning pointer to the compiled regex JIT program
   */
  static std::unique_ptr<regex_jit_program> create_findall(
    std::string_view pattern,
    regex_jit_program_options const& options = {},
    strings::regex_flags flags               = strings::regex_flags::DEFAULT,
    strings::capture_groups captures         = strings::capture_groups::EXTRACT);

  /**
   * @brief Creates a regex JIT program specialized for replacing matches with literal text
   *
   * @param pattern Regex pattern to compile
   * @param options Operation-specific JIT compilation options
   * @param flags Regex matching flags
   * @param captures Capture-group behavior
   * @return Owning pointer to the compiled regex JIT program
   */
  static std::unique_ptr<regex_jit_program> create_replace(
    std::string_view pattern,
    regex_jit_program_options const& options = {},
    strings::regex_flags flags               = strings::regex_flags::DEFAULT,
    strings::capture_groups captures         = strings::capture_groups::EXTRACT);

  /**
   * @brief Creates a regex JIT program specialized for replacing matches with capture-group
   * back-references
   *
   * @param pattern Regex pattern to compile
   * @param options Operation-specific JIT compilation options
   * @param flags Regex matching flags
   * @param captures Capture-group behavior
   * @return Owning pointer to the compiled regex JIT program
   */
  static std::unique_ptr<regex_jit_program> create_replace_with_backrefs(
    std::string_view pattern,
    regex_jit_program_options const& options = {},
    strings::regex_flags flags               = strings::regex_flags::DEFAULT,
    strings::capture_groups captures         = strings::capture_groups::EXTRACT);

  /**
   * @brief Creates a regex JIT program specialized for splitting strings from the beginning into
   * table columns
   *
   * @param pattern Regex pattern to compile
   * @param options Operation-specific JIT compilation options
   * @param flags Regex matching flags
   * @param captures Capture-group behavior
   * @return Owning pointer to the compiled regex JIT program
   */
  static std::unique_ptr<regex_jit_program> create_split(
    std::string_view pattern,
    regex_jit_program_options const& options = {},
    strings::regex_flags flags               = strings::regex_flags::DEFAULT,
    strings::capture_groups captures         = strings::capture_groups::EXTRACT);

  /**
   * @brief Creates a regex JIT program specialized for splitting strings from the end into table
   * columns
   *
   * @param pattern Regex pattern to compile
   * @param options Operation-specific JIT compilation options
   * @param flags Regex matching flags
   * @param captures Capture-group behavior
   * @return Owning pointer to the compiled regex JIT program
   */
  static std::unique_ptr<regex_jit_program> create_rsplit(
    std::string_view pattern,
    regex_jit_program_options const& options = {},
    strings::regex_flags flags               = strings::regex_flags::DEFAULT,
    strings::capture_groups captures         = strings::capture_groups::EXTRACT);

  /**
   * @brief Creates a regex JIT program specialized for splitting strings from the beginning into
   * lists of fields
   *
   * @param pattern Regex pattern to compile
   * @param options Operation-specific JIT compilation options
   * @param flags Regex matching flags
   * @param captures Capture-group behavior
   * @return Owning pointer to the compiled regex JIT program
   */
  static std::unique_ptr<regex_jit_program> create_split_record(
    std::string_view pattern,
    regex_jit_program_options const& options = {},
    strings::regex_flags flags               = strings::regex_flags::DEFAULT,
    strings::capture_groups captures         = strings::capture_groups::EXTRACT);

  /**
   * @brief Creates a regex JIT program specialized for splitting strings from the end into lists of
   * fields
   *
   * @param pattern Regex pattern to compile
   * @param options Operation-specific JIT compilation options
   * @param flags Regex matching flags
   * @param captures Capture-group behavior
   * @return Owning pointer to the compiled regex JIT program
   */
  static std::unique_ptr<regex_jit_program> create_rsplit_record(
    std::string_view pattern,
    regex_jit_program_options const& options = {},
    strings::regex_flags flags               = strings::regex_flags::DEFAULT,
    strings::capture_groups captures         = strings::capture_groups::EXTRACT);

  regex_jit_program()                                    = delete;
  regex_jit_program(regex_jit_program const&)            = delete;
  regex_jit_program& operator=(regex_jit_program const&) = delete;
  ~regex_jit_program();

  /**
   * @brief Move-constructs a regex JIT program
   *
   * @param other Program to move from
   */
  regex_jit_program(regex_jit_program&& other) noexcept;

  /**
   * @brief Move-assigns a regex JIT program
   *
   * @param other Program to move from
   * @return Reference to this program
   */
  regex_jit_program& operator=(regex_jit_program&& other) noexcept;

  /**
   * @brief Returns the compiled regex pattern
   *
   * @return The compiled regex pattern
   */
  [[nodiscard]] std::string pattern() const;

  /**
   * @brief Returns the regex matching flags
   *
   * @return The regex matching flags
   */
  [[nodiscard]] strings::regex_flags flags() const;

  /**
   * @brief Returns the capture-group behavior
   *
   * @return The capture-group behavior
   */
  [[nodiscard]] strings::capture_groups capture() const;

  /**
   * @brief Returns the number of capture groups in the compiled pattern
   *
   * @return The number of capture groups in the compiled pattern
   */
  [[nodiscard]] size_type groups_count() const;

  /**
   * @brief Returns the regex API operation implemented by this program
   *
   * @return The regex API operation implemented by this program
   */
  [[nodiscard]] kind get_kind() const;

 private:
  /**
   * @brief Creates an operation-specialized regex JIT program
   *
   * @param pattern Regex pattern to compile
   * @param operation Regex API operation implemented by the program
   * @param options Operation-specific JIT compilation options
   * @param flags Regex matching flags
   * @param captures Capture-group behavior
   * @return Owning pointer to the compiled regex JIT program
   */
  static std::unique_ptr<regex_jit_program> create(
    std::string_view pattern,
    kind operation,
    regex_jit_program_options const& options = {},
    strings::regex_flags flags               = strings::regex_flags::DEFAULT,
    strings::capture_groups captures         = strings::capture_groups::EXTRACT);

  regex_jit_program(std::string_view pattern,
                    kind operation,
                    regex_jit_program_options const& options,
                    strings::regex_flags flags,
                    strings::capture_groups captures);

  std::string _pattern;
  kind _kind;
  strings::regex_flags _flags;
  strings::capture_groups _captures;
  regex_jit_program_options _options;
  std::unique_ptr<regex_jit_program_impl> _impl;

  friend struct regex_jit_program_accessor;
};

/**
 * @brief Tests whether each input string contains a match.
 *
 * @param input Strings to search.
 * @param prog Compiled JIT program specialized for testing whether strings contain a match.
 * @param stream CUDA stream used to execute the operation.
 * @param mr Device memory resource used to allocate the result.
 * @return A Boolean column with one value per input string; null rows remain null.
 * @throw cudf::logic_error If `prog` was created for a different operation.
 */
std::unique_ptr<column> contains_re(
  strings_column_view const& input,
  regex_jit_program const& prog,
  cuda::stream_ref stream   = cudf::get_default_stream(),
  cudf::memory_resources mr = cudf::get_current_device_resource_ref());

/**
 * @brief Tests whether each input string matches from its first character.
 *
 * @param input Strings to test.
 * @param prog Compiled JIT program specialized for testing for a match at the start of each string.
 * @param stream CUDA stream used to execute the operation.
 * @param mr Device memory resource used to allocate the result.
 * @return A Boolean column with one value per input string; null rows remain null.
 * @throw cudf::logic_error If `prog` was created for a different operation.
 */
std::unique_ptr<column> matches_re(
  strings_column_view const& input,
  regex_jit_program const& prog,
  cuda::stream_ref stream   = cudf::get_default_stream(),
  cudf::memory_resources mr = cudf::get_current_device_resource_ref());

/**
 * @brief Counts non-overlapping matches in each input string.
 *
 * @param input Strings to search.
 * @param prog Compiled JIT program specialized for counting non-overlapping matches.
 * @param stream CUDA stream used to execute the operation.
 * @param mr Device memory resource used to allocate the result.
 * @return An INT32 column containing the match count for each row; null rows remain null.
 * @throw cudf::logic_error If `prog` was created for a different operation.
 */
std::unique_ptr<column> count_re(
  strings_column_view const& input,
  regex_jit_program const& prog,
  cuda::stream_ref stream   = cudf::get_default_stream(),
  cudf::memory_resources mr = cudf::get_current_device_resource_ref());

/**
 * @brief Extracts the first match's capture groups into separate strings columns.
 *
 * @param input Strings to search.
 * @param prog Compiled JIT program specialized for extracting the first match's capture groups into
 * separate columns.
 * @param stream CUDA stream used to execute the operation.
 * @param mr Device memory resource used to allocate the result.
 * @return A table with one strings column per capture group.
 * @throw cudf::logic_error If `prog` was created for a different operation or has no groups.
 */
std::unique_ptr<table> extract(strings_column_view const& input,
                               regex_jit_program const& prog,
                               cuda::stream_ref stream   = cudf::get_default_stream(),
                               cudf::memory_resources mr = cudf::get_current_device_resource_ref());

/**
 * @brief Extracts capture-group records for all matches into a lists column.
 *
 * @param input Strings to search.
 * @param prog Compiled JIT program specialized for extracting capture-group records for all
 * matches.
 * @param stream CUDA stream used to execute the operation.
 * @param mr Device memory resource used to allocate the result.
 * @return A lists column whose rows contain the extracted records.
 * @throw cudf::logic_error If `prog` was created for a different operation or lacks groups.
 */
std::unique_ptr<column> extract_all_record(
  strings_column_view const& input,
  regex_jit_program const& prog,
  cuda::stream_ref stream   = cudf::get_default_stream(),
  cudf::memory_resources mr = cudf::get_current_device_resource_ref());

/**
 * @brief Extracts one capture group from the first match in each input string.
 *
 * @param input Strings to search.
 * @param prog Compiled JIT program specialized for extracting one capture group from the first
 * match.
 * @param group Zero-based capture-group index selected when creating `prog`.
 * @param stream CUDA stream used to execute the operation.
 * @param mr Device memory resource used to allocate the result.
 * @return A strings column containing the selected group; null rows remain null.
 * @throw cudf::logic_error If the operation or configured group does not match the arguments.
 * @throw std::invalid_argument If `group` is outside the program's capture-group range.
 */
std::unique_ptr<column> extract_single(
  strings_column_view const& input,
  regex_jit_program const& prog,
  size_type group,
  cuda::stream_ref stream   = cudf::get_default_stream(),
  cudf::memory_resources mr = cudf::get_current_device_resource_ref());

/**
 * @brief Finds all non-overlapping matches in each input string.
 *
 * @param input Strings to search.
 * @param prog Compiled JIT program specialized for finding all non-overlapping matches.
 * @param stream CUDA stream used to execute the operation.
 * @param mr Device memory resource used to allocate the result.
 * @return A lists column containing each row's matches.
 * @throw cudf::logic_error If `prog` was created for a different operation.
 */
std::unique_ptr<column> findall(
  strings_column_view const& input,
  regex_jit_program const& prog,
  cuda::stream_ref stream   = cudf::get_default_stream(),
  cudf::memory_resources mr = cudf::get_current_device_resource_ref());

/**
 * @brief Finds the starting character position of the first match.
 *
 * @param input Strings to search.
 * @param prog Compiled JIT program specialized for finding the starting position of the first
 * match.
 * @param stream CUDA stream used to execute the operation.
 * @param mr Device memory resource used to allocate the result.
 * @return An INT32 column containing the character position, or -1 when no match is found.
 * @throw cudf::logic_error If `prog` was created for a different operation.
 */
std::unique_ptr<column> find_re(
  strings_column_view const& input,
  regex_jit_program const& prog,
  cuda::stream_ref stream   = cudf::get_default_stream(),
  cudf::memory_resources mr = cudf::get_current_device_resource_ref());

/**
 * @brief Replaces matches using a literal replacement string.
 *
 * @param input Strings to transform.
 * @param prog Compiled JIT program specialized for replacing matches with literal text.
 * @param replacement Literal text inserted for each match.
 * @param max_replace_count Maximum number of replacements per row, if limited; it must match the
 *                          limit configured in `prog`.
 * @param stream CUDA stream used to execute the operation.
 * @param mr Device memory resource used to allocate the result.
 * @return A strings column containing the transformed rows.
 * @throw cudf::logic_error If the operation, replacement, or limit differs from `prog`, or if the
 *                           replacement scalar is null.
 * @throw std::overflow_error If the output exceeds the supported column size.
 */
std::unique_ptr<column> replace_re(
  strings_column_view const& input,
  regex_jit_program const& prog,
  string_scalar const& replacement           = string_scalar(""),
  std::optional<size_type> max_replace_count = std::nullopt,
  cuda::stream_ref stream                    = cudf::get_default_stream(),
  cudf::memory_resources mr                  = cudf::get_current_device_resource_ref());

/**
 * @brief Replaces matches using a template containing capture-group back-references.
 *
 * @param input Strings to transform.
 * @param prog Compiled JIT program specialized for replacing matches with capture-group
 * back-references.
 * @param replacement Replacement template, which must equal the template used to create `prog`.
 * @param stream CUDA stream used to execute the operation.
 * @param mr Device memory resource used to allocate the result.
 * @return A strings column containing the transformed rows.
 * @throw cudf::logic_error If the operation or replacement differs from `prog`, or validation
 *                           found an unsupported replacement reference.
 * @throw std::overflow_error If the output exceeds the supported column size.
 */
std::unique_ptr<column> replace_with_backrefs(
  strings_column_view const& input,
  regex_jit_program const& prog,
  std::string_view replacement,
  cuda::stream_ref stream   = cudf::get_default_stream(),
  cudf::memory_resources mr = cudf::get_current_device_resource_ref());

/**
 * @brief Splits strings from the beginning and returns fields as table columns.
 *
 * @param input Strings to split.
 * @param prog Compiled JIT program specialized for splitting strings from the beginning into table
 * columns.
 * @param maxsplit Maximum number of splits per row, or -1 for no limit; must match `prog`.
 * @param stream CUDA stream used to execute the operation.
 * @param mr Device memory resource used to allocate the result.
 * @return A table with one strings column per resulting field position.
 * @throw cudf::logic_error If the operation or split limit differs from `prog`.
 */
std::unique_ptr<table> split_re(
  strings_column_view const& input,
  regex_jit_program const& prog,
  size_type maxsplit        = -1,
  cuda::stream_ref stream   = cudf::get_default_stream(),
  cudf::memory_resources mr = cudf::get_current_device_resource_ref());

/**
 * @brief Splits strings from the end and returns fields as table columns.
 *
 * @param input Strings to split.
 * @param prog Compiled JIT program specialized for splitting strings from the end into table
 * columns.
 * @param maxsplit Maximum number of splits per row, or -1 for no limit; must match `prog`.
 * @param stream CUDA stream used to execute the operation.
 * @param mr Device memory resource used to allocate the result.
 * @return A table with one strings column per resulting field position.
 * @throw cudf::logic_error If the operation or split limit differs from `prog`.
 */
std::unique_ptr<table> rsplit_re(
  strings_column_view const& input,
  regex_jit_program const& prog,
  size_type maxsplit        = -1,
  cuda::stream_ref stream   = cudf::get_default_stream(),
  cudf::memory_resources mr = cudf::get_current_device_resource_ref());

/**
 * @brief Splits strings from the beginning and returns each row's fields in a list.
 *
 * @param input Strings to split.
 * @param prog Compiled JIT program specialized for splitting strings from the beginning into lists
 * of fields.
 * @param maxsplit Maximum number of splits per row, or -1 for no limit; must match `prog`.
 * @param stream CUDA stream used to execute the operation.
 * @param mr Device memory resource used to allocate the result.
 * @return A lists column containing each row's split fields.
 * @throw cudf::logic_error If the operation or split limit differs from `prog`.
 */
std::unique_ptr<column> split_record_re(
  strings_column_view const& input,
  regex_jit_program const& prog,
  size_type maxsplit        = -1,
  cuda::stream_ref stream   = cudf::get_default_stream(),
  cudf::memory_resources mr = cudf::get_current_device_resource_ref());

/**
 * @brief Splits strings from the end and returns each row's fields in a list.
 *
 * @param input Strings to split.
 * @param prog Compiled JIT program specialized for splitting strings from the end into lists of
 * fields.
 * @param maxsplit Maximum number of splits per row, or -1 for no limit; must match `prog`.
 * @param stream CUDA stream used to execute the operation.
 * @param mr Device memory resource used to allocate the result.
 * @return A lists column containing each row's split fields.
 * @throw cudf::logic_error If the operation or split limit differs from `prog`.
 */
std::unique_ptr<column> rsplit_record_re(
  strings_column_view const& input,
  regex_jit_program const& prog,
  size_type maxsplit        = -1,
  cuda::stream_ref stream   = cudf::get_default_stream(),
  cudf::memory_resources mr = cudf::get_current_device_resource_ref());

}  // namespace experimental
}  // namespace CUDF_EXPORT cudf
