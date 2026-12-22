/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "glushkov.cuh"
#include "glushkov_regcomp.hpp"
#include "regcomp.hpp"
#include "regex.cuh"

#include <cudf/strings/regex/regex_program.hpp>
#include <cudf/utilities/error.hpp>

#include <cuda/stream>

#include <memory>
#include <string>
#include <vector>

namespace cudf {
namespace strings {

/**
 * @brief Implementation object for regex_program
 *
 * It encapsulates internal reprog object used for building its device equivalent.
 */
struct regex_program::regex_program_impl {
  detail::reprog prog;
  std::unique_ptr<detail::gkprog> glushkov_prog;
  /// Alternatives of a pattern made only of literals, such as `timeout|retry|cache`, when the
  /// Glushkov program does not support it (see regex_device_builder::literal_alternatives)
  std::vector<std::string> literals;

  regex_program_impl(detail::reprog const& p) : prog(p) {}
  regex_program_impl(detail::reprog&& p) : prog(std::move(p)) {}

  // TODO: There will be other options added here in the future to handle issues
  // 10852 and possibly others like 11979
};

struct regex_device_builder {
  static bool glushkov_fast_path_supported(regex_program const& p)
  {
    return p._impl->glushkov_prog.get() != nullptr;
  }

  /**
   * @brief Returns the alternatives of a pattern made only of literals separated by `|`
   *
   * This is empty unless the pattern has at least two alternatives, none of them empty or
   * containing a regex metacharacter, without IGNORECASE, and the Glushkov program does not
   * support it (for example, more than 64 characters in total). Matching such a pattern is
   * finding the leftmost position where any alternative matches and, at that position, the
   * first alternative in pattern order that matches.
   */
  static std::vector<std::string> const& literal_alternatives(regex_program const& p)
  {
    return p._impl->literals;
  }

  static auto create_prog_device(regex_program const& p,
                                 cuda::stream_ref stream,
                                 cudf::memory_resources mr)
  {
    return detail::reprog_device::create(p._impl->prog, stream, mr);
  }

  static auto create_gkprog_device(regex_program const& p,
                                   cuda::stream_ref stream,
                                   cudf::memory_resources mr)
  {
    CUDF_EXPECTS(glushkov_fast_path_supported(p), "fast-path not supported");
    return detail::gkprog_device::create(*p._impl->glushkov_prog, stream, mr);
  }
};

}  // namespace strings
}  // namespace cudf
