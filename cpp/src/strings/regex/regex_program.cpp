/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "glushkov_regcomp.hpp"
#include "regex_program_impl.hpp"

#include <cudf/strings/regex/flags.hpp>
#include <cudf/strings/regex/regex_program.hpp>

#include <cstdlib>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace cudf {
namespace strings {
namespace {

/**
 * @brief Returns the alternatives of a pattern made only of literals separated by `|`
 *
 * @return The literals in pattern order, or an empty vector if the pattern has fewer than two
 *         alternatives, an empty alternative, or any regex metacharacter
 */
std::vector<std::string> literal_alternatives(std::string_view pattern, regex_flags flags)
{
  if (is_ignorecase(flags)) { return {}; }
  constexpr std::string_view metacharacters = "\\^$.?*+()[]{}";
  std::vector<std::string> literals;
  std::size_t begin = 0;
  while (true) {
    auto const end     = pattern.find('|', begin);
    auto const literal = pattern.substr(begin, end == std::string_view::npos ? end : end - begin);
    if (literal.empty() || literal.find_first_of(metacharacters) != std::string_view::npos) {
      return {};
    }
    literals.emplace_back(literal);
    if (end == std::string_view::npos) { break; }
    begin = end + 1;
  }
  if (literals.size() < 2) { return {}; }
  return literals;
}

}  // namespace

std::unique_ptr<regex_program> regex_program::create(std::string_view pattern,
                                                     regex_flags flags,
                                                     capture_groups capture)
{
  auto p = new regex_program(pattern, flags, capture);
  return std::unique_ptr<regex_program>(p);
}

regex_program::~regex_program()                                         = default;
regex_program::regex_program(regex_program&& other) noexcept            = default;
regex_program& regex_program::operator=(regex_program&& other) noexcept = default;

regex_program::regex_program(std::string_view pattern, regex_flags flags, capture_groups capture)
  : _pattern(pattern),
    _flags(flags),
    _impl(
      std::make_unique<regex_program_impl>(detail::reprog::create_from(pattern, flags, capture)))
{
  auto const* env = std::getenv("LIBCUDF_DISABLE_GLUSHKOV");
  if (env == nullptr) { _impl->glushkov_prog = detail::build_glushkov_program(_impl->prog); }
  if (!_impl->glushkov_prog) { _impl->literals = literal_alternatives(pattern, flags); }
}

std::string regex_program::pattern() const { return _pattern; }

regex_flags regex_program::flags() const { return _flags; }

capture_groups regex_program::capture() const { return _capture; }

int32_t regex_program::instructions_count() const { return _impl->prog.insts_count(); }

int32_t regex_program::groups_count() const { return _impl->prog.groups_count(); }

std::size_t regex_program::compute_working_memory_size(int32_t num_strings) const
{
  if (_impl->glushkov_prog.get() != nullptr) { return 0; }
  return detail::reprog_device::compute_working_memory_size(num_strings, instructions_count());
}

std::pair<literal_fast_path, std::string> regex_program::get_literal_fast_path() const
{
  return _impl->prog.check_for_literal_fast_path();
}

}  // namespace strings
}  // namespace cudf
