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

namespace cudf {
namespace strings {

std::unique_ptr<regex_program> regex_program::create(std::string_view pattern,
                                                     regex_flags flags,
                                                     capture_groups capture)
{
  return create(pattern, regex_backend::INTERPRETER, flags, capture);
}

std::unique_ptr<regex_program> regex_program::create(std::string_view pattern,
                                                     regex_backend backend,
                                                     regex_flags flags,
                                                     capture_groups capture)
{
  auto p = new regex_program(pattern, flags, capture, backend);
  return std::unique_ptr<regex_program>(p);
}

regex_program::~regex_program()                                         = default;
regex_program::regex_program(regex_program&& other) noexcept            = default;
regex_program& regex_program::operator=(regex_program&& other) noexcept = default;

regex_program::regex_program(std::string_view pattern,
                             regex_flags flags,
                             capture_groups capture,
                             regex_backend backend)
  : _pattern(pattern), _flags(flags), _capture(capture), _impl([&] {
      CUDF_EXPECTS(
        backend == regex_backend::INTERPRETER || backend == regex_backend::EXPERIMENTAL_JIT,
        "Unknown regex backend");
      if (backend == regex_backend::EXPERIMENTAL_JIT) {
        return std::make_unique<regex_program_impl>(
          detail::regex_jit::inspect_pattern(pattern, flags, capture));
      }
      return std::make_unique<regex_program_impl>(
        detail::reprog::create_from(pattern, flags, capture));
    }())
{
  auto const* env = std::getenv("LIBCUDF_DISABLE_GLUSHKOV");
  if (_impl->prog && env == nullptr) {
    _impl->glushkov_prog = detail::build_glushkov_program(*_impl->prog);
  }
}

regex_backend regex_program::backend() const { return _impl->backend; }

detail::regex_jit::execution_handle regex_device_builder::jit_program(
  regex_program const& p,
  detail::regex_jit::operation kind,
  detail::regex_jit::execution_options options)
{
  CUDF_EXPECTS(p.backend() == regex_backend::EXPERIMENTAL_JIT,
               "JIT execution is disabled for this program");
  return detail::regex_jit::get_spec(p._pattern, kind, options, p._flags, p._capture);
}

std::string regex_program::pattern() const { return _pattern; }

regex_flags regex_program::flags() const { return _flags; }

capture_groups regex_program::capture() const { return _capture; }

int32_t regex_program::instructions_count() const { return _impl->info.instructions_count; }

int32_t regex_program::groups_count() const { return _impl->info.groups_count; }

std::size_t regex_program::compute_working_memory_size(int32_t num_strings) const
{
  if (backend() == regex_backend::EXPERIMENTAL_JIT || _impl->glushkov_prog.get() != nullptr) {
    return 0;
  }
  return detail::reprog_device::compute_working_memory_size(num_strings, instructions_count());
}

std::pair<literal_fast_path, std::string> regex_program::get_literal_fast_path() const
{
  if (!_impl->prog) { return {literal_fast_path::NONE, {}}; }
  return _impl->prog->check_for_literal_fast_path();
}

}  // namespace strings
}  // namespace cudf
