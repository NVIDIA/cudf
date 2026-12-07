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

#include <strings/experimental/regex_jit/execution.hpp>

#include <memory>
#include <optional>

namespace cudf {
namespace strings {

/**
 * @brief Implementation object for regex_program
 *
 * Holds the selected backend's metadata and, for the interpreter, its compiled program.
 */
struct regex_program::regex_program_impl {
  regex_backend backend{regex_backend::INTERPRETER};
  std::optional<detail::reprog> prog;
  detail::regex_jit::pattern_info info;
  std::unique_ptr<detail::gkprog> glushkov_prog;

  regex_program_impl(detail::reprog p)
    : prog(std::move(p)), info{prog->insts_count(), prog->groups_count()}
  {
  }
  regex_program_impl(detail::regex_jit::pattern_info metadata)
    : backend(regex_backend::EXPERIMENTAL_JIT), info(metadata)
  {
  }

  // TODO: There will be other options added here in the future to handle issues
  // 10852 and possibly others like 11979
};

struct regex_device_builder {
  static detail::regex_jit::execution_handle jit_program(
    regex_program const& p,
    detail::regex_jit::operation kind,
    detail::regex_jit::execution_options options = {});

  static bool glushkov_fast_path_supported(regex_program const& p)
  {
    return p._impl->glushkov_prog.get() != nullptr;
  }

  static auto create_prog_device(regex_program const& p, cuda::stream_ref stream)
  {
    CUDF_EXPECTS(p._impl->prog.has_value(), "Interpreter execution is disabled for this program");
    return detail::reprog_device::create(*p._impl->prog, stream);
  }

  static auto create_gkprog_device(regex_program const& p, cuda::stream_ref stream)
  {
    CUDF_EXPECTS(glushkov_fast_path_supported(p), "fast-path not supported");
    return detail::gkprog_device::create(*p._impl->glushkov_prog, stream);
  }
};

}  // namespace strings
}  // namespace cudf
