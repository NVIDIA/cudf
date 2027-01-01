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

  /**
   * @brief Calls @p fn with the Glushkov device program for @p p
   *
   * The program is passed as a gkprog_anchored_device if the pattern has a `^` or `$` and as a
   * gkprog_device otherwise, so @p fn is instantiated for both.
   *
   * @return The result of @p fn
   */
  template <typename Fn>
  static auto visit_gkprog_device(regex_program const& p,
                                  cuda::stream_ref stream,
                                  cudf::memory_resources mr,
                                  Fn&& fn)
  {
    auto d_prog = create_gkprog_device(p, stream, mr);
    if (d_prog->has_anchors()) {
      auto d_anchored = detail::gkprog_anchored_device{*d_prog};
      return fn(d_anchored);
    }
    return fn(*d_prog);
  }
};

}  // namespace strings
}  // namespace cudf
