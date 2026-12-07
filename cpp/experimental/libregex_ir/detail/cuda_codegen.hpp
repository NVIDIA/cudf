/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file cuda_codegen.hpp
 * @brief Private interface for emitting CUDA source from regex instruction graphs.
 *
 * Connects the compiler pipeline to CUDA generation and its compiled-program
 * metadata without exposing emitter implementation details.
 */

#pragma once

#include <libregex_ir/detail/detail.hpp>

namespace regex_ir {

namespace detail {

/** @brief Budget for generated arrays sharing CUDA's 64 KiB constant memory. */
class constant_memory_budget {
 public:
  // The matcher leaves 4 KiB for the embedding wrapper and padding.
  static constexpr std::size_t wrapper_capacity = 3 * 1024;
  explicit constant_memory_budget(std::size_t capacity = 60 * 1024) : remaining_{capacity} {}

  bool reserve(std::size_t bytes)
  {
    // Account for padding between arrays, including those in separate namespaces.
    constexpr std::size_t alignment = 16;
    auto const aligned              = (bytes + alignment - 1) / alignment * alignment;
    if (aligned > remaining_) { return false; }
    remaining_ -= aligned;
    return true;
  }

 private:
  std::size_t remaining_;
};

}  // namespace detail

/** @brief Emit CUDA C++ source from an operation-specialized instruction IR. */
compile_result generate_cuda_source(instruction_ir const& ir, cuda_codegen_options const& options);

}  // namespace regex_ir
