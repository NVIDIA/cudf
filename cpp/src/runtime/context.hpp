/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cudf/context.hpp>
#include <cudf/utilities/export.hpp>

#include <cstddef>
#include <memory>
#include <optional>

namespace rtcx {
struct cache_t;
}  // namespace rtcx

namespace cudf {

namespace jit {
class program_cache;
}

struct jit_bundle_t;

/// Default NVRTC PCH heap size in bytes (512 MiB).
inline constexpr std::size_t default_jit_pch_heap_size = std::size_t{512} * 1024 * 1024;

struct [[nodiscard]] context_config {
  bool dump_codegen          : 1      = false;
  bool use_jit               : 1      = false;
  bool preload_jit_cache     : 1      = false;
  bool disable_jit_cache     : 1      = false;
  bool clear_jit_cache       : 1      = false;
  bool disable_cuda_cache    : 1      = false;
  bool jit_verbose           : 1      = false;
  bool dump_jit_trace        : 1      = false;
  bool dump_jit_time_profile : 1      = false;
  std::size_t jit_pch_heap_size       = default_jit_pch_heap_size;
  std::string rtcx_cache_dir          = {};
  std::string jit_bundle_dir          = {};
  std::string jit_tmp_dir             = {};
  uint32_t kernel_cache_limit_process = 0;
};

/// @brief The context object contains global state internal to CUDF.
/// It helps to ensure structured and well-defined construction and destruction of global
/// objects/state across translation units.
class context {
 public:
  struct device_properties {
    int32_t driver_version                        = 0;
    int32_t runtime_version                       = 0;
    int32_t compute_capability                    = 0;
    std::size_t max_shared_memory_per_block       = 0;
    std::size_t max_shared_memory_per_block_optin = 0;
  };

 private:
  context_config _config;
  std::unique_ptr<rtcx::cache_t> _rtcx_cache;
  std::unique_ptr<jit_bundle_t> _jit_bundle;
  device_properties _device_properties;
  std::optional<int32_t> _nvrtc_version;
  std::optional<int32_t> _nvjitlink_version;

 private:
  void preload_nvcomp();

  void initialize_jit();

  void initialize_components(detail::init_flags flags);

 public:
  context(context_config cfg = {}, detail::init_flags flags = detail::init_flags::DEFAULT);
  context(context const&)            = delete;
  context& operator=(context const&) = delete;
  context(context&&)                 = delete;
  context& operator=(context&&)      = delete;
  ~context();

  rtcx::cache_t& rtcx_cache();

  jit_bundle_t& jit_bundle();

  [[nodiscard]] bool dump_codegen() const;

  [[nodiscard]] bool use_jit() const;

  [[nodiscard]] context_config const& config() const;

  [[nodiscard]] device_properties const& get_device_properties() const;

  [[nodiscard]] std::optional<int32_t> nvrtc_version() const;

  [[nodiscard]] std::optional<int32_t> nvjitlink_version() const;
};

/// @brief Get the cuDF global context
context& get_context(detail::init_flags flags = detail::init_flags::DEFAULT);

}  // namespace cudf
