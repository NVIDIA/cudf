/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once
#include <cudf/udf.hpp>
#include <cudf/utilities/export.hpp>

#include <cuda/stream>

#include <rtcx/rtcx.hpp>

namespace CUDF_EXPORT cudf {

struct [[nodiscard]] jit_bundle_t {
 private:
  std::string install_dir_;
  rtcx::cache_t* cache_;

  void ensure_installed() const;

 public:
  jit_bundle_t(std::string install_dir, rtcx::cache_t& cache);

  [[nodiscard]] std::string get_hash() const;

  [[nodiscard]] std::string get_directory() const;

  [[nodiscard]] std::vector<std::string> get_include_directories() const;
};

/**
 * @brief Non-owning kernel reference with stream-aware launch helpers.
 *
 * The kernel's owning library must remain alive while using this reference.
 */
struct [[nodiscard]] kernel_ref {
 private:
  rtcx::kernel_ref _kernel;

 public:
  explicit kernel_ref(rtcx::kernel_ref kernel) : _kernel(kernel) {}

  rtcx::kernel_occupancy_config max_occupancy_config(size_t dynamic_shared_memory_bytes,
                                                     int32_t block_size_limit) const
  {
    return _kernel.max_occupancy_config(dynamic_shared_memory_bytes, block_size_limit);
  }

  [[nodiscard]] size_t available_dynamic_shared_memory(uint32_t threads_per_block,
                                                       uint32_t blocks_per_sm) const;

  [[nodiscard]] uint32_t active_blocks_per_sm(uint32_t threads_per_block,
                                             size_t dynamic_shared_memory_bytes) const;

  [[nodiscard]] bool can_launch(uint32_t threads_per_block,
                                 size_t dynamic_shared_memory_bytes) const;

  void launch(rtcx::cuda_dim3 grid_dim,
              rtcx::cuda_dim3 block_dim,
              uint32_t shared_mem_bytes,
              cuda::stream_ref stream,
              void** kernel_params) const;

  template <typename... Args>
  void launch_with(rtcx::cuda_dim3 grid_dim,
                   rtcx::cuda_dim3 block_dim,
                   uint32_t shared_mem_bytes,
                   cuda::stream_ref stream,
                   Args&&... args) const
    requires(sizeof...(Args) > 0)
  {
    void const* params[] = {&args...};  // NOLINT(modernize-avoid-c-arrays)
    launch(grid_dim, block_dim, shared_mem_bytes, stream, const_cast<void**>(params));
  }
};

/**
 * @brief Kernel reference that retains shared ownership of its library.
 */
struct [[nodiscard]] kernel : kernel_ref {
 private:
  rtcx::library _library;

 public:
  kernel(rtcx::library lib, rtcx::kernel_ref kernel) : kernel_ref(kernel), _library(std::move(lib))
  {
  }

  kernel_ref get() const { return *this; }
};

/**
 * @brief Gets a cached LTO fragment compiled from caller-provided CUDA source.
 *
 * Filesystem headers and their dependencies must remain unchanged while caches may be reused.
 *
 * @param name Translation-unit name used for compilation and logging
 * @param source_code Null-terminated CUDA source
 * @param header_include_names Names of additional in-memory headers
 * @param headers Matching null-terminated header contents
 * @param include_paths Filesystem header directories, searched before bundled directories
 * @param use_pch Enable automatic precompiled headers on supported NVRTC versions
 */
rtcx::blob get_user_fragment(char const* name,
                             char const* source_code,
                             std::span<char const* const> header_include_names,
                             std::span<char const* const> headers,
                             std::span<char const* const> include_paths,
                             bool use_pch);

/**
 * @brief Gets a cached kernel LTO fragment from an embedded CUDA source file
 * @param name Debug name for the kernel fragment (used for caching and logging)
 * @param source_file_id Identifier for the embedded source file (used to locate the source and for
 * caching)
 * @param header_include_names Names of any additional embedded header files to include during
 * compilation
 * @param headers Contents of any additional embedded header files to include during compilation
 * @param kernel_instance String identifier for the specific kernel instance being requested (used
 * for caching)
 * @param use_minimal Whether to use NVRTC's minimal prelude when supported
 */
rtcx::blob get_kernel_fragment(std::string const& name,
                               std::string const& source_file_id,
                               std::span<char const* const> header_include_names,
                               std::span<char const* const> headers,
                               std::string const& kernel_instance,
                               bool use_minimal = true);

/// @brief Describes a kernel-facing callback and the UDF it forwards to.
struct udf_adapter {
  std::string_view symbol;                  ///< Original UDF symbol.
  std::string_view target_symbol;           ///< Kernel callback symbol.
  std::span<std::string const> parameters;  ///< Callback parameter types.
};

/// @brief Compiles callback adapters together, or returns null if none are needed.
rtcx::blob get_udf_adapter(std::span<udf_adapter const> callbacks);

/// @brief Gets a forwarding adapter for the requested callback symbol.
rtcx::blob get_udf_adapter(std::string_view symbol,
                           std::string_view target_symbol,
                           std::span<std::string const> parameters);

/**
 * @brief Gets a kernel by linking together embedded binary fragments
 *
 * The linked module must export the `__cudf_kernel` entry point.
 *
 * @param name Debug name for the kernel (used for caching and logging)
 * @param file_fragments Paths of the fragments to link together to form the kernel
 * @param memory_fragments Memory fragments to link
 */
kernel get_lto_linked_kernel(std::string const& name,
                             std::span<rtcx::file_fragment const> file_fragments,
                             std::span<rtcx::memory_fragment const> memory_fragments);

}  // namespace CUDF_EXPORT cudf
