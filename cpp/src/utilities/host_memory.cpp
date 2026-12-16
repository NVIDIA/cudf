/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf/detail/utilities/cuda.hpp>
#include <cudf/detail/utilities/getenv_or.hpp>
#include <cudf/logger.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/export.hpp>
#include <cudf/utilities/pinned_memory.hpp>

#include <rmm/cuda_device.hpp>
#include <rmm/detail/aligned.hpp>
#include <rmm/mr/pinned_host_memory_resource.hpp>
#include <rmm/mr/pool_memory_resource.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda/stream>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <shared_mutex>
#include <unordered_set>

namespace cudf {

namespace {

// Inlined from RMM internals after public MR definitions moved to source files:
// https://github.com/rapidsai/rmm/pull/2416
void* aligned_host_allocate(std::size_t bytes, std::size_t alignment)
{
  assert(rmm::is_supported_alignment(alignment));

  // allocate memory for bytes, plus potential alignment correction,
  // plus store of the correction offset
  std::size_t padded_allocation_size{bytes + alignment + sizeof(std::ptrdiff_t)};
  char* const original = static_cast<char*>(::operator new(padded_allocation_size));

  // account for storage of offset immediately prior to the aligned pointer
  // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-pointer-arithmetic)
  void* aligned{original + sizeof(std::ptrdiff_t)};

  // std::align modifies `aligned` to point to the first aligned location
  std::align(alignment, bytes, aligned, padded_allocation_size);

  // Compute the offset between the original and aligned pointers
  std::ptrdiff_t const offset = static_cast<char*>(aligned) - original;

  // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-pointer-arithmetic)
  *(static_cast<std::ptrdiff_t*>(aligned) - 1) = offset;

  return aligned;
}

void aligned_host_deallocate(void* ptr,
                             [[maybe_unused]] std::size_t bytes,
                             [[maybe_unused]] std::size_t alignment) noexcept
{
  assert(rmm::is_supported_alignment(alignment));

  if (ptr != nullptr) {
    // Get offset from the location immediately prior to the aligned pointer
    // NOLINTNEXTLINE
    std::ptrdiff_t const offset = *(reinterpret_cast<std::ptrdiff_t*>(ptr) - 1);

    // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-pointer-arithmetic)
    void* const original = static_cast<char*>(ptr) - offset;

    ::operator delete(original);
  }
}

class pinned_pool_with_fallback_memory_resource {
  using upstream_mr    = rmm::mr::pinned_host_memory_resource;
  using host_pooled_mr = rmm::mr::pool_memory_resource;

  struct fallback_state {
    mutable std::shared_mutex mutex;
    std::unordered_set<void*> allocations;
  };

 private:
  upstream_mr upstream_mr_{};
  size_t initial_pool_size_{0};
  size_t max_pool_size_{0};
  // Raw pointer to avoid a segfault when the pool is destroyed on exit
  host_pooled_mr* pool_{nullptr};

  // Wrapped in shared_ptr so the outer class is copyable (required by any_resource)
  std::shared_ptr<fallback_state> fallback_{std::make_shared<fallback_state>()};

  struct allocation {
    void* ptr;
    bool from_pool;
  };

  allocation allocate_impl(cuda::stream_ref stream, std::size_t bytes, std::size_t alignment)
  {
    if (max_pool_size_ == 0) { return {upstream_mr_.allocate(stream, bytes, alignment), false}; }

    try {
      return {pool_->allocate(stream, bytes, alignment), true};
    } catch (std::bad_alloc const&) {
      CUDF_LOG_INFO("Pinned pool exhausted, falling back to new pinned allocation for %zu bytes",
                    bytes);
      // fall back to upstream
      auto* const ptr = upstream_mr_.allocate(stream, bytes, alignment);

      if (ptr != nullptr) {
        try {
          std::unique_lock lock(fallback_->mutex);
          fallback_->allocations.insert(ptr);
        } catch (...) {
          upstream_mr_.deallocate(stream, ptr, bytes, alignment);
          throw;
        }
      }

      return {ptr, false};
    }
  }

  // Returns true when a non-empty allocation was returned to the stream-ordered pool.
  bool deallocate_impl(cuda::stream_ref stream,
                       void* ptr,
                       std::size_t bytes,
                       std::size_t alignment) noexcept
  {
    if (max_pool_size_ == 0) {
      upstream_mr_.deallocate(stream, ptr, bytes, alignment);
      return false;
    }

    if (ptr == nullptr || bytes == 0) { return false; }

    bool is_fallback{false};
    {
      std::shared_lock lock(fallback_->mutex);
      is_fallback = fallback_->allocations.find(ptr) != fallback_->allocations.end();
    }

    if (is_fallback) {
      {
        std::unique_lock lock(fallback_->mutex);
        fallback_->allocations.erase(ptr);
      }
      upstream_mr_.deallocate(stream, ptr, bytes, alignment);
      return false;
    }

    pool_->deallocate(stream, ptr, bytes, alignment);
    return true;
  }

 public:
  pinned_pool_with_fallback_memory_resource(size_t initial_size, size_t max_size)
    :  // rmm requires the pool size to be a multiple of 256 bytes
      initial_pool_size_{rmm::align_up(initial_size, rmm::CUDA_ALLOCATION_ALIGNMENT)},
      max_pool_size_{rmm::align_up(max_size, rmm::CUDA_ALLOCATION_ALIGNMENT)},
      pool_{new host_pooled_mr(upstream_mr_, initial_pool_size_, max_pool_size_)}
  {
    CUDF_LOG_INFO(
      "Pinned pool initial size = %zu, max size = %zu", initial_pool_size_, max_pool_size_);
  }

  // clang-tidy will complain about this function because it is completely
  // unused at runtime and only exist for tag introspection by CCCL, so we
  // ignore linting. This masks a real issue if we ever want to compile with
  // clang, though, which is that the function will actually be compiled out by
  // clang. If cudf were ever to try to support clang as a compile we would
  // need to force the compiler to emit this symbol. The same goes for the
  // other get_property definitions in this file.
  friend void get_property(pinned_pool_with_fallback_memory_resource const&,  // NOLINT
                           cuda::mr::device_accessible) noexcept
  {
  }

  friend void get_property(pinned_pool_with_fallback_memory_resource const&,  // NOLINT
                           cuda::mr::host_accessible) noexcept
  {
  }

  void* allocate_sync(std::size_t bytes, std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT)
  {
    auto const stream           = cudf::get_default_stream();
    auto const [ptr, from_pool] = allocate_impl(stream, bytes, alignment);
    // Only stream-ordered pool blocks can carry dependencies from their previous use.
    // The upstream pinned resource returns fresh, immediately usable host memory.
    if (from_pool && ptr != nullptr) {
      try {
        cudf::detail::sync_stream(stream);
      } catch (...) {
        deallocate(stream, ptr, bytes, alignment);
        throw;
      }
    }
    return ptr;
  }

  void deallocate_sync(void* ptr,
                       std::size_t bytes,
                       std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT) noexcept
  {
    auto const stream = cudf::get_default_stream();
    if (deallocate_impl(stream, ptr, bytes, alignment)) {
      // Cannot throw from a noexcept deallocator; wait for stream-ordered pool release to finish.
      auto const err = cudaStreamSynchronize(stream.get());
      if (err != cudaSuccess) {
        try {
          CUDF_LOG_ERROR("cudaStreamSynchronize failed in deallocate_sync: %s (%s)",
                         cudaGetErrorName(err),
                         cudaGetErrorString(err));
        } catch (...) {
        }
      }
    }
  }

  void* allocate(cuda::stream_ref stream,
                 std::size_t bytes,
                 std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT)
  {
    return allocate_impl(stream, bytes, alignment).ptr;
  }

  void deallocate(cuda::stream_ref stream,
                  void* ptr,
                  std::size_t bytes,
                  std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT) noexcept
  {
    deallocate_impl(stream, ptr, bytes, alignment);
  }

  bool operator==(pinned_pool_with_fallback_memory_resource const& other) const noexcept
  {
    return pool_ == other.pool_;
  }

  bool operator!=(pinned_pool_with_fallback_memory_resource const& other) const noexcept
  {
    return !(*this == other);
  }
};

static_assert(cuda::mr::resource_with<pinned_pool_with_fallback_memory_resource,
                                      cuda::mr::device_accessible,
                                      cuda::mr::host_accessible>,
              "Pinned pool mr must be accessible from both host and device");

CUDF_EXPORT rmm::host_device_async_resource_ref& make_default_pinned_mr(
  std::optional<size_t> config_size)
{
  static pinned_pool_with_fallback_memory_resource mr = [config_size]() {
    auto const initial_size = [&config_size]() -> size_t {
      if (auto const env_val = getenv("LIBCUDF_PINNED_POOL_SIZE"); env_val != nullptr) {
        return std::atol(env_val);
      }

      if (config_size.has_value()) { return *config_size; }

      auto const total = rmm::available_device_memory().second;
      // 0.5% of the total device memory, capped at 64MB
      return std::min(total / 200, size_t{64} * 1024 * 1024);
    }();

    auto const max_size = [&initial_size]() -> size_t {
      if (auto const env_val = getenv("LIBCUDF_PINNED_POOL_MAX_SIZE"); env_val != nullptr) {
        return std::atol(env_val);
      }
      return initial_size * 16;
    }();

    return pinned_pool_with_fallback_memory_resource{initial_size, max_size};
  }();

  static rmm::host_device_async_resource_ref mr_ref{mr};
  return mr_ref;
}

CUDF_EXPORT std::mutex& host_mr_mutex()
{
  static std::mutex map_lock;
  return map_lock;
}

// Must be called with the host_mr_mutex mutex held
CUDF_EXPORT rmm::host_device_async_resource_ref& make_host_mr(
  std::optional<pinned_mr_options> const& opts, bool* did_configure = nullptr)
{
  static rmm::host_device_async_resource_ref* mr_ref = nullptr;
  bool configured                                    = false;
  if (mr_ref == nullptr) {
    configured = true;
    mr_ref     = &make_default_pinned_mr(opts ? opts->pool_size : std::nullopt);
  }

  // If the user passed an out param to detect whether this call configured a resource
  // set the result
  if (did_configure != nullptr) { *did_configure = configured; }

  return *mr_ref;
}

// Must be called with the host_mr_mutex mutex held
CUDF_EXPORT rmm::host_device_async_resource_ref& host_mr()
{
  static rmm::host_device_async_resource_ref mr_ref = make_host_mr(std::nullopt);
  return mr_ref;
}

class new_delete_memory_resource {
 public:
  void* allocate_sync(std::size_t bytes, std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT)
  {
    try {
      return aligned_host_allocate(bytes, alignment);
    } catch (std::bad_alloc const& e) {
      CUDF_FAIL("Failed to allocate memory: " + std::string{e.what()}, rmm::out_of_memory);
    }
  }

  void* allocate([[maybe_unused]] cuda::stream_ref stream,
                 std::size_t bytes,
                 std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT)
  {
    return allocate_sync(bytes, alignment);
  }

  void deallocate_sync(void* ptr,
                       std::size_t bytes,
                       std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT) noexcept
  {
    aligned_host_deallocate(ptr, bytes, alignment);
  }

  void deallocate([[maybe_unused]] cuda::stream_ref stream,
                  void* ptr,
                  std::size_t bytes,
                  std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT) noexcept
  {
    deallocate_sync(ptr, bytes, alignment);
  }

  bool operator==(new_delete_memory_resource const& other) const { return true; }

  bool operator!=(new_delete_memory_resource const& other) const { return !operator==(other); }

  // NOLINTBEGIN
  friend void get_property(new_delete_memory_resource const&, cuda::mr::host_accessible) noexcept {}
  // NOLINTEND
};

static_assert(cuda::mr::resource_with<new_delete_memory_resource, cuda::mr::host_accessible>,
              "Pageable pool mr must be accessible from the host");

}  // namespace

rmm::host_device_async_resource_ref set_pinned_memory_resource(
  rmm::host_device_async_resource_ref mr)
{
  std::scoped_lock lock{host_mr_mutex()};
  auto last_mr = host_mr();
  host_mr()    = mr;
  return last_mr;
}

rmm::host_device_async_resource_ref get_pinned_memory_resource()
{
  std::scoped_lock lock{host_mr_mutex()};
  return host_mr();
}

bool config_default_pinned_memory_resource(pinned_mr_options const& opts)
{
  std::scoped_lock lock{host_mr_mutex()};
  auto did_configure = false;
  make_host_mr(opts, &did_configure);
  return did_configure;
}

CUDF_EXPORT auto& kernel_pinned_copy_threshold()
{
  // use cudaMemcpyAsync for all pinned copies
  static std::atomic<size_t> threshold =
    cudf::detail::getenv_or("LIBCUDF_KERNEL_PINNED_COPY_THRESHOLD", 0);
  return threshold;
}

void set_kernel_pinned_copy_threshold(size_t threshold)
{
  kernel_pinned_copy_threshold() = threshold;
}

size_t get_kernel_pinned_copy_threshold() { return kernel_pinned_copy_threshold(); }

CUDF_EXPORT auto& allocate_host_as_pinned_threshold()
{
  // use pageable memory for all host allocations
  static std::atomic<size_t> threshold =
    cudf::detail::getenv_or("LIBCUDF_ALLOCATE_HOST_AS_PINNED_THRESHOLD", 0);
  return threshold;
}

void set_allocate_host_as_pinned_threshold(size_t threshold)
{
  allocate_host_as_pinned_threshold() = threshold;
}

size_t get_allocate_host_as_pinned_threshold() { return allocate_host_as_pinned_threshold(); }

namespace detail {

CUDF_EXPORT rmm::host_async_resource_ref get_pageable_memory_resource()
{
  static new_delete_memory_resource mr{};
  static rmm::host_async_resource_ref mr_ref{mr};
  return mr_ref;
}

}  // namespace detail

}  // namespace cudf
