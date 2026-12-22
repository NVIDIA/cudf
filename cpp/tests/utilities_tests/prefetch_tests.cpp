/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf_test/cudf_gtest.hpp>

#include <cudf/detail/utilities/prefetch_cache.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/prefetch.hpp>

#include <rmm/cuda_device.hpp>

#include <cuda_runtime_api.h>

#include <chrono>
#include <cstdint>
#include <string>
#include <thread>
#include <vector>

namespace {

struct prefetch_state_guard {
  bool const was_enabled;
  bool const was_debug;

  prefetch_state_guard()
    : was_enabled{cudf::prefetch::detail::enabled().load()},
      was_debug{cudf::prefetch::detail::debug().load()}
  {
  }

  ~prefetch_state_guard()
  {
    if (was_enabled) {
      cudf::prefetch::enable();
    } else {
      cudf::prefetch::disable();
    }
    if (was_debug) {
      cudf::prefetch::enable_debugging();
    } else {
      cudf::prefetch::disable_debugging();
    }
  }
};

struct managed_buffer {
  void* ptr{};
  std::size_t size{};

  explicit managed_buffer(std::size_t bytes) : size{bytes}
  {
    CUDF_CUDA_TRY(cudaMallocManaged(&ptr, bytes));
  }

  ~managed_buffer()
  {
    if (ptr != nullptr) { cudaFree(ptr); }
  }

  managed_buffer(managed_buffer const&)            = delete;
  managed_buffer& operator=(managed_buffer const&) = delete;
  managed_buffer(managed_buffer&& other) noexcept : ptr{other.ptr}, size{other.size}
  {
    other.ptr = nullptr;
  }
  managed_buffer& operator=(managed_buffer&&) = delete;
};

}  // namespace

TEST(PrefetchCacheTest, KeyMatchingAndTtlExpiry)
{
  using cudf::prefetch::detail::prefetch_cache;
  using cudf::prefetch::detail::prefetch_key;

  prefetch_cache cache;
  auto const t0 = prefetch_cache::time_point{};
  auto const k1 = prefetch_key{reinterpret_cast<void const*>(0x1000), 64, nullptr, 0};

  EXPECT_FALSE(cache.contains(k1, t0));
  cache.insert(k1, t0);

  // Hit strictly before 20 ms TTL
  EXPECT_TRUE(cache.contains(k1, t0));
  EXPECT_TRUE(cache.contains(k1, t0 + std::chrono::milliseconds{19}));
  EXPECT_TRUE(cache.contains(k1, t0 + prefetch_cache::ttl - std::chrono::nanoseconds{1}));

  // Exact key fields must all match
  EXPECT_FALSE(
    cache.contains(prefetch_key{reinterpret_cast<void const*>(0x2000), 64, nullptr, 0}, t0));
  EXPECT_FALSE(
    cache.contains(prefetch_key{reinterpret_cast<void const*>(0x1000), 128, nullptr, 0}, t0));
  EXPECT_FALSE(cache.contains(
    prefetch_key{reinterpret_cast<void const*>(0x1000), 64, reinterpret_cast<cudaStream_t>(1), 0},
    t0));
  EXPECT_FALSE(
    cache.contains(prefetch_key{reinterpret_cast<void const*>(0x1000), 64, nullptr, 1}, t0));

  // Hits do not refresh the timestamp; expiry is strict (< ttl)
  EXPECT_FALSE(cache.contains(k1, t0 + prefetch_cache::ttl));
  EXPECT_FALSE(cache.contains(k1, t0 + prefetch_cache::ttl + std::chrono::milliseconds{1}));

  // Re-inserting an expired key refreshes its timestamp without consuming an extra slot
  auto const t1 = t0 + prefetch_cache::ttl + std::chrono::milliseconds{5};
  cache.insert(k1, t1);
  EXPECT_TRUE(cache.contains(k1, t1 + std::chrono::milliseconds{10}));

  cache.clear();
  EXPECT_FALSE(cache.contains(k1, t1 + std::chrono::milliseconds{10}));
}

TEST(PrefetchCacheTest, FifoEvictionAtSixteenEntries)
{
  using cudf::prefetch::detail::prefetch_cache;
  using cudf::prefetch::detail::prefetch_key;

  prefetch_cache cache;
  auto const t0 = prefetch_cache::time_point{};

  auto make_key = [](std::uintptr_t idx) {
    return prefetch_key{reinterpret_cast<void const*>(0x10000 + idx * 64), 64, nullptr, 0};
  };

  for (std::size_t i = 0; i < prefetch_cache::capacity; ++i) {
    cache.insert(make_key(i), t0);
  }
  for (std::size_t i = 0; i < prefetch_cache::capacity; ++i) {
    EXPECT_TRUE(cache.contains(make_key(i), t0 + std::chrono::milliseconds{1}));
  }

  // Inserting a 17th distinct key evicts entry 0 (oldest FIFO slot)
  cache.insert(make_key(prefetch_cache::capacity), t0 + std::chrono::milliseconds{1});
  EXPECT_FALSE(cache.contains(make_key(0), t0 + std::chrono::milliseconds{1}));
  EXPECT_TRUE(cache.contains(make_key(1), t0 + std::chrono::milliseconds{1}));
  EXPECT_TRUE(
    cache.contains(make_key(prefetch_cache::capacity), t0 + std::chrono::milliseconds{1}));

  // Re-inserting the current oldest slot (entry 1) refreshes it and does not lose it on next insert
  cache.insert(make_key(1), t0 + std::chrono::milliseconds{2});
  cache.insert(make_key(prefetch_cache::capacity + 1), t0 + std::chrono::milliseconds{2});
  EXPECT_TRUE(cache.contains(make_key(1), t0 + std::chrono::milliseconds{3}));
  EXPECT_FALSE(cache.contains(make_key(2), t0 + std::chrono::milliseconds{3}));
}

TEST(PrefetchTest, SuppressesRecentDuplicatesAndRespectsInvalidation)
{
  prefetch_state_guard guard;
  cudf::prefetch::enable();
  cudf::prefetch::enable_debugging();

  constexpr std::size_t bytes = 4096;
  managed_buffer buf{bytes};
  auto const stream = cudf::get_default_stream();
  auto const dev    = rmm::get_current_cuda_device();

  // First prefetch forwards to CUDA
  testing::internal::CaptureStderr();
  EXPECT_EQ(cudf::prefetch::detail::prefetch_noexcept(buf.ptr, buf.size, stream, dev), cudaSuccess);
  auto const first_log = testing::internal::GetCapturedStderr();
  EXPECT_NE(first_log.find("Prefetching "), std::string::npos);

  // Immediate repeat is suppressed by the thread-local cache
  testing::internal::CaptureStderr();
  EXPECT_EQ(cudf::prefetch::detail::prefetch_noexcept(buf.ptr, buf.size, stream, dev), cudaSuccess);
  auto const second_log = testing::internal::GetCapturedStderr();
  EXPECT_NE(second_log.find("Skipping recently prefetched "), std::string::npos);

  // Separate thread has its own thread-local cache and forwards its first prefetch
  std::string thread_log;
  std::thread worker([&] {
    testing::internal::CaptureStderr();
    EXPECT_EQ(cudf::prefetch::detail::prefetch_noexcept(buf.ptr, buf.size, stream, dev),
              cudaSuccess);
    thread_log = testing::internal::GetCapturedStderr();
  });
  worker.join();
  EXPECT_NE(thread_log.find("Prefetching "), std::string::npos);

  // Host-side prefetch clears cached device residency
  testing::internal::CaptureStderr();
  (void)cudf::prefetch::detail::prefetch_noexcept(
    buf.ptr, buf.size, stream, rmm::cuda_device_id{cudaCpuDeviceId});
  (void)testing::internal::GetCapturedStderr();

  testing::internal::CaptureStderr();
  EXPECT_EQ(cudf::prefetch::detail::prefetch_noexcept(buf.ptr, buf.size, stream, dev), cudaSuccess);
  auto const after_host_log = testing::internal::GetCapturedStderr();
  EXPECT_NE(after_host_log.find("Prefetching "), std::string::npos);

  // Disabling and re-enabling invalidates the cache
  cudf::prefetch::disable();
  cudf::prefetch::enable();
  testing::internal::CaptureStderr();
  EXPECT_EQ(cudf::prefetch::detail::prefetch_noexcept(buf.ptr, buf.size, stream, dev), cudaSuccess);
  auto const after_toggle_log = testing::internal::GetCapturedStderr();
  EXPECT_NE(after_toggle_log.find("Prefetching "), std::string::npos);

  // Waiting past the 20 ms TTL forwards again
  std::this_thread::sleep_for(std::chrono::milliseconds{25});
  testing::internal::CaptureStderr();
  EXPECT_EQ(cudf::prefetch::detail::prefetch_noexcept(buf.ptr, buf.size, stream, dev), cudaSuccess);
  auto const after_ttl_log = testing::internal::GetCapturedStderr();
  EXPECT_NE(after_ttl_log.find("Prefetching "), std::string::npos);

  // 16 distinct buffers evict `buf` from the FIFO
  std::vector<managed_buffer> others;
  others.reserve(cudf::prefetch::detail::prefetch_cache::capacity);
  testing::internal::CaptureStderr();
  for (std::size_t i = 0; i < cudf::prefetch::detail::prefetch_cache::capacity; ++i) {
    others.emplace_back(bytes);
    EXPECT_EQ(
      cudf::prefetch::detail::prefetch_noexcept(others.back().ptr, others.back().size, stream, dev),
      cudaSuccess);
  }
  (void)testing::internal::GetCapturedStderr();

  testing::internal::CaptureStderr();
  EXPECT_EQ(cudf::prefetch::detail::prefetch_noexcept(buf.ptr, buf.size, stream, dev), cudaSuccess);
  auto const after_evict_log = testing::internal::GetCapturedStderr();
  EXPECT_NE(after_evict_log.find("Prefetching "), std::string::npos);

  // Unmanaged device memory error (on non-HMM discrete GPUs) is not cached and does not clear `buf`
  void* dev_ptr{};
  CUDF_CUDA_TRY(cudaMalloc(&dev_ptr, bytes));
  testing::internal::CaptureStderr();
  auto const first_unmanaged =
    cudf::prefetch::detail::prefetch_noexcept(dev_ptr, bytes, stream, dev);
  if (first_unmanaged == cudaErrorInvalidValue) {
    EXPECT_EQ(cudf::prefetch::detail::prefetch_noexcept(dev_ptr, bytes, stream, dev),
              cudaErrorInvalidValue);
  }
  (void)testing::internal::GetCapturedStderr();
  CUDF_CUDA_TRY(cudaFree(dev_ptr));

  // Unmanaged call did not clear the cached managed entry for `buf`
  testing::internal::CaptureStderr();
  EXPECT_EQ(cudf::prefetch::detail::prefetch_noexcept(buf.ptr, buf.size, stream, dev), cudaSuccess);
  auto const after_unmanaged_log = testing::internal::GetCapturedStderr();
  EXPECT_NE(after_unmanaged_log.find("Skipping recently prefetched "), std::string::npos);
}
