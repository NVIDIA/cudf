/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/cudf_gtest.hpp>

#include <cudf/detail/utilities/cuda_memcpy.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/error.hpp>

#include <rmm/cuda_stream.hpp>
#include <rmm/device_buffer.hpp>

#include <cuda/stream>
#include <cuda_runtime_api.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <vector>

namespace {

// Aligned 4 KiB blocks make it easy to confirm each copy landed in the right destination slice.
constexpr std::size_t kBlock = 4'096;

struct callback_gate {
  std::mutex mu;
  std::condition_variable cv;
  bool release{false};
  bool guard_exited{false};
  std::atomic<bool> timed_out{false};
  std::atomic<bool> done{false};
};

struct stream_drain_cleanup {
  cuda::stream_ref stream;

  ~stream_drain_cleanup() noexcept { static_cast<void>(cudaStreamSynchronize(stream.get())); }
};

struct watchdog_cleanup {
  callback_gate& gate;
  cuda::stream_ref stream;
  std::thread watchdog;

  ~watchdog_cleanup() noexcept
  {
    {
      std::lock_guard<std::mutex> lock{gate.mu};
      gate.guard_exited = true;
      gate.release      = true;
    }
    gate.cv.notify_all();
    if (watchdog.joinable()) { watchdog.join(); }
    static_cast<void>(cudaStreamSynchronize(stream.get()));
  }
};

cudaError_t launch_gated_host_callback(cuda::stream_ref stream_ref, callback_gate& gate)
{
  return cudaLaunchHostFunc(
    stream_ref.get(),
    [](void* arg) {
      auto* gate_ptr = static_cast<callback_gate*>(arg);
      {
        std::unique_lock<std::mutex> lock{gate_ptr->mu};
        gate_ptr->cv.wait(lock, [gate_ptr] { return gate_ptr->release; });
      }
      gate_ptr->done.store(true, std::memory_order_release);
    },
    &gate);
}

std::thread start_gate_watchdog(callback_gate& gate)
{
  return std::thread{[&gate] {
    std::unique_lock<std::mutex> lock{gate.mu};
    gate.cv.wait_for(
      lock, std::chrono::seconds(5), [&gate] { return gate.guard_exited || gate.release; });
    if (!gate.guard_exited) {
      gate.timed_out.store(true, std::memory_order_release);
      gate.release = true;
      lock.unlock();
      gate.cv.notify_all();
    }
  }};
}

}  // namespace

struct CudaMemcpyTest : public cudf::test::BaseFixture {};

TEST_F(CudaMemcpyTest, BatchZeroCountIsNoOpOnNonLegacyStream)
{
  rmm::cuda_stream stream;
  auto const non_legacy = cuda::stream_ref{stream.value()};
  auto const legacy     = cuda::stream_ref{cudaStreamLegacy};
  auto const def_stream = cudf::get_default_stream();
  void* bogus_dst       = reinterpret_cast<void*>(0xDEAD'BEEF);

  // count == 0 returns before touching stream_ref, so cudaStreamLegacy stays clean under
  // stream-checking.
  for (auto const stream_ref : {non_legacy, legacy, def_stream}) {
    EXPECT_EQ(cudf::detail::memcpy_batch_async(&bogus_dst, &bogus_dst, nullptr, 0, stream_ref),
              cudaSuccess);
    EXPECT_EQ(cudf::detail::memcpy_batch_async(nullptr, nullptr, nullptr, 0, stream_ref),
              cudaSuccess);
  }
}

TEST_F(CudaMemcpyTest, BatchD2DCopiesMultipleBuffers)
{
  rmm::cuda_stream stream;
  auto const stream_ref = cuda::stream_ref{stream.value()};

  std::vector<std::vector<char>> src_patterns;
  src_patterns.emplace_back(3 * kBlock, 'a');
  src_patterns.emplace_back(1 * kBlock, 'b');
  src_patterns.emplace_back(7 * kBlock, 'c');
  src_patterns.emplace_back(2 * kBlock, 'd');
  auto const total =
    std::accumulate(src_patterns.begin(),
                    src_patterns.end(),
                    std::size_t{0},
                    [](std::size_t sum, auto const& pattern) { return sum + pattern.size(); });

  std::vector<char> src_host(total);
  std::vector<char> dst_host(total, '\0');
  std::vector<std::size_t> offsets;
  offsets.reserve(src_patterns.size() + 1);
  std::size_t offset = 0;
  for (auto const& pattern : src_patterns) {
    std::memcpy(src_host.data() + offset, pattern.data(), pattern.size());
    offsets.push_back(offset);
    offset += pattern.size();
  }
  offsets.push_back(total);

  rmm::device_buffer src(src_host.data(), total, stream_ref);
  rmm::device_buffer dst(total, stream_ref);
  auto* const src_base = static_cast<char const*>(src.data());
  auto* const dst_base = static_cast<char*>(dst.data());

  std::vector<void*> dsts;
  std::vector<void const*> srcs;
  std::vector<std::size_t> sizes;
  for (std::size_t i = 0; i < src_patterns.size(); ++i) {
    dsts.push_back(dst_base + offsets[i]);
    srcs.push_back(src_base + offsets[i]);
    sizes.push_back(src_patterns[i].size());
  }

  ASSERT_EQ(cudf::detail::memcpy_batch_async(
              dsts.data(), srcs.data(), sizes.data(), dsts.size(), stream_ref),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpyAsync(dst_host.data(), dst_base, total, cudaMemcpyDefault, stream_ref.get()),
            cudaSuccess);
  stream.synchronize();

  for (std::size_t i = 0; i < src_patterns.size(); ++i) {
    EXPECT_EQ(std::vector<char>(dst_host.begin() + offsets[i],
                                dst_host.begin() + offsets[i] + src_patterns[i].size()),
              src_patterns[i])
      << "copy " << i << " landed at the wrong offset";
  }
}

TEST_F(CudaMemcpyTest, SmallCopyBatchSizeBoundary)
{
  rmm::cuda_stream stream;
  auto const stream_ref = cuda::stream_ref{stream.value()};

  // Exercises batch copies at and below the 128 KiB size boundary.
  std::vector<std::size_t> const sizes = {kBlock, 128 * 1'024 - kBlock, 128 * 1'024};
  auto const total = std::accumulate(sizes.begin(), sizes.end(), std::size_t{0});

  std::vector<char> src_host(total);
  std::iota(src_host.begin(), src_host.end(), 0);
  std::vector<char> dst_host(total, '\0');

  rmm::device_buffer src(src_host.data(), total, stream_ref);
  rmm::device_buffer dst(total, stream_ref);
  auto* const src_base = static_cast<char const*>(src.data());
  auto* const dst_base = static_cast<char*>(dst.data());

  std::vector<void*> dsts;
  std::vector<void const*> srcs;
  std::size_t offset = 0;
  for (auto const size : sizes) {
    dsts.push_back(dst_base + offset);
    srcs.push_back(src_base + offset);
    offset += size;
  }

  ASSERT_EQ(cudf::detail::memcpy_batch_async(
              dsts.data(), srcs.data(), sizes.data(), sizes.size(), stream_ref),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpyAsync(dst_host.data(), dst_base, total, cudaMemcpyDefault, stream_ref.get()),
            cudaSuccess);
  stream.synchronize();
  EXPECT_EQ(dst_host, src_host);
}

TEST_F(CudaMemcpyTest, MixedCopyBatchSizeBoundary)
{
  rmm::cuda_stream stream;
  auto const stream_ref = cuda::stream_ref{stream.value()};

  // Exercises a mixed-size batch spanning the 128 KiB size boundary.
  std::vector<std::size_t> const sizes = {kBlock, 128 * 1'024 + 1};
  auto const total = std::accumulate(sizes.begin(), sizes.end(), std::size_t{0});

  std::vector<char> src_host(total);
  std::iota(src_host.begin(), src_host.end(), 0);
  std::vector<char> dst_host(total, '\0');

  rmm::device_buffer src(src_host.data(), total, stream_ref);
  rmm::device_buffer dst(total, stream_ref);
  auto* const src_base = static_cast<char const*>(src.data());
  auto* const dst_base = static_cast<char*>(dst.data());

  std::vector<void*> dsts;
  std::vector<void const*> srcs;
  std::size_t offset = 0;
  for (auto const size : sizes) {
    dsts.push_back(dst_base + offset);
    srcs.push_back(src_base + offset);
    offset += size;
  }

  ASSERT_EQ(cudf::detail::memcpy_batch_async(
              dsts.data(), srcs.data(), sizes.data(), sizes.size(), stream_ref),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpyAsync(dst_host.data(), dst_base, total, cudaMemcpyDefault, stream_ref.get()),
            cudaSuccess);
  stream.synchronize();
  EXPECT_EQ(dst_host, src_host);
}

TEST_F(CudaMemcpyTest, BatchAllInvalidEntriesCopiesNothing)
{
#if CUDART_VERSION < 13000
  GTEST_SKIP() << "batch filtering requires CUDA 13+; the fallback loop rejects invalid entries";
#endif
  rmm::cuda_stream stream;
  auto const stream_ref = cuda::stream_ref{stream.value()};

  rmm::device_buffer dst(2 * kBlock, stream_ref);
  // Sentinel-fill so any stray write (or dirty RMM pool memory) fails loudly.
  CUDF_CUDA_TRY(cudaMemsetAsync(dst.data(), 0x5A, dst.size(), stream_ref.get()));
  std::vector<char> dst_host(2 * kBlock, '\0');

  auto* const dst_mid = static_cast<char*>(dst.data()) + kBlock;
  std::vector<void*> dsts{nullptr, dst.data(), dst_mid};
  std::vector<void const*> srcs{dst.data(), nullptr, dst_mid};
  std::vector<std::size_t> sizes{kBlock, kBlock, 0};

  EXPECT_EQ(cudf::detail::memcpy_batch_async(
              dsts.data(), srcs.data(), sizes.data(), dsts.size(), stream_ref),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpyAsync(
              dst_host.data(), dst.data(), dst_host.size(), cudaMemcpyDefault, stream_ref.get()),
            cudaSuccess);
  stream.synchronize();
  EXPECT_EQ(dst_host, std::vector<char>(dst_host.size(), '\x5A'));
}

TEST_F(CudaMemcpyTest, BatchFiltersInvalidEntries)
{
#if CUDART_VERSION < 13000
  GTEST_SKIP() << "batch filtering requires CUDA 13+; the fallback loop rejects invalid entries";
#endif
  rmm::cuda_stream stream;
  auto const stream_ref = cuda::stream_ref{stream.value()};

  std::vector<char> src_host(3 * kBlock, 'x');
  rmm::device_buffer src(src_host.data(), src_host.size(), stream_ref);
  std::vector<char> dst_host(3 * kBlock, '\0');
  rmm::device_buffer dst(dst_host.size(), stream_ref);
  // Sentinel-fill so the skipped middle slice proves the batch left it untouched.
  CUDF_CUDA_TRY(cudaMemsetAsync(dst.data(), 0x5A, dst.size(), stream_ref.get()));
  auto* const dst_base = static_cast<char*>(dst.data());

  std::vector<void*> dsts{dst_base, nullptr, dst_base + 2 * kBlock};
  std::vector<void const*> srcs{
    src.data(), dst_base + kBlock, static_cast<char const*>(src.data()) + 2 * kBlock};
  std::vector<std::size_t> sizes{kBlock, kBlock, kBlock};

  ASSERT_EQ(cudf::detail::memcpy_batch_async(
              dsts.data(), srcs.data(), sizes.data(), dsts.size(), stream_ref),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpyAsync(
              dst_host.data(), dst_base, dst_host.size(), cudaMemcpyDefault, stream_ref.get()),
            cudaSuccess);
  stream.synchronize();

  EXPECT_EQ(std::vector<char>(dst_host.begin(), dst_host.begin() + kBlock),
            std::vector<char>(kBlock, 'x'));
  EXPECT_EQ(std::vector<char>(dst_host.begin() + kBlock, dst_host.begin() + 2 * kBlock),
            std::vector<char>(kBlock, '\x5A'));
  EXPECT_EQ(std::vector<char>(dst_host.begin() + 2 * kBlock, dst_host.end()),
            std::vector<char>(kBlock, 'x'));
}

TEST_F(CudaMemcpyTest, BatchErrorOnNonLegacyStreamDrainsPriorWork)
{
  // CUDA rejects a host region spanning registered and unregistered memory with
  // cudaErrorInvalidValue synchronously (without touching memory or faulting the context).
  // Use 64 KiB regions so the registered slice is page-aligned on both 4 KiB (x86_64) and
  // 64 KiB (arm64) hosts.
  constexpr std::size_t kRegion = 64 * 1'024;
  std::vector<char> backing(3 * kRegion, 'm');
  auto const base_addr        = reinterpret_cast<std::uintptr_t>(backing.data());
  auto const aligned_addr     = (base_addr + (kRegion - 1)) & ~(kRegion - 1);
  auto* const host_span_start = reinterpret_cast<char*>(aligned_addr);

  auto const reg_status = cudaHostRegister(host_span_start, kRegion, cudaHostRegisterDefault);
  if (reg_status == cudaErrorNotSupported || reg_status == cudaErrorHostMemoryAlreadyRegistered) {
    static_cast<void>(cudaGetLastError());
    GTEST_SKIP() << "cudaHostRegister unavailable: " << cudaGetErrorString(reg_status);
  }
  if (reg_status != cudaSuccess) { static_cast<void>(cudaGetLastError()); }
  ASSERT_CUDA_SUCCEEDED(reg_status);
  struct host_unregister_guard {
    void* ptr;
    ~host_unregister_guard() { static_cast<void>(cudaHostUnregister(ptr)); }
  } const unregister_guard{host_span_start};

  rmm::cuda_stream stream;
  auto const stream_ref = cuda::stream_ref{stream.value()};
  rmm::device_buffer dst(2 * kRegion, stream);

  std::atomic<bool> prior_done{false};
  stream_drain_cleanup const drain_cleanup{stream_ref};
  ASSERT_CUDA_SUCCEEDED(cudaLaunchHostFunc(
    stream_ref.get(),
    [](void* arg) {
      std::this_thread::sleep_for(std::chrono::milliseconds(30));
      static_cast<std::atomic<bool>*>(arg)->store(true, std::memory_order_release);
    },
    &prior_done));

  // Non-null pointers with non-zero size pass entry filtering and reach cudaMemcpyBatchAsync on
  // CUDA 13+, where the mixed registered/unregistered host range returns cudaErrorInvalidValue.
  void* dst_ptr           = dst.data();
  void const* src_ptr     = host_span_start;
  std::size_t const bytes = 2 * kRegion;
  auto const status = cudf::detail::memcpy_batch_async(&dst_ptr, &src_ptr, &bytes, 1, stream_ref);
  EXPECT_EQ(status, cudaErrorInvalidValue);
  EXPECT_TRUE(prior_done.load(std::memory_order_acquire));
  EXPECT_EQ(cudaStreamQuery(stream_ref.get()), cudaSuccess);
  static_cast<void>(cudaGetLastError());
}

TEST_F(CudaMemcpyTest, SingleBufferMemcpyAsync)
{
  rmm::cuda_stream non_legacy_stream;
  for (auto const stream_ref :
       {cuda::stream_ref{non_legacy_stream.value()}, cudf::get_default_stream()}) {
    std::vector<char> src_host(kBlock + 123, 'z');
    std::vector<char> dst_host(src_host.size(), '\0');

    rmm::device_buffer src(src_host.data(), src_host.size(), stream_ref);
    rmm::device_buffer dst(dst_host.size(), stream_ref);

    ASSERT_EQ(cudf::detail::memcpy_async(dst.data(), src.data(), src_host.size(), stream_ref),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(
                dst_host.data(), dst.data(), dst_host.size(), cudaMemcpyDefault, stream_ref.get()),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream_ref.get()), cudaSuccess);
    EXPECT_EQ(dst_host, src_host);
  }
}

TEST_F(CudaMemcpyTest, SingleBufferZeroCountIsNoOp)
{
  rmm::cuda_stream non_legacy_stream;
  void* bogus_src = reinterpret_cast<void*>(0xDEAD'BEEF);
  for (auto const stream_ref :
       {cuda::stream_ref{non_legacy_stream.value()}, cudf::get_default_stream()}) {
    rmm::device_buffer dst(kBlock, stream_ref);
    EXPECT_EQ(cudf::detail::memcpy_async(dst.data(), bogus_src, 0, stream_ref), cudaSuccess);
  }
}

TEST_F(CudaMemcpyTest, SingleBufferHostDestinationSyncsBeforeFree)
{
  rmm::cuda_stream stream;
  auto const stream_ref = cuda::stream_ref{stream.value()};

  std::vector<char> src_host(kBlock + 123, 'q');
  rmm::device_buffer src(src_host.data(), src_host.size(), stream_ref);

  {
    std::vector<char> dst_host(src_host.size(), '\0');
    ASSERT_EQ(cudf::detail::memcpy_async(dst_host.data(), src.data(), src_host.size(), stream_ref),
              cudaSuccess);
    // Synchronizing before freeing dst_host ensures no deferred write touches freed memory.
    stream.synchronize();
    EXPECT_EQ(dst_host, src_host);
  }
  EXPECT_EQ(cudaStreamQuery(stream_ref.get()), cudaSuccess);
}

TEST_F(CudaMemcpyTest, SyncOnThrowDrainsOnThrow)
{
  rmm::cuda_stream stream;
  auto const stream_ref = cuda::stream_ref{stream.value()};
  std::atomic<bool> done{false};
  stream_drain_cleanup const drain_cleanup{stream_ref};
  ASSERT_CUDA_SUCCEEDED(cudaLaunchHostFunc(
    stream_ref.get(),
    [](void* arg) {
      std::this_thread::sleep_for(std::chrono::milliseconds(30));
      static_cast<std::atomic<bool>*>(arg)->store(true, std::memory_order_release);
    },
    &done));

  bool drained_before_buffer_dtor = false;
  bool caught                     = false;
  try {
    // Declared before sync_on_throw to verify stream drain completes before outer buffer teardown.
    struct buffer_dtor_probe {
      std::atomic<bool> const& done_ref;
      bool& observed_drained;
      ~buffer_dtor_probe() { observed_drained = done_ref.load(std::memory_order_acquire); }
    } const probe{done, drained_before_buffer_dtor};
    cudf::detail::sync_on_throw(stream_ref, [] { throw std::runtime_error("test unwind"); });
  } catch (std::runtime_error const&) {
    caught = true;
    EXPECT_TRUE(done.load(std::memory_order_acquire));
  }
  EXPECT_TRUE(caught);
  EXPECT_TRUE(drained_before_buffer_dtor);
  EXPECT_EQ(cudaStreamQuery(stream_ref.get()), cudaSuccess);
}

TEST_F(CudaMemcpyTest, SyncOnThrowIsNoOpOnNormalExit)
{
  rmm::cuda_stream stream;
  auto const stream_ref = cuda::stream_ref{stream.value()};
  callback_gate gate;
  // Arm release/drain cleanup before enqueuing so thread-creation failure leaves nothing queued
  // and any exit after enqueue drains before `gate` is destroyed.
  watchdog_cleanup cleanup{gate, stream_ref, start_gate_watchdog(gate)};
  ASSERT_CUDA_SUCCEEDED(launch_gated_host_callback(stream_ref, gate));

  cudf::detail::sync_on_throw(stream_ref, [] {});
  {
    std::lock_guard<std::mutex> lock{gate.mu};
    gate.guard_exited = true;
  }
  gate.cv.notify_all();

  EXPECT_FALSE(gate.timed_out.load(std::memory_order_acquire));
  EXPECT_FALSE(gate.done.load(std::memory_order_acquire));

  {
    std::lock_guard<std::mutex> lock{gate.mu};
    gate.release = true;
  }
  gate.cv.notify_all();
  cleanup.watchdog.join();
  stream.synchronize();
  EXPECT_TRUE(gate.done.load(std::memory_order_acquire));
}

TEST_F(CudaMemcpyTest, SyncOnThrowReturnsValueWithoutSync)
{
  rmm::cuda_stream stream;
  auto const stream_ref = cuda::stream_ref{stream.value()};
  callback_gate gate;
  watchdog_cleanup cleanup{gate, stream_ref, start_gate_watchdog(gate)};
  ASSERT_CUDA_SUCCEEDED(launch_gated_host_callback(stream_ref, gate));

  auto const ptr =
    cudf::detail::sync_on_throw(stream_ref, [] { return std::make_unique<int>(42); });
  int value = 7;
  int& ref  = cudf::detail::sync_on_throw(stream_ref, [&]() -> int& { return value; });
  ref       = 99;
  {
    std::lock_guard<std::mutex> lock{gate.mu};
    gate.guard_exited = true;
  }
  gate.cv.notify_all();

  ASSERT_NE(ptr, nullptr);
  EXPECT_EQ(*ptr, 42);
  EXPECT_EQ(value, 99);
  EXPECT_FALSE(gate.timed_out.load(std::memory_order_acquire));
  EXPECT_FALSE(gate.done.load(std::memory_order_acquire));

  {
    std::lock_guard<std::mutex> lock{gate.mu};
    gate.release = true;
  }
  gate.cv.notify_all();
  cleanup.watchdog.join();
  stream.synchronize();
  EXPECT_TRUE(gate.done.load(std::memory_order_acquire));
}

TEST_F(CudaMemcpyTest, SyncOnThrowIsNoOpDuringOuterUnwind)
{
  rmm::cuda_stream stream;
  auto const stream_ref = cuda::stream_ref{stream.value()};
  callback_gate gate;
  watchdog_cleanup cleanup{gate, stream_ref, start_gate_watchdog(gate)};
  ASSERT_CUDA_SUCCEEDED(launch_gated_host_callback(stream_ref, gate));

  bool inner_ran    = false;
  bool outer_caught = false;

  struct unwind_probe {
    cuda::stream_ref stream_ref;
    callback_gate& gate_ref;
    bool& inner_ran_ref;

    ~unwind_probe()
    {
      cudf::detail::sync_on_throw(stream_ref, [] {});
      {
        std::lock_guard<std::mutex> lock{gate_ref.mu};
        gate_ref.guard_exited = true;
      }
      gate_ref.cv.notify_all();
      inner_ran_ref = true;
    }
  };

  try {
    unwind_probe const probe{stream_ref, gate, inner_ran};
    throw std::runtime_error("outer unwind");
  } catch (std::runtime_error const&) {
    outer_caught = true;
  }

  EXPECT_TRUE(outer_caught);
  EXPECT_TRUE(inner_ran);
  EXPECT_FALSE(gate.timed_out.load(std::memory_order_acquire));
  EXPECT_FALSE(gate.done.load(std::memory_order_acquire));

  {
    std::lock_guard<std::mutex> lock{gate.mu};
    gate.release = true;
  }
  gate.cv.notify_all();
  cleanup.watchdog.join();
  stream.synchronize();
  EXPECT_TRUE(gate.done.load(std::memory_order_acquire));
}

// Kept separate from SyncOnThrowIsNoOpDuringOuterUnwind because CUDA may serialize
// cudaLaunchHostFunc callbacks across independent streams.
TEST_F(CudaMemcpyTest, SyncOnThrowDrainsOnNestedThrow)
{
  rmm::cuda_stream stream;
  auto const stream_ref = cuda::stream_ref{stream.value()};
  std::atomic<bool> done{false};
  stream_drain_cleanup const drain_cleanup{stream_ref};

  bool inner_caught = false;
  bool outer_caught = false;

  struct unwind_probe {
    cuda::stream_ref stream_ref;
    std::atomic<bool>& done_ref;
    bool& inner_caught_ref;

    ~unwind_probe()
    {
      EXPECT_CUDA_SUCCEEDED(cudaLaunchHostFunc(
        stream_ref.get(),
        [](void* arg) {
          std::this_thread::sleep_for(std::chrono::milliseconds(30));
          static_cast<std::atomic<bool>*>(arg)->store(true, std::memory_order_release);
        },
        &done_ref));
      try {
        cudf::detail::sync_on_throw(stream_ref, [] { throw std::runtime_error("nested unwind"); });
      } catch (std::runtime_error const&) {
        inner_caught_ref = true;
        EXPECT_TRUE(done_ref.load(std::memory_order_acquire));
      }
    }
  };

  try {
    unwind_probe const probe{stream_ref, done, inner_caught};
    throw std::runtime_error("outer unwind");
  } catch (std::runtime_error const&) {
    outer_caught = true;
  }

  EXPECT_TRUE(outer_caught);
  EXPECT_TRUE(inner_caught);
  EXPECT_EQ(cudaStreamQuery(stream_ref.get()), cudaSuccess);
}

TEST_F(CudaMemcpyTest, SyncOnThrowPreservesPrimaryExceptionWhenDrainFails)
{
  rmm::cuda_stream stream;
  auto const stream_ref = cuda::stream_ref{stream.value()};

  struct capture_cleanup {
    cuda::stream_ref stream;
    bool active{false};

    ~capture_cleanup() noexcept
    {
      if (active) {
        cudaGraph_t graph = nullptr;
        static_cast<void>(cudaStreamEndCapture(stream.get(), &graph));
        if (graph != nullptr) { static_cast<void>(cudaGraphDestroy(graph)); }
        static_cast<void>(cudaGetLastError());
      }
    }
  } cleanup{stream_ref, false};

  ASSERT_CUDA_SUCCEEDED(cudaStreamBeginCapture(stream_ref.get(), cudaStreamCaptureModeThreadLocal));
  cleanup.active = true;

  // Synchronizing a capturing stream fails and invalidates capture without poisoning the CUDA
  // context. sync_on_throw must swallow the drain error and propagate the primary exception.
  bool caught_primary = false;
  try {
    cudf::detail::sync_on_throw(stream_ref,
                                [] { throw std::runtime_error("primary unwind error"); });
  } catch (std::runtime_error const& e) {
    caught_primary = std::string_view{e.what()} == "primary unwind error";
  }
  EXPECT_TRUE(caught_primary);

  cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
  ASSERT_CUDA_SUCCEEDED(cudaStreamIsCapturing(stream_ref.get(), &capture_status));
  EXPECT_EQ(capture_status, cudaStreamCaptureStatusInvalidated);

  cudaGraph_t graph     = nullptr;
  auto const end_status = cudaStreamEndCapture(stream_ref.get(), &graph);
  cleanup.active        = false;
  EXPECT_NE(end_status, cudaSuccess);
  EXPECT_EQ(graph, nullptr);
  if (graph != nullptr) { static_cast<void>(cudaGraphDestroy(graph)); }
  static_cast<void>(cudaGetLastError());

  ASSERT_CUDA_SUCCEEDED(cudaStreamSynchronize(stream_ref.get()));
}
