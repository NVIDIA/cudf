/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/cudf_gtest.hpp>
#include <cudf_test/testing_main.hpp>

#include <cudf/detail/utilities/cuda_memcpy.hpp>
#include <cudf/utilities/error.hpp>

#include <rmm/device_buffer.hpp>

#include <cuda/stream>
#include <cuda_runtime_api.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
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

cudaError_t launch_delayed_callback(cuda::stream_ref stream, std::atomic<bool>& done)
{
  return cudaLaunchHostFunc(
    stream.get(),
    [](void* arg) {
      std::this_thread::sleep_for(std::chrono::milliseconds(30));
      static_cast<std::atomic<bool>*>(arg)->store(true, std::memory_order_release);
    },
    &done);
}

cudaError_t launch_gated_host_callback(cuda::stream_ref stream, callback_gate& gate)
{
  return cudaLaunchHostFunc(
    stream.get(),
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

struct CudaMemcpyLegacyStreamTest : public cudf::test::BaseFixture {};

TEST_F(CudaMemcpyLegacyStreamTest, BatchFallbackLoopCopiesOnLegacyStream)
{
  // Legacy default stream skips the CUDA 13+ batch path, exercising the per-copy fallback loop.
  auto const stream = cuda::stream_ref{cudaStreamLegacy};

  std::vector<std::size_t> const sizes = {kBlock, 3 * kBlock, 2 * kBlock};
  auto const total = std::accumulate(sizes.begin(), sizes.end(), std::size_t{0});

  std::vector<char> src_host(total);
  std::iota(src_host.begin(), src_host.end(), 0);
  std::vector<char> dst_host(total, '\0');

  rmm::device_buffer src(src_host.data(), total, stream);
  rmm::device_buffer dst(total, stream);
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

  ASSERT_EQ(
    cudf::detail::memcpy_batch_async(dsts.data(), srcs.data(), sizes.data(), sizes.size(), stream),
    cudaSuccess);
  ASSERT_EQ(cudaMemcpyAsync(dst_host.data(), dst_base, total, cudaMemcpyDefault, stream.get()),
            cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);
  EXPECT_EQ(dst_host, src_host);
}

TEST_F(CudaMemcpyLegacyStreamTest, BatchErrorPropagatesAsRawErrorCode)
{
  // The legacy default stream always routes through the per-copy cudaMemcpyAsync fallback loop,
  // surfacing a null source as a raw cudaError_t rather than a C++ exception.
  auto const stream = cuda::stream_ref{cudaStreamLegacy};
  rmm::device_buffer dst(kBlock, stream);
  std::vector<void*> dsts{dst.data()};
  std::vector<void const*> srcs{nullptr};
  std::vector<std::size_t> sizes{kBlock};
  auto const status =
    cudf::detail::memcpy_batch_async(dsts.data(), srcs.data(), sizes.data(), 1, stream);
  EXPECT_EQ(status, cudaErrorInvalidValue);
  EXPECT_EQ(cudaStreamQuery(stream.get()), cudaSuccess);

  // Clear the sticky error from the failed async copy so later tests are unaffected.
  static_cast<void>(cudaGetLastError());
}

TEST_F(CudaMemcpyLegacyStreamTest, FallbackErrorDrainsEarlierPendingCopy)
{
  // Hold the legacy stream busy with a bounded host callback before a 2-entry batch whose second
  // entry fails, so both the callback and entry 0 are still queued when entry 1 fails.
  auto const stream = cuda::stream_ref{cudaStreamLegacy};
  rmm::device_buffer dst(2 * kBlock, stream);
  rmm::device_buffer src(kBlock, stream);
  CUDF_CUDA_TRY(cudaMemsetAsync(dst.data(), 0, dst.size(), stream.get()));
  std::vector<char> src_host(kBlock, 'b');
  ASSERT_CUDA_SUCCEEDED(
    cudaMemcpyAsync(src.data(), src_host.data(), kBlock, cudaMemcpyDefault, stream.get()));
  ASSERT_CUDA_SUCCEEDED(cudaStreamSynchronize(stream.get()));

  // Prepare descriptor and readback buffers before enqueue so no throwing allocation sits between
  // callback submission and stream drain.
  std::vector<void*> dsts{dst.data(), dst.data()};
  std::vector<void const*> srcs{src.data(), nullptr};
  std::vector<std::size_t> sizes{kBlock, kBlock};
  std::vector<char> dst_host(2 * kBlock, '\0');

  std::atomic<bool> prior_done{false};
  stream_drain_cleanup const drain_cleanup{stream};
  ASSERT_CUDA_SUCCEEDED(launch_delayed_callback(stream, prior_done));

  auto const status =
    cudf::detail::memcpy_batch_async(dsts.data(), srcs.data(), sizes.data(), 2, stream);
  EXPECT_EQ(status, cudaErrorInvalidValue);

  // Direct drain assertions: prior callback completed and stream is idle upon return.
  EXPECT_TRUE(prior_done.load(std::memory_order_acquire));
  EXPECT_EQ(cudaStreamQuery(stream.get()), cudaSuccess);

  ASSERT_CUDA_SUCCEEDED(
    cudaMemcpyAsync(dst_host.data(), dst.data(), dst_host.size(), cudaMemcpyDefault, stream.get()));
  ASSERT_CUDA_SUCCEEDED(cudaStreamSynchronize(stream.get()));
  EXPECT_EQ(dst_host[0], 'b');
  EXPECT_EQ(dst_host[kBlock], '\0');

  static_cast<void>(cudaGetLastError());
}

TEST_F(CudaMemcpyLegacyStreamTest, SingleBufferErrorDrainsPriorPendingCopyOnStream)
{
  // Exercises unconditional draining even when index i == 0 fails inside memcpy_batch_async:
  // callers looping over memcpy_async rely on a failing call k > 0 draining prior copies on stream.
  auto const stream = cuda::stream_ref{cudaStreamLegacy};
  rmm::device_buffer dst(2 * kBlock, stream);
  rmm::device_buffer src(kBlock, stream);
  CUDF_CUDA_TRY(cudaMemsetAsync(dst.data(), 0, dst.size(), stream.get()));
  std::vector<char> src_host(kBlock, 'c');
  ASSERT_CUDA_SUCCEEDED(
    cudaMemcpyAsync(src.data(), src_host.data(), kBlock, cudaMemcpyDefault, stream.get()));
  ASSERT_CUDA_SUCCEEDED(cudaStreamSynchronize(stream.get()));

  std::vector<char> dst_host(2 * kBlock, '\0');

  // Queue a bounded host callback and prior valid D2D copy, then fail immediately at i == 0.
  std::atomic<bool> prior_done{false};
  stream_drain_cleanup const drain_cleanup{stream};
  ASSERT_CUDA_SUCCEEDED(launch_delayed_callback(stream, prior_done));
  ASSERT_CUDA_SUCCEEDED(
    cudaMemcpyAsync(dst.data(), src.data(), kBlock, cudaMemcpyDefault, stream.get()));
  auto const status = cudf::detail::memcpy_async(dst.data(), nullptr, kBlock, stream);
  EXPECT_EQ(status, cudaErrorInvalidValue);
  EXPECT_TRUE(prior_done.load(std::memory_order_acquire));
  EXPECT_EQ(cudaStreamQuery(stream.get()), cudaSuccess);

  ASSERT_CUDA_SUCCEEDED(
    cudaMemcpyAsync(dst_host.data(), dst.data(), dst_host.size(), cudaMemcpyDefault, stream.get()));
  ASSERT_CUDA_SUCCEEDED(cudaStreamSynchronize(stream.get()));
  EXPECT_EQ(dst_host[0], 'c');
  EXPECT_EQ(dst_host[kBlock], '\0');

  static_cast<void>(cudaGetLastError());
}

TEST_F(CudaMemcpyLegacyStreamTest, SyncOnThrowDrainsOnThrowOnLegacyStream)
{
  auto const stream = cuda::stream_ref{cudaStreamLegacy};
  std::atomic<bool> done{false};
  stream_drain_cleanup const drain_cleanup{stream};
  ASSERT_CUDA_SUCCEEDED(launch_delayed_callback(stream, done));

  bool drained_before_buffer_dtor = false;
  bool caught                     = false;
  try {
    struct buffer_dtor_probe {
      std::atomic<bool> const& done_ref;
      bool& observed_drained;
      ~buffer_dtor_probe() { observed_drained = done_ref.load(std::memory_order_acquire); }
    } const probe{done, drained_before_buffer_dtor};
    cudf::detail::sync_on_throw(stream, [] { throw std::runtime_error("test unwind"); });
  } catch (std::runtime_error const&) {
    caught = true;
    EXPECT_TRUE(done.load(std::memory_order_acquire));
  }
  EXPECT_TRUE(caught);
  EXPECT_TRUE(drained_before_buffer_dtor);
  EXPECT_EQ(cudaStreamQuery(stream.get()), cudaSuccess);
}

TEST_F(CudaMemcpyLegacyStreamTest, SyncOnThrowIsNoOpAndReturnsValueOnLegacyStream)
{
  auto const stream = cuda::stream_ref{cudaStreamLegacy};
  callback_gate gate;
  watchdog_cleanup cleanup{gate, stream, start_gate_watchdog(gate)};
  ASSERT_CUDA_SUCCEEDED(launch_gated_host_callback(stream, gate));

  cudf::detail::sync_on_throw(stream, [] {});
  auto const ptr = cudf::detail::sync_on_throw(stream, [] { return std::make_unique<int>(42); });
  {
    std::lock_guard<std::mutex> lock{gate.mu};
    gate.guard_exited = true;
  }
  gate.cv.notify_all();

  ASSERT_NE(ptr, nullptr);
  EXPECT_EQ(*ptr, 42);
  EXPECT_FALSE(gate.timed_out.load(std::memory_order_acquire));
  EXPECT_FALSE(gate.done.load(std::memory_order_acquire));

  {
    std::lock_guard<std::mutex> lock{gate.mu};
    gate.release = true;
  }
  gate.cv.notify_all();
  cleanup.watchdog.join();
  ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);
  EXPECT_TRUE(gate.done.load(std::memory_order_acquire));
}

CUDF_TEST_PROGRAM_MAIN()
