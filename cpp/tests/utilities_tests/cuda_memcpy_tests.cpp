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
#include <cstring>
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

struct watchdog_cleanup {
  callback_gate& gate;
  rmm::cuda_stream& stream;
  std::thread watchdog;

  ~watchdog_cleanup()
  {
    {
      std::lock_guard<std::mutex> lock{gate.mu};
      gate.guard_exited = true;
      gate.release      = true;
    }
    gate.cv.notify_all();
    if (watchdog.joinable()) { watchdog.join(); }
    try {
      stream.synchronize();
    } catch (...) {
    }
  }
};

void launch_gated_host_callback(cuda::stream_ref stream_ref, callback_gate& gate)
{
  ASSERT_EQ(cudaLaunchHostFunc(
              stream_ref.get(),
              [](void* arg) {
                auto* gate_ptr = static_cast<callback_gate*>(arg);
                {
                  std::unique_lock<std::mutex> lock{gate_ptr->mu};
                  gate_ptr->cv.wait(lock, [gate_ptr] { return gate_ptr->release; });
                }
                gate_ptr->done.store(true, std::memory_order_release);
              },
              &gate),
            cudaSuccess);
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

TEST_F(CudaMemcpyTest, BatchUnderThresholdUsesPreferOverlap)
{
  rmm::cuda_stream stream;
  auto const stream_ref = cuda::stream_ref{stream.value()};

  // Every size is at or below the 128 KiB prefer-overlap threshold (boundary included).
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

TEST_F(CudaMemcpyTest, BatchAboveThresholdUsesDefaultFlag)
{
  rmm::cuda_stream stream;
  auto const stream_ref = cuda::stream_ref{stream.value()};

  // One size above the 128 KiB prefer-overlap threshold flips the batch to cudaMemcpyFlagDefault.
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

TEST_F(CudaMemcpyTest, BatchFallbackLoopCopiesOnLegacyStream)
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

TEST_F(CudaMemcpyTest, BatchErrorPropagatesAsRawErrorCode)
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
  EXPECT_NE(status, cudaSuccess);
  EXPECT_EQ(cudaStreamQuery(stream.get()), cudaSuccess);

  // Clear the sticky error from the failed async copy so later tests are unaffected.
  static_cast<void>(cudaGetLastError());
}

TEST_F(CudaMemcpyTest, FallbackErrorDrainsEarlierPendingCopy)
{
  // Enqueue a large D2D copy followed by a failing null-source entry on the legacy stream; the
  // error-path drain must complete the first copy before returning so unwinding callers don't race.
  auto const stream            = cuda::stream_ref{cudaStreamLegacy};
  constexpr std::size_t kLarge = std::size_t{64} * 1'024 * 1'024;
  rmm::device_buffer dst(2 * kLarge, stream);
  rmm::device_buffer src(kLarge, stream);
  CUDF_CUDA_TRY(cudaMemsetAsync(dst.data(), 0, dst.size(), stream.get()));
  std::vector<char> src_host(kLarge, 'b');
  ASSERT_EQ(cudaMemcpyAsync(src.data(), src_host.data(), kLarge, cudaMemcpyDefault, stream.get()),
            cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);

  std::vector<void*> dsts{dst.data(), dst.data()};
  std::vector<void const*> srcs{src.data(), nullptr};
  std::vector<std::size_t> sizes{kLarge, kLarge};
  auto const status =
    cudf::detail::memcpy_batch_async(dsts.data(), srcs.data(), sizes.data(), 2, stream);
  EXPECT_NE(status, cudaSuccess);

  // Direct drain assertion: stream is already idle upon return from the failed batch call.
  EXPECT_EQ(cudaStreamQuery(stream.get()), cudaSuccess);

  std::vector<char> dst_host(2 * kLarge, '\0');
  ASSERT_EQ(
    cudaMemcpyAsync(dst_host.data(), dst.data(), dst_host.size(), cudaMemcpyDefault, stream.get()),
    cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);
  EXPECT_EQ(dst_host[0], 'b');
  EXPECT_EQ(dst_host[kLarge], '\0');

  static_cast<void>(cudaGetLastError());
}

TEST_F(CudaMemcpyTest, SingleBufferErrorDrainsPriorPendingCopyOnStream)
{
  // Exercises unconditional draining even when index i == 0 fails inside memcpy_batch_async:
  // callers looping over memcpy_async rely on a failing call k > 0 draining prior copies on stream.
  auto const stream            = cuda::stream_ref{cudaStreamLegacy};
  constexpr std::size_t kLarge = std::size_t{64} * 1'024 * 1'024;
  rmm::device_buffer dst(2 * kLarge, stream);
  rmm::device_buffer src(kLarge, stream);
  CUDF_CUDA_TRY(cudaMemsetAsync(dst.data(), 0, dst.size(), stream.get()));
  std::vector<char> src_host(kLarge, 'c');
  ASSERT_EQ(cudaMemcpyAsync(src.data(), src_host.data(), kLarge, cudaMemcpyDefault, stream.get()),
            cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);

  // Submit a large prior pending D2D copy on the same stream, then fail immediately at i == 0.
  ASSERT_EQ(cudaMemcpyAsync(dst.data(), src.data(), kLarge, cudaMemcpyDefault, stream.get()),
            cudaSuccess);
  auto const status = cudf::detail::memcpy_async(dst.data(), nullptr, kLarge, stream);
  EXPECT_NE(status, cudaSuccess);
  EXPECT_EQ(cudaStreamQuery(stream.get()), cudaSuccess);

  std::vector<char> dst_host(2 * kLarge, '\0');
  ASSERT_EQ(
    cudaMemcpyAsync(dst_host.data(), dst.data(), dst_host.size(), cudaMemcpyDefault, stream.get()),
    cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);
  EXPECT_EQ(dst_host[0], 'c');
  EXPECT_EQ(dst_host[kLarge], '\0');

  static_cast<void>(cudaGetLastError());
}

TEST_F(CudaMemcpyTest, StreamSyncOnExceptionDrainsOnThrow)
{
  rmm::cuda_stream stream;
  auto const stream_ref = cuda::stream_ref{stream.value()};
  std::atomic<bool> done{false};
  ASSERT_EQ(cudaLaunchHostFunc(
              stream_ref.get(),
              [](void* arg) {
                std::this_thread::sleep_for(std::chrono::milliseconds(30));
                static_cast<std::atomic<bool>*>(arg)->store(true, std::memory_order_release);
              },
              &done),
            cudaSuccess);

  bool caught = false;
  try {
    cudf::detail::stream_sync_on_exception const guard{stream_ref};
    throw std::runtime_error("test unwind");
  } catch (std::runtime_error const&) {
    caught = true;
    EXPECT_TRUE(done.load(std::memory_order_acquire));
  }
  EXPECT_TRUE(caught);
  EXPECT_EQ(cudaStreamQuery(stream_ref.get()), cudaSuccess);
}

TEST_F(CudaMemcpyTest, StreamSyncOnExceptionIsNoOpOnNormalExit)
{
  rmm::cuda_stream stream;
  auto const stream_ref = cuda::stream_ref{stream.value()};
  callback_gate gate;
  launch_gated_host_callback(stream_ref, gate);

  // Break a deadlock if ~stream_sync_on_exception erroneously synchronizes on normal exit,
  // without letting a scheduling pause before the assertion expire the callback.
  watchdog_cleanup cleanup{gate, stream, start_gate_watchdog(gate)};

  {
    cudf::detail::stream_sync_on_exception const guard{stream_ref};
  }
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

TEST_F(CudaMemcpyTest, StreamSyncOnExceptionIsNoOpDuringOuterUnwind)
{
  rmm::cuda_stream stream;
  auto const stream_ref = cuda::stream_ref{stream.value()};
  callback_gate gate;
  launch_gated_host_callback(stream_ref, gate);
  watchdog_cleanup cleanup{gate, stream, start_gate_watchdog(gate)};

  bool inner_ran    = false;
  bool outer_caught = false;

  struct unwind_probe {
    cuda::stream_ref stream_ref;
    callback_gate& gate_ref;
    bool& inner_ran_ref;

    ~unwind_probe()
    {
      {
        cudf::detail::stream_sync_on_exception const guard{stream_ref};
      }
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

// Kept separate from StreamSyncOnExceptionIsNoOpDuringOuterUnwind because CUDA serializes
// cudaLaunchHostFunc callbacks across streams on one host thread.
TEST_F(CudaMemcpyTest, StreamSyncOnExceptionDrainsOnNestedThrow)
{
  rmm::cuda_stream stream;
  auto const stream_ref = cuda::stream_ref{stream.value()};
  std::atomic<bool> done{false};

  bool inner_caught = false;
  bool outer_caught = false;

  struct unwind_probe {
    cuda::stream_ref stream_ref;
    std::atomic<bool>& done_ref;
    bool& inner_caught_ref;

    ~unwind_probe()
    {
      EXPECT_EQ(cudaLaunchHostFunc(
                  stream_ref.get(),
                  [](void* arg) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(30));
                    static_cast<std::atomic<bool>*>(arg)->store(true, std::memory_order_release);
                  },
                  &done_ref),
                cudaSuccess);
      try {
        cudf::detail::stream_sync_on_exception const guard{stream_ref};
        throw std::runtime_error("nested unwind");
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
