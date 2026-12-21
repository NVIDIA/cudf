/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "io/utilities/hostdevice_vector.hpp"

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/memory_resource_utilities.hpp>
#include <cudf_test/table_utilities.hpp>
#include <cudf_test/testing_main.hpp>

#include <cudf/detail/utilities/cuda.hpp>
#include <cudf/detail/utilities/cuda_memcpy.hpp>
#include <cudf/detail/utilities/vector_factories.hpp>
#include <cudf/io/config_utils.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/pinned_memory.hpp>
#include <cudf/utilities/span.hpp>

#include <rmm/aligned.hpp>
#include <rmm/cuda_device.hpp>
#include <rmm/device_uvector.hpp>

#include <cuda/iterator>
#include <cuda/memory_resource>
#include <cuda/stream>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <vector>

using cudf::host_span;
using cudf::detail::host_2dspan;
using cudf::detail::hostdevice_2dvector;
using cudf::detail::hostdevice_span;
using cudf::detail::hostdevice_vector;

class PinnedMemoryTest : public cudf::test::BaseFixture {
  size_t prev_copy_threshold;
  size_t prev_alloc_threshold;

 public:
  PinnedMemoryTest()
    : prev_copy_threshold{cudf::get_kernel_pinned_copy_threshold()},
      prev_alloc_threshold{cudf::get_allocate_host_as_pinned_threshold()}
  {
  }
  ~PinnedMemoryTest() override
  {
    cudf::set_kernel_pinned_copy_threshold(prev_copy_threshold);
    cudf::set_allocate_host_as_pinned_threshold(prev_alloc_threshold);
  }
};

TEST_F(PinnedMemoryTest, MemoryResourceGetAndSet)
{
  // Global environment for temporary files
  auto const temp_env = static_cast<cudf::test::TempDirTestEnvironment*>(
    ::testing::AddGlobalTestEnvironment(new cudf::test::TempDirTestEnvironment));

  // pinned/pooled host memory resource
  cudf::test::pinned_pool mr{4 * 1024 * 1024};

  // set new resource
  auto last_mr = cudf::get_pinned_memory_resource();
  cudf::set_pinned_memory_resource(mr);

  constexpr int num_rows = 32 * 1024;
  auto valids =
    cudf::detail::make_counting_transform_iterator(0, [&](int index) { return index % 2; });
  auto values = cuda::counting_iterator<int>{0};

  cudf::test::fixed_width_column_wrapper<int> col(values, values + num_rows, valids);

  cudf::table_view expected({col});
  auto filepath = temp_env->get_temp_filepath("MemoryResourceGetAndSetTest.parquet");
  cudf::io::parquet_writer_options out_args =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, expected);
  cudf::io::write_parquet(out_args);

  cudf::io::parquet_reader_options const read_opts =
    cudf::io::parquet_reader_options::builder(cudf::io::source_info{filepath});
  auto const result = cudf::io::read_parquet(read_opts);
  CUDF_TEST_EXPECT_TABLES_EQUAL(*result.tbl, expected);

  // reset memory resource back
  cudf::set_pinned_memory_resource(last_mr);
}

TEST_F(PinnedMemoryTest, KernelCopyThresholdGetAndSet)
{
  cudf::set_kernel_pinned_copy_threshold(12345);
  EXPECT_EQ(cudf::get_kernel_pinned_copy_threshold(), 12345);
}

TEST_F(PinnedMemoryTest, HostAsPinnedThresholdGetAndSet)
{
  cudf::set_allocate_host_as_pinned_threshold(12345);
  EXPECT_EQ(cudf::get_allocate_host_as_pinned_threshold(), 12345);
}

TEST_F(PinnedMemoryTest, MakePinnedVector)
{
  cudf::set_allocate_host_as_pinned_threshold(0);

  // should always use pinned memory
  {
    auto const vec = cudf::detail::make_pinned_vector_async<char>(1, cudf::get_default_stream());
    EXPECT_TRUE(vec.get_allocator().is_device_accessible());
  }
}

TEST_F(PinnedMemoryTest, MakeHostVector)
{
  cudf::set_allocate_host_as_pinned_threshold(7);

  // allocate smaller than the threshold
  {
    auto const vec = cudf::detail::make_host_vector<int32_t>(1, cudf::get_default_stream());
    EXPECT_TRUE(vec.get_allocator().is_device_accessible());
  }

  // allocate the same size as the threshold
  {
    auto const vec = cudf::detail::make_host_vector<char>(7, cudf::get_default_stream());
    EXPECT_TRUE(vec.get_allocator().is_device_accessible());
  }

  // allocate larger than the threshold
  {
    auto const vec = cudf::detail::make_host_vector<int32_t>(2, cudf::get_default_stream());
    EXPECT_FALSE(vec.get_allocator().is_device_accessible());
  }
}

TEST_F(PinnedMemoryTest, HostSpan)
{
  auto test_ctors = [](auto&& vec) {
    auto const is_vec_device_accessible = vec.get_allocator().is_device_accessible();
    // Test conversion from a vector
    auto const span = host_span<int16_t>{vec};
    EXPECT_EQ(span.is_device_accessible(), is_vec_device_accessible);
    // Test conversion from host_span with different type
    auto const span_converted = host_span<int16_t const>{span};
    EXPECT_EQ(span_converted.is_device_accessible(), is_vec_device_accessible);
  };

  cudf::set_allocate_host_as_pinned_threshold(7);
  for (int i = 1; i < 10; i++) {
    // some iterations will use pinned memory, some will not
    test_ctors(cudf::detail::make_host_vector<int16_t>(i, cudf::get_default_stream()));
  }

  auto stream{cudf::get_default_stream()};

  // hostdevice vectors use pinned memory for the host side; test that host_span can be constructed
  // from a hostdevice_vector with correct device accessibility

  hostdevice_vector<int16_t> hd_vec(10, stream, cudf::get_current_device_resource_ref());
  auto const span = host_span<int16_t>{hd_vec};
  EXPECT_TRUE(span.is_device_accessible());

  // test host_view and operator[]
  {
    hostdevice_2dvector<int16_t> hd_2dvec(10, 10, stream, cudf::get_current_device_resource_ref());
    auto const span2d = hd_2dvec.host_view().flat_view();
    EXPECT_TRUE(span2d.is_device_accessible());

    auto const span2d_from_cast = host_2dspan<int16_t>{hd_2dvec};
    EXPECT_TRUE(span2d_from_cast.flat_view().is_device_accessible());

    auto const row_span = hd_2dvec[0];
    EXPECT_TRUE(row_span.is_device_accessible());
  }

  // test const versions of host_view and operator[]
  {
    hostdevice_2dvector<int16_t> const const_hd_2dvec(
      10, 10, stream, cudf::get_current_device_resource_ref());
    auto const const_span2d = const_hd_2dvec.host_view().flat_view();
    EXPECT_TRUE(const_span2d.is_device_accessible());

    auto const const_span2d_from_cast = host_2dspan<int16_t const>{const_hd_2dvec};
    EXPECT_TRUE(const_span2d_from_cast.flat_view().is_device_accessible());

    auto const const_row_span = const_hd_2dvec[0];
    EXPECT_TRUE(const_row_span.is_device_accessible());
  }

  // test hostdevice_span
  {
    hostdevice_span<int16_t> hd_span(hd_vec);
    EXPECT_TRUE(host_span<int16_t>{hd_span}.is_device_accessible());
  }
}

TEST_F(PinnedMemoryTest, HostDeviceVectorMemoryResources)
{
  auto const stream = cudf::test::get_default_stream();
  // With the integrated memory optimization, the device side aliases the pinned host buffer
  auto const device_bytes = [](std::size_t bytes) {
    return cudf::io::integrated_memory_optimization::is_enabled() ? 0 : bytes;
  };

  {
    auto harness = cudf::test::memory_resource_test_harness{};
    cudf::test::expect_api_uses_memory_resources(
      harness,
      [&](cudf::memory_resources mr) { return hostdevice_vector<int16_t>(10, stream, mr); },
      [&](auto const& result) { return device_bytes(result.size_bytes()); },
      [](auto const& result) { EXPECT_EQ(result.size(), 10); },
      {},
      stream);
  }

  {
    auto harness = cudf::test::memory_resource_test_harness{};
    cudf::test::expect_api_uses_memory_resources(
      harness,
      [&](cudf::memory_resources mr) { return hostdevice_2dvector<int16_t>(4, 5, stream, mr); },
      [&](auto const& result) { return device_bytes(result.size_bytes()); },
      [](auto const& result) {
        EXPECT_EQ(result.size().first, 4);
        EXPECT_EQ(result.size().second, 5);
      },
      {},
      stream);
  }
}

TEST_F(PinnedMemoryTest, AllocateSyncSynchronizesRecycledBlock)
{
  constexpr std::size_t size     = 4 * 1024 * 1024;
  constexpr int iterations       = 20;
  constexpr std::size_t fence_sz = rmm::CUDA_ALLOCATION_ALIGNMENT;

  // Mirror make_default_pinned_mr, including the default cap when only the initial
  // size is configured. A zero initial size can still grow with an explicit cap.
  auto const initial_size = []() -> std::size_t {
    if (auto const value = std::getenv("LIBCUDF_PINNED_POOL_SIZE"); value != nullptr) {
      return std::atol(value);
    }
    return std::min(rmm::available_device_memory().second / 200, std::size_t{64} * 1024 * 1024);
  }();
  auto const max_size = [initial_size]() -> std::size_t {
    if (auto const value = std::getenv("LIBCUDF_PINNED_POOL_MAX_SIZE"); value != nullptr) {
      return std::atol(value);
    }
    return initial_size * 16;
  }();

  // The first fence can pin an undersized initial block (or the first growth block).
  // Unless the working set fits up front, allow room for a separate contiguous block
  // so the allocation under test does not silently fall back to upstream memory.
  constexpr auto working_set  = size + 2 * fence_sz;
  auto const initial_capacity = rmm::align_up(initial_size, rmm::CUDA_ALLOCATION_ALIGNMENT);
  auto const max_capacity     = rmm::align_up(max_size, rmm::CUDA_ALLOCATION_ALIGNMENT);
  if (max_capacity < working_set || (initial_capacity < working_set && max_capacity < 2 * size)) {
    GTEST_SKIP() << "Pinned memory pool is disabled or too small for the recycling test";
  }

  auto mr           = cudf::get_pinned_memory_resource();
  auto const stream = cudf::get_default_stream();

  // Zero-byte synchronous calls are no-ops.
  EXPECT_EQ(mr.allocate_sync(0, rmm::CUDA_ALLOCATION_ALIGNMENT), nullptr);
  mr.deallocate_sync(nullptr, 0, rmm::CUDA_ALLOCATION_ALIGNMENT);

  // RAII guard returning a pinned allocation to the memory resource, either
  // through the synchronous or the stream-ordered deallocation path.
  struct allocation_guard {
    cuda::mr::host_device_resource_ref mr;
    cuda::stream_ref stream;
    void* ptr;
    std::size_t bytes;
    bool use_sync;

    allocation_guard(cuda::mr::host_device_resource_ref mr,
                     cuda::stream_ref stream,
                     void* ptr,
                     std::size_t bytes,
                     bool use_sync)
      : mr{mr}, stream{stream}, ptr{ptr}, bytes{bytes}, use_sync{use_sync}
    {
    }

    allocation_guard(allocation_guard const&)            = delete;
    allocation_guard& operator=(allocation_guard const&) = delete;

    ~allocation_guard() noexcept
    {
      if (ptr == nullptr) { return; }
      if (use_sync) {
        mr.deallocate_sync(ptr, bytes, rmm::CUDA_ALLOCATION_ALIGNMENT);
      } else {
        mr.deallocate(stream, ptr, bytes, rmm::CUDA_ALLOCATION_ALIGNMENT);
        try {
          cudf::detail::sync_stream(stream);
        } catch (...) {
        }
      }
    }

    void release() noexcept { ptr = nullptr; }
  };

  rmm::device_uvector<uint8_t> d_buf(size, stream);
  std::vector<uint8_t> observed(size);

  {
    // Isolate a reusable `size` block between two fence allocations so the pool's
    // free list deterministically recycles the same block even when earlier tests
    // already populated the default pinned pool.
    void* const pre_fence = mr.allocate(stream, fence_sz, rmm::CUDA_ALLOCATION_ALIGNMENT);
    allocation_guard pre_fence_guard{mr, stream, pre_fence, fence_sz, false};

    void* const warmup = mr.allocate(stream, size, rmm::CUDA_ALLOCATION_ALIGNMENT);
    allocation_guard warmup_guard{mr, stream, warmup, size, false};

    void* const post_fence = mr.allocate(stream, fence_sz, rmm::CUDA_ALLOCATION_ALIGNMENT);
    allocation_guard post_fence_guard{mr, stream, post_fence, fence_sz, false};

    cudf::detail::sync_stream(stream);
    mr.deallocate(stream, warmup, size, rmm::CUDA_ALLOCATION_ALIGNMENT);
    warmup_guard.release();

    // Drain any higher-priority free-list blocks (such as the initial pool remainder on
    // cudaStreamLegacy when `stream` is a remapped or per-thread default stream) until
    // `allocate_sync` deterministically recycles `warmup` from `stream`.
    std::deque<allocation_guard> drain_guards;
    auto const max_drain = std::max<std::size_t>(1, max_capacity / size);
    bool reached_warmup  = false;
    for (std::size_t drain = 0; drain < max_drain; ++drain) {
      void* const probe = mr.allocate_sync(size, rmm::CUDA_ALLOCATION_ALIGNMENT);
      ASSERT_NE(probe, nullptr);
      if (probe == warmup) {
        mr.deallocate(stream, probe, size, rmm::CUDA_ALLOCATION_ALIGNMENT);
        reached_warmup = true;
        break;
      }
      drain_guards.emplace_back(mr, stream, probe, size, false);
    }
    ASSERT_TRUE(reached_warmup)
      << "Failed to isolate recycled block on the default stream for allocate_sync";

    for (int i = 0; i < iterations; ++i) {
      uint8_t const old_byte  = static_cast<uint8_t>('A' + (i % 26));
      uint8_t const repl_byte = static_cast<uint8_t>('a' + (i % 26));

      // Async producer: fill a pooled block on the CPU, queue an H2D copy that
      // reads it, then return it to the pool on the same stream.
      void* const h1 = mr.allocate(stream, size, rmm::CUDA_ALLOCATION_ALIGNMENT);
      allocation_guard h1_guard{mr, stream, h1, size, false};
      cudf::detail::sync_stream(stream);
      std::memset(h1, old_byte, size);
      cudf::detail::cuda_memcpy_async(
        cudf::device_span<uint8_t>{d_buf},
        host_span<uint8_t const>{static_cast<uint8_t const*>(h1), size, true},
        stream);
      mr.deallocate(stream, h1, size, rmm::CUDA_ALLOCATION_ALIGNMENT);
      h1_guard.release();

      // Synchronous consumer: the recycled block must not be handed out before
      // the in-flight H2D copy above has completed.
      void* const h2 = mr.allocate_sync(size, rmm::CUDA_ALLOCATION_ALIGNMENT);
      allocation_guard h2_guard{mr, stream, h2, size, false};
      ASSERT_NE(h2, nullptr);
      ASSERT_EQ(h2, h1)
        << "Expected allocate_sync to recycle the block released on the default stream (iteration "
        << i << ")";

      // Overwrite the recycled block from the CPU with no manual stream sync.
      std::memset(static_cast<uint8_t*>(h2) + (size - 4096), repl_byte, 4096);
      std::memset(h2, repl_byte, size);

      cudf::detail::cuda_memcpy(
        host_span<uint8_t>{observed}, cudf::device_span<uint8_t const>{d_buf}, stream);
      ASSERT_TRUE(std::ranges::all_of(observed, [old_byte](uint8_t b) { return b == old_byte; }))
        << "Corrupted H2D transfer on iteration " << i;

      // Queue a fresh copy into the pinned block and return it to the default
      // stream's free list so the next iteration recycles it through allocate_sync.
      cudf::detail::cuda_memcpy_async(host_span<uint8_t>{static_cast<uint8_t*>(h2), size, true},
                                      cudf::device_span<uint8_t const>{d_buf},
                                      stream);
      mr.deallocate(stream, h2, size, rmm::CUDA_ALLOCATION_ALIGNMENT);
      h2_guard.release();
    }
  }

  // Verify deallocate_sync waits for pending default-stream work on a pooled block.
  // The half-size block cannot satisfy a future `size` allocate_sync from the sync
  // stream's free list, keeping --gtest_repeat runs on the recycling path above.
  {
    constexpr std::size_t dealloc_size = size / 2;
    void* const h = mr.allocate_sync(dealloc_size, rmm::CUDA_ALLOCATION_ALIGNMENT);
    allocation_guard h_guard{mr, stream, h, dealloc_size, true};
    ASSERT_NE(h, nullptr);
    cudf::detail::cuda_memcpy_async(
      host_span<uint8_t>{static_cast<uint8_t*>(h), dealloc_size, true},
      cudf::device_span<uint8_t const>{d_buf.data(), dealloc_size},
      stream);
    cuda::event const copy_done{stream};
    mr.deallocate_sync(h, dealloc_size, rmm::CUDA_ALLOCATION_ALIGNMENT);
    h_guard.release();
    ASSERT_TRUE(copy_done.is_done()) << "D2H copy still pending after deallocate_sync";
  }
}

TEST_F(PinnedMemoryTest, AllocateSyncDoesNotDrainDefaultStream)
{
  auto mr                   = cudf::get_pinned_memory_resource();
  auto const default_stream = cudf::get_default_stream();

  // Small enough that it can never satisfy the 4 MiB recycling test from the sync
  // stream's free list, even under --gtest_shuffle.
  constexpr std::size_t alloc_size = 64 * 1024;

  // Warm up the sync-stream path once while the default stream is idle.
  void* const warmup = mr.allocate_sync(alloc_size, rmm::CUDA_ALLOCATION_ALIGNMENT);
  ASSERT_NE(warmup, nullptr);
  mr.deallocate_sync(warmup, alloc_size, rmm::CUDA_ALLOCATION_ALIGNMENT);
  cudf::detail::sync_stream(default_stream);

  struct stream_gate {
    std::mutex mutex;
    std::condition_variable cv;
    bool started{false};
    bool release{false};
  };

  stream_gate gate;

  // Releases the gate and drains the default stream before `gate` is destroyed so
  // the queued host callback can never dangle or deadlock.
  struct gate_guard {
    stream_gate* gate;
    cuda::stream_ref stream;

    gate_guard(stream_gate* gate, cuda::stream_ref stream) : gate{gate}, stream{stream} {}

    gate_guard(gate_guard const&)            = delete;
    gate_guard& operator=(gate_guard const&) = delete;

    ~gate_guard() noexcept
    {
      {
        std::lock_guard lock{gate->mutex};
        gate->release = true;
      }
      gate->cv.notify_all();
      try {
        cudf::detail::sync_stream(stream);
      } catch (...) {
      }
    }
  };
  gate_guard const guard{&gate, default_stream};

  auto const block_stream = [](void* data) {
    auto* g = static_cast<stream_gate*>(data);
    std::unique_lock lock{g->mutex};
    g->started = true;
    g->cv.notify_all();
    g->cv.wait_for(lock, std::chrono::milliseconds{500}, [g] { return g->release; });
  };

  // Queue a blocking host callback on the default stream; it holds the stream (and
  // any work recorded after it) until `gate.release` is set or the timeout fires.
  CUDF_CUDA_TRY(cudaLaunchHostFunc(default_stream.get(), block_stream, &gate));
  cuda::event const default_work_done{default_stream};

  {
    std::unique_lock lock{gate.mutex};
    ASSERT_TRUE(gate.cv.wait_for(lock, std::chrono::seconds{5}, [&gate] { return gate.started; }))
      << "Timed out waiting for the default-stream host callback to start";
  }

  // allocate_sync must return while unrelated default-stream work is still blocked.
  void* const ptr = mr.allocate_sync(alloc_size, rmm::CUDA_ALLOCATION_ALIGNMENT);
  ASSERT_NE(ptr, nullptr);
  EXPECT_FALSE(default_work_done.is_done())
    << "allocate_sync unexpectedly drained unrelated work on the default stream";

  {
    std::lock_guard lock{gate.mutex};
    gate.release = true;
  }
  gate.cv.notify_all();
  cudf::detail::sync_stream(default_stream);
  EXPECT_TRUE(default_work_done.is_done());
  mr.deallocate_sync(ptr, alloc_size, rmm::CUDA_ALLOCATION_ALIGNMENT);
}
