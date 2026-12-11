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

#include <cstddef>
#include <numeric>
#include <vector>

namespace {

// Aligned 4 KiB blocks make it easy to confirm each copy landed in the right destination slice.
constexpr std::size_t kBlock = 4'096;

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
  EXPECT_NE(status, cudaSuccess);
  EXPECT_EQ(cudaStreamQuery(stream.get()), cudaSuccess);

  // Clear the sticky error from the failed async copy so later tests are unaffected.
  static_cast<void>(cudaGetLastError());
}

TEST_F(CudaMemcpyLegacyStreamTest, FallbackErrorDrainsEarlierPendingCopy)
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

TEST_F(CudaMemcpyLegacyStreamTest, SingleBufferErrorDrainsPriorPendingCopyOnStream)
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

CUDF_TEST_PROGRAM_MAIN()
