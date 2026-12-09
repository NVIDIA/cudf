/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf_test/memory_resource_utilities.hpp>

#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <rmm/error.hpp>
#include <rmm/mr/callback_memory_resource.hpp>

#include <cuda/memory_resource>
#include <cuda/stream>

#include <execinfo.h>
#include <unistd.h>

#include <cstddef>
#include <iostream>
#include <utility>

namespace cudf::test {

scoped_current_device_resource::scoped_current_device_resource(
  cuda::mr::any_device_resource resource)
  : _previous{cudf::set_current_device_resource(std::move(resource))}
{
}

scoped_current_device_resource::~scoped_current_device_resource()
{
  std::ignore = cudf::set_current_device_resource(std::move(_previous));
}

namespace {

void print_allocation_stacktrace()
{
  constexpr int max_frames = 64;
  void* frames[max_frames];
  int const nframes = ::backtrace(frames, max_frames);
  std::cerr << "Unexpected allocation from the current device resource. Callstack (" << nframes
            << " frames):\n";
  if (nframes > 0) { ::backtrace_symbols_fd(frames, nframes, STDERR_FILENO); }
  std::cerr.flush();
}

cuda::mr::any_resource<cuda::mr::device_accessible> make_poisoning_resource(
  cuda::mr::any_resource<cuda::mr::device_accessible> upstream)
{
  return rmm::mr::callback_memory_resource{
    [upstream](
      cuda::stream_ref stream, std::size_t bytes, std::size_t alignment, void*) mutable -> void* {
      auto ptr = upstream.allocate(stream, bytes, alignment);
      CUDF_CUDA_TRY(cudaMemsetAsync(ptr, poison_byte, bytes, stream.get()));
      return ptr;
    },
    [upstream](
      cuda::stream_ref stream, void* ptr, std::size_t bytes, std::size_t alignment, void*) mutable {
      CUDF_CUDA_TRY(cudaMemsetAsync(ptr, poison_byte, bytes, stream.get()));
      CUDF_CUDA_TRY(cudaStreamSynchronize(stream.get()));
      upstream.deallocate(stream, ptr, bytes, alignment);
    }};
}

}  // namespace

memory_resource_test_harness::memory_resource_test_harness(cuda::mr::device_resource_ref upstream,
                                                           temporary_memory_checks temporary_checks)
  : _setup_mr{upstream},
    _output_mr{upstream},
    _temporary_mr{
      temporary_checks == temporary_memory_checks::POISON
        ? make_poisoning_resource(cuda::mr::any_resource<cuda::mr::device_accessible>{upstream})
        : cuda::mr::any_resource<cuda::mr::device_accessible>{upstream}},
    _failing_mr{[](cuda::stream_ref, std::size_t, std::size_t, void*) -> void* {
                  print_allocation_stacktrace();
                  throw rmm::bad_alloc{"Unexpected allocation from the current device resource"};
                },
                [](cuda::stream_ref, void*, std::size_t, std::size_t, void*) {}}
{
}

rmm::mr::statistics_resource_adaptor& memory_resource_test_harness::setup_mr() noexcept
{
  return _setup_mr;
}

rmm::mr::statistics_resource_adaptor& memory_resource_test_harness::output_mr() noexcept
{
  return _output_mr;
}

rmm::mr::statistics_resource_adaptor& memory_resource_test_harness::temporary_mr() noexcept
{
  return _temporary_mr;
}

cudf::memory_resources memory_resource_test_harness::resources() noexcept
{
  return cudf::memory_resources{_output_mr, _temporary_mr};
}

scoped_current_device_resource memory_resource_test_harness::fail_on_current_device_resource_use()
{
  return scoped_current_device_resource{_failing_mr};
}

void memory_resource_test_harness::synchronize(cuda::stream_ref stream) const { stream.sync(); }

rmm::mr::statistics_resource_adaptor::counter
memory_resource_test_harness::expect_output_allocations_live(cuda::stream_ref stream) const
{
  synchronize(stream);
  auto const counter = _output_mr.get_bytes_counter();
  EXPECT_GT(counter.value, 0);
  return counter;
}

rmm::mr::statistics_resource_adaptor::counter
memory_resource_test_harness::expect_temporary_allocation_activity(cuda::stream_ref stream) const
{
  synchronize(stream);
  auto const counter = _temporary_mr.get_bytes_counter();
  EXPECT_GT(counter.total, 0);
  return counter;
}

rmm::mr::statistics_resource_adaptor::counter
memory_resource_test_harness::expect_temporary_allocations_released(cuda::stream_ref stream) const
{
  synchronize(stream);
  auto const counter = _temporary_mr.get_bytes_counter();
  EXPECT_EQ(counter.value, 0);
  return counter;
}

void memory_resource_test_harness::expect_resource_usage(std::size_t expected_output_bytes,
                                                         memory_resource_expectations expectations,
                                                         cuda::stream_ref stream) const
{
  synchronize(stream);
  auto const output_bytes    = _output_mr.get_bytes_counter();
  auto const temporary_bytes = _temporary_mr.get_bytes_counter();

  EXPECT_EQ(expected_output_bytes, static_cast<std::size_t>(output_bytes.value));
  if (expectations.output == output_allocation_expectation::EXACT) {
    EXPECT_EQ(expected_output_bytes, static_cast<std::size_t>(output_bytes.total));
  } else {
    EXPECT_GE(output_bytes.total, output_bytes.value);
  }

  EXPECT_EQ(temporary_bytes.value, 0);
  if (expectations.temporary == temporary_allocation_expectation::SOME) {
    EXPECT_GT(temporary_bytes.total, 0);
  } else {
    EXPECT_EQ(temporary_bytes.total, 0);
  }
}

void memory_resource_test_harness::expect_no_live_allocations(cuda::stream_ref stream) const
{
  synchronize(stream);
  EXPECT_EQ(_output_mr.get_bytes_counter().value, 0);
  EXPECT_EQ(_temporary_mr.get_bytes_counter().value, 0);
}

}  // namespace cudf::test
