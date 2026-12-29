/*
 * SPDX-FileCopyrightText: Copyright (c) 2021-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cudf/context.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/pinned_memory.hpp>

#include <kvikio/shim/cufile_h_wrapper.hpp>

#include <rmm/cuda_device.hpp>
#include <rmm/mr/arena_memory_resource.hpp>
#include <rmm/mr/cuda_async_memory_resource.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/managed_memory_resource.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <rmm/mr/pinned_host_memory_resource.hpp>
#include <rmm/mr/pool_memory_resource.hpp>

#include <cuda/memory_resource>

#include <dlfcn.h>

#include <set>
#include <string>

namespace cudf {

namespace detail {
static std::string rmm_mode_param{"--rmm_mode"};  ///< RMM mode command-line parameter name
static std::string cuio_host_mem_param{
  "--cuio_host_mem"};  ///< cuio host memory mode parameter name
}  // namespace detail

/**
 * Base fixture for cudf benchmarks using nvbench.
 *
 * Initializes the default memory resource to use the RMM async device resource.
 */
struct nvbench_base_fixture {
  inline auto make_cuda() { return rmm::mr::cuda_memory_resource{}; }

  inline auto make_pool()
  {
    return rmm::mr::pool_memory_resource{make_cuda(), rmm::percent_of_free_device_memory(50)};
  }

  inline auto make_async() { return rmm::mr::cuda_async_memory_resource{}; }

  inline auto make_managed() { return rmm::mr::managed_memory_resource{}; }

  inline auto make_arena() { return rmm::mr::arena_memory_resource{make_cuda()}; }

  inline auto make_managed_pool()
  {
    return rmm::mr::pool_memory_resource{make_managed(), rmm::percent_of_free_device_memory(50)};
  }

  inline cuda::mr::any_device_resource create_memory_resource(std::string const& mode)
  {
    if (mode == "cuda") return make_cuda();
    if (mode == "pool") return make_pool();
    if (mode == "async") return make_async();
    if (mode == "arena") return make_arena();
    if (mode == "managed") return make_managed();
    if (mode == "managed_pool") return make_managed_pool();
    CUDF_FAIL("Unknown rmm_mode parameter: " + mode +
              "\nExpecting: cuda, pool, async, arena, managed, or managed_pool");
  }

  inline cuda::mr::host_device_resource_ref make_cuio_host_pinned()
  {
    static std::shared_ptr<rmm::mr::pinned_host_memory_resource> mr =
      std::make_shared<rmm::mr::pinned_host_memory_resource>();
    return *mr;
  }

  inline cuda::mr::host_device_resource_ref create_cuio_host_memory_resource(
    std::string const& mode)
  {
    if (mode == "pinned") return make_cuio_host_pinned();
    if (mode == "pinned_pool") return cudf::get_pinned_memory_resource();
    CUDF_FAIL("Unknown cuio_host_mem parameter: " + mode + "\nExpecting: pinned or pinned_pool");
  }

  nvbench_base_fixture(int argc, char const* const* argv)
  {
    cudf::detail::initialize(cudf::detail::init_flags::ALL);

    for (int i = 1; i < argc - 1; ++i) {
      std::string arg = argv[i];
      if (arg == detail::rmm_mode_param) {
        i++;
        rmm_mode = argv[i];
      } else if (arg == detail::cuio_host_mem_param) {
        i++;
        cuio_host_mode = argv[i];
      }
    }

    std::cout << "RMM memory resource = " << rmm_mode << "\n";

    cudf::set_pinned_memory_resource(create_cuio_host_memory_resource(cuio_host_mode));
    std::cout << "CUIO host memory resource = " << cuio_host_mode << "\n";
  }

  /**
   * @brief Install the memory resource on each device the benchmarks will run on (`-d`)
   *
   * @param devices Device ids the benchmarks will run on
   */
  void set_device_resources(std::set<int> const& devices)
  {
    for (auto device : devices) {
      rmm::cuda_set_device_raii dev{rmm::cuda_device_id{device}};
      rmm::mr::set_per_device_resource(rmm::cuda_device_id{device},
                                       create_memory_resource(rmm_mode));
    }
    device_ids = devices;
  }

  // If the cuFile driver is still open when main returns, cuFile closes it in an exit handler,
  // after nvbench's cudaDeviceReset(), and segfaults (#17121). RTLD_NOLOAD: never load libcufile.
  static void close_cufile_driver() noexcept
  {
    void* lib = dlopen("libcufile.so.0", RTLD_NOW | RTLD_NOLOAD);
    if (lib == nullptr) { return; }
    auto close = reinterpret_cast<decltype(&cuFileDriverClose)>(dlsym(lib, "cuFileDriverClose"));
    if (close != nullptr) { close(); }
    dlclose(lib);
  }

  ~nvbench_base_fixture()
  {
    close_cufile_driver();

    // Ensure the pools are freed before the CUDA contexts are destroyed
    for (auto device : device_ids) {
      rmm::cuda_set_device_raii dev{rmm::cuda_device_id{device}};
      rmm::mr::reset_per_device_resource(rmm::cuda_device_id{device});
    }
    cudf::set_pinned_memory_resource(this->make_cuio_host_pinned());
  }

  std::set<int> device_ids;
  std::string rmm_mode{"async"};

  std::string cuio_host_mode{"pinned_pool"};
};

}  // namespace cudf
