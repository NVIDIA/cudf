/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <benchmarks/fixture/nvbench_fixture.hpp>

#include <nvbench/main.cuh>

#include <set>
#include <string>
#include <vector>

namespace cudf {

// strip off the rmm_mode and cuio_host_mem parameters before passing the
// remaining arguments to nvbench::option_parser
void benchmark_arg_handler(std::vector<std::string>& args)
{
  std::vector<std::string> _cudf_tmp_args;

  for (std::size_t i = 0; i < args.size(); ++i) {
    std::string arg = args[i];
    if (arg == cudf::detail::rmm_mode_param) {
      i++;  // skip the next argument
    } else if (arg == cudf::detail::cuio_host_mem_param) {
      i++;  // skip the next argument
    } else {
      _cudf_tmp_args.push_back(arg);
    }
  }

  args = _cudf_tmp_args;
}

// collect the devices the selected benchmarks will run on (`-d`)
std::set<int> benchmark_devices(nvbench::option_parser const& parser)
{
  std::set<int> devices;
  for (auto const& bench : parser.get_benchmarks()) {
    for (auto const& device : bench->get_devices()) {
      devices.insert(device.get_id());
    }
  }
  return devices;
}

}  // namespace cudf

// Install arg handler
#undef NVBENCH_MAIN_CUSTOM_ARGS_HANDLER
#define NVBENCH_MAIN_CUSTOM_ARGS_HANDLER(args) cudf::benchmark_arg_handler(args)

// Global fixture setup:
#undef NVBENCH_MAIN_INITIALIZE_CUSTOM_POST
#define NVBENCH_MAIN_INITIALIZE_CUSTOM_POST(argc, argv) \
  [[maybe_unused]] auto env_state = cudf::nvbench_base_fixture(argc, argv);

// Install the memory resource on the devices the benchmarks will run on
#undef NVBENCH_MAIN_PARSE_CUSTOM_POST
#define NVBENCH_MAIN_PARSE_CUSTOM_POST(parser) \
  env_state.set_device_resources(cudf::benchmark_devices(parser))

// this declares/defines the main() function using the definitions above
NVBENCH_MAIN
