#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

# shellcheck source=ci/build_wheel_common.sh
source ./ci/build_wheel_common.sh

# Build the benchmark wheels in their own job, so a failure here does not block the
# publication of the other pure-Python wheels.

SCCACHE_SERVER_PORT=4227 run_logged_build cudf-benchmarks-parallel-build.log \
  build_noarch_wheel cudf_benchmarks cudf-benchmarks python/cudf_benchmarks 1M &
benchmarks_pid=$!
# The CPU wheel is CUDA-agnostic: build it once, on the newest CUDA major, so the nightly
# publish does not upload identical files from several matrix entries.
cpu_args=()
if [[ "${RAPIDS_CUDA_VERSION%%.*}" == "13" ]]; then
  SCCACHE_SERVER_PORT=4228 run_logged_build cudf-benchmarks-cpu-parallel-build.log \
    build_noarch_wheel cudf_benchmarks_cpu cudf-benchmarks-cpu python/cudf_benchmarks_cpu 1M &
  cpu_args=("$!" cudf-benchmarks-cpu-parallel-build.log)
fi
# ``${cpu_args[@]+"${cpu_args[@]}"}`` expands to nothing when the array is empty. Before bash
# 4.4, expanding an empty array is an "unbound variable" error under ``set -u``.
wait_for_builds "${benchmarks_pid}" cudf-benchmarks-parallel-build.log ${cpu_args[@]+"${cpu_args[@]}"}
