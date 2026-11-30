#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

# shellcheck source=ci/build_wheel_common.sh
source ./ci/build_wheel_common.sh

# Build pure-Python wheels independently of the non-noarch wheel chain.

SCCACHE_SERVER_PORT=4227 run_logged_build cudf-parallel-build.log \
  build_noarch_wheel cudf cudf python/cudf 5M &
cudf_pid=$!
SCCACHE_SERVER_PORT=4228 run_logged_build dask-cudf-parallel-build.log \
  build_noarch_wheel dask_cudf dask-cudf python/dask_cudf 1M &
dask_pid=$!
SCCACHE_SERVER_PORT=4229 run_logged_build cudf-polars-parallel-build.log \
  build_noarch_wheel cudf_polars cudf-polars python/cudf_polars 2M &
polars_pid=$!
SCCACHE_SERVER_PORT=4230 run_logged_build cudf-benchmarks-parallel-build.log \
  build_noarch_wheel cudf_benchmarks cudf-benchmarks python/cudf_benchmarks 1M &
benchmarks_pid=$!
# The CPU wheel is CUDA-agnostic: build it once, on the newest CUDA major, so the nightly
# publish does not upload identical files from several matrix entries.
cpu_args=()
if [[ "${RAPIDS_CUDA_VERSION%%.*}" == "13" ]]; then
  SCCACHE_SERVER_PORT=4231 run_logged_build cudf-benchmarks-cpu-parallel-build.log \
    build_noarch_wheel cudf_benchmarks_cpu cudf-benchmarks-cpu python/cudf_benchmarks_cpu 1M &
  cpu_args=("$!" cudf-benchmarks-cpu-parallel-build.log)
fi
wait_for_builds "${cudf_pid}" cudf-parallel-build.log "${dask_pid}" dask-cudf-parallel-build.log "${polars_pid}" cudf-polars-parallel-build.log "${benchmarks_pid}" cudf-benchmarks-parallel-build.log ${cpu_args[@]+"${cpu_args[@]}"}
