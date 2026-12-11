#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

# shellcheck source=ci/build_wheel_common.sh
source ./ci/build_wheel_common.sh

trap 'cleanup_builds' EXIT

# Pure-Python wheels have no dependencies on each other, so this job can build
# them concurrently without the native wheel chain's prerequisite waits.
run_logged_build cudf-parallel-build.log \
  build_noarch_wheel cudf cudf python/cudf 5M &
cudf_pid=$!
run_logged_build dask-cudf-parallel-build.log \
  build_noarch_wheel dask_cudf dask-cudf python/dask_cudf 1M &
dask_pid=$!
run_logged_build cudf-polars-parallel-build.log \
  build_noarch_wheel cudf_polars cudf-polars python/cudf_polars 2M &
polars_pid=$!
wait_for_builds \
  "${cudf_pid}" cudf-parallel-build.log \
  "${dask_pid}" dask-cudf-parallel-build.log \
  "${polars_pid}" cudf-polars-parallel-build.log
