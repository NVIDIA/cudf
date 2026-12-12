#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

# shellcheck source=ci/build_conda_common.sh
source ./ci/build_conda_common.sh

trap 'cleanup_builds' EXIT

PARALLEL_OUTPUT_DIR="${RAPIDS_CONDA_BLD_OUTPUT_DIR}-parallel"
# These package builds are independent. Isolate their writable channels during the
# parallel builds, then merge them into the single artifact downstream expects.
builds=()
for package in cudf dask-cudf cudf-polars custreamz; do
  run_logged_build "${package}-parallel-build.log" \
    build_conda_package "${package}" "${PARALLEL_OUTPUT_DIR}/${package}" &
  builds+=("$!" "${package}-parallel-build.log")
done
wait_for_builds "${builds[@]}"
collect_conda_packages "${RAPIDS_CONDA_BLD_OUTPUT_DIR}" "${PARALLEL_OUTPUT_DIR}"/*

RAPIDS_PACKAGE_NAME="$(rapids-artifact-name conda_python cudf cudf --pure --arch any --cuda "$RAPIDS_CUDA_VERSION")"
export RAPIDS_PACKAGE_NAME

record_package_artifact cudf "${RAPIDS_CONDA_BLD_OUTPUT_DIR}" "${RAPIDS_PACKAGE_NAME}"
