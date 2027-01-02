#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

RUN_DASK_CUDF_TESTS="${RUN_DASK_CUDF_TESTS:-true}"
RUN_CUDF_STREAMING_TESTS="${RUN_CUDF_STREAMING_TESTS:-true}"

# Support invoking test_python_cudf.sh outside the script directory
cd "$(dirname "$(realpath "${BASH_SOURCE[0]}")")"/../

# Common setup steps shared by Python test jobs
source ./ci/test_python_common.sh test_python_other
source ./ci/utils/cuda_mps.sh

rapids-logger "Check GPU usage"
nvidia-smi
rapids-print-env
EXITCODE=0
trap "EXITCODE=1" ERR
set +e

if [[ "${RUN_DASK_CUDF_TESTS}" == "true" ]]; then
  start_cuda_mps
  rapids-logger "pytest dask_cudf"
  timeout 10m ./ci/run_dask_cudf_pytests.sh \
    --junitxml="${RAPIDS_TESTS_DIR}/junit-dask-cudf.xml" \
    --numprocesses=8 \
    --dist=worksteal \
    --cov-config=../.coveragerc \
    --cov=dask_cudf \
    --cov-report=xml:"${RAPIDS_COVERAGE_DIR}/dask-cudf-coverage.xml" \
    --cov-report=term \
    --durations=50 \
    --durations-min=1
fi

# Stop MPS before distributed MPI/UCXX streaming tests to avoid interfering with multi-rank setup.
stop_cuda_mps

if [[ "${RUN_CUDF_STREAMING_TESTS}" == "true" ]]; then
  rapids-logger "pytest cudf_streaming"
  timeout 5m ./ci/run_cudf_streaming_pytests.sh \
    --junitxml="${RAPIDS_TESTS_DIR}/junit-cudf-streaming.xml" \
    --durations=50 \
    --durations-min=1
fi

rapids-logger "Test script exiting with value: $EXITCODE"
exit ${EXITCODE}
