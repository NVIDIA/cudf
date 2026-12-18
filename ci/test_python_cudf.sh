#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

RUN_PYLIBCUDF_TESTS="${RUN_PYLIBCUDF_TESTS:-true}"
RUN_CUDF_TESTS="${RUN_CUDF_TESTS:-true}"
RUN_CUDF_BENCHMARK_TESTS="${RUN_CUDF_BENCHMARK_TESTS:-true}"
RUN_DASK_CUDF_TESTS="${RUN_DASK_CUDF_TESTS:-false}"
RUN_CUDF_STREAMING_TESTS="${RUN_CUDF_STREAMING_TESTS:-false}"

pylibcudf_timeout=10m
cudf_timeout=20m
if [[ ${RAPIDS_BUILD_TYPE:-} == pull-request ]]; then
  pylibcudf_timeout=5m
  cudf_timeout=15m
fi

# Support invoking test_python_cudf.sh outside the script directory
cd "$(dirname "$(realpath "${BASH_SOURCE[0]}")")"/../

EXITCODE=0
trap "EXITCODE=1" ERR

if [[ "${RUN_PYLIBCUDF_TESTS}" == "true" || "${RUN_CUDF_TESTS}" == "true" || "${RUN_CUDF_BENCHMARK_TESTS}" == "true" ]]; then
  export CONDA_ENV_NAME="test"
  source ./ci/test_python_common.sh test_python_pylibcudf test_python_cudf

  rapids-logger "Check GPU usage"
  nvidia-smi
  rapids-print-env
  set +e

  if [[ "${RUN_PYLIBCUDF_TESTS}" == "true" ]]; then
    rapids-logger "pytest pylibcudf"
    timeout "${pylibcudf_timeout}" ./ci/run_pylibcudf_pytests.sh \
      --junitxml="${RAPIDS_TESTS_DIR}/junit-pylibcudf.xml" \
      --numprocesses=8 \
      --dist=worksteal \
      --cov-config=.coveragerc \
      --cov=pylibcudf \
      --cov-report=xml:"${RAPIDS_COVERAGE_DIR}/pylibcudf-coverage.xml" \
      --cov-report=term \
      --durations=50 --durations-min=1
  fi

  if [[ "${RUN_CUDF_TESTS}" == "true" ]]; then
    rapids-logger "pytest cudf"
    timeout "${cudf_timeout}" ./ci/run_cudf_pytests.sh \
      --junitxml="${RAPIDS_TESTS_DIR}/junit-cudf.xml" \
      --numprocesses=8 \
      --dist=worksteal \
      --cov-config=../.coveragerc \
      --cov=cudf \
      --cov-report=xml:"${RAPIDS_COVERAGE_DIR}/cudf-coverage.xml" \
      --cov-report=term \
      --durations=50 --durations-min=1
  fi

  # Run benchmarks with both cudf and pandas to ensure compatibility is maintained.
  # Benchmarks are run in DEBUG_ONLY mode, meaning that only small data sizes are used.
  # Therefore, these runs only verify that benchmarks are valid.
  # They do not generate meaningful performance measurements.

  if [[ "${RUN_CUDF_BENCHMARK_TESTS}" == "true" ]]; then
    rapids-logger "pytest for cudf benchmarks"
    timeout 10m ./ci/run_cudf_pytest_benchmarks.sh \
      --benchmark-disable \
      --numprocesses=8 \
      --dist=worksteal \
      --cov-config=.coveragerc \
      --cov=cudf \
      --cov-report=xml:"${RAPIDS_COVERAGE_DIR}/cudf-benchmark-coverage.xml" \
      --cov-report=term \
      --durations=50 --durations-min=1

    rapids-logger "pytest for cudf benchmarks using pandas"
    timeout 15m ./ci/run_cudf_pandas_pytest_benchmarks.sh \
      --benchmark-disable \
      --numprocesses=8 \
      --dist=worksteal \
      --cov-config=.coveragerc \
      --cov=cudf \
      --cov-report=xml:"${RAPIDS_COVERAGE_DIR}/cudf-benchmark-pandas-coverage.xml" \
      --cov-report=term \
      --durations=50 --durations-min=1
  fi
fi

if [[ "${RUN_DASK_CUDF_TESTS}" == "true" || "${RUN_CUDF_STREAMING_TESTS}" == "true" ]]; then
  # Use a separate env so test_python_other (e.g. deltalake/pyarrow) does not
  # conflict with test_python_cudf's oldest-deps pins.
  export CONDA_ENV_NAME="test-other"
  source ./ci/test_python_common.sh test_python_other

  rapids-logger "Check GPU usage"
  nvidia-smi
  rapids-print-env
  set +e

  if [[ "${RUN_DASK_CUDF_TESTS}" == "true" ]]; then
    rapids-logger "pytest dask_cudf"
    timeout 30m ./ci/run_dask_cudf_pytests.sh \
      --junitxml="${RAPIDS_TESTS_DIR}/junit-dask-cudf.xml" \
      --numprocesses=8 \
      --dist=worksteal \
      --cov-config=../.coveragerc \
      --cov=dask_cudf \
      --cov-report=xml:"${RAPIDS_COVERAGE_DIR}/dask-cudf-coverage.xml" \
      --cov-report=term \
      --durations=50 --durations-min=1
  fi

  if [[ "${RUN_CUDF_STREAMING_TESTS}" == "true" ]]; then
    rapids-logger "pytest cudf_streaming"
    timeout 30m ./ci/run_cudf_streaming_pytests.sh \
      --junitxml="${RAPIDS_TESTS_DIR}/junit-cudf-streaming.xml" \
      --durations=50 --durations-min=1
  fi
fi

rapids-logger "Test script exiting with value: $EXITCODE"
exit ${EXITCODE}
