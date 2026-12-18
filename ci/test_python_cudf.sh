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
OTHER_ENV_PID=""
OTHER_ENV_LOG=""
cleanup_other_env() {
  if [[ -n "${OTHER_ENV_PID}" ]]; then
    wait "${OTHER_ENV_PID}" 2>/dev/null || true
  fi
  if [[ -n "${OTHER_ENV_LOG}" ]]; then
    rm -f "${OTHER_ENV_LOG}"
  fi
}
trap 'cleanup_other_env' EXIT
trap "EXITCODE=1" ERR

if [[ "${RUN_PYLIBCUDF_TESTS}" == "true" || "${RUN_CUDF_TESTS}" == "true" || "${RUN_CUDF_BENCHMARK_TESTS}" == "true" ]]; then
  export CONDA_ENV_NAME="test"
  source ./ci/test_python_common.sh test_python_pylibcudf test_python_cudf

  # Overlap creating the separate test-other env with pylibcudf/cudf tests so
  # its solve/install time is hidden behind GPU test execution.
  if [[ "${RUN_DASK_CUDF_TESTS}" == "true" || "${RUN_CUDF_STREAMING_TESTS}" == "true" ]]; then
    OTHER_ENV_LOG=$(mktemp /tmp/conda-env-test-other.XXXXXX.log)
    (
      export CONDA_ENV_NAME="test-other"
      export CONDA_ACTIVATE="false"
      source ./ci/test_python_common.sh test_python_other
    ) > "${OTHER_ENV_LOG}" 2>&1 &
    OTHER_ENV_PID=$!
  fi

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
  if [[ -n "${OTHER_ENV_PID}" ]]; then
    rapids-logger "Waiting for background test-other conda env"
    set -e
    other_env_status=0
    wait "${OTHER_ENV_PID}" || other_env_status=$?
    OTHER_ENV_PID=""
    printf '::group::Create conda env test-other (exit %s)\n' "${other_env_status}"
    cat "${OTHER_ENV_LOG}"
    printf '::endgroup::\n'
    rm -f "${OTHER_ENV_LOG}"
    OTHER_ENV_LOG=""
    if (( other_env_status != 0 )); then
      exit "${other_env_status}"
    fi
    set +u
    conda activate test-other
    set -u
  else
    export CONDA_ENV_NAME="test-other"
    source ./ci/test_python_common.sh test_python_other
  fi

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
