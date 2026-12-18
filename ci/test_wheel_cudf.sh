#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

source rapids-init-pip
source rapids-init-uv

RAPIDS_PY_CUDA_SUFFIX="$(rapids-wheel-ctk-name-gen "${RAPIDS_CUDA_VERSION}")"
RUN_PYLIBCUDF_TESTS="${RUN_PYLIBCUDF_TESTS:-true}"
RUN_CUDF_TESTS="${RUN_CUDF_TESTS:-true}"
RUN_CUDF_STREAMING_TESTS="${RUN_CUDF_STREAMING_TESTS:-true}"
RUN_DASK_CUDF_TESTS="${RUN_DASK_CUDF_TESTS:-false}"
RUN_CUDF_PANDAS_UNIT_TESTS="${RUN_CUDF_PANDAS_UNIT_TESTS:-false}"

# uv's shared cache reuses the nightly wheel across the isolated test environments.
CUPY_NIGHTLY="${CUPY_NIGHTLY:-false}"
CUPY_NIGHTLY_UV_ARGS=()
CUDA_MAJOR="${RAPIDS_CUDA_VERSION%%.*}"
if [[ "${CUPY_NIGHTLY}" == "true" ]]; then
  # Keep the RAPIDS nightly index and any caller-provided indexes.
  export UV_EXTRA_INDEX_URL="${UV_EXTRA_INDEX_URL} ${NV_GHA_RUNNERS_PYPI_ANACONDA_CACHE_URL:-https://pypi.anaconda.org}/scientific-python-nightly-wheels/simple/"
  CUPY_NIGHTLY_UV_ARGS=(
    --prerelease-package "cupy-cuda${CUDA_MAJOR}x=allow"
    --upgrade-package "cupy-cuda${CUDA_MAJOR}x"
    "cupy-cuda${CUDA_MAJOR}x>=0.0.0a0"
  )
fi

check_cupy_nightly() {
  if [[ "${CUPY_NIGHTLY}" == "true" ]]; then
    # A compatible stable release must not silently replace the nightly coverage.
    python - "${CUDA_MAJOR}" <<'PY'
from importlib.metadata import version
import sys

from packaging.version import Version

installed = version(f"cupy-cuda{sys.argv[1]}x")
if not Version(installed).is_prerelease:
    raise RuntimeError(f"Expected nightly CuPy, installed {installed}")
PY
  fi
}

pylibcudf_timeout=10m
cudf_timeout=20m
if [[ ${RAPIDS_BUILD_TYPE:-} == pull-request ]]; then
  pylibcudf_timeout=5m
  cudf_timeout=15m
fi

# Download the wheel artifacts built in the previous steps.
LIBCUDF_WHEELHOUSE=$(rapids-download-from-github "$(rapids-artifact-name wheel_cpp libcudf cudf --cuda "$RAPIDS_CUDA_VERSION")")
PYLIBCUDF_WHEELHOUSE=$(rapids-download-from-github "$(rapids-artifact-name wheel_python pylibcudf cudf --stable --cuda "$RAPIDS_CUDA_VERSION")")

if [[ "${RUN_PYLIBCUDF_TESTS}" == "true" || "${RUN_CUDF_TESTS}" == "true" ]]; then
  # Generate constraints (possibly pinning to oldest support versions of dependencies).
  rapids-generate-pip-constraints py_test_cudf "${PIP_CONSTRAINT}"

  if [[ "${RUN_PYLIBCUDF_TESTS}" == "true" ]]; then
    rapids-logger "Install libcudf and verify its runtime dependencies in a virtual environment"

    uv venv --python "$(command -v python)" libcudf-env
    . libcudf-env/bin/activate

    rapids-uv-pip install \
      --constraint "${PIP_CONSTRAINT}" \
      "$(echo "${LIBCUDF_WHEELHOUSE}"/libcudf_"${RAPIDS_PY_CUDA_SUFFIX}"*.whl)"
    python -c "import libcudf; assert libcudf.load_library() is not None"
    deactivate

    # To test pylibcudf without its optional dependencies, we create a virtual environment.
    uv venv --python "$(command -v python)" pylibcudf-env
    . pylibcudf-env/bin/activate

    rapids-logger "Install pylibcudf and its basic dependencies"

    # Notes:
    #
    #   * echo to expand wildcard before adding `[test]` requires for the installer
    #   * just providing --constraint="${PIP_CONSTRAINT}" to be explicit, and because
    #     that environment variable is ignored if any other --constraint are passed via the CLI
    #
    rapids-uv-pip install \
      --constraint "${PIP_CONSTRAINT}" \
      "${CUPY_NIGHTLY_UV_ARGS[@]}" \
      "$(echo "${LIBCUDF_WHEELHOUSE}"/libcudf_"${RAPIDS_PY_CUDA_SUFFIX}"*.whl)" \
      "$(echo "${PYLIBCUDF_WHEELHOUSE}"/pylibcudf_"${RAPIDS_PY_CUDA_SUFFIX}"*.whl)[test]"

    check_cupy_nightly

    rapids-logger "pytest pylibcudf without optional dependencies"
    pushd python/pylibcudf/tests
    timeout "${pylibcudf_timeout}" python -m pytest \
      --cache-clear \
      --numprocesses=8 \
      --dist=worksteal \
      .
    popd

    deactivate
  fi

  if [[ "${RUN_CUDF_TESTS}" == "true" ]]; then
    CUDF_WHEELHOUSE=$(rapids-download-from-github "$(rapids-artifact-name wheel_python cudf cudf --pure --arch any --cuda "$RAPIDS_CUDA_VERSION")")

    RESULTS_DIR=${RAPIDS_TESTS_DIR:-"$(mktemp -d)"}
    RAPIDS_TESTS_DIR=${RAPIDS_TESTS_DIR:-"${RESULTS_DIR}/test-results"}/
    mkdir -p "${RAPIDS_TESTS_DIR}"

    rapids-logger "Install cudf, pylibcudf, and test requirements"

    rapids-uv-pip install \
      --constraint "${PIP_CONSTRAINT}" \
      "${CUPY_NIGHTLY_UV_ARGS[@]}" \
      "$(echo "${CUDF_WHEELHOUSE}"/cudf_"${RAPIDS_PY_CUDA_SUFFIX}"*.whl)[test]" \
      "$(echo "${LIBCUDF_WHEELHOUSE}"/libcudf_"${RAPIDS_PY_CUDA_SUFFIX}"*.whl)" \
      "$(echo "${PYLIBCUDF_WHEELHOUSE}"/pylibcudf_"${RAPIDS_PY_CUDA_SUFFIX}"*.whl)[test, pyarrow, numpy]"

    check_cupy_nightly

    if [[ "${RUN_PYLIBCUDF_TESTS}" == "true" ]]; then
      rapids-logger "pytest pylibcudf"
      pushd python/pylibcudf/tests
      timeout "${pylibcudf_timeout}" python -m pytest \
        --cache-clear \
        --numprocesses=8 \
        --dist=worksteal \
        .
      popd
    fi

    rapids-logger "pytest cudf"
    pushd python/cudf/cudf/tests
    timeout "${cudf_timeout}" python -m pytest \
      --cache-clear \
      --junitxml="${RAPIDS_TESTS_DIR}/junit-cudf.xml" \
      --numprocesses=8 \
      --dist=worksteal \
      .
    popd
  fi
fi

if [[ "${RUN_CUDF_STREAMING_TESTS}" == "true" ]]; then
  CUDF_STREAMING_WHEELHOUSE=$(rapids-download-from-github "$(rapids-artifact-name wheel_python cudf-streaming cudf --stable --cuda "$RAPIDS_CUDA_VERSION")")
  LIBCUDF_STREAMING_WHEELHOUSE=$(rapids-download-from-github "$(rapids-artifact-name wheel_cpp libcudf-streaming cudf --cuda "$RAPIDS_CUDA_VERSION")")

  # Generate constraints (possibly pinning to oldest support versions of dependencies).
  rapids-generate-pip-constraints py_test_cudf_streaming "${PIP_CONSTRAINT}"

  rapids-logger "Install libcudf_streaming and verify its runtime dependencies in a virtual environment"

  uv venv --python "$(command -v python)" libcudf-streaming-env
  . libcudf-streaming-env/bin/activate

  rapids-uv-pip install \
    --constraint "${PIP_CONSTRAINT}" \
    "$(echo "${LIBCUDF_STREAMING_WHEELHOUSE}"/libcudf_streaming_"${RAPIDS_PY_CUDA_SUFFIX}"*.whl)" \
    "$(echo "${LIBCUDF_WHEELHOUSE}"/libcudf_"${RAPIDS_PY_CUDA_SUFFIX}"*.whl)"
  python -c "import libcudf_streaming; assert libcudf_streaming.load_library() is not None"
  deactivate

  rapids-logger "Install cudf_streaming and its dependencies"

  uv venv --python "$(command -v python)" cudf-streaming-env
  . cudf-streaming-env/bin/activate

  rapids-uv-pip install \
    --constraint "${PIP_CONSTRAINT}" \
    "${CUPY_NIGHTLY_UV_ARGS[@]}" \
    "$(echo "${CUDF_STREAMING_WHEELHOUSE}"/cudf_streaming_"${RAPIDS_PY_CUDA_SUFFIX}"*.whl)[test]" \
    "$(echo "${LIBCUDF_STREAMING_WHEELHOUSE}"/libcudf_streaming_"${RAPIDS_PY_CUDA_SUFFIX}"*.whl)" \
    "$(echo "${LIBCUDF_WHEELHOUSE}"/libcudf_"${RAPIDS_PY_CUDA_SUFFIX}"*.whl)" \
    "$(echo "${PYLIBCUDF_WHEELHOUSE}"/pylibcudf_"${RAPIDS_PY_CUDA_SUFFIX}"*.whl)"

  check_cupy_nightly

  rapids-logger "pytest cudf_streaming"
  pushd python/cudf_streaming/cudf_streaming/tests
  EXITCODE=0
  timeout 5m python -m pytest \
    --cache-clear \
    --numprocesses=8 \
    --dist=worksteal \
    . || EXITCODE=$?

  # Exit code 5 means no tests were collected (all skipped); acceptable when
  # communicator support (MPI/UCXX) is unavailable in the wheel test environment.
  if [ ${EXITCODE} -ne 0 ] && [ ${EXITCODE} -ne 5 ]; then
    exit ${EXITCODE}
  fi
  if [ ${EXITCODE} -eq 5 ]; then
    rapids-logger "No cudf_streaming tests were collected; accepting exit code 5"
  fi
  popd

  deactivate
fi

if [[ "${RUN_DASK_CUDF_TESTS}" == "true" && "$(arch)" == "x86_64" ]]; then
  DASK_CUDF_WHEELHOUSE=$(rapids-download-from-github "$(rapids-artifact-name wheel_python dask-cudf cudf --pure --arch any --cuda "$RAPIDS_CUDA_VERSION")")
  if [[ -z "${CUDF_WHEELHOUSE:-}" ]]; then
    CUDF_WHEELHOUSE=$(rapids-download-from-github "$(rapids-artifact-name wheel_python cudf cudf --pure --arch any --cuda "$RAPIDS_CUDA_VERSION")")
  fi

  RESULTS_DIR=${RAPIDS_TESTS_DIR:-"$(mktemp -d)"}
  RAPIDS_TESTS_DIR=${RAPIDS_TESTS_DIR:-"${RESULTS_DIR}/test-results"}/
  mkdir -p "${RAPIDS_TESTS_DIR}"

  rapids-generate-pip-constraints py_test_dask_cudf "${PIP_CONSTRAINT}"

  rapids-logger "Install dask_cudf, cudf, pylibcudf, and test requirements"
  uv venv --python "$(command -v python)" dask-cudf-env
  . dask-cudf-env/bin/activate

  rapids-uv-pip install \
    --constraint "${PIP_CONSTRAINT}" \
    "$(echo "${CUDF_WHEELHOUSE}"/cudf_"${RAPIDS_PY_CUDA_SUFFIX}"*.whl)" \
    "$(echo "${DASK_CUDF_WHEELHOUSE}"/dask_cudf_"${RAPIDS_PY_CUDA_SUFFIX}"*.whl)[test]" \
    "$(echo "${LIBCUDF_WHEELHOUSE}"/libcudf_"${RAPIDS_PY_CUDA_SUFFIX}"*.whl)" \
    "$(echo "${PYLIBCUDF_WHEELHOUSE}"/pylibcudf_"${RAPIDS_PY_CUDA_SUFFIX}"*.whl)"

  rapids-logger "pytest dask_cudf"
  pushd python/dask_cudf/dask_cudf
  timeout 15m python -m pytest \
    --junitxml="${RAPIDS_TESTS_DIR}/junit-dask-cudf.xml" \
    --numprocesses=8 \
    --dist=worksteal \
    .
  popd

  deactivate
fi

if [[ "${RUN_CUDF_PANDAS_UNIT_TESTS}" == "true" ]]; then
  if [[ -z "${CUDF_WHEELHOUSE:-}" ]]; then
    CUDF_WHEELHOUSE=$(rapids-download-from-github "$(rapids-artifact-name wheel_python cudf cudf --pure --arch any --cuda "$RAPIDS_CUDA_VERSION")")
  fi
  export LIBCUDF_WHEELHOUSE PYLIBCUDF_WHEELHOUSE CUDF_WHEELHOUSE

  rapids-logger "Run cudf.pandas unit tests"
  uv venv --python "$(command -v python)" cudf-pandas-env
  . cudf-pandas-env/bin/activate
  ./ci/cudf_pandas_scripts/run_tests.sh
  deactivate
fi
