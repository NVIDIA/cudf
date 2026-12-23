#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

source rapids-init-pip
source rapids-init-uv
source ./ci/utils/cuda_mps.sh

rapids-logger "Download wheels"

RAPIDS_PY_CUDA_SUFFIX="$(rapids-wheel-ctk-name-gen "${RAPIDS_CUDA_VERSION}")"
LIBCUDF_WHEELHOUSE=$(rapids-download-from-github "$(rapids-artifact-name wheel_cpp libcudf cudf --cuda "$RAPIDS_CUDA_VERSION")")
PYLIBCUDF_WHEELHOUSE=$(rapids-download-from-github "$(rapids-artifact-name wheel_python pylibcudf cudf --stable --cuda "$RAPIDS_CUDA_VERSION")")
LIBCUDF_STREAMING_WHEELHOUSE=$(rapids-download-from-github "$(rapids-artifact-name wheel_cpp libcudf-streaming cudf --cuda "$RAPIDS_CUDA_VERSION")")
CUDF_STREAMING_WHEELHOUSE=$(rapids-download-from-github "$(rapids-artifact-name wheel_python cudf-streaming cudf --stable --cuda "$RAPIDS_CUDA_VERSION")")
CUDF_POLARS_WHEELHOUSE=$(rapids-download-from-github "$(rapids-artifact-name wheel_python cudf-polars cudf --pure --arch any --cuda "$RAPIDS_CUDA_VERSION")")

# generate constraints (possibly pinning to oldest support versions of dependencies)
rapids-generate-pip-constraints py_test_cudf_polars "${PIP_CONSTRAINT}"

rapids-logger "Install libcudf, pylibcudf and cudf_polars"

CUDF_INSTALL_ARGS=(
    --constraint "${PIP_CONSTRAINT}"
    "$(echo "${CUDF_POLARS_WHEELHOUSE}"/cudf_polars_"${RAPIDS_PY_CUDA_SUFFIX}"*.whl)[test]"
    "$(echo "${LIBCUDF_WHEELHOUSE}"/libcudf_"${RAPIDS_PY_CUDA_SUFFIX}"*.whl)"
    "$(echo "${PYLIBCUDF_WHEELHOUSE}"/pylibcudf_"${RAPIDS_PY_CUDA_SUFFIX}"*.whl)"
    "$(echo "${LIBCUDF_STREAMING_WHEELHOUSE}"/libcudf_streaming_"${RAPIDS_PY_CUDA_SUFFIX}"*.whl)"
    "$(echo "${CUDF_STREAMING_WHEELHOUSE}"/cudf_streaming_"${RAPIDS_PY_CUDA_SUFFIX}"*.whl)"
)

# notes:
#
#   * echo to expand wildcard before adding `[test]` requires for the installer
#   * just providing --constraint="${PIP_CONSTRAINT}" to be explicit, and because
#     that environment variable is ignored if any other --constraint are passed via the CLI
#
rapids-uv-pip install \
    "${CUDF_INSTALL_ARGS[@]}"

TAG=$(python -c 'import polars; print(f"py-{polars.__version__}")')
rapids-logger "Clone polars to ${TAG}"
git clone https://github.com/pola-rs/polars.git --branch "${TAG}" --depth 1

# Install requirements for running polars tests
rapids-logger "Install polars test requirements"

# We don't need to pick up dependencies from polars-nanook, so we remove it.
sed -i '/^polars-nanook$/d' polars/py-polars/requirements-dev.txt

# torch-tests are currently excluded from the cudf-polars test selection.
sed -i '/^torch$/d' polars/py-polars/requirements-ci.txt

rapids-uv-pip install \
    "${CUDF_INSTALL_ARGS[@]}" \
    -r polars/py-polars/requirements-dev.txt \
    -r polars/py-polars/requirements-ci.txt \
    "polars-iceberg>=0.1.0,<1.0.0" \
    "polars-database>=0.1.2,<1.0.0"

if [[ "${1:-}" == --coverage-comparison ]]; then
    CUDA_VERSION="${RAPIDS_CUDA_VERSION%.*}"

    # Every suite must measure this checkout, not an installed copy of the wheel.
    # The wheel's distribution name (cudf-polars-cu13 / -cu12) differs from the
    # editable install's (cudf-polars), so installing the editable alongside it
    # would leave both on sys.path and the site-packages copy would shadow the
    # checkout for suites that run outside python/cudf_polars.
    rapids-uv-pip uninstall "cudf-polars-${RAPIDS_PY_CUDA_SUFFIX}"

    rapids-uv-pip install --constraint "${PIP_CONSTRAINT}" \
        --config-settings="rapidsai.disable-cuda=true" \
        --config-settings="rapidsai.matrix-entry=cuda=${CUDA_VERSION};cuda_suffixed=true;use_cuda_wheels=true" \
        --editable "./python/cudf_polars[test,dask,ray]"

    exec ./ci/run_cudf_polars_coverage_comparison.sh
fi

# shellcheck disable=SC2317
function set_exitcode()
{
    EXITCODE=$?
}
EXITCODE=0
trap set_exitcode ERR
set +e

start_cuda_mps
rapids-logger "Run polars tests"
./ci/run_cudf_polars_polars_tests.sh "$@"

trap ERR
set -e

# PR CI runs a single unsharded polars test job, so summarize fallback diagnostics inline
# to avoid a separate runner. Nightly CI shards across multiple jobs and still aggregates
# reports in a dedicated summary job (see test.yaml).
if [[ "${CI:-false}" == "true" && "${RAPIDS_BUILD_TYPE:-}" == "pull-request" && -n "${RAPIDS_ARTIFACTS_DIR:-}" ]]; then
    rapids-logger "Summarize polars fallback diagnostics"
    # Keep all diagnostic setup, analysis, and cleanup non-blocking so they never
    # replace the test suite's pass/fail signal.
    (
        set -euo pipefail
        report_dir=$(mktemp -d)
        trap 'rm -rf "${report_dir:-}"' EXIT
        if [[ -d "${RAPIDS_ARTIFACTS_DIR}" ]]; then
            find "${RAPIDS_ARTIFACTS_DIR}" -maxdepth 1 -name "cudf-polars-fallback-${GITHUB_RUN_ID:-*}-*.json" -exec cp -t "${report_dir}" -- {} +
        fi
        summary_args=()
        if [[ -n "${GITHUB_STEP_SUMMARY:-}" ]]; then
            summary_args=(--summary-file "${GITHUB_STEP_SUMMARY}")
        fi
        python ci/analyze_cudf_polars_fallbacks.py \
            --reports-dir "${report_dir}" \
            --output-dir cudf-polars-fallback-diagnostics \
            "${summary_args[@]}"
        # Also mirror diagnostics into RAPIDS_ARTIFACTS_DIR so they are preserved on S3
        # when the test suite fails (custom-job's file_to_upload only runs on exit 0).
        if [[ -d cudf-polars-fallback-diagnostics && -d "${RAPIDS_ARTIFACTS_DIR}" ]]; then
            cp -r cudf-polars-fallback-diagnostics "${RAPIDS_ARTIFACTS_DIR}/"
        fi
    ) || rapids-logger "WARNING: Failed to summarize polars fallback diagnostics (ignoring)"
fi

if [ ${EXITCODE} != 0 ]; then
    rapids-logger "Running polars test suite FAILED: exitcode ${EXITCODE}"
else
    rapids-logger "Running polars test suite PASSED"
fi
exit ${EXITCODE}
