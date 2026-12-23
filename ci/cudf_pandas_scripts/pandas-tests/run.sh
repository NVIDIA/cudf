#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

source rapids-init-pip
source rapids-init-uv
source ./ci/utils/cuda_mps.sh

EXITCODE=0
trap "EXITCODE=1" ERR
set +e

rapids-logger "Check GPU usage"
nvidia-smi

PANDAS_TESTS_BRANCH=${1}
# Optional sharding args: run.sh <branch> [shard_id] [num_shards]
# When num_shards is provided, only this shard's subset of the suite runs and
# the diff against the nightly results is deferred to the separate
# pandas-tests-summary job, which merges every shard's results first.
SHARD_ID=${2:-}
NUM_SHARDS=${3:-}
SHARD_ARGS=()
if [[ -n "${NUM_SHARDS}" ]]; then
    SHARD_ARGS=(--shard-id "${SHARD_ID}" --num-shards "${NUM_SHARDS}")
    if [[ ${PANDAS_TESTS_BRANCH} == pr ]]; then
        # Keep the timings path out of pytest's rootdir discovery.
        shard_timings=$(realpath "$(dirname "$0")/shard-file-timings.json")
        SHARD_ARGS+=("--shard-file-timings=${shard_timings}")
    fi
fi
RAPIDS_FULL_VERSION=$(<./VERSION)
rapids-logger "Running Pandas tests using $PANDAS_TESTS_BRANCH branch and rapids-version $RAPIDS_FULL_VERSION"
rapids-logger "PR number: ${RAPIDS_REF_NAME:-"unknown"}"
if [[ -n "${NUM_SHARDS}" ]]; then
    rapids-logger "Running shard ${SHARD_ID} of ${NUM_SHARDS}"
fi

RAPIDS_PY_CUDA_SUFFIX="$(rapids-wheel-ctk-name-gen "${RAPIDS_CUDA_VERSION}")"

# Download the cudf, libcudf, and pylibcudf built in the previous step
LIBCUDF_WHEELHOUSE=$(rapids-download-from-github "$(rapids-artifact-name wheel_cpp libcudf cudf --cuda "$RAPIDS_CUDA_VERSION")")
PYLIBCUDF_WHEELHOUSE=$(rapids-download-from-github "$(rapids-artifact-name wheel_python pylibcudf cudf --stable --cuda "$RAPIDS_CUDA_VERSION")")
CUDF_WHEELHOUSE=$(rapids-download-from-github "$(rapids-artifact-name wheel_python cudf cudf --pure --arch any --cuda "$RAPIDS_CUDA_VERSION")")

# echo to expand wildcard before adding `[extra]` requires for the installer
rapids-uv-pip install \
  "$(echo "${CUDF_WHEELHOUSE}"/cudf_"${RAPIDS_PY_CUDA_SUFFIX}"*.whl)[test,pandas-tests]" \
  "$(echo "${LIBCUDF_WHEELHOUSE}"/libcudf_"${RAPIDS_PY_CUDA_SUFFIX}"*.whl)" \
  "$(echo "${PYLIBCUDF_WHEELHOUSE}"/pylibcudf_"${RAPIDS_PY_CUDA_SUFFIX}"*.whl)"

RESULTS_DIR=${RAPIDS_TESTS_DIR:-"$(mktemp -d)"}
RAPIDS_TESTS_DIR=${RAPIDS_TESTS_DIR:-"${RESULTS_DIR}/test-results"}/
mkdir -p "${RAPIDS_TESTS_DIR}"

test_timeout=90m
if [[ -n ${NUM_SHARDS} ]]; then
    test_timeout=30m
    if [[ ${RAPIDS_BUILD_TYPE:-} == pull-request ]]; then
        test_timeout=15m
    fi
fi

if [[ ${PANDAS_TESTS_BRANCH} == pr ]]; then
    # Nightly tests exercise the default allocator for larger-than-memory workloads.
    export CUDF_PANDAS_RMM_MODE=async
    # Cold CUB kernel compilation costs more than it saves for these PR tests.
    export CUPY_ACCELERATORS=""
fi

start_cuda_mps

timeout "${test_timeout}" bash python/cudf/cudf/pandas/scripts/run-pandas-tests.sh \
  --durations=50 \
  --durations-min=1 \
  --numprocesses 8 \
  --tb=line \
  --max-worker-restart=3 \
  --junitxml="${RAPIDS_TESTS_DIR}/junit-cudf-pandas.xml" \
  --dist worksteal \
  ${SHARD_ARGS[@]+"${SHARD_ARGS[@]}"} \
  --report-log="${PANDAS_TESTS_BRANCH}.json" 2>&1

stop_cuda_mps

SUMMARY_FILE_NAME=${PANDAS_TESTS_BRANCH}-results.json
# summarize the results and save them to artifacts:
python python/cudf/cudf/pandas/scripts/summarize-test-results.py --output json pandas-testing/"${PANDAS_TESTS_BRANCH}.json" > "./${SUMMARY_FILE_NAME}"

# Exit early if running tests for main branch
if [[ "${PANDAS_TESTS_BRANCH}" == "main" ]]; then
    rapids-logger "Exiting early for main branch testing: ${EXITCODE}"
    exit ${EXITCODE}
fi

# When this run is one shard of a sharded PR run, it only holds part of the
# results. The diff against the nightly is computed once, by the
# pandas-tests-summary job, after merging every shard's results. This shard
# just uploads its partial results (pr-results.json) for that job to collect.
if [[ -n "${NUM_SHARDS}" ]]; then
    rapids-logger "Shard ${SHARD_ID}/${NUM_SHARDS}: skipping diff (done by pandas-tests-summary). Exit: ${EXITCODE}"
    exit ${EXITCODE}
fi


MAIN_RUN_ID=$(
    gh run list                       \
        -w "Pandas Test Job"          \
        -b "$(<./RAPIDS_BRANCH)"      \
        --repo 'NVIDIA/cudf'          \
        --status success              \
        --limit 7                     \
        --json 'createdAt,databaseId' \
        --jq 'sort_by(.createdAt) | reverse | .[0].databaseId // empty'
)

if [[ -z "${MAIN_RUN_ID}" ]]; then
    rapids-logger "No MAIN_RUN_ID found, exiting."
    exit ${EXITCODE}
fi

rapids-logger "Fetching latest available results from nightly: ${MAIN_RUN_ID}"
gh run download                  \
    --repo 'NVIDIA/cudf'          \
    --name main-results.json \
    $MAIN_RUN_ID

# Compute the diff and prepare job summary:
python ci/cudf_pandas_scripts/pandas-tests/job-summary.py main-results.json pr-results.json "${RAPIDS_FULL_VERSION}" >> "$GITHUB_STEP_SUMMARY"

rapids-logger "Test script exiting with value: $EXITCODE"
exit ${EXITCODE}
