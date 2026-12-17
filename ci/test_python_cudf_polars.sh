#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

cd "$(dirname "$(realpath "${BASH_SOURCE[0]}")")"/../

# Wheel compatibility tests cover the earliest supported Polars release. Select the
# newest release here so the two package formats cover opposite endpoints.
read -r -a POLARS_COMPAT_VERSIONS <<< "$(python ci/utils/get_matrix_values.py dependencies.yaml test_cudf_polars_compat polars_compat_version)"
case "${POLARS_VERSIONS:-latest}" in
  earliest) POLARS_COMPAT_VERSION="${POLARS_COMPAT_VERSIONS[0]}" ;;
  latest) POLARS_COMPAT_VERSION="${POLARS_COMPAT_VERSIONS[-1]}" ;;
  *)
    echo "Unsupported POLARS_VERSIONS=${POLARS_VERSIONS}" >&2
    exit 1
    ;;
esac
export CUDF_EXTRA_DEPENDENCY_MATRIX="polars_compat_version=${POLARS_COMPAT_VERSION}"

# Channel with the cudf-polars-quent package built in the previous step. The package is
# abi3 with no CUDA dependency, so it is requested as a stable artifact without --cuda.
CUDF_POLARS_QUENT_CHANNEL=$(rapids-download-from-github "$(rapids-artifact-name conda_python cudf-polars-quent cudf --stable)")
export CUDF_POLARS_QUENT_CHANNEL

source ./ci/test_python_common.sh test_python_other test_cudf_polars_compat test_cudf_polars_quent

rapids-logger "Check GPU usage"
nvidia-smi
rapids-print-env

pytest_args=(
  --junitxml="${RAPIDS_TESTS_DIR}/junit-cudf-polars.xml"
  --numprocesses=4
  --dist=worksteal
  --cov-config=./pyproject.toml
  --cov=cudf_polars
  --cov-fail-under=100
  --cov-report=xml:"${RAPIDS_COVERAGE_DIR}/cudf-polars-coverage.xml"
  --cov-report=term-missing:skip-covered
  --durations=50 --durations-min=1
)

if [[ ${CUDF_POLARS_TRACE_PAIR:-0} != 1 ]]; then
    rapids-logger "pytest cudf-polars"
    exec ./ci/run_cudf_polars_pytests.sh "${pytest_args[@]}"
fi

# Same installation and runner for both trials. Keep the host's caches in their
# natural state, with fresh test files and processes for each invocation.
unset POLARS_MAX_THREADS
trace_root="${RAPIDS_ARTIFACTS_DIR}/cudf-polars-trace"
mkdir -p "$trace_root"
lscpu > "$trace_root/lscpu.txt"
result=0
for trial in 1 2; do
    trace="$trace_root/trial-$trial"
    mkdir -p "$trace"
    trial_tmp=$(mktemp -d /tmp/cpt.XXXXXX)
    args=("${pytest_args[@]}")
    for i in "${!args[@]}"; do
        case "${args[$i]}" in
            --junitxml=*.xml|--cov-report=xml:*.xml)
                args[$i]="${args[$i]%.xml}-trial-$trial.xml"
                ;;
        esac
    done

    nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,clocks.sm,clocks.mem,power.draw,temperature.gpu,memory.used --format=csv,nounits --loop=2 > "$trace/gpu.csv" &
    gpu_sampler=$!
    rapids-logger "pytest cudf-polars trace trial $trial"
    status=0
    env TZ=UTC TMPDIR="$trial_tmp" RAY_TMPDIR="$trial_tmp" \
        CUDF_POLARS_CI_TRACE="$trace" PYTHONPATH="$PWD/ci${PYTHONPATH:+:$PYTHONPATH}" \
        ./ci/run_cudf_polars_pytests.sh "${args[@]}" \
        --basetemp="$trial_tmp/pytest" -p cudf_polars_ci_trace || status=$?
    kill "$gpu_sampler" 2>/dev/null || true
    wait "$gpu_sampler" 2>/dev/null || true
    printf 'cuDF-Polars trace trial %s exit: %s\n' "$trial" "$status"
    if (( status != 0 )); then
        result=$status
    fi
done

# Keep a fallback in the job log in case the reusable workflow's artifact
# uploader does not expose experiment files as GitHub Actions artifacts.
tar -czf "$trace_root.tar.gz" -C "$trace_root" .
base64 -w 6000 "$trace_root.tar.gz" | while IFS= read -r chunk || [[ -n "$chunk" ]]; do
    printf 'CUDF_POLARS_TRACE %s\n' "$chunk"
done
exit "$result"
