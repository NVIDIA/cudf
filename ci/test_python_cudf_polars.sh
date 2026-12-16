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

run_suite() {
    local suffix="$1"
    ./ci/run_cudf_polars_pytests.sh \
      --junitxml="${RAPIDS_TESTS_DIR}/junit-cudf-polars${suffix}.xml" \
      --numprocesses=4 \
      --dist=worksteal \
      --cov-config=./pyproject.toml \
      --cov=cudf_polars \
      --cov-fail-under=100 \
      --cov-report=xml:"${RAPIDS_COVERAGE_DIR}/cudf-polars-coverage${suffix}.xml" \
      --cov-report=term-missing:skip-covered \
      --durations=50 --durations-min=1
}

rapids-logger "pytest cudf-polars"
if [[ -z ${CUDF_POLARS_PAIRED_BASE:-} ]]; then
    run_suite ""
    exit
fi

baseline="$CUDF_POLARS_PAIRED_BASE"
candidate=$(git rev-parse HEAD)
test_files=(
    python/cudf_polars/tests/expressions/test_agg.py
    python/cudf_polars/tests/expressions/test_numeric_binops.py
    python/cudf_polars/tests/test_scan.py
)
if ! git cat-file -e "${baseline}^{commit}"; then
    git fetch --no-tags --depth=1 https://github.com/NVIDIA/cudf.git "$baseline"
fi

unset POLARS_MAX_THREADS
printf 'Paired baseline: %s; candidate checkout: %s\n' "$baseline" "$candidate"
lscpu
python - <<'PYTHON'
import os
from pathlib import Path

import polars as pl

print(f"CPU affinity: {sorted(os.sched_getaffinity(0))}")
print(f"Polars {pl.__version__} automatic threads: {pl.thread_pool_size()}")
for name in ("cpu.max", "cpu/cpu.cfs_quota_us", "cpu/cpu.cfs_period_us"):
    path = Path("/sys/fs/cgroup", name)
    if path.exists():
        print(f"{name}: {path.read_text().strip()}")
PYTHON

# Swap only the test files so both sides use the same installed packages.
trap 'git restore --source="$candidate" --worktree -- "${test_files[@]}"' EXIT
status=0
run=0
for mode in baseline candidate candidate baseline; do
    run=$((run + 1))
    source_tree="${!mode}"
    git restore --source="$source_tree" --worktree -- "${test_files[@]}"
    printf 'Suite A/B begin: run=%s mode=%s tree=%s\n' "$run" "$mode" "$source_tree"
    start=$SECONDS
    result=0
    PYTEST_ADDOPTS="${PYTEST_ADDOPTS:-} -rX" run_suite "-paired-${run}-${mode}" || result=$?
    printf 'Suite A/B end: run=%s mode=%s wall_seconds=%s exit=%s\n' \
        "$run" "$mode" "$((SECONDS - start))" "$result"
    if ((result != 0)); then
        status=$result
    fi
done
exit "$status"
