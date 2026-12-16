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

if [[ ${CUDF_POLARS_ENGINE_AB:-0} != 1 ]]; then
    run_suite ""
    exit
fi

unset POLARS_MAX_THREADS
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

status=0
run=0
# Reverse the order in the second pair to account for warmup and drift.
for reuse in 0 1 1 0; do
    run=$((run + 1))
    export CUDF_POLARS_ENGINE_REUSE="$reuse"
    CUDF_POLARS_ENGINE_STATS=$(mktemp -d)
    export CUDF_POLARS_ENGINE_STATS
    echo "Engine A/B begin: run=${run} reuse=${reuse}"
    start=$SECONDS
    result=0
    run_suite "-engine-ab-${run}" || result=$?
    echo "Engine A/B end: run=${run} reuse=${reuse} wall_seconds=$((SECONDS - start)) exit=${result}"
    python - "${CUDF_POLARS_ENGINE_STATS}" <<'PYTHON'
from pathlib import Path
import sys

for path in sorted(Path(sys.argv[1]).glob("gw*.json")):
    print("Engine A/B worker:", path.read_text(), flush=True)
PYTHON
    if ((result != 0)); then
        status=$result
    fi
done
exit "$status"
