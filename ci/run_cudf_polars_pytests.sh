#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

# It is essential to cd into python/cudf_polars as `pytest-xdist` + `coverage` seem to work only at this directory level.
# Support invoking run_cudf_polars_pytests.sh outside the script directory
TIMEOUT_TOOL_PATH="$(dirname "$(realpath "${BASH_SOURCE[0]}")")"/timeout_with_stack.py

test_timeout=5400
if [[ ${RAPIDS_BUILD_TYPE:-} == pull-request ]]; then
    test_timeout=1800
fi

cd "$(dirname "$(realpath "${BASH_SOURCE[0]}")")"/../python/cudf_polars/

run_pytest() {
    python "${TIMEOUT_TOOL_PATH}" --enable-python "${test_timeout}" \
        python -m pytest --cache-clear -p no:benchmark "$@" tests \
            --ignore=tests/streaming/test_tpch.py \
            --ignore=tests/streaming/test_tpcds.py
}

if [[ -n ${CUDF_POLARS_THREAD_SWEEP:-} ]]; then
    repeat=${CUDF_POLARS_THREAD_SWEEP_REPEAT:?Set the thread sweep repeat number}
    IFS=, read -r -a settings <<< "$CUDF_POLARS_THREAD_SWEEP"
    printf 'Thread sweep repeat %s: %s\n' "$repeat" "$CUDF_POLARS_THREAD_SWEEP"
    lscpu || true
    lscpu -e=CPU,CORE,SOCKET,NODE || true
    printf 'nproc: %s\n' "$(nproc)"
    python - <<'PY_CPU'
import os
from pathlib import Path

print(f"CPU affinity: {sorted(os.sched_getaffinity(0))}")
cgroup_root = Path("/sys/fs/cgroup")
print("Process cgroups:")
for membership in Path("/proc/self/cgroup").read_text().splitlines():
    print(membership)
    _, controllers, relative = membership.split(":", 2)
    if not controllers:
        roots = [cgroup_root]
        files = ("cpu.max", "cpuset.cpus.effective")
    else:
        roots = [
            cgroup_root / controllers,
            *(cgroup_root / c for c in controllers.split(",") if c in {"cpu", "cpuset"}),
        ]
        files = ("cpu.cfs_quota_us", "cpu.cfs_period_us", "cpuset.cpus")
    for root in roots:
        path = root / relative.lstrip("/")
        for directory in (path, *path.parents):
            if directory != root and root not in directory.parents:
                break
            for name in files:
                p = directory / name
                if p.is_file():
                    print(f"{p}: {p.read_text().strip()}")
PY_CPU
    result=0
    for setting in "${settings[@]}"; do
        suffix="threads-${setting}-repeat-${repeat}"
        args=()
        for arg in "$@"; do
            case "$arg" in
                --junitxml=*.xml|--cov-report=xml:*.xml)
                    arg="${arg%.xml}-${suffix}.xml"
                    ;;
            esac
            args+=("$arg")
        done

        status=0
        (
            if [[ "$setting" == auto ]]; then
                unset POLARS_MAX_THREADS
            else
                export POLARS_MAX_THREADS="$setting"
            fi
            printf 'Thread sweep start: setting=%s repeat=%s\n' "$setting" "$repeat"
            python -c 'import polars as pl; print(f"Polars {pl.__version__} threads per pytest worker: {pl.thread_pool_size()}")' &&
                run_pytest "${args[@]}"
        ) || status=$?
        printf 'Thread sweep result: setting=%s repeat=%s exit=%s\n' "$setting" "$repeat" "$status"
        if (( status != 0 )); then
            result=$status
        fi
    done
    exit "$result"
fi

# The CI jobs use four pytest workers. Budget the Polars pools together so
# each worker does not try to use all available CPUs.
if [[ ! -v POLARS_MAX_THREADS ]]; then
    available_cpus=$(nproc)
    polars_threads=$((available_cpus / 4))
    export POLARS_MAX_THREADS=$((polars_threads > 0 ? polars_threads : 1))
fi
printf 'Polars threads per pytest worker: %s\n' "$POLARS_MAX_THREADS"
run_pytest "$@"
