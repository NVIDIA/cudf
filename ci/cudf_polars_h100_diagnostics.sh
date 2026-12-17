#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

mode=$1
shift
lock_name=h100-conda-builds.txt
artifact_dir=${RAPIDS_ARTIFACTS_DIR:?}
mkdir -p "$artifact_dir"

package_builds() {
    conda list --json | jq -r 'sort_by(.name)[] | "\(.name)=\(.version)=\(.build_string // .build)"'
}

run_trial() (
    trial=$1
    shift
    trace=$artifact_dir/h100-diagnostics/trial-$trial
    mkdir -p "$trace" || exit $?
    tmp=$(mktemp -d /tmp/cpt.XXXXXX) || exit $?
    export TMPDIR="$tmp" RAY_TMPDIR="$tmp" TZ=UTC

    local setup_started=$SECONDS
    python ci/cudf_polars_runner_probe.py | tee "$trace/probes.json" || exit $?
    printf 'Runner probe elapsed seconds: %s\n' "$((SECONDS - setup_started))"

    nvidia-smi \
      --query-gpu=timestamp,utilization.gpu,utilization.memory,clocks.sm,clocks.mem,power.draw,temperature.gpu,memory.used,pstate,pcie.link.gen.current,pcie.link.width.current \
      --format=csv,nounits --loop=2 > "$trace/gpu.csv" &
    sampler=$!
    trap 'kill "$sampler" 2>/dev/null || true; wait "$sampler" 2>/dev/null || true' EXIT

    # A separate pytest process keeps workers and runtimes from carrying over.
    # Preserve the normal coverage instrumentation and retain reports per trial.
    export CUDF_POLARS_CI_TRACE="$trace" PYTHONPATH="$PWD/ci${PYTHONPATH:+:$PYTHONPATH}"
    args=()
    for arg in "$@"; do
        case "$arg" in
            --junitxml=*.xml|--cov-report=xml:*.xml) arg="${arg%.xml}-trial-$trial.xml" ;;
        esac
        args+=("$arg")
    done
    ./ci/run_cudf_polars_pytests.sh "${args[@]}" \
        --basetemp="$tmp/pytest" -p cudf_polars_ci_trace
)

case "$mode" in
    lock|run)
        # Use a common virtual CUDA package on the CPU solver and H100 jobs.
        export CONDA_OVERRIDE_CUDA=13.0 RAPIDS_DEPENDENCIES=oldest
        export POLARS_VERSIONS=latest
        if [[ "$mode" == lock ]]; then
            export CUDF_H100_DIAGNOSTICS=emit-lock
        else
            lock_dir=$(mktemp -d)
            artifact=$(gh api "repos/${GITHUB_REPOSITORY}/actions/runs/${GITHUB_RUN_ID}/artifacts?per_page=100" \
                --jq '[.artifacts[] | select(.expired == false and (.name | startswith("h100-conda-lock-")))] | max_by(.id).name')
            gh run download "$GITHUB_RUN_ID" --repo "$GITHUB_REPOSITORY" --name "$artifact" --dir "$lock_dir"
            export CUDF_H100_CONDA_LOCK="$lock_dir/$lock_name"
            export CUDF_H100_DIAGNOSTICS=trace
        fi
        exec ./ci/test_python_cudf_polars.sh
        ;;
    emit-lock)
        package_builds > "$artifact_dir/$lock_name"
        ;;
    trace)
        diagnostic_dir=$artifact_dir/h100-diagnostics
        mkdir -p "$diagnostic_dir"
        package_builds > "$diagnostic_dir/packages.txt"
        diff -u "${CUDF_H100_CONDA_LOCK:?}" "$diagnostic_dir/packages.txt"
        lscpu > "$diagnostic_dir/lscpu.txt"
        lscpu -e=CPU,CORE,SOCKET,NODE > "$diagnostic_dir/cpu-topology.txt"
        nvidia-smi --query-gpu=name,driver_version,power.limit,pcie.link.gen.max,pcie.link.width.max \
            --format=csv > "$diagnostic_dir/gpu.txt"
        if [[ $(<"$diagnostic_dir/gpu.txt") != *"NVIDIA H100"* ]]; then
            cat "$diagnostic_dir/gpu.txt"
            exit 1
        fi
        CUDF_POLARS_PCI_BUS_IDS=$(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader)
        export CUDF_POLARS_PCI_BUS_IDS
        unset POLARS_MAX_THREADS

        result=0
        for trial in 1 2; do
            rapids-logger "H100 cuDF-Polars trial $trial"
            status=0
            run_trial "$trial" "$@" || status=$?
            printf 'H100 trial %s exit: %s\n' "$trial" "$status"
            if (( status != 0 )); then
                result=$status
            fi
        done
        exit "$result"
        ;;
    *)
        printf 'Unknown diagnostics mode %s\n' "$mode" >&2
        exit 2
        ;;
esac
