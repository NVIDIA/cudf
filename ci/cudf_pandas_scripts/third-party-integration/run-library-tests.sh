#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Run cudf.pandas third-party integration tests in gold, cudf, and compare modes
# using the active Python environment.
#
# Optional [pytest-args...] (default: all active integration suites in TEST_DIR):
#   Explicit pytest arguments or test paths to run instead of the default suite.
#
# Example:
#   ci/cudf_pandas_scripts/third-party-integration/run-library-tests.sh

set -euo pipefail

usage() {
    local status="${1:-1}"
    awk \
        'NR <= 4 { next } !/^#/ { exit } { sub(/^# ?/, ""); print }' \
        "${BASH_SOURCE[0]}" \
        >&2
    exit "${status}"
}

cleanup() {
    rm \
        --force \
        "${TEST_DIR}"/results-*.pickle
}

runtest() {
    local mode="$1"
    shift

    echo "Running tests in ${mode} mode"
    local workers="${NUM_PROCESSES}"
    local args=()
    case "${mode}" in
        cudf)
            args=(-p cudf.pandas)
            ;;
        compare)
            args=(--compare -p cudf.pandas)
            workers="${COMPARE_NUM_PROCESSES}"
            ;;
    esac

    pytest \
        "${args[@]}" \
        --verbose \
        --continue-on-collection-errors \
        --cache-clear \
        --durations=50 \
        --durations-min=1 \
        --numprocesses="${workers}" \
        --dist=worksteal \
        "$@"
}

main() {
    if [[ "${1:-}" == "--help" ]]; then
        usage 0
    fi

    local scripts_dir
    scripts_dir="$(dirname "$(realpath "${BASH_SOURCE[0]}")")"
    local repo_root
    repo_root="$(realpath "${scripts_dir}/../../..")"
    TEST_DIR="${TEST_DIR:-${repo_root}/python/cudf/cudf_pandas_tests/third_party_integration_tests/tests}"
    trap cleanup EXIT

    NUM_PROCESSES="${NUM_PROCESSES:-4}"
    COMPARE_NUM_PROCESSES="${COMPARE_NUM_PROCESSES:-0}"

    local workers
    for workers in "${NUM_PROCESSES}" "${COMPARE_NUM_PROCESSES}"; do
        if [[ ! "${workers}" =~ ^(0|[1-9][0-9]*)$ ]]; then
            echo "error: worker counts must be nonnegative integers: ${workers}" >&2
            return 1
        fi
    done

    local pytest_args=()
    if (( $# == 0 )); then
        pytest_args=(
            "${TEST_DIR}"
            # TODO: Re-enable TensorFlow once https://github.com/NVIDIA/cudf/issues/21875 is resolved.
            "--ignore=${TEST_DIR}/test_tensorflow.py"
            "--ignore=${TEST_DIR}/test_featureengine.py"
        )
    else
        pytest_args=("$@")
    fi

    local status=0
    local mode
    for mode in gold cudf compare; do
        runtest \
            "${mode}" \
            "${pytest_args[@]}" \
        || status=1
    done

    return "${status}"
}

main "$@"
