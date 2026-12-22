#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

# Find the libcudf_identify_stream_usage_mode_testing.so library
TESTING_LIB=$(python <<'EOF'
import os

# Import pylibcudf to ensure libcudf.so is loaded
import pylibcudf

with open("/proc/self/maps") as f:
    for line in f:
        if "libcudf.so" in line:
            libcudf_lib_path = line.split()[-1]
            break
    else:
        raise RuntimeError(
            "Could not find libcudf.so in /proc/self/maps"
        )

# Search for the testing library in that directory
testing_lib_pattern = os.path.join(
    os.path.dirname(libcudf_lib_path),
    "libcudf_identify_stream_usage_mode_testing.so"
)
if os.path.isfile(testing_lib_pattern):
    print(testing_lib_pattern)
else:
    print("")
EOF
)

# It is essential to cd into python/pylibcudf/pylibcudf as `pytest-xdist` + `coverage` seem to work only at this directory level.
# Do this after determining TESTING_LIB to avoid import path issues

# Support invoking run_cudf_pytests.sh outside the script directory
cd "$(dirname "$(realpath "${BASH_SOURCE[0]}")")"/../python/pylibcudf/

# If the stream testing library was found, split the tests into two disjoint passes.
echo "RAPIDS_CUDA_VERSION: $RAPIDS_CUDA_VERSION"
if [ -n "$TESTING_LIB" ] && [ -f "$TESTING_LIB" ] && [ "$RAPIDS_CUDA_VERSION" != "12.2.2" ]; then
    # Forward caller args (including --cov / --junitxml) to the serial stream pass,
    # stripping xdist flags and writing a separate JUnit XML so Pass 2 doesn't clobber it.
    STREAM_PASS_ARGS=()
    CUSTOM_PASS_EXTRA_ARGS=()
    skip_next=0
    for arg in "$@"; do
        if [ "$skip_next" -eq 1 ]; then
            skip_next=0
            continue
        fi
        case "$arg" in
            --numprocesses=*|--dist=*|--cov-report=*)
                ;;
            -n|--numprocesses|--dist|--cov-report)
                skip_next=1
                ;;
            --junitxml=*.xml)
                STREAM_PASS_ARGS+=("${arg%.xml}-stream.xml")
                ;;
            --cov|--cov=*)
                STREAM_PASS_ARGS+=("$arg")
                CUSTOM_PASS_EXTRA_ARGS=(--cov-append)
                ;;
            *)
                STREAM_PASS_ARGS+=("$arg")
                ;;
        esac
    done

    # Run non-custom-stream tests without xdist because parallel workers interfere
    # with compute-sanitizer stream checking, then run only custom-stream tests with
    # the caller's flags so tests are not duplicated.
    LD_PRELOAD="$TESTING_LIB" PYLIBCUDF_STREAM_TESTING=1 \
        pytest --cache-clear -m "not uses_custom_stream" --ignore="benchmarks" \
        -p no:xdist \
        "${STREAM_PASS_ARGS[@]}" \
        tests
    pytest --cache-clear -m "uses_custom_stream" --ignore="benchmarks" \
        "${CUSTOM_PASS_EXTRA_ARGS[@]}" \
        "$@" \
        tests
else
    pytest --cache-clear --ignore="benchmarks" "$@" tests
fi
