#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

# Support invoking test_cpp.sh outside the script directory
cd "$(dirname "$(realpath "${BASH_SOURCE[0]}")")"/../

source ./ci/test_cpp_common.sh

RUN_LIBCUDF_TESTS="${RUN_LIBCUDF_TESTS:-true}"
RUN_EXAMPLES_TESTS="${RUN_EXAMPLES_TESTS:-true}"
RUN_LIBCUDF_KAFKA_TESTS="${RUN_LIBCUDF_KAFKA_TESTS:-true}"
RUN_LIBCUDF_STREAMING_TESTS="${RUN_LIBCUDF_STREAMING_TESTS:-true}"

examples_timeout=30m
kafka_timeout=30m
if [[ ${RAPIDS_BUILD_TYPE:-} == pull-request ]]; then
    examples_timeout=5m
    kafka_timeout=2m
fi

EXITCODE=0
trap "EXITCODE=1" ERR
set +e

# Run the large-memory tests (skipped by default) in nightlies; they skip themselves on small GPUs
if [[ "${RAPIDS_BUILD_TYPE:-}" == "nightly" ]]; then
    export GTEST_CUDF_LARGE_MEMORY_TESTS=1
fi

# Run gtests from the libcudf-tests and libcudf-streaming-tests packages
export GTEST_OUTPUT=xml:${RAPIDS_TESTS_DIR}/

SUITEERROR=0

if [[ "${RUN_LIBCUDF_TESTS}" == "true" ]]; then
    rapids-logger "Run libcudf gtests"
    timeout 30m ./ci/run_cudf_ctests.sh -j20
    SUITEERROR=$?
fi

# Exercise the nightly memory cases separately from the standard PR timing.
if (( SUITEERROR == 0 )) && [[ "${RUN_LIBCUDF_TESTS}" == "true" &&
                              "${RAPIDS_BUILD_TYPE:-}" == "pull-request" ]]; then
    rapids-logger "Run split libcudf gtests with the nightly large-memory flag"
    large_results="${RAPIDS_TESTS_DIR%/}/large-memory"
    mkdir -p "${large_results}"
    GTEST_CUDF_LARGE_MEMORY_TESTS=1 GTEST_BRIEF=0 GTEST_OUTPUT="xml:${large_results}/" \
        timeout 15m ./ci/run_cudf_ctests.sh -j20 --verbose \
        -R '^LARGE_(JOIN|COPYING|RESHAPE|ORC|PARQUET)_TEST$'
    SUITEERROR=$?

    if (( SUITEERROR == 0 )); then
        rapids-logger "Run the large concatenate case with large strings disabled"
        mkdir -p "${large_results}/large-strings-disabled"
        GTEST_CUDF_LARGE_MEMORY_TESTS=1 LIBCUDF_LARGE_STRINGS_ENABLED=0 GTEST_BRIEF=0 \
            GTEST_FILTER=StringColumnTest.ConcatenateTooLarge \
            GTEST_OUTPUT="xml:${large_results}/large-strings-disabled/" \
            timeout 5m ./ci/run_cudf_ctests.sh -j20 --verbose -R '^LARGE_COPYING_TEST$'
        SUITEERROR=$?
    fi
fi

if (( SUITEERROR == 0 )) && [[ "${RUN_EXAMPLES_TESTS}" == "true" ]]; then
    rapids-logger "Run libcudf examples"
    timeout "${examples_timeout}" ./ci/run_cudf_examples.sh
    SUITEERROR=$?
fi

if (( SUITEERROR == 0 )) && [[ "${RUN_LIBCUDF_KAFKA_TESTS}" == "true" ]]; then
    rapids-logger "Run libcudf_kafka gtests"
    timeout "${kafka_timeout}" ./ci/run_cudf_kafka_ctests.sh -j20
    SUITEERROR=$?
fi

if (( SUITEERROR == 0 )) && [[ "${RUN_LIBCUDF_STREAMING_TESTS}" == "true" ]]; then
    rapids-logger "Run libcudf_streaming gtests"
    # cudf_streaming contains distributed tests, and running tests in
    # parallel results in resource starvation CI env.
    # Multiple MPI ranks execute the same GTest binary concurrently. GTest's
    # directory-mode XML output chooses file names without interprocess
    # synchronization, so ranks can corrupt a shared report. Keep XML reports
    # enabled for the non-distributed suites above, but disable them here.
    saved_gtest_output="${GTEST_OUTPUT}"
    unset GTEST_OUTPUT
    timeout 5m ./ci/run_cudf_streaming_ctests.sh -j1
    SUITEERROR=$?
    export GTEST_OUTPUT="${saved_gtest_output}"
fi

rapids-logger "Test script exiting with value: $EXITCODE"
exit ${EXITCODE}
