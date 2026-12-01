#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

if [[ ${RAPIDS_BUILD_TYPE:-} == pull-request ]]; then
  echo "Skipping benchmark smoke tests because PR artifacts omit libcudf-benchmarks."
  exit 0
fi

# Support invoking test_cpp_benchmarks.sh outside the script directory
cd "$(dirname "$(realpath "${BASH_SOURCE[0]}")")"/../

source ./ci/test_cpp_common.sh test_cpp_benchmarks

rapids-logger "Run tests of libcudf benchmarks"
./ci/run_cudf_benchmark_smoketests.sh
