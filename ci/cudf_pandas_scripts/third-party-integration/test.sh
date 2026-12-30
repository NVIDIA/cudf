#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Set up the third-party integration conda environment and run the cudf.pandas
# third-party integration test suite.
#
# Example:
#   ci/cudf_pandas_scripts/third-party-integration/test.sh

set -euo pipefail

scripts_dir="$(dirname "$(realpath "${BASH_SOURCE[0]}")")"
cd "${scripts_dir}/../../.."

export CUDF_EXTRA_DEPENDENCY_MATRIX="require_gpu=true"
source ./ci/test_python_common.sh test_cudf_pandas_third_party

rapids-logger "Check GPU availability"
if ! nvidia-smi; then
    echo "error: GPU availability check failed" >&2
    exit 1
fi

test_timeout="15m"
if [[ "${RAPIDS_BUILD_TYPE:-}" == "pull-request" ]]; then
    test_timeout="10m"
fi

rapids-logger "Run cudf.pandas third-party integration tests"
timeout \
    "${test_timeout}" \
    bash \
    "${scripts_dir}/run-library-tests.sh"
