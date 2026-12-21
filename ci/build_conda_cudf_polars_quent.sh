#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

# Support invoking this script outside the repository root.
cd "$(dirname "$(realpath "${BASH_SOURCE[0]}")")"/../

source rapids-configure-sccache
# shellcheck source=ci/build_conda_common.sh
source ./ci/build_conda_common.sh

# The package is abi3 and has no CUDA dependency, so it is built once per architecture
# (see the matrix_filter in the calling workflows).
build_conda_package cudf-polars-quent "${RAPIDS_CONDA_BLD_OUTPUT_DIR}"
sccache --show-adv-stats || true
sccache --stop-server >/dev/null 2>&1 || true

RAPIDS_PACKAGE_NAME="$(rapids-artifact-name conda_python cudf-polars-quent cudf --stable)"
export RAPIDS_PACKAGE_NAME
