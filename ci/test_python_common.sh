#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Common setup steps shared by Python test jobs

set -euo pipefail

. /opt/conda/etc/profile.d/conda.sh

rapids-logger "Configuring conda strict channel priority"
conda config --set channel_priority strict

rapids-logger "Downloading artifacts from previous jobs"
CPP_CHANNEL="${CPP_CHANNEL:-$(rapids-download-from-github "$(rapids-artifact-name conda_cpp libcudf cudf --cuda "$RAPIDS_CUDA_VERSION")")}"
PYTHON_CHANNEL="${PYTHON_CHANNEL:-$(rapids-download-from-github "$(rapids-artifact-name conda_python cudf cudf --stable --cuda "$RAPIDS_CUDA_VERSION")")}"
PYTHON_NOARCH_CHANNEL="${PYTHON_NOARCH_CHANNEL:-$(rapids-download-from-github "$(rapids-artifact-name conda_python cudf cudf --pure --arch any --cuda "$RAPIDS_CUDA_VERSION")")}"
export CPP_CHANNEL PYTHON_CHANNEL PYTHON_NOARCH_CHANNEL

CONDA_ENV_NAME="${CONDA_ENV_NAME:-test}"
CONDA_ACTIVATE="${CONDA_ACTIVATE:-true}"
rapids-logger "Generate Python testing dependencies (${CONDA_ENV_NAME})"

ENV_YAML_DIR="$(mktemp -d)"

CMD=(rapids-dependency-file-generator --output conda)

# Add file-key options for each argument
for KEY in "$@"; do
  CMD+=(--file-key "${KEY}")
done

DEPENDENCY_MATRIX="cuda=${RAPIDS_CUDA_VERSION%.*};arch=$(arch);py=${RAPIDS_PY_VERSION};dependencies=${RAPIDS_DEPENDENCIES}"
if [[ -n "${CUDF_EXTRA_DEPENDENCY_MATRIX:-}" ]]; then
  DEPENDENCY_MATRIX="${DEPENDENCY_MATRIX};${CUDF_EXTRA_DEPENDENCY_MATRIX}"
fi

CMD+=(
  --prepend-channel "${CPP_CHANNEL}"
  --prepend-channel "${PYTHON_CHANNEL}"
  --prepend-channel "${PYTHON_NOARCH_CHANNEL}"
)

# Only set by jobs that downloaded the cudf-polars-quent package.
if [[ -n "${CUDF_POLARS_QUENT_CHANNEL:-}" ]]; then
  CMD+=(--prepend-channel "${CUDF_POLARS_QUENT_CHANNEL}")
fi

CMD+=(--matrix "${DEPENDENCY_MATRIX}")

"${CMD[@]}" | tee "${ENV_YAML_DIR}/env.yaml"

rapids-mamba-retry env create --yes -f "${ENV_YAML_DIR}/env.yaml" -n "${CONDA_ENV_NAME}"

if [[ "${CONDA_ACTIVATE}" == "true" ]]; then
  # Temporarily allow unbound variables for conda activation.
  set +u
  conda activate "${CONDA_ENV_NAME}"
  set -u
fi

RESULTS_DIR=${RAPIDS_TESTS_DIR:-"$(mktemp -d)"}
RAPIDS_TESTS_DIR=${RAPIDS_TESTS_DIR:-"${RESULTS_DIR}/test-results"}/
RAPIDS_COVERAGE_DIR=${RAPIDS_COVERAGE_DIR:-"${RESULTS_DIR}/coverage-results"}
mkdir -p "${RAPIDS_TESTS_DIR}" "${RAPIDS_COVERAGE_DIR}"

if [[ "${CONDA_ACTIVATE}" == "true" ]]; then
  rapids-print-env
fi
