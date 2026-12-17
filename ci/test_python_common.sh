#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Common setup steps shared by Python test jobs

set -euo pipefail

. /opt/conda/etc/profile.d/conda.sh

rapids-logger "Configuring conda strict channel priority"
conda config --set channel_priority strict

rapids-logger "Downloading artifacts from previous jobs"
CPP_CHANNEL=$(rapids-download-from-github "$(rapids-artifact-name conda_cpp libcudf cudf --cuda "$RAPIDS_CUDA_VERSION")")
PYTHON_CHANNEL=$(rapids-download-from-github "$(rapids-artifact-name conda_python cudf cudf --stable --cuda "$RAPIDS_CUDA_VERSION")")
PYTHON_NOARCH_CHANNEL=$(rapids-download-from-github "$(rapids-artifact-name conda_python cudf cudf --pure --arch any --cuda "$RAPIDS_CUDA_VERSION")")

rapids-logger "Generate Python testing dependencies"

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

# All H100 jobs must resolve the same builds even when nightly repodata changes.
if [[ -n "${CUDF_H100_CONDA_LOCK:-}" ]]; then
    python - "${ENV_YAML_DIR}/env.yaml" "$CUDF_H100_CONDA_LOCK" <<'PY_LOCK'
import sys
from pathlib import Path

from ruamel.yaml import YAML

yaml = YAML(typ="safe")
env_path, lock_path = map(Path, sys.argv[1:])
env = yaml.load(env_path.read_text())
pip_pins = []
for spec in lock_path.read_text().splitlines():
    name, version, build = spec.split("=", 2)
    if build == "pypi_0":
        pip_pins.append(f"{name}=={version}")
    else:
        env["dependencies"].append(spec)
if pip_pins:
    # pip entries in conda's inventory have no matching conda build.
    pip = next(dep["pip"] for dep in env["dependencies"] if isinstance(dep, dict) and "pip" in dep)
    pip.extend(pin for pin in pip_pins if pin not in pip)
yaml.dump(env, env_path)
PY_LOCK
fi

rapids-mamba-retry env create --yes -f "${ENV_YAML_DIR}/env.yaml" -n test

# Temporarily allow unbound variables for conda activation.
set +u
conda activate test
set -u

RESULTS_DIR=${RAPIDS_TESTS_DIR:-"$(mktemp -d)"}
RAPIDS_TESTS_DIR=${RAPIDS_TESTS_DIR:-"${RESULTS_DIR}/test-results"}/
RAPIDS_COVERAGE_DIR=${RAPIDS_COVERAGE_DIR:-"${RESULTS_DIR}/coverage-results"}
mkdir -p "${RAPIDS_TESTS_DIR}" "${RAPIDS_COVERAGE_DIR}"

rapids-print-env
