#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

source rapids-configure-sccache
# shellcheck source=ci/build_conda_common.sh
source ./ci/build_conda_common.sh

# Keep the native and Python upload channels separate from the temporary
# per-package snapshots used to release dependencies during the C++ build.
cpp_dir=${RAPIDS_CONDA_BLD_OUTPUT_DIR}
python_dir="${cpp_dir}-python"
channel_dir="${cpp_dir}-channels"
python_channel_dir="${python_dir}/channel"
log_dir="${RAPIDS_ARTIFACTS_DIR:-${PWD}/artifacts}/conda"
mkdir -p "${log_dir}"

trap 'cleanup_builds' EXIT

# Copy only complete archives into immutable, indexed channels: Python consumers
# can resolve them while rattler continues updating the original C++ channel.
publish_cpp_package() {
  local package=$1
  # Require a version after the name so libcudf cannot match libcudf-streaming.
  local pattern="${cpp_dir}/*/${package}-[0-9]*.conda"
  local -a packages=()
  # Rattler atomically renames complete archives into place, before the invocation finishes.
  until compgen -G "${pattern}" >/dev/null; do
    if ! kill -0 "${cpp_pid}" 2>/dev/null; then
      # The archive may have appeared between the glob and liveness checks.
      compgen -G "${pattern}" >/dev/null && break
      wait_for_builds "${cpp_pid}" "${log_dir}/cpp.log" || return 1
      echo "C++ build completed without producing ${package}" >&2
      return 1
    fi
    sleep 1
  done
  mapfile -t packages < <(compgen -G "${pattern}")
  if (( ${#packages[@]} != 1 )); then
    echo "Expected one ${package} package, found ${#packages[@]}" >&2
    return 1
  fi
  local subdir=${packages[0]%/*}
  subdir=${subdir##*/}
  mkdir -p "${channel_dir}/${package}/${subdir}"
  cp "${packages[0]}" "${channel_dir}/${package}/${subdir}/"
  conda index "${channel_dir}/${package}"
}

# Keep native outputs in one invocation to avoid concurrent restoration of the
# shared staging prefix. Release Python builds as each runtime archive appears.
run_logged_build "${log_dir}/cpp.log" \
  build_conda_package libcudf "${cpp_dir}" &
cpp_pid=$!

extra_builds=()
if [[ "${INCLUDE_NOARCH:-false}" == "true" ]]; then
  noarch_dir="${cpp_dir}-noarch"
  noarch_channel_dir="${noarch_dir}/channel"
  for package in cudf dask-cudf cudf-polars; do
    run_logged_build "${log_dir}/${package}.log" \
      build_conda_package "${package}" "${noarch_dir}/${package}" &
    extra_builds+=("$!" "${log_dir}/${package}.log")
  done
fi

if [[ "${INCLUDE_QUENT:-false}" == "true" ]]; then
  quent_dir="${cpp_dir}-quent"
  run_logged_build "${log_dir}/cudf-polars-quent.log" \
    build_conda_package cudf-polars-quent "${quent_dir}" &
  extra_builds+=("$!" "${log_dir}/cudf-polars-quent.log")
fi

if [[ "${INCLUDE_PYTHON:-true}" == "true" ]]; then
  # pylibcudf needs only libcudf; it need not wait for the full C++ invocation.
  publish_cpp_package libcudf
  RATTLER_CHANNELS=(--channel "${channel_dir}/libcudf" "${RATTLER_CHANNELS[@]}")
  run_logged_build "${log_dir}/pylibcudf.log" \
    build_conda_package pylibcudf "${python_dir}/pylibcudf" &
  pylibcudf_pid=$!

  # The streaming bindings require both pylibcudf and libcudf-streaming.
  publish_cpp_package libcudf-streaming
  wait_for_builds "${pylibcudf_pid}" "${log_dir}/pylibcudf.log"
  RATTLER_CHANNELS=(--channel "${python_dir}/pylibcudf" "${RATTLER_CHANNELS[@]}")
  (
    RATTLER_CHANNELS=(--channel "${channel_dir}/libcudf-streaming" "${RATTLER_CHANNELS[@]}")
    run_logged_build "${log_dir}/cudf_streaming.log" \
      build_conda_package cudf_streaming "${python_dir}/cudf_streaming"
  ) &
  streaming_pid=$!

  # Join every producer before publishing artifacts, including the remaining C++
  # outputs that were not prerequisites for any Python build.
  wait_for_builds \
    "${cpp_pid}" "${log_dir}/cpp.log" \
    "${streaming_pid}" "${log_dir}/cudf_streaming.log" \
    "${extra_builds[@]}"

  # The C++ invocation already has a complete channel; merge the independently
  # produced Python channels to preserve the two downstream artifact contracts.
  collect_conda_packages "${python_channel_dir}" \
    "${python_dir}/pylibcudf" "${python_dir}/cudf_streaming"
  rm -rf "${channel_dir}"
else
  wait_for_builds \
    "${cpp_pid}" "${log_dir}/cpp.log" \
    "${extra_builds[@]}"
fi

record_package_artifact libcudf "${cpp_dir}" \
  "$(rapids-artifact-name conda_cpp libcudf cudf --cuda "${RAPIDS_CUDA_VERSION}")"
if [[ "${INCLUDE_PYTHON:-true}" == "true" ]]; then
  record_package_artifact cudf "${python_channel_dir}" \
    "$(rapids-artifact-name conda_python cudf cudf --stable --cuda "${RAPIDS_CUDA_VERSION}")"
fi

if [[ "${INCLUDE_NOARCH:-false}" == "true" ]]; then
  collect_conda_packages "${noarch_channel_dir}" \
    "${noarch_dir}/cudf" "${noarch_dir}/dask-cudf" "${noarch_dir}/cudf-polars"
  record_package_artifact cudf_noarch "${noarch_channel_dir}" \
    "$(rapids-artifact-name conda_python cudf cudf --pure --arch any --cuda "${RAPIDS_CUDA_VERSION}")"
fi

if [[ "${INCLUDE_QUENT:-false}" == "true" ]]; then
  record_package_artifact cudf_polars_quent "${quent_dir}" \
    "$(rapids-artifact-name conda_python cudf-polars-quent cudf --stable)"
fi
