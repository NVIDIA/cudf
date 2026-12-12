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
      wait_for_builds "${cpp_pid}" "${log_dir}/cpp.log" || return 1
      # The archive may have appeared between the glob and liveness checks.
      compgen -G "${pattern}" >/dev/null && break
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

# pylibcudf needs only libcudf; it need not wait for the full C++ invocation.
publish_cpp_package libcudf
RATTLER_CHANNELS=(--channel "${channel_dir}/libcudf" "${RATTLER_CHANNELS[@]}")
run_logged_build "${log_dir}/pylibcudf.log" \
  build_conda_package pylibcudf "${python_dir}/pylibcudf" &
pylibcudf_pid=$!

# Both bindings need pylibcudf and their matching native library. Keep each
# binding's extra channel local to its subshell so siblings cannot inherit it.
publish_cpp_package libcudf-streaming
wait_for_builds "${pylibcudf_pid}" "${log_dir}/pylibcudf.log"
RATTLER_CHANNELS=(--channel "${python_dir}/pylibcudf" "${RATTLER_CHANNELS[@]}")
(
  RATTLER_CHANNELS=(--channel "${channel_dir}/libcudf-streaming" "${RATTLER_CHANNELS[@]}")
  run_logged_build "${log_dir}/cudf_streaming.log" \
    build_conda_package cudf_streaming "${python_dir}/cudf_streaming"
) &
streaming_pid=$!

publish_cpp_package libcudf_kafka
(
  RATTLER_CHANNELS=(--channel "${channel_dir}/libcudf_kafka" "${RATTLER_CHANNELS[@]}")
  run_logged_build "${log_dir}/cudf_kafka.log" \
    build_conda_package cudf_kafka "${python_dir}/cudf_kafka"
) &
kafka_pid=$!

# Join every producer before publishing artifacts, including the remaining C++
# outputs that were not prerequisites for any Python build.
wait_for_builds \
  "${cpp_pid}" "${log_dir}/cpp.log" \
  "${streaming_pid}" "${log_dir}/cudf_streaming.log" \
  "${kafka_pid}" "${log_dir}/cudf_kafka.log"

# The C++ invocation already has a complete channel; merge the independently
# produced Python channels to preserve the two downstream artifact contracts.
collect_conda_packages "${python_channel_dir}" \
  "${python_dir}/pylibcudf" "${python_dir}/cudf_streaming" "${python_dir}/cudf_kafka"
rm -rf "${channel_dir}"

record_package_artifact libcudf "${cpp_dir}" \
  "$(rapids-artifact-name conda_cpp libcudf cudf --cuda "${RAPIDS_CUDA_VERSION}")"
record_package_artifact cudf "${python_channel_dir}" \
  "$(rapids-artifact-name conda_python cudf cudf --stable --cuda "${RAPIDS_CUDA_VERSION}")"
