#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

source rapids-configure-sccache
source rapids-datetime-string
# shellcheck source=ci/build_python_common.sh
source ./ci/build_python_common.sh

export CMAKE_GENERATOR=Ninja
rapids-generate-version | tee ./VERSION > ./python/cudf/cudf/VERSION
RAPIDS_PACKAGE_VERSION=$(<VERSION)
export RAPIDS_PACKAGE_VERSION
source rapids-rattler-channel-string

cpp_dir=${RAPIDS_CONDA_BLD_OUTPUT_DIR}
python_dir="${cpp_dir}-python"
channel_dir="${cpp_dir}-channels"
log_dir="${RAPIDS_ARTIFACTS_DIR}/conda-combined"
mkdir -p "${log_dir}"

cleanup_combined_build() {
  # Drain children before stopping their cache servers, including when a prerequisite fails.
  wait || true
  for port in 4226 4227 4228 4229; do
    SCCACHE_SERVER_PORT=${port} sccache --stop-server >/dev/null 2>&1 || true
  done
}
trap cleanup_combined_build EXIT

export SCCACHE_SERVER_PORT=4226
sccache --stop-server >/dev/null 2>&1 || true
# Staging restoration replaces the work directory; keep the daemon's client cache outside it.
XDG_CACHE_HOME="${cpp_dir}-sccache" \
  SCCACHE_S3_KEY_PREFIX="libcudf-${RAPIDS_CONDA_ARCH}" \
  SCCACHE_S3_USE_PREPROCESSOR_CACHE_MODE="${SCCACHE_S3_USE_PREPROCESSOR_CACHE_MODE:-true}" \
  SCCACHE_S3_PREPROCESSOR_CACHE_KEY_PREFIX="libcudf-${RAPIDS_CONDA_ARCH}-cuda${RAPIDS_CUDA_VERSION%%.*}-conda-preprocessor-cache" \
  sccache --start-server

run_logged_build "${log_dir}/cpp.log" \
  rattler-build build --recipe conda/recipes/libcudf --package-format conda:9 --test skip \
    "${RATTLER_ARGS[@]}" "${RATTLER_CHANNELS[@]}" &
cpp_pid=$!

publish_cpp_package() {
  local package=$1
  local pattern="${cpp_dir}/*/${package}-[0-9]*.conda"
  local -a packages=()
  # Rattler atomically renames complete archives into place, before the invocation finishes.
  until compgen -G "${pattern}" >/dev/null; do
    if ! kill -0 "${cpp_pid}" 2>/dev/null; then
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
  # Consumers must not read an index while the C++ invocation is rewriting it.
  conda index "${channel_dir}/${package}"
}

publish_cpp_package libcudf
RATTLER_CHANNELS=(--channel "${channel_dir}/libcudf" "${RATTLER_CHANNELS[@]}")
SCCACHE_SERVER_PORT=4227 run_logged_build "${log_dir}/pylibcudf.log" \
  build_conda_package pylibcudf "${python_dir}/pylibcudf" &
pylibcudf_pid=$!

publish_cpp_package libcudf-streaming
wait_for_builds "${pylibcudf_pid}" "${log_dir}/pylibcudf.log"
RATTLER_CHANNELS=(--channel "${python_dir}/pylibcudf" "${RATTLER_CHANNELS[@]}")
(
  RATTLER_CHANNELS=(--channel "${channel_dir}/libcudf-streaming" "${RATTLER_CHANNELS[@]}")
  SCCACHE_SERVER_PORT=4228 run_logged_build "${log_dir}/cudf_streaming.log" \
    build_conda_package cudf_streaming "${python_dir}/cudf_streaming"
) &
streaming_pid=$!

publish_cpp_package libcudf_kafka
(
  RATTLER_CHANNELS=(--channel "${channel_dir}/libcudf_kafka" "${RATTLER_CHANNELS[@]}")
  SCCACHE_SERVER_PORT=4229 run_logged_build "${log_dir}/cudf_kafka.log" \
    build_conda_package cudf_kafka "${python_dir}/cudf_kafka"
) &
wait_for_builds \
  "${cpp_pid}" "${log_dir}/cpp.log" \
  "${streaming_pid}" "${log_dir}/cudf_streaming.log" \
  "$!" "${log_dir}/cudf_kafka.log"

sccache --show-adv-stats
collect_conda_packages "${python_dir}"/*
rm -rf "${cpp_dir}/build_cache" "${channel_dir}"

# Keep the experiment's combined channel separate from the normal C++ and Python artifacts.
RAPIDS_PACKAGE_NAME="$(rapids-artifact-name conda_python cudf cudf --stable --cuda "${RAPIDS_CUDA_VERSION}")-combined"
export RAPIDS_PACKAGE_NAME
