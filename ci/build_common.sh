#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

run_logged_build() (
  local log_file=$1
  shift
  exec > "${log_file}" 2>&1
  printf 'Build started at %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"

  # Keep socket paths short and outside directories replaced by staging restoration.
  local socket_dir
  socket_dir=$(mktemp -d /tmp/cudf-sccache.XXXXXX)
  export SCCACHE_SERVER_UDS="${socket_dir}/server.sock"
  trap '
    build_status=$?
    if [[ -S "${SCCACHE_SERVER_UDS}" ]]; then
      sccache --show-adv-stats || true
      sccache --stop-server >/dev/null 2>&1 || true
    fi
    rm -rf "${socket_dir}"
    # Buffered output receives its GitHub timestamp on replay, not during the build.
    printf "Build finished at %s (exit %s)\n" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "${build_status}"
  ' EXIT
  "$@"
)

wait_for_builds() {
  local status=0
  local pid log_file build_status
  # A bare wait hides child failures; wait for every child before publishing artifacts.
  while [[ $# -gt 0 ]]; do
    pid=$1
    log_file=$2
    shift 2
    build_status=0
    wait "${pid}" || build_status=$?
    printf '::group::%s (exit %s)\n' "${log_file}" "${build_status}"
    cat "${log_file}" || status=1
    printf '::endgroup::\n'
    if [[ "${build_status}" != 0 ]]; then
      status=1
    fi
  done
  return "${status}"
}

cleanup_builds() {
  # Prerequisite failures can exit before the regular waits and child cleanup.
  wait || true
}

check_cython_performance_hints() {
  local package_name=$1
  local build_log=$2

  rapids-logger "Checking for Cython performance warnings"
  if grep -Fq "performance hint:" "${build_log}"; then
    echo "Cython performance hints found in ${package_name} build:"
    grep -F "performance hint:" "${build_log}"
    exit 1
  fi
}

record_package_artifact() {
  local package_key=$1
  local output_dir=$2
  local artifact_name=$3
  {
    echo "${package_key}_artifact_name=${artifact_name}"
    echo "${package_key}_output_dir=${output_dir}"
  } >> "${GITHUB_OUTPUT}"
}
