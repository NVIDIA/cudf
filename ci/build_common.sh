#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Each build owns its environment and sccache server so concurrent jobs cannot
# mix cache settings or statistics. Buffer logs to keep workflow groups intact;
# callers pass the background PID and log path together to wait_for_builds.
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
    # Pure-Python builds may never start a server; querying stats would start one.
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

# Accept PID/log pairs and replay each log after its child exits. Drain all jobs
# even when one fails so their diagnostics and cleanup finish before we return.
wait_for_builds() {
  local status=0
  local pid log_file build_status build_result
  # A bare wait hides child failures; wait for every child before publishing artifacts.
  while [[ $# -gt 0 ]]; do
    pid=$1
    log_file=$2
    shift 2
    build_status=0
    wait "${pid}" || build_status=$?
    build_result=PASSED
    if [[ "${build_status}" != 0 ]]; then
      build_result=FAILED
    fi
    printf '::group::%s: %s (exit %s)\n' "${build_result}" "${log_file}" "${build_status}"
    cat "${log_file}" || status=1
    printf '::endgroup::\n'
    if [[ "${build_status}" != 0 ]]; then
      # Keep the annotation outside collapsed groups so the failed log is easy to find.
      printf '::error title=Build failed::%s failed with exit code %s. See the FAILED log group above.\n' "${log_file}" "${build_status}"
      status=1
    fi
  done
  return "${status}"
}

cleanup_builds() {
  # An early parent exit must still wait for children to run their own cleanup.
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
  # Local reproductions do not have a GitHub Actions output file.
  if [[ -z "${GITHUB_OUTPUT:-}" ]]; then
    return 0
  fi
  # package-build.yaml uses these keys to upload Conda channels or individual wheels.
  {
    echo "${package_key}_artifact_name=${artifact_name}"
    echo "${package_key}_output_dir=${output_dir}"
  } >> "${GITHUB_OUTPUT}"
}
