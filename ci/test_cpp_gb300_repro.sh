#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# TEMPORARY (DO NOT MERGE): run GB300_REPRO_TEST under each decompression configuration, each in
# its own process so that a sticky CUDA error in one run cannot affect the next.

set -euo pipefail

cd "$(dirname "$(realpath "${BASH_SOURCE[0]}")")"/../

source ./ci/test_cpp_common.sh

TEST_BIN="${CONDA_PREFIX}/bin/gtests/libcudf/GB300_REPRO_TEST"

nvidia-smi -q | grep -iE "Product Name|Product Architecture|Driver Version|CUDA Version" || true

declare -a SUMMARY=()

# run_case LABEL [VAR=VALUE ...] [-- GTEST_ARGS ...]
run_case() {
  local label=$1
  shift
  local -a vars=() args=()
  while (( $# > 0 )) && [[ $1 != "--" ]]; do vars+=("$1"); shift; done
  if (( $# > 0 )); then shift; args=("$@"); fi
  rapids-logger "${label}: ${vars[*]} ${args[*]:-}"
  set +e
  env "${vars[@]}" "${TEST_BIN}" "${args[@]}" 2>&1
  local rc=$?
  set -e
  SUMMARY+=("rc=${rc}  ${label}")
}

# Configurations, by name. nvcomp-default-backend is the one that failed in the nightly
# (set_decomp_env_vars0); it lets nvCOMP pick the hardware Decompression Engine. nvcomp-cuda-backend
# is the same but forces nvCOMP's CUDA backend. nvcomp-off uses cudf's own gpuinflate for GZIP.
declare -A CONFIGS=(
  [nvcomp-default-backend]="LIBCUDF_HOST_DECOMPRESSION=OFF LIBCUDF_NVCOMP_POLICY=ALWAYS"
  [nvcomp-cuda-backend]="LIBCUDF_HOST_DECOMPRESSION=OFF LIBCUDF_NVCOMP_POLICY=ALWAYS LIBCUDF_HW_DECOMPRESSION=OFF"
  [nvcomp-off]="LIBCUDF_HOST_DECOMPRESSION=OFF LIBCUDF_NVCOMP_POLICY=OFF"
  [host]="LIBCUDF_HOST_DECOMPRESSION=ON"
)

for codec in GzipMultiMember ZstdMultiFrame; do
  for config in nvcomp-default-backend nvcomp-cuda-backend nvcomp-off host; do
    # shellcheck disable=SC2086
    run_case "${codec} ${config}" ${CONFIGS[${config}]} -- "--gtest_filter=GB300ReproTest.${codec}"
  done
  # Synchronous launches, so the error points at the faulting kernel
  # shellcheck disable=SC2086
  run_case "${codec} nvcomp-default-backend CUDA_LAUNCH_BLOCKING=1" CUDA_LAUNCH_BLOCKING=1 \
    ${CONFIGS[nvcomp-default-backend]} -- "--gtest_filter=GB300ReproTest.${codec}"
done

rapids-logger "Summary"
printf '%s\n' "${SUMMARY[@]}"

# Report results without failing, so the log is the deliverable
exit 0
