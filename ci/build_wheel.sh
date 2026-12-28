#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

# shellcheck source=ci/build_wheel_common.sh
source ./ci/build_wheel_common.sh

trap 'cleanup_builds' EXIT

RAPIDS_CUDA_MAJOR="${RAPIDS_CUDA_VERSION%%.*}"
RAPIDS_PY_CUDA_SUFFIX="$(rapids-wheel-ctk-name-gen "${RAPIDS_CUDA_VERSION}")"
AUDITWHEEL_EXCLUDES=(
  --exclude libcudf.so
  --exclude libcudf_streaming.so
  --exclude libkvikio.so
  --exclude "libnvcomp.so.*"
  --exclude librapids_logger.so
  --exclude librapidsmpf.so
  --exclude librmm.so
  --exclude "libucp.so.*"
  --exclude libucxx.so
  --exclude "libnvrtc.so.*"
  --exclude "libnvJitLink.so.*"
)

repair_wheel() {
  python -m auditwheel repair \
    "${AUDITWHEEL_EXCLUDES[@]}" \
    -w "${RAPIDS_WHEEL_BLD_OUTPUT_DIR}" \
    "$@"
}

add_wheel_constraint() {
  local package_name=$1
  local wheel_glob=$2
  local -a wheel_paths=()

  # auditwheel determines the final platform/ABI tag, so resolve its output
  # filename before recording the local direct-reference constraint.
  mapfile -t wheel_paths < <(compgen -G "${wheel_glob}")
  if (( ${#wheel_paths[@]} != 1 )); then
    echo "Expected exactly one wheel matching ${wheel_glob}, found ${#wheel_paths[@]}" >&2
    exit 1
  fi

  echo "${package_name}-${RAPIDS_PY_CUDA_SUFFIX} @ file://${wheel_paths[0]}" >> "${PIP_CONSTRAINT}"
}

build_libcudf_wheel() {
  SKBUILD_CMAKE_ARGS="-DUSE_NVCOMP_RUNTIME_WHEEL=ON" \
    build_package_wheel libcudf libcudf python/libcudf

  repair_wheel python/libcudf/dist/*

  WHEEL_EXPORT_DIR="$(mktemp -d)"
  unzip -d "${WHEEL_EXPORT_DIR}" "${RAPIDS_WHEEL_BLD_OUTPUT_DIR}"/*
  LIBCUDF_LIBRARY="$(find "${WHEEL_EXPORT_DIR}" -type f -name libcudf.so)"
  ./ci/check_symbols.sh "${LIBCUDF_LIBRARY}"

  if [[ "${RAPIDS_CUDA_MAJOR}" == "12" ]]; then
    libcudf_max_wheel_size=575M
  else
    libcudf_max_wheel_size=275M
  fi
  finalize_package_wheel \
    libcudf \
    python/libcudf \
    "${libcudf_max_wheel_size}" \
    "$(rapids-artifact-name wheel_cpp libcudf cudf --cuda "${RAPIDS_CUDA_VERSION}")"

  # Child shell variables do not reach sibling builds; publish the repaired
  # wheel through their shared constraint file instead.
  add_wheel_constraint libcudf "${RAPIDS_WHEEL_BLD_OUTPUT_DIR}/libcudf_*.whl"
}

build_libcudf_streaming_wheel() {
  build_package_wheel libcudf_streaming libcudf_streaming python/libcudf_streaming

  repair_wheel python/libcudf_streaming/dist/*

  finalize_package_wheel \
    libcudf_streaming \
    python/libcudf_streaming \
    2M \
    "$(rapids-artifact-name wheel_cpp libcudf-streaming cudf --cuda "${RAPIDS_CUDA_VERSION}")"

  add_wheel_constraint libcudf-streaming "${RAPIDS_WHEEL_BLD_OUTPUT_DIR}/libcudf_streaming_*.whl"
}

build_pylibcudf_wheel() {
  build_package_wheel \
    pylibcudf \
    pylibcudf \
    python/pylibcudf \
    --log pylibcudf-wheel-build-output.log \
    --stable
  check_cython_performance_hints pylibcudf pylibcudf-wheel-build-output.log

  repair_wheel python/pylibcudf/dist/*

  finalize_package_wheel \
    pylibcudf \
    python/pylibcudf \
    10M \
    "$(rapids-artifact-name wheel_python pylibcudf cudf --stable --cuda "${RAPIDS_CUDA_VERSION}")"

  add_wheel_constraint pylibcudf "${RAPIDS_WHEEL_BLD_OUTPUT_DIR}/pylibcudf_*.whl"
}

build_cudf_streaming_wheel() {
  build_package_wheel \
    cudf_streaming \
    cudf-streaming \
    python/cudf_streaming \
    --log cudf-streaming-wheel-build-output.log \
    --stable
  check_cython_performance_hints cudf-streaming cudf-streaming-wheel-build-output.log

  repair_wheel python/cudf_streaming/dist/*

  finalize_package_wheel \
    cudf_streaming \
    python/cudf_streaming \
    2M \
    "$(rapids-artifact-name wheel_python cudf-streaming cudf --stable --cuda "${RAPIDS_CUDA_VERSION}")"
}

build_cudf_polars_quent_wheel() {
  export RAPIDS_WHEEL_BLD_OUTPUT_DIR="${PWD}/wheel-output/cudf_polars_quent"
  # shellcheck source=ci/build_wheel_cudf_polars_quent.sh
  source ./ci/build_wheel_cudf_polars_quent.sh
  record_package_artifact cudf_polars_quent "${RAPIDS_WHEEL_BLD_OUTPUT_DIR}" "${RAPIDS_PACKAGE_NAME}"
}

# Pure-Python and Quent wheels have no native build prerequisites, so run them alongside libcudf.
extra_builds=()
if [[ "${INCLUDE_NOARCH:-false}" == "true" ]]; then
  run_logged_build cudf-parallel-build.log \
    build_noarch_wheel cudf cudf python/cudf 5M &
  extra_builds+=("$!" cudf-parallel-build.log)
  run_logged_build dask-cudf-parallel-build.log \
    build_noarch_wheel dask_cudf dask-cudf python/dask_cudf 1M &
  extra_builds+=("$!" dask-cudf-parallel-build.log)
  run_logged_build cudf-polars-parallel-build.log \
    build_noarch_wheel cudf_polars cudf-polars python/cudf_polars 2M &
  extra_builds+=("$!" cudf-polars-parallel-build.log)
fi

if [[ "${INCLUDE_QUENT:-false}" == "true" ]]; then
  run_logged_build cudf-polars-quent-parallel-build.log \
    build_cudf_polars_quent_wheel &
  extra_builds+=("$!" cudf-polars-quent-parallel-build.log)
fi

# Repair and validate libcudf before dependent builds resolve its local wheel.
run_logged_build libcudf-serial-build.log build_libcudf_wheel &
wait_for_builds "$!" libcudf-serial-build.log

# libcudf-streaming and pylibcudf both depend only on libcudf, so build them in
# parallel. RAPIDS_PY_API only affects --stable builds (pylibcudf), so exporting
# it here is a no-op for the libcudf-streaming C++ wheel.
export RAPIDS_PY_API="cp${RAPIDS_PY_VERSION//./}"
run_logged_build pylibcudf-parallel-build.log \
  build_pylibcudf_wheel &
pylibcudf_pid=$!

if [[ "${INCLUDE_STREAMING:-true}" == "true" ]]; then
  run_logged_build libcudf-streaming-parallel-build.log \
    build_libcudf_streaming_wheel &
  libcudf_streaming_pid=$!

  # cudf-streaming requires both wheels. Join their builds before its resolver
  # reads the constraint file they each appended to.
  wait_for_builds \
    "${libcudf_streaming_pid}" libcudf-streaming-parallel-build.log \
    "${pylibcudf_pid}" pylibcudf-parallel-build.log

  run_logged_build cudf-streaming-parallel-build.log \
    build_cudf_streaming_wheel &
  wait_for_builds \
    "$!" cudf-streaming-parallel-build.log \
    "${extra_builds[@]}"
else
  wait_for_builds \
    "${pylibcudf_pid}" pylibcudf-parallel-build.log \
    "${extra_builds[@]}"
fi
