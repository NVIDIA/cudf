#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# shellcheck source=ci/build_common.sh
source ./ci/build_common.sh

# Initialize once in the parent so every child recipe receives the same version
# and base Rattler arguments; per-build changes remain inside its subshell.
source rapids-datetime-string
export CMAKE_GENERATOR=Ninja
rapids-generate-version | tee ./VERSION > ./python/cudf/cudf/VERSION
RAPIDS_PACKAGE_VERSION=$(<VERSION)
export RAPIDS_PACKAGE_VERSION
source rapids-rattler-channel-string

build_conda_package() (
  local package=$1
  local output_dir=$2
  local -a build_args=("${RATTLER_ARGS[@]}")
  local index

  # Local reproductions can read the S3 cache but do not have the CI token for sccache-dist.
  if [[ "${CI:-false}" == "true" ]]; then
    export SCCACHE_DIST_AUTH_TYPE="${SCCACHE_DIST_AUTH_TYPE:-token}"
  else
    unset SCCACHE_DIST_AUTH_TYPE
  fi
  # Separate output channels avoid concurrent repodata updates by rattler-build.
  for index in "${!build_args[@]}"; do
    if [[ "${build_args[index]}" == "--output-dir" ]]; then
      build_args[index+1]="${output_dir}"
    fi
  done

  if [[ "${package}" == "libcudf" ]]; then
    # Unlike the Python recipes, libcudf restores a staging cache that replaces
    # its work directory. Start the daemon beforehand with its client cache
    # outside that directory so restoration cannot delete files it still needs.
    # The daemon needs the recipe's cache settings before the recipe runs;
    # other packages start their daemon automatically from inside their recipe.
    XDG_CACHE_HOME="${output_dir}-sccache" \
      SCCACHE_S3_KEY_PREFIX="libcudf-${RAPIDS_CONDA_ARCH}" \
      SCCACHE_S3_USE_PREPROCESSOR_CACHE_MODE="${SCCACHE_S3_USE_PREPROCESSOR_CACHE_MODE:-true}" \
      SCCACHE_S3_PREPROCESSOR_CACHE_KEY_PREFIX="libcudf-${RAPIDS_CONDA_ARCH}-cuda${RAPIDS_CUDA_VERSION%%.*}-conda-preprocessor-cache" \
      sccache --start-server
  fi

  rapids-logger "Building ${package}"
  # Specifying conda:9 lowers Zstandard from its default level 15 to reduce
  # packaging time with a small package-size increase.
  # Downstream jobs exercise the installed packages; these recipes have no package tests.
  rattler-build build --recipe "conda/recipes/${package}" \
      --package-format conda:9 --test skip \
      "${build_args[@]}" "${RATTLER_CHANNELS[@]}" 2>&1 | tee "${package}-build-output.log"

  if [[ "${package}" == "pylibcudf" || "${package}" == "cudf_streaming" ]]; then
    check_cython_performance_hints "${package}" "${package}-build-output.log"
  fi
  rm -rf "${output_dir}/build_cache"
)

collect_conda_packages() {
  local channel_dir=$1
  shift
  local output_dir package_file subdir
  for output_dir in "$@"; do
    for package_file in "${output_dir}"/*/*.conda; do
      [[ -f "${package_file}" ]] || continue
      subdir=${package_file%/*}
      subdir=${subdir##*/}
      mkdir -p "${channel_dir}/${subdir}"
      cp "${package_file}" "${channel_dir}/${subdir}/"
    done
  done
  # Consumers download this directory as a channel, so its index must include all collected packages.
  conda index "${channel_dir}"
}
