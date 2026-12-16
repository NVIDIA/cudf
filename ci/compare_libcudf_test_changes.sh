#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
artifact=$(rapids-artifact-name conda_cpp libcudf cudf --cuda "$RAPIDS_CUDA_VERSION")
driver_cache="${CUDA_CACHE_PATH:-$HOME/.nv/ComputeCache}"

run_trial() {
    local label=$1
    local run=$2
    local sha=$3
    local trial="$work/$label"
    local -a packages
    mkdir -p "$trial/channel" "$trial/jit" "$trial/cuda" "$trial/xml"
    gh run download "$run" --repo NVIDIA/cudf --name "$artifact" --dir "$trial/channel"
    mapfile -d '' -t packages < <(
        find "$trial/channel" -type f \( -name "libcudf-[0-9]*_${sha}*.conda" -o \
            -name "libcudf-tests-[0-9]*_${sha}*.conda" \) -print0
    )
    if (( ${#packages[@]} != 2 )); then
        printf 'Expected exact libcudf and libcudf-tests packages for %s\n' "$sha" >&2
        exit 1
    fi
    printf '%s package: %s\n' "$label" "${packages[0]}" "$label" "${packages[1]}"
    cp -a --reflink=auto "$CONDA_PREFIX" "$trial/prefix"
    conda install --yes --offline --no-deps --force-reinstall --prefix "$trial/prefix" "${packages[@]}"

    # Both trials and the normal CTest run start from the untouched CI caches.
    cp -a --reflink=auto "$LIBCUDF_KERNEL_CACHE_PATH/." "$trial/jit/"
    if [[ -d "$driver_cache" ]]; then
        cp -a --reflink=auto "$driver_cache/." "$trial/cuda/"
    fi
    for seed in jit cuda; do
        printf '%s starting %s cache fingerprint: ' "$label" "$seed"
        (cd "$trial/$seed" && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum | sha256sum)
    done

    rapids-logger "Run libcudf $label gtests ($sha)"
    INSTALL_PREFIX="$trial/prefix" \
        LD_LIBRARY_PATH="$trial/prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
        GTEST_OUTPUT="xml:$trial/xml/" \
        LIBCUDF_KERNEL_CACHE_PATH="$trial/jit" CUDA_CACHE_PATH="$trial/cuda" \
        timeout 30m ./ci/run_cudf_ctests.sh -j20
    rm -rf -- "$trial"
}

run_trial upstream 49670652394 5656b6c
run_trial reorganization 49677715764 06a5467
conda list '^libcudf(-tests)?$'
