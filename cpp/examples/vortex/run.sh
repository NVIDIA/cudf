#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Build and run the Vortex read/write example with libcudf.
#
# 1. Ask before installing Pixi if needed, then use it to set up libcudf, CUDA and Rust.
# 2. Select the latest stable Vortex release unless --ref is given.
# 3. Build the C++ example and cache the Vortex CUDA library by commit.
# 4. Scan the sample or NDS-H data. Add --compare to time both formats.

set -euo pipefail

readonly pixi_installer=https://pixi.sh/install.sh
readonly vortex_url=https://github.com/vortex-data/vortex.git
readonly scale_factor=10
readonly lineitem_file="build/lineitem-sf$scale_factor.vortex"
readonly lineitem_parquet="build/lineitem-sf$scale_factor.parquet"
compare=false

# Show how to select a demo and a Vortex revision.
usage() {
  cat <<EOF
Usage: $0 [--ndsh] [--compare] [--ref REF]

If Pixi is missing, the script asks before installing it with curl.
To install Pixi yourself:
  curl -fsSL $pixi_installer | sh

From the cuDF repository root:

  # Convert the sample Parquet file to Vortex, verify it and time a GPU scan.
  ./cpp/examples/vortex/run.sh

  # Compare SF$scale_factor lineitem scans for the NDS-H queries, then read just the ship dates.
  ./cpp/examples/vortex/run.sh --ndsh
  ./cpp/examples/vortex/build/vortex --scan cpp/examples/vortex/$lineitem_file l_shipdate

  # Verify the same columns and compare Parquet and Vortex read times.
  ./cpp/examples/vortex/run.sh --compare
  ./cpp/examples/vortex/run.sh --ndsh --compare

  # Use a branch, tag or commit instead of the latest stable Vortex release.
  ./cpp/examples/vortex/run.sh --ref develop
  ./cpp/examples/vortex/run.sh --ndsh --ref 0.97.0
  ./cpp/examples/vortex/run.sh --ref 390302a43979701c9f59c015291237ea6e85da44

To run the commands separately after the sample demo:

  cd cpp/examples/vortex/build
  ./vortex --convert sample.parquet sample.vortex
  ./vortex --scan sample.vortex
  ./vortex --compare sample.parquet sample.vortex
EOF
}

# Use an existing Pixi installation or ask before installing it for the current user.
ensure_pixi() {
  if command -v pixi >/dev/null; then return; fi

  local bin_dir=${PIXI_BIN_DIR:-${PIXI_HOME:-$HOME/.pixi}/bin}
  export PATH="$PATH:$bin_dir"
  if [[ -x $bin_dir/pixi ]]; then return; fi

  local answer installer
  if [[ -t 0 && -t 2 ]] && command -v curl >/dev/null; then
    read -r -p "Run $pixi_installer to install Pixi in $bin_dir? [y/N] " answer
    if [[ ${answer,,} == y || ${answer,,} == yes ]]; then
      installer=$(curl -fsSL "$pixi_installer")
      PIXI_NO_PATH_UPDATE=1 PIXI_NO_TELEMETRY=1 sh <<<"$installer"
      return
    fi
  fi

  echo 'Pixi is required. See https://pixi.sh/latest/installation/' >&2
  return 1
}

# Run a command with libcudf and the toolchain from Vortex's vortex-cuda/pixi.toml.
with_pixi() {
  pixi exec -c rapidsai -c conda-forge \
    -s 'libcudf=26.06.01=cuda13_*' -s 'cuda-version=13.4' -s cuda-nvcc -s cuda-nvrtc \
    -s cuda-cudart-dev -s cxx-compiler -s 'cmake>=4.3,<5' -s ninja \
    -s 'rust=1.100' -s libclang -s clang -s uv -s 'git>=2.49' "$@"
}

# Print the commit SHA for the requested ref or the latest stable Vortex release.
#
# In Git's version order, the last X.Y.Z tag is the latest stable release.
# An annotated tag's commit (^{}) sorts after the tag itself.
resolve_revision() {
  local ref=$1 match revision
  if [[ $ref =~ ^[[:xdigit:]]{40}$ ]]; then
    echo "${ref,,}"
    return
  fi
  match=$(with_pixi git ls-remote --sort=version:refname "$vortex_url" "${ref:-refs/tags/*}" "$ref^{}" |
    awk -v ref="$ref" '
      { sub(/\^\{\}$/, "", $2) }
      ref == "" && $2 ~ /^refs\/tags\/[0-9]+\.[0-9]+\.[0-9]+$/ { result = $0 }
      ref != "" && ($2 == ref || $2 == "refs/heads/" ref || $2 == "refs/tags/" ref) { result = $0 }
      END { print result }') || return
  if [[ -z $match ]]; then
    echo "Could not find Vortex ref: ${ref:-latest release}" >&2
    return 1
  fi
  read -r revision ref <<<"$match"
  echo "Using Vortex ${ref#refs/*/} (${revision:0:12})" >&2
  echo "$revision"
}

# Check out the selected commit and build the Vortex CUDA library for this GPU.
build_vortex() (
  local revision=$1 vortex_src=$2 prefix
  echo 'Setting up CUDA, libcudf and Vortex with Pixi...'
  if [[ ! -d $vortex_src ]]; then
    with_pixi git -c advice.detachedHead=false clone --quiet --depth 1 --revision="$revision" \
      "$vortex_url" "$vortex_src"
  fi

  prefix=$(with_pixi printenv CONDA_PREFIX)
  export LIBCLANG_PATH="$prefix/lib"
  echo 'Building Vortex for your GPU...'
  cd "$vortex_src"
  with_pixi cargo build --quiet --locked --release -p vortex-cuda-ffi
)

# Build the C++ example, reusing the Vortex library for this commit if available.
build_example() {
  local revision=$1
  local vortex_src="$PWD/build/vortex-$revision"
  local -x CARGO_TARGET_DIR="$vortex_src/target"
  if [[ ! -f $CARGO_TARGET_DIR/release/libvortex_cuda_ffi.so ]]; then
    build_vortex "$revision" "$vortex_src"
    echo 'Building the C++ example...'
  fi

  with_pixi cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DVORTEX_SOURCE_DIR="$vortex_src" -DVORTEX_CARGO_TARGET_DIR="$CARGO_TARGET_DIR" >/dev/null
  with_pixi cmake --build build -- --quiet
}

# Time the selected columns in Vortex alone or in both formats.
scan_file() {
  local parquet=$1 vortex=$2
  shift 2
  if [[ $compare == true ]]; then
    build/vortex --compare "$parquet" "$vortex" "$@"
  else
    build/vortex --scan "$vortex" "$@"
  fi
}

# Convert the sample and time a GPU scan separately from verification.
run_sample() {
  local work=$1
  if [[ ! -e build/sample.parquet ]]; then
    cp ../../../java/src/test/resources/splittable.parquet build/sample.parquet
  fi

  build/vortex --convert build/sample.parquet "$work/sample.vortex"
  scan_file build/sample.parquet "$work/sample.vortex"
}

# Label a timed lineitem scan, reading all columns if none are listed.
scan_lineitem() {
  printf '%-12s ' "$1 columns"
  shift
  scan_file "$lineitem_parquet" "$lineitem_file" "$@"
}

# Generate lineitem once and compare a full scan with each query's column selection.
run_ndsh() {
  local work=$1 parquet=$lineitem_parquet
  if [[ ! -f $parquet && ( ! -f $lineitem_file || $compare == true ) ]]; then
    echo "Generating lineitem at scale factor $scale_factor..."
    with_pixi uvx --quiet tpchgen-cli@4.0.0 parquet \
      --tables lineitem --scale-factor "$scale_factor" --output-dir "$work"
    parquet="$work/lineitem.parquet"
  fi
  if [[ ! -f $lineitem_file ]]; then
    build/vortex --convert "$parquet" "$lineitem_file"
  fi
  if [[ $compare == true && $parquet != "$lineitem_parquet" ]]; then
    mv -n "$parquet" "$lineitem_parquet"
  fi

  echo "NDS-H SF$scale_factor lineitem: read times, not query runtimes"
  scan_lineitem All
  scan_lineitem Q1  l_returnflag l_linestatus l_quantity l_extendedprice l_discount \
                    l_shipdate l_orderkey l_tax
  scan_lineitem Q5  l_orderkey l_suppkey l_extendedprice l_discount
  scan_lineitem Q6  l_extendedprice l_discount l_shipdate l_quantity
  scan_lineitem Q9  l_suppkey l_partkey l_orderkey l_extendedprice l_discount l_quantity
  scan_lineitem Q10 l_extendedprice l_discount l_orderkey l_returnflag
}

# Build and run the selected demo, keeping temporary files separate from cached data.
main() (
  local ndsh=false ref='' revision work
  while (( $# )); do
    case $1 in
      --ndsh) ndsh=true ;;
      --compare) compare=true ;;
      --ref)
        if [[ -z ${2:-} || $2 == -* ]]; then usage >&2; exit 1; fi
        ref=$2
        shift
        ;;
      -h|--help) usage; exit 0 ;;
      *) usage >&2; exit 1 ;;
    esac
    shift
  done

  ensure_pixi
  cd "$(dirname "$0")"
  revision=$(resolve_revision "$ref")
  build_example "$revision"

  work=$(mktemp -d build/demo.XXXXXXXX)
  trap 'rm -rf -- "$work"' EXIT
  if [[ $ndsh == true ]]; then
    run_ndsh "$work"
  else
    run_sample "$work"
  fi
)

main "$@"
