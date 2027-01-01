#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

readonly pixi_installer=https://pixi.sh/install.sh
readonly vortex_url=https://github.com/vortex-data/vortex.git
readonly scale_factor=10
readonly lineitem_parquet="build/lineitem-sf$scale_factor.parquet"

# Show how to scan NDS-H data or work with local files.
usage() {
  cat <<EOF
Usage: $0 --ndsh [--compare] [--cold] [--preview]
       $0 --scan INPUT.vortex [INPUT.vortex ...] [--cold] [--columns COLUMN ...]
       $0 --convert INPUT.parquet NEW_OUTPUT.vortex [--preview]
       $0 --roundtrip INPUT.{parquet,vortex} [--preview]
       $0 --compare INPUT.parquet INPUT.vortex [--cold] [--columns COLUMN ...]

  --ndsh       Scan all 16 SF$scale_factor lineitem columns together, then one at a time.
               This times GPU reads, not queries. Add --compare to check and time Parquet reads.
  --scan       Time GPU reads of one or more Vortex files, one result per file.
  --convert    Write a new GPU-readable Vortex file from Parquet without reading it back.
  --roundtrip  Write a temporary Vortex file, read it on the GPU and check it against the input.
  --compare    Check that both files return the same data and compare read times.

Options (before --columns):
  --cold       Evict the input from the Linux page cache before each timed read.
  --preview    Allow preview encodings when writing. --ndsh caches a separate file.
  --workers N  Set the number of background workers. Use auto for all but one
               hardware thread. Defaults: auto for writes, 0 for reads.
  --ref REF    Use a Vortex tag, branch or full commit SHA instead of the latest release.

Examples from the cuDF root:
  ./cpp/examples/vortex/run.sh --ndsh --compare
  ./cpp/examples/vortex/run.sh --ndsh --compare --cold
  ./cpp/examples/vortex/run.sh --ndsh --preview --ref develop
  ./cpp/examples/vortex/run.sh --convert orders.parquet orders.vortex
  ./cpp/examples/vortex/run.sh --roundtrip orders.parquet
  ./cpp/examples/vortex/run.sh --roundtrip orders.vortex
  ./cpp/examples/vortex/run.sh --scan orders.vortex --workers auto
  ./cpp/examples/vortex/run.sh --scan data/*.vortex --columns price quantity
  ./cpp/examples/vortex/run.sh --compare orders.parquet orders.vortex

If Pixi is missing, the script asks before installing it. To install it yourself:
  curl -fsSL $pixi_installer | sh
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

# Use the same Pixi environment for the Rust library, C++ example and data generator.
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
  match=$(with_pixi git ls-remote --sort=version:refname "$vortex_url" "${ref:-refs/tags/*}" ${ref:+"$ref^{}"} |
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

  # Keep concurrent runs from relinking build/vortex between column scans.
  exec 9<.
  flock 9
  if [[ ! -f $CARGO_TARGET_DIR/release/libvortex_cuda_ffi.so ]]; then
    build_vortex "$revision" "$vortex_src"
    echo 'Building the C++ example...'
  fi

  with_pixi cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DVORTEX_SOURCE_DIR="$vortex_src" -DVORTEX_CARGO_TARGET_DIR="$CARGO_TARGET_DIR" >/dev/null
  with_pixi cmake --build build -- --quiet
}

# Generate Parquet in a temporary directory so an interrupted run leaves no partial file.
prepare_lineitem() (
  local file=$1 compare=$2 parquet=$lineitem_parquet work
  shift 2
  if [[ ! -f $parquet && ( ! -f $file || $compare == true ) ]]; then
    work=$(mktemp -d build/lineitem.XXXXXXXX)
    trap 'rm -rf -- "$work"' EXIT
    echo "Generating lineitem at scale factor $scale_factor..."
    with_pixi uvx --quiet tpchgen-cli@4.0.0 parquet \
      --tables lineitem --scale-factor "$scale_factor" --output-dir "$work"
    parquet="$work/lineitem.parquet"
  fi
  if [[ ! -f $file ]]; then build/vortex --convert "$parquet" "$file" "$@"; fi
  if [[ $compare == true && $parquet != "$lineitem_parquet" ]]; then
    mv -n "$parquet" "$lineitem_parquet"
  fi
)

# Scan the full table first, then each column in schema order.
run_ndsh() {
  local ref=$1 revision column compare=false preview=false
  local -a read_options=() write_options=() scan=(--scan)
  shift
  while (( $# )); do
    case $1 in
      --compare) compare=true; scan=(--compare "$lineitem_parquet") ;;
      --cold) read_options+=(--cold) ;;
      --preview) preview=true; write_options+=(--preview) ;;
      --workers)
        if [[ ! ${2:-} =~ ^(auto|[0-9]+)$ ]]; then
          echo '--workers requires a nonnegative integer or auto' >&2
          exit 1
        fi
        read_options+=(--workers "$2")
        write_options+=(--workers "$2")
        shift
        ;;
      *) echo "Unknown --ndsh option: $1. See --help." >&2; exit 1 ;;
    esac
    shift
  done

  ensure_pixi
  revision=$(resolve_revision "$ref")
  build_example "$revision"

  # Preview encodings can change between Vortex revisions.
  local file="build/lineitem-sf$scale_factor.vortex"
  if [[ $preview == true ]]; then file="${file%.vortex}-preview-${revision:0:12}.vortex"; fi
  prepare_lineitem "$file" "$compare" "${write_options[@]}"
  scan+=("$file" "${read_options[@]}")

  echo "NDS-H SF$scale_factor lineitem: GPU read times"
  printf '%-16s ' 'All columns'
  build/vortex "${scan[@]}"
  for column in l_orderkey l_partkey l_suppkey l_linenumber \
                l_quantity l_extendedprice l_discount l_tax \
                l_returnflag l_linestatus l_shipdate l_commitdate \
                l_receiptdate l_shipinstruct l_shipmode l_comment; do
    printf '%-16s ' "$column"
    build/vortex "${scan[@]}" --columns "$column"
  done
}

# Build in the example directory, but resolve user file paths from the caller's directory.
main() {
  local ndsh=false ref='' caller=$PWD
  local -a args=()
  while (( $# )); do
    case $1 in
      --ndsh)
        if [[ $ndsh == true ]]; then usage >&2; exit 1; fi
        ndsh=true
        ;;
      --ref)
        if [[ -z ${2:-} || $2 == -* ]]; then usage >&2; exit 1; fi
        ref=$2
        shift
        ;;
      -h|--help) usage; exit 0 ;;
      --columns) args+=("$@"); break ;;
      *) args+=("$1") ;;
    esac
    shift
  done

  cd "$(dirname "$0")"
  if [[ $ndsh == true ]]; then
    run_ndsh "$ref" "${args[@]}"
    return
  fi

  case ${args[0]:-} in
    --scan|--roundtrip) (( ${#args[@]} >= 2 )) || { usage >&2; exit 1; } ;;
    --convert|--compare) (( ${#args[@]} >= 3 )) || { usage >&2; exit 1; } ;;
    *) usage >&2; exit 1 ;;
  esac

  ensure_pixi
  local revision executable=$PWD/build/vortex
  revision=$(resolve_revision "$ref")
  build_example "$revision"
  cd "$caller"
  exec "$executable" "${args[@]}"
}

main "$@"
