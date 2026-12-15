#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
mkdir "$work/jit" "$work/driver"
cp -a --reflink=auto "$LIBCUDF_KERNEL_CACHE_PATH/." "$work/jit/"
driver_cache="${CUDA_CACHE_PATH:-$HOME/.nv/ComputeCache}"
if [[ -d "$driver_cache" ]]; then
    cp -a --reflink=auto "$driver_cache/." "$work/driver/"
fi
printf 'Starting JIT cache fingerprint: '
(cd "$work/jit" && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum | sha256sum)

cases=ParquetReaderTest.DeltaSkipRowsWithNulls:ParquetDeletionVectorsTest.CustomRowIndexColumn
run_trial() {
    local side=$1
    local report_directory=$2
    shift 2
    local trial
    trial=$(mktemp -d "$work/trial.XXXXXX")
    cp -a --reflink=auto "$work/jit" "$trial/jit"
    cp -a --reflink=auto "$work/driver" "$trial/driver"
    report_directory=${report_directory:-"$trial/xml"}
    mkdir -p "$report_directory"
    (
        unset CUDF_PARQUET_AB_BASELINE
        if [[ "$side" == baseline ]]; then export CUDF_PARQUET_AB_BASELINE=1; fi
        export LIBCUDF_KERNEL_CACHE_PATH="$trial/jit"
        export CUDA_CACHE_PATH="$trial/driver"
        export GTEST_OUTPUT="xml:$report_directory/"
        printf 'Parquet A/B %s %s\n' "$side" "$*"
        timeout 30m ./ci/run_cudf_ctests.sh "$@"
        python3 - "$report_directory/PARQUET_READER_TEST.xml" <<'PY'
import sys
import xml.etree.ElementTree as ET

expected = {
    ("ParquetReaderTest", "DeltaSkipRowsWithNulls"),
    ("ParquetDeletionVectorsTest", "CustomRowIndexColumn"),
}
tests = {
    (case.get("classname"), case.get("name")): case.get("time")
    for case in ET.parse(sys.argv[1]).iter("testcase")
    if case.get("result") == "completed"
}
for fixture, name in sorted(expected):
    print(f"{fixture}.{name}: {tests[fixture, name]} s")
PY
    )
    rm -rf -- "$trial"
}

run_trial baseline "" -j20
run_trial candidate "${GTEST_OUTPUT#xml:}" -j20
export GTEST_FILTER="$cases"
for side in baseline candidate candidate baseline baseline candidate; do
    run_trial "$side" "" -j1 -R '^PARQUET_READER_TEST$'
done
