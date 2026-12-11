# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the installed libcudf CTest suite in CI."""

import os
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory


def run():
    command = ["timeout", "30m", "./ci/run_cudf_ctests.sh", "-j20"]
    devices = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
    ).splitlines()
    if len(devices) != 1 or not devices[0].startswith("NVIDIA H100"):
        return subprocess.run(command).returncode

    # Overlapping these CUDA processes on H100 stretched out GROUPBY and the
    # regular suites enough to delay the last CTest target. Keep JOIN and
    # RESHAPE exclusive and leave 20 slots for smaller suites during COPYING,
    # ORC, and Parquet without letting two of those three overlap each other.
    reservations = {
        "JOIN_TEST": 100,
        "RESHAPE_TEST": 100,
        "COPYING_TEST": 80,
        "ORC_TEST": 80,
        "PARQUET_TEST": 80,
    }

    prefix = os.environ.get("INSTALL_PREFIX") or os.environ["CONDA_PREFIX"]
    manifest = Path(prefix) / "bin/gtests/libcudf/CTestTestfile.cmake"
    contents = manifest.read_text()
    for name, slots in reservations.items():
        prop = re.escape(
            f'set_tests_properties([=[{name}]=] PROPERTIES RESOURCE_GROUPS "gpus:'
        )
        contents, count = re.subn(
            rf'({prop})[0-9]+("\))', rf"\g<1>{slots}\2", contents
        )
        if count != 1:
            raise RuntimeError(
                f"Expected one GPU reservation for {name}, found {count}"
            )

    # Replace the manifest instead of writing through a conda package hard link.
    with TemporaryDirectory(dir=manifest.parent) as temporary:
        backup = Path(temporary) / manifest.name
        adjusted = Path(temporary) / "adjusted.cmake"
        adjusted.write_text(contents)
        manifest.rename(backup)
        try:
            adjusted.replace(manifest)
            print(
                f"H100 libcudf CTest GPU reservations: {reservations}",
                flush=True,
            )
            return subprocess.run(command).returncode
        finally:
            backup.replace(manifest)


if __name__ == "__main__":
    raise SystemExit(run())
