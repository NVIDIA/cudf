# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare CTest reservations on the same H100 with identical initial caches."""

import os
import re
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

LIMITED_OVERLAP = {
    "JOIN_TEST": 100,
    "COPYING_TEST": 80,
    "RESHAPE_TEST": 100,
    "ORC_TEST": 80,
    "PARQUET_TEST": 80,
}
POLICIES = {
    "exclusive": dict.fromkeys(LIMITED_OVERLAP, 100),
    "limited-overlap": LIMITED_OVERLAP,
}


def update_reservations(manifest, policy):
    for name, slots in policy.items():
        prefix = re.escape(
            f'set_tests_properties([=[{name}]=] PROPERTIES RESOURCE_GROUPS "gpus:'
        )
        manifest, count = re.subn(
            rf'({prefix})\d+("\))', rf"\g<1>{slots}\2", manifest
        )
        if count != 1:
            raise RuntimeError(
                f"Expected one GPU reservation for {name}, found {count}"
            )
    return manifest


def run():
    command = ["timeout", "30m", "./ci/run_cudf_ctests.sh", "-j20"]
    devices = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
    ).splitlines()
    if len(devices) != 1 or "NVIDIA H100" not in devices[0]:
        return subprocess.run(command).returncode

    prefix = os.environ.get("INSTALL_PREFIX") or os.environ["CONDA_PREFIX"]
    installed = Path(prefix) / "bin/gtests/libcudf"
    manifest = installed / "CTestTestfile.cmake"
    original = manifest.read_text()
    updates = {
        label: update_reservations(original, policy)
        for label, policy in POLICIES.items()
    }
    testing = installed / "Testing"
    cache = Path(os.environ["LIBCUDF_KERNEL_CACHE_PATH"]).resolve()
    results = Path(os.environ["RAPIDS_TESTS_DIR"]).resolve()

    with (
        TemporaryDirectory(dir=cache.parent) as cache_dir,
        TemporaryDirectory(dir=installed) as ctest_dir,
    ):
        work = Path(cache_dir)
        saved = Path(ctest_dir)
        driver = work / "driver"
        driver.mkdir()
        original_driver = Path(
            os.environ.get(
                "CUDA_CACHE_PATH", str(Path.home() / ".nv/ComputeCache")
            )
        )
        if original_driver.is_dir():
            shutil.copytree(original_driver, driver, dirs_exist_ok=True)
        shutil.copytree(driver, work / "seed-driver")
        shutil.copytree(cache, work / "seed-libcudf")
        env = dict(os.environ, CUDA_CACHE_PATH=str(driver))

        code = subprocess.run(command, env=env).returncode
        if code:
            return code

        cache.rename(work / "standard-cache")
        if testing.exists():
            testing.rename(saved / "standard-testing")
        try:
            for label, updated in updates.items():
                driver.rename(work / f"{label}-old-driver")
                shutil.copytree(work / "seed-driver", driver)
                shutil.copytree(work / "seed-libcudf", cache)
                manifest.write_text(updated)
                target = results / f"h100-{label}"
                target.mkdir()
                print(
                    f"H100 scheduling probe: {label}: {POLICIES[label]}",
                    flush=True,
                )
                code = subprocess.run(
                    [*command, "--output-junit", str(target / "ctest.xml")],
                    env=dict(env, GTEST_OUTPUT=f"xml:{target}/"),
                ).returncode
                if code:
                    return code
                cache.rename(work / f"{label}-cache")
                if testing.exists():
                    testing.rename(saved / label)
        finally:
            manifest.write_text(original)
            if cache.exists():
                cache.rename(work / "probe-cache")
            (work / "standard-cache").rename(cache)
            if testing.exists():
                testing.rename(saved / "probe-testing")
            if (saved / "standard-testing").exists():
                (saved / "standard-testing").rename(testing)
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
