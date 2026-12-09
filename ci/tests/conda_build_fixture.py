#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import sys
import time
from pathlib import Path

state = Path(os.environ["BUILD_STATE"])
tool = Path(sys.argv[0]).name
args = sys.argv[1:]


def mark(name):
    (state / name).write_text(str(time.monotonic()))


def await_marker(name):
    deadline = time.monotonic() + 5
    while not (state / name).exists():
        if time.monotonic() > deadline:
            raise TimeoutError(name)
        time.sleep(0.01)


def publish(directory, name):
    subdir = directory / os.environ["BUILD_SUBDIR"]
    subdir.mkdir(parents=True, exist_ok=True)
    target = subdir / f"{name}-1.0.0-h0.conda"
    temporary = target.with_suffix(".partial")
    temporary.write_text("complete")
    mark(name + ".ready")
    temporary.replace(target)


if tool == "rapids-generate-version":
    print("1.0.0")
elif tool == "rapids-artifact-name":
    print(args[0] + "-artifact")
elif tool == "conda":
    directory = Path(args[1])
    assert all(
        p.read_text() == "complete" for p in directory.glob("*/*.conda")
    )
    (directory / "indexed").touch()
elif tool == "rattler-build":
    package = Path(args[args.index("--recipe") + 1]).name
    output = Path(args[args.index("--output-dir") + 1])
    failure = os.environ.get("BUILD_FAILURE")
    mark(package + ".start")
    if package == "libcudf":
        publish(output, "libcudf")
        await_marker("pylibcudf.start")
        if failure == "cpp":
            sys.exit(42)
        publish(output, "libcudf-streaming")
        publish(output, "libcudf_kafka")
        if not failure:
            await_marker("cudf_streaming.start")
            await_marker("cudf_kafka.start")
        if os.environ.get("BUILD_CPP_TESTS", "true") == "true":
            for name in [
                "libcudf-example",
                "libcudf-tests",
                "libcudf-benchmarks",
                "libcudf-streaming-tests",
            ]:
                publish(output, name)
        if failure == "cpp-final":
            sys.exit(44)
    elif package in ["pylibcudf", "cudf_streaming", "cudf_kafka"]:
        channels = [
            Path(args[i + 1])
            for i, value in enumerate(args)
            if value == "--channel"
        ]
        assert Path(os.environ["RAPIDS_CONDA_BLD_OUTPUT_DIR"]) not in channels
        assert all((channel / "indexed").exists() for channel in channels)
        required = ["libcudf"]
        if package != "pylibcudf":
            required += [
                "pylibcudf",
                "libcudf-streaming"
                if package == "cudf_streaming"
                else "libcudf_kafka",
            ]
            assert (state / "pylibcudf.done").exists()
        for name in required:
            assert any(
                list(channel.glob(f"*/{name}-[0-9]*.conda"))
                for channel in channels
            ), name
        if failure == package:
            sys.exit(43)
        if failure == "cython" and package == "pylibcudf":
            print("performance hint: test warning")
        publish(
            output,
            package.replace("_", "-")
            if package == "cudf_streaming"
            else package,
        )
    else:
        publish(output, package)
    (output / "indexed").touch()
    mark(package + ".done")
