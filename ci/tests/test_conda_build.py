# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

CI = Path(__file__).resolve().parents[1]


class TestCondaBuild(unittest.TestCase):
    def run_build(
        self, subdir="linux-64", failure="", runtime=False, noarch=False
    ):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        (root / "ci").mkdir()
        (root / "python/cudf/cudf").mkdir(parents=True)
        for name in [
            "build_conda.sh",
            "build_conda_runtime.sh",
            "build_conda_noarch.sh",
            "build_conda_common.sh",
            "build_common.sh",
        ]:
            shutil.copy2(CI / name, root / "ci" / name)
        binary = root / "bin"
        binary.mkdir()
        driver = binary / "driver"
        shutil.copy2(CI / "tests/conda_build_fixture.py", driver)
        driver.chmod(0o755)
        for name in [
            "rattler-build",
            "conda",
            "sccache",
            "rapids-generate-version",
            "rapids-artifact-name",
            "rapids-logger",
        ]:
            (binary / name).symlink_to(driver)
        for name, content in {
            "rapids-configure-sccache": ":\n",
            "rapids-datetime-string": ":\n",
            "rapids-rattler-channel-string": 'RATTLER_ARGS=(--output-dir "$RAPIDS_CONDA_BLD_OUTPUT_DIR"); RATTLER_CHANNELS=()\n',
        }.items():
            (binary / name).write_text(content)
        state = root / "state"
        state.mkdir()
        env = dict(
            os.environ,
            PATH=f"{binary}:{os.environ['PATH']}",
            BUILD_STATE=str(state),
            BUILD_SUBDIR=subdir,
            BUILD_FAILURE=failure,
            RAPIDS_CONDA_BLD_OUTPUT_DIR=str(root / "output"),
            RAPIDS_ARTIFACTS_DIR=str(root / "artifacts"),
            RAPIDS_CONDA_ARCH="linux64",
            RAPIDS_CUDA_VERSION="12.9.2",
            GITHUB_OUTPUT=str(root / "github-output"),
        )
        script = (
            "build_conda_noarch.sh"
            if noarch
            else ("build_conda_runtime.sh" if runtime else "build_conda.sh")
        )
        result = subprocess.run(
            ["bash", f"ci/{script}"],
            cwd=root,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=20,
        )
        return root, state, result

    def test_dependency_release_and_collection(self):
        for subdir, runtime in [
            ("linux-64", False),
            ("linux-aarch64", False),
            ("linux-64", True),
        ]:
            with self.subTest(subdir=subdir, runtime=runtime):
                root, state, result = self.run_build(subdir, runtime=runtime)
                self.assertEqual(result.returncode, 0, result.stdout)

                def timestamp(name):
                    return float((state / name).read_text())

                self.assertLess(
                    timestamp("pylibcudf.start"), timestamp("libcudf.done")
                )
                for package, native in [
                    ("cudf_streaming", "libcudf-streaming"),
                    ("cudf_kafka", "libcudf_kafka"),
                ]:
                    self.assertGreaterEqual(
                        timestamp(package + ".start"),
                        timestamp("pylibcudf.done"),
                    )
                    self.assertGreaterEqual(
                        timestamp(package + ".start"),
                        timestamp(native + ".ready"),
                    )
                    self.assertLess(
                        timestamp(package + ".start"),
                        timestamp("libcudf.done"),
                    )
                native = {"libcudf", "libcudf-streaming", "libcudf_kafka"}
                if not runtime:
                    native |= {
                        "libcudf-example",
                        "libcudf-tests",
                        "libcudf-benchmarks",
                        "libcudf-streaming-tests",
                    }
                for directory, expected in [
                    (root / "output" / subdir, native),
                    (
                        root / "output-python/channel" / subdir,
                        {"pylibcudf", "cudf-streaming", "cudf_kafka"},
                    ),
                ]:
                    self.assertEqual(
                        {
                            p.name.split("-1.0.0-")[0]
                            for p in directory.glob("*.conda")
                        },
                        expected,
                    )
                outputs = dict(
                    line.split("=", 1)
                    for line in (root / "github-output")
                    .read_text()
                    .splitlines()
                )
                self.assertEqual(
                    outputs,
                    {
                        "libcudf_artifact_name": "conda_cpp-artifact",
                        "libcudf_output_dir": str(root / "output"),
                        "cudf_artifact_name": "conda_python-artifact",
                        "cudf_output_dir": str(root / "output-python/channel"),
                    },
                )

    def test_noarch_channel(self):
        root, _, result = self.run_build(subdir="noarch", noarch=True)
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertEqual(
            {
                p.name.split("-1.0.0-")[0]
                for p in (root / "output/noarch").glob("*.conda")
            },
            {"cudf", "dask-cudf", "cudf-polars", "custreamz"},
        )
        self.assertIn(
            "cudf_output_dir=" + str(root / "output"),
            (root / "github-output").read_text(),
        )

    def test_child_failures_propagate_and_drain(self):
        for failure in [
            "cpp",
            "cpp-final",
            "pylibcudf",
            "cudf_streaming",
            "cudf_kafka",
            "cython",
        ]:
            with self.subTest(failure=failure):
                root, state, result = self.run_build(failure=failure)
                self.assertFalse((root / "github-output").exists())
                self.assertNotEqual(result.returncode, 0, result.stdout)
                if failure == "cpp":
                    self.assertTrue(
                        (state / "pylibcudf.done").exists(), result.stdout
                    )
                if failure in ["cpp", "pylibcudf", "cython"]:
                    self.assertFalse(
                        (state / "cudf_streaming.start").exists(),
                        result.stdout,
                    )


if __name__ == "__main__":
    unittest.main()
