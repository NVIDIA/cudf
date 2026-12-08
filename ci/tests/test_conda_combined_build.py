# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

CI = Path(__file__).resolve().parents[1]


class TestCombinedCondaBuild(unittest.TestCase):
    def run_build(self, subdir="linux-64", failure=""):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        (root / "ci").mkdir()
        (root / "python/cudf/cudf").mkdir(parents=True)
        for name in [
            "build_conda_combined.sh",
            "build_python_common.sh",
            "build_parallel.sh",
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
        )
        result = subprocess.run(
            ["bash", "ci/build_conda_combined.sh"],
            cwd=root,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=20,
        )
        return root, state, result

    def test_dependency_release_and_collection(self):
        for subdir in ["linux-64", "linux-aarch64"]:
            with self.subTest(subdir=subdir):
                root, state, result = self.run_build(subdir)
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
                self.assertEqual(
                    len(list((root / "output" / subdir).glob("*.conda"))), 9
                )

    def test_child_failures_propagate_and_drain(self):
        for failure in ["cpp", "cpp-final", "pylibcudf"]:
            with self.subTest(failure=failure):
                _, state, result = self.run_build(failure=failure)
                self.assertNotEqual(result.returncode, 0, result.stdout)
                if failure == "cpp":
                    self.assertTrue(
                        (state / "pylibcudf.done").exists(), result.stdout
                    )
                if failure != "cpp-final":
                    self.assertFalse(
                        (state / "cudf_streaming.start").exists(),
                        result.stdout,
                    )


if __name__ == "__main__":
    unittest.main()
