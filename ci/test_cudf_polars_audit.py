# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise audit orchestration without GitHub, S3, or a GPU."""

import json
import os
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = "cudf-polars-test-summary / build"
PRODUCER = "cudf-polars-polars-tests (spmd, default, 0, 2) / configuration"


def job(job_id, name, attempt, start="first", conclusion="success"):
    return {
        "id": job_id,
        "name": name,
        "run_attempt": attempt,
        "started_at": start,
        "completed_at": start,
        "conclusion": conclusion,
    }


@pytest.fixture
def environment(tmp_path):
    binaries = tmp_path / "bin"
    binaries.mkdir()
    scripts = {
        "rapids-init-pip": "",
        "rapids-retry": 'shift\nexec "$@"',
        "rapids-s3-path": "echo s3://test",
        "aws": "exit 0",
        "python": (
            'while [[ "$1" != --expected-jobs ]]; do shift; done\n'
            'cp "$2" "$OBSERVED_JOBS"'
        ),
        "gh": """case "$1" in
  api) cat "$JOB_PAGES" ;;
  run)
    [[ "$*" == *"--name cudf-polars-fallback-diagnostics-${ARTIFACT_ATTEMPT} --dir audit" ]] || exit 1
    mkdir audit
    cp "$AUDIT_JSON" audit/run-list-drift.json
    ;;
  *) exit 2 ;;
esac""",
    }
    for name, body in scripts.items():
        path = binaries / name
        path.write_text("#!/bin/bash\nset -euo pipefail\n" + body + "\n")
        path.chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{binaries}:{os.environ['PATH']}",
        "GITHUB_REPOSITORY": "NVIDIA/cudf",
        "GITHUB_RUN_ID": "123",
        "GITHUB_RUN_ATTEMPT": "3",
        "GITHUB_STEP_SUMMARY": str(tmp_path / "summary"),
        "SUMMARY_RESULT": "success",
        "JOB_PAGES": str(tmp_path / "jobs.json"),
        "AUDIT_JSON": str(tmp_path / "audit.json"),
        "ARTIFACT_ATTEMPT": "2",
        "OBSERVED_JOBS": str(tmp_path / "observed.json"),
    }
    Path(env["AUDIT_JSON"]).write_text(
        json.dumps({"status": "current", "errors": [], "differences": {}})
    )
    return tmp_path, env


def run_audit(environment, jobs):
    directory, env = environment
    Path(env["JOB_PAGES"]).write_text(json.dumps([{"jobs": jobs}]))
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/test.yaml").read_text()
    )
    script = workflow["jobs"]["cudf-polars-test-audit"]["steps"][0]["run"]
    return subprocess.run(
        ["bash", "-e", "-o", "pipefail", "-c", script],
        cwd=directory,
        env=env,
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize("copied", [False, True])
def test_summary_artifact_uses_execution_attempt(environment, copied):
    jobs = [job(20, SUMMARY, 2)]
    if copied:
        jobs.append(job(30, SUMMARY, 3))
    result = run_audit(environment, jobs)
    assert result.returncode == 0, result.stderr


def test_new_summary_does_not_reuse_old_artifact(environment):
    result = run_audit(
        environment,
        [job(20, SUMMARY, 2), job(30, SUMMARY, 3, start="new")],
    )
    assert result.returncode != 0


def test_failed_summary_does_not_reuse_artifact(environment):
    environment[1]["SUMMARY_RESULT"] = "failure"
    result = run_audit(environment, [job(20, SUMMARY, 2)])
    assert result.returncode != 0
    assert "summary did not finish successfully" in result.stderr


def test_missing_summary_fails(environment):
    assert run_audit(environment, []).returncode != 0


@pytest.mark.parametrize(
    "audit",
    [
        {"status": "incomplete", "errors": [], "differences": {}},
        {
            "status": "current",
            "errors": ["missing producer"],
            "differences": {},
        },
        {
            "status": "drift",
            "errors": [],
            "differences": {"key": {"stale": ["test"]}},
        },
        {
            "status": "drift",
            "errors": [],
            "differences": {"key": {"lost_gpu_execution": ["test"]}},
        },
    ],
)
def test_invalid_evidence_still_fails(environment, audit):
    Path(environment[1]["AUDIT_JSON"]).write_text(json.dumps(audit))
    assert run_audit(environment, [job(20, SUMMARY, 2)]).returncode != 0


def test_additions_remain_allowed(environment):
    Path(environment[1]["AUDIT_JSON"]).write_text(
        json.dumps(
            {
                "status": "drift",
                "errors": [],
                "differences": {"key": {"added": ["test"]}},
            }
        )
    )
    assert run_audit(environment, [job(20, SUMMARY, 2)]).returncode == 0


@pytest.mark.parametrize("latest_start", ["first", "new", None])
@pytest.mark.parametrize("conclusion", ["success", "failure", "cancelled"])
def test_producer_inventory_tracks_executions(
    environment, latest_start, conclusion
):
    directory, env = environment
    original = job(10, PRODUCER, 1)
    latest = job(30, PRODUCER, 3, start=latest_start, conclusion=conclusion)
    # A copied result has the same conclusion as its original execution.
    if latest_start == "first":
        original["conclusion"] = conclusion
    Path(env["JOB_PAGES"]).write_text(
        json.dumps([{"jobs": [original]}, {"jobs": [latest]}])
    )
    result = subprocess.run(
        [
            "bash",
            str(ROOT / "ci/run_cudf_polars_fallback_diagnostics.sh"),
            "--publish-audit",
        ],
        cwd=directory,
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    inventory = json.loads(Path(env["OBSERVED_JOBS"]).read_text())
    assert inventory == [original if latest_start == "first" else latest]
