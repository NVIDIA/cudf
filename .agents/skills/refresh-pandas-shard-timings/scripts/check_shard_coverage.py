# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path


def pytest_addoption(parser):
    parser.addoption("--shard-coverage-output", type=Path, required=True)


def pytest_collection_finish(session):
    # xdist requires all workers to collect the same node IDs.
    if (
        getattr(session.config, "workerinput", {}).get("workerid", "gw0")
        != "gw0"
    ):
        return
    with session.config.getoption("shard_coverage_output").open("w") as output:
        for item in session.items:
            marks = [
                (mark.name, repr(mark.args), repr(mark.kwargs))
                for mark in item.iter_markers()
                if mark.name in {"skip", "skipif", "xfail"}
            ]
            output.write(json.dumps((item.nodeid, marks)) + "\n")
