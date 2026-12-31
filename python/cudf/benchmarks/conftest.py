# SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Defines pytest fixtures for all benchmarks.

Most fixtures defined in this file represent one of the primary classes in the
cuDF ecosystem such as DataFrame, Series, or Index. Benchmarks describe the
objects they accept with the ``@benchmark_with_object(...)`` decorator in
``common/utils.py``, which applies indirect ``pytest.mark.parametrize`` over
lightweight specifications covering:
    - Class of object (DataFrame, Series, Index)
    - Dtype
    - Nullability
    - Size (rows for all, rows/columns for DataFrame)

Each fixture (`series`, `index`, `dataframe`, `indexedframe`, `frame_or_index`)
is function-scoped and constructs a fresh object on demand from
``request.param`` via ``build_object``.

In addition to the above fixtures, we also provide specialized fixtures:
    - axis: Parametrized over ``0`` (AxisIndex) and ``1`` (AxisColumn).
    - rangeindex: Since RangeIndex always holds int64 data and cannot hold
      nulls, it is provided as a separate fixture parametrized over
      ``NUM_ROWS``.
"""

import os
import sys
from typing import Any

import pytest

# TODO: Rather than doing this path hacking (including the sessionstart and
# sessionfinish hooks), we could just make the benchmarks a (sub)package to
# enable relative imports. A minor change to consider when these are ported
# into the main repo.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "common"))

from config import (
    NUM_ROWS,
    collect_ignore,  # noqa: F401
    cudf,
    pytest_collection_modifyitems,  # noqa: F401
    pytest_sessionfinish,  # noqa: F401
    pytest_sessionstart,  # noqa: F401
)
from utils import build_object


@pytest.fixture(params=(0, 1), ids=("AxisIndex", "AxisColumn"))
def axis(request: pytest.FixtureRequest) -> int:
    return request.param


@pytest.fixture
def series(request: pytest.FixtureRequest) -> Any:
    return build_object(request.param)


@pytest.fixture
def index(request: pytest.FixtureRequest) -> Any:
    return build_object(request.param)


@pytest.fixture
def dataframe(request: pytest.FixtureRequest) -> Any:
    return build_object(request.param)


@pytest.fixture
def indexedframe(request: pytest.FixtureRequest) -> Any:
    return build_object(request.param)


@pytest.fixture
def frame_or_index(request: pytest.FixtureRequest) -> Any:
    return build_object(request.param)


# TODO: Decide where to incorporate RangeIndex and MultiIndex fixtures.
@pytest.fixture(params=NUM_ROWS)
def rangeindex(request: pytest.FixtureRequest) -> Any:
    return cudf.RangeIndex(request.param)
