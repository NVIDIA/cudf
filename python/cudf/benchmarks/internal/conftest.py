# SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Defines pytest fixtures for internal benchmarks."""

from typing import Any

import pytest
from config import cudf
from utils import column_generators


@pytest.fixture
def column(request: pytest.FixtureRequest) -> Any:
    spec = request.param
    col = cudf.core.column.as_column(column_generators[spec.dtype](spec.rows))
    if spec.nulls:
        col[::2] = None
    return col
