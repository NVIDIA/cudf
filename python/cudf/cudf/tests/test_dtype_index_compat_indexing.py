# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

import cudf
from cudf.core._compat import PANDAS_GE_31


@pytest.mark.parametrize(
    "range_args", [(0, 10, 2), (-13, 17, 4), (7, -14, -3), (0, 0, 1)]
)
@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("value", [-20, -1, 0, 7, 20])
def test_rangeindex_searchsorted_integer_controls(range_args, side, value):
    gidx = cudf.RangeIndex(*range_args)
    ascending = gidx.step > 0
    ordered = np.asarray(list(range(*range_args)))
    if not ascending:
        ordered = ordered[::-1]
    expected = np.searchsorted(
        ordered,
        value,
        side=side if ascending else {"left": "right", "right": "left"}[side],
    )
    if not ascending:
        expected = len(gidx) - expected
    assert gidx.searchsorted(value, side=side, ascending=ascending) == expected


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 integer search positions"
)
@pytest.mark.parametrize(
    "range_args", [(0, 10, 2), (-13, 17, 4), (7, -14, -3), (0, 0, 1)]
)
@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize(
    "value", [-np.inf, -12.5, -0.1, 0.0, 6.5, np.inf, np.nan]
)
@pytest.mark.parametrize("na_position", ["first", "last"])
def test_rangeindex_searchsorted_float(range_args, side, value, na_position):
    gidx = cudf.RangeIndex(*range_args)
    ascending = gidx.step > 0
    ordered = np.asarray(list(range(*range_args)))
    if not ascending:
        ordered = ordered[::-1]
    expected = np.searchsorted(
        ordered,
        value,
        side=side if ascending else {"left": "right", "right": "left"}[side],
    )
    if not ascending:
        expected = len(gidx) - expected
    got = gidx.searchsorted(
        value, side=side, ascending=ascending, na_position=na_position
    )
    assert got == expected
    assert got == cudf.Index(
        list(range(*range_args)), dtype="int64"
    ).searchsorted(
        value, side=side, ascending=ascending, na_position=na_position
    )
