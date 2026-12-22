# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


import numpy as np
import pandas as pd
import pytest

import cudf


def test_index_rangeindex_searchsorted():
    # step > 0
    ridx = cudf.RangeIndex(-13, 17, 4)
    for i in range(len(ridx)):
        assert i == ridx.searchsorted(ridx[i], side="left")
        assert i + 1 == ridx.searchsorted(ridx[i], side="right")


@pytest.mark.parametrize(
    "range_args", [(0, 10, 2), (-13, 17, 4), (7, -14, -3), (0, 0, 1)]
)
@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize(
    "value",
    [-20, -1, 0, 7, 20, -np.inf, -12.5, -0.1, 0.0, 6.5, np.inf, np.nan],
)
@pytest.mark.parametrize("na_position", ["first", "last"])
def test_rangeindex_searchsorted_bounds(range_args, side, value, na_position):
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


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize(
    "args, key",
    [
        ((0, 75001, 25000), np.float16(np.inf)),
        ((-75000, 1, 25000), np.float16(-np.inf)),
        ((0, 75001, 25000), np.float16(2)),
        ((2**53 + 1, 2**53 + 5), float(2**53)),
        ((2**53 + 1, 2**53 + 5), np.longdouble(2**53)),
        ((-(2**53) - 4, -(2**53)), float(-(2**53))),
        ((1, -1, -3), 1.5),
    ],
)
def test_rangeindex_float_precision(args, key, side):
    with np.errstate(over="raise"):
        expected = pd.RangeIndex(*args)
        actual = cudf.RangeIndex(*args)
        assert actual.searchsorted(key, side=side) == expected.searchsorted(
            key, side=side
        )
        assert actual.get_slice_bound(key, side) == expected.get_slice_bound(
            key, side
        )


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("value", [np.int64(2), np.uint64(0), np.bool_(True)])
def test_rangeindex_numpy_scalar_search(value, side):
    expected = pd.RangeIndex(1, 5).searchsorted(value, side=side)
    actual = cudf.RangeIndex(1, 5).searchsorted(value, side=side)
    assert actual == expected
    assert type(actual) is type(expected)


@pytest.mark.parametrize(
    "value", [np.array([2]), np.array([0, 1, 3, 5], dtype="uint64")]
)
def test_rangeindex_numpy_array_search(value):
    expected = pd.RangeIndex(1, 5).searchsorted(value)
    actual = cudf.RangeIndex(1, 5).searchsorted(value)
    np.testing.assert_array_equal(actual.get(), expected, strict=True)
