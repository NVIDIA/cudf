# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from bisect import bisect_left, bisect_right

import cupy as cp
import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

import cudf
from cudf.testing import assert_eq


@pytest.mark.parametrize("side", ["left", "right"])
def test_searchsorted(side):
    index = pd.RangeIndex(1, 8, 2)
    values = [-2, 0, 1, 3, 8]
    expected = index.searchsorted(values, side=side)
    actual = cudf.from_pandas(index)
    assert_eq(expected, actual.searchsorted(values, side=side))
    assert_eq(expected, actual.searchsorted(values=values, side=side))
    assert_eq(expected, actual.searchsorted(values, side=side, sorter=None))
    assert_eq(expected, actual.searchsorted(values, side, None))
    assert_eq(expected, actual.searchsorted(values, side, None, True))


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("ascending", [True, False])
@pytest.mark.parametrize(
    "start, value",
    [(1, 1.5), (1, 3.0), (2**53 + 1, float(2**53))],
)
def test_searchsorted_float(side, ascending, start, value):
    index = pd.RangeIndex(start, start + 4)
    expected = index.searchsorted(value, side=side)
    if not ascending:
        index = index[::-1]
        side = "right" if side == "left" else "left"
        expected = len(index) - expected
    actual = cudf.from_pandas(index)
    position = actual.searchsorted(value, side=side, ascending=ascending)
    assert isinstance(position, (int, np.integer))
    assert position == expected
    assert (
        actual.searchsorted(value, side, None, ascending, "first") == expected
    )
    assert actual.searchsorted(value, side, ascending, "first") == expected
    assert "_column" not in vars(actual)


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("ascending", [True, False])
@pytest.mark.parametrize("na_position", ["first", "last"])
def test_searchsorted_nan(side, ascending, na_position):
    index = cudf.RangeIndex(1, 5) if ascending else cudf.RangeIndex(4, 0, -1)
    expected = 0 if na_position == "first" else len(index)
    assert (
        index.searchsorted(
            np.nan, side=side, ascending=ascending, na_position=na_position
        )
        == expected
    )
    assert "_column" not in vars(index)


def test_searchsorted_preserves_large_labels():
    index = pd.RangeIndex(0, 2**33, 2**32)
    values = [0, 2**32]
    with cudf.option_context("default_integer_bitwidth", 32):
        actual = cudf.from_pandas(index)
        expected = index.searchsorted(values)
        assert_eq(expected, actual.searchsorted(values))
        assert_eq(expected, actual.searchsorted(iter(values)))
        assert_eq(expected, actual.searchsorted(range(0, 2**33, 2**32)))
        assert_eq(expected, actual.searchsorted(index))
        assert_eq(expected, actual.searchsorted(actual))


def test_searchsorted_range_beyond_int64():
    keys = range(2**63 - 1, 2**63 + 2)
    index = cudf.RangeIndex(2**63 - 1, 2**63 + 2)
    assert_eq(np.arange(3), index.searchsorted(keys))


def test_index_rangeindex_searchsorted():
    # step > 0
    ridx = cudf.RangeIndex(-13, 17, 4)
    for i in range(len(ridx)):
        assert i == ridx.searchsorted(ridx[i], side="left")
        assert i + 1 == ridx.searchsorted(ridx[i], side="right")


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("ascending", [True, False])
@pytest.mark.parametrize("extra", [[], [-1], [-(2**64), 2**64]])
def test_searchsorted_wide_python_integers(side, ascending, extra):
    start = 2**53
    index = cudf.RangeIndex(start, start + 3)
    if not ascending:
        index = index[::-1]
    labels = [start, start + 1, 2**63, *extra]
    # Avoid NumPy's promotion of mixed signed and unsigned keys to float64.
    search = bisect_left if (side == "left") == ascending else bisect_right
    expected = np.array(
        [search(range(start, start + 3), key) for key in labels]
    )
    if not ascending:
        expected = len(index) - expected
    assert_eq(
        expected,
        index.searchsorted(iter(labels), side=side, ascending=ascending),
    )
    assert_eq(
        np.append(expected, 0),
        index.searchsorted(
            [*labels, None],
            side=side,
            ascending=ascending,
            na_position="first",
        ),
    )


@pytest.mark.parametrize("value", [True, np.bool_(False), [False, True]])
def test_searchsorted_boolean(value):
    expected = pd.RangeIndex(3).searchsorted(value)
    with cudf.option_context("mode.pandas_compatible", True):
        assert_eq(expected, cudf.RangeIndex(3).searchsorted(value))


@pytest.mark.parametrize("array", [np.asarray, cp.asarray])
@pytest.mark.parametrize(
    "value", [True, 1, np.uint64(2**63), 1.5, np.nan, [1], [np.float16(1.5)]]
)
def test_searchsorted_array_shape(array, value):
    expected = pd.RangeIndex(3).searchsorted(np.asarray(value))
    actual = cudf.RangeIndex(3).searchsorted(array(value))
    assert np.shape(actual) == expected.shape
    assert_eq(expected, actual)


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("ascending", [True, False])
@pytest.mark.parametrize("na_position", ["first", "last"])
def test_searchsorted_float_array(side, ascending, na_position):
    start = 2**53
    index = pd.RangeIndex(start, start + 5)
    keys = [float(start), float(start + 2), np.nan, None]
    actual = cudf.from_pandas(index if ascending else index[::-1])
    search_side = "left" if (side == "left") == ascending else "right"
    expected = index.searchsorted(keys[:2], side=search_side)
    if not ascending:
        expected = len(index) - expected
    missing = 0 if na_position == "first" else len(index)
    result = actual.searchsorted(
        cudf.Series(keys, nan_as_null=False),
        side=side,
        ascending=ascending,
        na_position=na_position,
    )
    assert_eq(np.append(expected, [missing, missing]), result)
    assert "_column" not in vars(actual)


@pytest.mark.parametrize("side", ["left", "right"])
def test_searchsorted_float32_subnormals(side):
    keys = np.array([-1e-45, -0.0, 0.0, 1e-45], dtype="float32")
    expected = pd.RangeIndex(-1, 2).searchsorted(keys, side=side)
    assert_eq(expected, cudf.RangeIndex(-1, 2).searchsorted(keys, side=side))


@pytest.mark.parametrize("dtype", ["int64", "float64"])
def test_searchsorted_large_range(dtype):
    index = cudf.RangeIndex(-(2**30), 2**30)
    keys = np.array([-(2**63), -1, 5, 2**63 - 1], dtype=dtype)
    expected = np.array([0, 2**30, 2**30 + 6, 2**31])
    assert_eq(expected, index.searchsorted(keys, side="right"))
    assert "_column" not in vars(index)


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("ascending", [True, False])
@pytest.mark.parametrize(
    "array", [np.asarray, cp.asarray, pa.array, cudf.DataFrame]
)
def test_searchsorted_uint64(side, ascending, array):
    start = 2**53
    index = cudf.RangeIndex(start, start + 3)
    if not ascending:
        index = index[::-1]
    keys = np.array([start, start + 1, 2**64 - 1], dtype="uint64")
    expected = np.array(
        [0, 1, 3] if (side == "left") == ascending else [1, 2, 3]
    )
    if not ascending:
        expected = len(index) - expected
    assert_eq(
        expected,
        index.searchsorted(array(keys), side=side, ascending=ascending),
    )
