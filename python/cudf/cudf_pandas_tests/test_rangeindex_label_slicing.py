# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from fractions import Fraction

import numpy as np
import pandas as xpd
import pytest

import cudf
from cudf.pandas import LOADED
from cudf.testing import assert_eq

if not LOADED:
    raise ImportError("These tests must be run with cudf.pandas loaded")

pd = xpd._fsproxy_slow


@pytest.mark.parametrize(
    "range_args", [(0, 12, 2), (-13, 17, 4), (7, -14, -3)]
)
@pytest.mark.parametrize(
    "bounds", [(-12.5, 6.5), (-0.1, np.inf), (np.inf, -np.inf)]
)
@pytest.mark.parametrize("kind", ["Series", "DataFrame"])
def test_rangeindex_float_label_slice(range_args, bounds, kind):
    index = pd.RangeIndex(*range_args)
    data = list(range(len(index)))
    if kind == "DataFrame":
        data = {"a": data}
    expected = getattr(pd, kind)(data, index=index).loc[slice(*bounds)]
    actual = getattr(xpd, kind)(data, index=xpd.RangeIndex(*range_args)).loc[
        slice(*bounds)
    ]
    assert isinstance(actual._fsproxy_wrapped, getattr(cudf, kind))
    assert_eq(expected, actual._fsproxy_slow)


@pytest.mark.parametrize(
    "args, labels",
    [
        ((0, 8, 2), slice(5.5, 0.5, -1)),
        ((1, 5), slice(np.uint64(0), None)),
        ((1, 5), slice(None, np.bool_(True))),
        ((0, 6, 2), slice(Fraction(2), Fraction(4))),
        ((10, 0, -2), slice(10.5, None, -1)),
        ((0, 10, 2), slice(-0.5, None, -1)),
        ((1, -1, -3), slice(None, 1.5)),
        ((1, -1, -3), slice(None, 0)),
        ((2**53 + 1, 2**53 + 5), slice(None, float(2**53))),
        ((2**53, 2**53 + 4), slice(None, float(2**53))),
    ],
)
def test_rangeindex_float_slice_read_and_write(args, labels, monkeypatch):
    data = list(range(len(range(*args))))
    expected = pd.Series(data, index=pd.RangeIndex(*args))
    actual = xpd.Series(data, index=xpd.RangeIndex(*args))
    monkeypatch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
    assert_eq(expected.loc[labels], actual.loc[labels]._fsproxy_slow)
    expected.loc[labels] = 99
    actual.loc[labels] = 99
    assert_eq(expected, actual._fsproxy_slow)


@pytest.mark.parametrize("kind", ["Series", "DataFrame"])
def test_strided_rangeindex_keeps_step_and_writes(monkeypatch, kind):
    data = list(range(6))
    if kind == "DataFrame":
        data = {"a": data}
    expected = getattr(pd, kind)(
        data, index=pd.RangeIndex(0, 12, 2, name="rows")
    )
    actual = getattr(xpd, kind)(
        data, index=xpd.RangeIndex(0, 12, 2, name="rows")
    )
    with monkeypatch.context() as m:
        m.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
        result = actual.loc[1.5:8.5:2]
        assert isinstance(result._fsproxy_wrapped.index, cudf.RangeIndex)
        assert result.index.step == 4
        actual.loc[5.5:0.5:-1] = 99
    assert_eq(expected.loc[1.5:8.5:2], result._fsproxy_slow)
    expected.loc[5.5:0.5:-1] = 99
    assert_eq(expected, actual._fsproxy_slow)


def test_empty_float_slice_rejects_mismatched_length():
    expected = pd.Series([0, 1, 2], index=pd.RangeIndex(0, 6, 2))
    actual = xpd.Series([0, 1, 2], index=xpd.RangeIndex(0, 6, 2))
    for series in (expected, cudf.from_pandas(expected), actual):
        with pytest.raises(ValueError):
            series.loc[4.5:1.5] = [9, 8]
    assert_eq(expected, actual._fsproxy_slow)


def test_unsorted_multiindex_assignment_preserves_data():
    for module in (pd, xpd):
        index = module.MultiIndex.from_tuples(
            [(20, "a"), (10, "b"), (30, "c")]
        )
        series = module.Series([0, 1, 2], index=index)
        with pytest.raises(pd.errors.UnsortedIndexError):
            series.loc[10:30] = 99
        assert series.tolist() == [0, 1, 2]
