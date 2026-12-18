# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from decimal import localcontext

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

import cudf
from cudf.core._compat import PANDAS_GE_31
from cudf.testing import assert_eq


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="checked timedelta reduction starts in pandas 3.1"
)
@pytest.mark.parametrize("klass", [cudf.Series, cudf.DataFrame])
def test_timedelta_sum_overflow(klass):
    half = np.iinfo(np.int64).max // 2
    values = np.array([half, half, half], dtype="m8[ns]")
    obj = klass(values)
    with pytest.raises(pd.errors.OutOfBoundsTimedelta, match="overflow"):
        obj.sum()


@pytest.mark.parametrize("axis", [0, None])
def test_timedelta_frame_sum_overflow(axis):
    frame = pd.DataFrame({"a": [2**62] * 3, "b": [0, 1, 2]}, dtype="m8[ns]")
    actual = cudf.from_pandas(frame)
    with np.errstate(invalid="ignore"):
        try:
            expected = frame.sum(axis=axis)
        except ValueError as exc:
            with pytest.raises(type(exc), match="overflow"):
                actual.sum(axis=axis)
        else:
            assert_eq(actual.sum(axis=axis), expected)


@pytest.mark.parametrize("arrow", [False, True])
def test_timedelta_frame_sum_large_values_cancel(arrow):
    frame = pd.DataFrame(
        {"a": [2**62, 2**62 + 2], "b": [-3, 0]}, dtype="m8[ns]"
    )
    if arrow:
        frame["b"] = pd.Series([-3, 0], dtype=pd.ArrowDtype(pa.duration("s")))
    with np.errstate(invalid="ignore"):
        expected = frame.sum(axis=None)
        result = cudf.from_pandas(frame).sum(axis=None)
    if arrow:
        assert result == expected
    else:
        assert result.dtype == expected.dtype
        np.testing.assert_equal(result, expected)


@pytest.mark.parametrize("axis", [0, None])
@pytest.mark.parametrize(
    "a,b", [([0, 2**54], [-(2**54), 1]), ([2**62], [-(2**62) + 2**53 + 1])]
)
def test_timedelta_frame_sum_cancellation_remainder(axis, a, b):
    frame = pd.DataFrame({"a": a, "b": b}, dtype="m8[ns]")
    expected = frame.sum(axis=axis)
    result = cudf.from_pandas(frame).sum(axis=axis)
    assert_eq(expected, result, check_exact=True)


def test_timedelta_frame_sum_unit_overflow():
    frame = cudf.DataFrame(
        {
            "a": np.array([10_000_000_000, 1], dtype="m8[s]"),
            "b": np.array([0, 1], dtype="m8[ns]"),
        }
    )
    with pytest.raises(OverflowError):
        frame.sum(axis=None)


@pytest.mark.parametrize(
    "kwargs", [{"skipna": False}, {"min_count": 3}, {"min_count": 4}]
)
def test_timedelta_frame_sum_missing(kwargs):
    frame = pd.DataFrame({"a": [1, None], "b": [3, 4]}, dtype="m8[ms]")
    expected = frame.sum(axis=None, **kwargs)
    result = cudf.from_pandas(frame).sum(axis=None, **kwargs)
    assert result.dtype == expected.dtype
    np.testing.assert_equal(result, expected)


@pytest.mark.parametrize(
    "kwargs, error", [({"skipna": 1}, ValueError), ({"unknown": 1}, TypeError)]
)
def test_timedelta_sum_invalid_arguments(kwargs, error):
    series = pd.Series([-(2**62)] * 2, dtype="m8[ns]")
    for obj in (series, cudf.from_pandas(series)):
        with pytest.raises(error, match=next(iter(kwargs))):
            obj.sum(**kwargs)


def test_timedelta_sum_large_values_cancel():
    maximum = np.iinfo(np.int64).max
    values = np.array([maximum, -maximum, 1], dtype="m8[ns]")
    assert cudf.Series(values).sum() == pd.Series(values).sum()


@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
def test_timedelta_sum_nat_boundary(unit):
    values = np.array([2**62, 2**62], dtype=f"timedelta64[{unit}]")
    ps, gs = pd.Series(values), cudf.Series(values)
    if PANDAS_GE_31:
        for series in (ps, gs):
            with pytest.raises(
                pd.errors.OutOfBoundsTimedelta, match="overflow"
            ):
                series.sum()
    else:
        with np.errstate(invalid="ignore"):
            expected = ps.sum()
            actual = gs.sum()
            if expected is pd.NaT:
                assert actual is pd.NaT
            else:
                assert actual == expected
                assert actual.unit == expected.unit


@pytest.mark.parametrize("value", [2**62, -(2**62)])
@pytest.mark.parametrize("count", [2, 3])
@pytest.mark.parametrize(
    "dtype", [np.dtype("m8[ns]"), pd.ArrowDtype(pa.duration("ns"))]
)
def test_timedelta_series_sum_boundaries(value, count, dtype):
    pser = pd.Series([value] * count, dtype=dtype)
    gser = cudf.from_pandas(pser)
    with np.errstate(invalid="ignore"):
        try:
            expected = pser.sum()
        except ValueError as exc:
            with pytest.raises(type(exc), match="overflow"):
                gser.sum()
        else:
            if expected is pd.NaT:
                assert gser.sum() is pd.NaT
            else:
                assert_eq(gser.sum(), expected)


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 exact duration sums")
def test_duration_sum_ignores_decimal_context():
    a = 5 * 10**18
    frame = pd.DataFrame(
        {"x": [a, a + 1], "y": [-a, -a]}, dtype="timedelta64[ns]"
    )
    with localcontext(prec=19):
        result = cudf.from_pandas(frame).sum(axis=None)
    assert result == frame.sum(axis=None) == pd.Timedelta(1, "ns")
