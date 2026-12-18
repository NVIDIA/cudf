# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pandas as pd
import pytest

import cudf
from cudf.core._compat import PANDAS_GE_31
from cudf.testing import assert_eq


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="checked timedelta multiplication"
)
def test_timedelta_multiply_unmatched_unsigned_factor():
    durations = pd.Series([1], dtype="m8[ns]")
    factors = pd.Series({1: 2**63 + 5}, dtype="uint64")
    left, right = cudf.from_pandas(durations), cudf.from_pandas(factors)
    expected = durations * factors
    assert_eq(expected, left * right)
    assert_eq(expected, right * left)


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="checked timedelta multiplication"
)
@pytest.mark.parametrize("as_frame", [False, True])
@pytest.mark.parametrize("labels", [[0, 0, 1], [0, 0, 2]])
def test_timedelta_multiply_repeated_factors(labels, as_frame):
    durations = pd.Series([1, -1, 1], index=labels, dtype="m8[ns]")
    # Nullable integers retain the exact ticks before alignment. Only a
    # missing label promotes a NumPy integer factor to float64.
    values = [2**53 + 1, None]
    factors = pd.Series(values, dtype="Int64")
    if 2 in labels:
        factors = factors.astype("float64")
    left = cudf.from_pandas(durations)
    right = cudf.Series(values, dtype="int64")
    if as_frame:
        durations, factors = durations.to_frame(), factors.to_frame()
        left, right = left.to_frame(), right.to_frame()
    expected = durations * factors
    assert_eq(expected, left * right)
    assert_eq(expected, right * left)


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="checked timedelta multiplication"
)
@pytest.mark.parametrize("freq", ["D", "-1D"])
@pytest.mark.parametrize("start", [1, 2, 3])
@pytest.mark.parametrize("tz", [None, "US/Pacific"])
def test_timedelta_multiply_index_freq(start, freq, tz):
    dates = pd.date_range("2024-03-09", periods=5, freq=freq)

    def multiply(module):
        left = module.date_range(dates[0], periods=2, freq=freq, tz=tz)
        right = module.date_range(dates[start], periods=2, freq=freq, tz=tz)
        durations = module.Series([1, 2], index=left, dtype="m8[ns]")
        return durations * module.Series([3, 4], index=right)

    assert multiply(cudf).index.freq == multiply(pd).index.freq


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="checked timedelta multiplication"
)
@pytest.mark.parametrize("positions", [[0, 0, 1], [0, 1, 3], [0, 0, 2]])
def test_timedelta_multiply_irregular_index(positions):
    dates = pd.date_range("2024-01-01", periods=4)
    durations = pd.Series(range(4), index=dates, dtype="m8[ns]")
    factors = pd.Series([3, 4], index=dates[:2])
    left = cudf.from_pandas(durations).take(positions)
    right = cudf.from_pandas(factors)
    expected = durations.take(positions) * factors
    for result in (left * right, right * left):
        assert_eq(result, expected)
        assert result.index.freq == expected.index.freq


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 duration arithmetic")
@pytest.mark.parametrize("both_multi", [True, False])
def test_duration_factor_disjoint_level_names(both_multi):
    left = pd.MultiIndex.from_arrays([[0, 1]], names=["sample"])
    right = pd.Index([1, 2], name="run")
    if both_multi:
        right = pd.MultiIndex.from_arrays([right])
    times = pd.Series([2, 4], dtype="timedelta64[ns]", index=left)
    factors = pd.Series([2, 3], index=right)
    with pytest.raises(ValueError, match="no overlapping index names"):
        times * factors
    with pytest.raises(ValueError, match="no overlapping index names"):
        cudf.from_pandas(times) * cudf.from_pandas(factors)


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 duration arithmetic")
@pytest.mark.parametrize(
    "left,right",
    [
        (pd.Index([0, 1]), pd.Index([1, 2])),
        (pd.RangeIndex(2), pd.RangeIndex(1, 3)),
        (pd.RangeIndex(2), pd.Index([1, 2])),
        (pd.RangeIndex(2), pd.Index([1, 2, 6])),
        (pd.RangeIndex(2), pd.Index([2**63 - 2, 2**63 - 1])),
        (pd.RangeIndex(2, 0, -1), pd.RangeIndex(3, 1, -1)),
        (pd.RangeIndex(0), pd.RangeIndex(1, 3)),
        (
            pd.date_range("2024-01-01", periods=2),
            pd.date_range("2024-01-02", periods=2),
        ),
    ],
)
@pytest.mark.parametrize("name", ["sample", "run"])
def test_timedelta_multiply_index_names(left, right, name):
    durations = pd.Series(1, index=left.rename("sample"), dtype="m8[ns]")
    factors = pd.Series(2, index=right.rename(name), dtype="int64")
    expected = durations * factors
    result = cudf.from_pandas(durations) * cudf.from_pandas(factors)
    with pd.option_context("future.infer_freq_returns_offset", True):
        assert_eq(expected, result)
    assert result.index.name == expected.index.name
    if isinstance(left, pd.DatetimeIndex):
        assert result.index.freq == expected.index.freq


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 duration arithmetic")
def test_timedelta_multiply_large_index_step():
    dates = pd.date_range("1900-01-01", periods=3, freq="120000D", unit="us")
    durations = pd.Series([1, 2], index=dates[:2], dtype="m8[ns]")
    factors = pd.Series([3, 4], index=dates[1:])
    result = cudf.from_pandas(durations) * cudf.from_pandas(factors)
    expected = durations * factors
    with pd.option_context("future.infer_freq_returns_offset", True):
        assert_eq(result, expected)
    assert result.index.freq == expected.index.freq == dates.freq


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 duration arithmetic")
@pytest.mark.parametrize("freq", ["W-SUN", "ME", "YE"])
@pytest.mark.parametrize("hour", [0, 12])
def test_timedelta_multiply_calendar_index(freq, hour):
    dates = pd.date_range("2026-01-04", periods=3, freq=freq)
    middle = pd.date_range(
        dates[1] + pd.Timedelta(hours=hour), periods=1, freq=freq
    )
    durations = pd.Series([1, 2, 3], index=dates, dtype="m8[ns]")
    factors = pd.Series([2], index=middle)
    result = cudf.from_pandas(durations).take([0, 2]) * cudf.from_pandas(
        factors
    )
    with pd.option_context("future.infer_freq_returns_offset", True):
        # pandas changes the frequency on take, while cuDF keeps it.
        assert_eq(result, durations.take([0, 2]) * factors, check_freq=False)
    assert result.index.freq == (None if hour else dates.freq)
