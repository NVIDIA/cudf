# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

import cudf
from cudf.core._compat import PANDAS_GE_31
from cudf.testing import assert_eq


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 timezone bounds checks"
)
@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
def test_timezone_bounds_fallback_before_localization(unit):
    offset = np.timedelta64(9 * 3600 + 18 * 60 + 59, "s")
    ticks = np.iinfo(np.int64).min + int(offset // np.timedelta64(1, unit))
    values = np.array([ticks], dtype="int64").view(f"M8[{unit}]")
    with pytest.raises(pd.errors.OutOfBoundsDatetime, match="underflows past"):
        pd.DatetimeIndex(values).tz_localize("Asia/Tokyo")
    index = cudf.DatetimeIndex(values)
    with cudf.option_context("mode.pandas_compatible", True):
        with pytest.raises(NotImplementedError, match="near datetime bounds"):
            index.tz_localize("Asia/Tokyo")
    np.testing.assert_array_equal(
        index._column.astype(np.dtype("int64")).to_numpy(),
        np.array([ticks], dtype="int64"),
    )


@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
def test_timezone_localization_normal_range_stays_supported(unit):
    expected = pd.DatetimeIndex(["2024-01-01", "2024-01-02"]).as_unit(unit)
    actual = cudf.from_pandas(expected)
    with cudf.option_context("mode.pandas_compatible", True):
        result = actual.tz_localize("Europe/Berlin")
    assert_eq(expected.tz_localize("Europe/Berlin"), result)


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 anchored frequency preservation"
)
@pytest.mark.parametrize(
    "freq,start", [("W-SUN", "2020-03-01"), ("2W-MON", "2020-03-02")]
)
def test_weekly_frequency_retains_anchor(freq, start):
    index = cudf.date_range(start, periods=8, freq=freq)
    expected = pd.date_range(start, periods=8, freq=freq)
    expected_freq = pd.tseries.frequencies.to_offset(freq)
    assert_eq(expected, index)
    assert index.freq == expected_freq
    result = index.tz_localize("Europe/London")
    assert_eq(expected.tz_localize("Europe/London"), result)
    assert result.freq == expected_freq


@pytest.mark.parametrize(
    "ticks", [np.iinfo(np.int64).min + 1, np.iinfo(np.int64).max]
)
@pytest.mark.parametrize("zone", ["UTC", "Etc/UTC", "Etc/GMT"])
@pytest.mark.parametrize("unit", ["s", "ns"])
def test_utc_boundary_round_trip(ticks, zone, unit):
    values = np.array([ticks], dtype="int64").view(f"M8[{unit}]")
    with cudf.option_context("mode.pandas_compatible", True):
        localized = cudf.DatetimeIndex(values).tz_localize(zone)
        assert localized.tz == pd.DatetimeTZDtype(unit, zone).tz
        actual = localized.tz_localize(None)
    np.testing.assert_array_equal(actual._column.to_numpy(), values)


@pytest.mark.parametrize(
    "ticks,zone",
    [
        (np.iinfo(np.int64).max, "Etc/GMT-9"),
        (np.iinfo(np.int64).min + 1, "Etc/GMT+8"),
    ],
)
@pytest.mark.parametrize("field", ["quarter", "month", "is_month_end"])
def test_calendar_fields_reject_local_time_overflow(ticks, zone, field):
    values = np.array([ticks], dtype="int64").view("M8[ns]")
    actual = cudf.DatetimeIndex(values).tz_localize("UTC").tz_convert(zone)
    with pytest.raises(pd.errors.OutOfBoundsDatetime):
        getattr(actual, field)


def test_datetimeindex_explicit_timezone_none():
    source = pd.date_range("2020-01-01", periods=2, tz="UTC")
    with pytest.raises(ValueError, match="incompatible with 'tz=None'"):
        cudf.DatetimeIndex(cudf.from_pandas(source), tz=None)
    with pytest.raises(ValueError, match="timezone-aware dtype and tz=None"):
        cudf.DatetimeIndex([], tz=None, dtype=source.dtype)
    pd.testing.assert_index_equal(
        cudf.DatetimeIndex(source).to_pandas(), source
    )


@pytest.mark.parametrize("empty_first", [False, True])
def test_empty_intersection_retains_empty_frequency(empty_first):
    index = pd.date_range("2024-01-01", periods=4, freq="min", tz="UTC")
    empty = index[::2][:0]
    left, right = (empty, index) if empty_first else (index, empty)
    with cudf.option_context("mode.pandas_compatible", True):
        actual = cudf.date_range("2024-01-01", periods=4, freq="min", tz="UTC")
        empty_actual = actual[::2][:0]
        result = (
            empty_actual.intersection(actual)
            if empty_first
            else actual.intersection(empty_actual)
        )
    assert_eq(left.intersection(right), result)
    assert result.freq == empty.freq


def test_datetimeindex_explicit_timezone_none_arrow():
    dtype = pd.ArrowDtype(pa.timestamp("s", tz="UTC"))
    source = cudf.from_pandas(pd.Series([0, 1], dtype=dtype))
    with pytest.raises(ValueError, match="incompatible with 'tz=None'"):
        cudf.DatetimeIndex(source, tz=None)
    with pytest.raises(ValueError, match="timezone-aware dtype and tz=None"):
        cudf.DatetimeIndex([], tz=None, dtype=dtype)
