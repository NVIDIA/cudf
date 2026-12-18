# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

import cudf
from cudf.core._compat import PANDAS_GE_31
from cudf.testing import assert_eq


def _series(value, timezone, unit, sliced):
    values = np.array([None, value, None], dtype=f"datetime64[{unit}]")
    expected = pd.Series(
        pd.DatetimeIndex(values).tz_localize("UTC").tz_convert(timezone)
    )
    actual = cudf.from_pandas(expected)
    return (
        (expected.iloc[1:], actual.iloc[1:]) if sliced else (expected, actual)
    )


@pytest.mark.parametrize("unit", ["s", "us"])
@pytest.mark.parametrize("sliced", [False, True])
@pytest.mark.parametrize(
    "value,timezone",
    [
        ("32767-12-31T23:30:00", "Etc/GMT-1"),
        ("-32768-01-01T00:30:00", "Etc/GMT+1"),
    ],
)
@pytest.mark.parametrize(
    "component",
    ["year", "day_of_week", "day_of_year", "is_leap_year", "isocalendar"],
)
def test_calendar_rejects_local_year_overflow(
    value, timezone, unit, sliced, component
):
    _, actual = _series(value, timezone, unit, sliced)
    with pytest.raises(
        NotImplementedError, match="outside the int16 year range"
    ):
        result = getattr(actual.dt, component)
        if component == "isocalendar":
            result()


@pytest.mark.parametrize("unit", ["s", "us"])
@pytest.mark.parametrize("sliced", [False, True])
@pytest.mark.parametrize(
    "value,timezone",
    [
        ("32768-01-01T00:30:00", "Etc/GMT+1"),
        ("-32769-12-31T23:30:00", "Etc/GMT-1"),
    ],
)
def test_calendar_accepts_local_year_within_bounds(
    value, timezone, unit, sliced
):
    expected, actual = _series(value, timezone, unit, sliced)
    assert_eq(expected.dt.year, actual.dt.year)


def test_calendar_access_preserves_dst_fold_instants():
    expected = pd.to_datetime(
        ["2024-11-03 05:30", "2024-11-03 06:30"], utc=True
    ).tz_convert("America/New_York")
    actual = cudf.from_pandas(expected)
    assert actual.quarter.to_arrow().to_pylist() == expected.quarter.tolist()
    assert_eq(expected, actual.to_pandas())


@pytest.mark.parametrize("zone", ["America/Cuiaba", "Canada/Yukon"])
@pytest.mark.parametrize("unit", ["s", "ns"])
def test_localize_uses_historical_transitions_for_stored_utc(zone, unit):
    wall = pd.Series(
        [
            "2018-03-11 01:30:00",
            "2018-03-11 03:00:00",
            "2018-11-04 02:30:00",
            None,
        ],
        dtype=f"datetime64[{unit}]",
    )
    expected = wall.dt.tz_localize(zone, ambiguous="NaT", nonexistent="NaT")
    actual = cudf.from_pandas(wall).dt.tz_localize(zone)
    assert (
        actual.to_arrow()
        .cast(pa.int64())
        .equals(pa.Array.from_pandas(expected).cast(pa.int64()))
    )
    assert_eq(actual, expected)


@pytest.mark.parametrize("unit", ["s", "ms", "us"])
@pytest.mark.parametrize(
    "fmt,expected",
    [
        ("%m-%d", ["03-15", None, "01-02"]),
        ("%Y-%m-%d", ["-0044-03-15", None, "0001-01-02"]),
    ],
)
def test_format_negative_years_native(unit, fmt, expected):
    values = np.array(
        ["-0044-03-15", "NaT", "0001-01-02"], dtype=f"M8[{unit}]"
    )
    assert (
        cudf.Series(values).dt.strftime(fmt).to_arrow().to_pylist() == expected
    )


@pytest.mark.parametrize("unit", ["s", "ms", "us"])
@pytest.mark.parametrize(
    "fmt",
    [
        None,
        "%Y-%m-%d",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M:%S.%f",
        "%Y/%%Y/%Y %f %N",
        "%m-%d",
    ],
)
def test_strftime_mixed_astronomical_years(unit, fmt):
    values = np.array(
        [
            "-40000-03-01",
            "-0020-02-29",
            "0000-01-01",
            "0020-01-02",
            "2024-05-06T08:09:10.123",
            "44000-02-29",
            "NaT",
        ],
        dtype=f"datetime64[{unit}]",
    )
    expected = pd.DatetimeIndex(values)
    actual = cudf.DatetimeIndex(values)
    with cudf.option_context("mode.pandas_compatible", True):
        if not PANDAS_GE_31 and fmt in {"%Y/%%Y/%Y %f %N", "%m-%d"}:
            for source in (expected, actual):
                with pytest.raises(
                    NotImplementedError, match="strftime not yet supported"
                ):
                    source.strftime(fmt)
            return
        pd.testing.assert_index_equal(
            actual.strftime(fmt).to_pandas(), expected.strftime(fmt)
        )

        if PANDAS_GE_31:
            pd.testing.assert_index_equal(
                actual[4:5].strftime(fmt).to_pandas(),
                expected[4:5].strftime(fmt),
            )


@pytest.mark.skipif(not PANDAS_GE_31, reason="%N was added in pandas 3.1")
@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
@pytest.mark.parametrize("timezone", [None, "America/New_York"])
def test_strftime_nanoseconds(unit, timezone):
    values = np.array(
        [
            "1969-12-31T23:59:59.123456789",
            "2024-05-06T08:09:10.987654321",
            "NaT",
        ],
        dtype=f"M8[{unit}]",
    )
    expected = pd.Series(pd.DatetimeIndex(values, tz=timezone))
    actual = cudf.from_pandas(expected)
    with cudf.option_context("mode.pandas_compatible", True):
        for fmt in (
            "%H:%M:%S.%N/%%N/%%%N",
            "%N/%f",
            "%f/%N",
            "%%%N/%%f/%f",
            "%N %z" if timezone else "%N",
        ):
            assert_eq(expected.dt.strftime(fmt), actual.dt.strftime(fmt))


@pytest.mark.parametrize("unit", ["s", "ms", "us"])
@pytest.mark.parametrize(
    "fmt,expected",
    [
        ("%I", ["12", "01", "11", None]),
        ("%I:%M %p", ["12:15 AM", "01:02 PM", "11:45 PM", None]),
    ],
)
def test_strftime_far_future_twelve_hour_clock(unit, fmt, expected):
    values = np.array(
        [
            "10000-01-01T00:15:00",
            "2024-02-01T13:02:03",
            "44000-04-03T23:45:30",
            "NaT",
        ],
        dtype=f"datetime64[{unit}]",
    )
    actual = cudf.DatetimeIndex(values)
    with cudf.option_context("mode.pandas_compatible", False):
        assert actual.strftime(fmt).to_arrow().to_pylist() == expected
    with cudf.option_context("mode.pandas_compatible", True):
        for source in (pd.DatetimeIndex(values), actual):
            with pytest.raises(
                NotImplementedError, match="strftime not yet supported"
            ):
                source.strftime(fmt)


def test_strftime_early_positive_year():
    values = np.array(["0001-01-01"], dtype="datetime64[s]")
    series = cudf.Series(values)
    fmt = "%Y-%m-%d"
    assert series.dt.strftime(fmt).iloc[0] == "0001-01-01"
    with cudf.option_context("mode.pandas_compatible", True):
        actual = series.dt.strftime(fmt)
    assert actual.iloc[0] == pd.Series(values).dt.strftime(fmt).iloc[0]


@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
@pytest.mark.parametrize("compatible", [False, True])
def test_strftime_default(unit, compatible):
    values = np.array(
        ["2024-03-10", "2024-03-10T07:30:00.123456789", "NaT"],
        dtype=f"M8[{unit}]",
    )
    expected = pd.DatetimeIndex(values)
    actual = cudf.from_pandas(expected)
    with cudf.option_context("mode.pandas_compatible", compatible):
        assert_eq(expected.strftime(None), actual.strftime(None))
        assert_eq(
            pd.Series(expected).dt.strftime(None),
            cudf.Series(actual).dt.strftime(None),
        )


def test_strftime_default_native_early_year():
    values = np.array(["0001-01-01", "NaT"], dtype="datetime64[s]")
    result = cudf.Series(values).dt.strftime(None)
    assert result.to_arrow().to_pylist() == ["0001-01-01 00:00:00", None]


@pytest.mark.parametrize("compatible", [False, True])
def test_strftime_default_arrow_requires_format(compatible):
    dtype = pd.ArrowDtype(pa.timestamp("s"))
    with cudf.option_context("mode.pandas_compatible", compatible):
        with pytest.raises(TypeError):
            cudf.Series([0], dtype=dtype).dt.strftime(None)


@pytest.mark.parametrize("compatible", [False, True])
def test_strftime_default_timezone_requires_format(compatible):
    series = cudf.from_pandas(
        pd.Series(pd.date_range("2024-01-01", periods=2, tz="US/Eastern"))
    )
    with cudf.option_context("mode.pandas_compatible", compatible):
        with pytest.raises(NotImplementedError, match="explicit format"):
            series.dt.strftime(None)
