# SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


import numpy as np
import pandas as pd
import pytest

import cudf
from cudf.core.index import DatetimeIndex
from cudf.testing import assert_eq
from cudf.testing._utils import (
    assert_exceptions_equal,
)


@pytest.mark.parametrize(
    "data,dtype,freq",
    [
        ([10], "datetime64[ns]", "2ns"),
        ([10, 12, 14, 16], "datetime64[ns]", "2ns"),
        ([10, 11, 12, 13], "datetime64[ns]", "1ns"),
        ([100, 200, 300, 400], "datetime64[s]", "100s"),
        ([101, 201, 301, 401], "datetime64[ms]", "100ms"),
    ],
)
def test_datetime_index_with_freq(data, dtype, freq):
    actual = cudf.DatetimeIndex(data, dtype=dtype, freq=freq)
    expected = pd.DatetimeIndex(data, dtype=dtype, freq=freq)
    assert_eq(actual, expected)


@pytest.mark.parametrize(
    "data,dtype,freq",
    [
        ([10, 1232, 13244, 13426], "datetime64[ns]", "2ns"),
        ([10, 11, 12, 13], "datetime64[ns]", "1s"),
        ([10000, 200, 300, 400], "datetime64[s]", "100s"),
        ([107871, 201, 301, 401], "datetime64[ms]", "100ns"),
    ],
)
def test_datetime_index_freq_error(data, dtype, freq):
    assert_exceptions_equal(
        pd.DatetimeIndex,
        cudf.DatetimeIndex,
        ([data], {"dtype": dtype, "freq": freq}),
        ([data], {"dtype": dtype, "freq": freq}),
    )


def test_strings_with_utc_offset_not_implemented():
    with pytest.raises(NotImplementedError):
        DatetimeIndex(["2022-07-22 00:00:00+02:00"])


def test_dateimeindex_from_noniso_string():
    data = ["20160920", "20160925"]
    gdti = cudf.DatetimeIndex(data)
    pdti = pd.DatetimeIndex(data)

    assert_eq(gdti, pdti)


@pytest.mark.parametrize(
    "data",
    [
        [
            "2020-01-31",
            "2020-02-15",
            "2020-02-29",
            "2020-03-15",
            "2020-03-31",
            "2020-04-15",
            "2020-04-30",
        ],
        [43534, 43543, 37897, 2000],
    ],
)
@pytest.mark.parametrize("dtype", [None, "datetime64[ns]"])
def test_datetime_constructor(data, dtype):
    expected = pd.DatetimeIndex(data=data, dtype=dtype)
    actual = cudf.DatetimeIndex(data=data, dtype=dtype)

    assert_eq(expected, actual)

    expected = pd.DatetimeIndex(data=pd.Series(data), dtype=dtype)
    actual = cudf.DatetimeIndex(data=cudf.Series(data), dtype=dtype)

    assert_eq(expected, actual)


def test_from_pandas_datetimeindex_freq():
    expected = pd.date_range(start="1990-01-01", periods=10, freq="h")
    actual = cudf.from_pandas(expected)

    assert_eq(expected, actual)
    assert actual.freq is not None

    actual = cudf.Index(expected)
    assert_eq(expected, actual)
    assert actual.freq is not None


@pytest.mark.parametrize(
    "data",
    [
        [],
        (),
        [None],
        [None, None],
        pd.Series([], dtype="object"),
    ],
)
def test_datetime_index_empty_object_default_dtype(data):
    # Pandas's array_to_datetime falls back to "s" precision when no
    # concrete (non-NaT) datetime is observed (pandas-dev/pandas#55901).
    # cuDF should match so cudf.pandas-wrapped pd.DatetimeIndex([]) doesn't
    # diverge from plain pandas. Inputs to this test deliberately carry no
    # explicit dtype so cuDF's default-unit logic is what's exercised.
    pd_data = data
    gd_data = cudf.from_pandas(data) if isinstance(data, pd.Series) else data
    expected = pd.DatetimeIndex(pd_data)
    actual = cudf.DatetimeIndex(gd_data)
    assert actual.dtype == expected.dtype
    assert_eq(actual, expected)


@pytest.mark.parametrize(
    "values",
    [
        ["2020-01-01"],
        ["2020-01-01", "2020-01-02"],
        ["1970-01-01 00:00:00.000000"],
    ],
)
def test_datetime_index_string_input_us_default(values):
    # Non-empty string parsing should still resolve to [us] (pandas 3 default
    # when no nanosecond-precision component is present).
    expected = pd.DatetimeIndex(values)
    actual = cudf.DatetimeIndex(values)
    assert actual.dtype == expected.dtype
    assert_eq(actual, expected)


@pytest.mark.parametrize("tz", [None, "Etc/UTC", "Europe/Paris"])
def test_from_pandas_frame_preserves_datetimeindex_frequency(tz):
    index = pd.date_range(
        "2024-03-30", periods=4, freq="D", tz=tz, name="date"
    )
    expected = pd.DataFrame({"value": range(len(index))}, index=index)
    with cudf.option_context("mode.pandas_compatible", True):
        result = cudf.from_pandas(expected)
    assert result.index.freq == index.freq
    assert result.index.name == index.name
    assert str(result.index.dtype) == str(index.dtype)
    assert result.index._column.to_arrow().to_pylist() == index.tolist()


@pytest.mark.parametrize(
    "source_freq,requested_freq", [("D", "2D"), ("ME", "ME"), ("D", "D")]
)
def test_pandas_datetimeindex_explicit_frequency(source_freq, requested_freq):
    source = pd.date_range(
        "2024-03-30", periods=4, freq=source_freq, tz="Europe/Paris"
    )
    with cudf.option_context("mode.pandas_compatible", True):
        if source_freq != requested_freq:
            for cls in (pd.DatetimeIndex, cudf.DatetimeIndex):
                with pytest.raises(ValueError, match="frequency"):
                    cls(source, freq=requested_freq)
        else:
            result = cudf.DatetimeIndex(source, freq=requested_freq)
            assert result.freq == source.freq
            assert result._column.to_arrow().to_pylist() == source.tolist()


@pytest.mark.parametrize(
    "dtype,error",
    [
        ("datetime64[ms, Europe/Paris]", None),
        ("datetime64[ms, US/Eastern]", TypeError),
        ("datetime64[ms]", ValueError),
    ],
)
def test_pandas_datetimeindex_explicit_timezone_dtype(dtype, error):
    source = pd.date_range(
        "2024-03-30", periods=4, freq="D", tz="Europe/Paris", name="t"
    )
    with cudf.option_context("mode.pandas_compatible", True):
        if error is not None:
            for cls in (pd.DatetimeIndex, cudf.DatetimeIndex):
                with pytest.raises(error):
                    cls(source, dtype=dtype)
        else:
            expected = pd.DatetimeIndex(source, dtype=dtype)
            actual = cudf.DatetimeIndex(source, dtype=dtype)
            assert actual.freq == expected.freq
            assert actual.dtype == expected.dtype
            assert actual.name == expected.name
            assert actual._column.to_arrow().to_pylist() == expected.tolist()


@pytest.mark.parametrize("gpu_input", [False, True])
@pytest.mark.parametrize("kwargs", [{}, {"freq": None}, {"copy": True}])
@pytest.mark.parametrize("freq", ["h", "ME"])
def test_constructor_inherits_only_omitted_frequency(gpu_input, kwargs, freq):
    data = pd.date_range("2025-01-31", periods=3, freq=freq, name="dates")
    source = cudf.from_pandas(data) if gpu_input else data
    with cudf.option_context("mode.pandas_compatible", True):
        actual = cudf.DatetimeIndex(source, **kwargs)
    expected = pd.DatetimeIndex(data, **kwargs)
    assert actual.freq == expected.freq
    pd.testing.assert_index_equal(actual.to_pandas(), expected)


def test_gpu_calendar_frequency_override():
    data = pd.date_range("2025-01-31", periods=3, freq="ME")
    with cudf.option_context("mode.pandas_compatible", True):
        index = cudf.from_pandas(data)
        assert cudf.DatetimeIndex(index, freq="ME").freq == data.freq
        with pytest.raises(ValueError):
            cudf.DatetimeIndex(index, freq="h")


@pytest.mark.parametrize("tz", [None, "Etc/UTC", "US/Eastern"])
@pytest.mark.parametrize("freq", ["D", "24h", "ME"])
def test_imported_frequency_after_scalar_shift(tz, freq):
    source = pd.date_range("2024-03-08", periods=4, freq=freq, tz=tz)
    shift = np.timedelta64(2, "h")
    with cudf.option_context("mode.pandas_compatible", True):
        index = cudf.from_pandas(source)
        for actual, expected in (
            (index + shift, source + shift),
            (index - shift, source - shift),
        ):
            assert actual.freq == expected.freq
            pd.testing.assert_index_equal(actual.to_pandas(), expected)


@pytest.mark.parametrize(
    "positions", [[0, 2, 3], [0, 2], [2, 1], [0, 0], [0, -1]]
)
def test_datetime_index_after_take(positions):
    frame = pd.DataFrame(
        {"v": range(4)}, index=pd.date_range("2024", periods=4, freq="h")
    )
    result = cudf.from_pandas(frame).take(positions)
    expected = frame.take(positions)
    assert result.index.freq == expected.index.freq
    assert cudf.DatetimeIndex(result.index).freq == expected.index.freq
    assert_eq(result, expected)


@pytest.mark.parametrize("tz", [None, "America/New_York"])
def test_explicit_datetime_frequency_imports(tz):
    labels = pd.date_range("2024", periods=4, freq="h", tz=tz, name="when")
    with cudf.option_context("mode.pandas_compatible", False):
        native = cudf.Index(labels)
    with cudf.option_context("mode.pandas_compatible", True):
        for result in (
            native,
            cudf.DatetimeIndex(labels),
            cudf.from_pandas(labels),
            cudf.from_pandas(pd.Series(range(4), index=labels)).index,
        ):
            assert result.freq == labels.freq
            pd.testing.assert_index_equal(result.to_pandas(), labels)


def test_calendar_shift_clears_datetime_frequency():
    labels = pd.date_range("2024-01-28", periods=5, freq="D")
    index = cudf.from_pandas(labels)
    offset = cudf.DateOffset(months=1)
    for result in (index + offset, index - offset):
        assert result.freq is None
