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


@pytest.mark.parametrize("tz", [None, "UTC", "Europe/Paris"])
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


def test_utc_dtype_identity_preserved_in_pandas_mode():
    source = pd.date_range("2020-01-01", periods=3, tz="UTC", name="dates")
    with cudf.option_context("mode.pandas_compatible", True):
        actual = cudf.DatetimeIndex(source)
        assert actual.dtype.tz is source.dtype.tz
        assert actual[:0].intersection(actual).freq == source.freq
        with pytest.raises(ValueError, match="incompatible with 'tz=None'"):
            cudf.DatetimeIndex(actual, tz=None)
        converted = cudf.to_datetime(actual, utc=True)
        assert converted.freq == pd.to_datetime(source, utc=True).freq


@pytest.mark.parametrize("length,offset", [(15, 5), (1, 0), (5, 26)])
def test_intersect_regular_imported_datetime_ranges(length, offset):
    source = pd.date_range("2000-01-01", periods=40, freq="min")
    left, right = source[10:25], source[offset : offset + length]
    expected = left.intersection(right)
    with cudf.option_context("mode.pandas_compatible", True):
        actual = cudf.from_pandas(left).intersection(cudf.from_pandas(right))
    assert actual.freq == expected.freq
    assert actual.dtype == expected.dtype
    assert actual.to_numpy().tolist() == expected.to_numpy().tolist()


def test_imported_utc_scalar_retains_column_timezone():
    source = pd.DatetimeIndex(["2020-01-01", None], tz="UTC")
    with cudf.option_context("mode.pandas_compatible", True):
        actual = cudf.from_pandas(source)
        assert actual[0].tz is source[0].tz
        assert actual[1] is pd.NaT


@pytest.mark.parametrize(
    "right_indexer", [slice(None), slice(None, None, 3), [0, 4, 5, 10, 14]]
)
def test_intersect_datetime_ranges_with_different_frequencies(right_indexer):
    source = pd.date_range("2000-01-01", periods=40, freq="min")
    left, right = source[::2], source[right_indexer]
    expected = left.intersection(right)
    with cudf.option_context("mode.pandas_compatible", True):
        actual = cudf.from_pandas(left).intersection(cudf.from_pandas(right))
    assert actual.freq == expected.freq
    assert actual.to_numpy().tolist() == expected.to_numpy().tolist()


@pytest.mark.parametrize("tz", ["Europe/Paris", "Etc/GMT+5"])
@pytest.mark.parametrize("sort", [False, True])
@pytest.mark.parametrize(
    "freq,size",
    [("min", 4), ("min", 9), ("min", 4096), ("D", 9), ("D", 40), ("24h", 40)],
)
def test_intersect_timezone_ranges_with_different_ticks(tz, sort, freq, size):
    # Includes the March 31 transition in Paris for the full-sized ranges.
    source = pd.date_range("2024-03-30", periods=size, freq=freq, tz=tz)
    left, right = source[::2], source[::3]
    expected = left.intersection(right, sort=sort)
    with cudf.option_context("mode.pandas_compatible", True):
        actual = cudf.from_pandas(left).intersection(
            cudf.from_pandas(right), sort=sort
        )
    assert actual.freq == expected.freq
    pd.testing.assert_index_equal(actual.to_pandas(), expected)


@pytest.mark.parametrize("start", ["2024-03-31", "2024-10-27"])
@pytest.mark.parametrize("freq", ["h", "D"])
def test_intersect_after_removing_timezone(start, freq):
    source = pd.date_range(start, periods=6, freq=freq, tz="Europe/Paris")
    left, right = source.tz_localize(None), source[1:].tz_localize(None)
    expected = left.intersection(right)
    with cudf.option_context("mode.pandas_compatible", True):
        actual_left, actual_right = (
            cudf.from_pandas(index).tz_localize(None)
            for index in (source, source[1:])
        )
        assert actual_left.freq == left.freq
        assert actual_right.freq == right.freq
        actual = actual_left.intersection(actual_right)
    assert actual.freq == expected.freq
    pd.testing.assert_index_equal(actual.to_pandas(), expected)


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


@pytest.mark.parametrize("tz", [None, "UTC", "US/Eastern"])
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
