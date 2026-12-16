# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import zoneinfo

import numpy as np
import pandas as pd
import pandas._testing as tm
import pytest

import cudf
from cudf.testing import assert_eq
from cudf.testing._utils import assert_exceptions_equal


@pytest.mark.parametrize(
    "item, expected",
    [
        ["2020-01-01", False],
        ["2020-01-01T00:00:00+00:00", True],
        ["2020-01-01T00:00:00-08:00", False],
        ["2019-12-31T16:00:00-08:00", True],
    ],
)
def test_contains_tz_aware(item, expected):
    dti = cudf.date_range("2020", periods=2, freq="D").tz_localize("UTC")
    result = item in dti
    assert result == expected


@pytest.mark.parametrize("tz", ["UTC", None])
def test_tz_attribute(tz):
    dti = cudf.date_range("2020", periods=2, freq="D", tz=tz)
    if tz is None:
        assert dti.tz is None
    else:
        # TODO(pandas3.0-min): Assert zoneinfo.ZoneInfo(tz) == dti.tz
        assert str(dti.tz) == tz


def test_tz_aware_attributes_local():
    data = [
        "2008-05-12 13:50:00",
        "2008-12-12 14:50:35",
        "2009-05-12 13:50:32",
    ]
    dti = cudf.DatetimeIndex(data).tz_localize("UTC").tz_convert("US/Eastern")
    result = dti.hour
    expected = cudf.Index([9, 9, 9], dtype="int32")
    assert_eq(result, expected)


@pytest.mark.parametrize(
    "field",
    [
        "year",
        "month",
        "day",
        "hour",
        "minute",
        "second",
        "microsecond",
        "nanosecond",
        "weekday",
        "dayofweek",
        "dayofyear",
        "day_of_year",
    ],
)
def test_dt_index(field):
    data = pd.DatetimeIndex(
        [pd.Timestamp(2020, 1, 2, 3, 4, 5, 6, nanosecond=7)]
    )
    gdf_data = cudf.DatetimeIndex(data)
    assert_eq(getattr(gdf_data, field), getattr(data, field), exact=False)


def test_dti_microsecond_includes_milliseconds():
    # DatetimeIndex.microsecond must include the whole-millisecond component
    # like pandas: 0.001002s -> 1002 microseconds (not 2). Values >= 1000
    # exercise the millisecond fold that plain sub-millisecond data misses.
    data = [
        "2010-01-01 00:00:00.001002",
        "2010-01-01 00:00:00.123456",
        "2010-01-01 00:00:00.000999",
        "2010-01-01 00:00:00.000000",
    ]
    pidx = pd.DatetimeIndex(data)
    gidx = cudf.from_pandas(pidx)

    expect = pidx.microsecond
    got = gidx.microsecond
    assert_eq(expect, got)
    assert got.dtype == np.dtype("int32")


@pytest.mark.parametrize(
    "attr",
    [
        "is_month_start",
        "is_month_end",
        "is_quarter_end",
        "is_quarter_start",
        "is_year_end",
        "is_year_start",
        "days_in_month",
        "timetz",
        "time",
        "date",
    ],
)
def test_dti_datetime_attributes(attr):
    data = [
        "2020-01-01",
        "2020-01-31",
        "2020-03-01",
        "2020-03-31",
        "2020-03-31",
        "2020-12-31",
        None,
    ]
    pd_dti = pd.DatetimeIndex(data, name="foo")
    cudf_dti = cudf.from_pandas(pd_dti)

    result = getattr(cudf_dti, attr)
    expected = getattr(pd_dti, attr)
    if isinstance(result, np.ndarray):
        # numpy doesn't assert object arrays with NaT correctly
        tm.assert_numpy_array_equal(result, expected)
    else:
        assert_eq(result, expected)


@pytest.mark.parametrize("attr", ["freq", "unit"])
def test_dti_properties(attr):
    pd_dti = pd.DatetimeIndex(
        ["2020-01-01", "2020-01-02"], dtype="datetime64[ns]"
    )
    cudf_dti = cudf.DatetimeIndex(
        ["2020-01-01", "2020-01-02"], dtype="datetime64[ns]"
    )

    result = getattr(cudf_dti, attr)
    expected = getattr(pd_dti, attr)
    assert result == expected


@pytest.mark.parametrize(
    "data,freq",
    [
        (["2020-01-31"], "ME"),
        (["2020-01-01", "2020-01-02", "2020-01-03"], "D"),
        (["2020-01-01", "2020-01-02"], "D"),
        (["2020-01-01", "2020-01-08", "2020-01-15"], "7D"),
        ([], "D"),
    ],
)
def test_dti_freq_setter(data, freq):
    pd_dti = pd.DatetimeIndex(data)
    cudf_dti = cudf.DatetimeIndex(data)
    pd_dti.freq = freq
    cudf_dti.freq = freq
    assert_eq(cudf_dti, pd_dti)
    assert cudf_dti.freq == pd_dti.freq


def test_dti_freq_setter_none_clears():
    pd_dti = pd.date_range("2020-01-01", periods=3, freq="D")
    cudf_dti = cudf.from_pandas(pd_dti)
    assert cudf_dti.freq is not None
    pd_dti.freq = None
    cudf_dti.freq = None
    assert cudf_dti.freq is None
    assert pd_dti.freq is None
    assert_eq(cudf_dti, pd_dti)


def test_dti_freq_setter_via_cudf_dateoffset():
    data = ["2020-01-01", "2020-01-02", "2020-01-03"]
    cudf_dti = cudf.DatetimeIndex(data)
    cudf_dti.freq = cudf.DateOffset(days=1)
    pd_dti = pd.DatetimeIndex(data)
    pd_dti.freq = "D"
    assert_eq(cudf_dti, pd_dti)


@pytest.mark.parametrize(
    "data,freq",
    [
        (["2020-01-01", "2020-01-02", "2020-01-03"], "ME"),
        (["2020-01-01", "2020-01-02"], "2D"),
        (["2020-01-01", "2020-01-03", "2020-01-05"], "D"),
    ],
)
def test_dti_freq_setter_invalid_raises(data, freq):
    def _set(idx_cls, freq_val):
        idx = idx_cls(data)
        idx.freq = freq_val

    assert_exceptions_equal(
        lfunc=_set,
        rfunc=_set,
        lfunc_args_and_kwargs=([pd.DatetimeIndex, freq], {}),
        rfunc_args_and_kwargs=([cudf.DatetimeIndex, freq], {}),
    )


@pytest.mark.parametrize("freq", ["asdfgh", "not_a_freq"])
def test_dti_freq_setter_unparseable_raises(freq):
    data = ["2020-01-01", "2020-01-02"]

    def _set(idx_cls, freq_val):
        idx = idx_cls(data)
        idx.freq = freq_val

    assert_exceptions_equal(
        lfunc=_set,
        rfunc=_set,
        lfunc_args_and_kwargs=([pd.DatetimeIndex, freq], {}),
        rfunc_args_and_kwargs=([cudf.DatetimeIndex, freq], {}),
    )


def test_writable_numpy_array():
    gi = cudf.Index([1, 2, 3], dtype="datetime64[ns]")
    expected_flags = pd.Index(
        [1, 2, 3], dtype="datetime64[ns]"
    )._data._ndarray.flags

    actual_flags = gi.to_pandas()._data._ndarray.flags
    assert expected_flags.c_contiguous == actual_flags.c_contiguous
    assert expected_flags.f_contiguous == actual_flags.f_contiguous
    assert expected_flags.writeable == actual_flags.writeable
    assert expected_flags.aligned == actual_flags.aligned
    assert expected_flags.writebackifcopy == actual_flags.writebackifcopy


def test_dti_asi8():
    pd_dti = pd.DatetimeIndex(["2020-01-01", "2020-12-31"], name="foo")
    cudf_dti = cudf.from_pandas(pd_dti)

    result = pd_dti.asi8
    expected = cudf_dti.asi8
    assert_eq(result, expected)


@pytest.mark.parametrize(
    "testlist",
    [
        [
            "2001-01-01 00:00:00",
            "2001-02-03 08:00:00",
            "2001-03-08 16:00:00",
            "2001-04-11 00:00:00",
        ],
        [
            "2001-04-11 00:00:00",
            "2001-03-08 16:00:00",
            "2001-02-03 08:00:00",
            "2001-01-01 00:00:00",
        ],
        [
            "2001-04-11 00:00:00",
            "2001-02-03 08:00:00",
            "2001-03-08 16:00:00",
            "2001-01-01 00:00:00",
        ],
        [
            "2001-04-11 00:00:00",
            "2001-01-01 00:00:00",
            "2001-02-03 08:00:00",
            "2001-03-08 16:00:00",
            "2001-01-01 00:00:00",
        ],
    ],
)
def test_datetime_index_is_unique_monotonic(testlist):
    index = cudf.DatetimeIndex(testlist)
    index_pd = pd.DatetimeIndex(testlist)

    assert index.is_unique == index_pd.is_unique
    assert index.is_monotonic_increasing == index_pd.is_monotonic_increasing
    assert index.is_monotonic_decreasing == index_pd.is_monotonic_decreasing


def test_datetimeindex_constructor():
    gidx = cudf.DatetimeIndex(["2020-01-01", "2020-01-02"])

    assert gidx._constructor is cudf.DatetimeIndex


@pytest.mark.parametrize(
    "dates",
    [
        pd.date_range("2020-01-01", periods=5),
        pd.date_range("2020-01-01", periods=5, freq="h"),
    ],
)
def test_datetimeindex_inferred_type(dates):
    gidx = cudf.DatetimeIndex(dates)
    pidx = pd.DatetimeIndex(dates)
    assert_eq(gidx.inferred_type, pidx.inferred_type)


@pytest.mark.parametrize("zone", ["UTC", "US/Eastern", "Europe/Berlin"])
def test_datetime_equals_requires_matching_timezone(zone):
    source = pd.date_range("2024-10-30", periods=3, tz="US/Eastern")
    source = pd.DatetimeIndex(source, freq=None)
    other = source.tz_convert(zone)
    with cudf.option_context("mode.pandas_compatible", True):
        left, right = cudf.from_pandas(source), cudf.from_pandas(other)
        assert left.equals(right) == source.equals(other)
        assert right.equals(left) == other.equals(source)


@pytest.mark.parametrize("tz", [None, "UTC", "US/Eastern"])
def test_datetime_equals_mixed_resolution(tz):
    index = pd.date_range("2024", periods=3, tz=tz).take([0, 1, 1, 2])
    left = pd.Series(range(4), index=index.as_unit("s"))
    right = pd.Series(range(4), index=index.as_unit("ms"))
    with cudf.option_context("mode.pandas_compatible", True):
        lhs = cudf.Series(range(4), index=cudf.from_pandas(left.index))
        rhs = cudf.Series(range(4), index=cudf.from_pandas(right.index))
        assert lhs.index.equals(rhs.index)
        assert rhs.index.equals(lhs.index)
        # Equal duplicate axes align positionally, without a Cartesian join.
        pd.testing.assert_series_equal((lhs + rhs).to_pandas(), left + right)


def test_utc_dtype_identity_preserved_in_pandas_mode():
    source = pd.DatetimeIndex(["2020-01-01", None], tz="UTC")
    with cudf.option_context("mode.pandas_compatible", True):
        actual = cudf.DatetimeIndex(source)
        assert actual.dtype.tz is source.dtype.tz
        assert actual[0].tz is source[0].tz
        assert actual.mean() == source.mean()


def test_datetime_equals_equivalent_utc():
    source = pd.DatetimeIndex(["2020-01-01", None], tz="UTC")
    other = source.tz_convert(zoneinfo.ZoneInfo("UTC"))
    left, right = cudf.from_pandas(source), cudf.from_pandas(other)
    assert left.tz is source.tz
    assert right.tz is other.tz
    assert left.equals(right) == source.equals(other)
    assert right.equals(left) == other.equals(source)
