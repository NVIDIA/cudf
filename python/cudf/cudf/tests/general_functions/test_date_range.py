# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

import cudf
from cudf.testing import assert_eq


def test_date_range_freq_default():
    result = pd.date_range("2020-01-01", periods=2, name="foo")
    expected = cudf.date_range("2020-01-01", periods=2, name="foo")
    assert_eq(result, expected)


def test_date_range_tz():
    result = pd.date_range("2020-01-01", periods=2, tz="UTC")
    expected = cudf.date_range("2020-01-01", periods=2, tz="UTC")
    assert_eq(result, expected)

    result = pd.date_range("2020-01-01", "2020-01-02", periods=2, tz="UTC")
    expected = cudf.date_range("2020-01-01", "2020-01-02", periods=2, tz="UTC")
    assert_eq(result, expected)


@pytest.mark.parametrize("start", ["2020-03-07", "2020-10-31"])
@pytest.mark.parametrize("freq", [None, "D", "2D", "-1D"])
def test_date_range_calendar_freq_across_dst(start, freq):
    kwargs = {"start": start, "periods": 4, "tz": "US/Pacific"}
    if freq is not None:
        kwargs["freq"] = freq
    result = cudf.date_range(**kwargs)
    expected = pd.date_range(**kwargs)
    assert result.to_arrow().equals(pa.Array.from_pandas(expected))
    assert result.freq == expected.freq


@pytest.mark.parametrize(
    "bounds,freq",
    [
        ({"start": "2024-03-10 00:30", "periods": 5}, "h"),
        ({"end": "2024-11-03 03:30", "periods": 5}, "h"),
        ({"start": "2024-11-03 03:30", "end": "2024-11-03 00:30"}, "-30min"),
        ({"start": "2024-03-09 12:00", "periods": 3}, "24h"),
    ],
)
@pytest.mark.parametrize("aware_bounds", [False, True])
def test_date_range_ticks_keep_elapsed_time_across_dst(
    bounds, freq, aware_bounds
):
    zone = "US/Eastern"
    if aware_bounds:
        bounds = {
            key: pd.Timestamp(value, tz=zone) if key != "periods" else value
            for key, value in bounds.items()
        }
    kwargs = {**bounds, "freq": freq, "tz": None if aware_bounds else zone}
    actual = cudf.date_range(**kwargs)
    expected = pd.date_range(**kwargs)
    assert actual.to_arrow().equals(pa.Array.from_pandas(expected))
    assert actual.freq == expected.freq


def test_date_range_start_end_divisible_by_freq():
    result = cudf.date_range("2011-01-01", "2011-01-02", freq="h")
    expected = pd.date_range("2011-01-01", "2011-01-02", freq="h")
    assert_eq(result, expected)


@pytest.fixture(
    params=[
        "2000-02-13 08:41:06",
        "1996-11-21 04:05:30",
        "1970-01-01 00:00:00",
        "1831-05-08 15:23:21",
    ],
    ids=["leap_year", "non_leap_year", "unix_epoch_time_0", "random_date"],
)
def start(request):
    return request.param


@pytest.fixture(
    params=[
        "2000-02-13 08:41:06",
        "1996-11-21 04:05:30",
        "1970-01-01 00:00:00",
        "1831-05-08 15:23:21",
    ],
    ids=["leap_year", "non_leap_year", "unix_epoch_time_0", "random_date"],
)
def end(request):
    return request.param


@pytest.fixture(params=[1, 10])
def periods(request):
    return request.param


@pytest.fixture(
    params=[
        {"months": 3, "years": 1},
        {"hours": 10, "days": 57, "nanoseconds": 3},
        "83D",
        "17h",
        "-680min",
        "110546s",
        "110546789ms",
        "110546789248us",
    ]
)
def freq(request):
    return request.param


def test_date_range_start_end_periods(start, end, periods):
    expect = pd.date_range(start=start, end=end, periods=periods, name="a")
    got = cudf.date_range(start=start, end=end, periods=periods, name="a")

    np.testing.assert_allclose(
        expect.to_numpy().astype("int64"),
        got.to_pandas().to_numpy().astype("int64"),
    )


def test_date_range_end_freq_periods(end, freq, periods):
    if isinstance(freq, str):
        _gfreq = _pfreq = freq
    else:
        _gfreq = cudf.DateOffset(**freq)
        _pfreq = pd.DateOffset(**freq)

    expect = pd.date_range(end=end, periods=periods, freq=_pfreq, name="a")
    got = cudf.date_range(end=end, periods=periods, freq=_gfreq, name="a")

    np.testing.assert_allclose(
        expect.to_numpy().astype("int64"),
        got.to_pandas().to_numpy().astype("int64"),
    )


def test_date_range_freq_does_not_divide_range():
    expect = pd.date_range(
        "2001-01-01 00:00:00.000000", "2001-01-01 00:00:00.000010", freq="3us"
    )
    got = cudf.date_range(
        "2001-01-01 00:00:00.000000", "2001-01-01 00:00:00.000010", freq="3us"
    )
    np.testing.assert_allclose(
        expect.to_numpy().astype("int64"),
        got.to_pandas().to_numpy().astype("int64"),
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"nanoseconds": 1},
        {"months": 1},
    ],
)
def test_date_range_raise_overflow(kwargs):
    start = np.datetime64(np.iinfo("int64").max, "ns")
    periods = 2
    freq = cudf.DateOffset(**kwargs)
    with pytest.raises(pd.errors.OutOfBoundsDatetime):
        cudf.date_range(start=start, periods=periods, freq=freq)


@pytest.mark.parametrize(
    "freqstr_unsupported",
    [
        "1ME",
        "2SME",
        "3MS",
        "4BME",
        "5CBME",
        "6SMS",
        "7BMS",
        "8CBMS",
        "QE",
        "2BQE",
        "3BQS",
        "10YE",
        "9BYE",
        "8YS",
        "7BYS",
        "bh",
        "B",
    ],
)
@pytest.mark.parametrize("case", ["upper", "lower"])
def test_date_range_raise_unsupported(freqstr_unsupported, case):
    if case == "lower" and freqstr_unsupported == "3MS":
        pytest.skip(
            "3ms parsed as 3 milliseconds, generates too large of range to test"
        )
    if case == "lower" and freqstr_unsupported == "B":
        pytest.skip("b is deprecated in pandas 3.0 - no need to test.")
    s, e = "2001-01-01", "2008-01-31"
    freq = getattr(freqstr_unsupported, case)()
    with pytest.raises(ValueError):
        cudf.date_range(start=s, end=e, freq=freq)


def test_date_range_start_freq_periods(start, freq, periods):
    if isinstance(freq, str):
        _gfreq = _pfreq = freq
    else:
        _gfreq = cudf.DateOffset(**freq)
        _pfreq = pd.DateOffset(**freq)

    expect = pd.date_range(start=start, periods=periods, freq=_pfreq, name="a")
    got = cudf.date_range(start=start, periods=periods, freq=_gfreq, name="a")

    np.testing.assert_allclose(
        expect.to_numpy().astype("int64"),
        got.to_pandas().to_numpy().astype("int64"),
    )


def test_daterange_pandas_compatibility():
    with cudf.option_context("mode.pandas_compatible", True):
        expected = pd.date_range(
            "2010-01-01", "2010-02-01", periods=10, name="times"
        )
        actual = cudf.date_range(
            "2010-01-01", "2010-02-01", periods=10, name="times"
        )
    assert_eq(expected, actual)


def test_date_range_start_end_freq(start, end, freq):
    if isinstance(freq, str):
        _gfreq = _pfreq = freq
    else:
        _gfreq = cudf.DateOffset(**freq)
        _pfreq = pd.DateOffset(**freq)

    expect = pd.date_range(start=start, end=end, freq=_pfreq, name="a")
    got = cudf.date_range(start=start, end=end, freq=_gfreq, name="a")

    np.testing.assert_allclose(
        expect.to_numpy().astype("int64"),
        got.to_pandas().to_numpy().astype("int64"),
    )


def test_date_range_noniso_start_end_string():
    result = cudf.date_range("20161101", "20161130", freq="4h")
    expected = pd.date_range("20161101", "20161130", freq="4h")
    assert_eq(result, expected)


@pytest.mark.parametrize("freq", ["W", "2W-WED", "-1W-THU"])
@pytest.mark.parametrize(
    "bounds",
    [
        {"start": "2024-03-26", "periods": 3},
        {"end": "2024-04-10", "periods": 3},
        {"start": "2024-03-26", "end": "2024-04-10"},
    ],
)
def test_date_range_weekly_anchor(bounds, freq):
    kwargs = {**bounds, "freq": freq, "tz": "Europe/London"}
    actual = cudf.date_range(**kwargs)
    expected = pd.date_range(**kwargs)
    if "start" not in bounds and len(expected) != bounds["periods"]:
        # pandas 3.0.0 computes the start before aligning an off-anchor
        # end, losing the first date for W and -1W-THU.
        expected = pd.date_range(**{**kwargs, "end": expected[-1]})
    assert actual.to_arrow().equals(pa.Array.from_pandas(expected))
    assert actual.freq == expected.freq


def test_date_range_weekly_infers_endpoint_timezone():
    start = pd.Timestamp("2025-06-05 09:00", tz="Europe/London")
    kwargs = {"start": start, "periods": 3, "freq": "W-WED"}
    assert (
        cudf.date_range(**kwargs)
        .to_arrow()
        .equals(pa.Array.from_pandas(pd.date_range(**kwargs)))
    )


@pytest.mark.parametrize(
    "start,end",
    [
        ("2010-01-01", "2010-01-02"),
        ("1960-01-02", "1960-01-01"),
    ],
)
def test_date_range_interpolates_relative_nanoseconds(start, end):
    kwargs = {
        "start": start,
        "end": end,
        "periods": 23,
        "tz": "UTC",
        "unit": "ns",
    }
    assert_eq(cudf.date_range(**kwargs), pd.date_range(**kwargs))


@pytest.mark.parametrize("freq", ["h", "W-WED", "D", None])
@pytest.mark.parametrize(
    "start_tz,end_tz,tz",
    [
        (None, None, "Europe/Paris"),
        ("Europe/Paris", "Europe/Paris", None),
        ("UTC", "UTC", "UTC"),
        (None, "UTC", None),
        ("UTC", None, None),
        ("UTC", None, "UTC"),
        (None, "UTC", "UTC"),
        ("Europe/Paris", "UTC", None),
        ("Europe/Paris", "Europe/Paris", "UTC"),
    ],
)
def test_date_range_endpoint_timezone_agreement(freq, start_tz, end_tz, tz):
    start = pd.Timestamp("2025-10-24", tz=start_tz)
    end = pd.Timestamp("2025-11-06", tz=end_tz)
    kwargs = {"start": start, "end": end, "freq": freq, "tz": tz}
    if freq is None:
        kwargs["periods"] = 5
    try:
        expected = pd.date_range(**kwargs)
    except (TypeError, AssertionError) as error:
        with pytest.raises(type(error)) as actual:
            cudf.date_range(**kwargs)
        assert str(actual.value) == str(error)
    else:
        assert (
            cudf.date_range(**kwargs)
            .to_arrow()
            .equals(pa.Array.from_pandas(expected))
        )


@pytest.mark.parametrize(
    "start,end",
    [("1900", "2200"), ("2200", "1900"), (pd.Timestamp(0), pd.Timestamp.max)],
)
@pytest.mark.parametrize("periods", [0, 1, 2, 4, np.int64(4), np.uint32(4)])
@pytest.mark.parametrize("pandas_compatible", [False, True])
def test_date_range_interpolates_wide_spans(
    start, end, periods, pandas_compatible
):
    start_tick = pd.Timestamp(start).as_unit("ns").value
    end_tick = pd.Timestamp(end).as_unit("ns").value
    with cudf.option_context("mode.pandas_compatible", pandas_compatible):
        actual = cudf.date_range(start, end, periods=periods, unit="ns")
    expected = [
        start_tick + (end_tick - start_tick) * i // max(int(periods) - 1, 1)
        for i in range(periods)
    ]
    np.testing.assert_array_equal(actual.to_pandas().asi8, expected)


@pytest.mark.parametrize("bound", ["start", "end"])
def test_date_range_daily_infers_endpoint_zone(bound):
    endpoint = pd.Timestamp(
        "2024-03-09" if bound == "start" else "2024-03-12", tz="US/Pacific"
    )
    kwargs = {bound: endpoint, "periods": 4, "freq": "D"}
    expected = pd.date_range(**kwargs)
    actual = cudf.date_range(**kwargs)
    assert actual.to_arrow().equals(pa.Array.from_pandas(expected))
    assert actual.freq == expected.freq


@pytest.mark.parametrize("periods", [0, 1, 2, 4])
@pytest.mark.parametrize("start,end", [(-(10**18), 1), (1, -(10**18))])
def test_date_range_interpolation_keeps_exact_endpoint(start, end, periods):
    result = cudf.date_range(
        np.datetime64(start, "ns"), np.datetime64(end, "ns"), periods=periods
    )
    ticks = result.to_pandas().asi8
    assert len(ticks) == periods
    if periods:
        assert ticks[0] == start
    if periods > 1:
        assert ticks[-1] == end


def test_date_range_interpolates_elapsed_time_across_dst():
    kwargs = {
        "start": pd.Timestamp("2024-03-09", tz="US/Pacific"),
        "end": pd.Timestamp("2024-03-12", tz="US/Pacific"),
        "periods": 4,
    }
    with cudf.option_context("mode.pandas_compatible", True):
        actual = cudf.date_range(**kwargs)
    assert actual.to_arrow().equals(
        pa.Array.from_pandas(pd.date_range(**kwargs))
    )


def test_date_range_ticks_in_pandas_compatible_mode():
    kwargs = {
        "start": "2024-03-31",
        "periods": 4,
        "freq": "h",
        "tz": ZoneInfo("Europe/Paris"),
    }
    with cudf.option_context("mode.pandas_compatible", True):
        actual = cudf.date_range(**kwargs)
    expected = pd.date_range(**kwargs)
    assert actual.to_arrow().equals(pa.Array.from_pandas(expected))
    assert actual.freq == expected.freq


@pytest.mark.parametrize(
    "freq",
    [cudf.DateOffset(weeks=1), cudf.DateOffset(weeks=-2), "W", "2W-SAT"],
)
def test_date_range_serializes_weekday(freq):
    index = cudf.date_range("2024-01-06", periods=3, freq=freq)
    header, frames = index.serialize()
    result = cudf.DatetimeIndex.deserialize(header, frames)
    assert result.to_arrow().equals(index.to_arrow())
    assert result.freq == index.freq


def test_date_range_repeated_hour_after_reading_local_time():
    kwargs = {
        "start": "2016-11-06",
        "periods": 5,
        "freq": "h",
        "tz": "US/Eastern",
    }
    source = cudf.Series(cudf.date_range(**kwargs))
    expected = pd.Series(pd.date_range(**kwargs))
    assert_eq(source.dt.tz_localize(None), expected.dt.tz_localize(None))
    assert_eq(source, expected)


@pytest.mark.parametrize("freq", ["W", "2W-SAT", "h", "D"])
@pytest.mark.parametrize("zone", [None, "US/Eastern"])
@pytest.mark.parametrize("subtract", [False, True])
def test_date_range_scalar_shift_frequency(freq, zone, subtract):
    kwargs = {"start": "2024-01-07", "periods": 3, "freq": freq, "tz": zone}
    source = cudf.date_range(**kwargs)
    reference = pd.date_range(**kwargs)
    delta = pd.Timedelta(days=1)
    actual = source - delta if subtract else source + delta
    expected = reference - delta if subtract else reference + delta
    assert actual.freq == expected.freq
    assert actual.to_arrow().equals(pa.Array.from_pandas(expected))
    if isinstance(source.freq, pd.offsets.Week):
        assert (
            actual.inferred_freq
            == pd.DatetimeIndex(expected, freq="infer").freq
        )


@pytest.mark.parametrize("weekday", [None, 3, 6])
def test_index_from_pandas_week_offset(weekday):
    source = pd.date_range(
        "2024-01-04", periods=3, freq=pd.offsets.Week(weekday=weekday)
    )
    actual = cudf.Index(source)
    assert actual.freq == source.freq
    assert actual.to_arrow().equals(pa.Array.from_pandas(source))


@pytest.mark.parametrize(
    "start,reason",
    [("2024-03-10 02:30", "nonexistent"), ("2024-11-03 01:30", "ambiguous")],
)
@pytest.mark.parametrize(
    "bounds", [{"freq": "h"}, {"end": "2024-11-07 00:00"}]
)
def test_date_range_invalid_naive_endpoint(start, reason, bounds):
    kwargs = {"start": start, "tz": "US/Eastern", "periods": 3, **bounds}
    for make_range in (pd.date_range, cudf.date_range):
        with pytest.raises(ValueError, match=reason):
            make_range(**kwargs)


@pytest.mark.parametrize(
    "start,freq,periods",
    [
        ("2024-03-30", "D", 3),
        ("2024-10-26", "2D", 3),
        ("2024-04-02", "-1D", 3),
        ("2024-03-31", "D", 2),
        ("2024-03-24", "W", 3),
        ("2024-03-24", "2W", 3),
    ],
)
@pytest.mark.parametrize("hours", [0, 24])
def test_shifted_calendar_frequency_across_dst(start, freq, periods, hours):
    kwargs = {
        "start": start,
        "periods": periods,
        "freq": freq,
        "tz": "Europe/London",
    }
    delta = pd.Timedelta(hours=hours)
    expected = pd.date_range(**kwargs) + delta
    actual = cudf.date_range(**kwargs) + delta
    assert actual.freq == expected.freq
    assert (
        actual.inferred_freq == pd.DatetimeIndex(expected, freq="infer").freq
    )


@pytest.mark.parametrize("start", ["2024-03-30 23:30", "2024-10-26 00:30"])
@pytest.mark.parametrize("freq", ["24h", "48h", "168h", "336h"])
def test_elapsed_intervals_crossing_dst(start, freq):
    dates = pd.date_range(start, periods=3, freq=freq, tz="Europe/London")
    # Discard the source rule so inference only sees the timestamp values.
    values = pd.DatetimeIndex(dates.tolist())
    actual = cudf.from_pandas(values)
    assert actual.inferred_freq == pd.DatetimeIndex(values, freq="infer").freq


@pytest.mark.parametrize(
    "freq, tz, start, end",
    [
        ("D", "Europe/Moscow", "1916-01-01", "1919-01-01"),
        ("W-MON", "Europe/Moscow", "1916-01-01", "1919-01-01"),
        ("ME", "Europe/London", "2024-01-31", "2024-12-31"),
        ("YE", "Europe/Moscow", "1914-12-31", "1933-12-31"),
    ],
)
@pytest.mark.parametrize("case", ["regular", "missing", "gap"])
def test_calendar_frequency_many_utc_intervals(freq, tz, start, end, case):
    # Offset changes give more than four distinct UTC intervals.
    index = pd.date_range(f"{start} 12:00", f"{end} 12:00", freq=freq, tz=tz)
    if case == "missing":
        index = index.insert(1, pd.NaT)
    elif case == "gap":
        index = index.delete(len(index) // 2)
    actual = cudf.Index(index) + pd.Timedelta(0)
    expected = index + pd.Timedelta(0)
    assert (
        actual.inferred_freq == pd.DatetimeIndex(expected, freq="infer").freq
    )


@pytest.mark.parametrize(
    "start,freq",
    [
        ("2023-11-30", "ME"),
        ("2024-01-31", "-1ME"),
        ("2020-12-31", "YE"),
        ("2022-03-31", "-1YE-MAR"),
        ("2023-11-29", "31D"),
        ("2020-12-15", "365D"),
    ],
)
@pytest.mark.parametrize("tz", ["Europe/London", "Asia/Kathmandu"])
def test_calendar_frequency_equal_intervals(start, freq, tz):
    # A shift clears the calendar rule, leaving two equal local intervals.
    index = pd.date_range(start, periods=3, freq=freq, tz=tz)
    actual = cudf.Index(index) + pd.Timedelta(0)
    expected = index + pd.Timedelta(0)
    assert actual.freq == expected.freq
    assert (
        actual.inferred_freq == pd.DatetimeIndex(expected, freq="infer").freq
    )


@pytest.mark.parametrize(
    "start,freq",
    [
        ("2023-12-01", "MS"),
        ("2024-02-01", "-1MS"),
        ("2009-01-01", "YS"),
        ("2023-04-01", "-1YS-APR"),
    ],
)
def test_infer_calendar_start_equal_intervals(start, freq):
    index = pd.date_range(start, periods=3, freq=freq, tz="Asia/Tokyo")
    actual = cudf.Index(pd.DatetimeIndex(index, freq=None))
    assert actual.inferred_freq == index.freq
