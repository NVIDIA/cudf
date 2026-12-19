# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import datetime
from operator import methodcaller
from typing import Literal, cast

import pytest

import polars as pl

from cudf_polars.dsl.expr import TemporalFunction
from cudf_polars.testing.asserts import (
    assert_gpu_result_equal,
    assert_ir_translation_raises,
)
from cudf_polars.testing.engine_utils import is_streaming_engine


@pytest.mark.parametrize(
    "dtype",
    [
        pl.Date(),
        pl.Datetime("ms"),
        pl.Datetime("us"),
        pl.Datetime("ns"),
        pl.Datetime("ms", time_zone="UTC"),
        pl.Datetime("us", time_zone="Europe/Dublin"),
        pl.Datetime("ns", time_zone="US/Pacific"),
        pl.Duration("ms"),
        pl.Duration("us"),
        pl.Duration("ns"),
    ],
    ids=repr,
)
def test_datetime_dataframe_scan(engine: pl.GPUEngine, dtype):
    ldf = pl.DataFrame(
        {
            "a": pl.Series([1, 2, 3, 4, 5, 6, 7], dtype=dtype),
            "b": pl.Series([3, 4, 5, 6, 7, 8, 9], dtype=pl.UInt16),
        }
    ).lazy()

    query = ldf.select(pl.col("b"), pl.col("a"))
    assert_gpu_result_equal(query, engine=engine)


datetime_extract_fields = [
    "year",
    "month",
    "day",
    "weekday",
    "hour",
    "minute",
    "second",
    "millisecond",
    "microsecond",
    "nanosecond",
]

duration_extract_fields = [
    "total_seconds",
    "total_milliseconds",
    "total_microseconds",
    "total_nanoseconds",
    "total_days",
    "total_hours",
    "total_minutes",
]


@pytest.fixture(
    ids=datetime_extract_fields,
    params=[methodcaller(f) for f in datetime_extract_fields],
)
def field(request):
    return request.param


def test_datetime_extract(engine: pl.GPUEngine, field):
    ldf = pl.LazyFrame(
        {
            "datetimes": pl.datetime_range(
                datetime.datetime(2020, 1, 1),
                datetime.datetime(2021, 12, 30),
                "3mo14h15s11ms33us999ns",
                eager=True,
            )
        }
    )

    q = ldf.select(field(pl.col("datetimes").dt))

    assert_gpu_result_equal(q, engine=engine)


def test_datetime_extra_unsupported(engine: pl.GPUEngine, monkeypatch):
    ldf = pl.LazyFrame(
        {
            "datetimes": pl.datetime_range(
                datetime.datetime(2020, 1, 1),
                datetime.datetime(2021, 12, 30),
                "3mo14h15s11ms33us999ns",
                eager=True,
            )
        }
    )

    def unsupported_name_setter(self, value):
        pass

    def unsupported_name_getter(self):
        return "unsupported"

    monkeypatch.setattr(
        TemporalFunction,
        "name",
        property(unsupported_name_getter, unsupported_name_setter),
    )

    q = ldf.select(pl.col("datetimes").dt.nanosecond())

    assert_ir_translation_raises(q, engine, NotImplementedError)


@pytest.mark.parametrize(
    "field",
    [
        methodcaller("year"),
        methodcaller("month"),
        methodcaller("day"),
        methodcaller("weekday"),
    ],
)
def test_date_extract(engine: pl.GPUEngine, field):
    ldf = pl.LazyFrame(
        {
            "dates": [
                datetime.date(2024, 1, 1),
                datetime.date(2024, 10, 11),
            ]
        }
    )

    ldf = pl.LazyFrame(
        {"dates": [datetime.date(2024, 1, 1), datetime.date(2024, 10, 11)]}
    )

    q = ldf.select(field(pl.col("dates").dt))

    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize("format", ["%Y-%m-%d", "%Y/%m/%d", "%Y.%m.%d", ""])
def test_strftime_timestamp(engine: pl.GPUEngine, format):
    ldf = pl.LazyFrame(
        {
            "dates": [
                datetime.date(2024, 1, 1),
                datetime.date(2024, 10, 11),
            ]
        }
    )

    q = ldf.select(pl.col("dates").dt.strftime(format))

    assert_gpu_result_equal(q, engine=engine)


def _name_dates() -> pl.Series:
    # Every weekday and month, in both halves of the day.
    return pl.Series(
        [
            datetime.datetime(2024, 1, 1, 0, 30) + datetime.timedelta(days=i * 17)
            for i in range(24)
        ]
    )


@pytest.mark.parametrize("format", ["%A", "%a", "%B", "%b", "%A, %d %B %Y"])
def test_strftime_names(engine: pl.GPUEngine, format):
    dtypes = {
        "date": pl.Date(),
        "us": pl.Datetime("us"),
        "ns_utc": pl.Datetime("ns", "UTC"),
    }
    ldf = pl.LazyFrame({name: _name_dates().cast(t) for name, t in dtypes.items()})
    q = ldf.select(pl.col(name).dt.strftime(format) for name in dtypes)
    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize("format", ["%p", "%a %b %d %I:%M %p"])
def test_strftime_am_pm(engine: pl.GPUEngine, format):
    # Half of the values fall before noon, half after.
    values = _name_dates() + pl.Series(
        [datetime.timedelta(hours=13 * (i % 2)) for i in range(24)]
    )
    dtypes = {"us": pl.Datetime("us"), "ns_utc": pl.Datetime("ns", "UTC")}
    ldf = pl.LazyFrame({name: values.cast(t) for name, t in dtypes.items()})
    q = ldf.select(pl.col(name).dt.strftime(format) for name in dtypes)
    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize("format", ["%A", "%b", "%H", "%A %H:%M"])
def test_strftime_non_utc_time_zone(engine: pl.GPUEngine, format):
    # 2023-12-31 16:30 in Los Angeles is already 2024-01-01 in UTC.
    values = pl.Series(
        [datetime.datetime(2023, 12, 31, 16, 30), datetime.datetime(2024, 7, 4, 1, 15)]
    ).cast(pl.Datetime("us"))
    zones = {"la": "America/Los_Angeles", "tokyo": "Asia/Tokyo"}
    ldf = pl.LazyFrame(
        {name: values.dt.replace_time_zone(tz) for name, tz in zones.items()}
    )
    q = ldf.select(pl.col(name).dt.strftime(format) for name in zones)
    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize("format", ["iso", "polars"])
def test_strftime_duration(engine: pl.GPUEngine, format):
    ldf = pl.LazyFrame(
        {
            "durations": [
                datetime.timedelta(days=1, seconds=3600),
                datetime.timedelta(days=2, seconds=7200),
            ]
        }
    )

    q = ldf.select(pl.col("durations").dt.strftime(format))
    assert_ir_translation_raises(q, engine, NotImplementedError)


@pytest.mark.parametrize("field", duration_extract_fields)
@pytest.mark.parametrize(
    "dtype", [pl.Duration("ms"), pl.Duration("us"), pl.Duration("ns")]
)
def test_duration_total_component_extract(engine: pl.GPUEngine, field, dtype):
    ldf = pl.LazyFrame(
        {
            "durations": pl.Series(
                [
                    0,
                    1,
                    15,
                    -1500,
                    1000,
                    1111,
                    1500,
                    11111,
                    -134234534,
                    134234534,
                    # values beyond float64's exact-integer range to guard
                    # against precision loss in the unit conversion
                    5857593848682946,
                    -5857593848682946,
                    # Values on both sides of the us-to-ns overflow boundary.
                    9_223_372_036_854_775,
                    9_223_372_036_854_776,
                    -9_223_372_036_854_775,
                    -9_223_372_036_854_776,
                    None,
                ],
                dtype=dtype,
            ),
        }
    )
    q = ldf.select(getattr(pl.col("durations").dt, field)())
    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize(
    "unit,field", [("ms", "total_microseconds"), ("us", "total_nanoseconds")]
)
def test_fractional_duration_total_component_extract(engine: pl.GPUEngine, unit, field):
    durations = pl.Series([1, -1, None, 2**63 - 1], dtype=pl.Duration(unit))
    query = pl.LazyFrame({"v": durations}).select(
        getattr(pl.col("v").dt, field)(fractional=True)
    )
    assert_gpu_result_equal(query, engine=engine)


@pytest.mark.parametrize("method", ["century", "millennium"])
@pytest.mark.parametrize(
    "dtype", [pl.Date(), pl.Datetime("ms"), pl.Datetime("us"), pl.Datetime("ns")]
)
def test_century_millennium(engine: pl.GPUEngine, method, dtype):
    data = pl.Series(
        [
            datetime.date(1897, 5, 7),
            datetime.date(1900, 12, 31),
            datetime.date(1901, 1, 1),
            datetime.date(2000, 1, 1),
            datetime.date(2001, 7, 5),
            None,
        ],
        dtype=pl.Date(),
    ).cast(dtype)
    ldf = pl.LazyFrame({"dates": data})
    q = ldf.select(getattr(pl.col("dates").dt, method)())
    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize("method", ["century", "millennium"])
@pytest.mark.parametrize(
    "days",
    [
        # ``Date`` supports a much wider year range than ``Datetime``; include
        # pre-year-1 offsets to exercise the floor-division branch of the
        # century/millennium formula.
        [-1_000_000, -800_000, -365, 0],
        [364_000, 376_000],  # years ~2966 and ~3000
    ],
)
def test_century_millennium_date_extreme_years(engine: pl.GPUEngine, method, days):
    dates = pl.Series(days, dtype=pl.Int32).cast(pl.Date())
    ldf = pl.LazyFrame({"dates": dates})
    q = ldf.select(getattr(pl.col("dates").dt, method)())
    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize(
    "dtype", [pl.Datetime("ms"), pl.Datetime("us"), pl.Datetime("ns")]
)
def test_datetime_date(engine: pl.GPUEngine, dtype):
    data = pl.Series(
        [
            datetime.datetime(1978, 1, 1, 1, 1, 1),
            datetime.datetime(1969, 12, 31, 23, 59, 59),  # pre-epoch (floors down)
            datetime.datetime(2024, 10, 13, 5, 30, 14, 500_000),
            datetime.datetime(2065, 1, 1, 10, 20, 30, 60_000),
            None,
        ],
        dtype=dtype,
    )
    ldf = pl.LazyFrame({"datetimes": data})
    q = ldf.select(pl.col("datetimes").dt.date())
    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize(
    "dtype", [pl.Date(), pl.Datetime("ms"), pl.Datetime("us"), pl.Datetime("ns")]
)
def test_datetime_month_start(engine: pl.GPUEngine, dtype):
    data = pl.DataFrame(
        {
            "dates": pl.Series(
                [
                    datetime.date(2024, 1, 1),
                    datetime.date(2024, 10, 11),
                    datetime.date(2024, 10, 31),
                    datetime.date(2000, 2, 1),
                    datetime.date(2000, 2, 29),
                    datetime.date(2000, 3, 1),
                ],
                dtype=dtype,
            )
        }
    ).lazy()

    q = data.select(pl.col("dates").dt.month_start())
    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize(
    "dtype", [pl.Date(), pl.Datetime("ms"), pl.Datetime("us"), pl.Datetime("ns")]
)
def test_datetime_month_end(engine: pl.GPUEngine, dtype):
    data = pl.DataFrame(
        {
            "dates": pl.Series(
                [
                    datetime.date(2024, 1, 1),
                    datetime.date(2024, 10, 11),
                    datetime.date(2024, 10, 31),
                    datetime.date(2000, 2, 1),
                    datetime.date(2000, 2, 29),
                    datetime.date(2000, 3, 1),
                ],
                dtype=dtype,
            )
        }
    ).lazy()

    q = data.select(pl.col("dates").dt.month_end())
    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize("time_unit", ["ms", "us", "ns"])
@pytest.mark.parametrize("time_zone", [None, "UTC"])
@pytest.mark.parametrize("func", ["month_start", "month_end"])
def test_datetime_month_start_end_keeps_time(
    engine: pl.GPUEngine, time_unit, time_zone, func
):
    data = pl.LazyFrame(
        {
            "datetimes": pl.Series(
                [
                    datetime.datetime(2024, 1, 31, 13, 5, 7, 123456),
                    datetime.datetime(2024, 2, 1, 23, 59, 59, 999999),
                    datetime.datetime(2023, 2, 15, 6, 30),
                    datetime.datetime(1969, 12, 31, 23, 0, 0, 1),
                    None,
                ],
                dtype=pl.Datetime(time_unit),
            ).dt.replace_time_zone(time_zone)
        }
    )
    q = data.select(getattr(pl.col("datetimes").dt, func)())
    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize(
    "data",
    [
        [
            datetime.date(2000, 1, 1),
            datetime.date(2001, 1, 1),
            datetime.date(2004, 1, 1),
        ],
        [],
    ],
)
@pytest.mark.parametrize(
    "dtype", [pl.Date(), pl.Datetime("ms"), pl.Datetime("us"), pl.Datetime("ns")]
)
def test_is_leap_year(engine: pl.GPUEngine, data, dtype):
    ldf = pl.LazyFrame({"dates": pl.Series(data, dtype=dtype)})

    q = ldf.select(pl.col("dates").dt.is_leap_year())
    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize(
    "start_date, end_date",
    [
        (datetime.date(2001, 12, 22), datetime.date(2001, 12, 25)),
        (datetime.date(2000, 2, 27), datetime.date(2000, 3, 1)),  # Leap year transition
        (datetime.date(1999, 12, 31), datetime.date(2000, 1, 2)),
        (datetime.date(2020, 2, 28), datetime.date(2020, 3, 1)),
        (datetime.date(2021, 1, 1), datetime.date(2021, 1, 2)),
    ],
)
def test_ordinal_day(engine: pl.GPUEngine, start_date, end_date):
    df = pl.DataFrame({"date": pl.date_range(start_date, end_date, eager=True)}).lazy()

    q = df.with_columns(
        pl.col("date").dt.ordinal_day().alias("day_of_year"),
    )

    assert_gpu_result_equal(q, engine=engine)


def test_isoweek(engine: pl.GPUEngine):
    df = pl.DataFrame(
        {
            "date": [
                datetime.date(1999, 12, 27),
                datetime.date(2000, 1, 3),
                datetime.date(2000, 6, 15),
                datetime.date(2000, 12, 31),
                datetime.date(2001, 1, 1),
                datetime.date(2001, 12, 30),
                datetime.date(2002, 1, 1),
            ]
        }
    ).lazy()

    q = df.with_columns(pl.col("date").dt.week().alias("isoweek"))

    assert_gpu_result_equal(q, engine=engine)


def test_isoyear(engine: pl.GPUEngine):
    df = pl.DataFrame(
        {
            "date": [
                datetime.date(1999, 12, 27),
                datetime.date(2000, 1, 3),
                datetime.date(2000, 2, 29),
                datetime.date(2000, 6, 15),
                datetime.date(2000, 12, 31),
                datetime.date(2001, 1, 1),
                datetime.date(2001, 12, 30),
                datetime.date(2002, 1, 1),
            ]
        }
    ).lazy()

    q = df.with_columns(pl.col("date").dt.iso_year().alias("isoyear"))

    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize(
    "dtype",
    [pl.Date(), pl.Datetime("ms"), pl.Datetime("us"), pl.Datetime("ns")],
    ids=repr,
)
@pytest.mark.parametrize("time_unit", ["ms", "us", "ns", "s", "d"])
def test_epoch(engine: pl.GPUEngine, dtype, time_unit):
    ldf = pl.LazyFrame(
        {
            "datetimes": pl.Series(
                [
                    datetime.datetime(2001, 1, 1),
                    datetime.datetime(2001, 1, 2, 12, 30, 15),
                    datetime.datetime(2020, 2, 29, 23, 59, 59),
                    datetime.datetime(2024, 12, 31, 23, 59, 59),
                ],
                dtype=dtype,
            )
        }
    )

    q = ldf.select(pl.col("datetimes").dt.epoch(time_unit))
    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize(
    "dtype", [pl.Date(), pl.Datetime("ms"), pl.Datetime("us"), pl.Datetime("ns")]
)
@pytest.mark.parametrize("time_unit", ["ms", "us", "ns"])
def test_datetime_cast_time_unit_datetime(engine: pl.GPUEngine, dtype, time_unit):
    sr = pl.Series(
        "date",
        [
            datetime.datetime(1970, 1, 1, 0, 0, 0),
            datetime.datetime(1999, 12, 31, 23, 59, 59),
            datetime.datetime(2001, 1, 1, 12, 0, 0),
            datetime.datetime(2020, 2, 29, 23, 59, 59),
            datetime.datetime(2024, 12, 31, 23, 59, 59, 999999),
        ],
        dtype=dtype,
    )
    df = pl.DataFrame({"date": sr}).lazy()

    q = df.select(pl.col("date").dt.cast_time_unit(time_unit).alias("time_unit_ms"))

    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize(
    "dtype", [pl.Duration("ms"), pl.Duration("us"), pl.Duration("ns")]
)
@pytest.mark.parametrize("time_unit", ["ms", "us", "ns"])
def test_datetime_cast_time_unit_duration(engine: pl.GPUEngine, dtype, time_unit):
    sr = pl.Series(
        "date",
        [
            datetime.timedelta(days=1),
            datetime.timedelta(days=2),
            datetime.timedelta(days=3),
            datetime.timedelta(days=4),
            datetime.timedelta(days=5),
        ],
        dtype=dtype,
    )
    df = pl.DataFrame({"date": sr}).lazy()

    q = df.select(pl.col("date").dt.cast_time_unit(time_unit).alias("time_unit_ms"))
    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize(
    "datetime_dtype",
    [
        pl.Datetime("ms"),
        pl.Datetime("us"),
        pl.Datetime("ns"),
    ],
)
@pytest.mark.parametrize(
    "integer_dtype",
    [
        pl.Int64(),
        pl.UInt64(),
        pl.Int32(),
        pl.UInt32(),
        pl.Int16(),
        pl.UInt16(),
        pl.Int8(),
        pl.UInt8(),
    ],
)
def test_datetime_from_integer(engine: pl.GPUEngine, datetime_dtype, integer_dtype):
    values = [
        0,
        1,
        100,
        pl.select(integer_dtype.max()).item(),
        pl.select(integer_dtype.min()).item(),
    ]
    df = pl.LazyFrame({"data": pl.Series(values, dtype=integer_dtype)})
    q = df.select(pl.col("data").cast(datetime_dtype).alias("datetime_from_int"))
    if integer_dtype == pl.UInt64():
        with pytest.raises(pl.exceptions.InvalidOperationError):
            q.collect()
        with pytest.raises(pl.exceptions.ComputeError):
            q.collect(engine=engine)
    else:
        assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize(
    "dtype", [pl.Datetime("ms"), pl.Datetime("us"), pl.Datetime("ns")]
)
# ``every`` finer than a column's storage unit panics in CPU polars, so only
# use frequencies that are coarser-or-equal to every tested resolution.
@pytest.mark.parametrize(
    "every", ["1ms", "1s", "1m", "1h", "1d", "1000ms", "60m", "24h"]
)
def test_datetime_round(engine: pl.GPUEngine, dtype, every):
    # Use an irregular step so no timestamp lands exactly on a half-way point:
    # libcudf rounds half-to-even while polars rounds half-away, so only the
    # exact-tie behaviour differs.
    ldf = pl.LazyFrame(
        {
            "datetimes": pl.datetime_range(
                datetime.datetime(2020, 1, 1),
                datetime.datetime(2020, 1, 2),
                "3h14m15s11ms33us999ns",
                eager=True,
            ).cast(dtype)
        }
    )

    q = ldf.select(pl.col("datetimes").dt.round(every))
    assert_gpu_result_equal(q, engine=engine)


# polars only accepts ASCII digits in durations (here Arabic-Indic and fullwidth).
@pytest.mark.parametrize("every", ["30m", "1mo", "\u0661h", "\uff11m"])
def test_datetime_round_unsupported(engine: pl.GPUEngine, every: str):
    ldf = pl.LazyFrame(
        {
            "datetimes": pl.datetime_range(
                datetime.datetime(2020, 1, 1),
                datetime.datetime(2020, 1, 2),
                "30m",
                eager=True,
            )
        }
    )

    q = ldf.select(pl.col("datetimes").dt.round(every))
    assert_ir_translation_raises(q, engine, NotImplementedError)


def _truncate_frame(dtype: pl.DataType) -> pl.LazyFrame:
    # Irregular steps on both sides of the epoch, plus timestamps far from it,
    # so that results are not trivially aligned to any tested ``every``.
    datetimes = pl.concat(
        [
            pl.datetime_range(
                datetime.datetime(1969, 12, 25),
                datetime.datetime(1970, 1, 8),
                "7h13m17s11ms33us999ns",
                time_unit="ns",
                eager=True,
            ),
            # A sparse range still exercises nonaligned rounding without
            # creating hundreds of tiny partitions in the streaming tests.
            pl.datetime_range(
                datetime.datetime(2026, 1, 5, 9, 30),
                datetime.datetime(2026, 1, 5, 16, 0),
                "13m7s131us",
                time_unit="ns",
                eager=True,
            ),
            pl.Series(
                [
                    datetime.datetime(1900, 2, 28, 23, 59, 59, 999999),
                    datetime.datetime(2000, 2, 29, 12, 0),
                    datetime.datetime(2199, 12, 31, 23, 59, 59),
                    None,
                ],
                dtype=pl.Datetime("ns"),
            ),
        ]
    )
    if isinstance(dtype, pl.Datetime) and dtype.time_zone is not None:
        datetimes = datetimes.dt.replace_time_zone(dtype.time_zone)
    return pl.LazyFrame({"datetimes": datetimes.cast(dtype)})


_TRUNCATE_DTYPES = [
    pl.Date(),
    pl.Datetime("ms"),
    pl.Datetime("us"),
    pl.Datetime("ns"),
    pl.Datetime("us", time_zone="UTC"),
]
_TRUNCATE_EVERY = [
    # Durations finer than the storage unit, or zero, are a no-op.
    "0m",
    "1ns",
    "7ns",
    "1500ns",
    "1us",
    "3us",
    "2500us",
    "1ms",
    "250ms",
    "7s",
    "90s",
    "1m",
    "5m",
    "10m",
    "1h30m",
    "3h",
    "25h",
    "1d",
    "3d",
    "1d12h",
    "1w",
    "2w",
    "1mo",
    "7mo",
    "1q",
    "1y",
    "3y",
    "1y6mo",
]
# polars raises for these durations on a Date (see the unsupported test).
_TRUNCATE_DATE_INVALID = {"0m", "1d12h"}


@pytest.mark.parametrize(
    "dtype, every",
    [
        (dtype, every)
        for dtype in _TRUNCATE_DTYPES
        for every in _TRUNCATE_EVERY
        if not (dtype == pl.Date() and every in _TRUNCATE_DATE_INVALID)
    ],
)
def test_datetime_truncate(engine: pl.GPUEngine, dtype: pl.DataType, every: str):
    q = _truncate_frame(dtype).select(pl.col("datetimes").dt.truncate(every))
    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize(
    "dtype, every",
    [
        # polars truncates in local time for time zone aware datetimes.
        (pl.Datetime("us", time_zone="America/New_York"), "10m"),
        (pl.Datetime("us"), "1i"),
        # polars only accepts ASCII digits (here Arabic-Indic and fullwidth).
        (pl.Datetime("us"), "\u0661\u0660m"),
        (pl.Datetime("us"), "\uff11m"),
        # polars raises for these.
        (pl.Datetime("us"), "-1h"),
        (pl.Datetime("us"), "1mo15d"),
        (pl.Datetime("us"), "1w2d"),
        (pl.Datetime("us"), "2w3h"),
        (pl.Date(), "0d"),
        (pl.Date(), "1d12h"),
        # Too large to evaluate without overflow.
        (pl.Datetime("ns"), "2000000000000h"),
        (pl.Date(), "2000000000000h"),
        (pl.Date(), "60000000000d"),
        (pl.Datetime("us"), "1099511627777mo"),
        (pl.Date(), "1099511627777mo"),
    ],
)
def test_datetime_truncate_unsupported(
    engine: pl.GPUEngine, dtype: pl.DataType, every: str
):
    q = _truncate_frame(dtype).select(pl.col("datetimes").dt.truncate(every))
    assert_ir_translation_raises(q, engine, NotImplementedError)


_TICKS_PER_DAY = {"ms": 86_400_000, "us": 86_400_000_000, "ns": 86_400_000_000_000}


@pytest.mark.parametrize(
    "time_unit, every",
    [
        (time_unit, every)
        for time_unit in ["ms", "us", "ns"]
        # libcudf's floor_datetimes ("1s", and "1m"/"1h"/"1d" for some units),
        # fixed and weekly buckets; polars cannot compute calendar months at
        # the limits of millisecond and microsecond timestamps.
        for every in ["1s", "1m", "1h", "1d", "7s", "10m", "1w", "3w"]
        + (["1mo", "7mo", "1y"] if time_unit == "ns" else [])
    ],
)
def test_datetime_truncate_extreme_values(
    engine: pl.GPUEngine, time_unit: Literal["ms", "us", "ns"], every: str
):
    # polars' arithmetic wraps around at the limits of INT64.
    int64_min, int64_max = -(2**63), 2**63 - 1
    four_days = 4 * _TICKS_PER_DAY[time_unit]
    values = [
        int64_min,
        int64_min + 1,
        int64_min + four_days - 1,
        int64_min + four_days,
        -1,
        0,
        None,
        int64_max - 1,
        int64_max,
    ]
    ldf = pl.LazyFrame(
        {"datetimes": pl.Series(values, dtype=pl.Int64).cast(pl.Datetime(time_unit))}
    )
    q = ldf.select(pl.col("datetimes").dt.truncate(every))
    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize("every", ["1d", "3d", "1w", "25h", "2000000000d"])
def test_date_truncate_extreme_values(engine: pl.GPUEngine, every: str):
    # polars converts the result back to 32 bits with wrapping.
    values = [-(2**31), -(2**31) + 1, None, 2**31 - 2, 2**31 - 1]
    ldf = pl.LazyFrame({"dates": pl.Series(values, dtype=pl.Int32).cast(pl.Date())})
    q = ldf.select(pl.col("dates").dt.truncate(every))
    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize("dtype", [pl.Date(), pl.Datetime("ms"), pl.Datetime("us")])
@pytest.mark.parametrize(
    "every", ["1m", "1h", "1d", "1w", "1mo", "7mo", "1q", "1y", "3y"]
)
def test_datetime_truncate_far_from_epoch(
    engine: pl.GPUEngine, dtype: pl.DataType, every: str
):
    # Calendar years on both sides of the INT16 range, up to the limits of
    # polars' calendar (years -262144 to 262143); minutes, hours and days also
    # overflow 32-bit counts here. The days since the epoch are approximate.
    years = [-260_000, -40_000, -32_770, -32_767, 32_766, 32_769, 40_000, 260_000]
    days = [round((year - 1970) * 365.2425) + 17 for year in years]
    if dtype == pl.Date():
        series = pl.Series(days, dtype=pl.Int32)
    else:
        ticks_per_day = _TICKS_PER_DAY[cast("pl.Datetime", dtype).time_unit]
        series = pl.Series(
            [d * ticks_per_day + ticks_per_day // 3 + 12_345 for d in days],
            dtype=pl.Int64,
        )
    ldf = pl.LazyFrame({"datetimes": series.cast(dtype)})
    q = ldf.select(pl.col("datetimes").dt.truncate(every))
    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize("dtype", [pl.Date(), pl.Datetime("us")])
@pytest.mark.parametrize(
    "every, values",
    [
        # Around the INT32 range, before and after the epoch.
        ("2147483647mo", [datetime.date(1969, 12, 1), datetime.date(2020, 1, 1)]),
        ("2147483648mo", [datetime.date(1969, 12, 1), datetime.date(2020, 1, 1)]),
        # The largest supported bucket. Before the epoch polars subtracts one
        # month at a time, which would take too long here.
        ("1099511627776mo", [datetime.date(1970, 1, 1), datetime.date(2020, 1, 1)]),
    ],
)
def test_datetime_truncate_large_month_buckets(
    engine: pl.GPUEngine,
    dtype: pl.DataType,
    every: str,
    values: list[datetime.date],
):
    ldf = pl.LazyFrame({"datetimes": pl.Series(values).cast(dtype)})
    q = ldf.select(pl.col("datetimes").dt.truncate(every))
    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize("method", ["truncate", "round"])
def test_datetime_truncate_round_column_every_unsupported(
    engine: pl.GPUEngine, method: str
):
    ldf = pl.LazyFrame(
        {
            "datetimes": [datetime.datetime(2020, 1, 1, 1, 7)],
            "every": ["10m"],
        }
    )
    q = ldf.select(methodcaller(method, pl.col("every"))(pl.col("datetimes").dt))
    assert_ir_translation_raises(q, engine, NotImplementedError)


@pytest.mark.parametrize(
    "dtype", [pl.Date(), pl.Datetime("ms"), pl.Datetime("us"), pl.Datetime("ns")]
)
def test_datetime_quarter(engine: pl.GPUEngine, dtype):
    data = pl.Series(
        [
            datetime.date(2001, 1, 1),
            datetime.date(2001, 3, 31),
            datetime.date(2001, 4, 1),
            datetime.date(2001, 6, 30),
            datetime.date(2001, 9, 15),
            datetime.date(2001, 12, 27),
            None,
        ],
        dtype=pl.Date(),
    ).cast(dtype)
    ldf = pl.LazyFrame({"dates": data})
    q = ldf.select(pl.col("dates").dt.quarter())
    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize(
    "dtype", [pl.Date(), pl.Datetime("ms"), pl.Datetime("us"), pl.Datetime("ns")]
)
def test_datetime_days_in_month(engine: pl.GPUEngine, dtype):
    data = pl.Series(
        [
            datetime.date(2001, 1, 15),
            datetime.date(2001, 2, 15),  # non-leap February
            datetime.date(2000, 2, 15),  # leap February
            datetime.date(2001, 4, 15),
            datetime.date(2001, 12, 31),
            None,
        ],
        dtype=pl.Date(),
    ).cast(dtype)
    ldf = pl.LazyFrame({"dates": data})
    q = ldf.select(pl.col("dates").dt.days_in_month())
    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize(
    "datetime_dtype",
    [
        pl.Datetime("ms"),
        pl.Datetime("us"),
        pl.Datetime("ns"),
    ],
)
@pytest.mark.parametrize(
    "integer_dtype",
    [
        pl.Int64(),
        pytest.param(
            pl.UInt64(), marks=pytest.mark.xfail(reason="INT64 can not fit max(UINT64)")
        ),
        pl.Int32(),
        pl.UInt32(),
        pl.Int16(),
        pl.UInt16(),
        pl.Int8(),
        pl.UInt8(),
    ],
)
def test_integer_from_datetime(engine: pl.GPUEngine, datetime_dtype, integer_dtype):
    values = [
        0,
        1,
        100,
        pl.select(integer_dtype.max()).item(),
        pl.select(integer_dtype.min()).item(),
    ]
    df = pl.LazyFrame({"data": pl.Series(values, dtype=datetime_dtype)})
    q = df.select(pl.col("data").cast(integer_dtype).alias("int_from_datetime"))
    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize("time_unit", ["ms", "us", "ns"])
def test_datetime_time(engine: pl.GPUEngine, time_unit):
    ldf = pl.LazyFrame(
        {
            "a": pl.Series(
                [
                    datetime.datetime(2024, 3, 10, 12, 34, 56, 789123),
                    datetime.datetime(1970, 1, 1, 0, 0, 0),
                    datetime.datetime(1969, 12, 31, 23, 59, 59, 999999),
                    datetime.datetime(1900, 6, 15, 6, 30, 0, 1),
                    datetime.datetime(2020, 1, 1, 23, 59, 59, 999999),
                    None,
                ],
                dtype=pl.Datetime(time_unit),
            )
        }
    )
    assert_gpu_result_equal(ldf.select(pl.col("a").dt.time()), engine=engine)


@pytest.mark.parametrize("time_unit", ["ms", "us", "ns"])
def test_datetime_time_from_integers(engine: pl.GPUEngine, time_unit):
    ldf = pl.LazyFrame(
        {
            "a": pl.Series(
                [-1, 0, 1, -86_400_001, 1_234_567_890_123, None], dtype=pl.Int64
            ).cast(pl.Datetime(time_unit))
        }
    )
    assert_gpu_result_equal(ldf.select(pl.col("a").dt.time()), engine=engine)


@pytest.mark.parametrize("dtype", [pl.Date(), pl.Duration("us"), pl.Int64()], ids=repr)
def test_datetime_time_unsupported_input_dtype(in_memory_engine: pl.GPUEngine, dtype):
    ldf = pl.LazyFrame({"a": pl.Series([None], dtype=dtype)})
    q = ldf.select(pl.col("a").dt.time())
    assert_ir_translation_raises(q, in_memory_engine, NotImplementedError)


@pytest.mark.parametrize(
    "make_query",
    [
        pytest.param(
            lambda lf: lf.with_columns(t=pl.col("a").dt.time()), id="with_columns"
        ),
        pytest.param(
            lambda lf: lf.with_columns(t=pl.col("a").dt.time()).select(
                pl.col("t").alias("u"), "b"
            ),
            id="alias",
        ),
        pytest.param(
            lambda lf: lf.with_columns(t=pl.col("a").dt.time()).rename({"t": "u"}),
            id="rename",
        ),
        pytest.param(
            lambda lf: lf.with_columns(t=pl.col("a").dt.time()).filter(pl.col("b") > 1),
            id="filter",
        ),
        pytest.param(
            lambda lf: lf.with_columns(t=pl.col("a").dt.time()).sort(
                "b", descending=True
            ),
            id="sort_other_key",
        ),
        pytest.param(
            lambda lf: lf.with_columns(t=pl.col("a").dt.time()).slice(1, 2),
            id="slice",
        ),
        pytest.param(
            lambda lf: lf.with_columns(t=pl.col("a").dt.time()).join(
                pl.LazyFrame({"b": [1, 2, 4], "c": [10, 20, 40]}), on="b"
            ),
            id="join",
        ),
        pytest.param(
            lambda lf: pl.concat(
                [lf.select(t=pl.col("a").dt.time()), lf.select(t=pl.col("a").dt.time())]
            ),
            id="concat",
        ),
        pytest.param(
            lambda lf: pl.concat(
                [lf.select(t=pl.col("a").dt.time()), lf.select(pl.col("b"))],
                how="horizontal",
            ),
            id="hconcat",
        ),
        pytest.param(
            lambda lf: lf.select(pl.col("a").dt.time().dt.time()), id="time_of_time"
        ),
        pytest.param(
            lambda lf: lf.with_columns(t=pl.col("a").dt.time()).select(
                pl.col("t").dt.time()
            ),
            id="time_of_time_column",
        ),
    ],
)
def test_datetime_time_passthrough(engine: pl.GPUEngine, make_query):
    ldf = pl.LazyFrame(
        {
            "a": pl.Series(
                [
                    datetime.datetime(2024, 1, 1, 1, 2, 3),
                    datetime.datetime(2024, 1, 2, 4, 5, 6),
                    None,
                    datetime.datetime(1960, 5, 5, 23, 0, 0),
                ],
                dtype=pl.Datetime("us"),
            ),
            "b": [1, 2, 3, 4],
        }
    )
    q = make_query(ldf)
    assert_gpu_result_equal(q, engine=engine, check_row_order=False)


@pytest.mark.parametrize(
    "make_query",
    [
        pytest.param(
            lambda lf: pl.LazyFrame({"t": [datetime.time(1, 2, 3), None]}).select("t"),
            id="scan",
        ),
        pytest.param(
            lambda lf: pl.LazyFrame({"t": [datetime.time(1, 2, 3), None]}).select(
                pl.col("t").dt.time()
            ),
            id="time_input",
        ),
        pytest.param(
            lambda lf: lf.select(pl.lit(datetime.time(1, 2, 3))), id="literal"
        ),
        pytest.param(lambda lf: lf.select(pl.col("b").cast(pl.Time)), id="cast"),
        pytest.param(
            lambda lf: lf.select(pl.col("a").dt.time().dt.hour()), id="consume"
        ),
        pytest.param(
            lambda lf: lf.filter(pl.col("a").dt.time().dt.time() > datetime.time(6)),
            id="compare_time_of_time",
        ),
        pytest.param(
            lambda lf: lf.with_columns(t=pl.col("a").dt.time()).filter(
                pl.col("t") > datetime.time(6)
            ),
            id="compare",
        ),
        pytest.param(
            lambda lf: lf.group_by(pl.col("a").dt.time()).agg(pl.col("b").sum()),
            id="group_by_key",
        ),
        pytest.param(
            lambda lf: (
                lf.with_columns(t=pl.col("a").dt.time())
                .group_by("b")
                .agg(pl.col("t").first())
            ),
            id="agg",
        ),
        pytest.param(
            lambda lf: lf.with_columns(t=pl.col("a").dt.time()).unique(),
            id="unique",
        ),
        pytest.param(
            lambda lf: lf.select(pl.struct(pl.col("a").dt.time())), id="struct"
        ),
        pytest.param(
            lambda lf: lf.with_columns(t=pl.col("a").dt.time()).join(
                lf.with_columns(t=pl.col("a").dt.time()), on="t"
            ),
            id="join_key",
        ),
    ],
)
def test_datetime_time_unsupported(engine: pl.GPUEngine, make_query):
    ldf = pl.LazyFrame(
        {
            "a": pl.Series(
                [datetime.datetime(2024, 1, 1, 12), None], dtype=pl.Datetime("us")
            ),
            "b": [1, 2],
        }
    )
    q = make_query(ldf)
    assert_ir_translation_raises(q, engine, NotImplementedError)


@pytest.mark.parametrize(
    "dtype",
    [
        pl.Date(),
        pl.Datetime("ms"),
        pl.Datetime("ns"),
        pl.Datetime("us", time_zone="UTC"),
        pl.Datetime("us", time_zone="America/New_York"),
    ],
    ids=repr,
)
@pytest.mark.parametrize(
    "make_query",
    [
        pytest.param(
            lambda lf, time_unit: lf.with_columns(t=pl.col("b").dt.time()).select(
                pl.col("a").dt.combine(pl.col("t"), time_unit)
            ),
            id="column",
        ),
        pytest.param(
            lambda lf, time_unit: lf.select(
                pl.col("a").dt.combine(pl.col("b").dt.time(), time_unit)
            ),
            id="expression",
        ),
        pytest.param(
            lambda lf, time_unit: lf.select(
                pl.col("a").dt.combine(datetime.time(12, 34, 56, 789123), time_unit)
            ),
            id="literal",
        ),
    ],
)
def test_datetime_combine(
    engine: pl.GPUEngine,
    dtype: pl.DataType,
    make_query,
    time_unit: Literal["ms", "us", "ns"],
):
    dates = pl.Series(
        [
            datetime.datetime(1969, 12, 31, 23, 59, 59, 999999),
            datetime.datetime(2024, 3, 10, 22, 34, 56),
            datetime.datetime(1900, 6, 15, 6, 30),
            None,
            datetime.datetime(2020, 1, 1),
        ],
        dtype=pl.Datetime("ns"),
    )
    if isinstance(dtype, pl.Datetime) and dtype.time_zone is not None:
        dates = dates.dt.replace_time_zone(dtype.time_zone)
    times = pl.Series(
        [1, 45_296_789_123_456, 86_399_999_999_999, 3_600_000_000_000, None],
        dtype=pl.Int64,
    ).cast(pl.Datetime("ns"))
    ldf = pl.LazyFrame({"a": dates.cast(dtype), "b": times})
    q = make_query(ldf, time_unit)
    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize("time_input", ["column", "expression"])
@pytest.mark.parametrize(
    "make_query",
    [
        pytest.param(lambda lf, dtm: lf.select(dtm.dt.hour()), id="hour"),
        pytest.param(
            lambda lf, dtm: lf.select(dtm + datetime.timedelta(hours=1)), id="add"
        ),
        pytest.param(
            lambda lf, dtm: lf.filter(dtm > datetime.datetime(2024, 1, 1, 6)),
            id="filter",
        ),
        pytest.param(
            lambda lf, dtm: lf.group_by("g").agg(dtm.max()), id="group_by_agg"
        ),
    ],
)
def test_datetime_combine_consumed(engine: pl.GPUEngine, time_input: str, make_query):
    ldf = pl.LazyFrame(
        {
            "a": [datetime.date(2024, 1, 1), datetime.date(2024, 1, 2), None],
            "b": [
                datetime.datetime(2020, 5, 5, 5, 6, 7),
                None,
                datetime.datetime(2020, 5, 5, 8, 9, 10),
            ],
            "g": [1, 1, 2],
        }
    )
    if time_input == "column":
        ldf = ldf.with_columns(b=pl.col("b").dt.time())
        time = pl.col("b")
    else:
        time = pl.col("b").dt.time()
    q = make_query(ldf, pl.col("a").dt.combine(time))
    assert_gpu_result_equal(q, engine=engine, check_row_order=False)


@pytest.mark.parametrize("duration_unit", ["ms", "us", "ns"])
def test_datetime_combine_duration(
    engine: pl.GPUEngine,
    time_unit: Literal["ms", "us", "ns"],
    duration_unit: Literal["ms", "us", "ns"],
):
    ldf = pl.LazyFrame(
        {
            "a": [
                datetime.date(2024, 1, 1),
                datetime.date(1969, 12, 31),
                None,
                datetime.date(2000, 2, 29),
                datetime.date(2000, 3, 1),
                datetime.date(2000, 3, 1),
                datetime.date(2000, 3, 1),
            ],
            "b": pl.Series(
                [-1, -1999, 1999, 123_456_789_012, None, 2**62, -(2**62)],
                dtype=pl.Duration(duration_unit),
            ),
        }
    )
    q = ldf.select(pl.col("a").dt.combine(pl.col("b"), time_unit))
    assert_gpu_result_equal(q, engine=engine)


def test_datetime_combine_out_of_range(
    engine: pl.GPUEngine, time_unit: Literal["ms", "us", "ns"]
):
    days = [-(2**31), 2**31 - 1]
    for unit in ["us", "ns"]:
        max_days = 2**63 // _TICKS_PER_DAY[unit]
        days.extend([-max_days - 1, -max_days, max_days, max_days + 1])
    ldf = pl.LazyFrame({"a": pl.Series(days, dtype=pl.Int32).cast(pl.Date())})
    q = ldf.select(pl.col("a").dt.combine(datetime.time(23, 59, 59), time_unit))
    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize("input_unit", ["ms", "us", "ns"])
def test_datetime_combine_datetime_out_of_range(
    engine: pl.GPUEngine,
    input_unit: Literal["ms", "us", "ns"],
    time_unit: Literal["ms", "us", "ns"],
):
    ticks_per_day = _TICKS_PER_DAY[input_unit]
    ticks = [
        -(2**63) + 1,
        -(2**31) * ticks_per_day - 1,
        -(2**31) * ticks_per_day,
        -1,
        0,
        2**31 * ticks_per_day - 1,
        2**31 * ticks_per_day,
        2**63 - 1,
    ]
    ldf = pl.LazyFrame(
        {
            "a": pl.Series(
                [t for t in ticks if -(2**63) <= t < 2**63], dtype=pl.Int64
            ).cast(pl.Datetime(input_unit))
        }
    )
    q = ldf.select(pl.col("a").dt.combine(datetime.time(1, 2, 3), time_unit))
    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize(
    "day",
    [datetime.date(2020, 10, 25), datetime.date(2020, 3, 29)],
    ids=["ambiguous", "non_existent"],
)
def test_datetime_combine_time_zone_raises(engine: pl.GPUEngine, day: datetime.date):
    ldf = pl.LazyFrame(
        {"a": pl.Series([day]).cast(pl.Datetime("us", time_zone="Europe/London"))}
    )
    q = ldf.select(pl.col("a").dt.combine(datetime.time(1, 30)))
    if is_streaming_engine(engine):
        with pytest.RaisesGroup(pl.exceptions.ComputeError):
            q.collect(engine=engine)
    else:
        with pytest.raises(pl.exceptions.ComputeError):
            q.collect(engine=engine)


@pytest.mark.parametrize(
    "make_expr",
    [
        pytest.param(
            lambda: pl.lit(datetime.date(2026, 1, 1)).dt.combine(pl.col("b").dt.time()),
            id="literal_date",
        ),
        pytest.param(
            lambda: pl.col("a").dt.combine(pl.lit(None, dtype=pl.Time())),
            id="null_time",
        ),
    ],
)
def test_datetime_combine_literal(engine: pl.GPUEngine, make_expr):
    ldf = pl.LazyFrame(
        {
            "a": [datetime.date(2024, 1, 1), None],
            "b": [datetime.datetime(2024, 1, 1, 12, 34, 56), None],
        }
    )
    q = ldf.select(make_expr())
    assert_gpu_result_equal(q, engine=engine)


def test_datetime_combine_integer_time_unsupported(in_memory_engine: pl.GPUEngine):
    ldf = pl.LazyFrame({"a": [datetime.date(2024, 1, 1)], "b": [1]})
    q = ldf.select(pl.col("a").dt.combine(pl.col("b")))
    assert_ir_translation_raises(q, in_memory_engine, NotImplementedError)


@pytest.mark.parametrize(
    "dtype",
    [
        pl.Date(),
        pl.Datetime("ms"),
        pl.Datetime("ns"),
        pl.Datetime("us", time_zone="UTC"),
        pl.Datetime("us", time_zone="America/New_York"),
    ],
    ids=repr,
)
@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"year": 2010},
        {"month": pl.col("month"), "day": pl.col("day")},
        {"hour": 1, "minute": pl.col("month"), "microsecond": pl.col("us")},
        {"second": 59, "microsecond": 1_500_000},
    ],
    ids=["none", "year", "month_day", "time", "leap_second"],
)
def test_datetime_replace(engine: pl.GPUEngine, dtype: pl.DataType, kwargs):
    dates = pl.Series(
        [
            datetime.datetime(2024, 3, 15, 10, 20, 30, 123456),
            datetime.datetime(1969, 12, 31, 23, 59, 59, 999999),
            datetime.datetime(1900, 6, 15, 6, 30),
            None,
            datetime.datetime(2020, 1, 31),
        ],
        dtype=pl.Datetime("ns"),
    )
    if isinstance(dtype, pl.Datetime) and dtype.time_zone is not None:
        dates = dates.dt.replace_time_zone(dtype.time_zone)
    ldf = pl.LazyFrame(
        {
            "a": dates.cast(dtype),
            "month": pl.Series([2, None, 12, 5, 7], dtype=pl.Int8),
            "day": [29, 1, None, 3, 30],
            "us": [0, 999_999, None, 5, 123],
        }
    )
    q = ldf.select(pl.col("a").dt.replace(**kwargs))
    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize(
    "ambiguous",
    ["earliest", "latest", "null", pl.col("ambiguous")],
    ids=["earliest", "latest", "null", "column"],
)
def test_datetime_replace_ambiguous(engine: pl.GPUEngine, ambiguous):
    ldf = pl.LazyFrame(
        {
            "a": pl.Series(
                [datetime.datetime(2020, 10, 1, 1, 30)] * 3
            ).dt.replace_time_zone("Europe/London"),
            "ambiguous": ["earliest", "latest", "null"],
        }
    )
    q = ldf.select(pl.col("a").dt.replace(day=25, ambiguous=ambiguous))
    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize(
    "dtype,kwargs",
    [
        (pl.Date(), {"month": 2, "day": 30}),
        (pl.Date(), {"month": 13}),
        (pl.Date(), {"year": 300_000}),
        (pl.Datetime("us"), {"year": 2023, "month": 2, "day": 29}),
        (pl.Datetime("us"), {"hour": 24}),
        (pl.Datetime("us"), {"minute": -1}),
        (pl.Datetime("us"), {"microsecond": 1_000_000}),
        (pl.Datetime("us"), {"microsecond": 2**61}),
        (pl.Datetime("us", time_zone="Europe/London"), {"day": 25}),
        (pl.Datetime("us", time_zone="Europe/London"), {"month": 3, "day": 29}),
    ],
    ids=repr,
)
def test_datetime_replace_raises(engine: pl.GPUEngine, dtype: pl.DataType, kwargs):
    dates = pl.Series([datetime.datetime(2020, 10, 1, 1, 30)])
    if isinstance(dtype, pl.Datetime) and dtype.time_zone is not None:
        dates = dates.dt.replace_time_zone(dtype.time_zone)
    ldf = pl.LazyFrame({"a": dates.cast(dtype)})
    q = ldf.select(pl.col("a").dt.replace(**kwargs))
    if is_streaming_engine(engine):
        with pytest.RaisesGroup(pl.exceptions.ComputeError):
            q.collect(engine=engine)
    else:
        with pytest.raises(pl.exceptions.ComputeError):
            q.collect(engine=engine)


def test_datetime_replace_null_input_skips_validation(engine: pl.GPUEngine):
    ldf = pl.LazyFrame(
        {
            "a": pl.Series(
                [None, datetime.datetime(2024, 1, 1)], dtype=pl.Datetime("us")
            ),
            "hour": [24, 1],
        }
    )
    q = ldf.select(
        pl.col("a").dt.replace(hour=pl.col("hour"), minute=0, second=0, microsecond=0)
    )
    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize(
    "kwargs,exception",
    [
        ({"day": 1.0}, NotImplementedError),
        ({"ambiguous": "bogus"}, pl.exceptions.InvalidOperationError),
    ],
    ids=["float_component", "invalid_ambiguous"],
)
def test_datetime_replace_translation_raises(
    in_memory_engine: pl.GPUEngine, kwargs, exception
):
    ldf = pl.LazyFrame(
        {
            "a": pl.Series(
                [datetime.datetime(2020, 1, 1)], dtype=pl.Datetime("us", "UTC")
            )
        }
    )
    q = ldf.select(pl.col("a").dt.replace(**kwargs))
    assert_ir_translation_raises(q, in_memory_engine, exception)


_OFFSET_BY_FIXED = [
    # Durations finer than the storage unit are rounded toward zero.
    "7ns",
    "-1500us",
    "1500us",
    "999us999us",
    "3us",
    "500ms",
    "90s",
    "40m",
    "-1h",
    "1h30m",
    "0m",
    "24h",
    "-36h",
    "168h",
]
# Days and weeks are calendar days on time zone aware columns.
_OFFSET_BY_NAIVE_ONLY = ["1d", "-1d1h", "1w", "2w3d"]


@pytest.mark.parametrize(
    "dtype, by",
    [
        *(
            (pl.Datetime(time_unit, time_zone="America/New_York"), by)
            for time_unit in cast("list[Literal['ms', 'ns']]", ["ms", "ns"])
            for by in _OFFSET_BY_FIXED
        ),
        *((pl.Datetime("us"), by) for by in _OFFSET_BY_NAIVE_ONLY),
    ],
)
def test_datetime_offset_by(engine: pl.GPUEngine, dtype: pl.DataType, by: str):
    q = _truncate_frame(dtype).select(pl.col("datetimes").dt.offset_by(by))
    assert_gpu_result_equal(q, engine=engine)


def test_datetime_offset_by_then_truncate(engine: pl.GPUEngine):
    q = _truncate_frame(pl.Datetime("us")).select(
        pl.col("datetimes").dt.offset_by("1d").dt.truncate("5m")
    )
    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize("by", ["-999ns", "1d", "-1w2d", "-1h"])
def test_date_offset_by(engine: pl.GPUEngine, by: str):
    # A Date can exceed the range of the intermediate microsecond timestamp.
    limit = (2**63 - 1) // 86_400_000_000
    days = pl.Series(
        [-limit - 1, -limit, -1, 0, 1, limit, limit + 1, None], dtype=pl.Int32
    )
    q = pl.LazyFrame({"d": days.cast(pl.Date)}).select(pl.col("d").dt.offset_by(by))
    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize("time_unit", ["ms", "us", "ns"])
@pytest.mark.parametrize(
    "by", ["1h", "-1h", "1d", "-1d", "1w", "9223372036s854775807ns"]
)
def test_datetime_offset_by_extreme_values(
    engine: pl.GPUEngine, time_unit: Literal["ms", "us", "ns"], by: str
):
    # polars' arithmetic wraps around at the limits of INT64.
    int64_min, int64_max = -(2**63), 2**63 - 1
    values = [int64_min, int64_min + 1, -1, 0, None, int64_max - 1, int64_max]
    ldf = pl.LazyFrame(
        {"datetimes": pl.Series(values, dtype=pl.Int64).cast(pl.Datetime(time_unit))}
    )
    q = ldf.select(pl.col("datetimes").dt.offset_by(by))
    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize(
    "dtype, by",
    [
        # polars adds calendar months and years, and days and weeks that follow
        # the time zone's clock.
        (pl.Datetime("us"), "1mo"),
        (pl.Datetime("us"), "1q"),
        (pl.Datetime("us"), "1y"),
        (pl.Datetime("us"), "1mo1d"),
        (pl.Datetime("us", time_zone="UTC"), "1d"),
        (pl.Datetime("us", time_zone="America/New_York"), "1d"),
        (pl.Datetime("us", time_zone="America/New_York"), "1w"),
        (pl.Date(), "1mo"),
        (pl.Int64(), "1d"),
        # A duration of 2**63 nanoseconds or more wraps in polars' INT64
        # nanoseconds before it is converted to the time unit, so on
        # microsecond and millisecond columns even -2**63 ns flips its sign.
        (pl.Datetime("ms"), "9223372036s854775808ns"),
        (pl.Datetime("us"), "-9223372036s854775808ns"),
        (pl.Datetime("ms"), "1000000000m"),
        (pl.Datetime("us"), ""),
    ],
)
def test_datetime_offset_by_unsupported(
    in_memory_engine: pl.GPUEngine, dtype: pl.DataType, by: str
):
    q = _truncate_frame(dtype).select(pl.col("datetimes").dt.offset_by(by))
    assert_ir_translation_raises(q, in_memory_engine, NotImplementedError)


def test_datetime_offset_by_non_literal_offset_unsupported(
    in_memory_engine: pl.GPUEngine,
):
    ldf = pl.LazyFrame({"datetimes": [datetime.datetime(2026, 1, 1)], "by": ["1h"]})
    q = ldf.select(pl.col("datetimes").dt.offset_by(pl.col("by")))
    assert_ir_translation_raises(q, in_memory_engine, NotImplementedError)


@pytest.mark.parametrize("time_zone", ["Asia/Kathmandu", "America/New_York"])
@pytest.mark.parametrize(
    "func",
    [
        "year",
        "month",
        "day",
        "hour",
        "minute",
        "second",
        "weekday",
        "ordinal_day",
        "quarter",
        "week",
        "iso_year",
        "date",
        "is_leap_year",
        "days_in_month",
        "century",
        "millennium",
    ],
)
def test_datetime_fields_read_local_wall_clock(
    engine: pl.GPUEngine, time_zone: str, func: str
):
    # Fields come from the local wall clock of the column's zone, so instants
    # near midnight, a year end and a DST change land on different local values.
    ldf = pl.LazyFrame(
        {
            "a": pl.Series(
                [
                    datetime.datetime(2020, 1, 1, 0, 0),
                    datetime.datetime(2019, 12, 31, 23, 30),
                    datetime.datetime(2020, 2, 29, 21, 15, 7),
                    datetime.datetime(2021, 3, 14, 6, 59, 59),
                    datetime.datetime(2021, 3, 14, 7, 0, 0),
                    datetime.datetime(2021, 12, 31, 20, 0, 0),
                    None,
                ],
                dtype=pl.Datetime("us", time_zone="UTC"),
            )
        }
    )
    local = pl.col("a").dt.convert_time_zone(time_zone)
    assert_gpu_result_equal(ldf.select(getattr(local.dt, func)()), engine=engine)
