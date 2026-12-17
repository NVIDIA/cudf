# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


import csv

import pandas as pd
import pyarrow as pa
import pytest

import cudf
from cudf.core._compat import PANDAS_GE_31
from cudf.testing import assert_eq


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="Arrow timezone validation changed in pandas 3.1"
)
@pytest.mark.parametrize("as_pydatetime", [False, True])
@pytest.mark.parametrize("box", ["series", "dataframe"])
@pytest.mark.parametrize("add_row", [False, True])
def test_arrow_timestamp_reindex_fill_awareness(as_pydatetime, box, add_row):
    expected = pd.Series([1, None], dtype=pd.ArrowDtype(pa.timestamp("ns")))
    value = pd.Timestamp("2016-01-01", tz="US/Eastern")
    if as_pydatetime:
        value = value.to_pydatetime()
    if box == "dataframe":
        expected = expected.to_frame()
    actual = cudf.from_pandas(expected)
    index = [0, 1, 2] if add_row else [0, 1]

    if add_row:
        for source in (expected, actual):
            with pytest.raises(TypeError, match="Invalid value"):
                source.reindex(index, fill_value=value)
    else:
        assert_eq(
            actual.reindex(index, fill_value=value),
            expected.reindex(index, fill_value=value),
        )


@pytest.mark.parametrize("tz", [None, "UTC", "US/Eastern"])
def test_reindex_arrow_timestamp_nat_fill(tz):
    dtype = pd.ArrowDtype(pa.timestamp("us", tz))
    source = pd.Series([1], dtype=dtype)
    result = cudf.Series([1], dtype=dtype).reindex([0, 1], fill_value=pd.NaT)
    assert_eq(source.reindex([0, 1], fill_value=pd.NaT), result)
    assert result[1] is pd.NA


@pytest.mark.parametrize("tz", ["UTC", "US/Eastern"])
def test_all_null_arrow_timezone_input_retains_dtype(tz):
    source = pd.Series(
        [None, None], dtype=pd.ArrowDtype(pa.timestamp("us", tz))
    )
    assert_eq(source, cudf.from_pandas(source))


@pytest.mark.parametrize("unit", ["ms", "us", "ns"])
@pytest.mark.parametrize("compatible", [False, True])
def test_populated_timezone_cast_to_arrow(unit, compatible):
    zone = "Europe/Berlin"
    # The same local hour occurs twice at the autumn DST transition.
    values = (
        pd.to_datetime(
            ["2020-10-25 00:00Z", None, "2020-10-25 01:00Z"], utc=True
        )
        .as_unit("us")
        .tz_convert(zone)
    )
    source = pd.Series(values)
    dtype = pd.ArrowDtype(pa.timestamp(unit, zone))
    expected = pd.Series(
        pa.array(values).cast(dtype.pyarrow_dtype), dtype=dtype
    )
    with cudf.option_context("mode.pandas_compatible", compatible):
        native = cudf.from_pandas(source)
        assert native[1] is pd.NaT
        result = native.astype(dtype)
        assert result[1] is pd.NA
    assert result.dtype == dtype
    assert_eq(expected, result)


def test_populated_timezone_cast_to_arrow_checks_bounds():
    source = pd.Series(pd.to_datetime(["3000-01-01"], utc=True).as_unit("us"))
    dtype = pd.ArrowDtype(pa.timestamp("ns", "UTC"))
    with pytest.raises(pd.errors.OutOfBoundsDatetime):
        cudf.from_pandas(source).astype(dtype)


@pytest.mark.parametrize("dtype", [pa.date32(), pa.date64()])
def test_arrow_date_cast_does_not_assume_timestamp(dtype):
    source = cudf.Series(["2025-01-01"], dtype="datetime64[ms]")
    with pytest.raises(NotImplementedError, match="does not yet support"):
        source.astype(pd.ArrowDtype(dtype))


@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
@pytest.mark.parametrize("zone", ["UTC", "US/Eastern", "Asia/Kathmandu"])
def test_arrow_timezone_strings_and_reductions(unit, zone):
    dtype = pd.ArrowDtype(pa.timestamp(unit, zone))
    times = pd.to_datetime(
        [
            "2020-01-01",
            None,
            "2020-07-02 00:00:00.123456789",
            "2020-02-01 00:00:00.123",
        ],
        format="mixed",
        utc=True,
    ).as_unit(unit)
    source = pd.Series(times.tz_convert(zone), dtype=dtype)
    with cudf.option_context("mode.pandas_compatible", True):
        result = cudf.from_pandas(source)
        assert_eq(result, source)
        assert_eq(result.astype(str), source.astype(str))
        for method in ("min", "max", "mean", "median"):
            assert getattr(result, method)() == getattr(source, method)()


@pytest.mark.parametrize("zone", ["UTC", "US/Eastern"])
def test_arrow_timezone_csv_and_groupby(zone):
    dtype = pd.ArrowDtype(pa.timestamp("us", zone))
    expected = pd.DataFrame(
        {"key": [1, 1, 2], "when": pd.Series([0, None, 1234567], dtype=dtype)}
    )
    actual = cudf.from_pandas(expected)
    assert actual.when.dt.tz == expected.when.dt.tz
    assert_eq(actual.groupby("key").first(), expected.groupby("key").first())
    assert actual.to_csv(index=False, na_rep="NA") == expected.to_csv(
        index=False, na_rep="NA"
    )
    assert actual.when.dtype == dtype

    actual = actual.set_index("when")
    expected = expected.set_index("when")
    assert actual.to_csv(index=True, na_rep="NA") == expected.to_csv(
        index=True, na_rep="NA"
    )
    assert actual.index.dtype == dtype


@pytest.mark.parametrize("as_index", [False, True])
def test_arrow_timezone_csv_unquoted_separator(as_index):
    dtype = pd.ArrowDtype(pa.timestamp("us", "UTC"))
    source = pd.DataFrame({"when": pd.Series([0], dtype=dtype), "a": [1]})
    if as_index:
        source = source.set_index("when")
    result = cudf.from_pandas(source)
    for frame in (source, result):
        with pytest.raises(csv.Error, match="need to escape"):
            frame.to_csv(index=as_index, sep=" ", quoting=csv.QUOTE_NONE)
    assert result.to_csv(index=as_index, sep=" ") == source.to_csv(
        index=as_index, sep=" "
    )
    # Whole seconds have no decimal separator.
    kwargs = {"index": as_index, "sep": ".", "quoting": csv.QUOTE_NONE}
    assert result.to_csv(**kwargs) == source.to_csv(**kwargs)


@pytest.mark.parametrize("as_index", [False, True])
def test_arrow_timezone_csv_local_overflow(as_index):
    dtype = pd.ArrowDtype(pa.timestamp("ns", "Asia/Kathmandu"))
    source = pd.DataFrame(
        {"when": pd.Series([pd.Timestamp.max.value], dtype=dtype), "a": [1]}
    )
    if as_index:
        source = source.set_index("when")
    result = cudf.from_pandas(source)
    if PANDAS_GE_31:
        # pandas 3.0 silently wraps local nanoseconds into the wrong year.
        with pytest.raises(pd.errors.OutOfBoundsDatetime):
            source.to_csv()
    with pytest.raises(pd.errors.OutOfBoundsDatetime):
        result.to_csv()
    assert result.to_csv(index=False, columns=["a"]) == source.to_csv(
        index=False, columns=["a"]
    )


def test_timezone_scalar_keeps_utc_tzinfo():
    from datetime import datetime, timezone

    value = datetime(2025, 1, 1, tzinfo=timezone.utc)
    with cudf.option_context("mode.pandas_compatible", True):
        result = cudf.DataFrame({"key": [1, 2]})
        result["when"] = value
        assert result["when"].iloc[0].tzinfo is timezone.utc
