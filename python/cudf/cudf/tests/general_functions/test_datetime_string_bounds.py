# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pandas as pd
import pytest

import cudf
from cudf.testing import assert_eq


@pytest.mark.parametrize("api", ["index", "inferred", "formatted"])
@pytest.mark.parametrize(
    "value",
    [
        "1677-09-21 00:12:43.145224191",
        "1677-09-21 00:12:43.145224192",
        "1677-09-21 00:12:43.145224193",
        "2262-04-11 23:47:16.854775807",
        "2262-04-11 23:47:16.854775808",
        "2262-04-11 23:47:16.854775809",
        "2262-04-11 23:47:16.854776000",
        "2263-01-01 00:00:00.000000000",
        "2263-01-01 00:00:00.000001",
        "1500-01-01 00:00:00.000001",
        "2000-01-01 00:00:00.123456000",
        "NaT",
    ],
)
def test_fractional_datetime_bounds(value, api):
    values = [None, "NaT", value]
    options = {"format": "%Y-%m-%d %H:%M:%S.%f"} if api == "formatted" else {}
    reference = pd.DatetimeIndex if api == "index" else pd.to_datetime
    parse = cudf.DatetimeIndex if api == "index" else cudf.to_datetime
    try:
        expected = reference(values, **options)
    except pd.errors.OutOfBoundsDatetime:
        with pytest.raises(pd.errors.OutOfBoundsDatetime):
            parse(values, **options)
    else:
        actual = parse(values, **options)
        assert_eq(expected, actual)
        assert actual._column.null_count == expected.isna().sum()


@pytest.mark.parametrize(
    "values",
    [
        ["854775806 2262-04-11 23:47:16", "854775807 2262-04-11 23:47:16"],
        ["854775807 2262-04-11 23:47:16", "854775809 2262-04-11 23:47:16"],
        ["145224194 1677-09-21 00:12:43", "145224191 1677-09-21 00:12:43"],
        ["123456 1500-01-01 00:00:00"],
    ],
)
def test_fraction_before_date(values):
    options = {"format": "%f %Y-%m-%d %H:%M:%S"}
    try:
        expected = pd.to_datetime(values, **options)
    except pd.errors.OutOfBoundsDatetime:
        with pytest.raises(pd.errors.OutOfBoundsDatetime):
            cudf.to_datetime(values, **options)
    else:
        assert_eq(expected, cudf.to_datetime(values, **options))


def test_explicit_microseconds_outside_nanosecond_range():
    values = ["2300-01-01 00:00:00.000000000"]
    actual = cudf.DatetimeIndex(values, dtype="datetime64[us]")
    assert_eq(pd.DatetimeIndex(["2300-01-01"]), actual)
