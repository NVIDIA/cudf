# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import cupy as cp
import numpy as np
import pandas as pd
import pytest

import cudf
from cudf.testing import assert_eq


@pytest.mark.parametrize("tz", ["Asia/Tokyo", "America/New_York"])
@pytest.mark.parametrize(
    "attribute",
    [
        "quarter",
        "day_of_year",
        "days_in_month",
        "is_leap_year",
        "is_month_start",
        "is_month_end",
        "is_year_end",
    ],
)
def test_timezone_calendar_uses_wall_time(tz, attribute):
    index = pd.DatetimeIndex(
        ["2016-01-01 01:00", "2016-03-31 23:00", "2016-12-31 23:00"], tz=tz
    )
    result = getattr(cudf.DatetimeIndex(index.array), attribute)
    result = (
        result.to_pandas()
        if hasattr(result, "to_pandas")
        else cp.asnumpy(result)
    )
    assert result.tolist() == getattr(index, attribute).tolist()


@pytest.mark.parametrize("unit", ["D", "h", "m", "s", "ms", "us", "ns"])
@pytest.mark.parametrize("dtype", ["int64", "float64", "Int64", "Float64"])
def test_numeric_to_datetime_resolution(unit, dtype):
    source = pd.Series([1, 2], dtype=dtype)
    expected = pd.to_datetime(source, unit=unit)
    result = cudf.to_datetime(cudf.from_pandas(source), unit=unit)
    assert_eq(expected, result)


@pytest.mark.parametrize("unit", ["D", "h", "m", "s", "ms", "us", "ns"])
@pytest.mark.parametrize("dtype", ["float64", "Float64"])
def test_fractional_to_datetime_resolution(unit, dtype):
    source = pd.Series([1.5, 2.5, np.nan], dtype=dtype)
    expected = pd.to_datetime(source, unit=unit)
    result = cudf.to_datetime(cudf.from_pandas(source), unit=unit)
    assert_eq(expected, result)
