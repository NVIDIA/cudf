# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import cupy as cp
import pandas as pd
import pytest

import cudf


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
