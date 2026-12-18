# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pandas as xpd
import pytest

from cudf.pandas import LOADED
from cudf.pandas.fast_slow_proxy import _State
from cudf.testing import assert_eq

if not LOADED:
    raise ImportError("These tests must be run with cudf.pandas loaded")

pd = xpd._fsproxy_slow


@pytest.mark.parametrize(
    "value,timezone,state",
    [
        ("32767-12-31T23:30:00", "Etc/GMT-1", _State.SLOW),
        ("-32768-01-01T00:30:00", "Etc/GMT+1", _State.SLOW),
        ("2024-12-31T23:30:00", "Etc/GMT-1", _State.FAST),
    ],
)
@pytest.mark.parametrize("component", ["year", "isocalendar"])
def test_calendar_local_year_overflow_matches_pandas(
    value, timezone, state, component
):
    values = np.array([None, value, None], dtype="datetime64[us]")
    expected = (
        pd.Series(values)
        .dt.tz_localize("UTC")
        .dt.tz_convert(timezone)
        .iloc[1:]
    )
    actual = (
        xpd.Series(values)
        .dt.tz_localize("UTC")
        .dt.tz_convert(timezone)
        .iloc[1:]
    )
    expected = getattr(expected.dt, component)
    actual = getattr(actual.dt, component)
    if component == "isocalendar":
        expected, actual = expected(), actual()
    assert actual._fsproxy_state is state
    assert_eq(expected, actual._fsproxy_slow)


@pytest.mark.parametrize("component", ["days_in_month", "is_month_end"])
@pytest.mark.parametrize(
    "year,state",
    [("65636", _State.SLOW), ("-65436", _State.SLOW), ("2000", _State.FAST)],
)
def test_february_leap_days_across_year_range(component, year, state):
    values = np.array(
        [f"{year}-02-28", f"{year}-02-29", "NaT"], dtype="datetime64[us]"
    )
    expected = getattr(pd.Series(values).dt, component)
    actual = getattr(xpd.Series(values).dt, component)
    assert actual._fsproxy_state is state
    assert_eq(expected, actual._fsproxy_slow)
