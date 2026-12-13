# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import zoneinfo

import pandas as pd
import pytest

import cudf
from cudf.testing import assert_eq


def test_tz_localize():
    tz = zoneinfo.ZoneInfo("America/New_York")
    pidx = pd.date_range("2001-01-01", "2001-01-02", freq="1s")
    pidx = pidx.astype("<M8[ns]")
    idx = cudf.from_pandas(pidx)
    assert pidx.dtype == idx.dtype
    assert_eq(pidx.tz_localize(tz), idx.tz_localize(tz))


def test_delocalize_naive():
    pidx = pd.date_range("2023-01-01", periods=3, freq="h")
    idx = cudf.from_pandas(pidx)
    assert_eq(pidx.tz_localize(None), idx.tz_localize(None))


@pytest.mark.parametrize("zone", ["America/New_York", "UTC"])
@pytest.mark.parametrize("start", ["2024-03-09 12:00", "2024-11-02 12:00"])
def test_tz_localize_frequency(zone, start):
    # Localizing a 24-hour sequence can change the elapsed interval at DST.
    kwargs = {"start": start, "periods": 3, "freq": "24h"}
    actual = cudf.date_range(**kwargs).tz_localize(zone)
    expected = pd.date_range(**kwargs).tz_localize(zone)
    assert actual.freq == expected.freq
    assert_eq(actual, expected)
