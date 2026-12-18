# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pandas as pd
import pytest

import cudf
from cudf.core._compat import PANDAS_GE_31
from cudf.testing import assert_eq


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 timezone bounds checks"
)
@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
def test_timezone_bounds_fallback_before_localization(unit):
    offset = np.timedelta64(9 * 3600 + 18 * 60 + 59, "s")
    ticks = np.iinfo(np.int64).min + int(offset // np.timedelta64(1, unit))
    values = np.array([ticks], dtype="int64").view(f"M8[{unit}]")
    with pytest.raises(pd.errors.OutOfBoundsDatetime, match="underflows past"):
        pd.DatetimeIndex(values).tz_localize("Asia/Tokyo")
    index = cudf.DatetimeIndex(values)
    with cudf.option_context("mode.pandas_compatible", True):
        with pytest.raises(NotImplementedError, match="near datetime bounds"):
            index.tz_localize("Asia/Tokyo")
    np.testing.assert_array_equal(
        index._column.astype(np.dtype("int64")).to_numpy(),
        np.array([ticks], dtype="int64"),
    )


@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
def test_timezone_localization_normal_range_stays_supported(unit):
    expected = pd.DatetimeIndex(["2024-01-01", "2024-01-02"]).as_unit(unit)
    actual = cudf.from_pandas(expected)
    with cudf.option_context("mode.pandas_compatible", True):
        result = actual.tz_localize("Europe/Berlin")
    assert_eq(expected.tz_localize("Europe/Berlin"), result)


@pytest.mark.parametrize(
    "ticks", [np.iinfo(np.int64).min + 1, np.iinfo(np.int64).max]
)
@pytest.mark.parametrize("zone", ["UTC", "Etc/UTC", "Etc/GMT"])
@pytest.mark.parametrize("unit", ["s", "ns"])
def test_utc_boundary_round_trip(ticks, zone, unit):
    values = np.array([ticks], dtype="int64").view(f"M8[{unit}]")
    with cudf.option_context("mode.pandas_compatible", True):
        localized = cudf.DatetimeIndex(values).tz_localize(zone)
        assert localized.tz == pd.DatetimeTZDtype(unit, zone).tz
        actual = localized.tz_localize(None)
    np.testing.assert_array_equal(actual._column.to_numpy(), values)


@pytest.mark.parametrize(
    "ticks,zone",
    [
        (np.iinfo(np.int64).max, "Etc/GMT-9"),
        (np.iinfo(np.int64).min + 1, "Etc/GMT+8"),
    ],
)
@pytest.mark.parametrize("field", ["quarter", "month", "is_month_end"])
def test_calendar_fields_reject_local_time_overflow(ticks, zone, field):
    values = np.array([ticks], dtype="int64").view("M8[ns]")
    actual = cudf.DatetimeIndex(values).tz_localize("UTC").tz_convert(zone)
    with pytest.raises(pd.errors.OutOfBoundsDatetime):
        getattr(actual, field)
