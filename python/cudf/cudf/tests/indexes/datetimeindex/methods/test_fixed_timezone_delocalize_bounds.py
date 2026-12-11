# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pandas as pd
import pytest

import cudf
from cudf.core._compat import PANDAS_GE_31


@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
@pytest.mark.parametrize("zone,hours", [("Etc/GMT+8", -8), ("Etc/GMT-9", 9)])
@pytest.mark.parametrize(
    "boundary", ["inward", "last-valid", "overflow", "sentinel"]
)
def test_remove_fixed_timezone_at_bounds(unit, zone, hours, boundary):
    low, high = int(np.iinfo("int64").min), int(np.iinfo("int64").max)
    delta = int(np.timedelta64(hours, "h") // np.timedelta64(1, unit))
    limit = high if delta > 0 else low + 1
    raw = {
        "inward": low + 1 if delta > 0 else high,
        "last-valid": limit - delta,
        "overflow": limit,
        "sentinel": (high + 1 if delta > 0 else low) - delta,
    }[boundary]
    values = np.array([low, 0, raw], dtype="int64").view(f"M8[{unit}]")
    with cudf.option_context("mode.pandas_compatible", True):
        aware = cudf.DatetimeIndex(values).tz_localize("UTC").tz_convert(zone)
        if boundary in {"overflow", "sentinel"}:
            with pytest.raises(pd.errors.OutOfBoundsDatetime):
                aware.tz_localize(None)
        else:
            result = aware.tz_localize(None)
            expected = (
                pd.DatetimeIndex(values)
                .tz_localize("UTC")
                .tz_convert(zone)
                .tz_localize(None)
            )
            np.testing.assert_array_equal(
                result._column.to_numpy(), expected.to_numpy()
            )
            assert result.dtype == values.dtype


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 timezone bounds checks"
)
@pytest.mark.parametrize("zone", ["America/New_York", "Asia/Tokyo"])
def test_remove_transition_timezone_at_bounds_still_uses_pandas(zone):
    values = np.array([np.iinfo("int64").max], dtype="int64").view("M8[s]")
    with cudf.option_context("mode.pandas_compatible", True):
        aware = cudf.DatetimeIndex(values).tz_localize("UTC").tz_convert(zone)
        with pytest.raises(NotImplementedError, match="near datetime bounds"):
            aware.tz_localize(None)
