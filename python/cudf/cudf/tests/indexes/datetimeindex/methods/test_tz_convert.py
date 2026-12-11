# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import zoneinfo

import pandas as pd
import pytest

import cudf
from cudf.testing import assert_eq


def test_tz_convert():
    tz = zoneinfo.ZoneInfo("America/New_York")
    pidx = pd.date_range("2023-01-01", periods=3, freq="h")
    idx = cudf.from_pandas(pidx)
    pidx = pidx.tz_localize("UTC")
    idx = idx.tz_localize("UTC")
    assert_eq(pidx.tz_convert(tz), idx.tz_convert(tz))


@pytest.mark.parametrize("target", ["UTC", "Europe/Paris", None])
@pytest.mark.parametrize(
    "periods, freq", [(0, "h"), (1, "min"), (4, "12h"), (4, "ME")]
)
def test_tz_convert_frequency(target, periods, freq):
    source = pd.date_range(
        "2024-03-09",
        periods=periods,
        freq=freq,
        tz="America/New_York",
        name="when",
    )
    expected = source.tz_convert(target)
    result = cudf.DatetimeIndex(source).tz_convert(target)
    assert result.freq == expected.freq
    assert_eq(expected, result)


def test_tz_convert_naive_typeerror():
    with pytest.raises(TypeError, match="Cannot convert tz-naive timestamps"):
        cudf.date_range("2020", periods=2, freq="D").tz_convert(None)


def test_fall_back_range_keeps_both_instants_after_accessing_hour():
    kwargs = {
        "start": "2024-11-03 00:30",
        "periods": 5,
        "freq": "h",
        "tz": "US/Eastern",
    }
    expected = pd.date_range(**kwargs)
    actual = cudf.date_range(**kwargs)
    assert actual.hour.to_numpy().tolist() == [0, 1, 1, 2, 3]
    pd.testing.assert_index_equal(actual.to_pandas(), expected)
