# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pandas as xpd
import pytest

import cudf
from cudf.core._compat import PANDAS_GE_31
from cudf.pandas import LOADED
from cudf.pandas.fast_slow_proxy import FallbackError

if not LOADED:
    raise ImportError("These tests must be run with cudf.pandas loaded")

pd = xpd._fsproxy_slow


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 timezone bounds checks"
)
@pytest.mark.parametrize(
    "ticks,timezone",
    [
        (np.iinfo(np.int64).max, "Etc/GMT-9"),
        (np.iinfo(np.int64).min + 1, "US/Pacific"),
    ],
)
def test_index_removing_timezone_rejects_wrap(ticks, timezone, monkeypatch):
    values = np.array([ticks], dtype="int64").view("M8[ns]")
    expected = pd.DatetimeIndex(values).tz_localize("UTC").tz_convert(timezone)
    actual = xpd.DatetimeIndex(values).tz_localize("UTC").tz_convert(timezone)
    assert isinstance(actual._fsproxy_wrapped, cudf.DatetimeIndex)
    with pytest.raises(pd.errors.OutOfBoundsDatetime):
        expected.tz_localize(None)
    monkeypatch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
    with pytest.raises(FallbackError) as blocked:
        actual.tz_localize(None)
    if timezone == "US/Pacific":
        # Historical offsets near the boundary require pandas' transition rules.
        assert isinstance(blocked.value.__cause__, NotImplementedError)
    else:
        assert isinstance(
            blocked.value.__cause__, pd.errors.OutOfBoundsDatetime
        )
    monkeypatch.delenv("CUDF_PANDAS_FAIL_ON_FALLBACK")
    with pytest.raises(pd.errors.OutOfBoundsDatetime):
        actual.tz_localize(None)
