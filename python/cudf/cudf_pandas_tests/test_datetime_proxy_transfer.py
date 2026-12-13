# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


import pandas as xpd
import pytest

from cudf.pandas import LOADED
from cudf.pandas.fast_slow_proxy import NotImplementedFallbackError, _State
from cudf.testing import assert_eq

if not LOADED:
    raise ImportError("These tests must be run with cudf.pandas loaded")

pd = xpd._fsproxy_slow


@pytest.mark.parametrize(
    "wall,policy",
    [("2024-03-31 02:30", "nonexistent"), ("2024-10-27 02:30", "ambiguous")],
)
def test_datetime_index_default_localization_errors(wall, policy, monkeypatch):
    zone = "Europe/Paris"
    other_policy = "ambiguous" if policy == "nonexistent" else "nonexistent"
    for module in (pd, xpd):
        idx = module.DatetimeIndex([wall])
        with pytest.raises(ValueError):
            idx.tz_localize(zone)
        with pytest.raises(ValueError):
            idx.tz_localize(zone, **{other_policy: "NaT"})
    expected = pd.DatetimeIndex([wall]).tz_localize(zone, **{policy: "NaT"})
    monkeypatch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
    idx = xpd.DatetimeIndex([wall])
    with pytest.raises(
        NotImplementedFallbackError, match="offending local timestamp"
    ):
        idx.tz_localize(zone, **{other_policy: "NaT"})
    actual = idx.tz_localize(zone, **{policy: "NaT"})
    assert actual._fsproxy_state is _State.FAST
    assert_eq(expected, actual._fsproxy_slow)
