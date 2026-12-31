# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


import numpy as np
import pandas as xpd
import pyarrow as pa
import pytest

from cudf.pandas import LOADED
from cudf.pandas.fast_slow_proxy import _State
from cudf.testing import assert_eq

if not LOADED:
    raise ImportError("These tests must be run with cudf.pandas loaded")

pd = xpd._fsproxy_slow


@pytest.mark.parametrize("as_series", [False, True])
@pytest.mark.parametrize(
    "wall,policy",
    [
        ("2024-03-31 02:30", "nonexistent"),
        ("2024-10-27 02:30", "ambiguous"),
        ("1883-11-18 11:45", "nonexistent"),
    ],
)
def test_default_localization_errors(wall, policy, as_series, monkeypatch):
    zone = "America/Phoenix" if wall.startswith("1883") else "Europe/Paris"
    other_policy = "ambiguous" if policy == "nonexistent" else "nonexistent"
    values = [
        None,
        "2024-01-01 12:00",
        wall,
        pd.Timestamp(wall) + pd.Timedelta("1min"),
    ]
    reference = pd.DatetimeIndex(values)
    source = xpd.DatetimeIndex(values)
    if as_series:
        # Locate the first rejected row by position even with custom labels.
        reference = pd.Series(reference, index=[10, 20, 30, 40], name="t").dt
        source = xpd.Series(source, index=[10, 20, 30, 40], name="t").dt
    expected = reference.tz_localize(zone, **{policy: "NaT"})
    monkeypatch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
    for options in ({}, {other_policy: "NaT"}):
        with pytest.raises(ValueError) as error:
            reference.tz_localize(zone, **options)
        with pytest.raises(type(error.value)) as actual_error:
            source.tz_localize(zone, **options)
        assert str(actual_error.value) == str(error.value)
        assert source._fsproxy_state is _State.FAST
    actual = source.tz_localize(zone, **{policy: "NaT"})
    assert actual._fsproxy_state is _State.FAST
    assert_eq(expected, actual._fsproxy_slow)


@pytest.mark.parametrize("wall", ["2024-03-10T02:30", "2024-11-03T01:30"])
def test_arrow_series_localization_error_stays_on_gpu(wall, monkeypatch):
    import cudf

    source = pd.Series(
        np.array([None, wall], dtype="datetime64[us]"),
        dtype=pd.ArrowDtype(pa.timestamp("us")),
    )
    series = xpd.Series._fsproxy_wrap(cudf.from_pandas(source), None)
    zone = "America/New_York"
    with pytest.raises(pa.ArrowInvalid) as reference:
        source.dt.tz_localize(zone)
    monkeypatch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
    with pytest.raises(pa.ArrowInvalid) as actual:
        series.dt.tz_localize(zone)
    assert str(actual.value) == str(reference.value)
    assert series._fsproxy_state is _State.FAST


@pytest.mark.parametrize("policy", ["ambiguous", "nonexistent"])
def test_arrow_localization_policy_error_stays_on_gpu(policy, monkeypatch):
    import cudf

    source = pd.Series([None], dtype=pd.ArrowDtype(pa.timestamp("us")))
    series = xpd.Series._fsproxy_wrap(cudf.from_pandas(source), None)
    options = {policy: "NaT"}
    with pytest.raises(NotImplementedError) as reference:
        source.dt.tz_localize("UTC", **options)
    monkeypatch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
    with pytest.raises(NotImplementedError) as actual:
        series.dt.tz_localize("UTC", **options)
    assert str(actual.value) == str(reference.value)
    assert series._fsproxy_state is _State.FAST
