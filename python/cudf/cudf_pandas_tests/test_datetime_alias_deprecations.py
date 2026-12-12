# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import warnings

import pandas as xpd
import pytest

import cudf
from cudf.pandas import LOADED
from cudf.testing import assert_eq

if not LOADED:
    raise ImportError("These tests must be run with cudf.pandas loaded")

pd = xpd._fsproxy_slow


def _capture(call):
    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        result = call()
    return result, [
        (record.category.__name__, str(record.message)) for record in records
    ]


@pytest.mark.parametrize(
    "alias", ["weekday", "dayofweek", "dayofyear", "daysinmonth"]
)
def test_datetime_alias_warns_once(alias):
    expected = pd.Series(pd.date_range("2024-02-27", periods=4))
    actual = xpd.Series(xpd.date_range("2024-02-27", periods=4))
    expected_result, expected_warnings = _capture(
        lambda: getattr(expected.dt, alias)
    )
    actual_result, actual_warnings = _capture(
        lambda: getattr(actual.dt, alias)
    )
    assert expected_warnings == actual_warnings
    assert isinstance(actual_result._fsproxy_wrapped, cudf.Series)
    # Some native calendar accessors use narrower integers than pandas.
    assert_eq(expected_result, actual_result._fsproxy_slow, check_dtype=False)


@pytest.mark.parametrize(
    "kwargs,fast",
    [
        ({"dayfirst": False, "yearfirst": False, "ambiguous": "raise"}, True),
        ({"dayfirst": True}, False),
    ],
)
def test_datetime_constructor_warns_once_per_explicit_flag(kwargs, fast):
    data = ["2024-01-01", "2024-01-02"]
    expected, expected_warnings = _capture(
        lambda: pd.DatetimeIndex(data, **kwargs)
    )
    actual, actual_warnings = _capture(
        lambda: xpd.DatetimeIndex(data, **kwargs)
    )
    assert expected_warnings == actual_warnings
    if fast:
        assert isinstance(actual._fsproxy_wrapped, cudf.DatetimeIndex)
    assert_eq(expected, actual._fsproxy_slow)
