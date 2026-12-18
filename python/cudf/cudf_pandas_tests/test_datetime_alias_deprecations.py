# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import warnings

import pandas as xpd

from cudf.pandas import LOADED
from cudf.pandas.fast_slow_proxy import _State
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


def test_datetime_constructor_warns_once_on_fallback():
    data = ["2024-01-01", "2024-01-02"]
    expected, expected_warnings = _capture(
        lambda: pd.DatetimeIndex(data, dayfirst=True)
    )
    actual, actual_warnings = _capture(
        lambda: xpd.DatetimeIndex(data, dayfirst=True)
    )
    assert actual._fsproxy_state is _State.SLOW
    assert expected_warnings == actual_warnings
    assert_eq(expected, actual._fsproxy_slow)
