# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pandas as xpd
import pytest

import cudf
from cudf.pandas import LOADED
from cudf.testing import assert_eq

if not LOADED:
    raise ImportError("These tests must be run with cudf.pandas loaded")

pd = xpd._fsproxy_slow


@pytest.mark.parametrize("name", [None, "name"])
@pytest.mark.parametrize("timezone", [None, "US/Eastern"])
def test_datetimeindex_quarter_preserves_name(name, timezone):
    expected = pd.date_range(
        "2020-01-01", periods=5, freq="90D", tz=timezone, name=name
    ).quarter
    actual = xpd.date_range(
        "2020-01-01", periods=5, freq="90D", tz=timezone, name=name
    ).quarter
    assert isinstance(actual._fsproxy_wrapped, cudf.Index)
    assert actual.name == expected.name
    assert_eq(expected, actual._fsproxy_slow, exact=False)
