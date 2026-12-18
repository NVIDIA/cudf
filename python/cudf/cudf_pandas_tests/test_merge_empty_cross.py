# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pandas as xpd
import pytest

from cudf.pandas import LOADED
from cudf.testing import assert_eq

if not LOADED:
    raise ImportError("These tests must be run with cudf.pandas loaded")

pd = xpd._fsproxy_slow


@pytest.mark.parametrize("columns", [None, pd.Index([], dtype="str")])
def test_cross_join_empty_columns(columns, monkeypatch):
    left = pd.DataFrame(index=range(2), columns=columns)
    right = pd.DataFrame(index=range(3), columns=pd.Index([], dtype="str"))
    expected = left.join(right, how="cross")
    monkeypatch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
    actual = xpd.DataFrame(left).join(xpd.DataFrame(right), how="cross")
    assert_eq(expected, actual._fsproxy_slow, check_column_type=True)
