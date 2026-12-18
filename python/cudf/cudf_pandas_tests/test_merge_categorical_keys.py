# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pandas as xpd

from cudf.pandas import LOADED
from cudf.testing import assert_eq

if not LOADED:
    raise ImportError("These tests must be run with cudf.pandas loaded")

pd = xpd._fsproxy_slow


def test_fractional_key_does_not_round_large_integer_category(monkeypatch):
    keys = ["key", "group"]
    index = pd.MultiIndex.from_arrays(
        [pd.CategoricalIndex([2**53 + 1]), [0]], names=keys
    )
    left = xpd.DataFrame(pd.DataFrame({"value": [1]}, index=index))
    right = xpd.DataFrame({"key": [float(2**53), 0.5], "group": 0})
    monkeypatch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
    assert left.merge(right, left_index=True, right_on=keys).empty


def test_left_merge_sorts_integer_categories_by_value(monkeypatch):
    left = pd.DataFrame(
        {"key": pd.Categorical([2, 1], categories=[2**53 + 1, 2, 1])}
    )
    right = pd.DataFrame({"key": [1.0, 2.0, 0.5]})
    expected = left.merge(right, on="key", how="left", sort=True)
    monkeypatch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
    actual = xpd.DataFrame(left).merge(
        xpd.DataFrame(right), on="key", how="left", sort=True
    )
    assert_eq(expected, actual._fsproxy_slow)
