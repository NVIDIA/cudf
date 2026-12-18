# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pandas as xpd
import pytest

from cudf.core._compat import PANDAS_GE_31
from cudf.pandas import LOADED

if not LOADED:
    raise ImportError("These tests must be run with cudf.pandas loaded")

pd = xpd._fsproxy_slow


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 missing MultiIndex merge keys"
)
@pytest.mark.parametrize("index_side", ["left", "right"])
@pytest.mark.parametrize(
    "level, first, how",
    [
        (pd.CategoricalIndex([1]), 1.5, "inner"),
        (pd.array([1, None, 2**24 + 1], dtype="Int64"), 1, "outer"),
        (pd.array([1, None, 1e100], dtype="Float64"), 1, "outer"),
    ],
)
def test_merge_multiindex_numeric_keys(
    index_side, level, first, how, monkeypatch
):
    keys = ["key", "group"]
    index = pd.MultiIndex.from_arrays([level, [0] * len(level)], names=keys)
    indexed = pd.DataFrame({"value": range(len(level))}, index=index)
    data = pd.DataFrame(
        {"key": np.array([first, np.nan], dtype="float32"), "group": [0, 0]}
    )

    def merge(data, indexed):
        if index_side == "right":
            return data.merge(indexed, left_on=keys, right_index=True, how=how)
        return indexed.merge(data, left_index=True, right_on=keys, how=how)

    expected = merge(data, indexed)
    monkeypatch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
    result = merge(xpd.DataFrame(data), xpd.DataFrame(indexed))
    # The empty categorical join has an object key in pandas and a
    # numeric key in cuDF. Check the widened nullable results exactly.
    pd.testing.assert_frame_equal(
        result._fsproxy_slow,
        expected,
        check_exact=True,
        check_dtype=how == "outer",
    )


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 matches missing MultiIndex keys"
)
def test_merge_large_integer_and_nan_fallback(monkeypatch):
    keys = ["key", "group"]
    large = 2**53 + 1
    index = pd.MultiIndex.from_arrays(
        [pd.CategoricalIndex([None, large]), [0, 1]], names=keys
    )
    left = pd.DataFrame({"value": [1, 2]}, index=index)
    right = pd.DataFrame({"key": [np.nan, 0.5], "group": [0, 1]})
    kwargs = {"how": "left", "left_index": True, "right_on": keys}
    expected = left.merge(right, **kwargs)
    monkeypatch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "0")
    result = xpd.DataFrame(left).merge(xpd.DataFrame(right), **kwargs)
    pd.testing.assert_frame_equal(
        result._fsproxy_slow, expected, check_exact=True
    )
