# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import warnings

import numpy as np
import pandas as xpd
import pytest

from cudf.core._compat import PANDAS_GE_31
from cudf.pandas import LOADED
from cudf.testing import assert_eq

if not LOADED:
    raise ImportError("These tests must be run with cudf.pandas loaded")

pd = xpd._fsproxy_slow


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 missing MultiIndex merge keys"
)
@pytest.mark.parametrize("index_side", ["left", "right"])
@pytest.mark.parametrize("integer_level", [False, True])
@pytest.mark.parametrize("how", ["inner", "left"])
def test_merge_matches_missing_multiindex_keys(
    index_side, integer_level, how, monkeypatch
):
    def frames(module):
        data = {
            "key1": [1.0, np.nan, 3.0],
            "key2": ["a", "b", "c"],
            "val": [10, 20, 30],
        }
        index = module.MultiIndex.from_arrays(
            [data["key1"], data["key2"]], names=["key1", "key2"]
        )
        if integer_level:
            index = module.MultiIndex(
                levels=[[1, 3], ["a", "b", "c"]],
                codes=[[0, -1, 1], [0, 1, 2]],
                names=["key1", "key2"],
            )
        return module.DataFrame(data), module.DataFrame(
            {"data": [100, 200, 300]}, index=index
        )

    expected_columns, expected_index = frames(pd)
    actual_columns, actual_index = frames(xpd)
    if integer_level:
        assert actual_index._fsproxy_fast.index._columns[0].dtype == np.dtype(
            "int64"
        )
    monkeypatch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
    if index_side == "right":
        args = {"left_on": ["key1", "key2"], "right_index": True}
        expected = expected_columns.merge(expected_index, how=how, **args)
        actual = actual_columns.merge(actual_index, how=how, **args)
    else:
        args = {"left_index": True, "right_on": ["key1", "key2"]}
        expected = expected_index.merge(expected_columns, how=how, **args)
        actual = actual_index.merge(actual_columns, how=how, **args)
    assert_eq(expected, actual._fsproxy_slow)


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 missing MultiIndex merge keys"
)
@pytest.mark.parametrize("index_side", ["left", "right"])
@pytest.mark.parametrize("how", ["left", "inner", "right", "outer"])
def test_mixed_merge_retains_nan_and_widens_unmatched_keys(
    index_side, how, monkeypatch
):
    def merge(module):
        data = module.DataFrame(
            {"key": np.array([1.0, np.nan], dtype="float32"), "group": [1, 1]}
        )
        index = module.MultiIndex.from_arrays(
            [[1.0, np.nan, 1e100], [1, 1, 1]], names=["key", "group"]
        )
        indexed = module.DataFrame({"value": [1, 2, 3]}, index=index)
        if index_side == "right":
            return data.merge(
                indexed,
                left_on=["key", "group"],
                right_index=True,
                how=how,
            )
        return indexed.merge(
            data, left_index=True, right_on=["key", "group"], how=how
        )

    expected = merge(pd)
    monkeypatch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
    result = merge(xpd)
    key = result._fsproxy_fast["key"]._column
    assert key.null_count == 0
    assert key.nan_count == 1
    assert_eq(expected, result._fsproxy_slow)


@pytest.mark.skipif(not PANDAS_GE_31, reason="legacy join suffix warnings")
def test_failing_join_warns_once_before_fallback():
    for module in (pd, xpd):
        frame = module.DataFrame({"x": [1]})
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            with pytest.raises(ValueError, match="columns overlap"):
                frame.join(frame, lsuffix="")
        assert len(seen) == 1
        assert seen[0].category is pd.errors.Pandas4Warning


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
