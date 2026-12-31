# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pandas as pd
import pytest

import cudf
from cudf.testing import assert_eq

PANDAS_MERGE_HOWS = ("left", "inner", "outer", "right")


@pytest.mark.parametrize("on", [["k", "seq"], ["seq", "k"]])
def test_merge_sort_named_index_and_column(on):
    frame = pd.DataFrame(
        {"seq": [2, 1, 0]}, index=pd.Index([1, 1, 2], name="k")
    )
    expected = frame.merge(frame, on=on, sort=True)
    with cudf.option_context("mode.pandas_compatible", True):
        actual = cudf.from_pandas(frame)
        assert_eq(actual.merge(actual, on=on, sort=True), expected)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"left_on": "k", "right_index": True},
        {"left_index": True, "right_on": "k"},
        {"left_index": True, "right_index": True},
        {"on": "k"},
    ],
)
def test_merge_sort_nat(temporal_types_as_str, kwargs):
    keys = np.array([1, "NaT"], dtype=temporal_types_as_str)
    indexed = pd.DataFrame({"v": [1, 2]}, index=pd.Index(keys, name="k"))
    left = indexed.reset_index() if "left_on" in kwargs else indexed
    right = indexed.reset_index() if "right_on" in kwargs else indexed
    expected = left.merge(right, how="left", sort=True, **kwargs)
    result = cudf.from_pandas(left).merge(
        cudf.from_pandas(right), how="left", sort=True, **kwargs
    )
    assert_eq(result, expected)


@pytest.mark.parametrize("how", PANDAS_MERGE_HOWS)
def test_merge_sort_mixed_named_levels_and_columns(how):
    left = pd.DataFrame({"a": [2, 1, 1, 3], "b": [0, 2, 1, 1]}).set_index("a")
    right = pd.DataFrame({"x": [2, 1, 1, 0], "y": [0, 2, 1, 1]}).set_index("y")
    kwargs = {"left_on": ["a", "b"], "right_on": ["x", "y"], "sort": True}
    assert_eq(
        cudf.from_pandas(left).merge(
            cudf.from_pandas(right), how=how, **kwargs
        ),
        left.merge(right, how=how, **kwargs),
    )


@pytest.mark.parametrize("how", ["leftsemi", "leftanti"])
@pytest.mark.parametrize("right_key", ["k", "other"])
@pytest.mark.parametrize(
    "ldtype, rdtype", [("int64", "int64"), ("datetime64[s]", "datetime64[ns]")]
)
def test_sorted_semi_anti_merge_column_keys(how, right_key, ldtype, rdtype):
    keys = np.array([1, 2], dtype=ldtype)
    left = cudf.DataFrame({"k": keys[::-1]}, index=[20, 10])
    right_keys = keys if how == "leftsemi" else keys[:0]
    right = cudf.DataFrame({right_key: right_keys.astype(rdtype)})
    result = left.merge(
        right, left_on="k", right_on=right_key, how=how, sort=True
    )
    assert isinstance(result.index, cudf.RangeIndex)
    assert_eq(result, cudf.DataFrame({"k": keys}))


@pytest.mark.parametrize(
    "dtype, value",
    [
        ("datetime64[ns]", pd.Timestamp("2024-01-01")),
        ("timestamp[ns][pyarrow]", pd.Timestamp("2024-01-01")),
        ("timedelta64[ns]", pd.Timedelta(days=1)),
        ("duration[ns][pyarrow]", pd.Timedelta(days=1)),
    ],
)
def test_sorted_merge_temporal_null_order(dtype, value):
    keys = ["k", "g"]
    source = pd.DataFrame(
        {"k": pd.array([value, None], dtype=dtype), "g": [0, 0]}
    )
    with cudf.option_context("mode.pandas_compatible", True):
        frame = cudf.from_pandas(source)
        actual = frame.merge(frame, on=keys, sort=True)
    assert_eq(actual, source.merge(source, on=keys, sort=True))
