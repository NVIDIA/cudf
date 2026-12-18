# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pandas as pd
import pytest

import cudf
from cudf.core._compat import PANDAS_GE_31
from cudf.testing import assert_eq


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 matches missing MultiIndex merge keys"
)
@pytest.mark.parametrize("index_side", ["left", "right"])
@pytest.mark.parametrize("how", ["inner", "left", "right", "outer"])
@pytest.mark.parametrize("integer_level", [False, True])
def test_merge_multiindex_matches_numpy_nan_and_null(
    index_side, how, integer_level
):
    data = {
        "key1": np.array([1.0, np.nan, 3.0], dtype="float32"),
        "key2": ["a", "b", "c"],
        "val": [10, 20, 30],
    }
    if integer_level:
        index = pd.MultiIndex(
            levels=[[1, 3], ["a", "b", "c"]],
            codes=[[0, -1, 1], [0, 1, 2]],
            names=["key1", "key2"],
        )
    else:
        # Keeping the unmatched index key requires widening the float32 column.
        index = pd.MultiIndex.from_arrays(
            [[1.0, np.nan, 1e100], data["key2"]], names=["key1", "key2"]
        )
    column_frame = pd.DataFrame(data)
    index_frame = pd.DataFrame({"data": [100, 200, 300]}, index=index)
    column_gpu = cudf.DataFrame(column_frame, nan_as_null=False)
    index_gpu = cudf.from_pandas(index_frame)
    if integer_level:
        index_gpu.index = cudf.MultiIndex(
            levels=index.levels, codes=index.codes, names=index.names
        )
        assert index_gpu.index._columns[0].dtype == np.dtype("int64")
    original_column_null_count = column_gpu._data["key1"].null_count
    if index_side == "right":
        args = {"left_on": ["key1", "key2"], "right_index": True, "how": how}
        expected = column_frame.merge(index_frame, **args)
        with cudf.option_context("mode.pandas_compatible", True):
            actual = column_gpu.merge(index_gpu, **args)
    else:
        args = {"left_index": True, "right_on": ["key1", "key2"], "how": how}
        expected = index_frame.merge(column_frame, **args)
        with cudf.option_context("mode.pandas_compatible", True):
            actual = index_gpu.merge(column_gpu, **args)
    assert_eq(expected, actual, check_like=True)
    assert column_gpu._data["key1"].null_count == original_column_null_count
    assert actual._data["key1"].null_count == 0
    assert actual._data["key1"].nan_count == 1


@pytest.mark.parametrize("index_side", ["left", "right"])
@pytest.mark.parametrize("how", ["inner", "left", "right", "outer"])
@pytest.mark.parametrize("size", [0, 2])
def test_mixed_merge_with_empty_column_keys(index_side, how, size):
    keys = ["k1", "k2"]
    empty = pd.DataFrame(
        {"k1": pd.Series([], dtype=str), "k2": pd.Series([], dtype="int64")},
        index=pd.Index([], dtype="int32", name="empty"),
    )
    indexed = pd.DataFrame(
        {"data": [10, 20][:size]},
        index=pd.MultiIndex.from_arrays(
            [
                pd.Series(["a", "b"][:size], dtype=str),
                pd.Series([1, 2][:size], dtype="int64"),
            ],
            names=keys,
        ),
    )
    if index_side == "right":
        left, right, kwargs = (
            empty,
            indexed,
            {"left_on": keys, "right_index": True},
        )
    else:
        left, right, kwargs = (
            indexed,
            empty,
            {"right_on": keys, "left_index": True},
        )
    expected = left.merge(right, how=how, **kwargs)
    actual = cudf.from_pandas(left).merge(
        cudf.from_pandas(right), how=how, **kwargs
    )
    assert_eq(expected, actual)
