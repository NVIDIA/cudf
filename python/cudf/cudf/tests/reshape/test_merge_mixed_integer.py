# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pandas as pd
import pytest

import cudf
from cudf.core._compat import PANDAS_GE_31
from cudf.errors import MixedTypeError
from cudf.testing import assert_eq


@pytest.mark.parametrize(
    "large",
    [2**53 + 1, -(2**53 + 1), 2**63 - 1, 2**63 + 1, 2**64 - 1],
)
@pytest.mark.parametrize("how", ["inner", "left", "leftsemi", "leftanti"])
def test_large_integer_category_and_fractional_key(large, how):
    keys = ["key", "group"]
    index = pd.MultiIndex.from_arrays(
        [pd.CategoricalIndex([large, 2**53 + 2]), [0, 0]], names=keys
    )
    left = pd.DataFrame({"value": [1, 2]}, index=index)
    right = pd.DataFrame(
        {"key": [float(large), 0.5, float(2**53 + 2)], "group": 0}
    )
    kwargs = {"left_index": True, "right_on": keys, "how": how}
    with cudf.option_context("mode.pandas_compatible", True):
        result = cudf.from_pandas(left).merge(
            cudf.from_pandas(right), **kwargs
        )
    if how in {"leftsemi", "leftanti"}:
        expected_key = 2**53 + 2 if how == "leftsemi" else large
        assert result.index.get_level_values(0).to_arrow().to_pylist() == [
            expected_key
        ]
    else:
        expected = left.merge(right, **kwargs)
        # pandas uses object for a mix of integer categories and floats.
        assert result["key"].to_arrow().to_pylist() == expected["key"].tolist()
        assert_eq(
            result,
            expected,
            check_dtype=False,
            check_categorical=False,
            check_exact=True,
        )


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
def test_merge_multiindex_numeric_keys(index_side, level, first, how):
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
    with cudf.option_context("mode.pandas_compatible", True):
        result = merge(
            cudf.from_pandas(data, nan_as_null=False),
            cudf.from_pandas(indexed),
        )
    # The empty categorical join has an object key in pandas and a
    # numeric key in cuDF. Check the widened nullable results exactly.
    pd.testing.assert_frame_equal(
        result.to_pandas(),
        expected,
        check_exact=True,
        check_dtype=how == "outer",
    )


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 matches missing MultiIndex merge keys"
)
@pytest.mark.parametrize("index_side", ["left", "right"])
@pytest.mark.parametrize("fractional", [False, True])
def test_merge_nullable_integer_categorical_level(index_side, fractional):
    keys = ["key", "group"]
    level = pd.CategoricalIndex([None, 1], categories=[2**53 + 1, 1])
    index = pd.MultiIndex.from_arrays([level, [0, 0]], names=keys)
    indexed = pd.DataFrame({"value": [1, 2]}, index=index)
    data = pd.DataFrame(
        {"key": [np.nan, 1.0] + ([0.5] if fractional else []), "group": 0}
    )

    def merge(indexed, data):
        if index_side == "left":
            return indexed.merge(
                data, left_index=True, right_on=keys, how="left"
            )
        return data.merge(indexed, left_on=keys, right_index=True)

    expected = merge(indexed, data)
    actual = merge(
        cudf.from_pandas(indexed), cudf.DataFrame(data, nan_as_null=False)
    )
    assert_eq(expected, actual, check_dtype=False, check_like=True)
    assert actual._data["key"].null_count == 0
    assert actual._data["key"].nan_count == 1


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 matches missing MultiIndex keys"
)
@pytest.mark.parametrize("large", [2**53 + 1, 2**64 - 1])
@pytest.mark.parametrize("nan_as_null", [False, True])
@pytest.mark.parametrize("other", [0.5, 1.0])
def test_merge_large_integer_and_missing_category(large, nan_as_null, other):
    keys = ["key", "group"]
    index = pd.MultiIndex.from_arrays(
        [pd.CategoricalIndex([None, large]), [0, 1]], names=keys
    )
    left = cudf.from_pandas(pd.DataFrame({"value": [1, 2]}, index=index))
    right = cudf.DataFrame(
        {"key": [np.nan, other], "group": [0, 1]}, nan_as_null=nan_as_null
    )
    kwargs = {"how": "left", "left_index": True, "right_on": keys}
    if nan_as_null:
        result = left.merge(right, **kwargs)
        assert result["key"].to_arrow().to_pylist() == [None, large]
        assert int(result["key"].to_pandas().iloc[1]) == large
    else:
        with pytest.raises(MixedTypeError, match="NaN"):
            left.merge(right, **kwargs)


@pytest.mark.parametrize("suffixes", [(None, "_r"), ("", "_r")])
def test_suffixed_key_skips_lossy_conversion(suffixes):
    index = pd.MultiIndex(
        levels=[[2**53 + 1], [0, 1]], codes=[[-1, 0], [0, 1]], names=["x", "g"]
    )
    left = pd.DataFrame({"k": [99, 98]}, index=index)
    right = pd.DataFrame({"k": [np.nan, 1.0], "g": [0, 1]})
    kwargs = {
        "how": "left",
        "left_index": True,
        "right_on": ["k", "g"],
        "suffixes": suffixes,
    }
    expected = left.merge(right, **kwargs)
    actual = cudf.from_pandas(left).merge(
        cudf.from_pandas(right, nan_as_null=False), **kwargs
    )
    assert_eq(actual, expected)
    if PANDAS_GE_31:
        assert actual._data["k_r"].nan_count == 1
        assert actual._data["k_r"].null_count == 1


def test_suffixed_key_with_nan_and_integer_index():
    left = pd.DataFrame({"k": [99]}, index=pd.Index([2**53 + 1], name="x"))
    right = pd.DataFrame({"k": [np.nan]})
    kwargs = {
        "how": "left",
        "left_index": True,
        "right_on": "k",
        "suffixes": (None, "_r"),
    }
    with cudf.option_context("mode.pandas_compatible", True):
        actual = cudf.from_pandas(left).merge(
            cudf.from_pandas(right, nan_as_null=False), **kwargs
        )
    assert_eq(actual, left.merge(right, **kwargs))
