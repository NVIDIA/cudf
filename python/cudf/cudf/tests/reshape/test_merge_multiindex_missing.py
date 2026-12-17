# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pandas as pd
import pytest

import cudf
from cudf.core._compat import PANDAS_GE_31
from cudf.errors import MixedTypeError
from cudf.testing import assert_eq


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 matches missing MultiIndex merge keys"
)
@pytest.mark.parametrize("index_side", ["left", "right"])
@pytest.mark.parametrize("how", ["inner", "left", "outer"])
@pytest.mark.parametrize("integer_level", [False, True])
def test_merge_multiindex_matches_numpy_nan_and_null(
    index_side, how, integer_level
):
    data = {
        "key1": [1.0, np.nan, 3.0],
        "key2": ["a", "b", "c"],
        "val": [10, 20, 30],
    }
    index = pd.MultiIndex.from_arrays(
        [data["key1"], data["key2"]], names=["key1", "key2"]
    )
    if integer_level:
        index = pd.MultiIndex(
            levels=[[1, 3], ["a", "b", "c"]],
            codes=[[0, -1, 1], [0, 1, 2]],
            names=["key1", "key2"],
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
@pytest.mark.parametrize(
    "level", [pd.Index([1, 2]), pd.Index([2**63 + 3, 2**63 + 1])]
)
@pytest.mark.parametrize("compat", [False, True])
def test_mixed_merge_with_empty_column_keys(
    index_side, how, size, level, compat
):
    keys = ["k1", "k2"]
    empty = pd.DataFrame(
        {"k1": pd.Series([], dtype=str), "k2": pd.Series([], dtype="int64")},
        index=pd.Index([], dtype="int32", name="empty"),
    )
    indexed = pd.DataFrame(
        {"data": [10, 20][:size]},
        index=pd.MultiIndex.from_arrays(
            [pd.Series(["a", "a"][:size], dtype=str), level[:size]],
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
    expected = left.merge(right, how=how, sort=compat, **kwargs)
    with cudf.option_context("mode.pandas_compatible", compat):
        actual = cudf.from_pandas(left).merge(
            cudf.from_pandas(right), how=how, sort=compat, **kwargs
        )
    pd.testing.assert_frame_equal(
        actual.to_pandas(), expected, check_exact=True
    )


@pytest.mark.parametrize("how", ["inner", "right"])
@pytest.mark.parametrize("extra", [False, True])
def test_merge_named_level_after_differently_named_key(extra, how):
    keys = ["g", "key"]
    left = pd.DataFrame(
        index=pd.MultiIndex.from_tuples([("g", 1)], names=keys)
    )
    data = {"v": [2]} if extra else {}
    right = pd.DataFrame({**data, "other": ["g"], "key": [1]})
    kwargs = {"left_on": keys, "right_on": ["other", "key"], "how": how}
    expected = left.merge(right, **kwargs)
    actual = cudf.from_pandas(left).merge(cudf.from_pandas(right), **kwargs)
    assert_eq(expected, actual)


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 matches missing MultiIndex merge keys"
)
@pytest.mark.parametrize("index_side", ["left", "right"])
@pytest.mark.parametrize("named", [False, True])
def test_outer_merge_sorts_missing_keys_together(index_side, named):
    keys = ["key", "group"]
    data = pd.DataFrame({"key": [np.nan], "group": [2]})
    index = pd.MultiIndex.from_tuples([(np.nan, 1), (0.0, 3)], names=keys)
    indexed = pd.DataFrame({"value": [1, 2]}, index=index)

    def merge(data, indexed):
        if index_side == "right":
            left, right = data, indexed
            kwargs = {"left_on": keys, "right_index": True}
        else:
            left, right = indexed, data
            kwargs = {"right_on": keys, "left_index": True}
        if named:
            kwargs = {"on": keys}
        return left.merge(right, how="outer", sort=True, **kwargs)

    expected = merge(data, indexed)
    actual = merge(
        cudf.DataFrame(data, nan_as_null=False), cudf.from_pandas(indexed)
    )
    assert_eq(expected, actual)
    # The index-only missing key stays null and the column NaN stays valid.
    values = actual["key"].to_arrow().to_pylist()
    assert values[1] is None
    assert np.isnan(values[2])


@pytest.mark.parametrize("nan_on_left", [True, False])
def test_outer_merge_sorts_missing_multiindex_levels_together(nan_on_left):
    keys = ["key", "group"]
    left = cudf.DataFrame(
        {"key": [np.nan], "group": [2]}, nan_as_null=False
    ).set_index(keys)
    right = cudf.DataFrame(
        {"key": cudf.Series([None], dtype="float64"), "group": [1]}
    ).set_index(keys)
    if not nan_on_left:
        left, right = right, left
    kwargs = {
        "left_index": True,
        "right_index": True,
        "how": "outer",
        "sort": True,
    }
    expected = left.to_pandas().merge(right.to_pandas(), **kwargs)
    actual = left.merge(right, **kwargs)
    assert_eq(expected, actual)
    if PANDAS_GE_31:
        values = actual.index.get_level_values("key").to_arrow().to_pylist()
        assert values[0] is None
        assert np.isnan(values[1])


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


@pytest.mark.parametrize(
    "dtype, expected_dtype",
    [
        ("float64", "int64"),
        ("Float64", "Int64"),
        ("float64[pyarrow]", "int64[pyarrow]"),
    ],
)
def test_outer_merge_integer_category_and_integral_float(
    dtype, expected_dtype
):
    left = cudf.DataFrame({"key": pd.Categorical([2**53 + 1])})
    right = cudf.DataFrame({"key": pd.Series([float(2**53)], dtype=dtype)})
    result = left.merge(right, on="key", how="outer", sort=True)
    assert result["key"].dtype == expected_dtype
    assert result["key"].to_arrow().to_pylist() == [2**53, 2**53 + 1]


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


@pytest.mark.parametrize("how", ["inner", "left", "right", "outer"])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    "key,suffixes", [("k", ("_x", "_y")), (7, ("_l", "")), (7, ("", "_r"))]
)
def test_suffixed_index_join_keeps_payloads(how, reverse, key, suffixes):
    left = pd.DataFrame({key: [99]}, index=pd.Index([1], name="x"))
    right = pd.DataFrame({key: [2]})
    if reverse:
        left, right = right, left
        kwargs = {"left_on": key, "right_index": True}
    else:
        kwargs = {"left_index": True, "right_on": key}
    expected = left.merge(right, how=how, suffixes=suffixes, **kwargs)
    with cudf.option_context("mode.pandas_compatible", True):
        actual = cudf.from_pandas(left).merge(
            cudf.from_pandas(right), how=how, suffixes=suffixes, **kwargs
        )
    assert_eq(actual, expected)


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


def test_sorted_datetime_key_with_missing_integer():
    left = pd.DataFrame(
        {
            "g": pd.array([None, 1], dtype="Int64"),
            "time": np.array(
                ["2024-01-01", "2024-01-02"], dtype="datetime64[s]"
            ),
        }
    )
    right = left.astype({"time": "datetime64[ns]"})
    with cudf.option_context("mode.pandas_compatible", True):
        actual = cudf.from_pandas(left).merge(
            cudf.from_pandas(right), sort=True
        )
    assert_eq(actual, left.merge(right, sort=True))


def test_outer_sort_uses_common_dtype_for_distinct_keys():
    left = pd.DataFrame({"k": np.array([np.nan], dtype="float32"), "g": [0]})
    right = pd.DataFrame(
        {"a": [1]},
        index=pd.MultiIndex.from_tuples([(1e100, 0)], names=["x", "b"]),
    )
    kwargs = {
        "how": "outer",
        "sort": True,
        "left_on": ["k", "g"],
        "right_on": ["x", "b"],
    }
    with cudf.option_context("mode.pandas_compatible", True):
        actual = cudf.from_pandas(left, nan_as_null=False).merge(
            cudf.from_pandas(right), **kwargs
        )
    assert_eq(actual, left.merge(right, **kwargs))


def test_float32_category_compares_integer_keys_without_rounding():
    integers = pd.DataFrame({"k": [2**24 + 1, 2**24], "row": [0, 1]})
    floats = pd.DataFrame(
        {"k": pd.Categorical(np.array([2**24], dtype="float32"))}
    )
    left = cudf.from_pandas(integers)
    right = cudf.from_pandas(floats)
    # pandas uses object for the mixed numeric key. cuDF keeps the exact
    # integer values in a numeric column.
    result = left.merge(right, on="k")
    assert_eq(
        result,
        integers.merge(floats, on="k"),
        check_dtype=False,
        check_exact=True,
    )
    assert result["k"].dtype == integers["k"].dtype
    assert cudf.Index(left["k"]).get_indexer(
        cudf.CategoricalIndex(right["k"])
    ).tolist() == [1]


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
