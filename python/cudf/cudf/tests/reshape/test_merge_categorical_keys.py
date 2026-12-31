# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pandas as pd
import pytest

import cudf
from cudf.testing import assert_eq


@pytest.mark.parametrize("reverse", [False, True])
def test_merge_integer_and_float_categories_precision(reverse):
    integers = cudf.DataFrame(
        {"k": pd.Categorical([2**53 + 1, 2**53, None]), "i": [0, 1, 2]}
    )
    floats = cudf.DataFrame(
        {"k": pd.Categorical([float(2**53), None]), "j": [0, 1]}
    )
    left, right = (floats, integers) if reverse else (integers, floats)
    result = left.merge(right, on="k", sort=True)
    # Only the exactly representable integer and the missing key match.
    assert_eq(result[["i", "j"]], pd.DataFrame({"i": [1, 2], "j": [0, 1]}))


@pytest.mark.parametrize("keys", [["a", "b"], ["b", "a"]])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("offset", [0, 1])
def test_merge_repeated_integer_key_precision(keys, reverse, offset):
    n = 2**53
    left = cudf.DataFrame({"k": np.array([n + offset], dtype="uint64")})
    right = cudf.DataFrame(
        {"a": [n + offset], "b": pd.Categorical([float(n)])}
    )
    left_on, right_on = ["k", "k"], keys
    if reverse:
        left, right = right, left
        left_on, right_on = right_on, left_on
    result = left.merge(right, left_on=left_on, right_on=right_on)
    assert result["k"].to_arrow().to_pylist() == ([] if offset else [n])


def test_merge_categorical_interval_endpoints():
    left = pd.DataFrame({"k": pd.Categorical([pd.Interval(0, 2)])})
    right = pd.DataFrame({"k": pd.Categorical([pd.Interval(0.0, 2.0)])})
    result = cudf.from_pandas(left).merge(cudf.from_pandas(right), on="k")
    assert_eq(result, left.merge(right, on="k"))


@pytest.mark.parametrize("categorical", ["integers", "floats", "both"])
@pytest.mark.parametrize("side", ["left", "right"])
def test_merge_large_integer_interval_categories(categorical, side):
    n = 2**53
    other = (n + 1, n + 4) if side == "left" else (n - 2, n + 1)
    exact = (n, n + 4) if side == "left" else (n - 2, n)
    integers = pd.IntervalIndex.from_tuples([other, exact])
    expected = pd.Series(integers, name="k")
    floats = pd.IntervalIndex.from_tuples(
        [(float(exact[0]), float(exact[1])), (0.5, 1.5)]
    )
    if categorical in {"integers", "both"}:
        integers = pd.Categorical(integers)
    if categorical in {"floats", "both"}:
        floats = pd.Categorical(floats)
    left = cudf.DataFrame({"k": integers, "row": [0, 1]})
    right = cudf.DataFrame({"k": floats, "value": [10, 11]})
    # The other interval has a bound that would round to the same float.
    assert left.merge(right, on="k")["row"].to_arrow().to_pylist() == [1]
    result = left.merge(right, on="k", how="left").sort_values("row")
    assert result["value"].to_arrow().to_pylist() == [None, 10]
    assert_eq(result["k"].reset_index(drop=True), expected)


def test_merge_integer_category_inner_key_dtype():
    left = pd.DataFrame({"k": pd.Categorical([1, 2])})
    right = pd.DataFrame({"k": [1.0, 1.5]})
    result = cudf.from_pandas(left).merge(cudf.from_pandas(right), on="k")
    assert_eq(result, left.merge(right, on="k"))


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


def test_left_merge_sorts_integer_categories_by_value():
    left = pd.DataFrame(
        {"key": pd.Categorical([2, 1], categories=[2**53 + 1, 2, 1])}
    )
    right = pd.DataFrame({"key": [1.0, 2.0, 0.5]})
    expected = left.merge(right, on="key", how="left", sort=True)
    with cudf.option_context("mode.pandas_compatible", True):
        actual = cudf.from_pandas(left).merge(
            cudf.from_pandas(right), on="key", how="left", sort=True
        )
    assert_eq(expected, actual)
