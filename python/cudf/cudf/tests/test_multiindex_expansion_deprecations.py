# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


import cupy
import numpy as np
import pandas as pd
import pytest

import cudf
from cudf.testing import assert_eq


@pytest.mark.parametrize("key", ["a", ("a",), ["a"], [("a",)]])
def test_multiindex_existing_group(key):
    expected = pd.DataFrame(
        [[1, 3, 5], [4, 5, 6]],
        columns=pd.MultiIndex.from_tuples(
            [("a", "b"), ("a", "c"), ("d", "e")]
        ),
    )
    actual = cudf.from_pandas(expected)
    expected[key] = 2
    actual[key] = 2
    assert_eq(actual, expected)


def test_multiindex_group_aligns_columns():
    expected = pd.DataFrame(
        [[1, 2]], columns=pd.MultiIndex.from_tuples([("a", "x"), ("a", "y")])
    )
    actual = cudf.from_pandas(expected)
    rhs = pd.DataFrame({"y": [20], "x": [10]})
    expected["a"] = rhs
    actual["a"] = cudf.from_pandas(rhs)
    assert_eq(expected, actual)


@pytest.mark.parametrize("empty", [False, True])
def test_multiindex_group_with_blank_label(empty):
    expected = pd.DataFrame(
        [] if empty else [[1.0]],
        columns=pd.MultiIndex.from_tuples([("a", "")]),
        dtype="float64",
    )
    actual = cudf.from_pandas(expected)
    rhs = pd.DataFrame({"v": [9]})
    expected["a"] = rhs
    actual["a"] = cudf.from_pandas(rhs)
    assert_eq(expected, actual)


@pytest.mark.parametrize("key", ["a", ("a", "x")])
@pytest.mark.parametrize("name", ["target", None])
def test_multiindex_empty_frame_keeps_rhs_index(key, name):
    columns = pd.MultiIndex.from_tuples([("a", "x"), ("a", "y"), ("b", "z")])
    expected = pd.DataFrame(columns=columns, dtype="float64")
    expected.index.name = name
    actual = cudf.from_pandas(expected)
    data = {"x": [1, 2]}
    if key == "a":
        data["y"] = [3, 4]
    rhs = pd.DataFrame(data, index=pd.Index([200, 100], name="source"))
    expected[key] = rhs
    actual[key] = cudf.from_pandas(rhs)
    assert_eq(actual, expected)


@pytest.mark.parametrize("module", [np, cupy])
def test_multiindex_group_matrix(module):
    columns = pd.MultiIndex.from_tuples([("a", "x"), ("a", "y")])
    expected = pd.DataFrame([[1, 2], [3, 4]], columns=columns)
    actual = cudf.from_pandas(expected)
    values = np.array([[10, 20], [30, 40]])
    expected["a"] = values
    actual["a"] = module.asarray(values)
    assert_eq(actual, expected)
    with pytest.raises(ValueError, match="shape mismatch"):
        actual["a"] = module.asarray(values[:, :1])
    assert_eq(actual, expected)


def test_multiindex_group_matrix_conversion_failure():
    frame = cudf.DataFrame({("a", "x"): [1, 2], ("a", "y"): [3, 4]})
    expected = frame.copy()
    with pytest.raises(TypeError, match="mixed types"):
        frame["a"] = np.array([["a", 1], ["b", "oops"]], dtype=object)
    assert_eq(frame, expected)


@pytest.mark.parametrize("insert", [False, True])
def test_unsupported_series_does_not_resize_empty_frame(insert):
    expected = pd.DataFrame(columns=pd.MultiIndex.from_tuples([("a", "x")]))
    actual = cudf.from_pandas(expected)
    rhs = pd.Series([1], dtype="float16", index=[42])
    with pytest.raises(TypeError, match="float16"):
        if insert:
            actual.insert(1, ("b", "y"), rhs)
        else:
            actual[("a", "x")] = rhs
    assert_eq(actual, expected)


def test_empty_frame_assignment_keeps_categorical_levels():
    columns = pd.MultiIndex.from_arrays(
        [
            pd.CategoricalIndex(
                ["a", "b"], categories=["b", "a", "c"], ordered=True
            ),
            ["x", "y"],
        ],
        names=["first", "second"],
    )
    expected = pd.DataFrame(columns=columns, dtype="float64")
    actual = cudf.from_pandas(expected)
    rhs = pd.Series([1, 2], index=[4, 5])
    expected[("a", "x")] = rhs
    actual[("a", "x")] = cudf.from_pandas(rhs)
    pd.testing.assert_index_equal(actual.columns, columns, exact=True)
    assert_eq(actual, expected)


@pytest.mark.parametrize("compatible", [False, True])
@pytest.mark.parametrize("multiindex", [False, True])
def test_empty_frame_assignment_untouched_dtype(compatible, multiindex):
    keys = [("a", "x"), ("b", "y")] if multiindex else ["a", "b"]
    expected = pd.DataFrame({key: pd.Series(dtype="int16") for key in keys})
    rhs = pd.Series([1, 2], index=[4, 5])
    with cudf.option_context("mode.pandas_compatible", compatible):
        actual = cudf.from_pandas(expected)
        expected[keys[0]] = rhs
        actual[keys[0]] = cudf.from_pandas(rhs)
        assert_eq(actual.index, expected.index)
        assert_eq(actual[keys[0]], expected[keys[0]])
        if compatible:
            assert_eq(actual, expected)
        else:
            assert actual[keys[1]].dtype == np.dtype("int16")
            assert actual[keys[1]].isna().all()


def test_multiindex_empty_group_duplicate_series_index():
    columns = pd.MultiIndex.from_tuples([("a", "x"), ("a", "y")])
    expected = pd.DataFrame(columns=columns, dtype="int64")
    actual = cudf.from_pandas(expected)
    value = pd.Series([10, 20, 30], index=[1, 1, 2])
    expected["a"] = value
    actual["a"] = cudf.from_pandas(value)
    assert_eq(actual, expected)


@pytest.mark.parametrize(
    "value",
    [
        9,
        [10, 20],
        (10, "x"),
        np.array([10, 20]),
        pd.Series([10, 20]),
        [[10, 20.5], [30, 40.5]],
        np.array([[10, 20], [30, 40]]),
        pd.DataFrame([[10, 20], [30, 40]], index=[5, 4]),
    ],
)
def test_multiindex_list_expansion_with_group(value):
    expected = pd.DataFrame(
        [[1, 2], [3, 4]],
        columns=pd.MultiIndex.from_tuples([("a", "x"), ("a", "y")]),
        index=[4, 5],
    )
    actual = cudf.from_pandas(expected)
    keys = ["a", ("new", "z")]
    expected[keys] = value
    if isinstance(value, (pd.Series, pd.DataFrame)):
        value = cudf.from_pandas(value)
    actual[keys] = value
    assert_eq(actual, expected)


@pytest.mark.parametrize("value", [[10], [10, 20, 30], [[10], [20]]])
def test_multiindex_list_expansion_width(value):
    expected = pd.DataFrame({("a", "x"): [1, 2], ("a", "y"): [3, 4]})
    actual = cudf.from_pandas(expected)
    for frame in (expected, actual):
        with pytest.raises(
            ValueError, match="Columns must be same length as key"
        ):
            frame[["a", ("new", "z")]] = value
    assert_eq(actual, expected)


def test_multiindex_list_expansion_empty_first_column():
    expected = pd.DataFrame({("a", "x"): pd.Series(dtype="int64")})
    actual = cudf.from_pandas(expected)
    for frame in (expected, actual):
        frame[[("a", "x"), ("new", "z")]] = [[10, 20], [30, 40]]
    assert_eq(actual, expected)
