# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import warnings

import cupy
import numpy as np
import pandas as pd
import pytest

import cudf
from cudf.core._compat import PANDAS_GE_31
from cudf.testing import assert_eq


@pytest.mark.parametrize(
    "operation,key",
    [
        ("setitem", "new"),
        ("insert", "new"),
        ("assign", "new"),
        ("setitem", ("new", "")),
        ("insert", ("new", "")),
        ("frame", "new"),
        ("frame", ("new",)),
        ("list", "new"),
        ("list", ("new",)),
        ("scalar-list", "new"),
        ("scalar-list", ("new",)),
        ("setitem", ("new",)),
        ("insert", ("new",)),
    ],
)
@pytest.mark.parametrize("empty", [False, True])
def test_multiindex_column_expansion_warning(operation, key, empty):
    if empty:
        columns = pd.MultiIndex.from_arrays(
            [[], []], names=["first", "second"]
        )
        expected = pd.DataFrame(columns=columns)
    else:
        expected = pd.DataFrame(
            [[1], [2]], columns=pd.MultiIndex.from_tuples([("a", "x")])
        )
    actual = cudf.from_pandas(expected)

    def expand(frame):
        if operation == "assign":
            return frame.assign(new=[2, 3])
        if operation in {"frame", "list"}:
            rhs = pd.DataFrame({"v": [2, 3]})
            frame[[key] if operation == "list" else key] = (
                rhs
                if isinstance(frame, pd.DataFrame)
                else cudf.from_pandas(rhs)
            )
        elif operation == "scalar-list":
            frame[[key]] = 9
        elif operation == "insert":
            frame.insert(len(frame.columns), key, [2, 3])
        else:
            frame[key] = [2, 3]
        return frame

    if isinstance(key, tuple) and len(key) == 1:
        with pytest.raises(
            ValueError, match="length equal to number of levels"
        ):
            expand(expected)
        with pytest.raises(
            ValueError, match="length equal to number of levels"
        ):
            expand(actual)
        return

    with warnings.catch_warnings(record=True) as expected_warnings:
        warnings.simplefilter("always")
        expected = expand(expected)
    with warnings.catch_warnings(record=True) as actual_warnings:
        warnings.simplefilter("always")
        actual = expand(actual)
    assert [warning.category for warning in actual_warnings] == [
        warning.category for warning in expected_warnings
    ]
    assert [str(warning.message) for warning in actual_warnings] == [
        str(warning.message) for warning in expected_warnings
    ]
    assert len(actual_warnings) == int(PANDAS_GE_31 and isinstance(key, str))
    assert_eq(actual, expected)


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


def test_multiindex_group_matches_labels():
    columns = pd.MultiIndex.from_arrays(
        [pd.array(["a", pd.NA], dtype="string"), ["x", "y"]]
    )
    expected = pd.DataFrame([[1, 2]], columns=columns)
    actual = cudf.from_pandas(expected)
    with pytest.raises(ValueError, match="length equal to number of levels"):
        actual[(slice(None),)] = 9
    assert_eq(expected, actual)
    expected["a"] = 9
    actual["a"] = 9
    assert_eq(expected, actual)


@pytest.mark.parametrize("key", ["a", ("a", pd.NaT)])
def test_multiindex_duplicate_before_resize(key):
    columns = pd.MultiIndex.from_tuples(
        [("a", pd.NaT), ("b", pd.Timestamp("2024-01-01"))]
    )
    expected = pd.DataFrame(columns=columns)
    actual = cudf.from_pandas(expected)
    with pytest.raises(ValueError, match="already exists"):
        actual.insert(2, key, [1])
    assert_eq(expected, actual)


@pytest.mark.parametrize("compatible", [False, True])
def test_multiindex_internal_insert_no_warning(compatible):
    expected = pd.DataFrame(
        [[1, 2]],
        columns=pd.MultiIndex.from_tuples(
            [("a", pd.NaT), ("b", pd.Timestamp("2024-01-01"))]
        ),
        index=pd.Index([42], name="a"),
    )
    actual = cudf.from_pandas(expected)
    with (
        cudf.option_context("mode.pandas_compatible", compatible),
        warnings.catch_warnings(),
    ):
        warnings.simplefilter("error", pd.errors.Pandas4Warning)
        table = actual.to_arrow()
    assert table.num_columns == 3
    assert table.column(2).to_pylist() == [42]
    assert table.num_rows == 1


@pytest.mark.parametrize("compatible", [True, False])
def test_multiindex_assign_reuses_column_groups(monkeypatch, compatible):
    original = pd.DataFrame(
        [[1]], columns=pd.MultiIndex.from_tuples([("a", "b")])
    )
    frame = cudf.from_pandas(original)

    def fail(*args, **kwargs):
        pytest.fail("materialized a pandas MultiIndex")

    with (
        monkeypatch.context() as m,
        warnings.catch_warnings(),
        cudf.option_context("mode.pandas_compatible", compatible),
    ):
        warnings.simplefilter("ignore", pd.errors.Pandas4Warning)
        m.setattr(pd.MultiIndex, "from_tuples", fail)
        result = frame.assign(one=1, two=2, three=3)
        groups = frame._data._grouped_data
        frame["one"] = 1
        frame["two"] = 2
        assert frame._data._grouped_data is groups
        assert "one" in groups and "two" in groups
    assert result.shape == (1, 4)


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 expansion warnings")
def test_multiindex_warning_as_error_preserves_empty_frame():
    expected = pd.DataFrame(columns=pd.MultiIndex.from_tuples([("a", "b")]))
    frame = cudf.from_pandas(expected)
    with warnings.catch_warnings(), pytest.raises(pd.errors.Pandas4Warning):
        warnings.simplefilter("error", pd.errors.Pandas4Warning)
        frame["new"] = [2, 3]
    assert_eq(frame, expected)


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
def test_unsupported_series_precedes_expansion_warning(insert):
    frame = cudf.DataFrame({("a", "x"): [1, 2]})
    expected = frame.copy()
    rhs = pd.Series([1, 2], dtype="float16")
    with warnings.catch_warnings(), pytest.raises(TypeError, match="float16"):
        warnings.simplefilter("error")
        if insert:
            frame.insert(1, "b", rhs)
        else:
            frame["b"] = rhs
    assert_eq(frame, expected)


def test_multiindex_explicit_empty_temporal_label():
    columns = pd.MultiIndex.from_tuples(
        [("a", pd.Timestamp("2024-01-01")), ("b", pd.NaT)]
    )
    actual = cudf.from_pandas(pd.DataFrame([[1, 3]], columns=columns))
    # Native cuDF keeps explicit tuple components. Only a generated
    # placeholder should become NaT for a temporal level.
    actual.insert(1, ("b", ""), [2])
    assert actual.columns[1] == ("b", "")
    assert actual[("b", "")].iloc[0] == 2
    assert actual[("b", pd.NaT)].iloc[0] == 3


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


@pytest.mark.parametrize("empty", [True, False])
def test_insert_rejects_existing_multiindex_group(empty):
    expected = pd.DataFrame(
        [] if empty else [[1]],
        columns=pd.MultiIndex.from_tuples([("a", "x")]),
        dtype="int64",
    )
    actual = cudf.from_pandas(expected)
    for frame in (expected, actual):
        with pytest.raises(ValueError, match="already exists"):
            frame.insert(0, "a", [2])
    assert_eq(actual, expected)


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 expansion warnings")
def test_assign_warning_precedes_callback():
    expected = pd.DataFrame(
        [[1]], columns=pd.MultiIndex.from_tuples([("a", "x")])
    )
    for frame in (expected, cudf.from_pandas(expected)):
        with (
            warnings.catch_warnings(),
            pytest.raises(pd.errors.Pandas4Warning),
        ):
            warnings.simplefilter("error", pd.errors.Pandas4Warning)
            frame.assign(new=lambda _: pytest.fail("callback ran"))


@pytest.mark.parametrize("prefix", ["a", "__count"])
@pytest.mark.parametrize("sort", [False, True])
def test_multiindex_value_counts_internal_keys(sort, prefix):
    columns = pd.MultiIndex.from_tuples(
        [(prefix, ""), ("__pos", "y"), ("__seq", "")]
    )
    expected = pd.DataFrame([[1, 2, 3], [4, 5, 6], [1, 2, 3]], columns=columns)
    actual = cudf.from_pandas(expected)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert_eq(
            actual.value_counts(sort=sort), expected.value_counts(sort=sort)
        )


@pytest.mark.parametrize(
    "value", [9, [3, 4], [[3, 4]], pd.DataFrame([[3, 4]])]
)
def test_multiindex_list_expansion_checks_keys_before_writing(value):
    expected = pd.DataFrame(
        [[1, 2]], columns=pd.MultiIndex.from_tuples([("a", "x"), ("a", "y")])
    )
    actual = cudf.from_pandas(expected)
    if isinstance(value, pd.DataFrame):
        value = cudf.from_pandas(value)
    keys = pd.Index([("a", "x"), ("new",)], tupleize_cols=False)
    with pytest.raises(ValueError, match="length equal to number of levels"):
        actual[keys] = value
    assert_eq(actual, expected)
    if PANDAS_GE_31:
        with (
            warnings.catch_warnings(),
            pytest.raises(pd.errors.Pandas4Warning),
        ):
            warnings.simplefilter("error", pd.errors.Pandas4Warning)
            actual[[("a", "x"), "new"]] = value
        assert_eq(actual, expected)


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
