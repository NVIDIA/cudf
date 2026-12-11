# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import warnings

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

import cudf
from cudf.core._compat import PANDAS_GE_31
from cudf.testing import assert_eq


@pytest.mark.parametrize(
    "kind,empty,key",
    [
        ("series", False, "a"),
        ("series", False, "b"),
        ("series", True, 0),
        ("dataframe", False, ("a", "x")),
        ("dataframe", False, ("b", "x")),
        ("dataframe", False, ("a", "y")),
        ("dataframe", False, ("b", "y")),
        ("dataframe", True, (0, "x")),
    ],
)
@pytest.mark.parametrize("compatible", [True, False])
def test_at_expansion_warns_like_pandas(kind, empty, key, compatible):
    if kind == "series":
        expected = (
            pd.Series([], dtype="int64")
            if empty
            else pd.Series([1], index=["a"])
        )
        expands = key not in expected.index
    else:
        expected = (
            pd.DataFrame() if empty else pd.DataFrame({"x": [1]}, index=["a"])
        )
        expands = (
            key[0] not in expected.index or key[1] not in expected.columns
        )
    actual = cudf.from_pandas(expected)
    with warnings.catch_warnings(record=True) as expected_warnings:
        warnings.simplefilter("always")
        expected.at[key] = 7
    with (
        cudf.option_context("mode.pandas_compatible", compatible),
        warnings.catch_warnings(record=True) as actual_warnings,
    ):
        warnings.simplefilter("always")
        actual.at[key] = 7
    assert [warning.category for warning in actual_warnings] == [
        warning.category for warning in expected_warnings
    ]
    assert [str(warning.message) for warning in actual_warnings] == [
        str(warning.message) for warning in expected_warnings
    ]
    assert len(actual_warnings) == int(PANDAS_GE_31 and expands)
    assert_eq(expected, actual)


@pytest.mark.parametrize("col", ["x", "new"])
def test_at_expansion_preserves_unassigned_columns(col):
    expected = pd.DataFrame({"x": [1, 2], "y": [3, 4]}, index=["a", "b"])
    expected.index.name = "rows"
    expected.columns.name = "fields"
    actual = cudf.from_pandas(expected)
    with warnings.catch_warnings(record=True) as expected_warnings:
        warnings.simplefilter("always")
        expected.at["c", col] = 7
    with warnings.catch_warnings(record=True) as actual_warnings:
        warnings.simplefilter("always")
        actual.at["c", col] = 7
    assert [str(w.message) for w in expected_warnings] == [
        str(w.message) for w in actual_warnings
    ]
    assert_eq(expected, actual)


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 introduced .at expansion warnings"
)
@pytest.mark.parametrize("kind", ["series", "dataframe"])
def test_at_expansion_warning_as_error_leaves_input_intact(kind):
    expected = pd.Series([1]) if kind == "series" else pd.DataFrame({"a": [1]})
    actual = cudf.from_pandas(expected)
    key = 1 if kind == "series" else (1, "a")
    with (
        cudf.option_context("mode.pandas_compatible", True),
        warnings.catch_warnings(),
    ):
        warnings.simplefilter("error")
        with pytest.raises(pd.errors.Pandas4Warning, match="Setting a value"):
            actual.at[key] = 2
    assert_eq(actual, expected)


@pytest.mark.parametrize("label", [float("nan"), "a"])
def test_at_expansion_resolves_column_label(label):
    expected = pd.DataFrame({label: [1]})
    actual = cudf.from_pandas(expected)
    key = np.nan if pd.isna(label) else label
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pd.errors.Pandas4Warning)
        expected.at[1, key] = 7
        actual.at[1, key] = 7
    assert_eq(expected, actual)


@pytest.mark.parametrize("key", [0, 1, (1,), (1, "a", "b")])
@pytest.mark.parametrize("value", [7, [6, 7]])
def test_dataframe_at_requires_row_and_column(key, value):
    expected = pd.DataFrame({"a": [1], "b": [2]})
    actual = cudf.from_pandas(expected)
    with pytest.raises((pd.errors.InvalidIndexError, ValueError)) as err:
        expected.at[key] = value
    with pytest.raises(type(err.value)) as actual_err:
        actual.at[key] = value
    assert str(actual_err.value) == str(err.value)
    assert_eq(expected, actual)


@pytest.mark.parametrize("indexer", ["at", "loc"])
@pytest.mark.parametrize("role", ["existing", "assigned", "unselected"])
@pytest.mark.parametrize(
    "dtype,wide",
    [
        ("int64", 2**53 + 1),
        ("int64", -(2**53 + 1)),
        ("uint64", 2**64 - 1),
    ],
)
@pytest.mark.parametrize("compatible", [False, True])
def test_wide_integers_survive_partial_expansion(
    indexer, role, dtype, wide, compatible
):
    original = wide if role != "assigned" else 1
    column = "b" if role == "unselected" else "a"
    value = np.dtype(dtype).type(wide if role == "assigned" else 7)
    expected = pd.DataFrame(
        {"a": pd.Series([original], dtype=dtype), "b": [2]}
    )
    actual = cudf.from_pandas(expected)
    key = (1, [column]) if indexer == "loc" else (1, column)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with cudf.option_context("mode.pandas_compatible", compatible):
            getattr(actual, indexer)[key] = value
        if compatible and (not PANDAS_GE_31 or role == "unselected"):
            # These cases materialize an actual floating-point column in pandas.
            getattr(expected, indexer)[key] = value
            assert_eq(expected, actual)
        else:
            assert actual["a"].dtype == np.dtype(dtype)
            assert actual["a"].to_arrow().to_pylist() == [
                original,
                None if role == "unselected" else int(value),
            ]


@pytest.mark.parametrize("row", [0, 1])
def test_at_new_column_preserves_wide_integer(row):
    original = cudf.DataFrame({"a": [1]})
    wide = np.uint64(2**64 - 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        original.at[row, "new"] = wide
    assert original["new"].dtype == np.dtype("uint64")
    assert original["new"].to_arrow().to_pylist() == [None] * row + [int(wide)]


@pytest.mark.parametrize("indexer", ["at", "loc"])
def test_wide_integer_incompatible_expansion_is_atomic(indexer):
    expected = pd.DataFrame({"a": [1], "b": [2**53 + 1]})
    actual = cudf.from_pandas(expected)
    key = (1, ["b"]) if indexer == "loc" else (1, "b")
    with pytest.raises(TypeError, match="Cannot promote wide integers"):
        getattr(actual, indexer)[key] = 0.5
    assert_eq(expected, actual)


@pytest.mark.parametrize("indexer", ["at", "loc"])
@pytest.mark.parametrize("dtype", ["int64", "Int64", "int64[pyarrow]"])
def test_inexact_interior_integer_expansion_is_atomic(indexer, dtype):
    actual = cudf.DataFrame(
        {"a": cudf.Series([2**54, 2**54 + 1, 2**54 + 4, None], dtype=dtype)}
    )
    expected = actual.copy(deep=True)
    key = (4, ["a"]) if indexer == "loc" else (4, "a")
    with pytest.raises(TypeError, match="Cannot promote wide integers"):
        getattr(actual, indexer)[key] = 0.5
    assert_eq(actual, expected)


def test_exactly_representable_wide_integer_can_promote():
    actual = cudf.DataFrame({"a": cudf.Series([2**54, None], dtype="int64")})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        actual.at[2, "a"] = 0.5
    assert actual["a"].to_arrow().to_pylist() == [2**54, None, 0.5]


@pytest.mark.parametrize("indexer", ["at", "loc"])
@pytest.mark.parametrize(
    "dtype, value", [("int64", 2**53 + 1), ("uint64", 2**64 - 1)]
)
def test_wide_arrow_scalar_expansion_stays_exact(indexer, dtype, value):
    actual = cudf.DataFrame({"a": cudf.Series([1], dtype=dtype)})
    key = (1, ["a"]) if indexer == "loc" else (1, "a")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        getattr(actual, indexer)[key] = pa.scalar(
            value, type=pa.from_numpy_dtype(dtype)
        )
    assert actual["a"].dtype == np.dtype(dtype)
    assert actual["a"].to_arrow().to_pylist() == [1, value]


@pytest.mark.parametrize("indexer", ["at", "loc"])
def test_native_partial_boolean_column_expansion(indexer):
    actual = cudf.DataFrame({"a": [1, 2]})
    with (
        cudf.option_context("mode.pandas_compatible", False),
        warnings.catch_warnings(),
    ):
        warnings.simplefilter("ignore", pd.errors.Pandas4Warning)
        getattr(actual, indexer)[0, "flag"] = True
    assert actual["flag"].dtype == np.dtype("bool")
    assert actual["flag"].to_arrow().to_pylist() == [True, None]


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 expansion warnings")
@pytest.mark.parametrize("frame", [False, True])
def test_at_expanding_incompatible_dtype_warns_in_pandas_order(frame):
    expected = pd.DataFrame({"x": [1]}) if frame else pd.Series([1])
    actual = cudf.from_pandas(expected)
    key = (1, "x") if frame else 1
    with warnings.catch_warnings(record=True) as expected_warnings:
        warnings.simplefilter("always")
        expected.at[key] = 1.5
    original = actual.copy(deep=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error", pd.errors.Pandas4Warning)
        with pytest.raises(pd.errors.Pandas4Warning, match="Setting a value"):
            actual.at[key] = 1.5
    assert_eq(original, actual)
    with warnings.catch_warnings(record=True) as actual_warnings:
        warnings.simplefilter("always")
        actual.at[key] = 1.5
    assert [str(w.message) for w in actual_warnings] == [
        str(w.message) for w in expected_warnings
    ]
    assert_eq(expected, actual)


@pytest.mark.parametrize(
    "label", [np.int64(2), np.uint8(2), True, np.bool_(True)]
)
def test_loc_range_extension_integer_and_boolean_labels(label):
    boolean = isinstance(label, (bool, np.bool_))
    source = pd.DataFrame({"v": list(range(1 if boolean else 2))})
    frame = cudf.from_pandas(source)
    if isinstance(label, bool):
        for obj in (source, frame):
            with pytest.raises(KeyError, match="single bool"):
                obj.loc[label] = [4]
    elif isinstance(label, np.bool_):
        with pytest.raises(TypeError, match="object storage"):
            frame.loc[label] = [4]
        assert_eq(source, frame)
    else:
        source.loc[label] = [4]
        frame.loc[label] = [4]
        assert isinstance(frame.index, cudf.RangeIndex)
        assert_eq(source, frame)


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 expansion warnings")
def test_at_catches_new_dtype_warning_after_reentrant_mutation(monkeypatch):
    frame = cudf.DataFrame({"x": [1.0]})

    def on_warning(message, *args, **kwargs):
        if "via .at" in str(message):
            frame["x"] = cudf.Series([1], dtype="int64")

    with warnings.catch_warnings():
        warnings.simplefilter("always")
        warnings.filterwarnings(
            "error", message="Setting an item of incompatible dtype"
        )
        monkeypatch.setattr(warnings, "showwarning", on_warning)
        with pytest.raises(
            pd.errors.Pandas4Warning, match="incompatible dtype"
        ):
            frame.at[1, "x"] = 1.5
    assert_eq(frame, pd.DataFrame({"x": [1]}))


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 expansion warnings")
def test_at_keeps_write_from_new_dtype_warning(monkeypatch):
    frame = cudf.DataFrame({"other": [0], "x": [1.0]})
    seen = []

    def on_warning(message, *args, **kwargs):
        seen.append(str(message))
        if "via .at" in str(message):
            frame["x"] = cudf.Series([1], dtype="int64")
        elif "incompatible dtype" in str(message):
            frame.at[0, "other"] = 7

    with warnings.catch_warnings():
        warnings.simplefilter("always")
        monkeypatch.setattr(warnings, "showwarning", on_warning)
        frame.at[1, "x"] = 1.5

    assert len(seen) == 2
    assert_eq(frame, pd.DataFrame({"other": [7.0, np.nan], "x": [1.0, 1.5]}))


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 expansion warnings")
@pytest.mark.parametrize("key", [(1, "x"), 1])
def test_loc_append_preserves_dtype_warning_write(monkeypatch, key):
    frame = cudf.DataFrame({"other": [0], "x": [1]})
    seen = []

    def on_warning(message, *args, **kwargs):
        if "incompatible dtype" in str(message):
            seen.append(str(message))
            frame.at[0, "other"] = 7

    with warnings.catch_warnings():
        warnings.simplefilter("always")
        monkeypatch.setattr(warnings, "showwarning", on_warning)
        frame.loc[key] = [2, 1.5] if key == 1 else 1.5

    assert len(seen) == 1
    assert frame.at[0, "other"] == 7
    assert frame.at[1, "x"] == 1.5


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 expansion warnings")
def test_series_loc_append_rechecks_row_created_by_warning(monkeypatch):
    series = cudf.Series([1])
    seen = []

    def on_warning(message, *args, **kwargs):
        seen.append(str(message))
        series.loc[1] = 2
        series.loc[0] = 7

    with warnings.catch_warnings():
        warnings.simplefilter("always")
        monkeypatch.setattr(warnings, "showwarning", on_warning)
        # The hook created an integer cell. Replacing it must now obey
        # the existing-row dtype rules and preserve both callback writes.
        with pytest.raises(TypeError, match="Invalid value"):
            series.loc[1] = 1.5

    assert len(seen) == 1
    assert_eq(series, pd.Series([7, 2]))


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 expansion warnings")
def test_at_expansion_rechecks_preflight_cast_warning(monkeypatch):
    def assign(series):
        def on_warning(message, *args, **kwargs):
            if "via .at" in str(message):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", pd.errors.Pandas4Warning)
                    series.loc["hook"] = 1.5
            else:
                raise message

        with warnings.catch_warnings():
            warnings.simplefilter("always", pd.errors.Pandas4Warning)
            monkeypatch.setattr(warnings, "showwarning", on_warning)
            series.at["new"] = 2.5
        return series

    assert_eq(
        assign(cudf.Series([1], index=["old"])),
        assign(pd.Series([1], index=["old"])),
    )
