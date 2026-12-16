# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import warnings

import numpy as np
import pandas as pd
import pytest

import cudf
from cudf.core._compat import PANDAS_GE_31
from cudf.errors import MixedTypeError
from cudf.testing import assert_eq


@pytest.mark.parametrize("frame", [False, True])
@pytest.mark.parametrize("row", ["a", "b"])
@pytest.mark.parametrize("compatible", [True, False])
def test_at_expansion_warns_like_pandas(frame, row, compatible):
    expected = pd.Series([1.0], index=["a"])
    if frame:
        expected = expected.to_frame("x")
    actual = cudf.from_pandas(expected)
    key = (row, "x") if frame else row

    def expand(obj):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            obj.at[key] = 7
        return [(w.category, str(w.message)) for w in caught]

    with cudf.option_context("mode.pandas_compatible", compatible):
        assert expand(actual) == expand(expected)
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


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 warns on .at expansion"
)
@pytest.mark.parametrize("frame", [False, True])
def test_at_expansion_preserves_write_from_warning_hook(monkeypatch, frame):
    obj = cudf.DataFrame({"v": [1]}) if frame else cudf.Series([1])

    def update(*args, **kwargs):
        if frame:
            obj.iloc[0, 0] = 9
        else:
            obj.iloc[0] = 9

    with warnings.catch_warnings():
        warnings.simplefilter("always")
        monkeypatch.setattr(warnings, "showwarning", update)
        obj.at[(1, "v") if frame else 1] = 2
    series = obj["v"] if frame else obj
    assert series.to_arrow().to_pylist() == [9, 2]


@pytest.mark.parametrize(
    "index,key",
    [
        (pd.to_timedelta([1], unit="D"), pd.Timedelta(days=1)),
        (pd.Index([0], dtype="uint8"), -1),
        (pd.Index([255], dtype="uint8"), -1),
        (pd.Index([255], dtype="uint8"), (-1,)),
        (pd.RangeIndex(1), slice(None)),
        (None, (slice(None), "a")),
        (None, (slice(None), "b")),
    ],
)
def test_at_expansion_lookup(index, key):
    expected = (
        pd.DataFrame({"a": [1, 2]})
        if index is None
        else pd.Series([1], index=index)
    )
    actual = cudf.from_pandas(expected)

    def assign(obj):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            obj.at[key] = 9
        return [(w.category, str(w.message)) for w in caught]

    assert assign(expected) == assign(actual)
    assert_eq(expected, actual)


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 expansion warnings")
def test_at_expansion_warns_before_validation():
    obj = cudf.Series([1], index=["a"])
    with warnings.catch_warnings():
        warnings.simplefilter("error", pd.errors.Pandas4Warning)
        with pytest.raises(pd.errors.Pandas4Warning, match="Setting a value"):
            obj.at["b"] = [2, 3]
    assert_eq(obj, pd.Series([1], index=["a"]))


@pytest.mark.parametrize("indexer", ["at", "loc"])
@pytest.mark.parametrize("frame", [False, True])
def test_narrow_index_exact_labels(indexer, frame):
    expected = pd.Series([1.0], index=pd.Index([0], dtype="int8"))
    if frame:
        expected = expected.to_frame("x")
        expected["y"] = 2.0
    actual = cudf.from_pandas(expected)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pd.errors.Pandas4Warning)
        for key in (2**53 + 1, 2**53 + 3, 2**53 + 4):
            for obj in (expected, actual):
                getattr(obj, indexer)[(key, "x") if frame else key] = 9
    assert_eq(expected, actual)


@pytest.mark.parametrize("indexer", ["at", "loc"])
@pytest.mark.parametrize(
    "key",
    [np.int64(128), np.int32(128), np.int16(512), 512, np.int64(-129), -512],
)
def test_narrow_index_integer_label_dtype(indexer, key):
    expected = pd.Series([1], index=pd.Index([-1], dtype="int8"))
    actual = cudf.from_pandas(expected)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pd.errors.Pandas4Warning)
        for obj in (expected, actual):
            getattr(obj, indexer)[key] = 9
    assert actual.index.dtype == expected.index.dtype
    assert_eq(actual, expected)


@pytest.mark.parametrize("indexer", ["at", "loc"])
def test_row_append_unselected_column(indexer):
    expected = pd.DataFrame(
        {"a": [1.0], "b": [2]}, index=pd.Index([255], dtype="uint8")
    )
    actual = cudf.from_pandas(expected)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pd.errors.Pandas4Warning)
        for obj in (expected, actual):
            getattr(obj, indexer)[-1, "a"] = 9
    assert_eq(expected, actual)


@pytest.mark.parametrize("indexer", ["at", "loc"])
def test_rangeindex_update_outside_default_width(indexer):
    with cudf.option_context("default_integer_bitwidth", 32):
        obj = cudf.Series(
            [1, 2], index=cudf.RangeIndex(2**31, 2**31 + 2), dtype="int64"
        )
        getattr(obj, indexer)[2**31] = 9
    assert_eq(pd.Series([9, 2], index=pd.RangeIndex(2**31, 2**31 + 2)), obj)


def test_at_append_to_empty_range():
    expected = pd.Series([], dtype="int64")
    actual = cudf.from_pandas(expected)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pd.errors.Pandas4Warning)
        expected.at[4] = 9
        actual.at[4] = 9
    assert_eq(expected, actual)


def test_at_existing_label_single_lookup(monkeypatch):
    obj = cudf.Series([1, 2], index=[4, 5])
    original = type(obj.loc)._loc_to_iloc
    calls = []

    def lookup(self, key):
        calls.append(key)
        return original(self, key)

    monkeypatch.setattr(type(obj.loc), "_loc_to_iloc", lookup)
    obj.at[4] = 7
    assert calls == [4]
    assert obj.to_arrow().to_pylist() == [7, 2]


@pytest.mark.parametrize("key", [((0, 1),), (0, 1), ()])
def test_at_tuple_on_flat_series_is_not_a_row_list(key):
    expected = pd.Series([1, 2], index=[0, 1])
    actual = cudf.from_pandas(expected)

    def assign(series):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with pytest.raises((pd.errors.IndexingError, ValueError)) as exc:
                series.at[key] = 9
        return (
            type(exc.value),
            str(exc.value),
            [(w.category, str(w.message)) for w in caught],
        )

    assert assign(actual) == assign(expected)
    assert_eq(actual, expected)


@pytest.mark.parametrize("key", [((0, 1),), (0, 1)])
def test_at_tuple_selects_one_multiindex_label(key):
    index = pd.MultiIndex.from_tuples([(0, 1), (1, 0)])
    expected = pd.Series([1, 2], index=index)
    actual = cudf.from_pandas(expected)
    expected.at[key] = 9
    actual.at[key] = 9
    assert_eq(actual, expected)


@pytest.mark.parametrize("indexer", ["at", "loc"])
@pytest.mark.parametrize("start, key", [(0, 2**63 + 1), (-1, 2**63)])
@pytest.mark.parametrize("compatible", [True, False])
def test_narrow_index_unsigned_label(indexer, start, key, compatible):
    obj = cudf.Series([1], index=cudf.Index([start], dtype="int8"))
    with (
        cudf.option_context("mode.pandas_compatible", compatible),
        warnings.catch_warnings(),
    ):
        warnings.simplefilter("ignore", pd.errors.Pandas4Warning)
        getattr(obj, indexer)[np.uint64(key)] = 9
    assert obj.index.to_arrow().to_pylist() == [start, key]
    assert obj.to_arrow().to_pylist() == [1, 9]


@pytest.mark.parametrize("compatible", [True, False])
def test_narrow_index_rejects_inexact_unsigned_label(compatible):
    expected = pd.Series([1], index=pd.Index([-1], dtype="int8"))
    obj = cudf.from_pandas(expected)
    with (
        cudf.option_context("mode.pandas_compatible", compatible),
        pytest.raises(MixedTypeError, match="negative and unsigned"),
    ):
        obj.loc[np.uint64(2**63 + 1)] = 9
    assert_eq(obj, expected)
