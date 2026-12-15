# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import warnings

import pandas as pd
import pytest

import cudf
from cudf.core._compat import PANDAS_GE_31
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
