# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pandas as xpd
import pytest

import cudf
from cudf.pandas import LOADED
from cudf.pandas.fast_slow_proxy import (
    FallbackError,
    NotImplementedFallbackError,
    as_proxy_object,
)
from cudf.testing import assert_eq

if not LOADED:
    raise ImportError("These tests must be run with cudf.pandas loaded")

pd = xpd._fsproxy_slow


@pytest.mark.parametrize("module", [xpd, cudf])
def test_unbound_rename_truthy_inplace(monkeypatch, module):
    # A callback can receive the native method after proxy conversion.
    actual = module.RangeIndex(3)
    with monkeypatch.context() as context:
        context.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
        assert module.RangeIndex.rename(actual, "changed", inplace=1) is None
    assert actual.name == "changed"


def _index(kind):
    if kind == "range":
        return pd.RangeIndex(2, name="before")
    if kind == "datetime":
        return pd.DatetimeIndex(["2020-01-01", "2020-01-02"], name="before")
    if kind == "timedelta":
        return pd.TimedeltaIndex(["0D", "1D"], name="before")
    if kind == "categorical":
        return pd.CategoricalIndex(["a", "b"], name="before")
    if kind == "interval":
        return pd.IntervalIndex.from_breaks([0, 1, 2], name="before")
    return pd.Index(["a", "b"], name="before")


@pytest.mark.parametrize(
    "kind", ["base", "range", "datetime", "timedelta", "interval"]
)
@pytest.mark.parametrize("inplace", [False, True, 1])
def test_categorical_categories_rename_updates_cpu_owner(kind, inplace):
    expected = pd.Categorical.from_codes([0, 1], categories=_index(kind))
    actual = xpd.Categorical.from_codes([0, 1], categories=_index(kind))
    expected_result = expected.categories.rename(None, inplace=inplace)
    categories = actual.categories
    renamed = categories.rename("copy")
    assert renamed.name == "copy"
    result = categories.rename(None, inplace=inplace)
    assert actual._fsproxy_wrapped.categories.name == expected.categories.name
    pd.testing.assert_series_equal(
        pd.Series(expected), pd.Series(actual._fsproxy_slow)
    )
    if inplace:
        assert result is None
    else:
        assert_eq(expected_result, result._fsproxy_slow)
        assert actual._fsproxy_wrapped.categories.name == "before"


@pytest.mark.parametrize(
    "kind",
    ["base", "range", "datetime", "timedelta", "categorical", "interval"],
)
@pytest.mark.parametrize("inplace", [False, True, 1])
def test_index_rename_preserves_gpu_owner(kind, inplace):
    expected = pd.Series([1, 2], index=_index(kind))
    actual = xpd.Series([1, 2], index=xpd.Index(_index(kind)))
    index = actual.index
    assert isinstance(index._fsproxy_wrapped, cudf.Index)
    expected_result = expected.index.rename(None, inplace=inplace)
    result = index.rename(None, inplace=inplace)
    assert isinstance(actual._fsproxy_wrapped, cudf.Series)
    assert isinstance(index._fsproxy_wrapped, cudf.Index)
    assert_eq(expected, actual._fsproxy_slow)
    if inplace:
        assert result is None
    else:
        assert_eq(expected_result, result._fsproxy_slow)
        assert index.name == "before"


def test_categories_from_named_series_can_rename_inplace():
    expected = pd.Series(["1", "2", "3"], name="unlabeled")
    actual = xpd.Series(["1", "2", "3"], name="unlabeled")
    expected_cat = (
        expected.astype("category")
        .array.as_ordered()
        .set_categories(expected, ordered=True)
    )
    actual_cat = (
        actual.astype("category")
        .array.as_ordered()
        .set_categories(actual, ordered=True)
    )
    expected_cat.categories.rename(None, inplace=True)
    actual_cat.categories.rename(None, inplace=True)
    pd.testing.assert_series_equal(
        pd.Series(expected_cat), pd.Series(actual_cat._fsproxy_slow)
    )


def test_index_rename_requires_keyword_inplace(monkeypatch):
    monkeypatch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "0")
    for module in (pd, xpd):
        index = module.Index([1, "a"], name="before")
        with monkeypatch.context() as context:
            context.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
            with pytest.raises(TypeError, match="positional"):
                index.rename("after", True)
        assert index.name == "before"


def test_strict_rename_preserves_shared_owner(monkeypatch):
    cat = xpd.Categorical.from_codes([0, 1], categories=_index("base"))
    index = cat.categories
    monkeypatch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
    assert index.rename("copy").name == "copy"
    with pytest.raises(NotImplementedFallbackError, match="rename"):
        index.rename("after", inplace=True)
    assert cat._fsproxy_wrapped.categories.name == "before"


def test_columns_rename_respects_transfer_block(monkeypatch):
    columns = xpd.DataFrame({"a": [1]}).columns
    monkeypatch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
    with pytest.raises(
        FallbackError, match="Slow-to-fast transfer is blocked"
    ):
        columns.rename("copy")
    monkeypatch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "0")
    renamed = columns.rename("copy")
    assert isinstance(renamed._fsproxy_wrapped, pd.Index)
    assert renamed.name == "copy"
    assert columns.name is None


@pytest.mark.parametrize("level", [None, "a"])
def test_multiindex_rename_preserves_cpu_owner(level, monkeypatch):
    owner = pd.DataFrame(
        {"v": [1, 2]},
        index=pd.MultiIndex.from_tuples(
            [("x", 0), ("y", 1)], names=["a", "b"]
        ),
    )
    index = as_proxy_object(owner.index)
    kwargs = (
        {"names": ["c", "d"]}
        if level is None
        else {"names": "c", "level": level}
    )
    expected = owner.index.rename(**kwargs)
    result = index.rename(**kwargs)
    assert index._fsproxy_wrapped is owner.index
    pd.testing.assert_index_equal(expected, result._fsproxy_slow)
    with monkeypatch.context() as context:
        context.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
        with pytest.raises(NotImplementedFallbackError):
            index.rename(**kwargs, inplace=True)
    assert index._fsproxy_wrapped is owner.index
    assert owner.index.names == ["a", "b"]
    assert index.rename(**kwargs, inplace=True) is None
    pd.testing.assert_index_equal(expected, owner.index)
