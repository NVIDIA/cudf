# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


import numpy as np
import pandas as pd
import pytest

import cudf
from cudf.core._compat import PANDAS_GE_31


def test_categorical_index_with_nan_repr():
    cat_index = cudf.Index(
        cudf.Series(
            [1, 2, np.nan, 10, np.nan, None], nan_as_null=False
        ).astype("category")
    )

    expected_repr = (
        "CategoricalIndex([1.0, 2.0, <NA>, 10.0, <NA>, <NA>],\n"
        "                 categories=[1.0, 2.0, 10.0], ordered=False,\n"
        "                 dtype='category')"
        if PANDAS_GE_31
        else "CategoricalIndex([1.0, 2.0, <NA>, 10.0, <NA>, <NA>], "
        "categories=[1.0, 2.0, 10.0], ordered=False, dtype='category')"
    )

    assert repr(cat_index) == expected_repr

    sliced_expected_repr = (
        "CategoricalIndex([<NA>, 10.0, <NA>, <NA>], categories=[1.0, 2.0, 10.0],\n"
        "                 ordered=False, dtype='category')"
        if PANDAS_GE_31
        else "CategoricalIndex([<NA>, 10.0, <NA>, <NA>], "
        "categories=[1.0, 2.0, 10.0], ordered=False, dtype='category')"
    )

    assert repr(cat_index[2:]) == sliced_expected_repr


def test_unique_categories_repr():
    pi = pd.CategoricalIndex(range(10_000))
    gi = cudf.CategoricalIndex(range(10_000))
    expected_repr = repr(pi)
    actual_repr = repr(gi)
    assert expected_repr == actual_repr


@pytest.mark.parametrize("ordered", [True, False])
def test_categorical_index_ordered(ordered):
    pi = pd.CategoricalIndex(range(10), ordered=ordered)
    gi = cudf.CategoricalIndex(range(10), ordered=ordered)

    assert repr(pi) == repr(gi)


def test_categorical_repr_preserves_nan_in_labels_and_name():
    index = cudf.CategoricalIndex(["banana", "nan", None], name="banana")
    text = repr(index)
    assert "name='banana'" in text
    assert "'banana', 'nan', <NA>" in text
    assert "categories=['banana', 'nan']" in text


def test_categorical_repr_preserves_quoted_nan():
    source = pd.CategoricalIndex(["x', nan, 'y", "categories=", None])
    expected = repr(source).replace(", nan]", ", <NA>]", 1)
    assert repr(cudf.from_pandas(source)) == expected


@pytest.mark.parametrize("closed", ["left", "right"])
@pytest.mark.parametrize("name", ["nan", "nan'("])
def test_interval_categories_with_null_repr(closed, name):
    source = pd.CategoricalIndex(
        [pd.Interval(0, 1, closed=closed), None], name=name
    )
    result = repr(cudf.from_pandas(source))
    assert str(source.categories[0]) in result
    assert "<NA>" in result
    expected_name = f"'{name}'" if PANDAS_GE_31 else repr(name)
    assert f"name={expected_name}" in result


@pytest.mark.parametrize(
    "name", [float("nan"), "nan", ("label", float("nan"))]
)
def test_categorical_repr_nan_name(name):
    index = cudf.CategoricalIndex(["categories=", "nan", None], name=name)
    text = repr(index)
    assert "'categories=', 'nan', <NA>" in text
    assert f"name={name!r}" in text


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 categorical repr layout"
)
@pytest.mark.parametrize(
    "values", [["a", "bb", "ccc"], ["あ", "いい", "ううう"]]
)
@pytest.mark.parametrize("name", [None, "letters"])
def test_truncated_categorical_index_repr(values, name):
    expected = pd.CategoricalIndex(values * 100, name=name)
    assert repr(cudf.from_pandas(expected)) == repr(expected)
