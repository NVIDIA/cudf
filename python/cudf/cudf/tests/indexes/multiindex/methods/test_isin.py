# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from collections import UserList

import numpy as np
import pandas as pd
import pytest

import cudf
from cudf.core._compat import PANDAS_GE_31
from cudf.testing import assert_eq
from cudf.testing._utils import assert_exceptions_equal


@pytest.mark.parametrize(
    "data",
    [
        pd.MultiIndex.from_arrays(
            [[1, 2, 3], ["red", "blue", "green"]], names=("number", "color")
        ),
        pd.MultiIndex.from_arrays([[], []], names=("number", "color")),
        pd.MultiIndex.from_arrays(
            [[1, 2, 3, 10, 100], ["red", "blue", "green", "pink", "white"]],
            names=("number", "color"),
        ),
        pd.MultiIndex.from_product(
            [[0, 1], ["red", "blue", "green"]], names=("number", "color")
        ),
    ],
)
@pytest.mark.parametrize(
    "values,level,err",
    [
        ([(1, "red"), (2, "blue"), (0, "green")], None, None),
        (["red", "orange", "yellow"], "color", None),
        (["red", "white", "yellow"], "color", None),
        ([0, 1, 2, 10, 11, 15], "number", None),
        ([0, 1, 2, 10, 11, 15], None, TypeError),
        (pd.Series([0, 1, 2, 10, 11, 15]), None, TypeError),
        (pd.Index([0, 1, 2, 10, 11, 15]), None, TypeError),
        (pd.Index([0, 1, 2, 8, 11, 15]), "number", None),
        (pd.Index(["red", "white", "yellow"]), "color", None),
        ([(1, "red"), (3, "red")], None, None),
        (((1, "red"), (3, "red")), None, None),
        (
            pd.MultiIndex.from_arrays(
                [[1, 2, 3], ["red", "blue", "green"]],
                names=("number", "color"),
            ),
            None,
            None,
        ),
        (
            pd.MultiIndex.from_arrays([[], []], names=("number", "color")),
            None,
            None,
        ),
        (
            pd.MultiIndex.from_arrays(
                [
                    [1, 2, 3, 10, 100],
                    ["red", "blue", "green", "pink", "white"],
                ],
                names=("number", "color"),
            ),
            None,
            None,
        ),
    ],
)
def test_isin_multiindex(data, values, level, err):
    pmdx = data
    gmdx = cudf.from_pandas(data)

    if err is None:
        expected = pmdx.isin(values, level=level)
        if isinstance(values, pd.MultiIndex):
            values = cudf.from_pandas(values)
        got = gmdx.isin(values, level=level)

        assert_eq(got, expected)
    else:
        assert_exceptions_equal(
            lfunc=pmdx.isin,
            rfunc=gmdx.isin,
            lfunc_args_and_kwargs=([values], {"level": level}),
            rfunc_args_and_kwargs=([values], {"level": level}),
            check_exception_type=False,
        )


@pytest.mark.skipif(
    not PANDAS_GE_31,
    reason="pandas 3.1 validates every MultiIndex tuple width",
)
@pytest.mark.parametrize(
    "values",
    [
        [("foo", "one", "B"), ("bar",)],
        UserList([("foo", "one", "B"), ("bar",)]),
        np.array([("foo", "one", "B"), ("bar",)], dtype=object),
        np.array([("foo", "one", "B")], dtype=object),
        [("foo", "one")],
        [("foo", "one", "B"), ("bar", "two", "A", "x")],
    ],
)
def test_multiindex_isin_rejects_each_malformed_tuple(values):
    source = pd.MultiIndex.from_product(
        [["foo", "bar"], ["one", "two"], ["A", "B"]]
    )
    with pytest.raises(ValueError) as expected:
        source.isin(values)
    with pytest.raises(ValueError) as actual:
        cudf.from_pandas(source).isin(values)
    assert str(actual.value) == str(expected.value)


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 validates membership entries"
)
def test_isin_checks_scalar_entries_and_accepts_array_like_tuples():
    source = pd.MultiIndex.from_tuples([("a", 1), ("b", 2)])
    actual = cudf.from_pandas(source)
    for bad in (None, "ab", 1, np.array(7)):
        for axis in (source, actual):
            with pytest.raises(ValueError, match=r"a scalar .* at position 1"):
                axis.isin([("b", 2), bad])
    assert_eq(actual.isin([["a", 1]]), source.isin([["a", 1]]))

    with pytest.raises(
        ValueError, match=r"a scalar \(str\) at position 1"
    ) as exc:
        actual.isin([("b", 2), "private label"])
    assert "private label" not in str(exc.value)


def test_multiindex_isin_accepts_series_entry():
    source = pd.MultiIndex.from_tuples([(1, 2), (3, 4)])
    values = [(3, 4), pd.Series([1, 2])]
    assert_eq(cudf.from_pandas(source).isin(values), source.isin(values))


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 validates membership entries"
)
def test_isin_does_not_consume_nested_iterator():
    source = pd.MultiIndex.from_tuples([(1, 2)])

    class UnreadEntry(tuple):
        def __iter__(self):
            raise AssertionError("entry consumed before validation finished")

    for index in (source, cudf.from_pandas(source)):
        entry = iter([1, 2])
        with pytest.raises(TypeError, match="has no len"):
            index.isin(UserList([entry]))
        assert list(entry) == [1, 2]
        with pytest.raises(ValueError, match="position 1"):
            index.isin(UserList([UnreadEntry((1, 2)), (3,)]))
