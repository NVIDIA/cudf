# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION.
# SPDX-License-Identifier: Apache-2.0

import pandas as pd
import pytest

import cudf
from cudf.testing import assert_eq


@pytest.mark.parametrize("axis", [None, 0, "index", "rows", 1, "columns"])
def test_dataframe_add_prefix(axis):
    cdf = cudf.DataFrame({"A": [1, 2, 3, 4], "B": [3, 4, 5, 6]})
    pdf = cdf.to_pandas()

    got = cdf.add_prefix("item_", axis=axis)
    expected = pdf.add_prefix("item_", axis=axis)

    assert_eq(got, expected, check_index_type=axis not in (0, "index", "rows"))


@pytest.mark.parametrize("axis", [None, 0, "index", "rows", 1, "columns"])
def test_dataframe_add_suffix(axis):
    cdf = cudf.DataFrame({"A": [1, 2, 3, 4], "B": [3, 4, 5, 6]})
    pdf = cdf.to_pandas()

    got = cdf.add_suffix("_item", axis=axis)
    expected = pdf.add_suffix("_item", axis=axis)

    assert_eq(got, expected, check_index_type=axis not in (0, "index", "rows"))


@pytest.mark.parametrize(
    ("method", "affix"),
    [("add_prefix", "item_"), ("add_suffix", "_item")],
)
@pytest.mark.parametrize("names", [["number", "letter"], [1, "letter"]])
def test_dataframe_add_prefix_suffix_multiindex(method, affix, names):
    cdf = cudf.DataFrame(
        {"A": [1, 2, 3]},
        index=cudf.MultiIndex.from_arrays(
            [[1, 1, 2], ["a", "b", "c"]],
            names=names,
        ),
    )
    pdf = cdf.to_pandas()

    got = getattr(cdf, method)(affix, axis="index")
    # Pandas can choose the wrong level when a level name is an integer.
    # Construct the intended labels by position instead.
    expected = pdf.copy()
    expected.index = pd.MultiIndex.from_tuples(
        [
            tuple(
                f"{affix}{value}"
                if method == "add_prefix"
                else f"{value}{affix}"
                for value in label
            )
            for label in pdf.index
        ],
        names=pdf.index.names,
    )
    assert_eq(got, expected, check_index_type=False)


@pytest.mark.parametrize(
    ("method", "affix"),
    [("add_prefix", "item_"), ("add_suffix", "_item")],
)
@pytest.mark.parametrize(
    "columns",
    [
        pd.Index([1, 2], name="number"),
        pd.MultiIndex.from_tuples(
            [("a", 1), ("b", 2)], names=["category", "number"]
        ),
        pd.MultiIndex.from_tuples(
            [("a", 1), ("b", 2)], names=[1, "number"]
        ),
    ],
    ids=["integer", "multiindex", "integer-level-name"],
)
def test_dataframe_add_prefix_suffix_column_labels(method, affix, columns):
    cdf = cudf.DataFrame([[1, 2], [3, 4]])
    cdf.columns = columns
    pdf = cdf.to_pandas()

    got = getattr(cdf, method)(affix, axis="columns")
    if columns.names[0] == 1:
        expected = pdf.copy()
        expected.columns = pd.MultiIndex.from_tuples(
            [
                tuple(
                    f"{affix}{value}"
                    if method == "add_prefix"
                    else f"{value}{affix}"
                    for value in label
                )
                for label in columns
            ],
            names=columns.names,
        )
    else:
        expected = getattr(pdf, method)(affix, axis="columns")
    assert_eq(got, expected)


@pytest.mark.parametrize(
    ("method", "affix"),
    [("add_prefix", "item_"), ("add_suffix", "_item")],
)
@pytest.mark.parametrize(
    "index",
    [
        pd.Index(["a", None], dtype=object, name="label"),
        pd.date_range(
            "2024-01-01", periods=2, tz="America/New_York", name="timestamp"
        ),
    ],
    ids=["missing-label", "timezone-aware"],
)
@pytest.mark.parametrize("kind", ["dataframe", "series"])
def test_add_prefix_suffix_index_format(method, affix, index, kind):
    if kind == "dataframe":
        obj = cudf.from_pandas(pd.DataFrame({"A": [1, 2]}, index=index))
    else:
        obj = cudf.from_pandas(
            pd.Series([1, 2], index=index, name="values")
        )
    expected = getattr(obj.to_pandas(), method)(affix, axis="rows")
    got = getattr(obj, method)(affix, axis="rows")

    assert_eq(got, expected, check_index_type=False)

