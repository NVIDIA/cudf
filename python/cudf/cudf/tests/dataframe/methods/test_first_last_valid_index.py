# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pandas as pd
import pytest

import cudf


@pytest.mark.parametrize(
    "pdf",
    [
        pd.DataFrame(
            {"a": [None, None, 2, None], "b": [None, 3, None, None]},
            dtype="Int64",
        ),
        pd.DataFrame(
            {"a": [np.nan, 1.0, np.nan], "b": ["x", None, None]},
            index=["p", "q", "r"],
        ),
        pd.DataFrame({"a": [None, None], "b": [None, None]}, dtype="float64"),
        pd.DataFrame(
            {"a": [None, None, 2], "b": [1, 2, 3]},
            dtype="Int64",
            index=["x", "y", "z"],
        ),
        pd.DataFrame(
            {"a": [None, None, None], "b": [None, 2, None]}, dtype="Int64"
        ),
        pd.DataFrame({"a": [np.nan, np.nan], "b": [None, None]}),
        pd.DataFrame({"a": [], "b": []}, dtype="float64"),
        pd.DataFrame(index=range(3)),
        pd.DataFrame(
            {"a": [None, 1, None]},
            index=pd.date_range("2020-01-01", periods=3, freq="D"),
        ),
        pd.DataFrame(
            {"a": [None, 1, None], "b": [None, None, 2]},
            index=pd.MultiIndex.from_tuples([("a", 1), ("b", 2), ("c", 3)]),
        ),
        pd.DataFrame(
            {"a": [None, None]},
            index=pd.MultiIndex.from_tuples([("a", 1), ("b", 2)]),
        ),
        pd.DataFrame({"a": []}, index=pd.MultiIndex.from_arrays([[], []])),
        pd.DataFrame(
            {"a": [None, 1, None], "b": [None, None, 2]},
            dtype="Int64",
            index=pd.IntervalIndex.from_breaks([0, 1, 2, 3]),
        ),
        pd.DataFrame(
            {"a": [1, 2]}, index=pd.IntervalIndex.from_breaks([0, 1, 2])
        ),
    ],
)
@pytest.mark.parametrize("method", ["first_valid_index", "last_valid_index"])
@pytest.mark.parametrize("nan_as_null", [True, False])
def test_dataframe_first_last_valid_index(pdf, method, nan_as_null):
    gdf = cudf.from_pandas(pdf, nan_as_null=nan_as_null)
    result = getattr(gdf, method)()
    expected = getattr(pdf, method)()
    assert result == expected
    assert type(result) is type(expected)


@pytest.mark.parametrize("method", ["first_valid_index", "last_valid_index"])
def test_dataframe_first_last_valid_index_categorical_nan_category(method):
    # NaN category with no nulls must not take the "no nulls" shortcut.
    gdf = cudf.DataFrame(
        {
            "a": cudf.Series([np.nan, 1.0, np.nan], nan_as_null=False).astype(
                "category"
            )
        }
    )
    expected = getattr(pd.DataFrame({"a": [np.nan, 1.0, np.nan]}), method)()
    result = getattr(gdf, method)()
    assert result == expected
    assert type(result) is type(expected)


def _categorical_with_nan_and_nulls(values, null_positions):
    # Build the categorical before inserting nulls: astype("category") on
    # data that already holds a null drops NaN from the categories too.
    gsr = cudf.Series(values, nan_as_null=False).astype("category")
    gsr[null_positions] = None
    # The fixture must keep the NaN category and carry nulls, so that the
    # notnull() mask itself contains nulls.
    assert gsr._column.notnull().has_nulls()
    return gsr


@pytest.mark.parametrize("method", ["first_valid_index", "last_valid_index"])
def test_dataframe_first_last_valid_index_categorical_nan_and_null(method):
    # A null in the categorical column must not hide a row that is valid
    # through another column.
    gdf = cudf.DataFrame(
        {
            "a": _categorical_with_nan_and_nulls([np.nan, 0.0, np.nan], [1]),
            "b": cudf.Series([None, 5, None], dtype="int64"),
        }
    )
    pdf = pd.DataFrame(
        {"a": [np.nan, None, np.nan], "b": pd.array([None, 5, None], "Int64")}
    )
    expected = getattr(pdf, method)()
    result = getattr(gdf, method)()
    assert result == expected
    assert type(result) is type(expected)


@pytest.mark.parametrize(
    "index",
    [
        pd.IntervalIndex([np.nan, pd.Interval(0.0, 1.0), np.nan]),
        pd.CategoricalIndex([None, 7, None]),
    ],
)
@pytest.mark.parametrize("values", [[1, 2, 3], [1, None, 3], [None, 2, None]])
@pytest.mark.parametrize("method", ["first_valid_index", "last_valid_index"])
def test_dataframe_first_last_valid_index_missing_label(index, values, method):
    # The row is selected by its data, so its label can be missing. pandas
    # returns NaN for a missing interval or categorical label.
    pdf = pd.DataFrame({"a": values}, index=index, dtype="Int64")
    gdf = cudf.from_pandas(pdf)
    result = getattr(gdf, method)()
    expected = getattr(pdf, method)()
    if pd.isna(expected):
        assert isinstance(result, float) and np.isnan(result)
    else:
        assert result == expected
