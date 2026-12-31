# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pandas as pd
import pytest

import cudf


@pytest.mark.parametrize(
    "psr",
    [
        pd.Series([None, 3, 4, None], dtype="Int64"),
        pd.Series([1, 2, 3], index=["a", "b", "c"]),
        pd.Series([np.nan, 1.5, np.nan], index=[10, 20, 30]),
        pd.Series([None, None, "x", None]),
        pd.Series([None, None], dtype="float64"),
        pd.Series([np.nan, np.nan]),
        pd.Series([], dtype="float64"),
        pd.Series(
            [None, 1, None],
            index=pd.date_range("2020-01-01", periods=3, freq="D"),
            dtype="Int64",
        ),
        pd.Series(
            [None, 1, 2],
            index=pd.MultiIndex.from_tuples([("a", 1), ("b", 2), ("c", 3)]),
        ),
        pd.Series([1, 2], index=pd.IntervalIndex.from_breaks([0, 1, 2])),
        pd.Series(
            [None, 1.0, 2.0, None],
            index=pd.IntervalIndex.from_breaks([0, 1, 2, 3, 4], closed="left"),
        ),
    ],
)
@pytest.mark.parametrize("method", ["first_valid_index", "last_valid_index"])
@pytest.mark.parametrize("nan_as_null", [True, False])
def test_series_first_last_valid_index(psr, method, nan_as_null):
    gsr = cudf.from_pandas(psr, nan_as_null=nan_as_null)
    result = getattr(gsr, method)()
    expected = getattr(psr, method)()
    assert result == expected
    assert type(result) is type(expected)


@pytest.mark.parametrize(
    "values",
    [
        [np.nan, 1.0, np.nan],
        [np.nan, np.nan],
        [1.0, np.nan],
    ],
)
@pytest.mark.parametrize("method", ["first_valid_index", "last_valid_index"])
def test_series_first_last_valid_index_categorical_nan_category(
    values, method
):
    # With nan_as_null=False, NaN becomes a category (not a null), and
    # notnull() treats it as missing; pandas returns the first/last non-NaN.
    gsr = cudf.Series(values, nan_as_null=False).astype("category")
    expected = getattr(pd.Series(values), method)()
    result = getattr(gsr, method)()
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


@pytest.mark.parametrize(
    "values, null_positions, pandas_values",
    [
        ([np.nan, 0.0, 1.0, np.nan], [1], [np.nan, None, 1.0, np.nan]),
        ([np.nan, 1.0], [1], [np.nan, None]),
    ],
)
@pytest.mark.parametrize("method", ["first_valid_index", "last_valid_index"])
def test_series_first_last_valid_index_categorical_nan_and_null(
    values, null_positions, pandas_values, method
):
    gsr = _categorical_with_nan_and_nulls(values, null_positions)
    expected = getattr(pd.Series(pandas_values), method)()
    result = getattr(gsr, method)()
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
def test_series_first_last_valid_index_missing_label(index, values, method):
    # The row is selected by its data, so its label can be missing. pandas
    # returns NaN for a missing interval or categorical label.
    psr = pd.Series(values, index=index, dtype="Int64")
    gsr = cudf.from_pandas(psr)
    result = getattr(gsr, method)()
    expected = getattr(psr, method)()
    if pd.isna(expected):
        assert isinstance(result, float) and np.isnan(result)
    else:
        assert result == expected
