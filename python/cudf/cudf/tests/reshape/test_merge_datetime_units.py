# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pandas as pd
import pytest

import cudf
from cudf.testing import assert_eq

PANDAS_MERGE_HOWS = ("left", "inner", "outer", "right")


@pytest.mark.parametrize("how", PANDAS_MERGE_HOWS)
@pytest.mark.parametrize(
    "left_unit,right_unit",
    [("s", "ns"), ("us", "ns"), ("ns", "us"), ("ms", "s")],
)
@pytest.mark.parametrize("shared_name", [False, True])
@pytest.mark.parametrize("offset", [0, 1, 2, None])
def test_merge_datetime_key_resolution(
    how, left_unit, right_unit, shared_name, offset
):
    left_key = "t" if shared_name else "left"
    right_key = "t" if shared_name else "right"
    dates = pd.date_range("2023-05-12", periods=4)
    if offset is None:
        left_dates = right_dates = [dates[0], pd.NaT]
    else:
        left_dates, right_dates = dates[:2], dates[offset : offset + 2]
    left = pd.DataFrame(
        {
            left_key: pd.array(left_dates, dtype=f"datetime64[{left_unit}]"),
            "a": [1.0, 2.0],
        }
    )
    right = pd.DataFrame(
        {
            right_key: pd.array(
                right_dates, dtype=f"datetime64[{right_unit}]"
            ),
            "b": [3.0, 4.0],
        }
    )
    kwargs = {
        "left_on": left_key,
        "right_on": right_key,
        "how": how,
        "sort": True,
    }

    assert_eq(
        cudf.from_pandas(left).merge(cudf.from_pandas(right), **kwargs),
        left.merge(right, **kwargs),
    )


@pytest.mark.parametrize("how", PANDAS_MERGE_HOWS)
@pytest.mark.parametrize("left_index", [False, True])
@pytest.mark.parametrize("offset_ns", [0, 1])
def test_merge_datetime_column_index_resolution(how, left_index, offset_ns):
    column = pd.DataFrame({"t": np.array([1], dtype="datetime64[s]")})
    index = pd.DataFrame(
        {"v": [1.0]},
        index=pd.DatetimeIndex(
            np.array([10**9 + offset_ns], dtype="datetime64[ns]")
        ),
    )
    if left_index:
        left, right = index, column
        kwargs = {"left_index": True, "right_on": "t"}
    else:
        left, right = column, index
        kwargs = {"left_on": "t", "right_index": True}

    expected = left.merge(right, how=how, **kwargs)
    with cudf.option_context("mode.pandas_compatible", True):
        actual = cudf.from_pandas(left).merge(
            cudf.from_pandas(right), how=how, **kwargs
        )
    assert_eq(actual, expected)


def test_merge_datetime_suffixed_column_index_resolution():
    left = pd.DataFrame({"t": np.array([1], dtype="datetime64[s]")})
    right = pd.DataFrame(
        {"t": [1.0]},
        index=pd.DatetimeIndex(np.array([10**9 + 1], dtype="datetime64[ns]")),
    )
    kwargs = {
        "left_on": "t",
        "right_index": True,
        "how": "outer",
        "sort": True,
    }
    expected = left.merge(right, **kwargs)
    actual = cudf.from_pandas(left).merge(cudf.from_pandas(right), **kwargs)
    assert_eq(actual, expected)


@pytest.mark.parametrize("how", PANDAS_MERGE_HOWS)
@pytest.mark.parametrize("reverse", [False, True])
def test_merge_empty_datetime_key_out_of_bounds(how, reverse):
    left = pd.DataFrame({"k": np.array(["2500-01-01"], dtype="datetime64[s]")})
    right = pd.DataFrame({"k": np.array([], dtype="datetime64[ns]"), "v": []})
    if reverse:
        left, right = right, left
    assert_eq(
        cudf.from_pandas(left).merge(cudf.from_pandas(right), on="k", how=how),
        left.merge(right, on="k", how=how),
    )


def test_sorted_datetime_key_with_missing_integer():
    left = pd.DataFrame(
        {
            "g": pd.array([None, 1], dtype="Int64"),
            "time": np.array(
                ["2024-01-01", "2024-01-02"], dtype="datetime64[s]"
            ),
        }
    )
    right = left.astype({"time": "datetime64[ns]"})
    with cudf.option_context("mode.pandas_compatible", True):
        actual = cudf.from_pandas(left).merge(
            cudf.from_pandas(right), sort=True
        )
    assert_eq(actual, left.merge(right, sort=True))
