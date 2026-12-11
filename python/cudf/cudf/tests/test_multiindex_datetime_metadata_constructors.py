# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pandas as pd
import pytest

import cudf
from cudf.testing import assert_eq


@pytest.mark.parametrize("dtype", [">i4", ">i8", ">f8"])
def test_native_non_native_byteorder_input_values(dtype):
    values = np.array([0, 256], dtype=dtype)
    with cudf.option_context("mode.pandas_compatible", False):
        actual = cudf.Series(values)
    assert_eq(actual, pd.Series(values.astype(values.dtype.newbyteorder("="))))


@pytest.mark.parametrize("columns", [["ok"], ["missing", "ok"], []])
def test_pandas_frame_constructor_projects_before_column_conversion(columns):
    source = pd.DataFrame(
        {"be": np.array([1, 256], dtype=">i4"), "ok": [2, 3]}
    )
    with cudf.option_context("mode.pandas_compatible", True):
        actual = cudf.DataFrame(source, columns=columns)
    assert_eq(actual, pd.DataFrame(source, columns=columns))


@pytest.mark.parametrize("compatible", [False, True])
def test_series_dict_dtype_attribute_is_unrelated_to_storage(compatible):
    class Records(dict):
        @property
        def dtype(self):
            raise AssertionError("dictionary dtype accessed")

    with cudf.option_context("mode.pandas_compatible", compatible):
        actual = cudf.Series(Records(a=1, b=2))
    assert_eq(actual, pd.Series({"a": 1, "b": 2}))


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("empty", [False, True])
def test_duplicate_mixed_zone_join_preserves_timestamp_resolution(
    reverse, empty
):
    coarse = pd.DatetimeIndex(["2024-01-01"] * 2, dtype="datetime64[s, UTC]")
    fine = pd.DatetimeIndex(
        ["2024-01-01", "2024-01-01 00:00:00.500"],
        dtype="datetime64[ms, UTC]",
    ).tz_convert("Europe/Paris")
    if empty:
        fine = fine[:0]
    coarse_frame = pd.DataFrame({"x": [1, 2]}, index=coarse)
    fine_frame = pd.DataFrame({"x": range(len(fine))}, index=fine)
    left, right = (
        (fine_frame, coarse_frame) if reverse else (coarse_frame, fine_frame)
    )
    with cudf.option_context("mode.pandas_compatible", True):
        result = cudf.from_pandas(left) + cudf.from_pandas(right)
    pd.testing.assert_frame_equal(result.to_pandas(), left + right)
