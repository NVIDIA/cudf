# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

import cudf
from cudf.testing import assert_eq
from cudf.testing._utils import assert_exceptions_equal


@pytest.mark.parametrize(
    "data",
    [
        # basics
        {"A": [1.0, 2.0, 3.0], "B": [4.0, 5.0, 6.0]},
        {"A": [1.0, None, 3.0], "B": [4.0, None, 6.0]},
        {"A": [None, 2.0, 3.0], "B": [4.0, 5.0, None]},
    ],
)
def test_interpolate_dataframe(data):
    # Pandas interpolate methods do not seem to work
    # with nullable dtypes yet, so this method treats
    # NAs as NaNs
    # https://github.com/pandas-dev/pandas/issues/40252
    axis = 0
    method = "linear"
    gdf = cudf.DataFrame(data)
    pdf = gdf.to_pandas()

    expect = pdf.interpolate(method=method, axis=axis)
    got = gdf.interpolate(method=method, axis=axis)
    assert_eq(expect, got)


@pytest.mark.parametrize("method", ["index", "values"])
@pytest.mark.parametrize("bounds", [(10, 40, 10), (30, 0, -10)])
def test_interpolate_range_index(method, bounds):
    index = cudf.RangeIndex(*bounds)
    frame = cudf.DataFrame({"v": [0.0, None, 20.0]}, index=index)
    expected = frame.to_pandas().interpolate(method=method)
    assert_eq(expected, frame.interpolate(method=method))


def test_interpolate_dataframe_error_cases():
    data = {"A": ["a", "b", "c"], "B": ["d", "e", "f"]}
    kwargs = {"axis": 0, "method": "linear"}
    gsr = cudf.DataFrame(data)
    psr = gsr.to_pandas()

    assert_exceptions_equal(
        lfunc=psr.interpolate,
        rfunc=gsr.interpolate,
        lfunc_args_and_kwargs=([], kwargs),
        rfunc_args_and_kwargs=([], kwargs),
    )
