# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pandas as pd
import pytest

import cudf
from cudf.core._compat import PANDAS_GE_31
from cudf.testing import assert_eq


def test_dropna_bad_how():
    with pytest.raises(ValueError):
        cudf.Index([1]).dropna(how="foo")


@pytest.mark.parametrize(
    "data, dtype",
    [
        ([1, float("nan"), 2], "float64"),
        (["x", None, "y"], "str"),
        (["x", None, "y"], "category"),
        (["2020-01-20", pd.NaT, "2020-03-15"], "datetime64[ns]"),
        (["1s", pd.NaT, "3D"], "timedelta64[ns]"),
    ],
)
def test_dropna_index(data, dtype):
    pi = pd.Index(data, dtype=dtype)
    gi = cudf.from_pandas(pi)

    expect = pi.dropna()
    got = gi.dropna()

    assert_eq(expect, got)


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 nullable NaN policy")
@pytest.mark.parametrize(
    "dtype,compatible",
    [
        ("Float32", True),
        ("Float64", True),
        ("float64[pyarrow]", False),
        ("float64[pyarrow]", True),
        ("float64", True),
    ],
)
def test_index_dropna_preserves_valid_nullable_nan(dtype, compatible):
    with (
        pd.option_context("future.distinguish_nan_and_na", True),
        cudf.option_context("mode.pandas_compatible", compatible),
    ):
        expected = pd.Index([np.nan, 1.0, None], dtype=dtype, name="key")
        actual = cudf.from_pandas(expected, nan_as_null=False)
        result = actual.dropna()
        expected = expected.dropna()
        assert result.dtype == expected.dtype
        assert result.name == expected.name
        assert result.to_arrow().null_count == 0
        np.testing.assert_array_equal(
            result.to_pandas().to_numpy(), expected.to_numpy()
        )
