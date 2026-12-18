# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


import numpy as np
import pandas as pd
import pytest

import cudf
from cudf.core._compat import PANDAS_GE_31
from cudf.testing import assert_eq


@pytest.mark.parametrize("source_dtype", ["float32", "float64"])
@pytest.mark.parametrize(
    "target_dtype", [None, "Float32", "Float64", "float32[pyarrow]"]
)
@pytest.mark.parametrize("nan_as_null", [None, False, True])
def test_from_pandas_float_preserves_existing_mask(
    source_dtype, target_dtype, nan_as_null
):
    array = pd.arrays.FloatingArray(
        np.array([np.nan, 0, 1.5], dtype=source_dtype),
        np.array([False, True, False]),
    )
    source = pd.Series(array)
    if target_dtype is None:
        result = cudf.from_pandas(source, nan_as_null=nan_as_null)
    else:
        result = cudf.Series(
            source, dtype=target_dtype, nan_as_null=nan_as_null
        )
    assert result.dtype == (
        source.dtype
        if target_dtype is None
        else pd.Series(dtype=target_dtype).dtype
    )
    stored = result.to_arrow()
    assert stored.is_valid().to_pylist() == [
        nan_as_null is not True,
        False,
        True,
    ]
    assert stored[2].as_py() == 1.5
    if nan_as_null is not True:
        assert np.isnan(stored[0].as_py())


@pytest.mark.parametrize(
    "finite,expected", [(1.5, True), (1e100, False), (None, True)]
)
def test_float_narrowing_checks_finite_values_with_valid_nan(finite, expected):
    values = [np.nan, np.inf, -np.inf, None, finite]
    with cudf.option_context("mode.pandas_compatible", True):
        column = cudf.Series(
            values, dtype="Float64", nan_as_null=False
        )._column
        assert column.can_cast_safely(pd.Float32Dtype()) == expected


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="cuDF uses masked float validity with pandas 3.1"
)
@pytest.mark.parametrize("skipna", [True, False])
@pytest.mark.parametrize("masked", [True, False])
def test_nullable_cumsum_valid_nan(skipna, masked):
    values = pd.Series(
        pd.arrays.FloatingArray(
            np.array([1.0, np.nan, 3.0, 4.0]),
            np.array([False, False, masked, False]),
        )
    )
    with cudf.option_context("mode.pandas_compatible", True):
        actual = cudf.from_pandas(values).cumsum(skipna=skipna)
        expected = values.cumsum(skipna=skipna)
        assert_eq(actual, expected)
        assert_eq(actual.isna(), expected.isna())
