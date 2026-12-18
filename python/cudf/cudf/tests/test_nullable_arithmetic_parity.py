# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import operator

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

import cudf
from cudf.core._compat import PANDAS_GE_31
from cudf.testing import assert_eq


@pytest.mark.parametrize(
    "op",
    [
        operator.eq,
        operator.ne,
        operator.lt,
        operator.le,
        operator.gt,
        operator.ge,
    ],
)
@pytest.mark.parametrize("left_dtype", ["int64", "float64"])
@pytest.mark.parametrize(
    "dtype",
    [
        "Int8",
        "UInt64",
        "Float32",
        pd.ArrowDtype(pa.int32()),
        pd.ArrowDtype(pa.float64()),
    ],
)
def test_numpy_series_comparison_with_nullable_series(op, left_dtype, dtype):
    left = pd.Series([1, 2, 3], dtype=left_dtype)
    if left_dtype == "float64":
        left.iloc[0] = np.nan
    right = pd.Series([1, 2, None], dtype=dtype)
    expected = op(left, right)
    with cudf.option_context("mode.pandas_compatible", True):
        actual = op(cudf.from_pandas(left), cudf.from_pandas(right))
    assert_eq(actual, expected)


@pytest.mark.parametrize(
    "dtype", ["bool", "boolean", pd.ArrowDtype(pa.bool_())]
)
@pytest.mark.parametrize(
    "data", [[[True, None], [False, None]], [[None, None], [None, None]]]
)
def test_boolean_frame_constructor_preserves_nullable_mask(dtype, data):
    expected = pd.DataFrame(data, dtype=dtype)
    with cudf.option_context("mode.pandas_compatible", True):
        actual = cudf.DataFrame(data, dtype=dtype)
    assert_eq(actual, expected)


@pytest.mark.parametrize("source_dtype", ["str", "string"])
@pytest.mark.parametrize("dtype", ["boolean", pd.ArrowDtype(pa.bool_())])
@pytest.mark.parametrize("start,stop", [(0, 6), (1, 5), (2, 6)])
def test_nullable_boolean_cast_preserves_sliced_string_mask(
    source_dtype, dtype, start, stop
):
    with cudf.option_context("mode.pandas_compatible", True):
        actual = (
            cudf.Series(["", None, "x", "", None, "y"], dtype=source_dtype)
            .iloc[start:stop]
            .astype(dtype)
        )
    # cuDF uses string truthiness here. pandas rejects these strings
    # with TypeError (boolean) or ArrowInvalid (bool[pyarrow]).
    source = pd.Series(
        ["", None, "x", "", None, "y"], dtype=source_dtype
    ).iloc[start:stop]
    with pytest.raises(
        pa.ArrowInvalid if isinstance(dtype, pd.ArrowDtype) else TypeError
    ):
        source.astype(dtype)
    assert_eq(actual.isna(), source.isna())
    assert_eq(actual.dropna(), source.dropna().astype(bool).astype(dtype))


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


@pytest.mark.parametrize("method", ["truediv", "rtruediv"])
@pytest.mark.parametrize("other", [False, np.bool_(True), pd.NA, 2])
def test_nullable_boolean_division(method, other):
    series = pd.Series([True, False, None], dtype="boolean")
    with cudf.option_context("mode.pandas_compatible", True):
        actual = cudf.from_pandas(series)
        try:
            expected = getattr(series, method)(other)
        except NotImplementedError:
            with pytest.raises(NotImplementedError, match="bool dtypes"):
                getattr(actual, method)(other)
        else:
            assert_eq(expected, getattr(actual, method)(other))
