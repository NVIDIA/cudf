# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

import cudf
from cudf.core._compat import PANDAS_GE_31
from cudf.testing import assert_eq


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 Arrow NaN/NA semantics"
)
@pytest.mark.parametrize("fill_value", [0.0, np.nan])
def test_arrow_fillna_and_missing_mask_distinguish_nan(fill_value):
    with (
        pd.option_context("future.distinguish_nan_and_na", True),
        cudf.option_context("mode.pandas_compatible", True),
    ):
        expected = pd.Series([None, 1.0, np.nan], dtype="double[pyarrow]")
        actual = cudf.from_pandas(expected, nan_as_null=False)
        assert_eq(expected.isna(), actual.isna())
        assert_eq(expected.notna(), actual.notna())
        assert_eq(expected.fillna(fill_value), actual.fillna(fill_value))


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 Arrow NaN/NA semantics"
)
@pytest.mark.parametrize("distinguish", [True, False])
def test_arrow_dropna_and_sum(distinguish):
    with (
        pd.option_context("future.distinguish_nan_and_na", distinguish),
        cudf.option_context("mode.pandas_compatible", True),
    ):
        actual = cudf.Series([np.nan, 1.0, None], nan_as_null=False).astype(
            "double[pyarrow]"
        )
        expected = pd.Series([np.nan, 1.0, None], dtype="double[pyarrow]")
        assert_eq(actual.dropna(), expected.dropna())
        np.testing.assert_equal(actual.sum(), expected.sum())
        actual = actual.to_frame("a")
        expected = expected.to_frame("a")
        assert_eq(actual.dropna(), expected.dropna())
        assert_eq(
            actual.dropna(axis=1, thresh=2), expected.dropna(axis=1, thresh=2)
        )


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 Arrow NaN/NA semantics"
)
@pytest.mark.parametrize("op", ["sum", "min", "max"])
@pytest.mark.parametrize(
    "values",
    [[np.nan, 2.0, 0.0], [np.nan, None], [np.nan, np.nan], [None, None]],
)
@pytest.mark.parametrize("skipna", [False, True])
def test_arrow_reductions_preserve_valid_nan(op, values, skipna):
    with (
        pd.option_context("future.distinguish_nan_and_na", True),
        cudf.option_context("mode.pandas_compatible", True),
    ):
        source = pd.Series(values, dtype="double[pyarrow]")
        actual = getattr(cudf.from_pandas(source, nan_as_null=False), op)(
            skipna=skipna
        )
        expected = getattr(source, op)(skipna=skipna)
        if expected is pd.NA:
            assert actual is pd.NA
        else:
            np.testing.assert_equal(actual, expected)


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 Arrow NaN option")
@pytest.mark.parametrize("construct_distinct", [False, True])
@pytest.mark.parametrize("import_after_toggle", [False, True])
def test_arrow_nan_option_change_preserves_stored_values(
    construct_distinct, import_after_toggle
):
    option = "future.distinguish_nan_and_na"
    with cudf.option_context("mode.pandas_compatible", True):
        with pd.option_context(option, construct_distinct):
            expected = pd.Series([np.nan, 1.0], dtype="double[pyarrow]")
            if not import_after_toggle:
                actual = cudf.from_pandas(expected, nan_as_null=False)
        with pd.option_context(option, not construct_distinct):
            if import_after_toggle:
                actual = cudf.from_pandas(expected, nan_as_null=False)
            assert actual.to_arrow().is_valid().to_pylist() == (
                expected.array.__arrow_array__().is_valid().to_pylist()
            )
            assert_eq(actual.isna(), expected.isna())
            assert_eq(actual.notna(), expected.notna())
            assert_eq(actual.dropna(), expected.dropna())
            assert_eq(actual.fillna(0.0), expected.fillna(0.0))
            assert_eq(actual.fillna(np.nan), expected.fillna(np.nan))
            assert_eq(
                actual.to_frame("value").dropna(axis=1),
                expected.to_frame("value").dropna(axis=1),
            )
            assert_eq(actual == 0.0, expected == 0.0)
            for op in ("sum", "min", "max"):
                for skipna in (False, True):
                    result = getattr(actual, op)(skipna=skipna)
                    reference = getattr(expected, op)(skipna=skipna)
                    if reference is pd.NA:
                        assert result is pd.NA
                    else:
                        np.testing.assert_equal(result, reference)


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 Arrow NaN option")
@pytest.mark.parametrize("nan_as_null", [None, False, True])
def test_arrow_float_cast_preserves_source_validity(nan_as_null):
    source = pa.array([float("nan"), 1.0, None], type=pa.float64())
    values = pd.arrays.ArrowExtensionArray(source)
    dtype = pd.ArrowDtype(pa.float32())
    with cudf.option_context("mode.pandas_compatible", True):
        actual = cudf.Series(values, dtype=dtype, nan_as_null=nan_as_null)
    assert actual.dtype == dtype
    result = actual.to_arrow()
    assert result.is_valid().to_pylist() == [
        nan_as_null is not True,
        True,
        False,
    ]
    if nan_as_null is not True:
        assert np.isnan(result[0].as_py())
    assert result[1].as_py() == 1.0


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 masked float NaN policy"
)
@pytest.mark.parametrize("dtype", ["Float32", "Float64"])
@pytest.mark.parametrize("distinguish", [False, True])
@pytest.mark.parametrize("skipna", [False, True])
def test_masked_float_scalar_reductions(dtype, distinguish, skipna):
    with cudf.option_context("mode.pandas_compatible", True):
        with pd.option_context("future.distinguish_nan_and_na", distinguish):
            expected = pd.Series([np.nan, 1.0, pd.NA], dtype=dtype)
            actual = cudf.from_pandas(expected, nan_as_null=False)
        # Existing values keep their physical mask when the option changes.
        with pd.option_context(
            "future.distinguish_nan_and_na", not distinguish
        ):
            for name in ("min", "max", "sum", "prod", "mean", "std", "var"):
                result = getattr(actual, name)(skipna=skipna)
                value = getattr(expected, name)(skipna=skipna)
                if value is pd.NA:
                    assert result is pd.NA
                else:
                    assert result == value


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 masked float NaN policy"
)
def test_masked_float_nunique_tracks_compatibility_mode():
    with pd.option_context("future.distinguish_nan_and_na", True):
        expected = pd.Series([np.nan, 1.0, pd.NA], dtype="Float64")
        actual = cudf.from_pandas(expected, nan_as_null=False)
    for compatible in (True, False, True):
        with cudf.option_context("mode.pandas_compatible", compatible):
            assert actual.nunique() == (
                expected.nunique() if compatible else 1
            )
            assert actual.nunique(dropna=False) == 3


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 masked float NaN policy"
)
@pytest.mark.parametrize("dtype", ["Float64", "float64[pyarrow]"])
def test_nullable_float_hasnans_uses_current_bitmap_policy(dtype):
    with pd.option_context("future.distinguish_nan_and_na", True):
        expected = pd.Series([np.nan, 1.0], dtype=dtype)
        actual = cudf.from_pandas(expected, nan_as_null=False)
    index = cudf.Index(actual)
    for compatible in (True, False, True):
        with cudf.option_context("mode.pandas_compatible", compatible):
            missing = not compatible and dtype == "Float64"
            assert actual.hasnans is missing
            assert index.hasnans is missing
