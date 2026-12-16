# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

import cudf
from cudf.core._compat import PANDAS_GE_31
from cudf.testing import assert_eq


@pytest.mark.parametrize("ufunc", [np.isnan, np.isfinite, np.sqrt])
def test_dataframe_ufunc_keeps_each_column_mask(ufunc):
    expected_source = pd.DataFrame(
        {"a": [1, None, 3], "b": [None, 2, 3]}, dtype="Int64"
    )
    with cudf.option_context("mode.pandas_compatible", True):
        actual = ufunc(cudf.from_pandas(expected_source))
    expected = ufunc(expected_source)
    if isinstance(expected, tuple):
        for left, right in zip(expected, actual, strict=True):
            assert_eq(left, right)
    else:
        assert_eq(expected, actual)


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 Arrow ufunc semantics"
)
@pytest.mark.parametrize("ufunc", [np.isnan, np.isfinite, np.sqrt, np.modf])
@pytest.mark.parametrize("physical_dtype", [pa.float32(), pa.float64()])
def test_arrow_ufunc_distinguishes_nan_and_na(ufunc, physical_dtype):
    with (
        pd.option_context("future.distinguish_nan_and_na", True),
        cudf.option_context("mode.pandas_compatible", True),
    ):
        expected_source = pd.DataFrame(
            {"a": [1.0, np.nan, None], "b": [None, 4.0, np.nan]},
            dtype=pd.ArrowDtype(physical_dtype),
        )
        if ufunc is np.modf:
            expected_source = expected_source["a"]
        actual_source = cudf.from_pandas(expected_source, nan_as_null=False)
        actual = ufunc(actual_source)
        expected = ufunc(expected_source)
        if isinstance(expected, tuple):
            for left, right in zip(expected, actual, strict=True):
                assert_eq(left, right)
        else:
            assert_eq(expected, actual)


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
@pytest.mark.parametrize("distinguish", [True, False])
@pytest.mark.parametrize("reverse", [True, False])
def test_mixed_arrow_comparison_preserves_valid_nan(distinguish, reverse):
    with (
        pd.option_context("future.distinguish_nan_and_na", distinguish),
        cudf.option_context("mode.pandas_compatible", True),
    ):
        left = pd.Series([np.nan, 1.0, 1.0])
        right = pd.Series([1.0, 1.0, None], dtype="double[pyarrow]")
        actual_left = cudf.from_pandas(left, nan_as_null=False)
        actual_right = cudf.from_pandas(right, nan_as_null=False)
        if reverse:
            left, right = right, left
            actual_left, actual_right = actual_right, actual_left
        assert_eq(actual_left == actual_right, left == right)


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 Arrow NaN/NA semantics"
)
@pytest.mark.parametrize("distinguish", [True, False])
def test_arrow_arithmetic_result_validity(distinguish):
    with (
        pd.option_context("future.distinguish_nan_and_na", distinguish),
        cudf.option_context("mode.pandas_compatible", True),
    ):
        source = pd.Series([np.nan, None, 3.0], dtype="double[pyarrow]")
        result = cudf.from_pandas(source, nan_as_null=False) + 1.0
        expected = source + 1.0
        assert_eq(result, expected)
        assert (
            result.to_arrow().is_valid().to_pylist()
            == expected.array.__arrow_array__().is_valid().to_pylist()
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
@pytest.mark.parametrize(
    "create_distinct,compute_distinct",
    [(False, True), (True, False), (True, True)],
)
@pytest.mark.parametrize("reverse", [False, True])
def test_masked_float_binary_operations_preserve_validity(
    dtype, create_distinct, compute_distinct, reverse
):
    option = "future.distinguish_nan_and_na"
    with cudf.option_context("mode.pandas_compatible", True):
        with pd.option_context(option, create_distinct):
            source = pd.Series([np.nan, 1.0, pd.NA], dtype=dtype)
            actual = cudf.from_pandas(source, nan_as_null=False)
        other = pd.Series([1.0, np.nan, 2.0])
        gpu_other = cudf.from_pandas(other, nan_as_null=False)
        with pd.option_context(option, compute_distinct):
            lhs, rhs = (other, source) if reverse else (source, other)
            gpu_lhs, gpu_rhs = (
                (gpu_other, actual) if reverse else (actual, gpu_other)
            )
            for expected, result in (
                (lhs == rhs, gpu_lhs == gpu_rhs),
                (lhs < rhs, gpu_lhs < gpu_rhs),
                (lhs + rhs, gpu_lhs + gpu_rhs),
                (source + 1, actual + 1),
            ):
                assert_eq(result, expected)
                assert result.to_arrow().is_valid().to_pylist() == (
                    expected.array.__arrow_array__().is_valid().to_pylist()
                )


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


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 Arrow ufunc semantics"
)
@pytest.mark.parametrize("distinguish", [False, True])
def test_arrow_ufunc_invalid_result(distinguish):
    with (
        pd.option_context("future.distinguish_nan_and_na", distinguish),
        cudf.option_context("mode.pandas_compatible", True),
        np.errstate(invalid="ignore"),
    ):
        source = pd.Series([-1.0, 4.0], dtype="double[pyarrow]")
        expected = np.sqrt(source)
        actual = np.sqrt(cudf.from_pandas(source))
        assert_eq(actual.isna(), expected.isna())
        assert_eq(actual, expected)
