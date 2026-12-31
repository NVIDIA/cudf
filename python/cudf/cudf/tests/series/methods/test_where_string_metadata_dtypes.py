# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from decimal import Decimal

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

import cudf
from cudf.core._compat import PANDAS_GE_31
from cudf.testing import assert_eq


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 listlike EA replacements"
)
@pytest.mark.parametrize(
    "dtype",
    [
        pd.StringDtype(storage=storage, na_value=na_value)
        for storage in ["python", "pyarrow"]
        for na_value in [pd.NA, np.nan]
    ]
    + [pd.ArrowDtype(pa.string()), pd.ArrowDtype(pa.large_string())],
)
@pytest.mark.parametrize("other", [["c", "d", "e", "f"], ["c"], "c", None])
def test_where_preserves_string_dtype(dtype, other):
    source = pd.Series(["prefix", "a", None, "b", "c"], dtype=dtype)
    expected = source.iloc[1:].where([True, False, True, False], other)
    actual = (
        cudf.from_pandas(source)
        .iloc[1:]
        .where([True, False, True, False], other)
    )
    assert_eq(expected, actual)
    assert actual.dtype == dtype


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 listlike EA replacements"
)
@pytest.mark.parametrize(
    "other",
    [
        [Decimal("3.0"), Decimal("4.0"), Decimal("5.0")],
        [Decimal("3.0"), None, Decimal("5.0")],
        [Decimal("3.0")],
        Decimal("3.0"),
        None,
    ],
)
def test_where_preserves_arrow_decimal_precision(other):
    dtype = pd.ArrowDtype(pa.decimal128(7, 3))
    source = pd.Series([Decimal("1"), None, Decimal("2")], dtype=dtype)
    expected = source.where([True, False, False], other)
    actual = cudf.from_pandas(source).where([True, False, False], other)
    assert_eq(expected, actual)
    assert actual.dtype == dtype


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 rejects unordered EA replacements"
)
@pytest.mark.parametrize(
    "dtype",
    [
        "Int64",
        "Float64",
        pd.ArrowDtype(pa.int64()),
        pd.ArrowDtype(pa.float64()),
    ],
)
@pytest.mark.parametrize("cond", [[True, False, True], [True, True, True]])
def test_where_rejects_unordered_numeric_ea_replacements(dtype, cond):
    source = pd.Series([1, 2, 3], dtype=dtype)
    if all(cond):
        assert_eq(
            source.where(cond, {7, 8, 9}),
            cudf.from_pandas(source).where(cond, {7, 8, 9}),
        )
    else:
        with pytest.raises(TypeError):
            source.where(cond, {7, 8, 9})
        with pytest.raises(TypeError):
            cudf.from_pandas(source).where(cond, {7, 8, 9})


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 where behavior")
def test_where_labeled_singleton_and_float_narrowing():
    s = pd.Series([1, 2], index=["a", "b"])
    other = pd.Series([9], index=["b"])
    assert_eq(
        s.where([False, False], other),
        cudf.from_pandas(s).where([False, False], cudf.from_pandas(other)),
    )
    source = cudf.Series([1], dtype="float32")
    result = source.where([False], cudf.Series([16777217.0], dtype="float64"))
    assert result.iloc[0] == 16777217.0


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 labeled replacements")
@pytest.mark.parametrize("labels", [[10, 20], [20, 10], [10, 10]])
@pytest.mark.parametrize("inplace", [True, False])
def test_where_aligns_compatible_index_dtypes(labels, inplace):
    source = pd.Series(
        [1.0, 2.0], index=pd.Index(sorted(labels), dtype="int32")
    )
    other = pd.Series([3.0, 4.0], index=pd.Index(labels, dtype="int64"))
    actual = cudf.from_pandas(source)
    result = actual.where(
        [False, False], cudf.from_pandas(other), inplace=inplace
    )
    expected = source.where([False, False], other, inplace=inplace)
    assert_eq(source if inplace else expected, actual if inplace else result)


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 labeled replacements")
@pytest.mark.parametrize("kind", ["datetime64", "timedelta64", "timezone"])
@pytest.mark.parametrize("inplace", [False, True])
def test_where_aligns_temporal_index_resolutions(kind, inplace):
    if kind == "timezone":
        labels = pd.DatetimeIndex(["2024-01-01", "2024-04-01", None], tz="UTC")
        replacements = labels[[1, 0]].tz_convert("America/New_York")
    else:
        labels = pd.Index(np.array([1, 3, 4], dtype=f"{kind}[s]"))
        replacements = labels[[1, 0]]
    source = pd.Series([1.0, 2.0, 3.0], index=labels.as_unit("ms"))
    other = pd.Series([4.0, 5.0], index=replacements.as_unit("ns"))
    actual = cudf.from_pandas(source)
    result = actual.where(
        [False] * 3, cudf.from_pandas(other), inplace=inplace
    )
    expected = source.where([False] * 3, other, inplace=inplace)
    assert_eq(source if inplace else expected, actual if inplace else result)


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 Arrow decimal replacement"
)
@pytest.mark.parametrize(
    "scale,other",
    [(1, "1.00"), (1, "99.90"), (1, "1.01"), (0, "1000"), (2, "1000")],
)
@pytest.mark.parametrize("inplace", [False, True])
def test_where_arrow_decimal_rescale(scale, other, inplace):
    dtype = pd.ArrowDtype(pa.decimal128(3, scale))
    source = pd.Series([None, Decimal("1.0"), None], dtype=dtype)
    actual = cudf.from_pandas(source)
    mask = [False, True, True]
    if other in {"1.01", "1000"}:
        for series in (source, actual):
            with pytest.raises(pa.ArrowInvalid):
                series.where(mask, Decimal(other), inplace=inplace)
    else:
        expected = source.where(mask, Decimal(other), inplace=inplace)
        result = actual.where(mask, Decimal(other), inplace=inplace)
        assert_eq(
            source if inplace else expected, actual if inplace else result
        )


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 labeled replacements")
@pytest.mark.parametrize("inplace", [False, True])
def test_where_aligns_pandas_series_replacement(inplace):
    source = pd.Series([1, 2], index=["a", "b"])
    other = pd.Series([10, 20], index=["b", "a"])
    actual = cudf.from_pandas(source)
    result = actual.where([False, False], other, inplace=inplace)
    expected = source.where([False, False], other, inplace=inplace)
    assert_eq(source if inplace else expected, actual if inplace else result)


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 listlike replacements"
)
@pytest.mark.parametrize("other", [[10, 30], np.array([10, 30])])
@pytest.mark.parametrize("inplace", [False, True])
def test_where_compact_numeric_replacement(other, inplace):
    source = pd.Series([1, 2, 3], dtype="int64")
    actual = cudf.from_pandas(source)
    if not inplace:
        for obj in (source, actual):
            with pytest.raises(ValueError):
                obj.where([False, True, False], other)
    else:
        for obj in (source, actual):
            obj.where([False, True, False], other, inplace=True)
        assert_eq(source, actual)


@pytest.mark.parametrize(
    "number,expected_dtype", [(1.5, "float32"), (16777217.0, "float64")]
)
def test_where_float_roundtrip_keeps_valid_nan(number, expected_dtype):
    source = cudf.Series([1, 2, 3], dtype="float32")
    other = cudf.Series(
        [float("nan"), None, number], dtype="float64", nan_as_null=False
    )
    result = source.where([False, False, False], other)
    assert result.dtype == np.dtype(expected_dtype)
    assert result.to_arrow().is_valid().to_pylist() == [True, False, True]
    assert np.isnan(result.iloc[0])
    assert result.iloc[2] == number


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 singleton EA replacement"
)
@pytest.mark.parametrize("inplace", [False, True])
@pytest.mark.parametrize("value", [np.nan, None])
def test_where_broadcast_preserves_arrow_validity(value, inplace):
    dtype = pd.ArrowDtype(pa.float64())
    other = pd.arrays.ArrowExtensionArray(
        pa.array([value], type=dtype.pyarrow_dtype, from_pandas=False)
    )
    source = pd.Series([1.0, 2.0], dtype=dtype)
    actual = cudf.from_pandas(source)
    expected = source.where([False, False], other, inplace=inplace)
    result = actual.where([False, False], other, inplace=inplace)
    if inplace:
        expected, result = source, actual
    expected_array = expected.array.__arrow_array__()
    result_array = result.to_arrow()
    assert result.dtype == expected.dtype
    assert result_array.null_count == expected_array.null_count
    np.testing.assert_equal(
        result_array.to_pylist(), expected_array.to_pylist()
    )


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 labeled replacements")
@pytest.mark.parametrize(
    "dtype", ["Float32", "Float64", "float32[pyarrow]", "float64[pyarrow]"]
)
@pytest.mark.parametrize("inplace", [False, True])
def test_where_pandas_nullable_float_replacement_validity(dtype, inplace):
    with pd.option_context("future.distinguish_nan_and_na", True):
        other = pd.Series(
            [np.nan, pd.NA, 3.0], dtype=dtype, index=["b", "c", "a"]
        )
        expected = pd.Series(
            [1.0, 2.0, 3.0], dtype=dtype, index=["a", "b", "c"]
        )
        actual = cudf.from_pandas(expected)
        result = actual.where([False] * 3, other, inplace=inplace)
        expected_result = expected.where([False] * 3, other, inplace=inplace)
        if inplace:
            assert result is None
            result, expected_result = actual, expected
        assert result.to_arrow().is_valid().to_pylist() == [True, True, False]
        assert result.iloc[0] == expected_result.iloc[0] == 3.0
        assert np.isnan(result.iloc[1]) and np.isnan(expected_result.iloc[1])


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 labeled replacements")
@pytest.mark.parametrize("inplace", [False, True])
@pytest.mark.parametrize(
    "source_labels,replacement_labels,error",
    [
        (
            pd.Index(
                [pd.Timestamp("2500-01-01")],
                dtype=pd.ArrowDtype(pa.timestamp("s")),
            ),
            pd.DatetimeIndex(["2000-01-01"], dtype="datetime64[ns]"),
            "common resolution",
        ),
        (
            pd.DatetimeIndex(["2500-01-01"], dtype="datetime64[s]"),
            pd.DatetimeIndex(["2000-01-01"], dtype="datetime64[ns]"),
            "exceed the common resolution",
        ),
        (
            pd.DatetimeIndex(["2000-01-01"], tz="UTC"),
            pd.DatetimeIndex(["2000-01-01"]),
            "timezone-aware and naive",
        ),
    ],
)
def test_where_rejects_unsupported_temporal_alignment(
    source_labels, replacement_labels, error, inplace
):
    source = cudf.Series([1], index=source_labels)
    other = cudf.Series([2], index=replacement_labels)
    original = source.copy(deep=True)
    with pytest.raises(NotImplementedError, match=error):
        source.where([False], other, inplace=inplace)
    assert_eq(source, original)


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 listlike replacements"
)
@pytest.mark.parametrize("labels", [["c", "b", "a"], ["c", "b"]])
@pytest.mark.parametrize("condition", ["pandas", "cudf", "positional"])
def test_where_aligns_compact_condition(labels, condition):
    source = pd.Series([1, 2, 3], index=["a", "b", "c"])
    mask = pd.Series([False, False, True][: len(labels)], index=labels)
    actual = cudf.from_pandas(source)
    if condition == "positional":
        if len(labels) < len(source):
            with pytest.raises(ValueError):
                actual.where(mask.tolist(), [10, 30], inplace=True)
            return
        mask = mask.tolist()
        cond = mask
    else:
        cond = mask if condition == "pandas" else cudf.from_pandas(mask)
    source.where(mask, [10, 30], inplace=True)
    actual.where(cond, [10, 30], inplace=True)
    assert_eq(source, actual)


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 labeled operands")
@pytest.mark.parametrize("missing_label", [False, True])
@pytest.mark.parametrize("arrow_target", [True, False])
@pytest.mark.parametrize("operand", ["condition", "replacement"])
@pytest.mark.parametrize("kind", ["timestamp", "duration"])
def test_where_aligns_arrow_and_numpy_temporal_indexes(
    arrow_target, operand, kind, missing_label
):
    unit = "M8" if kind == "timestamp" else "m8"
    values = np.arange(3).astype(f"{unit}[s]")
    if missing_label:
        values[2] = "NaT"
    arrow_dtype = pd.ArrowDtype(getattr(pa, kind)("us"))
    dtypes = (arrow_dtype, f"{unit}[ns]")
    target_dtype, label_dtype = dtypes if arrow_target else dtypes[::-1]
    source = pd.Series([2, 3, 4], index=pd.Index(values, dtype=target_dtype))
    labels = pd.Index(values[[2, 0]], dtype=label_dtype)
    cond = (
        pd.Series([True, False], index=labels)
        if operand == "condition"
        else [False] * 3
    )
    other = (
        pd.Series([-3, -4], index=labels) if operand == "replacement" else -3
    )
    actual = cudf.from_pandas(source).where(
        cudf.from_pandas(cond) if isinstance(cond, pd.Series) else cond,
        cudf.from_pandas(other) if isinstance(other, pd.Series) else other,
    )
    expected = source.where(cond, other)
    pd.testing.assert_series_equal(actual.to_pandas(), expected)
