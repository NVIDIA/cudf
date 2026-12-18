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


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 adds Series fill_value broadcasting"
)
@pytest.mark.parametrize("op", ["add", "sub", "mul"])
@pytest.mark.parametrize("mismatched", [False, True])
def test_frame_series_fill_value_preserves_both_missing(op, mismatched):
    frame = pd.DataFrame({"a": [1.0, np.nan], "b": [np.nan, 4.0]})
    other = pd.Series(
        [np.nan, 2.0], index=["a", "c"] if mismatched else ["a", "b"]
    )
    expected = getattr(frame, op)(other, fill_value=5)
    with cudf.option_context("mode.pandas_compatible", True):
        actual = getattr(cudf.from_pandas(frame), op)(
            cudf.from_pandas(other), fill_value=5
        )
    assert_eq(actual, expected)


@pytest.mark.parametrize(
    "dtype,values", [("Int64", [1, 2]), ("str", ["a", "b"])]
)
def test_categorical_extension_categories_equals(dtype, values):
    categories = pd.Index(values, dtype=dtype)
    first = pd.Series(pd.Categorical.from_codes([0, -1, 1], categories))
    second = pd.Series(pd.Categorical.from_codes([1, -1, 0], categories))
    with cudf.option_context("mode.pandas_compatible", True):
        actual = cudf.from_pandas(first)
        assert actual.equals(cudf.from_pandas(first))
        assert not actual.equals(cudf.from_pandas(second))
        assert_eq(actual == values[0], first == values[0])
        numbers = pd.Series([1, 0, 1])
        assert_eq(cudf.from_pandas(numbers) == actual, numbers == first)
        assert_eq(actual == cudf.from_pandas(numbers), first == numbers)


@pytest.mark.parametrize("op", [operator.eq, operator.ne])
def test_disjoint_categories_preserve_nullable_float_validity(op):
    numbers = pd.Series(
        pd.arrays.FloatingArray(
            np.array([np.nan, np.nan, 1.0]), np.array([False, True, False])
        )
    )
    categories = pd.Series(
        pd.Categorical.from_codes([0, 0, -1], pd.Index(["x"], dtype="str"))
    )
    with cudf.option_context("mode.pandas_compatible", True):
        actual = op(
            cudf.from_pandas(numbers, nan_as_null=False),
            cudf.from_pandas(categories),
        )
    assert_eq(actual, op(numbers, categories))


@pytest.mark.parametrize("compatible", [False, True])
@pytest.mark.parametrize("op", [operator.eq, operator.ne, operator.lt])
@pytest.mark.parametrize(
    "dtype, value",
    [("bool", False), ("bool[pyarrow]", False), ("bool[pyarrow]", None)],
)
def test_frame_comparison_with_boolean_series(compatible, op, dtype, value):
    if not PANDAS_GE_31 and dtype == "bool[pyarrow]":
        pytest.skip("pandas 3.1 nullable Series broadcast")
    frame = pd.DataFrame({"a": [True, False], "b": [False, True]})
    series = pd.Series([True, value], index=frame.columns, dtype=dtype)
    with cudf.option_context("mode.pandas_compatible", compatible):
        actual = op(
            cudf.DataFrame(frame),
            cudf.Series(
                [True, value], index=frame.columns, dtype=series.dtype
            ),
        )
    assert_eq(actual, op(frame, series), check_dtype=compatible)


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 Series fill-value alignment"
)
@pytest.mark.parametrize("frame_dtype", ["float32", "float64"])
@pytest.mark.parametrize(
    "series_dtype", ["int32", "int64", "float32", "float64"]
)
@pytest.mark.parametrize("labels", [["y"], ["x", "y"], ["x"]])
@pytest.mark.parametrize("op", ["add", "rsub"])
def test_frame_series_fill_promotes_aligned_integer_operand(
    frame_dtype, series_dtype, labels, op
):
    frame = pd.DataFrame(
        {"x": [1.0, np.nan], "z": [2.0, 3.0]}, dtype=frame_dtype
    )
    series = pd.Series(
        range(2, 2 + len(labels)), index=labels, dtype=series_dtype
    )
    with cudf.option_context("mode.pandas_compatible", True):
        actual = getattr(cudf.from_pandas(frame), op)(
            cudf.from_pandas(series), axis="columns", fill_value=0.5
        )
    assert_eq(
        actual, getattr(frame, op)(series, axis="columns", fill_value=0.5)
    )


def test_numeric_categorical_series_broadcast_values():
    pdf = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
    rhs = pd.Series([10, 20], dtype="category", index=pdf.columns)
    with cudf.option_context("mode.pandas_compatible", True):
        frame = cudf.from_pandas(pdf)
        other = cudf.from_pandas(rhs)
        if PANDAS_GE_31:
            with pytest.raises(TypeError, match="category"):
                pdf.add(rhs)
            with pytest.raises(
                NotImplementedError, match=r"cat\.categories\.dtype"
            ):
                frame.add(other)
        else:
            assert_eq(frame.add(other), pdf.add(rhs))
        assert_eq(
            frame.add(other.astype(other.cat.categories.dtype)),
            pdf.add(rhs.astype(rhs.cat.categories.dtype)),
        )


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 extension broadcasting"
)
@pytest.mark.parametrize("op", [operator.and_, operator.or_, operator.xor])
@pytest.mark.parametrize("compatible", [False, True])
@pytest.mark.parametrize("reordered", [False, True])
@pytest.mark.parametrize("dtype", ["boolean", "bool[pyarrow]"])
def test_boolean_series_broadcast(op, compatible, reordered, dtype):
    frame = pd.DataFrame({"b": [True, False], "a": [False, True]})
    labels = frame.columns[::-1] if reordered else frame.columns
    series = pd.Series([True, False], index=labels, dtype=dtype)
    with cudf.option_context("mode.pandas_compatible", compatible):
        actual = op(cudf.from_pandas(frame), cudf.from_pandas(series))
    assert_eq(op(frame, series), actual)


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 Arrow NaN semantics")
@pytest.mark.parametrize("op", [operator.eq, operator.ne, operator.lt])
@pytest.mark.parametrize("dtype", ["float32[pyarrow]", "float64[pyarrow]"])
def test_arrow_float_series_broadcast_preserves_stored_nan(op, dtype):
    frame = pd.DataFrame(
        {"nan": [0.0, 2.0], "null": [1.0, 3.0], "value": [2.0, 4.0]}
    )
    option = "future.distinguish_nan_and_na"
    with cudf.option_context("mode.pandas_compatible", True):
        with pd.option_context(option, True):
            series = pd.Series(
                [np.nan, pd.NA, 2.0], index=frame.columns, dtype=dtype
            )
            rhs = cudf.from_pandas(series)
        with pd.option_context(option, False):
            assert_eq(op(frame, series), op(cudf.from_pandas(frame), rhs))
            assert_eq(series, rhs)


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
    not PANDAS_GE_31, reason="pandas 3.1 extension broadcasting"
)
@pytest.mark.parametrize("op", ["floordiv", "rfloordiv", "add"])
@pytest.mark.parametrize("divisor", [2, 200])
def test_arrow_integer_broadcast_width(op, divisor):
    frame = pd.DataFrame({"a": [7], "b": [5]}, dtype="int8[pyarrow]")
    series = pd.Series(
        [divisor, None], index=frame.columns, dtype="int64[pyarrow]"
    )
    with cudf.option_context("mode.pandas_compatible", True):
        actual = getattr(cudf.from_pandas(frame), op)(cudf.from_pandas(series))
    assert_eq(actual, getattr(frame, op)(series))


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 extension broadcasting"
)
@pytest.mark.parametrize(
    "op", [operator.add, operator.floordiv, operator.eq, operator.truediv]
)
@pytest.mark.parametrize("unsigned", ["uint64", "uint64[pyarrow]", "series"])
def test_arrow_integer_broadcast_out_of_range(op, unsigned):
    if unsigned == "series":
        frame = pd.DataFrame({"a": [1]}, dtype="int64[pyarrow]")
        series = pd.Series(
            [2**63], index=frame.columns, dtype="uint64[pyarrow]"
        )
    else:
        frame = pd.DataFrame({"a": [2**63]}, dtype=unsigned)
        series = pd.Series([1], index=frame.columns, dtype="int64[pyarrow]")
    with cudf.option_context("mode.pandas_compatible", True):
        left = cudf.from_pandas(frame)
        right = cudf.from_pandas(series)
        if op is operator.truediv:
            assert_eq(op(left, right), op(frame, series))
        else:
            with pytest.raises(pa.ArrowInvalid):
                op(frame, series)
            with pytest.raises(pa.ArrowInvalid):
                op(left, right)


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 extension broadcasting"
)
def test_arrow_mixed_sign_broadcast_floor_division():
    frame = pd.DataFrame({"a": [7, None]}, dtype="uint64[pyarrow]")
    series = pd.Series([-2], index=frame.columns, dtype="int64[pyarrow]")
    with cudf.option_context("mode.pandas_compatible", True):
        left = cudf.from_pandas(frame)
        right = cudf.from_pandas(series)
        assert_eq(left.rfloordiv(right), frame.rfloordiv(series))
        with pytest.raises(pa.ArrowInvalid):
            frame.floordiv(series)
        with pytest.raises(pa.ArrowInvalid):
            left.floordiv(right)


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


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("op", [operator.eq, operator.ne])
def test_nullable_categorical_numeric_comparison(reverse, op):
    cat = pd.Series(
        pd.Categorical.from_codes(
            [0, 1, -1], categories=pd.Index([1, 2], dtype="Int64")
        )
    )
    numeric = pd.Series([1, None, 0], dtype="Int64")
    left, right = (numeric, cat) if reverse else (cat, numeric)
    assert_eq(
        op(cudf.from_pandas(left), cudf.from_pandas(right)), op(left, right)
    )


@pytest.mark.parametrize("dtype", ["int64", "Int64"])
@pytest.mark.parametrize("op", [operator.add, operator.mul])
def test_numeric_categorical_arithmetic_raises(dtype, op):
    numbers = pd.Series([1, 2], dtype=dtype)
    categories = pd.Series([1, 2], dtype="category")
    with pytest.raises(TypeError):
        op(numbers, categories)
    with cudf.option_context("mode.pandas_compatible", True):
        with pytest.raises(TypeError):
            op(cudf.from_pandas(numbers), cudf.from_pandas(categories))


@pytest.mark.parametrize("op", [operator.eq, operator.ne])
@pytest.mark.parametrize("categorical_left", [False, True])
@pytest.mark.parametrize(
    "dtype,missing",
    [
        ("int64", None),
        ("int64", "category"),
        ("Int64", "category"),
        ("Int64", "number"),
        ("int64[pyarrow]", "category"),
        ("int64[pyarrow]", "number"),
    ],
)
@pytest.mark.parametrize("distinguish", [False, True])
def test_numeric_categorical_comparison_missing(
    op, categorical_left, dtype, missing, distinguish
):
    with (
        pd.option_context("future.distinguish_nan_and_na", distinguish),
        cudf.option_context("mode.pandas_compatible", True),
    ):
        categories = pd.Series(
            pd.Categorical.from_codes(
                [0, -1 if missing == "category" else 0],
                categories=pd.Index([2**53 + 1], dtype="Int64"),
            )
        )
        numbers = pd.Series(
            [2**53, None if missing == "number" else 0], dtype=dtype
        )
        left, right = (
            (categories, numbers)
            if categorical_left
            else (numbers, categories)
        )
        lhs, rhs = cudf.from_pandas(left), cudf.from_pandas(right)
        try:
            expected = op(left, right)
        except TypeError:
            with pytest.raises(
                TypeError, match="boolean value of NA is ambiguous"
            ):
                op(lhs, rhs)
        else:
            assert_eq(op(lhs, rhs), expected)


@pytest.mark.parametrize(
    "dtype", ["Float64", "double[pyarrow]", "boolean", "bool[pyarrow]"]
)
def test_categorical_compare_missing_value(dtype):
    with pd.option_context("future.distinguish_nan_and_na", True):
        left = pd.Series(
            pd.Categorical.from_codes([0, 0], pd.Index([1], dtype="Int64"))
        )
        right = pd.Series([1, None], dtype=dtype)
        for lhs, rhs in (
            (left, right),
            (cudf.from_pandas(left), cudf.from_pandas(right)),
        ):
            with pytest.raises(
                TypeError, match="boolean value of NA is ambiguous"
            ):
                lhs == rhs


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 categorical broadcasting"
)
@pytest.mark.parametrize(
    "op", [operator.lt, operator.le, operator.gt, operator.ge]
)
@pytest.mark.parametrize("value", [1, None])
def test_ordered_categorical_series_broadcast(op, value):
    dtype = pd.CategoricalDtype([2, 1], ordered=True)
    frame = pd.DataFrame({"a": [2, 1]}, dtype=dtype)
    series = pd.Series([value], index=frame.columns, dtype=dtype)
    with cudf.option_context("mode.pandas_compatible", True):
        assert_eq(
            op(cudf.from_pandas(frame), cudf.from_pandas(series)),
            op(frame, series),
        )


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 categorical broadcasting"
)
@pytest.mark.parametrize("ordered", [True, False])
def test_numeric_ordered_categorical_series_broadcast_rejected(ordered):
    dtype = pd.CategoricalDtype([2, 1], ordered=ordered)
    frame = pd.DataFrame({"a": [2, 1]})
    series = pd.Series([1], index=frame.columns, dtype=dtype)
    with cudf.option_context("mode.pandas_compatible", True):
        with pytest.raises(TypeError):
            frame < series
        with pytest.raises(TypeError):
            cudf.from_pandas(frame) < cudf.from_pandas(series)


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 categorical broadcasting"
)
@pytest.mark.parametrize("op", [operator.eq, operator.ne])
def test_categorical_series_broadcast_mismatched_categories(op):
    frame = pd.DataFrame({"a": pd.Categorical([1, 2], categories=[1, 2])})
    series = pd.Series(pd.Categorical([1], categories=[1, 3]), index=["a"])
    with cudf.option_context("mode.pandas_compatible", True):
        for lhs, rhs in (
            (frame, series),
            (cudf.from_pandas(frame), cudf.from_pandas(series)),
        ):
            with pytest.raises(TypeError, match="Categoricals"):
                op(lhs, rhs)
            rhs.index = ["b"]
            with pytest.raises(ValueError):
                op(lhs, rhs)


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 nullable broadcasting"
)
@pytest.mark.parametrize("op", [operator.eq, operator.ne])
@pytest.mark.parametrize("categories", [[1, 2], [True, False]])
def test_categorical_frame_nullable_boolean_series(op, categories):
    frame = pd.DataFrame({"a": pd.Categorical([*categories, None])})
    series = pd.Series([True], dtype="boolean", index=["a"])
    with cudf.option_context("mode.pandas_compatible", True):
        assert_eq(
            op(cudf.from_pandas(frame), cudf.from_pandas(series)),
            op(frame, series),
        )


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
