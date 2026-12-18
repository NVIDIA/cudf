# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import warnings

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

import cudf
from cudf.core._compat import PANDAS_GE_31
from cudf.testing import assert_eq


def _assert_loc_expansion(expected, key, value):
    actual = cudf.from_pandas(expected)

    def expand(obj):
        # pandas probes float32 casts before retaining the float64 result.
        with (
            warnings.catch_warnings(record=True) as records,
            np.errstate(over="ignore"),
        ):
            warnings.simplefilter("always")
            obj.loc[key] = value
        assert all(w.filename == __file__ for w in records)
        return [(w.category, str(w.message)) for w in records]

    assert expand(expected) == expand(actual)
    assert_eq(expected, actual)


@pytest.mark.parametrize(
    "dtype,value",
    [
        ("int64", 1.5),
        ("int8", 128),
        ("float32", 1e40),
        ("Int64", 1.5),
        (pd.ArrowDtype(pa.int64()), 1.5),
    ],
)
@pytest.mark.parametrize("kind", ["Series", "DataFrame"])
@pytest.mark.parametrize("nullable_input", [False, True])
def test_loc_expansion_dtype_promotion_warning(
    dtype, value, kind, nullable_input
):
    if not PANDAS_GE_31 and kind == "Series" and dtype == "int8":
        pytest.skip("pandas 3.1 widens expanded integer Series to int64")
    if nullable_input and dtype in ("int64", "int8"):
        pytest.skip("NumPy integer series require non-null input")
    series = pd.Series([1, None if nullable_input else 2], dtype=dtype)
    expected = series if kind == "Series" else series.to_frame("a")
    _assert_loc_expansion(expected, 2, value)


@pytest.mark.parametrize("key,value", [(2, 3), (2, 3.0), (2, None), (1.5, 3)])
def test_loc_expansion_compatible_values_are_quiet(key, value):
    _assert_loc_expansion(pd.Series([1, 2]), key, value)


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 expansion deprecation"
)
def test_expansion_warning_as_error_preserves_frame():
    actual = cudf.DataFrame({"a": [1.0, 2.0], "b": [1, 2]})
    original = actual.copy(deep=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error", pd.errors.Pandas4Warning)
        with pytest.raises(
            pd.errors.Pandas4Warning, match="incompatible dtype"
        ):
            actual.loc[2] = 1.5
    assert_eq(original, actual)


@pytest.mark.parametrize("key", ["a", ["a"], ["b"]])
def test_loc_append_partial_row(key):
    expected = pd.DataFrame({"a": [1], "b": [2]})
    actual = cudf.from_pandas(expected)
    expected.loc[1, key] = 3
    actual.loc[1, key] = 3
    assert all(len(col) == len(actual.index) for col in actual._columns)
    assert_eq(expected, actual)


@pytest.mark.parametrize("values", [[1, 2], (1, 2.5), [1, "two"]])
def test_empty_frame_first_list_row_infers_dtypes(values):
    expected = pd.DataFrame(
        {k: pd.Series([], dtype="float64") for k in ("a", "b")}
    )
    _assert_loc_expansion(expected, 0, values)


@pytest.mark.parametrize("value", [1.0, 1.5])
def test_empty_integer_column_first_float_row(value):
    expected = pd.DataFrame({"x": pd.Series([], dtype="int64")})
    _assert_loc_expansion(expected, 0, [value])


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 dtype inference")
def test_loc_expansion_preserves_unrepresentable_float():
    source = cudf.Series([1], dtype="float32")
    with pytest.warns(pd.errors.Pandas4Warning):
        source.loc[1] = 100000001.0
    assert source.dtype == np.dtype("float64")
    assert source.loc[1] == 100000001.0


@pytest.mark.skipif(not PANDAS_GE_31, reason="New pandas 3.1 row expansion")
@pytest.mark.parametrize("index", [None, [], [1, 2, 3], pd.RangeIndex(3)])
@pytest.mark.parametrize("two_axes", [False, True])
def test_loc_empty_columns_new_row(index, two_axes):
    key = (4, slice(None)) if two_axes else 4
    _assert_loc_expansion(pd.DataFrame(index=index), key, 3)


@pytest.mark.skipif(
    not PANDAS_GE_31,
    reason="pandas 3.1 retains string EA metadata on expansion",
)
@pytest.mark.parametrize(
    "dtype",
    [
        pd.StringDtype(storage=storage, na_value=na_value)
        for storage in ("python", "pyarrow")
        for na_value in (pd.NA, np.nan)
    ]
    + [pd.ArrowDtype(pa.string())],
)
def test_loc_expansion_preserves_string_dtype(dtype):
    source = pd.Series(["a", None, "b"], dtype=dtype)
    _assert_loc_expansion(source.to_frame(), 3, ["c"])
    _assert_loc_expansion(source, 3, "c")


def test_loc_append_list_preserves_columns_and_validates_length():
    expected = pd.DataFrame({"a": [1], "b": ["one"]})
    actual = cudf.from_pandas(expected)
    for frame in (expected, actual):
        frame.loc[1] = [2, "two"]
        with pytest.raises(ValueError, match="mismatched columns"):
            frame.loc[2] = [3]
    assert_eq(expected, actual)
