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


def _capture(call):
    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        result = call()
    return result, records


def _assert_warning_parity(expected, actual):
    assert [(x.category.__name__, str(x.message)) for x in actual] == [
        (x.category.__name__, str(x.message)) for x in expected
    ]
    assert all(x.filename == __file__ for x in actual)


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
    actual = cudf.from_pandas(expected)

    def expand(obj):
        # pandas probes float32 casts before retaining the float64 result.
        with np.errstate(over="ignore"):
            obj.loc[2] = value

    _, expected_warnings = _capture(lambda: expand(expected))
    _, actual_warnings = _capture(lambda: expand(actual))
    _assert_warning_parity(expected_warnings, actual_warnings)
    assert_eq(expected, actual)


@pytest.mark.parametrize("value", [3, 3.0, None])
def test_loc_expansion_compatible_values_are_quiet(value):
    expected = pd.Series([1, 2])
    actual = cudf.from_pandas(expected)

    def expand(obj):
        obj.loc[2] = value

    _, expected_warnings = _capture(lambda: expand(expected))
    _, actual_warnings = _capture(lambda: expand(actual))
    _assert_warning_parity(expected_warnings, actual_warnings)
    assert_eq(expected, actual)


def test_index_expansion_does_not_warn_about_data_dtype():
    expected = pd.Series([1, 2])
    actual = cudf.from_pandas(expected)

    def expand(obj):
        obj.loc[1.5] = 3

    _, expected_warnings = _capture(lambda: expand(expected))
    _, actual_warnings = _capture(lambda: expand(actual))
    _assert_warning_parity(expected_warnings, actual_warnings)
    assert_eq(expected, actual)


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


def test_loc_append_list_preserves_columns_and_validates_length():
    expected = pd.DataFrame({"a": [1], "b": ["one"]})
    actual = cudf.from_pandas(expected)
    for frame in (expected, actual):
        frame.loc[1] = [2, "two"]
        with pytest.raises(ValueError, match="mismatched columns"):
            frame.loc[2] = [3]
    assert_eq(expected, actual)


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
@pytest.mark.parametrize("frame", [False, True])
def test_loc_expansion_preserves_string_dtype(dtype, frame):
    expected = pd.Series(["a", "b", "c"], dtype=dtype)
    if frame:
        expected = expected.to_frame()
    actual = cudf.from_pandas(expected)
    for obj in (expected, actual):
        obj.loc[3] = ["d"] if frame else "d"
    assert_eq(expected, actual)
