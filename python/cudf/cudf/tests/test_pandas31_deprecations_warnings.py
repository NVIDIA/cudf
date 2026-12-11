# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import warnings

import numpy as np
import pandas as pd
import pytest

import cudf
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


_METHODS = [
    ("DataFrame", name)
    for name in (
        "drop",
        "rename",
        "reset_index",
        "set_index",
        "dropna",
        "drop_duplicates",
        "sort_values",
        "sort_index",
        "eval",
    )
] + [
    ("Series", name)
    for name in (
        "drop",
        "rename",
        "reset_index",
        "dropna",
        "drop_duplicates",
        "sort_values",
        "sort_index",
    )
]


@pytest.mark.parametrize(
    "kind,method,inplace",
    [
        (kind, method, inplace)
        for kind, method in _METHODS
        for inplace in (None, False, True)
        if not (
            inplace is True
            and (
                method == "sort_values"
                or (kind == "Series" and method == "rename")
            )
        )
    ],
)
def test_inplace_argument_deprecation(kind, method, inplace):
    data = {"a": [3, 1, 2], "b": [30, 10, 20]}
    if kind == "Series":
        data = data["a"]
    expected = getattr(pd, kind)(data, index=["a", "b", "c"])
    actual = cudf.from_pandas(expected)
    kwargs = {} if inplace is None else {"inplace": inplace}
    if method == "drop":
        kwargs["index"] = "b"
    elif method == "rename":
        kwargs["columns" if kind == "DataFrame" else "index"] = (
            {"a": "renamed"} if kind == "DataFrame" else "renamed"
        )
    elif method == "reset_index":
        kwargs["drop"] = True
    elif method == "set_index":
        kwargs["keys"] = "a"
    elif method == "sort_values" and kind == "DataFrame":
        kwargs["by"] = "a"
    elif method == "eval":
        kwargs["expr"] = "result = a + 1"
    expected_result, expected_warnings = _capture(
        lambda: getattr(expected, method)(**kwargs)
    )
    actual_result, actual_warnings = _capture(
        lambda: getattr(actual, method)(**kwargs)
    )
    _assert_warning_parity(expected_warnings, actual_warnings)
    assert_eq(expected, actual)
    if method != "rename" or inplace is not True:
        assert_eq(expected_result, actual_result)


@pytest.mark.parametrize("kind", ["Series", "DataFrame"])
@pytest.mark.parametrize(
    "flag",
    [
        "infer_objects",
        "convert_string",
        "convert_integer",
        "convert_boolean",
        "convert_floating",
    ],
)
@pytest.mark.parametrize("value", [False, True])
def test_convert_dtypes_explicit_flags(kind, flag, value):
    data = [1, 2, None] if kind == "Series" else {"a": [1, 2, None]}
    expected = getattr(pd, kind)(data)
    actual = cudf.from_pandas(expected)
    expected_result, expected_warnings = _capture(
        lambda: expected.convert_dtypes(**{flag: value})
    )
    actual_result, actual_warnings = _capture(
        lambda: actual.convert_dtypes(**{flag: value})
    )
    _assert_warning_parity(expected_warnings, actual_warnings)
    assert_eq(expected_result, actual_result)


@pytest.mark.parametrize("kind", ["Series", "DataFrame"])
def test_convert_dtypes_default_has_no_deprecation(kind):
    data = [1, 2, None] if kind == "Series" else {"a": [1, 2, None]}
    expected = getattr(pd, kind)(data)
    actual = cudf.from_pandas(expected)
    expected_result, expected_warnings = _capture(expected.convert_dtypes)
    actual_result, actual_warnings = _capture(actual.convert_dtypes)
    _assert_warning_parity(expected_warnings, actual_warnings)
    assert_eq(expected_result, actual_result)


@pytest.mark.parametrize(
    "kwargs", [{"include": "all"}, {"exclude": ["int64"]}]
)
def test_series_describe_unused_dtype_filters(kwargs):
    expected = pd.Series([1.0, 2.0, 3.0])
    actual = cudf.from_pandas(expected)
    expected_result, expected_warnings = _capture(
        lambda: expected.describe(**kwargs)
    )
    actual_result, actual_warnings = _capture(
        lambda: actual.describe(**kwargs)
    )
    _assert_warning_parity(expected_warnings, actual_warnings)
    assert_eq(expected_result, actual_result)


@pytest.mark.parametrize("kind", ["Series", "DataFrame"])
@pytest.mark.parametrize(
    "method",
    [
        "mean",
        "min",
        "max",
        "median",
        "skew",
        "kurt",
        "std",
        "var",
        "sum",
        "prod",
    ],
)
@pytest.mark.parametrize("numeric_only", [None, 0, 1, np.bool_(True)])
def test_reduction_nonboolean_numeric_only(kind, method, numeric_only):
    data = [3.0, 1.0, 2.0, 4.0, 5.0]
    expected = getattr(pd, kind)(data if kind == "Series" else {"a": data})
    actual = cudf.from_pandas(expected)
    expected_result, expected_warnings = _capture(
        lambda: getattr(expected, method)(numeric_only=numeric_only)
    )
    actual_result, actual_warnings = _capture(
        lambda: getattr(actual, method)(numeric_only=numeric_only)
    )
    _assert_warning_parity(expected_warnings, actual_warnings)
    assert_eq(expected_result, actual_result)
