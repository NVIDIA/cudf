# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import warnings

import pandas as xpd
import pytest

import cudf
from cudf.pandas import LOADED
from cudf.testing import assert_eq

if not LOADED:
    raise ImportError("These tests must be run with cudf.pandas loaded")

pd = xpd._fsproxy_slow


def _capture(call):
    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        result = call()
    return result, [
        (record.category.__name__, str(record.message)) for record in records
    ]


@pytest.mark.parametrize(
    "method,kwargs,fast",
    [
        ("drop", {"index": 1, "inplace": False}, True),
        ("dropna", {"inplace": True}, True),
        ("sort_values", {"inplace": True}, False),
        ("rename", {"index": "renamed", "inplace": True}, False),
    ],
)
def test_inplace_warns_once_on_gpu_and_fallback(method, kwargs, fast):
    expected = pd.Series([3, 1, 2])
    actual = xpd.Series([3, 1, 2])
    expected_result, expected_warnings = _capture(
        lambda: getattr(expected, method)(**kwargs)
    )
    actual_result, actual_warnings = _capture(
        lambda: getattr(actual, method)(**kwargs)
    )
    assert expected_warnings == actual_warnings
    if fast:
        assert isinstance(actual._fsproxy_wrapped, cudf.Series)
    assert_eq(expected, actual._fsproxy_slow)
    assert_eq(
        expected_result,
        actual_result._fsproxy_slow
        if hasattr(actual_result, "_fsproxy_slow")
        else actual_result,
    )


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
def test_convert_dtypes_explicit_flag_warns_once(flag):
    expected = pd.Series([1, 2, 3])
    actual = xpd.Series([1, 2, 3])
    expected_result, expected_warnings = _capture(
        lambda: expected.convert_dtypes(**{flag: False})
    )
    actual_result, actual_warnings = _capture(
        lambda: actual.convert_dtypes(**{flag: False})
    )
    assert expected_warnings == actual_warnings
    assert isinstance(actual_result._fsproxy_wrapped, cudf.Series)
    assert_eq(expected_result, actual_result._fsproxy_slow)


def test_numeric_only_and_describe_warn_once(monkeypatch):
    expected = pd.Series([1.0, 2.0, 3.0])
    actual = xpd.Series([1.0, 2.0, 3.0])
    expected_result, expected_warnings = _capture(
        lambda: expected.sum(numeric_only=None)
    )
    with monkeypatch.context() as patch:
        patch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
        actual_result, actual_warnings = _capture(
            lambda: actual.sum(numeric_only=None)
        )
    assert expected_warnings == actual_warnings
    assert_eq(expected_result, actual_result)
    expected_result, expected_warnings = _capture(
        lambda: expected.describe(include="all")
    )
    actual_result, actual_warnings = _capture(
        lambda: actual.describe(include="all")
    )
    assert expected_warnings == actual_warnings
    assert isinstance(actual_result._fsproxy_wrapped, cudf.Series)
    assert_eq(expected_result, actual_result._fsproxy_slow)
