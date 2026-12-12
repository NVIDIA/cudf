# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import warnings

import pandas as xpd
import pytest

import cudf
from cudf.core._compat import PANDAS_GE_31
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
    "dtype,value", [("int64", 1.5), ("int8", 128), ("Int64", 1.5)]
)
def test_loc_expansion_warns_once_on_gpu(dtype, value):
    if not PANDAS_GE_31 and dtype == "int8":
        pytest.skip("pandas 3.1 widens expanded integer Series to int64")
    expected = pd.Series([1, 2], dtype=dtype)
    actual = xpd.Series([1, 2], dtype=dtype)

    def expand(obj):
        obj.loc[2] = value

    _, expected_warnings = _capture(lambda: expand(expected))
    _, actual_warnings = _capture(lambda: expand(actual))
    assert expected_warnings == actual_warnings
    assert [category for category, _ in actual_warnings] == (
        ["Pandas4Warning"] if PANDAS_GE_31 else []
    )
    assert isinstance(actual._fsproxy_wrapped, cudf.Series)
    assert_eq(expected, actual._fsproxy_slow)


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 expansion deprecation"
)
def test_loc_boolean_promotion_uses_object_fallback():
    expected = pd.Series([True, False])
    actual = xpd.Series([True, False])

    def expand(obj):
        obj.loc[2] = 3

    _, expected_warnings = _capture(lambda: expand(expected))
    _, actual_warnings = _capture(lambda: expand(actual))
    assert expected_warnings == actual_warnings
    assert isinstance(actual._fsproxy_wrapped, pd.Series)
    assert actual._fsproxy_slow.dtype == object
    assert_eq(expected, actual._fsproxy_slow)
