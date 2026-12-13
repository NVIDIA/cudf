# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import warnings

import numpy as np
import pandas as xpd
import pyarrow as pa
import pytest

import cudf
from cudf.core._compat import PANDAS_GE_31
from cudf.pandas import LOADED
from cudf.pandas.fast_slow_proxy import FallbackError
from cudf.testing import assert_eq

if not LOADED:
    raise ImportError("These tests must be run with cudf.pandas loaded")

pd = xpd._fsproxy_slow


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 retains EA metadata on expansion"
)
@pytest.mark.parametrize(
    "dtype",
    [
        pd.StringDtype(storage="python"),
        pd.StringDtype(storage="python", na_value=np.nan),
        pd.ArrowDtype(pa.string()),
    ],
)
def test_loc_expansion_retains_string_metadata(dtype, monkeypatch):
    expected = pd.Series(["a", "b", "c"], dtype=dtype)
    actual = xpd.Series(["a", "b", "c"], dtype=dtype)
    expected.loc[3] = "d"
    with monkeypatch.context() as context:
        context.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
        actual.loc[3] = "d"
    actual_frame = xpd.DataFrame({"a": actual.iloc[:3]})
    assert_eq(expected, actual._fsproxy_slow)
    expected_frame = pd.DataFrame({"a": expected.iloc[:3]})
    expected_frame.loc[3] = ["d"]
    with monkeypatch.context() as context:
        context.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
        actual_frame.loc[3] = ["d"]
    assert_eq(expected_frame, actual_frame._fsproxy_slow)


def test_loc_append_list_preserves_columns_and_validates_length(monkeypatch):
    actual = xpd.DataFrame({"a": [1], "b": ["one"]})
    expected = pd.DataFrame({"a": [1], "b": ["one"]})
    expected.loc[1] = [2, "two"]
    with monkeypatch.context() as context:
        context.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
        actual.loc[1] = [2, "two"]
        with pytest.raises(FallbackError) as err:
            actual.loc[2] = [3]
        assert isinstance(err.value.__cause__, ValueError)
        assert "mismatched columns" in str(err.value.__cause__)
    assert_eq(expected, actual._fsproxy_slow)
    with pytest.raises(ValueError, match="mismatched columns"):
        actual.loc[2] = [3]
    assert_eq(expected, actual._fsproxy_slow)


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 row expansion warnings"
)
@pytest.mark.parametrize(
    "missing",
    [pd.NaT, np.datetime64("NaT", "ns"), np.timedelta64("NaT", "ns")],
)
@pytest.mark.parametrize(
    "dtype", ["int64", "Int64", "Float64", "boolean", "int64[pyarrow]"]
)
def test_loc_row_expansion_backing_for_temporal_missing_value(dtype, missing):
    def expand(module):
        frame = module.DataFrame({"a": module.Series([1], dtype=dtype)})
        if module is xpd:
            assert isinstance(frame._fsproxy_wrapped, cudf.DataFrame)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            frame.loc[1] = [missing]
        if module is xpd:
            expected_type = (
                cudf.DataFrame if dtype == "int64[pyarrow]" else pd.DataFrame
            )
            assert isinstance(frame._fsproxy_wrapped, expected_type)
        return frame, [(w.category, str(w.message)) for w in caught]

    expected, expected_warnings = expand(pd)
    actual, actual_warnings = expand(xpd)
    assert_eq(expected, actual._fsproxy_slow)
    assert actual_warnings == expected_warnings


@pytest.mark.skipif(
    not PANDAS_GE_31,
    reason="pandas 3.1 supports partial boolean column expansion",
)
def test_loc_partial_boolean_expansion_keeps_object_nan():
    expected = pd.DataFrame(index=range(4))
    actual = xpd.DataFrame(index=range(4))
    expected.loc[[0, 1, 2], "data"] = [True, False, True]
    actual.loc[[0, 1, 2], "data"] = [True, False, True]
    assert isinstance(actual._fsproxy_wrapped, pd.DataFrame)
    result = actual._fsproxy_slow
    assert_eq(expected, result)
    assert result["data"].iloc[3] is np.nan


@pytest.mark.parametrize(
    "values,nrows,key",
    [
        ([True, False, True], 3, slice(None)),
        ([1, 2, 3], 4, [0, 1, 2]),
        (["a", "b", "c"], 3, slice(None)),
    ],
)
def test_loc_column_expansion_keeps_supported_gpu_cases(values, nrows, key):
    expected = pd.DataFrame(index=range(nrows))
    actual = xpd.DataFrame(index=range(nrows))
    expected.loc[key, "data"] = values
    actual.loc[key, "data"] = values
    assert isinstance(actual._fsproxy_wrapped, cudf.DataFrame)
    assert_eq(expected, actual._fsproxy_slow)


def test_loc_numpy_boolean_row_preserves_object_index():
    frames = [pd.DataFrame({"v": [1]}), xpd.DataFrame({"v": [1]})]
    for frame in frames:
        frame.loc[np.bool_(True)] = [4]
    assert_eq(frames[0], frames[1]._fsproxy_slow)


@pytest.mark.skipif(not PANDAS_GE_31, reason="New pandas 3.1 row expansion")
@pytest.mark.parametrize("index", [None, [], [1, 2, 3], pd.RangeIndex(3)])
def test_loc_empty_columns_new_row_stays_on_gpu(index, monkeypatch):
    expected = pd.DataFrame(index=index)
    actual = xpd.DataFrame(index=index)
    expected.loc[4] = 3
    with monkeypatch.context() as context:
        context.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
        actual.loc[4] = 3
    assert_eq(expected, actual._fsproxy_slow)


@pytest.mark.parametrize(
    "dtype,value", [("int64", 1.5), ("int8", 128), ("Int64", 1.5), ("bool", 3)]
)
def test_loc_expansion_warns_once(dtype, value):
    if not PANDAS_GE_31 and dtype in ("int8", "bool"):
        pytest.skip("pandas 3.1 expansion dtype promotion")
    values = [True, False] if dtype == "bool" else [1, 2]
    expected = pd.Series(values, dtype=dtype)
    actual = xpd.Series(values, dtype=dtype)

    def expand(obj):
        with warnings.catch_warnings(record=True) as records:
            warnings.simplefilter("always")
            obj.loc[2] = value
        return [(w.category, str(w.message)) for w in records]

    assert expand(expected) == expand(actual)
    backing = pd.Series if dtype == "bool" else cudf.Series
    assert isinstance(actual._fsproxy_wrapped, backing)
    assert_eq(expected, actual._fsproxy_slow)
