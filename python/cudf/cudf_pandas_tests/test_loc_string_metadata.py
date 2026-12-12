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
