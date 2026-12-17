# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pickle
import sys

import numpy as np
import pandas as xpd
import pyarrow as pa
import pytest

from cudf.core._compat import PANDAS_GE_31
from cudf.pandas import LOADED
from cudf.testing import assert_eq

if not LOADED:
    raise ImportError("These tests must be run with cudf.pandas loaded")

pd = xpd._fsproxy_slow


@pytest.mark.skipif(not PANDAS_GE_31, reason="New pandas 3.1 block assignment")
@pytest.mark.parametrize("dtype", ["period[D]", "datetime64[ns, UTC]"])
@pytest.mark.parametrize("shape", [(2,), (2, 2), (2, 1)])
def test_datetimelike_iloc_ranges_match_pandas(dtype, shape):
    def wrap(values):
        if dtype == "period[D]":
            return pd.arrays.PeriodArray(values.ravel(), dtype=dtype).reshape(
                values.shape
            )
        return (
            pd.array(values.ravel().view("datetime64[ns]"))
            .tz_localize("UTC")
            .reshape(values.shape)
        )

    values = np.arange(12, dtype="int64").reshape(4, 3)
    replacement = np.arange(100, 100 + np.prod(shape), dtype="int64").reshape(
        shape
    )
    expected = pd.DataFrame(wrap(values))
    actual = xpd.DataFrame(wrap(values))
    for frame in (expected, actual):
        if len(shape) == 2:
            with pytest.raises(ValueError, match="shape mismatch"):
                frame.iloc[range(2), range(2)] = wrap(replacement)
        else:
            frame.iloc[range(2), range(2)] = wrap(replacement)
    assert_eq(expected, actual._fsproxy_slow)


@pytest.mark.parametrize("dtype", ["int64", "Int64"])
def test_numeric_iloc_ranges_keep_gpu_execution(monkeypatch, dtype):
    actual = xpd.DataFrame(np.arange(12).reshape(4, 3), dtype=dtype)
    with monkeypatch.context() as context:
        context.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
        actual.iloc[range(2), range(2)] = np.array([100, 101])
    expected = pd.DataFrame(np.arange(12).reshape(4, 3), dtype=dtype)
    expected.iloc[range(2), range(2)] = np.array([100, 101])
    assert_eq(expected, actual._fsproxy_slow)


@pytest.mark.parametrize("dtype", ["int64", "float64"])
@pytest.mark.parametrize("value", [None, np.nan, 100])
def test_scalar_iloc_ranges_keep_gpu_execution(monkeypatch, dtype, value):
    expected = pd.DataFrame(np.arange(12).reshape(4, 3).astype(dtype))
    actual = xpd.DataFrame(np.arange(12).reshape(4, 3).astype(dtype))
    expected.iloc[range(2), range(2)] = value
    with monkeypatch.context() as context:
        context.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
        actual.iloc[range(2), range(2)] = value
    assert_eq(expected, actual._fsproxy_slow)


@pytest.mark.parametrize("dtype", [object, "Int64"])
def test_iloc_ranges_missing_vector_on_gpu(monkeypatch, dtype):
    expected = pd.DataFrame(np.arange(12).reshape(4, 3))
    actual = xpd.DataFrame(np.arange(12).reshape(4, 3))
    replacement = pd.Series([None, 100], dtype=dtype)
    expected.iloc[range(2), range(2)] = replacement
    with monkeypatch.context() as context:
        context.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
        actual.iloc[range(2), range(2)] = replacement
    assert_eq(actual._fsproxy_slow, expected)


def test_scalar_iloc_with_no_columns_keeps_row_range_compact(monkeypatch):
    actual = xpd.DataFrame({"a": [1, 2]})
    with monkeypatch.context() as context:
        context.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
        actual.iloc[range(sys.maxsize + 1), []] = 0
    assert_eq(pd.DataFrame({"a": [1, 2]}), actual._fsproxy_slow)


def test_iloc_assignment_method_pickle_roundtrip():
    frame = xpd.DataFrame({"a": [1, 2]})
    assign = pickle.loads(pickle.dumps(type(frame.iloc).__setitem__))
    assign(frame.iloc, (0, 0), 10)
    assert_eq(frame, pd.DataFrame({"a": [10, 2]}))

    bound = pickle.loads(pickle.dumps(frame.iloc.__setitem__))
    bound((1, 0), 20)
    assert bound.__self__[1, 0] == 20


def test_iloc_failed_reverse_write_preserves_fallback_input():
    data = {"a": [1, 2], "b": [3.0, 4.0], "c": ["x", "y"]}
    expected = pd.DataFrame(data)
    actual = xpd.DataFrame(data)
    for frame in (expected, actual):
        with pytest.raises(ValueError):
            frame.iloc[::-1, :] = np.array([11, 22])
    assert_eq(expected, actual._fsproxy_slow)


def test_iloc_single_column_series_matches_pandas():
    expected = pd.DataFrame(np.arange(12).reshape(4, 3))
    actual = xpd.DataFrame(np.arange(12).reshape(4, 3))
    for module, frame in ((pd, expected), (xpd, actual)):
        value = module.Series([100, 101], index=["x", "y"])
        if PANDAS_GE_31:
            frame.iloc[[2, 0], [1]] = value
        else:
            with pytest.raises(ValueError):
                frame.iloc[[2, 0], [1]] = value
    assert_eq(expected, actual._fsproxy_slow)


def test_iloc_datetime_array_precision():
    values = np.arange(4).reshape(2, 2).astype("datetime64[s]")
    actual = xpd.DataFrame(values)
    replacement = pd.array(
        (np.arange(100, 104) * 10**9 + 1).astype("datetime64[ns]")
    ).reshape(2, 2)
    with pytest.raises(TypeError, match="Invalid value"):
        actual.iloc[[0, 1], [0, 1]] = replacement
    assert_eq(pd.DataFrame(values), actual._fsproxy_slow)


def test_iloc_cannot_write_datetime_into_string_column():
    for module in (pd, xpd):
        frame = module.DataFrame({"a": ["before", "after"]})
        with pytest.raises(TypeError, match="Invalid value"):
            frame.iloc[:, [0]] = module.DataFrame(
                {"a": module.to_datetime(["2024", "2025"])}
            )
        assert_eq(frame, pd.DataFrame({"a": ["before", "after"]}))


def test_iloc_ranges_mixed_replacement_stays_on_gpu(monkeypatch):
    expected = pd.DataFrame(np.arange(4).reshape(2, 2))
    actual = xpd.DataFrame(np.arange(4).reshape(2, 2))
    replacement = {"a": [10, 20], "b": [30.0, 40.0]}
    expected.iloc[range(2), range(2)] = pd.DataFrame(replacement)
    with monkeypatch.context() as context:
        context.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
        actual.iloc[range(2), range(2)] = xpd.DataFrame(replacement)
    assert_eq(actual._fsproxy_slow, expected)


@pytest.mark.parametrize("kind", ["datetime64", "timedelta64"])
def test_iloc_all_nat_in_arrow_string(monkeypatch, kind):
    dtype = pd.ArrowDtype(pa.string())
    expected = pd.Series(["a", "b"], dtype=dtype)
    actual = xpd.Series(["a", "b"], dtype=dtype)
    value = np.array(["NaT"], dtype=f"{kind}[ns]")
    expected.iloc[[0]] = value
    with monkeypatch.context() as context:
        context.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
        actual.iloc[[0]] = value
    assert_eq(actual._fsproxy_slow, expected)

    # pandas StringDtype rejects temporal arrays even when all entries are NaT.
    for module in (pd, xpd):
        strings = module.Series(["a", "b"], dtype="string[pyarrow]")
        with pytest.raises(TypeError, match="Invalid value"):
            strings.iloc[[0]] = value
