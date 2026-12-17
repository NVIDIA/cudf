# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import operator

import numpy as np
import pandas as xpd
import pytest

import cudf
from cudf.errors import MixedTypeError
from cudf.pandas import LOADED
from cudf.testing import assert_eq

if not LOADED:
    raise ImportError("These tests must be run with cudf.pandas loaded")

pd = xpd._fsproxy_slow


@pytest.mark.parametrize("values", [[0, 1, 2], [5, 3, 1], [], [5]])
@pytest.mark.parametrize("dtype", ["int32", "int64"])
@pytest.mark.parametrize("explicit_index", [False, True])
def test_set_index_signed_progression_matches_pandas(
    values, dtype, explicit_index
):
    expected = pd.DataFrame(
        {"key": pd.Series(values, dtype=dtype), "value": range(len(values))}
    )
    actual = xpd.DataFrame(expected)
    expected_key = (
        pd.Index(expected["key"], name="key") if explicit_index else "key"
    )
    actual_key = xpd.Index(expected_key) if explicit_index else "key"
    result = actual.set_index(actual_key)
    expected = expected.set_index(expected_key)
    assert isinstance(result._fsproxy_wrapped, cudf.DataFrame)
    assert result.index.dtype == expected.index.dtype
    assert result.index.to_numpy()._fsproxy_slow.dtype == expected.index.dtype
    assert result.index.values._fsproxy_slow.dtype == expected.index.dtype
    assert_eq(expected, result._fsproxy_slow)
    pd.testing.assert_index_equal(
        expected.index, result._fsproxy_slow.index, exact=True
    )


def test_set_index_boolean_target():
    data = {"key": [0, 1]}
    target = [True, False]
    expected = pd.DataFrame(data).set_index("key").index.get_indexer(target)
    actual = xpd.DataFrame(data).set_index("key").index.get_indexer(target)
    assert_eq(expected, actual)


@pytest.mark.parametrize("size", [0, 1])
def test_partial_append_preserves_unselected_boolean_column(monkeypatch, size):
    expected = pd.DataFrame(
        {
            "x": pd.Series([1.0] * size, dtype=float),
            "y": pd.Series([True] * size, dtype=bool),
        }
    )
    result = xpd.DataFrame(expected.copy())
    expected.loc[size, "x"] = 2.0
    with monkeypatch.context() as context:
        context.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
        result.loc[size, "x"] = 2.0
        assert isinstance(result._fsproxy_wrapped, cudf.DataFrame)
        assert result["y"].dtype == expected["y"].dtype
        assert pd.isna(result["y"].iloc[size])
        pd.testing.assert_series_equal(
            result.dtypes._fsproxy_slow, expected.dtypes
        )
        if size:
            pd.testing.assert_series_equal(
                result["y"].eq(True)._fsproxy_slow, expected["y"].eq(True)
            )
            pd.testing.assert_series_equal(
                result["y"].astype(bool)._fsproxy_slow,
                expected["y"].astype(bool),
            )
            pd.testing.assert_frame_equal(
                result.select_dtypes(include="object")._fsproxy_slow,
                expected.select_dtypes(include="object"),
            )
    pd.testing.assert_frame_equal(result._fsproxy_slow, expected)


def _check_partial_append_boolean_op(monkeypatch, op, right):
    actual = xpd.DataFrame({"x": [1.0, 2.0], "y": [True, False]})
    left = pd.Series([True, False, np.nan], dtype=object, name="y")
    other = xpd.Series(right) if isinstance(right, pd.Series) else right
    with monkeypatch.context() as context:
        context.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
        actual.loc[2, "x"] = 3.0
        forward = op(actual["y"], other)
        reverse = op(other, actual["y"])
    pd.testing.assert_series_equal(forward._fsproxy_slow, op(left, right))
    pd.testing.assert_series_equal(reverse._fsproxy_slow, op(right, left))


@pytest.mark.parametrize("op", [operator.and_, operator.or_, operator.xor])
@pytest.mark.parametrize("dtype", [None, "bool", "boolean", "bool[pyarrow]"])
def test_partial_append_boolean_logical_ops(monkeypatch, op, dtype):
    right = (
        True if dtype is None else pd.Series([True, False, True], dtype=dtype)
    )
    _check_partial_append_boolean_op(monkeypatch, op, right)


@pytest.mark.parametrize("op", [operator.eq, operator.ne])
@pytest.mark.parametrize(
    "dtype", ["boolean", "bool[pyarrow]", "Int64", "Float64", "int64[pyarrow]"]
)
def test_partial_append_boolean_comparison(monkeypatch, op, dtype):
    # The two operands have missing values in different rows.
    values = [True, None, False] if dtype.startswith("bool") else [1, None, 0]
    right = pd.Series(values, dtype=dtype)
    _check_partial_append_boolean_op(monkeypatch, op, right)


@pytest.mark.parametrize("value", [np.nan, np.float32(np.nan)])
def test_partial_append_boolean_missing_assignment(monkeypatch, value):
    actual = xpd.DataFrame({"x": [1.0, 2.0], "y": [True, False]})
    expected = pd.Series([True, False, np.nan], dtype=object, name="y")
    expected.loc[1] = value
    with monkeypatch.context() as context:
        context.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
        actual.loc[2, "x"] = 3.0
        assert np.isnan(actual.y.where(actual.x > 1).iloc[0])
        assert np.isnan(actual[["y"]].mask(actual.x < 2).iloc[0, 0])
        actual.loc[1, "y"] = value
        masked = actual.y.where(actual.x > 1, value)
    pd.testing.assert_series_equal(
        masked._fsproxy_slow, expected.where([False, True, True], value)
    )
    pd.testing.assert_series_equal(actual.y._fsproxy_slow, expected)


def test_partial_append_boolean_inplace_where_integer(monkeypatch):
    frame = xpd.DataFrame({"x": [1.0, 2.0], "y": [True, False]})
    with monkeypatch.context() as context:
        context.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
        frame.loc[2, "x"] = 3.0
        series = frame["y"].copy()
    series.where([False, True, True], [7, 8, 9], inplace=True)
    expected = pd.Series([7, False, np.nan], dtype=object, name="y")
    pd.testing.assert_series_equal(series._fsproxy_slow, expected)


@pytest.mark.parametrize("value", [None, pd.NA, pd.NaT])
@pytest.mark.parametrize("operation", ["where", "mask", "loc"])
def test_partial_append_boolean_explicit_missing(
    monkeypatch, value, operation
):
    actual = xpd.DataFrame({"x": [1.0, 2.0], "y": [True, False]})
    with monkeypatch.context() as context:
        context.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
        actual.loc[2, "x"] = 3.0

    def replace(frame):
        if operation == "loc":
            frame.loc[0, "y"] = value
            return frame["y"]
        if operation == "mask":
            return frame[["y"]].mask(frame.x < 2, value)["y"]
        return frame.y.where(frame.x > 1, value)

    with pytest.raises(MixedTypeError, match="requires object storage"):
        replace(actual._fsproxy_wrapped)
    result = replace(actual)
    assert result.iloc[0] is value
    assert result._fsproxy_slow.iloc[0] is value
    assert np.isnan(result.iloc[2])
