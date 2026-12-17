# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pandas as xpd
import pytest

import cudf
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
