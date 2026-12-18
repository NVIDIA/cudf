# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pandas as xpd
import pytest

from cudf.pandas.fast_slow_proxy import _State

pd = xpd._fsproxy_slow


@pytest.mark.parametrize(
    "method,args",
    [("split", ()), ("rsplit", ()), ("findall", ("[a-z]+",)), ("isdigit", ())],
)
def test_non_null_inferred_strings_stay_on_gpu(method, args):
    values = ["123", "foo bar", "abc", ""]
    expected = getattr(pd.Series(values, dtype="str").str, method)(*args)
    result = getattr(xpd.Series(values, dtype="str").str, method)(*args)
    assert result._fsproxy_state is _State.FAST
    pd.testing.assert_series_equal(result.as_cpu_object(), expected)


@pytest.mark.parametrize(
    "dtype", ["Float32", "Float64", "float64", "double[pyarrow]"]
)
@pytest.mark.parametrize("target", ["string", "str"])
def test_float_to_string_preserves_missing_mask(dtype, target, monkeypatch):
    with pd.option_context("future.distinguish_nan_and_na", True):
        source = pd.Series([1.5, float("nan"), None], dtype=dtype)
        expected = source.astype(target)
        monkeypatch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
        result = xpd.Series(source).astype(target)
    pd.testing.assert_series_equal(result.as_cpu_object(), expected)


def test_object_string_fillna_preserves_pandas_na():
    values = ["1", None]
    result = xpd.Series(values, dtype=object).fillna(pd.NA)
    expected = pd.Series(values, dtype=object).fillna(pd.NA)
    assert result._fsproxy_state is _State.SLOW
    assert result.as_cpu_object().iloc[1] is pd.NA
    pd.testing.assert_series_equal(result.as_cpu_object(), expected)


@pytest.mark.parametrize("brackets", [False, True])
@pytest.mark.parametrize("values", [["a b", "c d"], ["a b", "c"]])
def test_list_string_indexing(brackets, values):
    fast = xpd.Series(values, dtype="str").str.split().str
    slow = pd.Series(values, dtype="str").str.split().str
    if brackets:
        result, expected = fast[1], slow[1]
    else:
        result, expected = fast.get(1), slow.get(1)
    if values[-1] == "c d":
        assert result._fsproxy_state is _State.FAST
    pd.testing.assert_series_equal(result.as_cpu_object(), expected)


@pytest.mark.parametrize("values", [["aab", "b"], ["aab", "b", None]])
def test_object_string_count_stays_on_gpu(values):
    result = xpd.Series(values, dtype=object).str.count("a")
    expected = pd.Series(values, dtype=object).str.count("a")
    assert result._fsproxy_state is _State.FAST
    pd.testing.assert_series_equal(result.as_cpu_object(), expected)


def test_arrow_unicode_isdigit_stays_on_gpu():
    values = ["élan", "α", "123", "¼", "\U000104a0", "1\n", "", None]
    result = xpd.Series(values, dtype="string[pyarrow]").str.isdigit()
    expected = pd.Series(values, dtype="string[pyarrow]").str.isdigit()
    assert result._fsproxy_state is _State.FAST
    pd.testing.assert_series_equal(result.as_cpu_object(), expected)
