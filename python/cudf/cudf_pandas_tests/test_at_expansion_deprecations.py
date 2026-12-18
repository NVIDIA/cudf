# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import warnings

import numpy as np
import pandas as pd
import pytest

from cudf.core._compat import PANDAS_GE_31
from cudf.pandas.fast_slow_proxy import _slow_arg, _State
from cudf.pandas.module_accelerator import disable_module_accelerator


@pytest.mark.parametrize(
    "kind",
    [
        "series",
        "multiindex",
        "dataframe",
        "duplicate",
        "nested",
        "wide",
        "wide_frame",
    ],
)
def test_at_expansion_warns_once_before_fallback(kind):
    def make_frame():
        if kind == "nested":
            return pd.Series([1, 2], index=[0, 1]), ((0, 1),), 9
        if kind == "wide_frame":
            return (
                pd.DataFrame({"a": [1]}, index=pd.Index([0], dtype="int8")),
                (np.uint64(2**63 + 1), "a"),
                9,
            )
        if kind == "wide":
            return (
                pd.Series([1], index=pd.Index([0], dtype="int8")),
                np.uint64(2**63 + 1),
                9,
            )
        if kind == "duplicate":
            index = pd.MultiIndex.from_tuples([("x", 0), ("x", 0)])
            return (
                pd.DataFrame({"a": [1, 2]}, index=index),
                (slice(None), "b"),
                9,
            )
        if kind == "dataframe":
            return pd.DataFrame({"a": [1, 2]}), (2, "a"), "x"
        if kind == "multiindex":
            index = pd.MultiIndex.from_tuples([("a", 1), ("a", 2)])
            return pd.Series([1, 2], index=index), ("b", 1), 3
        return pd.Series([1, 2]), 2, "x"

    def insert(frame, key, value):
        try:
            frame.at[key] = value
        except (pd.errors.IndexingError, TypeError, ValueError) as error:
            return type(error), str(error)
        return None

    with (
        disable_module_accelerator(),
        warnings.catch_warnings(record=True) as expected_warnings,
    ):
        warnings.simplefilter("always")
        expected, key, value = make_frame()
        expected_error = insert(expected, key, value)
    with warnings.catch_warnings(record=True) as actual_warnings:
        warnings.simplefilter("always")
        actual, key, value = make_frame()
        actual_error = insert(actual, key, value)
    assert actual_error == expected_error
    assert [
        (warning.category, str(warning.message)) for warning in actual_warnings
    ] == [
        (warning.category, str(warning.message))
        for warning in expected_warnings
    ]
    with disable_module_accelerator():
        if kind in {"dataframe", "duplicate", "wide_frame"}:
            pd.testing.assert_frame_equal(_slow_arg(actual), expected)
        else:
            pd.testing.assert_series_equal(_slow_arg(actual), expected)


@pytest.mark.parametrize("kind", ["series", "dataframe"])
def test_supported_at_expansion_runs_on_gpu(kind, monkeypatch):
    actual = pd.Series([1]) if kind == "series" else pd.DataFrame({"a": [1]})
    key = 1 if kind == "series" else (1, "a")
    with (
        monkeypatch.context() as patch,
        warnings.catch_warnings(record=True) as actual_warnings,
    ):
        patch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
        warnings.simplefilter("always")
        actual.at[key] = 2
    assert actual._fsproxy_state is _State.FAST
    assert len(actual_warnings) == int(PANDAS_GE_31)
    assert actual.at[key] == 2


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 expansion warnings")
@pytest.mark.parametrize("raises", [True, False])
def test_at_expansion_warning_hook_runs_once(monkeypatch, raises):
    def assign():
        obj = pd.DataFrame({"a": [10]})
        calls = []

        def callback(message, *args, **kwargs):
            calls.append(str(message))
            if raises:
                raise RuntimeError("callback")
            obj["a"] = ["x"]

        with warnings.catch_warnings(), monkeypatch.context() as m:
            warnings.simplefilter("always")
            m.setattr(warnings, "showwarning", callback)
            if raises:
                with pytest.raises(RuntimeError, match="callback"):
                    obj.at[1, "a"] = 20
            else:
                with pytest.raises(TypeError, match="Invalid value"):
                    obj.at[1, "a"] = 20
        return calls, obj

    with disable_module_accelerator():
        expected_calls, expected = assign()
    calls, obj = assign()
    assert calls == expected_calls
    with disable_module_accelerator():
        pd.testing.assert_frame_equal(_slow_arg(obj), expected)


def test_at_expansion_strict_fallback_error(monkeypatch):
    from cudf.pandas.fast_slow_proxy import FallbackError

    obj = pd.Series([1])
    with monkeypatch.context() as m:
        m.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
        with pytest.raises(FallbackError) as err:
            obj.at[0] = "x"
    assert isinstance(err.value.__cause__, TypeError)


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 expansion warnings")
def test_at_debug_warning_before_write(monkeypatch):
    obj = pd.Series([1, 2])
    monkeypatch.setenv("CUDF_PANDAS_DEBUGGING", "1")
    with pytest.warns(pd.errors.Pandas4Warning) as caught:
        obj.at[2] = 9
    assert len(caught) == 1
    assert _slow_arg(obj).tolist() == [1, 2, 9]


def test_at_expansion_wide_unsigned_label_strict(monkeypatch):
    from cudf.pandas.fast_slow_proxy import FallbackError

    key = np.uint64(2**63)
    obj = pd.Series([1], index=pd.Index([0], dtype="int8"))
    with monkeypatch.context() as patch:
        patch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
        with pytest.raises(FallbackError):
            obj.at[key] = 9
    with disable_module_accelerator():
        expected = pd.Series([1], index=pd.Index([0], dtype="int8"))
        pd.testing.assert_series_equal(_slow_arg(obj), expected)
        # Only pandas can represent the resulting mixed object index.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            expected.at[key] = 9
        assert expected.index.dtype == np.dtype("object")
