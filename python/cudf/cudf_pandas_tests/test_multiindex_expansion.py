# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import warnings

import pandas as pd
import pytest

from cudf.pandas.fast_slow_proxy import _slow_arg
from cudf.pandas.module_accelerator import disable_module_accelerator


@pytest.mark.parametrize("operation", ["setitem", "insert", "assign"])
def test_multiindex_expansion_warns_once_before_fallback(operation):
    def expand():
        frame = pd.DataFrame(
            [[1]], columns=pd.MultiIndex.from_tuples([("a", "b")])
        )
        if operation == "setitem":
            frame["new"] = [1 + 2j]
        elif operation == "insert":
            frame.insert(1, "new", [1 + 2j])
        else:
            calls = []

            def callback(df):
                calls.append(1)
                return 2

            frame = frame.assign(a=callback, new=[1 + 2j])
            assert calls == [1]
        return frame

    with (
        disable_module_accelerator(),
        warnings.catch_warnings(record=True) as expected_warnings,
    ):
        warnings.simplefilter("always")
        expected = expand()
    with warnings.catch_warnings(record=True) as actual_warnings:
        warnings.simplefilter("always")
        actual = expand()
    assert [
        (warning.category, str(warning.message)) for warning in actual_warnings
    ] == [
        (warning.category, str(warning.message))
        for warning in expected_warnings
    ]
    with disable_module_accelerator():
        pd.testing.assert_frame_equal(_slow_arg(actual), expected)


@pytest.mark.parametrize("operation", ["assign", "insert", "setitem"])
def test_multiindex_numeric_expansion_on_gpu(monkeypatch, operation):
    def expand():
        frame = pd.DataFrame(
            [[1]], columns=pd.MultiIndex.from_tuples([("a", "b")])
        )
        calls = []

        def callback(df):
            calls.append(1)
            return 2

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            if operation == "assign":
                frame = frame.assign(a=callback, new=3)
            elif operation == "insert":
                frame.insert(1, "new", 3)
            else:
                frame["new"] = 3
        return frame, calls, [str(w.message) for w in caught]

    with disable_module_accelerator():
        expected, calls, reference = expand()
    with monkeypatch.context() as m:
        m.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
        actual, actual_calls, caught = expand()
    assert actual_calls == calls
    assert caught == reference
    with disable_module_accelerator():
        pd.testing.assert_frame_equal(_slow_arg(actual), expected)
