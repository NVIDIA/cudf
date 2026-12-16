# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import warnings

import numpy as np
import pandas as pd
import pytest

from cudf.core._compat import PANDAS_GE_31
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


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 expansion warnings")
@pytest.mark.parametrize("empty", [True, False])
def test_multiindex_expansion_retry(empty):
    frame = pd.DataFrame(
        [[1]], columns=pd.MultiIndex.from_tuples([("a", "b")])
    )
    with pytest.warns(pd.errors.Pandas4Warning) as caught:
        if empty:
            frame = frame.iloc[:0]
            frame["new"] = np.array([], dtype=np.complex128)
        else:
            with pytest.raises(ValueError, match="Length of values"):
                frame["new"] = [1, 2]
    assert len(caught) == 1


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 expansion warnings")
def test_multiindex_assign_callback_on_pandas_frame():
    frame = pd.DataFrame(
        [[1]], columns=pd.MultiIndex.from_tuples([("a", "b")])
    )
    _slow_arg(frame)
    calls = []
    with warnings.catch_warnings(), pytest.raises(pd.errors.Pandas4Warning):
        warnings.simplefilter("error", pd.errors.Pandas4Warning)
        frame.assign(a=lambda df: calls.append(1) or 2, new=3)
    assert calls == [1]
