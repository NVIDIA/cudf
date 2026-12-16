# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


import numpy as np
import pandas as xpd
import pytest

from cudf.pandas import LOADED
from cudf.pandas.fast_slow_proxy import _State
from cudf.testing import assert_eq

if not LOADED:
    raise ImportError("These tests must be run with cudf.pandas loaded")

pd = xpd._fsproxy_slow


@pytest.mark.parametrize("box", ["frame", "series"])
@pytest.mark.parametrize("wrapped", [None, _State.FAST, _State.SLOW])
def test_pandas_byteorder_native_override_stays_on_gpu(
    box, wrapped, monkeypatch
):
    source = pd.Series(np.array([1, 256], dtype=">i4"), name="a")
    if box == "frame":
        source = source.to_frame()
    expected = pd.DataFrame(source, dtype="float64")
    if wrapped is not None:
        cls = xpd.DataFrame if isinstance(source, pd.DataFrame) else xpd.Series
        source = (
            cls(source)
            if wrapped is _State.FAST
            else cls._fsproxy_wrap(source, None)
        )
        assert source._fsproxy_state is wrapped
    monkeypatch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
    actual = xpd.DataFrame(source, dtype="float64")
    assert actual._fsproxy_state is _State.FAST
    assert_eq(actual._fsproxy_slow, expected)


@pytest.mark.parametrize("wrapped", [None, _State.FAST, _State.SLOW])
@pytest.mark.parametrize("columns", [["ok"], ["missing", "ok"], []])
def test_frame_projection_skips_non_native_column(
    wrapped, columns, monkeypatch
):
    source = pd.DataFrame(
        {"be": np.array([1, 256], dtype=">i4"), "ok": [2, 3]}
    )
    expected = pd.DataFrame(source, columns=columns)
    if wrapped is not None:
        cls = xpd.DataFrame if isinstance(source, pd.DataFrame) else xpd.Series
        source = (
            cls(source)
            if wrapped is _State.FAST
            else cls._fsproxy_wrap(source, None)
        )
        assert source._fsproxy_state is wrapped
    monkeypatch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
    actual = xpd.DataFrame(source, columns=columns)
    assert actual._fsproxy_state is _State.FAST
    assert_eq(actual._fsproxy_slow, expected)


@pytest.mark.parametrize("wrapped", [None, _State.FAST, _State.SLOW])
@pytest.mark.parametrize(
    "index,columns", [(None, ["b"]), ([10], ["b"]), (None, []), ([10], [])]
)
def test_frame_projection_skips_non_native_series(
    wrapped, index, columns, monkeypatch
):
    source = pd.Series(np.array([1, 256], dtype=">i4"), index=[4, 8], name="a")
    expected = pd.DataFrame(source, index=index, columns=columns)
    if wrapped is not None:
        cls = xpd.DataFrame if isinstance(source, pd.DataFrame) else xpd.Series
        source = (
            cls(source)
            if wrapped is _State.FAST
            else cls._fsproxy_wrap(source, None)
        )
        assert source._fsproxy_state is wrapped
    if index is not None and columns:
        # pandas pads the object column with NaN, which cuDF cannot store.
        monkeypatch.delenv("CUDF_PANDAS_FAIL_ON_FALLBACK", raising=False)
        actual = xpd.DataFrame(source, index=index, columns=columns)
        assert actual._fsproxy_state is _State.SLOW
    else:
        monkeypatch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
        actual = xpd.DataFrame(source, index=index, columns=columns)
        assert actual._fsproxy_state is _State.FAST
    assert_eq(actual._fsproxy_slow, expected)
