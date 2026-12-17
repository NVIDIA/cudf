# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


import numpy as np
import pandas as xpd
import pytest

from cudf.pandas import LOADED
from cudf.pandas.fast_slow_proxy import FallbackError, _State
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


@pytest.mark.parametrize("box", ["series", "frame"])
@pytest.mark.parametrize("kwargs", [{"columns": ["a"]}, {"dtype": "float64"}])
def test_constructor_respects_transfer_block(box, kwargs, monkeypatch):
    source = xpd.Series([1, 256], name="a")
    if box == "frame":
        source = source.to_frame()
    source.force_state(_State.SLOW)
    original = source._fsproxy_wrapped
    with monkeypatch.context() as context:
        context.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
        with pytest.raises(
            FallbackError, match="Slow-to-fast transfer is blocked"
        ):
            xpd.DataFrame(source, **kwargs)
    monkeypatch.delenv("CUDF_PANDAS_FAIL_ON_FALLBACK", raising=False)
    result = xpd.DataFrame(source, **kwargs)
    assert result._fsproxy_state is _State.SLOW
    assert source._fsproxy_wrapped is original
    pd.testing.assert_frame_equal(
        result._fsproxy_slow, pd.DataFrame(original, **kwargs)
    )


@pytest.mark.parametrize("box", ["frame", "series"])
@pytest.mark.parametrize(
    "rows,dtype", [([0], "int64"), ([1], "int64"), ([0, 1], "float64")]
)
@pytest.mark.parametrize("wrapped", [None, _State.FAST, _State.SLOW])
def test_pandas_non_native_rows_selected_before_cast(
    rows, dtype, box, wrapped, monkeypatch
):
    source = pd.Series(np.array([1.0, np.nan], dtype=">f8"))
    if box == "frame":
        source = source.to_frame()
    actual = source
    if wrapped is not None:
        cls = xpd.DataFrame if box == "frame" else xpd.Series
        actual = (
            cls(source)
            if wrapped is _State.FAST
            else cls._fsproxy_wrap(source, None)
        )
        assert actual._fsproxy_state is wrapped
    kwargs = {"index": rows, "dtype": dtype}
    # pandas' row selection on a non-native buffer can raise before the cast.
    try:
        expected = pd.DataFrame(source, **kwargs)
    except ValueError as err:
        with pytest.raises(type(err)) as caught:
            xpd.DataFrame(actual, **kwargs)
        assert str(caught.value) == str(err)
    else:
        monkeypatch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
        assert_eq(xpd.DataFrame(actual, **kwargs)._fsproxy_slow, expected)


@pytest.mark.parametrize("wrapped", [False, True])
def test_pandas_named_series_cast_before_row_selection(wrapped, monkeypatch):
    monkeypatch.delenv("CUDF_PANDAS_FAIL_ON_FALLBACK", raising=False)
    source = pd.Series(["1", "invalid"], name="a")
    kwargs = {"index": [0], "dtype": "int64"}
    with pytest.raises(ValueError):
        pd.DataFrame(source, **kwargs)
    if wrapped:
        source = xpd.Series(source)
    with pytest.raises(ValueError):
        xpd.DataFrame(source, **kwargs)


def test_projection_skips_cast_before_reindex(monkeypatch):
    source = pd.Series(["invalid"], name="a")
    kwargs = {"columns": [], "index": [0], "dtype": "int64"}
    expected = pd.DataFrame(source, **kwargs)
    series = xpd.Series(source)
    monkeypatch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
    actual = xpd.DataFrame(series, **kwargs)
    assert_eq(actual._fsproxy_slow, expected)
