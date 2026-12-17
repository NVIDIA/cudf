# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


import threading

import numpy as np
import pandas as xpd
import pytest

from cudf.pandas import LOADED
from cudf.pandas.fast_slow_proxy import FallbackError, _State
from cudf.pandas.module_accelerator import disable_module_accelerator
from cudf.testing import assert_eq

if not LOADED:
    raise ImportError("These tests must be run with cudf.pandas loaded")

pd = xpd._fsproxy_slow


@pytest.mark.parametrize(
    "method",
    [
        "all",
        "any",
        "count",
        "max",
        "mean",
        "median",
        "min",
        "prod",
        "std",
        "sum",
        "var",
    ],
)
def test_frequency_bearing_series_reduction(monkeypatch, method):
    labels = pd.date_range("2024-01-01", periods=4)
    values = pd.Series(range(4), index=labels)
    empty = values.iloc[:0]
    # Unbound calls with real pandas receivers use the pandas fallback.
    with monkeypatch.context() as patch:
        patch.delenv("CUDF_PANDAS_FAIL_ON_FALLBACK", raising=False)
        assert xpd.Series.apply(values, method) == values.apply(method)
        result = xpd.Series.apply(empty, method)
    pd.testing.assert_series_equal(result._fsproxy_slow, empty.apply(method))

    monkeypatch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
    series = xpd.Series._fsproxy_wrap(values, None)
    result = getattr(series, method)()
    assert_eq(result, getattr(values, method)())
    assert series.apply(method) == result
    assert series._fsproxy_state is _State.SLOW
    assert series._fsproxy_wrapped.index.freq == labels.freq
    result = xpd.Series._fsproxy_wrap(empty, None).apply(method)
    pd.testing.assert_series_equal(result._fsproxy_slow, empty.apply(method))


@pytest.mark.parametrize("kind", ["Index", "Series", "DataFrame"])
@pytest.mark.parametrize("tz", [None, "US/Eastern"])
def test_frequency_bearing_pandas_proxy_explicit_gpu_transfer(
    kind, tz, monkeypatch
):
    import cudf

    index = pd.date_range(
        "2024-03-10", periods=4, freq="12h", tz=tz, name="when"
    )
    if kind == "Series":
        source = pd.Series(range(4), index=index, name="value")
    elif kind == "DataFrame":
        source = pd.DataFrame({"value": range(4)}, index=index)
    else:
        source = index
    proxy = getattr(xpd, type(source).__name__)._fsproxy_wrap(source, None)
    if kind != "Index":
        with monkeypatch.context() as patch:
            if kind == "Series":
                # Implicit Series transfer can require pandas.
                patch.delenv("CUDF_PANDAS_FAIL_ON_FALLBACK", raising=False)
            actual = proxy.loc["2024-03-10"]
        assert_eq(actual._fsproxy_slow, source.loc["2024-03-10"])
    direct = proxy.as_gpu_object()
    assert_eq(direct, source)
    assert (direct if kind == "Index" else direct.index).freq == index.freq
    converted = cudf.from_pandas(source)
    assert isinstance(converted, type(direct))
    assert_eq(converted, source)


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("offset", ["ME", "custom"])
def test_pandas_backed_reduction_preserves_frequency(
    axis, offset, monkeypatch
):
    if offset == "custom":
        offset = pd.offsets.CustomBusinessDay(holidays=["2024-03-11"])
    labels = pd.date_range(
        "2024-03-08", periods=4, freq=offset, tz="US/Eastern", name="when"
    )
    values = np.arange(16).reshape(4, 4)
    source = pd.DataFrame(
        values,
        columns=labels if axis == 0 else None,
        index=labels if axis == 1 else None,
    )
    proxy = xpd.DataFrame._fsproxy_wrap(source, None)
    with monkeypatch.context() as patch:
        patch.delenv("CUDF_PANDAS_FAIL_ON_FALLBACK", raising=False)
        actual = proxy.sum(axis=axis)._fsproxy_slow
    with disable_module_accelerator():
        pd.testing.assert_series_equal(actual, source.sum(axis=axis))
    assert actual.index.freq == labels.freq


def test_series_reduction_receiver_and_attrs(monkeypatch):
    source = pd.Series([1, 2], index=pd.date_range("2024", periods=2))
    with monkeypatch.context() as patch:
        patch.delenv("CUDF_PANDAS_FAIL_ON_FALLBACK", raising=False)
        assert xpd.Series.sum(source) == 3
    source.attrs["lock"] = threading.Lock()
    proxy = xpd.Series._fsproxy_wrap(source, None)
    assert proxy.sum() == 3
    assert proxy._fsproxy_wrapped is source


def test_series_reduction_honors_transfer_block(monkeypatch):
    source = pd.Series([1, 2], index=pd.date_range("2024", periods=2))
    proxy = xpd.Series._fsproxy_wrap(source, None)
    proxy.force_state(_State.SLOW)
    monkeypatch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
    with pytest.raises(FallbackError, match="transfer is blocked"):
        proxy.sum()


@pytest.mark.parametrize("axis", [0, 1])
def test_daily_frame_reductions_and_alignment_stay_on_gpu(monkeypatch, axis):
    index = pd.date_range("2024", periods=4, freq="D")
    source = pd.DataFrame({"v": range(4)}, index=index)
    frame = xpd.DataFrame._fsproxy_wrap(source, None)
    other = xpd.DataFrame._fsproxy_wrap(source.iloc[:2], None)
    with monkeypatch.context() as patch:
        patch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
        result = frame.sum(axis=axis)
        assert frame._fsproxy_state is _State.FAST
        assert frame._fsproxy_wrapped.index.freq == index.freq
        aligned = frame + other
        assert aligned._fsproxy_wrapped.index.freq == index.freq
    assert_eq(result._fsproxy_slow, source.sum(axis=axis))
    assert_eq(aligned._fsproxy_slow, source + source.iloc[:2])


@pytest.mark.parametrize("start", [2, 3, 4])
def test_monthly_frame_alignment_frequency(monkeypatch, start):
    source = pd.DataFrame(
        {"v": range(6)}, index=pd.date_range("2024", periods=6, freq="ME")
    )
    left, right = source.iloc[:3], source.iloc[start:]
    with monkeypatch.context() as patch:
        patch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
        aligned = xpd.DataFrame._fsproxy_wrap(
            right, None
        ) + xpd.DataFrame._fsproxy_wrap(left, None)
        assert aligned._fsproxy_state is _State.FAST
    expected = right + left
    assert aligned._fsproxy_wrapped.index.freq == expected.index.freq
    assert_eq(aligned._fsproxy_slow, expected)


@pytest.mark.parametrize("method", ["sum", "prod", "mean", "var"])
def test_apply_reduction_matches_direct_method_exactly(monkeypatch, method):
    values = pd.Series(
        np.random.default_rng(1).standard_normal(30),
        index=pd.date_range("2024", periods=30),
    )
    series = xpd.Series._fsproxy_wrap(values, None)
    monkeypatch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
    assert series.apply(func=method) == getattr(series, method)()


def test_columns_preserve_pandas_backed_frame(monkeypatch):
    index = pd.date_range("2024-01-01", periods=3, freq="D")
    source = pd.DataFrame({"value": [1, 2, 3]}, index=index)
    frame = xpd.DataFrame._fsproxy_wrap(source, None)
    monkeypatch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
    columns = frame.columns
    assert frame._fsproxy_wrapped is source
    assert columns._fsproxy_wrapped is source.columns
