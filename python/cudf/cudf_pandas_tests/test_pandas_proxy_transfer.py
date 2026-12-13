# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


import numpy as np
import pandas as xpd
import pytest

from cudf.pandas import LOADED
from cudf.pandas.fast_slow_proxy import _State
from cudf.pandas.module_accelerator import disable_module_accelerator
from cudf.testing import assert_eq

if not LOADED:
    raise ImportError("These tests must be run with cudf.pandas loaded")

pd = xpd._fsproxy_slow


@pytest.mark.parametrize("dtype", [">i4", ">i8", ">f8"])
@pytest.mark.parametrize("box", ["series", "frame", "dict"])
def test_non_native_byteorder_constructor(dtype, box):
    def construct(module):
        values = np.array([0, 256], dtype=dtype)
        series = module.Series(values, dtype=dtype)
        if box == "series":
            return series
        if box == "dict":
            return module.DataFrame({"a": series, "b": series.copy()})
        source = pd.DataFrame({"a": pd.Series(values)})
        if module is pd:
            return source
        return module.DataFrame._fsproxy_wrap(source, None)

    expected = construct(pd)
    actual = construct(xpd)
    assert_eq(actual._fsproxy_slow, expected)
    assert_eq(
        actual.as_gpu_object(),
        expected.astype(np.dtype(dtype).newbyteorder("=")),
    )
    selected = actual if box == "series" else actual["a"]
    expected_selected = expected if box == "series" else expected["a"]
    assert selected.dtype == expected_selected.dtype
    assert selected.tolist() == [0, 256]


@pytest.mark.parametrize("convert", ["as_gpu_object", "from_pandas"])
def test_non_native_frame_explicit_gpu_handoff(convert):
    import cudf

    source = pd.DataFrame(
        {
            "foreign": np.array([1, 256], dtype=">i4"),
            "native": [5, 8],
        },
        index=[8, 2],
    )
    frame = xpd.DataFrame._fsproxy_wrap(source, None)
    assert frame._fsproxy_state is _State.SLOW
    actual = (
        frame.as_gpu_object()
        if convert == "as_gpu_object"
        else cudf.from_pandas(frame)
    )
    assert isinstance(actual, cudf.DataFrame)
    with disable_module_accelerator():
        pd.testing.assert_frame_equal(
            actual.to_pandas(), source.astype({"foreign": "=i4"})
        )
        pd.testing.assert_frame_equal(frame._fsproxy_slow, source)
    assert frame._fsproxy_state is _State.SLOW


@pytest.mark.parametrize("kind", ["Index", "Series", "DataFrame"])
def test_frequency_bearing_pandas_proxy_explicit_gpu_transfer(kind):
    import cudf

    index = pd.date_range("2024-01-01", periods=4, freq="12h", name="when")
    if kind == "Series":
        source = pd.Series(range(4), index=index, name="value")
    elif kind == "DataFrame":
        source = pd.DataFrame({"value": range(4)}, index=index)
    else:
        source = index
    proxy = getattr(xpd, type(source).__name__)._fsproxy_wrap(source, None)
    if kind != "Index":
        actual = proxy.loc["2024-01-01"]
        assert_eq(actual._fsproxy_slow, source.loc["2024-01-01"])
    direct = proxy.as_gpu_object()
    assert_eq(direct, source)
    assert (direct if kind == "Index" else direct.index).freq == index.freq
    assert_eq(cudf.from_pandas(proxy), source)
    assert proxy._fsproxy_state is _State.SLOW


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
    assert proxy._fsproxy_state is _State.SLOW
