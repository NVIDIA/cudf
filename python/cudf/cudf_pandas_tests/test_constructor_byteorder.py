# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pandas as xpd
import pytest

import cudf
from cudf.pandas import LOADED
from cudf.pandas.module_accelerator import disable_module_accelerator
from cudf.testing import assert_eq

if not LOADED:
    raise ImportError("These tests must be run with cudf.pandas loaded")

pd = xpd._fsproxy_slow


@pytest.mark.parametrize("box", ["dict", "matrix"])
@pytest.mark.parametrize("dtype", [None, "float64", ">f8"])
@pytest.mark.parametrize("input_dtype", [">f8", ">i4"])
def test_host_array_byteorder_survives_column_selection(
    box, dtype, input_dtype, monkeypatch
):
    values = np.array([1, 256], dtype=input_dtype)
    data = {"a": values} if box == "dict" else values[:, None]
    with disable_module_accelerator():
        expected = pd.DataFrame(data, dtype=dtype)
    with monkeypatch.context() as patch:
        patch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
        actual = xpd.DataFrame(data, dtype=dtype)
        selected = actual[list(expected.columns)]
        assert isinstance(selected._fsproxy_wrapped, cudf.DataFrame)
    with disable_module_accelerator():
        assert_eq(selected._fsproxy_slow, expected[expected.columns])


@pytest.mark.parametrize("dtype", [">i4", ">i8", ">f8"])
@pytest.mark.parametrize("box", ["series", "frame", "dict"])
def test_non_native_byteorder_constructor(dtype, box, monkeypatch):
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
    monkeypatch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
    actual = construct(xpd)
    assert_eq(actual._fsproxy_slow, expected)
    assert_eq(
        actual.as_gpu_object(),
        expected.astype(np.dtype(dtype).newbyteorder("=")),
    )
    selected = actual if box == "series" else actual["a"]
    expected_selected = expected if box == "series" else expected["a"]
    assert selected.dtype == expected_selected.dtype
    assert selected._fsproxy_slow.tolist() == [0, 256]


@pytest.mark.parametrize("convert", ["as_gpu_object", "from_pandas"])
def test_non_native_frame_explicit_gpu_handoff(convert):
    source = pd.DataFrame(
        {
            "foreign": np.array([1, 256], dtype=">i4"),
            "native": [5, 8],
        },
        index=[8, 2],
    )
    frame = xpd.DataFrame._fsproxy_wrap(source, None)
    assert isinstance(frame._fsproxy_wrapped, pd.DataFrame)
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
    assert isinstance(frame._fsproxy_wrapped, pd.DataFrame)
