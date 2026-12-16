# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


import numpy as np
import pandas as xpd
import pytest

from cudf.pandas import LOADED
from cudf.pandas.fast_slow_proxy import _State
from cudf.pandas.module_accelerator import disable_module_accelerator

if not LOADED:
    raise ImportError("These tests must be run with cudf.pandas loaded")

pd = xpd._fsproxy_slow


@pytest.mark.parametrize(
    "left_order,right_order",
    [
        ([0], [1]),
        ([4, 0], [1]),
        ([0, 1], [0]),
        ([0, 1], [1, 2]),
        ([0, 1, 1, 2], [0, 1, 1, 2]),
        ([0, 1, 1, 2], [2, 1, 3, 1]),
        ([], [2, 1, 1]),
        ([0, 0, 4], [0, 1, 4]),
        ([4, 1, 4], []),
        ([1, 3, 0, 2], [1, 3, 0, 2]),
        ([3, 2, 1, 0], [3, 2, 1, 0]),
    ],
)
@pytest.mark.parametrize("series", [False, True])
def test_irregular_mixed_timezone_arithmetic(
    left_order, right_order, series, monkeypatch
):
    import cudf

    with disable_module_accelerator():
        idx = pd.date_range(
            "2024-03-09", periods=4, freq="24h", tz="US/Eastern"
        )
        if 4 in left_order or 4 in right_order:
            idx = idx.insert(len(idx), pd.NaT)
        left = pd.DataFrame(
            {"a": range(len(left_order))},
            index=idx.take(left_order).rename("left"),
        )
        right = pd.DataFrame(
            {"a": np.arange(len(right_order)) * 10},
            index=idx.take(right_order)
            .tz_convert("Europe/Moscow")
            .rename("right"),
        )
        # Isolate alignment from frequency inference on empty or reversed takes.
        left.index.freq = right.index.freq = None
        if series:
            left, right = left["a"], right["a"]
        expected = left + right
    proxy = xpd.Series if series else xpd.DataFrame
    left_gpu = proxy._fsproxy_wrap(cudf.from_pandas(left), None)
    right_gpu = proxy._fsproxy_wrap(cudf.from_pandas(right), None)
    with monkeypatch.context() as patch:
        patch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
        result = left_gpu + right_gpu
    assert result._fsproxy_state is _State.FAST
    if series:
        pd.testing.assert_series_equal(result._fsproxy_slow, expected)
    else:
        pd.testing.assert_frame_equal(result._fsproxy_slow, expected)
