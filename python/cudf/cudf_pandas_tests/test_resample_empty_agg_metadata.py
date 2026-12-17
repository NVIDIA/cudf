# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pandas as xpd
import pytest

from cudf.core._compat import PANDAS_GE_31
from cudf.pandas import LOADED
from cudf.testing import assert_eq

if not LOADED:
    raise ImportError("These tests must be run with cudf.pandas loaded")

pd = xpd._fsproxy_slow


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 empty dict resampling columns"
)
@pytest.mark.parametrize("func", [[], {}])
def test_series_resample_empty_aggregation_column_metadata(func, monkeypatch):
    index = pd.date_range("2000", periods=3)
    expected = (
        pd.Series([1, 2, 3], index=index, name="a").resample("D").agg(func)
    )
    resampler = xpd.Series(
        [1, 2, 3], index=xpd.date_range("2000", periods=3), name="a"
    ).resample("D")
    monkeypatch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
    actual = resampler.agg(func)
    assert_eq(expected, actual._fsproxy_slow)


@pytest.mark.parametrize("as_series", [False, True])
def test_resampler_sum_empty_bin(as_series, monkeypatch):
    def frame(module):
        data = module.DataFrame(
            {"x": [1, 3]},
            index=module.date_range("2024-01-01", periods=2, freq="2D"),
        )
        return data["x"] if as_series else data

    source = frame(xpd)
    expected = frame(pd).resample("D").sum()
    monkeypatch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
    actual = source.resample("D").sum()
    assert_eq(expected, actual._fsproxy_slow)
