# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pandas as xpd
import pytest

import cudf
from cudf.core._compat import PANDAS_GE_31
from cudf.pandas import LOADED
from cudf.testing import assert_eq

if not LOADED:
    raise ImportError("These tests must be run with cudf.pandas loaded")

pd = xpd._fsproxy_slow


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 no-op index sort shares storage"
)
@pytest.mark.parametrize("ascending", [False, True])
def test_monotonic_index_sort_shares_storage(ascending, monkeypatch):
    index = [0, 1, 2] if ascending else [2, 1, 0]
    frame = pd.DataFrame(
        {"a": [0.0, 1.0, 2.0]}, index=pd.Index(index, name="rows")
    )
    source = xpd.DataFrame(frame)
    monkeypatch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
    result = source.sort_index(level="rows", ascending=ascending)
    assert isinstance(result._fsproxy_wrapped, cudf.DataFrame)
    assert_eq(
        frame.sort_index(level="rows", ascending=ascending),
        result._fsproxy_fast,
    )
    assert (
        source._fsproxy_fast._data["a"].data.ptr
        == result._fsproxy_fast._data["a"].data.ptr
    )
    result.iloc[0, 0] = 99
    assert source.iloc[0, 0] == 0
