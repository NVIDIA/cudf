# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pandas as xpd
import pytest

import cudf
from cudf.pandas import LOADED

if not LOADED:
    raise ImportError("These tests must be run with cudf.pandas loaded")

pd = xpd._fsproxy_slow


@pytest.mark.parametrize("values", [[5, 3, 1], [5]])
def test_set_index_exposes_pandas_index_dtype(values):
    frame = pd.DataFrame({"key": pd.Series(values, dtype="int32")})
    expected = frame.set_index("key").index.dtype
    result = xpd.DataFrame(frame).set_index("key")
    assert isinstance(result._fsproxy_wrapped, cudf.DataFrame)
    assert result.index.dtype == expected
    assert result.index.to_numpy()._fsproxy_slow.dtype == expected
    assert result.index.values._fsproxy_slow.dtype == expected
