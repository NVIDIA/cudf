# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pandas as xpd
import pytest

from cudf.core._compat import PANDAS_GE_31
from cudf.pandas import LOADED

if not LOADED:
    raise ImportError("These tests must be run with cudf.pandas loaded")

pd = xpd._fsproxy_slow


@pytest.mark.skipif(
    not PANDAS_GE_31,
    reason="pandas 3.1 validates every MultiIndex tuple width",
)
@pytest.mark.parametrize("as_array", [False, True])
def test_multiindex_isin_checks_short_tuple_after_valid_tuple(as_array):
    actual = xpd.MultiIndex.from_product(
        [["foo", "bar"], ["one", "two"], ["A", "B"]]
    )
    keys = [("foo", "one", "B"), ("bar",)]
    if as_array:
        arr = np.empty(len(keys), dtype=object)
        arr[:] = keys
        keys = arr
    with pytest.raises(
        ValueError, match="an element of length 1 at position 1"
    ):
        actual.as_gpu_object().isin(keys)


@pytest.mark.skipif(
    not PANDAS_GE_31,
    reason="pandas 3.1 validates every MultiIndex tuple width",
)
@pytest.mark.parametrize("keyword", [False, True])
def test_multiindex_isin_invalid_tuple_fallback_log(keyword, monkeypatch):
    from cudf.pandas import _logger

    actual = xpd.MultiIndex.from_product([["private index"], ["A"]])
    keys = [("private key", "B"), ("bad",)]
    messages = []
    monkeypatch.setattr(_logger.logger, "info", messages.append)
    monkeypatch.setenv("LOG_FAST_FALLBACK", "1")
    monkeypatch.delenv("CUDF_PANDAS_FAIL_ON_FALLBACK", raising=False)
    with pytest.raises(
        ValueError, match="an element of length 1 at position 1"
    ):
        if keyword:
            actual.isin(values=keys)
        else:
            actual.isin(keys)
    log = str(messages[-1])
    assert "MultiIndex.isin" in log
    assert "private index" not in log
    assert "private key" not in log
