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
    not PANDAS_GE_31, reason="pandas 3.1 categorical repr layout"
)
@pytest.mark.parametrize(
    "values", [["a", "bb", "ccc"], ["あ", "いい", "ううう"]]
)
@pytest.mark.parametrize("name", [None, "letters"])
def test_truncated_categorical_index_repr(values, name, monkeypatch):
    expected = pd.CategoricalIndex(values * 100, name=name)
    actual = xpd.CategoricalIndex(values * 100, name=name)
    monkeypatch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
    assert repr(actual) == repr(expected)


@pytest.mark.parametrize("name", [0.55555555, np.float32(0.55555555)])
def test_float_series_name_display_precision(name, monkeypatch):
    expected = pd.Series([1.0], name=name)
    actual = xpd.Series([1.0], name=name)
    monkeypatch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
    with pd.option_context("display.precision", 3):
        assert repr(actual) == repr(expected)
