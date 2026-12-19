# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


import pandas as xpd
import pytest

from cudf.core._compat import PANDAS_GE_31
from cudf.pandas import LOADED

if not LOADED:
    raise ImportError("These tests must be run with cudf.pandas loaded")

pd = xpd._fsproxy_slow


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 constructor axis isolation"
)
def test_shared_constructor_axes_have_independent_names(monkeypatch):
    labels = xpd.Index(["a", "b"])
    with monkeypatch.context() as patch:
        patch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
        result = xpd.DataFrame([[1, 2], [3, 4]], index=labels, columns=labels)
    result.index.name = "rows"
    assert result.columns.name is None
    assert labels.name is None
