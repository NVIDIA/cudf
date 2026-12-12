# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pandas as xpd
import pytest

from cudf.core._compat import PANDAS_GE_31
from cudf.pandas import LOADED
from cudf.pandas.fast_slow_proxy import _State
from cudf.testing import assert_eq

if not LOADED:
    raise ImportError("These tests must be run with cudf.pandas loaded")

pd = xpd._fsproxy_slow


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 empty-frame duplicated semantics"
)
def test_empty_columns_duplicated_keeps_row_index():
    source = pd.DataFrame(index=pd.Index(["a", "a"], name="rows"))
    actual = xpd.DataFrame(source)
    mask = actual.duplicated()
    assert mask._fsproxy_state is _State.FAST
    filtered = actual[mask]
    assert filtered._fsproxy_state is _State.FAST
    assert_eq(source.duplicated(), mask._fsproxy_slow)
    assert_eq(source[source.duplicated()], filtered._fsproxy_slow)
