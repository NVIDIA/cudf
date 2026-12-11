# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pandas as xpd

from cudf.pandas import LOADED
from cudf.pandas.fast_slow_proxy import _State

if not LOADED:
    raise ImportError("These tests must be run with cudf.pandas loaded")

pd = xpd._fsproxy_slow


def test_rename_preserves_nullable_column_metadata():
    source = pd.DataFrame(
        [[1, 2, 3]], columns=pd.Index([1.0, 2.0, 3.0], dtype="Float64")
    )
    expected = source.rename(columns={1.0: 9.0})
    actual = xpd.DataFrame(source).rename(columns={1.0: 9.0})
    assert actual._fsproxy_state is _State.FAST
    pd.testing.assert_index_equal(
        expected.columns, actual._fsproxy_slow.columns, exact=True
    )
