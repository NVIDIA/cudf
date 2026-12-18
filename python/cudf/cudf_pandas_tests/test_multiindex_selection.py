# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pandas as xpd

from cudf.pandas import LOADED
from cudf.testing import assert_eq

if not LOADED:
    raise ImportError("These tests must be run with cudf.pandas loaded")

pd = xpd._fsproxy_slow


def test_masked_multiindex_keys_stay_on_gpu(monkeypatch):
    index = pd.MultiIndex.from_product(
        [
            pd.DatetimeIndex(
                ["2024-01-01", "2024-01-15", "2024-02-01"], tz="US/Eastern"
            ),
            ["a", "b"],
            [0],
        ]
    )
    expected = pd.DataFrame({"v": range(len(index))}, index=index)
    frame = xpd.DataFrame(expected)
    mask = [True] * len(index)
    labels = xpd.Index(["b", "a"])
    with monkeypatch.context() as context:
        context.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
        actual = frame.loc[("2024-01", labels, mask), :]
    assert_eq(
        expected.loc[("2024-01", pd.Index(["b", "a"]), mask), :],
        actual._fsproxy_slow,
    )
