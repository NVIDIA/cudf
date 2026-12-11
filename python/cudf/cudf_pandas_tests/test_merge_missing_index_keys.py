# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pandas as xpd
import pytest

from cudf.core._compat import PANDAS_GE_31
from cudf.pandas import LOADED
from cudf.testing import assert_eq

if not LOADED:
    raise ImportError("These tests must be run with cudf.pandas loaded")

pd = xpd._fsproxy_slow


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 missing MultiIndex merge keys"
)
@pytest.mark.parametrize("index_side", ["left", "right"])
@pytest.mark.parametrize("integer_level", [False, True])
@pytest.mark.parametrize("how", ["inner", "left"])
def test_merge_matches_missing_multiindex_keys(
    index_side, integer_level, how, monkeypatch
):
    def frames(module):
        data = {
            "key1": [1.0, np.nan, 3.0],
            "key2": ["a", "b", "c"],
            "val": [10, 20, 30],
        }
        index = module.MultiIndex.from_arrays(
            [data["key1"], data["key2"]], names=["key1", "key2"]
        )
        if integer_level:
            index = module.MultiIndex(
                levels=[[1, 3], ["a", "b", "c"]],
                codes=[[0, -1, 1], [0, 1, 2]],
                names=["key1", "key2"],
            )
        return module.DataFrame(data), module.DataFrame(
            {"data": [100, 200, 300]}, index=index
        )

    expected_columns, expected_index = frames(pd)
    actual_columns, actual_index = frames(xpd)
    if integer_level:
        assert actual_index._fsproxy_fast.index._columns[0].dtype == np.dtype(
            "int64"
        )
    monkeypatch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
    if index_side == "right":
        args = {"left_on": ["key1", "key2"], "right_index": True}
        expected = expected_columns.merge(expected_index, how=how, **args)
        actual = actual_columns.merge(actual_index, how=how, **args)
    else:
        args = {"left_index": True, "right_on": ["key1", "key2"]}
        expected = expected_index.merge(expected_columns, how=how, **args)
        actual = actual_index.merge(actual_columns, how=how, **args)
    assert_eq(expected, actual._fsproxy_slow)
