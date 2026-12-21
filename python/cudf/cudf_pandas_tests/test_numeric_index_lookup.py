# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pandas as xpd
import pytest

from cudf.core._compat import PANDAS_GE_31
from cudf.pandas import LOADED
from cudf.pandas.fast_slow_proxy import (
    FallbackError,
    NotImplementedFallbackError,
)

if not LOADED:
    raise ImportError("These tests must be run with cudf.pandas loaded")

pd = xpd._fsproxy_slow


@pytest.mark.parametrize("method", ["pad", "backfill", "nearest"])
def test_get_indexer_nan_target_matches_pandas(method, monkeypatch):
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    expected = pd.Index(values).get_indexer([np.nan], method=method)
    with monkeypatch.context() as patch:
        patch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
        actual = xpd.Index(values).get_indexer([np.nan], method=method)
    np.testing.assert_array_equal(expected, actual)


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 MultiIndex list-key precision"
)
def test_multiindex_get_locs_float32_fallback(monkeypatch):
    arrays = [["a", "a", "b"], np.array([1.1, 2.2, 1.1], dtype="float32")]
    actual = xpd.MultiIndex.from_arrays(arrays)
    series = xpd.Series(range(2), index=actual.levels[1])
    with monkeypatch.context() as patch:
        patch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
        for key in ([1.1], 1.1):
            with pytest.raises(NotImplementedFallbackError, match="get_locs"):
                actual.get_locs((slice(None), key))
        with pytest.raises(FallbackError, match="Not all keys in index"):
            series.loc[[1.1]]

    monkeypatch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "0")
    with pytest.raises(KeyError):
        actual.get_locs((slice(None), [1.1]))
    with pytest.raises(KeyError):
        series.loc[[1.1]]
    np.testing.assert_array_equal(actual.get_locs((slice(None), 1.1)), [0, 2])


@pytest.mark.parametrize("values", [[], [1, 3]])
def test_get_indexer_pd_na_target_error(values, monkeypatch):
    monkeypatch.delenv("CUDF_PANDAS_FAIL_ON_FALLBACK", raising=False)
    for module in (pd, xpd):
        index = module.Index(values, dtype="int64")
        with pytest.raises(
            TypeError, match="boolean value of NA is ambiguous"
        ):
            index.get_indexer([1, module.NA], method="pad")
