# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import cupy as cp
import numpy as np
import pandas as pd
import pytest

import cudf
from cudf.core._compat import PANDAS_GE_31


@pytest.mark.parametrize(
    "method", ["pad", "ffill", "backfill", "bfill", "nearest"]
)
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("nan_as_null", [True, False])
@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 missing-target fill semantics"
)
def test_get_indexer_inexact_nan_target(method, dtype, nan_as_null):
    source = pd.Index([1, 2, 3, 4, 5], dtype=dtype)
    target = [0.0, np.nan, 3.0, np.nan]
    actual_target = cudf.Index(target, nan_as_null=nan_as_null)
    expected = source.get_indexer(target, method=method)
    actual = cudf.from_pandas(source).get_indexer(actual_target, method=method)
    np.testing.assert_array_equal(expected, cp.asnumpy(actual))


@pytest.mark.parametrize("method", ["pad", "backfill", "nearest"])
def test_get_indexer_nonmissing_targets_still_match_pandas(method):
    source = pd.Index([1.0, 2.0, 3.0])
    target = [0.0, 2.5, 3.0]
    np.testing.assert_array_equal(
        source.get_indexer(target, method=method),
        cp.asnumpy(
            cudf.from_pandas(source).get_indexer(target, method=method)
        ),
    )
