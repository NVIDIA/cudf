# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pandas as xpd
import pytest

import cudf
from cudf.core._compat import PANDAS_GE_31
from cudf.pandas import LOADED
from cudf.testing import assert_eq

if not LOADED:
    raise ImportError("These tests must be run with cudf.pandas loaded")

pd = xpd._fsproxy_slow


@pytest.mark.parametrize(
    "range_args", [(0, 12, 2), (-13, 17, 4), (7, -14, -3)]
)
@pytest.mark.parametrize(
    "bounds", [(-12.5, 6.5), (-0.1, np.inf), (np.inf, -np.inf)]
)
@pytest.mark.parametrize("kind", ["Series", "DataFrame"])
def test_rangeindex_float_label_slice(range_args, bounds, kind):
    if not PANDAS_GE_31 and range_args[2] < 0 and bounds == (np.inf, -np.inf):
        pytest.skip("Existing descending infinite-bound slice limitation")
    index = pd.RangeIndex(*range_args)
    data = list(range(len(index)))
    if kind == "DataFrame":
        data = {"a": data}
    expected = getattr(pd, kind)(data, index=index).loc[slice(*bounds)]
    actual = getattr(xpd, kind)(data, index=xpd.RangeIndex(*range_args)).loc[
        slice(*bounds)
    ]
    if PANDAS_GE_31:
        assert isinstance(actual._fsproxy_wrapped, getattr(cudf, kind))
    assert_eq(expected, actual._fsproxy_slow)
