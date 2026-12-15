# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pandas as xpd
import pytest

import cudf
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
    index = pd.RangeIndex(*range_args)
    data = list(range(len(index)))
    if kind == "DataFrame":
        data = {"a": data}
    expected = getattr(pd, kind)(data, index=index).loc[slice(*bounds)]
    actual = getattr(xpd, kind)(data, index=xpd.RangeIndex(*range_args)).loc[
        slice(*bounds)
    ]
    assert isinstance(actual._fsproxy_wrapped, getattr(cudf, kind))
    assert_eq(expected, actual._fsproxy_slow)


@pytest.mark.parametrize(
    "args, labels",
    [
        ((10, 0, -2), slice(10.5, None, -1)),
        ((0, 10, 2), slice(-0.5, None, -1)),
        ((1, -1, -3), slice(None, 1.5)),
        ((1, -1, -3), slice(None, 0)),
        ((2**53 + 1, 2**53 + 5), slice(None, float(2**53))),
        ((2**53, 2**53 + 4), slice(None, float(2**53))),
    ],
)
def test_rangeindex_float_slice_read_and_write(args, labels, monkeypatch):
    data = list(range(len(range(*args))))
    expected = pd.Series(data, index=pd.RangeIndex(*args))
    actual = xpd.Series(data, index=xpd.RangeIndex(*args))
    monkeypatch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
    assert_eq(expected.loc[labels], actual.loc[labels]._fsproxy_slow)
    expected.loc[labels] = 99
    actual.loc[labels] = 99
    assert_eq(expected, actual._fsproxy_slow)
