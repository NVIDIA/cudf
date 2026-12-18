# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pandas as xpd
import pytest

from cudf.core._compat import PANDAS_GE_31
from cudf.pandas import LOADED
from cudf.pandas.fast_slow_proxy import _State
from cudf.testing import assert_eq

if not LOADED:
    raise ImportError("These tests must be run with cudf.pandas loaded")

pd = xpd._fsproxy_slow


@pytest.mark.parametrize(
    "box", [list, tuple, lambda values: np.array(values, dtype=object)]
)
@pytest.mark.parametrize("dtype", [None, "datetime64[ns]"])
@pytest.mark.parametrize("fraction", ["0000000", "000000001", "1234567891"])
def test_high_precision_datetime_constructor(
    box, dtype, fraction, monkeypatch
):
    values = box(
        [
            f"2017-01-01 12:00:00.{fraction}",
            None,
            f"2017-01-02 12:00:00.{fraction}",
        ]
    )
    expected = pd.DatetimeIndex(values, dtype=dtype)
    with monkeypatch.context() as m:
        m.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
        actual = xpd.DatetimeIndex(values, dtype=dtype)
    assert actual._fsproxy_state is _State.FAST
    assert_eq(actual._fsproxy_slow, expected)
    assert actual.dtype == expected.dtype


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 explicit tick frequency"
)
@pytest.mark.parametrize("frequency", ["24h", "48h", "120min"])
def test_datetime_constructor_preserves_requested_frequency(frequency):
    expected = pd.DatetimeIndex(
        pd.date_range("2000-01-01", periods=5, freq=frequency), freq=frequency
    )
    actual = xpd.DatetimeIndex(
        xpd.date_range("2000-01-01", periods=5, freq=frequency), freq=frequency
    )
    assert actual._fsproxy_state is _State.FAST
    assert actual.freqstr == expected.freqstr
    assert_eq(actual._fsproxy_slow, expected)
