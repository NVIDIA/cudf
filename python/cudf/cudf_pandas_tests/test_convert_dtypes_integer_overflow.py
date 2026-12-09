# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pandas as xpd
import pytest

import cudf
from cudf.core._compat import PANDAS_GE_31
from cudf.pandas import LOADED
from cudf.testing import assert_eq

if not LOADED:
    raise ImportError("These tests must be run with cudf.pandas loaded")

pd = xpd._fsproxy_slow


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 integer inference")
def test_convert_dtypes_float_int64_overflow():
    values = [float(2**63), None]
    expected = pd.Series(values).convert_dtypes()
    actual = xpd.Series(values).convert_dtypes()
    assert isinstance(actual._fsproxy_wrapped, cudf.Series)
    assert_eq(expected, actual._fsproxy_slow)
