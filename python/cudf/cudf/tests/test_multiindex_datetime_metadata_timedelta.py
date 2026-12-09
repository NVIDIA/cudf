# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pandas as pd
import pytest

import cudf
from cudf.core._compat import PANDAS_GE_31
from cudf.testing import assert_eq


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 datetime std dtype")
@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
@pytest.mark.parametrize("skipna", [False, True])
@pytest.mark.parametrize("ddof", [0, 1])
def test_datetime_axis1_std_returns_timedelta(unit, skipna, ddof):
    values = np.arange(9).reshape(3, 3).astype(f"datetime64[{unit}]")
    values[1, 1] = np.datetime64("NaT")
    expected = pd.DataFrame(values)
    actual = cudf.from_pandas(expected)
    assert_eq(
        actual.std(axis=1, skipna=skipna, ddof=ddof),
        expected.std(axis=1, skipna=skipna, ddof=ddof),
    )
