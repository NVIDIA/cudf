# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import cupy as cp
import numpy as np
import pandas as pd
import pytest

import cudf
from cudf.core._compat import PANDAS_GE_31
from cudf.testing import assert_eq


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 0D input validation")
@pytest.mark.parametrize("array_module", [np, cp])
def test_datetimeindex_rejects_zero_dimensional_input(array_module):
    with pytest.raises(ValueError, match="0-dim input"):
        cudf.DatetimeIndex(array_module.array(0, dtype="int64"))


@pytest.mark.parametrize("name", [None, "name"])
@pytest.mark.parametrize("timezone", [None, "US/Eastern"])
@pytest.mark.parametrize("sliced", [False, True])
def test_datetimeindex_quarter_preserves_name(name, timezone, sliced):
    expected = pd.date_range(
        "2020-01-01", periods=5, freq="90D", tz=timezone, name=name
    )
    if sliced:
        expected = expected[1:]
    actual = cudf.from_pandas(expected).quarter
    assert actual.name == expected.name
    # Native quarter fields use int8 rather than pandas' int32.
    assert_eq(expected.quarter, actual, exact=False)
