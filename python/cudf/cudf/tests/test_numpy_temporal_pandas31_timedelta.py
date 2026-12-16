# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pandas as pd
import pytest

import cudf
from cudf.core._compat import PANDAS_GE_31
from cudf.testing import assert_eq


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 calendar-unit alignment"
)
@pytest.mark.parametrize("unit", ["M", "Y"])
def test_timedelta_calendar_units_match_pandas(unit):
    values = np.array([1, 2, -1, 0, 12], dtype=f"m8[{unit}]")
    values[-1] = "NaT"
    assert_eq(pd.Series(values), cudf.Series(values))
    with cudf.option_context("mode.pandas_compatible", False):
        assert_eq(
            cudf.Series(values).astype(object),
            cudf.Series(values, dtype=object),
        )
    assert_eq(
        pd.Series(values, dtype="category"),
        cudf.Series(values, dtype="category"),
    )
    assert_eq(
        pd.DataFrame(values, dtype="category"),
        cudf.DataFrame(values, dtype="category"),
    )


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 calendar-unit alignment"
)
@pytest.mark.parametrize("unit,value", [("Y", 1000), ("M", 12000)])
def test_timedelta_calendar_units_validate_explicit_resolution(unit, value):
    values = np.array([value], dtype=f"m8[{unit}]")
    dtype = np.dtype("m8[ns]")
    with pytest.raises(pd.errors.OutOfBoundsTimedelta):
        pd.Series(values, dtype=dtype)
    with pytest.raises(pd.errors.OutOfBoundsTimedelta):
        cudf.Series(values, dtype=dtype)
