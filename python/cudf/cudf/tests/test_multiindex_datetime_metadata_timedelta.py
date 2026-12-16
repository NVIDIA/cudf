# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

import cudf
from cudf.core._compat import PANDAS_GE_31
from cudf.testing import assert_eq


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 datetime std dtype")
@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
@pytest.mark.parametrize("skipna", [False, True])
@pytest.mark.parametrize("ddof", [0, 1, 2])
@pytest.mark.parametrize("tz", [None, "UTC"])
def test_datetime_axis1_std_returns_timedelta(unit, skipna, ddof, tz):
    values = np.arange(9).reshape(3, 3).astype(f"datetime64[{unit}]")
    values[1, 1] = np.datetime64("NaT", unit)
    expected = pd.DataFrame(values)
    if tz is not None:
        expected = expected.apply(lambda col: col.dt.tz_localize(tz))
    actual = cudf.from_pandas(expected)
    assert_eq(
        actual.std(axis=1, skipna=skipna, ddof=ddof),
        expected.std(axis=1, skipna=skipna, ddof=ddof),
    )


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 Arrow datetime std dtype"
)
@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
@pytest.mark.parametrize("skipna", [False, True])
@pytest.mark.parametrize(
    "columns, ddof", [(["a"], 1), (["a", "b"], 1), (["a", "b"], 2)]
)
def test_arrow_timestamp_rowwise_std(unit, skipna, columns, ddof):
    dtype = pd.ArrowDtype(pa.timestamp(unit))
    expected = pd.DataFrame(
        {
            "a": pd.array([0, None, 3], dtype=dtype),
            "b": pd.array([2, 1, 3], dtype=dtype),
        }
    )[columns]
    result = cudf.from_pandas(expected).std(axis=1, skipna=skipna, ddof=ddof)
    reference = expected.std(axis=1, skipna=skipna, ddof=ddof)
    assert result.dtype == reference.dtype
    assert_eq(reference, result)
    assert_eq(reference.dt.total_seconds(), result.dt.total_seconds())
