# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

import cudf
from cudf.core._compat import PANDAS_GE_31
from cudf.testing import assert_eq


def _datetime_frame(module, data, tz, dtype=None):
    frame = module.DataFrame(data, dtype=dtype)
    if tz is not None:
        frame = module.DataFrame(
            {key: col.dt.tz_localize(tz) for key, col in frame.items()}
        )
    return frame


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 datetime std dtype")
@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
@pytest.mark.parametrize("skipna", [False, True])
@pytest.mark.parametrize("ddof", [0, 1, 2])
@pytest.mark.parametrize("tz", [None, "UTC"])
def test_datetime_axis1_std_returns_timedelta(unit, skipna, ddof, tz):
    values = np.arange(9).reshape(3, 3).astype(f"datetime64[{unit}]")
    values[1, 1] = np.datetime64("NaT", unit)
    expected = _datetime_frame(pd, values, tz)
    actual = _datetime_frame(cudf, values, tz)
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


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 datetime std dtype")
@pytest.mark.parametrize(
    "dtype,tz",
    [
        ("M8[ns]", None),
        ("M8[ns]", "UTC"),
        (pd.ArrowDtype(pa.timestamp("ns")), None),
    ],
)
@pytest.mark.parametrize("ddof", [0, 1, 2])
def test_datetime_axis1_std_bounds(dtype, tz, ddof):
    data = {"a": [-8 * 10**18, None], "b": [8 * 10**18, None]}
    frame = _datetime_frame(pd, data, tz, dtype)
    actual = _datetime_frame(cudf, data, tz, dtype)
    try:
        with np.errstate(invalid="ignore"):
            expected = frame.std(axis=1, ddof=ddof)
    except pd.errors.OutOfBoundsTimedelta:
        with pytest.raises(pd.errors.OutOfBoundsTimedelta, match="overflow"):
            actual.std(axis=1, ddof=ddof)
    else:
        assert_eq(expected, actual.std(axis=1, ddof=ddof))


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 datetime std dtype")
def test_datetime_axis1_std_float_boundary():
    # The int64 maximum rounds up to 2**63 when represented as a float.
    limit = np.iinfo(np.int64).max
    frame = pd.DataFrame({"a": [-limit], "b": [limit]}, dtype="M8[ns]")
    with np.errstate(invalid="ignore"):
        expected = frame.std(axis=1, ddof=0)
    assert_eq(expected, cudf.from_pandas(frame).std(axis=1, ddof=0))
