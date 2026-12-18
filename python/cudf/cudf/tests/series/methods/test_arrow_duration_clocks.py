# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

import cudf
from cudf.core._compat import PANDAS_GE_31
from cudf.testing import assert_eq


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 Arrow duration parsing"
)
@pytest.mark.parametrize("as_frame", [False, True])
def test_native_ignore_unsupported_arrow_duration_cast(as_frame):
    data = cudf.Series(["1 day"], dtype="string[pyarrow]")
    if as_frame:
        data = data.to_frame()
    dtype = pd.ArrowDtype(pa.duration("ns"))
    with cudf.option_context("mode.pandas_compatible", True):
        with pytest.raises(
            NotImplementedError, match="require pandas parsing"
        ):
            data.astype(dtype)
        assert data.astype(dtype, errors="ignore") is data


@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
def test_native_ignore_preserves_supported_duration_clock_cast(unit):
    values = [
        "1 days 1:02:03",
        None,
        "99999 days 23:59:59",
        "106751 days 9:01:02",
    ]
    dtype = pd.ArrowDtype(pa.duration(unit))
    with cudf.option_context("mode.pandas_compatible", True):
        actual = cudf.Series(values, dtype="string[pyarrow]").astype(
            dtype, errors="ignore"
        )
    expected = pd.Series(values, dtype="string[pyarrow]").astype(dtype)
    assert_eq(expected, actual)


@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
@pytest.mark.parametrize("compatible", [True, False])
def test_native_arrow_fractional_duration_clock(unit, compatible):
    values = ["1 days 01:02:03.5", None, "106751 days 23:47:16.854775807"]
    dtype = pd.ArrowDtype(pa.duration(unit))
    with cudf.option_context("mode.pandas_compatible", compatible):
        result = cudf.Series(values, dtype="string[pyarrow]").astype(dtype)
        if PANDAS_GE_31 and (compatible or unit != "s"):
            with pytest.raises(NotImplementedError, match="pandas parsing"):
                cudf.Series(["106751 days 23:47:16.854775808"]).astype(dtype)
    ticks = (
        np.array(
            [90123500000000, np.iinfo(np.int64).max], dtype="timedelta64[ns]"
        )
        .astype(f"timedelta64[{unit}]")
        .astype(np.int64)
    )
    assert result.to_arrow().cast(pa.int64()).to_pylist() == [
        ticks[0],
        None,
        ticks[1],
    ]


def test_large_arrow_duration_clock():
    values = ["1 days 01:02:03"] * 65_536 + ["12345 days 22:33:44"]
    dtype = pd.ArrowDtype(pa.duration("ns"))
    expected = pd.Series(values, dtype="string[pyarrow]")
    with cudf.option_context("mode.pandas_compatible", True):
        source = cudf.from_pandas(expected)
        assert_eq(expected.astype(dtype), source.astype(dtype))
        # A malformed clock after the first batch must not parse as zero.
        source.iloc[-1] = "12345 days 22:33:4x"
        assert source.astype(dtype, errors="ignore") is source


@pytest.mark.parametrize("days", [106752, 1_000_000, 2_147_483_647])
def test_native_arrow_seconds_beyond_nanosecond_limit(days):
    # pandas parses through nanoseconds and raises OutOfBoundsDatetime
    # (3.0) or OutOfBoundsTimedelta (3.1). Native seconds fit directly.
    with cudf.option_context("mode.pandas_compatible", False):
        result = cudf.Series([f"{days} days 00:00:01"]).astype(
            pd.ArrowDtype(pa.duration("s"))
        )
    assert result.to_arrow().cast(pa.int64()).to_pylist() == [days * 86400 + 1]


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 Arrow duration parsing"
)
def test_native_arrow_seconds_day_overflow():
    with cudf.option_context("mode.pandas_compatible", False):
        with pytest.raises(NotImplementedError, match="pandas parsing"):
            cudf.Series(["2147483648 days 00:00:00"]).astype(
                pd.ArrowDtype(pa.duration("s"))
            )
