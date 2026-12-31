# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import cupy as cp
import numpy as np
import pandas as pd
import pytest

import cudf
from cudf.core._compat import PANDAS_GE_31
from cudf.testing import assert_eq


@pytest.mark.skipif(
    not PANDAS_GE_31,
    reason="Checked timedelta-array integer multiplication starts in pandas 3.1",
)
@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
@pytest.mark.parametrize(
    "operand_kind", ["scalar", "zero_dim", "zero_dim_device", "series"]
)
@pytest.mark.parametrize("reflect", [False, True])
@pytest.mark.parametrize(
    "ticks,factor",
    [
        (2**62, 2),
        (2**62, 2.0),
        (2**62 - 1, 2.0),
        (3, 2.5),
        (-(2**62), 2),
        (1, np.uint64(2**63 + 5)),
        (0, np.uint64(2**63 + 5)),
        (2**62 - 1, 2),
        (-(2**63) + 1, -1),
        (None, np.uint64(2**63 + 5)),
    ],
)
def test_timedelta_integer_multiplication_bounds(
    unit, operand_kind, reflect, ticks, factor
):
    values = np.array([0, ticks or 0, 0], dtype=np.int64).view(
        f"timedelta64[{unit}]"
    )
    values[[0, 2]] = "NaT"
    if ticks is None:
        values[:] = "NaT"
    expected_source = pd.Series(values).iloc[1:]
    source = cudf.from_pandas(pd.Series(values)).iloc[1:]
    if operand_kind == "series":
        other = pd.Series([factor, factor], index=expected_source.index)
        device_other = cudf.from_pandas(other)
    elif operand_kind == "scalar":
        other = device_other = factor
    else:
        other = np.array(factor)
        device_other = (
            cp.asarray(other) if operand_kind == "zero_dim_device" else other
        )

    def multiply(obj, operand):
        return obj.rmul(operand) if reflect else obj.mul(operand)

    try:
        expected = multiply(expected_source, other)
    except pd.errors.OutOfBoundsTimedelta:
        with pytest.raises(
            pd.errors.OutOfBoundsTimedelta,
            match=r"Overflow in (int64|timedelta) multiplication",
        ):
            multiply(source, device_other)
    else:
        assert_eq(expected, multiply(source, device_other))


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="checked timedelta multiplication"
)
def test_timedelta_multiply_unpaired_extrema():
    durations = pd.Series([2**62, 1, None], dtype="m8[ns]")
    factors = pd.Series([1, -3, 4])
    assert_eq(
        durations * factors,
        cudf.from_pandas(durations) * cudf.from_pandas(factors),
    )


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 duration arithmetic")
def test_nullable_float_duration_factor():
    times = pd.Series([2, 4], dtype="timedelta64[ns]")
    factors = pd.Series([1.5, pd.NA], dtype="Float64")
    with cudf.option_context("mode.pandas_compatible", True):
        result = cudf.from_pandas(times) * cudf.from_pandas(factors)
    assert_eq(result, times * factors)


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="checked timedelta multiplication"
)
@pytest.mark.parametrize(
    "dtype,data",
    [
        ("UInt64", {1: 2**63 + 5}),
        ("uint64", {1: 2**63 + 5, 0: 1}),
        ("UInt64", {1: 2**63 + 5, 0: 1}),
    ],
)
def test_timedelta_multiply_aligned_unsigned_overflow(dtype, data):
    durations = pd.Series([1], dtype="m8[ns]")
    factors = pd.Series(data, dtype=dtype)
    with pytest.raises(pd.errors.OutOfBoundsTimedelta):
        durations * factors
    with pytest.raises(pd.errors.OutOfBoundsTimedelta):
        cudf.from_pandas(durations).mul(cudf.from_pandas(factors))
