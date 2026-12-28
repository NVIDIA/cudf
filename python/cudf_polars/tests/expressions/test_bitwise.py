# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import pytest

import polars as pl

from cudf_polars.containers import DataType
from cudf_polars.dsl import expr
from cudf_polars.testing.asserts import (
    assert_gpu_result_equal,
    assert_ir_translation_raises,
)


@pytest.mark.parametrize(
    "dtype,bits",
    [
        (pl.Int8, 8),
        (pl.Int16, 16),
        (pl.Int32, 32),
        (pl.Int64, 64),
        (pl.UInt8, 8),
        (pl.UInt16, 16),
        (pl.UInt32, 32),
        (pl.UInt64, 64),
    ],
)
@pytest.mark.parametrize(
    "operation",
    [
        "bitwise_count_ones",
        "bitwise_count_zeros",
        "bitwise_leading_ones",
        "bitwise_leading_zeros",
    ],
)
def test_bitwise_count_integer(
    engine: pl.GPUEngine, dtype: pl.DataType, bits: int, operation: str
) -> None:
    if dtype.is_signed_integer():
        lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    else:
        lo, hi = 0, (1 << bits) - 1
    patterns = (
        0xFCEF_0123,
        0xFFFF_FFFF,
        0xFFF0_FFE1_ABCD_EF01,
        0xAAAA_AAAA_AAAA_AAAA,
    )
    leading_ones = tuple(
        ((1 << count) - 1) << (bits - count) for count in range(bits + 1)
    )
    leading_zeros = tuple((1 << count) - 1 for count in range(bits + 1))
    masked = tuple(
        pattern & ((1 << bits) - 1)
        for pattern in (*patterns, *leading_ones, *leading_zeros)
    )
    values = tuple(value - (1 << bits) if value > hi else value for value in masked)
    if (
        operation in {"bitwise_leading_ones", "bitwise_leading_zeros"}
        and dtype == pl.Int64
    ):
        values = (*values, 7, -7, 5)
    lf = pl.LazyFrame({"a": pl.Series([0, 1, 6, lo, hi, *values, None], dtype=dtype)})
    q = lf.select(getattr(pl.col("a"), operation)())
    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize(
    "operation",
    [
        "bitwise_count_ones",
        "bitwise_count_zeros",
        "bitwise_leading_ones",
        "bitwise_leading_zeros",
    ],
)
def test_bitwise_count_boolean(engine: pl.GPUEngine, operation: str) -> None:
    lf = pl.LazyFrame({"a": [True, False, None]})
    q = lf.select(getattr(pl.col("a"), operation)())
    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize(
    "operation",
    [
        "bitwise_count_ones",
        "bitwise_count_zeros",
        "bitwise_leading_ones",
        "bitwise_leading_zeros",
    ],
)
def test_bitwise_count_all_null(engine: pl.GPUEngine, operation: str) -> None:
    lf = pl.LazyFrame({"a": pl.Series([None, None], dtype=pl.UInt64)})
    q = lf.select(getattr(pl.col("a"), operation)())
    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize(
    "operation",
    [
        "bitwise_count_ones",
        "bitwise_count_zeros",
        "bitwise_leading_ones",
        "bitwise_leading_zeros",
    ],
)
def test_bitwise_count_literal(engine: pl.GPUEngine, operation: str) -> None:
    lf = pl.LazyFrame({"a": [1, 2, 3]})
    q = lf.with_columns(getattr(pl.lit(-1, dtype=pl.Int16), operation)().alias("b"))
    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize(
    "operation",
    [
        "bitwise_count_ones",
        "bitwise_count_zeros",
        "bitwise_leading_ones",
        "bitwise_leading_zeros",
    ],
)
def test_bitwise_count_all_scalar(engine: pl.GPUEngine, operation: str) -> None:
    lf = pl.LazyFrame({"a": [1, 2, 3]})
    q = lf.select(getattr(pl.lit(-1, dtype=pl.Int8), operation)())
    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize(
    "operation",
    [
        "bitwise_count_ones",
        "bitwise_count_zeros",
        "bitwise_leading_ones",
        "bitwise_leading_zeros",
    ],
)
def test_bitwise_count_empty(engine: pl.GPUEngine, operation: str) -> None:
    lf = pl.LazyFrame({"a": pl.Series([], dtype=pl.Int32)})
    q = lf.select(getattr(pl.col("a"), operation)())
    assert_gpu_result_equal(q, engine=engine)


def test_bitwise_count_ones_sql(engine: pl.GPUEngine) -> None:
    lf = pl.LazyFrame({"x": [20, 32, 50, 88, 128], "y": [-128, 0, 10, -1, None]})
    q = lf.sql("SELECT BITCOUNT(x) AS x_bits_set, BIT_COUNT(y) AS y_bits_set FROM self")
    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize(
    "func",
    [
        "bitwise_trailing_ones",
        "bitwise_trailing_zeros",
        "bitwise_and",
        "bitwise_or",
        "bitwise_xor",
    ],
)
def test_bitwise_function_not_supported(
    in_memory_engine: pl.GPUEngine, func: str
) -> None:
    lf = pl.LazyFrame({"a": pl.Series([1, 2, 3], dtype=pl.Int32)})
    q = lf.select(getattr(pl.col("a"), func)())
    assert_ir_translation_raises(q, in_memory_engine, NotImplementedError)


@pytest.mark.parametrize(
    "name",
    [
        expr.BitwiseFunction.Name.CountOnes,
        expr.BitwiseFunction.Name.CountZeros,
        expr.BitwiseFunction.Name.LeadingOnes,
        expr.BitwiseFunction.Name.LeadingZeros,
    ],
)
def test_bitwise_count_dtype_not_supported(name: expr.BitwiseFunction.Name) -> None:
    child = expr.Col(DataType(pl.Float64()), "a")
    with pytest.raises(NotImplementedError, match="Float64"):
        expr.BitwiseFunction(DataType(pl.UInt32()), name, (), child)
