# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import pytest

import polars as pl

import pylibcudf as plc

from cudf_polars.containers import DataType
from cudf_polars.dsl import expr
from cudf_polars.dsl.to_ast import to_ast
from cudf_polars.testing.asserts import assert_gpu_result_equal
from cudf_polars.utils.cuda_stream import get_cuda_stream


@pytest.mark.parametrize("sql", ["a % b", "MOD(a, b)", "a // b", "DIV(a, b)"])
@pytest.mark.parametrize("dtype", [pl.Int8, pl.Int32, pl.Int64, pl.Float32, pl.Float64])
def test_sql_trunc_arithmetic(
    engine: pl.GPUEngine, sql: str, dtype: pl.DataType
) -> None:
    lf = pl.LazyFrame(
        {"a": [7, -7, 7, -7, None, 1], "b": [2, 2, -2, -2, 2, None]},
        schema={"a": dtype, "b": dtype},
    )
    assert_gpu_result_equal(lf.select(pl.sql_expr(sql)), engine=engine)


@pytest.mark.parametrize(
    "sql",
    [
        "a % b",
        "a // b",
        "DIV(7, b)",
        "MOD(-7, b)",
        "a // 0",
        "a % 0",
        "a // -2",
        "a % -2",
    ],
)
def test_sql_integer_divisor(engine: pl.GPUEngine, sql: str) -> None:
    lf = pl.LazyFrame({"a": [7, -7, 0, None], "b": [0, -2, 0, 2]})
    assert_gpu_result_equal(lf.select(pl.sql_expr(sql)), engine=engine)


def test_sql_division_overflow(in_memory_engine: pl.GPUEngine) -> None:
    lf = pl.LazyFrame({"a": [-(2**63), 1], "b": [-1, 2]})
    with pytest.raises(
        pl.exceptions.ComputeError, match="overflow in integer division"
    ):
        lf.select(pl.sql_expr("DIV(a, b)")).collect(engine=in_memory_engine)


def test_sql_remainder_minimum(engine: pl.GPUEngine) -> None:
    lf = pl.LazyFrame({"a": [-(2**63), 1], "b": [-1, 2]})
    assert_gpu_result_equal(lf.select(pl.sql_expr("MOD(a, b)")), engine=engine)


def test_sql_and_python_rounding(engine: pl.GPUEngine) -> None:
    lf = pl.LazyFrame(
        {"a": [-7, 7, 7.5, -7.5], "b": [2, -2, -2, 2]},
        schema={"a": pl.Float64, "b": pl.Float64},
    )
    q = lf.select(
        sql_div=pl.sql_expr("a // b"),
        sql_mod=pl.sql_expr("a % b"),
        floor_div=pl.col("a") // pl.col("b"),
        python_mod=pl.col("a") % pl.col("b"),
    )
    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize(
    "dtype, value, divisor",
    [
        (pl.Float32, 1.0, 0.0),
        (pl.Float64, 0.0, 0.0),
        (pl.Float64, float("nan"), 1.0),
        (pl.UInt64, 2**63, 1),
    ],
)
def test_sql_invalid_quotient(
    in_memory_engine: pl.GPUEngine,
    dtype: pl.DataType,
    value: int | float,
    divisor: int | float,
) -> None:
    lf = pl.LazyFrame(
        {"a": [value, None], "b": [divisor, 1]}, schema={"a": dtype, "b": dtype}
    )
    q = lf.select(pl.sql_expr("a // b"))
    for engine in ("auto", in_memory_engine):
        with pytest.raises(pl.exceptions.InvalidOperationError):
            q.collect(engine=engine)


@pytest.mark.parametrize("dtype", [pl.Float32, pl.Float64, pl.UInt64])
def test_sql_null_quotient(engine: pl.GPUEngine, dtype: pl.DataType) -> None:
    lf = pl.LazyFrame({"a": [None, None], "b": [0, 1]}, schema={"a": dtype, "b": dtype})
    assert_gpu_result_equal(lf.select(pl.sql_expr("DIV(a, b)")), engine=engine)


def test_sql_division_rejects_unchecked_ast() -> None:
    dtype = DataType(pl.Int64())
    division = expr.SQLIntDiv(
        dtype,
        plc.binaryop.BinaryOperator.DIV,
        expr.Literal(dtype, -(2**63)),
        expr.Literal(dtype, -1),
    )
    assert to_ast(division, stream=get_cuda_stream()) is None
