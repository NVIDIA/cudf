# SPDX-FileCopyrightText: Copyright (c) 2026-2027, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import pytest

import polars as pl

from cudf_polars.testing.asserts import (
    assert_gpu_result_equal,
    assert_ir_translation_raises,
)


@pytest.mark.parametrize("inner", [pl.Int64, pl.Float32, pl.Boolean])
def test_array_len(engine: pl.GPUEngine, inner: pl.DataType) -> None:
    lf = pl.LazyFrame(
        {"a": pl.Series([[1, 0, 1], [0, 1, 1], [1, 1, 0]]).cast(pl.Array(inner, 3))}
    )
    q = lf.select(pl.col("a").arr.len())
    assert_gpu_result_equal(q, engine=engine)


def test_array_len_with_inner_nulls(engine: pl.GPUEngine) -> None:
    lf = pl.LazyFrame(
        {"a": pl.Series([[1, None], [None, 2], [3, 4]], dtype=pl.Array(pl.Int64, 2))}
    )
    q = lf.select(pl.col("a").arr.len())
    assert_gpu_result_equal(q, engine=engine)


def test_array_len_with_columns(engine: pl.GPUEngine) -> None:
    lf = pl.LazyFrame(
        {
            "a": pl.Series([[1, 2], [3, 4], [5, 6]], dtype=pl.Array(pl.Int64, 2)),
            "b": [1, 2, 3],
        }
    )
    q = lf.with_columns(n=pl.col("a").arr.len() + pl.col("b"))
    assert_gpu_result_equal(q, engine=engine)


def test_array_len_empty(engine: pl.GPUEngine) -> None:
    lf = pl.LazyFrame({"a": pl.Series([], dtype=pl.Array(pl.Int64, 2))})
    q = lf.select(pl.col("a").arr.len())
    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize("inner", [pl.Int64, pl.Float32, pl.Boolean])
def test_array_to_list(engine: pl.GPUEngine, inner: pl.DataType) -> None:
    values = pl.Series([[1, 0], [None, 1], None]).cast(pl.Array(inner, 2))
    lf = pl.LazyFrame({"a": values})
    q = lf.with_columns(items=pl.col("a").arr.to_list())
    assert_gpu_result_equal(q, engine=engine)


def test_array_to_list_empty(engine: pl.GPUEngine) -> None:
    lf = pl.LazyFrame({"a": pl.Series([], dtype=pl.Array(pl.Int64, 2))})
    q = lf.select(pl.col("a").arr.to_list())
    assert_gpu_result_equal(q, engine=engine)


@pytest.fixture(params=["sum", "min", "max", "mean"])
def op(request: pytest.FixtureRequest) -> str:
    """Name of an ``arr`` namespace reduction."""
    return request.param


@pytest.mark.parametrize(
    "inner", [pl.Int8, pl.UInt32, pl.Int64, pl.Float32, pl.Float64]
)
def test_array_reduction(engine: pl.GPUEngine, op: str, inner: pl.DataType) -> None:
    lf = pl.LazyFrame(
        {"a": pl.Series([[1, 2, 3], [4, 5, 6], [0, 0, 7]]).cast(pl.Array(inner, 3))}
    )
    q = lf.select(getattr(pl.col("a").arr, op)())
    assert_gpu_result_equal(q, engine=engine)


def test_array_reduction_nulls(engine: pl.GPUEngine, op: str) -> None:
    lf = pl.LazyFrame(
        {
            "a": pl.Series(
                [[1, None, 3], None, [None, None, None], [4, 5, 6]],
                dtype=pl.Array(pl.Int64, 3),
            )
        }
    )
    q = lf.select(getattr(pl.col("a").arr, op)())
    assert_gpu_result_equal(q, engine=engine)


def test_array_reduction_empty(engine: pl.GPUEngine, op: str) -> None:
    lf = pl.LazyFrame({"a": pl.Series([], dtype=pl.Array(pl.Int64, 2))})
    q = lf.select(getattr(pl.col("a").arr, op)())
    assert_gpu_result_equal(q, engine=engine)


def test_array_reduction_with_columns(engine: pl.GPUEngine, op: str) -> None:
    lf = pl.LazyFrame(
        {
            "a": pl.Series([[1, 2], [3, 4], [5, 6]], dtype=pl.Array(pl.Int64, 2)),
            "b": [10, 20, 30],
        }
    )
    q = lf.with_columns(n=getattr(pl.col("a").arr, op)() + pl.col("b"))
    assert_gpu_result_equal(q, engine=engine)


def test_array_reduction_unsupported_inner(
    in_memory_engine: pl.GPUEngine, op: str
) -> None:
    lf = pl.LazyFrame({"a": pl.Series([[True, False]], dtype=pl.Array(pl.Boolean, 2))})
    q = lf.select(getattr(pl.col("a").arr, op)())
    assert_ir_translation_raises(q, in_memory_engine, NotImplementedError)


def test_array_reduction_nan(engine: pl.GPUEngine, op: str) -> None:
    nan = float("nan")
    lf = pl.LazyFrame(
        {
            "a": pl.Series(
                [
                    [1.0, nan],
                    [nan, nan],
                    [nan, 2.0],
                    [None, nan],
                    [3.0, None],
                    [None, None],
                    None,
                ],
                dtype=pl.Array(pl.Float64, 2),
            )
        }
    )
    q = lf.select(getattr(pl.col("a").arr, op)())
    assert_gpu_result_equal(q, engine=engine)


def test_array_reduction_no_null_rows(engine: pl.GPUEngine, op: str) -> None:
    lf = pl.LazyFrame(
        {"a": pl.Series([[1, None], [None, None]], dtype=pl.Array(pl.UInt32, 2))}
    )
    q = lf.select(getattr(pl.col("a").arr, op)())
    assert_gpu_result_equal(q, engine=engine)
