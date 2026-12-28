# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import pytest

import polars as pl

from cudf_polars.testing.asserts import (
    assert_gpu_result_equal,
    assert_ir_translation_raises,
)


def test_int_ranges(engine: pl.GPUEngine) -> None:
    lf = pl.LazyFrame({"a": [7, -7, 5]})
    assert_gpu_result_equal(
        lf.select(pl.int_ranges(0, pl.col("a").abs())), engine=engine
    )


@pytest.mark.parametrize("step", [1, -2, 3, pl.col("step")])
def test_int_ranges_broadcast(engine: pl.GPUEngine, step: int | pl.Expr) -> None:
    lf = pl.LazyFrame(
        {
            "start": [1, 8, 4, -5, None, 3, 1, 3],
            "end": [8, 1, 4, 2, 2, None, 4, 1],
            "step": [3, -2, 1, 2, 1, 1, None, 1],
        }
    )
    assert_gpu_result_equal(
        lf.select(pl.int_ranges("start", "end", step)), engine=engine
    )


def test_int_ranges_empty(engine: pl.GPUEngine) -> None:
    lf = pl.LazyFrame(schema={"end": pl.Int64})
    assert_gpu_result_equal(lf.select(pl.int_ranges(0, "end")), engine=engine)


def test_int_ranges_large_bounds(engine: pl.GPUEngine) -> None:
    lf = pl.LazyFrame(
        {
            "start": [0, 0, 2**53 + 1, -(2**53), 2**63 - 1],
            "end": [2**53, 2**53 + 1, -1, 1, -(2**63)],
            "step": [2**53, 2**53, -(2**53), 2**53, -(2**63)],
        }
    )
    assert_gpu_result_equal(
        lf.select(pl.int_ranges("start", "end", "step")), engine=engine
    )


def test_int_ranges_zero_step(in_memory_engine: pl.GPUEngine) -> None:
    lf = pl.LazyFrame({"end": [4, 2], "step": [1, 0]})
    with pytest.raises(
        pl.exceptions.InvalidOperationError, match="step must not be zero"
    ):
        lf.select(pl.int_ranges(0, "end", "step")).collect(engine=in_memory_engine)


def test_int_ranges_null_bounds(engine: pl.GPUEngine) -> None:
    lf = pl.LazyFrame({"start": [None, 2, 3], "end": [3, None, 7]})
    assert_gpu_result_equal(lf.select(pl.int_ranges("start", "end", 2)), engine=engine)


def test_int_ranges_unsupported_dtype(in_memory_engine: pl.GPUEngine) -> None:
    lf = pl.LazyFrame({"a": [3, 4]})
    q = lf.select(pl.int_ranges(0, "a", dtype=pl.Int32))
    assert_ir_translation_raises(q, in_memory_engine, NotImplementedError)
