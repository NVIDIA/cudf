# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import pytest

import polars as pl

from cudf_polars.testing.asserts import assert_gpu_result_equal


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
