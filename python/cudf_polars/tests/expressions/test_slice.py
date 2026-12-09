# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import pytest

import polars as pl

from cudf_polars.testing.asserts import assert_gpu_result_equal


@pytest.mark.parametrize(
    "zlice",
    [
        (1,),
        (1, 3),
        (-1,),
    ],
)
def test_slice(engine: pl.GPUEngine, zlice):
    df = pl.LazyFrame({"a": [0, 1, 2, 3], "b": [1, 2, 3, 4]})
    q = df.select(pl.col("a").slice(*zlice))

    assert_gpu_result_equal(q, engine=engine)


def test_slice_negative_length_raises(in_memory_engine: pl.GPUEngine):
    q = pl.LazyFrame({"a": [1, 2, 3]}).select(pl.col("a").slice(1, -1))
    with pytest.raises(pl.exceptions.ComputeError, match="unable to extract length"):
        q.collect(engine=in_memory_engine)
