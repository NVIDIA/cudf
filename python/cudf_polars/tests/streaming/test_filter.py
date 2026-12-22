# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest

import polars as pl
from polars.testing import assert_frame_equal

from cudf_polars.engine.options import StreamingOptions
from cudf_polars.testing.asserts import assert_gpu_result_equal
from cudf_polars.testing.engine_utils import warns_on_spmd


@pytest.fixture
def engine(streaming_engine_factory):
    return streaming_engine_factory(
        StreamingOptions(max_rows_per_partition=3, fallback_mode="warn"),
    )


@pytest.fixture(scope="module")
def df():
    return pl.LazyFrame(
        {
            "a": [1, 2, 3, 4, 5, 6, 7],
            "b": [1, 1, 1, 1, 1, 1, 1],
            "c": [2, 4, 6, 8, 10, 12, 14],
        }
    )


def test_filter_pointwise(df, engine):
    query = df.filter(pl.col("a") > 3)
    assert_gpu_result_equal(query, engine=engine)


def test_filter_non_pointwise(df, engine):
    query = df.filter(pl.col("a") > pl.col("a").max())
    with warns_on_spmd(
        engine,
        UserWarning,
        match="This filter is not supported for multiple partitions.",
    ):
        assert_gpu_result_equal(query, engine=engine)


@pytest.mark.spmd
@pytest.mark.parametrize(
    "mask", [pl.len().over("k") > 1, pl.col("v") > pl.col("v").mean()]
)
def test_filter_non_pointwise_one_chunk_per_rank(spmd_engine_factory, mask):
    engine = spmd_engine_factory(
        StreamingOptions(max_rows_per_partition=100, fallback_mode="silent")
    )
    local = pl.LazyFrame({"k": [0], "v": [engine.rank]})
    global_input = pl.LazyFrame({"k": [0] * engine.nranks, "v": range(engine.nranks)})
    assert_frame_equal(
        local.filter(mask).collect(engine=engine), global_input.filter(mask).collect()
    )


@pytest.mark.parametrize("strategy", ["forward", "zero"])
def test_filter_fill_null_with_strategy(engine, strategy):
    df = pl.LazyFrame({"a": [1, 2, None, None, 5, None, None]})
    query = df.filter(pl.col("a").fill_null(strategy=strategy) > 2)
    with warns_on_spmd(
        engine,
        UserWarning,
        match="This filter is not supported for multiple partitions.",
        when=strategy != "zero",
    ):
        assert_gpu_result_equal(query, engine=engine)
