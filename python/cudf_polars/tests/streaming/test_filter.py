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


@pytest.mark.spmd
@pytest.mark.parametrize("rows_per_partition", [3, 30])
@pytest.mark.parametrize("fallback_mode", ["warn", "raise", "warn-lazy"])
@pytest.mark.parametrize("compact", [False, True])
def test_filter_non_pointwise(
    df, spmd_engine_factory, rows_per_partition, fallback_mode, compact
):
    engine = spmd_engine_factory(
        StreamingOptions(
            max_rows_per_partition=rows_per_partition, fallback_mode=fallback_mode
        )
    )
    source = df.select(pl.col("a").sum()) if compact else df
    query = source.filter(pl.col("a") < pl.col("a").max())
    expected_source = pl.concat([df] * engine.nranks)
    if compact:
        expected_source = expected_source.select(pl.col("a").sum())
    expected = expected_source.filter(pl.col("a") < pl.col("a").max()).collect()
    if fallback_mode == "raise":
        with pytest.raises(NotImplementedError, match="This filter is not supported"):
            query.collect(engine=engine)
        return
    with warns_on_spmd(
        engine,
        UserWarning,
        match="This filter is not supported for multiple partitions.",
        when=fallback_mode == "warn"
        or (
            engine.comm.rank == 0
            and not compact
            and (rows_per_partition == 3 or engine.comm.nranks > 1)
        ),
    ):
        assert_frame_equal(query.collect(engine=engine), expected)
