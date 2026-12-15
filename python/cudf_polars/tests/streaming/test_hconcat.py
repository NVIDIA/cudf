# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest

import polars as pl
from polars.testing import assert_frame_equal

from cudf_polars.engine.options import StreamingOptions
from cudf_polars.streaming.actor_graph import repartition as repartition_actors
from cudf_polars.testing.asserts import assert_gpu_result_equal


@pytest.mark.parametrize("rows_per_partition", [2, 100])
def test_user_hconcat_eager_fallback(spmd_engine_factory, rows_per_partition) -> None:
    engine = spmd_engine_factory(
        StreamingOptions(
            max_rows_per_partition=rows_per_partition,
            fallback_mode="raise",
            raise_on_fail=True,
        )
    )
    left = pl.LazyFrame({"a": [1, 2, 3]})
    right = pl.LazyFrame({"b": [4, 5, 6]})
    q = pl.concat([left, right], how="horizontal")

    with pytest.raises(
        NotImplementedError, match="HConcat is not supported for multiple partitions"
    ):
        assert_gpu_result_equal(q, engine=engine)


@pytest.mark.spmd
@pytest.mark.parametrize("ordinary_consumer", [False, True])
def test_fallback_reuses_shared_input_assembly(
    spmd_engine_factory, monkeypatch, ordinary_consumer
):
    engine = spmd_engine_factory(
        StreamingOptions(max_rows_per_partition=2, fallback_mode="silent")
    )
    source = pl.LazyFrame({"a": [None, 1, None, 3]})
    expressions = [
        pl.col("a").forward_fill().alias("left"),
        pl.col("a").backward_fill().alias("right"),
    ]
    if ordinary_consumer:
        expressions.append(pl.col("a").alias("original"))
    query = pl.concat([source.select(e) for e in expressions], how="horizontal")
    concatenate = repartition_actors.concatenate_actor
    assemblies = 0

    async def count_assemblies(context, comm, ir, *args, **kwargs):
        nonlocal assemblies
        assemblies += tuple(ir.schema) == ("a",)
        await concatenate(context, comm, ir, *args, **kwargs)

    monkeypatch.setattr(repartition_actors, "concatenate_actor", count_assemblies)
    expected = pl.concat([source] * engine.nranks).select(expressions).collect()
    result = query.collect(engine=engine)
    assert_frame_equal(result, expected)
    assert assemblies == 1
