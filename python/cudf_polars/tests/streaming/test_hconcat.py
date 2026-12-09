# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import replace

import pytest

import polars as pl
from polars.testing import assert_frame_equal

import cudf_polars.streaming.actor_graph.repartition as repartition_actors
from cudf_polars.engine.options import StreamingOptions
from cudf_polars.streaming.actor_graph.tracing import ActorTracer
from cudf_polars.testing.asserts import assert_gpu_result_equal


def test_user_hconcat_falls_back_for_multiple_partitions(spmd_engine_factory) -> None:
    engine = spmd_engine_factory(
        StreamingOptions(
            max_rows_per_partition=2,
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
@pytest.mark.parametrize(
    "left_nonempty,right_nonempty",
    [(True, True), (True, False), (False, True), (False, False)],
)
def test_hconcat_fallback_assembles_shared_inputs(
    tmp_path, spmd_engine_factory, monkeypatch, left_nonempty, right_nonempty
):
    engine = spmd_engine_factory(
        StreamingOptions(
            target_partition_size=1, fallback_mode="silent", raise_on_fail=True
        )
    )
    path = tmp_path / "shared.parquet"
    pl.DataFrame({"a": [1, 2, 3, 4, 5]}).write_parquet(path)
    source = pl.scan_parquet(path)
    left = source.filter(pl.col("a") > (0 if left_nonempty else 10)).select(
        pl.col("a").alias("left")
    )
    right = source.filter(pl.col("a") > (0 if right_nonempty else 10)).select(
        pl.col("a").alias("right")
    )
    query = pl.concat([left, right], how="horizontal_extend")
    tracer = ActorTracer()
    ir_context_for_node = repartition_actors.ir_context_for_node
    monkeypatch.setattr(
        repartition_actors,
        "ir_context_for_node",
        lambda rec, ir: replace(ir_context_for_node(rec, ir), tracer=tracer),
    )
    expected = query.collect()
    assert_frame_equal(query.collect(engine=engine), expected)
    assert tracer.row_count == expected.height
    if expected.height:
        assert tracer.chunk_count == 1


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
