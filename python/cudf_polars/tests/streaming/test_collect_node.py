# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the actor that collects the streaming network output."""

from __future__ import annotations

import asyncio
from unittest.mock import patch

import pytest

import polars as pl
from polars.testing import assert_frame_equal

from cudf_streaming.channel_metadata import ChannelMetadata
from cudf_streaming.table_chunk import TableChunk

from cudf_polars.containers import DataFrame, DataType
from cudf_polars.dsl.ir import DataFrameScan, IRExecutionContext
from cudf_polars.streaming.actor_graph import nodes, utils


def _collect(engine, host, frames, timeout, *, send_metadata=True):
    context = engine.context
    ir_context = IRExecutionContext(
        py_executor=engine.py_executor,
        get_cuda_stream=context.br().stream_pool.get_stream,
    )
    ir = DataFrameScan(
        {name: DataType(dtype) for name, dtype in host.schema.items()}, host._df, None
    )
    result = nodes.CollectedOutput()

    async def produce(ch):
        if not send_metadata:
            await utils.shutdown_channels(context, ch)
            return
        await utils.send_metadata(ch, context, ChannelMetadata(local_count=len(frames)))
        for seq, frame in enumerate(frames):
            stream = ir_context.get_cuda_stream()
            chunk = TableChunk.from_pylibcudf_table(
                DataFrame.from_polars(frame, stream).table,
                stream,
                exclusive_view=True,
                br=context.br(),
            )
            await utils.send_chunk(
                context, ch, chunk, seq, tracer=None, reservation_context=None
            )
        await ch.drain(context)

    async def run():
        ch = context.create_channel()
        await utils.gather_in_task_group(
            produce(ch), nodes.collect_node(context, ir_context, ir, ch, result)
        )

    asyncio.run(asyncio.wait_for(run(), timeout))
    return result


@pytest.mark.parametrize("nchunks", [0, 1, 3])
def test_collect_node_concatenates_chunks(spmd_engine, timeout_seconds, nchunks):
    host = pl.DataFrame({"a": range(30), "b": [str(i) for i in range(30)]})
    frames = [host.slice(10 * i, 10) for i in range(nchunks)]

    result = _collect(spmd_engine, host, frames, timeout_seconds)

    assert [m.local_count for m in result.metadata] == [nchunks]
    assert result.df is not None
    assert_frame_equal(result.df.to_polars(), host.head(10 * nchunks))


def test_collect_node_without_metadata(spmd_engine, timeout_seconds):
    host = pl.DataFrame({"a": [1, 2, 3]})

    result = _collect(spmd_engine, host, [], timeout_seconds, send_metadata=False)

    assert result.metadata == []
    assert result.df is None


def test_network_without_result_raises(spmd_engine):
    q = pl.LazyFrame({"a": [1, 2, 3]}).select(pl.col("a") + 1)

    def skip_network(ctx, *, actors):
        for actor in actors:
            if hasattr(actor, "close"):
                actor.close()

    with (
        patch("cudf_polars.engine.core.run_actor_network", side_effect=skip_network),
        pytest.raises(RuntimeError, match="without a result"),
    ):
        q.collect(engine=spmd_engine)
