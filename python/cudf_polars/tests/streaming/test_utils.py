# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import asyncio
from contextlib import suppress

import pytest

import polars as pl

import pylibcudf as plc
from rapidsmpf.streaming.core.message import Message

from cudf_polars.containers import DataFrame, DataType
from cudf_polars.dsl import expr
from cudf_polars.dsl.ir import IRExecutionContext
from cudf_polars.streaming.actor_graph import utils
from cudf_polars.streaming.actor_graph.utils import ChunkStore
from cudf_polars.streaming.utils import _concat, _leaf_column_names
from cudf_polars.utils.cuda_stream import get_cuda_stream


def test_leaf_column_names():
    dt = DataType(pl.datatypes.Int32())
    a = expr.Col(dt, "a")
    b = expr.Literal(dt, 1)
    c = expr.Col(dt, "c")
    d = expr.BinOp(dt, plc.binaryop.BinaryOperator.ADD, a, b)
    e = expr.BinOp(dt, plc.binaryop.BinaryOperator.ADD, d, c)
    assert set(_leaf_column_names(e)) == {"a", "c"}


def test_concat_single_preserves_sortedness():
    stream = get_cuda_stream()
    expected = pl.DataFrame({"a": [1, 2]}).with_columns(pl.col("a").set_sorted())
    df = DataFrame.from_polars(expected, stream=stream)

    result = _concat(df, context=IRExecutionContext())

    assert result is df
    assert result.to_polars().flags == expected.flags


def test_chunk_store_clears_unconsumed_messages_on_exception(
    spmd_engine, make_table_chunk
):
    context = spmd_engine.context
    store = ChunkStore(context, reservation_context=None)
    spillable = context.spillable_messages()

    with suppress(asyncio.CancelledError), store:
        for i in range(2):
            chunk = make_table_chunk(pl.DataFrame({"a": [i]}))
            store.insert(Message(i, chunk))
        assert next(iter(store)).sequence_number == 0
        assert len(spillable.get_content_descriptions()) == 1
        raise asyncio.CancelledError

    assert len(store) == 0
    assert not spillable.get_content_descriptions()


@pytest.mark.parametrize("failure", ["sampling", "aggregation", "cancellation"])
def test_sample_inputs_cleans_failed_samples(
    spmd_engine, make_table_chunk, monkeypatch, failure
):
    context = spmd_engine.context
    channels = [context.create_channel() for _ in range(2)]
    sample_channel = utils.ChunkSampler.sample_channel
    error_type = asyncio.CancelledError if failure == "cancellation" else RuntimeError

    async def fail_sampling(self, ch_out, *, reservation_context):
        result = await sample_channel(
            self, ch_out, reservation_context=reservation_context
        )
        if self.ch_in is channels[0] and failure != "aggregation":
            raise error_type("injected failure")
        return result

    async def fail_aggregation(*args, **kwargs):
        raise error_type("injected failure")

    monkeypatch.setattr(utils.ChunkSampler, "sample_channel", fail_sampling)
    if failure == "aggregation":
        monkeypatch.setattr(utils, "aggregate_table_size_stats", fail_aggregation)

    async def produce(channel):
        chunk = make_table_chunk(pl.DataFrame({"a": [1]}))
        await channel.send(context, Message(7, chunk))
        await channel.drain(context)

    with pytest.RaisesGroup(
        pytest.RaisesExc(error_type, match="injected failure"),
        flatten_subgroups=True,
        allow_unwrapped=True,
    ):
        asyncio.run(
            utils.gather_in_task_group(
                *(produce(ch) for ch in channels),
                utils.sample_inputs(
                    context,
                    spmd_engine.comm,
                    [utils.ChunkSampler(context, ch, 1024, 1) for ch in channels],
                    0,
                    reservation_context=None,
                    channel_reservation_context=None,
                ),
            )
        )
    assert not context.spillable_messages().get_content_descriptions()
