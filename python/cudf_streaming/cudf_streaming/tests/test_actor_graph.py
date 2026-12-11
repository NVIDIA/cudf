# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio

import pylibcudf as plc
import pytest

from cudf_streaming.channel_metadata import ChannelMetadata
from cudf_streaming.experimental.actor_graph import (
    ActorGraphBuilder,
    MetadataMode,
    map,
    parquet_directory_sink,
    parquet_scan,
)
from cudf_streaming.table_chunk import TableChunk
from cudf_streaming.testing import assert_eq
from rapidsmpf.streaming.core.message import Message


@pytest.mark.parametrize("preserve", [True, False])
def test_collective_ids_and_metadata(context, preserve):
    received = {}
    closed = asyncio.Event()

    async def source(ctx, ch_in, ch_out, ids, mode):
        assert ch_in is None
        assert ids == (17, 23)
        assert mode == MetadataMode.SINGLE_MESSAGE_FIRST
        await closed.wait()
        await ch_out.send_metadata(
            ctx, Message(0, ChannelMetadata(local_count=0))
        )
        await ch_out.drain_metadata(ctx)

    async def evaluate(ctx, chunk, metadata):
        pytest.fail("map received a chunk from an empty source")

    async def sink(ctx, ch_in, ch_out, ids, mode):
        assert ch_out is None
        assert ids in {(29,), (31,)}
        metadata = await ch_in.recv_metadata(ctx)
        assert metadata is not None
        received[ids[0]] = ChannelMetadata.from_message(metadata).duplicated
        assert await ch_in.recv_metadata(ctx) is None
        assert await ch_in.recv(ctx) is None

    async def closed_branch(ctx, ch_in, ch_out, ids, mode):
        await ch_in.shutdown(ctx)
        closed.set()
        assert await ch_in.recv(ctx) is None

    builder = ActorGraphBuilder(
        metadata_mode=MetadataMode.SINGLE_MESSAGE_FIRST
    )
    root = builder.add(source, collective_id_count=2)
    actor = (
        map(evaluate, preserve_metadata=True)
        if preserve
        else map(
            evaluate,
            transform_metadata=lambda ctx, _: ChannelMetadata(
                0, duplicated=True
            ),
        )
    )
    mapped = builder.add(actor, root)
    builder.add(sink, mapped, output=False, collective_id_count=1)
    builder.add(sink, mapped, output=False, collective_id_count=1)
    builder.add(closed_branch, mapped, output=False)
    graph = builder.build(collective_ids=[17, 23, 29, 31, 37])
    graph.run(context)
    assert received == {29: not preserve, 31: not preserve}
    with pytest.raises(ValueError, match="already been instantiated"):
        graph.instantiate(context)


def test_builder_initialization_and_output_binding(context):
    completed = []

    async def source(ctx, ch_in, ch_out, ids, mode):
        completed.append("source")

    async def sink(ctx, ch_in, ch_out, ids, mode):
        assert await ch_in.recv(ctx) is None
        completed.append("sink")

    class SinkOutput:
        def __init__(self):
            self.checked = False

        def __bool__(self):
            assert not self.checked
            self.checked = True
            return False

    builder = ActorGraphBuilder()
    rows = builder.add(source)
    builder.__init__()
    assert builder.add(sink, rows, output=SinkOutput()) is None
    builder.build().run(context)
    assert set(completed) == {"source", "sink"}


@pytest.mark.parametrize("fails_in_native", [True, False])
def test_mixed_actor_failure_keeps_context_usable(
    context, tmp_path, fails_in_native
):
    async def failing_source(ctx, ch_in, ch_out, ids, mode):
        raise RuntimeError("injected Python actor failure")

    async def sink(ctx, ch_in, ch_out, ids, mode):
        assert await ch_in.recv(ctx) is None

    builder = ActorGraphBuilder()
    if fails_in_native:
        root = builder.add(parquet_scan([tmp_path / "missing.parquet"]))
        builder.add(sink, root, output=False)
        error = "Unable to open file"
    else:
        root = builder.add(failing_source)
        builder.add(parquet_directory_sink(tmp_path / "output", ["key"]), root)
        error = "injected Python actor failure"

    with pytest.raises(ExceptionGroup) as caught:
        builder.build().run(context)
    assert caught.group_contains(RuntimeError, match=error)

    builder = ActorGraphBuilder()
    builder.add(sink, builder.add(parquet_scan([])), output=False)
    builder.build().run(context)


def test_failed_factory_closes_unstarted_actors(context):
    unstarted = []

    async def source():
        pass

    def bind_source(ctx, ch_in, ch_out, ids, mode):
        actor = source()
        unstarted.append(actor)
        return actor

    def bind_sink(ctx, ch_in, ch_out, ids, mode):
        raise RuntimeError("cannot bind sink")

    builder = ActorGraphBuilder()
    builder.add(bind_sink, builder.add(bind_source), output=False)
    with pytest.raises(RuntimeError, match="cannot bind sink"):
        builder.build().instantiate(context)
    assert unstarted[0].cr_frame is None


def test_native_parquet_round_trip(context, tmp_path):
    source = tmp_path / "input.parquet"
    destination = tmp_path / "output"
    writer = plc.io.parquet.ChunkedParquetWriter.from_options(
        plc.io.parquet.ChunkedParquetWriterOptions.builder(
            plc.io.SinkInfo([str(source)])
        ).build()
    )
    writer.write(plc.Table([plc.Column.from_iterable_of_py([4, 1, 2])]))
    writer.write(plc.Table([plc.Column.from_iterable_of_py([9, 5])]))
    writer.close([])
    seen = []

    async def evaluate(ctx, chunk, metadata):
        assert metadata.local_count == 2
        seen.append(metadata.local_count)
        chunk = await chunk.make_available_or_wait(ctx, net_memory_delta=0)
        sorted_table = plc.sorting.stable_sort(
            chunk.table_view(),
            [plc.types.Order.ASCENDING],
            [plc.types.NullOrder.BEFORE],
            stream=chunk.stream,
        )
        return TableChunk.from_pylibcudf_table(
            sorted_table, chunk.stream, exclusive_view=True, br=ctx.br()
        )

    builder = ActorGraphBuilder(
        metadata_mode=MetadataMode.SINGLE_MESSAGE_FIRST
    )
    rows = builder.add(parquet_scan([source]))
    mapped = builder.add(map(evaluate, preserve_metadata=True), rows)
    builder.add(parquet_directory_sink(destination, ["key"]), mapped)
    builder.build().run(context)

    assert seen == [2, 2]
    parts = sorted(destination.glob("*.parquet"))
    assert [part.name for part in parts] == [
        "part-0.parquet",
        "part-1.parquet",
    ]
    for part, values in zip(parts, ([1, 2, 4], [5, 9]), strict=True):
        result = plc.io.parquet.read_parquet(
            plc.io.parquet.ParquetReaderOptions.builder(
                plc.io.SourceInfo([str(part)])
            ).build()
        )
        assert_eq(
            result.tbl, plc.Table([plc.Column.from_iterable_of_py(values)])
        )
