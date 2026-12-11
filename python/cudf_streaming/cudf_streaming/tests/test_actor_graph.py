# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
from threading import get_ident

import pylibcudf as plc
import pytest

from cudf_streaming.channel_metadata import ChannelMetadata
from cudf_streaming.experimental import actor_graph
from cudf_streaming.experimental.actor_graph import (
    ActorGraphBuilder,
    ActorSpec,
    BroadcastSide,
    InputProgress,
    JoinKind,
    MetadataMode,
    MetadataSupport,
    allgather,
    join_broadcasted,
    join_partitioned,
    map,
    map_sync,
    parquet_directory_sink,
    parquet_scan,
)
from cudf_streaming.table_chunk import TableChunk
from cudf_streaming.testing import assert_eq
from rapidsmpf.memory.buffer import MemoryType
from rapidsmpf.streaming.core.message import Message


@pytest.mark.parametrize("preserve", [True, False])
def test_collective_ids_and_metadata(context, preserve):
    received = {}
    closed = asyncio.Event()

    async def source(io):
        assert not io.inputs
        assert io.collective_ids == (17, 23)
        assert io.metadata_mode == MetadataMode.SINGLE_MESSAGE_FIRST
        await closed.wait()
        await io.output.send_metadata(
            io.context, Message(0, ChannelMetadata(local_count=0))
        )
        await io.output.drain_metadata(io.context)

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
    root = builder.add(
        ActorSpec(
            source,
            inputs=0,
            collective_id_count=2,
            metadata=MetadataSupport.SINGLE_MESSAGE_FIRST,
        )
    )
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


@pytest.mark.parametrize("synchronous", [False, True])
def test_builder_validates_builtin_maps(synchronous, tmp_path):
    async def evaluate(ctx, chunk, metadata):
        return chunk

    def evaluate_sync(ctx, chunk, metadata):
        return chunk

    def actor(**kwargs):
        if synchronous:
            return map_sync(
                evaluate_sync, estimate_bytes=lambda _: 0, **kwargs
            )
        return map(evaluate, **kwargs)

    builder = ActorGraphBuilder(
        metadata_mode=MetadataMode.SINGLE_MESSAGE_FIRST
    )
    rows = builder.add(parquet_scan([]))
    valid_map = actor(preserve_metadata=True)
    with pytest.raises(ValueError, match="Input does not match"):
        builder.add(valid_map)
    with pytest.raises(ValueError, match="Output does not match"):
        builder.add(valid_map, rows, output=False)
    with pytest.raises(ValueError, match="declares its own collective ID"):
        builder.add(valid_map, rows, collective_id_count=1)
    with pytest.raises(ValueError, match="needs a metadata policy"):
        builder.add(actor(), rows)
    mapped = builder.add(valid_map, rows)
    builder.add(parquet_directory_sink(tmp_path, ["key"]), mapped)
    builder.build()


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


@pytest.fixture
def parquet_source(tmp_path):
    source = tmp_path / "input.parquet"
    writer = plc.io.parquet.ChunkedParquetWriter.from_options(
        plc.io.parquet.ChunkedParquetWriterOptions.builder(
            plc.io.SinkInfo([str(source)])
        ).build()
    )
    writer.write(plc.Table([plc.Column.from_iterable_of_py([4, 1, 2])]))
    writer.write(plc.Table([plc.Column.from_iterable_of_py([9, 5])]))
    writer.close([])
    return source


@pytest.mark.parametrize(
    "broadcast", [False, True], ids=["partitioned", "broadcast"]
)
def test_join_with_shared_input(
    context, comm, parquet_source, tmp_path, broadcast
):
    builder = ActorGraphBuilder()
    rows = builder.add(parquet_scan([parquet_source]))
    if broadcast:
        build = builder.add(allgather(comm), rows)
        actor = join_broadcasted(
            [0], [0], kind=JoinKind.LEFT, build_side=BroadcastSide.RIGHT
        )
    else:
        build = rows
        actor = join_partitioned([0], [0], kind=JoinKind.INNER)
    with pytest.raises(ValueError, match="Input does not match"):
        builder.add(actor, rows)
    joined = builder.add(actor, (rows, build))
    destination = tmp_path / "joined"
    builder.add(parquet_directory_sink(destination, ["left", "right"]), joined)
    builder.build(collective_ids=[0] if broadcast else []).run(context)
    parts = sorted(destination.glob("*.parquet"))
    assert len(parts) == 2
    copies = comm.nranks if broadcast else 1
    for part, values in zip(parts, ([1, 2, 4], [5, 9]), strict=True):
        actual = plc.io.parquet.read_parquet(
            plc.io.parquet.ParquetReaderOptions.builder(
                plc.io.SourceInfo([str(part)])
            ).build()
        ).tbl
        orders = [plc.types.Order.ASCENDING] * 2
        null_orders = [plc.types.NullOrder.BEFORE] * 2
        assert_eq(
            plc.sorting.stable_sort(actual, orders, null_orders),
            plc.Table(
                [
                    plc.Column.from_iterable_of_py(
                        [value for value in values for _ in range(copies)]
                    )
                    for _ in range(2)
                ]
            ),
        )


@pytest.mark.parametrize("empty", [False, True], ids=["two-chunks", "empty"])
@pytest.mark.parametrize(
    "mode", [MetadataMode.NO_MESSAGES, MetadataMode.SINGLE_MESSAGE_FIRST]
)
def test_custom_actor_drains_shared_inputs_sequentially(
    context, parquet_source, empty, mode
):
    expected = [] if empty else [(0, (3, 1)), (1, (2, 1))]
    completed = []

    async def execute(io):
        assert io.metadata_mode == mode
        async with asyncio.timeout(10):
            for port in range(2):
                if mode == MetadataMode.SINGLE_MESSAGE_FIRST:
                    channel = io.inputs[port]
                    message = await channel.recv_metadata(io.context)
                    assert message is not None
                    assert ChannelMetadata.from_message(
                        message
                    ).local_count == len(expected)
                    assert await channel.recv_metadata(io.context) is None
                received = []
                while (result := await io.receive(port)) is not None:
                    sequence, chunk = result
                    received.append((sequence, chunk.shape))
                assert received == expected
                completed.append(port)

    builder = ActorGraphBuilder(metadata_mode=mode)
    rows = builder.add(parquet_scan([] if empty else [parquet_source]))
    builder.add(
        ActorSpec(
            execute, inputs=2, output=False, metadata=MetadataSupport.BOTH
        ),
        (rows, rows),
    )
    builder.build().run(context)
    assert completed == [0, 1]


def test_fanout_allows_unary_consumer_to_buffer_until_eof(
    context, parquet_source
):
    buffered = asyncio.Event()
    counts = []

    async def buffer(io):
        async with asyncio.timeout(10):
            counts.append(len([sequence async for sequence in sequences(io)]))
        buffered.set()

    async def consume(io):
        async with asyncio.timeout(10):
            await buffered.wait()
            counts.append(len([sequence async for sequence in sequences(io)]))

    async def sequences(io):
        while (item := await io.receive()) is not None:
            yield item[0]

    builder = ActorGraphBuilder()
    rows = builder.add(parquet_scan([parquet_source]))
    builder.add(
        ActorSpec(
            buffer, inputs=1, output=False, progress=InputProgress.DRAIN_FIRST
        ),
        rows,
    )
    builder.add(ActorSpec(consume, inputs=1, output=False), rows)
    builder.build().run(context)
    assert counts == [2, 2]


def test_drain_first_branches_feed_sequential_consumer(
    context, parquet_source
):
    received = []

    async def forward(ctx, chunk, metadata):
        return chunk

    async def drain_then_send(io):
        async with asyncio.timeout(10):
            metadata = await io.inputs[0].recv_metadata(io.context)
            assert metadata is not None
            pending = []
            while (item := await io.receive()) is not None:
                pending.append(item)
            assert await io.output.send_metadata(io.context, metadata)
            await io.output.drain_metadata(io.context)
            for sequence, chunk in pending:
                assert await io.send(chunk, sequence=sequence)

    async def consume(io):
        async with asyncio.timeout(10):
            for port, channel in enumerate(io.inputs):
                metadata = await channel.recv_metadata(io.context)
                assert ChannelMetadata.from_message(metadata).local_count == 2
                while (item := await io.receive(port)) is not None:
                    sequence, chunk = item
                    received.append((port, sequence, chunk.shape[0]))

    builder = ActorGraphBuilder(
        metadata_mode=MetadataMode.SINGLE_MESSAGE_FIRST
    )
    rows = builder.add(parquet_scan([parquet_source]))
    mapped = builder.add(map(forward, preserve_metadata=True), rows)
    drain = ActorSpec(
        drain_then_send,
        inputs=1,
        metadata=MetadataSupport.SINGLE_MESSAGE_FIRST,
        progress=InputProgress.DRAIN_FIRST,
    )
    branches = (builder.add(drain, mapped), builder.add(drain, rows))
    builder.add(
        ActorSpec(
            consume,
            inputs=2,
            output=False,
            metadata=MetadataSupport.SINGLE_MESSAGE_FIRST,
        ),
        branches,
    )
    builder.build().run(context)
    assert received == [(0, 0, 3), (0, 1, 2), (1, 0, 3), (1, 1, 2)]


@pytest.mark.parametrize(
    ("progress", "inputs", "error"),
    [
        (
            InputProgress.DRAIN_FIRST,
            2,
            "Declared input progress requires exactly one input",
        ),
        (InputProgress.CHUNKWISE, 1, "Chunkwise progress needs an output"),
    ],
)
def test_invalid_input_progress(progress, inputs, error, tmp_path):
    async def consume(io):
        pass

    builder = ActorGraphBuilder()
    rows = builder.add(parquet_scan([]))
    actor = ActorSpec(consume, inputs=inputs, output=False, progress=progress)
    with pytest.raises(ValueError, match=error):
        builder.add(actor, (rows,) * inputs)
    builder.add(parquet_directory_sink(tmp_path, ["key"]), rows)
    builder.build()


def test_left_join_with_typed_empty_build(context, comm, stream):
    dtype = plc.DataType(plc.TypeId.INT32)

    def make_source(values):
        async def source(ctx, ch_in, ch_out, ids, mode):
            table = plc.Table(
                [plc.Column.from_iterable_of_py(values, dtype, stream)]
            )
            chunk = TableChunk.from_pylibcudf_table(
                table, stream, exclusive_view=True, br=ctx.br()
            )
            await ch_out.send(ctx, Message(0, chunk))

        return source

    async def sink(ctx, ch_in, ch_out, ids, mode):
        message = await ch_in.recv(ctx)
        assert message is not None
        chunk = TableChunk.from_message(message, br=ctx.br())
        chunk.stream.synchronize()
        actual = chunk.table_view()
        assert (actual.num_rows(), actual.num_columns()) == (1, 2)
        left, right = actual.columns()
        assert_eq(
            plc.Table([left]),
            plc.Table([plc.Column.from_iterable_of_py([7], dtype, stream)]),
        )
        assert right.type() == dtype
        assert right.null_count() == 1
        assert await ch_in.recv(ctx) is None

    builder = ActorGraphBuilder()
    probe = builder.add(make_source([7]))
    empty = builder.add(allgather(comm), builder.add(make_source([])))
    joined = builder.add(
        join_broadcasted(
            [0], [0], kind=JoinKind.LEFT, build_side=BroadcastSide.RIGHT
        ),
        (probe, empty),
    )
    builder.add(sink, joined, output=False)
    builder.build(collective_ids=[0]).run(context)


@pytest.mark.parametrize("mode", ["async", "sync", "mixed"])
def test_native_parquet_round_trip(
    context, parquet_source, tmp_path, monkeypatch, mode
):
    destination = tmp_path / "output"
    seen = []
    caller = get_ident()
    callback_thread = worker_thread = None

    def evaluate(ctx, chunk, metadata):
        nonlocal callback_thread
        callback_thread = get_ident()
        assert get_ident() != caller
        assert ctx is context
        assert metadata.local_count == 2
        assert TableChunk.is_available(chunk)
        sorted_table = plc.sorting.stable_sort(
            chunk.table_view(),
            [plc.types.Order.ASCENDING],
            [plc.types.NullOrder.BEFORE],
            stream=chunk.stream,
            mr=ctx.br().device_mr,
        )
        seen.append(metadata)
        return TableChunk.from_pylibcudf_table(
            sorted_table, chunk.stream, exclusive_view=True, br=ctx.br()
        )

    async def evaluate_async(ctx, chunk, metadata):
        chunk = await chunk.make_available_or_wait(ctx, net_memory_delta=0)
        return evaluate(ctx, chunk, metadata)

    async def forward(ctx, ch_in, ch_out, ids, mode):
        nonlocal worker_thread
        worker_thread = get_ident()
        metadata = await ch_in.recv_metadata(ctx)
        assert ChannelMetadata.from_message(metadata).duplicated
        await ch_out.send_metadata(
            ctx, Message(0, ChannelMetadata(local_count=2))
        )
        await ch_out.drain_metadata(ctx)
        while (message := await ch_in.recv(ctx)) is not None:
            await ch_out.send(ctx, message)

    def forbid_async_runner(*args, **kwargs):
        pytest.fail("A native graph started the Python actor runner")

    builder = ActorGraphBuilder(
        metadata_mode=MetadataMode.SINGLE_MESSAGE_FIRST
    )
    rows = builder.add(parquet_scan([parquet_source]))
    if mode == "async":
        mapped = builder.add(map(evaluate_async, preserve_metadata=True), rows)
    else:

        def transform(ctx, metadata):
            assert not metadata.duplicated
            return ChannelMetadata(metadata.local_count, duplicated=True)

        mapped = builder.add(
            map_sync(
                evaluate,
                estimate_bytes=lambda size: size,
                transform_metadata=transform,
            ),
            rows,
        )
        if mode == "mixed":
            mapped = builder.add(forward, mapped)
        else:
            monkeypatch.setattr(
                actor_graph, "run_actor_network", forbid_async_runner
            )
    builder.add(parquet_directory_sink(destination, ["key"]), mapped)
    builder.build().run(context)

    assert len(seen) == 2 and seen[0] is seen[1]
    if mode == "mixed":
        assert worker_thread != callback_thread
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


def test_sync_map_reloads_host_chunk(context, stream):
    expected = plc.Table(
        [plc.Column.from_iterable_of_py([2, 4, 8], stream=stream)]
    )

    async def source(ctx, ch_in, ch_out, ids, mode):
        chunk = TableChunk.from_pylibcudf_table(
            expected, stream, exclusive_view=False, br=ctx.br()
        )
        msg = Message(7, chunk)
        reservation, _ = ctx.br().reserve(
            MemoryType.HOST, msg.copy_cost(), allow_overbooking=True
        )
        host = TableChunk.from_message(msg.copy(reservation), br=ctx.br())
        assert not TableChunk.is_available(host)
        await ch_out.send(ctx, Message(7, host))

    async def sink(ctx, ch_in, ch_out, ids, mode):
        msg = await ch_in.recv(ctx)
        assert msg.sequence_number == 7
        result = TableChunk.from_message(msg, br=ctx.br())
        assert TableChunk.is_available(result)
        assert_eq(result.table_view(), expected)
        assert await ch_in.recv(ctx) is None

    builder = ActorGraphBuilder()
    rows = builder.add(source)
    rows = builder.add(
        map_sync(lambda ctx, chunk, md: chunk, estimate_bytes=lambda _: 0),
        rows,
    )
    builder.add(sink, rows, output=False)
    builder.build().run(context)


@pytest.mark.parametrize("callback_error", [True, False])
def test_native_callback_failure_keeps_context_usable(
    context, parquet_source, tmp_path, callback_error
):
    async def unexpected_coroutine():
        pass

    def evaluate(ctx, chunk, metadata):
        if callback_error:
            raise RuntimeError("injected callback error")
        return unexpected_coroutine()

    def build(callback, destination):
        builder = ActorGraphBuilder()
        rows = builder.add(parquet_scan([parquet_source]))
        rows = builder.add(
            map_sync(callback, estimate_bytes=lambda _: 0), rows
        )
        builder.add(parquet_directory_sink(destination, ["key"]), rows)
        return builder.build()

    destination = tmp_path / "failed"
    error = (
        "injected callback error"
        if callback_error
        else "Synchronous map evaluator must return"
    )
    with pytest.raises((RuntimeError, ValueError), match=error):
        build(evaluate, destination).run(context)
    assert not list(destination.glob("*"))
    output = tmp_path / "forwarded"
    build(lambda ctx, chunk, metadata: chunk, output).run(context)
    assert len(list(output.glob("*.parquet"))) == 2
