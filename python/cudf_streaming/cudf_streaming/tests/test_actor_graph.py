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
    BroadcastSide,
    InputProgress,
    JoinKind,
    MetadataMode,
    allgather,
    join_broadcasted,
    join_partitioned,
    map,
    map_sync,
    parquet_directory_sink,
    parquet_scan,
    table_actor_spec,
)
from cudf_streaming.table_chunk import TableChunk
from cudf_streaming.testing import assert_eq
from rapidsmpf.memory.buffer import MemoryType
from rapidsmpf.streaming.core.message import Message
from rapidsmpf.streaming.experimental import actor_graph as generic_graph


@pytest.mark.parametrize("preserve", [True, False])
def test_collective_ids_and_metadata(context, preserve):
    received = {}
    closed = asyncio.Event()

    async def source(io):
        assert not io.inputs
        assert io.collective_ids == (17, 23)
        assert io.metadata_mode == MetadataMode.MESSAGE_BEFORE
        await closed.wait()
        await io.output.send_metadata(
            io.context, Message(0, ChannelMetadata(local_count=0))
        )
        await io.output.drain_metadata(io.context)

    async def evaluate(ctx, chunk, metadata):
        pytest.fail("map received a chunk from an empty source")

    async def sink(io):
        assert io.output is None
        assert io.collective_ids in {(29,), (31,)}
        metadata = await io.inputs[0].recv_metadata(io.context)
        assert metadata is not None
        received[io.collective_ids[0]] = ChannelMetadata.from_message(
            metadata
        ).duplicated
        assert await io.inputs[0].recv_metadata(io.context) is None
        assert await io.inputs[0].recv(io.context) is None

    async def closed_branch(io):
        await io.inputs[0].shutdown(io.context)
        closed.set()
        assert await io.inputs[0].recv(io.context) is None

    builder = ActorGraphBuilder(metadata_mode=MetadataMode.MESSAGE_BEFORE)
    root = builder.add(
        table_actor_spec(
            source,
            inputs=0,
            collective_id_count=2,
            metadata={MetadataMode.MESSAGE_BEFORE},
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
    builder.add(
        table_actor_spec(
            sink,
            inputs=1,
            outputs=0,
            collective_id_count=1,
            metadata={MetadataMode.MESSAGE_BEFORE},
        ),
        mapped,
    )
    builder.add(
        table_actor_spec(
            sink,
            inputs=1,
            outputs=0,
            collective_id_count=1,
            metadata={MetadataMode.MESSAGE_BEFORE},
        ),
        mapped,
    )
    builder.add(
        table_actor_spec(
            closed_branch,
            inputs=1,
            outputs=0,
            metadata={MetadataMode.MESSAGE_BEFORE},
        ),
        mapped,
    )
    graph = builder.build(collective_ids=[17, 23, 29, 31, 37])
    graph.run(context)
    assert received == {29: not preserve, 31: not preserve}
    with pytest.raises(ValueError, match="already been instantiated"):
        graph.instantiate(context)


def test_builder_initialization_and_output_binding(context):
    completed = []

    async def source(io):
        completed.append("source")

    async def sink(io):
        assert await io.inputs[0].recv(io.context) is None
        completed.append("sink")

    builder = ActorGraphBuilder()
    rows = builder.add(table_actor_spec(source, inputs=0))
    builder.__init__()
    assert (
        builder.add(table_actor_spec(sink, inputs=1, outputs=0), rows) is None
    )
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

    builder = ActorGraphBuilder(metadata_mode=MetadataMode.MESSAGE_BEFORE)
    rows = builder.add(parquet_scan([]))
    valid_map = actor(preserve_metadata=True)
    with pytest.raises(ValueError, match="Input does not match"):
        builder.add(valid_map)
    with pytest.raises(TypeError, match="unexpected keyword"):
        builder.add(valid_map, rows, output=False)
    with pytest.raises(TypeError, match="unexpected keyword"):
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
    async def failing_source(io):
        raise RuntimeError("injected Python actor failure")

    async def sink(io):
        assert await io.inputs[0].recv(io.context) is None

    builder = ActorGraphBuilder()
    if fails_in_native:
        root = builder.add(parquet_scan([tmp_path / "missing.parquet"]))
        builder.add(table_actor_spec(sink, inputs=1, outputs=0), root)
        error = "Unable to open file"
    else:
        root = builder.add(table_actor_spec(failing_source, inputs=0))
        builder.add(parquet_directory_sink(tmp_path / "output", ["key"]), root)
        error = "injected Python actor failure"

    with pytest.raises(ExceptionGroup) as caught:
        builder.build().run(context)
    assert caught.group_contains(RuntimeError, match=error)

    builder = ActorGraphBuilder()
    builder.add(
        table_actor_spec(sink, inputs=1, outputs=0),
        builder.add(parquet_scan([])),
    )
    builder.build().run(context)


def test_failed_factory_closes_unstarted_actors(context):
    unstarted = []

    async def source():
        pass

    def bind_source(io):
        actor = source()
        unstarted.append(actor)
        return actor

    def bind_sink(io):
        raise RuntimeError("cannot bind sink")

    builder = ActorGraphBuilder()
    builder.add(
        table_actor_spec(bind_sink, inputs=1, outputs=0),
        builder.add(table_actor_spec(bind_source, inputs=0)),
    )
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
    "mode", [MetadataMode.NO_MESSAGES, MetadataMode.MESSAGE_BEFORE]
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
                if mode == MetadataMode.MESSAGE_BEFORE:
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
        table_actor_spec(
            execute,
            inputs=2,
            outputs=0,
            metadata={MetadataMode.NO_MESSAGES, MetadataMode.MESSAGE_BEFORE},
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
        table_actor_spec(
            buffer, inputs=1, outputs=0, progress=InputProgress.DRAIN_FIRST
        ),
        rows,
    )
    builder.add(table_actor_spec(consume, inputs=1, outputs=0), rows)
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

    builder = ActorGraphBuilder(metadata_mode=MetadataMode.MESSAGE_BEFORE)
    rows = builder.add(parquet_scan([parquet_source]))
    mapped = builder.add(map(forward, preserve_metadata=True), rows)
    drain = table_actor_spec(
        drain_then_send,
        inputs=1,
        metadata={MetadataMode.MESSAGE_BEFORE},
        progress=InputProgress.DRAIN_FIRST,
    )
    branches = (builder.add(drain, mapped), builder.add(drain, rows))
    builder.add(
        table_actor_spec(
            consume,
            inputs=2,
            outputs=0,
            metadata={MetadataMode.MESSAGE_BEFORE},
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
    actor = table_actor_spec(
        consume, inputs=inputs, outputs=0, progress=progress
    )
    with pytest.raises(ValueError, match=error):
        builder.add(actor, (rows,) * inputs)
    builder.add(parquet_directory_sink(tmp_path, ["key"]), rows)
    builder.build()


def test_left_join_with_typed_empty_build(context, comm, stream):
    dtype = plc.DataType(plc.TypeId.INT32)

    def make_source(values):
        async def source(io):
            table = plc.Table(
                [plc.Column.from_iterable_of_py(values, dtype, stream)]
            )
            chunk = TableChunk.from_pylibcudf_table(
                table, stream, exclusive_view=True, br=io.context.br()
            )
            await io.output.send(io.context, Message(0, chunk))

        return table_actor_spec(source, inputs=0)

    async def sink(io):
        message = await io.inputs[0].recv(io.context)
        assert message is not None
        chunk = TableChunk.from_message(message, br=io.context.br())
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
        assert await io.inputs[0].recv(io.context) is None

    builder = ActorGraphBuilder()
    probe = builder.add(make_source([7]))
    empty = builder.add(allgather(comm), builder.add(make_source([])))
    joined = builder.add(
        join_broadcasted(
            [0], [0], kind=JoinKind.LEFT, build_side=BroadcastSide.RIGHT
        ),
        (probe, empty),
    )
    builder.add(table_actor_spec(sink, inputs=1, outputs=0), joined)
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

    async def forward(io):
        nonlocal worker_thread
        worker_thread = get_ident()
        metadata = await io.inputs[0].recv_metadata(io.context)
        assert ChannelMetadata.from_message(metadata).duplicated
        await io.output.send_metadata(
            io.context, Message(0, ChannelMetadata(local_count=2))
        )
        await io.output.drain_metadata(io.context)
        while (message := await io.inputs[0].recv(io.context)) is not None:
            await io.output.send(io.context, message)

    def forbid_async_runner(*args, **kwargs):
        pytest.fail("A native graph started the Python actor runner")

    builder = ActorGraphBuilder(metadata_mode=MetadataMode.MESSAGE_BEFORE)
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
            mapped = builder.add(
                table_actor_spec(
                    forward, inputs=1, metadata={MetadataMode.MESSAGE_BEFORE}
                ),
                mapped,
            )
        else:
            monkeypatch.setattr(
                generic_graph, "run_actor_network", forbid_async_runner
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

    async def source(io):
        chunk = TableChunk.from_pylibcudf_table(
            expected, stream, exclusive_view=False, br=io.context.br()
        )
        msg = Message(7, chunk)
        reservation, _ = io.context.br().reserve(
            MemoryType.HOST, msg.copy_cost(), allow_overbooking=True
        )
        host = TableChunk.from_message(
            msg.copy(reservation), br=io.context.br()
        )
        assert not TableChunk.is_available(host)
        await io.output.send(io.context, Message(7, host))

    async def sink(io):
        msg = await io.inputs[0].recv(io.context)
        assert msg.sequence_number == 7
        result = TableChunk.from_message(msg, br=io.context.br())
        assert TableChunk.is_available(result)
        assert_eq(result.table_view(), expected)
        assert await io.inputs[0].recv(io.context) is None

    builder = ActorGraphBuilder()
    rows = builder.add(table_actor_spec(source, inputs=0))
    rows = builder.add(
        map_sync(lambda ctx, chunk, md: chunk, estimate_bytes=lambda _: 0),
        rows,
    )
    builder.add(table_actor_spec(sink, inputs=1, outputs=0), rows)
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


@pytest.mark.parametrize("use_builder", [True, False])
def test_table_factories_with_generic_runtime(
    context, parquet_source, tmp_path, use_builder
):
    from rapidsmpf.streaming.core.actor import run_actor_network
    from rapidsmpf.streaming.core.fanout import FanoutPolicy
    from rapidsmpf.streaming.experimental.actor_graph import (
        ActorGraphBuilder as GenericBuilder,
        ActorIO as GenericIO,
        ActorSpec as GenericSpec,
        MetadataMode as GenericMetadataMode,
    )

    assert MetadataMode is GenericMetadataMode
    scan = parquet_scan([parquet_source])
    assert isinstance(scan, GenericSpec)
    sinks = [
        parquet_directory_sink(tmp_path / str(i), ["key"]) for i in range(2)
    ]
    mode = GenericMetadataMode.MESSAGE_BEFORE
    if use_builder:
        builder = GenericBuilder(
            metadata_mode=mode, fanout_factory=actor_graph.table_fanout
        )
        rows = builder.add(scan)
        for sink in sinks:
            builder.add(sink, rows)
        builder.build().run(context)
    else:
        input = context.create_channel()
        outputs = [context.create_channel() for _ in sinks]
        actors = [
            scan.bind(GenericIO(context, (), (input,), metadata_mode=mode))
        ]
        actors.append(
            actor_graph.table_fanout(
                GenericIO(context, (input,), outputs, metadata_mode=mode),
                FanoutPolicy.UNBOUNDED,
                0,
            )
        )
        actors.extend(
            sink.bind(GenericIO(context, (channel,), (), metadata_mode=mode))
            for sink, channel in zip(sinks, outputs, strict=True)
        )
        run_actor_network(context, actors=actors)
    for branch in range(2):
        assert len(list((tmp_path / str(branch)).glob("*.parquet"))) == 2
