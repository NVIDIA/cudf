# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import gc
from typing import TYPE_CHECKING

import cupy
import pyarrow as pa
import pylibcudf as plc
import pytest

from cudf_streaming.partition_utils import (
    packed_data_from_cudf_packed_columns,
)
from cudf_streaming.table_chunk import (
    ArrowHostArray,
    TableChunk,
    make_table_chunks_available_or_wait,
)
from cudf_streaming.testing import assert_eq, record_reservation_events
from rapidsmpf.cuda_stream import is_equal_streams
from rapidsmpf.memory.buffer import MemoryType
from rapidsmpf.memory.content_description import ContentDescription
from rapidsmpf.memory.packed_data import PackedData
from rapidsmpf.memory.reservation_events import ReservationContextCreator
from rapidsmpf.streaming.core.actor import define_actor, run_actor_network
from rapidsmpf.streaming.core.message import Message
from rapidsmpf.streaming.core.spillable_messages import SpillableMessages

if TYPE_CHECKING:
    from collections.abc import Callable

    from cudf_streaming.table_chunk import _ArrowArrayExportable
    from rapidsmpf.memory.memory_reservation import MemoryReservation
    from rapidsmpf.streaming.core.context import Context
    from rmm.pylibrmm.stream import Stream


def random_table(nbytes: int) -> plc.Table:
    assert nbytes % 4 == 0
    return plc.Table(
        [
            plc.Column.from_array(
                cupy.random.random(nbytes // 4, dtype=cupy.float32)
            )
        ]
    )


@pytest.mark.parametrize(
    "exclusive_view",
    [True, False],
)
def test_roundtrip(
    context: Context, stream: Stream, *, exclusive_view: bool
) -> None:
    seq = 42
    expect = random_table(1024)
    table_chunk = TableChunk.from_pylibcudf_table(
        expect, stream, exclusive_view=exclusive_view, br=context.br()
    )
    assert is_equal_streams(table_chunk.stream, stream)
    assert TableChunk.is_available(table_chunk)
    assert table_chunk.make_available_cost() == 0
    assert table_chunk.is_spillable() == exclusive_view
    assert_eq(expect, table_chunk.table_view())

    # Message roundtrip check.
    msg1 = Message(seq, table_chunk)
    assert msg1.sequence_number == seq
    assert msg1.get_content_description() == ContentDescription(
        content_sizes={
            MemoryType.DEVICE: 1024,
            MemoryType.PINNED_HOST: 0,
            MemoryType.HOST: 0,
            MemoryType.DISK: 0,
        },
        spillable=exclusive_view,
    )

    # Make a copy of msg1 in host memory.
    assert msg1.copy_cost() == 1024
    res, _ = context.br().reserve(
        MemoryType.HOST, 1024, allow_overbooking=True
    )
    msg2 = msg1.copy(res)
    assert res.size == 0

    # msg1 is availabe
    table_chunk2 = TableChunk.from_message(msg1, br=context.br())
    assert is_equal_streams(table_chunk2.stream, stream)
    assert TableChunk.is_available(table_chunk2)
    assert table_chunk2.make_available_cost() == 0
    assert_eq(expect, table_chunk2.table_view())

    # Make a copy of msg2 back to device memory.
    assert msg2.copy_cost() == 1024
    res, _ = context.br().reserve(
        MemoryType.DEVICE, 1024, allow_overbooking=True
    )
    msg3 = msg2.copy(res)
    assert res.size == 0

    # msg2 is on host and is not availabe
    table_chunk3 = TableChunk.from_message(msg2, br=context.br())
    assert is_equal_streams(table_chunk3.stream, stream)
    assert not TableChunk.is_available(table_chunk3)
    assert table_chunk3.make_available_cost() == 1024
    # but we can make its table available using `make_available()`.
    res, _ = context.br().reserve(
        MemoryType.DEVICE, 1024, allow_overbooking=True
    )
    table_chunk4 = table_chunk3.make_available(res)
    assert is_equal_streams(table_chunk4.stream, stream)
    assert TableChunk.is_available(table_chunk4)
    assert table_chunk4.make_available_cost() == 0
    assert_eq(expect, table_chunk4.table_view())

    # msg3 is on device (was created by copying the host msg2). During the copy this
    # is made available trivially.
    table_chunk5 = TableChunk.from_message(msg3, br=context.br())
    assert is_equal_streams(table_chunk5.stream, stream)
    assert TableChunk.is_available(table_chunk5)
    # and it cost no device memory to make available.
    assert table_chunk5.make_available_cost() == 0
    res, _ = context.br().reserve(MemoryType.DEVICE, 0, allow_overbooking=True)
    table_chunk6 = table_chunk5.make_available(res)
    assert TableChunk.is_available(table_chunk6)
    assert table_chunk6.make_available_cost() == 0
    assert_eq(expect, table_chunk6.table_view())


def test_copy_roundtrip(context: Context, stream: Stream) -> None:
    for nrows, ncols in [(1, 1), (1000, 100), (1, 1000)]:
        expect = plc.Table(
            [
                plc.Column.from_array(
                    cupy.random.random(nrows, dtype=cupy.float32)
                )
                for _ in range(ncols)
            ]
        )

        tbl1 = TableChunk.from_pylibcudf_table(
            expect, stream, exclusive_view=True, br=context.br()
        )
        res, _ = context.br().reserve(
            MemoryType.HOST,
            tbl1.data_alloc_size(MemoryType.DEVICE),
            allow_overbooking=True,
        )
        tbl2 = tbl1.copy(res)
        res, _ = context.br().reserve(
            MemoryType.DEVICE,
            tbl2.make_available_cost(),
            allow_overbooking=True,
        )
        tbl3 = tbl2.make_available(res)
        assert_eq(expect, tbl3.table_view())


def test_spillable_messages(context: Context, stream: Stream) -> None:
    seq = 42
    df1 = random_table(1024)
    df2 = random_table(2048)

    sm = SpillableMessages(context.br())
    sm.insert(
        Message(
            seq,
            TableChunk.from_pylibcudf_table(
                df1, stream, exclusive_view=True, br=context.br()
            ),
        )
    )
    assert sm.get_content_descriptions() == {
        0: ContentDescription(
            content_sizes={
                MemoryType.DEVICE: 1024,
                MemoryType.PINNED_HOST: 0,
                MemoryType.HOST: 0,
                MemoryType.DISK: 0,
            },
            spillable=True,
        )
    }
    sm.insert(
        Message(
            seq,
            TableChunk.from_pylibcudf_table(
                df2, stream, exclusive_view=False, br=context.br()
            ),
        )
    )
    assert sm.get_content_descriptions() == {
        0: ContentDescription(
            content_sizes={
                MemoryType.DEVICE: 1024,
                MemoryType.PINNED_HOST: 0,
                MemoryType.HOST: 0,
                MemoryType.DISK: 0,
            },
            spillable=True,
        ),
        1: ContentDescription(
            content_sizes={
                MemoryType.DEVICE: 2048,
                MemoryType.PINNED_HOST: 0,
                MemoryType.HOST: 0,
                MemoryType.DISK: 0,
            },
            spillable=False,
        ),
    }
    assert sm.spill(mid=0, br=context.br()) == 1024
    assert sm.get_content_descriptions() == {
        0: ContentDescription(
            content_sizes={
                MemoryType.DEVICE: 0,
                MemoryType.PINNED_HOST: 0,
                MemoryType.HOST: 1024,
                MemoryType.DISK: 0,
            },
            spillable=True,
        ),
        1: ContentDescription(
            content_sizes={
                MemoryType.DEVICE: 2048,
                MemoryType.PINNED_HOST: 0,
                MemoryType.HOST: 0,
                MemoryType.DISK: 0,
            },
            spillable=False,
        ),
    }
    assert sm.spill(mid=1, br=context.br()) == 0
    assert sm.get_content_descriptions() == {
        0: ContentDescription(
            content_sizes={
                MemoryType.DEVICE: 0,
                MemoryType.PINNED_HOST: 0,
                MemoryType.HOST: 1024,
                MemoryType.DISK: 0,
            },
            spillable=True,
        ),
        1: ContentDescription(
            content_sizes={
                MemoryType.DEVICE: 2048,
                MemoryType.PINNED_HOST: 0,
                MemoryType.HOST: 0,
                MemoryType.DISK: 0,
            },
            spillable=False,
        ),
    }

    # Extract, make available, and check table chunk 1.
    df1_got = TableChunk.from_message(sm.extract(mid=0), br=context.br())
    res, _ = context.br().reserve(
        MemoryType.DEVICE,
        df1_got.make_available_cost(),
        allow_overbooking=True,
    )
    df1_got = df1_got.make_available(res)
    assert_eq(df1, df1_got.table_view())

    with pytest.raises(IndexError, match="Invalid key"):
        sm.extract(mid=0)

    df2_got = TableChunk.from_message(sm.extract(mid=1), br=context.br())
    df2_got = df2_got.make_available_and_spill(
        context.br(), allow_overbooking=True
    )
    assert_eq(df2, df2_got.table_view())
    assert sm.get_content_descriptions() == {}


def test_spillable_messages_by_context(
    context: Context, stream: Stream
) -> None:
    seq = 42
    expect = random_table(1024)

    mid = context.spillable_messages().insert(
        Message(
            seq,
            TableChunk.from_pylibcudf_table(
                expect, stream, exclusive_view=True, br=context.br()
            ),
        )
    )
    assert context.spillable_messages().get_content_descriptions() == {
        0: ContentDescription(
            content_sizes={
                MemoryType.DEVICE: 1024,
                MemoryType.PINNED_HOST: 0,
                MemoryType.HOST: 0,
                MemoryType.DISK: 0,
            },
            spillable=True,
        )
    }
    got = TableChunk.from_message(
        context.spillable_messages().extract(mid=mid), br=context.br()
    )
    assert_eq(expect, got.table_view())


def test_make_available_or_wait_already_available(
    context: Context, stream: Stream
) -> None:
    expect = random_table(1024)
    chunk = TableChunk.from_pylibcudf_table(
        expect, stream, exclusive_view=True, br=context.br()
    )
    result_holder: list[TableChunk] = []

    @define_actor()
    async def test_actor(ctx: Context) -> None:
        result = await chunk.make_available_or_wait(ctx, net_memory_delta=0)
        result_holder.append(result)

    run_actor_network(context, actors=[test_actor(context)])
    assert_eq(expect, result_holder[0].table_view())


@pytest.mark.parametrize("net_memory_delta", [0, 512])
def test_make_available_or_wait_from_host(
    context: Context,
    stream: Stream,
    *,
    net_memory_delta: int,
) -> None:
    expect = random_table(1024)
    device_chunk = TableChunk.from_pylibcudf_table(
        expect, stream, exclusive_view=True, br=context.br()
    )
    res, _ = context.br().reserve(
        MemoryType.HOST,
        device_chunk.data_alloc_size(MemoryType.DEVICE),
        allow_overbooking=True,
    )
    host_chunk = device_chunk.copy(res)
    result_holder: list[TableChunk] = []

    @define_actor()
    async def test_actor(ctx: Context) -> None:
        result = await host_chunk.make_available_or_wait(
            ctx, net_memory_delta=net_memory_delta
        )
        result_holder.append(result)

    run_actor_network(context, actors=[test_actor(context)])
    assert_eq(expect, result_holder[0].table_view())


def _host_chunk(
    context: Context, stream: Stream
) -> tuple[plc.Table, TableChunk]:
    """Return a table and a TableChunk holding a copy of it in host memory."""
    expect = random_table(1024)
    device_chunk = TableChunk.from_pylibcudf_table(
        expect, stream, exclusive_view=True, br=context.br()
    )
    res, _ = context.br().reserve(
        MemoryType.HOST,
        device_chunk.data_alloc_size(MemoryType.DEVICE),
        allow_overbooking=True,
    )
    return expect, device_chunk.copy(res)


@pytest.mark.parametrize("with_context", [True, False])
def test_make_available_and_spill_reservation_context(
    context: Context, stream: Stream, *, with_context: bool
) -> None:
    """The device reservation carries the given reservation context."""
    br = context.br()
    reservation_context = ReservationContextCreator().create()
    expect, host_chunk = _host_chunk(context, stream)

    with record_reservation_events(br) as events:
        result = host_chunk.make_available_and_spill(
            br,
            allow_overbooking=True,
            reservation_context=reservation_context if with_context else None,
        )

    assert_eq(expect, result.table_view())
    assert events
    if with_context:
        assert any(
            event.reservation_context == reservation_context
            and event.memory_type == MemoryType.DEVICE
            and event.byte_delta > 0
            for event in events
        )
    else:
        assert not any(
            event.reservation_context.is_attributed for event in events
        )


@pytest.mark.parametrize("with_context", [True, False])
def test_make_available_or_wait_reservation_context(
    context: Context, stream: Stream, *, with_context: bool
) -> None:
    """The device reservation carries the given reservation context."""
    br = context.br()
    reservation_context = ReservationContextCreator().create()
    expect, host_chunk = _host_chunk(context, stream)
    result_holder: list[TableChunk] = []

    @define_actor()
    async def test_actor(ctx: Context) -> None:
        result = await host_chunk.make_available_or_wait(
            ctx,
            net_memory_delta=0,
            reservation_context=reservation_context if with_context else None,
        )
        result_holder.append(result)

    with record_reservation_events(br) as events:
        run_actor_network(context, actors=[test_actor(context)])

    assert_eq(expect, result_holder[0].table_view())
    assert events
    if with_context:
        assert any(
            event.reservation_context == reservation_context
            and event.memory_type == MemoryType.DEVICE
            and event.byte_delta > 0
            for event in events
        )
    else:
        assert not any(
            event.reservation_context.is_attributed for event in events
        )


def test_data_alloc_size(context: Context, stream: Stream) -> None:
    # Create a table chunk on device memory.
    expect = random_table(1024)
    device_chunk = TableChunk.from_pylibcudf_table(
        expect, stream, exclusive_view=True, br=context.br()
    )

    # Check device memory size.
    assert device_chunk.data_alloc_size(MemoryType.DEVICE) == 1024
    assert device_chunk.data_alloc_size(MemoryType.HOST) == 0
    assert device_chunk.data_alloc_size(MemoryType.PINNED_HOST) == 0

    # Check that None returns the total across all memory types.
    total_size = device_chunk.data_alloc_size(None)
    assert total_size == 1024
    assert total_size == (
        device_chunk.data_alloc_size(MemoryType.DEVICE)
        + device_chunk.data_alloc_size(MemoryType.HOST)
        + device_chunk.data_alloc_size(MemoryType.PINNED_HOST)
    )

    # Check that calling without arguments (default None) works the same.
    assert device_chunk.data_alloc_size() == 1024
    assert device_chunk.data_alloc_size() == device_chunk.data_alloc_size(None)

    # Copy to host memory and verify memory distribution.
    res, _ = context.br().reserve(
        MemoryType.HOST,
        device_chunk.data_alloc_size(MemoryType.DEVICE),
        allow_overbooking=True,
    )
    host_chunk = device_chunk.copy(res)

    assert host_chunk.data_alloc_size(MemoryType.DEVICE) == 0
    assert host_chunk.data_alloc_size(MemoryType.HOST) == 1024
    assert host_chunk.data_alloc_size(MemoryType.PINNED_HOST) == 0

    # Check that None still returns the correct total.
    total_size = host_chunk.data_alloc_size(None)
    assert total_size == 1024
    assert total_size == (
        host_chunk.data_alloc_size(MemoryType.DEVICE)
        + host_chunk.data_alloc_size(MemoryType.HOST)
        + host_chunk.data_alloc_size(MemoryType.PINNED_HOST)
    )

    # Verify default parameter works after copy too.
    assert host_chunk.data_alloc_size() == 1024
    assert host_chunk.data_alloc_size() == host_chunk.data_alloc_size(None)


@pytest.mark.parametrize(
    "from_pack", [False, True], ids=["from_table", "from_pack"]
)
def test_shape_accessor(
    context: Context, stream: Stream, from_pack: bool
) -> None:
    nrows = 64
    expect = plc.Table(
        [
            plc.Column.from_iterable_of_py(
                ("abc" for _ in range(nrows)), stream=stream
            ),
            plc.Column.from_iterable_of_py(range(nrows), stream=stream),
        ]
    )
    expected_shape = (expect.num_rows(), expect.num_columns())

    if from_pack:
        pd = packed_data_from_cudf_packed_columns(
            plc.contiguous_split.pack(expect, stream), stream, context.br()
        )
        device_chunk = TableChunk.from_packed_data(pd, br=context.br())
    else:
        device_chunk = TableChunk.from_pylibcudf_table(
            expect, stream, exclusive_view=True, br=context.br()
        )
    assert TableChunk.is_available(device_chunk)
    assert device_chunk.shape == expected_shape

    res, _ = context.br().reserve(
        MemoryType.HOST,
        device_chunk.data_alloc_size(MemoryType.DEVICE),
        allow_overbooking=True,
    )
    host_chunk = device_chunk.copy(res)
    assert not TableChunk.is_available(host_chunk)
    assert host_chunk.shape == expected_shape

    res, _ = context.br().reserve(
        MemoryType.DEVICE,
        host_chunk.make_available_cost(),
        allow_overbooking=True,
    )
    device_chunk = host_chunk.make_available(res)
    assert TableChunk.is_available(device_chunk)
    assert device_chunk.shape == expected_shape


@pytest.mark.parametrize(
    "from_pack", [False, True], ids=["from_table", "from_pack"]
)
def test_into_packed_data(
    context: Context, stream: Stream, from_pack: bool
) -> None:
    expect = random_table(1024)
    if from_pack:
        pd = packed_data_from_cudf_packed_columns(
            plc.contiguous_split.pack(expect, stream), stream, context.br()
        )
        chunk = TableChunk.from_packed_data(pd, br=context.br())
    else:
        chunk = TableChunk.from_pylibcudf_table(
            expect, stream, exclusive_view=True, br=context.br()
        )
    assert TableChunk.is_available(chunk)

    # Already-packed data is moved out, so only the unpacked case allocates.
    cost = chunk.into_packed_data_cost()
    assert cost == 0 if from_pack else cost > 0

    res, _ = context.br().reserve(
        MemoryType.DEVICE, cost, allow_overbooking=False
    )
    result = chunk.into_packed_data(res)
    assert isinstance(result, PackedData)
    assert res.size == 0

    # Wrap the PackedData back into a TableChunk and verify contents.
    result_chunk = TableChunk.from_packed_data(result, br=context.br())
    assert TableChunk.is_available(result_chunk)
    assert_eq(expect, result_chunk.table_view())


def test_release_frees_owned_data(context: Context, stream: Stream) -> None:
    br = context.br()
    column = plc.Column.from_array(cupy.arange(256, dtype=cupy.int32))
    table = plc.Table([column.copy(stream=stream, mr=br.device_mr)])
    del column
    chunk = TableChunk.from_pylibcudf_table(
        table, stream, exclusive_view=True, br=br
    )
    del table
    adaptor = br.device_mr_adaptor()
    assert adaptor.current_allocated == 1024
    chunk.release()
    assert adaptor.current_allocated == 0


def test_release_keeps_shared_data(context: Context, stream: Stream) -> None:
    table = random_table(1024)
    expect = plc.Table([c.copy(stream=stream) for c in table.columns()])
    chunk = TableChunk.from_pylibcudf_table(
        table, stream, exclusive_view=True, br=context.br()
    )
    chunk.release()
    # The table is still referenced here, so its data stays alive.
    assert_eq(expect, table)


@pytest.mark.parametrize(
    "use",
    [
        lambda chunk, res: chunk.table_view(),
        lambda chunk, res: chunk.release(),
        lambda chunk, res: chunk.shape,
        lambda chunk, res: chunk.copy(res),
    ],
    ids=["table_view", "release", "shape", "copy"],
)
def test_use_after_release_raises(
    context: Context,
    stream: Stream,
    use: Callable[[TableChunk, MemoryReservation], object],
) -> None:
    chunk = TableChunk.from_pylibcudf_table(
        random_table(1024), stream, exclusive_view=True, br=context.br()
    )
    chunk.release()
    res, _ = context.br().reserve(MemoryType.DEVICE, 0, allow_overbooking=True)
    with pytest.raises(ValueError, match="released"):
        use(chunk, res)


@pytest.mark.parametrize("chunk_location", ["device", "host"])
def test_make_table_chunks_available_or_wait_single_chunk(
    context: Context,
    stream: Stream,
    *,
    chunk_location: str,
) -> None:
    expect = random_table(1024)
    device_chunk = TableChunk.from_pylibcudf_table(
        expect, stream, exclusive_view=True, br=context.br()
    )

    if chunk_location == "host":
        res_holder, _ = context.br().reserve(
            MemoryType.HOST,
            device_chunk.data_alloc_size(MemoryType.DEVICE),
            allow_overbooking=True,
        )
        chunk = device_chunk.copy(res_holder)
    else:
        chunk = device_chunk

    result_holder: list[tuple] = []

    @define_actor()
    async def test_actor(ctx: Context) -> None:
        result_chunk, res = await make_table_chunks_available_or_wait(
            ctx, chunk, reserve_extra=0, net_memory_delta=0
        )
        result_holder.append((result_chunk, res))

    run_actor_network(context, actors=[test_actor(context)])
    chunk, res = result_holder[0]
    assert TableChunk.is_available(chunk)
    assert_eq(expect, chunk.table_view())
    # Reservation should be consumed by making the chunk available.
    assert res.size == 0


@pytest.mark.parametrize("num_chunks", [1, 2, 3, 5])
def test_make_table_chunks_available_or_wait_multiple_chunks(
    context: Context,
    stream: Stream,
    *,
    num_chunks: int,
) -> None:
    # Create multiple chunks with different sizes.
    sizes = [1024, 2048, 512, 768, 1536][:num_chunks]
    expects = [random_table(size) for size in sizes]

    # Create host chunks.
    device_chunks = [
        TableChunk.from_pylibcudf_table(
            expect, stream, exclusive_view=True, br=context.br()
        )
        for expect in expects
    ]

    host_chunks = []
    for device_chunk in device_chunks:
        res, _ = context.br().reserve(
            MemoryType.HOST,
            device_chunk.data_alloc_size(MemoryType.DEVICE),
            allow_overbooking=True,
        )
        host_chunks.append(device_chunk.copy(res))

    result_holder: list[tuple] = []

    @define_actor()
    async def test_actor(ctx: Context) -> None:
        chunks, res = await make_table_chunks_available_or_wait(
            ctx,
            host_chunks,
            reserve_extra=0,
            net_memory_delta=0,
        )
        result_holder.append((chunks, res))

    run_actor_network(context, actors=[test_actor(context)])
    chunks, res = result_holder[0]
    assert len(chunks) == num_chunks
    assert all(TableChunk.is_available(chunk) for chunk in chunks)
    for i, expect in enumerate(expects):
        assert_eq(expect, chunks[i].table_view())
    # Reservation should be consumed.
    assert res.size == 0


@pytest.mark.parametrize(
    "reserve_extra,net_memory_delta,allow_overbooking",
    [
        # Test reserve_extra variations.
        (0, 0, None),
        (512, 0, None),
        (1024, 0, None),
        # Test net_memory_delta variations.
        (0, -1024, None),
        (0, 512, None),
        (0, 2048, None),
        # Test allow_overbooking variations.
        (0, 0, True),
        (0, 0, False),
    ],
)
def test_make_table_chunks_available_or_wait(
    context: Context,
    stream: Stream,
    *,
    reserve_extra: int,
    net_memory_delta: int,
    allow_overbooking: bool | None,
) -> None:
    expect = random_table(1024)
    device_chunk = TableChunk.from_pylibcudf_table(
        expect, stream, exclusive_view=True, br=context.br()
    )
    res_holder, _ = context.br().reserve(
        MemoryType.HOST,
        device_chunk.data_alloc_size(MemoryType.DEVICE),
        allow_overbooking=True,
    )
    host_chunk = device_chunk.copy(res_holder)
    result_holder: list[tuple] = []

    @define_actor()
    async def test_actor(ctx: Context) -> None:
        chunk, res = await make_table_chunks_available_or_wait(
            ctx,
            host_chunk,
            reserve_extra=reserve_extra,
            net_memory_delta=net_memory_delta,
            allow_overbooking=allow_overbooking,
        )
        result_holder.append((chunk, res))

    run_actor_network(context, actors=[test_actor(context)])
    chunk, res = result_holder[0]
    assert TableChunk.is_available(chunk)
    assert_eq(expect, chunk.table_view())
    # Reservation should have reserve_extra bytes remaining.
    assert res.size == reserve_extra


def test_make_table_chunks_available_or_wait_mixed_availability(
    context: Context, stream: Stream
) -> None:
    expect1 = random_table(1024)
    expect2 = random_table(2048)

    # First chunk is already available on device.
    available_chunk = TableChunk.from_pylibcudf_table(
        expect1, stream, exclusive_view=True, br=context.br()
    )

    # Second chunk is on host memory.
    device_chunk2 = TableChunk.from_pylibcudf_table(
        expect2, stream, exclusive_view=True, br=context.br()
    )
    res2, _ = context.br().reserve(
        MemoryType.HOST,
        device_chunk2.data_alloc_size(MemoryType.DEVICE),
        allow_overbooking=True,
    )
    host_chunk = device_chunk2.copy(res2)
    result_holder: list[tuple] = []

    @define_actor()
    async def test_actor(ctx: Context) -> None:
        chunks, res = await make_table_chunks_available_or_wait(
            ctx,
            [available_chunk, host_chunk],
            reserve_extra=0,
            net_memory_delta=0,
        )
        result_holder.append((chunks, res))

    run_actor_network(context, actors=[test_actor(context)])
    chunks, res = result_holder[0]
    assert len(chunks) == 2
    assert all(TableChunk.is_available(chunk) for chunk in chunks)
    assert_eq(expect1, chunks[0].table_view())
    assert_eq(expect2, chunks[1].table_view())
    # Only the host chunk required device memory.
    assert res.size == 0


def _arrow_table() -> pa.Table:
    return pa.table(
        {
            "a": pa.array([1, None, 3, 4, 5], type=pa.int64()),
            "b": ["x", "", None, "yyy", "zz"],
            "c": [[1, 2], [], None, [3], [4, 5, 6]],
            "d": [{"e": 1.5}, {"e": None}, None, {"e": 4.5}, {"e": 5.5}],
        }
    )


def _arrow_table_metadata() -> list[plc.interop.ColumnMetadata | str]:
    # Nested names are given explicitly, as with `pylibcudf.Table.to_arrow`
    return [
        "a",
        "b",
        "c",
        plc.interop.ColumnMetadata(
            "d", children_meta=[plc.interop.ColumnMetadata("e")]
        ),
    ]


def _to_arrow(
    context: Context,
    chunk: TableChunk,
    column_metadata: list[plc.interop.ColumnMetadata | str],
) -> _ArrowArrayExportable:
    """Copy ``chunk`` to Arrow, reserving ``to_arrow_host_cost()`` of host memory."""
    res, _ = context.br().reserve(
        MemoryType.HOST, chunk.to_arrow_host_cost(), allow_overbooking=True
    )
    return chunk.to_arrow(column_metadata=column_metadata, reservation=res)


def test_from_arrow(context: Context, stream: Stream) -> None:
    expect = _arrow_table()
    host = ArrowHostArray(expect)
    data_bytes = TableChunk.from_arrow_cost(host)
    res, _ = context.br().reserve(
        MemoryType.HOST, data_bytes, allow_overbooking=True
    )
    chunk = TableChunk.from_arrow(
        host, stream, reservation=res, br=context.br()
    )
    assert res.size == 0
    assert not TableChunk.is_available(chunk)
    assert chunk.is_spillable()
    assert chunk.shape == (expect.num_rows, expect.num_columns)
    assert chunk.data_alloc_size(MemoryType.HOST) == data_bytes
    assert chunk.data_alloc_size(MemoryType.DEVICE) == 0
    assert chunk.make_available_cost() == data_bytes
    assert chunk.to_arrow_host_cost() == 0

    got = pa.table(_to_arrow(context, chunk, _arrow_table_metadata()))
    assert got.column_names == expect.column_names
    assert got.to_pydict() == expect.to_pydict()

    res, _ = context.br().reserve(
        MemoryType.DEVICE, chunk.make_available_cost(), allow_overbooking=True
    )
    assert_eq(
        plc.Table.from_arrow(expect), chunk.make_available(res).table_view()
    )


def test_from_arrow_any_arrow_object(context: Context, stream: Stream) -> None:
    expect = _arrow_table()
    res, _ = context.br().reserve(
        MemoryType.HOST, 1 << 20, allow_overbooking=True
    )
    # A stream must have at most one batch
    chunked = pa.concat_tables([expect.slice(0, 2), expect.slice(2)])
    with pytest.raises(ValueError, match="more than one batch"):
        TableChunk.from_arrow(
            chunked, stream, reservation=res, br=context.br()
        )
    chunk = TableChunk.from_arrow(
        chunked.combine_chunks(), stream, reservation=res, br=context.br()
    )
    got = pa.table(_to_arrow(context, chunk, _arrow_table_metadata()))
    assert got.to_pydict() == expect.to_pydict()


def test_from_arrow_record_batch(context: Context, stream: Stream) -> None:
    batch = pa.record_batch({"a": [1, 2, 3], "b": [[1], [], [2, 3]]})
    res, _ = context.br().reserve(
        MemoryType.HOST, 1 << 20, allow_overbooking=True
    )
    chunk = TableChunk.from_arrow(
        batch, stream, reservation=res, br=context.br()
    )
    got = pa.table(_to_arrow(context, chunk, ["a", "b"]))
    assert got.to_pydict() == batch.to_pydict()


def test_from_arrow_empty_stream(context: Context, stream: Stream) -> None:
    schema = pa.schema([("a", pa.int64()), ("b", pa.string())])
    host = ArrowHostArray(pa.RecordBatchReader.from_batches(schema, []))
    data_bytes = TableChunk.from_arrow_cost(host)
    res, _ = context.br().reserve(
        MemoryType.HOST, data_bytes, allow_overbooking=True
    )
    chunk = TableChunk.from_arrow(
        host, stream, reservation=res, br=context.br()
    )
    assert chunk.shape == (0, 2)
    got = pa.table(_to_arrow(context, chunk, ["a", "b"]))
    assert got.schema.types == schema.types


def test_arrow_host_array_outlives_source(
    context: Context, stream: Stream
) -> None:
    source = _arrow_table()
    host = ArrowHostArray(source)
    # The imported data does not depend on the source object
    del source
    gc.collect()
    res, _ = context.br().reserve(
        MemoryType.HOST,
        TableChunk.from_arrow_cost(host),
        allow_overbooking=True,
    )
    chunk = TableChunk.from_arrow(
        host, stream, reservation=res, br=context.br()
    )
    got = pa.table(_to_arrow(context, chunk, _arrow_table_metadata()))
    assert got.to_pydict() == _arrow_table().to_pydict()


def test_to_arrow_outlives_chunk(context: Context, stream: Stream) -> None:
    host = ArrowHostArray(_arrow_table())
    res, _ = context.br().reserve(
        MemoryType.HOST,
        TableChunk.from_arrow_cost(host),
        allow_overbooking=True,
    )
    chunk = TableChunk.from_arrow(
        host, stream, reservation=res, br=context.br()
    )
    result = _to_arrow(context, chunk, _arrow_table_metadata())
    # The exported data does not depend on the chunk
    chunk.release()
    del chunk
    gc.collect()
    assert pa.table(result).to_pydict() == _arrow_table().to_pydict()


def test_arrow_host_array_not_arrow() -> None:
    with pytest.raises(TypeError, match="__arrow_c_stream__"):
        ArrowHostArray([1, 2, 3])
    with pytest.raises(ValueError, match="not initialized"):
        TableChunk.from_arrow_cost(ArrowHostArray.__new__(ArrowHostArray))
    host = ArrowHostArray(_arrow_table())
    with pytest.raises(ValueError, match="already initialized"):
        host.__init__(_arrow_table())


def test_from_arrow_unsupported_type(context: Context, stream: Stream) -> None:
    table = pa.table(
        {"a": pa.array([[("k", 1)]], type=pa.map_(pa.string(), pa.int64()))}
    )
    res, _ = context.br().reserve(
        MemoryType.HOST, 1024, allow_overbooking=True
    )
    with pytest.raises(ValueError, match="Unsupported Arrow type"):
        TableChunk.from_arrow(table, stream, reservation=res, br=context.br())


def test_from_arrow_requires_host_reservation(
    context: Context, stream: Stream
) -> None:
    res, _ = context.br().reserve(
        MemoryType.DEVICE, 1024, allow_overbooking=True
    )
    with pytest.raises(ValueError, match="host"):
        TableChunk.from_arrow(
            _arrow_table(), stream, reservation=res, br=context.br()
        )


def test_to_arrow_from_device(context: Context, stream: Stream) -> None:
    expect = _arrow_table()
    chunk = TableChunk.from_pylibcudf_table(
        plc.Table.from_arrow(expect),
        stream,
        exclusive_view=True,
        br=context.br(),
    )
    result = _to_arrow(context, chunk, _arrow_table_metadata())
    got = pa.table(result)
    assert got.column_names == expect.column_names
    assert got.to_pylist() == expect.to_pylist()
    with pytest.raises(RuntimeError, match="already been exported"):
        pa.table(result)
    # A consumer that requests a schema gets the data as is
    again = pa.table(
        _to_arrow(context, chunk, _arrow_table_metadata()), schema=got.schema
    )
    assert again.equals(got)
    # The chunk is left unchanged
    assert TableChunk.is_available(chunk)
    # The metadata must describe every column
    with pytest.raises(RuntimeError):
        _to_arrow(context, chunk, ["a", "b"])


def test_polars_through_streaming(context: Context, stream: Stream) -> None:
    pl = pytest.importorskip("polars")
    expect = pl.DataFrame(
        {
            "a": [1, None, 3, 4],
            "b": ["x", None, "zz", "yyy"],
            "c": [[1], [], None, [2, 3]],
        }
    )
    # Polars frame -> packed host chunk, without the device
    host = ArrowHostArray(expect)
    data_bytes = TableChunk.from_arrow_cost(host)
    res, _ = context.br().reserve(
        MemoryType.HOST, data_bytes, allow_overbooking=True
    )
    chunk = TableChunk.from_arrow(
        host, stream, reservation=res, br=context.br()
    )

    # Through a spillable message store and a copy, still in host memory
    sm = SpillableMessages(context.br())
    mid = sm.insert(Message(0, chunk))
    msg = sm.extract(mid=mid)
    res, _ = context.br().reserve(
        MemoryType.HOST, msg.copy_cost(), allow_overbooking=True
    )
    copy = TableChunk.from_message(msg.copy(res), br=context.br())
    chunk = TableChunk.from_message(msg, br=context.br())

    # Back to Polars without the device
    got = pl.DataFrame(_to_arrow(context, copy, expect.columns))
    assert got.equals(expect)

    # And to the device by a consumer, as with any spilled chunk
    result_holder: list[TableChunk] = []

    @define_actor()
    async def consumer(ctx: Context) -> None:
        result_holder.append(
            await chunk.make_available_or_wait(ctx, net_memory_delta=0)
        )

    run_actor_network(context, actors=[consumer(context)])
    device = result_holder[0]
    assert TableChunk.is_available(device)
    got = pl.DataFrame(_to_arrow(context, device, expect.columns))
    assert got.equals(expect)
