# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import weakref
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace

import pytest

import polars as pl

import pylibcudf as plc
from cudf_streaming.channel_metadata import ChannelMetadata
from cudf_streaming.table_chunk import TableChunk
from rapidsmpf.memory.buffer import MemoryType
from rapidsmpf.streaming.core.message import Message
from rapidsmpf.streaming.core.spillable_messages import SpillableMessages

from cudf_polars.containers import DataFrame, DataType
from cudf_polars.containers.column import with_mask_from
from cudf_polars.dsl.expressions.base import Col, NamedExpr
from cudf_polars.dsl.expressions.binaryop import BinOp
from cudf_polars.dsl.expressions.literal import Literal
from cudf_polars.dsl.expressions.struct import StructFunction
from cudf_polars.dsl.ir import (
    DataFrameScan,
    HConcat,
    HStack,
    IRExecutionContext,
    PythonScan,
    Select,
)
from cudf_polars.engine.options import StreamingOptions
from cudf_polars.streaming.actor_graph import io, nodes, utils


@pytest.fixture
def ownership_context(spmd_engine_factory):
    engine = spmd_engine_factory(StreamingOptions(pinned_memory=False))
    return engine.context, IRExecutionContext(
        py_executor=engine.py_executor,
        get_cuda_stream=engine.context.br().stream_pool.get_stream,
    )


def _owned_chunk(host, stream, br):
    return TableChunk.from_pylibcudf_table(
        DataFrame.from_polars(host, stream).table, stream, exclusive_view=True, br=br
    )


def _scan(host):
    return DataFrameScan(
        {name: DataType(dtype) for name, dtype in host.schema.items()}, host._df, None
    )


def _select(host, *names):
    scan = _scan(host)
    schema = {name: scan.schema[name] for name in names}
    return Select(
        schema,
        [NamedExpr(name, Col(dtype, name)) for name, dtype in schema.items()],
        should_broadcast=True,
        df=scan,
    )


def _with_column(host, name, expr):
    scan = _scan(host)
    return HStack(
        {**scan.schema, name: expr.dtype},
        [NamedExpr(name, expr)],
        should_broadcast=True,
        df=scan,
    )


def _consume(context, chunk, ir, ir_context):
    return asyncio.run(
        utils.evaluate_chunk(
            context,
            chunk,
            ir,
            ir_context=ir_context,
            input_mode=utils.ChunkInputMode.CONSUME,
        )
    )


def _assert_values(chunk, expected):
    chunk.stream.synchronize()
    assert [col.to_pylist() for col in chunk.table_view().columns()] == [
        col.to_list() for col in expected
    ]


@pytest.mark.parametrize(
    "alias_kind, chain_length, stream_change",
    [
        ("data", 1, 0),
        ("data", 3, None),
        ("data", 3, 1),
        ("data", 3, 2),
        ("byte-view", 3, None),
        ("mask", 3, None),
        ("nested", 3, 1),
    ],
)
def test_evaluated_chunk_owns_shared_output_columns(
    ownership_context, monkeypatch, chain_length, stream_change, alias_kind
):
    context, ir_context = ownership_context
    br = context.br()
    producer, consumer = (br.stream_pool.get_stream() for _ in range(2))
    values = [1, 2, 3] if alias_kind in ("data", "byte-view") else [1, None, 3]
    input_values = [0, *values] if alias_kind == "byte-view" else values
    chunk = _owned_chunk(pl.DataFrame({"x": input_values}), producer, br)
    dtype = DataType(pl.Int64())
    output_dtype = {
        "data": dtype,
        "byte-view": dtype,
        "mask": DataType(pl.Boolean()),
        "nested": DataType(pl.Struct({"value": pl.Int64})),
    }[alias_kind]
    original_ptr = fresh_ptr = None
    evaluated = 0

    def aliased_ptr(column):
        if alias_kind == "mask":
            return column.null_mask().ptr
        if alias_kind == "nested":
            return column.child(0).data().ptr
        return column.data().ptr

    def evaluate(_ir, source, *, context):
        nonlocal evaluated, original_ptr, fresh_ptr
        crossed = stream_change is not None and evaluated > stream_change
        stream = consumer if evaluated == stream_change else source.stream
        if evaluated == 0:
            fresh = DataFrame.from_polars(pl.DataFrame({"y": [4, 5, 6]}), stream)
            new_column = fresh.table.columns()[0]
            fresh_ptr = new_column.data().ptr  # ty: ignore[missing-union-attribute]
            original = source.table.columns()[0]
            if alias_kind == "mask":
                data = DataFrame.from_polars(
                    pl.DataFrame({"x": [True, True, True]}), stream
                )
                aliased = with_mask_from(
                    data.table.columns()[0], source.columns[0], stream
                )
            elif alias_kind == "nested":
                aliased = plc.Column.struct_from_children([original]).with_mask(None, 0)
            elif alias_kind == "byte-view":
                data_view = original.data().byte_slice(slice(8, None))
                aliased = plc.Column(original.type(), 3, data_view, None, 0, 0, [])
            else:
                aliased = original.with_mask(None, 0)
            original_ptr = aliased_ptr(aliased)
            columns = [aliased, new_column]
        else:
            columns = source.table.columns()
            assert (aliased_ptr(columns[0]) != original_ptr) == crossed
            assert (columns[1].data().ptr != fresh_ptr) == crossed
        evaluated += 1
        return DataFrame.from_table(
            plc.Table(columns), ["x", "y"], [output_dtype, dtype], stream
        )

    monkeypatch.setattr(utils, "evaluate_ir", evaluate)

    def node(schema):
        return SimpleNamespace(children=[SimpleNamespace(schema=schema)])

    irs = (node({"x": dtype}),) + (node({"x": output_dtype, "y": dtype}),) * (
        chain_length - 1
    )
    result = asyncio.run(
        utils.evaluate_chunk(context, chunk, *irs, ir_context=ir_context)
    )
    del chunk

    assert result.is_spillable()
    assert evaluated == chain_length
    copied, fresh = result.table_view().columns()
    assert aliased_ptr(copied) != original_ptr
    assert (fresh.data().ptr != fresh_ptr) == (stream_change not in (None, 0))  # ty: ignore[missing-union-attribute]
    result.stream.synchronize()
    if alias_kind == "mask":
        assert copied.to_pylist() == [True, None, True]
    elif alias_kind == "nested":
        assert copied.child(0).to_pylist() == [1, None, 3]
    else:
        assert copied.to_pylist() == values
    assert fresh.to_pylist() == [4, 5, 6]


def test_evaluated_empty_struct_does_not_retain_input(ownership_context):
    context, ir_context = ownership_context
    br = context.br()
    stream = br.stream_pool.get_stream()
    host = pl.DataFrame({"s": [{"big": i, "empty": {}} for i in range(3)]})
    df = DataFrame.from_polars(host, stream)
    payload = weakref.ref(df.table.columns()[0].child(0).data())
    chunk = TableChunk.from_pylibcudf_table(
        df.table, stream, exclusive_view=True, br=br
    )
    del df

    dtype = DataType(host.schema["s"])
    empty_dtype = DataType(pl.Struct({}))
    field = StructFunction(
        empty_dtype, StructFunction.Name.FieldByName, ("empty",), Col(dtype, "s")
    )
    ir = Select(
        {"empty": empty_dtype},
        [NamedExpr("empty", field)],
        should_broadcast=False,
        df=DataFrameScan({"s": dtype}, host._df, None),
    )
    # This test gets its very own thread pool executor. The workers in the
    # thread pool can hold a reference to the input function, even after we get
    # control back. Since `assert payload()` ultimately asserts that the number
    # of references to the input data is zero, that's a problem.
    #
    # Shutting down the thread pool ensures that all the work items are cleared
    # and we know that if there are still any references, they're coming from
    # cudf-polars, not the thread pool.
    with ThreadPoolExecutor(max_workers=1) as executor:
        ir_context = replace(ir_context, py_executor=executor)
        result = asyncio.run(
            utils.evaluate_chunk(context, chunk, ir, ir_context=ir_context)
        )
    del chunk

    assert payload() is None
    assert result.is_spillable()
    (empty,) = result.table_view().columns()
    assert empty.type().id() == plc.TypeId.STRUCT
    assert empty.size() == host.height
    assert empty.num_children() == 0
    assert empty.null_count() == 0


@pytest.mark.parametrize(
    "operation, forward",
    [
        ("identity-with-columns", True),
        ("stream-change", False),
        ("append-alias", False),
    ],
)
def test_consume_chunk_forwards_only_unchanged_spillable_input(
    ownership_context, monkeypatch, operation, forward
):
    context, ir_context = ownership_context
    br = context.br()
    stream = br.stream_pool.get_stream()
    host = pl.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
    chunk = _owned_chunk(host, stream, br)
    input_ptrs = {column.data().ptr for column in chunk.table_view().columns()}
    if operation in ("identity-with-columns", "append-alias"):
        name = "a" if operation == "identity-with-columns" else "c"
        ir = _with_column(host, name, Col(DataType(pl.Int64()), "a"))
        expected = host.with_columns(pl.col("a").alias(name))
    else:
        ir = _select(host, *host.columns)
        expected = host
        consumer = br.stream_pool.get_stream()
        original_evaluate = utils.evaluate_ir

        def evaluate_on_new_stream(node, source, *, context):
            evaluated = original_evaluate(node, source, context=context)
            return DataFrame.from_table(
                evaluated.table, evaluated.column_names, evaluated.dtypes, consumer
            )

        monkeypatch.setattr(utils, "evaluate_ir", evaluate_on_new_stream)

    result = _consume(context, chunk, ir, ir_context)
    assert result.is_spillable()
    if operation == "stream-change":
        assert result.stream == consumer
    output_ptrs = {column.data().ptr for column in result.table_view().columns()}
    if forward:
        assert output_ptrs == input_ptrs
    else:
        assert output_ptrs.isdisjoint(input_ptrs)
    _assert_values(result, expected)


def _increment_a():
    dtype = DataType(pl.Int64())
    return BinOp(
        dtype, plc.binaryop.BinaryOperator.ADD, Col(dtype, "a"), Literal(dtype, 1)
    )


def _append_columns(context, chunk, host, append_count, ir_context):
    add = _increment_a()
    for i in range(append_count):
        name = f"c{i}"
        chunk = _consume(context, chunk, _with_column(host, name, add), ir_context)
        host = host.with_columns((pl.col("a") + 1).alias(name))
    return chunk, host


@pytest.mark.parametrize(
    "packed, rows, appends, operation, reuse",
    [
        pytest.param(False, 4096, 2, "append", True, id="successive-appends"),
        pytest.param(True, 4096, 1, "append", True, id="packed-append"),
        pytest.param(False, 4095, 1, "append", False, id="unaligned-append"),
        pytest.param(False, 4096, 2, "project", True, id="project-after-appends"),
        pytest.param(True, 4096, 0, "project", False, id="packed-projection"),
        pytest.param(False, 4096, 0, "overwrite", True, id="overwrite"),
        pytest.param(False, 4096, 2, "overwrite", True, id="overwrite-after-appends"),
        pytest.param(True, 4096, 0, "overwrite", False, id="packed-overwrite"),
        pytest.param(False, 4095, 0, "overwrite", False, id="unaligned-overwrite"),
    ],
)
def test_consume_transfers_and_spills_allocations(
    ownership_context, packed, rows, appends, operation, reuse
):
    context, ir_context = ownership_context
    br = context.br()
    mr = br.device_mr_adaptor()
    stream = br.stream_pool.get_stream()
    dtype = DataType(pl.Int64())
    host = pl.DataFrame({"a": range(rows), "b": range(1, rows + 1)})
    initial = mr.current_allocated
    if operation == "append":
        table = DataFrame.from_polars(host, stream).table
    else:
        step = plc.Scalar.from_py(1, dtype.plc_type, stream=stream)
        table = plc.Table(
            [
                plc.filling.sequence(
                    rows,
                    plc.Scalar.from_py(i, dtype.plc_type, stream=stream),
                    step,
                    stream=stream,
                )
                for i in range(2)
            ]
        )
        del step
    chunk = TableChunk.from_pylibcudf_table(table, stream, exclusive_view=True, br=br)
    del table
    if packed:
        reservation, _ = br.reserve(
            MemoryType.DEVICE, chunk.into_packed_data_cost(), allow_overbooking=False
        )
        chunk = TableChunk.from_packed_data(chunk.into_packed_data(reservation), br)
        del reservation
    assert TableChunk.is_available(chunk)
    inherited = {
        name: col.data().ptr  # ty: ignore[missing-union-attribute]
        for name, col in zip(host.columns, chunk.table_view().columns(), strict=True)
    }
    chunk = TableChunk.from_message(Message(0, chunk), br=br)
    # Give the worker its own thread pool, so we can shut it down and ensure that
    # the thread pool doesn't hold any references to our input data.
    with ThreadPoolExecutor(max_workers=1) as executor:
        ir_context = replace(ir_context, py_executor=executor)
        result, host = _append_columns(context, chunk, host, appends, ir_context)
        if operation == "overwrite":
            result = _consume(
                context, result, _with_column(host, "a", _increment_a()), ir_context
            )
            host = host.with_columns(pl.col("a") + 1)
        elif operation == "project":
            result = _consume(context, result, _select(host, "b"), ir_context)
            host = host.select("b")
    if operation != "append":
        del inherited["a"]
    assert result.is_spillable()
    result.stream.synchronize()
    pointers = {
        name: col.data().ptr
        for name, col in zip(host.columns, result.table_view().columns(), strict=True)
    }
    assert all((pointers[name] == ptr) == reuse for name, ptr in inherited.items())
    expected = result.data_alloc_size(MemoryType.DEVICE)
    if rows == 4096 and operation != "append":
        assert expected == host.estimated_size() == mr.current_allocated - initial
    restored = _spill_and_restore(result, br, expected, initial)
    _assert_values(restored, host)


def _spill_and_restore(result, br, expected, remaining_device_bytes):
    storage = SpillableMessages(br)
    mid = storage.insert(Message(0, result))
    del result
    assert storage.spill(mid=mid, br=br) == expected
    sizes = storage.get_content_descriptions()[mid].content_sizes
    assert sizes[MemoryType.DEVICE] == 0
    assert sizes[MemoryType.HOST] == expected
    assert br.device_mr_adaptor().current_allocated == remaining_device_bytes

    spilled = TableChunk.from_message(storage.extract(mid=mid), br=br)
    reservation, _ = br.reserve(MemoryType.DEVICE, expected, allow_overbooking=False)
    return spilled.make_available(reservation)


async def _receive_chunk(context, channel):
    await utils.recv_metadata(channel, context)
    message = await channel.recv(context)
    assert message is not None
    return TableChunk.from_message(message, br=context.br())


def test_hconcat_spill_reclaims_output_buffers(ownership_context, timeout_seconds):
    context, ir_context = ownership_context
    br = context.br()
    mr = br.device_mr_adaptor()
    host = pl.DataFrame({"a": range(4096), "b": range(4096)})
    schema = dict.fromkeys(host.columns, DataType(pl.Int64()))
    scans = [_scan(host.select(name)) for name in schema]
    ir = HConcat(schema, False, True, True, *scans)  # noqa: FBT003

    async def run():
        inputs = tuple(context.create_channel() for _ in schema)
        out = context.create_channel()
        release_sources = asyncio.Event()

        async def send(name, channel):
            await utils.send_metadata(channel, context, ChannelMetadata(local_count=1))
            stream = ir_context.get_cuda_stream()
            chunk = _owned_chunk(host.select(name), stream, br)
            await utils.send_chunk(
                context, channel, chunk, 0, tracer=None, reservation_context=None
            )
            # HConcat can drop the input owners once both channels drain.
            await release_sources.wait()
            await channel.drain(context)

        async def receive():
            try:
                chunk = await _receive_chunk(context, out)
                assert chunk.is_spillable()
                expected = chunk.data_alloc_size(MemoryType.DEVICE)
                assert expected == host.estimated_size()
                restored = _spill_and_restore(
                    chunk, br, expected, mr.current_allocated - expected
                )
                _assert_values(restored, host)
            finally:
                release_sources.set()
            assert await out.recv(context) is None

        await utils.gather_in_task_group(
            *(
                send(name, channel)
                for name, channel in zip(schema, inputs, strict=True)
            ),
            nodes.default_node_multi(context, ir, ir_context, out, inputs),
            receive(),
        )

    asyncio.run(asyncio.wait_for(run(), timeout_seconds))


def test_borrowed_gpu_scan_can_spill_after_chunkwise_evaluation(
    ownership_context, timeout_seconds
):
    context, ir_context = ownership_context
    br = context.br()
    stream = br.stream_pool.get_stream()
    host = pl.DataFrame({"a": range(4096)})
    external = DataFrame.from_polars(host, stream)
    ir = _select(host, "a")
    scan = SimpleNamespace(
        schema=ir.schema, predicate=None, process_chunk=PythonScan.process_chunk
    )
    borrowed_bytes = br.device_mr_adaptor().current_allocated
    metadata = ChannelMetadata(local_count=1)

    async def run():
        ch_in = context.create_channel()
        ch_out = context.create_channel()

        async def send():
            await io._process_and_send_chunk(
                context,
                ch_in,
                scan,  # ty: ignore[invalid-argument-type]
                ir_context,
                None,
                external,
                0,
            )
            await ch_in.drain(context)

        async def receive():
            chunk = await _receive_chunk(context, ch_out)
            assert await ch_out.recv(context) is None
            return chunk

        _, _, result = await utils.gather_in_task_group(
            send(),
            utils.chunkwise_evaluate(context, ir, ir_context, ch_out, ch_in, metadata),
            receive(),
        )
        return result

    result = asyncio.run(asyncio.wait_for(run(), timeout_seconds))
    expected_bytes = result.data_alloc_size(MemoryType.DEVICE)
    restored = _spill_and_restore(result, br, expected_bytes, borrowed_bytes)
    _assert_values(restored, host)
    assert external.table.columns()[0].to_pylist() == host["a"].to_list()


def test_consume_identity_select_fits_no_copy_memory_budget(spmd_engine_factory):
    engine = spmd_engine_factory(StreamingOptions(allow_overbooking_by_default=False))
    context = engine.context
    br = context.br()
    stream = br.stream_pool.get_stream()
    host = pl.DataFrame({"a": range(4096)})
    chunk = _owned_chunk(host, stream, br)
    ptr = chunk.table_view().columns()[0].data().ptr
    ir = _select(host, "a")
    ir_context = IRExecutionContext(py_executor=engine.py_executor)
    previous_limit = br.memory_limit(MemoryType.DEVICE)
    br.set_memory_limit(MemoryType.DEVICE, br.device_mr_adaptor().current_allocated)
    try:
        assert br.memory_available_for_reservation(MemoryType.DEVICE) == 0
        result = _consume(context, chunk, ir, ir_context)
        assert result.is_spillable()
        assert result.table_view().columns()[0].data().ptr == ptr
    finally:
        br.set_memory_limit(MemoryType.DEVICE, previous_limit)
