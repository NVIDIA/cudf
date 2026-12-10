# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import weakref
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


@pytest.mark.parametrize("alias_kind", ["data", "byte-view", "mask", "nested"])
@pytest.mark.parametrize(
    "chain_length, stream_change",
    [(1, 0), (3, None), (3, 1), (3, 2)],
    ids=["single", "same-stream", "change-in-middle", "change-at-end"],
)
def test_evaluated_chunk_owns_shared_output_columns(
    spmd_engine_factory, monkeypatch, chain_length, stream_change, alias_kind
):
    engine = spmd_engine_factory(StreamingOptions())
    context = engine.context
    br = context.br()
    producer, consumer = (br.stream_pool.get_stream() for _ in range(2))
    values = [1, 2, 3] if alias_kind in ("data", "byte-view") else [1, None, 3]
    input_values = [0, *values] if alias_kind == "byte-view" else values
    table = DataFrame.from_polars(pl.DataFrame({"x": input_values}), producer).table
    original = table.columns()[0]
    original_ptr = (
        original.null_mask().ptr if alias_kind == "mask" else original.data().ptr
    )
    if alias_kind == "byte-view":
        original_ptr += 8
    chunk = TableChunk.from_pylibcudf_table(table, producer, exclusive_view=True, br=br)
    del table, original

    dtype = DataType(pl.Int64())
    output_dtype = {
        "data": dtype,
        "byte-view": dtype,
        "mask": DataType(pl.Boolean()),
        "nested": DataType(pl.Struct({"value": pl.Int64})),
    }[alias_kind]
    fresh_ptr = None
    evaluated = 0

    def aliased_ptr(column):
        if alias_kind == "mask":
            return column.null_mask().ptr
        if alias_kind == "nested":
            return column.child(0).data().ptr
        return column.data().ptr

    def evaluate(_ir, source, *, context):
        nonlocal evaluated, fresh_ptr
        crossed = stream_change is not None and evaluated > stream_change
        stream = consumer if evaluated == stream_change else source.stream
        if evaluated == 0:
            fresh = DataFrame.from_polars(pl.DataFrame({"y": [4, 5, 6]}), stream)
            new_column = fresh.table.columns()[0]
            fresh_ptr = new_column.data().ptr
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
    ir = SimpleNamespace(children=[SimpleNamespace(schema={"x": dtype})])
    subsequent_ir = SimpleNamespace(
        children=[SimpleNamespace(schema={"x": output_dtype, "y": dtype})]
    )
    if chain_length == 1:
        result = utils._evaluate_chunk_sync(chunk, (ir,), None, br)
    else:
        irs = (ir,) + (subsequent_ir,) * (chain_length - 1)
        ir_context = IRExecutionContext(py_executor=engine.py_executor)
        result = asyncio.run(
            utils.evaluate_chunk(context, chunk, *irs, ir_context=ir_context)
        )
    del chunk

    assert result.is_spillable()
    assert evaluated == chain_length
    copied, fresh = result.table_view().columns()
    assert aliased_ptr(copied) != original_ptr
    assert (fresh.data().ptr != fresh_ptr) == (stream_change not in (None, 0))
    result.stream.synchronize()
    if alias_kind == "mask":
        assert copied.to_pylist() == [True, None, True]
    elif alias_kind == "nested":
        assert copied.child(0).to_pylist() == [1, None, 3]
    else:
        assert copied.to_pylist() == values
    assert fresh.to_pylist() == [4, 5, 6]


def test_evaluated_empty_struct_does_not_retain_input(spmd_engine_factory):
    engine = spmd_engine_factory(StreamingOptions())
    context = engine.context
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
    ir_context = IRExecutionContext(py_executor=engine.py_executor)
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
    "operation, spillable, forward",
    [
        ("identity-select", True, True),
        ("identity-with-columns", True, True),
        ("identity-select", False, False),
        ("stream-change", True, False),
        ("shared-arrow-projection", True, False),
        ("reorder", True, False),
        ("append-alias", True, False),
    ],
)
def test_consume_chunk_forwards_only_unchanged_spillable_input(
    spmd_engine_factory, monkeypatch, operation, spillable, forward
):
    engine = spmd_engine_factory(StreamingOptions())
    context = engine.context
    br = context.br()
    stream = br.stream_pool.get_stream()
    host = pl.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
    table = DataFrame.from_polars(host, stream).table
    input_ptrs = {column.data().ptr for column in table.columns()}
    chunk = TableChunk.from_pylibcudf_table(
        table, stream, exclusive_view=spillable, br=br
    )
    del table

    dtype = DataType(pl.Int64())
    scan = DataFrameScan({"a": dtype, "b": dtype}, host._df, None)
    if operation in ("identity-with-columns", "append-alias"):
        name = "a" if operation == "identity-with-columns" else "c"
        ir = HStack(
            {"a": dtype, "b": dtype, name: dtype},
            [NamedExpr(name, Col(dtype, "a"))],
            should_broadcast=True,
            df=scan,
        )
        expected = host.with_columns(pl.col("a").alias(name))
    else:
        names = {
            "identity-select": ["a", "b"],
            "stream-change": ["a", "b"],
            "shared-arrow-projection": ["a"],
            "reorder": ["b", "a"],
        }[operation]
        ir = Select(
            dict.fromkeys(names, dtype),
            [NamedExpr(name, Col(dtype, name)) for name in names],
            should_broadcast=True,
            df=scan,
        )
        expected = host.select(names)
    if operation == "stream-change":
        consumer = br.stream_pool.get_stream()
        original_evaluate = utils.evaluate_ir

        def evaluate_on_new_stream(node, source, *, context):
            evaluated = original_evaluate(node, source, context=context)
            return DataFrame.from_table(
                evaluated.table, evaluated.column_names, evaluated.dtypes, consumer
            )

        monkeypatch.setattr(utils, "evaluate_ir", evaluate_on_new_stream)

    ir_context = IRExecutionContext(py_executor=engine.py_executor)
    result = asyncio.run(
        utils.evaluate_chunk(
            context,
            chunk,
            ir,
            ir_context=ir_context,
            input_mode=utils.ChunkInputMode.CONSUME,
        )
    )
    assert result.is_spillable()
    if operation == "stream-change":
        assert result.stream == consumer
    output = result.table_view()
    output_ptrs = {column.data().ptr for column in output.columns()}
    if forward:
        assert output_ptrs == input_ptrs
    else:
        assert output_ptrs.isdisjoint(input_ptrs)
    result.stream.synchronize()
    assert [col.to_pylist() for col in output.columns()] == [
        col.to_list() for col in expected
    ]


def _append_columns(context, chunk, host, append_count, ir_context):
    dtype = DataType(pl.Int64())
    add = BinOp(
        dtype, plc.binaryop.BinaryOperator.ADD, Col(dtype, "a"), Literal(dtype, 1)
    )
    for i in range(append_count):
        name = f"c{i}"
        schema = dict.fromkeys(host.columns, dtype)
        ir = HStack(
            {**schema, name: dtype},
            [NamedExpr(name, add)],
            should_broadcast=True,
            df=DataFrameScan(schema, host._df, None),
        )
        chunk = asyncio.run(
            utils.evaluate_chunk(
                context,
                chunk,
                ir,
                ir_context=ir_context,
                input_mode=utils.ChunkInputMode.CONSUME,
            )
        )
        host = host.with_columns((pl.col("a") + 1).alias(name))
    return chunk, host


@pytest.mark.parametrize(
    "packed_input, rows, reuse, append_count",
    [
        pytest.param(False, 4096, True, 1, id="unpacked"),
        pytest.param(True, 4096, True, 1, id="packed"),
        pytest.param(False, 4095, False, 1, id="packing-padding"),
        pytest.param(False, 4096, True, 2, id="successive-appends"),
    ],
)
def test_consume_chunk_append_reuses_and_spills_backing(
    spmd_engine_factory, packed_input, rows, reuse, append_count
):
    engine = spmd_engine_factory(StreamingOptions(pinned_memory=False))
    context = engine.context
    br = context.br()
    mr = br.device_mr_adaptor()
    stream = br.stream_pool.get_stream()
    host = pl.DataFrame({"a": range(rows), "b": range(rows)})
    initial_allocated = mr.current_allocated
    table = DataFrame.from_polars(host, stream).table
    chunk = TableChunk.from_pylibcudf_table(table, stream, exclusive_view=True, br=br)
    del table
    if packed_input:
        reservation, _ = br.reserve(
            MemoryType.DEVICE, chunk.into_packed_data_cost(), allow_overbooking=False
        )
        chunk = TableChunk.from_packed_data(chunk.into_packed_data(reservation), br)
        del reservation
    ptrs = [col.data().ptr for col in chunk.table_view().columns()]
    input_bytes = chunk.data_alloc_size(MemoryType.DEVICE)
    input_allocated = mr.current_allocated

    ir_context = IRExecutionContext(py_executor=engine.py_executor)
    chunk, host = _append_columns(context, chunk, host, append_count, ir_context)
    result = chunk
    del chunk
    assert result.is_spillable()
    result.stream.synchronize()
    table = result.table_view()
    a, b, *appended = table.columns()
    output_ptrs = [a.data().ptr, b.data().ptr]
    expected_bytes = result.data_alloc_size(MemoryType.DEVICE)
    appended_bytes = sum(col.data().size for col in appended)
    if reuse:
        assert output_ptrs == ptrs
        assert expected_bytes == input_bytes + appended_bytes
        assert mr.current_allocated == input_allocated + appended_bytes
    else:
        assert set(output_ptrs).isdisjoint(ptrs)
        assert expected_bytes != input_bytes + appended_bytes
    del table, a, b, appended
    restored = _spill_and_restore(result, br, expected_bytes, initial_allocated)
    assert [col.to_pylist() for col in restored.table_view().columns()] == [
        col.to_list() for col in host
    ]


@pytest.mark.parametrize("packed_input", [False, True])
@pytest.mark.parametrize("append_count", [0, 2], ids=["direct", "after-appends"])
@pytest.mark.parametrize("overwrite", [False, True], ids=["projection", "overwrite"])
def test_consume_reclaims_dropped_allocation(
    spmd_engine_factory, packed_input, append_count, overwrite
):
    engine = spmd_engine_factory(StreamingOptions(pinned_memory=False))
    context = engine.context
    br = context.br()
    mr = br.device_mr_adaptor()
    stream = br.stream_pool.get_stream()
    rows = 4096
    host = pl.DataFrame({"a": range(rows), "b": range(1, rows + 1)})
    dtype = DataType(pl.Int64())
    initial = mr.current_allocated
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
    if packed_input:
        reservation, _ = br.reserve(
            MemoryType.DEVICE, chunk.into_packed_data_cost(), allow_overbooking=False
        )
        chunk = TableChunk.from_packed_data(chunk.into_packed_data(reservation), br)
        del reservation
    original_ptr = chunk.table_view().columns()[1].data().ptr
    input_bytes = chunk.data_alloc_size(MemoryType.DEVICE)
    assert mr.current_allocated - initial == input_bytes
    chunk = TableChunk.from_message(Message(0, chunk), br=br)

    ir_context = IRExecutionContext(py_executor=engine.py_executor)
    chunk, host = _append_columns(context, chunk, host, append_count, ir_context)
    schema = dict.fromkeys(host.columns, dtype)
    scan = DataFrameScan(schema, host._df, None)
    if overwrite:
        add = BinOp(
            dtype, plc.binaryop.BinaryOperator.ADD, Col(dtype, "a"), Literal(dtype, 1)
        )
        ir = HStack(schema, [NamedExpr("a", add)], should_broadcast=True, df=scan)
        host = host.with_columns(pl.col("a") + 1)
    else:
        ir = Select(
            {"b": dtype},
            [NamedExpr("b", Col(dtype, "b"))],
            should_broadcast=True,
            df=scan,
        )
        host = host.select("b")
    result = asyncio.run(
        utils.evaluate_chunk(
            context,
            chunk,
            ir,
            ir_context=ir_context,
            input_mode=utils.ChunkInputMode.CONSUME,
        )
    )
    del chunk
    assert result.is_spillable()
    result.stream.synchronize()
    retained = result.table_view().columns()[host.columns.index("b")]
    assert (retained.data().ptr != original_ptr) == packed_input
    del retained
    expected = input_bytes // 2 * host.width
    assert result.data_alloc_size(MemoryType.DEVICE) == expected
    assert mr.current_allocated - initial == expected

    restored = _spill_and_restore(result, br, expected, initial)
    assert [col.to_pylist() for col in restored.table_view().columns()] == [
        col.to_list() for col in host
    ]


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
    restored = spilled.make_available(reservation)
    restored.stream.synchronize()
    return restored


@pytest.mark.parametrize("consume", [False, True], ids=["hconcat", "consuming-select"])
def test_hconcat_spill_reclaims_output_buffers(
    spmd_engine_factory, timeout_seconds, consume
):
    engine = spmd_engine_factory(StreamingOptions(pinned_memory=False))
    context = engine.context
    br = context.br()
    mr = br.device_mr_adaptor()
    ir_context = IRExecutionContext(
        py_executor=engine.py_executor, get_cuda_stream=br.stream_pool.get_stream
    )
    host = pl.DataFrame({"a": range(4096), "b": range(4096)})
    dtype = DataType(pl.Int64())
    schema = dict.fromkeys(host.columns, dtype)
    scans = [
        DataFrameScan({name: dtype}, host.select(name)._df, None) for name in schema
    ]
    ir = HConcat(schema, False, True, True, *scans)  # noqa: FBT003
    select = Select(
        schema,
        [NamedExpr(name, Col(dtype, name)) for name in schema],
        should_broadcast=True,
        df=ir,
    )

    async def run():
        inputs = tuple(context.create_channel() for _ in schema)
        out = context.create_channel()
        release_sources = asyncio.Event()

        async def send(name, channel):
            await utils.send_metadata(channel, context, ChannelMetadata(local_count=1))
            stream = ir_context.get_cuda_stream()
            table = DataFrame.from_polars(host.select(name), stream).table
            chunk = TableChunk.from_pylibcudf_table(
                table, stream, exclusive_view=True, br=br
            )
            del table
            await utils.send_chunk(context, channel, chunk, 0, tracer=None)
            # HConcat can drop the input owners once both channels drain.
            await release_sources.wait()
            await channel.drain(context)

        async def receive():
            try:
                await utils.recv_metadata(out, context)
                msg = await out.recv(context)
                assert msg is not None
                chunk = TableChunk.from_message(msg, br=br)
                assert chunk.is_spillable()
                if consume:
                    chunk = await utils.evaluate_chunk(
                        context,
                        chunk,
                        select,
                        ir_context=ir_context,
                        input_mode=utils.ChunkInputMode.CONSUME,
                    )
                expected = chunk.data_alloc_size(MemoryType.DEVICE)
                assert expected == host.estimated_size()
                restored = _spill_and_restore(
                    chunk, br, expected, mr.current_allocated - expected
                )
                assert [col.to_pylist() for col in restored.table_view().columns()] == [
                    col.to_list() for col in host
                ]
            finally:
                release_sources.set()
            assert await out.recv(context) is None

        await asyncio.wait_for(
            utils.gather_in_task_group(
                *(
                    send(name, channel)
                    for name, channel in zip(schema, inputs, strict=True)
                ),
                nodes.default_node_multi(context, ir, ir_context, out, inputs),
                receive(),
            ),
            timeout=timeout_seconds,
        )

    asyncio.run(run())


def test_borrowed_gpu_scan_can_spill_after_chunkwise_evaluation(
    spmd_engine_factory, timeout_seconds
):
    engine = spmd_engine_factory(StreamingOptions(pinned_memory=False))
    context = engine.context
    br = context.br()
    stream = br.stream_pool.get_stream()
    host = pl.DataFrame({"a": range(4096)})
    external = DataFrame.from_polars(host, stream)
    dtype = DataType(pl.Int64())
    schema = {"a": dtype}
    scan = SimpleNamespace(
        schema=schema, predicate=None, process_chunk=PythonScan.process_chunk
    )
    ir = Select(
        schema,
        [NamedExpr("a", Col(dtype, "a"))],
        should_broadcast=True,
        df=DataFrameScan(schema, host._df, None),
    )
    ir_context = IRExecutionContext(py_executor=engine.py_executor)
    borrowed_bytes = br.device_mr_adaptor().current_allocated
    metadata = ChannelMetadata(local_count=1)

    async def run():
        ch_in = context.create_channel()
        ch_out = context.create_channel()

        async def send():
            await io._process_and_send_chunk(
                context, ch_in, scan, ir_context, None, external, 0
            )
            await ch_in.drain(context)

        async def receive():
            await utils.recv_metadata(ch_out, context)
            msg = await ch_out.recv(context)
            assert msg is not None
            assert await ch_out.recv(context) is None
            return TableChunk.from_message(msg, br=br)

        _, _, result = await asyncio.wait_for(
            utils.gather_in_task_group(
                send(),
                utils.chunkwise_evaluate(
                    context, ir, ir_context, ch_out, ch_in, metadata
                ),
                receive(),
            ),
            timeout=timeout_seconds,
        )
        return result

    result = asyncio.run(run())
    expected_bytes = result.data_alloc_size(MemoryType.DEVICE)
    restored = _spill_and_restore(result, br, expected_bytes, borrowed_bytes)
    assert restored.table_view().columns()[0].to_pylist() == host["a"].to_list()
    assert external.table.columns()[0].to_pylist() == host["a"].to_list()


def test_consume_identity_select_fits_no_copy_memory_budget(spmd_engine_factory):
    engine = spmd_engine_factory(StreamingOptions(allow_overbooking_by_default=False))
    context = engine.context
    br = context.br()
    stream = br.stream_pool.get_stream()
    host = pl.DataFrame({"a": range(4096)})
    table = DataFrame.from_polars(host, stream).table
    ptr = table.columns()[0].data().ptr
    chunk = TableChunk.from_pylibcudf_table(table, stream, exclusive_view=True, br=br)
    del table

    dtype = DataType(pl.Int64())
    schema = {"a": dtype}
    ir = Select(
        schema,
        [NamedExpr("a", Col(dtype, "a"))],
        should_broadcast=True,
        df=DataFrameScan(schema, host._df, None),
    )
    ir_context = IRExecutionContext(py_executor=engine.py_executor)
    previous_limit = br.memory_limit(MemoryType.DEVICE)
    br.set_memory_limit(MemoryType.DEVICE, br.device_mr_adaptor().current_allocated)
    try:
        assert br.memory_available_for_reservation(MemoryType.DEVICE) == 0
        result = asyncio.run(
            utils.evaluate_chunk(
                context,
                chunk,
                ir,
                ir_context=ir_context,
                input_mode=utils.ChunkInputMode.CONSUME,
            )
        )
        assert result.is_spillable()
        assert result.table_view().columns()[0].data().ptr == ptr
    finally:
        br.set_memory_limit(MemoryType.DEVICE, previous_limit)
