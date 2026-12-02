# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import weakref
from types import SimpleNamespace

import pytest

import polars as pl

import pylibcudf as plc
from cudf_streaming.table_chunk import TableChunk

from cudf_polars.containers import DataFrame, DataType
from cudf_polars.containers.column import with_mask_from
from cudf_polars.dsl.expressions.base import Col, NamedExpr
from cudf_polars.dsl.expressions.struct import StructFunction
from cudf_polars.dsl.ir import DataFrameScan, IRExecutionContext, Select
from cudf_polars.engine.options import StreamingOptions
from cudf_polars.streaming.actor_graph import utils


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
        result = utils._evaluate_chunk_sync(chunk, ir, None, br)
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
