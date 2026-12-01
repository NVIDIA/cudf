# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

import polars as pl

import pylibcudf as plc
from cudf_streaming.table_chunk import TableChunk

from cudf_polars.containers import DataFrame, DataType
from cudf_polars.dsl.ir import IRExecutionContext
from cudf_polars.engine.options import StreamingOptions
from cudf_polars.streaming.actor_graph import utils


@pytest.mark.parametrize(
    "chain_length, stream_change",
    [(1, 0), (3, None), (3, 1), (3, 2)],
    ids=["single", "same-stream", "change-in-middle", "change-at-end"],
)
def test_evaluated_chunk_owns_shared_output_columns(
    spmd_engine_factory, monkeypatch, chain_length, stream_change
):
    engine = spmd_engine_factory(StreamingOptions())
    context = engine.context
    br = context.br()
    producer, consumer = (br.stream_pool.get_stream() for _ in range(2))
    table = DataFrame.from_polars(pl.DataFrame({"x": [1, None, 3]}), producer).table
    original_ptr = table.columns()[0].data().ptr
    chunk = TableChunk.from_pylibcudf_table(table, producer, exclusive_view=True, br=br)
    del table

    dtype = DataType(pl.Int64())
    fresh_ptr = None
    evaluated = 0

    def evaluate(_ir, source, *, context):
        nonlocal evaluated, fresh_ptr
        crossed = stream_change is not None and evaluated > stream_change
        stream = consumer if evaluated == stream_change else source.stream
        if evaluated == 0:
            fresh = DataFrame.from_polars(pl.DataFrame({"y": [4, 5, 6]}), stream)
            new_column = fresh.table.columns()[0]
            fresh_ptr = new_column.data().ptr
            columns = [source.table.columns()[0], new_column]
        else:
            columns = source.table.columns()
            assert (columns[0].data().ptr != original_ptr) == crossed
            assert (columns[1].data().ptr != fresh_ptr) == crossed
        evaluated += 1
        return DataFrame.from_table(
            plc.Table(columns), ["x", "y"], [dtype, dtype], stream
        )

    monkeypatch.setattr(utils, "evaluate_ir", evaluate)
    ir = SimpleNamespace(children=[SimpleNamespace(schema={"x": dtype})])
    subsequent_ir = SimpleNamespace(
        children=[SimpleNamespace(schema={"x": dtype, "y": dtype})]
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
    assert copied.data().ptr != original_ptr
    assert (fresh.data().ptr != fresh_ptr) == (stream_change not in (None, 0))
    result.stream.synchronize()
    assert copied.to_pylist() == [1, None, 3]
    assert fresh.to_pylist() == [4, 5, 6]
