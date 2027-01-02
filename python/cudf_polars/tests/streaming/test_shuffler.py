# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import gc
from concurrent.futures import ThreadPoolExecutor

import pytest

import polars as pl

from cudf_streaming.channel_metadata import (
    ChannelMetadata,
    HashScheme,
    Partitioning,
)
from cudf_streaming.table_chunk import TableChunk

from cudf_polars.containers import DataFrame, DataType
from cudf_polars.dsl import expr
from cudf_polars.dsl.ir import IRExecutionContext
from cudf_polars.engine.options import StreamingOptions
from cudf_polars.engine.spmd import allgather_polars_dataframe
from cudf_polars.streaming.actor_graph.collectives.common import reserve_op_id
from cudf_polars.streaming.actor_graph.collectives.shuffle import (
    LocalRepartitioner,
    ShuffleManager,
)
from cudf_polars.streaming.actor_graph.utils import (
    _is_already_partitioned,
)
from cudf_polars.testing.asserts import assert_gpu_result_equal


@pytest.mark.parametrize(
    "options",
    [
        StreamingOptions(max_rows_per_partition=1, broadcast_limit=48),
        StreamingOptions(max_rows_per_partition=5, broadcast_limit=48),
    ],
)
def test_join_rapidsmpf(streaming_engine_factory, options) -> None:
    streaming_engine = streaming_engine_factory(options)
    left = pl.LazyFrame(
        {
            "x": range(15),
            "y": [1, 2, 3] * 5,
            "z": [1.0, 2.0, 3.0, 4.0, 5.0] * 3,
        }
    )
    right = pl.LazyFrame(
        {
            "xx": range(6),
            "y": [2, 4, 3] * 2,
            "zz": [1, 2] * 3,
        }
    )
    q = left.join(right, on="y", how="inner")
    assert_gpu_result_equal(q, engine=streaming_engine, check_row_order=False)


@pytest.mark.parametrize(
    "options",
    [
        StreamingOptions(max_rows_per_partition=1),
        StreamingOptions(max_rows_per_partition=5),
    ],
)
def test_sort_rapidsmpf(streaming_engine_factory, options) -> None:
    streaming_engine = streaming_engine_factory(options)
    df = pl.LazyFrame(
        {
            "x": range(15),
            "y": [1, 2, 3] * 5,
            "z": [1.0, 2.0, 3.0, 4.0, 5.0] * 3,
        }
    )
    q = df.sort(by=["y", "z"])
    assert_gpu_result_equal(q, engine=streaming_engine, check_row_order=True)


@pytest.mark.parametrize(
    "join_expr",
    [
        pl.col("y") * 2,
        [pl.col("y"), pl.col("a") + 1],
    ],
)
def test_join_non_col_keys_rapidsmpf(streaming_engine_factory, join_expr) -> None:
    """Pointwise expression keys are evaluated transiently for hash shuffling."""
    engine = streaming_engine_factory(
        StreamingOptions(
            max_rows_per_partition=1,
            target_partition_size=1,
            broadcast_limit=1,
            raise_on_fail=True,
        )
    )
    left = pl.LazyFrame(
        {
            "a": [1, 2, 3, 4] * 3,
            "y": [10, 20, 30, 40] * 3,
            "val_l": range(12),
        }
    )
    right = pl.LazyFrame(
        {
            "a": [1, 2, 3, 4] * 2,
            "y": [10, 20, 30, 40] * 2,
            "val_r": range(8),
        }
    )
    q = left.join(right, on=join_expr, how="inner", coalesce=True)
    assert_gpu_result_equal(q, engine=engine, check_row_order=False)


def test_join_asymmetric_non_col_keys_rapidsmpf(streaming_engine_factory) -> None:
    """Asymmetric pointwise expressions can be hash-shuffled without payload columns."""
    engine = streaming_engine_factory(
        StreamingOptions(
            max_rows_per_partition=1,
            target_partition_size=1,
            broadcast_limit=1,
            raise_on_fail=True,
        )
    )
    left = pl.LazyFrame({"a": [1, 2, 3, 4], "val_l": ["x", "y", "z", "w"]})
    right = pl.LazyFrame({"b": [2, 3, 4, 5], "val_r": ["p", "q", "r", "s"]})
    q = left.join(right, left_on=pl.col("a") + 1, right_on=pl.col("b"), how="inner")
    assert_gpu_result_equal(q, engine=engine, check_row_order=False)


def _partitioning(columns=(0, 1), modulus=8, local="inherit"):
    """The partitioning `test_is_already_partitioned` queries for, unless overridden."""
    return Partitioning(inter_rank=HashScheme(columns, modulus), local=local)


@pytest.mark.parametrize(
    "partitioning,expected",
    [
        pytest.param(_partitioning(), True, id="exact-match"),
        pytest.param(_partitioning(columns=(0,)), False, id="different-columns"),
        pytest.param(_partitioning(modulus=16), False, id="different-modulus"),
        pytest.param(_partitioning(local=None), False, id="local-none"),
        pytest.param(
            _partitioning(local=HashScheme((0,), 4)), False, id="local-not-inherit"
        ),
        pytest.param(None, False, id="no-partitioning"),
    ],
)
def test_is_already_partitioned(partitioning, expected):
    metadata = ChannelMetadata(4, partitioning=partitioning)
    assert (
        _is_already_partitioned(
            metadata, columns_to_hash=(0, 1), num_partitions=8, nranks=1
        )
        is expected
    )


@pytest.mark.spmd
@pytest.mark.parametrize("local_count", [1, 2, 4])
@pytest.mark.parametrize("by_keys", [False, True], ids=["columns", "keys"])
def test_local_repartitioner_hash(
    spmd_engine, local_count, by_keys, monkeypatch
) -> None:
    context = spmd_engine.context
    comm = spmd_engine.comm

    pl_df = pl.DataFrame({"key": list(range(4)) * 3, "val": list(range(12))})
    col_names = pl_df.columns
    dtypes = [DataType(dt) for dt in pl_df.dtypes]
    schema = dict(zip(col_names, dtypes, strict=True))

    results: list[tuple[int, pl.DataFrame]] = []

    async def _run() -> None:
        stream = context.br().stream_pool.get_stream()
        cudf_df = DataFrame.from_polars(pl_df, stream)
        with reserve_op_id() as op_id:
            async with ShuffleManager(
                context,
                comm,
                num_partitions=comm.nranks,
                collective_id=op_id,
                reservation_context=None,
            ) as shuffle:
                async with shuffle.inserting() as inserter:
                    chunk = TableChunk.from_pylibcudf_table(
                        cudf_df.table, stream, exclusive_view=True, br=context.br()
                    )
                    del cudf_df
                    insert_partitioned = inserter._insert_partitioned
                    checked = False

                    async def check_released_before_pack(*args) -> None:
                        # The insert releases the chunk before packing.
                        nonlocal checked
                        with pytest.raises(ValueError, match="released"):
                            chunk.table_view()
                        checked = True
                        await insert_partitioned(*args)

                    monkeypatch.setattr(
                        inserter, "_insert_partitioned", check_released_before_pack
                    )
                    if by_keys:
                        key = expr.NamedExpr("key", expr.Col(schema["key"], "key"))
                        await inserter.insert_hash_keys(chunk, (key,), schema)
                    else:
                        await inserter.insert_hash(chunk, columns_to_hash=(0,))
                    assert checked

                async with LocalRepartitioner(
                    shuffle, local_count=local_count
                ) as local:
                    await local.repartition_by_hash(columns_to_hash=(0,), stream=stream)

                    for pid in local.local_partitions():
                        tbl = await local.extract_chunk(pid, stream)
                        results.append(
                            (
                                pid,
                                DataFrame.from_table(
                                    tbl, col_names, dtypes, stream
                                ).to_polars(),
                            )
                        )

    asyncio.run(_run())

    assert len(results) == local_count

    # Same key always lands in the same local partition.
    key_to_pid: dict[int, int] = {}
    for pid, df in results:
        for key_val in df["key"].to_list():
            assert key_to_pid.setdefault(key_val, pid) == pid

    # AllGather across ranks: every rank inserts 12 rows, all must survive.
    local_df = pl.concat([df for _, df in results])
    with reserve_op_id() as op_id:
        global_df = allgather_polars_dataframe(
            engine=spmd_engine, local_df=local_df, op_id=op_id
        )
    assert global_df.height == 12 * comm.nranks


@pytest.mark.spmd
@pytest.mark.parametrize("local_count", [1, 2, 4])
def test_local_repartitioner_index(spmd_engine, local_count) -> None:
    context = spmd_engine.context
    comm = spmd_engine.comm

    pl_payload = pl.DataFrame(
        {
            "local_part": [i % local_count for i in range(12)],
            "val": list(range(12)),
        }
    )
    pl_rank_part = pl.DataFrame({"rank_part": [i % comm.nranks for i in range(12)]})
    out_col_names = ["val"]
    out_dtypes = [DataType(pl.Int32())]

    results: list[tuple[int, pl.DataFrame]] = []

    async def _run() -> None:
        stream = context.br().stream_pool.get_stream()
        ir_context = IRExecutionContext(
            get_cuda_stream=context.br().stream_pool.get_stream
        )
        payload_df = DataFrame.from_polars(pl_payload, stream)
        rank_part_df = DataFrame.from_polars(pl_rank_part, stream)

        with reserve_op_id() as op_id:
            async with ShuffleManager(
                context,
                comm,
                num_partitions=comm.nranks,
                collective_id=op_id,
                reservation_context=None,
            ) as shuffle:
                async with shuffle.inserting() as inserter:
                    await inserter.insert_index(
                        TableChunk.from_pylibcudf_table(
                            payload_df.table,
                            stream,
                            exclusive_view=True,
                            br=context.br(),
                        ),
                        TableChunk.from_pylibcudf_table(
                            rank_part_df.table,
                            stream,
                            exclusive_view=True,
                            br=context.br(),
                        ),
                        ir_context=ir_context,
                    )

                async with LocalRepartitioner(
                    shuffle, local_count=local_count
                ) as local:
                    await local.repartition_by_index(
                        partition_col=0, stream=stream, ir_context=ir_context
                    )

                    for pid in local.local_partitions():
                        tbl = await local.extract_chunk(pid, stream)
                        results.append(
                            (
                                pid,
                                DataFrame.from_table(
                                    tbl, out_col_names, out_dtypes, stream
                                ).to_polars(),
                            )
                        )

    asyncio.run(_run())

    assert len(results) == local_count

    # Routing: val=v must land in local partition v % local_count (== local_part).
    for pid, df in results:
        assert df.columns == ["val"]
        for val in df["val"].to_list():
            assert val % local_count == pid

    # Global: every inserted row survives.
    local_df = pl.concat([df for _, df in results])
    with reserve_op_id() as op_id:
        global_df = allgather_polars_dataframe(
            engine=spmd_engine, local_df=local_df, op_id=op_id
        )
    assert global_df.height == 12 * comm.nranks


@pytest.mark.spmd
def test_local_repartitioner_error_shuts_down_context(spmd_engine) -> None:
    """A failed local repartition must not abort when its traceback is freed."""
    context = spmd_engine.context
    comm = spmd_engine.comm

    async def _run() -> None:
        with reserve_op_id() as op_id:
            async with ShuffleManager(
                context,
                comm,
                num_partitions=comm.nranks,
                collective_id=op_id,
                reservation_context=None,
            ) as shuffle:
                async with shuffle.inserting():
                    pass
                async with LocalRepartitioner(shuffle, local_count=2):
                    raise ValueError("local repartition failed")

    # Raise on one thread and free the traceback, which holds the local
    # Context, on another. A Context that was not shut down aborts here.
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(asyncio.run, _run())
        with pytest.raises(ValueError, match="local repartition failed"):
            future.result()
    del future
    gc.collect()
