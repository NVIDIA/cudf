# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for dynamic join path in join_actor (including Right and Full joins)."""

from __future__ import annotations

import asyncio

import pytest

import polars as pl
from polars.testing import assert_frame_equal

import pylibcudf as plc
from cudf_streaming.channel_metadata import (
    ChannelMetadata,
    OrderKey,
    OrderScheme,
    Ordering,
    Partitioning,
    RowOrdering,
    RowOrderingScope,
)
from cudf_streaming.table_chunk import TableChunk
from rapidsmpf.streaming.core.message import Message

import cudf_polars.streaming.actor_graph.cartesian_join as cartesian_join_module
from cudf_polars import Translator
from cudf_polars.containers import DataFrame
from cudf_polars.dsl.ir import Join
from cudf_polars.dsl.traversal import traversal
from cudf_polars.engine.options import StreamingOptions
from cudf_polars.engine.spmd import SPMDEngine, allgather_polars_dataframe
from cudf_polars.streaming.actor_graph.core import evaluate_logical_plan
from cudf_polars.streaming.actor_graph.join import (
    _forward_join_partitioning,
    _make_ordered_strategy,
    _ordered_join_decision,
    _use_pwise_join,
)
from cudf_polars.streaming.actor_graph.partitioning import NormalizedPartitioning
from cudf_polars.streaming.actor_graph.utils import (
    ChunkSampler,
    gather_in_task_group,
)
from cudf_polars.testing.asserts import assert_gpu_result_equal
from cudf_polars.testing.engine_utils import warns_on_spmd
from cudf_polars.utils.config import ConfigOptions


@pytest.fixture
def left():
    return pl.LazyFrame(
        {
            "x": range(15),
            "y": [1, 2, 3] * 5,
            "z": [1.0, 2.0, 3.0, 4.0, 5.0] * 3,
        }
    )


@pytest.fixture
def right():
    return pl.LazyFrame(
        {
            "xx": range(9),
            "y": [2, 4, 3] * 3,
            "zz": [1, 2, 3] * 3,
        }
    )


@pytest.mark.engine_params(["spmd", "spmd-small"])
@pytest.mark.parametrize("how", ["inner", "left", "right", "full"])
@pytest.mark.parametrize(
    "options",
    [
        StreamingOptions(max_rows_per_partition=3, broadcast_limit=48),
        StreamingOptions(max_rows_per_partition=5, broadcast_limit=48),
    ],
)
def test_dynamic_join_how(left, right, streaming_engine_factory, options, how):
    """Dynamic join path: all join types including Right and Full."""
    streaming_engine = streaming_engine_factory(options)
    q = left.join(right, on="y", how=how)
    assert_gpu_result_equal(q, engine=streaming_engine, check_row_order=False)


@pytest.mark.engine_params(["dask", "ray"])
@pytest.mark.parametrize("how", ["inner", "left", "right", "full"])
def test_dynamic_join_distributed_backends(left, right, streaming_engine_factory, how):
    """Exercise dynamic join planning on the task-based executor adapters."""
    engine = streaming_engine_factory(
        StreamingOptions(max_rows_per_partition=3, broadcast_limit=48)
    )
    q = left.join(right, on="y", how=how)
    assert_gpu_result_equal(q, engine=engine, check_row_order=False)


@pytest.mark.engine_params(["spmd", "spmd-small"])
@pytest.mark.parametrize("how", ["right", "full"])
def test_dynamic_join_right_full_reverse(left, right, streaming_engine_factory, how):
    """Dynamic join path: Right/Full with reversed left/right (stress ordering)."""
    streaming_engine = streaming_engine_factory(
        StreamingOptions(max_rows_per_partition=3, broadcast_limit=48),
    )
    # Reverse so "right" frame is larger; exercises right-side preservation
    q = right.join(left, on="y", how=how)
    assert_gpu_result_equal(q, engine=streaming_engine, check_row_order=False)


def test_join_with_underestimated_broadcast_input(tmp_path, streaming_engine_factory):
    """Joining remains correct when sampling underestimates an input."""
    large_row_count = 1_000
    right_row_count = 10 * large_row_count + 1

    left_path = tmp_path / "left"
    left_path.mkdir()
    # Sampling one chunk sees the small file first and underestimates the table.
    pl.DataFrame({"key": [0], "left": [0]}).write_parquet(
        left_path / "00-small.parquet"
    )
    pl.DataFrame(
        {
            "key": range(1, large_row_count + 1),
            "left": range(1, large_row_count + 1),
        }
    ).write_parquet(left_path / "01-large.parquet")

    engine = streaming_engine_factory(
        StreamingOptions(
            broadcast_limit=1_024,
            target_partition_size=1 << 20,
            max_rows_per_partition=2 * right_row_count,
            dynamic_planning={"sample_byte_count": 1},
        )
    )
    left = pl.scan_parquet(left_path / "*.parquet")
    right = pl.LazyFrame(
        {
            "key": range(right_row_count),
            "right": range(right_row_count),
        }
    )
    assert_gpu_result_equal(
        left.join(right, on="key"),
        engine=engine,
        check_row_order=False,
    )


def test_chunk_sampler_exceeds_chunk_estimate(spmd_engine, make_table_chunk):
    context = spmd_engine.context
    chunks = [make_table_chunk(pl.DataFrame({"x": range(n)})) for n in (1, 1, 1, 100)]
    ch_in = context.create_channel()
    sampler = ChunkSampler(
        context,
        ch_in,
        max_bytes=sum(chunk.data_alloc_size() for chunk in chunks[:3]) + 1,
        ch_in_chunk_count=2,
    )

    async def produce():
        for i, chunk in enumerate(chunks):
            await ch_in.send(context, Message(i, chunk))
        await ch_in.drain(context)

    _, sample = asyncio.run(
        gather_in_task_group(
            produce(),
            sampler.sample(reservation_context=None, channel_reservation_context=None),
        )
    )
    assert len(sample.local_sample.chunks) == sample.total_chunks == 4
    assert sample.total_size == sample.local_sample.size
    assert sample.total_rows == sample.local_sample.rows == 103
    sample.local_sample.chunks.clear()


# ---------------------------------------------------------------------------
# Tests migrated from tests/streaming/test_join.py
# ---------------------------------------------------------------------------


def test_join_then_shuffle(left, right, streaming_engine_factory):
    streaming_engine = streaming_engine_factory(
        StreamingOptions(max_rows_per_partition=2, broadcast_limit=24),
    )
    q = left.join(right, on="y", how="inner").select(
        pl.col("x").sum(),
        pl.col("xx").mean(),
        pl.col("y").n_unique(),
        (pl.col("y") * pl.col("y")).n_unique().alias("y2"),
    )
    assert_gpu_result_equal(q, engine=streaming_engine, check_row_order=False)


def test_dynamic_join_after_sort_on_join_keys(tmp_path, streaming_engine_factory):
    streaming_engine = streaming_engine_factory(
        StreamingOptions(
            max_rows_per_partition=3,
            target_partition_size=32,
            broadcast_limit=1,
            raise_on_fail=True,
        ),
    )
    left = pl.DataFrame(
        {
            "k": [3, 1, 2, 1, 4, 2],
            "x": [30, 10, 20, 11, 40, 21],
        }
    )
    right = pl.DataFrame(
        {
            "k": [2, 4, 1, 3, 1],
            "y": [200, 400, 100, 300, 101],
        }
    )
    left.write_parquet(tmp_path / "left.parquet")
    right.write_parquet(tmp_path / "right.parquet")
    left = pl.scan_parquet(tmp_path / "left.parquet")
    right = pl.scan_parquet(tmp_path / "right.parquet")
    q = left.sort("k").join(right.sort("k"), on="k", how="inner")
    assert_gpu_result_equal(q, engine=streaming_engine, check_row_order=False)


def _join_ir(q: pl.LazyFrame) -> Join:
    engine = pl.GPUEngine(raise_on_fail=True, executor="streaming")
    ir = Translator(q._ldf.visit(), engine).translate_ir()
    return next(node for node in traversal([ir]) if isinstance(node, Join))


def _order_partitioning(
    spmd_engine,
    key_indices: tuple[int, ...],
    *,
    order: plc.types.Order = plc.types.Order.ASCENDING,
    null_order: plc.types.NullOrder = plc.types.NullOrder.BEFORE,
) -> NormalizedPartitioning:
    stream = spmd_engine.context.br().stream_pool.get_stream()
    table = DataFrame.from_polars(
        pl.DataFrame({f"k{i}": [1, 2] for i in key_indices}),
        stream,
    ).table
    chunk = TableChunk.from_pylibcudf_table(
        table,
        stream,
        exclusive_view=False,
        br=spmd_engine.context.br(),
    )
    return NormalizedPartitioning(
        OrderScheme(
            [
                Ordering(
                    [OrderKey(index, order, null_order) for index in key_indices],
                    chunk,
                    strict_boundaries=True,
                )
            ]
        ),
        "inherit",
    )


def _set_sorted_join_metadata(
    spmd_engine_factory, maintain_order="none"
) -> ChannelMetadata:
    engine = spmd_engine_factory(
        StreamingOptions(
            max_rows_per_partition=128,
            target_partition_size=1,
            broadcast_limit=1,
            fallback_mode="raise",
            raise_on_fail=True,
        ),
    )
    left = pl.LazyFrame({"k": [1, 2, 3], "x": [10, 20, 30]}).set_sorted("k")
    right = pl.LazyFrame({"k": [1, 2, 3], "y": [100, 200, 300]}).set_sorted("k")
    q = (
        left.join(right, on="k", how="inner")
        if maintain_order == "none"
        else left.join(right, how="cross", maintain_order=maintain_order)
    )

    assert_gpu_result_equal(q, engine=engine, check_row_order=maintain_order != "none")
    ir = Translator(q._ldf.visit(), engine).translate_ir()
    metadata_collector = evaluate_logical_plan(
        ir, ConfigOptions.from_polars_engine(engine), collect_metadata=True
    )[1]
    assert metadata_collector is not None
    assert len(metadata_collector) == 1
    return metadata_collector[0]


@pytest.mark.parametrize("maintain_order", ["none", "left_right", "right_left"])
def test_ordered_join_after_set_sorted_inputs(spmd_engine_factory, maintain_order):
    metadata = _set_sorted_join_metadata(spmd_engine_factory, maintain_order)

    assert metadata.partitioning is not None
    assert isinstance(metadata.partitioning.inter_rank, OrderScheme)
    assert metadata.partitioning.local == "inherit"
    (ordering,) = metadata.partitioning.inter_rank.orderings
    expected_index = 2 if maintain_order == "right_left" else 0
    assert tuple(key.column_index for key in ordering.keys) == (expected_index,)
    assert ordering.strict_boundaries is True
    if maintain_order == "none":
        assert metadata.partitioning.row_orderings == ()
    else:
        (row_ordering,) = metadata.partitioning.row_orderings
        assert row_ordering.scope == RowOrderingScope.GLOBAL
        assert tuple(key.column_index for key in row_ordering.order_keys) == (
            expected_index,
        )


@pytest.mark.parametrize(
    "how,maintain_order,expected_column",
    [
        ("inner", "left", "left_value"),
        ("inner", "right", "right_value"),
        ("cross", "left", "left_value"),
        ("cross", "left_right", "left_value"),
        ("cross", "right", "right_value"),
        ("cross", "right_left", "right_value"),
        ("semi", "left", None),
        ("anti", "left", None),
    ],
)
def test_partitionwise_join_preserves_maintained_side_ordering(
    spmd_engine, how, maintain_order, expected_column
) -> None:
    left = pl.LazyFrame({"k": [1], "left_value": [2]})
    right = pl.LazyFrame({"k": [1], "right_value": [3]})
    q = (
        left.join(right, how=how, maintain_order=maintain_order)
        if how == "cross"
        else left.join(right, on="k", how=how, maintain_order=maintain_order)
    )
    join = _join_ir(q)
    child_metadatas = []
    for child, column in zip(join.children, ("left_value", "right_value"), strict=True):
        ordering_column = column if column in child.schema else "k"
        key = OrderKey(
            tuple(child.schema).index(ordering_column),
            plc.types.Order.ASCENDING,
            plc.types.NullOrder.BEFORE,
        )
        input_scheme = _order_partitioning(
            spmd_engine, (key.column_index,)
        ).inter_rank_scheme
        child_metadatas.append(
            ChannelMetadata(
                local_count=1,
                partitioning=Partitioning(
                    input_scheme,
                    input_scheme,
                    row_orderings=(RowOrdering((key,), RowOrderingScope.GLOBAL),),
                ),
            )
        )

    result = _forward_join_partitioning(
        join,
        child_metadatas,
        spmd_engine.context,
    )

    if expected_column is None:
        assert result is None or result.row_orderings == ()
        return
    assert result is not None
    (row_ordering,) = result.row_orderings
    (key,) = row_ordering.order_keys
    assert tuple(join.schema)[key.column_index] == expected_column
    for output_scheme in (result.inter_rank, result.local):
        assert isinstance(output_scheme, OrderScheme)
        (ordering,) = output_scheme.orderings
        assert tuple(join.schema)[ordering.keys[0].column_index] == expected_column
        assert ordering.strict_boundaries is True
        assert ordering.num_boundaries == 2


def test_ordered_join_strategy_matches_exact_ordering_width(spmd_engine):
    left = pl.LazyFrame({"k0": [1], "k1": [2], "x": [3]})
    right = pl.LazyFrame({"k0": [1], "k1": [2], "y": [4]})
    join_ir = _join_ir(left.join(right, on="k0", how="inner"))
    partitioning = _order_partitioning(spmd_engine, (0, 1))

    assert _make_ordered_strategy(join_ir, partitioning, partitioning) is None


def test_ordered_join_requires_flat_input_partitioning(spmd_engine):
    left = pl.LazyFrame({"k": [1], "x": [2]})
    right = pl.LazyFrame({"k": [1], "y": [3]})
    join_ir = _join_ir(left.join(right, on="k", how="inner"))
    flat = _order_partitioning(spmd_engine, (0,))
    rank_only = NormalizedPartitioning(flat.inter_rank_scheme, None)

    assert _make_ordered_strategy(join_ir, rank_only, flat) is None
    assert _make_ordered_strategy(join_ir, flat, rank_only) is None


def test_ordered_join_strategy_checks_order_key_semantics(spmd_engine):
    left = pl.LazyFrame({"k0": [1], "x": [2]})
    right = pl.LazyFrame({"k0": [1], "y": [3]})
    join_ir = _join_ir(left.join(right, on="k0", how="inner"))
    left_partitioning = _order_partitioning(spmd_engine, (0,))
    right_partitioning = _order_partitioning(spmd_engine, (0,))
    mismatched_right = _order_partitioning(
        spmd_engine, (0,), order=plc.types.Order.DESCENDING
    )

    assert (
        _make_ordered_strategy(join_ir, left_partitioning, right_partitioning)
        is not None
    )
    assert _make_ordered_strategy(join_ir, left_partitioning, mismatched_right) is None


@pytest.mark.parametrize(
    "left_aligned,right_aligned,expected",
    [
        (True, True, "ordered_aligned"),
        (True, False, "ordered_adjust_right"),
        (False, True, "ordered_adjust_left"),
        (False, False, "ordered_adjust_both"),
    ],
)
def test_ordered_join_decision(left_aligned, right_aligned, expected):
    assert (
        _ordered_join_decision(
            left_aligned=left_aligned,
            right_aligned=right_aligned,
        )
        == expected
    )


@pytest.mark.parametrize("how", ["right", "full"])
def test_ordered_join_strategy_rejects_ambiguous_output_key_metadata(spmd_engine, how):
    left = pl.LazyFrame({"k0": [1], "x": [2]})
    right = pl.LazyFrame({"k0": [1], "y": [3]})
    join_ir = _join_ir(left.join(right, on="k0", how=how, coalesce=False))
    partitioning = _order_partitioning(spmd_engine, (0,))

    assert _make_ordered_strategy(join_ir, partitioning, partitioning) is None


def assert_conditional_join(reverse, max_rows_per_partition, streaming_engine_factory):
    streaming_engine = streaming_engine_factory(
        StreamingOptions(
            max_rows_per_partition=max_rows_per_partition,
            fallback_mode="warn",
        ),
    )
    left = pl.LazyFrame({"x": range(15), "y": [1, 2, 3] * 5})
    right = pl.LazyFrame({"xx": range(9), "yy": [2, 4, 3] * 3})
    if reverse:
        left, right = right, left
    q = left.join_where(right, pl.col("y") < pl.col("yy"))
    with warns_on_spmd(
        streaming_engine,
        UserWarning,
        match="ConditionalJoin not supported for multiple partitions.",
    ):
        assert_gpu_result_equal(q, engine=streaming_engine, check_row_order=False)


@pytest.mark.engine_params(["spmd", "spmd-small"])
@pytest.mark.parametrize("reverse", [True, False])
@pytest.mark.parametrize("max_rows_per_partition", [3, 9])
def test_join_conditional(reverse, max_rows_per_partition, streaming_engine_factory):
    assert_conditional_join(reverse, max_rows_per_partition, streaming_engine_factory)


def _cartesian_query(left, right, how, maintain_order="none"):
    return (
        left.join(right, how="cross", maintain_order=maintain_order)
        if how == "cross"
        else left.join_where(right, pl.col("x") < pl.col("y"))
    )


@pytest.fixture
def cartesian_builds(monkeypatch):
    builds = []
    concatenate = cartesian_join_module.concatenate_actor

    async def record_build(context, comm, ir, *args, **kwargs):
        builds.append(tuple(ir.schema))
        return await concatenate(context, comm, ir, *args, **kwargs)

    monkeypatch.setattr(cartesian_join_module, "concatenate_actor", record_build)
    return builds


@pytest.mark.spmd
@pytest.mark.engine_params(["spmd", "spmd-small"])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("source", ["independent", "shared", "duplicated"])
@pytest.mark.parametrize("how", ["conditional", "cross"])
def test_cartesian_join_build_size(
    reverse, empty, source, how, streaming_engine_factory, cartesian_builds, monkeypatch
):
    engine = streaming_engine_factory(
        StreamingOptions(
            max_rows_per_partition=2,
            broadcast_limit=1,
            target_partition_size=1,
            dynamic_planning={"sample_byte_count": 1},
            fallback_mode="raise" if how == "cross" else "warn-lazy",
        )
    )
    # Prefer fewer build rows over fewer build bytes to limit output expansion.
    narrow = pl.LazyFrame({"x": range(8)})
    wide = pl.LazyFrame({"y": [4], "payload": ["a" * 10_000]})
    if source == "shared":
        narrow = narrow.cache()
        wide = narrow.select(
            pl.col("x").alias("y"), pl.lit("a" * 10_000).alias("payload")
        )
    elif source == "duplicated":
        narrow = pl.LazyFrame({"x": [0], "padding": ["p" * 256]}).select(
            pl.col("x").min(), pl.col("padding").min()
        )
        # Prefer the duplicated build even when the sharded side is smaller.
        wide = pl.LazyFrame({"y": [4]})
        if engine.nranks > 1:
            monkeypatch.setattr(
                cartesian_join_module,
                "sample_inputs",
                lambda *args: pytest.fail(
                    "Replicated builds must not require sampling"
                ),
            )
    if empty:
        wide = wide.filter(pl.col("y") < 0)
    left, right = (wide, narrow) if reverse else (narrow, wide)
    query = _cartesian_query(left, right, how)
    expected_warning = (
        how == "conditional"
        and not empty
        and engine.rank == 0
        and ((engine.nranks > 1 and source != "duplicated") or source == "shared")
    )
    with warns_on_spmd(
        engine,
        UserWarning,
        match="ConditionalJoin not supported for multiple partitions.",
        when=expected_warning,
    ) as caught:
        result = query.collect(engine=engine)
    copies = 1 if source == "duplicated" else engine.nranks
    expected = pl.concat([query.collect()] * copies)
    assert_frame_equal(result, expected, check_row_order=False)

    expected_build = wide
    if (source == "duplicated" and engine.nranks > 1) or (
        source == "shared" and not empty
    ):
        expected_build = narrow
    assert cartesian_builds == [tuple(expected_build.collect_schema().names())]
    assert caught is None or len(caught) == 1


@pytest.mark.spmd
@pytest.mark.parametrize(
    "how,maintain_order",
    [
        ("conditional", "none"),
        ("cross", "none"),
        ("cross", "left_right"),
        ("cross", "right_left"),
    ],
)
def test_cartesian_join_asymmetric_ranks(
    spmd_engine_factory, cartesian_builds, how, maintain_order
):
    engine = spmd_engine_factory(
        StreamingOptions(
            max_rows_per_partition=1,
            dynamic_planning={"sample_byte_count": 1 << 20},
            fallback_mode="silent",
        )
    )

    def inputs(rank):
        return (
            pl.LazyFrame({"x": [rank], "a": ["a" * (1024 if rank == 0 else 8192)]}),
            pl.LazyFrame({"y": [rank + 1], "b": ["b" * (4096 if rank == 0 else 512)]}),
        )

    result = _cartesian_query(*inputs(engine.rank), how, maintain_order).collect(
        engine=engine
    )
    result = allgather_polars_dataframe(engine=engine, local_df=result, op_id=0)
    pairs = [inputs(rank) for rank in range(engine.nranks)]
    expected = _cartesian_query(
        *(pl.concat(parts) for parts in zip(*pairs, strict=True)), how, maintain_order
    ).collect()
    assert_frame_equal(result, expected, check_row_order=maintain_order != "none")
    build_left = (
        engine.nranks == 1
        if maintain_order == "none"
        else maintain_order.startswith("right")
    )
    expected_build = ("x", "a") if build_left else ("y", "b")
    assert cartesian_builds == [expected_build]


@pytest.mark.spmd
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("exceeds_limit", [False, True])
@pytest.mark.parametrize("small_alternative", [False, True])
def test_join_conditional_build_row_limit(
    reverse, exceeds_limit, small_alternative, spmd_engine_factory, monkeypatch
):
    engine = spmd_engine_factory(
        StreamingOptions(
            max_rows_per_partition=6,
            dynamic_planning={"sample_byte_count": 1},
            fallback_mode="silent",
        )
    )
    row_count = 8 * engine.nranks
    row_limit = row_count - int(exceeds_limit)
    monkeypatch.setattr(
        "cudf_polars.streaming.actor_graph.utils.CUDF_ROW_LIMIT", row_limit
    )
    # Sampling the shorter first chunk underestimates the build's row count.
    narrow = pl.concat(
        [
            pl.LazyFrame({"x": range(2)}),
            pl.LazyFrame({"x": range(2, 8)}),
        ]
    )
    wide_rows = 1 if small_alternative else 8
    wide = pl.LazyFrame({"y": [-1] * wide_rows, "payload": ["a" * 10_000] * wide_rows})
    left, right = (wide, narrow) if reverse else (narrow, wide)
    query = left.join_where(right, pl.col("x") < pl.col("y"))
    if exceeds_limit and not small_alternative:
        match = (
            f"Cannot concatenate {row_count} rows: cuDF tables are limited to "
            f"{row_limit} rows"
        )
        with pytest.RaisesGroup(
            pytest.RaisesExc(OverflowError, match=match),
            flatten_subgroups=True,
            allow_unwrapped=True,
        ):
            query.collect(engine=engine)
    else:
        assert_gpu_result_equal(query, engine=engine)


def test_cross_join_slice_fallback(spmd_engine_factory):
    engine = spmd_engine_factory(
        StreamingOptions(max_rows_per_partition=2, fallback_mode="warn")
    )
    left = pl.LazyFrame({"x": range(8)})
    right = pl.LazyFrame({"y": range(2, 10)})
    query = left.join(right, how="cross").slice(2, 5)
    with warns_on_spmd(engine, UserWarning, match="Cross join"):
        assert_gpu_result_equal(query, engine=engine)


@pytest.mark.engine_params(["dask", "ray"])
@pytest.mark.parametrize("reverse", [True, False])
def test_join_conditional_distributed_backends(reverse, streaming_engine_factory):
    assert_conditional_join(reverse, 3, streaming_engine_factory)


# ---------------------------------------------------------------------------
# Tests migrated from tests/streaming/test_join.py
# ---------------------------------------------------------------------------


@pytest.mark.engine_params(["spmd", "spmd-small"])
@pytest.mark.parametrize("how", ["inner", "left", "right", "full", "semi", "anti"])
@pytest.mark.parametrize("reverse", [True, False])
@pytest.mark.parametrize(
    "options",
    [
        StreamingOptions(
            max_rows_per_partition=1, target_partition_size=24, broadcast_limit=24
        ),
        StreamingOptions(
            max_rows_per_partition=1, target_partition_size=24, broadcast_limit=384
        ),
        StreamingOptions(
            max_rows_per_partition=5, target_partition_size=24, broadcast_limit=24
        ),
        StreamingOptions(
            max_rows_per_partition=5, target_partition_size=24, broadcast_limit=384
        ),
        StreamingOptions(
            max_rows_per_partition=10, target_partition_size=24, broadcast_limit=24
        ),
        StreamingOptions(
            max_rows_per_partition=10, target_partition_size=24, broadcast_limit=384
        ),
        StreamingOptions(
            max_rows_per_partition=15, target_partition_size=24, broadcast_limit=24
        ),
        StreamingOptions(
            max_rows_per_partition=15, target_partition_size=24, broadcast_limit=384
        ),
    ],
)
def test_join(left, right, how, reverse, streaming_engine_factory, options):
    streaming_engine = streaming_engine_factory(options)
    if reverse:
        left, right = right, left

    q = left.join(right, on="y", how=how)

    assert_gpu_result_equal(q, engine=streaming_engine, check_row_order=False)


@pytest.mark.engine_params(["dask", "ray"])
@pytest.mark.parametrize("how", ["inner", "left", "right", "full", "semi", "anti"])
@pytest.mark.parametrize("reverse", [True, False])
def test_join_distributed_backends(left, right, how, reverse, streaming_engine_factory):
    """Exercise backend-specific execution with a representative shuffle join."""
    engine = streaming_engine_factory(
        StreamingOptions(
            max_rows_per_partition=5, target_partition_size=24, broadcast_limit=24
        )
    )
    if reverse:
        left, right = right, left
    q = left.join(right, on="y", how=how)
    assert_gpu_result_equal(q, engine=engine, check_row_order=False)


@pytest.mark.engine_params(["spmd", "spmd-small", "dask", "ray"])
@pytest.mark.parametrize("how", ["inner", "left", "right"])
def test_join_reuses_shuffles(left, right, how, streaming_engine_factory):
    """A second join on the same key must reuse the first join's shuffle."""
    engine = streaming_engine_factory(
        StreamingOptions(
            max_rows_per_partition=5, target_partition_size=24, broadcast_limit=24
        )
    )
    q = left.join(right, on="y", how=how)
    right2 = pl.LazyFrame(
        {
            "xxx": range(6),
            "yyy": [2, 4, 3] * 2,
            "zzz": [3, 4] * 3,
        }
    )
    q2 = q.join(right2, left_on="y", right_on="yyy", how=how)
    assert_gpu_result_equal(q2, engine=engine, check_row_order=False)


@pytest.mark.parametrize("zlice", [(0, 2), (2, 2), (-2, None)])
def test_join_and_slice(request, zlice, streaming_engine_factory):
    streaming_engine = streaming_engine_factory(
        StreamingOptions(
            max_rows_per_partition=3,
            target_partition_size=64,
            broadcast_limit=6400,
            fallback_mode="warn",
        ),
    )
    if streaming_engine.nranks > 1:
        # The multi-rank fallback for slice doesn't preserve row order
        # within equal-key groups, so the slice can pick different rows
        # than the CPU baseline.
        request.applymarker(
            pytest.mark.xfail(
                reason="https://github.com/NVIDIA/cudf/issues/22405",
                strict=False,
            )
        )
    left = pl.LazyFrame(
        {
            "a": [1, 2, 3, 1, None],
            "b": [1, 2, 3, 4, 5],
            "c": [2, 3, 4, 5, 6],
        }
    )
    right = pl.LazyFrame(
        {
            "a": [1, 4, 3, 7, None, None, 1],
            "c": [2, 3, 4, 5, 6, 7, 8],
            "d": [6, None, 7, 8, -1, 2, 4],
        }
    )
    q = left.join(right, on="a", how="inner").slice(*zlice)
    # Check that we get the correct row count
    # See: https://github.com/NVIDIA/cudf/issues/19153
    with warns_on_spmd(
        streaming_engine,
        UserWarning,
        match="This slice not supported for multiple partitions.",
        when=zlice in {(2, 2), (-2, None)},
    ):
        assert q.collect(engine=streaming_engine).height == q.collect().height

    # Need sort to match order after a join
    q = left.join(right, on="a", how="inner").sort(pl.col("a")).slice(*zlice)
    with warns_on_spmd(
        streaming_engine,
        UserWarning,
        match="This slice not supported for multiple partitions.",
        when=zlice == (2, 2),
    ):
        assert_gpu_result_equal(q, engine=streaming_engine)


@pytest.mark.parametrize(
    "maintain_order", ["left_right", "right_left", "left", "right"]
)
@pytest.mark.parametrize("how", ["inner", "cross"])
def test_join_maintain_order_streaming(
    left,
    right,
    maintain_order,
    how,
    streaming_engine_factory,
    cartesian_builds,
    monkeypatch,
):
    streaming_engine = streaming_engine_factory(
        StreamingOptions(
            max_rows_per_partition=3,
            target_partition_size=64,
            broadcast_limit=64,
            fallback_mode="raise" if how == "cross" else "warn",
        ),
    )
    q = left.join(
        right,
        on="y" if how == "inner" else None,
        how=how,
        maintain_order=maintain_order,
    )

    def unexpected_sampling(*args, **kwargs):
        pytest.fail("Ordered cross joins must not sample their inputs")

    monkeypatch.setattr(cartesian_join_module, "sample_inputs", unexpected_sampling)

    with warns_on_spmd(
        streaming_engine,
        UserWarning,
        match=r"Join\(maintain_order=.*\) not supported for multiple partitions\.",
        when=how == "inner",
    ):
        assert_gpu_result_equal(q, engine=streaming_engine)
    if how == "cross" and isinstance(streaming_engine, SPMDEngine):
        build = left if maintain_order.startswith("right") else right
        assert cartesian_builds == [tuple(build.collect_schema().names())]


# ---------------------------------------------------------------------------
# Tests migrated from tests/streaming/test_join.py (IR inspection)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("broadcast_limit", [1, 48, 128, 1024])
def test_broadcast_limit(
    broadcast_limit,
    streaming_engine_factory,
):
    engine = streaming_engine_factory(
        StreamingOptions(
            target_partition_size=128,
            broadcast_limit=broadcast_limit,
        )
    )
    left = pl.LazyFrame(
        {
            "x": range(15),
            "y": [1, 2, 3] * 5,
            "z": [1.0, 2.0, 3.0, 4.0, 5.0] * 3,
        }
    )
    right = pl.LazyFrame(
        {
            "xx": range(9),
            "y": [2, 4, 3] * 3,
            "zz": [1, 2, 3] * 3,
        }
    )

    q = left.join(right, on="y", how="inner")
    assert_gpu_result_equal(q, engine=engine, check_row_order=False)


@pytest.mark.parametrize("cross_side", [None, "left", "right"])
def test_shared_join_correctness(streaming_engine_factory, cross_side, monkeypatch):
    engine = streaming_engine_factory(
        StreamingOptions(
            max_rows_per_partition=3, target_partition_size=128, broadcast_limit=1
        )
    )

    left = pl.LazyFrame({"key": list(range(20)) * 5, "val_a": range(100)})
    right = pl.LazyFrame({"key": list(range(20)) * 5, "val_b": range(100)})
    joined = left.join(right, on="key")

    # Use joined result twice to trigger Cache (CSE)
    if cross_side is None:
        q = pl.concat(
            [
                joined.group_by("key").agg(pl.col("val_a").sum().alias("value")),
                joined.group_by("key").agg(pl.col("val_b").sum().alias("value")),
            ]
        )
    else:
        import cudf_polars.streaming.actor_graph.nodes as nodes

        send = nodes.send_chunk

        async def renumber(context, channel, chunk, sequence_number, **kwargs):
            await send(context, channel, chunk, sequence_number + 100, **kwargs)

        monkeypatch.setattr(nodes, "send_chunk", renumber)
        tags = pl.LazyFrame({"tag": [0]})
        cross = (
            joined.join(tags, how="cross", maintain_order="left")
            if cross_side == "left"
            else tags.join(joined, how="cross", maintain_order="right")
        )
        q = cross.join(joined, on="key", suffix="_again")

    assert_gpu_result_equal(q, engine=engine, check_row_order=False)


def test_dynamic_planning_skips_compile_time_partition_wise_join():
    lf = pl.LazyFrame({"y": [1, 2, 3]})
    q = lf.join(lf, on="y", how="inner")
    engine = pl.GPUEngine(
        raise_on_fail=True,
        executor="streaming",
        executor_options={"dynamic_planning": {}},
    )
    ir = Translator(q._ldf.visit(), engine).translate_ir()
    join_ir = next(n for n in traversal([ir]) if isinstance(n, Join))
    assert not _use_pwise_join(join_ir)


def test_join_computed_expr_right_key(streaming_engine_factory) -> None:
    """Join on a computed key expression."""
    engine = streaming_engine_factory(
        StreamingOptions(
            target_partition_size=1,
            max_rows_per_partition=4,
            broadcast_limit=1,  # Disable broadcast joins
            raise_on_fail=True,
        ),
    )
    if engine.nranks < 2:
        pytest.skip("bug only manifests on 2+ ranks")

    zip_prefixes = ["10", "20", "30", "40"]
    full_zips = ["10001", "20001", "30001", "40001"]
    reps = 4

    # Start with joins on concrete column references
    # to establish left and right partitioning metadata.
    left_a = pl.LazyFrame(
        {
            "zip_prefix": zip_prefixes * reps,
            "val_a": list(range(len(zip_prefixes) * reps)),
        }
    )
    left_b = pl.LazyFrame(
        {
            "zip_prefix": zip_prefixes * reps,
            "val_b": list(range(100, 100 + len(zip_prefixes) * reps)),
        }
    )
    left = left_a.join(left_b, on="zip_prefix", how="inner")

    right_a = pl.LazyFrame(
        {
            "full_zip": full_zips * reps,
            "val_c": list(range(200, 200 + len(full_zips) * reps)),
        }
    )
    right_b = pl.LazyFrame(
        {
            "full_zip": full_zips * reps,
            "val_d": list(range(300, 300 + len(full_zips) * reps)),
        }
    )
    right = right_a.join(right_b, on="full_zip", how="inner")

    # Now join on a computed key expression.
    # This should not silently drop rows across ranks
    q = left.join(
        right,
        left_on="zip_prefix",
        right_on=pl.col("full_zip").str.slice(0, 2),
    )
    assert_gpu_result_equal(q, engine=engine, check_row_order=False)
