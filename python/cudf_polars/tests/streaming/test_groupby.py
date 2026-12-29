# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for dynamic GroupBy operations using the rapidsmpf runtime."""

from __future__ import annotations

import asyncio
import contextlib
from types import SimpleNamespace
from unittest.mock import patch

import pytest

import polars as pl
from polars.testing import assert_frame_equal

import pylibcudf as plc
from cudf_streaming.channel_metadata import (
    OrderScheme,
    RowOrdering,
    RowOrderingScope,
)
from cudf_streaming.table_chunk import TableChunk
from rapidsmpf.memory.reservation_events import ReservationContext

from cudf_polars import Translator
from cudf_polars.containers import DataFrame, DataType
from cudf_polars.dsl import expr
from cudf_polars.dsl.ir import Distinct, Empty, GroupBy
from cudf_polars.engine.options import StreamingOptions
from cudf_polars.streaming.actor_graph import groupby as groupby_actor_graph
from cudf_polars.streaming.actor_graph.collectives import (
    ordering as ordering_collective,
)
from cudf_polars.streaming.actor_graph.collectives.shuffle import ShuffleManager
from cudf_polars.streaming.actor_graph.core import evaluate_logical_plan
from cudf_polars.testing.asserts import assert_gpu_result_equal
from cudf_polars.testing.engine_utils import (
    MEDIUM_MAX_ROWS_PER_PARTITION,
    warns_on_spmd,
)
from cudf_polars.utils.config import Cluster, ConfigOptions


def _groupby_frame(n_rows: int) -> pl.LazyFrame:
    rows = range(n_rows)
    return pl.LazyFrame(
        {
            "key": [i % 50 for i in rows],
            "key2": [i % 10 for i in rows],
            "value": rows,
            "value2": [float(i % 5 + 1) for i in rows],
            "x": rows,
            "xx": [i % 75 for i in rows],
            "y": [i % 3 + 1 for i in rows],
            "z": [float(i % 5 + 1) for i in rows],
        }
    )


@pytest.fixture(scope="module")
def df() -> pl.LazyFrame:
    return _groupby_frame(150)


@pytest.fixture(scope="module")
def compact_groupby_frame() -> pl.LazyFrame:
    # Keep all group keys and multiple partitions in both default SPMD modes.
    # The larger frame remains available for tests with strategy thresholds.
    return _groupby_frame(max(50, MEDIUM_MAX_ROWS_PER_PARTITION) + 1)


@pytest.fixture
def strategy_chunk(spmd_engine) -> TableChunk:
    context = spmd_engine.context
    stream = context.br().stream_pool.get_stream()
    df = DataFrame.from_polars(pl.DataFrame({"key": range(8)}), stream)
    return TableChunk.from_pylibcudf_table(
        df.table, stream, exclusive_view=True, br=context.br()
    )


def test_dynamic_groupby_strategy_avoids_row_limit_allgather(
    monkeypatch, strategy_chunk
):
    """Avoid tree allgather when partial aggregate rows exceed cuDF's row limit."""

    async def fake_allgather_reduce(
        _context,
        _comm,
        _op_id,
        *local_values,
        reservation_context,
    ):
        estimated_size = strategy_chunk.data_alloc_size() * 4
        assert local_values == (estimated_size, 8, 4, 0)
        assert isinstance(reservation_context, ReservationContext)
        return (estimated_size, 8, 4, 0)

    monkeypatch.setattr(groupby_actor_graph, "allgather_reduce", fake_allgather_reduce)
    monkeypatch.setattr(groupby_actor_graph, "MAX_ROWS_PER_PARTITION", 2)
    tracer = SimpleNamespace(decision=None)

    output_count = asyncio.run(
        groupby_actor_graph._choose_strategy(
            None,
            None,
            4,
            strategy_chunk,
            1,
            True,  # noqa: FBT003
            [0],
            1_000_000_000,
            False,  # noqa: FBT003
            False,  # noqa: FBT003
            tracer,  # ty: ignore[invalid-argument-type]
            ReservationContext(),
        )
    )

    assert output_count == 4
    assert tracer.decision == "shuffle"


def test_order_sensitive_execution_does_not_imply_output_order() -> None:
    schema = {"key": DataType(pl.Int64()), "value": DataType(pl.Int64())}
    key = expr.NamedExpr("key", expr.Col(schema["key"], "key"))
    groupby = GroupBy(
        schema,
        (key,),
        (),
        False,  # noqa: FBT003
        None,
        Empty(schema),
    )
    distinct = Distinct(
        schema,
        plc.stream_compaction.DuplicateKeepOption.KEEP_FIRST,
        None,
        None,
        False,  # noqa: FBT003
        Empty(schema),
    )

    with patch.object(groupby_actor_graph, "_has_stable_sorted_agg", return_value=True):
        assert groupby_actor_graph._maintain_order(groupby)
    assert not groupby.preserves_output_order
    assert groupby_actor_graph._maintain_order(distinct)
    assert not distinct.preserves_output_order


@pytest.mark.engine_params(["ray", "spmd"])
def test_groupby_preserves_truncated_row_order_with_maintain_order(
    streaming_engine_factory,
) -> None:
    """GroupBy preserves row order through non-strict input boundaries."""
    engine = streaming_engine_factory(
        StreamingOptions(
            target_partition_size=64,
            max_rows_per_partition=8,
            fallback_mode="raise",
            raise_on_fail=True,
        )
    )
    # Offset the timestamps to keep bucket and chunk boundaries misaligned.
    df = pl.LazyFrame(
        {
            "DateTime": [(i + 2) * 250 for i in range(40)],
            "RIC": ["a", "b"] * 20,
            "value": range(40),
        }
    )
    q = (
        df.sort("DateTime")
        .with_columns(
            pl.col("DateTime")
            .cast(pl.Datetime("ns"))
            .dt.truncate("2us")
            .cast(pl.Int64)
            .alias("ts_bucket")
        )
        .group_by("ts_bucket", "RIC", maintain_order=True)
        .agg(
            pl.col("value").sum(),
            pl.col("value").first().alias("first"),
            pl.col("value").last().alias("last"),
        )
    )
    expected = q.collect()
    config = ConfigOptions.from_polars_engine(engine)
    if config.executor.cluster == Cluster.RAY:
        result = q.collect(engine=engine)
    else:
        ir = Translator(q._ldf.visit(), engine).translate_ir()
        result, metadata_collector = evaluate_logical_plan(
            ir, config, collect_metadata=True
        )
        assert metadata_collector is not None
        assert len(metadata_collector) == 1
        metadata = metadata_collector[0]
        assert metadata.partitioning is not None
        (row_ordering,) = metadata.partitioning.row_orderings
        assert row_ordering.scope == RowOrderingScope.GLOBAL
        assert tuple(key.column_index for key in row_ordering.order_keys) == (0,)
    assert_frame_equal(result, expected)


@pytest.mark.engine_params(["ray", "spmd"])
def test_groupby_ordered_prefix_without_maintain_order(
    streaming_engine_factory,
) -> None:
    engine = streaming_engine_factory(
        StreamingOptions(
            target_partition_size=64,
            max_rows_per_partition=8,
            fallback_mode="raise",
            raise_on_fail=True,
        )
    )
    # Twelve rows per bucket exceed the eight-row partition limit.
    df = pl.LazyFrame(
        {
            "DateTime": [i * 250 for i in range(56)],
            "RIC": ["a", "b"] * 28,
            "value": range(56),
        }
    )
    q = (
        df.sort("DateTime")
        .with_columns(
            pl.col("DateTime")
            .cast(pl.Datetime("ns"))
            .dt.truncate("3us")
            .cast(pl.Int64)
            .alias("ts_bucket")
        )
        .group_by("ts_bucket", "RIC", maintain_order=False)
        .agg(
            pl.col("value").sum(),
            pl.col("value").first().alias("first"),
            pl.col("value").last().alias("last"),
        )
    )
    result = q.collect(engine=engine)
    assert result["ts_bucket"].to_list() == sorted(result["ts_bucket"].to_list())
    assert_frame_equal(
        result.sort("ts_bucket", "RIC"), q.collect().sort("ts_bucket", "RIC")
    )


def test_groupby_row_ordering_without_boundaries(spmd_engine_factory) -> None:
    engine = spmd_engine_factory(
        StreamingOptions(
            target_partition_size=64,
            max_rows_per_partition=8,
            fallback_mode="raise",
            raise_on_fail=True,
        )
    )
    q = (
        pl.LazyFrame({"key": [i // 2 for i in range(256)], "value": range(256)})
        .set_sorted("key")
        .group_by("key", maintain_order=True)
        .agg(pl.col("value").sum())
    )
    ir = Translator(q._ldf.visit(), engine).translate_ir()
    with patch.object(ordering_collective, "_metadata_has_ordering", return_value=True):
        result, metadata_collector = evaluate_logical_plan(
            ir, ConfigOptions.from_polars_engine(engine), collect_metadata=True
        )

    assert_frame_equal(result, q.collect())
    assert metadata_collector is not None
    (metadata,) = metadata_collector
    assert metadata.partitioning is not None
    assert metadata.partitioning.inter_rank is None
    (row_ordering,) = metadata.partitioning.row_orderings
    assert row_ordering.scope == RowOrderingScope.GLOBAL


def test_groupby_repeated_boundaries_avoid_raw_strictification(
    spmd_engine_factory,
) -> None:
    engine = spmd_engine_factory(
        StreamingOptions(max_rows_per_partition=2, fallback_mode="raise")
    )
    q = (
        pl.LazyFrame({"key": [1] * 32, "value": range(32)})
        .set_sorted("key")
        .group_by("key")
        .agg(pl.col("value").sum())
    )
    with patch.object(
        groupby_actor_graph,
        "_strictify_chunkwise_groupby",
        side_effect=AssertionError("repeated boundaries must not strictify raw input"),
    ):
        assert_gpu_result_equal(q, engine=engine)


@pytest.mark.engine_params(["ray"])
def test_groupby_descending_nullable_ordered_prefix(streaming_engine_factory) -> None:
    engine = streaming_engine_factory(
        StreamingOptions(
            target_partition_size=64,
            max_rows_per_partition=8,
            fallback_mode="raise",
            raise_on_fail=True,
        )
    )
    df = pl.LazyFrame(
        {
            "day": [None if i >= 240 else i // 96 for i in range(256)],
            "time": [(i // 12) % 8 for i in range(256)],
            "RIC": ["a", "b", "a", "b"] * 64,
            "value": range(256),
        }
    )
    q = (
        df.sort(["day", "time"], descending=True, nulls_last=True)
        .set_sorted(["day", "time"], descending=True, nulls_last=True)
        .group_by("day", "time", "RIC", maintain_order=False)
        .agg(pl.col("value").sum())
    )
    result = q.collect(engine=engine)
    ordered_prefix = result.select("day", "time")
    expected_prefix = pl.DataFrame(
        ordered_prefix.rows(), schema=ordered_prefix.schema, orient="row"
    ).sort(["day", "time"], descending=True, nulls_last=True)
    assert ordered_prefix.rows() == expected_prefix.rows()
    assert_frame_equal(
        result.sort(
            ["day", "time", "RIC"], descending=[True, True, False], nulls_last=True
        ),
        q.collect().sort(
            ["day", "time", "RIC"], descending=[True, True, False], nulls_last=True
        ),
    )


def test_groupby_dynamic_preserves_index_ordering(spmd_engine_factory) -> None:
    engine = spmd_engine_factory(
        StreamingOptions(
            max_rows_per_partition=2,
            fallback_mode="raise",
            raise_on_fail=True,
        )
    )
    q = (
        pl.LazyFrame({"time": range(0, 720_000, 120_000), "value": range(6)})
        .with_columns(pl.col("time").cast(pl.Datetime("ms")))
        .sort("time")
        .group_by_dynamic("time", every="2m")
        .agg(pl.col("value").sum())
    )
    ir = Translator(q._ldf.visit(), engine).translate_ir()
    result, metadata_collector = evaluate_logical_plan(
        ir, ConfigOptions.from_polars_engine(engine), collect_metadata=True
    )
    assert_frame_equal(result, q.collect())

    assert metadata_collector is not None
    assert len(metadata_collector) == 1
    metadata = metadata_collector[0]
    assert metadata.partitioning is not None
    assert isinstance(metadata.partitioning.inter_rank, OrderScheme)
    (ordering,) = metadata.partitioning.inter_rank.orderings
    assert tuple(key.column_index for key in ordering.keys) == (0,)
    assert ordering.strict_boundaries is True
    assert metadata.partitioning.row_orderings == (
        RowOrdering(ordering.keys, RowOrderingScope.GLOBAL),
    )


@pytest.mark.parametrize("keys", [("key",), ("key", "key2")])
@pytest.mark.parametrize("agg", ["sum", "mean", "len", "min", "max"])
def test_dynamic_groupby_basic(compact_groupby_frame, streaming_engine, keys, agg):
    """Test dynamic groupby with various key and agg combinations."""
    expr = getattr(pl.col("value"), agg)()
    q = compact_groupby_frame.group_by(*keys).agg(expr)
    assert_gpu_result_equal(q, engine=streaming_engine, check_row_order=False)


def test_dynamic_groupby_tree_strategy(df, streaming_engine_factory):
    """Test that small output uses tree reduction (high target_partition_size)."""
    streaming_engine = streaming_engine_factory(
        StreamingOptions(target_partition_size=100_000_000),
    )
    q = df.group_by("key2").agg(pl.col("value").sum())
    assert_gpu_result_equal(q, engine=streaming_engine, check_row_order=False)


def test_dynamic_groupby_shuffle_strategy(streaming_engine_factory):
    """Test that large output uses shuffle (low target_partition_size)."""
    streaming_engine = streaming_engine_factory(
        StreamingOptions(target_partition_size=1000),
    )
    df = pl.LazyFrame({"key": range(1000), "value": range(1000)})
    q = df.group_by("key").agg(pl.col("value").sum())
    assert_gpu_result_equal(q, engine=streaming_engine, check_row_order=False)


@pytest.mark.parametrize("group_keys", [("key", "subkey"), ("key",)])
def test_dynamic_groupby_after_sort_on_group_keys(spmd_engine_factory, group_keys):
    """Group sorted data by the full sort key set or a sorted-key prefix."""
    streaming_engine = spmd_engine_factory(
        StreamingOptions(target_partition_size=32, max_rows_per_partition=4),
    )
    df = pl.LazyFrame(
        {
            "key": [0] * 16 + [1] * 16 + [2] * 16 + [3] * 16,
            "subkey": ([0] * 8 + [1] * 8) * 4,
            "value": range(64),
        }
    )
    q = (
        df.sort("key", "subkey")
        .group_by(*group_keys, maintain_order=True)
        .agg(pl.col("value").sum())
    )
    assert_gpu_result_equal(q, engine=streaming_engine)


def test_dynamic_groupby_single_group(streaming_engine):
    """Test dynamic groupby where all rows have the same key."""
    df = pl.LazyFrame({"key": [1] * 100, "value": range(100)})
    q = df.group_by("key").agg(pl.col("value").sum())
    assert_gpu_result_equal(q, engine=streaming_engine, check_row_order=False)


def test_dynamic_groupby_multiple_aggs(df, streaming_engine):
    """Test dynamic groupby with multiple aggregations."""
    q = df.group_by("key").agg(
        pl.col("value").sum().alias("value_sum"),
        pl.col("value").mean().alias("value_mean"),
        pl.col("value2").min().alias("value2_min"),
    )
    assert_gpu_result_equal(q, engine=streaming_engine, check_row_order=False)


def test_dynamic_groupby_maintain_order(df, streaming_engine):
    """Test dynamic groupby with maintain_order=True."""
    q = df.group_by("key", maintain_order=True).agg(pl.col("value").sum())
    assert_gpu_result_equal(q, engine=streaming_engine, check_row_order=False)


def test_dynamic_groupby_single_row(streaming_engine):
    """Test dynamic groupby on single-row DataFrame."""
    df = pl.LazyFrame({"key": [1], "value": [42]})
    q = df.group_by("key").agg(pl.col("value").sum())
    assert_gpu_result_equal(q, engine=streaming_engine, check_row_order=False)


# ---------------------------------------------------------------------------
# Tests migrated from tests/streaming/test_groupby.py
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("op", ["sum", "mean", "len"])
@pytest.mark.parametrize("keys", [("y",), ("y", "z")])
def test_groupby(compact_groupby_frame, streaming_engine, op, keys):
    q = getattr(compact_groupby_frame.group_by(*keys), op)()
    assert_gpu_result_equal(q, engine=streaming_engine, check_row_order=False)


@pytest.mark.parametrize("op", ["sum", "mean", "len"])
@pytest.mark.parametrize("keys", [("y",), ("y", "z")])
def test_groupby_single_partitions(df, streaming_engine_factory, op, keys):
    streaming_engine = streaming_engine_factory(
        StreamingOptions(max_rows_per_partition=int(1e9)),
    )
    q = getattr(df.group_by(*keys), op)()
    assert_gpu_result_equal(q, engine=streaming_engine, check_row_order=False)


@pytest.mark.parametrize(
    "op", ["sum", "mean", "len", "count", "min", "max", "n_unique", "std", "var"]
)
@pytest.mark.parametrize("keys", [("y",), ("y", "z")])
def test_groupby_agg(compact_groupby_frame, streaming_engine, op, keys):
    agg = getattr(pl.col("x"), op)()
    q = compact_groupby_frame.group_by(*keys).agg(agg)
    assert_gpu_result_equal(
        q,
        engine=streaming_engine,
        check_row_order=False,
        check_exact=op not in {"std", "var"},
        rtol=1e-10,
    )


def test_groupby_order_sensitive_aggs(streaming_engine_factory):
    streaming_engine = streaming_engine_factory(
        StreamingOptions(max_rows_per_partition=2, fallback_mode="raise"),
    )
    df = pl.LazyFrame(
        {
            "key": ["a", "b", "a", "b", "a", "b"],
            "value": [None, 10, 20, None, 30, 40],
        }
    )
    q = df.group_by("key").agg(
        pl.col("value").first(),
        pl.col("value").last().alias("last"),
        pl.col("value").first(ignore_nulls=True).alias("first_non_null"),
    )
    assert_gpu_result_equal(q, engine=streaming_engine, check_row_order=False)


def test_groupby_order_sensitive_agg_with_preshuffle_fallback(
    streaming_engine_factory,
):
    streaming_engine = streaming_engine_factory(
        StreamingOptions(max_rows_per_partition=2, fallback_mode="raise"),
    )
    df = pl.LazyFrame(
        {
            "key": ["a", "b", "a", "b"],
            "value": [1, 2, 3, 4],
        }
    )
    q = df.group_by("key").agg(
        pl.col("value").n_unique(),
        pl.col("value").first().alias("first"),
        pl.col("value").last().alias("last"),
    )
    with pytest.raises(NotImplementedError, match="preserve input order"):
        q.collect(engine=streaming_engine)


def test_groupby_sort_by_first_last(streaming_engine_factory):
    streaming_engine = streaming_engine_factory(
        StreamingOptions(max_rows_per_partition=2, fallback_mode="raise"),
    )
    df = pl.LazyFrame(
        {
            "g": ["B", "A", "C", "A", "B", "C", "A", "B"],
            "idx": [2, 3, 2, 1, 1, 1, 2, 3],
            "val": [40, 30, 60, 10, 30, 50, 20, 50],
        }
    )

    q = df.group_by("g").agg(
        pl.col("val").sum().alias("volume"),
        pl.col("val").sort_by("idx", maintain_order=True).first().alias("open"),
        pl.col("val").sort_by("idx", maintain_order=True).last().alias("close"),
    )
    assert_gpu_result_equal(q, engine=streaming_engine, check_row_order=False)


def test_groupby_sort_by_first_last_stable_ties(streaming_engine_factory):
    streaming_engine = streaming_engine_factory(
        StreamingOptions(max_rows_per_partition=2, fallback_mode="raise"),
    )
    df = pl.LazyFrame(
        {
            "g": ["A", "B", "A", "B", "A", "B"],
            "idx": [1, 1, 1, 1, 1, 1],
            "val": [10, 40, 20, 50, 30, 60],
        }
    )

    q = df.group_by("g").agg(
        pl.col("val").sort_by("idx", maintain_order=True).first().alias("first_tie"),
        pl.col("val").sort_by("idx", maintain_order=True).last().alias("last_tie"),
    )
    assert_gpu_result_equal(q, engine=streaming_engine, check_row_order=False)


def test_groupby_sort_by_stable_ties_with_preshuffle_fallback(
    streaming_engine_factory,
):
    streaming_engine = streaming_engine_factory(
        StreamingOptions(max_rows_per_partition=2, fallback_mode="raise"),
    )
    df = pl.LazyFrame(
        {
            "g": ["A", "B", "A", "B", "A", "B", "A", "B"],
            "idx": [1, 1, 1, 1, 1, 1, 1, 1],
            "val": [10, 100, 20, 200, 30, 300, 40, 400],
            "u": [1, 1, 2, 2, 3, 3, 4, 4],
        }
    )

    q = df.group_by("g").agg(
        pl.col("u").n_unique().alias("nu"),
        pl.col("val").sort_by("idx", maintain_order=True).first().alias("first_tie"),
        pl.col("val").sort_by("idx", maintain_order=True).last().alias("last_tie"),
    )
    with pytest.raises(NotImplementedError, match="preserve input order"):
        q.collect(engine=streaming_engine)


def test_groupby_first_non_null_sorted_keys(spmd_engine_factory):
    streaming_engine = spmd_engine_factory(
        StreamingOptions(
            max_rows_per_partition=4,
            target_partition_size=10,
            fallback_mode="raise",
        ),
    )
    n = 10
    values = []
    for group in range(1, 6):
        values.extend([None] * (group - 1))
        values.extend(range(group, n - group + 2))
        values.extend([None] * (group - 1))
    df = pl.LazyFrame(
        {
            "idx": pl.Series(
                [1] * n + [2] * n + [3] * n + [4] * n + [5] * n,
                dtype=pl.Int32,
            ),
            "a": pl.Series(values, dtype=pl.Int32),
        }
    ).set_sorted("idx")
    q = df.group_by("idx", maintain_order=True).agg(
        pl.col("a").first(ignore_nulls=True)
    )

    assert_gpu_result_equal(q, engine=streaming_engine)


def test_groupby_sort_by_preserves_sorted_key_order(streaming_engine_factory):
    streaming_engine = streaming_engine_factory(
        StreamingOptions(max_rows_per_partition=2, fallback_mode="raise"),
    )
    df = pl.LazyFrame(
        {
            "g": ["A", "A", "B", "B", "C", "C"],
            "idx": [1, 2, 1, 2, 1, 2],
            "val": [10, 20, 30, 40, 50, 60],
        }
    )

    q = (
        df.sort("g", descending=True)
        .group_by("g", maintain_order=True)
        .agg(
            pl.col("val").sort_by("idx", maintain_order=True).first().alias("open"),
            pl.col("val").sort_by("idx", maintain_order=True).last().alias("close"),
        )
    )
    assert_gpu_result_equal(q, engine=streaming_engine, check_row_order=True)


@pytest.mark.parametrize("ddof", [0, 2, 50])
@pytest.mark.parametrize("agg", ["std", "var"])
def test_groupby_std_var_ddof(df, engine, agg, ddof):
    q = df.group_by("y").agg(getattr(pl.col("x"), agg)(ddof=ddof))
    assert_gpu_result_equal(
        q, engine=engine, check_row_order=False, check_exact=False, rtol=1e-10
    )


@pytest.mark.parametrize("fallback_mode", ["silent", "raise", "warn", "foo"])
def test_groupby_fallback(df, fallback_mode, spmd_engine_factory):
    streaming_engine = spmd_engine_factory(
        StreamingOptions(fallback_mode=fallback_mode),
    )
    match = "Failed to decompose groupby aggs"

    q = df.group_by("y").median()

    if fallback_mode == "silent":
        ctx = contextlib.nullcontext()
    elif fallback_mode == "raise":
        ctx = pytest.raises(
            NotImplementedError,
            match=match,
        )
    elif fallback_mode == "foo":
        ctx = pytest.raises(
            pl.exceptions.ComputeError,
            match="'foo' is not a valid StreamingFallbackMode",
        )
    else:
        ctx = pytest.warns(UserWarning, match=match)
    with ctx:
        assert_gpu_result_equal(q, engine=streaming_engine, check_row_order=False)


def test_groupby_non_pointwise_fill_strategy_key(streaming_engine_factory):
    streaming_engine = streaming_engine_factory(
        StreamingOptions(max_rows_per_partition=2, fallback_mode="warn"),
    )
    df = pl.LazyFrame({"a": [1, None, None, 4, None, 2], "b": [10, 20, 30, 40, 50, 60]})
    q = df.group_by(pl.col("a").forward_fill().alias("k")).agg(pl.col("b").sum())
    with warns_on_spmd(
        streaming_engine,
        UserWarning,
        match="group_by does not support multiple partitions for non-pointwise keys.",
    ):
        assert_gpu_result_equal(q, engine=streaming_engine, check_row_order=False)


def test_groupby_agg_literal(df, streaming_engine):
    q = df.group_by("y").agg(1)
    assert_gpu_result_equal(q, engine=streaming_engine, check_row_order=False)


@pytest.mark.parametrize(
    "op",
    [
        pl.max("x") - pl.min("x"),
        pl.mean("x") * pl.sum("x"),
        pl.max("x") + pl.max("z"),
        pl.max("x") + 1,
    ],
)
def test_groupby_agg_binop(df: pl.LazyFrame, streaming_engine, op: pl.Expr) -> None:
    q = df.group_by("y").agg(op)
    assert_gpu_result_equal(q, engine=streaming_engine, check_row_order=False)


@pytest.mark.parametrize(
    "op, column_name",
    [
        (pl.max("x") - pl.min("x"), "x__max_min"),
        (pl.mean("x"), "x__mean_sum"),
    ],
)
def test_groupby_agg_duplicate(streaming_engine, op: pl.Expr, column_name: str) -> None:
    # Ensure that the column names we create internally don't collide with
    # the user's column names.
    df = pl.LazyFrame(
        {
            "x": [0, 1, 2, 3] * 2,
            column_name: [4, 5, 6, 7] * 2,
            "y": [1, 2, 1, 2] * 2,
        }
    )
    q = df.group_by("y").agg(op, pl.min(column_name))
    assert_gpu_result_equal(q, engine=streaming_engine, check_row_order=False)


def test_groupby_agg_empty(df: pl.LazyFrame, streaming_engine) -> None:
    q = df.group_by("y").agg()
    assert_gpu_result_equal(q, engine=streaming_engine, check_row_order=False)


@pytest.mark.filterwarnings("ignore:This slice not supported for multiple partitions.")
@pytest.mark.parametrize("zlice", [(0, 2), (2, 2), (-2, None)])
def test_groupby_then_slice(streaming_engine, zlice: tuple[int, int]) -> None:
    df = pl.LazyFrame(
        {
            "x": [0, 1, 2, 3] * 2,
            "y": [1, 2, 1, 2] * 2,
        }
    )
    q = df.group_by("y", maintain_order=True).max().slice(*zlice)
    assert_gpu_result_equal(q, engine=streaming_engine)


def test_groupby_on_equality(streaming_engine) -> None:
    # See: https://github.com/NVIDIA/cudf/issues/19152
    df = pl.LazyFrame(
        {
            "key1": [1, 1, 1, 2, 3, 1, 4, 6, 7],
            "key2": [2, 2, 2, 2, 6, 1, 4, 6, 8],
            "int32": pl.Series([1, 2, 3, 4, 5, 6, 7, 8, 9], dtype=pl.Int32()),
        }
    )
    q = df.group_by(pl.col("key1") == pl.col("key2")).agg(pl.col("int32").sum())
    assert_gpu_result_equal(q, engine=streaming_engine, check_row_order=False)


@pytest.mark.parametrize(
    "values",
    [
        [1, None, 2, None],
        [1, None, None, None],
    ],
)
def test_mean_partitioned(values: list[int | None], streaming_engine_factory) -> None:
    streaming_engine = streaming_engine_factory(
        StreamingOptions(max_rows_per_partition=2),
    )
    df = pl.LazyFrame(
        {
            "key1": [1, 1, 2, 2],
            "uint16_with_null": pl.Series(values, dtype=pl.UInt16()),
        }
    )
    q = df.group_by("key1").agg(pl.col("uint16_with_null").mean())
    assert_gpu_result_equal(q, engine=streaming_engine, check_row_order=False)


def test_groupby_literal_key(df, streaming_engine):
    q = (
        df.group_by(
            pl.lit(True).alias("key"),  # noqa: FBT003
            maintain_order=False,
        )
        .agg(pl.col("x").sum())
        .drop("key")
    )
    assert_gpu_result_equal(q, engine=streaming_engine)


# ---------------------------------------------------------------------------
# Tests migrated from tests/streaming/test_groupby.py
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("op", ["sum", "mean", "len", "count"])
@pytest.mark.parametrize("keys", [("y",), ("y", "z")])
def test_groupby_agg_config_options(df, op, keys, streaming_engine_factory):
    streaming_engine = streaming_engine_factory(
        StreamingOptions(max_rows_per_partition=4),
    )
    agg = getattr(pl.col("x"), op)()
    if op in ("sum", "mean"):
        agg = agg.round(2)  # Unary test coverage
    q = df.group_by(*keys).agg(agg)
    assert_gpu_result_equal(q, engine=streaming_engine, check_row_order=False)


def test_groupby_count_type_mismatch(df, streaming_engine_factory):
    streaming_engine = streaming_engine_factory(
        StreamingOptions(target_partition_size=1),
    )
    q = df.group_by("key", maintain_order=True).agg(pl.col("value").count())
    assert_gpu_result_equal(q, engine=streaming_engine, check_row_order=False)


@pytest.mark.skip_on_streaming_engine(
    "patch.object on ShuffleManager.Inserter doesn't reach worker processes",
    engine=("dask", "ray"),
)
def test_shuffle_reduce_insert_finished_called_on_oom(streaming_engine_factory):
    streaming_engine = streaming_engine_factory(
        StreamingOptions(target_partition_size=10, max_rows_per_partition=5),
    )
    # Tests that an exception raised inside insert_hash() must not leave the
    # C++ ShufflerAsync without insert_finished() being called.

    def foo(*args, **kwargs):
        raise MemoryError("OOM in insert_hash()")

    df = pl.LazyFrame({"a": range(10), "b": range(10)})
    with (
        patch.object(ShuffleManager.Inserter, "insert_hash", foo),
        pytest.raises(MemoryError) as exc_info,
    ):
        df.group_by("a").agg(pl.col("b").sum()).collect(engine=streaming_engine)
    assert "OOM in insert_hash" in str(exc_info.value)
