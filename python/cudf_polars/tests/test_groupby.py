# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import itertools
import random
from datetime import date, timedelta
from decimal import Decimal

import pytest

import polars as pl
from polars.testing import assert_frame_equal

import pylibcudf as plc

from cudf_polars import Translator
from cudf_polars.containers import DataType
from cudf_polars.dsl.expressions.aggregation import Agg, SortedAgg
from cudf_polars.dsl.expressions.base import Col, ExecutionContext, NamedExpr
from cudf_polars.dsl.utils.aggregations import decompose_single_agg
from cudf_polars.engine.options import StreamingOptions
from cudf_polars.testing.asserts import (
    assert_gpu_result_equal,
    assert_ir_translation_raises,
)
from cudf_polars.testing.engine_utils import is_streaming_engine
from cudf_polars.utils.versions import POLARS_VERSION_LT_21, POLARS_VERSION_LT_22


@pytest.fixture
def df():
    lf = pl.LazyFrame(
        {
            "key1": [1, 1, 1, 2, 3, 1, 4, 6, 7],
            "key2": [2, 2, 2, 2, 6, 1, 4, 6, 8],
            "int": [1, 2, 3, 4, 5, 6, 7, 8, 9],
            "int32": pl.Series([1, 2, 3, 4, 5, 6, 7, 8, 9], dtype=pl.Int32()),
            "uint16_with_null": pl.Series(
                [1, None, 2, None, None, None, 4, 5, 6], dtype=pl.UInt16()
            ),
            "float": [7.0, 1, 2, 3, 4.5, 5, 6, 7, 8],
            "string": ["abc", "def", "hijk", "lmno", "had", "to", "be", "or", "not"],
            "datetime": [
                date(1970, 1, 1),
                date(1972, 1, 10),
                date(2000, 1, 1),
                date(2004, 12, 1),
                date(2004, 10, 1),
                date(1971, 2, 1),
                date(2003, 12, 1),
                date(2001, 1, 1),
                date(1999, 12, 31),
            ],
        }
    )
    return lf.with_columns(
        pl.col("float").cast(pl.Decimal(precision=9, scale=2)).alias("decimal")
    )


@pytest.fixture(
    params=[
        [pl.col("key1")],
        [pl.col("key2")],
        [pl.col("key1"), pl.lit(1)],
        [pl.col("key1") * pl.col("key2")],
        [pl.col("key1"), pl.col("key2")],
        [pl.col("key1") == pl.col("key2")],
        [pl.col("key2"), pl.col("key1") == pl.lit(1, dtype=pl.Int64)],
    ],
    ids=lambda keys: "-".join(map(str, keys)),
)
def keys(request):
    return request.param


_EXPRS: list[list[pl.Expr | str]] = [
    [],
    ["int"],
    ["float", "int"],
    [pl.col("float") + pl.col("int")],
    [pl.col("float").is_not_null()],
    [pl.col("int32").sum()],
    [pl.col("int32").mean()],
    [
        pl.col("uint16_with_null").sum(),
        pl.col("uint16_with_null").mean().alias("mean"),
    ],
    [pl.col("float").max() - pl.col("int").min() + pl.col("int").max()],
    [pl.col("float").mean(), pl.col("int").std()],
    [(pl.col("float") - pl.lit(2)).max()],
    [pl.lit(10).alias("literal_value")],
    [pl.col("float").sum().round(decimals=1)],
    [pl.col("float").round(decimals=1).sum()],
    [pl.col("float").sum().round()],
    [pl.col("float").round().sum()],
    [pl.col("int").first(), pl.col("float").last()],
    [pl.col("int").sum(), pl.col("string").str.replace("h", "foo", literal=True)],
    [pl.col("float").quantile(0.3, interpolation="nearest")],
    [pl.col("float").quantile(0.3, interpolation="higher")],
    [pl.col("float").quantile(0.3, interpolation="lower")],
    [pl.col("float").quantile(0.3, interpolation="midpoint")],
    [pl.col("float").quantile(0.3, interpolation="linear")],
    [
        pl.col("datetime").max(),
        pl.col("datetime").max().dt.is_leap_year().alias("leapyear"),
    ],
    # polars gives us precision=None, which we
    # do not support
    [pl.col("decimal").median()],
]


@pytest.fixture(
    params=_EXPRS,
    ids=lambda aggs: "-".join(map(str, aggs)),
)
def exprs(request):
    return request.param


@pytest.fixture(
    params=[False, True],
    ids=["no_maintain_order", "maintain_order"],
)
def maintain_order(request):
    return request.param


def test_groupby(engine: pl.GPUEngine, df: pl.LazyFrame, maintain_order, keys, exprs):
    q = df.group_by(*keys, maintain_order=maintain_order).agg(*exprs)

    if not maintain_order:
        sort_keys = list(q.collect_schema().keys())[: len(keys)]
        q = q.sort(*sort_keys)

    assert_gpu_result_equal(q, engine=engine, check_exact=False)


@pytest.mark.parametrize(
    "dtype",
    [pl.Int8, pl.Int32, pl.Int64, pl.UInt16, pl.Float64],
)
def test_groupby_product_all_null_1(engine: pl.GPUEngine, dtype: pl.DataType) -> None:
    lf = pl.LazyFrame(
        {
            "key": [1, 1, 2, 2, 3, 3, 3],
            "value": pl.Series([2, 3, 4, None, None, None, None], dtype=dtype),
        }
    )
    q = lf.group_by("key").agg(pl.col("value").product()).sort("key")
    assert_gpu_result_equal(q, engine=engine, check_exact=False)


def test_groupby_sorted_keys(
    engine: pl.GPUEngine,
    df: pl.LazyFrame,
    keys,
    exprs,
):
    sorted_keys = [
        key.sort(descending=descending)
        for key, descending in zip(keys, itertools.cycle([False, True]))
    ]

    q = df.group_by(*sorted_keys).agg(*exprs)

    sort_keys = list(q.collect_schema().keys())[: len(keys)]
    qsorted = q.sort(*sort_keys)
    assert_gpu_result_equal(qsorted, engine=engine, check_exact=False)


def test_groupby_len(engine: pl.GPUEngine, df, keys):
    q = df.group_by(*keys).agg(pl.len())

    assert_gpu_result_equal(q, engine=engine, check_row_order=False)


@pytest.mark.parametrize(
    "left_dtype,right_dtype",
    [
        (pl.Int32, pl.Int32),
        (pl.Float32, pl.Float32),
        (pl.Float64, pl.Float64),
        (pl.Int32, pl.Float32),
    ],
)
def test_groupby_corr(
    engine: pl.GPUEngine,
    left_dtype: pl.DataType,
    right_dtype: pl.DataType,
) -> None:
    df = pl.LazyFrame(
        {
            "key": [1, 1, 1, 1, 2, 2, 3, 4, 4],
            "left": pl.Series([1, None, 3, 4, 1, 1, 1, None, 2], dtype=left_dtype),
            "right": pl.Series([2, 4, 1, 5, 2, 2, 2, 1, None], dtype=right_dtype),
        }
    )
    q = df.group_by("key").agg(pl.corr("left", "right")).sort("key")

    assert_gpu_result_equal(q, engine=engine, check_exact=False)


def test_groupby_corr_float32_overflow(in_memory_engine: pl.GPUEngine) -> None:
    df = pl.LazyFrame(
        {
            "key": [1, 1],
            "left": pl.Series([2e38, 3e38], dtype=pl.Float32),
            "right": pl.Series([1.0, 2.0], dtype=pl.Float32),
        }
    )
    q = df.group_by("key").agg(pl.corr("left", "right"))

    assert_gpu_result_equal(q, engine=in_memory_engine, check_exact=False)


@pytest.mark.parametrize("ddof", [0, 1, 2])
@pytest.mark.parametrize(
    "left_dtype,right_dtype",
    [
        (pl.Int32, pl.Int32),
        (pl.Float32, pl.Float32),
        (pl.Float64, pl.Float64),
        (pl.Int32, pl.Float32),
    ],
)
def test_groupby_cov(
    engine: pl.GPUEngine,
    left_dtype: pl.DataType,
    right_dtype: pl.DataType,
    ddof: int,
) -> None:
    df = pl.LazyFrame(
        {
            "key": [1, 1, 1, 1, 2, 2, 3, 4, 4],
            "left": pl.Series([1, None, 3, 4, 1, 1, 1, None, 2], dtype=left_dtype),
            "right": pl.Series([2, 4, 1, 5, 2, 2, 2, 1, None], dtype=right_dtype),
        }
    )
    q = df.group_by("key").agg(pl.cov("left", "right", ddof=ddof)).sort("key")

    assert_gpu_result_equal(
        q,
        engine=engine,
        # Polars 2.0 in-memory returns 0.0 for a singleton even when ddof > 0.
        # https://github.com/pola-rs/polars/pull/29754
        polars_engine="streaming",
        check_exact=False,
    )


def test_corr_unsupported(in_memory_engine: pl.GPUEngine) -> None:
    df = pl.LazyFrame({"key": [1, 1], "left": [1.0, 2.0], "right": [2.0, 4.0]})

    assert_ir_translation_raises(
        df.group_by("key").agg(pl.corr("left", "right", method="spearman")),
        in_memory_engine,
        NotImplementedError,
    )
    assert_ir_translation_raises(
        df.select(pl.corr("left", "right")),
        in_memory_engine,
        NotImplementedError,
    )


def test_groupby_item(engine: pl.GPUEngine):
    lf = pl.LazyFrame(
        {
            "bucket": [1, 2, 3],
            "value": [10.0, None, 30.0],
        }
    )
    q = lf.group_by("bucket").agg(pl.col("value").item())

    assert_gpu_result_equal(q, engine=engine, check_row_order=False)


def test_groupby_item_empty_result(engine: pl.GPUEngine):
    lf = pl.LazyFrame(
        schema={
            "bucket": pl.Int64,
            "value": pl.Float64,
        }
    )
    q = lf.group_by("bucket").agg(pl.col("value").item(allow_empty=True))

    assert_gpu_result_equal(q, engine=engine, check_row_order=False)


def test_groupby_filtered_item_allow_empty(engine: pl.GPUEngine):
    lf = pl.LazyFrame(
        {
            "bucket": [1, 1, 2, 2, 3],
            "exchange": ["A", "B", "A", "B", "A"],
            "value": [10.0, 20.0, 30.0, 40.0, None],
        }
    )
    q = lf.group_by("bucket").agg(
        A=pl.col("value").filter(pl.col("exchange") == "A").item(allow_empty=True),
        B=pl.col("value").filter(pl.col("exchange") == "B").item(allow_empty=True),
        C=pl.col("value").filter(pl.col("exchange") == "C").item(allow_empty=True),
    )

    assert_gpu_result_equal(q, engine=engine, check_row_order=False)


def test_groupby_filtered_item_missing_cell_raise(engine):
    lf = pl.LazyFrame(
        {
            "bucket": [1],
            "exchange": ["B"],
            "value": [10.0],
        }
    )
    q = lf.group_by("bucket").agg(
        A=pl.col("value").filter(pl.col("exchange") == "A").item(),
    )

    match = "aggregation 'item' expected a single value, got none"
    if is_streaming_engine(engine):
        with pytest.RaisesGroup(
            pytest.RaisesExc(pl.exceptions.ComputeError, match=match)
        ):
            q.collect(engine=engine)
    else:
        with pytest.raises(pl.exceptions.ComputeError, match=match):
            q.collect(engine=engine)


def test_groupby_filtered_item_nested_agg_raises(engine: pl.GPUEngine):
    lf = pl.LazyFrame(
        {
            "bucket": [1, 1],
            "value": [10.0, 20.0],
        }
    )
    q = lf.group_by("bucket").agg(
        pl.col("value").filter(pl.col("value").sum() > 0).item(allow_empty=True),
    )

    assert_ir_translation_raises(q, engine, NotImplementedError)


def test_groupby_item_nested_agg_raises(engine: pl.GPUEngine):
    lf = pl.LazyFrame(
        {
            "bucket": [1, 1],
            "value": [10.0, 20.0],
        }
    )
    q = lf.group_by("bucket").agg(
        pl.col("value").sum().item(allow_empty=True),
    )

    assert_ir_translation_raises(q, engine, NotImplementedError)


def test_item_decomposition_outside_groupby_raises():
    dtype = DataType(pl.Int64())
    allow_empty = True
    named_expr = NamedExpr(
        "value",
        Agg(dtype, "item", allow_empty, ExecutionContext.FRAME, Col(dtype, "value")),
    )
    name_generator = (f"__{i}" for i in itertools.count())

    with pytest.raises(
        NotImplementedError, match="item is only supported in groupby context"
    ):
        decompose_single_agg(
            named_expr,
            name_generator,
            is_top=True,
            context=ExecutionContext.FRAME,
        )


def test_groupby_pivot_item(engine: pl.GPUEngine):
    lf = pl.LazyFrame(
        {
            "bucket": [1, 1, 2, 2, 3],
            "exchange": ["A", "B", "A", "B", "A"],
            "value": [10.0, 20.0, 30.0, 40.0, None],
        }
    )
    q = lf.pivot(
        on="exchange",
        on_columns=["A", "B", "C"],
        index="bucket",
        values="value",
    )

    assert_gpu_result_equal(q, engine=engine, check_row_order=False)


def test_groupby_filtered_item_duplicate_cells_raise(engine):
    lf = pl.LazyFrame(
        {
            "bucket": [1, 1],
            "exchange": ["A", "A"],
            "value": [10.0, 20.0],
        }
    )
    q = lf.group_by("bucket").agg(
        A=pl.col("value").filter(pl.col("exchange") == "A").item(allow_empty=True),
    )

    match = "aggregation 'item' expected no or a single value"
    if is_streaming_engine(engine):
        with pytest.RaisesGroup(
            pytest.RaisesExc(pl.exceptions.ComputeError, match=match)
        ):
            q.collect(engine=engine)
    else:
        with pytest.raises(pl.exceptions.ComputeError, match=match):
            q.collect(engine=engine)


@pytest.mark.parametrize(
    "values, expr",
    [
        ([10.0], pl.col("value").item()),
        ([], pl.col("value").item(allow_empty=True)),
    ],
)
def test_select_item(engine, values, expr):
    lf = pl.LazyFrame({"value": pl.Series(values, dtype=pl.Float64)})
    q = lf.select(expr)

    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize(
    "values, match",
    [
        ([], "aggregation 'item' expected a single value, got none"),
        ([10.0, 20.0], "aggregation 'item' expected a single value, got 2 values"),
    ],
)
def test_select_item_raises(engine, values, match):
    lf = pl.LazyFrame({"value": pl.Series(values, dtype=pl.Float64)})
    q = lf.select(pl.col("value").item())

    if is_streaming_engine(engine):
        with pytest.RaisesGroup(
            pytest.RaisesExc(pl.exceptions.ComputeError, match=match)
        ):
            q.collect(engine=engine)
    else:
        with pytest.raises(pl.exceptions.ComputeError, match=match):
            q.collect(engine=engine)


@pytest.mark.parametrize(
    "values",
    [
        [],
        [10.0, 20.0],
        [None, 10.0, 20.0],
    ],
)
def test_select_first_non_null(engine, values):
    lf = pl.LazyFrame({"value": pl.Series(values, dtype=pl.Float64)})
    q = lf.select(pl.col("value").drop_nulls().first())

    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize(
    "expr",
    [
        (pl.col("int").max() + pl.col("float").min()).max(),
        (
            pl.when((pl.col("float") - pl.col("float").mean()) > 0)
            .then(pl.col("float"))
            .otherwise(None)
            .sum()
        ),
        (pl.when(pl.col("int") > 5).then(pl.col("float")).otherwise(pl.lit(0.0))),
        (pl.when(pl.col("int").min() >= 3).then(pl.col("float"))),
    ],
)
def test_groupby_unsupported(
    engine: pl.GPUEngine, df: pl.LazyFrame, expr: pl.Expr
) -> None:
    q = df.group_by("key1").agg(expr)

    assert_ir_translation_raises(q, engine, NotImplementedError)


def test_groupby_null_keys(engine: pl.GPUEngine, maintain_order):
    df = pl.LazyFrame(
        {
            "key": pl.Series([1, float("nan"), 2, None, 2, None], dtype=pl.Float64()),
            "value": [-1, 2, 1, 2, 3, 4],
        }
    )

    q = df.group_by("key", maintain_order=maintain_order).agg(pl.col("value").min())
    if not maintain_order:
        q = q.sort("key")

    assert_gpu_result_equal(q, engine=engine)


# NB: polars >= 2.1 rewrites ``x.sort_by(y).first()/last()`` into ``min_by`` /
# ``max_by`` with a total order unless ``maintain_order=True``; the visitor cannot
# express that order, so those queries fall back to CPU. The tests below use
# ``maintain_order=True`` to keep exercising the GPU ``SortedAgg`` path.
def test_groupby_sort_by_first_last_in_memory(in_memory_engine: pl.GPUEngine) -> None:
    df = pl.LazyFrame(
        {
            "g": ["B", "A", "C", "A", "B", "C"],
            "idx": [2, 2, 2, 1, 1, 1],
            "val": [40, 20, 60, 10, 30, 50],
        }
    )

    q = df.group_by("g", maintain_order=True).agg(
        pl.col("val").sum().alias("volume"),
        pl.col("val").sort_by("idx", maintain_order=True).first().alias("open"),
        pl.col("val").sort_by("idx", maintain_order=True).last().alias("close"),
    )
    assert_gpu_result_equal(q, engine=in_memory_engine, check_row_order=True)


def test_groupby_sort_by_multiple_order_keys_in_memory(
    in_memory_engine: pl.GPUEngine,
) -> None:
    df = pl.LazyFrame(
        {
            "g": ["B", "A", "C", "A", "B", "C", "A", "B"],
            "idx": [2, 3, 2, 1, 1, 1, 2, 3],
            "seq": [1, 2, 3, 1, 3, 2, 3, 2],
            "val": [40, 30, 60, 10, 20, 50, 25, 45],
        }
    )

    q = df.group_by("g", maintain_order=True).agg(
        pl.col("val").sort_by("idx", maintain_order=True).first().alias("first_by_idx"),
        pl.col("val")
        .sort_by("seq", descending=True, maintain_order=True)
        .first()
        .alias("first_by_seq"),
    )
    assert_gpu_result_equal(q, engine=in_memory_engine, check_row_order=True)


@pytest.mark.skipif(POLARS_VERSION_LT_22, reason="Polars 2.2 exposes row_encode")
def test_groupby_sort_by_multiple_order_keys_falls_back(
    in_memory_engine: pl.GPUEngine,
) -> None:
    df = pl.LazyFrame(
        {
            "g": [1, 1, 1, 2],
            "x": [None, 4, 9, 3],
            "a": [9, None, None, 7],
            "b": [9, 8, 7, 7],
        }
    )
    q = df.group_by("g", maintain_order=True).agg(pl.col("x").sort_by("a", "b").first())

    with pytest.raises(
        pl.exceptions.ComputeError, match="NotImplementedError: row_encode"
    ):
        q.collect(engine=in_memory_engine)


def test_groupby_sort_by_first_pointwise_in_memory(
    in_memory_engine: pl.GPUEngine,
) -> None:
    df = pl.LazyFrame(
        {
            "g": ["A", "A", "A", "B", "B"],
            "idx": [2, None, 2, None, 1],
            "seq": [1, 2, 3, 1, 2],
            "val": [10, 20, 30, 40, 50],
        }
    )

    q = (
        df.group_by("g")
        .agg(
            (pl.col("val") * 2)
            .sort_by(
                pl.col("idx").fill_null(99),
                pl.col("seq"),
                descending=[False, True],
                nulls_last=[False, False],
                maintain_order=True,
            )
            .first()
            .alias("picked")
        )
        .sort("g")
    )
    assert_gpu_result_equal(q, engine=in_memory_engine)


def test_groupby_sort_by_first_stable_in_memory(
    in_memory_engine: pl.GPUEngine,
) -> None:
    df = pl.LazyFrame(
        {
            "g": ["B", "A", "A", "A", "B"],
            "idx": [1, 1, 1, 1, 1],
            "val": [50, 10, 20, 30, 60],
        }
    )

    q = df.group_by("g", maintain_order=True).agg(
        pl.col("val").sort_by("idx", maintain_order=True).first().alias("first_tie"),
        pl.col("val").sort_by("idx", maintain_order=True).last().alias("last_tie"),
    )
    assert_gpu_result_equal(q, engine=in_memory_engine)


def test_groupby_sort_by_preserves_sorted_key_order_in_memory(
    in_memory_engine: pl.GPUEngine,
) -> None:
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
    assert_gpu_result_equal(q, engine=in_memory_engine, check_row_order=True)


def test_groupby_sort_by_drop_nulls_first_raises(
    in_memory_engine: pl.GPUEngine,
) -> None:
    df = pl.LazyFrame(
        {
            "g": ["A", "A", "B"],
            "idx": [2, 1, 1],
            "val": [None, 10, 20],
        }
    )

    q = df.group_by("g").agg(
        pl.col("val").sort_by("idx", maintain_order=True).drop_nulls().first()
    )
    assert_ir_translation_raises(q, in_memory_engine, NotImplementedError)


def test_groupby_sort_by_nested_agg_order_by_raises(
    in_memory_engine: pl.GPUEngine,
) -> None:
    df = pl.LazyFrame(
        {
            "g": ["A", "A", "B"],
            "idx": [2, 1, 1],
            "val": [30, 10, 20],
        }
    )

    q = df.group_by("g").agg(
        pl.col("val")
        .sort_by(pl.col("idx") - pl.col("idx").max(), maintain_order=True)
        .first()
    )
    assert_ir_translation_raises(q, in_memory_engine, NotImplementedError)


@pytest.mark.skipif(
    POLARS_VERSION_LT_21,
    reason="Polars 2.0 does not rewrite sort_by(...).first() to min_by",
)
def test_groupby_sort_by_first_total_order_min_by_unsupported(
    in_memory_engine: pl.GPUEngine,
) -> None:
    # polars >= 2.1 lowers this to a total-order ``min_by``, which the Python
    # visitor does not expose ("total order min_by/max_by").
    # Flip this test once https://github.com/NVIDIA/cudf/issues/24842 is done.
    df = pl.LazyFrame({"g": ["A", "A", "B"], "idx": [2, 1, 1], "val": [30, 10, 20]})
    q = df.group_by("g").agg(pl.col("val").sort_by("idx").first())
    assert_ir_translation_raises(q, in_memory_engine, NotImplementedError)


def test_sorted_agg_validation() -> None:
    dtype = DataType(pl.Int64())
    value = Col(dtype, "value")
    by = Col(dtype, "by")
    options = (False, (False,), (False,))

    with pytest.raises(NotImplementedError, match="name='sum'"):
        SortedAgg(dtype, "sum", options, value, by)
    with pytest.raises(NotImplementedError, match="requires order-by expressions"):
        SortedAgg(dtype, "first", (False, (), ()), value)
    with pytest.raises(NotImplementedError, match="one null/descending option"):
        SortedAgg(dtype, "first", (False, (False, False), (False,)), value, by)

    sorted_agg = SortedAgg(dtype, "first", options, value, by)
    with pytest.raises(NotImplementedError, match="pylibcudf aggregation request"):
        _ = sorted_agg.agg_request


@pytest.mark.xfail(reason="https://github.com/pola-rs/polars/issues/17513")
def test_groupby_minmax_with_nan(engine: pl.GPUEngine):
    df = pl.LazyFrame(
        {"key": [1, 2, 2, 2], "value": [float("nan"), 1, -1, float("nan")]}
    )

    q = df.group_by("key").agg(
        pl.col("value").max().alias("max"), pl.col("value").min().alias("min")
    )

    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize("op", [pl.Expr.nan_max, pl.Expr.nan_min])
def test_groupby_nan_minmax_raises(engine: pl.GPUEngine, op):
    df = pl.LazyFrame(
        {"key": [1, 2, 2, 2], "value": [float("nan"), 1, -1, float("nan")]}
    )

    q = df.group_by("key").agg(op(pl.col("value")))

    assert_ir_translation_raises(q, engine, NotImplementedError)


@pytest.mark.parametrize(
    "key",
    [1, pl.col("key1")],
)
@pytest.mark.parametrize(
    "expr",
    [
        pl.lit(1).alias("value"),
        pl.lit([[4, 5, 6]]).alias("value"),
        pl.Series("value", [[4, 5, 6]], dtype=pl.List(pl.Int32)),
        pl.col("float") * (1 - pl.col("int")),
        [pl.lit(2).alias("value"), pl.col("float") * 2],
    ],
)
def test_groupby_literal_in_agg(engine: pl.GPUEngine, df, key, expr, request):
    # check_row_order=False doesn't work for list aggregations
    # so just sort by the group key
    q = df.group_by(key).agg(expr).sort(key, maintain_order=True)
    if isinstance(key, int):
        translator = Translator(q._ldf.visit(), pl.GPUEngine())
        translator.translate_ir()
        if any("implode" in str(e) for e in translator.errors):
            request.applymarker(
                pytest.mark.xfail(
                    reason="group_by(<literal>) wraps element-wise aggs in an "
                    "unsupported implode"
                )
            )
    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize(
    "expr",
    [pl.col("int").drop_nulls(), pl.col("int").cum_max()],
)
def test_groupby_unary_non_pointwise_raises(engine: pl.GPUEngine, df, expr):
    q = df.group_by("key1").agg(expr)
    assert_ir_translation_raises(q, engine, NotImplementedError)


@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("maintain_order", [False, True])
def test_groupby_unique(
    engine: pl.GPUEngine,
    *,
    empty: bool,
    maintain_order: bool,
) -> None:
    df = pl.LazyFrame(
        {
            "key": [2, 1, 2, 1, 2, 1, 2, 3, 3],
            "value": [5.0, None, float("nan"), 7, 5, None, float("nan"), None, None],
        }
    )
    if empty:
        df = df.clear()
    q = df.group_by("key").agg(
        pl.col("key").unique(maintain_order=maintain_order).alias("key_values"),
        pl.col("value").unique(maintain_order=maintain_order),
    )

    if maintain_order:
        assert_gpu_result_equal(q.sort("key"), engine=engine)
        return

    # The group order and the order within each unique list are unspecified.
    sort_values = pl.col("value").list.sort()
    assert_frame_equal(
        q.collect(engine=engine).with_columns(sort_values).sort("key"),
        q.collect().with_columns(sort_values).sort("key"),
    )


@pytest.mark.parametrize("empty", [False, True])
def test_groupby_unique_reductions(
    engine: pl.GPUEngine,
    empty: bool,  # noqa: FBT001
) -> None:
    df = pl.LazyFrame(
        {
            "key": [2, 1, 2, 1, 2, 1, 2, 3, 3],
            "value": [5, None, 2, 7, 5, None, 2, None, None],
        }
    )
    if empty:
        df = df.clear()
    value = pl.col("value")
    q = df.group_by("key").agg(
        value.sum().unique().alias("unique_sum"),
        value.unique().sum().alias("sum_unique"),
        value.unique(maintain_order=True).first().alias("first_unique"),
    )
    assert_gpu_result_equal(q.sort("key"), engine=engine)


@pytest.mark.parametrize("empty", [False, True])
def test_groupby_unique_literal(
    engine: pl.GPUEngine,
    empty: bool,  # noqa: FBT001
) -> None:
    df = pl.LazyFrame({"key": [2, 1, 2, 1, 2, 1, 2, 3, 3]})
    if empty:
        df = df.clear()
    series = pl.lit(pl.Series([2, 1, 2, None, None]))
    q = df.group_by("key").agg(series.unique(maintain_order=True).alias("values"))
    assert_gpu_result_equal(q.sort("key"), engine=engine)


def test_groupby_unique_pointwise_parent(engine: pl.GPUEngine) -> None:
    df = pl.LazyFrame({"key": [1, 2, 1, 2, 1], "value": [2, 1, -2, -1, 2]})
    q = df.group_by("key").agg(pl.col("value").unique(maintain_order=True).abs())
    assert_gpu_result_equal(q.sort("key"), engine=engine)


def test_groupby_unique_merges_partitions(streaming_engine_factory) -> None:
    engine = streaming_engine_factory(
        StreamingOptions(max_rows_per_partition=2, fallback_mode="raise")
    )
    df = pl.LazyFrame(
        {
            "key": [2, 1, 2, 1, 2, 1, 2, 1, 2],
            "value": [5, 4, 2, None, 5, 3, None, 4, 7],
        }
    )
    value = pl.col("value")
    q = df.group_by("key", maintain_order=True).agg(
        value.unique(maintain_order=True),
        value.unique().sum().alias("sum_unique"),
    )
    assert_gpu_result_equal(q, engine=engine)


def test_groupby_unique_deduplicates_before_merge(
    spmd_engine_factory, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = spmd_engine_factory(
        StreamingOptions(
            max_rows_per_partition=8,
            fallback_mode="raise",
            dynamic_planning={"infer_ordering": False},
        )
    )
    concatenate = plc.concatenate.concatenate
    list_sizes = []

    def record_list_sizes(objects, **kwargs):
        result = concatenate(objects, **kwargs)
        if isinstance(result, plc.Table):
            list_sizes.extend(
                column.child(1).size()
                for column in result.columns()
                if column.type().id() == plc.TypeId.LIST
            )
        return result

    monkeypatch.setattr(plc.concatenate, "concatenate", record_list_sizes)
    query = (
        pl.LazyFrame({"key": [1] * 320, "value": [4, 4, 3, 3, None, None, 2, 2] * 40})
        .group_by("key")
        .agg(pl.col("value").unique(maintain_order=True))
    )
    assert_gpu_result_equal(query, engine=engine)
    # Each partial list should contain four values rather than eight.
    assert list_sizes
    assert max(list_sizes) <= 160


@pytest.mark.parametrize(
    "value",
    [
        (pl.col("value") + pl.lit(pl.Series([1, 2]))).unique(),
        pl.col("value").unique().abs().sum(),
        pl.lit(pl.Series([2, 1, 2])).unique().sum(),
    ],
    ids=["mixed-literal-column", "nested-unique", "literal-unique-reduction"],
)
def test_groupby_unique_unsupported_raises(
    in_memory_engine: pl.GPUEngine,
    value: pl.Expr,
) -> None:
    df = pl.LazyFrame({"key": [0, 1, 0, 1], "value": [2, 5, 1, 4]})
    q = df.group_by("key").agg(value)
    assert_ir_translation_raises(q, in_memory_engine, NotImplementedError)


def test_groupby_unique_of_aggregation_nested_falls_back(
    in_memory_engine: pl.GPUEngine,
) -> None:
    # The mean of an all-null group is null, and ``is_null`` must see that value
    # and not the singleton list that holds it.
    q = (
        pl.LazyFrame(
            {"g": [1, 1, 2, 2], "x": [None, None, 1.0, 3.0]},
            schema={"g": pl.Int64, "x": pl.Float64},
        )
        .group_by("g")
        .agg(pl.col("x").mean().unique().is_null().unique().alias("out"))
        .sort("g")
    )
    assert_ir_translation_raises(q, in_memory_engine, NotImplementedError)
    assert_frame_equal(q.collect(engine=pl.GPUEngine(raise_on_fail=False)), q.collect())


@pytest.mark.filterwarnings(
    "ignore:`is_in` with a collection of the same datatype:DeprecationWarning"
)
@pytest.mark.parametrize("maintain_order", [False, True])
def test_groupby_unique_is_in_haystack_falls_back(
    in_memory_engine: pl.GPUEngine,
    *,
    maintain_order: bool,
) -> None:
    q = (
        pl.LazyFrame({"g": [1, 1, 2, 2], "x": [1, 1, 2, 2]})
        .group_by("g")
        .agg(
            pl.lit(2)
            .is_in(pl.col("x").unique(maintain_order=maintain_order))
            .alias("out")
        )
        .sort("g")
    )
    assert_ir_translation_raises(q, in_memory_engine, NotImplementedError)
    assert_frame_equal(q.collect(engine=pl.GPUEngine(raise_on_fail=False)), q.collect())


def test_groupby_agg_broadcast_raises(engine: pl.GPUEngine, df):
    q = df.group_by("key1").agg(pl.col("int") + pl.col("float").max())
    assert_ir_translation_raises(q, engine, NotImplementedError)


@pytest.mark.parametrize(
    "dtype",
    [
        pl.List(pl.Struct({"foo": pl.Int64, "bar": pl.String})),
        pl.List(pl.List(pl.Struct({"foo": pl.Int64, "bar ": pl.String}))),
        pl.List(pl.List(pl.List(pl.Struct({"foo": pl.Int64, "bar": pl.String})))),
    ],
)
def test_groupby_nested_list_struct_raises(engine: pl.GPUEngine, dtype):
    ldf = pl.LazyFrame(
        {
            "key": [1, 2, 3],
            "value": pl.Series([[], [], []], dtype=dtype),
        }
    )
    q = ldf.group_by("key").agg(pl.col("value"))
    assert_ir_translation_raises(q, engine, NotImplementedError)


@pytest.mark.parametrize("nkeys", [1, 2, 4])
def test_groupby_maintain_order_random(
    engine: pl.GPUEngine,
    nkeys: int,
    with_nulls: bool,  # noqa: FBT001
):
    nrows = 30
    key_names = [f"key{key}" for key in range(nkeys)]
    rng = random.Random(2)
    key_values = [rng.choices(range(100), k=nrows) for _ in key_names]
    value = rng.choices(range(-100, 100), k=nrows)
    df = pl.DataFrame(dict(zip(key_names, key_values, strict=True), value=value))
    if with_nulls:
        df = df.with_columns(
            *(
                pl.when(pl.col(name) == 1)
                .then(None)
                .otherwise(pl.col(name))
                .alias(name)
                for name in key_names
            )
        )
    q = df.lazy().group_by(key_names, maintain_order=True).agg(pl.col("value").sum())
    assert_gpu_result_equal(q, engine=engine)


def test_groupby_len_with_nulls(engine: pl.GPUEngine):
    df = pl.DataFrame({"a": [1, 1, 1, 2], "b": [1, None, 2, 3]})
    q = df.lazy().group_by("a").agg(pl.col("b").len())
    assert_gpu_result_equal(q, engine=engine, check_row_order=False)


@pytest.mark.parametrize("column", ["int", "string", "uint16_with_null"])
def test_groupby_nunique(engine: pl.GPUEngine, df: pl.LazyFrame, column):
    q = df.group_by("key1").agg(pl.col(column).n_unique())

    assert_gpu_result_equal(q, engine=engine, check_row_order=False)


@pytest.mark.parametrize("column", ["int", "string", "uint16_with_null"])
def test_groupby_nunique_drop_nulls(engine: pl.GPUEngine, df: pl.LazyFrame, column):
    q = df.group_by("key1").agg(pl.col(column).drop_nulls().n_unique())

    assert_gpu_result_equal(q, engine=engine, check_row_order=False)


def test_groupby_null_count(engine: pl.GPUEngine, df: pl.LazyFrame):
    q = df.group_by("key1").agg(pl.col("uint16_with_null").null_count())

    assert_gpu_result_equal(q, engine=engine, check_row_order=False)


def test_groupby_has_nulls(engine: pl.GPUEngine, df: pl.LazyFrame):
    q = df.group_by("key1").agg(pl.col("uint16_with_null").has_nulls())

    assert_gpu_result_equal(q, engine=engine, check_row_order=False)


def test_groupby_has_nulls_in_one_group(engine: pl.GPUEngine):
    df = pl.LazyFrame({"brand": ["a", "a", "b", "b"], "supplier": [1, 1, 2, None]})
    q = df.group_by("brand").agg(pl.col("supplier").has_nulls())

    assert_gpu_result_equal(q, engine=engine, check_row_order=False)


def test_groupby_has_nulls_literal(engine: pl.GPUEngine):
    df = pl.LazyFrame({"g": ["a", "a", "b"]})
    q = df.group_by("g").agg(
        pl.lit(None).has_nulls().alias("has_nulls"),
        pl.lit(1).has_nulls().alias("has_no_nulls"),
    )

    assert_gpu_result_equal(q, engine=engine, check_row_order=False)


def test_groupby_count_distinct_sql(engine: pl.GPUEngine):
    df = pl.LazyFrame({"brand": ["a", "a", "b", "b"], "supplier": [1, 1, 2, None]})
    q = df.sql(
        "SELECT brand, count(DISTINCT supplier) AS supplier_cnt FROM self GROUP BY brand"
    )

    assert_gpu_result_equal(q, engine=engine, check_row_order=False)


@pytest.mark.parametrize(
    "expr",
    [
        pl.col("int").all(),
        pl.col("int").any(),
        pl.col("int").is_duplicated(),
        pl.col("int").is_first_distinct(),
        pl.col("int").is_last_distinct(),
        pl.col("int").is_unique(),
    ],
    ids=[
        "all_horizontal",
        "any_horizontal",
        "is_duplicated",
        "is_first_distinct",
        "is_last_distinct",
        "is_unique",
    ],
)
def test_groupby_unsupported_non_pointwise_boolean_function(
    engine: pl.GPUEngine, df: pl.LazyFrame, expr
):
    q = df.group_by("key1").agg(expr)
    assert_ir_translation_raises(q, engine, NotImplementedError)


def test_groupby_mean_type_promotion(engine: pl.GPUEngine, df: pl.LazyFrame) -> None:
    df = df.with_columns(pl.col("float").cast(pl.Float32))

    q = df.group_by("key1").agg(pl.col("float").mean())

    assert_gpu_result_equal(q, engine=engine, check_row_order=False)


def test_groupby_mean_duration(engine: pl.GPUEngine, df: pl.LazyFrame, time_unit):
    q = df.group_by("key1").agg(
        pl.col("uint16_with_null").cast(pl.Duration(time_unit)).mean()
    )
    assert_gpu_result_equal(q, engine=engine, check_row_order=False)


@pytest.mark.parametrize(
    "dtype", [pl.Date(), pl.Datetime("ms"), pl.Datetime("us"), pl.Datetime("ns")]
)
def test_groupby_temporal_mean_unsupported(
    in_memory_engine: pl.GPUEngine, df: pl.LazyFrame, dtype: pl.DataType
) -> None:
    q = df.group_by("key1").agg(pl.col("datetime").cast(dtype).mean())

    assert_ir_translation_raises(q, in_memory_engine, NotImplementedError)


def test_groupby_drop_nans_aggs(engine: pl.GPUEngine) -> None:
    df = pl.LazyFrame(
        {
            "key": ["mixed"] * 16
            + ["all_nan"] * 16
            + ["all_null"] * 16
            + ["clean"] * 16,
            "value": [1.0, float("nan"), None, 3.0] * 4
            + [float("nan")] * 16
            + [None] * 16
            + [2.0, 4.0] * 8,
        }
    )

    value = pl.col("value").drop_nans()
    q = df.group_by("key").agg(
        *(
            getattr(value, agg)().alias(agg)
            for agg in ("count", "max", "mean", "min", "std", "sum", "var")
        )
    )

    assert_gpu_result_equal(q, engine=engine, check_row_order=False, check_exact=False)


def test_groupby_drop_nans_product_median_quantile(
    in_memory_engine: pl.GPUEngine,
) -> None:
    df = pl.LazyFrame(
        {
            "key": [1, 1, 1, 2, 2],
            "value": [1.0, float("nan"), None, float("nan"), None],
        }
    )
    value = pl.col("value").drop_nans()
    q = df.group_by("key").agg(
        value.product().alias("product"),
        value.median().alias("median"),
        value.quantile(0.5).alias("quantile"),
    )

    assert_gpu_result_equal(q, engine=in_memory_engine, check_row_order=False)


def test_groupby_drop_nans_include_null_count_unsupported(
    engine: pl.GPUEngine,
) -> None:
    q = (
        pl.LazyFrame({"key": [1, 1, 1], "value": [1.0, float("nan"), None]})
        .group_by("key")
        .agg(pl.col("value").drop_nans().len())
    )

    assert_ir_translation_raises(q, engine, NotImplementedError)


@pytest.mark.parametrize(
    "expr",
    [
        pl.col("value").is_null().first(),
        (pl.col("value") + 1).last(),
        pl.col("text").cast(pl.Int64, strict=True).first(),
        pl.col("text").cast(pl.Int64, strict=True).last(),
    ],
)
def test_groupby_first_last_element_wise(engine: pl.GPUEngine, expr: pl.Expr) -> None:
    q = (
        pl.LazyFrame(
            {
                "key": [1, 1, 1, 2, 2, 2, 3, 3, 3],
                "value": [None, 1, 2, 3, 4, None, 5, 6, 7],
                "text": ["1", "bad", "10", "2", "bad", None, None, "bad", "30"],
            }
        )
        .group_by("key")
        .agg(expr)
    )

    assert_gpu_result_equal(q, engine=engine, check_row_order=False)


@pytest.mark.parametrize(
    "expr",
    [
        pl.col("value").is_in(pl.col("other").slice(0, 1).implode()).first(),
        pl.lit("ab").is_in(pl.col("other").slice(0, 1).implode()).first(),
        pl.col("value").str.contains_any(pl.col("other").slice(0, 1).implode()).first(),
        pl.col("value").filter(pl.col("value") == "zz").fill_null("x").first(),
        pl.lit(pl.Series([None, "ab"])).is_null().first(),
        pl.col("value").set_sorted().first(),
        pl.col("value").set_sorted().last(),
    ],
)
def test_groupby_first_last_unsupported(
    in_memory_engine: pl.GPUEngine, expr: pl.Expr
) -> None:
    q = (
        pl.LazyFrame({"key": [1, 1], "value": ["ab", "ab"], "other": ["zz", "ab"]})
        .group_by("key")
        .agg(expr)
    )

    assert_ir_translation_raises(q, in_memory_engine, NotImplementedError)


def test_groupby_sum_all_null_group_returns_null(engine: pl.GPUEngine):
    df = pl.LazyFrame(
        {
            "key": ["a", "a", "b", "b", "c"],
            "null_groups": [None, None, None, 2, None],
        }
    )

    q = df.group_by("key").agg(out=pl.col("null_groups").sum())
    assert_gpu_result_equal(q, engine=engine, check_row_order=False)


@pytest.mark.parametrize("name", ["sum", "mean", "median", "quantile"])
def test_groupby_aggs_keep_unsupported_as_null(
    engine: pl.GPUEngine, request, df: pl.LazyFrame, name
) -> None:
    agg = getattr(pl.all(), name)
    agg_expr = agg(0.5) if name == "quantile" else agg()
    lf = df.filter(pl.col("datetime") == date(2004, 12, 1))
    q = lf.group_by("datetime").agg(agg_expr)
    if not POLARS_VERSION_LT_22:
        for selected_engine in ("in-memory", engine):
            with pytest.raises(
                pl.exceptions.InvalidOperationError,
                match=f"`{name}` operation not supported",
            ):
                q.collect(engine=selected_engine)
        return
    request.applymarker(
        pytest.mark.xfail(
            # Polars 2.0 only raises for sum; 2.1 also raises for mean and median.
            condition=name == "sum"
            or (not POLARS_VERSION_LT_21 and name in ("mean", "median")),
            reason="polars raises now",
        )
    )
    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.skipif(
    POLARS_VERSION_LT_22, reason="Unsupported aggregations fall back on Polars 2.2"
)
def test_groupby_unsupported_duration_median_falls_back(
    in_memory_engine: pl.GPUEngine,
) -> None:
    df = pl.LazyFrame({"key": [1, 1], "d": [timedelta(days=1), timedelta(days=2)]})
    q = df.group_by("key").agg(pl.col("d").median())

    with pytest.raises(
        pl.exceptions.ComputeError,
        match="Groupby aggregation 'median' does not support Duration",
    ):
        q.collect(engine=in_memory_engine)


@pytest.mark.parametrize(
    "expr",
    [
        pl.when(pl.col("int") > 5).then(pl.col("float")).otherwise(None).sum(),
        pl.when(pl.col("float").count() > 0)
        .then(pl.col("float").sum())
        .otherwise(None),
        (
            pl.when(pl.col("float").min() < pl.col("float").max())
            .then(pl.col("float").max() - pl.col("float").min())
            .otherwise(pl.lit(0.0))
        ),
        (
            pl.when(pl.col("int").count() > 0)
            .then(
                pl.col("int").cast(pl.Float64).sum()
                / pl.col("int").count().cast(pl.Float64)
            )
            .otherwise(None)
        ),
    ],
    ids=[
        "pre_pointwise_then_sum",
        "post_over_aggs",
        "post_multiple_aggs_range",
        "post_manually_compute_mean",
    ],
)
def test_groupby_ternary_supported(
    engine: pl.GPUEngine, df: pl.LazyFrame, expr: pl.Expr
) -> None:
    q = df.group_by("key1").agg(expr)
    assert_gpu_result_equal(q, engine=engine, check_row_order=False)


@pytest.mark.parametrize(
    "strategy", ["forward", "backward", "min", "max", "mean", "zero", "one"]
)
def test_groupby_fill_null_with_strategy(engine: pl.GPUEngine, strategy):
    lf = pl.LazyFrame(
        {
            "key": [1, 1, 2, 2, 2],
            "val": [None, 2, None, 4, None],
        }
    )

    q = lf.group_by("key").agg(pl.col("val").fill_null(strategy=strategy))

    assert_ir_translation_raises(q, engine, NotImplementedError)


def test_groupby_rank_raises(engine: pl.GPUEngine, df: pl.LazyFrame) -> None:
    q = df.group_by("key1").agg(pl.col("int").rank())

    assert_ir_translation_raises(q, engine, NotImplementedError)


def test_groupby_sum_decimal_null_group(engine: pl.GPUEngine) -> None:
    df = pl.LazyFrame(
        {"key1": [1, 1, 2, 3], "foo": [None, None, Decimal("1.00"), Decimal("2.00")]},
        schema={"key1": pl.Int32, "foo": pl.Decimal(9, 2)},
    )
    q = df.group_by("key1").agg(pl.col("foo").sum())
    assert_gpu_result_equal(q, engine=engine, check_row_order=False)


def test_groupby_quantile_nearest_even_length(engine: pl.GPUEngine):
    df = pl.LazyFrame(
        {
            "key": ["a", "a", "b", "b"],
            "val": [1.5, 2.5, 10.0, 20.0],
        }
    )
    q = df.group_by("key").agg(
        pl.col("val").quantile(0.5, interpolation="nearest").alias("q50"),
        (-pl.col("val")).quantile(0.5, interpolation="nearest").alias("q50_neg"),
    )
    assert_gpu_result_equal(q, engine=engine, check_row_order=False)


def test_groupby_literal_agg(engine: pl.GPUEngine):
    df = pl.LazyFrame({"c0": [True, False]})
    q = df.group_by("c0").agg(pl.lit(1).is_not_null())
    assert_gpu_result_equal(q, engine=engine, check_row_order=False)


def test_groupby_empty_keys(engine: pl.GPUEngine):
    df = pl.LazyFrame({"x": [1, 2, 3]})
    q = df.group_by([]).agg(pl.len())
    assert_gpu_result_equal(q, engine=engine)


def test_groupby_scalar_literal_expression(engine: pl.GPUEngine):
    # An expression of only literals is a scalar: one value per group.
    df = pl.LazyFrame({"g": [1, 1, 2], "j": [1, 2, 3]})
    lit = pl.lit(-1.5).abs()
    q = df.group_by("g", maintain_order=True).agg(a=lit, b=lit, c=pl.col("j").sum())
    assert_gpu_result_equal(q, engine=engine)


def test_groupby_decimal_literal_expression_with_aggregation(engine: pl.GPUEngine):
    df = pl.LazyFrame(
        {"g": [1, 1, 2], "v": pl.Series([2, 4, 10]).cast(pl.Decimal(15, 2))}
    )
    q = pl.SQLContext({"t": df}).execute(
        "SELECT g, (50 / 100.0) * max(v) AS scaled_max FROM t GROUP BY g"
    )
    assert_gpu_result_equal(q, engine=engine, check_row_order=False)
