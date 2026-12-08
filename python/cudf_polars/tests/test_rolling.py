# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from datetime import datetime

import pytest

import polars as pl

from cudf_polars.testing.asserts import (
    assert_gpu_result_equal,
    assert_ir_translation_raises,
)
from cudf_polars.testing.engine_utils import is_streaming_engine
from cudf_polars.utils.versions import POLARS_VERSION_LT_21


@pytest.fixture(params=[False, True], ids=["nosort", "sort"])
def presort(request):
    return request.param


@pytest.fixture
def df(presort):
    dates = pl.Series(
        [
            datetime.strptime("2020-01-01 13:45:48", "%Y-%m-%d %H:%M:%S"),
            datetime.strptime("2020-01-01 16:42:13", "%Y-%m-%d %H:%M:%S"),
            datetime.strptime("2020-01-01 16:45:09", "%Y-%m-%d %H:%M:%S"),
            datetime.strptime("2020-01-02 18:12:48", "%Y-%m-%d %H:%M:%S"),
            datetime.strptime("2020-01-03 19:45:32", "%Y-%m-%d %H:%M:%S"),
            datetime.strptime("2020-01-08 23:16:43", "%Y-%m-%d %H:%M:%S"),
            datetime.strptime("2020-01-10 23:16:43", "%Y-%m-%d %H:%M:%S"),
        ],
        dtype=pl.Datetime(time_unit="us"),
    )
    df = pl.LazyFrame(
        {
            "dt": dates,
            "values": [3, 7, 5, 9, 2, 1, 72],
            "floats": pl.Series(
                [float("nan"), 7, 5, 2, -10, 1, float("inf")], dtype=pl.Float64()
            ),
        }
    )
    if presort:
        return df.with_columns(pl.col("dt").set_sorted())
    return df


@pytest.mark.parametrize("closed", ["left", "right", "both", "none"])
@pytest.mark.parametrize("period", ["1w4d", "48h", "180s"])
def test_datetime_rolling(engine: pl.GPUEngine, df, closed, period):
    q = df.rolling("dt", period=period, closed=closed).agg(
        sum_a=pl.sum("values"),
        min_a=pl.min("values"),
        max_a=pl.max("values"),
        count=pl.len(),
    )

    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize("dtype", [pl.Int32, pl.UInt32, pl.Int64, pl.UInt64])
def test_rolling_integral_orderby(engine: pl.GPUEngine, dtype):
    df = pl.LazyFrame(
        {
            "orderby": pl.Series([1, 4, 8, 10, 12, 13, 14, 22], dtype=dtype),
            "values": [1, 2, 3, 4, 5, 6, 7, 8],
        }
    )
    q = df.rolling("orderby", period="4i", closed="both").agg(pl.col("values").sum())

    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.skipif(
    POLARS_VERSION_LT_21,
    reason="Polars 2.0 range rolling min/max can propagate NaN",
)
@pytest.mark.parametrize("dtype", [pl.Float32, pl.Float64])
def test_rolling_min_max_nan(engine: pl.GPUEngine, dtype):
    # Rolling min/max skip NaN in a window that holds other values
    nan = float("nan")
    df = pl.LazyFrame(
        {
            "orderby": [1, 2, 3, 4, 5, 6, 7],
            "values": pl.Series([1.0, nan, 3.0, nan, 2.0, None, -1.0], dtype=dtype),
        }
    )
    q = df.rolling("orderby", period="2i").agg(
        pl.col("values").min().alias("min"),
        pl.col("values").sum().alias("sum"),
        pl.col("values").max().alias("max"),
    )

    assert_gpu_result_equal(q, engine=engine)


def test_rolling_collect_list_raises(in_memory_engine):
    df = pl.LazyFrame(
        {
            "orderby": [1, 4, 8, 10, 12, 13, 14, 22],
            "values": [1, 2, 3, 4, 5, 6, 7, 8],
        }
    )
    assert_ir_translation_raises(
        df.rolling("orderby", period="4i").agg(pl.col("values")),
        in_memory_engine,
        NotImplementedError,
    )


@pytest.mark.parametrize("with_slice", [False, True])
def test_rolling_empty_aggs(engine: pl.GPUEngine, with_slice):
    df = pl.LazyFrame(
        {
            "orderby": [1, 4, 8, 10, 12, 13, 14, 22],
            "values": [1, 2, 3, 4, 5, 6, 7, 8],
        }
    )
    q = df.rolling("orderby", period="2i", closed="none").agg()
    if with_slice:
        q = q.slice(2)

    assert_gpu_result_equal(q, engine=engine)


def test_calendrical_period_unsupported(in_memory_engine, df):
    q = df.rolling("dt", period="1mo", closed="right").agg(sum=pl.sum("values"))

    assert_ir_translation_raises(q, in_memory_engine, NotImplementedError)


def test_unsorted_raises(engine: pl.GPUEngine):
    df = pl.LazyFrame({"orderby": [1, 2, 4, 2], "values": [1, 2, 3, 4]})
    q = df.rolling("orderby", period="2i").agg(sum=pl.sum("values"))
    with pytest.raises(pl.exceptions.InvalidOperationError):
        q.collect(engine="in-memory")
    if is_streaming_engine(engine):
        with pytest.RaisesGroup(
            pytest.RaisesExc(
                RuntimeError, match=r".*rolling is not sorted, please sort first"
            )
        ):
            q.collect(engine=engine)
    else:
        with pytest.raises(
            RuntimeError, match=r".*rolling is not sorted, please sort first"
        ):
            q.collect(engine=engine)


def test_grouped_rolling(engine: pl.GPUEngine):
    df = pl.LazyFrame(
        {
            "keys": [1, None, 2, 1, 2, None],
            "orderby": [10, 2, -11, 11, -5, 3],
            "values": [1, 2, 3, 4, 5, 6],
        }
    )
    q = df.rolling("orderby", period="5i", group_by="keys").agg(pl.col("values").sum())

    assert_gpu_result_equal(q, engine=engine)


def test_grouped_rolling_unsorted_raises(engine: pl.GPUEngine):
    df = pl.LazyFrame(
        {
            "keys": [1, None, 2, 1, 2, None],
            "orderby": [10, 2, -11, 11, -5, -2],
            "values": [1, 2, 3, 4, 5, 6],
        }
    )
    q = df.rolling("orderby", period="5i", group_by="keys").agg(pl.col("values").sum())

    with pytest.raises(pl.exceptions.ComputeError):
        q.collect(engine="in-memory")
    if is_streaming_engine(engine):
        with pytest.RaisesGroup(
            pytest.RaisesExc(
                RuntimeError, match="Input for grouped rolling is not sorted"
            )
        ):
            q.collect(engine=engine)
    else:
        with pytest.raises(
            RuntimeError, match="Input for grouped rolling is not sorted"
        ):
            q.collect(engine=engine)


def test_orderby_nulls_raises_computeerror(engine: pl.GPUEngine):
    df = pl.LazyFrame({"orderby": [1, 2, 4, None], "values": [1, 2, 3, 4]})
    q = df.rolling("orderby", period="2i").agg(sum=pl.sum("values"))
    with pytest.raises(pl.exceptions.InvalidOperationError):
        q.collect(engine="in-memory")
    if is_streaming_engine(engine):
        with pytest.RaisesGroup(
            pytest.RaisesExc(
                RuntimeError,
                match=r"Index column.*in rolling may not contain nulls",
            )
        ):
            q.collect(engine=engine)
    else:
        with pytest.raises(
            RuntimeError, match=r"Index column.*in rolling may not contain nulls"
        ):
            q.collect(engine=engine)


def test_unsupported_agg(in_memory_engine):
    q = (
        pl.LazyFrame(
            {
                "orderby": [1, 2, 3, 4, 10],
                "values": [6, 7, 8, 9, 10],
            }
        )
        .rolling("orderby", period="3i", closed="left")
        .agg(pl.col("values").n_unique())
    )
    assert_ir_translation_raises(q, in_memory_engine, NotImplementedError)


@pytest.mark.parametrize(
    "expr",
    [
        pl.col("values").sum() + pl.lit(pl.Series([7])),
        pl.lit(pl.Series([1, 2])).sum(),
        pl.col("values").sum().is_in(pl.Series([1, 7])),
        (pl.col("values") + pl.lit(pl.Series([1, 2, 3, 4, 5]))).sum(),
        pl.lit(pl.Series([5])).max(),
        pl.when(pl.col("values") > 7)
        .then(pl.lit(pl.Series([7])))
        .otherwise(pl.col("values"))
        .sum(),
        pl.when(pl.col("values") > 7)
        .then(pl.col("values"))
        .otherwise(pl.lit(pl.Series([7])) + 1)
        .max(),
    ],
    ids=[
        "sum_plus_series",
        "sum_of_series",
        "sum_is_in_series",
        "sum_of_column_plus_longer_series-cpu_shape_error",
        "max_of_series",
        "sum_of_series_then_branch-cpu_shape_error",
        "max_of_series_otherwise_branch-cpu_shape_error",
    ],
)
def test_rolling_series_literal_raises(
    in_memory_engine: pl.GPUEngine, expr: pl.Expr
) -> None:
    df = pl.LazyFrame({"orderby": [1, 2, 3, 4, 10], "values": [6, 7, 8, 9, 10]})
    q = df.rolling("orderby", period="3i").agg(expr)
    assert_ir_translation_raises(q, in_memory_engine, NotImplementedError)


@pytest.mark.parametrize(
    "expr",
    [
        pl.col("values").sum() + pl.lit(pl.Series([7])),
        pl.when(pl.col("values") > 1)
        .then(pl.lit(pl.Series([7])))
        .otherwise(pl.col("values"))
        .sum(),
    ],
    ids=["sum_plus_series", "sum_of_series_then_branch-cpu_shape_error"],
)
def test_rolling_expr_series_literal_raises(
    in_memory_engine: pl.GPUEngine, expr: pl.Expr
) -> None:
    df = pl.LazyFrame({"orderby": [1, 2, 3], "values": [1, 2, 3]})
    q = df.select(expr.rolling("orderby", period="2i"))
    assert_ir_translation_raises(q, in_memory_engine, NotImplementedError)


def test_rolling_agg_series_literal_in_sum(engine: pl.GPUEngine) -> None:
    df = pl.LazyFrame({"orderby": [1, 2, 3], "values": [1, None, 3]})
    expr = (pl.col("values") + pl.lit(pl.Series([7]))).sum()
    q = df.rolling("orderby", period="2i").agg(expr)
    assert_gpu_result_equal(q, engine=engine)


def test_rolling_expr_series_literal_in_sum(engine: pl.GPUEngine) -> None:
    df = pl.LazyFrame({"orderby": [1, 2, 3], "values": [1, None, 3]})
    expr = (pl.col("values") + pl.lit(pl.Series([7]))).sum()
    q = df.select(expr.rolling("orderby", period="2i"))
    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize(
    "expr",
    [
        (pl.col("values") + pl.lit(pl.Series([7]))).sum() + pl.col("values").max(),
        (pl.col("values") + pl.lit(pl.Series([7]))).count(),
        pl.col("values").fill_null(pl.lit(pl.Series([7]))).sum(),
    ],
)
def test_rolling_series_literal_in_aggregation(
    engine: pl.GPUEngine, expr: pl.Expr
) -> None:
    df = pl.LazyFrame({"orderby": [1, 2, 3], "values": [1, None, 3]})
    q = df.rolling("orderby", period="2i").agg(expr)
    assert_gpu_result_equal(q, engine=engine)


def test_rolling_aggregation_is_in_list(engine: pl.GPUEngine) -> None:
    df = pl.LazyFrame({"orderby": [1, 2, 3, 4, 10], "values": [6, 7, 8, 9, 10]})
    q = df.rolling("orderby", period="3i").agg(pl.col("values").sum().is_in([13, 24]))
    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize(
    "value",
    [[7, 8], pl.Series("s", [7, 8]), pl.Series("s", [], dtype=pl.Int64)],
    ids=["list", "series", "empty_series"],
)
def test_rolling_bare_list_or_series_literal(
    engine: pl.GPUEngine, value: list[int] | pl.Series
) -> None:
    df = pl.LazyFrame({"orderby": [1, 2, 3, 4, 10], "values": [6, 7, 8, 9, 10]})
    q = df.rolling("orderby", period="3i").agg(pl.lit(value))
    assert_gpu_result_equal(q, engine=engine)


def test_rolling_sum_all_null_window_returns_null(engine: pl.GPUEngine):
    df = pl.LazyFrame(
        {
            "orderby": [1, 2, 3, 4, 5, 6],
            "null_windows": [None, None, 5, None, None, 1],
        }
    )
    q = df.rolling("orderby", period="2i", closed="both").agg(
        out=pl.col("null_windows").sum()
    )
    # Expected: [0, 0, 5, 5, 5, 1]
    assert_gpu_result_equal(q, engine=engine)


def test_rolling_null_count(engine: pl.GPUEngine, df):
    lf = df.with_columns(
        null=pl.when(pl.col("values") % 2 == 0).then(None).otherwise(pl.col("values"))
    )
    q = lf.rolling("dt", period="48h", closed="both").agg(
        nc=pl.col("null").null_count()
    )
    assert_gpu_result_equal(q, engine=engine)


def test_rolling_has_nulls_empty_window(engine: pl.GPUEngine):
    lf = pl.LazyFrame({"t": [1, 2, 3, 4], "x": [None, 2, None, 4]})
    q = lf.rolling("t", period="1i", closed="left").agg(hn=pl.col("x").has_nulls())
    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize(
    "expr",
    [
        pl.when(pl.col("values") > 5).then(pl.col("floats")).otherwise(None).sum(),
        pl.when(pl.col("values").count() > 0)
        .then(pl.col("values").sum())
        .otherwise(None),
        pl.when(pl.col("values").min() < pl.col("values").max())
        .then(pl.col("values").max() - pl.col("values").min())
        .otherwise(pl.lit(0)),
        pl.when(pl.col("values").count() > 0)
        .then(
            pl.col("values").cast(pl.Float64).sum()
            / pl.col("values").count().cast(pl.Float64)
        )
        .otherwise(None),
    ],
    ids=[
        "pre_pointwise_then_sum",
        "post_over_aggs",
        "post_multiple_aggs_range",
        "post_manually_compute_mean",
    ],
)
def test_rolling_ternary_supported(engine: pl.GPUEngine, df, expr):
    q = df.rolling("dt", period="48h", closed="both").agg(expr.alias("out"))
    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize(
    "expr",
    [
        pl.when(pl.col("values") > 3)
        .then(pl.col("values"))
        .otherwise(pl.lit(None, dtype=pl.Int64)),
        pl.when((pl.col("floats") - pl.col("floats").mean()) > 0)
        .then(pl.col("floats"))
        .otherwise(None)
        .sum(),
    ],
)
def test_rolling_ternary_unsupported(in_memory_engine, df, expr):
    q = df.rolling("dt", period="48h", closed="both").agg(expr.alias("out"))
    assert_ir_translation_raises(q, in_memory_engine, NotImplementedError)


def test_rolling_rank_unsupported(in_memory_engine, df):
    q = df.rolling("dt", period="48h", closed="both").agg(
        pl.col("values").rank(method="dense", descending=False)
    )
    assert_ir_translation_raises(q, in_memory_engine, NotImplementedError)
