# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import re
from datetime import date, datetime, timedelta
from decimal import Decimal
from typing import TYPE_CHECKING

import pytest

import polars as pl
from polars.testing import assert_frame_equal

from cudf_polars.testing.asserts import (
    assert_gpu_result_equal,
    assert_ir_translation_raises,
)
from cudf_polars.testing.engine_utils import is_streaming_engine

if TYPE_CHECKING:
    from cudf_polars.typing import RankMethod, RoundMethod


@pytest.fixture(
    params=[
        "sin",
        "cos",
        "tan",
        "arcsin",
        "arccos",
        "arctan",
        "sinh",
        "cosh",
        "tanh",
        "arcsinh",
        "arccosh",
        "arctanh",
        "exp",
        "sqrt",
        "cbrt",
        "ceil",
        "floor",
        "abs",
        "sign",
        "cot",
        "log1p",
        "degrees",
        "radians",
    ]
)
def op(request):
    return request.param


@pytest.fixture(params=[pl.Int32, pl.Float32])
def dtype(request):
    return request.param


@pytest.fixture
def ldf(with_nulls, dtype):
    values = [1, 2, 4, 5, -2, -4, 0]
    if with_nulls:
        values.append(None)
    if dtype == pl.Float32:
        values.append(-float("inf"))
        values.append(float("nan"))
        values.append(float("inf"))
    elif dtype == pl.Int32:
        values.append(-2_147_483_648)
        values.append(2_147_483_647)
    return pl.LazyFrame(
        {
            "a": pl.Series(values, dtype=dtype),
            "b": pl.Series([i - 4 for i in range(len(values))], dtype=pl.Float32),
            "c": pl.Series([timedelta(hours=i) for i in range(len(values))]),
        }
    )


def test_unary(engine: pl.GPUEngine, ldf, op):
    expr = getattr(pl.col("a"), op)()
    q = ldf.select(expr)
    assert_gpu_result_equal(q, engine=engine, check_exact=False)


@pytest.mark.parametrize("base_literal", [False, True])
@pytest.mark.parametrize("exponent_literal", [False, True])
def test_pow(engine: pl.GPUEngine, ldf, base_literal, exponent_literal):
    base = pl.lit(2) if base_literal else pl.col("a")
    exponent = pl.lit(-3, dtype=pl.Float32) if exponent_literal else pl.col("b")

    q = ldf.select(base.pow(exponent))

    assert_gpu_result_equal(q, engine=engine, check_exact=False)


@pytest.mark.parametrize("natural", [True, False])
def test_log(engine: pl.GPUEngine, ldf, natural):
    if natural:
        expr = pl.col("a").log()
    else:
        expr = pl.col("a").log(10)

    q = ldf.select(expr)

    assert_gpu_result_equal(q, engine=engine, check_exact=False)


@pytest.mark.parametrize("col", ["a", "b", "c"])
def test_negate(engine: pl.GPUEngine, ldf, col):
    q = ldf.select(-pl.col(col))
    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize(
    "dtype",
    [
        pl.UInt8,
        pl.UInt32,
        pl.UInt64,
        pl.Boolean,
        pl.Date,
        pl.Datetime("us"),
        pl.Datetime("ns", "UTC"),
        pl.String,
    ],
)
def test_negate_unsupported_dtype_raises(engine: pl.GPUEngine, dtype) -> None:
    values_by_dtype: dict[type[pl.DataType], list[object]] = {
        pl.Boolean: [True, None],
        pl.Date: [date(2020, 1, 1), None],
        pl.Datetime: [datetime(2020, 1, 1), None],
        pl.String: ["a", None],
    }
    values = values_by_dtype.get(dtype.base_type(), [1, None])
    q = pl.LazyFrame({"t": pl.Series(values, dtype=dtype)}).select(-pl.col("t"))
    with pytest.raises(pl.exceptions.InvalidOperationError) as cpu_exc:
        q.collect()
    # Polars appends the failing expression after the first line.
    match = re.escape(str(cpu_exc.value).splitlines()[0])
    if is_streaming_engine(engine):
        with pytest.RaisesGroup(
            pytest.RaisesExc(pl.exceptions.InvalidOperationError, match=match)
        ):
            q.collect(engine=engine)
    else:
        with pytest.raises(pl.exceptions.InvalidOperationError, match=match):
            q.collect(engine=engine)


@pytest.mark.parametrize(
    "dtype",
    [pl.Int8, pl.Int64, pl.UInt8, pl.UInt32, pl.UInt64, pl.Float64],
)
def test_sign_dtypes(engine: pl.GPUEngine, dtype: pl.DataType) -> None:
    values: list[float | None] = [0, 1, 2, 5, None]
    if dtype in (pl.Int8, pl.Int64, pl.Float64):
        values += [-1, -3]
    q = pl.LazyFrame({"a": pl.Series(values, dtype=dtype)}).select(pl.col("a").sign())
    assert_gpu_result_equal(q, engine=engine)


def test_null_count(engine: pl.GPUEngine):
    lf = pl.LazyFrame(
        {
            "foo": [1, None, 3],
            "bar": [None, None, 1],
            "baz": [1, 2, 3],
        }
    )
    q = lf.select(
        pl.col("foo").is_null().sum(),
        pl.col("bar").is_null().sum(),
        pl.col("baz").is_null().sum(),
    )
    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize("method", ["ordinal", "dense", "min", "max", "average"])
@pytest.mark.parametrize("descending", [False, True])
def test_rank_supported(
    engine: pl.GPUEngine,
    ldf: pl.LazyFrame,
    method: RankMethod,
    *,
    descending: bool,
):
    expr = pl.col("a").rank(method=method, descending=descending)
    q = ldf.select(expr)
    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize("method", ["ordinal", "dense", "min", "max", "average"])
@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.parametrize("test", ["with_nulls", "with_ties"])
def test_rank_methods_with_nulls_or_ties(
    engine: pl.GPUEngine,
    ldf: pl.LazyFrame,
    method: RankMethod,
    *,
    descending: bool,
    test: str,
) -> None:
    base = pl.col("a")
    if test == "with_nulls":
        expr = pl.when((base % 2) == 0).then(None).otherwise(base)
    else:
        expr = pl.when((base % 2) == 0).then(pl.lit(-5)).otherwise(base)

    q = ldf.select(expr.rank(method=method, descending=descending))
    assert_gpu_result_equal(q, engine=engine)


def test_rank_unsupported(engine: pl.GPUEngine, ldf: pl.LazyFrame) -> None:
    expr = pl.col("a").rank(method="random", seed=42)
    q = ldf.select(expr)
    assert_ir_translation_raises(q, engine, NotImplementedError)


@pytest.mark.parametrize("mode", ["half_to_even", "half_away_from_zero"])
def test_round(engine: pl.GPUEngine, ldf: pl.LazyFrame, mode: RoundMethod) -> None:
    q = ldf.select(pl.col("a").sin().round(2, mode=mode))
    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize("decimals", [0, 1, 2])
def test_round_decimal(engine: pl.GPUEngine, decimals: int) -> None:
    ldf = pl.LazyFrame(
        {"a": pl.Series([1.25, 2.5, -3.75, None], dtype=pl.Decimal(10, 2))}
    )
    q = ldf.select(pl.col("a").round(decimals))
    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize(
    "dtype",
    [
        pl.Date,
        pl.Datetime("us"),
        pl.Datetime("us", "America/New_York"),
        pl.Duration("us"),
        pl.Int64,
        pl.Float64,
    ],
)
def test_to_physical(engine: pl.GPUEngine, dtype: pl.DataType) -> None:
    values = [1, None, 3]
    s = pl.Series(values, dtype=pl.Int64).cast(dtype)
    df = pl.LazyFrame({"a": s})
    q = df.select(pl.col("a").to_physical())
    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize(
    "dtype",
    [pl.List(pl.Date), pl.Struct({"d": pl.Date})],
)
def test_to_physical_nested_logical_unsupported(
    engine: pl.GPUEngine, dtype: pl.DataType
) -> None:
    df = pl.LazyFrame({"a": pl.Series([None], dtype=dtype)})
    q = df.select(pl.col("a").to_physical())
    assert_ir_translation_raises(q, engine, NotImplementedError)


def test_hash(engine: pl.GPUEngine) -> None:
    seed = 0
    df = pl.LazyFrame(
        {
            "a": pl.Series([1, 2, None], dtype=pl.Int64),
            "b": pl.Series(["x", None, "z"], dtype=pl.String),
        }
    )
    q = df.select(pl.col("a").hash(seed), pl.col("b").hash(seed))
    # CPU vs GPU hash implementations not guaranteed to be the same
    # Check alignment of result type, stability across GPU collect calls
    result = q.collect(engine=engine)
    assert result.schema == {"a": pl.UInt64, "b": pl.UInt64}
    next_result = q.collect(engine=engine)
    assert_frame_equal(result, next_result)


def test_hash_seed_sensitivity(engine: pl.GPUEngine) -> None:
    df = pl.LazyFrame({"a": pl.Series([1, 2, 3, None], dtype=pl.Int64)})
    q = df.select(
        same_a=pl.col("a").hash(1),
        same_b=pl.col("a").hash(1),
        diff_seed=pl.col("a").hash(2),
    )
    result = q.collect(engine=engine)
    assert result["same_a"].equals(result["same_b"])
    assert not result["same_a"].equals(result["diff_seed"])


def test_arctan2(engine: pl.GPUEngine) -> None:
    inf, nan = float("inf"), float("nan")
    df = pl.LazyFrame(
        {
            "y": pl.Series(
                [1.0, 1.0, -1.0, -1.0, 0.0, -0.0, inf, -inf, nan, None],
                dtype=pl.Float64,
            ),
            "x": pl.Series(
                [1.0, -1.0, -1.0, 1.0, -0.0, -0.0, -inf, inf, 1.0, 2.0],
                dtype=pl.Float64,
            ),
        }
    )
    q = df.select(
        cc=pl.arctan2("y", "x"),
        cl=pl.arctan2("y", pl.lit(-1.0)),
        lc=pl.arctan2(pl.lit(1.0), "x"),
        ny=pl.arctan2(pl.lit(None), "x"),
        nx=pl.arctan2("y", pl.lit(None)),
    )
    assert_gpu_result_equal(q, engine=engine, check_exact=False)
    assert_gpu_result_equal(
        df.select(pl.arctan2(pl.lit(1.0), pl.lit(-2.0))),
        engine=engine,
        check_exact=False,
    )


def test_arctan2_dtypes_and_narrowing(engine: pl.GPUEngine) -> None:
    # y=Float32 narrows x=Float64 to Float32 before atan2 (1e39 -> +inf -> 0.0)
    f32_df = pl.LazyFrame(
        {
            "g": [1, 1, 2],
            "y": pl.Series([1e38, -1.0, None], dtype=pl.Float32),
            "x": pl.Series([1e39, 1.0, 2.0], dtype=pl.Float64),
        }
    )
    assert_gpu_result_equal(
        f32_df.select(pl.arctan2("y", "x")),
        engine=engine,
        check_exact=False,
    )
    # Narrowing a Float64 literal via Literal.astype keeps it a Literal in groupby
    assert_gpu_result_equal(
        f32_df.group_by("g").agg(pl.arctan2("y", pl.lit(1e39)).first()),
        engine=engine,
        check_row_order=False,
        check_exact=False,
    )

    mixed_df = pl.LazyFrame(
        {
            "i64": pl.Series([-1, 0, 2, None], dtype=pl.Int64),
            "u64": pl.Series([1, 0, 3, 4], dtype=pl.UInt64),
            "b1": pl.Series([True, False, True, None], dtype=pl.Boolean),
            "b2": pl.Series([False, True, True, False], dtype=pl.Boolean),
            "dec1": pl.Series(
                [Decimal("1.50"), Decimal("-1.50"), Decimal("0.00"), None],
                dtype=pl.Decimal(10, 2),
            ),
            "dec2": pl.Series(
                [Decimal("1.50"), Decimal("0.00"), Decimal("-1.00"), Decimal("2.00")],
                dtype=pl.Decimal(10, 2),
            ),
            "dt": pl.Series(
                [date(2020, 1, 1), date(2020, 1, 2), date(2020, 1, 3), None]
            ),
            "dur": pl.Series(
                [
                    timedelta(seconds=1),
                    timedelta(seconds=2),
                    timedelta(seconds=3),
                    None,
                ],
                dtype=pl.Duration("us"),
            ),
        }
    )
    q = mixed_df.select(
        i64_u64=pl.arctan2("i64", "u64"),
        bools=pl.arctan2("b1", "b2"),
        decs=pl.arctan2("dec1", "dec2"),
        dates=pl.arctan2("dt", "i64"),
        durs=pl.arctan2("dur", "i64"),
    )
    assert_gpu_result_equal(q, engine=engine, check_exact=False)


def test_arctan2_empty(engine: pl.GPUEngine) -> None:
    empty = pl.LazyFrame(schema={"y": pl.Float64, "x": pl.Float64})
    q = empty.select(
        cc=pl.arctan2("y", "x"),
        cl=pl.arctan2("y", pl.lit(1.0)),
        lc=pl.arctan2(pl.lit(1.0), "x"),
    )
    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize("swap", [False, True])
def test_arctan2_unsupported_dtype(
    in_memory_engine: pl.GPUEngine,
    *,
    swap: bool,
) -> None:
    bad = pl.Series(["1.0", "e"], dtype=pl.String)
    good = pl.Series([1.0, 2.0], dtype=pl.Float64)
    df = pl.LazyFrame({"y": good if swap else bad, "x": bad if swap else good})
    q = df.select(pl.arctan2("y", "x"))
    assert_ir_translation_raises(q, in_memory_engine, NotImplementedError)


@pytest.mark.parametrize("op", ["sqrt", "cbrt", "sin", "degrees", "pct_change"])
def test_math_op_on_struct_unsupported(engine: pl.GPUEngine, op: str) -> None:
    # https://github.com/pola-rs/polars/issues/28563: polars doesn't reject all
    # of these at the schema level, so libcudf would otherwise crash on the
    # struct input instead of cleanly falling back to CPU.
    df = pl.LazyFrame(
        {"a": pl.Series([{"x": 1}, {"x": 2}], dtype=pl.Struct({"x": pl.Int64}))}
    )
    q = df.select(getattr(pl.col("a"), op)())
    assert_ir_translation_raises(q, engine, NotImplementedError)
