# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from decimal import Decimal

import pytest

import polars as pl

from cudf_polars.testing.asserts import (
    assert_gpu_result_equal,
    assert_ir_translation_raises,
)
from cudf_polars.testing.engine_utils import is_streaming_engine

dtypes = [
    pl.Int8,
    pl.Int16,
    pl.Int64,
    pl.UInt8,
    pl.UInt64,
    pl.Float32,
    pl.Float64,
]

_BINOPS = [
    pl.Expr.eq,
    pl.Expr.eq_missing,
    pl.Expr.ne,
    pl.Expr.ne_missing,
    pl.Expr.lt,
    pl.Expr.le,
    pl.Expr.gt,
    pl.Expr.ge,
    pl.Expr.add,
    pl.Expr.sub,
    pl.Expr.mul,
    pl.Expr.truediv,
    pl.Expr.floordiv,
    pl.Expr.mod,
]

_COMPARISONS = _BINOPS[:8]

# Preserve the complete promotion matrix for both SPMD configurations. Other
# backends exercise every operator and nullability path with pairs covering
# each dtype in both operand positions, without duplicating the full matrix.
_REPRESENTATIVE_DTYPE_PAIRS = [
    (pl.Int8, pl.Int16),
    (pl.Int16, pl.Int64),
    (pl.Int64, pl.UInt8),
    (pl.UInt8, pl.UInt64),
    (pl.UInt64, pl.Float32),
    (pl.Float32, pl.Float64),
    (pl.Float64, pl.Int8),
]


_SIGNED_INTEGERS = {pl.Int8, pl.Int16, pl.Int64}


def _promotes_to_int128(ltype, rtype):
    return {ltype, rtype} & _SIGNED_INTEGERS and pl.UInt64 in {ltype, rtype}


@pytest.fixture(params=dtypes)
def ltype(request):
    return request.param


@pytest.fixture(params=dtypes)
def rtype(request):
    return request.param


def _make_df(ltype, rtype, with_nulls):
    a = [1, 2, 3, 5, 8]
    if with_nulls:
        a[2] = None
        a[-1] = None
    b = [10, 20, 30, 50, 0]
    if with_nulls:
        b[1] = None
        b[3] = None
        b[-1] = None

    return pl.LazyFrame({"a": a, "b": b}, schema={"a": ltype, "b": rtype})


@pytest.fixture
def df(ltype, rtype, with_nulls):
    return _make_df(ltype, rtype, with_nulls)


@pytest.mark.engine_params(["spmd", "spmd-small"])
def test_numeric_binop(engine: pl.GPUEngine, df, ltype, rtype):
    left = pl.col("a")
    right = pl.col("b")
    if _promotes_to_int128(ltype, rtype):
        # Shared optimizer expressions can introduce an Int128 intermediate,
        # so these comparisons need their own projection.
        for op in _COMPARISONS:
            assert_gpu_result_equal(df.select(op(left, right)), engine=engine)
        for op in _BINOPS[len(_COMPARISONS) :]:
            assert_ir_translation_raises(
                df.select(op(left, right)), engine, NotImplementedError
            )
    else:
        assert_gpu_result_equal(
            df.select(op(left, right).alias(op.__name__) for op in _BINOPS),
            engine=engine,
        )


@pytest.mark.engine_params(["in-memory", "dask", "ray"])
@pytest.mark.parametrize(
    "ltype,rtype",
    _REPRESENTATIVE_DTYPE_PAIRS,
    ids=[
        f"{ltype.__name__}-{rtype.__name__}"
        for ltype, rtype in _REPRESENTATIVE_DTYPE_PAIRS
    ],
)
@pytest.mark.parametrize("with_nulls", [False, True], ids=["no_nulls", "nulls"])
def test_numeric_binop_non_spmd(engine: pl.GPUEngine, ltype, rtype, with_nulls):
    """Exercise non-SPMD backends with representative promotion pairs."""
    q = _make_df(ltype, rtype, with_nulls).select(
        op(pl.col("a"), pl.col("b")).alias(op.__name__) for op in _BINOPS
    )
    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize("left_scalar", [False, True])
@pytest.mark.parametrize("right_scalar", [False, True])
def test_binop_with_scalar(engine: pl.GPUEngine, left_scalar, right_scalar):
    df = pl.LazyFrame({"a": [1, 2, 3], "b": [5, 6, 7]})

    lop = pl.lit(2) if left_scalar else pl.col("a")
    rop = pl.lit(6) if right_scalar else pl.col("b")
    q = df.select(lop / rop)

    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize("zero", [0, pl.lit(0)])
def test_floor_div_binop_by_zero(engine: pl.GPUEngine, zero, ltype):
    df = pl.LazyFrame({"a": [1, 0, 3]}, schema={"a": ltype})

    q = df.select(pl.col("a") // zero)

    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize("divisor", [1, 2.0])
def test_true_div_boolean_column(engine: pl.GPUEngine, divisor):
    df = pl.LazyFrame({"a": [True, False]})

    q = df.select(pl.col("a") / divisor)

    assert_gpu_result_equal(q, engine=engine)


def test_true_div_with_decimals(engine: pl.GPUEngine):
    df = pl.LazyFrame(
        {
            "foo": [Decimal("1.00"), Decimal("2.00"), Decimal("3.00"), None],
            "bar": [Decimal("4.00"), Decimal("5.00"), Decimal("6.00"), Decimal("1.00")],
        },
        schema={"foo": pl.Decimal(15, 2), "bar": pl.Decimal(15, 2)},
    )
    q = df.select(pl.col("bar") / pl.col("foo"))
    assert_gpu_result_equal(q, engine=engine)


def test_sql_decimal_div(engine: pl.GPUEngine):
    df = pl.LazyFrame(
        {
            "revenue": [Decimal("10.00"), Decimal("20.00")],
            "total": [Decimal("40.00"), Decimal("50.00")],
        },
        schema={"revenue": pl.Decimal(15, 2), "total": pl.Decimal(15, 2)},
    )
    q = df.sql("SELECT revenue / total AS share FROM self")
    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize("scales", [(2, 2), (2, 4), (4, 2)])
def test_sql_decimal_div_rounding_nulls(engine: pl.GPUEngine, scales):
    left_scale, right_scale = scales
    df = pl.LazyFrame(
        {
            "x": [Decimal("1"), Decimal("2"), Decimal("-1"), Decimal("5"), None],
            "y": [Decimal("3"), Decimal("3"), Decimal("3"), None, Decimal("7")],
        },
        schema={"x": pl.Decimal(15, left_scale), "y": pl.Decimal(15, right_scale)},
    )
    q = df.sql("SELECT x / y AS share FROM self")
    assert_gpu_result_equal(q, engine=engine)


def assert_decimal_div_by_zero_raises(q: pl.LazyFrame, engine: pl.GPUEngine):
    match = "division by zero"
    if is_streaming_engine(engine):
        with pytest.RaisesGroup(
            pytest.RaisesExc(pl.exceptions.ComputeError, match=match)
        ):
            q.collect(engine=engine)
    else:
        with pytest.raises(pl.exceptions.ComputeError, match=match):
            q.collect(engine=engine)


def test_sql_decimal_div_by_zero_raises(engine: pl.GPUEngine):
    df = pl.LazyFrame(
        {"x": [Decimal("1.00"), Decimal("2.00")], "y": [Decimal("3.00"), Decimal("0")]},
        schema={"x": pl.Decimal(15, 2), "y": pl.Decimal(15, 2)},
    )
    q = df.sql("SELECT x / y AS share FROM self")
    assert_decimal_div_by_zero_raises(q, engine)


def test_sql_decimal_div_by_zero_null_dividend(engine: pl.GPUEngine):
    df = pl.LazyFrame(
        {"x": [Decimal("1.00"), None], "y": [Decimal("3.00"), Decimal("0")]},
        schema={"x": pl.Decimal(15, 2), "y": pl.Decimal(15, 2)},
    )
    q = df.sql("SELECT x / y AS share FROM self")
    assert_gpu_result_equal(q, engine=engine)


def test_sql_decimal_div_by_zero_literal(engine: pl.GPUEngine):
    df = pl.LazyFrame(
        {"x": [Decimal("1.00"), Decimal("2.00")]}, schema={"x": pl.Decimal(15, 2)}
    )
    q = df.sql("SELECT x / 0.00 AS share FROM self")
    assert_decimal_div_by_zero_raises(q, engine)


@pytest.mark.parametrize("rows", [1, 3], ids=["one-row", "many-rows"])
def test_sql_decimal_div_by_zero_literal_row_counts(engine: pl.GPUEngine, rows):
    df = pl.LazyFrame({"x": [Decimal("1.00")] * rows}, schema={"x": pl.Decimal(15, 2)})
    q = df.sql("SELECT x / 0.00 AS share FROM self")
    assert_decimal_div_by_zero_raises(q, engine)


def test_sql_decimal_div_by_zero_literal_null_dividends(engine: pl.GPUEngine):
    df = pl.LazyFrame({"x": [None, None]}, schema={"x": pl.Decimal(15, 2)})
    q = df.sql("SELECT x / 0.00 AS share FROM self")
    assert_gpu_result_equal(q, engine=engine)


def test_sql_decimal_div_by_nonzero_literal(engine: pl.GPUEngine):
    df = pl.LazyFrame(
        {"x": [Decimal("1.00"), None, Decimal("-3.00")]},
        schema={"x": pl.Decimal(15, 2)},
    )
    q = df.sql("SELECT x / 2.00 AS share FROM self")
    assert_gpu_result_equal(q, engine=engine)


def test_sql_decimal_div_by_zero_single_row_column(engine: pl.GPUEngine):
    df = pl.LazyFrame(
        {"x": [Decimal("1.00")], "y": [Decimal("0")]},
        schema={"x": pl.Decimal(15, 2), "y": pl.Decimal(15, 2)},
    )
    q = df.sql("SELECT x / y AS share FROM self")
    assert_decimal_div_by_zero_raises(q, engine)


def test_multiply_with_decimals(engine: pl.GPUEngine):
    df = pl.LazyFrame(
        {
            "x": [Decimal("1.23"), Decimal("4.56"), Decimal("7.89")],
            "y": [Decimal("2.00"), Decimal("3.00"), Decimal("4.00")],
        },
        schema={"x": pl.Decimal(10, 2), "y": pl.Decimal(10, 3)},
    )

    q = df.select(pl.col("x") * pl.col("y"))
    assert_gpu_result_equal(q, engine=engine)


def test_sum_decimal_widens_precision() -> None:
    df = pl.LazyFrame(
        {"x": [Decimal("5000000000000.00"), Decimal("5000000000000.00")]},
        schema={"x": pl.Decimal(15, 2)},
    )
    assert df.select(pl.sum("x")).collect_schema()["x"] == pl.Decimal(38, 2)


@pytest.mark.parametrize(
    "expr",
    [
        pl.col("a") * pl.col("b") + pl.col("c"),
        pl.col("a") - pl.col("b") * pl.col("c"),
        pl.col("a") * pl.col("b") - pl.col("c"),
    ],
    ids=["fma", "fsm", "fms"],
)
def test_fused_arithmetic(engine: pl.GPUEngine, expr: pl.Expr) -> None:
    # fma: fused multiply add
    # fsm: fused subtract multiply
    # fms: fused multiply subtract
    df = pl.LazyFrame({"a": [1, 2, 3], "b": [10, 20, 30], "c": [5, 5, 5]})
    q = df.select(expr)
    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize(
    "coarse_dtype,fine_dtype",
    [(pl.Decimal(10, 2), pl.Decimal(38, 4)), (pl.Decimal(38, 2), pl.Decimal(38, 12))],
)
def test_decimal_comparison_mixed_scale_overflow(
    engine: pl.GPUEngine, coarse_dtype, fine_dtype
):
    big = "9" * (coarse_dtype.precision - coarse_dtype.scale) + ".99"
    df = pl.DataFrame(
        [
            ("1.25", "1.25"),
            ("1.25", "1.251"),
            ("1.25", "1.249"),
            ("-1.25", "-1.251"),
            ("-1.25", "-1.249"),
            ("0", "0.001"),
            ("0", "-0.001"),
            (big, "0.5"),
            (f"-{big}", "-0.5"),
            (None, "3"),
            ("0", None),
        ],
        schema=["a", "b"],
        orient="row",
    ).cast({"a": coarse_dtype, "b": fine_dtype})
    q = df.lazy().select(
        op(pl.col(lhs), pl.col(rhs)).alias(f"{lhs}_{op.__name__}")
        for lhs, rhs in [("a", "b"), ("b", "a")]
        for op in [pl.Expr.lt, pl.Expr.le, pl.Expr.gt, pl.Expr.ge]
    )
    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize("dtype", [pl.Decimal(15, 2), pl.Decimal(38, 2)])
@pytest.mark.parametrize("literal", [0, 24, -6, 10_000])
def test_decimal_comparison_with_integer_literal(engine: pl.GPUEngine, dtype, literal):
    # polars types an integer literal as Decimal(38, 0), but its value needs
    # far fewer digits than that, so rescaling it cannot overflow.
    biggest = "9" * (dtype.precision - dtype.scale) + "." + "9" * dtype.scale
    df = pl.DataFrame({"a": ["-2.5", "0", "24", str(literal), biggest, None]}).cast(
        dtype
    )
    a = pl.col("a")
    q = df.lazy().select(
        lt=a < literal,
        le=a <= literal,
        gt=a > literal,
        ge=a >= literal,
        eq=a == literal,
        ne=a != literal,
    )
    assert_gpu_result_equal(q, engine=engine)


def test_decimal_comparison_of_expression_with_integer_literal(
    engine: pl.GPUEngine,
):
    df = pl.DataFrame({"a": ["1.50", "2.25", "3.00"]}).cast(pl.Decimal(7, 2)).lazy()
    q = df.select(gt=(pl.col("a") * 2).sum() > 0, lt=pl.col("a") * 2 < 5)
    assert_gpu_result_equal(q, engine=engine)


def test_decimal_comparison_with_literal_that_may_overflow(engine: pl.GPUEngine):
    # The literal has a finer scale than the column, so rescaling the column
    # to the literal's scale needs 36 + 3 digits.
    df = pl.DataFrame({"a": ["1.00", "2.00"]}).cast(pl.Decimal(38, 2)).lazy()
    q = df.select(gt=pl.col("a") > pl.lit(Decimal("1.005")))
    assert_gpu_result_equal(q, engine=engine)


def test_decimal_equality_with_literal_that_may_overflow(
    in_memory_engine: pl.GPUEngine,
):
    df = pl.DataFrame({"a": ["1.00", "2.00"]}).cast(pl.Decimal(38, 2)).lazy()
    q = df.select(eq=pl.col("a") == pl.lit(Decimal("1.005")))
    assert_ir_translation_raises(q, in_memory_engine, NotImplementedError)


def test_sql_decimal_sum_comparison(engine: pl.GPUEngine):
    lf = pl.LazyFrame({"k": [1, 1, 2, 2, 3], "v": [10, 20, 30, -40, 50]}).with_columns(
        pl.col("v").cast(pl.Decimal(15, 2))
    )
    q = pl.SQLContext(t=lf).execute(
        """
        SELECT k, SUM(v) AS total FROM t GROUP BY k
        HAVING SUM(v) > (SELECT SUM(v) * 0.0001 FROM t)
        ORDER BY k
        """
    )
    assert_gpu_result_equal(q, engine=engine)


def test_decimal_comparison_with_literal_of_maximum_precision(engine: pl.GPUEngine):
    # Neither operand needs rescaling, so a literal of 38 digits is supported.
    df = pl.DataFrame({"a": ["1", "9" * 38]}).cast(pl.Decimal(38, 0)).lazy()
    q = df.select(lt=pl.col("a") < pl.lit(Decimal("9" * 38)))
    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize("literal", [Decimal("27.5"), 27.5])
def test_decimal_comparison_with_fractional_literal(engine: pl.GPUEngine, literal):
    df = pl.DataFrame({"a": ["1.00", "27.50", "30.00", None]}).cast(pl.Decimal(15, 2))
    q = df.lazy().select(lt=pl.col("a") < literal, ge=pl.col("a") >= literal)
    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize("dtype", [pl.Int64, pl.UInt64])
@pytest.mark.parametrize("exponent", [2, pl.col("e")], ids=["literal", "column"])
def test_integer_pow_is_exact_above_2_53(engine: pl.GPUEngine, dtype, exponent):
    # A double holds only the integers up to 2**53, so squaring 100_000_001 in
    # double rounds the result to 10_000_000_200_000_000.
    df = pl.LazyFrame(
        {"a": [100_000_001, 3_000_000_019, 2, 0, None, 7], "e": [2, 2, 62, 5, 2, 0]},
        schema={"a": dtype, "e": dtype},
    )
    q = df.select(pl.col("a").pow(exponent))
    assert_gpu_result_equal(q, engine=engine)


def test_pow_with_a_float_exponent_stays_floating_point(engine: pl.GPUEngine):
    df = pl.LazyFrame({"a": [1, 2, 3, 4]}, schema={"a": pl.Int64})
    q = df.select(pl.col("a").pow(2.0))
    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize("dtype", [pl.Float32, pl.Float64])
@pytest.mark.parametrize(
    "op",
    [
        pl.Expr.eq,
        pl.Expr.eq_missing,
        pl.Expr.ne,
        pl.Expr.ne_missing,
        pl.Expr.lt,
        pl.Expr.le,
        pl.Expr.gt,
        pl.Expr.ge,
    ],
    ids=lambda op: op.__name__,
)
@pytest.mark.parametrize("other", [1.0, float("nan"), pl.col("b")], ids=str)
def test_float_comparison_orders_nan_above_everything(
    engine: pl.GPUEngine, dtype, op, other
):
    nan = float("nan")
    df = pl.LazyFrame(
        {
            "a": [nan, 0.0, 1.0, 2.0, None, nan, 1.0],
            "b": [nan, nan, 1.0, 0.0, 1.0, None, None],
        },
        schema={"a": dtype, "b": dtype},
    )
    right = other if isinstance(other, pl.Expr) else pl.lit(other, dtype=dtype)
    q = df.select(op(pl.col("a"), right).alias("r"), op(right, pl.col("a")).alias("s"))
    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize(
    "op",
    [
        pl.Expr.gt,
        pl.Expr.ge,
        pl.Expr.eq,
        pl.Expr.eq_missing,
        pl.Expr.ne,
        pl.Expr.ne_missing,
    ],
)
@pytest.mark.parametrize("other", [1.0, float("nan")], ids=str)
def test_parquet_filter_on_float_keeps_nan(engine: pl.GPUEngine, tmp_path, op, other):
    nan = float("nan")
    pl.DataFrame({"a": [nan, 0.0, 1.0, None]}).write_parquet(tmp_path / "a.parquet")
    pl.DataFrame({"a": [nan]}).write_parquet(tmp_path / "b.parquet")
    q = pl.scan_parquet([tmp_path / "a.parquet", tmp_path / "b.parquet"]).filter(
        op(pl.col("a"), other)
    )
    assert_gpu_result_equal(q, engine=engine, check_row_order=False)


@pytest.mark.parametrize("op", [pl.Expr.gt, pl.Expr.ge, pl.Expr.lt, pl.Expr.le])
@pytest.mark.skip_on_streaming_engine(
    "ConditionalJoin not supported for multiple partitions"
)
def test_conditional_join_on_float_comparison_with_nan(engine: pl.GPUEngine, op):
    nan = float("nan")
    left = pl.LazyFrame({"a": [nan, 0.0, 1.0, 2.0, None]})
    right = pl.LazyFrame({"b": [1.0, nan, 5.0, None]})
    q = left.join_where(right, op(pl.col("a"), pl.col("b")))
    assert_gpu_result_equal(q, engine=engine, check_row_order=False)
