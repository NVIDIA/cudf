# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import pickle
import threading
from contextlib import nullcontext
from decimal import Decimal

import pytest

import polars as pl

import pylibcudf as plc

from cudf_polars.containers import DataType
from cudf_polars.dsl import expr as ir_expr
from cudf_polars.dsl.ir import ConditionalJoin, IRExecutionContext
from cudf_polars.dsl.translate import Translator
from cudf_polars.testing.asserts import assert_gpu_result_equal
from cudf_polars.utils.versions import POLARS_VERSION_LT_21, POLARS_VERSION_LT_22

FUSED_PREDICATE_XFAIL = pytest.mark.xfail(
    POLARS_VERSION_LT_21,
    reason="Polars 2.0 plans an equi join with a residual predicate as a "
    "'fused predicate' join, which its visitor does not expose",
)


MISMATCHED_DECIMAL_SCALE_XFAIL = pytest.mark.xfail(
    POLARS_VERSION_LT_21,
    reason="Polars 2.0 cannot join decimals with different scales on CPU",
)


@pytest.mark.engine_params(["in-memory", "spmd-small"])
@pytest.mark.parametrize("by", [None, "sym"])
@pytest.mark.parametrize("coalesce", [False, True])
def test_asof_join_backward(engine: pl.GPUEngine, by: str | None, coalesce):
    left = pl.LazyFrame(
        {
            "sym": ["a", "a", "b", "b", "b"],
            "time": [0, 3, 2, 5, 6],
            "trade": [10, 11, 12, 13, 14],
        }
    ).sort(["sym", "time"] if by else "time")
    right = pl.LazyFrame(
        {
            "sym": ["a", "a", "a", "b", "b"],
            "time": [1, 3, 3, 3, 4],
            "quote": [20, 21, 22, 23, 24],
        }
    ).sort(["sym", "time"] if by else "time")
    query = left.join_asof(right, on="time", by=by, coalesce=coalesce)
    with (
        pytest.warns(UserWarning, match="Sortedness of columns cannot be checked")
        if by
        else nullcontext()
    ):
        assert_gpu_result_equal(query, engine=engine)


@pytest.mark.engine_params(["in-memory", "spmd-small"])
def test_asof_join_empty_right(engine: pl.GPUEngine):
    left = pl.LazyFrame({"time": [1, 2]})
    right = pl.LazyFrame(
        {"time": pl.Series([], dtype=pl.Int64), "value": pl.Series([], dtype=pl.Int64)}
    )
    assert_gpu_result_equal(left.join_asof(right, on="time"), engine=engine)


@pytest.mark.engine_params(["in-memory", "spmd-small"])
@pytest.mark.parametrize("check_sortedness", [False, True])
def test_asof_join_no_right_payload(engine: pl.GPUEngine, *, check_sortedness: bool):
    left = pl.LazyFrame({"time": [1, 2]})
    right = pl.LazyFrame({"time": [1, 2]})
    assert_gpu_result_equal(
        left.join_asof(right, on="time", check_sortedness=check_sortedness).slice(1, 1),
        engine=engine,
    )


@pytest.mark.parametrize("payload", [False, True])
def test_asof_join_grouped_sortedness_warning(in_memory_engine: pl.GPUEngine, payload):
    left = pl.LazyFrame({"group": ["a", "b"], "time": [1, 2]})
    right = pl.LazyFrame(
        {
            "group": ["a", "b"],
            "time": [1, 2],
            **({"value": [10, 20]} if payload else {}),
        }
    )
    with pytest.warns(UserWarning, match="Sortedness of columns cannot be checked"):
        left.join_asof(right, on="time", by="group").collect(engine=in_memory_engine)


@pytest.mark.parametrize("invalid_side", ["left", "right"])
def test_asof_join_no_payload_evaluates_keys(
    in_memory_engine: pl.GPUEngine, invalid_side: str
):
    left = pl.LazyFrame({"g": ["bad" if invalid_side == "left" else "1"]})
    right = pl.LazyFrame({"g": ["bad" if invalid_side == "right" else "1"]})
    query = left.join_asof(right, on=pl.col("g").cast(pl.Int64), by="g")
    with pytest.raises(pl.exceptions.InvalidOperationError, match="conversion from"):
        query.collect(engine=in_memory_engine)


@pytest.mark.parametrize("payload", [False, True])
def test_asof_join_checks_right_sortedness(in_memory_engine: pl.GPUEngine, payload):
    left = pl.LazyFrame({"time": [1, 2]})
    right = pl.LazyFrame({"time": [2, 1], **({"value": [20, 10]} if payload else {})})
    with pytest.raises(pl.exceptions.InvalidOperationError, match="not sorted"):
        left.join_asof(right, on="time").collect(engine=in_memory_engine)


@pytest.mark.parametrize("payload", [False, True])
def test_asof_join_checks_left_sortedness(in_memory_engine: pl.GPUEngine, payload):
    left = pl.LazyFrame({"time": [2, 1]})
    right = pl.LazyFrame({"time": [1, 2], **({"value": [10, 20]} if payload else {})})
    with pytest.raises(pl.exceptions.InvalidOperationError, match="not sorted"):
        left.join_asof(right, on="time").collect(engine=in_memory_engine)


@pytest.mark.parametrize("check_sortedness", [False, True])
@pytest.mark.parametrize("set_sorted", [False, True])
def test_asof_join_right_nulls_last(
    in_memory_engine: pl.GPUEngine, check_sortedness, set_sorted
):
    left = pl.LazyFrame({"time": [1, 2, 3]})
    right = pl.LazyFrame({"time": [1, 2, None], "value": [10, 20, 30]})
    right = (
        right.set_sorted("time") if set_sorted else right.sort("time", nulls_last=True)
    )
    assert_gpu_result_equal(
        left.join_asof(right, on="time", check_sortedness=check_sortedness),
        engine=in_memory_engine,
    )


def test_asof_join_right_nulls_first(in_memory_engine: pl.GPUEngine):
    left = pl.LazyFrame({"time": [1, 2, 3]})
    right = pl.LazyFrame({"time": [None, 1, 2], "value": [30, 10, 20]})
    assert_gpu_result_equal(left.join_asof(right, on="time"), engine=in_memory_engine)


def test_asof_join_right_interleaved_nulls(in_memory_engine: pl.GPUEngine):
    left = pl.LazyFrame({"time": [1, 2, 3]})
    right = pl.LazyFrame({"time": [1, None, 2], "value": [10, 20, 30]})
    result = left.join_asof(right, on="time").collect(engine=in_memory_engine)
    assert result["value"].to_list() == [10, 30, 30]


def test_asof_join_unordered_left(in_memory_engine: pl.GPUEngine):
    left = pl.LazyFrame({"time": [2, 1]})
    right = pl.LazyFrame({"time": [1, 2], "value": [10, 20]}).sort("time")
    result = left.join_asof(right, on="time", check_sortedness=False).collect(
        engine=in_memory_engine
    )
    assert result.to_dict(as_series=False) == {"time": [2, 1], "value": [20, 10]}


def test_asof_join_unchecked_right_is_sorted(in_memory_engine: pl.GPUEngine):
    left = pl.LazyFrame({"time": [1, 2]})
    right = pl.LazyFrame({"time": [2, 1], "value": [20, 10]})
    result = left.join_asof(right, on="time", check_sortedness=False).collect(
        engine=in_memory_engine
    )
    assert result["value"].to_list() == [10, 20]


@pytest.mark.engine_params(["in-memory"])
def test_asof_join_distinct_temporal_keys(engine: pl.GPUEngine):
    dtype = pl.Duration("ns")
    left = pl.LazyFrame({"sym_l": ["a", "b"], "time_l": pl.Series([2, 3], dtype=dtype)})
    right = pl.LazyFrame(
        {"sym_r": ["a", "b"], "time_r": pl.Series([1, 2], dtype=dtype), "v": [20, 21]}
    )
    query = (
        left.sort(["sym_l", "time_l"])
        .join_asof(
            right.sort(["sym_r", "time_r"]),
            left_on="time_l",
            right_on="time_r",
            by_left="sym_l",
            by_right="sym_r",
        )
        .slice(1, 1)
    )
    with pytest.warns(UserWarning, match="Sortedness of columns cannot be checked"):
        assert_gpu_result_equal(query, engine=engine)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"strategy": "forward"},
        {"tolerance": 1},
        {"allow_exact_matches": False},
    ],
)
def test_asof_join_unsupported_options(kwargs, in_memory_engine: pl.GPUEngine):
    frame = pl.LazyFrame({"time": [1, 2]}).sort("time")
    translator = Translator(
        frame.join_asof(frame, on="time", **kwargs)._ldf.visit(), in_memory_engine
    )
    translator.translate_ir()
    assert any(
        isinstance(error, NotImplementedError)
        and str(error).startswith("Only backward as-of joins")
        for error in translator.errors
    )


@pytest.mark.parametrize(
    "left,right,by",
    [
        ({"time": [1.0]}, {"time": [1.0]}, None),
        (
            {"time": [1], "sym": pl.Series(["a"], dtype=pl.Categorical)},
            {"time": [1], "sym": pl.Series(["a"], dtype=pl.Categorical)},
            "sym",
        ),
        ({"time": [1], "sym": [1]}, {"time": [1], "sym": ["a"]}, "sym"),
    ],
)
def test_asof_join_unsupported_keys(left, right, by, in_memory_engine: pl.GPUEngine):
    query = pl.LazyFrame(left).join_asof(pl.LazyFrame(right), on="time", by=by)
    translator = Translator(query._ldf.visit(), in_memory_engine)
    translator.translate_ir()
    message = (
        "Unsupported as-of ordered key dtype"
        if by is None
        else "Unsupported as-of grouping key dtype"
    )
    assert any(
        isinstance(error, NotImplementedError) and str(error) == message
        for error in translator.errors
    )


@pytest.fixture(params=[False, True], ids=["nulls_not_equal", "nulls_equal"])
def nulls_equal(request):
    return request.param


@pytest.fixture(params=["inner", "left", "right", "semi", "anti", "full"])
def how(request):
    return request.param


@pytest.fixture(params=[None, (1, 5), (1, None), (0, 2), (0, None)])
def zlice(request):
    return request.param


@pytest.fixture
def left():
    return pl.LazyFrame(
        {
            "a": [1, 2, 3, 1, None],
            "b": [1, 2, 3, 4, 5],
            "c": [2, 3, 4, 5, 6],
        }
    )


@pytest.fixture
def right():
    return pl.LazyFrame(
        {
            "a": [1, 4, 3, 7, None, None, 1],
            "c": [2, 3, 4, 5, 6, 7, 8],
            "d": [6, None, 7, 8, -1, 2, 4],
        }
    )


@pytest.mark.parametrize(
    "maintain_order", ["left", "left_right", "right_left", "right"]
)
def test_join_maintain_order(engine: pl.GPUEngine, left, right, maintain_order):
    q = left.join(right, on=pl.col("a"), how="inner", maintain_order=maintain_order)

    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize(
    "join_expr",
    [
        pl.col("a"),
        pl.col("a") * 2,
        [pl.col("a"), pl.col("c") + 1],
        ["c", "a"],
    ],
)
def test_non_coalesce_join(
    engine: pl.GPUEngine,
    left,
    right,
    how,
    nulls_equal,
    join_expr,
):
    query = left.join(
        right, on=join_expr, how=how, nulls_equal=nulls_equal, coalesce=False
    )
    assert_gpu_result_equal(query, engine=engine, check_row_order=False)


@pytest.mark.parametrize(
    "join_expr",
    [
        pl.col("a"),
        ["c", "a"],
    ],
)
def test_coalesce_join(engine: pl.GPUEngine, left, right, how, nulls_equal, join_expr):
    query = left.join(
        right, on=join_expr, how=how, nulls_equal=nulls_equal, coalesce=True
    )
    assert_gpu_result_equal(query, engine=engine, check_row_order=False)


# Join output is not guaranteed compact for the offset slice.
@pytest.mark.filterwarnings(
    r"ignore:^This slice not supported for multiple partitions\.$:UserWarning"
)
def test_left_join_with_slice(engine: pl.GPUEngine, left, right, nulls_equal, zlice):
    q = left.join(right, on="a", how="left", nulls_equal=nulls_equal, coalesce=True)

    if zlice is not None:
        # neither polars nor cudf guarantee row order.
        # left.join(right).slice(slice) is a fundamentally sensitive to
        # the row ordering of the join algorithm. So we can just check
        # the things that invariant to the ordering.
        q = q.slice(*zlice)

        # Check the number of rows
        assert_gpu_result_equal(q.select(pl.len()), engine=engine)

        # Check that the schema matches
        result = q.collect(engine=engine)
        assert result.schema == q.collect_schema()

    else:
        assert_gpu_result_equal(q, engine=engine, check_row_order=False)


def test_cross_join(engine: pl.GPUEngine, left, right, zlice):
    q = left.join(right, how="cross")
    if zlice is not None:
        q = q.slice(*zlice)

    # Polars 2.2 drops the no-op slice(0, None), and a cross join with neither
    # a slice nor maintain_order has no row order to check.
    keeps_slice = zlice is not None and (zlice != (0, None) or POLARS_VERSION_LT_22)
    assert_gpu_result_equal(q, engine=engine, check_row_order=keeps_slice)


@pytest.mark.parametrize(
    "left_on,right_on",
    [
        (pl.col("a"), pl.lit(2, dtype=pl.Int64)),
        (pl.lit(2, dtype=pl.Int64), pl.col("a")),
    ],
)
def test_join_literal_key(engine: pl.GPUEngine, left, right, left_on, right_on):
    q = left.join(right, left_on=left_on, right_on=right_on, how="inner")
    assert_gpu_result_equal(q, engine=engine, check_row_order=False)


@pytest.mark.parametrize(
    "conditions",
    [
        [pl.col("a") < pl.col("a_right")],
        [
            pl.col("a_right") <= pl.col("a") * 2,
            pl.col("a_right") <= 2 * pl.col("a"),
        ],
        pytest.param(
            [pl.col("b") * 2 > pl.col("a_right"), pl.col("a") == pl.col("c_right")],
            marks=FUSED_PREDICATE_XFAIL,
        ),
        [pl.col("b") * 2 <= pl.col("a_right"), pl.col("a") < pl.col("c_right")],
        [pl.col("b") <= pl.col("a_right") * 7, pl.col("a") < pl.col("d") * 2],
    ],
)
@pytest.mark.parametrize("zlice", [None, (0, 5)])
@pytest.mark.skip_on_streaming_engine(
    "ConditionalJoin not supported for multiple partitions"
)
def test_join_where(engine: pl.GPUEngine, left, right, conditions, zlice):
    q = left.join_where(right, *conditions)

    assert_gpu_result_equal(q, engine=engine, check_row_order=False)

    if zlice is not None:
        q_len = q.slice(*zlice).select(pl.len())
        # Can't compare result, since row order is not guaranteed and
        # therefore we only check the length

        assert_gpu_result_equal(q_len, engine=engine)


def test_cross_join_empty_right_table(engine: pl.GPUEngine):
    a = pl.LazyFrame({"a": [1, 2, 3], "x": [7, 2, 1]})
    b = pl.LazyFrame({"b": [2, 2, 2], "x": [7, 1, 3]})

    q = a.join(b, how="cross").filter(
        (pl.col("a") == pl.col("a")) & (pl.col("b") < pl.col("b"))
    )

    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize("maintain_order", ["left_right", "right_left"])
@pytest.mark.parametrize("how", ["inner", "full"])
def test_join_maintain_order_inner_full(
    engine: pl.GPUEngine, left, right, how, maintain_order, nulls_equal
):
    q = left.join(
        right, on="a", how=how, nulls_equal=nulls_equal, maintain_order=maintain_order
    )
    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize("maintain_order", ["left", "left_right"])
def test_join_maintain_order_left(
    engine: pl.GPUEngine, left, right, maintain_order, nulls_equal
):
    q = left.join(
        right,
        on="a",
        how="left",
        nulls_equal=nulls_equal,
        maintain_order=maintain_order,
    )
    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize("maintain_order", ["right", "right_left"])
def test_join_maintain_order_right(
    engine: pl.GPUEngine, left, right, maintain_order, nulls_equal
):
    q = left.join(
        right,
        on="a",
        how="right",
        nulls_equal=nulls_equal,
        maintain_order=maintain_order,
    )
    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize("maintain_order", ["left_right", "right_left"])
@pytest.mark.parametrize("join_expr", [pl.col("a"), ["c", "a"]])
@pytest.mark.parametrize("how", ["inner", "full"])
def test_join_maintain_order_multiple_keys(
    engine: pl.GPUEngine, left, right, how, join_expr, maintain_order
):
    q = left.join(right, on=join_expr, how=how, maintain_order=maintain_order)
    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize(
    "maintain_order,how",
    [
        ("left", "left"),
        ("left_right", "left"),
        ("right", "right"),
        ("right_left", "right"),
        ("left_right", "full"),
        ("right_left", "full"),
    ],
)
def test_join_maintain_order_with_coalesce(
    engine: pl.GPUEngine, left, right, maintain_order, how
):
    q = left.join(right, on="a", how=how, coalesce=True, maintain_order=maintain_order)
    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize(
    "maintain_order,how,zlice",
    [
        ("left_right", "inner", (0, 3)),
        ("right_left", "inner", (1, 3)),
        ("left_right", "full", (0, 4)),
        ("right_left", "full", (2, 3)),
    ],
)
def test_join_maintain_order_with_slice(
    engine: pl.GPUEngine, left, right, maintain_order, how, zlice
):
    # Need to disable slice pushdown to make the test deterministic. We want to materialize
    # the full join result and then slice
    q = left.join(right, on="a", how=how, maintain_order=maintain_order).slice(*zlice)
    assert_gpu_result_equal(
        q,
        engine=engine,
        collect_kwargs={"optimizations": pl.QueryOptFlags(slice_pushdown=False)},
    )


@pytest.mark.parametrize(
    "expr",
    [
        pl.col("foo") > pl.col("bar"),
        pl.col("foo") >= pl.col("bar"),
        pl.col("foo") < pl.col("bar"),
        pl.col("foo") <= pl.col("bar"),
        pl.col("foo") == pl.col("bar"),
        pytest.param(
            pl.col("foo") != pl.col("bar"),
            marks=pytest.mark.xfail(
                POLARS_VERSION_LT_21,
                reason="Polars 2.0 plans this as a nested loop join, which its visitor does not expose",
            ),
        ),
    ],
)
@pytest.mark.parametrize(
    "left_dtype,right_dtype",
    [
        (pl.Decimal(15, 2), pl.Decimal(15, 2)),
        pytest.param(
            pl.Decimal(15, 4),
            pl.Decimal(15, 2),
            marks=MISMATCHED_DECIMAL_SCALE_XFAIL,
        ),
        pytest.param(
            pl.Decimal(15, 2),
            pl.Decimal(15, 4),
            marks=MISMATCHED_DECIMAL_SCALE_XFAIL,
        ),
        (pl.Decimal(15, 2), pl.Float32),
        (pl.Decimal(15, 2), pl.Float64),
    ],
)
@pytest.mark.skip_on_streaming_engine(
    "ConditionalJoin not supported for multiple partitions"
)
def test_cross_join_filter_with_decimals(
    engine: pl.GPUEngine, expr, left_dtype, right_dtype
):
    left = pl.LazyFrame(
        {
            "foo": [Decimal("1.00"), Decimal("2.50"), Decimal("3.00")],
            "foo1": [10, 20, 30],
        },
        schema={"foo": left_dtype, "foo1": pl.Int64},
    )

    if isinstance(right_dtype, pl.Decimal):
        right = pl.LazyFrame(
            {
                "bar": [Decimal("2").scaleb(-right_dtype.scale)],
                "foo1": ["x"],
            },
            schema={"bar": right_dtype, "foo1": pl.String},
        )
    else:
        right = pl.LazyFrame(
            {"bar": [2.0], "foo1": ["x"]},
            schema={"bar": right_dtype, "foo1": pl.String},
        )

    q = left.join(right, how="cross").filter(expr)

    assert_gpu_result_equal(q, engine=engine, check_row_order=False)


@pytest.mark.parametrize(
    "expr",
    [
        pl.col("foo") > pl.col("bar"),
        pl.col("foo") >= pl.col("bar"),
        pl.col("foo") < pl.col("bar"),
        pl.col("foo") <= pl.col("bar"),
    ],
)
@pytest.mark.parametrize("threshold", [2.499, 2.501])
@pytest.mark.parametrize("right_dtype", [pl.Float32, pl.Float64])
@pytest.mark.skip_on_streaming_engine(
    "ConditionalJoin not supported for multiple partitions"
)
def test_cross_join_filter_decimal_float_finer_than_scale(
    engine: pl.GPUEngine, expr, threshold, right_dtype
):
    left = pl.LazyFrame(
        {"foo": [Decimal("2.49"), Decimal("2.50"), Decimal("2.51")]},
        schema={"foo": pl.Decimal(15, 2)},
    )
    right = pl.LazyFrame({"bar": [threshold]}, schema={"bar": right_dtype})

    q = left.join(right, how="cross").filter(expr)

    assert_gpu_result_equal(q, engine=engine, check_row_order=False)


@MISMATCHED_DECIMAL_SCALE_XFAIL
@pytest.mark.skip_on_streaming_engine(
    "ConditionalJoin not supported for multiple partitions"
)
def test_cross_join_filter_decimal_float_and_decimal_conditions(engine: pl.GPUEngine):
    left = pl.LazyFrame(
        {"foo": [Decimal("2.49"), Decimal("2.50"), Decimal("2.51")]},
        schema={"foo": pl.Decimal(15, 2)},
    )
    right = pl.LazyFrame(
        {"bar": [2.499], "baz": [Decimal("2.5100")]},
        schema={"bar": pl.Float64, "baz": pl.Decimal(15, 4)},
    )

    q = left.join(right, how="cross").filter(
        (pl.col("foo") > pl.col("bar")) & (pl.col("foo") < pl.col("baz"))
    )

    assert_gpu_result_equal(q, engine=engine, check_row_order=False)


def test_conditional_join_predicate_pickle():
    dt = DataType(pl.Int64())
    col_left = ir_expr.ColRef(
        dt, 0, plc.expressions.TableReference.LEFT, ir_expr.Col(dt, "a")
    )
    col_right = ir_expr.ColRef(
        dt, 0, plc.expressions.TableReference.RIGHT, ir_expr.Col(dt, "a")
    )
    predicate_expr = ir_expr.BinOp(
        DataType(pl.Boolean()),
        plc.binaryop.BinaryOperator.LESS,
        col_left,
        col_right,
    )
    predicate = ConditionalJoin.Predicate(predicate_expr)
    unpickled = pickle.loads(pickle.dumps(predicate))
    assert unpickled.predicate == predicate.predicate


def test_conditional_join_cuda_context_initialized():
    # https://github.com/NVIDIA/cudf/issues/24156
    # Create a ConditionalJoin.Predicate on a thread, mimicking how our
    # cudf-polars does it when executing with a Ray or Dask engine.

    dt = DataType(pl.Int64())
    col_left = ir_expr.ColRef(
        dt, 0, plc.expressions.TableReference.LEFT, ir_expr.Col(dt, "a")
    )
    col_right = ir_expr.ColRef(
        dt, 0, plc.expressions.TableReference.RIGHT, ir_expr.Col(dt, "a")
    )
    predicate_expr = ir_expr.BinOp(
        DataType(pl.Boolean()),
        plc.binaryop.BinaryOperator.LESS,
        col_left,
        col_right,
    )

    t = threading.Thread(target=ConditionalJoin.Predicate, args=(predicate_expr,))
    t.start()
    t.join()


@pytest.mark.parametrize(
    "maintain_order", ["none", "left", "right", "left_right", "right_left"]
)
def test_cross_join_maintain_order(engine: pl.GPUEngine, maintain_order):
    left = pl.LazyFrame({"x": [0, 1, 2], "a": ["p", "q", "r"]})
    right = pl.LazyFrame({"y": [5, 6], "a": ["s", "t"]})
    q = left.join(right, how="cross", maintain_order=maintain_order)
    assert_gpu_result_equal(q, engine=engine, check_row_order=maintain_order != "none")


@pytest.mark.parametrize(
    "maintain_order", ["none", "left", "right", "left_right", "right_left"]
)
@pytest.mark.parametrize("empty", ["left", "right", "both"])
def test_cross_join_maintain_order_empty(engine: pl.GPUEngine, maintain_order, empty):
    schema = {"k": pl.Int64, "a": pl.Int64}
    left_rows = [] if empty in {"left", "both"} else [0, 1, 2]
    right_rows = [] if empty in {"right", "both"} else [5, 6]
    left = pl.LazyFrame({"k": left_rows, "a": left_rows}, schema=schema)
    right = pl.LazyFrame({"k": right_rows, "a": right_rows}, schema=schema)
    q = left.join(right, how="cross", maintain_order=maintain_order, suffix="_r")
    assert_gpu_result_equal(q, engine=engine, check_row_order=maintain_order != "none")


@pytest.mark.parametrize(
    "maintain_order", ["none", "left", "right", "left_right", "right_left"]
)
def test_cross_join_primary_sortedness(maintain_order):
    left = pl.LazyFrame({"x": [0, 1]}).set_sorted("x")
    right = pl.LazyFrame({"y": [10, 20]}).set_sorted("y")
    q = left.join(right, how="cross", maintain_order=maintain_order)
    node = Translator(q._ldf.visit(), pl.GPUEngine()).translate_ir()
    result = node.evaluate(cache={}, context=IRExecutionContext())
    swapped = maintain_order.startswith("right")
    expected = plc.types.Sorted.NO if swapped else plc.types.Sorted.YES
    assert result.column_map["x"].is_sorted == expected
    expected = plc.types.Sorted.YES if swapped else plc.types.Sorted.NO
    assert result.column_map["y"].is_sorted == expected
