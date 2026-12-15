# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from decimal import Decimal
from unittest.mock import Mock

import pytest
from packaging.version import Version

import polars as pl
from polars import _plr as plrs

from cudf_polars import callback
from cudf_polars.containers import DataType
from cudf_polars.dsl.translate import Translator, _translate_ordered_sql_rank, set_node
from cudf_polars.testing.asserts import (
    assert_gpu_result_equal,
    assert_ir_translation_raises,
)
from cudf_polars.utils.versions import POLARS_VERSION


@pytest.fixture
def frames() -> dict[str, pl.LazyFrame]:
    return {
        "t": pl.LazyFrame(
            {
                "g": [1, 1, 2, 2, 3],
                "v": [1, None, None, None, 5],
                "s": ["a", "b", "c", "d", "e"],
            }
        ),
        "u": pl.LazyFrame({"k": [1, 2, 3], "w": [10, 20, 30]}),
    }


def sql(frames: dict[str, pl.LazyFrame], query: str) -> pl.LazyFrame:
    return pl.SQLContext(frames).execute(query)


@pytest.mark.parametrize(
    "query",
    [
        "SELECT SUM(v) AS s FROM t WHERE g = 2",
        "SELECT SUM(v) AS s FROM t WHERE g = 4",
        "SELECT g, SUM(v) AS s, TOTAL(v) AS tot FROM t GROUP BY g ORDER BY g",
        "SELECT g, SUM(v) OVER (PARTITION BY g) AS s FROM t ORDER BY g, s",
    ],
)
def test_sum_is_null_on_empty(engine: pl.GPUEngine, frames, query):
    assert_gpu_result_equal(sql(frames, query), engine=engine)


def test_scalar_subquery_is_broadcast(engine: pl.GPUEngine, frames):
    q = sql(
        frames,
        "SELECT g FROM t GROUP BY g HAVING SUM(g) > (SELECT AVG(w) / 10 FROM u) ORDER BY g",
    )
    assert_gpu_result_equal(q, engine=engine)


def test_union_all_with_null_string_key(engine: pl.GPUEngine):
    t = pl.LazyFrame({"g": ["x", "x", "y"], "v": [1.0, 2.0, 3.0]})
    q = sql(
        {"t": t},
        "SELECT g, AVG(v) AS m FROM t GROUP BY g "
        "UNION ALL SELECT NULL AS g, AVG(v) AS m FROM t",
    )
    assert_gpu_result_equal(q, engine=engine, check_row_order=False)


def test_left_join_on_constant_key(engine: pl.GPUEngine, frames):
    q = sql(frames, "SELECT g, k FROM t LEFT JOIN u ON w > 15 ORDER BY g, k")
    assert_gpu_result_equal(q, engine=engine)


def test_left_join_with_hidden_predicate_raises(engine: pl.GPUEngine, frames):
    q = sql(frames, "SELECT g, k FROM t LEFT JOIN u ON g = k AND v > 0")
    assert_ir_translation_raises(q, engine, NotImplementedError)


def test_array_literal(engine: pl.GPUEngine, frames):
    q = sql(frames, "SELECT ARRAY[1, 2] AS a FROM u")
    assert_gpu_result_equal(q, engine=engine)


def test_null_list_literal_raises(engine: pl.GPUEngine):
    q = pl.LazyFrame({"a": [1, 2]}).with_columns(pl.lit([None]).alias("b"))
    assert_ir_translation_raises(q, engine, NotImplementedError)


def test_string_slice_float_length_raises(engine: pl.GPUEngine, frames):
    q = sql(frames, "SELECT SUBSTR(s, 1, 1.5) AS x FROM t")
    assert_ir_translation_raises(q, engine, NotImplementedError)


def test_over_fill_null_of_cumulative_raises(engine: pl.GPUEngine):
    q = pl.LazyFrame({"g": [1, 1, 1], "o": [3, 1, 2], "v": [None, 5, 3]}).select(
        pl.col("v").cum_min().fill_null(strategy="forward").over("g", order_by="o")
    )
    assert_ir_translation_raises(q, engine, NotImplementedError)


def _with_rank_order(visitor, keys, descending, nulls_last, *, propagate_nulls=False):
    """Supply the row-encoding node that older Polars visitors keep private."""
    (projection,) = visitor.get_exprs()
    window = visitor.view_expression(projection.node)
    assert isinstance(window, plrs._expr_nodes.Window)
    assert window.order_by is not None
    (source,) = visitor.get_inputs()
    with set_node(visitor, source):
        inputs, _ = visitor.add_expressions([key._pyexpr for key in keys])
    order = Mock(
        spec=plrs._expr_nodes.Function,
        input=inputs,
        function_data=(
            "row_encode_ordered",
            descending,
            nulls_last,
            "always_binary_offset",
            None,
            propagate_nulls,
        ),
    )

    def view_expression(node):
        if node == window.order_by:
            return order
        return visitor.view_expression(node)

    wrapped = Mock(wraps=visitor)
    wrapped.view_expression.side_effect = view_expression
    return wrapped, window


@pytest.mark.parametrize("method", ["rank", "dense_rank"])
@pytest.mark.parametrize(
    "keys, descending, nulls_last",
    [
        (("a", "b"), (False, False), (True, True)),
        (("a", "b"), (True, False), (False, True)),
        (("a + 1", "b", "c"), (True, True, False), (True, False, True)),
    ],
)
@pytest.mark.parametrize("empty", [False, True])
def test_rank_over_multiple_order_keys(
    engine: pl.GPUEngine, monkeypatch, method, keys, descending, nulls_last, empty
):
    frame = pl.LazyFrame(
        {
            "g": [1, 1, None, 1, 1, None, 1, 1, 1, 2, 1],
            "a": [2, 1, None, 1, 1, None, 1, None, 2, 1, 1],
            "b": ["x", "x", None, "y", "x", None, None, "z", "x", "x", "x"],
            "c": [1, 2, 1, 0, 2, 0, 2, 2, 2, 1, 2],
        },
        schema_overrides={"a": pl.Int32},
    )
    if empty:
        frame = frame.head(0)
    if Version("2.2.0") > POLARS_VERSION:
        # Exercise the real SQL peer expression and GPU execution while supplying
        # only the ordering metadata that the installed visitor cannot expose.
        def make_translator(visitor, engine):
            wrapped, _ = _with_rank_order(
                visitor, [pl.sql_expr(key) for key in keys], descending, nulls_last
            )
            return Translator(wrapped, engine)

        monkeypatch.setattr(callback, "Translator", make_translator)

    order = ", ".join(
        f"{key} {'DESC' if desc else 'ASC'} NULLS {'LAST' if last else 'FIRST'}"
        for key, desc, last in zip(keys, descending, nulls_last, strict=True)
    )
    q = frame.sql(
        f"SELECT {method}() OVER (PARTITION BY g ORDER BY {order}) AS r FROM self"
    )
    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize(
    "invalid", ["null_metadata", "non_pointwise", "body", "peer_key", "index"]
)
def test_rank_declines_other_ordered_scans(in_memory_engine, invalid):
    frame = pl.LazyFrame({"g": [1, 1, 2], "a": [2, 1, 2], "b": [3, 1, 3]})
    a, b = pl.col("a"), pl.col("b")
    index = pl.int_range(0, pl.len())
    first = (
        (index == (1 if invalid == "index" else 0))
        | a.ne_missing(a.shift(2 if invalid == "peer_key" else 1))
        | b.ne_missing(b.shift(1))
    )
    scan = (
        pl.when(a > 1).then(a).otherwise(-1).cum_sum()
        if invalid == "body"
        else first.cast(pl.Int64).cum_sum()
    )
    q = frame.select(scan.over("g", order_by=["a", "b"]).alias("r"))
    visitor, window = _with_rank_order(
        q._ldf.visit(),
        [a.max() if invalid == "non_pointwise" else a, b],
        (False, False),
        (False, False),
        propagate_nulls=invalid == "null_metadata",
    )
    translator = Translator(visitor, in_memory_engine)
    schema = {name: DataType(dtype) for name, dtype in frame.collect_schema().items()}
    (source,) = visitor.get_inputs()
    with set_node(visitor, source):
        assert (
            _translate_ordered_sql_rank(
                window, translator, DataType(pl.Int64()), schema
            )
            is None
        )
    assert not translator.errors


@pytest.mark.parametrize(
    "query",
    [
        "SELECT price * (1 - discount) AS revenue FROM self",
        "SELECT price * discount AS x, price * price * discount AS y FROM self",
    ],
)
def test_decimal_mul(engine: pl.GPUEngine, query):
    q = pl.LazyFrame(
        {
            "price": [Decimal("10.00"), Decimal("20.00"), None],
            "discount": [Decimal("0.05"), Decimal("0.10"), Decimal("0.15")],
        },
        schema={"price": pl.Decimal(15, 2), "discount": pl.Decimal(15, 2)},
    ).sql(query)
    assert_gpu_result_equal(q, engine=engine)
