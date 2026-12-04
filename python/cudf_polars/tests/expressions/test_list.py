# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from typing import Any

import pytest

import polars as pl

from cudf_polars.containers import DataType
from cudf_polars.dsl.expressions.base import Col
from cudf_polars.dsl.expressions.list import ListFunction
from cudf_polars.testing.asserts import (
    assert_gpu_result_equal,
    assert_ir_translation_raises,
)


@pytest.mark.parametrize("inner", [pl.Int64, pl.String])
def test_list_len(engine: pl.GPUEngine, inner: pl.DataType) -> None:
    lf = pl.LazyFrame(
        {"a": pl.Series([[1, 2, 2], [None, 3], [], None, [5]]).cast(pl.List(inner))}
    )
    q = lf.select(pl.col("a").list.len())
    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize("inner", ["list", "struct"])
def test_list_len_nested(engine: pl.GPUEngine, inner: str) -> None:
    data: list[object]
    if inner == "list":
        data = [[[1], [2, 3]], None, [], [None]]
    else:
        data = [[{"x": 1}], None, [], [None, {"x": 2}]]
    lf = pl.LazyFrame({"a": data})
    q = lf.select(pl.col("a").list.len())
    assert_gpu_result_equal(q, engine=engine)


def test_list_len_empty(engine: pl.GPUEngine) -> None:
    lf = pl.LazyFrame({"a": pl.Series([], dtype=pl.List(pl.Int64))})
    q = lf.select(pl.col("a").list.len())
    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize("inner", [pl.Int64, pl.String])
@pytest.mark.parametrize("how", ["slice", "tail"])
def test_list_len_sliced(
    engine: pl.GPUEngine, inner: pl.DataType, how: str, *, with_nulls: bool
) -> None:
    null_list = None if with_nulls else [6, 7]
    a = pl.Series([[1, 2, 2], [None, 3], [], null_list, [5]]).cast(pl.List(inner))
    lf = pl.LazyFrame({"k": [4, 3, 2, 1, 0], "a": a}).sort("k")
    lf = lf.slice(1, 3) if how == "slice" else lf.tail(3)
    q = lf.select(pl.col("a").list.len())
    assert_gpu_result_equal(q, engine=engine)


def test_list_len_group_by(engine: pl.GPUEngine) -> None:
    lf = pl.LazyFrame(
        {"k": [1, 1, 2, 2, 3], "a": [[1, 2, 2], [None, 3], [], None, [5]]}
    )
    q = lf.group_by("k", maintain_order=True).agg(pl.col("a").list.len())
    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize("values", [[1, 2, 3], [[1], None, [2, 3]]])
def test_list_len_implode_in_agg_not_supported(
    in_memory_engine: pl.GPUEngine, values: list
) -> None:
    lf = pl.LazyFrame({"k": [1, 1, 2], "a": values})
    q = lf.group_by("k").agg(pl.col("a").implode().list.len())
    assert_ir_translation_raises(q, in_memory_engine, NotImplementedError)


def test_list_len_wrapped_implode_in_agg_not_supported(
    in_memory_engine: pl.GPUEngine,
) -> None:
    lf = pl.LazyFrame({"k": [1, 1, 2], "a": [1, 2, 3]})
    q = lf.group_by("k").agg(pl.col("a").implode().fill_null([0]).list.len())
    assert_ir_translation_raises(q, in_memory_engine, NotImplementedError)


@pytest.mark.parametrize("how", ["group_by", "rolling"])
def test_list_len_literal_in_agg_not_supported(
    in_memory_engine: pl.GPUEngine, how: str
) -> None:
    lf = pl.LazyFrame({"k": [1, 1, 2], "i": [1, 2, 3]})
    expr = pl.lit([10, 20]).list.len()
    if how == "group_by":
        q = lf.group_by("k", maintain_order=True).agg(expr)
    else:
        q = lf.rolling("i", period="2i").agg(expr)
    assert_ir_translation_raises(q, in_memory_engine, NotImplementedError)


def test_list_len_literal(engine: pl.GPUEngine) -> None:
    lf = pl.LazyFrame({"a": [1, 2, 3]})
    q = lf.select(pl.col("a"), pl.lit([1, 2]).list.len())
    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize("nulls_equal", [False, True])
@pytest.mark.parametrize(
    "search", ["literal", "column", "literal_list", "null_literal"]
)
def test_list_contains(engine: pl.GPUEngine, *, nulls_equal: bool, search: str) -> None:
    lf = pl.LazyFrame(
        {
            "a": [[1, None], [], None, [2], [None], [1, 2], [3], [None], []],
            "b": [None, None, 1, 2, None, 2, 4, 1, None],
        }
    )
    if search == "literal":
        expr = pl.col("a").list.contains(1, nulls_equal=nulls_equal)
    elif search == "column":
        expr = pl.col("a").list.contains(pl.col("b"), nulls_equal=nulls_equal)
    elif search == "null_literal":
        expr = pl.col("a").list.contains(None, nulls_equal=nulls_equal)
    else:
        expr = pl.lit([1, None]).list.contains(pl.col("b"), nulls_equal=nulls_equal)
    assert_gpu_result_equal(lf.select(expr), engine=engine)


@pytest.mark.parametrize(
    "values, dtype, search",
    [
        ([[1.0, float("nan")], [float("nan")], []], pl.List(pl.Float64), float("nan")),
        ([["a", "b"], [], ["c"]], pl.List(pl.String), "b"),
        ([[[1], [2]], [], [[3]]], pl.List(pl.List(pl.Int64)), [2]),
    ],
)
def test_list_contains_types(
    engine: pl.GPUEngine,
    values: list,
    dtype: pl.DataType,
    search: Any,
) -> None:
    lf = pl.LazyFrame({"a": pl.Series(values, dtype=dtype)})
    assert_gpu_result_equal(lf.select(pl.col("a").list.contains(search)), engine=engine)


def test_list_contains_struct_column(engine: pl.GPUEngine) -> None:
    inner = pl.Struct({"x": pl.Int64})
    lf = pl.LazyFrame(
        {
            "a": pl.Series([[{"x": 1}], [], [{"x": 2}, None]], dtype=pl.List(inner)),
            "b": pl.Series([{"x": 1}, {"x": 1}, {"x": 2}], dtype=inner),
        }
    )
    assert_gpu_result_equal(
        lf.select(pl.col("a").list.contains(pl.col("b"))), engine=engine
    )


@pytest.mark.parametrize("nulls_equal", [False, True])
def test_list_contains_null_scalar_list(
    engine: pl.GPUEngine, *, nulls_equal: bool
) -> None:
    lf = pl.LazyFrame({"key": [1, 2, None]})
    expr = pl.lit(None, dtype=pl.List(pl.Int64)).list.contains(
        pl.col("key"), nulls_equal=nulls_equal
    )
    assert_gpu_result_equal(lf.select(expr), engine=engine)


@pytest.mark.parametrize("how", ["slice", "tail"])
def test_list_contains_sliced(engine: pl.GPUEngine, how: str) -> None:
    lf = pl.LazyFrame({"k": range(9), "a": [[i, i + 1] for i in range(9)]})
    lf = lf.sort("k", descending=True)
    lf = lf.slice(1, 6) if how == "slice" else lf.tail(6)
    assert_gpu_result_equal(lf.select(pl.col("a").list.contains(5)), engine=engine)


def test_list_contains_empty(engine: pl.GPUEngine) -> None:
    lf = pl.LazyFrame({"a": pl.Series([], dtype=pl.List(pl.Int64))})
    assert_gpu_result_equal(lf.select(pl.col("a").list.contains(1)), engine=engine)


def test_list_contains_group_by(engine: pl.GPUEngine) -> None:
    lf = pl.LazyFrame({"k": [1, 1, 2, 2, 3], "a": [[1], [2], [1, 2], [], None]})
    q = lf.group_by("k", maintain_order=True).agg(pl.col("a").list.contains(1))
    assert_gpu_result_equal(q, engine=engine)


def test_list_contains_implode_in_agg_not_supported(
    in_memory_engine: pl.GPUEngine,
) -> None:
    lf = pl.LazyFrame({"k": [1, 1, 2], "a": [1, 2, 3]})
    q = lf.group_by("k").agg(pl.col("a").implode().list.contains(1))
    assert_ir_translation_raises(q, in_memory_engine, NotImplementedError)


def test_list_contains_literal_in_agg_not_supported(
    in_memory_engine: pl.GPUEngine,
) -> None:
    lf = pl.LazyFrame({"k": [1, 1, 2], "i": [1, 2, 3]})
    q = lf.group_by("k").agg(pl.lit([1, 2]).list.contains(1))
    assert_ir_translation_raises(q, in_memory_engine, NotImplementedError)


def test_list_contains_unsupported_dtypes() -> None:
    int_dtype = DataType(pl.Int64())
    list_dtype = DataType(pl.List(pl.Int64()))
    string_dtype = DataType(pl.String())
    with pytest.raises(NotImplementedError, match="requires a list input"):
        ListFunction(
            DataType(pl.Boolean()),
            ListFunction.Name.Contains,
            (False,),
            Col(int_dtype, "a"),
            Col(int_dtype, "b"),
        )
    with pytest.raises(NotImplementedError, match="search key to match"):
        ListFunction(
            DataType(pl.Boolean()),
            ListFunction.Name.Contains,
            (False,),
            Col(list_dtype, "a"),
            Col(string_dtype, "b"),
        )


def test_list_function_not_supported(in_memory_engine: pl.GPUEngine) -> None:
    lf = pl.LazyFrame({"a": [[1, 2], None]})
    q = lf.select(pl.col("a").list.sample(n=1, seed=0))
    assert_ir_translation_raises(q, in_memory_engine, NotImplementedError)
