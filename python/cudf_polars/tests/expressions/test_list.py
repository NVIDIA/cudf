# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
from typing import Any

import pytest

import polars as pl
from polars.testing import assert_frame_equal

from cudf_polars.testing.asserts import (
    assert_gpu_result_equal,
    assert_ir_translation_raises,
)
from cudf_polars.testing.engine_utils import is_streaming_engine
from cudf_polars.utils.versions import POLARS_VERSION_LT_21


@pytest.mark.skipif(POLARS_VERSION_LT_21, reason="pl.list requires Polars 2.1+")
def test_as_list_issue_example(engine: pl.GPUEngine) -> None:
    lf = pl.LazyFrame({"a": [7, -7, 5, 10, 11], "b": [2, 2, -3, 4, -6]})
    assert_gpu_result_equal(lf.select(pl.list("a", "b")), engine=engine)


@pytest.mark.skipif(POLARS_VERSION_LT_21, reason="pl.list requires Polars 2.1+")
def test_as_list_single_input(engine: pl.GPUEngine) -> None:
    lf = pl.LazyFrame({"a": [1, 2, 3]})
    assert_gpu_result_equal(lf.select(pl.list("a")), engine=engine)


@pytest.mark.skipif(POLARS_VERSION_LT_21, reason="pl.list requires Polars 2.1+")
@pytest.mark.parametrize(
    "values",
    [[1, 2, 3], [1, None, 3], [None, None, None]],
)
def test_as_list_coerces_inputs(engine: pl.GPUEngine, values: list[int | None]) -> None:
    lf = pl.LazyFrame({"a": pl.Series(values, dtype=pl.Int64), "b": [1.5, 2.5, 3.5]})
    assert_gpu_result_equal(lf.select(pl.list("a", "b")), engine=engine)


@pytest.mark.skipif(POLARS_VERSION_LT_21, reason="pl.list requires Polars 2.1+")
@pytest.mark.parametrize(
    "values",
    [[1, None, 3], [None, None, None]],
)
def test_as_list_null_elements(engine: pl.GPUEngine, values: list[int | None]) -> None:
    lf = pl.LazyFrame(
        {
            "a": pl.Series(values, dtype=pl.Int64),
            "b": [4, 5, 6],
        }
    )
    assert_gpu_result_equal(lf.select(pl.list("a", "b")), engine=engine)


@pytest.mark.skipif(POLARS_VERSION_LT_21, reason="pl.list requires Polars 2.1+")
@pytest.mark.parametrize("how", ["empty", "sliced"])
def test_as_list_empty_and_sliced(engine: pl.GPUEngine, how: str) -> None:
    if how == "empty":
        lf = pl.LazyFrame({"a": pl.Series([], dtype=pl.Int64)})
    else:
        lf = pl.LazyFrame({"a": [0, 1, 2, 3, 4]}).slice(1, 3)
    assert_gpu_result_equal(lf.select(pl.list("a")), engine=engine)


@pytest.mark.skipif(POLARS_VERSION_LT_21, reason="pl.list requires Polars 2.1+")
@pytest.mark.parametrize(
    "values",
    [
        ([[1, 2], None, []], [[3], [4, 5], None]),
        ([{"x": 1}, None, {"x": 3}], [{"x": 4}, {"x": 5}, None]),
    ],
)
def test_as_list_nested_inputs(engine: pl.GPUEngine, values: tuple[list, list]) -> None:
    lf = pl.LazyFrame({"a": values[0], "b": values[1]})
    assert_gpu_result_equal(lf.select(pl.list("a", "b")), engine=engine)


@pytest.mark.skipif(POLARS_VERSION_LT_21, reason="pl.list requires Polars 2.1+")
@pytest.mark.parametrize(
    "values",
    [
        ([[1], [2]], [[1.5], [2.5]]),
        ([{"x": 1}, {"x": 2}], [{"y": 1}, {"y": 2}]),
    ],
)
def test_as_list_rejects_nested_coercion(
    in_memory_engine: pl.GPUEngine, values: tuple[list, list]
) -> None:
    lf = pl.LazyFrame({"a": values[0], "b": values[1]})
    assert_ir_translation_raises(
        lf.select(pl.list("a", "b")), in_memory_engine, NotImplementedError
    )


@pytest.mark.skipif(POLARS_VERSION_LT_21, reason="pl.list requires Polars 2.1+")
def test_as_list_rejects_float_to_string_coercion(
    in_memory_engine: pl.GPUEngine,
) -> None:
    lf = pl.LazyFrame({"a": [1e-10], "b": ["x"]})
    assert_ir_translation_raises(
        lf.select(pl.list("a", "b")), in_memory_engine, NotImplementedError
    )


@pytest.mark.skipif(POLARS_VERSION_LT_21, reason="pl.list requires Polars 2.1+")
@pytest.mark.parametrize(
    "values, dtypes",
    [
        (
            [date(2020, 1, 1)],
            [pl.Date, pl.String],
        ),
        (
            [datetime(2020, 1, 1)],
            [pl.Datetime("us"), pl.String],
        ),
    ],
)
def test_as_list_rejects_temporal_to_string_coercion(
    in_memory_engine: pl.GPUEngine,
    values: list[date] | list[datetime],
    dtypes: list[pl.DataType],
) -> None:
    lf = pl.LazyFrame(
        {
            "a": pl.Series(values, dtype=dtypes[0]),
            "b": pl.Series(["x"], dtype=dtypes[1]),
        }
    )
    assert_ir_translation_raises(
        lf.select(pl.list("a", "b")), in_memory_engine, NotImplementedError
    )


@pytest.mark.skipif(POLARS_VERSION_LT_21, reason="pl.list requires Polars 2.1+")
def test_as_list_scalar_broadcast(engine: pl.GPUEngine) -> None:
    lf = pl.LazyFrame({"a": [1, 2, 3, 4, 5]})
    assert_gpu_result_equal(lf.select(pl.list(pl.col("a"), pl.lit(9))), engine=engine)
    query = lf.select(pl.list(pl.lit(9), pl.col("a")).alias("result"))
    expected = pl.DataFrame({"result": [[9, 1], [9, 2], [9, 3], [9, 4], [9, 5]]})
    assert_frame_equal(query.collect(engine=engine), expected)


@pytest.mark.skipif(POLARS_VERSION_LT_21, reason="pl.list requires Polars 2.1+")
def test_as_list_scalar_only(engine: pl.GPUEngine) -> None:
    lf = pl.LazyFrame({"a": [1, 2, 3]})
    assert_gpu_result_equal(lf.select(pl.list(pl.lit(1), pl.lit(2))), engine=engine)
    assert_gpu_result_equal(
        lf.with_columns(result=pl.list(pl.lit(1), pl.lit(2))), engine=engine
    )


@pytest.mark.skipif(POLARS_VERSION_LT_21, reason="pl.list requires Polars 2.1+")
def test_as_list_reduction_scalar(engine: pl.GPUEngine) -> None:
    lf = pl.LazyFrame({"a": [1, 2, 3, 4, 5], "b": [10, 20, 30, 40, 50]})
    assert_gpu_result_equal(lf.select(pl.list("b", pl.col("a").sum())), engine=engine)


@pytest.mark.skipif(POLARS_VERSION_LT_21, reason="pl.list requires Polars 2.1+")
def test_as_list_leading_reduction_broadcast(engine: pl.GPUEngine) -> None:
    lf = pl.LazyFrame({"a": [1, 2, 3, 4, 5], "b": [10, 20, 30, 40, 50]})
    query = lf.select(pl.list(pl.col("a").sum(), "b").alias("result"))
    expected = pl.DataFrame(
        {"result": [[15, 10], [15, 20], [15, 30], [15, 40], [15, 50]]}
    )
    assert_frame_equal(query.collect(engine=engine), expected)


@pytest.mark.skipif(POLARS_VERSION_LT_21, reason="pl.list requires Polars 2.1+")
def test_as_list_mismatched_lengths_raises(engine: pl.GPUEngine) -> None:
    lf = pl.LazyFrame({"a": [1, 2, 3, 4, 5], "b": [10, 20, 30, 40, 50]})
    query = lf.select(pl.list(pl.col("a").head(2), "b"))
    if is_streaming_engine(engine):
        with pytest.RaisesGroup(pl.exceptions.ShapeError):
            query.collect(engine=engine)
    else:
        with pytest.raises(pl.exceptions.ShapeError):
            query.collect(engine=engine)


@pytest.mark.skipif(POLARS_VERSION_LT_21, reason="pl.list requires Polars 2.1+")
def test_as_list_rejects_decimal_coercion(in_memory_engine: pl.GPUEngine) -> None:
    lf = pl.LazyFrame(
        {
            "a": pl.Series(["9" * 38], dtype=pl.Decimal(38, 0)),
            "b": pl.Series(["0.1"], dtype=pl.Decimal(38, 1)),
        }
    )
    assert_ir_translation_raises(
        lf.select(pl.list("a", "b")), in_memory_engine, NotImplementedError
    )


@pytest.mark.skipif(POLARS_VERSION_LT_21, reason="pl.list requires Polars 2.1+")
def test_as_list_rejects_duration_coercion(in_memory_engine: pl.GPUEngine) -> None:
    lf = pl.LazyFrame(
        {
            "a": pl.Series([-1001], dtype=pl.Duration("us")),
            "b": pl.Series([0], dtype=pl.Duration("ms")),
        }
    )
    assert_ir_translation_raises(
        lf.select(pl.list("a", "b")), in_memory_engine, NotImplementedError
    )


@pytest.mark.skipif(POLARS_VERSION_LT_21, reason="pl.list requires Polars 2.1+")
@pytest.mark.parametrize("timestamp_dtype", [pl.Date, pl.Datetime("ms")])
def test_as_list_rejects_duration_timestamp_coercion(
    in_memory_engine: pl.GPUEngine, timestamp_dtype: pl.DataType
) -> None:
    lf = pl.LazyFrame(
        {
            "a": pl.Series([0], dtype=pl.Int32).cast(timestamp_dtype),
            "b": pl.Series([-1], dtype=pl.Duration("us")),
        }
    )
    assert_ir_translation_raises(
        lf.select(pl.list("a", "b")), in_memory_engine, NotImplementedError
    )


@pytest.mark.skipif(POLARS_VERSION_LT_21, reason="pl.list requires Polars 2.1+")
@pytest.mark.parametrize("source", ["date_to_datetime_ns", "uint64_to_int64"])
def test_as_list_rejects_overflowing_coercion(
    in_memory_engine: pl.GPUEngine, source: str
) -> None:
    if source == "date_to_datetime_ns":
        other = pl.Series([0], dtype=pl.Datetime("ns"))
    else:
        other = pl.Series([2**63], dtype=pl.UInt64)
    lf = pl.LazyFrame({"a": [date(2500, 1, 1)], "b": other})
    assert_ir_translation_raises(
        lf.select(pl.list("a", "b")), in_memory_engine, NotImplementedError
    )


@pytest.mark.skipif(POLARS_VERSION_LT_21, reason="pl.list requires Polars 2.1+")
@pytest.mark.parametrize(
    "dtypes",
    [
        (pl.Date, pl.Datetime("ms")),
        (pl.Datetime("ns"), pl.Datetime("ms")),
        (pl.Date, pl.Int32),
    ],
)
def test_as_list_temporal_coercion(
    engine: pl.GPUEngine, dtypes: tuple[pl.DataType, pl.DataType]
) -> None:
    lf = pl.LazyFrame(
        {
            "a": pl.Series([-1, None, 1], dtype=pl.Int32).cast(dtypes[0]),
            "b": pl.Series([-1, 0, 1], dtype=pl.Int32).cast(dtypes[1]),
        }
    )
    assert_gpu_result_equal(lf.select(pl.list("a", "b")), engine=engine)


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


def test_list_contains_decimal_scale_mismatch(in_memory_engine: pl.GPUEngine) -> None:
    lf = pl.LazyFrame(
        {
            "a": pl.Series(
                [[Decimal("1.23")], [Decimal("4.56")]],
                dtype=pl.List(pl.Decimal(10, 2)),
            ),
            "key": pl.Series(
                [Decimal("1.230"), Decimal("4.560")], dtype=pl.Decimal(12, 3)
            ),
        }
    )
    q = lf.select(pl.col("a").list.contains(pl.col("key")))
    q.collect()
    assert_ir_translation_raises(q, in_memory_engine, NotImplementedError)


def test_list_function_not_supported(in_memory_engine: pl.GPUEngine) -> None:
    lf = pl.LazyFrame({"a": [[1, 2], None]})
    q = lf.select(pl.col("a").list.sample(n=1, seed=0))
    assert_ir_translation_raises(q, in_memory_engine, NotImplementedError)
