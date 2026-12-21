# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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


def _assert_gpu_raises(
    q: pl.LazyFrame,
    engine: pl.GPUEngine,
    exc: type[Exception],
    *,
    match: str | None = None,
) -> None:
    if is_streaming_engine(engine):
        with pytest.RaisesGroup(pytest.RaisesExc(exc, match=match)):
            q.collect(engine=engine)
    else:
        with pytest.raises(exc, match=match):
            q.collect(engine=engine)


def _assert_oob_raises(
    q: pl.LazyFrame, engine: pl.GPUEngine, *, match: str = "out of bounds"
) -> None:
    with pytest.raises(pl.exceptions.ComputeError):
        q.collect(engine="in-memory")
    _assert_gpu_raises(q, engine, pl.exceptions.ComputeError, match=match)


@pytest.mark.parametrize("inner", [pl.Int64, pl.Float32, pl.Boolean])
def test_array_len(engine: pl.GPUEngine, inner: pl.DataType) -> None:
    lf = pl.LazyFrame(
        {"a": pl.Series([[1, 0, 1], [0, 1, 1], [1, 1, 0]]).cast(pl.Array(inner, 3))}
    )
    q = lf.select(pl.col("a").arr.len())
    assert_gpu_result_equal(q, engine=engine)


def test_array_len_with_inner_nulls(engine: pl.GPUEngine) -> None:
    lf = pl.LazyFrame(
        {"a": pl.Series([[1, None], [None, 2], [3, 4]], dtype=pl.Array(pl.Int64, 2))}
    )
    q = lf.select(pl.col("a").arr.len())
    assert_gpu_result_equal(q, engine=engine)


def test_array_len_with_columns(engine: pl.GPUEngine) -> None:
    lf = pl.LazyFrame(
        {
            "a": pl.Series([[1, 2], [3, 4], [5, 6]], dtype=pl.Array(pl.Int64, 2)),
            "b": [1, 2, 3],
        }
    )
    q = lf.with_columns(n=pl.col("a").arr.len() + pl.col("b"))
    assert_gpu_result_equal(q, engine=engine)


def test_array_len_empty(engine: pl.GPUEngine) -> None:
    lf = pl.LazyFrame({"a": pl.Series([], dtype=pl.Array(pl.Int64, 2))})
    q = lf.select(pl.col("a").arr.len())
    assert_gpu_result_equal(q, engine=engine)


def test_array_get_first_last(engine: pl.GPUEngine) -> None:
    lf = pl.LazyFrame(
        {
            "a": pl.Series(
                [[10, 20, 30], [40, 50, 60], [70, 80, 90]],
                dtype=pl.Array(pl.Int64, 3),
            ),
            "a_null": pl.Series(
                [[10, None, 30], None, [40, 50, None]],
                dtype=pl.Array(pl.Int64, 3),
            ),
            "f32": pl.Series(
                [[1.5, float("nan")], None, [float("inf"), -0.0]],
                dtype=pl.Array(pl.Float32, 2),
            ),
            "dec": pl.Series(
                [
                    [Decimal("1.25"), Decimal("-2.50")],
                    None,
                    [Decimal("0.00"), Decimal("3.75")],
                ],
                dtype=pl.Array(pl.Decimal(10, 2), 2),
            ),
        }
    )
    q = lf.select(
        a_first=pl.col("a").arr.first(),
        a_last=pl.col("a").arr.last(),
        a_mid=pl.col("a").arr.get(1),
        a_neg=pl.col("a").arr.get(-3),
        an_first=pl.col("a_null").arr.first(),
        an_last=pl.col("a_null").arr.last(),
        f32_last=pl.col("f32").arr.last(),
        dec_first=pl.col("dec").arr.first(),
    )
    assert_gpu_result_equal(q, engine=engine)


def test_array_get_sliced_and_filtered(engine: pl.GPUEngine) -> None:
    lf = pl.LazyFrame(
        {
            "a": pl.Series(
                [None, [10, 20], None, [30, 40], None],
                dtype=pl.Array(pl.Int64, 2),
            ),
            "dec": pl.Series(
                [
                    None,
                    [Decimal("1.25"), Decimal("-2.50")],
                    None,
                    [Decimal("0.00"), Decimal("3.75")],
                    None,
                ],
                dtype=pl.Array(pl.Decimal(10, 2), 2),
            ),
            "keep": [True, True, False, True, True],
        }
    )
    assert_gpu_result_equal(
        lf.slice(1, 3).select(f=pl.col("a").arr.first(), l=pl.col("dec").arr.last()),
        engine=engine,
    )
    assert_gpu_result_equal(
        lf.filter(pl.col("keep")).select(
            f=pl.col("a").arr.first(), l=pl.col("dec").arr.last()
        ),
        engine=engine,
    )


def test_array_get_group_by(engine: pl.GPUEngine) -> None:
    lf = pl.LazyFrame(
        {
            "a": pl.Series([[10, 20], None, [30, 40]], dtype=pl.Array(pl.Int64, 2)),
            "k": [0, 1, 0],
        }
    )
    q = lf.group_by("k").agg(pl.col("a").arr.first().sum())
    assert_gpu_result_equal(q, engine=engine, check_row_order=False)


def test_array_get_scalar_oob_and_empty(engine: pl.GPUEngine) -> None:
    lf = pl.LazyFrame(
        {
            "a": pl.Series([[10, 20], None, [30, 40]], dtype=pl.Array(pl.Int64, 2)),
            "dec": pl.Series(
                [[Decimal("1.25"), Decimal("-2.50")], None, [Decimal("0.00"), None]],
                dtype=pl.Array(pl.Decimal(10, 2), 2),
            ),
        }
    )
    q = lf.select(
        oob_hi=pl.col("a").arr.get(2, null_on_oob=True),
        oob_lo=pl.col("a").arr.get(-3, null_on_oob=True),
        oob_dec=pl.col("dec").arr.get(5, null_on_oob=True),
        lit_null=pl.col("a").arr.get(pl.lit(None, dtype=pl.Int64)),
        lit_untyped_null=pl.col("a").arr.get(pl.lit(None)),
        lit_u64_over=pl.col("a").arr.get(pl.lit((1 << 63) + 1, dtype=pl.UInt64)),
        len1_null=pl.col("a").arr.get(pl.lit(pl.Series([None], dtype=pl.Int64))),
        len1_u64_over=pl.col("a").arr.get(
            pl.lit(pl.Series([(1 << 63) + 1], dtype=pl.UInt64))
        ),
    )
    assert_gpu_result_equal(q, engine=engine)

    for bad_idx in [
        pl.lit(2, dtype=pl.Int64),
        pl.lit(-3, dtype=pl.Int64),
        pl.lit((1 << 63) - 1, dtype=pl.UInt64),
    ]:
        _assert_oob_raises(lf.select(pl.col("a").arr.get(bad_idx)), engine)

    empty = pl.LazyFrame(schema={"a": pl.Array(pl.Int64, 2), "i": pl.Int64})
    assert_gpu_result_equal(
        empty.select(
            f=pl.col("a").arr.first(),
            typed_oob=pl.col("a").arr.get(pl.lit(5, dtype=pl.Int64)),
            col=pl.col("a").arr.get("i"),
        ),
        engine=engine,
    )


def test_array_get_zero_width(in_memory_engine: pl.GPUEngine) -> None:
    # Polars' streaming IPC deserializer does not yet support zero-width arrays.
    w0 = pl.LazyFrame(
        {
            "a": pl.Series([[], None, []], dtype=pl.Array(pl.Int64, 0)),
            "i": pl.Series([0, 1, None], dtype=pl.Int64),
            "inull": pl.Series([None, None, None], dtype=pl.Int64),
        }
    )
    assert_gpu_result_equal(
        w0.select(
            f=pl.col("a").arr.first(),
            l=pl.col("a").arr.last(),
            c=pl.col("a").arr.get("i", null_on_oob=True),
        ),
        engine=in_memory_engine,
    )
    _assert_oob_raises(
        w0.select(pl.col("a").arr.get(pl.lit(0, dtype=pl.Int64))),
        in_memory_engine,
    )
    _assert_oob_raises(w0.select(pl.col("a").arr.get("i")), in_memory_engine)
    _assert_oob_raises(w0.select(pl.col("a").arr.get("inull")), in_memory_engine)


def test_array_get_column_index(engine: pl.GPUEngine) -> None:
    # 5 rows so spmd-small (max_rows_per_partition=4) splits across 2 partitions.
    lf = pl.LazyFrame(
        {
            "a": pl.Series(
                [
                    [10, 20, 30],
                    [40, 50, 60],
                    [70, 80, 90],
                    [100, 110, 120],
                    [130, 140, 150],
                ],
                dtype=pl.Array(pl.Int64, 3),
            ),
            "a_null": pl.Series(
                [[10, None, 30], None, [40, 50, 60], [70, 80, None], None],
                dtype=pl.Array(pl.Int64, 3),
            ),
            "i32": pl.Series([0, -1, 2, -3, 1], dtype=pl.Int32),
            "i32_oob": pl.Series([0, 99, -4, -3, 1], dtype=pl.Int32),
            "i8": pl.Series([-3, 1, -1, 0, 2], dtype=pl.Int8),
            "u64_ok": pl.Series([0, 2, 1, 0, 2], dtype=pl.UInt64),
            "perm_i64": pl.Series([-3, -4, -(1 << 32), 1 << 32, None], dtype=pl.Int64),
            "perm_u32": pl.Series(
                [0, (1 << 32) - 1, 2, (1 << 32) - 3, 1], dtype=pl.UInt32
            ),
            "perm_u64": pl.Series(
                [0, (1 << 63) + 1, (1 << 64) - 1, (1 << 63) - 1, 2], dtype=pl.UInt64
            ),
            "all_null": pl.Series([None, None, None, None, None], dtype=pl.Int64),
        }
    )
    q = lf.select(
        strict_i32=pl.col("a").arr.get("i32"),
        strict_i8=pl.col("a_null").arr.get("i8"),
        strict_u64=pl.col("a").arr.get("u64_ok"),
        perm_i32=pl.col("a").arr.get("i32_oob", null_on_oob=True),
        perm_i64=pl.col("a").arr.get("perm_i64", null_on_oob=True),
        perm_u32=pl.col("a").arr.get("perm_u32", null_on_oob=True),
        perm_u64=pl.col("a").arr.get("perm_u64", null_on_oob=True),
        perm_all_null=pl.col("a").arr.get("all_null", null_on_oob=True),
        len1=pl.col("a_null").arr.get(pl.lit(pl.Series([-1], dtype=pl.Int64))),
    )
    assert_gpu_result_equal(q, engine=engine)
    # Multi-row literal series forces single-partition execution; test separately
    # so the pointwise column projections above run across spmd-small partitions.
    assert_gpu_result_equal(
        lf.select(
            multi_lit=pl.col("a_null").arr.get(
                pl.lit(pl.Series([0, -1, 1, 2, -2], dtype=pl.Int64))
            )
        ),
        engine=engine,
    )
    # Single-row column index stays on the column path.
    assert_gpu_result_equal(
        lf.slice(0, 1).select(pl.col("a").arr.get("i32")),
        engine=engine,
    )


def test_array_get_computed_scalar_index(engine: pl.GPUEngine) -> None:
    # 5 rows so spmd-small splits across 2 partitions for decomposed aggs like min().
    lf = pl.LazyFrame(
        {
            "a": pl.Series(
                [[10, 20], [30, 40], [50, 60], [70, 80], [90, 100]],
                dtype=pl.Array(pl.Int64, 2),
            ),
            "i_null": pl.Series([None, 0, 1, 0, 1], dtype=pl.Int64),
            "i_valid": pl.Series([0, None, 1, 0, 1], dtype=pl.Int64),
            "i_oob": pl.Series([5, 0, 1, 0, 1], dtype=pl.Int64),
            "i_all_null": pl.Series([None, None, None, None, None], dtype=pl.Int64),
            "u64_over": pl.Series([(1 << 63) + 1, 0, 1, 0, 1], dtype=pl.UInt64),
        }
    )
    assert_gpu_result_equal(
        lf.select(
            first_null=pl.col("a").arr.get(pl.col("i_null").first()),
            first_plus_zero=pl.col("a").arr.get(pl.col("i_null").first() + 0),
            first_valid=pl.col("a").arr.get(pl.col("i_valid").first()),
            first_u64_over=pl.col("a").arr.get(pl.col("u64_over").first()),
            lit_expr_null=pl.col("a").arr.get(
                pl.lit(None, dtype=pl.Int64) + pl.lit(1, dtype=pl.Int64)
            ),
        ),
        engine=engine,
    )
    # Test decomposable aggs separately so streaming runs decompose_select on them
    # instead of falling back early on first().
    assert_gpu_result_equal(
        lf.select(min_null=pl.col("a").arr.get(pl.col("i_all_null").min())),
        engine=engine,
    )
    assert_gpu_result_equal(
        lf.select(
            perm_min_null=pl.col("a").arr.get(
                pl.col("i_all_null").min(), null_on_oob=True
            )
        ),
        engine=engine,
    )
    assert_gpu_result_equal(
        lf.slice(0, 1).select(
            one_row_first_plus_zero=pl.col("a").arr.get(pl.col("i_null").first() + 0),
        ),
        engine=engine,
    )
    _assert_oob_raises(
        lf.select(pl.col("a").arr.get(pl.col("i_oob").first())),
        engine,
    )


def test_array_get_column_index_errors(engine: pl.GPUEngine) -> None:
    lf = pl.LazyFrame(
        {
            "a_null": pl.Series(
                [[10, None, 30], None, [40, 50, 60], [70, 80, 90], [100, 110, 120]],
                dtype=pl.Array(pl.Int64, 3),
            ),
            "neg_oob": pl.Series([0, -4, 1, 2, -1], dtype=pl.Int64),
            "pos_oob_on_null": pl.Series([0, 99, -1, 0, 1], dtype=pl.Int64),
            "null_in_tail": pl.Series([0, 1, 2, -1, None], dtype=pl.Int64),
            "all_null": pl.Series([None, None, None, None, None], dtype=pl.Int64),
            "u64_over": pl.Series([0, (1 << 63) + 1, 2, 1, 0], dtype=pl.UInt64),
        }
    )
    for bad_col in [
        "neg_oob",
        "pos_oob_on_null",
        "null_in_tail",
        "all_null",
        "u64_over",
    ]:
        _assert_oob_raises(lf.select(pl.col("a_null").arr.get(bad_col)), engine)

    # Streaming Polars raises ShapeError on unequal lengths (in-memory raises ComputeError).
    _assert_gpu_raises(
        lf.select(pl.col("a_null").arr.get(pl.lit(pl.Series([0, 1], dtype=pl.Int64)))),
        engine,
        pl.exceptions.ShapeError,
    )


def test_array_get_unsupported(in_memory_engine: pl.GPUEngine) -> None:
    lf = pl.LazyFrame(
        {
            "a": pl.Series([[1, 2], [3, 4]], dtype=pl.Array(pl.Int64, 2)),
            "a_null": pl.Series([[None, None], None], dtype=pl.Array(pl.Null, 2)),
            "b": pl.Series([True, False], dtype=pl.Boolean),
            "k": [0, 1],
        }
    )
    assert_ir_translation_raises(
        lf.select(pl.col("a").arr.get("b")), in_memory_engine, NotImplementedError
    )
    assert_ir_translation_raises(
        lf.select(pl.col("a_null").arr.first()), in_memory_engine, NotImplementedError
    )
    assert_ir_translation_raises(
        lf.group_by("k").agg(pl.col("a").arr.get(pl.lit(pl.Series([0])))),
        in_memory_engine,
        NotImplementedError,
    )
    assert_ir_translation_raises(
        lf.select(pl.col("a").arr.get(pl.lit(pl.Series([0]))).sum().over("k")),
        in_memory_engine,
        NotImplementedError,
    )
