# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest

import polars as pl
from polars.testing import assert_frame_equal

from cudf_polars.engine.options import StreamingOptions
from cudf_polars.streaming.explain import explain_query
from cudf_polars.testing.asserts import assert_gpu_result_equal
from cudf_polars.testing.engine_utils import warns_on_spmd


@pytest.fixture(scope="module")
def df():
    # Repeat every key across the default SPMD partition boundary.
    return pl.LazyFrame(
        {
            "x": range(80),
            "y": [i % 30 for i in range(80)],
            "z": [1.0, 2.0, 3.0, 4.0, 5.0] * 16,
        }
    )


def assert_unique_result(df, streaming_engine_factory, keep, subset, maintain_order):
    engine = streaming_engine_factory(
        StreamingOptions(fallback_mode="warn"),
    )
    q = df.unique(subset=subset, keep=keep, maintain_order=maintain_order)
    check_row_order = maintain_order
    if keep == "any" and subset:
        q = q.select(*(pl.col(col) for col in subset))
        check_row_order = False

    assert_gpu_result_equal(q, engine=engine, check_row_order=check_row_order)


@pytest.mark.filterwarnings("ignore:Unsupported unique options for multiple partitions")
@pytest.mark.engine_params(["spmd", "spmd-small"])
@pytest.mark.parametrize(
    "keep,subset,maintain_order",
    [
        (keep, subset, maintain_order)
        for keep in ("first", "last")
        for subset in (None, ("y",), ("y", "z"))
        for maintain_order in (True, False)
    ]
    + [
        ("any", None, True),
        ("any", ("y",), False),
        ("none", None, True),
        ("none", ("y", "z"), False),
    ],
)
def test_unique(df, streaming_engine_factory, keep, subset, maintain_order):
    assert_unique_result(df, streaming_engine_factory, keep, subset, maintain_order)


@pytest.mark.filterwarnings("ignore:Unsupported unique options for multiple partitions")
@pytest.mark.engine_params(["dask", "ray"])
@pytest.mark.parametrize(
    "keep,subset,maintain_order",
    [
        ("first", None, True),
        ("last", ("y", "z"), False),
        ("any", ("y",), False),
        ("none", None, True),
    ],
)
def test_unique_distributed_backends(
    df, streaming_engine_factory, keep, subset, maintain_order
):
    assert_unique_result(df, streaming_engine_factory, keep, subset, maintain_order)


@pytest.mark.parametrize("maintain_order", [True, False])
def test_unique_select(df, streaming_engine_factory, maintain_order):
    engine = streaming_engine_factory(
        StreamingOptions(
            max_rows_per_partition=4,
            fallback_mode="warn",
        ),
    )
    q = df.select(pl.col("y").unique(maintain_order=maintain_order))
    assert_gpu_result_equal(q, engine=engine, check_row_order=False)


def test_unique_select_dynamic_planning_uses_dynamic_distinct(spmd_engine_factory):
    df = pl.LazyFrame({"y": list(range(10)) * 2})
    q = df.select(pl.col("y").unique())
    engine = spmd_engine_factory(
        StreamingOptions(
            dynamic_planning={},
            max_rows_per_partition=5,
        )
    )

    assert_gpu_result_equal(q, engine=engine, check_row_order=False)

    plan = explain_query(q, engine, physical=True)

    assert "DISTINCT" in plan
    assert "REPARTITION" not in plan


@pytest.mark.parametrize("keep", ["first", "last", "any"])
@pytest.mark.parametrize("zlice", ["head", "tail"])
def test_unique_head_tail(keep, zlice, streaming_engine_factory):
    engine = streaming_engine_factory(
        StreamingOptions(max_rows_per_partition=4, fallback_mode="warn"),
    )
    data = [0, 1, 2, 3, 4, 5, 6, 7, 3, 4, 5, 6, 7, 8, 9, 10]
    df = pl.LazyFrame({"x": data})
    q = df.unique(subset=None, keep=keep, maintain_order=True)
    expect = pl.LazyFrame({"x": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]})
    # Cannot use assert_gpu_result_equal until CPU bug is fixed
    # See: https://github.com/pola-rs/polars/issues/22470
    assert_frame_equal(
        getattr(q, zlice)().collect(engine=engine),
        getattr(expect, zlice)().collect(engine=engine),
    )


def test_unique_complex_slice_fallback(df, streaming_engine_factory):
    """Test that unique with complex slice (offset >= 1) falls back correctly."""
    engine = streaming_engine_factory(StreamingOptions(fallback_mode="warn"))
    # unique().slice(offset=5, length=10) has zlice[0] >= 1, triggering fallback
    q = df.unique(subset=("y",), keep="any").slice(5, 10)
    with warns_on_spmd(engine, UserWarning, match="Complex slice not supported"):
        result = q.collect(engine=engine)
    # Just verify the fallback produces valid output with expected shape
    assert result.shape == (10, 3)
