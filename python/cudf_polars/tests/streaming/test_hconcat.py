# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest

import polars as pl

from cudf_polars.dsl.translate import Translator
from cudf_polars.engine.options import StreamingOptions
from cudf_polars.streaming.base import StatsCollector
from cudf_polars.streaming.parallel import lower_ir_graph
from cudf_polars.testing.asserts import assert_gpu_result_equal
from cudf_polars.utils.config import ConfigOptions


def test_user_hconcat_falls_back_for_multiple_partitions(spmd_engine_factory) -> None:
    engine = spmd_engine_factory(
        StreamingOptions(
            max_rows_per_partition=2,
            dynamic_planning=None,
            fallback_mode="raise",
            raise_on_fail=True,
        )
    )
    left = pl.LazyFrame({"a": [1, 2, 3]})
    right = pl.LazyFrame({"b": [4, 5, 6]})
    q = pl.concat([left, right], how="horizontal")

    with pytest.raises(
        NotImplementedError, match="HConcat is not supported for multiple partitions"
    ):
        assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize(
    "predicate",
    [
        "a > (SELECT AVG(a) FROM t)",
        "a BETWEEN (SELECT b FROM u WHERE b = 4) AND (SELECT MAX(b) FROM u)",
        "a < (SELECT b FROM u WHERE b < 0)",
    ],
    ids=["shared-input", "multiple-scalars", "empty-subquery"],
)
def test_sql_scalar_subquery_stays_partitioned(spmd_engine_factory, predicate):
    engine = spmd_engine_factory(
        StreamingOptions(
            max_rows_per_partition=2,
            fallback_mode="raise",
            raise_on_fail=True,
        )
    )
    context = pl.SQLContext(
        t=pl.LazyFrame({"a": [3, 7, 9, 1, 11, 5, 4]}),
        u=pl.LazyFrame({"b": [1, 2, 4, 7, 8]}),
    )
    q = context.execute(f"SELECT a FROM t WHERE {predicate}")

    ir = Translator(q._ldf.visit(), engine).translate_ir()
    lowering = lower_ir_graph(
        ir, ConfigOptions.from_polars_engine(engine), StatsCollector()
    )
    assert lowering.partition_info[lowering.lowered].count > 1
    assert_gpu_result_equal(q, engine=engine)


def test_sql_scalar_subquery_validates_global_row_count(spmd_engine_factory):
    engine = spmd_engine_factory(
        StreamingOptions(
            max_rows_per_partition=2,
            fallback_mode="raise",
            raise_on_fail=True,
        )
    )
    context = pl.SQLContext(
        t=pl.LazyFrame({"a": [1, 2, 3, 4, 5]}),
        u=pl.LazyFrame({"b": [1, 8, 8, 2]}),
    )
    q = context.execute("SELECT a FROM t WHERE a < (SELECT b FROM u WHERE b < 3)")

    with pytest.RaisesGroup(
        pytest.RaisesExc(pl.exceptions.ComputeError, match="got 2 values")
    ):
        q.collect(engine=engine)
