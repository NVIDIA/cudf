# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest

import polars as pl
from polars.testing import assert_frame_equal

import pylibcudf as plc

from cudf_polars.containers import Column, DataFrame, DataType
from cudf_polars.testing.asserts import (
    assert_gpu_result_equal,
    assert_ir_translation_raises,
)
from cudf_polars.utils.cuda_stream import get_cuda_stream
from cudf_polars.utils.dtypes import make_empty_column


@pytest.fixture
def nulls() -> str:
    return "some"


@pytest.fixture(
    params=[
        pytest.param(pl.Categorical(), id="categorical_global"),
        pytest.param(pl.Categorical("fruit"), id="categorical_named"),
        pytest.param(
            pl.Categorical(pl.Categories("small", physical=pl.UInt8)),
            id="categorical_uint8",
        ),
        pytest.param(
            pl.Categorical(pl.Categories("mid", "ns", pl.UInt16)),
            id="categorical_uint16",
        ),
        pytest.param(pl.Enum(["a", "b", "c"]), id="enum"),
        pytest.param(pl.Enum([str(i) for i in range(300)]), id="enum_uint16"),
    ]
)
def categorical_frame(request: pytest.FixtureRequest, nulls: str) -> pl.LazyFrame:
    dtype = request.param
    categories = (
        dtype.categories.to_list() if isinstance(dtype, pl.Enum) else ["c", "a", "b"]
    )
    values: list[str | None]
    if nulls == "empty":
        values = []
    elif nulls == "all":
        values = [None] * 10
    else:
        values = [categories[(i * 7) % len(categories)] for i in range(10)]
        if nulls == "some":
            values = [None if i % 5 == 0 else v for i, v in enumerate(values)]
    return pl.LazyFrame(
        {
            "int": pl.Series(range(len(values)), dtype=pl.Int64),
            "cat": pl.Series(values, dtype=dtype),
            "other": pl.Series(values, dtype=dtype),
        }
    )


@pytest.mark.parametrize("how", ["inner", "left", "full"])
@pytest.mark.parametrize("both_sides", [False, True], ids=["one_side", "both_sides"])
def test_join_payload(categorical_frame, engine, how, both_sides):
    right = categorical_frame.head(5)
    if not both_sides:
        right = right.select("int", pl.col("int").alias("right_value"))
    q = categorical_frame.join(right, on="int", how=how)
    assert_gpu_result_equal(q, engine=engine, check_row_order=False)


@pytest.mark.parametrize(
    "make_query",
    [
        pytest.param(lambda lf, _: lf.sort("cat"), id="sort"),
        pytest.param(lambda lf, _: lf.sort("int", "cat"), id="sort_multi_key"),
        pytest.param(
            lambda lf, _: lf.group_by("cat").agg(pl.col("int").sum()), id="group_by"
        ),
        pytest.param(lambda lf, other: lf.join(other, on="cat"), id="join"),
        pytest.param(
            lambda lf, other: lf.join(other, on=["int", "cat"]), id="join_multi_key"
        ),
        pytest.param(lambda lf, _: lf.unique(), id="unique"),
        pytest.param(lambda lf, _: lf.unique(subset=["cat"]), id="unique_subset"),
        pytest.param(lambda lf, _: lf.filter(pl.col("cat") == "a"), id="compare"),
        pytest.param(lambda lf, _: lf.select(pl.col("cat").cast(pl.String)), id="cast"),
        pytest.param(lambda lf, _: lf.select(pl.col("cat").is_null()), id="is_null"),
        pytest.param(
            lambda lf, _: lf.group_by("int").agg(pl.col("cat").first()), id="agg_first"
        ),
        pytest.param(
            lambda lf, _: lf.group_by("int").agg(pl.col("cat")), id="agg_implode"
        ),
        pytest.param(
            lambda lf, _: lf.select(pl.col("int").sum().over("cat")), id="over"
        ),
        pytest.param(lambda lf, _: lf.select(pl.col("cat").sort()), id="sort_expr"),
        pytest.param(
            lambda lf, _: lf.select(pl.col("int").sort_by("cat")), id="sort_by_expr"
        ),
        pytest.param(
            lambda lf, _: lf.unpivot(index="int", on=["cat", "other"]), id="unpivot"
        ),
        pytest.param(
            lambda lf, _: lf.unpivot(index="cat", on=["int"]), id="unpivot_index"
        ),
    ],
)
def test_unsupported_operations_raise(categorical_frame, in_memory_engine, make_query):
    other = categorical_frame.head(5)
    assert_ir_translation_raises(
        make_query(categorical_frame, other), in_memory_engine, NotImplementedError
    )


@pytest.mark.parametrize("nulls", ["none"])
@pytest.mark.parametrize(
    "categorical_frame", [pl.Enum(["a", "b", "c"])], ids=["enum"], indirect=True
)
def test_merge_sorted_on_categorical_raises(categorical_frame, in_memory_engine):
    lf = categorical_frame.sort("int")
    q = lf.merge_sorted(lf, key="cat")
    assert_ir_translation_raises(q, in_memory_engine, NotImplementedError)


@pytest.mark.parametrize(
    "make_query",
    [
        pytest.param(lambda q: q.filter(pl.col("int") > 4), id="pushed"),
        pytest.param(
            lambda q: q.filter((pl.col("int") > 2) & (pl.col("int").abs() % 2 == 0)),
            id="residual",
        ),
        pytest.param(
            lambda q: q.with_row_index().filter(pl.col("int") > 4), id="row_index"
        ),
    ],
)
def test_scan_parquet_filter(categorical_frame, engine, tmp_path, make_query):
    path = tmp_path / "categorical.parquet"
    categorical_frame.collect().write_parquet(path)
    assert_gpu_result_equal(make_query(pl.scan_parquet(path)), engine=engine)


def test_scan_parquet_schema_override_raises(in_memory_engine, tmp_path):
    path = tmp_path / "categorical.parquet"
    pl.DataFrame({"a": pl.Series(["x"], dtype=pl.Categorical())}).write_parquet(path)
    q = pl.scan_parquet(path, schema={"a": pl.Categorical()})
    assert_ir_translation_raises(q, in_memory_engine, NotImplementedError)


def test_scan_csv_raises(in_memory_engine, tmp_path):
    path = tmp_path / "categorical.csv"
    path.write_text("a\nx\n")
    q = pl.scan_csv(path, schema={"a": pl.Categorical()})
    assert_ir_translation_raises(q, in_memory_engine, NotImplementedError)


def test_sink_parquet_raises(categorical_frame, in_memory_engine, tmp_path):
    q = categorical_frame.sink_parquet(tmp_path / "categorical.parquet", lazy=True)
    assert_ir_translation_raises(q, in_memory_engine, NotImplementedError)


@pytest.mark.parametrize(
    "categorical_frame", [pl.Enum(["a", "b", "c"])], ids=["enum"], indirect=True
)
def test_hint_sorted_raises(categorical_frame, in_memory_engine):
    q = categorical_frame.set_sorted("cat")
    assert_ir_translation_raises(q, in_memory_engine, NotImplementedError)


@pytest.mark.parametrize(
    "dtype",
    [pl.Categorical(), pl.Enum(["a", "b"])],
    ids=["categorical", "enum"],
)
@pytest.mark.parametrize("factory", ["cudf_polars", "libcudf"])
def test_to_polars_empty_dictionary(dtype, factory):
    stream = get_cuda_stream()
    dt = DataType(dtype)
    obj = (
        plc.column_factories.make_empty_column(dt.plc_type, stream=stream)
        if factory == "libcudf"
        else make_empty_column(dt, stream)
    )

    result = DataFrame([Column(obj, name="a", dtype=dt)], stream=stream).to_polars()

    assert_frame_equal(
        result, pl.DataFrame({"a": pl.Series([], dtype=dtype)}), check_dtypes=True
    )
