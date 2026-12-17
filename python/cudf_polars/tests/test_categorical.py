# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import io
import subprocess
import sys
import uuid
import weakref
from typing import TYPE_CHECKING, Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import polars as pl
from polars.testing import assert_frame_equal

import pylibcudf as plc

from cudf_polars.containers import Column, DataFrame, DataType
from cudf_polars.dsl.translate import Translator
from cudf_polars.engine.options import StreamingOptions
from cudf_polars.streaming import io as streaming_io
from cudf_polars.streaming.io import ParquetSourceInfo
from cudf_polars.testing.asserts import (
    assert_gpu_result_equal,
    assert_ir_translation_raises,
)
from cudf_polars.utils.cuda_stream import get_cuda_stream
from cudf_polars.utils.dtypes import make_all_null_column, make_empty_column
from cudf_polars.utils.versions import POLARS_VERSION_LT_21

if TYPE_CHECKING:
    from pathlib import Path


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


@pytest.mark.parametrize("nulls", ["none", "some", "all", "empty"])
def test_dataframe_roundtrip(categorical_frame):
    df = categorical_frame.collect()
    result = DataFrame.from_polars(df, stream=get_cuda_stream())

    for column in result.columns:
        assert column.obj.type() == column.dtype.plc_type
    assert_frame_equal(result.to_polars(), df, check_dtypes=True)


def test_dataframe_roundtrip_empty_enum():
    df = pl.DataFrame({"a": pl.Series([None, None], dtype=pl.Enum([])), "b": [1, 2]})
    result = DataFrame.from_polars(df, stream=get_cuda_stream()).to_polars()
    assert_frame_equal(result, df, check_dtypes=True)


@pytest.mark.parametrize(
    "dtype, expected",
    [(pl.Categorical("sortedness"), False), (pl.Enum(["a", "b"]), True)],
    ids=["categorical", "enum"],
)
def test_to_polars_sortedness(dtype, expected):
    df = pl.DataFrame({"a": pl.Series(["a", "b"], dtype=dtype)})
    gpu_df = DataFrame.from_polars(df, stream=get_cuda_stream())
    gpu_df.column_map["a"].set_sorted(
        is_sorted=plc.types.Sorted.YES,
        order=plc.types.Order.ASCENDING,
        null_order=plc.types.NullOrder.BEFORE,
    )
    result = gpu_df.to_polars()

    assert_frame_equal(result, df, check_dtypes=True)
    assert result["a"].flags["SORTED_ASC"] is expected


@pytest.mark.parametrize("nulls", ["none", "some", "all", "empty"])
def test_roundtrip(categorical_frame, engine):
    assert_gpu_result_equal(categorical_frame, engine=engine)


def test_roundtrip_empty_enum(engine):
    q = pl.LazyFrame({"a": pl.Series([None, None], dtype=pl.Enum([])), "b": [1, 2]})
    assert_gpu_result_equal(q, engine=engine)


def test_select(categorical_frame, engine):
    q = categorical_frame.select(
        pl.col("other"), pl.col("cat").alias("renamed"), pl.col("int")
    )
    assert_gpu_result_equal(q, engine=engine)


def test_with_columns(categorical_frame, engine):
    q = categorical_frame.with_columns(pl.col("cat").alias("cat2"))
    assert_gpu_result_equal(q, engine=engine)


def test_filter(categorical_frame, engine):
    q = categorical_frame.filter(pl.col("int") > 4)
    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize(
    "op",
    [
        lambda q: q.head(3),
        lambda q: q.tail(3),
        lambda q: q.slice(3, 5),
    ],
    ids=["head", "tail", "slice"],
)
def test_slice(categorical_frame, engine, op):
    assert_gpu_result_equal(op(categorical_frame), engine=engine)


def test_sort_by_non_categorical(categorical_frame, engine):
    q = categorical_frame.sort("int", descending=True)
    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize("how", ["inner", "left", "full"])
@pytest.mark.parametrize("both_sides", [False, True], ids=["one_side", "both_sides"])
def test_join_payload(categorical_frame, engine, how, both_sides):
    right = categorical_frame.head(5)
    if not both_sides:
        right = right.select("int", pl.col("int").alias("right_value"))
    q = categorical_frame.join(right, on="int", how=how)
    assert_gpu_result_equal(q, engine=engine, check_row_order=False)


def test_group_by_ignores_categorical(categorical_frame, engine):
    q = categorical_frame.with_columns(pl.col("int") % 3).group_by("int").agg(pl.len())
    assert_gpu_result_equal(q, engine=engine, check_row_order=False)


def test_group_by_with_categorical_payload_raises(categorical_frame, in_memory_engine):
    q = categorical_frame.group_by("int").agg(pl.col("cat"), pl.len())
    assert_ir_translation_raises(q, in_memory_engine, NotImplementedError)


def test_concat_vertical(categorical_frame, engine):
    q = pl.concat([categorical_frame, categorical_frame.head(3)])
    assert_gpu_result_equal(q, engine=engine, check_row_order=False)


def test_concat_horizontal(categorical_frame, engine):
    right = categorical_frame.select(pl.col("cat").alias("cat_right"))
    q = pl.concat([categorical_frame, right], how="horizontal")
    assert_gpu_result_equal(q, engine=engine)


def test_concat_horizontal_different_heights(categorical_frame, engine):
    right = categorical_frame.head(3).select(pl.col("cat").alias("cat_right"))
    q = pl.concat([categorical_frame, right], how="horizontal_extend")
    assert_gpu_result_equal(q, engine=engine)


@pytest.mark.parametrize("nulls", ["none", "some"])
def test_select_single_row(categorical_frame, engine):
    q = categorical_frame.head(1).select("cat", "other", "int")
    assert_gpu_result_equal(q, engine=engine)


def test_concat_after_cross_join_with_empty(categorical_frame, engine):
    empty = categorical_frame.head(0).select(pl.col("int").alias("int_right"))
    joined = categorical_frame.join(empty, how="cross").select("int", "cat")
    q = pl.concat([joined, categorical_frame.select("int", "cat")])
    assert_gpu_result_equal(q, engine=engine)


def test_cache(categorical_frame, engine):
    lf = categorical_frame.filter(pl.col("int") > 5)
    q = pl.concat([lf, lf.select(pl.col("int"), pl.col("cat"), pl.col("other"))])
    assert_gpu_result_equal(q, engine=engine, check_row_order=False)


def test_row_index(categorical_frame, engine):
    q = categorical_frame.head(3).with_row_index()
    assert_gpu_result_equal(q, engine=engine)


def test_rename(categorical_frame, engine):
    q = categorical_frame.rename({"cat": "renamed"})
    assert_gpu_result_equal(q, engine=engine)


def test_explode(categorical_frame, engine):
    q = (
        categorical_frame.collect()
        .with_columns(lst=pl.concat_list(pl.col("int"), pl.col("int")))
        .lazy()
        .explode("lst")
    )
    assert_gpu_result_equal(q, engine=engine)


def test_multi_partition_shuffle_join(categorical_frame, streaming_engine_factory):
    engine = streaming_engine_factory(
        StreamingOptions(
            target_partition_size=1,
            max_rows_per_partition=4,
            broadcast_limit=1,
            raise_on_fail=True,
        )
    )
    right = categorical_frame.with_columns(pl.col("int") % 7)
    q = categorical_frame.join(right, on="int", how="inner")
    assert_gpu_result_equal(q, engine=engine, check_row_order=False)


@pytest.mark.parametrize("how", ["left", "full"])
def test_null_codes_are_valid_after_join(categorical_frame, in_memory_engine, how):
    right = categorical_frame.head(5)
    got = categorical_frame.join(right, on="int", how=how).collect(
        engine=in_memory_engine
    )
    buffer = io.BytesIO()
    got.write_ipc(buffer)
    buffer.seek(0)

    assert_frame_equal(pl.read_ipc(buffer), got)


def test_mapping_lifetime():
    df = pl.DataFrame(
        {
            "a": pl.Series(
                ["p", "q", None],
                dtype=pl.Categorical(pl.Categories("mapping_lifetime")),
            )
        }
    )
    expected = df.cast(pl.String)
    gpu_df = DataFrame.from_polars(df, stream=get_cuda_stream())
    df_ref = weakref.ref(df)
    del df
    assert df_ref() is None

    assert_frame_equal(gpu_df.to_polars().cast(pl.String), expected)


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


def test_cast_string_to_enum_raises(in_memory_engine):
    q = pl.LazyFrame({"a": ["x", "y"]}).select(pl.col("a").cast(pl.Enum(["x", "y"])))
    assert_ir_translation_raises(q, in_memory_engine, NotImplementedError)


def test_enum_literal_raises(in_memory_engine):
    q = pl.LazyFrame({"a": [1, 2]}).with_columns(
        pl.lit("a", dtype=pl.Enum(["a"])).alias("e")
    )
    assert_ir_translation_raises(q, in_memory_engine, NotImplementedError)


@pytest.mark.skipif(
    POLARS_VERSION_LT_21,
    reason="Polars 2.0 does not fold a constant literal into a scan",
)
def test_enum_literal_select_folded_to_scan(in_memory_engine):
    # Polars folds a constant literal into a DataFrameScan.
    q = pl.LazyFrame({"a": [1, 2]}).select(pl.lit("a", dtype=pl.Enum(["a"])))
    assert_gpu_result_equal(q, engine=in_memory_engine)


@pytest.mark.parametrize("nulls", ["none", "some", "all", "empty"])
def test_scan_parquet(categorical_frame, engine, tmp_path):
    path = tmp_path / "categorical.parquet"
    categorical_frame.collect().write_parquet(path)
    assert_gpu_result_equal(pl.scan_parquet(path), engine=engine)


def test_scan_parquet_row_groups(categorical_frame, engine, tmp_path):
    path = tmp_path / "categorical.parquet"
    categorical_frame.collect().write_parquet(path, row_group_size=3)
    assert_gpu_result_equal(pl.scan_parquet(path), engine=engine)


def test_scan_parquet_files_with_different_dictionaries(engine, tmp_path):
    dtype = pl.Categorical()
    pl.DataFrame({"a": pl.Series(["x", None], dtype=dtype)}).write_parquet(
        tmp_path / "0.parquet"
    )
    pl.DataFrame({"a": pl.Series(["z", "y", "x"], dtype=dtype)}).write_parquet(
        tmp_path / "1.parquet"
    )
    assert_gpu_result_equal(pl.scan_parquet(tmp_path), engine=engine)


def test_scan_parquet_pyarrow_dictionary(engine, tmp_path):
    path = tmp_path / "dictionary.parquet"
    pq.write_table(
        pa.table({"a": pa.array(["x", None, "y", "x"]).dictionary_encode()}), path
    )
    assert_gpu_result_equal(pl.scan_parquet(path), engine=engine)


def test_scan_parquet_projection(categorical_frame, engine, tmp_path):
    path = tmp_path / "categorical.parquet"
    categorical_frame.collect().write_parquet(path)
    q = pl.scan_parquet(path).select("int", "cat")
    assert_gpu_result_equal(q, engine=engine)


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


def test_scan_parquet_chunked_read_limits(categorical_frame, tmp_path):
    engine = pl.GPUEngine(
        executor="in-memory",
        raise_on_fail=True,
        parquet_options={"chunk_read_limit": 1, "pass_read_limit": 1},
    )
    path = tmp_path / "categorical.parquet"
    categorical_frame.collect().write_parquet(path, row_group_size=3)
    assert_gpu_result_equal(pl.scan_parquet(path), engine=engine)


@pytest.fixture
def hybrid_scan_calls(monkeypatch: pytest.MonkeyPatch) -> list[None]:
    calls: list[None] = []
    hybrid_scan_columns = streaming_io._hybrid_scan_columns

    def counting_hybrid_scan_columns(*args: Any, **kwargs: Any) -> Any:
        calls.append(None)
        return hybrid_scan_columns(*args, **kwargs)

    monkeypatch.setattr(
        streaming_io, "_hybrid_scan_columns", counting_hybrid_scan_columns
    )
    return calls


@pytest.fixture
def hybrid_engine(spmd_engine_factory) -> pl.GPUEngine:
    return spmd_engine_factory(
        StreamingOptions(
            target_partition_size=1_000_000,
            parquet_options={"use_hybrid_scan": True, "prefetch_file_metadata": True},
        )
    )


@pytest.mark.parametrize(
    "predicate",
    [
        pytest.param(pl.col("int") > 4, id="pushed"),
        pytest.param(
            (pl.col("int") > 2) & (pl.col("int").abs() % 2 == 0), id="residual"
        ),
        pytest.param(pl.col("int") > 100, id="all_pruned"),
    ],
)
def test_scan_parquet_hybrid(
    categorical_frame, hybrid_engine, hybrid_scan_calls, tmp_path, predicate
):
    path = tmp_path / "categorical.parquet"
    categorical_frame.collect().write_parquet(path, row_group_size=3)
    q = pl.scan_parquet(path).filter(predicate)

    assert_gpu_result_equal(q, engine=hybrid_engine)
    assert hybrid_scan_calls


@pytest.mark.parametrize(
    "hive_dtype",
    [pl.Categorical(), pl.Enum(["p", "q"])],
    ids=["categorical", "enum"],
)
@pytest.mark.parametrize("keys", [["p"], ["p", "q"]], ids=["one_value", "two_values"])
def test_scan_parquet_hive_categorical(engine, tmp_path, hive_dtype, keys):
    for key in keys:
        (tmp_path / f"k={key}").mkdir()
        pl.DataFrame(
            {"a": pl.Series(["x", None], dtype=pl.Categorical()), "b": [1, 2]}
        ).write_parquet(tmp_path / f"k={key}" / "0.parquet")
    q = pl.scan_parquet(tmp_path, hive_schema={"k": hive_dtype})
    assert_gpu_result_equal(q, engine=engine)


def test_scan_parquet_hive_categorical_with_schema(engine, tmp_path):
    (tmp_path / "k=p").mkdir()
    pl.DataFrame({"b": [1, 2]}).write_parquet(tmp_path / "k=p" / "0.parquet")
    q = pl.scan_parquet(
        tmp_path, schema={"b": pl.Int64()}, hive_schema={"k": pl.Categorical()}
    )
    assert_gpu_result_equal(q, engine=engine)


def _write_named_categorical(path: Path) -> None:
    name = f"scan_{uuid.uuid4().hex}"
    script = (
        "import sys\n"
        "import polars as pl\n"
        "path, name = sys.argv[1:]\n"
        "pl.DataFrame({\n"
        "    'int': list(range(10)),\n"
        "    'cat': pl.Series(\n"
        "        ['keep'] * 5 + ['dropped'] * 5,\n"
        "        dtype=pl.Categorical(pl.Categories(name)),\n"
        "    ),\n"
        "}).write_parquet(path)\n"
    )
    subprocess.run([sys.executable, "-c", script, str(path), name], check=True)


def _in_categories(categories: pl.Categories, value: str) -> bool:
    try:
        categories[value]
    except KeyError:
        return False
    return True


@pytest.mark.parametrize(
    "make_query",
    [
        pytest.param(lambda q: q.filter(pl.col("int") < 5), id="pushed"),
        pytest.param(
            lambda q: q.filter((pl.col("int") >= 0) & (pl.col("int").abs() < 5)),
            id="residual",
        ),
        pytest.param(
            lambda q: q.with_row_index().filter(pl.col("int") < 5), id="row_index"
        ),
    ],
)
@pytest.mark.parametrize("chunked", [True, False], ids=["chunked", "not_chunked"])
def test_scan_parquet_filter_does_not_grow_named_mapping(tmp_path, make_query, chunked):
    engine = pl.GPUEngine(
        executor="in-memory", raise_on_fail=True, parquet_options={"chunked": chunked}
    )
    path = tmp_path / "named.parquet"
    _write_named_categorical(path)

    result = make_query(pl.scan_parquet(path)).collect(engine=engine)

    assert not _in_categories(result["cat"].dtype.categories, "dropped")


@pytest.mark.parametrize(
    "predicate",
    [
        pytest.param(pl.col("int") < 5, id="pushed"),
        pytest.param((pl.col("int") >= 0) & (pl.col("int").abs() < 5), id="residual"),
    ],
)
def test_scan_parquet_hybrid_does_not_grow_named_mapping(
    hybrid_engine, hybrid_scan_calls, tmp_path, predicate
):
    path = tmp_path / "named.parquet"
    _write_named_categorical(path)

    result = pl.scan_parquet(path).filter(predicate).collect(engine=hybrid_engine)

    assert hybrid_scan_calls
    assert not _in_categories(result["cat"].dtype.categories, "dropped")


def test_parquet_source_info_samples_categorical_as_dictionary(tmp_path):
    path = tmp_path / "categorical.parquet"
    pl.DataFrame(
        {"cat": pl.Series(["a", "b"] * 500, dtype=pl.Categorical())}
    ).write_parquet(path)

    source = ParquetSourceInfo.from_paths(
        (str(path),),
        frozenset({"cat"}),
        (("cat", DataType(pl.Categorical())),),
        max_footer_samples=1,
        max_row_group_samples=1,
    )

    assert source.column_storage_size("cat") == 1_000 * 4 + 3 * 4 + 2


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


def test_scan_ndjson_raises(in_memory_engine, tmp_path):
    path = tmp_path / "categorical.ndjson"
    path.write_text('{"a": "x"}\n')
    q = pl.scan_ndjson(path, schema={"a": pl.Categorical()})
    assert_ir_translation_raises(q, in_memory_engine, NotImplementedError)


def test_sink_parquet_raises(categorical_frame, in_memory_engine, tmp_path):
    q = categorical_frame.sink_parquet(tmp_path / "categorical.parquet", lazy=True)
    assert_ir_translation_raises(q, in_memory_engine, NotImplementedError)


@pytest.mark.parametrize(
    "nested",
    [
        pl.List(pl.Categorical()),
        pl.Struct({"a": pl.Enum(["x", "y"])}),
        pl.Array(pl.Enum(["x", "y"]), 1),
    ],
    ids=["list_categorical", "struct_enum", "array_enum"],
)
def test_nested_categorical_raises(nested, in_memory_engine):
    q = pl.LazyFrame({"a": pl.Series([None, None], dtype=nested)})
    assert_ir_translation_raises(q, in_memory_engine, NotImplementedError)


@pytest.mark.parametrize(
    "categorical_frame", [pl.Enum(["a", "b", "c"])], ids=["enum"], indirect=True
)
def test_hint_sorted_raises(categorical_frame, in_memory_engine):
    q = categorical_frame.set_sorted("cat")
    assert_ir_translation_raises(q, in_memory_engine, NotImplementedError)


@pytest.mark.parametrize(
    "categorical_frame", [pl.Categorical()], ids=["categorical"], indirect=True
)
def test_categorical_translates_on_default_singleton_engine(categorical_frame):
    translator = Translator(
        categorical_frame._ldf.visit(), pl.GPUEngine(executor="streaming")
    )
    translator.translate_ir()
    assert translator.errors == []


def test_categorical_passthrough_on_ray_engine(categorical_frame, ray_engine):
    assert_gpu_result_equal(categorical_frame, engine=ray_engine)


def test_categorical_passthrough_on_dask_engine(categorical_frame, dask_engine):
    assert_gpu_result_equal(categorical_frame, engine=dask_engine)


def _in_global_categories(value: str) -> bool:
    try:
        pl.Categories()[value]
    except KeyError:
        return False
    return True


def test_to_polars_does_not_grow_global_mapping():
    values = [f"named_only_{uuid.uuid4().hex}" for _ in range(2)]
    dtype = pl.Categorical(pl.Categories("to_polars_named_only"))
    df = pl.DataFrame({"a": pl.Series([values[0], None, values[1]], dtype=dtype)})
    gpu_df = DataFrame.from_polars(df, stream=get_cuda_stream())

    result = gpu_df.to_polars()

    assert not any(_in_global_categories(v) for v in values)
    assert_frame_equal(result, df, check_dtypes=True)


def test_to_polars_after_source_frame_released():
    dtype = pl.Categorical(pl.Categories(f"released_{uuid.uuid4().hex}"))
    gpu_df = DataFrame.from_polars(
        pl.DataFrame({"a": pl.Series(["x", None, "y"], dtype=dtype)}),
        stream=get_cuda_stream(),
    )

    result = gpu_df.to_polars()

    expected = pl.DataFrame({"a": pl.Series(["x", None, "y"], dtype=dtype)})
    assert_frame_equal(result, expected, check_dtypes=True)


@pytest.mark.parametrize(
    "dtype",
    [pl.Categorical(), pl.Enum(["c", "b", "a"])],
    ids=["categorical", "enum"],
)
def test_concat_columns_with_different_keys(dtype):
    stream = get_cuda_stream()
    first = pl.DataFrame({"a": pl.Series(["b", None, "a"], dtype=dtype)})
    second = pl.DataFrame({"a": pl.Series(["c", "a"], dtype=dtype)})
    columns = [
        DataFrame.from_polars(df, stream=stream).columns[0] for df in (first, second)
    ]

    concatenated = plc.concatenate.concatenate([c.obj for c in columns], stream=stream)
    result = DataFrame(
        [Column(concatenated, name="a", dtype=columns[0].dtype)], stream=stream
    ).to_polars()

    assert_frame_equal(result, pl.concat([first, second]), check_dtypes=True)


def test_from_polars_multiple_chunks():
    dtype = pl.Categorical(pl.Categories("multiple_chunks"))
    first = pl.DataFrame({"a": pl.Series(["x", None], dtype=dtype)})
    second = pl.DataFrame({"a": pl.Series(["y", "x"], dtype=dtype)})
    df = pl.concat([first, second], rechunk=False)
    assert df.n_chunks() == 2

    result = DataFrame.from_polars(df, stream=get_cuda_stream()).to_polars()

    assert_frame_equal(result, df, check_dtypes=True)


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


@pytest.mark.parametrize(
    "dtype",
    [pl.Categorical(), pl.Enum(["a", "b"])],
    ids=["categorical", "enum"],
)
def test_to_polars_all_null_dictionary(dtype):
    stream = get_cuda_stream()
    dt = DataType(dtype)

    result = DataFrame(
        [Column(make_all_null_column(dt, 3, stream), name="a", dtype=dt)],
        stream=stream,
    ).to_polars()

    assert_frame_equal(
        result,
        pl.DataFrame({"a": pl.Series([None, None, None], dtype=dtype)}),
        check_dtypes=True,
    )
