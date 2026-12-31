# SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import warnings

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

import cudf
from cudf.testing import assert_eq


@pytest.fixture(params=[False, True, None])
def preserve_index(request):
    return request.param


def test_dataframe_to_arrow_preserve_index(preserve_index):
    df = cudf.DataFrame({"x": ["cat", "dog"] * 5})
    pf = df.to_pandas()
    expect = pa.Table.from_pandas(pf, preserve_index=preserve_index).schema
    got = df.to_arrow(preserve_index=preserve_index).schema
    assert expect == got


def test_dataframe_list_round_trip():
    data = [{"text": "hello", "list_col": np.asarray([1, 2], dtype="uint32")}]
    cudf_arrow = cudf.DataFrame(data).to_arrow()
    pdf_arrow = pa.Table.from_pandas(pd.DataFrame(data))

    for metadata in (
        None,
        pdf_arrow.schema.metadata,
        cudf_arrow.schema.metadata,
    ):
        schema = pa.schema(
            [
                pa.field("text", pa.string()),
                pa.field("list_col", pa.list_(pa.uint32())),
            ],
            metadata=metadata,
        )

        data = {"text": ["asd", "pqr"], "list_col": [[1, 2, 3], [4, 5]]}

        table = pa.Table.from_pydict(data, schema=schema)
        assert_eq(table.to_pandas(), pd.DataFrame(data))


def test_datetime_to_arrow(datetime_types_as_str):
    data = pd.date_range("2000-01-01", "2000-01-02", freq="3600s")
    gdf = cudf.DataFrame({"timestamp": data.astype(datetime_types_as_str)})
    assert_eq(
        gdf, cudf.DataFrame.from_arrow(gdf.to_arrow(preserve_index=False))
    )


def test_arrow_pandas_compat(preserve_index):
    data = {"a": range(10), "b": range(10)}
    pdf = pd.DataFrame(data, index=pd.Index(np.arange(10), name="z"))
    gdf = cudf.DataFrame(data, index=cudf.Index(np.arange(10), name="z"))

    pdf_arrow_table = pa.Table.from_pandas(pdf, preserve_index=preserve_index)
    gdf_arrow_table = gdf.to_arrow(preserve_index=preserve_index)

    assert pa.Table.equals(pdf_arrow_table, gdf_arrow_table)

    gdf2 = cudf.DataFrame.from_arrow(pdf_arrow_table)
    pdf2 = pdf_arrow_table.to_pandas()

    assert_eq(pdf2, gdf2)
    pdf.columns.name = "abc"
    pdf_arrow_table = pa.Table.from_pandas(pdf, preserve_index=preserve_index)

    gdf2 = cudf.DataFrame.from_arrow(pdf_arrow_table)
    pdf2 = pdf_arrow_table.to_pandas()
    assert_eq(pdf2, gdf2)


@pytest.mark.parametrize(
    "index",
    [
        None,
        cudf.RangeIndex(3, name="a"),
        "a",
        "b",
        ["a", "b"],
        cudf.RangeIndex(0, 5, 2, name="a"),
    ],
)
def test_arrow_round_trip(preserve_index, index):
    data = {"a": [4, 5, 6], "b": ["cat", "dog", "bird"]}
    if isinstance(index, (list, str)):
        gdf = cudf.DataFrame(data).set_index(index)
    else:
        gdf = cudf.DataFrame(data, index=index)

    table = gdf.to_arrow(preserve_index=preserve_index)
    table_pd = pa.Table.from_pandas(
        gdf.to_pandas(), preserve_index=preserve_index
    )

    gdf_out = cudf.DataFrame.from_arrow(table)
    pdf_out = table_pd.to_pandas()

    assert_eq(gdf_out, pdf_out)


@pytest.mark.parametrize("nelem", [0, 2])
def test_to_arrow(nelem, all_supported_types_as_str):
    if all_supported_types_as_str in {"category", "str"}:
        pytest.skip(f"Test not applicable with {all_supported_types_as_str}")
    rng = np.random.default_rng(seed=0)
    df = pd.DataFrame(
        {
            "a": rng.integers(0, 1000, nelem).astype(
                all_supported_types_as_str
            ),
            "b": rng.integers(0, 1000, nelem).astype(
                all_supported_types_as_str
            ),
        }
    )
    gdf = cudf.DataFrame(df)

    pa_df = pa.Table.from_pandas(
        df, preserve_index=False
    ).replace_schema_metadata(None)

    pa_gdf = gdf.to_arrow(preserve_index=False).replace_schema_metadata(None)

    assert isinstance(pa_gdf, pa.Table)
    assert pa.Table.equals(pa_df, pa_gdf)

    pa_s = pa.Array.from_pandas(df.a)
    pa_gs = gdf["a"].to_arrow()

    assert isinstance(pa_gs, pa.Array)
    assert pa.Array.equals(pa_s, pa_gs)

    pa_i = pa.Array.from_pandas(df.index)
    pa_gi = gdf.index.to_arrow()

    assert isinstance(pa_gi, pa.Array)
    assert pa.Array.equals(pa_i, pa_gi)


def test_to_arrow_categorical():
    df = pd.DataFrame({"a": pd.Series(["a", "b", "c"], dtype="category")})
    gdf = cudf.DataFrame(df)

    pa_df = pa.Table.from_pandas(
        df, preserve_index=False
    ).replace_schema_metadata(None)
    pa_gdf = gdf.to_arrow(preserve_index=False).replace_schema_metadata(None)

    assert isinstance(pa_gdf, pa.Table)
    assert pa.Table.equals(pa_df, pa_gdf)

    pa_s = pa.Array.from_pandas(df.a)
    pa_gs = gdf["a"].to_arrow()

    assert isinstance(pa_gs, pa.Array)
    assert pa.Array.equals(pa_s, pa_gs)


@pytest.mark.parametrize(
    "data",
    [
        {0: [1, 2, 3], 2: [10, 11, 23]},
        {("a", "b"): [1, 2, 3], ("2",): [10, 11, 23]},
    ],
)
def test_non_string_column_name_to_arrow(data):
    df = cudf.DataFrame(data)

    expected = df.to_arrow()
    actual = pa.Table.from_pandas(df.to_pandas())

    assert expected.equals(actual)


@pytest.mark.parametrize(
    "data",
    [
        {"a": [{"one": 3, "two": 4, "three": 10}]},
        {
            "left-a": [0, 1, 2],
            "a": [{"x": 0.23, "y": 43}, None, {"x": 23.9, "y": 4.3}],
            "right-a": ["abc", "def", "ghi"],
        },
        {
            "left-a": [{"a": 1}, None, None],
            "a": [
                {"one": 324, "two": 23432, "three": 324},
                None,
                {"one": 3.24, "two": 1, "three": 324},
            ],
            "right-a": ["abc", "def", "ghi"],
        },
    ],
)
def test_dataframe_roundtrip_arrow_struct_dtype(data):
    gdf = cudf.DataFrame(data)
    table = gdf.to_arrow()
    expected = cudf.DataFrame.from_arrow(table)

    assert_eq(gdf, expected)


@pytest.mark.parametrize("compatible", [False, True])
@pytest.mark.parametrize("name", ["row", "('a', 'u')"])
def test_to_arrow_multiindex_columns_keeps_physical_row_index(
    compatible, name
):
    source = pd.DataFrame(
        [[1, 2]],
        index=pd.Index([3], name=name),
        columns=pd.MultiIndex.from_tuples([("a", "u"), ("b", "v")]),
    )
    with (
        cudf.option_context("mode.pandas_compatible", compatible),
        warnings.catch_warnings(),
    ):
        warnings.simplefilter("error", pd.errors.Pandas4Warning)
        table = cudf.from_pandas(source).to_arrow(preserve_index=True)
    pd.testing.assert_frame_equal(table.to_pandas(), source)
    assert cudf.DataFrame.from_arrow(table).index.name == name


@pytest.mark.parametrize("levels", [2, 3])
def test_parquet_append_multiindex_columns_by_index(tmp_path, levels):
    import pyarrow.dataset as ds
    import pyarrow.parquet as pq

    columns = pd.MultiIndex.from_tuples([("a",) + ("u",) * (levels - 1)])
    key = str(("row",) + ("",) * (levels - 1))
    payload = str(columns[0])
    # Existing datasets use the padded physical field as the Hive key.
    pq.write_to_dataset(
        pa.table({payload: [1], key: [5]}), tmp_path, partition_cols=[key]
    )
    source = pd.DataFrame(
        [[2], [3]], columns=columns, index=pd.Index([5, 6], name="row")
    )
    frame = cudf.from_pandas(source)
    frame.to_parquet(tmp_path, engine="pyarrow", partition_cols=[key])
    dataset = ds.dataset(tmp_path, format="parquet", partitioning="hive")
    selected = dataset.to_table(filter=ds.field(key) == 5)
    assert sorted(selected[payload].to_pylist()) == [1, 2]
    pd.testing.assert_frame_equal(frame.to_arrow().to_pandas(), source)


@pytest.mark.parametrize("name", [None, "row"])
def test_arrow_generated_index_name_roundtrip(name):
    frame = cudf.DataFrame(
        {"__index_level_0__": [8, 9]},
        index=cudf.RangeIndex(5, 9, 2, name=name),
    )
    table = frame.to_arrow(preserve_index=True)
    assert table.schema.pandas_metadata["index_columns"] == [
        "__index_level_1__"
    ]
    assert_eq(cudf.DataFrame.from_arrow(table), frame, check_index_type=False)


@pytest.mark.parametrize("name", [None, "row"])
@pytest.mark.filterwarnings(
    "ignore:The DataFrame has column names of mixed type:UserWarning"
)
@pytest.mark.parametrize("partitioned", [False, True])
@pytest.mark.parametrize("range_first", [False, True])
def test_append_range_with_generated_index_collision(
    tmp_path, range_first, partitioned, name
):
    frames = [
        pd.DataFrame({"__index_level_0__": [10, 11]}, index=index.rename(name))
        for index in (pd.RangeIndex(5, 9, 2), pd.Index([2, 4]))
    ]
    if not range_first:
        frames.reverse()
    for frame in frames:
        data = cudf.from_pandas(frame)
        if partitioned:
            data[1] = 7
        data.to_parquet(
            tmp_path,
            engine="pyarrow",
            partition_cols=["1"] if partitioned else None,
        )
    expected = pd.concat(frames).sort_index()
    folder = tmp_path / "1=7" if partitioned else tmp_path
    pd.testing.assert_frame_equal(
        pd.read_parquet(folder).sort_index(), expected
    )
    assert_eq(cudf.read_parquet(folder).sort_index(), expected)


@pytest.mark.parametrize("name", [None, "row"])
@pytest.mark.parametrize("range_first", [False, True])
def test_parquet_append_padded_index_collision(tmp_path, range_first, name):
    frames = [
        pd.DataFrame(
            {("__index_level_0__", ""): [10, 11]}, index=index.rename(name)
        )
        for index in (pd.RangeIndex(5, 9, 2), pd.Index([2, 4]))
    ]
    if not range_first:
        frames.reverse()
    for frame in frames:
        cudf.from_pandas(frame).to_parquet(tmp_path, engine="pyarrow")
    expected = pd.concat(frames).sort_index()
    pd.testing.assert_frame_equal(
        pd.read_parquet(tmp_path).sort_index(), expected
    )
    assert_eq(cudf.read_parquet(tmp_path).sort_index().index, expected.index)


def _hive_partition_dir(key, value):
    import pyarrow.dataset as ds

    # Arrow builds differ in whether Hive field names are URI-escaped.
    hive = ds.HivePartitioning(pa.schema([(key, pa.int64())]))
    return hive.format(ds.field(key) == value)[0]


@pytest.mark.parametrize("range_first", [True, False])
@pytest.mark.parametrize("padded", [True, False])
@pytest.mark.parametrize("field", ["__index_level_1__", "index"])
def test_append_partition_by_displaced_index(
    tmp_path, range_first, padded, field
):
    import pyarrow.parquet as pq

    data = "__index_level_0__"
    label = (data, "") if padded else data
    key = str((field, "")) if padded else field
    frames = [
        pd.DataFrame({label: [10, 11]}, index=pd.RangeIndex(5, 9, 2)),
        pd.DataFrame({label: [12, 13, 14]}, index=pd.Index([5, 7, 8])),
    ]
    if not range_first:
        frames.reverse()
    for frame in frames:
        cudf.from_pandas(frame).to_parquet(
            tmp_path, engine="pyarrow", partition_cols=[key]
        )

    values = {}
    for path in tmp_path.glob("*/*.parquet"):
        table = pq.ParquetFile(path).read()
        metadata = table.schema.pandas_metadata
        assert metadata["index_columns"] == [key]
        assert metadata["columns"][-1]["name"] is None
        values.setdefault(path.parent.name, []).extend(
            table[str(label)].to_pylist()
        )
    assert {k: sorted(v) for k, v in values.items()} == {
        _hive_partition_dir(key, 5): [10, 12],
        _hive_partition_dir(key, 7): [11, 13],
        _hive_partition_dir(key, 8): [14],
    }


def test_parquet_partition_by_padded_range_field(tmp_path):
    import pyarrow.dataset as ds

    frame = pd.DataFrame(
        {("__index_level_0__", ""): [10, 11]},
        index=pd.RangeIndex(5, 9, 2, name="row"),
    )
    key = str(("__index_level_1__", ""))
    cudf.from_pandas(frame).to_parquet(
        tmp_path, engine="pyarrow", partition_cols=[key]
    )
    assert {p.name for p in tmp_path.iterdir()} == {
        _hive_partition_dir(key, value) for value in (5, 7)
    }
    dataset = ds.dataset(tmp_path, format="parquet", partitioning="hive")
    assert sorted(dataset.to_table()[key].to_pylist()) == [5, 7]


@pytest.mark.parametrize("name", ["row", None])
def test_arrow_legacy_index_metadata(name, tmp_path):
    import pyarrow.parquet as pq

    expected = pd.DataFrame({"x": [1, 2]}, index=pd.Index([4, 6], name=name))
    table = pa.Table.from_pandas(expected, preserve_index=True)
    metadata = table.schema.pandas_metadata
    if name is None:
        metadata["columns"].pop()
    else:
        for column in metadata["columns"]:
            del column["field_name"]
    table = table.replace_schema_metadata({b"pandas": json.dumps(metadata)})
    assert_eq(cudf.DataFrame.from_arrow(table), expected)
    pq.write_table(table, tmp_path / "data.parquet")
    assert_eq(cudf.read_parquet(tmp_path), expected)


def test_parquet_decimal_and_index_same_name(tmp_path):
    frame = cudf.DataFrame({"x": [1, 2]}, index=cudf.Index([10, 20], name="x"))
    frame["x"] = frame.x.astype(cudf.Decimal128Dtype(6, 2))
    frame.to_parquet(tmp_path, engine="pyarrow")
    result = cudf.read_parquet(tmp_path)
    assert result.x.dtype.precision == 6
    assert_eq(result, frame)


def test_parquet_partition_by_named_index_level(tmp_path):
    key = "__index_level_0__"
    index = cudf.MultiIndex.from_arrays(
        [[1, 2], [100, 200]], names=[None, key]
    )
    frame = cudf.DataFrame({"value": [42, 43]}, index=index)
    frame.to_parquet(tmp_path, engine="pyarrow", partition_cols=[key])
    assert {p.name for p in tmp_path.iterdir()} == {f"{key}=100", f"{key}=200"}


@pytest.mark.parametrize("key", ["right", "__index_level_0__"])
def test_parquet_append_renamed_index_levels(tmp_path, key):
    import pyarrow.parquet as pq

    index = cudf.MultiIndex.from_arrays(
        [[1, 2], [100, 200]], names=["left", key]
    )
    frame = cudf.DataFrame({"value": [42, 43]}, index=index)
    frame.to_parquet(tmp_path, engine="pyarrow", partition_cols=[key])

    # Renaming to duplicate logical names keeps the stored level keys.
    frame.index.names = [key, key]
    assert cudf.DataFrame.from_arrow(frame.to_arrow()).index.names == [
        key,
        key,
    ]
    frame["value"] = [44, 45]
    frame.to_parquet(tmp_path, engine="pyarrow", partition_cols=[key])

    values = {}
    for file in tmp_path.glob(f"{key}=*/*.parquet"):
        column = pq.ParquetFile(file).read(columns=["value"])["value"]
        values.setdefault(file.parent.name, []).extend(column.to_pylist())
    assert {k: sorted(v) for k, v in values.items()} == {
        f"{key}=100": [42, 44],
        f"{key}=200": [43, 45],
    }


@pytest.mark.parametrize("spec", ["columns", "arrow", "tuple"])
@pytest.mark.parametrize("data_key", [False, True])
@pytest.mark.parametrize("all_fields", [False, True])
def test_pyarrow_dataset_partitions_by_generated_index_field(
    tmp_path, spec, data_key, all_fields
):
    import pyarrow.dataset as ds
    import pyarrow.parquet as pq

    key = "__index_level_0__"
    frame = pd.DataFrame({"value": [42, 43]}, index=pd.RangeIndex(5, 9, 2))
    if data_key:
        frame[key] = [10, 11]
    fields = [key]
    if all_fields:
        frame = frame.drop(columns="value")
        if data_key:
            fields.append("__index_level_1__")
    if spec == "columns":
        kwargs = {"partition_cols": fields}
    elif spec == "tuple":
        kwargs = {"partitioning": tuple(fields), "partitioning_flavor": "hive"}
    else:
        kwargs = {
            "partitioning": ds.partitioning(
                pa.schema([(field, pa.int64()) for field in fields]),
                flavor="hive",
            )
        }
    storage = tmp_path / "actual"
    if all_fields:
        with pytest.raises(ValueError, match="non-partition field"):
            cudf.from_pandas(frame).to_parquet(
                storage, engine="pyarrow", **kwargs
            )
        assert not storage.exists()
        return
    cudf.from_pandas(frame).to_parquet(storage, engine="pyarrow", **kwargs)
    values_by_partition = {}
    for part in storage.glob(f"{key}=*/*.parquet"):
        values = pq.ParquetFile(part).read(columns=["value"])["value"]
        values_by_partition.setdefault(part.parent.name, []).extend(
            values.to_pylist()
        )
    expected_keys = frame[key] if data_key else frame.index
    assert values_by_partition == {
        f"{key}={label}": [value]
        for label, value in zip(expected_keys, frame["value"], strict=True)
    }


@pytest.mark.parametrize(
    "data",
    [
        {"a": [[1], [2], [3]]},
        {
            "left-a": [0, 1, 2],
            "a": [[1], None, [3]],
            "right-a": ["abc", "def", "ghi"],
        },
        {
            "left-a": [[], None, None],
            "a": [[1], None, [3]],
            "right-a": ["abc", "def", "ghi"],
        },
    ],
)
def test_dataframe_roundtrip_arrow_list_dtype(data):
    gdf = cudf.DataFrame(data)
    table = gdf.to_arrow()
    expected = cudf.DataFrame.from_arrow(table)

    assert_eq(gdf, expected)
