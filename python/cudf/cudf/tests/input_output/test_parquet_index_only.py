# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import shutil
import subprocess
from io import BytesIO
from types import SimpleNamespace

import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import pytest

import cudf


@pytest.mark.parametrize("use_buffer", [False, True])
def test_index_only_empty_struct_preserves_type(tmp_path, use_buffer):
    dtype = cudf.StructDtype({"k": "int8"})
    index = cudf.Index([], dtype=dtype)
    destination = BytesIO() if use_buffer else tmp_path / "existing.parquet"
    if not use_buffer:
        destination.touch()
    cudf.DataFrame(index=index).to_parquet(
        destination, engine="pyarrow", index=None
    )
    assert pq.read_schema(destination).types == [dtype.to_arrow()]


@pytest.mark.parametrize("index", [True, None, False])
def test_index_only_buffer_preserves_attrs(index):
    labels = cudf.Index([4, 5], name="row") if index else cudf.RangeIndex(0)
    frame = cudf.DataFrame(index=labels)
    frame.attrs = {"unit": "ms"}
    data = frame.to_parquet(None, engine="pyarrow", index=index)
    assert isinstance(data, bytes)
    result = pd.read_parquet(BytesIO(data), engine="pyarrow")
    assert result.attrs == frame.attrs
    assert result.index.tolist() == labels.to_arrow().to_pylist()


def test_index_only_empty_range_is_metadata_only():
    destination = BytesIO()
    frame = cudf.DataFrame(index=cudf.RangeIndex(0, name="row"))
    frame.to_parquet(destination, engine="pyarrow", index=None)
    schema = pq.read_schema(destination)
    assert not schema.names
    assert schema.pandas_metadata["index_columns"][0]["kind"] == "range"


@pytest.mark.parametrize("use_buffer", [False, True])
@pytest.mark.parametrize("row_count", [0, 2])
def test_pyarrow_empty_column_multiindex_writes_parquet(
    tmp_path, use_buffer, row_count
):
    expected = pd.DataFrame(
        index=pd.RangeIndex(row_count, name="row"),
        columns=pd.MultiIndex(levels=[["unused"], []], codes=[[], []]),
    )
    destination = BytesIO() if use_buffer else tmp_path / "empty.parquet"
    with cudf.option_context("mode.pandas_compatible", True):
        cudf.from_pandas(expected).to_parquet(destination, engine="pyarrow")
    reference = BytesIO()
    expected.to_parquet(
        reference, engine="pyarrow", index=True if row_count else None
    )
    pd.testing.assert_frame_equal(
        pq.read_table(destination).to_pandas(),
        pq.read_table(reference).to_pandas(),
    )


@pytest.mark.parametrize("dataset", [False, True])
@pytest.mark.parametrize("multi", [False, True])
@pytest.mark.parametrize(
    "dtype, label",
    [("int64", 2**53 + 1), ("uint64", 2**64 - 1), ("bool", None)],
)
def test_pyarrow_empty_columns_preserve_nullable_index(
    tmp_path, dataset, multi, dtype, label
):
    index = cudf.Index([label, None], dtype=dtype, name="row")
    rows = (
        cudf.MultiIndex.from_arrays([index, ["a", "b"]], names=["row", "key"])
        if multi
        else index
    )
    frame = cudf.DataFrame(index=rows)
    path = tmp_path / "output"
    if not dataset:
        path.touch()
    options = {"basename_template": "part-{i}.parquet"} if dataset else {}
    with cudf.option_context("mode.pandas_compatible", True):
        frame.to_parquet(path, engine="pyarrow", **options)
    stored = pq.read_table(path).column("row")
    assert stored.type == pa.from_numpy_dtype(dtype)
    assert stored.to_pylist() == [label, None]


def test_pyarrow_empty_columns_shared_schema_writes_file(tmp_path):
    path = tmp_path / "empty.parquet"
    path.touch()
    frame = pd.DataFrame(index=pd.RangeIndex(3, name="row"))
    metadata = []
    with cudf.option_context("mode.pandas_compatible", True):
        cudf.from_pandas(frame).to_parquet(
            path,
            engine="pyarrow",
            index=True,
            metadata_collector=metadata,
            schema=pa.schema([("row", pa.int64())]),
        )
    assert len(metadata) == 1
    assert metadata[0].row_group(0).column(0).file_path == ""
    assert path.is_file()
    pd.testing.assert_frame_equal(pq.read_table(path).to_pandas(), frame)


@pytest.mark.parametrize(
    "options,exception",
    [
        ({"root_path": "unused"}, ValueError),
        ({"invalid_writer_option": 7}, TypeError),
        ({"metadata_collector": ()}, AttributeError),
        ({"metadata_collector": SimpleNamespace(append=None)}, TypeError),
        ({"index": False}, ValueError),
        ({"compression": "not_a_codec"}, pa.ArrowException),
    ],
)
def test_pyarrow_index_only_preserves_file_on_invalid_setup(
    tmp_path, options, exception
):
    destination = tmp_path / "data.parquet"
    destination.write_bytes(b"existing file")
    frame = cudf.DataFrame(index=cudf.Index([10, 20], name="row"))
    with (
        cudf.option_context("mode.pandas_compatible", True),
        pytest.raises(exception),
    ):
        frame.to_parquet(destination, engine="pyarrow", **options)
    assert destination.read_bytes() == b"existing file"


@pytest.mark.parametrize("existing_directory", [True, False])
def test_pyarrow_index_only_subtree_filesystem_uri(
    tmp_path, existing_directory
):
    child = tmp_path / "output"
    if existing_directory:
        child.mkdir()
    else:
        child.touch()
    expected = pd.DataFrame(index=pd.Index([3, 8], name="label"))
    with cudf.option_context("mode.pandas_compatible", True):
        cudf.from_pandas(expected).to_parquet(
            "output", filesystem=tmp_path.as_uri(), engine="pyarrow"
        )
    assert child.is_dir() == existing_directory
    pd.testing.assert_frame_equal(pq.read_table(child).to_pandas(), expected)


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("backend", ["file", "memory"])
@pytest.mark.parametrize(
    "index",
    [
        pd.RangeIndex(4, name="rows"),
        pd.Index([1, None, 3, 4], dtype="Int8"),
        pd.Index([1, 2, 3, 4], name="café"),
        pd.Index([1, 2, 3, 4], name=r"a\b"),
    ],
)
def test_index_only_append_preserves_physical_name(
    tmp_path, legacy, backend, index
):
    import fsspec

    fs = fsspec.filesystem(backend)
    path = str(tmp_path / "data")
    data = pd.DataFrame(index=index)
    first = data.iloc[:2]
    table = (
        cudf.from_pandas(first).to_arrow(preserve_index=True)
        if legacy
        else pa.Table.from_pandas(first, preserve_index=True)
    )
    pq.write_to_dataset(
        table, path, filesystem=fs, basename_template="a-{i}.parquet"
    )
    destination = f"memory://{path}" if backend == "memory" else path
    with cudf.option_context("mode.pandas_compatible", True):
        cudf.from_pandas(data.iloc[2:]).to_parquet(
            destination,
            engine="pyarrow",
            filesystem=fs,
            basename_template="b-{i}.parquet",
        )
    result = pq.read_table(path, filesystem=fs)
    assert result.column_names == table.column_names
    assert result.column(0).combine_chunks().equals(pa.array(index))
    assert result.to_pandas().index.name == index.name


@pytest.mark.parametrize("field", ["row", "__index_level_0__"])
@pytest.mark.parametrize("explicit", [False, True])
def test_index_only_partition_needs_non_partition_column(
    tmp_path, field, explicit
):
    row = cudf.RangeIndex(10, 12, name="row")
    options = {"partition_cols": [field]}
    if explicit:
        options = {
            "partitioning": ds.partitioning(
                pa.schema([(field, pa.int64()), ("absent", pa.int64())]),
                flavor="hive",
            )
        }
    old = tmp_path / f"{field}=10" / "previous.parquet"
    old.parent.mkdir(parents=True)
    pq.write_table(pa.table({"v": [8]}), old)
    original = old.read_bytes()
    with (
        cudf.option_context("mode.pandas_compatible", True),
        pytest.raises(ValueError, match="at least one non-partition field"),
    ):
        cudf.DataFrame(index=row).to_parquet(
            tmp_path,
            engine="pyarrow",
            existing_data_behavior="delete_matching",
            **options,
        )
    assert old.read_bytes() == original


def test_dataset_options_preserve_rows_and_callbacks(tmp_path):
    frame = pd.DataFrame(index=pd.RangeIndex(10, 25, 5, name="rows"))
    path = tmp_path / "dataset"
    visited = []
    with cudf.option_context("mode.pandas_compatible", True):
        cudf.from_pandas(frame).to_parquet(
            path,
            engine="pyarrow",
            max_rows_per_file=1,
            row_group_size=1,
            basename_template="part-{i}.parquet",
            file_visitor=lambda f: visited.append(f.path),
        )
    assert sorted(visited) == [
        str(path / f"part-{i}.parquet") for i in range(3)
    ]
    pd.testing.assert_frame_equal(
        pq.read_table(path).to_pandas().sort_index(), frame
    )


def test_literal_dataset_root_and_transaction(tmp_path):
    import fsspec

    path = f"/{tmp_path.name}/batch-*"
    fs = fsspec.filesystem("memory")
    with fs.transaction:
        for i, index in enumerate((None, True)):
            cudf.DataFrame(
                {"a": [i]}, index=cudf.RangeIndex(i, i + 1)
            ).to_parquet(
                "memory://" + path,
                engine="pyarrow",
                filesystem=fs,
                index=index,
                basename_template=f"{i}-{{i}}.parquet",
            )
    assert not fs.exists(path.replace("*", "0"))
    assert pq.read_table(path, filesystem=fs).column(
        "__index_level_0__"
    ).to_pylist() == [0, 1]


def test_index_only_existing_schema_mismatch(tmp_path):
    frame = cudf.DataFrame(index=cudf.RangeIndex(3, name="rows"))
    pq.write_to_dataset(frame.to_arrow(preserve_index=True), tmp_path)
    with (
        cudf.option_context("mode.pandas_compatible", True),
        pytest.raises(ValueError, match="existing RangeIndex field"),
    ):
        frame.to_parquet(
            tmp_path,
            engine="pyarrow",
            schema=pa.schema([("rows", pa.int64())]),
        )
    assert len(list(tmp_path.glob("*.parquet"))) == 1


def test_index_only_field_on_subtree_root(tmp_path):
    import pyarrow.fs as fs

    table = pa.Table.from_pandas(pd.DataFrame({"v": [1]}))
    pq.write_table(table, tmp_path / "old.parquet")
    subtree = fs.SubTreeFileSystem(str(tmp_path), fs.LocalFileSystem())
    with (
        cudf.option_context("mode.pandas_compatible", True),
        pytest.raises(ValueError, match="metadata-only RangeIndex"),
    ):
        cudf.DataFrame(index=cudf.RangeIndex(2)).to_parquet(
            "",
            engine="pyarrow",
            filesystem=subtree,
            existing_data_behavior="delete_matching",
        )
    assert pq.read_table(tmp_path).equals(table)


@pytest.mark.parametrize(
    "rows,schema",
    [
        (pd.RangeIndex(3, name="row"), pa.schema([])),
        (
            pd.MultiIndex.from_tuples([(1, 2)], names=["a", "b"]),
            pa.schema([("a", pa.int64())]),
        ),
    ],
)
def test_incomplete_schema_preserves_existing_file(tmp_path, rows, schema):
    path = tmp_path / "existing.parquet"
    path.write_bytes(b"original")
    with (
        cudf.option_context("mode.pandas_compatible", True),
        pytest.raises(ValueError, match="index levels"),
    ):
        cudf.from_pandas(pd.DataFrame(index=rows)).to_parquet(
            path, engine="pyarrow", schema=schema
        )
    assert path.read_bytes() == b"original"


@pytest.mark.parametrize("compatible", [False, True])
@pytest.mark.parametrize("backend", ["file", "memory"])
def test_append_named_physical_range(tmp_path, compatible, backend):
    import fsspec

    path = str(tmp_path / "append")
    fs = fsspec.filesystem(backend)
    data = pd.DataFrame(
        {"value": [10, 20, 30, 40]}, index=pd.RangeIndex(1, 5, name="rows")
    )
    pq.write_to_dataset(
        pa.Table.from_pandas(data.iloc[:2], preserve_index=True),
        path,
        filesystem=fs,
    )
    with cudf.option_context("mode.pandas_compatible", compatible):
        cudf.from_pandas(data.iloc[2:]).to_parquet(
            path, engine="pyarrow", filesystem=fs
        )
    result = pq.read_table(path, filesystem=fs).to_pandas()
    pd.testing.assert_frame_equal(result.sort_index(), data)


@pytest.mark.parametrize("conflict", [False, True])
def test_append_preserves_incompatible_physical_index(tmp_path, conflict):
    original = pd.DataFrame({"v": [1]}, index=pd.Index([2], name="row"))
    path = tmp_path / "old.parquet"
    original.to_parquet(path)
    before = path.read_bytes()
    data = {"v": [3]}
    if conflict:
        data["row"] = [4]
    incoming = cudf.DataFrame(data, index=cudf.RangeIndex(1, name="other"))
    with pytest.raises(ValueError, match="Parquet index"):
        incoming.to_parquet(tmp_path, engine="pyarrow")
    assert list(tmp_path.iterdir()) == [path]
    assert path.read_bytes() == before


def test_full_directory_replacement_ignores_old_schema(tmp_path):
    old = tmp_path / "old.parquet"
    old.write_bytes(b"invalid footer")
    frame = cudf.DataFrame({"v": [1]}, index=cudf.RangeIndex(1, name="row"))
    frame.to_parquet(
        tmp_path, engine="pyarrow", existing_data_behavior="delete_matching"
    )
    assert not old.exists()
    pd.testing.assert_frame_equal(
        pq.read_table(tmp_path).to_pandas(), frame.to_pandas()
    )


@pytest.mark.parametrize("field", ["part", "__index_level_0__"])
def test_partition_replacement_uses_target_schema(tmp_path, field):
    old = tmp_path / f"{field}=7" / "part-0.parquet"
    old.parent.mkdir()
    frame = cudf.DataFrame({"v": [2]}, index=cudf.RangeIndex(7, 8, name="row"))
    if field == "part":
        old.write_bytes(b"unreadable footer")
        frame["part"] = 7
    else:
        pd.DataFrame({"v": [1]}).to_parquet(old)
    frame.to_parquet(
        tmp_path,
        engine="pyarrow",
        partition_cols=[field],
        basename_template="part-{i}.parquet",
        existing_data_behavior="delete_matching"
        if field == "part"
        else "overwrite_or_ignore",
    )
    assert pq.ParquetFile(old).read()["v"].to_pylist() == [2]


@pytest.mark.parametrize("compatible", [False, True])
@pytest.mark.parametrize("name", ["café", r"a\b"])
def test_index_only_default_append_and_projection(tmp_path, compatible, name):
    path = tmp_path / "dataset"
    with cudf.option_context("mode.pandas_compatible", compatible):
        for start, stop in [(10, 10), (10, 11), (11, 12)]:
            frame = cudf.DataFrame(
                index=cudf.RangeIndex(start, stop, name=name)
            )
            frame.to_parquet(path, engine="pyarrow")
        result = cudf.read_parquet(path, columns=[])
    assert result.index.name == name
    assert sorted(result.index.to_arrow().to_pylist()) == [10, 11]


@pytest.mark.parametrize("dataset", [False, True])
@pytest.mark.parametrize("kind", ["float", "timestamp", "struct"])
def test_index_only_preserves_arrow_values(tmp_path, dataset, kind):
    if kind == "float":
        index = cudf.Index([float("nan"), None, 10.0], nan_as_null=False)
    elif kind == "timestamp":
        index = (
            cudf.DatetimeIndex(["2025-11-02 05:30", "2025-11-02 06:30"])
            .tz_localize("UTC")
            .tz_convert("America/New_York")
        )
        _ = index.hour  # Cache the repeated local wall time.
    else:
        index = cudf.Index([{"k": 1}], dtype=cudf.StructDtype({"k": "int8"}))
    frame = cudf.DataFrame(index=index)
    expected = frame.to_arrow(preserve_index=True)
    path = tmp_path if dataset else tmp_path / "existing.parquet"
    pq.write_table(expected, path / "a.parquet" if dataset else path)
    with cudf.option_context("mode.pandas_compatible", True):
        frame.to_parquet(path, engine="pyarrow")
    written = (
        next(p for p in path.iterdir() if p.name != "a.parquet")
        if dataset
        else path
    )
    actual = pq.read_table(written).column(0)
    assert actual.type == expected.column(0).type
    if kind == "float":
        assert actual.is_null().to_pylist() == [False, True, False]
        assert actual.is_nan().to_pylist() == [True, None, False]
    else:
        assert actual.equals(expected.column(0))
    assert len(cudf.read_parquet(path)) == len(index) * (2 if dataset else 1)


def test_index_only_file_native_schema(tmp_path):
    path = tmp_path / "existing.parquet"
    path.touch()
    frame = cudf.DataFrame(index=cudf.Index([2, 4]))
    schema = frame.to_arrow(preserve_index=True).schema
    with cudf.option_context("mode.pandas_compatible", True):
        frame.to_parquet(path, engine="pyarrow", schema=schema)
    pd.testing.assert_frame_equal(
        pq.read_table(path).to_pandas(), frame.to_pandas()
    )


def test_index_only_failed_timestamp_conversion_preserves_file(tmp_path):
    path = tmp_path / "existing.parquet"
    pq.write_table(pa.table({"a": [1]}), path)
    before = path.read_bytes()
    index = cudf.DatetimeIndex(["2023-01-01 00:00:00.000001"])
    with (
        cudf.option_context("mode.pandas_compatible", True),
        pytest.raises(pa.ArrowInvalid),
    ):
        cudf.DataFrame(index=index).to_parquet(
            path, engine="pyarrow", coerce_timestamps="ms"
        )
    assert path.read_bytes() == before


@pytest.mark.parametrize("dtype", [None, pa.int8(), pa.decimal128(20, 0)])
def test_incompatible_physical_index_type(tmp_path, dtype):
    frame = cudf.DataFrame(index=cudf.RangeIndex(2, name="row"))
    old = tmp_path / "old.parquet"
    frame.to_pandas().to_parquet(old, index=True)
    schema = None
    if dtype is None:
        frame = cudf.DataFrame(
            index=cudf.Index([3, 4], dtype="int8", name="row")
        )
    else:
        schema = pa.schema([("row", dtype)])
    with (
        cudf.option_context("mode.pandas_compatible", True),
        pytest.raises(ValueError, match="index type"),
    ):
        frame.to_parquet(tmp_path, engine="pyarrow", schema=schema)
    assert list(tmp_path.iterdir()) == [old]


@pytest.mark.parametrize("data", [{}, {"v": [1]}])
def test_explicit_schema_keeps_index_metadata(tmp_path, data):
    first = pd.DataFrame(data, index=pd.RangeIndex(10, 11, name="row"))
    first.to_parquet(tmp_path / "z-0.parquet", index=True)
    second = pd.DataFrame(data, index=pd.RangeIndex(11, 12, name="row"))
    schema = pa.Table.from_pandas(
        second.reset_index()[[*data, "row"]], preserve_index=False
    ).schema
    with cudf.option_context("mode.pandas_compatible", True):
        cudf.from_pandas(second).to_parquet(
            tmp_path,
            engine="pyarrow",
            basename_template="a-{i}.parquet",
            schema=schema,
        )
    pd.testing.assert_frame_equal(
        pd.read_parquet(tmp_path).sort_index(), pd.concat([first, second])
    )


@pytest.mark.parametrize("partitioned", [False, True])
@pytest.mark.parametrize("unreadable", [True, False])
def test_index_only_overwrite_ignores_replaced_footer(
    tmp_path, partitioned, unreadable
):
    folder = tmp_path / "part=7" if partitioned else tmp_path
    folder.mkdir(exist_ok=True)
    old = folder / "part-0.parquet"
    if unreadable:
        old.write_bytes(b"invalid footer")
    else:
        pd.DataFrame({"v": [1]}).to_parquet(old)
    if partitioned:
        index = cudf.MultiIndex.from_arrays([[7], [3]], names=["part", "row"])
    else:
        index = cudf.RangeIndex(3, 4, name="row")
    with cudf.option_context("mode.pandas_compatible", True):
        cudf.DataFrame(index=index).to_parquet(
            tmp_path,
            engine="pyarrow",
            partition_cols=["part"] if partitioned else None,
            existing_data_behavior="delete_matching"
            if partitioned
            else "overwrite_or_ignore",
            basename_template="part-{i}.parquet",
        )
    assert pq.ParquetFile(old).read().column(0).to_pylist() == [3]


def test_index_only_replacement_checks_surviving_partition(tmp_path):
    for part in (7, 8):
        folder = tmp_path / f"part={part}"
        folder.mkdir()
        pd.DataFrame({"v": [1]}).to_parquet(folder / "part-0.parquet")
    index = cudf.MultiIndex.from_arrays([[7], [3]], names=["part", "row"])
    with (
        cudf.option_context("mode.pandas_compatible", True),
        pytest.raises(ValueError, match="metadata-only RangeIndex"),
    ):
        cudf.DataFrame(index=index).to_parquet(
            tmp_path,
            engine="pyarrow",
            partition_cols=["part"],
            existing_data_behavior="delete_matching",
        )
    assert pq.read_table(tmp_path)["v"].to_pylist() == [1, 1]


def test_index_only_rejects_hidden_partition(tmp_path):
    index = cudf.MultiIndex.from_arrays([[7], [3]], names=[None, "row"])
    with (
        cudf.option_context("mode.pandas_compatible", True),
        pytest.raises(ValueError, match="hidden partition"),
    ):
        cudf.DataFrame(index=index).to_parquet(
            tmp_path, engine="pyarrow", partition_cols=["__index_level_0__"]
        )
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("nested", [False, True])
def test_index_only_append_checks_encoded_timestamp_unit(tmp_path, nested):
    index = cudf.DatetimeIndex(["2023-01-01 00:00:00.001000"], name="row")
    if nested:
        index = cudf.Index(
            [{"k": index[0]}],
            name="row",
            dtype=cudf.StructDtype({"k": "datetime64[us]"}),
        )
    frame = cudf.DataFrame(index=index)
    frame.to_parquet(tmp_path, engine="pyarrow", coerce_timestamps="ms")
    frame.to_parquet(tmp_path, engine="pyarrow", coerce_timestamps="ms")
    with pytest.raises(ValueError, match="index type"):
        frame.to_parquet(tmp_path, engine="pyarrow", coerce_timestamps="us")
    assert len(cudf.read_parquet(tmp_path)) == 2


def test_explicit_schema_with_matching_range_and_column_names(tmp_path):
    frame = cudf.DataFrame(
        {"row": [1, 2]}, index=cudf.RangeIndex(3, 5, name="row")
    )
    schema = frame.to_arrow(preserve_index=True).schema
    frame.to_parquet(tmp_path, engine="pyarrow", schema=schema)
    pd.testing.assert_frame_equal(pd.read_parquet(tmp_path), frame.to_pandas())


@pytest.mark.parametrize("partitioned", [False, True])
def test_index_only_delete_without_creating_dirs(tmp_path, partitioned):
    folder = tmp_path / "part=7" if partitioned else tmp_path
    folder.mkdir(exist_ok=True)
    old = folder / "part-0.parquet"
    pd.DataFrame({"v": [1]}).to_parquet(old)
    index = (
        cudf.MultiIndex.from_arrays([[7], [3]], names=["part", "row"])
        if partitioned
        else cudf.RangeIndex(3, 4)
    )
    frame = cudf.DataFrame(index=index)
    options = dict(
        engine="pyarrow",
        existing_data_behavior="delete_matching",
        create_dir=False,
        partition_cols=["part"] if partitioned else None,
    )
    with pytest.raises(ValueError, match="metadata-only RangeIndex"):
        frame.to_parquet(tmp_path, **options)
    frame.to_parquet(tmp_path, **options, basename_template="part-{i}.parquet")
    assert pq.ParquetFile(old).read().column(0).to_pylist() == [3]


@pytest.mark.parametrize(
    "flavor,name", [("filename", "part"), (None, "_part")]
)
def test_index_only_partition_path(tmp_path, flavor, name):
    partitioning = ds.partitioning(
        pa.schema([(name, pa.int64())]), flavor=flavor
    )
    if flavor == "filename":
        pd.DataFrame({"v": [1]}).to_parquet(tmp_path / "old.parquet")
    index = cudf.MultiIndex.from_arrays([[7], [3]], names=[name, "row"])
    cudf.DataFrame(index=index).to_parquet(
        tmp_path,
        engine="pyarrow",
        partitioning=partitioning,
        existing_data_behavior="delete_matching",
    )
    result = pq.read_table(tmp_path, partitioning=partitioning)
    assert result[name].to_pylist() == [7]
    assert result["row"].to_pylist() == [3]


@pytest.mark.parametrize("explicit", [False, True])
def test_index_only_unicode_partition_preserves_sibling(tmp_path, explicit):
    options = {"partition_cols": ["café"]}
    if explicit:
        options = {
            "partitioning": ds.partitioning(
                pa.schema([("café", pa.int64())]), flavor="hive"
            )
        }

    def write(parts):
        index = cudf.MultiIndex.from_arrays(
            [parts, parts], names=["café", "row"]
        )
        cudf.DataFrame(index=index).to_parquet(
            tmp_path,
            engine="pyarrow",
            existing_data_behavior="delete_matching",
            **options,
        )

    write([7, 8])
    # Discover the partition without assuming how the filesystem encodes
    # the non-ASCII field name. Check that it holds the untouched row.
    (sibling,) = tmp_path.glob("*=8/*.parquet")
    original = sibling.read_bytes()
    assert pq.read_table(BytesIO(original)).to_pydict() == {"row": [8]}
    write([7])
    assert sibling.read_bytes() == original


@pytest.mark.parametrize("replaced", [True, False])
def test_index_only_nan_partition(tmp_path, replaced):
    key = "nan" if replaced else "__HIVE_DEFAULT_PARTITION__"
    folder = tmp_path / f"part={key}"
    folder.mkdir()
    old = folder / "old.parquet"
    pd.DataFrame({"v": [1]}).to_parquet(old)
    index = cudf.MultiIndex.from_arrow(
        pa.table({"part": [float("nan")], "row": [3]})
    )
    frame = cudf.DataFrame(index=index)
    options = dict(
        engine="pyarrow",
        partition_cols=["part"],
        existing_data_behavior="delete_matching",
    )
    if replaced:
        frame.to_parquet(tmp_path, **options)
        assert not old.exists()
    else:
        with pytest.raises(ValueError, match="metadata-only RangeIndex"):
            frame.to_parquet(tmp_path, **options)


def test_index_only_logical_name_mismatch(tmp_path):
    cudf.DataFrame(index=cudf.RangeIndex(2, name="left")).to_parquet(
        tmp_path, engine="pyarrow"
    )
    with pytest.raises(ValueError, match="Parquet index"):
        cudf.DataFrame(index=cudf.RangeIndex(2, name="right")).to_parquet(
            tmp_path, engine="pyarrow"
        )
    cudf.DataFrame(index=cudf.Index([2], name="left")).to_parquet(
        tmp_path, engine="pyarrow"
    )
    result = pq.read_table(tmp_path).to_pandas()
    assert result.index.name == "left"
    assert sorted(result.index.tolist()) == [0, 1, 2]


@pytest.mark.parametrize("name", ["row", b"row", "café".encode(), 42])
def test_index_only_buffer_index_name(name):
    frame = cudf.DataFrame(index=cudf.Index([4, 5], name=name))
    sink = BytesIO()
    frame.to_parquet(sink, engine="pyarrow")
    expected = name.decode() if isinstance(name, bytes) else name
    assert pq.read_table(sink).to_pandas().index.name == expected


def test_index_only_metadata_names(tmp_path):
    df = cudf.DataFrame(index=cudf.RangeIndex(2, name=42))
    df.to_parquet(tmp_path / "number", engine="pyarrow")
    assert pq.read_table(tmp_path / "number").to_pandas().index.name == 42
    names = ["a\\b", "__index_level_0__"]
    df = cudf.DataFrame(
        index=cudf.MultiIndex.from_arrays([[1], [2]], names=names)
    )
    df.to_parquet(tmp_path / "multi", engine="pyarrow")
    table = pq.read_table(tmp_path / "multi")
    assert table.to_pandas().index.names == names
    schema = table.schema
    assert len(set(schema.names)) == 2
    assert schema.pandas_metadata["index_columns"] == schema.names
    assert [c["name"] for c in schema.pandas_metadata["columns"]] == names


def test_index_only_categorical(tmp_path):
    index = pd.CategoricalIndex(["a", "b"], name="row")
    cudf.from_pandas(pd.DataFrame(index=index)).to_parquet(
        tmp_path, engine="pyarrow"
    )
    pd.testing.assert_index_equal(
        pq.read_table(tmp_path).to_pandas().index, index
    )


@pytest.mark.parametrize("dtype", [pa.float64(), pa.decimal128(20, 0)])
def test_range_schema_rejects_data_cast(tmp_path, dtype):
    frame = cudf.DataFrame(
        {"value": [1]}, index=cudf.RangeIndex(1, name="row")
    )
    frame.to_parquet(tmp_path, engine="pyarrow")
    schema = pa.schema([("value", dtype), ("__index_level_0__", pa.int64())])
    with pytest.raises(ValueError, match="data"):
        frame.to_parquet(tmp_path, engine="pyarrow", schema=schema)
    assert len(cudf.read_parquet(tmp_path)) == 1


def test_index_only_schema_cannot_drop_data(tmp_path):
    pd.DataFrame({"value": [1]}, index=pd.Index([1], name="row")).to_parquet(
        tmp_path / "z.parquet"
    )
    schema = pa.schema([("row", pa.int64())])
    with pytest.raises(ValueError, match="data"):
        cudf.DataFrame(index=cudf.RangeIndex(2, name="row")).to_parquet(
            tmp_path, engine="pyarrow", schema=schema
        )
    assert pq.read_table(tmp_path)["value"].to_pylist() == [1]


def test_index_only_unicode_schema_projection(tmp_path):
    frame = cudf.DataFrame(index=cudf.RangeIndex(2, name="café"))
    frame.to_parquet(
        tmp_path, engine="pyarrow", schema=pa.schema([("café", pa.int64())])
    )
    assert cudf.read_parquet(tmp_path, columns=[]).index.name == "café"


def test_index_only_replace_hidden_during_discovery(tmp_path, monkeypatch):
    path = tmp_path / "existing.parquet"
    pd.DataFrame(index=pd.Index([1], name="row")).to_parquet(path, index=True)
    replace = os.replace

    def publish(staged, destination):
        assert pq.read_table(tmp_path).to_pandas().index.tolist() == [1]
        replace(staged, destination)

    monkeypatch.setattr(os, "replace", publish)
    frame = cudf.DataFrame(index=cudf.Index([4, 5], name="row"))
    frame.to_parquet(path, engine="pyarrow")
    assert pq.read_table(tmp_path).to_pandas().index.tolist() == [4, 5]


@pytest.mark.parametrize(
    "backend", [None, "uri", "nested", "fsspec", "wrapped"]
)
def test_index_only_failed_replace_keeps_original(
    tmp_path, monkeypatch, backend
):
    import pyarrow.fs as fs

    path = tmp_path / "existing.parquet"
    filesystem = None
    target = path
    if backend == "uri":
        filesystem = tmp_path.as_uri()
        target = path.name
    elif backend == "nested":
        parent = fs.SubTreeFileSystem(
            str(tmp_path.parent), fs.LocalFileSystem()
        )
        filesystem = fs.SubTreeFileSystem(tmp_path.name, parent)
        target = "/" + path.name
    elif backend in {"fsspec", "wrapped"}:
        import fsspec

        filesystem = fsspec.filesystem("file", skip_instance_cache=True)
        if backend == "wrapped":
            filesystem = fs.PyFileSystem(fs.FSSpecHandler(filesystem))
    path.write_bytes(b"original")

    def fail(src, dst):
        assert path.read_bytes() == b"original"
        assert pq.read_table(src).num_rows == 2
        raise OSError("replacement failed")

    metadata = []
    monkeypatch.setattr("os.replace", fail)
    with pytest.raises(OSError, match="replacement failed"):
        cudf.DataFrame(index=cudf.RangeIndex(2)).to_parquet(
            target,
            filesystem=filesystem,
            engine="pyarrow",
            metadata_collector=metadata,
        )
    assert metadata == []
    assert path.read_bytes() == b"original"
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("use_range", [True, False])
@pytest.mark.parametrize("multi_columns", [False, True])
def test_index_only_generated_label(use_range, multi_columns):
    name = "__index_level_0__"
    index = (
        cudf.RangeIndex(2, name=name)
        if use_range
        else cudf.Index([4, 5], name=name)
    )
    frame = cudf.DataFrame(index=index)
    if multi_columns:
        frame.columns = pd.MultiIndex.from_tuples([], names=["a", "b"])
    buffer = BytesIO()
    assert frame.to_parquet(buffer, engine="pyarrow") is None
    result = pq.read_table(buffer).to_pandas().index
    assert result.name == name
    assert result.tolist() == index.to_pandas().tolist()


def test_index_only_storage_options_local_path(tmp_path):
    path = tmp_path / "out.parquet"
    path.write_bytes(b"original")
    frame = cudf.DataFrame(index=cudf.RangeIndex(2))
    options = {"engine": "pyarrow", "storage_options": {"auto_mkdir": True}}
    with pytest.raises(ValueError, match="storage_options"):
        frame.to_parquet(path, **options)
    assert path.read_bytes() == b"original"
    frame.to_parquet(path.as_uri(), **options)
    assert pq.read_table(path).num_rows == 2


def test_index_only_storage_options_with_buffer():
    frame = cudf.DataFrame(index=cudf.RangeIndex(2))
    sink = pa.BufferOutputStream()
    with pytest.raises(ValueError, match="storage_options"):
        frame.to_parquet(
            sink, engine="pyarrow", storage_options={"auto_mkdir": True}
        )
    assert sink.tell() == 0
    frame.to_parquet(sink, engine="pyarrow", storage_options={})
    assert pq.read_table(sink.getvalue()).num_rows == 2


@pytest.mark.parametrize("retry", [False, True])
@pytest.mark.parametrize("template", [None, "part-{i}.parquet"])
def test_index_only_empty_basename_template(tmp_path, retry, template):
    path = tmp_path / "out"
    if retry:
        # An interrupted first write can leave just the directory.
        path.mkdir()
    options = {"basename_template": template} if template is not None else {}
    metadata = []
    frame = cudf.DataFrame(index=cudf.Index([], dtype="int64", name="row"))
    frame.to_parquet(
        path, engine="pyarrow", metadata_collector=metadata, **options
    )
    (fragment,) = path.iterdir()
    if template is not None:
        assert fragment.name == "part-0.parquet"
    assert metadata[0].row_group(0).column(0).file_path == fragment.name
    assert pq.read_table(path).to_pandas().index.name == "row"
    cudf.DataFrame(index=cudf.Index([3], name="row")).to_parquet(
        path, engine="pyarrow"
    )
    assert pq.read_table(path).to_pandas().index.tolist() == [3]


@pytest.mark.parametrize("use_fsspec", [False, True])
def test_index_only_interrupted_empty_dataset(
    tmp_path, monkeypatch, use_fsspec
):
    import fsspec

    path = tmp_path / "out"
    frame = cudf.DataFrame(index=cudf.Index([], dtype="int64", name="row"))
    metadata = []
    options = {
        "engine": "pyarrow",
        "filesystem": fsspec.filesystem("file") if use_fsspec else None,
        "metadata_collector": metadata,
        "basename_template": "part-{i}.parquet",
    }

    def interrupt(table, where, **kwargs):
        with open(where, "wb") as f:
            f.write(b"PAR1")
        raise OSError("interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(pq, "write_table", interrupt)
        with pytest.raises(OSError, match="interrupted"):
            frame.to_parquet(path, **options)
    assert not list(path.iterdir())
    assert metadata == []

    # A process killed before cleanup can leave a hidden staging file.
    (path / ".cudf-parquet-abandoned").write_bytes(b"PAR1")
    frame.to_parquet(path, **options)
    assert pq.read_table(path).to_pandas().index.name == "row"
    assert metadata[0].row_group(0).column(0).file_path == "part-0.parquet"


def test_index_only_fsspec_seed_cleanup_failure(tmp_path, monkeypatch):
    import fsspec

    fs = fsspec.filesystem("memory", skip_instance_cache=True)
    path = str(tmp_path / "out")

    def deny_delete(*args, **kwargs):
        raise PermissionError("cannot delete staged object")

    frame = cudf.DataFrame(index=cudf.RangeIndex(0, name="row"))
    metadata = []
    with monkeypatch.context() as patch:
        patch.setattr(fs, "rm", deny_delete)
        frame.to_parquet(
            path,
            engine="pyarrow",
            filesystem=fs,
            metadata_collector=metadata,
            basename_template="part-{i}.parquet",
        )
    assert metadata[0].row_group(0).column(0).file_path == "part-0.parquet"
    assert pq.read_table(path, filesystem=fs).to_pandas().index.name == "row"
    assert any(".cudf-parquet-" in name for name in fs.ls(path, detail=False))
    fs.rm(path, recursive=True)


@pytest.fixture(params=["raw", "wrapped"])
def transaction_filesystem(request):
    import fsspec
    import pyarrow.fs as pafs

    fs = fsspec.filesystem("file", skip_instance_cache=True)
    if request.param == "wrapped":
        return fs, pafs.PyFileSystem(pafs.FSSpecHandler(fs))
    return fs, fs


@pytest.mark.parametrize("name", [None, "row"])
def test_index_only_dataset_transaction(
    tmp_path, transaction_filesystem, name
):
    fs, destination = transaction_filesystem
    path = tmp_path / "out"
    seed = cudf.DataFrame(index=cudf.RangeIndex(0, name=name))
    batch = cudf.DataFrame(index=cudf.Index([4, 5], name=name))
    with pytest.raises(RuntimeError, match="abort"), fs.transaction:
        for frame in (seed, batch):
            frame.to_parquet(path, engine="pyarrow", filesystem=destination)
        raise RuntimeError("abort")
    assert not list(path.iterdir())
    with fs.transaction:
        for frame in (seed, batch):
            frame.to_parquet(path, engine="pyarrow", filesystem=destination)
        assert not list(path.iterdir())
    first, second = path.iterdir()
    assert pq.read_schema(first).names == pq.read_schema(second).names
    pd.testing.assert_index_equal(
        pq.read_table(path).to_pandas().index, pd.Index([4, 5], name=name)
    )


@pytest.mark.parametrize("explicit", [True, False])
def test_index_only_transaction_ambiguous_label(
    tmp_path, transaction_filesystem, explicit
):
    fs, destination = transaction_filesystem
    path = tmp_path / "out"
    seed = cudf.DataFrame(index=cudf.RangeIndex(0))
    batch = cudf.DataFrame(index=cudf.Index([7], name="row\nname"))
    schema = (
        pa.Table.from_pandas(seed.to_pandas(), preserve_index=True).schema
        if explicit
        else None
    )
    # Both indexes map to __index_level_0__ but only one is unnamed.
    with pytest.raises(ValueError, match="logical index"), fs.transaction:
        for frame in (seed, batch):
            frame.to_parquet(
                path, engine="pyarrow", filesystem=destination, schema=schema
            )
    assert not list(path.iterdir())

    if explicit:
        schema = pq.read_schema(
            BytesIO(batch.to_parquet(None, engine="pyarrow"))
        )
    with fs.transaction:
        batch.to_parquet(
            path, engine="pyarrow", filesystem=destination, schema=schema
        )
    assert pq.read_table(path).to_pandas().index.name == batch.index.name


def test_index_only_transaction_index_type(tmp_path, transaction_filesystem):
    fs, destination = transaction_filesystem
    path = tmp_path / "out"

    def write(directory, part, value, dtype):
        frame = cudf.DataFrame(
            index=cudf.Index([value], dtype=dtype, name="row")
        )
        frame.to_parquet(
            directory,
            engine="pyarrow",
            filesystem=destination,
            basename_template=f"{part}-{{i}}.parquet",
        )

    with pytest.raises(ValueError, match="index type"), fs.transaction:
        write(path, "a", 1, "int8")
        write(path, "b", 12345, "int64")
    assert not list(path.iterdir())

    # Aborting releases the pending schema. Other paths are independent.
    with fs.transaction:
        write(path, "a", 1, "int64")
        write(path, "b", 12345, "int64")
        write(tmp_path / "other", "a", 1, "int8")
    assert pq.read_table(path).to_pandas().index.tolist() == [1, 12345]


def test_index_only_transaction_timestamp_unit(
    tmp_path, transaction_filesystem
):
    fs, destination = transaction_filesystem
    frame = cudf.DataFrame(
        index=cudf.DatetimeIndex(
            ["2026-01-01"], dtype="datetime64[ns]", name="row"
        )
    )
    with pytest.raises(ValueError, match="index type"), fs.transaction:
        for unit in ["ms", "us"]:
            frame.to_parquet(
                tmp_path,
                engine="pyarrow",
                filesystem=destination,
                coerce_timestamps=unit,
                basename_template=f"{unit}-{{i}}.parquet",
            )
    assert not list(tmp_path.iterdir())


def test_index_only_transaction_delete_matching(
    tmp_path, transaction_filesystem
):
    fs, destination = transaction_filesystem
    old = tmp_path / "part=7" / "old.parquet"
    old.parent.mkdir()
    old.write_bytes(b"original")
    frame = cudf.DataFrame(
        index=cudf.MultiIndex.from_arrays([[7], [3]], names=["part", "row"])
    )
    with pytest.raises(ValueError, match="delete_matching"), fs.transaction:
        frame.to_parquet(
            tmp_path,
            engine="pyarrow",
            filesystem=destination,
            partition_cols=["part"],
            existing_data_behavior="delete_matching",
        )
    assert old.read_bytes() == b"original"
    assert list(old.parent.iterdir()) == [old]


def test_index_only_empty_directory_retry_with_fsspec(tmp_path):
    import fsspec

    fs = fsspec.filesystem("memory")
    path = f"/{tmp_path.name}/out"
    fs.makedirs(path)
    frame = cudf.DataFrame(index=cudf.Index([], dtype="int64", name="row"))
    for _ in range(2):
        frame.to_parquet(path, filesystem=fs, engine="pyarrow")
    assert len(fs.ls(path)) == 1
    assert pq.read_table(path, filesystem=fs).to_pandas().index.name == "row"


@pytest.mark.parametrize(
    "template", ["plain.parquet", "../bad-{i}", "a-{i}-{i}"]
)
def test_index_only_empty_invalid_basename(tmp_path, template):
    frame = cudf.DataFrame(index=cudf.RangeIndex(0))
    with pytest.raises(ValueError, match="basename_template"):
        frame.to_parquet(
            tmp_path / "out", engine="pyarrow", basename_template=template
        )
    assert not list(tmp_path.iterdir())


def test_index_only_file_transaction(tmp_path):
    import fsspec

    fs = fsspec.filesystem("file", skip_instance_cache=True)
    path = tmp_path / "data.parquet"
    path.write_bytes(b"original")
    frame = cudf.DataFrame(index=cudf.Index([4, 5], name="row"))
    with pytest.raises(RuntimeError, match="abort"):
        with fs.transaction:
            frame.to_parquet(path, engine="pyarrow", filesystem=fs)
            assert path.read_bytes() == b"original"
            raise RuntimeError("abort")
    assert path.read_bytes() == b"original"
    with fs.transaction:
        frame.to_parquet(path, engine="pyarrow", filesystem=fs)
        assert path.read_bytes() == b"original"
    assert pq.read_table(path).to_pandas().index.tolist() == [4, 5]


@pytest.mark.parametrize("action", ["open", "write", "close"])
def test_index_only_failed_remote_publication(tmp_path, monkeypatch, action):
    import fsspec

    fs = fsspec.filesystem("memory")
    path = f"/{tmp_path.name}/out.parquet"
    fs.pipe_file(path, b"original")
    frame = cudf.DataFrame(index=cudf.RangeIndex(2))
    metadata = []
    options = dict(
        engine="pyarrow", filesystem=fs, metadata_collector=metadata
    )

    original_open = fs.open

    def open_file(*args, **kwargs):
        if action == "open":
            raise OSError("open failed")
        stream = original_open(*args, **kwargs)
        method = getattr(stream, action)

        def fail(*args, **kwargs):
            if action == "write":
                method(b"PAR1")
            else:
                method()
            raise OSError(f"{action} failed")

        patch.setattr(stream, action, fail)
        return stream

    with monkeypatch.context() as patch:
        patch.setattr(fs, "open", open_file)
        with pytest.raises(OSError, match=f"{action} failed"):
            frame.to_parquet(path, **options)
    assert metadata == []
    assert fs.cat_file(path) == b"original"
    assert fs.ls(f"/{tmp_path.name}", detail=False) == [path]
    frame.to_parquet(path, **options)
    assert len(metadata) == 1
    assert metadata[0].num_rows == 2


@pytest.mark.skipif(
    not shutil.which("setfacl"), reason="needs POSIX ACL support"
)
def test_index_only_file_access_policy(tmp_path):
    path = tmp_path / "existing.parquet"
    path.touch(mode=0o640)
    status = subprocess.run(
        ["setfacl", "-m", "u:65534:r--", path], capture_output=True
    )
    if status.returncode:
        pytest.skip("filesystem does not support POSIX ACLs")
    acl = "system.posix_acl_access"
    before, access = path.stat(), os.getxattr(path, acl)
    cudf.DataFrame(index=cudf.RangeIndex(2)).to_parquet(path, engine="pyarrow")
    after = path.stat()
    assert (before.st_uid, before.st_gid, before.st_mode) == (
        after.st_uid,
        after.st_gid,
        after.st_mode,
    )
    assert os.getxattr(path, acl) == access


def test_index_only_hardlink_write(tmp_path):
    import fsspec

    path = tmp_path / "out.parquet"
    path.write_bytes(b"original")
    link = tmp_path / "latest.parquet"
    link.hardlink_to(path)
    frame = cudf.DataFrame(index=cudf.RangeIndex(2))
    with pytest.raises(OSError, match="hard links"):
        frame.to_parquet(path, engine="pyarrow")
    fs = fsspec.filesystem("file", skip_instance_cache=True)
    with pytest.raises(OSError, match="hard links"), fs.transaction:
        frame.to_parquet(path, engine="pyarrow", filesystem=fs)
    assert path.samefile(link)
    assert path.read_bytes() == b"original"
    with path.open("wb") as sink:
        frame.to_parquet(sink, engine="pyarrow")
    assert pq.read_table(link).num_rows == 2


def test_index_only_symlink_write(tmp_path):
    target = tmp_path / "existing.parquet"
    target.touch()
    link = tmp_path / "link.parquet"
    link.symlink_to(target.name)
    cudf.DataFrame(index=cudf.RangeIndex(2)).to_parquet(link, engine="pyarrow")
    assert link.is_symlink()
    assert pq.read_table(target).to_pandas().index.tolist() == [0, 1]


def test_index_only_file_policy_change(tmp_path, monkeypatch):
    path = tmp_path / "existing.parquet"
    path.write_bytes(b"original")
    path.chmod(0o644)
    copy_mode = shutil.copymode

    def revoke(*args):
        copy_mode(*args)
        path.chmod(0o600)

    monkeypatch.setattr(shutil, "copymode", revoke)
    frame = cudf.DataFrame(index=cudf.RangeIndex(2))
    metadata = []
    with pytest.raises(OSError, match="changed"):
        frame.to_parquet(path, engine="pyarrow", metadata_collector=metadata)
    assert not metadata
    assert path.read_bytes() == b"original"
    assert path.stat().st_mode & 0o777 == 0o600


@pytest.mark.parametrize("flavor", ["hive", "filename"])
@pytest.mark.parametrize(
    "rollover,open_files",
    [(False, 0), (False, 1), (False, 2), (True, 0), (True, 2), (True, 3)],
)
def test_index_only_reopened_partition_preserves_survivor(
    tmp_path, flavor, rollover, open_files
):
    def frame(parts, rows):
        return cudf.DataFrame(
            index=cudf.MultiIndex.from_arrays(
                [parts, rows], names=["part", "row"]
            )
        )

    options = {
        "engine": "pyarrow",
        "use_threads": False,
        "partitioning": ds.partitioning(
            pa.schema([("part", pa.int64())]), flavor=flavor
        ),
    }
    frame([7], [-1]).to_parquet(
        tmp_path, basename_template="part-{i}.parquet", **options
    )
    (old,) = tmp_path.rglob("*.parquet")
    survivor = old.rename(old.with_name(old.name.replace("part-0", "part-1")))
    before = survivor.read_bytes()

    # A middle batch can evict part 7, even with two slots when part 8
    # rolls over before Arrow finishes closing its first file.
    n = 32768
    parts = [7] * n + [8] * (3 * n if rollover else n) + [7] * n
    if rollover:
        options.update(max_rows_per_file=2 * n, row_group_size=n)
    data = frame(parts, range(len(parts)))
    options.update(
        max_open_files=open_files, basename_template="part-{i}.parquet"
    )
    if open_files == (2 if rollover else 1):
        with pytest.raises(ValueError, match="surviving fragment"):
            data.to_parquet(tmp_path, **options)
        assert list(tmp_path.rglob("*.parquet")) == [survivor]
    else:
        data.to_parquet(tmp_path, **options)
        assert (
            pq.read_table(
                tmp_path, partitioning=options["partitioning"]
            ).num_rows
            == len(data) + 1
        )
    assert survivor.read_bytes() == before


@pytest.mark.parametrize("use_fsspec", [False, True])
def test_index_only_empty_dataset_competing_initializer(
    tmp_path, monkeypatch, use_fsspec
):
    import fsspec

    filesystem = fsspec.filesystem("file") if use_fsspec else None
    frame = cudf.DataFrame(index=cudf.RangeIndex(0))
    write_table = pq.write_table
    other = tmp_path / "other.parquet"

    def write_first(*args, **kwargs):
        write_table(*args, **kwargs)
        # A second writer initialized the directory during staging.
        write_table(
            pa.table({"different": pa.array([], type=pa.string())}), other
        )

    monkeypatch.setattr(pq, "write_table", write_first)
    metadata = []
    with pytest.raises(ValueError, match="initialized"):
        frame.to_parquet(
            tmp_path,
            engine="pyarrow",
            filesystem=filesystem,
            metadata_collector=metadata,
        )
    assert metadata == []
    assert list(tmp_path.iterdir()) == [other]


@pytest.mark.parametrize(
    "template", ["_part-{i}.parquet", ".part-{i}.parquet"]
)
def test_index_only_hidden_basename(tmp_path, template):
    frame = cudf.DataFrame(index=cudf.Index([1, 2], name="row"))
    options = dict(engine="pyarrow", basename_template=template)
    with pytest.raises(ValueError, match="hidden"):
        frame.to_parquet(tmp_path, **options)
    assert not list(tmp_path.iterdir())

    # The filename partition prefix makes the final basename visible.
    frame.index = cudf.MultiIndex.from_arrays(
        [[7, 7], [1, 2]], names=["part", "row"]
    )
    partitioning = ds.partitioning(
        pa.schema([("part", pa.int64())]), flavor="filename"
    )
    frame.to_parquet(tmp_path, partitioning=partitioning, **options)
    assert pq.read_table(tmp_path, partitioning=partitioning).num_rows == 2


@pytest.mark.parametrize("target", ["buffer", "local", "memory"])
def test_index_only_spark_name(tmp_path, target):
    import fsspec

    fs = None
    path = tmp_path / "existing.parquet"
    if target == "buffer":
        path = BytesIO()
    elif target == "local":
        path.touch()
    else:
        fs = fsspec.filesystem("memory")
        path = str(path)
        fs.touch(path)
    expected = pd.DataFrame(index=pd.Index([7, 8], name="row id"))
    with cudf.option_context("mode.pandas_compatible", True):
        cudf.from_pandas(expected).to_parquet(
            path, engine="pyarrow", flavor="spark", filesystem=fs
        )
    table = pq.read_table(path, filesystem=fs)
    assert table.column_names == table.schema.pandas_metadata["index_columns"]
    pd.testing.assert_frame_equal(table.to_pandas(), expected)


@pytest.mark.parametrize("existing", [True, False])
def test_index_only_transaction_rejects_collector(
    tmp_path, transaction_filesystem, existing
):
    fs, destination = transaction_filesystem
    path = tmp_path / "output"
    if existing:
        path.write_bytes(b"original")
    frame = cudf.DataFrame(index=cudf.RangeIndex(2 if existing else 0))
    metadata = []
    with fs.transaction:
        with pytest.raises(ValueError, match="metadata_collector"):
            frame.to_parquet(
                path,
                engine="pyarrow",
                filesystem=destination,
                metadata_collector=metadata,
            )
    assert not metadata
    if existing:
        assert path.read_bytes() == b"original"
    else:
        assert not path.exists()


def test_index_only_failed_metadata_append(tmp_path):
    class Collector:
        def append(self, item):
            raise RuntimeError("append failed")

    path = tmp_path / "existing.parquet"
    path.write_bytes(b"original")
    frame = cudf.DataFrame(index=cudf.RangeIndex(2))
    with pytest.raises(RuntimeError, match="Parquet file was written"):
        frame.to_parquet(
            path, engine="pyarrow", metadata_collector=Collector()
        )
    assert pq.read_table(path).num_rows == 2
