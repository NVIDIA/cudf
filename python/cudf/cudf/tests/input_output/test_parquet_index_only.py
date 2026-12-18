# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import shutil
import subprocess
from io import BytesIO
from types import SimpleNamespace

import pandas as pd
import pyarrow as pa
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
