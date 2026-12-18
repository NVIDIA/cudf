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


@pytest.mark.parametrize("name", ["row", b"row", "café".encode(), 42])
def test_index_only_buffer_index_name(name):
    frame = cudf.DataFrame(index=cudf.Index([4, 5], name=name))
    sink = BytesIO()
    frame.to_parquet(sink, engine="pyarrow")
    expected = name.decode() if isinstance(name, bytes) else name
    assert pq.read_table(sink).to_pandas().index.name == expected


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
