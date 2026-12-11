# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import io
import mmap
import os
import weakref
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

import rmm

import pylibcudf as plc


@pytest.fixture(params=[plc.io.SourceInfo, plc.io.SinkInfo])
def io_class(request):
    return request.param


def _skip_invalid_sinks(io_class, sink):
    """
    Skip invalid sinks for SinkInfo
    """
    if io_class is plc.io.SinkInfo and isinstance(sink, bytes):
        pytest.skip("bytes is not a valid input for SinkInfo")


@pytest.mark.parametrize(
    "source",
    [
        "a.txt",
        b"hello world",
        io.BytesIO(b"hello world"),
    ],
)
def test_source_info_ctor(io_class, source, tmp_path):
    if isinstance(source, str):
        file = tmp_path / source
        file.write_bytes("hello world".encode("utf-8"))
        source = str(file)

    _skip_invalid_sinks(io_class, source)

    io_class([source])


@pytest.mark.parametrize(
    "sources",
    [
        ["a.txt"],
        [b"hello world"],
        [io.BytesIO(b"hello world")],
        ["a.txt", "a.txt"],
        [b"hello world", b"hello there"],
        [io.BytesIO(b"hello world"), io.BytesIO(b"hello there")],
    ],
)
def test_source_info_ctor_multiple(io_class, sources, tmp_path):
    for i in range(len(sources)):
        source = sources[i]
        if isinstance(source, str):
            file = tmp_path / source
            file.write_bytes("hello world".encode("utf-8"))
            sources[i] = str(file)

        _skip_invalid_sinks(io_class, source)

    io_class(sources)


def test_source_info_retains_input_buffer():
    data = io.BytesIO(b"abc")
    reference = weakref.ref(data)
    source = plc.io.SourceInfo([data])
    del data
    assert reference() is not None
    del source
    assert reference() is None


def test_open_file_survives_rename(tmp_path):
    path = tmp_path / "data"
    path.write_bytes(b"abc")
    opened = plc.io.SourceInfo([path])._open_file()
    path.rename(tmp_path / "archive")
    path.write_bytes(b"new file")
    assert opened.size == 3
    assert opened.read(1, 2) == b"bc"


@pytest.mark.parametrize("replace_source", [False, True])
def test_csv_options_follow_open_file_lifetime(tmp_path, replace_source):
    path = tmp_path / "data.csv"
    path.write_bytes(b"v\n1\n2\n")
    opened = plc.io.SourceInfo([path])._open_file()
    assert not isinstance(opened, plc.io.SourceInfo)
    source = plc.io.SourceInfo([b"v\n0\n"]) if replace_source else opened
    options = plc.io.csv.CsvReaderOptions.builder(source).build()
    if replace_source:
        options.set_source(opened)
    assert plc.io.csv.read_csv(options).tbl.num_rows() == 2
    opened.close()
    with pytest.raises(ValueError, match="closed file"):
        plc.io.csv.read_csv(options)

    # Replacing a closed file must retain the replacement buffer.
    data = io.BytesIO(b"v\n3\n")
    reference = weakref.ref(data)
    options.set_source(plc.io.SourceInfo([data]))
    del data
    assert reference() is not None
    assert plc.io.csv.read_csv(options).tbl.num_rows() == 1
    del options
    assert reference() is None


def test_open_file_can_close_during_csv_read(tmp_path):
    path = tmp_path / "rows.csv"
    path.write_bytes(b"v\n1\n2\n")
    opened = plc.io.SourceInfo([path])._open_file()
    options = (
        plc.io.csv.CsvReaderOptions.builder(opened)
        .compression(plc.io.types.CompressionType.NONE)
        .build()
    )
    allocating, resume = Event(), Event()
    upstream = rmm.mr.get_current_device_resource()

    def allocate(size, stream):
        allocating.set()
        assert resume.wait(30)
        return upstream.allocate(size, stream)

    resource = rmm.mr.CallbackMemoryResource(allocate, upstream.deallocate)
    with ThreadPoolExecutor(2) as pool:
        reader = pool.submit(plc.io.csv.read_csv, options, mr=resource)
        try:
            assert allocating.wait(30)
            pool.submit(opened.close).result(timeout=10)
        finally:
            resume.set()
        assert reader.result(timeout=30).tbl.num_rows() == 2


def test_csv_options_use_owned_descriptor(tmp_path):
    path = tmp_path / "data.csv"
    path.write_bytes(b"v\n1\n2\n")
    with path.open("rb") as owner:
        opened = plc.io.types._OpenedFile._from_file(owner)
        assert not isinstance(opened, plc.io.SourceInfo)
        options = plc.io.csv.CsvReaderOptions.builder(opened).build()
    assert plc.io.csv.read_csv(options).tbl.num_rows() == 2
    opened.close()


def test_open_file_readinto(tmp_path):
    path = tmp_path / "data"
    path.write_bytes(b"abc")
    source = plc.io.SourceInfo([path])._open_file(track_changes=True)
    data = bytearray(b"????")
    assert source.readinto(1, data) == 2
    assert data == b"bc??"
    assert source.readinto(3, data) == 0
    assert source.readinto(0, memoryview(data)[:0]) == 0
    with pytest.raises(ValueError, match="Invalid file offset"):
        source.readinto(4, data)
    source.close()
    with pytest.raises(ValueError, match="closed file"):
        source.readinto(0, data)


def test_borrowed_file_reads_and_close(tmp_path):
    path = tmp_path / "source"
    path.write_bytes(b"abcdef")
    with path.open("rb") as owner, mmap.mmap(-1, 4) as destination:
        source = plc.io.types._OpenedFile._from_file(owner)
        assert source.read(2, 2) == b"cd"
        assert source.readinto(1, destination) == 4
        assert destination[:] == b"bcde"
        source.close()
        assert owner.closed
        source.close()
        with pytest.raises(ValueError, match="closed file"):
            source.read(0, 0)
        with pytest.raises(ValueError, match="closed file"):
            source.readinto(0, destination)


@pytest.mark.parametrize("initial", [b"", b"abcdef"])
@pytest.mark.parametrize("mmap_setting", ["ON", "OFF"])
@pytest.mark.parametrize("restricted_procfs", [False, True])
def test_tracked_file_after_rename(
    tmp_path, monkeypatch, initial, mmap_setting, restricted_procfs
):
    monkeypatch.setenv("LIBCUDF_MMAP_ENABLED", mmap_setting)
    path = tmp_path / "data"
    path.write_bytes(initial)
    isfile = os.path.isfile

    def without_procfs(name):
        return not os.fspath(name).startswith("/proc/") and isfile(name)

    if restricted_procfs:
        monkeypatch.setattr(os.path, "isfile", without_procfs)
    opened = plc.io.SourceInfo([path])._open_file(track_changes=True)
    assert not opened.changed
    archive = path.rename(tmp_path / "archive")
    path.write_bytes(b"replacement")
    assert not opened.changed
    assert opened.read(0, 2) == initial[:2]
    assert opened.read(len(initial), 3) == b""
    with archive.open("ab") as file:
        file.write(b"x")
    assert opened.changed


@pytest.mark.parametrize("sources", [[], [b"abc"], [b"a", b"b"]])
def test_open_file_requires_one_path(sources):
    with pytest.raises(ValueError, match="Expected one file source"):
        plc.io.SourceInfo(sources)._open_file()


@pytest.mark.parametrize(
    "sources",
    [
        ["awef.txt", b"hello world", io.BytesIO(b"hello world")],
        [b"hello world", b"hello there", "awef.txt"],
        [
            io.BytesIO(b"hello world"),
            io.BytesIO(b"hello there"),
            b"hello world",
        ],
    ],
)
def test_source_info_ctor_mixing_invalid(io_class, sources, tmp_path):
    # Unlike the previous test
    # don't create files so that they are missing
    for i in range(len(sources)):
        source = sources[i]
        if isinstance(source, str):
            file = tmp_path / source
            file.write_bytes("hello world".encode("utf-8"))
            sources[i] = str(file)
        _skip_invalid_sinks(io_class, source)
    with pytest.raises(ValueError):
        io_class(sources)


def test_source_info_invalid():
    with pytest.raises(ValueError):
        plc.io.SourceInfo([123])


def test_filepath_source_local_parquet(tmp_path):
    path = tmp_path / "data.parquet"
    table = plc.Table([plc.Column.from_iterable_of_py([1, 2, 3])])
    plc.io.parquet.write_parquet(
        plc.io.parquet.ParquetWriterOptions.builder(
            plc.io.SinkInfo([str(path)]), table
        ).build()
    )
    file_size = path.stat().st_size

    source = plc.io.FilepathSource(str(path), size=file_size)
    assert source.path == str(path)
    assert source.size == file_size

    source_info = plc.io.SourceInfo([source])
    read_opts = plc.io.parquet.ParquetReaderOptions.builder(
        source_info
    ).build()
    result = plc.io.parquet.read_parquet(read_opts)
    assert result.columns[0].to_arrow().to_pylist() == [1, 2, 3]


def test_filepath_source_remote_uri_without_size():
    source = plc.io.FilepathSource("s3://bucket/object.parquet")
    assert source.size is None
    plc.io.SourceInfo([source])


def test_filepath_source_mixed_sources_invalid():
    with pytest.raises(
        ValueError, match="All sources must be of the same type"
    ):
        plc.io.SourceInfo(
            [
                plc.io.FilepathSource("s3://bucket/object.parquet", size=100),
                "s3://bucket/other.parquet",
            ]
        )
