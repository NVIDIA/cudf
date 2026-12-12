# SPDX-FileCopyrightText: Copyright (c) 2020-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import uuid
from contextlib import nullcontext
from io import BytesIO, StringIO
from itertools import pairwise

import pandas as pd
import pytest
from fsspec.core import get_fs_token_paths

import cudf
from cudf.core._compat import PANDAS_GE_31
from cudf.io.parquet import ParquetDatasetWriter
from cudf.testing import assert_eq


@pytest.fixture(scope="module")
def monkeymodule():
    with pytest.MonkeyPatch.context() as mp:
        yield mp


@pytest.fixture(scope="module")
def aws_credentials(monkeymodule):
    """Mocked AWS Credentials for moto."""
    monkeymodule.setenv("AWS_ACCESS_KEY_ID", "foobar_key")
    monkeymodule.setenv("AWS_SECRET_ACCESS_KEY", "foobar_secret")
    monkeymodule.setenv("S3FS_LOGGING_LEVEL", "DEBUG")
    monkeymodule.setenv("AWS_SECURITY_TOKEN", "testing")
    monkeymodule.setenv("AWS_SESSION_TOKEN", "foobar_session_token")
    monkeymodule.setenv("AWS_DEFAULT_REGION", "us-east-1")


@pytest.fixture(scope="module")
def moto_server(aws_credentials, monkeymodule):
    """
    Fixture to set up moto server in separate process
    """
    moto_server = pytest.importorskip("moto.server")
    server = moto_server.ThreadedMotoServer(port=0)
    server.start()
    host, port = server.get_host_and_port()
    url = f"http://{host}:{port}"
    monkeymodule.setenv("AWS_ENDPOINT_URL", url)
    yield url
    server.stop()


@pytest.fixture
def s3so(moto_server):
    """
    Returns s3 storage options to pass to fsspec
    """
    return {"client_kwargs": {"endpoint_url": moto_server}}


@pytest.fixture(params=["storage_options", "filesystem"])
def fs_kwargs(request, s3so):
    """Run once with ``storage_options`` and once with ``filesystem``."""
    if request.param == "storage_options":
        return {"storage_options": s3so}
    return {"filesystem": get_fs_token_paths("s3://", storage_options=s3so)[0]}


@pytest.fixture
def moto_s3_resource(moto_server):
    boto3 = pytest.importorskip("boto3")
    s3 = boto3.resource("s3", endpoint_url=moto_server)
    return s3


@pytest.fixture
def s3_bucket_public(moto_s3_resource):
    """
    Create a public S3 bucket using moto.
    """
    bucket_name = f"cudf-test-{uuid.uuid4()}"
    bucket = moto_s3_resource.Bucket(bucket_name)
    bucket.create(ACL="public-read-write")
    yield bucket
    bucket.objects.delete()
    bucket.delete()


@pytest.fixture(
    params=[True, False],
    ids=["kvikio=ON", "kvikio=OFF"],
)
def kvikio_remote_io(request):
    with cudf.option_context("kvikio_remote_io", request.param):
        yield request.param


@pytest.fixture(scope="module")
def pdf():
    return pd.DataFrame(
        {
            "Integer": [2345, 11987, 9027, 9027],
            "Float": [9.001, 8.343, 6, 2.781],
            "Integer2": [2345, 106, 2088, 789277],
            "String": ["Alpha", "Beta", "Gamma", "Delta"],
            "Boolean": [True, False, True, False],
        }
    )


@pytest.fixture(scope="module")
def pdf_ext():
    size = 10
    return pd.DataFrame(
        {
            "Integer": [i for i in range(size)],
            "List": [[i] for i in range(size)],
            "Struct": [{"a": i} for i in range(size)],
            "String": (["Alpha", "Beta", "Gamma", "Delta"] * (-(size // -4)))[
                :size
            ],
        }
    )


@pytest.mark.parametrize("bytes_per_thread", [32, 1024])
def test_read_csv(s3_bucket_public, fs_kwargs, pdf, bytes_per_thread):
    # Write to buffer
    fname = "test_csv_reader.csv"
    buffer = pdf.to_csv(index=False)
    s3_bucket_public.put_object(Key=fname, Body=buffer)

    # Use fsspec file object
    got = cudf.read_csv(
        f"s3://{s3_bucket_public.name}/{fname}",
        bytes_per_thread=bytes_per_thread,
        **fs_kwargs,
    )
    assert_eq(pdf, got)


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 categorical inference"
)
@pytest.mark.parametrize("use_filesystem", [False, True])
@pytest.mark.parametrize("spec", ["positional", "recovery", "single-pass"])
def test_csv_categories_use_kvikio_endpoint(
    s3_bucket_public, monkeypatch, use_filesystem, spec
):
    s3fs = pytest.importorskip("s3fs")
    original = b"key,cat\n100,1.2-\n200,001\n"
    if spec == "single-pass":
        original = b"key,cat\n100,1\n200,2\n"
    s3_bucket_public.put_object(Key="data.csv", Body=original)
    uri = f"s3://{s3_bucket_public.name}/data.csv"
    endpoint = "http://127.0.0.1:1"
    alternate = {"client_kwargs": {"endpoint_url": endpoint}, "anon": True}
    options = (
        {"filesystem": s3fs.S3FileSystem(**alternate)}
        if use_filesystem
        else {"storage_options": alternate}
    )
    # The same bucket and key on the caller's endpoint identify another object.
    call_s3 = s3fs.S3FileSystem.call_s3

    class AlternateBody(BytesIO):
        async def read(self, size):
            return super().read(size)

    def read_object(self, method, *args, **kwargs):
        if self.client_kwargs.get("endpoint_url") == endpoint:
            assert method == "get_object"
            return {"Body": AlternateBody(b"key,cat\n300,2.1-\n400,002\n")}
        return call_s3(self, method, *args, **kwargs)

    monkeypatch.setattr(s3fs.S3FileSystem, "call_s3", read_object)
    with cudf.option_context(
        "mode.pandas_compatible", True, "kvikio_remote_io", True
    ):
        got = cudf.read_csv(
            uri,
            dtype=[int, "category"]
            if spec == "positional"
            else {"cat": "category"},
            **options,
        )
    assert_eq(pd.read_csv(BytesIO(original), dtype={"cat": "category"}), got)


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 categorical inference"
)
@pytest.mark.parametrize("requested", ["positional", "named", "range", "rows"])
def test_csv_categories_from_rerouted_file(
    s3_bucket_public, tmp_path, monkeypatch, requested
):
    import pylibcudf as plc

    data = b"100,1.2-\n200,001\n" * 24
    name = "data.csv"
    path = tmp_path / name
    path.write_bytes(b"local,placeholder\n")
    s3_bucket_public.put_object(Key=name, Body=data)
    monkeypatch.setenv("LIBCUDF_MMAP_ENABLED", "OFF")
    monkeypatch.setenv("LIBCUDF_IO_REROUTE_LOCAL_DIR_PATTERN", str(tmp_path))
    monkeypatch.setenv(
        "LIBCUDF_IO_REROUTE_REMOTE_DIR_PATTERN",
        f"s3://{s3_bucket_public.name}",
    )
    options = {"header": None, "dtype": [int, "category"]}
    if requested == "named":
        options.update(names=["id", "cat"], dtype={"cat": "category"})
    elif requested == "range":
        options["byte_range"] = (35, 60)
    elif requested == "rows":
        options["nrows"] = 3
    with cudf.option_context("mode.pandas_compatible", True):
        expected = cudf.read_csv(BytesIO(data), **options)
        # Once inference has started, publish a new version. The category
        # recovery and the rest of the columns must come from one version.
        updated = data.replace(b"100,1.2-", b"300,2.1-").replace(
            b"200,001", b"400,002"
        )
        replacement = cudf.read_csv(BytesIO(updated), **options)
        read = plc.io.csv.read_csv
        published = False

        def read_and_publish(opts):
            nonlocal published
            result = read(opts)
            if not published:
                published = True
                s3_bucket_public.put_object(Key=name, Body=updated)
            return result

        monkeypatch.setattr(plc.io.csv, "read_csv", read_and_publish)
        actual = cudf.read_csv(path, **options)
    assert_eq(replacement if requested == "named" else expected, actual)


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 categorical inference"
)
@pytest.mark.parametrize("supports_fallocate", [False, True])
@pytest.mark.parametrize("grows", [False, True])
def test_csv_spools_large_rerouted_prefix(
    s3_bucket_public, tmp_path, monkeypatch, supports_fallocate, grows
):
    import errno
    import os
    import tempfile

    import pylibcudf as plc

    if not supports_fallocate:

        def unavailable(*args):
            raise OSError(errno.EOPNOTSUPP, "Allocation is unsupported")

        monkeypatch.setattr(os, "posix_fallocate", unavailable)

    name = "large.csv"
    path = tmp_path / name
    path.write_bytes(b"local source")
    first = b"100,1.2-\n#" + b"x" * (5 << 20) + b"\n200,001\n300,002\n400,x\n"
    second = first.replace(b"100,1.2-", b"901,9.2-").replace(
        b"200,001", b"902,009"
    )
    if grows:
        second += b"500,003\n"
    s3_bucket_public.put_object(Key=name, Body=first)
    monkeypatch.setenv("LIBCUDF_MMAP_ENABLED", "OFF")
    monkeypatch.setenv("LIBCUDF_IO_REROUTE_LOCAL_DIR_PATTERN", str(tmp_path))
    monkeypatch.setenv(
        "LIBCUDF_IO_REROUTE_REMOTE_DIR_PATTERN",
        f"s3://{s3_bucket_public.name}",
    )
    files = []
    temporary = tempfile.TemporaryFile

    def open_scratch(**kwargs):
        file = temporary(**kwargs)
        if kwargs.get("buffering") == 0:
            files.append(file)
        return file

    read = plc.io.csv.read_csv
    published = False

    def replace_after_probe(opts):
        nonlocal published
        parsed = read(opts)
        if not published:
            published = True
            s3_bucket_public.put_object(Key=name, Body=second)
        return parsed

    options = {
        "header": None,
        "dtype": [int, "category"],
        "comment": "#",
        "nrows": 3,
    }
    with cudf.option_context("mode.pandas_compatible", True):
        expected = cudf.read_csv(BytesIO(second), **options)
        monkeypatch.setattr(tempfile, "TemporaryFile", open_scratch)
        monkeypatch.setattr(plc.io.csv, "read_csv", replace_after_probe)
        if grows:
            with pytest.raises(OSError, match="CSV source size changed"):
                cudf.read_csv(path, **options)
        else:
            assert_eq(expected, cudf.read_csv(path, **options))
    assert len(files) == 1
    assert files[0].closed


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 categorical inference"
)
def test_csv_spools_unlimited_rerouted_skiprows(
    s3_bucket_public, tmp_path, monkeypatch
):
    import tempfile

    name = "full.csv"
    path = tmp_path / name
    path.write_bytes(b"local file")
    skiprows = 120_000
    data = b"999,skipped\n" * skiprows + b"1,001\n2,1.2-\n"
    s3_bucket_public.put_object(Key=name, Body=data)
    monkeypatch.setenv("LIBCUDF_MMAP_ENABLED", "OFF")
    monkeypatch.setenv("LIBCUDF_IO_REROUTE_LOCAL_DIR_PATTERN", str(tmp_path))
    monkeypatch.setenv(
        "LIBCUDF_IO_REROUTE_REMOTE_DIR_PATTERN",
        f"s3://{s3_bucket_public.name}",
    )
    options = {
        "header": None,
        "dtype": [int, "category"],
        "skiprows": skiprows,
    }
    files = []
    temporary = tempfile.TemporaryFile

    def open_scratch(**kwargs):
        file = temporary(**kwargs)
        if kwargs.get("buffering") == 0:
            files.append(file)
        return file

    with cudf.option_context("mode.pandas_compatible", True):
        expected = cudf.read_csv(BytesIO(data), **options)
        monkeypatch.setattr(tempfile, "TemporaryFile", open_scratch)
        assert_eq(expected, cudf.read_csv(path, **options))
    assert len(files) == 1
    assert files[0].closed


@pytest.mark.parametrize("bytes_per_thread", [32, 1024])
def test_read_csv_byte_range(s3_bucket_public, s3so, pdf, bytes_per_thread):
    # Write to buffer
    fname = "test_csv_reader_byte_range.csv"
    buffer = pdf.to_csv(index=False)
    s3_bucket_public.put_object(Key=fname, Body=buffer)

    # Use fsspec file object
    got = cudf.read_csv(
        f"s3://{s3_bucket_public.name}/{fname}",
        storage_options=s3so,
        byte_range=(74, 73),
        bytes_per_thread=bytes_per_thread,
        header=None,
        names=["Integer", "Float", "Integer2", "String", "Boolean"],
    )

    assert_eq(pdf.iloc[-2:].reset_index(drop=True), got)


@pytest.mark.parametrize("chunksize", [None, 3])
def test_write_csv(s3_bucket_public, s3so, fs_kwargs, pdf, chunksize):
    # Write to buffer
    fname = "test_csv_writer.csv"
    gdf = cudf.from_pandas(pdf)
    gdf.to_csv(
        f"s3://{s3_bucket_public.name}/{fname}",
        index=False,
        chunksize=chunksize,
        **fs_kwargs,
    )
    got = pd.read_csv(
        f"s3://{s3_bucket_public.name}/{fname}", storage_options=s3so
    )

    assert_eq(pdf, got)


@pytest.mark.parametrize("bytes_per_thread", [32, 1024])
@pytest.mark.parametrize("columns", [None, ["Float", "String"]])
def test_read_parquet(
    s3_bucket_public,
    s3so,
    fs_kwargs,
    kvikio_remote_io,
    pdf,
    bytes_per_thread,
    columns,
):
    fname = "test_parquet_reader.parquet"
    buffer = BytesIO()
    pdf.to_parquet(path=buffer)

    # Check direct path handling
    buffer.seek(0)
    s3_bucket_public.put_object(Key=fname, Body=buffer)
    got1 = cudf.read_parquet(
        f"s3://{s3_bucket_public.name}/{fname}",
        bytes_per_thread=bytes_per_thread,
        columns=columns,
        **fs_kwargs,
    )
    expect = pdf[columns] if columns else pdf
    assert_eq(expect, got1)

    # Check fsspec file-object handling
    buffer.seek(0)
    fs = get_fs_token_paths(
        f"s3://{s3_bucket_public.name}/{fname}", storage_options=s3so
    )[0]
    with fs.open(f"s3://{s3_bucket_public.name}/{fname}", mode="rb") as f:
        got2 = cudf.read_parquet(
            f,
            bytes_per_thread=bytes_per_thread,
            columns=columns,
        )
    assert_eq(expect, got2)


@pytest.mark.parametrize("method", ["all", "parquet"])
@pytest.mark.parametrize("blocksize", [1024 * 1024, 1024])
def test_read_parquet_prefetch_options(
    s3_bucket_public,
    s3so,
    pdf,
    method,
    blocksize,
):
    fname_1 = "test_parquet_reader_prefetch_options_1.parquet"
    buffer_1 = BytesIO()
    pdf.to_parquet(path=buffer_1)
    buffer_1.seek(0)
    s3_bucket_public.put_object(Key=fname_1, Body=buffer_1)

    fname_2 = "test_parquet_reader_prefetch_options_2.parquet"
    buffer_2 = BytesIO()
    pdf_2 = pdf.copy()
    pdf_2["Integer"] += 1
    pdf_2.to_parquet(path=buffer_2)
    buffer_2.seek(0)
    s3_bucket_public.put_object(Key=fname_2, Body=buffer_2)

    got = cudf.read_parquet(
        [
            f"s3://{s3_bucket_public.name}/{fname_1}",
            f"s3://{s3_bucket_public.name}/{fname_2}",
        ],
        storage_options=s3so,
        prefetch_options={
            "method": method,
            "blocksize": blocksize,
        },
        columns=["String", "Integer"],
    )

    expect = pd.concat([pdf, pdf_2], ignore_index=True)[["String", "Integer"]]
    assert_eq(expect, got)


@pytest.mark.parametrize("bytes_per_thread", [32, 1024])
@pytest.mark.parametrize("columns", [None, ["List", "Struct"]])
@pytest.mark.parametrize("index", [None, "Integer"])
def test_read_parquet_ext(
    s3_bucket_public,
    s3so,
    pdf_ext,
    bytes_per_thread,
    columns,
    index,
):
    fname = "test_parquet_reader_ext.parquet"
    buffer = BytesIO()

    if index:
        pdf_ext.set_index(index).to_parquet(path=buffer)
    else:
        pdf_ext.to_parquet(path=buffer)

    # Check direct path handling
    buffer.seek(0)
    s3_bucket_public.put_object(Key=fname, Body=buffer)
    got1 = cudf.read_parquet(
        f"s3://{s3_bucket_public.name}/{fname}",
        storage_options=s3so,
        bytes_per_thread=bytes_per_thread,
        columns=columns,
    )
    if index:
        expect = (
            pdf_ext.set_index(index)[columns]
            if columns
            else pdf_ext.set_index(index)
        )
    else:
        expect = pdf_ext[columns] if columns else pdf_ext
    assert_eq(expect, got1)


def test_read_parquet_filesystem(s3_bucket_public, s3so, pdf):
    fname = "data.0.parquet"
    buffer = BytesIO()
    pdf.to_parquet(path=buffer)
    buffer.seek(0)
    fs = get_fs_token_paths("s3://", mode="rb", storage_options=s3so)[0]
    s3_bucket_public.put_object(Key=fname, Body=buffer)
    # Check that a glob pattern works
    path = f"s3://{s3_bucket_public.name}/{'data.*.parquet'}"
    got = cudf.read_parquet(path, filesystem=fs)
    assert_eq(pdf, got)


def test_read_parquet_multi_file(s3_bucket_public, s3so, pdf):
    fname_1 = "test_parquet_reader_multi_file_1.parquet"
    buffer_1 = BytesIO()
    pdf.to_parquet(path=buffer_1)
    buffer_1.seek(0)
    s3_bucket_public.put_object(Key=fname_1, Body=buffer_1)

    fname_2 = "test_parquet_reader_multi_file_2.parquet"
    buffer_2 = BytesIO()
    pdf.to_parquet(path=buffer_2)
    buffer_2.seek(0)
    s3_bucket_public.put_object(Key=fname_2, Body=buffer_2)

    got = cudf.read_parquet(
        [
            f"s3://{s3_bucket_public.name}/{fname_1}",
            f"s3://{s3_bucket_public.name}/{fname_2}",
        ],
        storage_options=s3so,
    ).reset_index(drop=True)

    expect = pd.concat([pdf, pdf], ignore_index=True)
    assert_eq(expect, got)


def test_read_parquet_filters(s3_bucket_public, s3so, pdf_ext):
    fname = "test_parquet_reader_filters.parquet"
    buffer = BytesIO()
    pdf_ext.to_parquet(path=buffer)
    buffer.seek(0)
    s3_bucket_public.put_object(Key=fname, Body=buffer)
    filters = [("String", "==", "Omega")]
    got = cudf.read_parquet(
        f"s3://{s3_bucket_public.name}/{fname}",
        storage_options=s3so,
        filters=filters,
    )

    # All row-groups should be filtered out
    assert_eq(pdf_ext.iloc[:0], got.reset_index(drop=True))


@pytest.mark.parametrize("in_transaction", [False, True])
@pytest.mark.parametrize("partition_cols", [None, ["String"]])
def test_write_parquet(
    s3_bucket_public,
    s3so,
    fs_kwargs,
    pdf,
    partition_cols,
    in_transaction,
    monkeypatch,
):
    s3fs = pytest.importorskip("s3fs")
    fname_cudf = "test_parquet_writer_cudf"
    fname_pandas = "test_parquet_writer_pandas"
    gdf = cudf.from_pandas(pdf)

    calls = []
    orig_mkdirs = s3fs.S3FileSystem.mkdirs
    orig_pipe_file = s3fs.S3FileSystem._pipe_file

    def mkdirs(self, path, *args, **kwargs):
        calls.append(("mkdirs", path))
        return orig_mkdirs(self, path, *args, **kwargs)

    async def _pipe_file(self, path, *args, **kwargs):
        calls.append(("pipe", path))
        return await orig_pipe_file(self, path, *args, **kwargs)

    fs = get_fs_token_paths("s3://", storage_options=s3so)[0]
    with (
        monkeypatch.context() as m,
        fs.transaction if in_transaction else nullcontext(),
    ):
        m.setattr(s3fs.S3FileSystem, "mkdirs", mkdirs)
        m.setattr(s3fs.S3FileSystem, "_pipe_file", _pipe_file)
        gdf.to_parquet(
            f"s3://{s3_bucket_public.name}/{fname_cudf}",
            partition_cols=partition_cols,
            **fs_kwargs,
        )

    # Partitioned writes skip per-partition `mkdirs` and upload with `pipe`;
    # single files and transactional writes stream
    pipes = [path for name, path in calls if name == "pipe"]
    if partition_cols:
        root = f"{s3_bucket_public.name}/{fname_cudf}"
        assert {
            path.removeprefix("s3://")
            for name, path in calls
            if name == "mkdirs"
        } == {root}
        assert len(pipes) == (
            0 if in_transaction else pdf[partition_cols[0]].nunique()
        )
    else:
        assert not pipes
    pdf.to_parquet(
        f"s3://{s3_bucket_public.name}/{fname_pandas}",
        partition_cols=partition_cols,
        storage_options=s3so,
    )

    got = pd.read_parquet(
        f"s3://{s3_bucket_public.name}/{fname_pandas}", storage_options=s3so
    )
    expect = cudf.read_parquet(
        f"s3://{s3_bucket_public.name}/{fname_cudf}", storage_options=s3so
    )

    assert_eq(expect, got)


def test_read_json(s3_bucket_public, fs_kwargs):
    fname = "test_json_reader.json"
    buffer = (
        '{"amount": 100, "name": "Alice"}\n'
        '{"amount": 200, "name": "Bob"}\n'
        '{"amount": 300, "name": "Charlie"}\n'
        '{"amount": 400, "name": "Dennis"}\n'
    )

    s3_bucket_public.put_object(Key=fname, Body=buffer)
    got = cudf.read_json(
        f"s3://{s3_bucket_public.name}/{fname}",
        engine="cudf",
        orient="records",
        lines=True,
        **fs_kwargs,
    )

    expect = pd.read_json(StringIO(buffer), lines=True)
    assert_eq(expect, got)


def test_read_jsonl_files_kvikio_remote(s3_bucket_public, s3so, monkeypatch):
    fname1 = "test_json_reader1.jsonl"
    fname2 = "test_json_reader2.jsonl"
    buffer1 = (
        '{"amount": 100, "name": "Alice"}\n{"amount": 200, "name": "Bob"}\n'
    )
    buffer2 = (
        '{"amount": 300, "name": "Charlie"}\n'
        '{"amount": 400, "name": "Dennis"}\n'
    )
    s3_bucket_public.put_object(Key=fname1, Body=buffer1)
    s3_bucket_public.put_object(Key=fname2, Body=buffer2)
    with cudf.option_context("kvikio_remote_io", True):
        got = cudf.read_json(
            [
                f"s3://{s3_bucket_public.name}/{fname1}",
                f"s3://{s3_bucket_public.name}/{fname2}",
            ],
            engine="cudf",
            lines=True,
            storage_options=s3so,
        )
    expected = cudf.DataFrame(
        {
            "amount": [100, 200, 300, 400],
            "name": ["Alice", "Bob", "Charlie", "Dennis"],
        }
    )
    assert_eq(expected, got)


@pytest.mark.parametrize("columns", [None, ["string1"]])
def test_read_orc(s3_bucket_public, fs_kwargs, datadir, columns):
    source_file = str(datadir / "orc" / "TestOrcFile.testSnappy.orc")
    fname = "test_orc_reader.orc"
    expect = pd.read_orc(source_file)

    with open(source_file, "rb") as f:
        buffer = f.read()

    s3_bucket_public.put_object(Key=fname, Body=buffer)
    got = cudf.read_orc(
        f"s3://{s3_bucket_public.name}/{fname}",
        columns=columns,
        **fs_kwargs,
    )

    if columns:
        expect = expect[columns]
    assert_eq(expect, got)


def test_write_orc(s3_bucket_public, fs_kwargs, pdf):
    fname = "test_orc_writer.orc"
    gdf = cudf.from_pandas(pdf)
    gdf.to_orc(f"s3://{s3_bucket_public.name}/{fname}", **fs_kwargs)

    got = pd.read_orc(f"s3://{s3_bucket_public.name}/{fname}")

    assert_eq(pdf, got)


def test_write_chunked_parquet(s3_bucket_public, s3so, fs_kwargs):
    df1 = cudf.DataFrame({"b": [10, 11, 12], "a": [1, 2, 3]})
    df2 = cudf.DataFrame({"b": [20, 30, 50], "a": [3, 2, 1]})
    dirname = "chunked_writer_directory"
    with ParquetDatasetWriter(
        f"s3://{s3_bucket_public.name}/{dirname}",
        partition_cols=["a"],
        **fs_kwargs,
    ) as cw:
        cw.write_table(df1)
        cw.write_table(df2)

    # TODO: Replace following workaround with:
    # expect = cudf.read_parquet(f"s3://{bucket}/{dirname}/",
    # storage_options=s3so)
    # after the following bug is fixed:
    # https://issues.apache.org/jira/browse/ARROW-16438

    dfs = [
        cudf.read_parquet(
            f"s3://{s3_bucket_public.name}/{file.key}", storage_options=s3so
        )
        for file in s3_bucket_public.objects.all()
    ]

    actual = cudf.concat(dfs).astype("int64")
    assert_eq(
        actual.sort_values(["b"]).reset_index(drop=True),
        cudf.concat([df1, df2]).sort_values(["b"]).reset_index(drop=True),
    )


def test_filesystem_and_storage_options_are_exclusive(
    s3_bucket_public, s3so, pdf
):
    fs = get_fs_token_paths("s3://", storage_options=s3so)[0]
    path = f"s3://{s3_bucket_public.name}/exclusive.csv"
    match = "Cannot specify storage_options"

    with pytest.raises(ValueError, match=match):
        cudf.read_csv(path, filesystem=fs, storage_options=s3so)

    with pytest.raises(ValueError, match=match):
        cudf.from_pandas(pdf).to_csv(path, filesystem=fs, storage_options=s3so)


def test_pyarrow_index_only_native_s3_dataset(
    s3_bucket_public, moto_server, monkeypatch
):
    from urllib.parse import urlsplit

    import pyarrow.fs as pa_fs
    import pyarrow.parquet as pq

    s3_bucket_public.put_object(Key="dataset/.keep", Body=b"")
    endpoint = urlsplit(moto_server).netloc
    uri = (
        f"s3://{s3_bucket_public.name}/dataset"
        f"?scheme=http&endpoint_override={endpoint}&region=us-east-1"
    )
    filesystem, path = pa_fs.FileSystem.from_uri(uri)
    frame = pd.DataFrame(index=pd.Index([4, 5], name="row"))

    def unexpected_fsspec(*args, **kwargs):
        pytest.fail("Native S3 writes should use the Arrow filesystem")

    monkeypatch.setattr("fsspec.core.get_fs_token_paths", unexpected_fsspec)
    with cudf.option_context("mode.pandas_compatible", True):
        cudf.from_pandas(frame).to_parquet(uri, engine="pyarrow")
    pd.testing.assert_frame_equal(
        pq.read_table(path, filesystem=filesystem).to_pandas(), frame
    )


@pytest.mark.parametrize("compatible", [False, True])
def test_pyarrow_dataset_uses_configured_endpoint_for_create_and_append(
    s3_bucket_public, s3so, monkeypatch, compatible
):
    import pyarrow.parquet as pq

    uri = f"s3://{s3_bucket_public.name}/range-dataset"
    fs, _, paths = get_fs_token_paths(uri, storage_options=s3so)
    write = pq.write_to_dataset

    def write_on_configured_endpoint(*args, filesystem=None, **kwargs):
        assert filesystem is not None
        assert (
            filesystem.client_kwargs["endpoint_url"]
            == s3so["client_kwargs"]["endpoint_url"]
        )
        return write(*args, filesystem=filesystem, **kwargs)

    monkeypatch.setattr(pq, "write_to_dataset", write_on_configured_endpoint)
    with cudf.option_context("mode.pandas_compatible", compatible):
        for i in range(3):
            if i == 2:
                fs.rm(paths[0], recursive=True)
            cudf.DataFrame({"value": [i]}).to_parquet(
                uri, engine="pyarrow", storage_options=s3so
            )
            values = pq.read_table(paths[0], filesystem=fs).column("value")
            assert sorted(values.to_pylist()) == ([0, 1] if i == 1 else [i])


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 categorical inference"
)
def test_csv_streams_unlimited_direct_s3_skiprows(
    s3_bucket_public, monkeypatch
):
    import s3fs

    name = "unlimited.csv"
    skiprows = 140_000
    payload = b"999,skipped\n" * skiprows + b"1,001\n2,1.2-\n"
    s3_bucket_public.put_object(Key=name, Body=payload)
    options = {
        "header": None,
        "dtype": [int, "category"],
        "skiprows": skiprows,
    }
    reads = []
    requests = []
    call_s3 = s3fs.S3FileSystem.call_s3

    class Body:
        def __init__(self, response):
            self.response = response

        async def read(self, size):
            reads.append(size)
            return await self.response.read(size)

        def close(self):
            self.response.close()

    def record_get(fs, method, *args, **kwargs):
        response = call_s3(fs, method, *args, **kwargs)
        if method == "get_object":
            requests.append(kwargs.get("Range"))
            response["Body"] = Body(response["Body"])
        return response

    monkeypatch.setattr(s3fs.S3FileSystem, "call_s3", record_get)
    with cudf.option_context(
        "mode.pandas_compatible", True, "kvikio_remote_io", True
    ):
        expected = cudf.read_csv(BytesIO(payload), **options)
        actual = cudf.read_csv(
            f"s3://{s3_bucket_public.name}/{name}", **options
        )
    assert_eq(expected, actual)
    assert requests == [None]
    assert len(reads) > 1 and 0 < max(reads) < len(payload)


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 categorical inference"
)
@pytest.mark.parametrize("positional", [False, True])
def test_csv_streams_large_direct_s3_byte_range(
    s3_bucket_public, monkeypatch, positional
):
    import s3fs

    name = "range.csv"
    payload = b"100,1.2-\n200,001\n" * (1 << 18)
    etag = s3_bucket_public.put_object(Key=name, Body=payload).e_tag
    offset, size = 123, (1 << 20) + 17
    options = {
        "header": None,
        "names": ["id", "cat"],
        "usecols": [1],
        "dtype": [int, "category"] if positional else {"cat": "category"},
        "byte_range": (offset, size),
    }
    ranges = []
    call_s3 = s3fs.S3FileSystem._call_s3

    async def record(fs, method, *args, **kwargs):
        if method == "get_object":
            assert kwargs["IfMatch"] == etag
            bounds = kwargs["Range"].removeprefix("bytes=").split("-")
            ranges.append(tuple(map(int, bounds)))
        return await call_s3(fs, method, *args, **kwargs)

    monkeypatch.setattr(s3fs.S3FileSystem, "_call_s3", record)
    with cudf.option_context(
        "mode.pandas_compatible", True, "kvikio_remote_io", True
    ):
        expected = cudf.read_csv(BytesIO(payload), **options)
        actual = cudf.read_csv(
            f"s3://{s3_bucket_public.name}/{name}", **options
        )
    assert_eq(expected, actual)
    assert ranges[0][0] == offset - 1
    # The two named columns require less than 2 KiB of record lookahead.
    assert offset + size <= ranges[-1][1] <= offset + size + 2 * 1024
    assert ranges[-1][1] < len(payload) - 1
    assert max(last - first + 1 for first, last in ranges) <= 1 << 20
    assert all(left[1] + 1 == right[0] for left, right in pairwise(ranges))
