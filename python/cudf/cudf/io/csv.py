# SPDX-FileCopyrightText: Copyright (c) 2018-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import csv
import errno
import itertools
import mmap
import os
import tempfile
from collections.abc import Collection, Mapping
from contextlib import ExitStack, closing
from functools import partial
from io import BytesIO, StringIO, TextIOBase
from typing import TYPE_CHECKING, cast

import numpy as np
import pandas as pd

import pylibcudf as plc

from cudf.api.types import is_scalar
from cudf.core._compat import PANDAS_GE_31
from cudf.core.column import StringColumn, access_columns
from cudf.core.column.categorical import CategoricalColumn
from cudf.core.column.datetime import DatetimeColumn, DatetimeTZColumn
from cudf.core.dataframe import DataFrame
from cudf.core.dtypes import (
    CategoricalDtype,
    ListDtype,
    StructDtype,
    _BaseDtype,
    dtype as cudf_dtype,
)
from cudf.core.index import CategoricalIndex, Index
from cudf.core.multiindex import MultiIndex
from cudf.options import get_option
from cudf.utils import ioutils
from cudf.utils.dtypes import (
    DEFAULT_STRING_DTYPE,
    SIZE_TYPE_DTYPE,
    _maybe_convert_to_default_type,
    dtype_to_pylibcudf_type,
)
from cudf.utils.performance_tracking import _performance_tracking

if TYPE_CHECKING:
    from cudf._typing import DtypeObj


_CSV_HEX_TYPE_MAP: dict[str, np.dtype] = {
    "hex": np.dtype("int64"),
    "hex64": np.dtype("int64"),
    "hex32": np.dtype("int32"),
}

#: Compression formats ``pandas`` infers from a file extension but that
#: libcudf cannot decompress. The reader does not reject them: it parses the
#: container's raw bytes as CSV, so a tar quietly yields its header block as
#: data -- ``data.csv\x00\x00...`` becomes a column name. They have to be
#: caught here instead.
_UNREADABLE_COMPRESSION_SUFFIXES: tuple[tuple[str, str], ...] = (
    (".tar.gz", "tar"),
    (".tar.bz2", "tar"),
    (".tar.xz", "tar"),
    (".tar.zst", "tar"),
    (".tar", "tar"),
    (".tgz", "tar"),
    (".xz", "xz"),
)

#: What libcudf can actually decompress, keyed by the ``pandas`` spelling.
_COMPRESSION_MAP = {
    "infer": plc.io.types.CompressionType.AUTO,
    "gzip": plc.io.types.CompressionType.GZIP,
    "bz2": plc.io.types.CompressionType.BZIP2,
    "zip": plc.io.types.CompressionType.ZIP,
    "zstd": plc.io.types.CompressionType.ZSTD,
}


def _unreadable_compression(path_or_data) -> str | None:
    """Name the compression format ``path_or_data`` implies, if cudf cannot read it."""
    if isinstance(path_or_data, (list, tuple)):
        path_or_data = path_or_data[0] if path_or_data else None
    if not isinstance(path_or_data, (str, os.PathLike)):
        return None
    name = os.fspath(path_or_data).lower()
    for suffix, fmt in _UNREADABLE_COMPRESSION_SUFFIXES:
        if name.endswith(suffix):
            return fmt
    return None


def _kvikio_s3_filesystem(path):
    from s3fs import S3FileSystem

    # libcudf passes s3:// URIs to KvikIO, which resolves the endpoint and
    # credentials from the environment independently of the caller's s3fs.
    endpoint = os.environ.get("AWS_ENDPOINT_URL")
    region = os.environ.get("AWS_DEFAULT_REGION")
    if not endpoint and not region:
        raise ValueError(
            "KvikIO S3 requires AWS_DEFAULT_REGION or AWS_ENDPOINT_URL"
        )
    key = os.environ.get("AWS_ACCESS_KEY_ID")
    secret = os.environ.get("AWS_SECRET_ACCESS_KEY")
    return S3FileSystem(
        client_kwargs={
            "endpoint_url": endpoint or f"https://s3.{region}.amazonaws.com",
            "region_name": region,
        },
        config_kwargs={
            "s3": {"addressing_style": "path" if endpoint else "virtual"}
        },
        version_aware="?versionId=" in path,
        anon=not (region and key and secret),
        key=key,
        secret=secret,
        token=os.environ.get("AWS_SESSION_TOKEN"),
    )


def _write_csv_snapshot_block(file, data):
    remaining = memoryview(data)
    while remaining:
        written = file.write(remaining)
        if not written:
            raise OSError("CSV snapshot write made no progress")
        remaining = remaining[written:]


def _append_csv_range(file, read, start, length):
    stop = start + length
    for offset in range(start, stop, 1 << 20):
        size = min(1 << 20, stop - offset)
        data = read(offset, size)
        if len(data) != size:
            raise OSError("Incomplete CSV source read")
        _write_csv_snapshot_block(file, data)


def _spool_csv_range(file, readinto, start, length):
    # Reserve disk blocks before writing through the mapping, so a full
    # temporary filesystem reports a regular I/O error.
    allocated = os.fstat(file.fileno()).st_size
    extra = length - allocated
    try:
        os.posix_fallocate(file.fileno(), allocated, extra)
    except OSError as error:
        if error.errno not in (errno.ENOSYS, errno.EOPNOTSUPP, errno.EINVAL):
            raise
        file.seek(allocated)
        zeros = memoryview(bytes(min(extra, 1 << 20)))
        while extra:
            block = zeros[:extra]
            _write_csv_snapshot_block(file, block)
            extra -= len(block)
    with mmap.mmap(file.fileno(), length, access=mmap.ACCESS_WRITE) as buffer:
        if readinto(start, buffer) != length:
            raise OSError("Incomplete CSV source read")


def _csv_scratch_source(scratch, snapshot_files):
    return snapshot_files.enter_context(
        closing(plc.io.types._OpenedFile._from_file(scratch))
    )


def _snapshot_csv_range(read, readinto, start, length, snapshot_files):
    if length <= 1 << 20:
        return plc.io.SourceInfo([read(start, length)])
    scratch = snapshot_files.enter_context(tempfile.TemporaryFile(buffering=0))
    if readinto is None:
        _append_csv_range(scratch, read, start, length)
    else:
        _spool_csv_range(scratch, readinto, start, length)
    return _csv_scratch_source(scratch, snapshot_files)


def _snapshot_csv_windows(
    read,
    source_size,
    byte_range,
    nrows,
    reader_options,
    padding,
    *,
    snapshot_files,
    readinto=None,
    validate_eof=None,
):
    offset, size = byte_range
    # libcudf checks the preceding byte at a nonzero offset.
    start = max(offset - 1, 0)
    local_range = (offset - start, size)
    available = source_size - start

    def finish(source, length):
        if validate_eof is not None and length == available:
            validate_eof()
        return source, local_range

    if size:
        # Match native lookahead, including the last selected record, even
        # if every subsequent row is blank or filtered by a comment.
        length = min(available, local_range[0] + size + padding + 1)
        return finish(
            _snapshot_csv_range(read, readinto, start, length, snapshot_files),
            length,
        )
    # No representable table has an extra row beyond the size_type limit.
    max_rows = nrows == np.iinfo(SIZE_TYPE_DTYPE).max
    if nrows is None or nrows < 0:
        return finish(
            _snapshot_csv_range(
                read, readinto, start, available, snapshot_files
            ),
            available,
        )

    block_size = 1 << 20
    length = min(block_size if max_rows else 64 * 1024, available)
    data = read(start, length)
    source = plc.io.SourceInfo([data])
    scratch = None
    while length < available:
        if not max_rows:
            opts = reader_options(nrows + 1, 0, (0, 0), source)
            if plc.io.csv.read_csv(opts).tbl.num_rows() > nrows:
                break
        next_length = available if max_rows else min(length * 2, available)
        if scratch is None:
            scratch = tempfile.TemporaryFile(buffering=0)
            snapshot_files.callback(scratch.close)
            if readinto is None:
                _write_csv_snapshot_block(scratch, data)
            source = _csv_scratch_source(scratch, snapshot_files)
            del data
        if readinto is None:
            # Versioned or conditional ranges can safely append their suffix.
            _append_csv_range(
                scratch, read, start + length, next_length - length
            )
        else:
            # A rerouted URI can lack a version or validator. Fetch the
            # complete candidate in one response directly into disk backing.
            _spool_csv_range(scratch, readinto, start, next_length)
        length = next_length
    return finish(source, length)


def _snapshot_s3_csv(
    path,
    byte_range,
    nrows,
    compression,
    reader_options,
    padding,
    snapshot_files,
):
    fs = _kvikio_s3_filesystem(path)
    key = path.removeprefix("s3://")
    if compression == plc.io.types.CompressionType.NONE and (
        byte_range != (0, 0) or (nrows is not None and nrows >= 0)
    ):
        # S3File verifies the object's ETag or version on each range read.
        with fs.open(key, "rb", cache_type="none") as source:
            if byte_range[0] > source.size:
                raise ValueError("Invalid byte range offset")
            if source.version_id is None and "ETag" not in source.details:
                raise OSError(
                    "S3 object has no version or ETag for CSV recovery"
                )

            def read(offset, size):
                source.seek(offset)
                return source.read(size)

            return _snapshot_csv_windows(
                read,
                source.size,
                byte_range,
                nrows,
                reader_options,
                padding,
                snapshot_files=snapshot_files,
            )

    from fsspec.asyn import sync

    # Read one response so the header and data belong to the same object.
    # Spooling bounds the raw bytes held in Python even for a large skiprows.
    bucket, object_key, version = fs.split_path(key)
    version_args = {"VersionId": version} if version is not None else {}
    block_size = 1 << 20
    response = fs.call_s3(
        "get_object", Bucket=bucket, Key=object_key, **version_args
    )
    with closing(response["Body"]) as body:
        scratch = snapshot_files.enter_context(
            tempfile.SpooledTemporaryFile(max_size=block_size, buffering=0)
        )
        while block := sync(fs.loop, body.read, block_size):
            _write_csv_snapshot_block(scratch, block)
    size = scratch.tell()
    if size != response.get("ContentLength", size):
        raise OSError("Incomplete S3 object read")
    if size <= block_size:
        scratch.seek(0)
        return plc.io.SourceInfo([scratch.read()]), byte_range
    return _csv_scratch_source(scratch, snapshot_files), byte_range


def _unsupported_compression_error(fmt: str) -> NotImplementedError:
    return NotImplementedError(
        f"cudf's CSV reader cannot decompress {fmt!r} data; libcudf supports "
        f"{', '.join(sorted(set(_COMPRESSION_MAP) - {'infer'}))} only"
    )


@_performance_tracking
@ioutils.doc_read_csv()
def read_csv(
    filepath_or_buffer,
    sep: str = ",",
    delimiter: str | None = None,
    header="infer",
    names=None,
    index_col=None,
    usecols=None,
    prefix=None,
    mangle_dupe_cols: bool = True,
    dtype=None,
    true_values=None,
    false_values=None,
    skipinitialspace: bool = False,
    skiprows: int = 0,
    skipfooter: int = 0,
    nrows: int | None = None,
    na_values=None,
    keep_default_na: bool = True,
    na_filter: bool = True,
    skip_blank_lines: bool = True,
    parse_dates=None,
    dayfirst: bool = False,
    compression="infer",
    thousands: str | None = None,
    decimal: str = ".",
    lineterminator: str = "\n",
    quotechar: str = '"',
    quoting: int = 0,
    doublequote: bool = True,
    comment: str | None = None,
    byte_range: list[int] | tuple[int, int] | None = None,
    storage_options=None,
    bytes_per_thread: int | None = None,
    filesystem=None,
) -> DataFrame:
    """{docstring}"""

    if bytes_per_thread is None:
        bytes_per_thread = ioutils._BYTES_PER_THREAD_DEFAULT

    if compression is None:
        c_compression = plc.io.types.CompressionType.NONE
    elif compression not in _COMPRESSION_MAP:
        raise _unsupported_compression_error(compression)
    else:
        c_compression = _COMPRESSION_MAP[compression]

    # Refuse containers libcudf would silently misparse rather than reject.
    # Checked before the source is resolved, while it is still a path.
    if compression == "infer":
        unreadable = _unreadable_compression(filepath_or_buffer)
        if unreadable is not None:
            raise _unsupported_compression_error(unreadable)

    filepath_or_buffer = ioutils.get_reader_filepath_or_buffer(
        path_or_data=filepath_or_buffer,
        iotypes=(BytesIO, StringIO),
        storage_options=storage_options,
        filesystem=filesystem,
        bytes_per_thread=bytes_per_thread,
    )
    filepath_or_buffer = ioutils._select_single_source(
        filepath_or_buffer, "read_csv"
    )

    if na_values is not None and is_scalar(na_values):
        na_values = [na_values]

    _validate_args(
        delimiter,
        sep,
        decimal,
        thousands,
        nrows,
        skipfooter,
        byte_range,
        skiprows,
    )

    # Alias sep -> delimiter.
    if delimiter is None:
        delimiter = sep

    delimiter = str(delimiter)

    if byte_range is None:
        byte_range = (0, 0)

    # We need this later when setting index cols
    orig_header = header

    if names is not None:
        # explicitly mentioned name, so don't check header
        if header is None or header == "infer":
            header = -1
        else:
            header = header
        names = list(names)
    else:
        if header is None:
            header = -1
        elif header == "infer":
            header = 0

    hex_cols: list[int | str] = []
    cudf_dtypes: list[DtypeObj] | dict[str, DtypeObj] | DtypeObj = []
    plc_dtypes: list[plc.DataType] | dict[str, plc.DataType] = []
    pandas_categories = PANDAS_GE_31 and get_option("mode.pandas_compatible")
    infer_category = pandas_categories and decimal == "." and thousands is None

    def infer_categorical(dtype):
        return (
            infer_category
            and isinstance(dtype, CategoricalDtype)
            and dtype._categories is None
        )

    def parse_type(dtype):
        if infer_categorical(dtype):
            return plc.DataType(plc.TypeId.EMPTY)
        return _get_plc_data_type_from_dtype(dtype)

    if dtype is not None:
        if isinstance(dtype, Mapping):
            plc_dtypes = {}
            cudf_dtypes = {}
            for k, col_type in dtype.items():
                k_str = str(k)
                if isinstance(col_type, str) and col_type in _CSV_HEX_TYPE_MAP:
                    col_type = _CSV_HEX_TYPE_MAP[col_type]
                    hex_cols.append(k_str)

                typ = cudf_dtype(col_type)
                cudf_dtypes[k_str] = typ
                plc_dtypes[k_str] = parse_type(typ)
        elif isinstance(
            dtype,
            (
                str,
                np.dtype,
                pd.api.extensions.ExtensionDtype,
                _BaseDtype,
                type,
            ),
        ):
            if isinstance(dtype, str) and dtype in _CSV_HEX_TYPE_MAP:
                dtype = _CSV_HEX_TYPE_MAP[dtype]
                hex_cols.append(0)
            else:
                dtype = cudf_dtype(dtype)
            cudf_dtypes = dtype
            cast("list", plc_dtypes).append(parse_type(dtype))
        elif isinstance(dtype, Collection):
            for index, col_dtype in enumerate(dtype):
                if (
                    isinstance(col_dtype, str)
                    and col_dtype in _CSV_HEX_TYPE_MAP
                ):
                    col_dtype = _CSV_HEX_TYPE_MAP[col_dtype]
                    hex_cols.append(index)
                else:
                    col_dtype = cudf_dtype(col_dtype)
                cudf_dtypes.append(col_dtype)  # type: ignore[union-attr]  # (collection branch keeps dtype accumulators as lists)
                plc_dtypes.append(parse_type(col_dtype))  # type: ignore[union-attr]  # (collection branch keeps dtype accumulators as lists)
        else:
            raise ValueError(
                "dtype should be a scalar/str/list-like/dict-like"
            )
    # Map int quoting value to QuoteStyle enum
    quoting_map = {
        0: plc.io.types.QuoteStyle.MINIMAL,
        1: plc.io.types.QuoteStyle.ALL,
        2: plc.io.types.QuoteStyle.NONNUMERIC,
        3: plc.io.types.QuoteStyle.NONE,
    }
    quote_style: plc.io.types.QuoteStyle = quoting_map.get(
        quoting, plc.io.types.QuoteStyle.MINIMAL
    )

    category_candidates: Collection[DtypeObj]
    if isinstance(cudf_dtypes, dict):
        category_candidates = cudf_dtypes.values()
    elif isinstance(cudf_dtypes, list):
        category_candidates = cudf_dtypes
    else:
        category_candidates = (cudf_dtypes,)
    has_inferred_categories = any(map(infer_categorical, category_candidates))
    positional_usecols = False
    if usecols is not None:
        usecols = list(usecols)
        positional_usecols = all(isinstance(col, int) for col in usecols)

    # libcudf accepts names for just the selected positions. Its positional
    # dtype vector, however, always spans the actual source columns.
    selected_positions = sorted(set(usecols)) if positional_usecols else []
    # With explicit source positions the output order is known after the
    # native parser applies the projection and validates the dtype vector.
    direct_projection = (
        bool(selected_positions)
        and mangle_dupe_cols
        and not has_inferred_categories
    )
    positional_types = (
        cudf_dtypes
        if isinstance(cudf_dtypes, list)
        and pandas_categories
        and any(isinstance(typ, CategoricalDtype) for typ in cudf_dtypes)
        and (has_inferred_categories or usecols is not None)
        else []
    )
    discover_schema = (
        not direct_projection
        and len(positional_types) > 1
        and (
            not names
            or (
                bool(selected_positions)
                and len(names) == len(selected_positions)
            )
        )
    )
    s3_path = None
    local_path = None
    opened_file = None
    rerouted = False
    if (has_inferred_categories or discover_schema) and isinstance(
        filepath_or_buffer, str
    ):
        if compression == "infer":
            # A buffer or an opened datasource has no filename. Match
            # libcudf's last-dot rule, including extension-only basenames.
            _, dot, suffix = filepath_or_buffer.lower().rpartition(".")
            c_compression = {
                "gz": plc.io.types.CompressionType.GZIP,
                "zip": plc.io.types.CompressionType.ZIP,
                "bz2": plc.io.types.CompressionType.BZIP2,
                "zst": plc.io.types.CompressionType.ZSTD,
                "zstd": plc.io.types.CompressionType.ZSTD,
                "sz": plc.io.types.CompressionType.SNAPPY,
            }.get(suffix if dot else "", plc.io.types.CompressionType.NONE)
        if filepath_or_buffer.startswith("s3://"):
            s3_path = filepath_or_buffer
        else:
            local_path = filepath_or_buffer
    if (has_inferred_categories or discover_schema) and isinstance(
        filepath_or_buffer, BytesIO
    ):
        filepath_or_buffer = filepath_or_buffer.getvalue()
    input_source = plc.io.SourceInfo([filepath_or_buffer])
    source_info: plc.io.SourceInfo | plc.io.types._OpenedFile = input_source

    def reader_options(
        rows, footer, source_range, source=None, *, mangle=mangle_dupe_cols
    ):
        options = (
            plc.io.csv.CsvReaderOptions.builder(
                source_info if source is None else source
            )
            .compression(c_compression)
            .mangle_dupe_cols(mangle)
            .byte_range_offset(source_range[0])
            .byte_range_size(source_range[1])
            .nrows(rows)
            .skiprows(skiprows)
            .skipfooter(footer)
            .quoting(quote_style)
            .lineterminator(str(lineterminator))
            .quotechar(quotechar)
            .decimal(decimal)
            .skipinitialspace(skipinitialspace)
            .skip_blank_lines(skip_blank_lines)
            .doublequote(doublequote)
            .keep_default_na(keep_default_na)
            .na_filter(na_filter)
            .dayfirst(dayfirst)
            .build()
        )

        options.set_header(header)

        if names is not None:
            options.set_names([str(name) for name in names])

        if prefix is not None:
            options.set_prefix(prefix)

        if delimiter is not None:
            options.set_delimiter(delimiter)

        if thousands is not None:
            options.set_thousands(thousands)

        if comment is not None:
            options.set_comment(comment)

        return options

    def snapshot():
        padding = 0
        if byte_range[1]:
            opts = reader_options(-1, 0, byte_range)
            padding = opts._get_byte_range_padding()
            opts.set_dtypes(plc_dtypes)
            padding = max(padding, opts._get_byte_range_padding())
        if s3_path is not None:
            return _snapshot_s3_csv(
                s3_path,
                byte_range,
                nrows,
                c_compression,
                reader_options,
                padding,
                snapshot_files,
            )

        def validate_eof():
            # KvikIO caches the size at open. Verify the selected end against
            # a freshly opened handle before accepting it as the end of file.
            with closing(
                plc.io.SourceInfo([local_path])._open_file(track_changes=True)
            ) as current:
                if current.tracks_changes or current.size != opened_file.size:
                    raise OSError("CSV source size changed while reading")

        if c_compression != plc.io.types.CompressionType.NONE:
            source = _snapshot_csv_range(
                opened_file.read,
                opened_file.readinto,
                0,
                opened_file.size,
                snapshot_files,
            )
            validate_eof()
            return source, byte_range
        return _snapshot_csv_windows(
            opened_file.read,
            opened_file.size,
            byte_range,
            nrows,
            reader_options,
            padding,
            snapshot_files=snapshot_files,
            readinto=opened_file.readinto,
            validate_eof=validate_eof,
        )

    # A row limit still requires the entire compressed stream. Reuse its
    # first download for inference and recovery instead of fetching it twice.
    row_limited_compressed = (
        nrows is not None
        and nrows >= 0
        and c_compression != plc.io.types.CompressionType.NONE
    )
    with ExitStack() as snapshot_files:
        if local_path is not None:
            # Keep one native handle through header discovery and raw recovery.
            opened_file = snapshot_files.enter_context(
                closing(input_source._open_file(track_changes=True))
            )
            source_info = opened_file
            rerouted = not opened_file.tracks_changes
        if (s3_path is not None or rerouted) and (
            discover_schema or row_limited_compressed
        ):
            if (
                any(byte_range)
                and c_compression != plc.io.types.CompressionType.NONE
            ):
                raise RuntimeError(
                    "Reading compressed data using `byte range` is unsupported"
                )
            # Validate the original native source before snapshotting payload.
            if opened_file is None:
                with closing(input_source._open_file()) as native_source:
                    source_size = native_source.size
            else:
                source_size = opened_file.size
            if byte_range[0] > source_size:
                raise ValueError("Invalid byte range offset")
            if byte_range[0] and header >= 0:
                raise RuntimeError(
                    "byte_range offset with header not supported"
                )
            source_info, byte_range = snapshot()
            s3_path = None
            rerouted = False

        if positional_types and not direct_projection:
            # Keep positional types for the native parser. Map category metadata
            # to the labels of the columns it returns after projection.
            if len(positional_types) == 1:
                cudf_dtypes = positional_types[0]
                dtype = cudf_dtypes
            else:
                column_names = (
                    [] if names is None else [str(name) for name in names]
                )
                if discover_schema:
                    # A nonzero byte range can have a different field count from
                    # the first record in the file. Discover from that same range.
                    # Unique field names retain one entry per physical column even
                    # when the final parser suppresses duplicate headers.
                    options = reader_options(0, 0, byte_range, mangle=True)
                    options.set_names([])
                    detected = plc.io.csv.read_csv(options).column_names()
                    width = len(detected) or len(column_names)
                    if not width:
                        raise pd.errors.EmptyDataError(
                            "No columns to parse from file"
                        )
                    if not names:
                        column_names = cast("list[str]", detected)
                else:
                    width = len(column_names)
                if len(positional_types) != width:
                    raise ValueError(
                        "Specify data types for all columns in file, or use a dictionary/map"
                    )
                if selected_positions and (
                    selected_positions[0] < 0
                    or selected_positions[-1] >= width
                ):
                    raise ValueError("Usecols do not match columns")
                if not names and selected_positions and not mangle_dupe_cols:
                    # The final parser gives a selected duplicate its original name.
                    options = reader_options(0, 0, byte_range)
                    options.set_use_cols_indexes(selected_positions)
                    column_names = cast(
                        "list[str]",
                        plc.io.csv.read_csv(options).column_names(),
                    )
                if len(column_names) < width:
                    positional_types = [
                        positional_types[i] for i in selected_positions
                    ]
                cudf_dtypes = dict(
                    zip(column_names, positional_types, strict=True)
                )

        if parse_dates is not None:
            parse_dates = list(parse_dates)
        if true_values is not None:
            true_values = [str(val) for val in true_values]
        if false_values is not None:
            false_values = [str(val) for val in false_values]
        if na_values is not None:
            na_values = [str(val) for val in na_values]

        def data_options(*, custom_booleans=True):
            options = reader_options(
                nrows if nrows is not None else -1, skipfooter, byte_range
            )
            if usecols is not None:
                if positional_usecols:
                    options.set_use_cols_indexes(usecols)
                else:
                    options.set_use_cols_names([str(name) for name in usecols])

            if parse_dates is not None:
                options.set_parse_dates(parse_dates)

            if hex_cols is not None:
                options.set_parse_hex(list(hex_cols))

            options.set_dtypes(plc_dtypes)

            if custom_booleans and true_values is not None:
                options.set_true_values(true_values)

            if custom_booleans and false_values is not None:
                options.set_false_values(false_values)

            if na_values is not None:
                options.set_na_values(na_values)
            return options

        options = data_options()

        def read_data():
            df = DataFrame.from_pylibcudf(plc.io.csv.read_csv(options))

            if (
                get_option("mode.pandas_compatible")
                and len(df._column_names) == 0
            ):
                raise pd.errors.EmptyDataError("No columns to parse from file")

            # libcudf reads the values before cuDF constructs the categories.
            if isinstance(cudf_dtypes, CategoricalDtype):
                categorical_columns = dict.fromkeys(
                    df._column_names, cudf_dtypes
                )
            elif isinstance(cudf_dtypes, dict):
                categorical_columns = cudf_dtypes
            elif isinstance(cudf_dtypes, list):
                types = cudf_dtypes
                if direct_projection and positional_types:
                    types = (
                        positional_types * len(df._column_names)
                        if len(positional_types) == 1
                        else [positional_types[i] for i in selected_positions]
                    )
                categorical_columns = dict(
                    zip(df._column_names, types, strict=False)
                )
            else:
                categorical_columns = {}
            # Inferred numeric columns may contain nulls for malformed numeric text.
            # Re-read those categorical columns as strings to distinguish parse
            # failures from the configured NA tokens without losing their spelling.
            ambiguous = [
                name
                for name, typ in categorical_columns.items()
                if infer_categorical(typ)
                and name in df._data
                and (
                    (
                        df._data[name].dtype.kind in "iuf"
                        and df._data[name].null_count
                    )
                    or (
                        df._data[name].dtype.kind == "b"
                        and (true_values or false_values)
                    )
                )
            ]
            return df, categorical_columns, ambiguous

        df, categorical_columns, ambiguous = read_data()
        if ambiguous and (s3_path is not None or rerouted):
            # Discard the speculative KvikIO read. Column names, inferred types,
            # and null counts may all differ in the object fetched for recovery.
            del df
            source_info, byte_range = snapshot()
            options = data_options()
            df, categorical_columns, ambiguous = read_data()
        raw_columns = [n for n in ambiguous if df._data[n].dtype.kind != "b"]
        bool_columns = [n for n in ambiguous if df._data[n].dtype.kind == "b"]
        if bool_columns:
            # pandas tries numbers before custom boolean tokens, including when
            # the caller assigns boolean meanings to numeric strings.
            numeric_options = data_options(custom_booleans=False)
            if not positional_usecols:
                numeric_options.set_use_cols_names(bool_columns)
            numeric = DataFrame.from_pylibcudf(
                plc.io.csv.read_csv(numeric_options)
            )
            for name in bool_columns:
                candidate = numeric._data[name]
                if (
                    candidate.dtype.kind in "iuf"
                    and candidate.null_count == df._data[name].null_count
                ):
                    df._data[name] = candidate
        if raw_columns:
            # Preserve positional selection and the full schema width on retries.
            if not positional_usecols:
                options.set_use_cols_names(raw_columns)

            def raw_type(typ):
                return (
                    plc.DataType(plc.TypeId.STRING)
                    if typ.id() == plc.TypeId.EMPTY
                    else typ
                )

            options.set_dtypes(
                {name: raw_type(typ) for name, typ in plc_dtypes.items()}
                if isinstance(plc_dtypes, dict)
                else [raw_type(typ) for typ in plc_dtypes]
            )
            raw = DataFrame.from_pylibcudf(plc.io.csv.read_csv(options))
        if (
            (discover_schema or ambiguous)
            and opened_file is not None
            and opened_file.changed
        ):
            raise OSError("CSV source changed between reads")
    for name in raw_columns:
        if raw._data[name].null_count < df._data[name].null_count:
            df._data[name] = raw._data[name]
    for name, typ in categorical_columns.items():
        if isinstance(typ, CategoricalDtype) and name in df._data:
            col = df._data[name]
            if (
                PANDAS_GE_31
                and get_option("mode.pandas_compatible")
                and typ._categories is None
                and isinstance(col, StringColumn)
                and not col.is_all_null
            ):
                # pandas recognizes built-in boolean tokens irrespective of
                # case; custom tokens are case sensitive.
                lower = col.to_lower()
                yes = lower == "true"
                no = lower == "false"
                if true_values or false_values:
                    true_tokens = [
                        "true",
                        "True",
                        "TRUE",
                        *(true_values or ()),
                    ]
                    false_tokens = [
                        "false",
                        "False",
                        "FALSE",
                        *(false_values or ()),
                    ]
                    # Exact tokens are tried first, with true winning an
                    # overlap. Only otherwise-unmatched built-ins are folded.
                    exact = col.isin(true_tokens + false_tokens)
                    tokens = col.where(
                        exact | ~(yes | no), lower, inplace=False
                    )
                    yes = tokens.isin(true_tokens)
                    no = tokens.isin(false_tokens)
                if (yes | no).set_mask(col.mask, col.null_count).all():
                    col = yes.set_mask(col.mask, col.null_count)
            if infer_categorical(typ):
                if col.is_all_null:
                    typ = CategoricalDtype(
                        pd.Index([], dtype=object), ordered=typ.ordered
                    )
                elif (
                    quoting == csv.QUOTE_NONNUMERIC and col.dtype.kind in "iu"
                ):
                    col = col.astype(np.dtype("float64"))
            df._data[name] = col.astype(typ)

    if names is not None and len(names) and isinstance(names[0], int):
        df.columns = [int(x) for x in df._data]
    elif (
        names is None and header == -1 and get_option("mode.pandas_compatible")
    ):
        df.columns = [int(x) for x in df._column_names]

    # Set index if the index_col parameter is passed
    if index_col is not None and index_col is not False:
        if isinstance(index_col, int):
            index_col_name = df._data.get_labels_by_index(index_col)[0]
            df = df.set_index(index_col_name)
            if (
                isinstance(index_col_name, str)
                and names is None
                and orig_header == "infer"
            ):
                if index_col_name.startswith("Unnamed:"):
                    # TODO: Try to upstream it to libcudf
                    # csv reader in future
                    df.index.name = None
            elif names is None:
                df.index.name = index_col
        else:
            df = df.set_index(index_col)

    if dtype is None or isinstance(dtype, Mapping):
        # There exists some dtypes in the result columns that is inferred.
        # Find them and map them to the default dtypes.
        specified_dtypes = {} if dtype is None else dtype
        default_dtypes = {}
        for name, dt in df._dtypes:
            if name in specified_dtypes:
                continue
            elif dt == np.dtype("i1"):
                # csv reader reads all null column as int8.
                # The dtype should remain int8.
                default_dtypes[name] = dt
            else:
                default_dtypes[name] = _maybe_convert_to_default_type(dt)

        if default_dtypes:
            df = df.astype(default_dtypes)

    return df


@_performance_tracking
@ioutils.doc_to_csv()
def to_csv(
    df: DataFrame,
    path_or_buf=None,
    sep: str = ",",
    na_rep: str = "",
    columns=None,
    header: bool = True,
    index: bool = True,
    encoding=None,
    compression=None,
    quoting: int | None = None,
    lineterminator: str = "\n",
    chunksize: int | None = None,
    storage_options=None,
    filesystem=None,
):
    """{docstring}"""

    if quoting is None:
        quoting = csv.QUOTE_MINIMAL

    if not isinstance(sep, str):
        raise TypeError(f'"sep" must be string, not {type(sep).__name__}')
    elif len(sep) != 1:
        raise TypeError('"sep" must be a 1-character string')

    if encoding and encoding != "utf-8":
        error_msg = (
            f"Encoding {encoding} is not supported. "
            + "Currently, only utf-8 encoding is supported."
        )
        raise NotImplementedError(error_msg)

    if compression and compression != "zstd":
        raise NotImplementedError(
            f"Compression {compression} is not supported. "
            "Only 'zstd' is supported for CSV compression."
        )

    if quoting not in (csv.QUOTE_MINIMAL, csv.QUOTE_NONE):
        raise NotImplementedError(
            f"quoting={quoting} is not supported. "
            "Only csv.QUOTE_MINIMAL (0) and csv.QUOTE_NONE (3) are supported."
        )

    if (
        quoting == csv.QUOTE_NONE
        and header
        and index
        and len(df) == 0
        and len(df._column_names) == 0
    ):
        raise csv.Error("single empty field record must be quoted")

    return_as_string = False
    if path_or_buf is None:
        # compressed output is binary, so it cannot be returned as a string
        if compression:
            raise ValueError(
                f"Compression {compression} is not supported when returning "
                "the CSV output as a string; please provide `path_or_buf`."
            )
        path_or_buf = StringIO()
        return_as_string = True
    elif (
        compression
        and isinstance(path_or_buf, TextIOBase)
        and not hasattr(path_or_buf, "buffer")
    ):
        # a text sink with no underlying binary buffer decodes what it is given as
        # UTF-8, which compressed output is not
        raise ValueError(
            f"Compression {compression} is not supported for text-mode sinks; "
            "please pass a path or a binary file object."
        )

    path_or_buf = ioutils.get_writer_filepath_or_buffer(
        path_or_data=path_or_buf,
        mode="w",
        storage_options=storage_options,
        filesystem=filesystem,
    )

    if columns is not None:
        try:
            df = df[columns]
        except KeyError:
            raise NameError(
                "Dataframe doesn't have the labels provided in columns"
            )

    for _, dtype in df._dtypes:
        if isinstance(dtype, (ListDtype, StructDtype)):
            raise NotImplementedError(
                "Writing to csv format is not yet supported with "
                f"{dtype} columns."
            )

    writer_na_rep = na_rep
    format_datetimes = False
    if get_option("mode.pandas_compatible"):
        output_columns = [*(df.index._columns if index else ()), *df._columns]
        format_datetimes = any(
            isinstance(
                col.categories if isinstance(col, CategoricalColumn) else col,
                DatetimeColumn,
            )
            for col in output_columns
        )
        if format_datetimes and len(output_columns) == 1 and na_rep == "":
            # A record containing one empty field must include quote marks.
            if quoting == csv.QUOTE_NONE:
                if output_columns[0].null_count:
                    raise csv.Error("single empty field record must be quoted")
            else:
                writer_na_rep = '""'
        if chunksize is None and format_datetimes:
            # pandas formats each chunk separately, choosing fractional
            # precision from the timestamps in that chunk.
            chunksize = max(1, 100_000 // max(len(df._columns), 1))

    # TODO: Need to typecast categorical columns to the underlying
    # categories dtype to write the actual data to csv. Remove this
    # workaround once following issue is fixed:
    # https://github.com/NVIDIA/cudf/issues/6661
    if any(
        isinstance(dtype, CategoricalDtype) for _, dtype in df._dtypes
    ) or isinstance(df.index, CategoricalIndex):
        df = df.copy(deep=False)
        for col_name, col in df._column_labels_and_values:
            if isinstance(col.dtype, CategoricalDtype):
                df._data[col_name] = _csv_categorical_values(col, na_rep)

        if isinstance(df.index, CategoricalIndex):
            df.index = Index._from_column(
                _csv_categorical_values(
                    df.index._column, na_rep if index else ""
                ),
                name=df.index.name,
            )

    rows_per_chunk = chunksize if chunksize else len(df)

    if format_datetimes and quoting == csv.QUOTE_NONE:
        _validate_unquoted_datetimes(
            df, index, rows_per_chunk, sep, lineterminator, na_rep
        )
    chunks = _csv_column_chunks(df, index, rows_per_chunk, format_datetimes)
    # Prepare the first chunk before a local or remote writer can replace
    # its destination. Subsequent chunks reuse the same open sink.
    columns_list = next(chunks)
    write_chunk = partial(
        _plc_write_csv,
        df,
        sep=sep,
        na_rep=writer_na_rep,
        lineterminator=lineterminator,
        rows_per_chunk=rows_per_chunk,
        index=index,
        quoting=quoting,
        compression=compression,
    )
    with ExitStack() as stack:
        sink = path_or_buf
        remote_file = ioutils.is_fsspec_open_file(sink)
        local_chunked_file = (
            format_datetimes
            and 0 < rows_per_chunk < len(df)
            and isinstance(sink, str)
        )
        if remote_file or local_chunked_file:
            # Building writer options can also fail. Validate them before
            # opening the destination, without serializing the first chunk.
            write_chunk(
                columns_list,
                plc.io.SinkInfo([BytesIO()]),
                header=header,
                validate_only=True,
            )
        if remote_file:
            sink = ioutils.get_IOBase_writer(stack.enter_context(sink))
        sink_info = (
            plc.io.SinkInfo.open_file(sink)
            if local_chunked_file
            else plc.io.SinkInfo([sink])
        )
        while True:
            write_chunk(columns_list, sink_info, header=header)
            del columns_list
            columns_list = next(chunks, None)
            if columns_list is None:
                break
            header = False

    if return_as_string:
        path_or_buf.seek(0)
        return path_or_buf.read()


def _csv_categorical_values(col, na_rep):
    values = col.astype(col.categories.dtype)
    if (
        na_rep
        and len(col)
        and not PANDAS_GE_31
        and isinstance(values, DatetimeTZColumn)
        and get_option("mode.pandas_compatible")
    ):
        # pandas 3.0 takes categorical codes with the replacement as a
        # timestamp scalar. Validate that scalar without copying the column.
        replacement = pd.array([], dtype=values.dtype).take(
            [-1], allow_fill=True, fill_value=na_rep
        )[0]
        if not pd.isna(replacement):
            values = values.fillna(replacement)
    return values


def _validate_unquoted_datetimes(
    table, index, rows_per_chunk, sep, terminator, na_rep
):
    special = set(sep + str(terminator) + "\r\n")
    # ISO timestamps contain only digits, date/clock punctuation and UTC offsets.
    # Ordinary CSV delimiters never need a second formatting pass.
    timestamp_chars = special.intersection("0123456789- :.+")
    columns = [*(table.index._columns if index else ()), *table._columns]
    positions = [
        i for i, col in enumerate(columns) if isinstance(col, DatetimeColumn)
    ]
    if special.intersection(na_rep) and any(
        columns[i].null_count for i in positions
    ):
        raise csv.Error("need to escape, but no escapechar set")
    if timestamp_chars:
        # Use the same chunk/level precision as the writer. A collision in
        # a later chunk must be detected before the destination is opened.
        for chunk in _csv_column_chunks(table, index, rows_per_chunk, True):
            if any(
                chunk[i].str_contains(char).any()
                for i in positions
                for char in timestamp_chars
            ):
                raise csv.Error("need to escape, but no escapechar set")
            del chunk


def _csv_column_chunks(table, index, rows_per_chunk, format_datetimes):
    columns = [*(table.index._columns if index else ()), *table._columns]
    if not format_datetimes:
        yield columns
        return

    chunk_size = rows_per_chunk if rows_per_chunk > 0 else max(1, len(table))
    starts = range(0, max(1, len(table)), chunk_size)
    level_formats = {}
    if index and isinstance(table.index, MultiIndex):
        for i, col in enumerate(table.index._columns):
            if (
                isinstance(col, DatetimeColumn)
                and not isinstance(col.dtype, pd.ArrowDtype)
                and (PANDAS_GE_31 or not isinstance(col, DatetimeTZColumn))
            ):
                # pandas chooses one format across the used labels of each
                # datetime level. ISO formats sort from date to nanoseconds.
                level_formats[i] = max(
                    _csv_datetime_format(
                        col.slice(start, min(start + chunk_size, len(col)))
                    )
                    for start in starts
                )
    for start in starts:
        chunk = []
        end = min(start + chunk_size, len(table))
        for i, col in enumerate(columns):
            current = (
                col
                if start == 0 and end == len(col)
                else col.slice(start, end)
            )
            if isinstance(current, DatetimeTZColumn):
                current = _csv_timezone_strings(current, level_formats.get(i))
            elif isinstance(current, DatetimeColumn):
                if isinstance(current.dtype, pd.ArrowDtype):
                    current = _csv_scalar_timestamp_strings(current)
                else:
                    current = current.as_string_column(
                        DEFAULT_STRING_DTYPE, format=level_formats.get(i)
                    )
            chunk.append(current)
        yield chunk
        del chunk, current


def _csv_timezone_strings(col, fmt):
    offsets = col._utc_offsets()
    local = col._local_time_from_offsets(offsets)
    if isinstance(col.dtype, pd.ArrowDtype) or not PANDAS_GE_31:
        text = _csv_scalar_timestamp_strings(local)
    else:
        text = local.as_string_column(
            DEFAULT_STRING_DTYPE, format=fmt or _csv_datetime_format(col)
        )
    # Keep offset seconds for historical zones, and include the sign for UTC.
    suffix = offsets.strftime("%H:%M:%S", DEFAULT_STRING_DTYPE)
    suffix = suffix.replace_re(":00$", "").replace_with_backrefs(
        "^([0-9])", r"+\1"
    )
    return text.concatenate([suffix], "", None)


def _csv_datetime_format(col):
    if isinstance(col, DatetimeTZColumn):
        # Zoned timestamps include a clock even at local midnight. UTC and
        # local time have the same fractional precision for IANA offsets.
        return max("%Y-%m-%d %H:%M:%S", col._utc_time._get_string_format())
    return col._get_string_format()


def _csv_scalar_timestamp_strings(col):
    # Arrow timestamps, and zoned timestamps before pandas 3.1, use
    # scalar precision independently of the other values in the chunk.
    base = "%Y-%m-%d %H:%M:%S"
    if col.time_unit == "s":
        return col.as_string_column(DEFAULT_STRING_DTYPE, format=base)
    nanos = col.time_unit == "ns"
    result = col.as_string_column(
        DEFAULT_STRING_DTYPE, format=base + (".%9f" if nanos else ".%6f")
    )
    if nanos:
        result = result.replace_with_backrefs(r"(\.[0-9]{6})000$", r"\1")
    return result.replace_re(r"\.000000$", "")


def _plc_write_csv(
    table: DataFrame,
    columns_list,
    sink_info: plc.io.SinkInfo,
    sep: str = ",",
    na_rep: str = "",
    header: bool = True,
    lineterminator: str = "\n",
    rows_per_chunk: int = 8,
    index: bool = True,
    quoting: int = csv.QUOTE_MINIMAL,
    compression: str | None = None,
    *,
    validate_only: bool = False,
) -> None:
    plc_compression = (
        plc.io.types.CompressionType.ZSTD
        if compression == "zstd"
        else plc.io.types.CompressionType.NONE
    )

    with access_columns(*columns_list, mode="read", scope="internal"):
        columns = [col.plc_column for col in columns_list]
        col_names = []
        if header:
            table_names = (
                na_rep if name is None or pd.isnull(name) else name
                for name in table._column_names
            )
            iter_names = (
                itertools.chain(table.index.names, table_names)
                if index
                else table_names
            )
            all_names = list(iter_names)
            col_names = [
                '""'
                if (name in (None, "") and len(all_names) == 1)
                else (str(name) if name not in (None, "") else "")
                for name in all_names
            ]
            if quoting == csv.QUOTE_NONE:
                raw_header = sep.join(col_names)
                special = {sep, "\r", "\n"}
                if get_option("mode.pandas_compatible"):
                    special.update(lineterminator or "")
                if any(not special.isdisjoint(name) for name in col_names) or (
                    lineterminator
                    and (raw_header + lineterminator).find(lineterminator)
                    != len(raw_header)
                ):
                    raise csv.Error("need to escape, but no escapechar set")
        try:
            # Map csv.QUOTE_* to QuoteStyle
            quote_style = (
                plc.io.types.QuoteStyle.NONE
                if quoting == csv.QUOTE_NONE
                else plc.io.types.QuoteStyle.MINIMAL
            )
            options = (
                plc.io.csv.CsvWriterOptions.builder(
                    sink_info, plc.Table(columns)
                )
                .names(col_names)
                .na_rep(na_rep)
                .include_header(header)
                .rows_per_chunk(rows_per_chunk)
                .line_terminator(str(lineterminator))
                .inter_column_delimiter(str(sep))
                .true_value("True")
                .false_value("False")
                .quoting(quote_style)
                .compression(plc_compression)
                .build()
            )
            if not validate_only:
                plc.io.csv.write_csv(options)
        except OverflowError as err:
            raise OverflowError(
                f"Writing CSV file with chunksize={rows_per_chunk} failed. "
                "Consider providing a smaller chunksize argument."
            ) from err


def _validate_args(
    delimiter: str | None,
    sep: str,
    decimal: str,
    thousands: str | None,
    nrows: int | None,
    skipfooter: int,
    byte_range: list[int] | tuple[int, int] | None,
    skiprows: int,
) -> None:
    # Alias sep -> delimiter.
    actual_delimiter = delimiter if delimiter else sep

    if decimal == actual_delimiter:
        raise ValueError("decimal cannot be the same as delimiter")

    if thousands == actual_delimiter:
        raise ValueError("thousands cannot be the same as delimiter")

    if nrows is not None and skipfooter != 0:
        raise ValueError("cannot use both nrows and skipfooter parameters")

    if byte_range is not None:
        if skipfooter != 0 or skiprows != 0 or nrows is not None:
            raise ValueError(
                "cannot manually limit rows to be read when using the byte range parameter"
            )


def _get_plc_data_type_from_dtype(dtype: DtypeObj) -> plc.DataType:
    # TODO: Remove this work-around Dictionary types
    # in libcudf are fully mapped to categorical columns:
    # https://github.com/NVIDIA/cudf/issues/3960
    if isinstance(dtype, CategoricalDtype):
        # TODO: should we do this generally in dtype_to_pylibcudf_type?
        dtype = dtype.categories.dtype
    return dtype_to_pylibcudf_type(dtype)
