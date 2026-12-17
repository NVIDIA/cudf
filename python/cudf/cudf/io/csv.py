# SPDX-FileCopyrightText: Copyright (c) 2018-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import csv
import itertools
import os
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
from cudf.core.column import access_columns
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
                plc_dtypes[k_str] = _get_plc_data_type_from_dtype(typ)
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
            cast("list", plc_dtypes).append(
                _get_plc_data_type_from_dtype(dtype)
            )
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
                plc_dtypes.append(_get_plc_data_type_from_dtype(col_dtype))  # type: ignore[union-attr]  # (collection branch keeps dtype accumulators as lists)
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

    options = (
        plc.io.csv.CsvReaderOptions.builder(
            plc.io.SourceInfo([filepath_or_buffer])
        )
        .compression(c_compression)
        .mangle_dupe_cols(mangle_dupe_cols)
        .byte_range_offset(byte_range[0])
        .byte_range_size(byte_range[1])
        .nrows(nrows if nrows is not None else -1)
        .skiprows(skiprows)
        .skipfooter(skipfooter)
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

    if usecols is not None:
        if all(isinstance(col, int) for col in usecols):
            options.set_use_cols_indexes(list(usecols))
        else:
            options.set_use_cols_names([str(name) for name in usecols])

    if delimiter is not None:
        options.set_delimiter(delimiter)

    if thousands is not None:
        options.set_thousands(thousands)

    if comment is not None:
        options.set_comment(comment)

    if parse_dates is not None:
        options.set_parse_dates(list(parse_dates))

    if hex_cols is not None:
        options.set_parse_hex(list(hex_cols))

    options.set_dtypes(plc_dtypes)

    if true_values is not None:
        options.set_true_values([str(val) for val in true_values])

    if false_values is not None:
        options.set_false_values([str(val) for val in false_values])

    if na_values is not None:
        options.set_na_values([str(val) for val in na_values])

    table_w_meta = plc.io.csv.read_csv(options)
    df = DataFrame.from_pylibcudf(table_w_meta)

    if get_option("mode.pandas_compatible") and len(df._column_names) == 0:
        raise pd.errors.EmptyDataError("No columns to parse from file")

    # Cast result to categorical if specified in dtype=
    # since categorical is not handled in pylibcudf
    if isinstance(cudf_dtypes, dict):
        to_category = {
            k: v
            for k, v in cudf_dtypes.items()
            if isinstance(v, CategoricalDtype)
        }
        if to_category:
            df = df.astype(to_category)
    elif isinstance(cudf_dtypes, CategoricalDtype):
        df = df.astype(dtype)
    elif isinstance(cudf_dtypes, list):
        for index, col_dtype in enumerate(cudf_dtypes):
            if isinstance(col_dtype, CategoricalDtype):
                col_name = df._column_names[index]
                df._data[col_name] = df._data[col_name].astype(col_dtype)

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

    if chunksize is not None and chunksize <= 0:
        raise ValueError("chunksize must be positive")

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
    # Native CSV uses libcudf's ISO timestamp format. Select the format
    # once for all fields, including categorical data and index levels.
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
        elif (
            format_datetimes
            and quoting == csv.QUOTE_MINIMAL
            and na_rep
            and not {sep, '"', "\r", "\n", *lineterminator}.isdisjoint(na_rep)
        ):
            # libcudf inserts null replacements after quoting string fields.
            writer_na_rep = '"' + na_rep.replace('"', '""') + '"'
        if chunksize is None and format_datetimes:
            # pandas formats each chunk separately, choosing fractional
            # precision from the timestamps in that chunk.
            chunksize = max(1, 100_000 // max(len(df._columns), 1))

    # TODO: Need to typecast categorical columns to the underlying
    # categories dtype to write the actual data to csv. Remove this
    # workaround once following issue is fixed:
    # https://github.com/NVIDIA/cudf/issues/6661
    categorical_index = index and isinstance(df.index, CategoricalIndex)
    categorical_levels = (
        index
        and isinstance(df.index, MultiIndex)
        and any(
            isinstance(col, CategoricalColumn) for col in df.index._columns
        )
    )
    if (
        any(isinstance(dtype, CategoricalDtype) for _, dtype in df._dtypes)
        or categorical_index
        or categorical_levels
    ):
        categorical_values = partial(
            _csv_categorical_values,
            na_rep=na_rep,
            format_datetimes=format_datetimes,
        )
        df = df.copy(deep=False)
        for col_name, col in df._column_labels_and_values:
            if isinstance(col.dtype, CategoricalDtype):
                df._data[col_name] = categorical_values(col)

        if categorical_index:
            df.index = Index._from_column(
                categorical_values(df.index._column),
                name=df.index.name,
            )
        elif categorical_levels:
            df.index = df.index._from_columns_like_self(
                [
                    categorical_values(col, is_level=True)
                    if isinstance(col, CategoricalColumn)
                    else col
                    for col in df.index._columns
                ]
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
        chunked = format_datetimes and 0 < rows_per_chunk < len(df)
        if chunked and not return_as_string:
            # Check caller-owned streams as well as file paths before the
            # first write. A later chunk can overflow its local timestamp.
            _validate_csv_timezone_bounds(df, index, rows_per_chunk)
        local_chunked_file = chunked and isinstance(sink, str)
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
        sink_info: plc.io.SinkInfo | plc.io.csv._ScopedFileSink
        if local_chunked_file:
            sink_info = stack.enter_context(
                closing(plc.io.csv._ScopedFileSink(sink))
            )
        else:
            sink_info = plc.io.SinkInfo([sink])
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


def _csv_categorical_values(col, *, na_rep, format_datetimes, is_level=False):
    values = col.astype(col.categories.dtype)
    if (
        not format_datetimes
        or not len(col)
        or PANDAS_GE_31
        or not isinstance(values, DatetimeColumn)
    ):
        return values

    # pandas 3.0 promotes NumPy-backed datetimes to nanoseconds before
    # applying the replacement. Arrow validates only actual missing codes.
    dtype = values.dtype
    if isinstance(dtype, pd.ArrowDtype):
        if is_level or not col.has_nulls():
            return values
    elif not na_rep:
        return values
    elif isinstance(dtype, np.dtype):
        dtype = np.dtype("datetime64[ns]")
    try:
        replacement = pd.array([], dtype=dtype).take(
            [-1], allow_fill=True, fill_value=na_rep
        )[0]
    except TypeError:
        if not isinstance(dtype, np.dtype):
            raise
        # Literal text makes pandas format naive timestamps as scalars.
        # Leave the codes intact so we can format one chunk at a time.
        return col
    # MultiIndex missing codes use the literal na_rep after formatting.
    if not is_level and col.has_nulls() and not pd.isna(replacement):
        values = values.astype(dtype).fillna(replacement)
    return values


def _validate_csv_timezone_bounds(table, index, rows_per_chunk):
    """Check later chunks before writing to the destination."""
    columns = [*(table.index._columns if index else ()), *table._columns]
    bounds = np.iinfo(np.int64)
    for col in columns:
        if not isinstance(col, DatetimeTZColumn) or not col.valid_count:
            continue
        # A UTC offset is less than a day. Only timestamps near the storage
        # limits can overflow, so ordinary dates need just one reduction.
        day = int(np.timedelta64(1, "D") / np.timedelta64(1, col.time_unit))
        lo, hi = col._utc_time.astype(np.dtype("int64")).minmax()
        if lo > bounds.min + day and hi < bounds.max - day:
            continue
        for start in range(rows_per_chunk, len(col), rows_per_chunk):
            chunk = col.slice(start, min(start + rows_per_chunk, len(col)))
            chunk._local_time_from_offsets(chunk._utc_offsets())


def _validate_unquoted_datetimes(
    table, index, rows_per_chunk, sep, terminator, na_rep
):
    special = set(sep + str(terminator) + "\r\n")
    # ISO timestamps contain only digits, date/clock punctuation and UTC offsets.
    # Ordinary CSV delimiters never need a second formatting pass.
    timestamp_chars = special.intersection("0123456789- :.+")
    columns = [*(table.index._columns if index else ()), *table._columns]
    positions = [
        i
        for i, col in enumerate(columns)
        if isinstance(col, (DatetimeColumn, CategoricalColumn))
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
            if isinstance(current, CategoricalColumn):
                # Only naive datetime categories with a literal replacement
                # are still encoded here.
                current = _csv_scalar_timestamp_strings(
                    current.astype(current.categories.dtype)
                )
            elif isinstance(current, DatetimeTZColumn):
                current = _csv_timezone_strings(current, level_formats.get(i))
            elif isinstance(current, DatetimeColumn):
                if isinstance(current.dtype, pd.ArrowDtype):
                    current = _csv_scalar_timestamp_strings(current)
                else:
                    current = _csv_timestamp_strings(
                        current, level_formats.get(i)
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
        text = _csv_timestamp_strings(local, fmt or _csv_datetime_format(col))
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


def _csv_timestamp_strings(col, fmt, *, scalar=False):
    unit = col.time_unit
    if unit != "ns" and col.valid_count:
        ticks = col.astype(np.dtype("int64"))
        lo, hi = ticks.minmax()
        first = np.datetime64("1000", unit).astype("int64")
        stop = np.datetime64("10000", unit).astype("int64")
        if lo < first or hi >= stop:
            # %Y is four digits and libcudf extracts years into int16.
            # Shift into 1970-2369 using the Gregorian 400-year cycle.
            cycle = np.timedelta64(146_097, "D") // np.timedelta64(1, unit)
            shifted = (ticks % cycle).astype(np.dtype(f"M8[{unit}]"))
            years = (ticks // cycle) * 400 + shifted.year
            prefix = years.as_string_column(DEFAULT_STRING_DTYPE)
            # pandas 3.0 only pads years for scalar timestamps.
            if PANDAS_GE_31 or scalar:
                prefix = prefix.zfill(4)
            suffix = shifted.as_string_column(
                DEFAULT_STRING_DTYPE,
                format=(fmt or shifted._get_string_format()).removeprefix(
                    "%Y"
                ),
            )
            return prefix.concatenate([suffix], "", None)
    return col.as_string_column(DEFAULT_STRING_DTYPE, format=fmt)


def _csv_scalar_timestamp_strings(col):
    # Arrow timestamps, and zoned timestamps before pandas 3.1, use
    # scalar precision independently of the other values in the chunk.
    base = "%Y-%m-%d %H:%M:%S"
    if col.time_unit == "s":
        return _csv_timestamp_strings(col, base, scalar=True)
    nanos = col.time_unit == "ns"
    result = _csv_timestamp_strings(
        col, base + (".%9f" if nanos else ".%6f"), scalar=True
    )
    if nanos:
        result = result.replace_with_backrefs(r"(\.[0-9]{6})000$", r"\1")
    return result.replace_re(r"\.000000$", "")


def _plc_write_csv(
    table: DataFrame,
    columns_list,
    sink_info: plc.io.SinkInfo | plc.io.csv._ScopedFileSink,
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
                # libcudf rounds up to a multiple of eight in int32.
                # Keep the Python formatting chunks independent of that limit.
                .rows_per_chunk(
                    min(rows_per_chunk, np.iinfo(np.int32).max - 7)
                )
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
