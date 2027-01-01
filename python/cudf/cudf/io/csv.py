# SPDX-FileCopyrightText: Copyright (c) 2018-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import csv
import itertools
import os
from collections.abc import Collection, Mapping
from io import BytesIO, StringIO, TextIOBase
from typing import TYPE_CHECKING, cast

import numpy as np
import pandas as pd

import pylibcudf as plc

from cudf.api.types import is_scalar
from cudf.core._compat import PANDAS_GE_31
from cudf.core.column import StringColumn, access_columns
from cudf.core.dataframe import DataFrame
from cudf.core.dtypes import (
    CategoricalDtype,
    ListDtype,
    StructDtype,
    _BaseDtype,
    dtype as cudf_dtype,
)
from cudf.core.index import CategoricalIndex
from cudf.core.tools.numeric import _convert_str_col
from cudf.options import get_option
from cudf.utils import ioutils
from cudf.utils.dtypes import (
    _maybe_convert_to_default_type,
    dtype_to_pylibcudf_type,
)
from cudf.utils.performance_tracking import _performance_tracking

if TYPE_CHECKING:
    from cudf._typing import DtypeObj
    from cudf.core.column import ColumnBase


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


def _infer_csv_categories(
    tokens: StringColumn,
    *,
    numeric: bool,
    float_only: bool,
    true_values: list[str],
    false_values: list[str],
) -> ColumnBase:
    """Infer a single type for the distinct, non-null CSV strings."""
    if numeric:
        stripped = tokens.strip(plc.strings.side_type.SideType.BOTH)
        try:
            numbers = _convert_str_col(stripped, errors="raise")
        except OverflowError:
            if float_only:
                return stripped.astype(np.dtype("float64"))
            # No common 64-bit integer dtype can represent these labels.
            # Keep the original strings instead of rounding through float.
            return tokens
        except ValueError:
            pass
        else:
            # The GPU float parser accepts partial numbers like "1e" and
            # converts empty strings to NaN. Preserve all original labels
            # unless every token represents a complete number.
            if numbers.dtype.kind != "f":
                if float_only:
                    return numbers.astype(np.dtype("float64"))
                return numbers
            if (
                stripped.to_lower()
                .matches_re(
                    r"[+-]?(([0-9]+[.]?[0-9]*|[.][0-9]+)(e[+-]?[0-9]+)?|inf(inity)?)$",
                    flags=0,
                )
                .all()
            ):
                return numbers

    # Only the built-in boolean spellings are case-insensitive. An exact
    # user-supplied token takes precedence over case folding.
    lower = tokens.to_lower()
    yes = lower == "true"
    no = lower == "false"
    if true_values or false_values:
        true_tokens = ["True", "TRUE", "true", *true_values]
        false_tokens = ["False", "FALSE", "false", *false_values]
        exact = tokens.isin(true_tokens + false_tokens)
        folded = tokens.where(exact | ~(yes | no), lower, inplace=False)
        yes = folded.isin(true_tokens)
        no = folded.isin(false_tokens)
    return yes if (yes | no).all() else tokens


@_performance_tracking
def _set_index_from_list(
    df: DataFrame,
    index_col: list | tuple,
    *,
    names_given: bool,
    header: object,
    prefix: str | None = None,
) -> DataFrame:
    """Set ``df``'s index from a list of column positions and/or labels.

    Integers are positions into the parsed columns (negative values count from
    the end, as in pandas), anything else is taken as a column label. Index
    level names follow pandas: the header label (``None`` for an unnamed
    leading column) or, when there is no header and no ``names``, the column
    number.
    """
    if len(index_col) == 0:
        return df
    labels = []
    index_names = []
    for col in index_col:
        if isinstance(col, (int, np.integer)):
            label = df._data.get_labels_by_index(int(col))[0]
            if header is None and not names_given:
                # No header row: pandas names the level with the column
                # number, which libcudf appends to ``prefix`` to build the
                # column label.
                number = str(label).removeprefix(prefix or "")
                name = (
                    int(number)
                    if number.isascii() and number.isdigit()
                    else label
                )
            elif (
                isinstance(label, str)
                and not names_given
                and label.startswith("Unnamed:")
            ):
                name = None
            else:
                name = label
        else:
            label = name = col
        labels.append(label)
        index_names.append(name)
    if len(set(labels)) != len(labels):
        raise ValueError(f"Duplicate columns in index_col: {index_col}")
    df = df.set_index(labels)
    df.index.names = index_names
    return df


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
    *,
    _infer_category_labels: bool = True,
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

    # libcudf broadcasts a one-element dtype list to all source columns.
    if isinstance(cudf_dtypes, list) and len(cudf_dtypes) == 1:
        cudf_dtypes = cudf_dtypes[0]

    project_names = None
    if usecols is not None:
        usecols = list(usecols)
        if all(isinstance(col, int) for col in usecols):
            options.set_use_cols_indexes(usecols)
        elif (
            not names
            and isinstance(cudf_dtypes, list)
            and any(isinstance(t, CategoricalDtype) for t in cudf_dtypes)
        ):
            # A name projection loses the positions needed to match a dtype
            # list. Without explicit names, project after the single read.
            project_names = {str(name) for name in usecols}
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
        true_values = [str(val) for val in true_values]
        options.set_true_values(true_values)

    if false_values is not None:
        false_values = [str(val) for val in false_values]
        options.set_false_values(false_values)

    if na_values is not None:
        options.set_na_values([str(val) for val in na_values])

    table_w_meta = plc.io.csv.read_csv(options)
    df = DataFrame.from_pylibcudf(table_w_meta)

    if get_option("mode.pandas_compatible") and len(df._column_names) == 0:
        raise pd.errors.EmptyDataError("No columns to parse from file")

    # Match positional dtypes to the source columns, in file order.
    if isinstance(cudf_dtypes, list) and any(
        isinstance(t, CategoricalDtype) for t in cudf_dtypes
    ):
        labels = df._column_names
        if usecols and all(isinstance(col, int) for col in usecols):
            cudf_dtypes = [cudf_dtypes[i] for i in sorted(set(usecols))]
        elif names:
            labels = [str(name) for name in names]
        cudf_dtypes = dict(zip(labels, cudf_dtypes, strict=False))
    elif isinstance(cudf_dtypes, CategoricalDtype):
        cudf_dtypes = dict.fromkeys(df._column_names, cudf_dtypes)

    if project_names is not None:
        if not project_names.issubset(df._column_names):
            raise ValueError("Nonexistent column selected")
        df = df[[name for name in df._column_names if name in project_names]]

    # libcudf reads inferred categoricals as strings. Convert only the
    # dictionary, so a failed conversion never needs a second CSV read.
    column_types = cudf_dtypes if isinstance(cudf_dtypes, dict) else {}
    for name, cat_dtype in column_types.items():
        if not isinstance(cat_dtype, CategoricalDtype) or name not in df._data:
            continue
        col = df._data[name]
        # Native reads must keep distinct labels such as "001" and "1".
        if (
            not PANDAS_GE_31
            or not _infer_category_labels
            or not get_option("mode.pandas_compatible")
            or cat_dtype._categories is not None
        ):
            df._data[name] = col.astype(cat_dtype)
        elif not isinstance(col, StringColumn):
            # A suppressed duplicate header can leave a different, already
            # typed column in this position.
            continue
        elif col.is_all_null:
            df._data[name] = col.astype(
                CategoricalDtype(
                    pd.Index([], dtype=object), ordered=cat_dtype.ordered
                )
            )
        else:
            tokens = col.unique().dropna()
            converted = _infer_csv_categories(
                tokens,
                numeric=decimal == "." and thousands is None,
                float_only=quoting == csv.QUOTE_NONNUMERIC,
                true_values=true_values or [],
                false_values=false_values or [],
            )
            # Sort after conversion and merge equivalent labels such as
            # "1" and "1.0".
            values = converted.as_categorical_column(cat_dtype)
            codes = col._label_encoding(tokens)
            # Null codes (-1) wrap to the last token before we restore the mask.
            df._data[name] = values.take(codes, check_bounds=False).set_mask(
                col.mask, col.null_count
            )

    if names is not None and len(names) and isinstance(names[0], int):
        df.columns = [int(x) for x in df._data]
    elif (
        names is None and header == -1 and get_option("mode.pandas_compatible")
    ):
        df.columns = [int(x) for x in df._column_names]

    # Set index if the index_col parameter is passed
    if index_col is not None and index_col is not False:
        if isinstance(index_col, (list, tuple)):
            df = _set_index_from_list(
                df,
                index_col,
                names_given=names is not None,
                header=orig_header,
                prefix=prefix,
            )
        elif isinstance(index_col, int):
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
    elif len(sep) > 1:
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
                df._data[col_name] = col.astype(col.dtype.categories.dtype)

        if isinstance(df.index, CategoricalIndex):
            df.index = df.index.astype(df.index.categories.dtype)

    rows_per_chunk = chunksize if chunksize else len(df)

    if ioutils.is_fsspec_open_file(path_or_buf):
        with path_or_buf as file_obj:
            file_obj = ioutils.get_IOBase_writer(file_obj)
            _plc_write_csv(
                df,
                path_or_buf=file_obj,
                sep=sep,
                na_rep=na_rep,
                header=header,
                lineterminator=lineterminator,
                rows_per_chunk=rows_per_chunk,
                index=index,
                quoting=quoting,
                compression=compression,
            )
    else:
        _plc_write_csv(
            df,
            path_or_buf=path_or_buf,
            sep=sep,
            na_rep=na_rep,
            header=header,
            lineterminator=lineterminator,
            rows_per_chunk=rows_per_chunk,
            index=index,
            quoting=quoting,
            compression=compression,
        )

    if return_as_string:
        path_or_buf.seek(0)
        return path_or_buf.read()


def _plc_write_csv(
    table: DataFrame,
    path_or_buf=None,
    sep: str = ",",
    na_rep: str = "",
    header: bool = True,
    lineterminator: str = "\n",
    rows_per_chunk: int = 8,
    index: bool = True,
    quoting: int = csv.QUOTE_MINIMAL,
    compression: str | None = None,
) -> None:
    iter_columns = (
        itertools.chain(table.index._columns, table._columns)
        if index
        else table._columns
    )
    # Materialize iterator to avoid consuming it during access context setup
    columns_list = list(iter_columns)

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
            plc.io.csv.write_csv(
                (
                    plc.io.csv.CsvWriterOptions.builder(
                        plc.io.SinkInfo([path_or_buf]), plc.Table(columns)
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
            )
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
