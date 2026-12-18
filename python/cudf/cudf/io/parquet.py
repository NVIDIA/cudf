# SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import datetime
import io
import itertools
import json
import math
import operator
import shutil
import tempfile
import warnings
from collections import defaultdict
from collections.abc import Hashable, Sequence
from contextlib import ExitStack
from functools import partial, reduce
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

import numpy as np
import pandas as pd

import pylibcudf as plc
from pylibcudf import expressions as plc_expr

from cudf.api.types import is_dtype_equal, is_list_like
from cudf.core._compat import PYARROW_GE_26
from cudf.core.column import (
    ColumnBase,
    access_columns,
    as_column,
    column_empty,
)
from cudf.core.dataframe import DataFrame
from cudf.core.dtype.validators import is_dtype_obj_numeric
from cudf.core.dtypes import (
    CategoricalDtype,
    DecimalDtype,
    ListDtype,
    StructDtype,
)
from cudf.core.index import Index, RangeIndex
from cudf.core.multiindex import MultiIndex
from cudf.core.reshape import concat
from cudf.options import get_option
from cudf.utils import ioutils
from cudf.utils.dtypes import cudf_dtype_from_pa_type, find_common_type
from cudf.utils.performance_tracking import _performance_tracking

if TYPE_CHECKING:
    from collections.abc import Callable, Hashable, Sequence
    from typing import Self

    from cudf._typing import DtypeObj
    from cudf.core.series import Series


BYTE_SIZES = {
    "kb": 1000,
    "mb": 1000000,
    "gb": 1000000000,
    "tb": 1000000000000,
    "pb": 1000000000000000,
    "kib": 1024,
    "mib": 1048576,
    "gib": 1073741824,
    "tib": 1099511627776,
    "pib": 1125899906842624,
    "b": 1,
    "": 1,
    "k": 1000,
    "m": 1000000,
    "g": 1000000000,
    "t": 1000000000000,
    "p": 1000000000000000,
    "ki": 1024,
    "mi": 1048576,
    "gi": 1073741824,
    "ti": 1099511627776,
    "pi": 1125899906842624,
}


def _plc_write_parquet(
    table,
    filepaths_or_buffers,
    index: bool | None = None,
    compression: Literal["snappy", "ZSTD", "LZ4", "GZIP", None] = "snappy",
    statistics: Literal["ROWGROUP", "PAGE", "COLUMN", "NONE"] = "ROWGROUP",
    metadata_file_path: str | None = None,
    int96_timestamps: bool = False,
    row_group_size_bytes: int | None = None,
    row_group_size_rows: int | None = None,
    max_page_size_bytes: int | None = None,
    max_page_size_rows: int | None = None,
    max_dictionary_size: int | None = None,
    partitions_info=None,
    force_nullable_schema: bool = False,
    header_version: Literal["1.0", "2.0"] = "1.0",
    use_dictionary: bool = True,
    skip_compression: set[Hashable] | None = None,
    column_encoding: dict[
        Hashable,
        Literal[
            "PLAIN",
            "DICTIONARY",
            "DELTA_BINARY_PACKED",
            "DELTA_LENGTH_BYTE_ARRAY",
            "DELTA_BYTE_ARRAY",
            "BYTE_STREAM_SPLIT",
            "USE_DEFAULT",
        ],
    ]
    | None = None,
    column_type_length: dict | None = None,
    output_as_binary: set[Hashable] | None = None,
    file_columns: set[Hashable] | None = None,
    write_arrow_schema: bool = False,
    page_level_compression: bool = False,
) -> np.ndarray | None:
    """
    Cython function to call into libcudf API, see `write_parquet`.

    See Also
    --------
    cudf.io.parquet.write_parquet
    """
    if index is True or (
        index is None and not isinstance(table.index, RangeIndex)
    ):
        iter_columns = itertools.chain(table.index._columns, table._columns)
    else:
        iter_columns = table._columns

    with access_columns(*iter_columns, mode="read", scope="internal"):
        if index is True or (
            index is None and not isinstance(table.index, RangeIndex)
        ):
            columns = itertools.chain(table.index._columns, table._columns)
            plc_table = plc.Table([col.plc_column for col in columns])
            tbl_meta = plc.io.types.TableInputMetadata(plc_table)
            for level, idx_name in enumerate(table.index.names):
                idx_name_str = ioutils._index_level_name(
                    idx_name, level, table._column_names
                )
                if not isinstance(idx_name_str, str):
                    raise ValueError(
                        f"Index name must be a string, got {type(idx_name_str)}"
                    )
                tbl_meta.column_metadata[level].set_name(idx_name_str)
            num_index_cols_meta = table.index.nlevels
        else:
            plc_table = plc.Table([col.plc_column for col in table._columns])
            tbl_meta = plc.io.types.TableInputMetadata(plc_table)
            num_index_cols_meta = 0

        if get_option("mode.pandas_compatible"):
            # Non-string column labels are written as `str(label)`, so match
            # the column selectors against the same names
            if skip_compression is not None:
                skip_compression = {str(k) for k in skip_compression}
            if output_as_binary is not None:
                output_as_binary = {str(k) for k in output_as_binary}
            if file_columns is not None:
                file_columns = {str(k) for k in file_columns}
            if column_encoding is not None:
                column_encoding = {
                    str(k): v for k, v in column_encoding.items()
                }
            if column_type_length is not None:
                column_type_length = {
                    str(k): v for k, v in column_type_length.items()
                }

        for i, name in enumerate(table._column_names, num_index_cols_meta):
            if not isinstance(name, str):
                if get_option("mode.pandas_compatible"):
                    tbl_meta.column_metadata[i].set_name(str(name))
                else:
                    raise ValueError(
                        "Writing a Parquet file requires string column names"
                    )
            else:
                tbl_meta.column_metadata[i].set_name(name)

            _set_col_metadata(
                table[name]._column.dtype,
                tbl_meta.column_metadata[i],
                force_nullable_schema,
                None,
                skip_compression,
                column_encoding,
                column_type_length,
                output_as_binary,
                file_columns,
            )
        if partitions_info is not None:
            user_data = [
                {
                    "pandas": ioutils.generate_pandas_metadata(
                        table.iloc[start_row : start_row + num_row].copy(
                            deep=False
                        ),
                        index,
                    )
                }
                for start_row, num_row in partitions_info
            ]
        else:
            user_data = [
                {"pandas": ioutils.generate_pandas_metadata(table, index)}
            ]

        if header_version not in ("1.0", "2.0"):
            raise ValueError(
                f"Invalid parquet header version: {header_version}. "
                "Valid values are '1.0' and '2.0'"
            )

        dict_policy = (
            plc.io.types.DictionaryPolicy.ADAPTIVE
            if use_dictionary
            else plc.io.types.DictionaryPolicy.NEVER
        )

        comp_type = _get_comp_type(compression)
        stat_freq = _get_stat_freq(statistics)
        options = (
            plc.io.parquet.ParquetWriterOptions.builder(
                plc.io.SinkInfo(filepaths_or_buffers), plc_table
            )
            .metadata(tbl_meta)
            .key_value_metadata(user_data)
            .compression(comp_type)
            .stats_level(stat_freq)
            .int96_timestamps(int96_timestamps)
            .write_v2_headers(header_version == "2.0")
            .page_level_compression(page_level_compression)
            .dictionary_policy(dict_policy)
            .utc_timestamps(False)
            .write_arrow_schema(write_arrow_schema)
            .build()
        )
        if partitions_info is not None:
            options.set_partitions(
                [
                    plc.io.types.PartitionInfo(part[0], part[1])
                    for part in partitions_info
                ]
            )
        if metadata_file_path is not None:
            if is_list_like(metadata_file_path):
                options.set_column_chunks_file_paths(metadata_file_path)
            else:
                options.set_column_chunks_file_paths([metadata_file_path])
        if row_group_size_bytes is not None:
            options.set_row_group_size_bytes(row_group_size_bytes)
        if row_group_size_rows is not None:
            options.set_row_group_size_rows(row_group_size_rows)
        if max_page_size_bytes is not None:
            options.set_max_page_size_bytes(max_page_size_bytes)
        if max_page_size_rows is not None:
            options.set_max_page_size_rows(max_page_size_rows)
        if max_dictionary_size is not None:
            options.set_max_dictionary_size(max_dictionary_size)
        blob = plc.io.parquet.write_parquet(options)
        if metadata_file_path is not None:
            return np.asarray(blob.obj)
        else:
            return None


@_performance_tracking
def _write_parquet(
    df,
    paths,
    compression: Literal["snappy", "ZSTD", "LZ4", "GZIP", None] = "snappy",
    index: bool | None = None,
    statistics: Literal["ROWGROUP", "PAGE", "COLUMN", "NONE"] = "ROWGROUP",
    metadata_file_path: str | None = None,
    int96_timestamps: bool = False,
    row_group_size_bytes: int | None = None,
    row_group_size_rows: int | None = None,
    max_page_size_bytes: int | None = None,
    max_page_size_rows: int | None = None,
    max_dictionary_size: int | None = None,
    partitions_info=None,
    storage_options=None,
    force_nullable_schema: bool = False,
    header_version: Literal["1.0", "2.0"] = "1.0",
    use_dictionary: bool = True,
    skip_compression: set[Hashable] | None = None,
    column_encoding: dict[
        Hashable,
        Literal[
            "PLAIN",
            "DICTIONARY",
            "DELTA_BINARY_PACKED",
            "DELTA_LENGTH_BYTE_ARRAY",
            "DELTA_BYTE_ARRAY",
            "BYTE_STREAM_SPLIT",
            "USE_DEFAULT",
        ],
    ]
    | None = None,
    column_type_length: dict | None = None,
    output_as_binary: set[Hashable] | None = None,
    file_columns: set[Hashable] | None = None,
    write_arrow_schema: bool = True,
    page_level_compression: bool = False,
    filesystem=None,
) -> np.ndarray | None:
    if is_list_like(paths) and len(paths) > 1:
        if partitions_info is None:
            raise ValueError("partition info is required for multiple paths")
        elif not is_list_like(partitions_info):
            raise ValueError(
                "partition info must be list-like for multiple paths"
            )
        elif not len(paths) == len(partitions_info):
            raise ValueError("partitions_info and paths must be of same size")
    if is_list_like(partitions_info) and len(partitions_info) > 1:
        if not is_list_like(paths):
            raise ValueError(
                "paths must be list-like when partitions_info provided"
            )

    paths_or_bufs = [
        ioutils.get_writer_filepath_or_buffer(
            path_or_data=path,
            mode="wb",
            storage_options=storage_options,
            filesystem=filesystem,
        )
        for path in paths
    ]
    common_args = {
        "index": index,
        "compression": compression,
        "statistics": statistics,
        "metadata_file_path": metadata_file_path,
        "int96_timestamps": int96_timestamps,
        "row_group_size_bytes": row_group_size_bytes,
        "row_group_size_rows": row_group_size_rows,
        "max_page_size_bytes": max_page_size_bytes,
        "max_page_size_rows": max_page_size_rows,
        "max_dictionary_size": max_dictionary_size,
        "partitions_info": partitions_info,
        "force_nullable_schema": force_nullable_schema,
        "header_version": header_version,
        "use_dictionary": use_dictionary,
        "skip_compression": skip_compression,
        "column_encoding": column_encoding,
        "column_type_length": column_type_length,
        "output_as_binary": output_as_binary,
        "file_columns": file_columns,
        "write_arrow_schema": write_arrow_schema,
        "page_level_compression": page_level_compression,
    }
    if all(ioutils.is_fsspec_open_file(buf) for buf in paths_or_bufs):
        # Stream single files, and files in an active filesystem transaction,
        # which must be opened through the filesystem to join it
        if len(paths_or_bufs) == 1 or any(
            getattr(file.fs, "_intrans", False) for file in paths_or_bufs
        ):
            with ExitStack() as stack:
                file_objs = [
                    ioutils.get_IOBase_writer(stack.enter_context(file))
                    for file in paths_or_bufs
                ]
                write_parquet_res = _plc_write_parquet(
                    df, filepaths_or_buffers=file_objs, **common_args
                )
        else:
            # Closing fsspec files one by one issues a blocking upload per
            # file; buffer partitions in host memory and upload them together.
            host_bufs = [io.BytesIO() for _ in paths_or_bufs]
            write_parquet_res = _plc_write_parquet(
                df, filepaths_or_buffers=host_bufs, **common_args
            )
            files_by_fs: dict[Any, dict[str, bytes]] = defaultdict(dict)
            for file, buf in zip(paths_or_bufs, host_bufs, strict=True):
                files_by_fs[file.fs][file.path] = buf.getvalue()
                buf.close()
            for fs, files in files_by_fs.items():
                fs.pipe(files)
    else:
        write_parquet_res = _plc_write_parquet(
            df, filepaths_or_buffers=paths_or_bufs, **common_args
        )

    return write_parquet_res


# Logic chosen to match: https://arrow.apache.org/
# docs/_modules/pyarrow/parquet.html#write_to_dataset
@_performance_tracking
def write_to_dataset(
    df,
    root_path,
    compression: Literal["snappy", "ZSTD", "LZ4", "GZIP", None] = "snappy",
    filename=None,
    partition_cols=None,
    fs=None,
    preserve_index: bool = False,
    return_metadata: bool = False,
    statistics: Literal["ROWGROUP", "PAGE", "COLUMN", "NONE"] = "ROWGROUP",
    int96_timestamps: bool = False,
    row_group_size_bytes: int | None = None,
    row_group_size_rows: int | None = None,
    max_page_size_bytes: int | None = None,
    max_page_size_rows: int | None = None,
    storage_options=None,
    force_nullable_schema: bool = False,
    header_version: Literal["1.0", "2.0"] = "1.0",
    use_dictionary: bool = True,
    skip_compression: set[Hashable] | None = None,
    column_encoding: dict[
        Hashable,
        Literal[
            "PLAIN",
            "DICTIONARY",
            "DELTA_BINARY_PACKED",
            "DELTA_LENGTH_BYTE_ARRAY",
            "DELTA_BYTE_ARRAY",
            "BYTE_STREAM_SPLIT",
            "USE_DEFAULT",
        ],
    ]
    | None = None,
    column_type_length: dict | None = None,
    output_as_binary: set[Hashable] | None = None,
    store_schema=False,
    page_level_compression: bool = False,
    filesystem=None,
    file_columns: set[Hashable] | None = None,
):
    """Wraps `to_parquet` to write partitioned Parquet datasets.
    For each combination of partition group and value,
    subdirectories are created as follows:

    .. code-block:: bash

        root_dir/
            group=value1
                <filename>.parquet
            ...
            group=valueN
                <filename>.parquet

    Parameters
    ----------
    df : cudf.DataFrame
    root_path : string,
        The root directory of the dataset
    compression : {'snappy', 'ZSTD', 'LZ4', 'GZIP', None}, default 'snappy'
        Name of the compression to use. Use ``None`` for no compression.
    filename : string, default None
        The file name to use (within each partition directory). If None,
        a random uuid4 hex string will be used for each file name.
    partition_cols : list,
        Column names by which to partition the dataset.
        Columns are partitioned in the order they are given.
    fs : FileSystem, default None
        If nothing passed, paths assumed to be found in the local on-disk
        filesystem
    preserve_index : bool, default False
        Preserve index values in each parquet file.
    return_metadata : bool, default False
        Return parquet metadata for written data. Returned metadata will
        include the file-path metadata (relative to `root_path`).
    int96_timestamps : bool, default False
        If ``True``, write timestamps in int96 format. This will convert
        timestamps from timestamp[ns], timestamp[ms], timestamp[s], and
        timestamp[us] to the int96 format, which is the number of Julian
        days and the number of nanoseconds since midnight of 1970-01-01.
        If ``False``, timestamps will not be altered.
    row_group_size_bytes: integer or None, default None
        Maximum size of each stripe of the output.
        If None, no limit on row group stripe size will be used.
    row_group_size_rows: integer or None, default None
        Maximum number of rows of each stripe of the output.
        If None, 1000000 will be used.
    max_page_size_bytes: integer or None, default None
        Maximum uncompressed size of each page of the output.
        If None, 524288 (512KB) will be used.
    max_page_size_rows: integer or None, default None
        Maximum number of rows of each page of the output.
        If None, 20000 will be used.
    storage_options : dict, optional, default None
        Extra options that make sense for a particular storage connection,
        e.g. host, port, username, password, etc. For HTTP(S) URLs the
        key-value pairs are forwarded to ``urllib.request.Request`` as
        header options. For other URLs (e.g. starting with "s3://", and
        "gcs://") the key-value pairs are forwarded to ``fsspec.open``.
        Please see ``fsspec`` and ``urllib`` for more details.
    force_nullable_schema : bool, default False.
        If True, writes all columns as `null` in schema.
        If False, columns are written as `null` if they contain null values,
        otherwise as `not null`.
    header_version : {{'1.0', '2.0'}}, default "1.0"
        Controls whether to use version 1.0 or version 2.0 page headers when
        encoding. Version 1.0 is more portable, but version 2.0 enables the
        use of newer encoding schemes.
    force_nullable_schema : bool, default False.
        If True, writes all columns as `null` in schema.
        If False, columns are written as `null` if they contain null values,
        otherwise as `not null`.
    skip_compression : set, optional, default None
        If a column name is present in the set, that column will not be compressed,
        regardless of the ``compression`` setting.
    column_encoding : dict, optional, default None
        Sets the page encoding to use on a per-column basis. The key is a column
        name, and the value is one of: 'PLAIN', 'DICTIONARY', 'DELTA_BINARY_PACKED',
        'DELTA_LENGTH_BYTE_ARRAY', 'DELTA_BYTE_ARRAY', 'BYTE_STREAM_SPLIT', or
        'USE_DEFAULT'.
    column_type_length : dict, optional, default None
        Specifies the width in bytes of ``FIXED_LEN_BYTE_ARRAY`` column elements.
        The key is a column name and the value is an integer. The named column
        will be output as unannotated binary (i.e. the column will behave as if
        ``output_as_binary`` was set).
    output_as_binary : set, optional, default None
        If a column name is present in the set, that column will be output as
        unannotated binary, rather than the default 'UTF-8'.
    store_schema : bool, default False
        If ``True``, enable computing and writing arrow schema to Parquet
        file footer's key-value metadata section for faithful round-tripping.
    page_level_compression : bool, default False
        If ``True``, when writing version 2.0 pages (``header_version="2.0"``),
        allow each page to independently decide whether to compress based on
        compression ratio. Pages that do not benefit from compression will
        be written uncompressed.
    file_columns : set, optional, default None
        If a struct column name is present in the set, that column will be
        output with the Parquet ``FILE`` logical type.
    """

    if filesystem is not None:
        ioutils._validate_filesystem(filesystem, storage_options)
        fs = fs if fs is not None else filesystem
    fs = ioutils._ensure_filesystem(fs, root_path, storage_options)
    fs.mkdirs(root_path, exist_ok=True)

    if partition_cols is not None and len(partition_cols) > 0:
        (
            full_paths,
            metadata_file_paths,
            grouped_df,
            part_offsets,
            _,
        ) = _get_partitioned(
            df=df,
            root_path=root_path,
            partition_cols=partition_cols,
            filename=filename,
            fs=fs,
            preserve_index=preserve_index,
            storage_options=storage_options,
        )
        metadata_file_path = metadata_file_paths if return_metadata else None
        metadata = to_parquet(
            df=grouped_df,
            path=full_paths,
            compression=compression,
            # Grouping resets an unpreserved index. Its offsets depend on
            # group order and are not labels to store in each partition.
            index=bool(preserve_index),
            partition_offsets=part_offsets,
            storage_options=storage_options,
            filesystem=filesystem,
            metadata_file_path=metadata_file_path,
            statistics=statistics,
            int96_timestamps=int96_timestamps,
            row_group_size_bytes=row_group_size_bytes,
            row_group_size_rows=row_group_size_rows,
            max_page_size_bytes=max_page_size_bytes,
            max_page_size_rows=max_page_size_rows,
            force_nullable_schema=force_nullable_schema,
            header_version=header_version,
            use_dictionary=use_dictionary,
            skip_compression=skip_compression,
            column_encoding=column_encoding,
            column_type_length=column_type_length,
            output_as_binary=output_as_binary,
            file_columns=file_columns,
            store_schema=store_schema,
            page_level_compression=page_level_compression,
        )

    else:
        filename = filename or _generate_filename()
        full_path = fs.sep.join([root_path, filename])

        metadata_file_path = filename if return_metadata else None

        metadata = df.to_parquet(
            path=full_path,
            compression=compression,
            index=preserve_index,
            storage_options=storage_options,
            filesystem=filesystem,
            metadata_file_path=metadata_file_path,
            statistics=statistics,
            int96_timestamps=int96_timestamps,
            row_group_size_bytes=row_group_size_bytes,
            row_group_size_rows=row_group_size_rows,
            max_page_size_bytes=max_page_size_bytes,
            max_page_size_rows=max_page_size_rows,
            force_nullable_schema=force_nullable_schema,
            header_version=header_version,
            use_dictionary=use_dictionary,
            skip_compression=skip_compression,
            column_encoding=column_encoding,
            column_type_length=column_type_length,
            output_as_binary=output_as_binary,
            file_columns=file_columns,
            store_schema=store_schema,
            page_level_compression=page_level_compression,
        )

    return metadata


_BIN_OPS = {
    "==": plc_expr.ASTOperator.EQUAL,
    "!=": plc_expr.ASTOperator.NOT_EQUAL,
    "<": plc_expr.ASTOperator.LESS,
    "<=": plc_expr.ASTOperator.LESS_EQUAL,
    ">": plc_expr.ASTOperator.GREATER,
    ">=": plc_expr.ASTOperator.GREATER_EQUAL,
}


def _raise_for_unsupported_scalar_types(val: Any):
    if (
        isinstance(val, (int, float))
        or isinstance(val, (datetime.date, datetime.timedelta))
        or isinstance(val, str)
    ):
        return val
    raise NotImplementedError(
        "Only numeric, string, or timestamp/duration scalars are accepted"
    )


def make_literal(v: Any) -> plc_expr.Literal:
    return plc_expr.Literal(
        plc.Scalar.from_py(_raise_for_unsupported_scalar_types(v))
    )


def make_expr(col: str, op: str, val: Any) -> plc_expr.Expression:
    col_ref = plc_expr.ColumnNameReference(col)

    match op:
        case op if op in _BIN_OPS:
            return plc_expr.Operation(
                _BIN_OPS[op],
                col_ref,
                make_literal(val),
            )

        case "in":
            equal_ops = [
                plc_expr.Operation(
                    plc_expr.ASTOperator.EQUAL, col_ref, make_literal(v)
                )
                for v in val
            ]
            return reduce(
                partial(plc_expr.Operation, plc_expr.ASTOperator.LOGICAL_OR),
                equal_ops,
            )

        case "not in":
            not_equal_ops = [
                plc_expr.Operation(
                    plc_expr.ASTOperator.NOT_EQUAL, col_ref, make_literal(v)
                )
                for v in val
            ]
            return reduce(
                partial(plc_expr.Operation, plc_expr.ASTOperator.LOGICAL_AND),
                not_equal_ops,
            )

        case "is":
            if val is None:
                return plc_expr.Operation(
                    plc_expr.ASTOperator.IS_NULL, col_ref
                )
            raise NotImplementedError("Only `is None` supported")

        case "is not":
            if val is None:
                return plc_expr.Operation(
                    plc_expr.ASTOperator.NOT,
                    plc_expr.Operation(plc_expr.ASTOperator.IS_NULL, col_ref),
                )
            raise NotImplementedError("Only `is not None` supported")

        case _:
            raise NotImplementedError(f"Unsupported op: {op}")


def translate_filters_to_ast(
    filters: list[list[tuple[str, str, Any]]],
) -> plc_expr.Expression:
    """
    Convert a filter expression in Disjunctive Normal Form (DNF) to a pylibcudf AST.

    Parameters
    ----------
    filters : list[list[tuple[str, str, Any]]]
        A filter expression in DNF.
        DNF is represented as a list of OR-ed clauses, where each clause is a list of
        AND-ed predicates. Each predicate is a tuple of the form:
            (column_name, operator, value)

    Returns
    -------
    plc.expressions.Expression
        A pylibcudf AST expression representing the filter.

    Notes
    -----
    This function supports the following operators:
      - Binary comparisons: ==, !=, <, <=, >, >=
      - Membership tests: "in", "not in"
      - Null checks: "is None", "is not None"

    The translation is performed by recursively reducing:
      - Each clause's predicates into a conjunction (AND)
      - All clauses into a disjunction (OR) of those conjunctions
    """

    clauses = [
        reduce(
            partial(plc_expr.Operation, plc_expr.ASTOperator.LOGICAL_AND),
            (make_expr(*pred) for pred in clause),
        )
        for clause in filters
    ]

    if not clauses:
        raise ValueError("Empty filter expression")

    return (
        reduce(
            partial(plc_expr.Operation, plc_expr.ASTOperator.LOGICAL_OR),
            clauses,
        )
        if len(clauses) > 1
        else clauses[0]
    )


def _parse_metadata(meta) -> tuple[bool, Any, np.dtype | None]:
    file_is_range_index = False
    file_index_cols = None
    file_column_dtype = None

    if "index_columns" in meta and len(meta["index_columns"]) > 0:
        file_index_cols = meta["index_columns"]

        if (
            isinstance(file_index_cols[0], dict)
            and file_index_cols[0]["kind"] == "range"
        ):
            file_is_range_index = True
    if "column_indexes" in meta and len(meta["column_indexes"]) == 1:
        file_column_dtype = np.dtype(meta["column_indexes"][0]["numpy_type"])
    return file_is_range_index, file_index_cols, file_column_dtype


@ioutils.doc_read_parquet_metadata()
@_performance_tracking
def read_parquet_metadata(
    filepath_or_buffer,
) -> tuple[int, int, Sequence[Hashable], int, Sequence[dict[str, int]]]:
    """{docstring}"""

    # List of filepaths or buffers
    filepaths_or_buffers = ioutils.get_reader_filepath_or_buffer(
        path_or_data=filepath_or_buffer,
        bytes_per_thread=None,
    )

    parquet_metadata = plc.io.parquet_metadata.read_parquet_metadata(
        plc.io.SourceInfo(filepaths_or_buffers)
    )

    # read all column names including index column, if any
    col_names = [
        info.name() for info in parquet_metadata.schema().root().children()
    ]

    index_col_names = set()
    json_str = parquet_metadata.metadata()["pandas"]
    if json_str != "":
        meta = json.loads(json_str)
        file_is_range_index, index_col, _ = _parse_metadata(meta)
        if not file_is_range_index and index_col is not None:
            columns = meta["columns"]
            for idx_col in index_col:
                for c in columns:
                    if c["field_name"] == idx_col:
                        index_col_names.add(idx_col)

    # remove the index column from the list of column names
    # only if index_col_names is not None
    if len(index_col_names) >= 0:
        col_names = [name for name in col_names if name not in index_col_names]

    return (
        parquet_metadata.num_rows(),
        parquet_metadata.num_rowgroups(),
        col_names,
        len(col_names),
        parquet_metadata.rowgroup_metadata(),
    )


@_performance_tracking
def _process_dataset(
    paths,
    fs,
    filters=None,
    row_groups=None,
    categorical_partitions=True,
    dataset_kwargs=None,
):
    # Returns:
    #     file_list - Expanded/filtered list of paths
    #     row_groups - Filtered list of row-group selections
    #     partition_keys - list of partition keys for each file
    #     partition_categories - Categories for each partition

    # The general purpose of this function is to (1) expand
    # directory input into a list of paths (using the pyarrow
    # dataset API), (2) to apply row-group filters, and (3)
    # to discover directory-partitioning information

    # Lazily import pyarrow.dataset due to import time
    import pyarrow.dataset as ds

    # Deal with case that the user passed in a directory name
    file_list = paths
    if len(paths) == 1 and ioutils.is_directory(paths[0], filesystem=fs):
        paths = ioutils.stringify_pathlike(paths[0])
    elif (
        filters is None
        and isinstance(dataset_kwargs, dict)
        and dataset_kwargs.get("partitioning") is None
    ):
        # Skip dataset processing if we have no filters
        # or hive/directory partitioning to deal with.
        return paths, row_groups, [], {}, None

    # Convert filters to ds.Expression
    if filters is not None:
        from pyarrow.parquet import filters_to_expression

        def predicate(name, op, value):
            # PyArrow's tuple parser does not support is / is not.
            if op in {"is", "is not"} and value is None:
                missing = ds.field(name).is_null(nan_is_null=True)
                return missing if op == "is" else ~missing
            # A singleton null set has no value type for Arrow to match
            # against strings. Membership here checks only physical nulls.
            if (
                op in {"in", "not in"}
                and isinstance(value, (list, tuple, set))
                and len(value) == 1
                and next(iter(value)) is None
            ):
                missing = ds.field(name).is_null()
                return missing if op == "in" else ~missing
            return filters_to_expression([(name, op, value)])

        filters = reduce(
            operator.or_,
            (
                reduce(operator.and_, (predicate(*p) for p in clause))
                for clause in filters
            ),
        )

    # Initialize ds.FilesystemDataset
    # TODO: Remove the if len(paths) workaround after following bug is fixed:
    # https://issues.apache.org/jira/browse/ARROW-16438
    dataset = ds.dataset(
        source=paths[0] if len(paths) == 1 else paths,
        filesystem=fs,
        **(
            dataset_kwargs
            or {
                "format": "parquet",
                "partitioning": "hive",
            }
        ),
    )

    file_list = dataset.files
    if len(file_list) == 0:
        raise FileNotFoundError(f"{paths} could not be resolved to any files")

    # Deal with directory partitioning
    # Get all partition keys (without filters)
    partition_categories = defaultdict(list)
    file_fragment = None
    for file_fragment in dataset.get_fragments():
        keys = ds._get_partition_keys(file_fragment.partition_expression)
        if not (keys or partition_categories):
            # Bail - This is not a directory-partitioned dataset
            break
        for k, v in keys.items():
            if v not in partition_categories[k]:
                partition_categories[k].append(v)
        if not categorical_partitions:
            # Bail - We don't need to discover all categories.
            # We only need to save the partition keys from this
            # first `file_fragment`
            break

    if partition_categories and file_fragment is not None:
        # Check/correct order of `categories` using last file_frag,
        # because `_get_partition_keys` does NOT preserve the
        # partition-hierarchy order of the keys.
        cat_keys = [
            part.split("=")[0]
            for part in file_fragment.path.split(fs.sep)
            if "=" in part
        ]
        if set(partition_categories) == set(cat_keys):
            partition_categories = {
                k: partition_categories[k]
                for k in cat_keys
                if k in partition_categories
            }

    # If we do not have partitioned data and
    # are not filtering, we can return here
    if filters is None and not partition_categories:
        return file_list, row_groups, [], {}, None

    # Record initial row_groups input
    row_groups_map = {}
    if row_groups is not None:
        # Make sure paths and row_groups map 1:1
        # and save the initial mapping
        if len(paths) != len(file_list):
            raise ValueError(
                "Cannot specify a row_group selection for a directory path."
            )
        row_groups_map = {
            path: rgs for path, rgs in zip(paths, row_groups, strict=True)
        }

    # Apply filters and discover partition columns
    partition_keys = []
    if partition_categories or filters is not None:
        file_list = []
        if filters is not None:
            row_groups = []
        for file_fragment in dataset.get_fragments(filter=filters):
            path = file_fragment.path

            # Extract hive-partition keys, and make sure they
            # are ordered the same as they are in `partition_categories`
            if partition_categories:
                raw_keys = ds._get_partition_keys(
                    file_fragment.partition_expression
                )
                partition_keys.append(
                    [
                        (name, raw_keys[name])
                        for name in partition_categories.keys()
                    ]
                )

            # Apply row-group filtering
            selection = row_groups_map.get(path, None)
            if selection is not None or filters is not None:
                filtered_row_groups = [
                    rg_info.id
                    for rg_fragment in file_fragment.split_by_row_group(
                        filters,
                        schema=dataset.schema,
                    )
                    for rg_info in rg_fragment.row_groups
                ]
            file_list.append(path)
            if filters is not None:
                if selection is None:
                    row_groups.append(filtered_row_groups)
                else:
                    row_groups.append(
                        [
                            rg_id
                            for rg_id in filtered_row_groups
                            if rg_id in selection
                        ]
                    )

    return (
        file_list,
        row_groups,
        partition_keys,
        partition_categories if categorical_partitions else {},
        dataset.schema,
    )


@ioutils.doc_read_parquet()
@_performance_tracking
def read_parquet(
    filepath_or_buffer,
    engine="cudf",
    columns=None,
    storage_options=None,
    filesystem=None,
    filters=None,
    row_groups=None,
    use_pandas_metadata=True,
    categorical_partitions=True,
    bytes_per_thread=None,
    dataset_kwargs=None,
    nrows=None,
    skip_rows=None,
    allow_mismatched_pq_schemas=False,
    ignore_missing_columns=True,
    case_sensitive_names=True,
    *args,
    **kwargs,
):
    """{docstring}"""
    if engine not in {"cudf", "pyarrow"}:
        raise ValueError(
            f"Only supported engines are {{'cudf', 'pyarrow'}}, got {engine=}"
        )
    if bytes_per_thread is None:
        bytes_per_thread = ioutils._BYTES_PER_THREAD_DEFAULT

    # Multiple sources are passed as a list. If a single source is passed,
    # wrap it in a list for unified processing downstream.
    if not is_list_like(filepath_or_buffer):
        filepath_or_buffer = [filepath_or_buffer]

    # a list of row groups per source should be passed. make the list of
    # lists that is expected for multiple sources
    if row_groups is not None:
        if not is_list_like(row_groups):
            row_groups = [[row_groups]]
        elif not is_list_like(row_groups[0]):
            row_groups = [row_groups]

    # Check columns input
    if columns is not None:
        if not is_list_like(columns):
            raise ValueError("Expected list like for columns")

    # Start by trying construct a filesystem object, so we
    # can apply filters on remote file-systems
    fs, paths = ioutils._get_filesystem_and_paths(
        path_or_data=filepath_or_buffer,
        storage_options=storage_options,
        filesystem=filesystem,
    )

    # Normalize and validate filters
    filters = _normalize_filters(filters)

    # Attempt to translate filters to a libcudf AST
    ast_filter = None
    if (
        engine == "cudf"
        and filters is not None
        and categorical_partitions is None
        and dataset_kwargs is None
    ):
        try:
            ast_filter = translate_filters_to_ast(filters)
        except NotImplementedError:
            pass

    # Use pyarrow dataset to detect/process directory-partitioned
    # data and apply filters. Note that we can only support partitioned
    # data and filtering if the input is a single directory or list of
    # paths.
    partition_keys = []
    partition_categories = {}
    dataset_schema = None
    if ast_filter is None and fs and paths:
        (
            paths,
            row_groups,
            partition_keys,
            partition_categories,
            dataset_schema,
        ) = _process_dataset(
            paths=paths,
            fs=fs,
            filters=filters,
            row_groups=row_groups,
            categorical_partitions=categorical_partitions,
            dataset_kwargs=dataset_kwargs,
        )
    filepath_or_buffer = paths if paths else filepath_or_buffer

    # Prepare remote-IO options
    prefetch_options = kwargs.pop("prefetch_options", {})
    if ast_filter is None and not ioutils._is_local_filesystem(fs):
        # The default prefetch method depends on the
        # `row_groups` argument. In most cases we will use
        # method="all" by default, because it is fastest
        # when we need to read most of the file(s).
        # If a (simple) `row_groups` selection is made, we
        # use method="parquet" to avoid transferring the
        # entire file over the network
        method = prefetch_options.get("method")
        _row_groups = None
        if method in (None, "parquet"):
            if row_groups is None:
                # If the user didn't specify a method, don't use
                # 'parquet' prefetcher for column projection alone.
                method = method or "all"
            elif all(r == row_groups[0] for r in row_groups):
                # Row group selection means we are probably
                # reading half the file or less. We should
                # avoid a full file transfer by default.
                method = "parquet"
                _row_groups = row_groups[0]
            elif (method := method or "all") == "parquet":
                raise ValueError(
                    "The 'parquet' prefetcher requires a uniform "
                    "row-group selection for all paths within the "
                    "same `read_parquet` call. "
                    "Got: {row_groups}"
                )
        if method == "parquet":
            prefetch_options = prefetch_options.update(
                {
                    "method": method,
                    "columns": columns,
                    "row_groups": _row_groups,
                }
            )

    filepaths_or_buffers = ioutils.get_reader_filepath_or_buffer(
        path_or_data=filepath_or_buffer,
        fs=fs,
        storage_options=storage_options,
        bytes_per_thread=bytes_per_thread,
        prefetch_options=prefetch_options,
    )

    # Warn user if they are not using cudf for IO
    # (There is a good chance this was not the intention)
    if engine != "cudf":
        warnings.warn(
            "Using CPU via PyArrow to read Parquet dataset. "
            "This option is both inefficient and unstable!"
        )
        if filters is not None:
            warnings.warn(
                "Parquet row-group filtering is only supported with "
                "'engine=cudf'. Use pandas or pyarrow API directly "
                "for full CPU-based filtering functionality."
            )

    # Make sure we read in the columns needed for row-wise
    # filtering after IO. This means that one or more columns
    # will be dropped almost immediately after IO. However,
    # we do NEED these columns for accurate filtering.
    projected_columns = None
    filter_names = set()
    if ast_filter is None and filters:
        filter_names = {v[0] for v in itertools.chain.from_iterable(filters)}
        if columns is not None:
            projected_columns = columns
            columns = sorted(filter_names | set(columns))

    # Keep stored index fields available for row filtering, separate from
    # the data columns assembled across partitions.
    filter_indexes: list[dict[str, Series]] | None = (
        [] if engine == "cudf" and ast_filter is None and filters else None
    )
    df = _parquet_to_frame(
        filepaths_or_buffers,
        engine,
        *args,
        columns=columns,
        row_groups=row_groups,
        use_pandas_metadata=use_pandas_metadata,
        partition_keys=partition_keys,
        partition_categories=partition_categories,
        dataset_kwargs=dataset_kwargs,
        nrows=nrows,
        skip_rows=skip_rows,
        allow_mismatched_pq_schemas=allow_mismatched_pq_schemas,
        ignore_missing_columns=ignore_missing_columns,
        case_sensitive_names=case_sensitive_names,
        filters=ast_filter,
        filter_names=filter_names,
        filter_indexes=filter_indexes,
        filtered_row_groups=filters is not None and row_groups is not None,
        **kwargs,
    )
    # Build a lookup from (possibly lowered) name -> actual DataFrame column name
    _key = str.lower if not case_sensitive_names else str
    col_names = {_key(name): name for name in df._column_names}

    # Apply filters row-wise (if any are defined), and return
    if ast_filter is None and filters:
        index_fields: dict[str, list[Series]] = {}
        for fields in filter_indexes or ():
            for name, series in fields.items():
                index_fields.setdefault(name, []).append(series)
                col_names.setdefault(_key(name), name)
        for name in df.index.names:
            if isinstance(name, str):
                col_names.setdefault(_key(name), name)
        # Pruning can exclude every file that physically stores a field.
        # The remaining rows still have a typed null in the dataset schema.
        if dataset_schema is not None:
            from cudf.core.series import Series

            for field in filter_names:
                if (
                    _key(field) not in col_names
                    and field in dataset_schema.names
                ):
                    dtype = cudf_dtype_from_pa_type(
                        dataset_schema.field(field).type
                    )
                    index_fields[field] = [
                        Series._from_column(
                            column_empty(len(df), dtype), name=field
                        )
                    ]
                    col_names[_key(field)] = field
        if not case_sensitive_names:
            filters = [
                [
                    (col_names[_key(col)], op, val)
                    for col, op, val in conjunction
                ]
                for conjunction in filters
            ]
        df = _apply_post_filters(df, filters, index_fields)

    if projected_columns is not None:
        # The index is already included. Project only the data fields.
        fields = (
            col_names[_key(col.split(".")[0])] for col in projected_columns
        )
        return df[[name for name in fields if name in df._data]]
    return df


def _normalize_filters(filters: list | None) -> list[list[tuple]] | None:
    # Utility to normalize and validate the `filters`
    # argument to `read_parquet`
    if not filters:
        return None

    msg = (
        f"filters must be None, or non-empty List[Tuple] "
        f"or List[List[Tuple]]. Got {filters}"
    )
    if not isinstance(filters, list):
        raise TypeError(msg)

    def _validate_predicate(item):
        if not isinstance(item, tuple) or len(item) != 3:
            raise TypeError(
                f"Predicate must be Tuple[str, str, Any], got {predicate}."
            )

    filters = filters if isinstance(filters[0], list) else [filters]
    for conjunction in filters:
        if not conjunction or not isinstance(conjunction, list):
            raise TypeError(msg)
        for predicate in conjunction:
            _validate_predicate(predicate)

    return filters


def _apply_post_filters(
    df: DataFrame,
    filters: list[list[tuple]] | None,
    index_fields: dict[str, list[Series]] | None = None,
) -> DataFrame:
    """Apply DNF filters to an in-memory DataFrame

    Disjunctive normal form (DNF) means that the inner-most
    tuple describes a single column predicate. These inner
    predicates are combined with an AND conjunction into a
    larger predicate. The outer-most list then combines all
    of the combined filters with an OR disjunction.
    """

    if not filters:
        # No filters to apply
        return df

    def _handle_in(column: Series, value, *, negate) -> Series:
        if not isinstance(value, (list, set, tuple)):
            raise TypeError(
                "Value of 'in'/'not in' filter must be a list, set, or tuple."
            )
        return ~column.isin(value) if negate else column.isin(value)

    def _handle_is(column: Series, value, *, negate) -> Series:
        if value not in {np.nan, None}:
            raise TypeError(
                "Value of 'is'/'is not' filter must be np.nan or None."
            )
        return ~column.isna() if negate else column.isna()

    handlers: dict[str, Callable] = {
        "==": operator.eq,
        "!=": operator.ne,
        "<": operator.lt,
        "<=": operator.le,
        ">": operator.gt,
        ">=": operator.ge,
        "in": partial(_handle_in, negate=False),
        "not in": partial(_handle_in, negate=True),
        "is": partial(_handle_is, negate=False),
        "is not": partial(_handle_is, negate=True),
    }

    def filter_column(name: str) -> Series:
        if index_fields is not None and name in index_fields:
            parts = index_fields[name]
            values = (
                concat(parts, ignore_index=True)
                if len(parts) > 1
                else parts[0]
            )
            if len(values) != len(df):
                raise ValueError(f"Missing Parquet filter column {name!r}")
            values.index = df.index
            return values
        if name in df._data:
            return df[name]
        # Metadata may have promoted a physical field to the index after
        # row-group pruning. The surviving groups still need row filtering.
        if name in df.index.names:
            return df.index.get_level_values(name).to_series(index=df.index)
        raise ValueError(f"Missing Parquet filter column {name!r}")

    # Can re-set the index before returning if we filter
    # out rows from a DataFrame with a default RangeIndex
    # (to reduce memory usage)
    reset_index = _is_default_range(df.index)

    def match_clause(expr) -> Series:
        matched = reduce(
            operator.and_,
            (
                handlers[op](filter_column(column), value)
                for column, op, value in expr
            ),
        )
        # A null comparison must not mask a match in another OR clause.
        return matched.fillna(False) if matched.has_nulls else matched

    try:
        selection = reduce(operator.or_, map(match_clause, filters))
        if reset_index:
            return df[selection].reset_index(drop=True)
        return df[selection]
    except (KeyError, TypeError):
        warnings.warn(
            f"Row-wise filtering failed in read_parquet for {filters}"
        )
        return df


def _is_default_range(index):
    return (
        isinstance(index, RangeIndex)
        and index.name is None
        and index.start == 0
        and index.step == 1
    )


@_performance_tracking
def _parquet_to_frame(
    paths_or_buffers,
    *args,
    filter_names,
    row_groups=None,
    partition_keys=None,
    partition_categories=None,
    dataset_kwargs=None,
    nrows=None,
    skip_rows=None,
    case_sensitive_names=True,
    **kwargs,
):
    # If this is not a partitioned read, only need
    # one call to `_read_parquet`
    if not partition_keys:
        return _read_parquet(
            paths_or_buffers,
            nrows=nrows,
            skip_rows=skip_rows,
            case_sensitive_names=case_sensitive_names,
            *args,
            row_groups=row_groups,
            **kwargs,
        )

    if nrows is not None or skip_rows is not None:
        raise NotImplementedError(
            "nrows/skip_rows is not supported when reading a partitioned parquet dataset"
        )

    partition_meta = None
    partitioning = (dataset_kwargs or {}).get("partitioning", None)
    if hasattr(partitioning, "schema"):
        partition_meta = DataFrame.from_arrow(
            partitioning.schema.empty_table()
        )

    # For partitioned data, we need a distinct read for each
    # unique set of partition keys. Therefore, we start by
    # aggregating all paths with matching keys using a dict
    plan = {}
    for i, (keys, path) in enumerate(
        zip(partition_keys, paths_or_buffers, strict=True)
    ):
        rgs = row_groups[i] if row_groups else None
        tkeys = tuple(keys)
        if tkeys in plan:
            plan[tkeys][0].append(path)
            if rgs is not None:
                plan[tkeys][1].append(rgs)
        else:
            plan[tkeys] = ([path], None if rgs is None else [rgs])

    filter_indexes = kwargs.get("filter_indexes")
    dfs = []
    offset = 0
    for part_key, (key_paths, key_row_groups) in plan.items():
        # Add new DataFrame to our list
        dfs.append(
            _read_parquet(
                key_paths,
                *args,
                row_groups=key_row_groups,
                partition_offset=offset,
                case_sensitive_names=case_sensitive_names,
                **kwargs,
            )
        )
        offset += len(dfs[-1])
        # Add partition columns to the last DataFrame
        for name, value in part_key:
            _len = len(dfs[-1])
            if partition_categories and name in partition_categories:
                # Build the categorical column from `codes`
                cat_dtype = CategoricalDtype(
                    categories=partition_categories[name],
                    ordered=False,
                )
                # Broadcast at the final width to avoid a full int64 temporary.
                code = partition_categories[name].index(value)
                codes = as_column(
                    cat_dtype._codes_dtype.type(code), length=_len
                )
                col = ColumnBase.create(
                    codes.plc_column,
                    cat_dtype,
                )
            else:
                # Not building categorical columns, so
                # `value` is already what we want
                if pd.isna(value):
                    col = column_empty(row_count=_len)
                else:
                    col = as_column(value, length=_len)
                if partition_meta is not None:
                    col = col.astype(partition_meta[name].dtype)
            dfs[-1][name] = col
            if filter_indexes:
                filter_indexes[-1].pop(name, None)

    # A field can be an index in one partition and data in another.
    # Only the predicate sees the physical values from both partitions.
    if filter_indexes:
        key = str if case_sensitive_names else str.lower
        needed = set(map(key, filter_names))
        fields = {
            name: col
            for stored in filter_indexes
            for name, col in stored.items()
            if key(name) in needed
        }
        for part, stored in zip(dfs, filter_indexes, strict=True):
            for name in fields.keys() - stored.keys():
                if name in part._data:
                    stored[name] = part[name]
                else:
                    template = fields[name]
                    stored[name] = template._from_column(
                        column_empty(len(part), template.dtype), name=name
                    )

    if len(dfs) == 1:
        return dfs[0]

    indexes = [df.index for df in dfs]
    if all(isinstance(idx, RangeIndex) for idx in indexes):
        # Apply the same int64 step checks across partitions as across files.
        result = concat(dfs, ignore_index=True)
        parts = [idx._range for idx in indexes if len(idx)]
        names = {idx.name for idx in indexes if not parts or len(idx)}
        name = names.pop() if len(names) == 1 else None
        result.index = (
            _join_parquet_ranges(parts, name)
            if parts
            else RangeIndex(0, name=name)
        )
        return result
    return concat(dfs, ignore_index=not _compatible_partition_indexes(indexes))


def _compatible_partition_indexes(indexes):
    # Match DataFrame._concat's type promotion for each index level.
    if len({idx.nlevels for idx in indexes}) != 1:
        return False
    for level in zip(*(idx._columns for idx in indexes), strict=True):
        columns = [col for col in level if col.valid_count]
        dtypes = [col.dtype for col in columns]
        if all(isinstance(dtype, CategoricalDtype) for dtype in dtypes):
            # Concat unions the category values without promoting their dtype.
            types = [dtype.categories.dtype for dtype in dtypes]
            if not all(is_dtype_equal(dtype, types[0]) for dtype in types):
                return False
            continue
        if all(is_dtype_equal(dtype, dtypes[0]) for dtype in dtypes):
            continue
        if not all(is_dtype_obj_numeric(dtype) for dtype in dtypes):
            return False
        try:
            common = find_common_type(dtypes)
        except NotImplementedError:
            # Concat cannot represent these labels in a common dtype.
            return False
        if common.kind != "f":
            continue
        # Mixed signed and unsigned integers can also promote to float64.
        # Only 64-bit integers can exceed its exact integer range.
        for col in columns:
            if col.dtype.kind in "iu" and col.dtype.itemsize == 8:
                low, high = col.minmax()
                if low < -(2**53) or high > 2**53:
                    return False
    return True


@_performance_tracking
def _read_parquet(
    filepaths_or_buffers,
    engine,
    columns=None,
    row_groups=None,
    use_pandas_metadata=None,
    nrows: int | None = None,
    skip_rows: int | None = None,
    allow_mismatched_pq_schemas: bool = False,
    ignore_missing_columns: bool = True,
    case_sensitive_names: bool = True,
    filters: plc_expr.Expression | None = None,
    filter_indexes: list[dict[str, Series]] | None = None,
    filtered_row_groups: bool = False,
    partition_offset: int | None = None,
    *args,
    **kwargs,
) -> DataFrame:
    # Simple helper function to dispatch between
    # cudf and pyarrow to read parquet data
    if engine == "cudf":
        if set(kwargs.keys()).difference(
            set(("_chunk_read_limit", "_pass_read_limit", "filters"))
        ):
            raise ValueError(
                "cudf engine doesn't support the "
                f"following keyword arguments: {list(kwargs.keys())}"
            )
        if args:
            raise ValueError(
                "cudf engine doesn't support the "
                f"following positional arguments: {list(args)}"
            )
        if nrows is None:
            nrows = -1
        if skip_rows is None:
            skip_rows = 0
        low_memory = get_option("io.parquet.low_memory")
        # A projected read may match no columns, and chunks report partial
        # counts. Collect the unsliced counts from the reader's own footers.
        if filters is None and (
            low_memory
            or row_groups is not None
            or skip_rows
            or nrows >= 0
            or columns is not None
        ):
            source: plc.io.SourceInfo = plc.io.parquet._ParquetSourceInfo(
                filepaths_or_buffers
            )
        else:
            source = plc.io.SourceInfo(filepaths_or_buffers)
        options = (
            plc.io.parquet.ParquetReaderOptions.builder(source)
            .use_pandas_metadata(use_pandas_metadata)
            .allow_mismatched_pq_schemas(allow_mismatched_pq_schemas)
            .ignore_missing_columns(ignore_missing_columns)
            .case_sensitive_names(case_sensitive_names)
            .build()
        )
        if row_groups is not None:
            options.set_row_groups(row_groups)
        if nrows > -1:
            options.set_num_rows(nrows)
        if skip_rows != 0:
            options.set_skip_rows(skip_rows)
        if columns is not None:
            options.set_column_names(columns)
        if filters is not None:
            options.set_filter(filters)

        rows_per_file = []
        rows_per_group = []
        if low_memory:
            reader = plc.io.parquet.ChunkedParquetReader(
                options,
                chunk_read_limit=kwargs.get("_chunk_read_limit", 0),
                pass_read_limit=kwargs.get("_pass_read_limit", 1024000000),
            )

            try:
                tbl_w_meta = reader.read_chunk()
                column_names = tbl_w_meta.column_names(include_children=False)
                child_names = tbl_w_meta.child_names
                per_file_user_data = tbl_w_meta.per_file_user_data
                concatenated_columns = tbl_w_meta.tbl.release()

                # save memory
                del tbl_w_meta

                while reader.has_next():
                    chunk_columns = reader.read_chunk().tbl.release()
                    # Iterate in reverse to avoid O(n²) cost from popping
                    for i in range(len(concatenated_columns) - 1, -1, -1):
                        concatenated_columns[i] = plc.concatenate.concatenate(
                            [concatenated_columns[i], chunk_columns.pop()]
                        )
            finally:
                # A retained exception must not keep the reader's files open.
                del reader

            plc_table = plc.Table(concatenated_columns)
            df = DataFrame.from_pylibcudf(
                plc_table,
                metadata={
                    "columns": column_names,
                    "child_names": child_names,
                },
            )
        else:
            tbl_w_meta = plc.io.parquet.read_parquet(options)
            df = DataFrame.from_pylibcudf(tbl_w_meta)
            column_names = tbl_w_meta.column_names(include_children=False)
            per_file_user_data = tbl_w_meta.per_file_user_data
            if not isinstance(source, plc.io.parquet._ParquetSourceInfo):
                rows_per_file = tbl_w_meta.num_rows_per_source

        fieldless_files = None
        if isinstance(source, plc.io.parquet._ParquetSourceInfo):
            rows_per_file = source.rows_per_file
            rows_per_group = source.rows_per_group
            fieldless_files = source.fieldless_files
        return _process_metadata(
            df,
            column_names,
            per_file_user_data,
            rows_per_file,
            row_groups,
            rows_per_group,
            use_pandas_metadata,
            filtered=filters is not None,
            filter_indexes=filter_indexes,
            filtered_row_groups=filtered_row_groups,
            columns=columns,
            case_sensitive_names=case_sensitive_names,
            fieldless_files=fieldless_files,
            partition_offset=partition_offset,
            nrows=nrows,
            skip_rows=skip_rows,
        )
    else:
        if (
            isinstance(filepaths_or_buffers, list)
            and len(filepaths_or_buffers) == 1
        ):
            filepaths_or_buffers = filepaths_or_buffers[0]

        df = DataFrame(
            pd.read_parquet(
                filepaths_or_buffers,
                columns=columns,
                engine=engine,
                *args,
                **kwargs,
            )
        )
        if partition_offset and _is_default_range(df.index):
            df.index = RangeIndex(partition_offset, partition_offset + len(df))
        return df


@ioutils.doc_to_parquet()
@_performance_tracking
def to_parquet(
    df,
    path,
    engine="cudf",
    compression: Literal["snappy", "ZSTD", "LZ4", "GZIP", None] = "snappy",
    index: bool | None = None,
    partition_cols=None,
    partition_file_name=None,
    partition_offsets=None,
    statistics: Literal["ROWGROUP", "PAGE", "COLUMN", "NONE"] = "ROWGROUP",
    metadata_file_path: str | None = None,
    int96_timestamps: bool = False,
    row_group_size_bytes: int | None = None,
    row_group_size_rows: int | None = None,
    max_page_size_bytes: int | None = None,
    max_page_size_rows: int | None = None,
    max_dictionary_size: int | None = None,
    storage_options=None,
    return_metadata: bool = False,
    force_nullable_schema: bool = False,
    header_version: Literal["1.0", "2.0"] = "1.0",
    use_dictionary: bool = True,
    skip_compression: set[Hashable] | None = None,
    column_encoding: dict[
        Hashable,
        Literal[
            "PLAIN",
            "DICTIONARY",
            "DELTA_BINARY_PACKED",
            "DELTA_LENGTH_BYTE_ARRAY",
            "DELTA_BYTE_ARRAY",
            "BYTE_STREAM_SPLIT",
            "USE_DEFAULT",
        ],
    ]
    | None = None,
    column_type_length: dict | None = None,
    output_as_binary: set[Hashable] | None = None,
    store_schema=False,
    page_level_compression: bool = False,
    *args,
    filesystem=None,
    file_columns: set[Hashable] | None = None,
    **kwargs,
):
    """{docstring}"""

    if engine == "cudf":
        if kwargs:
            raise ValueError(
                "cudf engine doesn't support the "
                f"following keyword arguments: {list(kwargs.keys())}"
            )
        if args:
            raise ValueError(
                "cudf engine doesn't support the "
                f"following positional arguments: {list(args)}"
            )
        # Ensure that no columns dtype is 'category'
        for col in df._column_names:
            if partition_cols is None or col not in partition_cols:
                if df[col].dtype.name == "category":
                    raise ValueError(
                        "'category' column dtypes are currently not "
                        + "supported by the gpu accelerated parquet writer"
                    )

        if partition_cols:
            if metadata_file_path is not None:
                warnings.warn(
                    "metadata_file_path will be ignored/overwritten when "
                    "partition_cols are provided. To request returning the "
                    "metadata binary blob, pass `return_metadata=True`"
                )

            return write_to_dataset(
                df,
                filename=partition_file_name,
                partition_cols=partition_cols,
                root_path=path,
                preserve_index=index,
                compression=compression,
                statistics=statistics,
                int96_timestamps=int96_timestamps,
                row_group_size_bytes=row_group_size_bytes,
                row_group_size_rows=row_group_size_rows,
                max_page_size_bytes=max_page_size_bytes,
                max_page_size_rows=max_page_size_rows,
                return_metadata=return_metadata,
                storage_options=storage_options,
                filesystem=filesystem,
                force_nullable_schema=force_nullable_schema,
                header_version=header_version,
                use_dictionary=use_dictionary,
                skip_compression=skip_compression,
                column_encoding=column_encoding,
                column_type_length=column_type_length,
                output_as_binary=output_as_binary,
                file_columns=file_columns,
                store_schema=store_schema,
                page_level_compression=page_level_compression,
            )

        partition_info = (
            [(i, j - i) for i, j in itertools.pairwise(partition_offsets)]
            if partition_offsets is not None
            else None
        )
        return _write_parquet(
            df,
            paths=path if is_list_like(path) else [path],
            compression=compression,
            index=index,
            statistics=statistics,
            metadata_file_path=metadata_file_path,
            int96_timestamps=int96_timestamps,
            row_group_size_bytes=row_group_size_bytes,
            row_group_size_rows=row_group_size_rows,
            max_page_size_bytes=max_page_size_bytes,
            max_page_size_rows=max_page_size_rows,
            max_dictionary_size=max_dictionary_size,
            partitions_info=partition_info,
            storage_options=storage_options,
            filesystem=filesystem,
            force_nullable_schema=force_nullable_schema,
            header_version=header_version,
            use_dictionary=use_dictionary,
            skip_compression=skip_compression,
            column_encoding=column_encoding,
            column_type_length=column_type_length,
            output_as_binary=output_as_binary,
            file_columns=file_columns,
            write_arrow_schema=store_schema,
            page_level_compression=page_level_compression,
        )

    else:
        import pyarrow.parquet as pq

        if partition_offsets is not None:
            warnings.warn(
                "partition_offsets will be ignored when engine is not cudf"
            )

        # If index is empty set it to the expected default value of True
        if index is None:
            index = True

        pa_table = df.to_arrow(preserve_index=index)
        # Check for conflicting arguments in kwargs
        if "root_path" in kwargs:
            raise ValueError(
                "'root_path' should be passed as 'path' argument to to_parquet(), not in kwargs"
            )
        if "partition_cols" in kwargs:
            raise ValueError(
                "'partition_cols' should be passed directly to to_parquet(), not in kwargs"
            )
        # Type ignore: mypy complains about potential duplicate arguments from *args
        # but our API design allows passing additional args/kwargs to pyarrow
        # pyarrow accepts both native pyarrow and fsspec filesystems.
        if filesystem is not None:
            kwargs["filesystem"] = filesystem
        return pq.write_to_dataset(  # type: ignore[misc]
            pa_table,
            root_path=path,
            partition_cols=partition_cols,
            compression=compression,
            *args,
            **kwargs,
        )


@ioutils.doc_merge_parquet_filemetadata()
def merge_parquet_filemetadata(filemetadata_list: list) -> np.ndarray:
    """{docstring}"""
    return np.asarray(
        plc.io.parquet.merge_row_group_metadata(filemetadata_list).obj
    )


def _generate_filename():
    return uuid4().hex + ".parquet"


def _get_estimated_file_size(df):
    # NOTE: This is purely a guesstimation method
    # and the y = mx+c has been arrived
    # after extensive experimentation of parquet file size
    # vs dataframe sizes.
    df_mem_usage = df.memory_usage().sum()
    # Parquet file size of a dataframe with all unique values
    # seems to be 1/1.5 times as that of on GPU for >10000 rows
    # and 0.6 times else-wise.
    # Y(file_size) = M(0.6) * X(df_mem_usage) + C(705)
    file_size = int((df_mem_usage * 0.6) + 705)
    # 1000 Bytes accounted for row-group metadata.
    # A parquet file takes roughly ~810 Bytes of metadata per column.
    file_size = file_size + 1000 + (810 * df.shape[1])
    return file_size


@_performance_tracking
def _get_partitioned(
    df,
    root_path,
    partition_cols,
    filename=None,
    fs=None,
    preserve_index=False,
    storage_options=None,
):
    fs = ioutils._ensure_filesystem(
        fs, root_path, storage_options=storage_options
    )
    fs.mkdirs(root_path, exist_ok=True)
    make_dirs = not ioutils._is_object_store(fs)

    part_names, grouped_df, part_offsets = _get_groups_and_offsets(
        df, partition_cols, preserve_index
    )

    full_paths = []
    metadata_file_paths = []
    for keys in part_names.itertuples(index=False):
        subdir = fs.sep.join(
            [
                _hive_dirname(name, val)
                for name, val in zip(partition_cols, keys, strict=True)
            ]
        )
        prefix = fs.sep.join([root_path, subdir])
        if make_dirs:
            fs.mkdirs(prefix, exist_ok=True)
        filename = filename or _generate_filename()
        full_path = fs.sep.join([prefix, filename])
        full_paths.append(full_path)
        metadata_file_paths.append(fs.sep.join([subdir, filename]))

    return full_paths, metadata_file_paths, grouped_df, part_offsets, filename


@_performance_tracking
def _get_groups_and_offsets(
    df,
    partition_cols,
    preserve_index=False,
    **kwargs,
):
    if not (set(df._data) - set(partition_cols)):
        warnings.warn("No data left to save outside partition columns")

    _, part_offsets, part_keys, grouped_df = df.groupby(
        partition_cols,
        dropna=False,
    )._grouped()
    if not preserve_index:
        grouped_df = grouped_df.reset_index(drop=True)
    grouped_df = grouped_df.drop(columns=partition_cols)
    # Copy the entire keys df in one operation rather than using iloc
    part_names = (
        part_keys.take(part_offsets[:-1])
        .to_pandas(nullable=True)
        .to_frame(index=False)
    )
    return part_names, grouped_df, part_offsets


class ParquetWriter:
    """
    ParquetWriter lets you incrementally write out a Parquet file from a series
    of cudf tables

    Parameters
    ----------
    filepath_or_buffer : str, io.IOBase, os.PathLike, or list
        File path or buffer to write to. The argument may also correspond
        to a list of file paths or buffers.
    index : bool or None, default None
        If ``True``, include a dataframe's index(es) in the file output.
        If ``False``, they will not be written to the file. If ``None``,
        index(es) other than RangeIndex will be saved as columns.
    compression : {'snappy', 'ZSTD', 'LZ4', 'GZIP', None}, default 'snappy'
        Name of the compression to use. Use ``None`` for no compression.
    statistics : {'ROWGROUP', 'PAGE', 'COLUMN', 'NONE'}, default 'ROWGROUP'
        Level at which column statistics should be included in file.
    row_group_size_bytes: int, default ``uint64 max``
        Maximum size of each stripe of the output.
        By default, a virtually infinite size equal to ``uint64 max`` will be used.
    row_group_size_rows: int, default 1000000
        Maximum number of rows of each stripe of the output.
        By default, 1000000 (10^6 rows) will be used.
    max_page_size_bytes: int, default 524288
        Maximum uncompressed size of each page of the output.
        By default, 524288 (512KB) will be used.
    max_page_size_rows: int, default 20000
        Maximum number of rows of each page of the output.
        By default, 20000 will be used.
    max_dictionary_size: int, default 1048576
        Maximum size of the dictionary page for each output column chunk. Dictionary
        encoding for column chunks that exceeds this limit will be disabled.
        By default, 1048576 (1MB) will be used.
    use_dictionary : bool, default True
        If ``True``, enable dictionary encoding for Parquet page data
        subject to ``max_dictionary_size`` constraints.
        If ``False``, disable dictionary encoding for Parquet page data.
    store_schema : bool, default False
        If ``True``, enable computing and writing arrow schema to Parquet
        file footer's key-value metadata section for faithful round-tripping.
    utc_timestamps : bool, default True
        Value of ``isAdjustedToUTC`` in the Parquet logical type of
        timestamp columns and duration columns written as ``TIME``.
        With ``store_schema=True``, timestamps in the stored Arrow schema
        have timezone ``"UTC"`` if ``True`` and no timezone if ``False``;
        durations other than days are written as unannotated ``INT64`` and
        are unaffected. The values themselves are not shifted.

    See Also
    --------
    cudf.io.parquet.write_parquet
    """

    def __init__(
        self,
        filepath_or_buffer,
        index: bool | None = None,
        compression: Literal["snappy", "ZSTD", "LZ4", "GZIP", None] = "snappy",
        statistics: Literal["ROWGROUP", "PAGE", "COLUMN", "NONE"] = "ROWGROUP",
        row_group_size_bytes: int = int(np.iinfo(np.uint64).max),
        row_group_size_rows: int = 1000000,
        max_page_size_bytes: int = 524288,
        max_page_size_rows: int = 20000,
        max_dictionary_size: int = 1048576,
        use_dictionary: bool = True,
        store_schema: bool = False,
        utc_timestamps: bool = True,
    ):
        filepaths_or_buffers = (
            list(filepath_or_buffer)
            if is_list_like(filepath_or_buffer)
            else [filepath_or_buffer]
        )
        self.sink = plc.io.SinkInfo(filepaths_or_buffers)
        self.statistics = statistics
        self.compression = compression
        self.index = index
        self.initialized = False
        self.row_group_size_bytes = row_group_size_bytes
        self.row_group_size_rows = row_group_size_rows
        self.max_page_size_bytes = max_page_size_bytes
        self.max_page_size_rows = max_page_size_rows
        self.max_dictionary_size = max_dictionary_size
        self.use_dictionary = use_dictionary
        self.write_arrow_schema = store_schema
        self.utc_timestamps = utc_timestamps

    def write_table(self, table, partitions_info=None) -> None:
        """Writes a single table to the file"""
        if not self.initialized:
            self._initialize_chunked_state(
                table,
                num_partitions=len(partitions_info) if partitions_info else 1,
            )
        if self.index is not False and (
            table.index.name is not None or isinstance(table.index, MultiIndex)
        ):
            columns = itertools.chain(table.index._columns, table._columns)
            plc_table = plc.Table([col.plc_column for col in columns])
        else:
            plc_table = plc.Table([col.plc_column for col in table._columns])
        self.writer.write(plc_table, partitions_info)

    def close(self, metadata_file_path=None) -> np.ndarray | None:
        if not self.initialized:
            return None
        column_chunks_file_paths = []
        if metadata_file_path is not None:
            if is_list_like(metadata_file_path):
                column_chunks_file_paths = list(metadata_file_path)
            else:
                column_chunks_file_paths = [metadata_file_path]
        blob = self.writer.close(column_chunks_file_paths)
        if metadata_file_path is not None:
            return np.asarray(blob.obj)
        return None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def _initialize_chunked_state(
        self, table, num_partitions: int = 1
    ) -> None:
        """Prepares all the values required to build the
        chunked_parquet_writer_options and creates a writer
        """

        # Set the table_metadata
        num_index_cols_meta = 0
        plc_table = plc.Table([col.plc_column for col in table._columns])
        self.tbl_meta = plc.io.types.TableInputMetadata(plc_table)
        if self.index is not False:
            if isinstance(table.index, MultiIndex):
                plc_table = plc.Table(
                    [
                        col.plc_column
                        for col in itertools.chain(
                            table.index._columns, table._columns
                        )
                    ]
                )
                self.tbl_meta = plc.io.types.TableInputMetadata(plc_table)
                for level, idx_name in enumerate(table.index.names):
                    self.tbl_meta.column_metadata[level].set_name(idx_name)
                num_index_cols_meta = len(table.index.names)
            else:
                if table.index.name is not None:
                    plc_table = plc.Table(
                        [
                            col.plc_column
                            for col in itertools.chain(
                                table.index._columns, table._columns
                            )
                        ]
                    )
                    self.tbl_meta = plc.io.types.TableInputMetadata(plc_table)
                    self.tbl_meta.column_metadata[0].set_name(table.index.name)
                    num_index_cols_meta = 1

        for i, name in enumerate(table._column_names, num_index_cols_meta):
            self.tbl_meta.column_metadata[i].set_name(name)
            _set_col_metadata(
                table[name]._column.dtype,
                self.tbl_meta.column_metadata[i],
            )

        index = False if isinstance(table.index, RangeIndex) else self.index
        user_data = [
            {"pandas": ioutils.generate_pandas_metadata(table, index)}
        ] * num_partitions
        comp_type = _get_comp_type(self.compression)
        stat_freq = _get_stat_freq(self.statistics)
        dict_policy = (
            plc.io.types.DictionaryPolicy.ADAPTIVE
            if self.use_dictionary
            else plc.io.types.DictionaryPolicy.NEVER
        )
        options = (
            plc.io.parquet.ChunkedParquetWriterOptions.builder(self.sink)
            .metadata(self.tbl_meta)
            .key_value_metadata(user_data)
            .compression(comp_type)
            .stats_level(stat_freq)
            .row_group_size_bytes(self.row_group_size_bytes)
            .row_group_size_rows(self.row_group_size_rows)
            .max_page_size_bytes(self.max_page_size_bytes)
            .max_page_size_rows(self.max_page_size_rows)
            .max_dictionary_size(self.max_dictionary_size)
            .write_arrow_schema(self.write_arrow_schema)
            .utc_timestamps(self.utc_timestamps)
            .build()
        )
        options.set_dictionary_policy(dict_policy)
        self.writer = plc.io.parquet.ChunkedParquetWriter.from_options(options)
        self.initialized = True


def _parse_bytes(s: str) -> int:
    """Parse byte string to numbers

    Utility function vendored from Dask.

    >>> _parse_bytes('100')
    100
    >>> _parse_bytes('100 MB')
    100000000
    >>> _parse_bytes('100M')
    100000000
    >>> _parse_bytes('5kB')
    5000
    >>> _parse_bytes('5.4 kB')
    5400
    >>> _parse_bytes('1kiB')
    1024
    >>> _parse_bytes('1e6')
    1000000
    >>> _parse_bytes('1e6 kB')
    1000000000
    >>> _parse_bytes('MB')
    1000000
    >>> _parse_bytes(123)
    123
    >>> _parse_bytes('5 foos')
    Traceback (most recent call last):
        ...
    ValueError: Could not interpret 'foos' as a byte unit
    """
    if isinstance(s, (int, float)):
        return int(s)
    s = s.replace(" ", "")
    if not any(char.isdigit() for char in s):
        s = "1" + s

    for i in range(len(s) - 1, -1, -1):
        if not s[i].isalpha():
            break
    index = i + 1

    prefix = s[:index]
    suffix = s[index:]

    try:
        n = float(prefix)
    except ValueError as e:
        raise ValueError(
            "Could not interpret '%s' as a number" % prefix
        ) from e

    try:
        multiplier = BYTE_SIZES[suffix.lower()]
    except KeyError as e:
        raise ValueError(
            "Could not interpret '%s' as a byte unit" % suffix
        ) from e

    result = n * multiplier
    return int(result)


class ParquetDatasetWriter:
    """
    Write a parquet file or dataset incrementally

    Parameters
    ----------
    path : str
        A local directory path or S3 URL. Will be used as root directory
        path while writing a partitioned dataset.
    partition_cols : list
        Column names by which to partition the dataset
        Columns are partitioned in the order they are given
    index : bool, default None
        If ``True``, include the dataframe's index(es) in the file output.
        If ``False``, they will not be written to the file. If ``None``,
        index(es) other than RangeIndex will be saved as columns.
    compression : {'snappy', 'ZSTD', 'LZ4', 'GZIP', None}, default 'snappy'
        Name of the compression to use. Use ``None`` for no compression.
    statistics : {'ROWGROUP', 'PAGE', 'COLUMN', 'NONE'}, default 'ROWGROUP'
        Level at which column statistics should be included in file.
    max_file_size : int or str, default None
        A file size that cannot be exceeded by the writer.
        It is in bytes, if the input is int.
        Size can also be a str in form or "10 MB", "1 GB", etc.
        If this parameter is used, it is mandatory to pass
        `file_name_prefix`.
    file_name_prefix : str
        This is a prefix to file names generated only when
        `max_file_size` is specified.
    storage_options : dict, optional, default None
        Extra options that make sense for a particular storage connection,
        e.g. host, port, username, password, etc. For HTTP(S) URLs the
        key-value pairs are forwarded to ``urllib.request.Request`` as
        header options. For other URLs (e.g. starting with "s3://", and
        "gcs://") the key-value pairs are forwarded to ``fsspec.open``.
        Please see ``fsspec`` and ``urllib`` for more details.

    Notes
    -----
    Remote files are staged locally until ``close()``. If an exception
    leaves the writer context, staged files are discarded without upload.
    Local writes and uploads already in progress cannot be rolled back.
    Write to a separate location and publish it only after success.
    Discard or rebuild incomplete datasets.

    Examples
    --------
    Using a context

    >>> df1 = cudf.DataFrame({"a": [1, 1, 2, 2, 1], "b": [9, 8, 7, 6, 5]})
    >>> df2 = cudf.DataFrame({"a": [1, 3, 3, 1, 3], "b": [4, 3, 2, 1, 0]})
    >>> with ParquetDatasetWriter("./dataset", partition_cols=["a"]) as cw:
    ...     cw.write_table(df1)
    ...     cw.write_table(df2)

    By manually calling ``close()``

    >>> cw = ParquetDatasetWriter("./dataset", partition_cols=["a"])
    >>> cw.write_table(df1)
    >>> cw.write_table(df2)
    >>> cw.close()

    Both the methods will generate the same directory structure

    .. code-block:: none

        dataset/
            a=1
                <filename>.parquet
            a=2
                <filename>.parquet
            a=3
                <filename>.parquet

    """

    @_performance_tracking
    def __init__(
        self,
        path,
        partition_cols,
        index=None,
        compression: Literal["snappy", "ZSTD", "LZ4", "GZIP", None] = "snappy",
        statistics: Literal["ROWGROUP", "PAGE", "COLUMN", "NONE"] = "ROWGROUP",
        max_file_size=None,
        file_name_prefix=None,
        storage_options=None,
        filesystem=None,
    ) -> None:
        if filesystem is not None:
            ioutils._validate_filesystem(filesystem, storage_options)
        self.filesystem = filesystem

        # libcudf's chunked sinks only take local paths, so remote output is
        # staged in a temp dir and uploaded in `close()`.
        is_remote = not ioutils._is_local_filesystem(
            ioutils._ensure_filesystem(
                filesystem, ioutils.stringify_pathlike(path), storage_options
            )
        )

        if is_remote:
            self.fs_meta = {"is_remote": True, "actual_path": path}
            self.dir_: tempfile.TemporaryDirectory | None = (
                tempfile.TemporaryDirectory()
            )
            self.path = self.dir_.name
        else:
            self.fs_meta = {}
            self.dir_ = None
            self.path = path

        self.common_args = {
            "index": index,
            "compression": compression,
            "statistics": statistics,
        }
        self.partition_cols = partition_cols
        # Collection of `ParquetWriter`s, and the corresponding
        # partition_col values they're responsible for
        # (``None`` once a writer has been closed because all of its files
        # were rotated out)
        self._chunked_writers: list[
            tuple[ParquetWriter, list[str], str] | None
        ] = []
        # Paths each writer may still write to; the writer is closed once
        # empty. Files from one `write_table` call share a writer, so a
        # partition that is not written again keeps it open until `close()`
        self._live_paths: list[set[str]] = []
        # Footer metadata of writers closed early, keyed by writer index
        self._closed_metadata: dict[int, np.ndarray | None] = {}
        # Map of partition_col values to their ParquetWriter's index
        # in self._chunked_writers for reverse lookup
        self.path_cw_map: dict[str, int] = {}
        self.storage_options = storage_options
        self.filename = file_name_prefix
        self.max_file_size = max_file_size
        if max_file_size is not None:
            if file_name_prefix is None:
                raise ValueError(
                    "file_name_prefix cannot be None if max_file_size is "
                    "passed"
                )
            self.max_file_size = _parse_bytes(max_file_size)

        self._file_sizes: dict[str, int] = {}
        # Files that hit `max_file_size` and must not be written again
        self._rotated_paths: set[str] = set()

    @_performance_tracking
    def write_table(self, df):
        """
        Write a dataframe to the file/dataset
        """
        part_names, grouped_df, part_offsets = _get_groups_and_offsets(
            df=df,
            partition_cols=self.partition_cols,
            preserve_index=self.common_args["index"],
        )
        if self.fs_meta.get("is_remote", False):
            # `self.path` is the local staging dir (see `__init__`)
            fs = ioutils._ensure_filesystem(None, self.path, None)
        else:
            fs = ioutils._ensure_filesystem(
                self.filesystem, self.path, self.storage_options
            )
        fs.mkdirs(self.path, exist_ok=True)

        full_paths = []
        metadata_file_paths = []
        full_offsets = [0]
        rotated_paths = set()

        for idx, keys in enumerate(part_names.itertuples(index=False)):
            subdir = fs.sep.join(
                [
                    f"{name}={val}"
                    for name, val in zip(
                        self.partition_cols, keys, strict=True
                    )
                ]
            )
            prefix = fs.sep.join([self.path, subdir])
            fs.mkdirs(prefix, exist_ok=True)
            current_offset = (part_offsets[idx], part_offsets[idx + 1])
            num_chunks = 1
            parts = 1

            if self.max_file_size is not None:
                # get the current partition
                start, end = current_offset
                sliced_df = grouped_df[start:end]

                current_file_size = _get_estimated_file_size(sliced_df)
                if current_file_size > self.max_file_size:
                    # if the file is too large, compute metadata for
                    # smaller chunks
                    parts = math.ceil(current_file_size / self.max_file_size)
                    new_offsets = list(
                        range(start, end, int((end - start) / parts))
                    )[1:]
                    new_offsets.append(end)
                    num_chunks = len(new_offsets)
                    parts = len(new_offsets)
                    full_offsets.extend(new_offsets)
                else:
                    full_offsets.append(end)

                curr_file_num = 0
                num_chunks = 0
                while num_chunks < parts:
                    new_file_name = f"{self.filename}_{curr_file_num}.parquet"
                    new_full_path = fs.sep.join([prefix, new_file_name])

                    # Check if the same `new_file_name` exists and
                    # generate a `new_file_name`
                    while new_full_path in self._file_sizes and (
                        new_full_path in self._rotated_paths
                        or (
                            self._file_sizes[new_full_path]
                            + (current_file_size / parts)
                        )
                        > self.max_file_size
                    ):
                        # This file is full and will not be written again
                        rotated_paths.add(new_full_path)
                        curr_file_num += 1
                        new_file_name = (
                            f"{self.filename}_{curr_file_num}.parquet"
                        )
                        new_full_path = fs.sep.join([prefix, new_file_name])

                    self._file_sizes[new_full_path] = self._file_sizes.get(
                        new_full_path, 0
                    ) + (current_file_size / parts)
                    full_paths.append(new_full_path)
                    metadata_file_paths.append(
                        fs.sep.join([subdir, new_file_name])
                    )
                    num_chunks += 1
                    curr_file_num += 1
            else:
                self.filename = self.filename or _generate_filename()
                full_path = fs.sep.join([prefix, self.filename])
                full_paths.append(full_path)
                metadata_file_paths.append(
                    fs.sep.join([subdir, self.filename])
                )
                full_offsets.append(current_offset[1])

        paths, metadata_file_paths, offsets = (
            full_paths,
            metadata_file_paths,
            full_offsets,
        )
        existing_cw_batch = defaultdict(dict)
        new_cw_paths = []
        partition_info = [(i, j - i) for i, j in itertools.pairwise(offsets)]

        for path, part_info, meta_path in zip(
            paths,
            partition_info,
            metadata_file_paths,
            strict=True,
        ):
            if path in self.path_cw_map:  # path is a currently open file
                cw_idx = self.path_cw_map[path]
                existing_cw_batch[cw_idx][path] = part_info
            else:  # path not currently handled by any chunked writer
                new_cw_paths.append((path, part_info, meta_path))

        # Write out the parts of grouped_df currently handled by existing cw's
        for cw_idx, path_to_part_info_map in existing_cw_batch.items():
            cw, cw_paths, _ = self._chunked_writers[cw_idx]
            # match found paths with this cw's paths and nullify partition info
            # for partition_col values not in this batch
            this_cw_part_info = [
                path_to_part_info_map.get(path, (0, 0)) for path in cw_paths
            ]
            cw.write_table(grouped_df, this_cw_part_info)

        # Release retired writers before opening any replacement files
        self._release_rotated_writers(rotated_paths)

        if new_cw_paths:
            # Create new cw for unhandled paths encountered in this write_table
            new_paths, part_info, meta_paths = zip(*new_cw_paths, strict=True)
            self._chunked_writers.append(
                (
                    ParquetWriter(new_paths, **self.common_args),
                    new_paths,
                    meta_paths,
                )
            )
            new_cw_idx = len(self._chunked_writers) - 1
            self._live_paths.append(set(new_paths))
            self.path_cw_map.update({k: new_cw_idx for k in new_paths})
            self._chunked_writers[-1][0].write_table(grouped_df, part_info)

    def _release_rotated_writers(self, rotated_paths) -> None:
        """Close writers whose files have all been rotated out."""
        self._rotated_paths.update(rotated_paths)
        for path in rotated_paths:
            cw_idx = self.path_cw_map.pop(path, None)
            if cw_idx is None:
                continue
            live = self._live_paths[cw_idx]
            live.discard(path)
            if not live:
                entry = self._chunked_writers[cw_idx]
                assert entry is not None
                writer, _, meta_paths = entry
                self._closed_metadata[cw_idx] = writer.close(
                    metadata_file_path=meta_paths
                )
                self._chunked_writers[cw_idx] = None

    def _close_writers(self, return_metadata):
        metadata = []
        for idx, entry in enumerate(self._chunked_writers):
            if entry is None:
                metadata.append(self._closed_metadata.pop(idx))
            else:
                cw, _, meta_path = entry
                metadata.append(
                    cw.close(
                        metadata_file_path=meta_path
                        if return_metadata
                        else None
                    )
                )
        self._chunked_writers = []
        self._live_paths = []
        self.path_cw_map = {}

        return metadata

    @_performance_tracking
    def close(self, return_metadata=False):
        """
        Close all open files and upload staged remote output. Optionally
        return footer metadata as a binary blob.
        """

        metadata = self._close_writers(return_metadata)
        if self.fs_meta.get("is_remote", False):
            local_path = self.path
            remote_path = self.fs_meta["actual_path"]
            fs = ioutils._ensure_filesystem(
                self.filesystem, remote_path, self.storage_options
            )
            # Trailing slash: upload the dir's contents, not the dir itself
            fs.put(local_path.rstrip("/") + "/", remote_path, recursive=True)
            shutil.rmtree(self.path)

        if self.dir_ is not None:
            self.dir_.cleanup()

        if return_metadata:
            return (
                merge_parquet_filemetadata(metadata)
                if len(metadata) > 1
                else metadata[0]
            )

    def __enter__(self):
        return self

    def __exit__(self, exc_type, *args):
        if exc_type is not None and self.dir_ is not None:
            with self.dir_:
                self._close_writers(return_metadata=False)
        else:
            self.close()


def _hive_dirname(name, val):
    # Simple utility to produce hive directory name
    if pd.isna(val):
        val = "__HIVE_DEFAULT_PARTITION__"
    return f"{name}={val}"


def _set_col_metadata(
    dtype: DtypeObj,
    col_meta: plc.io.types.ColumnInMetadata,
    force_nullable_schema: bool = False,
    path: str | None = None,
    skip_compression: set[Hashable] | None = None,
    column_encoding: dict[
        Hashable,
        Literal[
            "PLAIN",
            "DICTIONARY",
            "DELTA_BINARY_PACKED",
            "DELTA_LENGTH_BYTE_ARRAY",
            "DELTA_BYTE_ARRAY",
            "BYTE_STREAM_SPLIT",
            "USE_DEFAULT",
        ],
    ]
    | None = None,
    column_type_length: dict | None = None,
    output_as_binary: set[Hashable] | None = None,
    file_columns: set[Hashable] | None = None,
) -> None:
    need_path = (
        skip_compression is not None
        or column_encoding is not None
        or column_type_length is not None
        or output_as_binary is not None
        or file_columns is not None
    )
    name = col_meta.get_name() if need_path else None
    full_path = (
        path + "." + name if (path is not None and name is not None) else name
    )

    if force_nullable_schema:
        # Only set nullability if `force_nullable_schema`
        # is true.
        col_meta.set_nullability(True)

    if skip_compression is not None and full_path in skip_compression:
        col_meta.set_skip_compression(True)

    if column_encoding is not None and full_path in column_encoding:
        encoding = column_encoding[full_path]
        if encoding is None:
            c_encoding = plc.io.types.ColumnEncoding.USE_DEFAULT
        else:
            enc = str(encoding).upper()
            c_encoding = getattr(plc.io.types.ColumnEncoding, enc, None)
            if c_encoding is None:
                raise ValueError("Unsupported `column_encoding` type")
        col_meta.set_encoding(c_encoding)

    if column_type_length is not None and full_path in column_type_length:
        col_meta.set_output_as_binary(True)
        col_meta.set_type_length(column_type_length[full_path])

    if output_as_binary is not None and full_path in output_as_binary:
        col_meta.set_output_as_binary(True)

    if file_columns is not None and full_path in file_columns:
        col_meta.set_struct_column_as_file()

    if isinstance(dtype, StructDtype):
        for i, (name, field_dtype) in enumerate(dtype.fields.items()):
            col_meta.child(i).set_name(name)
            _set_col_metadata(
                field_dtype,
                col_meta.child(i),
                force_nullable_schema,
                full_path,
                skip_compression,
                column_encoding,
                column_type_length,
                output_as_binary,
                file_columns,
            )
    elif isinstance(dtype, ListDtype):
        if full_path is not None:
            full_path = full_path + ".list"
            col_meta.child(1).set_name("element")
        _set_col_metadata(
            dtype.element_type,
            col_meta.child(1),
            force_nullable_schema,
            full_path,
            skip_compression,
            column_encoding,
            column_type_length,
            output_as_binary,
            file_columns,
        )
    elif isinstance(dtype, DecimalDtype):
        col_meta.set_decimal_precision(dtype.precision)


def _get_comp_type(
    compression: Literal[
        "snappy",
        "SNAPPY",
        "GZIP",
        "BROTLI",
        "LZ4",
        "ZSTD",
        "ZLIB",
        "NONE",
        None,
    ],
) -> plc.io.types.CompressionType:
    if compression is None or compression == "NONE":
        return plc.io.types.CompressionType.NONE
    result = getattr(plc.io.types.CompressionType, compression.upper(), None)
    if result is None:
        raise ValueError("Unsupported `compression` type")
    return result


def _get_stat_freq(
    statistics: Literal["ROWGROUP", "PAGE", "COLUMN", "NONE"],
) -> plc.io.types.StatisticsFreq:
    result = getattr(
        plc.io.types.StatisticsFreq, f"STATISTICS_{statistics.upper()}", None
    )
    if result is None:
        raise ValueError("Unsupported `statistics_freq` type")
    return result


def _range_name(name):
    # JSON encodes tuple names (including nested tuples) as arrays.
    return tuple(map(_range_name, name)) if isinstance(name, list) else name


def _join_parquet_ranges(parts: list[range], name: Hashable) -> Index:
    """Keep regular labels lazy and materialize other ranges in one batch."""
    first = parts[0]
    limits = np.iinfo(np.int64)
    if len(parts) == 1:
        if limits.min <= first.step <= limits.max:
            return RangeIndex(first, name=name)
        return Index(list(first), name=name)

    step = first.step if len(first) > 1 else parts[1].start - first.start
    # Two int64 labels can be farther apart than an int64 step can encode.
    if (
        step
        and limits.min <= step <= limits.max
        and all(
            curr.start == prev[-1] + step
            and (len(curr) == 1 or curr.step == step)
            for prev, curr in itertools.pairwise(parts)
        )
    ):
        return RangeIndex(first.start, parts[-1][-1] + step, step, name=name)

    # An unrepresentable step can span at most two valid int64 labels.
    # Send those as singleton sequences in the same batch.
    sequences = []
    for part in parts:
        if limits.min <= part.step <= limits.max:
            sequences.append(part)
        else:
            sequences.extend(range(label, label + 1) for label in part)
    starts = as_column([p.start for p in sequences], dtype=np.dtype("int64"))
    sizes = as_column([len(p) for p in sequences], dtype=np.dtype("int32"))
    steps = as_column([p.step for p in sequences], dtype=np.dtype("int64"))
    with access_columns(starts, sizes, steps, mode="read", scope="internal"):
        labels = plc.lists.sequences(
            starts.plc_column, sizes.plc_column, steps.plc_column
        ).child(1)
    return Index._from_column(ColumnBase.from_pylibcudf(labels), name=name)


def _parquet_file_range(descriptor):
    # A malformed pandas range must not make a readable fragment unusable.
    try:
        labels = range(
            descriptor["start"], descriptor["stop"], descriptor["step"]
        )
        name = _range_name(descriptor["name"])
        hash(name)
        if len(labels):
            limits = np.iinfo(np.int64)
            if not all(
                limits.min <= x <= limits.max for x in (labels[0], labels[-1])
            ):
                return None, None
    except (KeyError, TypeError, ValueError, OverflowError):
        return None, None
    return labels, name


def _parquet_range_index(
    descriptors,
    rows_per_file,
    rows_per_group,
    row_groups,
    skip_rows,
    nrows,
    use_pandas_metadata,
    partition_offset,
):
    selected = []
    names = set()
    # Only windows fall back to positions across all contributing files.
    # Explicit groups can recover each file's labels independently.
    positional = not use_pandas_metadata and (
        len(rows_per_file) > 1 or row_groups is not None
    )
    if (
        row_groups is None
        and (skip_rows > 0 or nrows >= 0)
        and not positional
        and len(descriptors) < len(rows_per_file)
    ):
        offset = 0
        for i, size in enumerate(rows_per_file):
            if (
                i not in descriptors
                and size
                and offset + size > skip_rows
                and (nrows < 0 or offset < skip_rows + nrows)
            ):
                positional = True
                break
            offset += size

    # Apply dataset offsets to synthetic labels only. A selected portion
    # of a stored range can itself look like a default RangeIndex.
    offset = partition_offset or 0
    for i, size in enumerate(rows_per_file):
        labels, name = descriptors.get(i, (None, None))
        # A fragment can inherit the range of a larger, unsliced Arrow table.
        synthetic = (
            positional
            or labels is None
            or len(labels) != size
            or (labels.start == 0 and labels.step == 1 and name is None)
        )
        if synthetic:
            name = None
            start = offset if row_groups is None else 0
            labels = range(start, start + size)

        if row_groups is not None:
            bounds = list(itertools.accumulate(rows_per_group[i], initial=0))
            for group in row_groups[i]:
                part = labels[bounds[group] : bounds[group + 1]]
                if part:
                    # In Hive datasets, count selected rows across partitions.
                    # Otherwise explicit groups use file-local row positions.
                    if synthetic and partition_offset is not None:
                        part = range(offset, offset + len(part))
                    offset += len(part)
                    selected.append(part)
                    names.add(name)
        else:
            offset += size
            start = min(skip_rows, size)
            skip_rows -= start
            part = labels[start : start + nrows if nrows >= 0 else None]
            if len(rows_per_file) == 1 and not part:
                return RangeIndex(part, name=name)
            if part:
                selected.append(part)
                names.add(name)
            if nrows >= 0:
                nrows -= len(part)
            if nrows == 0 and selected:
                break

    if not selected:
        if len(rows_per_file) == 1:
            return RangeIndex(labels[:0], name=name)
        names = (
            set() if positional else {name for _, name in descriptors.values()}
        )
        return RangeIndex(0, name=names.pop() if len(names) == 1 else None)
    return _join_parquet_ranges(
        selected, names.pop() if len(names) == 1 else None
    )


def _process_metadata(
    df: DataFrame,
    names: Sequence[str],
    per_file_user_data: list,
    rows_per_file: list[int],
    row_groups,
    rows_per_group: list[list[int]],
    use_pandas_metadata: bool,
    *,
    filtered: bool,
    filtered_row_groups: bool,
    columns: Sequence[str] | None,
    filter_indexes: list[dict[str, Series]] | None,
    case_sensitive_names: bool,
    fieldless_files: set[int] | None,
    partition_offset: int | None = None,
    nrows: int = -1,
    skip_rows: int = 0,
) -> DataFrame:
    index_col = None
    range_descriptors = {}
    column_index_type = None
    index_col_names = {}
    meta = None
    file_start = 0
    first_index = None
    for i, single_file in enumerate(per_file_user_data):
        if i and rows_per_file:
            file_start += rows_per_file[i - 1]
        if b"pandas" not in single_file:
            continue
        json_str = single_file[b"pandas"].decode("utf-8")
        meta = json.loads(json_str)
        file_is_range_index, file_index_col, column_index_type = (
            _parse_metadata(meta)
        )
        if file_is_range_index:
            labels, name = _parquet_file_range(file_index_col[0])
            range_descriptors[i] = labels, name
            # In full reads, no decoded fields means the file is fieldless.
            # A projection can hide fields, so check the original footer.
            if (
                not filtered
                and not names
                and not meta["columns"]
                and labels is not None
                and not rows_per_file[i]
                and (fieldless_files is None or i in fieldless_files)
            ):
                rows_per_file[i] = len(labels)
        elif "index_columns" in meta:
            if i == 0:
                first_index = file_index_col
            # Keep the index schema on empty reads. Otherwise only a file
            # contributing rows can turn a data column into an index.
            if row_groups is not None:
                selected = any(
                    not rows_per_group or rows_per_group[i][g]
                    for g in row_groups[i]
                )
            else:
                selected = not rows_per_file or (
                    rows_per_file[i] > 0
                    and file_start + rows_per_file[i] > skip_rows
                    and (nrows < 0 or file_start < skip_rows + nrows)
                )
            if len(df) and not selected:
                continue
            # An explicit empty index_columns list makes the fields data
            # columns. Keep them as data if the selected files disagree.
            if index_col is None:
                index_col = meta["index_columns"]
                index_col_names = {
                    idx_col: c["name"]
                    for idx_col in index_col
                    for c in meta["columns"]
                    if c["field_name"] == idx_col
                }
            elif index_col != meta["index_columns"]:
                index_col = []

    if meta is not None:
        # Book keep each column metadata as the order
        # of `meta["columns"]` and `column_names` are not
        # guaranteed to be deterministic and same always.
        meta_data_per_column = {
            col_meta["name"]: col_meta for col_meta in meta["columns"]
        }

        # update the decimal precision of each column
        for col in names:
            if isinstance(df._data[col].dtype, DecimalDtype):
                df._data[col].dtype.precision = meta_data_per_column[col][  # type: ignore[union-attr]
                    "metadata"
                ]["precision"]
            elif (
                isinstance(df._data[col].dtype, pd.StringDtype)
                and col in meta_data_per_column
                and meta_data_per_column[col]["pandas_type"] == "empty"
                and meta_data_per_column[col]["numpy_type"] == "object"
            ):
                df._data[col] = df._data[col].astype(np.dtype("object"))

    # An available index field takes precedence over another file's range.
    has_index = bool(index_col and set(index_col).issubset(names))
    if (
        first_index
        and use_pandas_metadata
        and first_index != index_col
        and columns is not None
    ):
        # libcudf prepends the first file's index fields to the projection.
        # Restore the requested data columns in their original order.
        key = str if case_sensitive_names else str.lower
        available = {key(col): col for col in names}
        requested = dict.fromkeys(
            col if col in available else col.partition(".")[0]
            for col in map(key, columns)
        )
        if has_index and index_col is not None:
            requested.update(dict.fromkeys(map(key, index_col)))
        names = [available[col] for col in requested if col in available]
        df = df[names] if names else DataFrame()

    if filter_indexes is not None:
        physical = index_col if has_index and index_col else ()
        filter_indexes.append({key: df[key] for key in physical})

    empty_columns = columns is not None and len(columns) == 0
    recover_empty_rows = (
        (empty_columns or not names) and not filtered and PYARROW_GE_26
    )
    if partition_offset:
        df.index = RangeIndex(partition_offset, partition_offset + len(df))
    if range_descriptors and not has_index:
        if filtered or (empty_columns and not recover_empty_rows):
            return df
        df.index = _parquet_range_index(
            range_descriptors,
            rows_per_file,
            rows_per_group,
            row_groups,
            skip_rows,
            nrows,
            # Groups selected for row-wise filtering use file positions.
            use_pandas_metadata and not filtered_row_groups,
            partition_offset,
        )
        recover_empty_rows = False
    elif index_col:
        if has_index:
            index_data = df[index_col]
            actual_index_names = iter(index_col_names.values())
            if index_data._num_columns == 1:
                idx = Index._from_column(
                    index_data._columns[0], name=next(actual_index_names)
                )
            else:
                idx = MultiIndex.from_frame(
                    index_data, names=list(actual_index_names)
                )
            df = df.drop(columns=index_col)
            df.index = idx
            recover_empty_rows = False
        else:
            if use_pandas_metadata:
                df.index.names = index_col

    if recover_empty_rows and len(df.index) == 0:
        if row_groups is not None:
            count = 0
            for sizes, groups in zip(rows_per_group, row_groups, strict=True):
                count += sum(sizes[group] for group in groups)
        else:
            count = max(sum(rows_per_file) - skip_rows, 0)
            if nrows >= 0:
                count = min(count, nrows)
        start = partition_offset or 0
        df.index = RangeIndex(start, start + count)

    if df._num_columns == 0 and column_index_type is not None:
        df._data.label_dtype = column_index_type

    return df


def is_supported_read_parquet(
    compression: Literal["SNAPPY", "GZIP", "BROTLI", "LZ4", "ZSTD", "NONE"],
) -> bool:
    """Check if the compression type is supported for reading Parquet files.

    Parameters
    ----------
    compression : str
        The compression type to check (e.g., "SNAPPY", "GZIP", "LZ4")

    Returns
    -------
    bool
        True if the compression type is supported for reading Parquet files

    Examples
    --------
    >>> import cudf
    >>> cudf.io.parquet.is_supported_read_parquet("LZ4")  # doctest: +SKIP
    True
    """
    return plc.io.parquet.is_supported_read_parquet(
        _get_comp_type(compression)
    )


def is_supported_write_parquet(
    compression: Literal["SNAPPY", "GZIP", "BROTLI", "LZ4", "ZSTD", "NONE"],
) -> bool:
    """Check if the compression type is supported for writing Parquet files.

    Parameters
    ----------
    compression : str
        The compression type to check (e.g., "SNAPPY", "GZIP", "LZ4")

    Returns
    -------
    bool
        True if the compression type is supported for writing Parquet files

    Examples
    --------
    >>> import cudf
    >>> cudf.io.parquet.is_supported_write_parquet("SNAPPY")  # doctest: +SKIP
    True
    """
    return plc.io.parquet.is_supported_write_parquet(
        _get_comp_type(compression)
    )
