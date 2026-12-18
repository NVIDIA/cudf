# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from cpython.buffer cimport PyBUF_READ
from cpython.bytes cimport PyBytes_AsString, PyBytes_FromStringAndSize
from cpython.memoryview cimport PyMemoryView_FromMemory

from cython.operator cimport dereference

from libc.stdint cimport int32_t, uint8_t, uintptr_t

from libcpp cimport bool
from libcpp.memory cimport unique_ptr
from libcpp.string cimport string
from libcpp.utility cimport move
from libcpp.vector cimport vector

from pylibcudf.io._file_descriptor_source cimport file_descriptor_source
from pylibcudf.io.datasource cimport Datasource

from pylibcudf.libcudf.io.data_sink cimport data_sink
from pylibcudf.libcudf.io.datasource cimport (
    datasource, make_datasources, make_file_source_with_descriptor,
)
from pylibcudf.libcudf.io.types cimport (
    const_byte,
    column_encoding,
    column_in_metadata,
    column_name_info,
    filepath_source,
    partition_info,
    source_info,
    table_input_metadata,
    table_with_metadata,
)
from pylibcudf.libcudf.types cimport size_type
from pylibcudf.libcudf.utilities.span cimport device_span, host_span

from pylibcudf.span import is_span

from rmm.pylibrmm.memory_resource cimport DeviceMemoryResource

from collections.abc import Mapping, Sequence
import codecs
import errno
import io
import os
import re
from threading import Lock
from typing import TYPE_CHECKING, Any, TypeAlias

from pylibcudf.libcudf.io.json import \
    json_recovery_mode_t as JSONRecoveryMode  # no-cython-lint
from pylibcudf.libcudf.io.types import (
    column_encoding as ColumnEncoding,  # no-cython-lint
    compression_type as CompressionType,  # no-cython-lint
    dictionary_policy as DictionaryPolicy,  # no-cython-lint
    overflow_policy as OverflowPolicy,  # no-cython-lint
    quote_style as QuoteStyle,  # no-cython-lint
    statistics_freq as StatisticsFreq,  # no-cython-lint
)

if TYPE_CHECKING:
    from pylibcudf.column import Column
    from pylibcudf.span import Span

__all__ = [
    "ColumnEncoding",
    "ColumnInMetadata",
    "CompressionType",
    "DictionaryPolicy",
    "FilepathSource",
    "JSONRecoveryMode",
    "OverflowPolicy",
    "PartitionInfo",
    "QuoteStyle",
    "SinkInfo",
    "SourceInfo",
    "StatisticsFreq",
    "TableInputMetadata",
    "TableWithMetadata",
]

ColumnNameSpec: TypeAlias = tuple[str, list["ColumnNameSpec"]]
ChildNameSpec: TypeAlias = Mapping[str, "ChildNameSpec"]

cdef class PartitionInfo:
    """
    Information used while writing partitioned datasets.

    Parameters
    ----------
    start_row : int
        The start row of the partition.

    num_rows : int
        The number of rows in the partition.
    """
    def __init__(self, size_type start_row, size_type num_rows):
        self.c_obj = partition_info(start_row, num_rows)


cdef class ColumnInMetadata:
    """
    Metadata for a column
    """

    def __init__(self):
        raise ValueError(
            "ColumnInMetadata should not be constructed directly. "
            "Use one of the factories."
        )

    @staticmethod
    cdef ColumnInMetadata from_libcudf(
        column_in_metadata* metadata, TableInputMetadata owner
    ):
        """
        A Python representation of `column_in_metadata`.

        Parameters
        ----------
        metadata : column_in_metadata*
            Raw pointer to C++ metadata.
        owner : TableInputMetadata
            Owning table input metadata that manages lifetime of the raw pointer.
        """
        cdef ColumnInMetadata out = ColumnInMetadata.__new__(ColumnInMetadata)
        out.c_obj = metadata
        out.owner = owner
        return out

    cpdef ColumnInMetadata set_name(self, str name):
        """
        Set the name of this column.

        Parameters
        ----------
        name : str
            Name of the column

        Returns
        -------
        ColumnInMetadata
        """
        dereference(self.c_obj).set_name(name.encode())
        return self

    cpdef ColumnInMetadata set_nullability(self, bool nullable):
        """
        Set the nullability of this column.

        Parameters
        ----------
        nullable : bool
            Whether this column is nullable

        Returns
        -------
        ColumnInMetadata
        """
        dereference(self.c_obj).set_nullability(nullable)
        return self

    cpdef ColumnInMetadata set_list_column_as_map(self):
        """
        Specify that this list column should be encoded as a map in the
        written file.

        Returns
        -------
        ColumnInMetadata
        """
        dereference(self.c_obj).set_list_column_as_map()
        return self

    cpdef ColumnInMetadata set_struct_column_as_file(self):
        """
        Specify that this struct column should be encoded with the Parquet
        FILE logical type in the written file.

        Returns
        -------
        ColumnInMetadata
        """
        dereference(self.c_obj).set_struct_column_as_file()
        return self

    cpdef ColumnInMetadata set_int96_timestamps(self, bool req):
        """
        Specifies whether this timestamp column should be encoded using
        the deprecated int96.

        Parameters
        ----------
        req : bool
            True = use int96 physical type. False = use int64 physical type.

        Returns
        -------
        ColumnInMetadata
        """
        dereference(self.c_obj).set_int96_timestamps(req)
        return self

    cpdef ColumnInMetadata set_decimal_precision(self, uint8_t precision):
        """
        Set the decimal precision of this column.
        Only valid if this column is a decimal (fixed-point) type.

        Parameters
        ----------
        precision : int
            The integer precision to set for this decimal column

        Returns
        -------
        ColumnInMetadata
        """
        dereference(self.c_obj).set_decimal_precision(precision)
        return self

    cpdef ColumnInMetadata child(self, size_type i):
        """
        Get reference to a child of this column.

        Parameters
        ----------
        i : int
            Index of the child to get.

        Returns
        -------
        ColumnInMetadata
        """
        cdef column_in_metadata* child_c_obj = &dereference(self.c_obj).child(i)
        return ColumnInMetadata.from_libcudf(child_c_obj, self.owner)

    cpdef ColumnInMetadata set_output_as_binary(self, bool binary):
        """
        Specifies whether this column should be written as binary or string data.

        Parameters
        ----------
        binary : bool
            True = use binary data type. False = use string data type

        Returns
        -------
        ColumnInMetadata
        """
        dereference(self.c_obj).set_output_as_binary(binary)
        return self

    cpdef ColumnInMetadata set_type_length(self, int32_t type_length):
        """
        Sets the length of fixed length data.

        Parameters
        ----------
        type_length : int
            Size of the data type in bytes

        Returns
        -------
        ColumnInMetadata
        """
        dereference(self.c_obj).set_type_length(type_length)
        return self

    cpdef ColumnInMetadata set_skip_compression(self, bool skip):
        """
        Specifies whether this column should not be compressed
        regardless of the compression.

        Parameters
        ----------
        skip : bool
            If `true` do not compress this column

        Returns
        -------
        ColumnInMetadata
        """
        dereference(self.c_obj).set_skip_compression(skip)
        return self

    cpdef ColumnInMetadata set_encoding(self, column_encoding encoding):
        """
        Specifies whether this column should not be compressed
        regardless of the compression.

        Parameters
        ----------
        encoding : ColumnEncoding
            The encoding to use

        Returns
        -------
        ColumnInMetadata
        """
        dereference(self.c_obj).set_encoding(encoding)
        return self

    cpdef str get_name(self):
        """
        Get the name of this column.

        Returns
        -------
        str
            The name of this column
        """
        return dereference(self.c_obj).get_name().decode()


cdef class TableInputMetadata:
    """
    Metadata for a table

    Parameters
    ----------
    table : Table
        The Table to construct metadata for
    """
    def __init__(self, Table table):
        self.c_obj = table_input_metadata(table.view())

    @property
    def column_metadata(self) -> list[ColumnInMetadata]:
        return [
            ColumnInMetadata.from_libcudf(&self.c_obj.column_metadata[i], self)
            for i in range(self.c_obj.column_metadata.size())
        ]


cdef class TableWithMetadata:
    """A container holding a table and its associated metadata
    (e.g. column names)

    For details, see :cpp:class:`cudf::io::table_with_metadata`.

    Parameters
    ----------
    tbl : Table
        The input table.
    column_names : list
        A list of tuples each containing the name of each column
        and the names of its child columns (in the same format).
        e.g.
        [("id", []), ("name", [("first", []), ("last", [])])]

    """
    def __init__(
        self, Table tbl, list column_names: list[ColumnNameSpec]
    ):
        self.tbl = tbl

        self.metadata.schema_info = self._make_column_info(column_names)

    __hash__ = None

    cdef vector[column_name_info] _make_column_info(self, list column_names):
        cdef vector[column_name_info] col_name_infos
        cdef column_name_info info

        col_name_infos.reserve(len(column_names))

        for name, child_names in column_names:
            if not isinstance(name, str):
                raise ValueError("Column name must be a string!")

            info.name = <string> name.encode()
            info.children = self._make_column_info(child_names)

            col_name_infos.push_back(info)

        return col_name_infos

    @property
    def columns(self) -> tuple[Column, ...]:
        """
        Return a tuple containing the columns of the table
        """
        return self.tbl.columns()

    cdef list _make_columns_list(self, dict child_dict):
        cdef list names = []
        for child in child_dict:
            grandchildren = self._make_columns_list(child_dict[child])
            names.append((child, grandchildren))
        return names

    def column_names(
        self, include_children: bool = False
    ) -> list[str] | list[ColumnNameSpec]:
        """
        Return a list containing the column names of the table
        """
        cdef list names = []
        cdef str name
        cdef dict child_names = self.child_names
        for col_info in self.metadata.schema_info:
            name = col_info.name.decode()
            if include_children:
                children = self._make_columns_list(child_names[name])
                names.append((name, children))
            else:
                names.append(name)
        return names

    @property
    def child_names(self) -> ChildNameSpec:
        """
        Return a dictionary mapping the names of columns with children
        to the names of their child columns. Columns without children
        get an empty dictionary.
        """
        return TableWithMetadata._parse_col_names(self.metadata.schema_info)

    @staticmethod
    cdef dict _parse_col_names(vector[column_name_info] infos):
        cdef dict child_names
        cdef dict names = {}
        for col_info in infos:
            child_names = TableWithMetadata._parse_col_names(col_info.children)
            names[col_info.name.decode()] = child_names
        return names

    @staticmethod
    cdef TableWithMetadata from_libcudf(
        table_with_metadata& tbl_with_meta,
        object stream,
        DeviceMemoryResource mr
    ):
        """Create a Python TableWithMetadata from a libcudf table_with_metadata"""
        assert stream is not None, "stream cannot be None"
        assert mr is not None, "mr cannot be None"
        cdef TableWithMetadata out = TableWithMetadata.__new__(TableWithMetadata)
        out.tbl = Table.from_libcudf(move(tbl_with_meta.tbl), stream, mr)
        out.metadata = tbl_with_meta.metadata
        return out

    @property
    def per_file_user_data(self) -> list[Mapping[bytes, bytes]]:
        """
        Returns a list containing a dict
        containing file-format specific metadata,
        for each file being read in.
        """
        return self.metadata.per_file_user_data

    @property
    def num_rows_per_source(self) -> list[int]:
        """
        Returns a list containing the number
        of rows for each file being read in.
        """
        return self.metadata.num_rows_per_source

    # The following functions are currently only for Parquet reader
    @property
    def num_input_row_groups(self) -> int:
        """
        Returns the total number of input
        Parquet row groups across all data sources.
        """
        return self.metadata.num_input_row_groups

    @property
    def num_row_groups_after_stats_filter(self) -> int | None:
        """
        Returns the number of remaining Parquet row groups
        after stats filter. None if no filtering done.
        """
        if self.metadata.num_row_groups_after_stats_filter.has_value():
            return self.metadata.num_row_groups_after_stats_filter.value()
        return None

    @property
    def num_row_groups_after_bloom_filter(self) -> int | None:
        """
        Returns the number of remaining Parquet row groups
        after bloom filter. None if no filtering done.
        """
        if self.metadata.num_row_groups_after_bloom_filter.has_value():
            return self.metadata.num_row_groups_after_bloom_filter.value()
        return None


cdef class FilepathSource:
    """
    A file path or URL with an optional known size in bytes.

    When ``size`` is set for a remote URL, libcudf passes it to KvikIO at open
    time so the remote server is not queried for file size (avoiding HEAD
    requests). An incorrect size will cause read failures.

    Parameters
    ----------
    path : str or os.PathLike
        Path or URL of the input file.
    size : int, optional
        Known file size in bytes. Omit to query size via KvikIO (HEAD for remote URLs).
    """

    def __init__(self, path: str | os.PathLike[Any], size: int | None = None):
        self.path = os.fspath(path)
        self.size = size


cdef class SourceInfo:
    """
    A class containing details on a source to read from.

    For details, see :cpp:class:`cudf::io::source_info`.

    Parameters
    ----------
    sources : List[Union[
        str,
        os.PathLike,
        FilepathSource,
        bytes,
        io.BytesIO,
        DataSource,
        rmm.DeviceBuffer,
    ]]
        A homogeneous list of sources to read from. Mixing
        different types of sources will raise a `ValueError`.
        If an empty list, constructs an empty SourceInfo.
    """

    def __init__(
        self,
        sources: (
            Sequence[str]
            | Sequence[os.PathLike[Any]]
            | Sequence[FilepathSource]
            | Sequence[Datasource]
            | Sequence[io.StringIO]
            | Sequence[bytes]
            | Sequence[io.BytesIO]
            | Sequence[Span]
        ),
    ):
        if not sources:
            self.c_obj = move(source_info())
            return

        cdef vector[string] c_files
        cdef vector[filepath_source] c_filepath_sources
        cdef vector[datasource*] c_datasources
        cdef filepath_source fs

        if isinstance(sources[0], FilepathSource):
            c_filepath_sources.reserve(len(sources))

            for src in sources:
                if not isinstance(src, FilepathSource):
                    raise ValueError("All sources must be of the same type!")
                if not (
                    os.path.isfile(src.path) or SourceInfo._is_remote_uri(src.path)
                ):
                    raise FileNotFoundError(
                        errno.ENOENT, os.strerror(errno.ENOENT), src.path
                    )
                fs = filepath_source(<string> str(src.path).encode())
                if src.size is not None:
                    fs.size = <size_t> src.size
                c_filepath_sources.push_back(fs)

            self.c_obj = move(source_info(c_filepath_sources))
            return
        elif isinstance(sources[0], (os.PathLike, str)):
            c_files.reserve(len(sources))

            for src in sources:
                if not isinstance(src, (os.PathLike, str)):
                    raise ValueError("All sources must be of the same type!")
                if not (os.path.isfile(src) or SourceInfo._is_remote_uri(src)):
                    raise FileNotFoundError(
                        errno.ENOENT, os.strerror(errno.ENOENT), src
                    )
                # No need to keep sources alive. The file path strings are copied
                # into C++, so there's no risk of use-after-free if the original
                # Python objects are garbage-collected.
                c_files.push_back(<string> str(src).encode())

            self.c_obj = move(source_info(c_files))
            return
        elif isinstance(sources[0], Datasource):
            for csrc in sources:
                if not isinstance(csrc, Datasource):
                    raise ValueError("All sources must be of the same type!")
                c_datasources.push_back((<Datasource>csrc).get_datasource())
            self.c_obj = move(source_info(c_datasources))
            return

        cdef list new_sources = []
        cdef vector[host_span[const_byte]] hspans
        self._hspans = hspans

        cdef device_span[const_byte] d_span
        cdef vector[device_span[const_byte]] d_spans
        if isinstance(sources[0], io.StringIO):
            for buffer in sources:
                if not isinstance(buffer, io.StringIO):
                    raise ValueError("All sources must be of the same type!")

                new_sources.append(buffer.read().encode())
            sources = new_sources
        if isinstance(sources[0], bytes):
            self._init_byte_like_sources(sources, bytes)
        elif isinstance(sources[0], io.BytesIO):
            self._init_byte_like_sources(sources, io.BytesIO)
        elif is_span(sources[0]):
            if not all(is_span(s) for s in sources):
                raise ValueError("All sources must be of the same type!")
            self.device_sources = sources
            for buf in sources:
                d_span = device_span[const_byte](
                    <const_byte *><uintptr_t>buf.ptr, <size_t>buf.size
                )
                d_spans.push_back(d_span)
            self.c_obj = move(source_info(host_span[device_span[const_byte]](d_spans)))
            return
        else:
            raise ValueError("Sources must be a list of str/paths, FilepathSource, "
                             "bytes, io.BytesIO, io.StringIO, or a Datasource")

        self.c_obj = source_info(host_span[host_span[const_byte]](self._hspans))

    def _open_file(self, track_changes=False) -> _OpenedFile:
        """Keep a native file datasource open across multiple reader calls."""
        cdef _OpenedFile result = _OpenedFile.__new__(_OpenedFile)
        cdef vector[unique_ptr[datasource]] sources
        cdef unique_ptr[datasource] tracked_file
        cdef SourceInfo source = self
        cdef vector[filepath_source] files = self.c_obj.filepath_sources()
        cdef int fd = -1
        if files.size() != 1:
            raise ValueError("Expected one file source")
        try:
            if track_changes:
                result.tracked_path = files[0].path.decode()
                if os.environ.get("LIBCUDF_MMAP_ENABLED", "OFF") != "ON":
                    # The native factory knows whether this particular local
                    # path was rerouted. Its descriptor tracks the same inode
                    # as the reader without reopening the pathname.
                    with nogil:
                        tracked_file = make_file_source_with_descriptor(files[0], fd)
                        result.file = shared_ptr[datasource](move(tracked_file))
                else:
                    result.local_file = open(result.tracked_path, "rb")
                    fd = result.local_file.fileno()
                    descriptor_path = f"/proc/self/fd/{fd}"
                    try:
                        source = SourceInfo([descriptor_path])
                        with nogil:
                            sources = make_datasources(source.c_obj)
                    except (OSError, RuntimeError):
                        # Only bypass native I/O when the descriptor path itself
                        # cannot be opened. Preserve other native read errors.
                        if os.path.isfile(descriptor_path):
                            try:
                                with open(descriptor_path, "rb"):
                                    pass
                            except OSError:
                                pass
                            else:
                                raise
                        result.file.reset(new file_descriptor_source(fd))
                if fd >= 0:
                    result.tracked_fd = fd
                    result.initial_stat = os.fstat(fd)
            else:
                with nogil:
                    sources = make_datasources(source.c_obj)
            if not sources.empty():
                result.file = shared_ptr[datasource](move(sources[0]))
            return result
        except BaseException:
            result.close()
            raise

    @staticmethod
    def _is_remote_uri(path: str | os.PathLike) -> bool:
        # Regular expression that match remote file paths supported by libcudf
        return re.compile(
            r"^[a-zA-Z][a-zA-Z0-9+.\-]*://", re.IGNORECASE
        ).match(str(path)) is not None

    def _init_byte_like_sources(self, list sources, type expected_type):
        cdef const unsigned char[::1] c_buffer
        cdef bint empty_buffer = True

        self.byte_sources = sources
        for src in sources:
            if not isinstance(src, expected_type):
                raise ValueError("All sources must be of the same type!")

            if expected_type is bytes:
                c_buffer = src
            else:
                c_buffer = src.getbuffer()

            if c_buffer.shape[0] > 0:
                self._hspans.push_back(
                    host_span[const_byte](<const_byte*>&c_buffer[0], c_buffer.shape[0])
                )
                empty_buffer = False

        if empty_buffer:
            self._hspans.push_back(host_span[const_byte](<const_byte*>NULL, 0))

    __hash__ = None


# Adapts a python io.IOBase object as a libcudf IO data_sink. This lets you
# write from cudf to any python file-like object (File/BytesIO/SocketIO etc)
cdef cppclass iobase_data_sink(data_sink):
    object buf

    iobase_data_sink(object buf_):
        this.buf = buf_

    void host_write(const void * data, size_t size) with gil:
        if isinstance(buf, io.TextIOBase):
            buf.write(PyMemoryView_FromMemory(<char*>data, size, PyBUF_READ)
                      .tobytes().decode())
        else:
            buf.write(PyMemoryView_FromMemory(<char*>data, size, PyBUF_READ))

    void flush() with gil:
        buf.flush()

    size_t bytes_written() with gil:
        return buf.tell()


cdef class _OpenedFile:
    """A closeable file whose native datasource is borrowed during a CSV read."""
    def __cinit__(self):
        self.io_lock = Lock()

    def close(self):
        """Release the native datasource and its local file, if any."""
        with self.io_lock:
            self.file.reset()
            if self.local_file is not None:
                self.local_file.close()
                self.local_file = None
            self.initial_stat = None

    @property
    def tracks_changes(self):
        return self.initial_stat is not None

    @property
    def changed(self):
        with self.io_lock:
            if self.initial_stat is None:
                return False
            stat = os.fstat(self.tracked_fd)
            if (stat.st_size != self.initial_stat.st_size
                    or stat.st_mtime_ns != self.initial_stat.st_mtime_ns):
                return True
            if stat.st_ctime_ns == self.initial_stat.st_ctime_ns:
                return False
            # Renaming or unlinking the open inode changes its ctime, too.
            try:
                return os.path.samestat(stat, os.stat(self.tracked_path))
            except FileNotFoundError:
                return False

    @staticmethod
    def _from_file(file):
        """Read a temporary binary file by descriptor and retain its owner."""
        cdef _OpenedFile result = _OpenedFile.__new__(_OpenedFile)
        result.local_file = file
        result.file.reset(new file_descriptor_source(file.fileno()))
        return result

    def __init__(self, *args, **kwargs):
        raise TypeError("Use SourceInfo._open_file()")

    @property
    def size(self) -> int:
        if self.file.get() == NULL:
            raise ValueError("I/O operation on closed file")
        return self.file.get().size()

    def read(self, size_t offset, size_t size) -> bytes:
        cdef size_t available, count
        cdef bytes output
        cdef uint8_t* dest
        with self.io_lock:
            available = self.size
            if offset > available:
                raise ValueError("Invalid file offset")
            size = min(size, available - offset)
            if size == 0:
                return b""
            output = PyBytes_FromStringAndSize(NULL, size)
            dest = <uint8_t*>PyBytes_AsString(output)
            with nogil:
                count = self.file.get().host_read_range(offset, size, dest)
        return output if count == size else output[:count]

    def readinto(self, size_t offset, uint8_t[::1] destination):
        """Read into a writable, one-dimensional, C-contiguous unsigned byte buffer."""
        cdef size_t size = destination.shape[0]
        cdef uint8_t* dest
        cdef size_t count
        with self.io_lock:
            if offset > self.size:
                raise ValueError("Invalid file offset")
            if size == 0:
                return 0
            dest = &destination[0]
            with nogil:
                count = self.file.get().host_read_range(offset, size, dest)
        return count


cdef class SinkInfo:
    """
    A class containing details about destinations (sinks) to write data to.

    For more details, see :cpp:class:`cudf::io::sink_info`.

    Parameters
    ----------
    sinks : list of str, PathLike, or io.IOBase instances
        A list of sinks to write data to. Each sink can be:

        - A string representing a filename.
        - A PathLike object.
        - An instance of a Python I/O class that is a subclass of io.IOBase
          (eg., io.BytesIO, io.StringIO).

        The list must be homogeneous in type unless all sinks are instances
        of subclasses of io.IOBase. Mixing different types of sinks
        (that are not all io.IOBase instances) will raise a ValueError.
    """

    @staticmethod
    def open_file(path: str | os.PathLike[str]) -> SinkInfo:
        """Open one native file sink for reuse across successive writes.

        The file is truncated when opened and remains open while the sink or
        any writer options referencing it are alive.
        """
        # Match the path normalization and UTF-8 encoding in SinkInfo([path]).
        cdef str filename = (
            os.path.expanduser(path) if isinstance(path, os.PathLike) else path
        )
        cdef string filepath = filename.encode()
        cdef SinkInfo result = SinkInfo.__new__(SinkInfo)
        cdef unique_ptr[data_sink] file_sink
        with nogil:
            file_sink = data_sink.create(filepath)
            result.sink_storage.push_back(move(file_sink))
            result.c_obj = sink_info(result.sink_storage.back().get())
        return result

    def __init__(
        self,
        list sinks: (
            list[str]
            | list[os.PathLike[Any]]
            | list[io.IOBase]
        ),
    ):
        cdef vector[data_sink *] data_sinks
        cdef vector[string] paths

        if not sinks:
            raise ValueError("At least one sink must be provided.")

        if isinstance(sinks[0], os.PathLike):
            sinks = [os.path.expanduser(s) for s in sinks]

        cdef object initial_sink_cls = type(sinks[0])

        if not all(
            isinstance(s, initial_sink_cls) or (
                isinstance(sinks[0], io.IOBase) and isinstance(s, io.IOBase)
            ) for s in sinks
        ):
            raise ValueError(
                "All sinks must be of the same type unless they are all instances "
                "of subclasses of io.IOBase."
            )

        if isinstance(sinks[0], io.IOBase):
            data_sinks.reserve(len(sinks))
            for s in sinks:
                if isinstance(s, (io.StringIO, io.BytesIO)):
                    self.sink_storage.push_back(
                        unique_ptr[data_sink](new iobase_data_sink(s))
                    )
                elif isinstance(s, io.TextIOBase):
                    if codecs.lookup(s.encoding).name not in ('utf-8', 'ascii'):
                        raise NotImplementedError(f"Unsupported encoding {s.encoding}")
                    self.sink_storage.push_back(
                        unique_ptr[data_sink](new iobase_data_sink(s.buffer))
                    )
                else:
                    self.sink_storage.push_back(
                        unique_ptr[data_sink](new iobase_data_sink(s))
                    )
                data_sinks.push_back(self.sink_storage.back().get())
        elif isinstance(sinks[0], str):
            paths.reserve(len(sinks))
            for s in sinks:
                paths.push_back(<string> s.encode())
        else:
            raise TypeError(
                "Unrecognized input type: {}".format(type(sinks[0]))
            )

        if data_sinks.size() > 0:
            self.c_obj = sink_info(data_sinks)
        else:
            # we don't have sinks so we must have paths to sinks
            self.c_obj = sink_info(paths)

    __hash__ = None

ColumnEncoding.__str__ = ColumnEncoding.__repr__
CompressionType.__str__ = CompressionType.__repr__
DictionaryPolicy.__str__ = DictionaryPolicy.__repr__
OverflowPolicy.__str__ = OverflowPolicy.__repr__
QuoteStyle.__str__ = QuoteStyle.__repr__
StatisticsFreq.__str__ = StatisticsFreq.__repr__
