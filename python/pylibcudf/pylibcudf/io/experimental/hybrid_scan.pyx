# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from cython.operator cimport dereference
from libc.stdint cimport uint8_t, uintptr_t
from libc.stddef cimport size_t
from libcpp cimport bool
from libcpp.memory cimport make_unique, unique_ptr
from libcpp.span cimport span as std_span
from libcpp.utility cimport move
from libcpp.vector cimport vector

from rmm.pylibrmm.memory_resource cimport DeviceMemoryResource
from rmm.pylibrmm.stream cimport Stream

from pylibcudf.column cimport Column
from pylibcudf.io.parquet cimport ParquetReaderOptions
from pylibcudf.io.parquet_metadata cimport FileMetaData as c_FileMetaData
from pylibcudf.libcudf.io.parquet_schema cimport FileMetaData as cpp_FileMetaData
from pylibcudf.io.text cimport ByteRangeInfo
from pylibcudf.io.types cimport TableWithMetadata
from pylibcudf.libcudf.column.column cimport column
from pylibcudf.libcudf.column.column_view cimport column_view, mutable_column_view
from pylibcudf.libcudf.io.hybrid_scan cimport (
    const_device_span_const_uint8_t,
    const_hybrid_scan_metadata_ptr,
    const_size_type,
    const_std_span_const_uint8_t,
    const_uint8_t,
    hybrid_scan_metadata as cpp_hybrid_scan_metadata,
    hybrid_scan_metadata_combine,
    hybrid_scan_metadata_select,
    hybrid_scan_metadata_slice,
    std_span_const_uint8_t,
    hybrid_scan_reader as cpp_hybrid_scan_reader,
    read_columns_mode as cpp_read_columns_mode,
    use_data_page_mask as cpp_use_data_page_mask,
)
from pylibcudf.libcudf.io.parquet_schema cimport FileMetaData as cpp_FileMetaData
from pylibcudf.libcudf.io.text cimport byte_range_info
from pylibcudf.libcudf.io.types cimport table_with_metadata
from pylibcudf.libcudf.types cimport size_type
from pylibcudf.libcudf.utilities.span cimport device_span, host_span
from pylibcudf.utils cimport _get_memory_resource, _get_memory_resources, _get_stream
from pylibcudf.utils cimport _as_memory_resources
from pylibcudf.memory_resources cimport MemoryResources
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Buffer, Iterable, Sequence
    from pylibcudf.typing import CudaStreamLike

from pylibcudf.span import is_span
from pylibcudf.io.parquet_metadata import FileMetaData

import pylibcudf.libcudf.io.hybrid_scan

UseDataPageMask = pylibcudf.libcudf.io.hybrid_scan.use_data_page_mask
ReadColumnsMode = pylibcudf.libcudf.io.hybrid_scan.read_columns_mode

__all__ = [
    "FileMetaData",
    "HybridScanMetadata",
    "HybridScanReader",
    "ReadColumnsMode",
    "UseDataPageMask",
]


cdef device_span[const_uint8_t] _get_device_span(object obj) except *:
    """Convert a Span-like object to a device_span<const uint8_t>."""
    if not is_span(obj):
        raise TypeError(
            f"Object of type {type(obj)} does not implement the Span protocol"
        )
    return device_span[const_uint8_t](<const_uint8_t*>
                                      <uintptr_t>obj.ptr,
                                      <size_t>obj.size)


cdef vector[std_span_const_uint8_t] _byte_spans(list buffers) except *:
    """Spans over ``buffers``, which must outlive their use."""
    cdef vector[std_span_const_uint8_t] spans
    cdef const uint8_t[::1] buf
    for buf in buffers:
        if len(buf) == 0:
            spans.push_back(std_span[const_uint8_t](<const uint8_t*>0, 0))
        else:
            spans.push_back(std_span[const_uint8_t](&buf[0], len(buf)))
    return spans


cdef class _RetainedMemoryResource(DeviceMemoryResource):
    cdef tuple _retained

    def __cinit__(self, DeviceMemoryResource primary, tuple retained):
        self.c_ref = primary.c_ref
        self._retained = retained


cdef DeviceMemoryResource _chunk_mr(DeviceMemoryResource mr, list setup_mrs):
    if not setup_mrs:
        return mr
    if mr is None:
        return _RetainedMemoryResource(setup_mrs[-1], tuple(setup_mrs))
    return _RetainedMemoryResource(mr, (mr, *setup_mrs))


cdef class HybridScanMetadata:
    """Pre-parsed Parquet metadata, shareable by hybrid scan readers.

    Parses each Parquet source's metadata once, without any reader-specific
    post-processing or cross-source validation, so that multiple hybrid scan
    readers can share them without re-parsing or deep copying. Each hybrid scan
    reader can be constructed from any subset of the sources, and validates and
    interprets their metadata with its own options.

    A hybrid scan (multifile) reader may modify the shared metadata of its
    source(s) when setting up the corresponding page index(es). Therefore, the
    caller must ensure thread safety across readers sharing this metadata while
    any of them sets up its page index.

    For details, see :cpp:class:`cudf::io::parquet::experimental::hybrid_scan_metadata`

    Examples
    --------
    >>> import pylibcudf as plc
    >>> metadata = plc.io.experimental.HybridScanMetadata.from_parquet_metadata(
    ...     file_metadata)
    >>> reader = plc.io.experimental.HybridScanReader.from_metadata(metadata, options)
    """

    def __init__(self):
        raise ValueError(
            "HybridScanMetadata cannot be constructed directly. "
            "Use from_footer_bytes(), from_footers() or from_parquet_metadata()."
        )

    @staticmethod
    def from_footer_bytes(const uint8_t[::1] footer_bytes):
        """Parse shareable metadata from Parquet footer bytes.

        Parameters
        ----------
        footer_bytes : Buffer
            Parquet file footer bytes

        Returns
        -------
        HybridScanMetadata
        """
        cdef HybridScanMetadata result = HybridScanMetadata.__new__(HybridScanMetadata)
        cdef const uint8_t* footer_ptr = <const uint8_t*>0
        if len(footer_bytes) > 0:
            footer_ptr = &footer_bytes[0]
        with nogil:
            result.c_obj = make_unique[cpp_hybrid_scan_metadata](
                std_span[const_uint8_t](footer_ptr, len(footer_bytes))
            )
        return result

    @staticmethod
    def from_parquet_metadata(c_FileMetaData metadata not None):
        """Build shareable metadata from a copy of a pre-populated ``FileMetaData``.

        Parameters
        ----------
        metadata : FileMetaData
            Pre-populated Parquet file metadata

        Returns
        -------
        HybridScanMetadata
        """
        cdef HybridScanMetadata result = HybridScanMetadata.__new__(HybridScanMetadata)
        cdef cpp_FileMetaData copy
        with nogil:
            copy = dereference(metadata.c_obj)
            result.c_obj = make_unique[cpp_hybrid_scan_metadata](move(copy))
        return result

    @staticmethod
    def from_footers(object footer_bytes: Iterable[Buffer]):
        """Parse Parquet metadata from footer bytes.

        Parameters
        ----------
        footer_bytes : Iterable[Buffer]
            Parquet file footer bytes, one per source

        Returns
        -------
        HybridScanMetadata
        """
        cdef HybridScanMetadata result = HybridScanMetadata.__new__(HybridScanMetadata)
        # Hold a buffer view on each footer so its memory stays valid while parsing
        footer_bytes = [memoryview(buf) for buf in footer_bytes]
        cdef vector[std_span_const_uint8_t] spans = _byte_spans(footer_bytes)
        with nogil:
            result.c_obj = make_unique[cpp_hybrid_scan_metadata](
                std_span[const_std_span_const_uint8_t](
                    <const_std_span_const_uint8_t*>spans.data(), spans.size()
                )
            )
        return result

    @staticmethod
    def combine(object metadatas: Iterable[HybridScanMetadata]):
        """Combine several ``HybridScanMetadata``, in order, without copying.

        Parameters
        ----------
        metadatas : Iterable[HybridScanMetadata]
            Metadata to combine

        Returns
        -------
        HybridScanMetadata
        """
        cdef HybridScanMetadata result = HybridScanMetadata.__new__(HybridScanMetadata)
        cdef vector[const_hybrid_scan_metadata_ptr] handles
        cdef HybridScanMetadata metadata
        # Keep every metadata alive until the combine call returns
        metadatas = list(metadatas)
        for metadata in metadatas:
            if metadata is None:
                raise TypeError("metadatas must not contain None")
            handles.push_back(metadata.c_obj.get())
        with nogil:
            result.c_obj = hybrid_scan_metadata_combine(handles)
        return result

    def num_sources(self) -> int:
        """Get the number of sources (files)."""
        return self.c_obj.get()[0].num_sources()

    def slice(self, Py_ssize_t begin, Py_ssize_t end) -> HybridScanMetadata:
        """Get the metadata of sources in the range ``[begin, end)``.

        Negative indices count back from the end.

        Parameters
        ----------
        begin : int
            Index of the first source
        end : int
            Index past the last source

        Returns
        -------
        HybridScanMetadata

        Raises
        ------
        IndexError
            If ``begin`` or ``end`` is out of range, or ``begin`` is greater
            than ``end``
        """
        cdef Py_ssize_t num_sources = self.num_sources()
        if begin < 0:
            begin += num_sources
        if end < 0:
            end += num_sources
        if begin < 0 or end < 0:
            raise IndexError("Invalid source range")
        cdef HybridScanMetadata result = HybridScanMetadata.__new__(HybridScanMetadata)
        with nogil:
            result.c_obj = hybrid_scan_metadata_slice(self.c_obj.get()[0], begin, end)
        return result

    def select(self, object source_indices: Iterable[int]) -> HybridScanMetadata:
        """Get the metadata of the specified sources, in order.

        Negative indices count back from the end.

        Parameters
        ----------
        source_indices : Iterable[int]
            Indices of the sources to select

        Returns
        -------
        HybridScanMetadata

        Raises
        ------
        IndexError
            If any index is out of range
        """
        cdef Py_ssize_t num_sources = self.num_sources()
        cdef vector[size_t] indices
        cdef Py_ssize_t index
        for index in source_indices:
            if index < 0:
                index += num_sources
            if index < 0:
                raise IndexError("Invalid source index")
            indices.push_back(index)
        cdef HybridScanMetadata result = HybridScanMetadata.__new__(HybridScanMetadata)
        with nogil:
            result.c_obj = hybrid_scan_metadata_select(self.c_obj.get()[0], indices)
        return result


cdef class HybridScanReader:
    """Experimental Parquet reader optimized for highly selective filters.

    This class implements a hybrid scan operation for reading Parquet files
    with highly selective filters. It reads in two passes: first reading
    filter columns to build a row mask, then reading payload columns using
    that mask for optimization.

    For details, see :cpp:class:`cudf::io::parquet::experimental::hybrid_scan_reader`

    Parameters
    ----------
    footer_bytes : Buffer
        Parquet file footer bytes
    options : ParquetReaderOptions
        Parquet reader options

    Examples
    --------
    >>> import pylibcudf as plc
    >>> # Create reader from footer bytes
    >>> reader = plc.io.hybrid_scan.HybridScanReader(footer_bytes, options)
    >>> # Get metadata
    >>> metadata = reader.parquet_metadata()
    >>> # Get all row groups
    >>> row_groups = reader.all_row_groups(options)
    """

    def __cinit__(self):
        self._setup_mrs = []

    def __init__(
        self,
        const uint8_t[::1] footer_bytes: Buffer,
        ParquetReaderOptions options not None,
    ):
        cdef const uint8_t* footer_ptr = <const uint8_t*>0
        if len(footer_bytes) > 0:
            footer_ptr = &footer_bytes[0]
        with nogil:
            self.c_obj = make_unique[cpp_hybrid_scan_reader](
                host_span[const_uint8_t](footer_ptr, len(footer_bytes)),
                options.c_obj
            )

    @staticmethod
    def from_parquet_metadata(
        c_FileMetaData metadata not None, ParquetReaderOptions options not None
    ) -> HybridScanReader:
        """Create a HybridScanReader from pre-populated metadata.

        Parameters
        ----------
        metadata : FileMetaData
            Pre-populated Parquet file metadata
        options : ParquetReaderOptions
            Parquet reader options

        Returns
        -------
        HybridScanReader
        """
        cdef HybridScanReader reader = HybridScanReader.__new__(HybridScanReader)
        with nogil:
            reader.c_obj = make_unique[cpp_hybrid_scan_reader](
                dereference(metadata.c_obj),
                options.c_obj
            )
        return reader

    @staticmethod
    def from_metadata(
        HybridScanMetadata metadata not None,
        ParquetReaderOptions options not None,
    ):
        """Create a HybridScanReader that shares pre-parsed metadata.

        Constructs a lightweight reader that borrows ``metadata`` instead of
        re-parsing and copying the file metadata. Use one shared
        :class:`HybridScanMetadata` to read row-group ranges of a single file.
        Overlapping row-group ranges across readers produce duplicate rows.

        Parameters
        ----------
        metadata : HybridScanMetadata
            Shared, pre-parsed Parquet file metadata
        options : ParquetReaderOptions
            Parquet reader options

        Returns
        -------
        HybridScanReader
        """
        cdef HybridScanReader reader = HybridScanReader.__new__(HybridScanReader)
        with nogil:
            reader.c_obj = make_unique[cpp_hybrid_scan_reader](
                dereference(metadata.c_obj.get()), options.c_obj
            )
        return reader

    def parquet_metadata(self) -> FileMetaData:
        """Get the Parquet file footer metadata.

        Returns
        -------
        FileMetaData
            Parquet file footer metadata
        """
        cdef unique_ptr[cpp_FileMetaData] metadata
        with nogil:
            metadata = make_unique[cpp_FileMetaData](
                dereference(self.c_obj.get()[0].parquet_metadata())
            )
        return c_FileMetaData.from_libcudf(move(metadata))

    def page_index_byte_range(self) -> ByteRangeInfo:
        """Get the byte range of the page index.

        Returns
        -------
        ByteRangeInfo
            Byte range of the page index
        """
        cdef byte_range_info info
        with nogil:
            info = self.c_obj.get()[0].page_index_byte_range()
        return ByteRangeInfo(info.offset(), info.size())

    def setup_page_index(
        self, const uint8_t[::1] page_index_bytes: Buffer
    ) -> None:
        """Setup the page index within the Parquet file metadata.

        Parameters
        ----------
        page_index_bytes : Buffer
            Parquet page index buffer bytes
        """
        cdef const uint8_t* page_index_ptr = <const uint8_t*>0
        if len(page_index_bytes) > 0:
            page_index_ptr = &page_index_bytes[0]
        with nogil:
            self.c_obj.get()[0].setup_page_index(
                host_span[const_uint8_t](page_index_ptr, len(page_index_bytes))
            )

    def all_row_groups(self, ParquetReaderOptions options not None) -> list[int]:
        """Get all available row groups from the parquet file.

        Parameters
        ----------
        options : ParquetReaderOptions
            Parquet reader options

        Returns
        -------
        list[int]
            List of row group indices
        """
        cdef vector[size_type] row_groups
        with nogil:
            row_groups = self.c_obj.get()[0].all_row_groups(options.c_obj)
        return list(row_groups)

    def total_rows_in_row_groups(
        self, list row_group_indices: list[int]
    ) -> int:
        """Get the total number of top-level rows in the row groups.

        Parameters
        ----------
        row_group_indices : list[int]
            Input row group indices

        Returns
        -------
        int
            Total number of top-level rows
        """
        cdef vector[size_type] indices_vec = row_group_indices
        cdef size_type result
        with nogil:
            result = self.c_obj.get()[0].total_rows_in_row_groups(
                std_span[const_size_type](indices_vec.data(), indices_vec.size())
            )
        return result

    def reset_column_selection(self) -> None:
        """Reset the column selection state.

        Resets the internal column selection state forcing re-selection of columns in
        subsequent filter and read operations
        """
        with nogil:
            self.c_obj.get()[0].reset_column_selection()

    def filter_row_groups_with_stats(
        self,
        list row_group_indices: list[int],
        ParquetReaderOptions options not None,
        object stream: CudaStreamLike | None = None
    ) -> list[int]:
        """Filter row groups using column chunk statistics.

        Parameters
        ----------
        row_group_indices : list[int]
            Input row group indices
        options : ParquetReaderOptions
            Parquet reader options
        stream : Stream, optional
            CUDA stream

        Returns
        -------
        list[int]
            Filtered row group indices
        """
        cdef Stream _stream = _get_stream(stream)
        cdef vector[size_type] indices_vec = row_group_indices
        cdef vector[size_type] filtered
        with nogil:
            filtered = move(self.c_obj.get()[0].filter_row_groups_with_stats(
                std_span[const_size_type](
                    indices_vec.data(), indices_vec.size()
                ),
                options.c_obj,
                _stream.view().get()
            ))
        return list(filtered)

    def bloom_filters_byte_ranges(
        self,
        list row_group_indices: list[int],
        ParquetReaderOptions options not None
    ) -> list[ByteRangeInfo]:
        """Get byte ranges of bloom filters for row group pruning.

        Notes
        -----
        Each byte range spans a complete bloom filter, including its header.
        ``filter_row_groups_with_bloom_filters`` expects the header-stripped, 32-byte
        aligned bitsets that
        :func:`~pylibcudf.io.parquet_io_utils.fetch_bloom_filters_to_device` returns,
        not the raw bytes of these ranges.

        Parameters
        ----------
        row_group_indices : list[int]
            Input row group indices
        options : ParquetReaderOptions
            Parquet reader options

        Returns
        -------
        list[ByteRangeInfo]
            Byte ranges to column chunk bloom filters subject to the filter predicate
        """
        cdef vector[size_type] indices_vec = row_group_indices
        cdef vector[byte_range_info] ranges
        with nogil:
            ranges = move(self.c_obj.get()[0].bloom_filters_byte_ranges(
                std_span[const_size_type](indices_vec.data(), indices_vec.size()),
                options.c_obj
            ))
        return [ByteRangeInfo(r.offset(), r.size()) for r in ranges]

    def dictionary_pages_byte_ranges(
        self,
        list row_group_indices: list[int],
        ParquetReaderOptions options not None
    ) -> list[ByteRangeInfo]:
        """Get byte ranges of column chunk dictionary pages for row group pruning.

        Parameters
        ----------
        row_group_indices : list[int]
            Input row group indices
        options : ParquetReaderOptions
            Parquet reader options

        Returns
        -------
        list[ByteRangeInfo]
            Byte ranges to column chunk dictionary pages subject to the filter predicate
        """
        cdef vector[size_type] indices_vec = row_group_indices
        cdef vector[byte_range_info] ranges
        with nogil:
            ranges = move(self.c_obj.get()[0].dictionary_pages_byte_ranges(
                std_span[const_size_type](indices_vec.data(), indices_vec.size()),
                options.c_obj
            ))
        return [ByteRangeInfo(r.offset(), r.size()) for r in ranges]

    def filter_row_groups_with_dictionary_pages(
        self,
        list dictionary_page_data,
        list row_group_indices: list[int],
        ParquetReaderOptions options not None,
        object stream: CudaStreamLike | None = None
    ) -> list[int]:
        """Filter row groups using column chunk dictionary pages.

        Parameters
        ----------
        dictionary_page_data : Sequence
            Span-like objects containing dictionary page data
        row_group_indices : list[int]
            Input row group indices
        options : ParquetReaderOptions
            Parquet reader options
        stream : Stream, optional
            CUDA stream

        Returns
        -------
        list[int]
            Filtered row group indices
        """
        cdef vector[device_span[const_uint8_t]] spans_vec
        cdef Stream _stream = _get_stream(stream)
        for span in dictionary_page_data:
            spans_vec.push_back(_get_device_span(span))

        cdef vector[size_type] indices_vec = row_group_indices

        cdef vector[size_type] filtered
        with nogil:
            filtered = move(self.c_obj.get()[0].filter_row_groups_with_dictionary_pages(
                std_span[const_device_span_const_uint8_t](
                    <const_device_span_const_uint8_t*>spans_vec.data(), spans_vec.size()
                ),
                std_span[const_size_type](indices_vec.data(), indices_vec.size()),
                options.c_obj,
                _stream.view().get()
            ))
        return list(filtered)

    def filter_row_groups_with_bloom_filters(
        self,
        list bloom_filter_data,
        list row_group_indices: list[int],
        ParquetReaderOptions options not None,
        object stream: CudaStreamLike | None = None
    ) -> list[int]:
        """Filter row groups using column chunk bloom filters.

        Parameters
        ----------
        bloom_filter_data : Sequence
            Span-like objects containing header-stripped bloom filter bitsets, such
            as those returned by
            :func:`~pylibcudf.io.parquet_io_utils.fetch_bloom_filters_to_device`. Each
            must be 32-byte aligned and a multiple of 32 bytes long.
        row_group_indices : list[int]
            Input row group indices
        options : ParquetReaderOptions
            Parquet reader options
        stream : Stream, optional
            CUDA stream

        Returns
        -------
        list[int]
            Filtered row group indices
        """
        cdef vector[device_span[const_uint8_t]] spans_vec
        cdef Stream _stream = _get_stream(stream)
        for span in bloom_filter_data:
            spans_vec.push_back(_get_device_span(span))

        cdef vector[size_type] indices_vec = row_group_indices

        cdef vector[size_type] filtered
        with nogil:
            filtered = move(self.c_obj.get()[0].filter_row_groups_with_bloom_filters(
                std_span[const_device_span_const_uint8_t](
                    <const_device_span_const_uint8_t*>spans_vec.data(), spans_vec.size()
                ),
                std_span[const_size_type](indices_vec.data(), indices_vec.size()),
                options.c_obj,
                _stream.view().get()
            ))
        return list(filtered)

    def build_all_true_row_mask(
        self,
        list row_group_indices,
        object stream: CudaStreamLike | None = None,
        DeviceMemoryResource mr=None
    ) -> Column:
        """Build an all-true boolean survival column for the given row groups.

        Parameters
        ----------
        row_group_indices : list[int]
            Input row group indices
        stream : Stream, optional
            CUDA stream
        mr : DeviceMemoryResource, optional
            Device memory resource

        Returns
        -------
        Column
            All-true boolean column with one entry per row across all row groups
        """
        cdef vector[size_type] indices_vec = row_group_indices
        cdef Stream _stream = _get_stream(stream)
        mr = _get_memory_resource(mr)
        cdef unique_ptr[column] c_result
        with nogil:
            c_result = move(self.c_obj.get()[0].build_all_true_row_mask(
                std_span[const_size_type](indices_vec.data(), indices_vec.size()),
                _stream.view().get(),
                _get_memory_resources(mr)
            ))
        return Column.from_libcudf(move(c_result), _stream, mr)

    def build_row_mask_with_page_index_stats(
        self,
        list row_group_indices: list[int],
        ParquetReaderOptions options not None,
        object stream: CudaStreamLike | None = None,
        DeviceMemoryResource mr=None
    ) -> Column:
        """Build a boolean column indicating surviving rows from page stats.

        Parameters
        ----------
        row_group_indices : list[int]
            Input row group indices
        options : ParquetReaderOptions
            Parquet reader options
        stream : Stream, optional
            CUDA stream
        mr : DeviceMemoryResource, optional
            Device memory resource

        Returns
        -------
        Column
            Boolean column indicating surviving rows
        """
        cdef vector[size_type] indices_vec = row_group_indices
        cdef Stream _stream = _get_stream(stream)
        mr = _get_memory_resource(mr)
        cdef unique_ptr[column] c_result
        with nogil:
            c_result = move(self.c_obj.get()[0].build_row_mask_with_page_index_stats(
                std_span[const_size_type](indices_vec.data(), indices_vec.size()),
                options.c_obj,
                _stream.view().get(),
                _get_memory_resources(mr)
            ))
        return Column.from_libcudf(move(c_result), _stream, mr)

    def filter_column_chunks_byte_ranges(
        self,
        list row_group_indices: list[int],
        ParquetReaderOptions options not None
    ) -> list[ByteRangeInfo]:
        """Get byte ranges of column chunks of filter columns.

        Parameters
        ----------
        row_group_indices : list[int]
            Input row group indices
        options : ParquetReaderOptions
            Parquet reader options

        Returns
        -------
        list[ByteRangeInfo]
            Byte ranges to column chunks of filter columns
        """
        cdef vector[size_type] indices_vec = row_group_indices
        cdef vector[byte_range_info] ranges
        with nogil:
            ranges = move(self.c_obj.get()[0].filter_column_chunks_byte_ranges(
                std_span[const_size_type](indices_vec.data(), indices_vec.size()),
                options.c_obj
            ))
        return [ByteRangeInfo(r.offset(), r.size()) for r in ranges]

    def materialize_filter_columns(
        self,
        list row_group_indices: list[int],
        list column_chunk_data,
        Column row_mask not None,
        cpp_use_data_page_mask mask_data_pages,
        ParquetReaderOptions options not None,
        object stream: CudaStreamLike | None = None,
        DeviceMemoryResource mr=None
    ) -> TableWithMetadata:
        """Materialize filter columns and update the row mask.

        Parameters
        ----------
        row_group_indices : list[int]
            Input row group indices
        column_chunk_data : Sequence
            Span-like objects containing column chunk data of filter columns
        row_mask : Column
            Mutable boolean column indicating surviving rows
        mask_data_pages : UseDataPageMask
            Whether to use a data page mask
        options : ParquetReaderOptions
            Parquet reader options
        stream : Stream, optional
            CUDA stream
        mr : DeviceMemoryResource, optional
            Device memory resource

        Returns
        -------
        TableWithMetadata
            Table of materialized filter columns and metadata
        """
        cdef vector[size_type] indices_vec = row_group_indices

        cdef vector[device_span[const_uint8_t]] spans_vec
        cdef Stream _stream = _get_stream(stream)
        mr = _get_memory_resource(mr)
        for span in column_chunk_data:
            spans_vec.push_back(_get_device_span(span))

        cdef mutable_column_view mask_view = row_mask.mutable_view()
        cdef table_with_metadata c_result
        cdef MemoryResources setup_mr = _as_memory_resources(mr)
        self._setup_mrs.append(setup_mr)
        with nogil:
            c_result = move(self.c_obj.get()[0].materialize_filter_columns(
                std_span[const_size_type](indices_vec.data(), indices_vec.size()),
                std_span[const_device_span_const_uint8_t](
                    <const_device_span_const_uint8_t*>spans_vec.data(), spans_vec.size()
                ),
                mask_view,
                mask_data_pages,
                options.c_obj,
                _stream.view().get(),
                _get_memory_resources(setup_mr)
            ))
        self.mr = setup_mr
        self._setup_mrs.clear()
        row_mask.set_null_count(mask_view.null_count())
        return TableWithMetadata.from_libcudf(c_result, _stream, mr)

    def payload_column_chunks_byte_ranges(
        self,
        list row_group_indices: list[int],
        ParquetReaderOptions options not None
    ) -> list[ByteRangeInfo]:
        """Get byte ranges of column chunks of payload columns.

        Parameters
        ----------
        row_group_indices : list[int]
            Input row group indices
        options : ParquetReaderOptions
            Parquet reader options

        Returns
        -------
        list[ByteRangeInfo]
            Byte ranges to column chunks of payload columns
        """
        cdef vector[size_type] indices_vec = row_group_indices
        cdef vector[byte_range_info] ranges
        with nogil:
            ranges = move(self.c_obj.get()[0].payload_column_chunks_byte_ranges(
                std_span[const_size_type](indices_vec.data(), indices_vec.size()),
                options.c_obj
            ))
        return [ByteRangeInfo(r.offset(), r.size()) for r in ranges]

    def payload_pages_byte_ranges(
        self,
        list row_group_indices: list[int],
        Column row_mask not None,
        ParquetReaderOptions options not None,
        object stream: CudaStreamLike | None = None
    ) -> list[ByteRangeInfo]:
        """Get byte ranges of pages of payload columns.

        Byte ranges are ordered by row group, column chunk, and page. Dictionary
        pages precede data pages within each column chunk, and pruned pages are
        returned as empty byte ranges.

        Parameters
        ----------
        row_group_indices : list[int]
            Input row group indices
        row_mask : Column
            Boolean column indicating which rows need to be read
        options : ParquetReaderOptions
            Parquet reader options
        stream : Stream, optional
            CUDA stream

        Returns
        -------
        list[ByteRangeInfo]
            Byte ranges to pages of payload columns
        """
        cdef vector[size_type] indices_vec = row_group_indices
        cdef Stream _stream = _get_stream(stream)
        cdef column_view mask_view = row_mask.view()
        cdef vector[byte_range_info] ranges
        with nogil:
            ranges = move(self.c_obj.get()[0].payload_pages_byte_ranges(
                std_span[const_size_type](indices_vec.data(), indices_vec.size()),
                mask_view,
                options.c_obj,
                _stream.view().get()
            ))
        return [ByteRangeInfo(r.offset(), r.size()) for r in ranges]

    def materialize_payload_columns(
        self,
        list row_group_indices: list[int],
        list column_chunk_data,
        Column row_mask not None,
        cpp_use_data_page_mask mask_data_pages,
        ParquetReaderOptions options not None,
        object stream: CudaStreamLike | None = None,
        DeviceMemoryResource mr=None
    ) -> TableWithMetadata:
        """Materialize payload columns and apply the row mask.

        Parameters
        ----------
        row_group_indices : list[int]
            Input row group indices
        column_chunk_data : Sequence
            Span-like objects containing column chunk data of payload columns
        row_mask : Column
            Boolean column indicating surviving rows
        mask_data_pages : UseDataPageMask
            Whether to use a data page mask
        options : ParquetReaderOptions
            Parquet reader options
        stream : Stream, optional
            CUDA stream
        mr : DeviceMemoryResource, optional
            Device memory resource

        Returns
        -------
        TableWithMetadata
            Table of materialized payload columns and metadata
        """
        cdef vector[size_type] indices_vec = row_group_indices

        cdef vector[device_span[const_uint8_t]] spans_vec
        cdef Stream _stream = _get_stream(stream)
        mr = _get_memory_resource(mr)
        for span in column_chunk_data:
            spans_vec.push_back(_get_device_span(span))

        cdef column_view mask_view = row_mask.view()
        cdef table_with_metadata c_result
        cdef MemoryResources setup_mr = _as_memory_resources(mr)
        self._setup_mrs.append(setup_mr)
        with nogil:
            c_result = move(self.c_obj.get()[0].materialize_payload_columns(
                std_span[const_size_type](indices_vec.data(), indices_vec.size()),
                std_span[const_device_span_const_uint8_t](
                    <const_device_span_const_uint8_t*>spans_vec.data(), spans_vec.size()
                ),
                mask_view,
                mask_data_pages,
                options.c_obj,
                _stream.view().get(),
                _get_memory_resources(setup_mr)
            ))
        self.mr = setup_mr
        self._setup_mrs.clear()
        return TableWithMetadata.from_libcudf(c_result, _stream, mr)

    def all_column_chunks_byte_ranges(
        self,
        list row_group_indices: list[int],
        ParquetReaderOptions options not None
    ) -> list[ByteRangeInfo]:
        """Get byte ranges of column chunks of all columns.

        Parameters
        ----------
        row_group_indices : list[int]
            Input row group indices
        options : ParquetReaderOptions
            Parquet reader options

        Returns
        -------
        list[ByteRangeInfo]
            Byte ranges to column chunks of all columns
        """
        cdef vector[size_type] indices_vec = row_group_indices
        cdef vector[byte_range_info] ranges
        with nogil:
            ranges = move(self.c_obj.get()[0].all_column_chunks_byte_ranges(
                std_span[const_size_type](indices_vec.data(), indices_vec.size()),
                options.c_obj
            ))
        return [ByteRangeInfo(r.offset(), r.size()) for r in ranges]

    def materialize_all_columns(
        self,
        list row_group_indices: list[int],
        list column_chunk_data,
        ParquetReaderOptions options not None,
        object stream: CudaStreamLike | None = None,
        DeviceMemoryResource mr=None
    ) -> TableWithMetadata:
        """Materialize all columns.

        Parameters
        ----------
        row_group_indices : list[int]
            Input row group indices
        column_chunk_data : Sequence
            Span-like objects containing column chunk data of all columns
        options : ParquetReaderOptions
            Parquet reader options
        stream : Stream, optional
            CUDA stream
        mr : DeviceMemoryResource, optional
            Device memory resource

        Returns
        -------
        TableWithMetadata
            Table of materialized all columns and metadata
        """
        cdef vector[size_type] indices_vec = row_group_indices

        cdef vector[device_span[const_uint8_t]] spans_vec
        cdef Stream _stream = _get_stream(stream)
        mr = _get_memory_resource(mr)
        for span in column_chunk_data:
            spans_vec.push_back(_get_device_span(span))
        cdef table_with_metadata c_result
        cdef MemoryResources setup_mr = _as_memory_resources(mr)
        self._setup_mrs.append(setup_mr)
        with nogil:
            c_result = move(self.c_obj.get()[0].materialize_all_columns(
                std_span[const_size_type](indices_vec.data(), indices_vec.size()),
                std_span[const_device_span_const_uint8_t](
                    <const_device_span_const_uint8_t*>spans_vec.data(), spans_vec.size()
                ),
                options.c_obj,
                _stream.view().get(),
                _get_memory_resources(setup_mr)
            ))
        self.mr = setup_mr
        self._setup_mrs.clear()
        return TableWithMetadata.from_libcudf(c_result, _stream, mr)

    def setup_chunking_for_filter_columns(
        self,
        size_t chunk_read_limit,
        size_t pass_read_limit,
        list row_group_indices: list[int],
        Column row_mask not None,
        cpp_use_data_page_mask mask_data_pages,
        object column_chunk_data: Sequence,
        ParquetReaderOptions options not None,
        object stream: CudaStreamLike | None = None,
        DeviceMemoryResource mr=None
    ) -> None:
        """Setup chunking information for filter columns.

        Parameters
        ----------
        chunk_read_limit : int
            Limit on bytes returned per chunk (0 for no limit)
        pass_read_limit : int
            Limit on memory for reading/decompressing (0 for no limit)
        row_group_indices : list[int]
            Input row group indices
        row_mask : Column
            Boolean column indicating surviving rows
        mask_data_pages : UseDataPageMask
            Whether to use a data page mask
        column_chunk_data : Sequence
            Span-like objects containing column chunk data of filter columns
        options : ParquetReaderOptions
            Parquet reader options
        stream : Stream, optional
            CUDA stream
        mr : DeviceMemoryResource, optional
            Device memory resource
        """
        cdef vector[size_type] indices_vec = row_group_indices

        cdef vector[device_span[const_uint8_t]] spans_vec
        for span in column_chunk_data:
            spans_vec.push_back(_get_device_span(span))

        self._stream = _get_stream(stream)
        # Kept on self so an exception after partial native allocation retains
        # setup_mr alongside self.mr until a later call succeeds and clears it.
        cdef MemoryResources setup_mr = _as_memory_resources(_get_memory_resource(mr))
        self._setup_mrs.append(setup_mr)
        # keep references to avoid use-after-free of device spans and filter
        self._filter_chunk_data = column_chunk_data
        self._filter = options._filter

        cdef column_view mask_view = row_mask.view()
        with nogil:
            self.c_obj.get()[0].setup_chunking_for_filter_columns(
                chunk_read_limit,
                pass_read_limit,
                std_span[const_size_type](indices_vec.data(), indices_vec.size()),
                mask_view,
                mask_data_pages,
                std_span[const_device_span_const_uint8_t](
                    <const_device_span_const_uint8_t*>spans_vec.data(), spans_vec.size()
                ),
                options.c_obj,
                self._stream.view().get(),
                _get_memory_resources(setup_mr)
            )
        self.mr = setup_mr
        self._setup_mrs.clear()

    def materialize_filter_columns_chunk(
        self,
        Column row_mask not None
    ) -> TableWithMetadata:
        """Materialize a chunk of filter columns.

        Parameters
        ----------
        row_mask : Column
            Mutable boolean column indicating surviving rows
        Returns
        -------
        TableWithMetadata
            Table chunk of materialized filter columns and metadata
        """
        cdef mutable_column_view mask_view = row_mask.mutable_view()
        cdef table_with_metadata c_result
        cdef bool more_chunks
        with nogil:
            c_result = move(self.c_obj.get()[0].materialize_filter_columns_chunk(
                mask_view
            ))
            more_chunks = self.c_obj.get()[0].has_next_table_chunk()
        row_mask.set_null_count(mask_view.null_count())
        if not more_chunks:
            self._filter_chunk_data = None
            self._filter = None
        return TableWithMetadata.from_libcudf(
            c_result, self._stream, _chunk_mr(self.mr, self._setup_mrs)
        )

    def setup_chunking_for_payload_columns(
        self,
        size_t chunk_read_limit,
        size_t pass_read_limit,
        list row_group_indices: list[int],
        Column row_mask not None,
        cpp_use_data_page_mask mask_data_pages,
        object column_chunk_data: Sequence,
        ParquetReaderOptions options not None,
        object stream: CudaStreamLike | None = None,
        DeviceMemoryResource mr=None
    ) -> None:
        """Setup chunking information for payload columns.

        Parameters
        ----------
        chunk_read_limit : int
            Limit on bytes returned per chunk (0 for no limit)
        pass_read_limit : int
            Limit on memory for reading/decompressing (0 for no limit)
        row_group_indices : list[int]
            Input row group indices
        row_mask : Column
            Boolean column indicating surviving rows
        mask_data_pages : UseDataPageMask
            Whether to use a data page mask
        column_chunk_data : Sequence
            Span-like objects containing column chunk data of payload columns
        options : ParquetReaderOptions
            Parquet reader options
        stream : Stream, optional
            CUDA stream
        mr : DeviceMemoryResource, optional
            Device memory resource
        """
        cdef vector[size_type] indices_vec = row_group_indices

        cdef vector[device_span[const_uint8_t]] spans_vec
        for span in column_chunk_data:
            spans_vec.push_back(_get_device_span(span))

        self._stream = _get_stream(stream)
        # Kept on self so an exception after partial native allocation retains
        # setup_mr alongside self.mr until a later call succeeds and clears it.
        cdef MemoryResources setup_mr = _as_memory_resources(_get_memory_resource(mr))
        self._setup_mrs.append(setup_mr)
        self._payload_chunk_data = column_chunk_data

        cdef column_view mask_view = row_mask.view()
        with nogil:
            self.c_obj.get()[0].setup_chunking_for_payload_columns(
                chunk_read_limit,
                pass_read_limit,
                std_span[const_size_type](indices_vec.data(), indices_vec.size()),
                mask_view,
                mask_data_pages,
                std_span[const_device_span_const_uint8_t](
                    <const_device_span_const_uint8_t*>spans_vec.data(), spans_vec.size()
                ),
                options.c_obj,
                self._stream.view().get(),
                _get_memory_resources(setup_mr)
            )
        self.mr = setup_mr
        self._setup_mrs.clear()

    def setup_chunking_for_payload_pages(
        self,
        size_t chunk_read_limit,
        size_t pass_read_limit,
        list row_group_indices: list[int],
        Column row_mask not None,
        object page_data: Sequence,
        ParquetReaderOptions options not None,
        object stream: CudaStreamLike | None = None,
        DeviceMemoryResource mr=None
    ) -> None:
        """Setup chunking information for payload columns read page by page.

        The data page mask is inferred from ``page_data``, which must be in the
        same order as the byte ranges returned by
        :meth:`payload_pages_byte_ranges`. Table chunks are read with
        :meth:`materialize_payload_columns_chunk`.

        Parameters
        ----------
        chunk_read_limit : int
            Limit on bytes returned per chunk (0 for no limit)
        pass_read_limit : int
            Limit on memory for reading/decompressing (0 for no limit)
        row_group_indices : list[int]
            Input row group indices
        row_mask : Column
            Boolean column indicating which rows need to be read
        page_data : Sequence
            Span-like objects containing the page data of payload columns, in
            the same order as the byte ranges returned by
            :meth:`payload_pages_byte_ranges`. ``None`` indicates a
            pruned page
        options : ParquetReaderOptions
            Parquet reader options
        stream : Stream, optional
            CUDA stream
        mr : DeviceMemoryResource, optional
            Device memory resource
        """
        cdef vector[size_type] indices_vec = row_group_indices

        cdef vector[device_span[const_uint8_t]] spans_vec
        for page in page_data:
            if page is None:
                spans_vec.push_back(device_span[const_uint8_t]())
            else:
                spans_vec.push_back(_get_device_span(page))

        self._stream = _get_stream(stream)
        # Kept on self so an exception after partial native allocation retains
        # setup_mr alongside self.mr until a later call succeeds and clears it.
        cdef MemoryResources setup_mr = _as_memory_resources(_get_memory_resource(mr))
        self._setup_mrs.append(setup_mr)
        # Released by materialize_payload_columns_chunk after the last chunk
        self._payload_chunk_data = page_data

        cdef column_view mask_view = row_mask.view()
        with nogil:
            self.c_obj.get()[0].setup_chunking_for_payload_pages(
                chunk_read_limit,
                pass_read_limit,
                std_span[const_size_type](indices_vec.data(), indices_vec.size()),
                mask_view,
                std_span[const_device_span_const_uint8_t](
                    <const_device_span_const_uint8_t*>spans_vec.data(), spans_vec.size()
                ),
                options.c_obj,
                self._stream.view().get(),
                _get_memory_resources(setup_mr)
            )
        self.mr = setup_mr
        self._setup_mrs.clear()

    def materialize_payload_columns_chunk(
        self,
        Column row_mask not None,
    ) -> TableWithMetadata:
        """Materialize a chunk of payload columns.

        Parameters
        ----------
        row_mask : Column
            Boolean column indicating surviving rows
        Returns
        -------
        TableWithMetadata
            Table chunk of materialized payload columns and metadata
        """
        cdef column_view mask_view = row_mask.view()
        cdef table_with_metadata c_result
        cdef bool more_chunks
        with nogil:
            c_result = move(self.c_obj.get()[0].materialize_payload_columns_chunk(
                mask_view
            ))
            more_chunks = self.c_obj.get()[0].has_next_table_chunk()
        if not more_chunks:
            self._payload_chunk_data = None
        return TableWithMetadata.from_libcudf(
            c_result, self._stream, _chunk_mr(self.mr, self._setup_mrs)
        )

    def construct_row_group_passes(
        self,
        cpp_read_columns_mode columns_mode,
        list row_group_indices: list[int],
        size_t pass_read_limit,
        ParquetReaderOptions options not None,
    ) -> list[list[int]]:
        """Partition row groups into passes such that the GPU memory required to
        materialize a pass for selected columns is bounded by the specified limit.

        Note that ``pass_read_limit`` is a hint, not an absolute limit. i.e. if
        a row group cannot fit within the limit, it will still constitute a valid
        pass.

        Parameters
        ----------
        columns_mode : ReadColumnsMode
            Columns selection to use for pass memory estimation
        row_group_indices : list[int]
            Input row group indices
        pass_read_limit : int
            Limit on the amount of memory used for reading and decompressing
            data, or 0 if there is no limit.
        options : ParquetReaderOptions
            Parquet reader options used to select columns.

        Returns
        -------
        list[list[int]]
            Lists of row group indices, one per pass.

        Raises
        ------
        ValueError
            If ``row_group_indices`` is empty.
        """
        cdef vector[size_type] indices_vec = row_group_indices
        cdef vector[vector[size_type]] passes
        with nogil:
            passes = move(
                self.c_obj.get()[0].construct_row_group_passes(
                    columns_mode,
                    std_span[const_size_type](
                        indices_vec.data(), indices_vec.size()
                    ),
                    pass_read_limit,
                    options.c_obj
                )
            )
        return passes

    def has_next_table_chunk(self) -> bool:
        """Check if there is any parquet data left to read.

        Returns
        -------
        bool
            True if there is data left to read
        """
        cdef bool result
        with nogil:
            result = self.c_obj.get()[0].has_next_table_chunk()
        return result


UseDataPageMask.__str__ = UseDataPageMask.__repr__
