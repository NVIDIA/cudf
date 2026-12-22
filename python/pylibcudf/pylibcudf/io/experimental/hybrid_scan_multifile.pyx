# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from libc.stddef cimport size_t
from libcpp cimport bool
from cython.operator cimport dereference
from libcpp.memory cimport make_unique, shared_ptr, unique_ptr
from libcpp.pair cimport pair
from libcpp.span cimport span as std_span
from libcpp.utility cimport move
from libcpp.vector cimport vector

from rmm.pylibrmm.memory_resource cimport DeviceMemoryResource
from rmm.pylibrmm.stream cimport Stream

from pylibcudf.column cimport Column
from pylibcudf.io.experimental.hybrid_scan cimport (
    HybridScanMetadata,
    _byte_spans,
    _chunk_mr,
    _get_device_span,
)
from pylibcudf.io.parquet cimport ParquetReaderOptions
from pylibcudf.io.parquet_metadata cimport FileMetaData as c_FileMetaData
from pylibcudf.io.text cimport ByteRangeInfo
from pylibcudf.io.types cimport TableWithMetadata
from pylibcudf.libcudf.column.column cimport column
from pylibcudf.libcudf.column.column_view cimport column_view
from pylibcudf.libcudf.io.hybrid_scan cimport (
    const_device_span_const_uint8_t,
    const_std_span_const_uint8_t,
    const_uint8_t,
    read_columns_mode as cpp_read_columns_mode,
    std_span_const_uint8_t,
)
from pylibcudf.libcudf.io.hybrid_scan_multifile cimport (
    const_vector_size_type,
    hybrid_scan_multifile as cpp_hybrid_scan_multifile,
)
from pylibcudf.libcudf.io.parquet_metadata cimport const_FileMetaData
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
    from collections.abc import Buffer, Sequence
    from pylibcudf.typing import CudaStreamLike

from pylibcudf.io.parquet_metadata import FileMetaData

import pylibcudf.libcudf.io.hybrid_scan

ReadColumnsMode = pylibcudf.libcudf.io.hybrid_scan.read_columns_mode

__all__ = ["HybridScanMultiFile", "RowGroupIndices"]


cdef class RowGroupIndices:
    """Immutable per-source row group indices held as a C++ object.

    Converting a ``list[list[int]]`` into a ``std::vector<std::vector<size_type>>``
    is done once at construction. Instances are accepted and returned by the
    :class:`HybridScanMultiFile` methods so that the conversion is not repeated on
    every call.
    """

    def __init__(self):
        raise ValueError(
            "RowGroupIndices cannot be constructed directly. "
            "Use from_lists()."
        )

    @staticmethod
    def from_lists(object row_group_indices) -> RowGroupIndices:
        """Create RowGroupIndices from per-source row group indices.

        Parameters
        ----------
        row_group_indices : Sequence[Sequence[int]]
            Row group indices, one inner sequence per source

        Returns
        -------
        RowGroupIndices
        """
        cdef vector[vector[size_type]] indices = row_group_indices
        return RowGroupIndices.from_libcudf(move(indices))

    @staticmethod
    cdef RowGroupIndices from_libcudf(vector[vector[size_type]] indices):
        cdef RowGroupIndices result = RowGroupIndices.__new__(RowGroupIndices)
        result.c_obj = move(indices)
        return result

    def tolist(self) -> list[list[int]]:
        """Return the indices as a ``list[list[int]]``."""
        return [list(g) for g in self.c_obj]


cdef class HybridScanMultiFile:
    """Experimental multi-source Parquet reader for highly selective filters.

    Vectorizes the :class:`~pylibcudf.io.experimental.hybrid_scan.HybridScanReader`
    APIs over multiple Parquet sources.
    Inputs and outputs are indexed by source order, except for the row mask which
    is a single boolean column spanning all rows of all sources concatenated in
    source order, then in row-group order within a source.

    For details, see
    :cpp:class:`cudf::io::parquet::experimental::hybrid_scan_multifile`

    Examples
    --------
    >>> import pylibcudf as plc
    >>> reader = plc.io.experimental.HybridScanMultiFile.from_parquet_metadatas(
    ...     metadatas, options)
    >>> row_groups = reader.all_row_groups(options)
    """

    def __cinit__(self):
        self._setup_mrs = []

    def __init__(self):
        raise ValueError(
            "HybridScanMultiFile cannot be constructed directly. "
            "Use from_parquet_metadatas() or from_metadata()."
        )

    @staticmethod
    def from_parquet_metadatas(
        object parquet_metadatas: Sequence[FileMetaData],
        ParquetReaderOptions options not None,
    ) -> HybridScanMultiFile:
        """Create a HybridScanMultiFile from pre-populated metadata.

        Parameters
        ----------
        parquet_metadatas : Sequence[FileMetaData]
            Pre-populated Parquet file metadata, one per source
        options : ParquetReaderOptions
            Parquet reader options

        Returns
        -------
        HybridScanMultiFile
        """
        cdef HybridScanMultiFile reader = HybridScanMultiFile.__new__(
            HybridScanMultiFile
        )
        cdef vector[cpp_FileMetaData] metadatas
        cdef c_FileMetaData metadata
        for metadata in parquet_metadatas:
            metadatas.push_back(metadata.c_obj.get()[0])
        with nogil:
            reader.c_obj = make_unique[cpp_hybrid_scan_multifile](
                host_span[const_FileMetaData](
                    <const_FileMetaData*>metadatas.data(), metadatas.size()
                ),
                options.c_obj
            )
        return reader

    @staticmethod
    def from_metadata(
        HybridScanMetadata metadata not None,
        ParquetReaderOptions options not None,
    ) -> HybridScanMultiFile:
        """Create a HybridScanMultiFile that shares pre-parsed metadata.

        The reader shares the pre-parsed metadata instead of copying it, and
        validates and interprets it with the given options. See
        :class:`HybridScanMetadata` for thread safety when setting up the page
        index after construction.

        Parameters
        ----------
        metadata : HybridScanMetadata
            Shared metadata of all sources to read
        options : ParquetReaderOptions
            Parquet reader options

        Returns
        -------
        HybridScanMultiFile
        """
        cdef HybridScanMultiFile reader = HybridScanMultiFile.__new__(
            HybridScanMultiFile
        )
        with nogil:
            reader.c_obj = make_unique[cpp_hybrid_scan_multifile](
                metadata.c_obj.get()[0], options.c_obj
            )
        return reader

    def parquet_metadatas(self) -> list[FileMetaData]:
        """Get the Parquet file footer metadata of all sources.

        Returns
        -------
        list[FileMetaData]
            Parquet file footer metadata, one per source
        """
        cdef vector[shared_ptr[const_FileMetaData]] c_result
        cdef vector[unique_ptr[cpp_FileMetaData]] c_copies
        cdef size_t i
        with nogil:
            c_result = self.c_obj.get()[0].parquet_metadatas()
            c_copies.reserve(c_result.size())
            for i in range(c_result.size()):
                c_copies.push_back(
                    move(make_unique[cpp_FileMetaData](dereference(c_result[i])))
                )
        return [
            c_FileMetaData.from_libcudf(move(c_copies[source]))
            for source in range(c_copies.size())
        ]

    def page_index_byte_ranges(self) -> list[ByteRangeInfo]:
        """Get the byte range of the page index of all sources.

        Returns
        -------
        list[ByteRangeInfo]
            Byte range of the page index, one per source
        """
        cdef vector[byte_range_info] ranges
        with nogil:
            ranges = move(self.c_obj.get()[0].page_index_byte_ranges())
        return [ByteRangeInfo(r.offset(), r.size()) for r in ranges]

    def setup_page_indexes(
        self, object page_index_bytes: Sequence[Buffer]
    ) -> None:
        """Setup the page index within the Parquet file metadata of all sources.

        Parameters
        ----------
        page_index_bytes : Sequence[Buffer]
            Parquet page index buffer bytes, one per source
        """
        # Hold a buffer view on each page index so its memory stays valid while parsing
        page_index_bytes = [memoryview(buf) for buf in page_index_bytes]
        cdef vector[std_span_const_uint8_t] spans = _byte_spans(page_index_bytes)
        with nogil:
            self.c_obj.get()[0].setup_page_indexes(
                std_span[const_std_span_const_uint8_t](
                    <const_std_span_const_uint8_t*>spans.data(), spans.size()
                )
            )

    def all_row_groups(self, ParquetReaderOptions options not None) -> RowGroupIndices:
        """Get all available per-source row group indices.

        Parameters
        ----------
        options : ParquetReaderOptions
            Parquet reader options

        Returns
        -------
        RowGroupIndices
            Row group indices, one inner list per source
        """
        cdef vector[vector[size_type]] groups
        with nogil:
            groups = move(self.c_obj.get()[0].all_row_groups(options.c_obj))
        return RowGroupIndices.from_libcudf(move(groups))

    def total_rows_in_row_groups(
        self, RowGroupIndices row_group_indices not None
    ) -> int:
        """Get the total number of top-level rows in the row groups.

        Parameters
        ----------
        row_group_indices : RowGroupIndices
            Input row group indices, one list per source

        Returns
        -------
        int
            Total number of top-level rows across all sources
        """
        cdef size_type result
        with nogil:
            result = self.c_obj.get()[0].total_rows_in_row_groups(
                host_span[const_vector_size_type](
                    <const_vector_size_type*>row_group_indices.c_obj.data(),
                    row_group_indices.c_obj.size()
                )
            )
        return result

    def reset_column_selection(self) -> None:
        """Reset the column selection state.

        Resets the internal column selection state forcing re-selection of columns in
        subsequent filter and read operations
        """
        with nogil:
            self.c_obj.get()[0].reset_column_selection()

    def filter_row_groups_with_byte_range(
        self,
        RowGroupIndices row_group_indices not None,
        ParquetReaderOptions options not None
    ) -> RowGroupIndices:
        """Filter row groups using the byte range from the options.

        Parameters
        ----------
        row_group_indices : RowGroupIndices
            Input row group indices, one list per source
        options : ParquetReaderOptions
            Parquet reader options

        Returns
        -------
        RowGroupIndices
            Filtered row group indices, one inner list per source
        """
        cdef vector[vector[size_type]] filtered
        with nogil:
            filtered = self.c_obj.get()[0].filter_row_groups_with_byte_range(
                host_span[const_vector_size_type](
                    <const_vector_size_type*>row_group_indices.c_obj.data(),
                    row_group_indices.c_obj.size()
                ),
                options.c_obj
            )
        return RowGroupIndices.from_libcudf(move(filtered))

    def filter_row_groups_with_stats(
        self,
        RowGroupIndices row_group_indices not None,
        ParquetReaderOptions options not None,
        object stream: CudaStreamLike | None = None
    ) -> RowGroupIndices:
        """Filter row groups using column chunk statistics.

        Parameters
        ----------
        row_group_indices : RowGroupIndices
            Input row group indices, one list per source
        options : ParquetReaderOptions
            Parquet reader options
        stream : Stream, optional
            CUDA stream

        Returns
        -------
        RowGroupIndices
            Filtered row group indices, one inner list per source
        """
        cdef Stream _stream = _get_stream(stream)
        cdef vector[vector[size_type]] filtered
        with nogil:
            filtered = self.c_obj.get()[0].filter_row_groups_with_stats(
                host_span[const_vector_size_type](
                    <const_vector_size_type*>row_group_indices.c_obj.data(),
                    row_group_indices.c_obj.size()
                ),
                options.c_obj,
                _stream.view().get()
            )
        return RowGroupIndices.from_libcudf(move(filtered))

    def bloom_filters_byte_ranges(
        self,
        RowGroupIndices row_group_indices not None,
        ParquetReaderOptions options not None
    ) -> tuple[list[ByteRangeInfo], list[int]]:
        """Get byte ranges of bloom filters for row group pruning.

        Parameters
        ----------
        row_group_indices : RowGroupIndices
            Input row group indices, one list per source
        options : ParquetReaderOptions
            Parquet reader options

        Returns
        -------
        tuple[list[ByteRangeInfo], list[int]]
            Flattened bloom filter byte ranges and their corresponding source indices
        """
        cdef pair[vector[byte_range_info], vector[size_type]] c_result
        with nogil:
            c_result = self.c_obj.get()[0].bloom_filters_byte_ranges(
                host_span[const_vector_size_type](
                    <const_vector_size_type*>row_group_indices.c_obj.data(),
                    row_group_indices.c_obj.size()
                ),
                options.c_obj
            )
        return (
            [ByteRangeInfo(r.offset(), r.size()) for r in c_result.first],
            list(c_result.second),
        )

    def dictionary_pages_byte_ranges(
        self,
        RowGroupIndices row_group_indices not None,
        ParquetReaderOptions options not None
    ) -> tuple[list[ByteRangeInfo], list[int]]:
        """Get byte ranges of column chunk dictionary pages for row group pruning.

        Parameters
        ----------
        row_group_indices : RowGroupIndices
            Input row group indices, one list per source
        options : ParquetReaderOptions
            Parquet reader options

        Returns
        -------
        tuple[list[ByteRangeInfo], list[int]]
            Flattened dictionary page byte ranges and their corresponding source
            indices
        """
        cdef pair[vector[byte_range_info], vector[size_type]] c_result
        with nogil:
            c_result = self.c_obj.get()[0].dictionary_pages_byte_ranges(
                host_span[const_vector_size_type](
                    <const_vector_size_type*>row_group_indices.c_obj.data(),
                    row_group_indices.c_obj.size()
                ),
                options.c_obj
            )
        return (
            [ByteRangeInfo(r.offset(), r.size()) for r in c_result.first],
            list(c_result.second),
        )

    def build_all_true_row_mask(
        self,
        RowGroupIndices row_group_indices not None,
        object stream: CudaStreamLike | None = None,
        DeviceMemoryResource mr=None
    ) -> Column:
        """Build an all-true boolean column spanning all selected rows.

        Parameters
        ----------
        row_group_indices : RowGroupIndices
            Input row group indices, one list per source
        stream : Stream, optional
            CUDA stream
        mr : DeviceMemoryResource, optional
            Device memory resource

        Returns
        -------
        Column
            An all-true boolean column spanning all selected rows across all sources
        """
        cdef Stream _stream = _get_stream(stream)
        mr = _get_memory_resource(mr)
        cdef unique_ptr[column] c_result
        with nogil:
            c_result = self.c_obj.get()[0].build_all_true_row_mask(
                host_span[const_vector_size_type](
                    <const_vector_size_type*>row_group_indices.c_obj.data(),
                    row_group_indices.c_obj.size()
                ),
                _stream.view().get(),
                _get_memory_resources(mr)
            )
        return Column.from_libcudf(move(c_result), _stream, mr)

    def build_row_mask_with_page_index_stats(
        self,
        RowGroupIndices row_group_indices not None,
        ParquetReaderOptions options not None,
        object stream: CudaStreamLike | None = None,
        DeviceMemoryResource mr=None
    ) -> Column:
        """Build a boolean column indicating surviving rows from page stats.

        Parameters
        ----------
        row_group_indices : RowGroupIndices
            Input row group indices, one list per source
        options : ParquetReaderOptions
            Parquet reader options
        stream : Stream, optional
            CUDA stream
        mr : DeviceMemoryResource, optional
            Device memory resource

        Returns
        -------
        Column
            Boolean column indicating surviving rows across all sources
        """
        cdef Stream _stream = _get_stream(stream)
        mr = _get_memory_resource(mr)
        cdef unique_ptr[column] c_result
        with nogil:
            c_result = self.c_obj.get()[0].build_row_mask_with_page_index_stats(
                host_span[const_vector_size_type](
                    <const_vector_size_type*>row_group_indices.c_obj.data(),
                    row_group_indices.c_obj.size()
                ),
                options.c_obj,
                _stream.view().get(),
                _get_memory_resources(mr)
            )
        return Column.from_libcudf(move(c_result), _stream, mr)

    def all_column_chunks_byte_ranges(
        self,
        RowGroupIndices row_group_indices not None,
        ParquetReaderOptions options not None
    ) -> tuple[list[ByteRangeInfo], list[int]]:
        """Get byte ranges of column chunks of all columns.

        Parameters
        ----------
        row_group_indices : RowGroupIndices
            Input row group indices, one list per source
        options : ParquetReaderOptions
            Parquet reader options

        Returns
        -------
        tuple[list[ByteRangeInfo], list[int]]
            Flattened byte ranges to column chunks of all columns and their
            corresponding source indices
        """
        cdef pair[vector[byte_range_info], vector[size_type]] c_result
        with nogil:
            c_result = self.c_obj.get()[0].all_column_chunks_byte_ranges(
                host_span[const_vector_size_type](
                    <const_vector_size_type*>row_group_indices.c_obj.data(),
                    row_group_indices.c_obj.size()
                ),
                options.c_obj
            )
        return (
            [ByteRangeInfo(r.offset(), r.size()) for r in c_result.first],
            list(c_result.second),
        )

    def materialize_all_columns(
        self,
        RowGroupIndices row_group_indices not None,
        list column_chunk_data: list[Span],
        ParquetReaderOptions options not None,
        object stream: CudaStreamLike | None = None,
        DeviceMemoryResource mr=None
    ) -> TableWithMetadata:
        """Materialize all columns.

        Parameters
        ----------
        row_group_indices : RowGroupIndices
            Input row group indices, one list per source
        column_chunk_data : list[Span]
            Span-like objects containing flattened column chunk data of all
            columns, in the same order as ``all_column_chunks_byte_ranges``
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
        cdef Stream _stream = _get_stream(stream)
        mr = _get_memory_resource(mr)
        cdef vector[device_span[const_uint8_t]] spans_vec
        for span in column_chunk_data:
            spans_vec.push_back(_get_device_span(span))
        cdef table_with_metadata c_result
        cdef MemoryResources setup_mr = _as_memory_resources(mr)
        self._setup_mrs.append(setup_mr)
        with nogil:
            c_result = self.c_obj.get()[0].materialize_all_columns(
                host_span[const_vector_size_type](
                    <const_vector_size_type*>row_group_indices.c_obj.data(),
                    row_group_indices.c_obj.size()
                ),
                host_span[const_device_span_const_uint8_t](
                    <const_device_span_const_uint8_t*>spans_vec.data(),
                    spans_vec.size()
                ),
                options.c_obj,
                _stream.view().get(),
                _get_memory_resources(setup_mr)
            )
        self.mr = setup_mr
        self._setup_mrs.clear()
        return TableWithMetadata.from_libcudf(c_result, _stream, mr)

    def payload_pages_byte_ranges(
        self,
        RowGroupIndices row_group_indices not None,
        Column row_mask not None,
        ParquetReaderOptions options not None,
        object stream: CudaStreamLike | None = None
    ) -> tuple[list[ByteRangeInfo], list[int]]:
        """Get byte ranges of the pages of payload columns.

        Byte ranges are flattened in source, row group, column chunk, and page
        order. Dictionary pages precede data pages within a column chunk, and
        pruned pages are returned as empty byte ranges.

        Parameters
        ----------
        row_group_indices : RowGroupIndices
            Input row group indices, one list per source
        row_mask : Column
            Boolean column indicating which rows need to be read
        options : ParquetReaderOptions
            Parquet reader options
        stream : Stream, optional
            CUDA stream

        Returns
        -------
        tuple[list[ByteRangeInfo], list[int]]
            Flattened byte ranges to the pages of payload columns and the source
            index of each byte range
        """
        cdef Stream _stream = _get_stream(stream)
        cdef column_view mask_view = row_mask.view()
        cdef pair[vector[byte_range_info], vector[size_type]] c_result
        with nogil:
            c_result = move(self.c_obj.get()[0].payload_pages_byte_ranges(
                host_span[const_vector_size_type](
                    <const_vector_size_type*>row_group_indices.c_obj.data(),
                    row_group_indices.c_obj.size()
                ),
                mask_view,
                options.c_obj,
                _stream.view().get()
            ))
        return (
            [ByteRangeInfo(r.offset(), r.size()) for r in c_result.first],
            list(c_result.second),
        )

    def setup_chunking_for_payload_pages(
        self,
        size_t chunk_read_limit,
        size_t pass_read_limit,
        RowGroupIndices row_group_indices not None,
        Column row_mask not None,
        object page_data: Sequence,
        ParquetReaderOptions options not None,
        object stream: CudaStreamLike | None = None,
        DeviceMemoryResource mr=None
    ) -> None:
        """Setup chunking information for payload columns read page by page.

        The data page mask is inferred from ``page_data``, which must have the
        same shape as the byte ranges returned by
        :meth:`payload_pages_byte_ranges`.

        Parameters
        ----------
        chunk_read_limit : int
            Limit on bytes returned per chunk (0 for no limit)
        pass_read_limit : int
            Limit on memory for reading/decompressing (0 for no limit)
        row_group_indices : RowGroupIndices
            Input row group indices, one list per source
        row_mask : Column
            Boolean column indicating which rows need to be read
        page_data : Sequence
            Span-like objects containing the page data of payload columns, in
            the same order as the byte ranges returned by
            :meth:`payload_pages_byte_ranges`. ``None`` indicates a pruned page
        options : ParquetReaderOptions
            Parquet reader options
        stream : Stream, optional
            CUDA stream
        mr : DeviceMemoryResource, optional
            Device memory resource
        """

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
        # keep reference to avoid use-after-free of device spans
        self._payload_page_data = page_data

        cdef column_view mask_view = row_mask.view()
        with nogil:
            self.c_obj.get()[0].setup_chunking_for_payload_pages(
                chunk_read_limit,
                pass_read_limit,
                host_span[const_vector_size_type](
                    <const_vector_size_type*>row_group_indices.c_obj.data(),
                    row_group_indices.c_obj.size()
                ),
                mask_view,
                host_span[const_device_span_const_uint8_t](
                    <const_device_span_const_uint8_t*>spans_vec.data(),
                    spans_vec.size()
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
            Boolean column indicating which rows need to be read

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
            self._payload_page_data = None
        return TableWithMetadata.from_libcudf(
            c_result, self._stream, _chunk_mr(self.mr, self._setup_mrs)
        )

    def construct_row_group_passes(
        self,
        cpp_read_columns_mode columns_mode,
        RowGroupIndices row_group_indices not None,
        size_t pass_read_limit,
        ParquetReaderOptions options not None,
    ) -> list[RowGroupIndices]:
        """Partition row groups into passes such that the GPU memory required to
        materialize a pass for selected columns is bounded by the specified limit.

        Note that ``pass_read_limit`` is a hint, not an absolute limit. i.e. if
        a row group cannot fit within the limit, it will still constitute a valid
        pass.

        Parameters
        ----------
        columns_mode : ReadColumnsMode
            Columns selection to use for pass memory estimation
        row_group_indices : RowGroupIndices
            Input row group indices, one list per source.
        pass_read_limit : int
            Limit on the amount of memory used for reading and decompressing
            data, or 0 if there is no limit.
        options : ParquetReaderOptions
            Parquet reader options used to select columns.

        Returns
        -------
        list[RowGroupIndices]
            Per-source row group indices, one list per pass.

        Raises
        ------
        ValueError
            If ``row_group_indices`` is empty.
        """
        cdef vector[vector[vector[size_type]]] passes
        with nogil:
            passes = move(
                self.c_obj.get()[0].construct_row_group_passes(
                    columns_mode,
                    std_span[const_vector_size_type](
                        <const_vector_size_type*>row_group_indices.c_obj.data(),
                        row_group_indices.c_obj.size()
                    ),
                    pass_read_limit,
                    options.c_obj
                )
            )
        return [RowGroupIndices.from_libcudf(move(p)) for p in passes]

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
