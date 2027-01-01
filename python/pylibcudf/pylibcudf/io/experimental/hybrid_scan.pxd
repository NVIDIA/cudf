# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from libc.stdint cimport uint8_t
from libcpp cimport bool
from libcpp.memory cimport unique_ptr
from libcpp.vector cimport vector

from rmm.pylibrmm.memory_resource cimport DeviceMemoryResource
from rmm.pylibrmm.stream cimport Stream

from pylibcudf.column cimport Column
from pylibcudf.expressions cimport Expression
from pylibcudf.io.parquet cimport ParquetReaderOptions
from pylibcudf.io.parquet_metadata cimport FileMetaData as c_FileMetaData
from pylibcudf.io.types cimport TableWithMetadata
from pylibcudf.libcudf.io.hybrid_scan cimport (
    hybrid_scan_metadata as cpp_hybrid_scan_metadata,
    hybrid_scan_reader as cpp_hybrid_scan_reader,
    use_data_page_mask,
)
from pylibcudf.libcudf.io.hybrid_scan cimport const_uint8_t, std_span_const_uint8_t
from pylibcudf.libcudf.utilities.span cimport device_span


cdef device_span[const_uint8_t] _get_device_span(object obj) except *


cdef vector[std_span_const_uint8_t] _byte_spans(list buffers) except *


cdef DeviceMemoryResource _chunk_mr(DeviceMemoryResource mr, list setup_mrs)


cdef class HybridScanMetadata:
    cdef unique_ptr[cpp_hybrid_scan_metadata] c_obj


cdef class HybridScanReader:
    cdef unique_ptr[cpp_hybrid_scan_reader] c_obj
    cdef Stream _stream
    cdef DeviceMemoryResource mr
    cdef list _setup_mrs
    cdef object _filter_chunk_data
    cdef Expression _filter
    cdef object _payload_chunk_data
