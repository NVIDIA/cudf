# SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from libc.stdint cimport uint8_t
from libc.stddef cimport size_t
from libcpp cimport bool
from libcpp.memory cimport unique_ptr
from libcpp.vector cimport vector
from pylibcudf.exception_handler cimport libcudf_exception_handler
from pylibcudf.libcudf.table.table_view cimport table_view
from pylibcudf.libcudf.types cimport size_type
from pylibcudf.libcudf.utilities.span cimport device_span
from pylibcudf.libcudf.utilities.device_buffer cimport device_buffer
from cuda.bindings.cyruntime cimport cudaStream_t
from rmm.librmm.memory_resource cimport device_async_resource_ref


cdef extern from "cudf/contiguous_split.hpp" namespace "cudf" nogil:
    cdef cppclass packed_columns:
        unique_ptr[vector[uint8_t]] metadata
        unique_ptr[device_buffer[uint8_t]] gpu_data

    cdef cppclass chunked_pack:
        bool has_next()
        size_t get_total_contiguous_size()
        size_t next(
            const device_span[uint8_t] &
        ) except +libcudf_exception_handler
        unique_ptr[vector[uint8_t]] build_metadata(
        ) except +libcudf_exception_handler

        @staticmethod
        unique_ptr[chunked_pack] create(
            const table_view & input,
            size_t user_buffer_size,
            cudaStream_t stream,
            device_async_resource_ref temp_mr,
        ) except +libcudf_exception_handler

    cdef struct packed_table:
        table_view table
        packed_columns data

    cdef vector[packed_table] contiguous_split (
        const table_view& input_table,
        const vector[size_type]& splits,
        cudaStream_t stream,
        device_async_resource_ref mr
    ) except +libcudf_exception_handler

    cdef packed_columns pack (
        const table_view& input,
        cudaStream_t stream,
        device_async_resource_ref mr
    ) except +libcudf_exception_handler

    cdef table_view unpack (
        const packed_columns& input
    ) except +libcudf_exception_handler

    cdef table_view unpack (
        const uint8_t* metadata,
        const uint8_t* gpu_data
    ) except +libcudf_exception_handler
