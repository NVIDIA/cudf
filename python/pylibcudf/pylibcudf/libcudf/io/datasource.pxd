# SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from libc.stddef cimport size_t
from libc.stdint cimport uint8_t
from libcpp.memory cimport unique_ptr
from libcpp.vector cimport vector
from pylibcudf.libcudf.io.types cimport filepath_source, source_info
from pylibcudf.exception_handler cimport libcudf_exception_handler


cdef extern from "cudf/io/datasource.hpp" \
        namespace "cudf::io" nogil:

    cdef cppclass datasource:
        size_t size() except +libcudf_exception_handler const

        cppclass buffer:
            const uint8_t* data() except +libcudf_exception_handler const
            size_t size() except +libcudf_exception_handler const

        unique_ptr[buffer] host_read(size_t offset, size_t size) except +libcudf_exception_handler

        size_t host_read_range(size_t, size_t, uint8_t*) except +libcudf_exception_handler

    cdef vector[unique_ptr[datasource]] make_datasources(
        source_info info
    ) except +libcudf_exception_handler

    cdef unique_ptr[datasource] make_file_source_with_descriptor(
        const filepath_source& file, int& local_fd
    ) except +libcudf_exception_handler
