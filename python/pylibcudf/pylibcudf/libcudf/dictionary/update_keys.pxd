# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from libcpp.memory cimport unique_ptr
from pylibcudf.exception_handler cimport libcudf_exception_handler
from pylibcudf.libcudf.column.column cimport column
from pylibcudf.libcudf.dictionary.dictionary_column_view cimport (
    dictionary_column_view,
)

from rmm.librmm.cuda_stream_ref cimport stream_ref
from rmm.librmm.memory_resource cimport device_resource_ref


cdef extern from "cudf/dictionary/update_keys.hpp" namespace "cudf::dictionary" nogil:
    cdef unique_ptr[column] remove_unused_keys(
        const dictionary_column_view& dictionary_column,
        stream_ref stream,
        device_resource_ref mr
    ) except +libcudf_exception_handler
