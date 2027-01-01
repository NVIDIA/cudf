# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from pylibcudf.exception_handler cimport libcudf_exception_handler
from pylibcudf.libcudf.column.column_view cimport column_view


cdef extern from "cudf/dictionary/dictionary_column_view.hpp" namespace "cudf" nogil:
    cdef cppclass dictionary_column_view(column_view):
        dictionary_column_view(
            const column_view& dictionary_column
        ) except +libcudf_exception_handler
