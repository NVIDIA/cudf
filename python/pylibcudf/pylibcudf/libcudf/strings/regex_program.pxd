# SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from libcpp.memory cimport unique_ptr
from libcpp.string cimport string
from pylibcudf.exception_handler cimport libcudf_exception_handler
from pylibcudf.libcudf.strings.regex_flags cimport capture_groups, regex_backend, regex_flags


cdef extern from "cudf/strings/regex/regex_program.hpp" \
        namespace "cudf::strings" nogil:

    cdef cppclass regex_program:

        @staticmethod
        unique_ptr[regex_program] create(
            string pattern,
            regex_flags flags
        ) except +libcudf_exception_handler

        @staticmethod
        unique_ptr[regex_program] create(
            string pattern,
            regex_backend backend,
            regex_flags flags,
            capture_groups capture
        ) except +libcudf_exception_handler
