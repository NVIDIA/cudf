# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


from libcpp.memory cimport unique_ptr
from libcpp.string cimport string
from libcpp.utility cimport move
from pylibcudf.libcudf.strings.regex_flags cimport capture_groups, regex_backend, regex_flags
from pylibcudf.libcudf.strings.regex_program cimport regex_program

from pylibcudf.libcudf.strings.regex_flags import (
    regex_backend as RegexBackend,  # no-cython-lint
)

__all__ = ["RegexBackend", "RegexProgram"]

cdef class RegexProgram:
    """Regex program class.

    This is the Cython representation of
    :cpp:class:`cudf::strings::regex_program`.

    Do not instantiate this class directly, use the `create` method.

    """
    def __init__(self, *args, **kwargs):
        raise ValueError("Do not instantiate RegexProgram directly, use create")

    __hash__ = None

    @staticmethod
    def create(
        str pattern,
        regex_flags flags,
        regex_backend backend=regex_backend.INTERPRETER,
    ) -> RegexProgram:
        """Create a program from a pattern.

        For details, see :cpp:func:`create`.

        Parameters
        ----------
        pattern : str
            Regex pattern
        flags : RegexFlags
            Regex flags for interpreting special characters in the pattern
        backend : RegexBackend, default RegexBackend.INTERPRETER
            Select the interpreter or experimental JIT execution backend.

        Returns
        -------
        RegexProgram
            A new RegexProgram
        """
        cdef unique_ptr[regex_program] c_prog
        cdef string c_pattern = pattern.encode()

        cdef RegexProgram ret = RegexProgram.__new__(RegexProgram)
        with nogil:
            c_prog = regex_program.create(
                c_pattern, backend, flags, capture_groups.EXTRACT
            )

        ret.c_obj = move(c_prog)
        return ret
