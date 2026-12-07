# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from libcpp.memory cimport unique_ptr
from libcpp.utility cimport move
from pylibcudf.column cimport Column
from pylibcudf.libcudf.column.column cimport column
from pylibcudf.libcudf.column.column_view cimport column_view
from pylibcudf.libcudf.strings cimport findall as cpp_findall
from pylibcudf.strings.regex_program cimport RegexProgram
from pylibcudf.utils cimport _get_stream, _get_memory_resource
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pylibcudf.typing import CudaStreamLike
from pylibcudf.libcudf.utilities.memory_resource cimport to_device_resource_ref
from rmm.pylibrmm.memory_resource cimport DeviceMemoryResource
from rmm.pylibrmm.stream cimport Stream
from cuda.bindings.cyruntime cimport cudaStream_t
from rmm.librmm.cuda_stream_ref cimport stream_ref

__all__ = ["findall", "find_re", "find_re_bytes"]

cpdef Column findall(
    Column input, RegexProgram pattern, object stream: CudaStreamLike | None = None, DeviceMemoryResource mr=None
):
    """
    Returns a lists column of strings for each matching occurrence using
    the regex_program pattern within each string.

    For details, see :cpp:func:`findall`.

    Parameters
    ----------
    input : Column
        Strings instance for this operation
    pattern : RegexProgram
        Regex pattern
    stream : Stream | None
        CUDA stream on which to perform the operation.

    Returns
    -------
    Column
        New lists column of strings
    """
    cdef unique_ptr[column] c_result
    cdef Stream _stream = _get_stream(stream)
    cdef cudaStream_t _cs = _stream.view().get()
    mr = _get_memory_resource(mr)
    cdef column_view c_input = input.view()
    with nogil:
        c_result = cpp_findall.findall(
            c_input,
            pattern.c_obj.get()[0],
            _cs,
            to_device_resource_ref(mr.get_mr())
        )

    return Column.from_libcudf(move(c_result), _stream, mr)


cpdef Column find_re(
    Column input, RegexProgram pattern, object stream: CudaStreamLike | None = None, DeviceMemoryResource mr=None
):
    """
    Returns character positions where the pattern first matches
    the elements in input strings.

    For details, see :cpp:func:`find_re`

    Parameters
    ----------
    input : Column
        Strings instance for this operation
    pattern : RegexProgram
        Regex pattern
    stream : Stream | None
        CUDA stream on which to perform the operation.

    Returns
    -------
    Column
        New column of integers
    """
    cdef unique_ptr[column] c_result
    cdef Stream _stream = _get_stream(stream)
    cdef cudaStream_t _cs = _stream.view().get()
    mr = _get_memory_resource(mr)
    cdef column_view c_input = input.view()
    with nogil:
        c_result = cpp_findall.find_re(
            c_input,
            pattern.c_obj.get()[0],
            _cs,
            to_device_resource_ref(mr.get_mr())
        )

    return Column.from_libcudf(move(c_result), _stream, mr)


cpdef Column find_re_bytes(
    Column input, RegexProgram pattern, object stream: CudaStreamLike | None = None, DeviceMemoryResource mr=None
):
    """
    Returns byte offsets where the pattern first matches
    the elements in input strings.

    This is the same as :py:func:`find_re` except that the returned
    values are byte offsets instead of character positions.

    For details, see :cpp:func:`find_re_bytes`

    Parameters
    ----------
    input : Column
        Strings instance for this operation
    pattern : RegexProgram
        Regex pattern
    stream : CudaStreamLike | None
        CUDA stream on which to perform the operation.
    mr : DeviceMemoryResource | None
        Device memory resource used to allocate the returned column's device memory.

    Returns
    -------
    Column
        New column of integers
    """
    cdef unique_ptr[column] c_result
    cdef Stream _stream = _get_stream(stream)
    cdef stream_ref _cs = _stream.view()
    mr = _get_memory_resource(mr)
    cdef column_view c_input = input.view()
    with nogil:
        c_result = cpp_findall.find_re_bytes(
            c_input,
            pattern.c_obj.get()[0],
            _cs,
            to_device_resource_ref(mr.get_mr())
        )

    return Column.from_libcudf(move(c_result), _stream, mr)
