# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from libcpp cimport bool
from libcpp.memory cimport unique_ptr
from libcpp.utility cimport move
from pylibcudf.libcudf cimport unary as cpp_unary
from pylibcudf.libcudf.column.column cimport column
from pylibcudf.libcudf.column.column_view cimport bit_cast as cpp_bit_cast
from pylibcudf.libcudf.column.column_view cimport column_view
from pylibcudf.libcudf.unary cimport unary_operator
from rmm.pylibrmm.stream cimport Stream
from pylibcudf.libcudf.utilities.memory_resource cimport to_device_resource_ref
from rmm.pylibrmm.memory_resource cimport DeviceMemoryResource

from pylibcudf.libcudf.unary import \
    unary_operator as UnaryOperator  # no-cython-lint

from .column cimport Column
from .types cimport DataType
from .utils cimport _get_stream, _get_memory_resource
import warnings
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pylibcudf.typing import CudaStreamLike
from cuda.bindings.cyruntime cimport cudaStream_t

__all__ = [
    "UnaryOperator",
    "bit_cast",
    "cast",
    "is_nan",
    "is_not_nan",
    "is_null",
    "is_supported_cast",
    "is_valid",
    "unary_operation",
]

cpdef Column unary_operation(
    Column input, unary_operator op, object stream: CudaStreamLike | None = None, DeviceMemoryResource mr=None
):
    """Perform a unary operation on a column.

    For details, see :cpp:func:`unary_operation`.

    Parameters
    ----------
    input : Column
        The column to operate on.
    op : UnaryOperator
        The operation to perform.
    stream : Stream | None
        CUDA stream on which to perform the operation.
    mr : DeviceMemoryResource | None
        Device memory resource used to allocate the returned column's device memory.

    Returns
    -------
    pylibcudf.Column
        The result of the unary operation
    """
    cdef unique_ptr[column] result

    cdef Stream _stream = _get_stream(stream)
    cdef cudaStream_t _cs = _stream.view().get()
    mr = _get_memory_resource(mr)

    cdef column_view c_input = input.view()
    with nogil:
        result = cpp_unary.unary_operation(
            c_input, op, _cs, to_device_resource_ref(mr.get_mr())
        )

    return Column.from_libcudf(move(result), _stream, mr)


cpdef Column is_null(Column input, object stream: CudaStreamLike | None = None, DeviceMemoryResource mr=None):
    """Check whether elements of a column are null.

    For details, see :cpp:func:`is_null`.

    Parameters
    ----------
    input : Column
        The column to check.
    stream : Stream | None
        CUDA stream on which to perform the operation.
    mr : DeviceMemoryResource | None
        Device memory resource used to allocate the returned column's device memory.

    Returns
    -------
    pylibcudf.Column
        A boolean column with ``True`` representing null values.
    """
    cdef unique_ptr[column] result

    cdef Stream _stream = _get_stream(stream)
    cdef cudaStream_t _cs = _stream.view().get()
    mr = _get_memory_resource(mr)

    cdef column_view c_input = input.view()
    with nogil:
        result = cpp_unary.is_null(c_input, _cs, to_device_resource_ref(mr.get_mr()))

    return Column.from_libcudf(move(result), _stream, mr)


cpdef Column is_valid(Column input, object stream: CudaStreamLike | None = None, DeviceMemoryResource mr=None):
    """Check whether elements of a column are valid.

    For details, see :cpp:func:`is_valid`.

    Parameters
    ----------
    input : Column
        The column to check.
    stream : Stream | None
        CUDA stream on which to perform the operation.
    mr : DeviceMemoryResource | None
        Device memory resource used to allocate the returned column's device memory.

    Returns
    -------
    pylibcudf.Column
        A boolean column with ``True`` representing valid values.
    """
    cdef unique_ptr[column] result

    cdef Stream _stream = _get_stream(stream)
    cdef cudaStream_t _cs = _stream.view().get()
    mr = _get_memory_resource(mr)

    cdef column_view c_input = input.view()
    with nogil:
        result = cpp_unary.is_valid(c_input, _cs, to_device_resource_ref(mr.get_mr()))

    return Column.from_libcudf(move(result), _stream, mr)


cpdef Column cast(
    Column input, DataType data_type, object stream: CudaStreamLike | None = None, DeviceMemoryResource mr=None
):
    """Cast a column to a different data type.

    For details, see :cpp:func:`cast`.

    Parameters
    ----------
    input : Column
        The column to check.
    data_type : DataType
        The data type to cast to.
    stream : Stream | None
        CUDA stream on which to perform the operation.
    mr : DeviceMemoryResource | None
        Device memory resource used to allocate the returned column's device memory.

    Returns
    -------
    pylibcudf.Column
        A boolean column with ``True`` representing null values.
    """
    cdef unique_ptr[column] result

    cdef Stream _stream = _get_stream(stream)
    cdef cudaStream_t _cs = _stream.view().get()
    mr = _get_memory_resource(mr)

    cdef column_view c_input = input.view()
    with nogil:
        result = cpp_unary.cast(
            c_input, data_type.c_obj, _cs, to_device_resource_ref(mr.get_mr())
        )

    return Column.from_libcudf(move(result), _stream, mr)


cpdef Column bit_cast(
    Column input, DataType data_type, object stream: CudaStreamLike | None = None, DeviceMemoryResource mr=None
):
    """Bit-cast a column to a different data type.

    For details, see :cpp:func:`bit_cast`.

    Parameters
    ----------
    input : Column
        The column to bit-cast.
    data_type : DataType
        The data type to bit-cast to.
    stream : Stream | None
        Unused. This cast does not launch device work.

        .. deprecated:: 27.02
            ``stream`` is unused and deprecated and will be removed in a
            future version of pylibcudf.

    mr : DeviceMemoryResource | None
        Unused. The result shares ``input``'s device memory.

        .. deprecated:: 27.02
            ``mr`` is unused and deprecated and will be removed in a future
            version of pylibcudf.

    Returns
    -------
    pylibcudf.Column
        A view of ``input``'s device memory reinterpreted as ``data_type``.
    """
    for name, value in (("stream", stream), ("mr", mr)):
        if value is not None:
            warnings.warn(
                f"The {name} parameter of bit_cast is unused and deprecated "
                "and will be removed in a future version of pylibcudf.",
                FutureWarning,
                stacklevel=2,
            )

    cdef column_view c_input = input.view()
    cdef column_view c_result
    with nogil:
        c_result = cpp_bit_cast(c_input, data_type.c_obj)

    return Column.from_column_view(c_result, input)


cpdef Column is_nan(Column input, object stream: CudaStreamLike | None = None, DeviceMemoryResource mr=None):
    """Check whether elements of a column are nan.

    For details, see :cpp:func:`is_nan`.

    Parameters
    ----------
    input : Column
        The column to check.
    stream : Stream | None
        CUDA stream on which to perform the operation.
    mr : DeviceMemoryResource | None
        Device memory resource used to allocate the returned column's device memory.

    Returns
    -------
    pylibcudf.Column
        A boolean column with ``True`` representing nan values.
    """
    cdef unique_ptr[column] result

    cdef Stream _stream = _get_stream(stream)
    cdef cudaStream_t _cs = _stream.view().get()
    mr = _get_memory_resource(mr)

    cdef column_view c_input = input.view()
    with nogil:
        result = cpp_unary.is_nan(c_input, _cs, to_device_resource_ref(mr.get_mr()))

    return Column.from_libcudf(move(result), _stream, mr)


cpdef Column is_not_nan(Column input, object stream: CudaStreamLike | None = None, DeviceMemoryResource mr=None):
    """Check whether elements of a column are not nan.

    For details, see :cpp:func:`is_not_nan`.

    Parameters
    ----------
    input : Column
        The column to check.
    stream : Stream | None
        CUDA stream on which to perform the operation.
    mr : DeviceMemoryResource | None
        Device memory resource used to allocate the returned column's device memory.

    Returns
    -------
    pylibcudf.Column
        A boolean column with ``True`` representing non-nan values.
    """
    cdef unique_ptr[column] result

    cdef Stream _stream = _get_stream(stream)
    cdef cudaStream_t _cs = _stream.view().get()
    mr = _get_memory_resource(mr)

    cdef column_view c_input = input.view()
    with nogil:
        result = cpp_unary.is_not_nan(c_input, _cs, to_device_resource_ref(mr.get_mr()))

    return Column.from_libcudf(move(result), _stream, mr)

cpdef bool is_supported_cast(DataType from_, DataType to):
    """Check if a cast between datatypes is supported.

    For details, see :cpp:func:`is_supported_cast`.

    Parameters
    ----------
    from_
        The source datatype
    to
        The target datatype

    Returns
    -------
    bool
        True if the cast is supported.
    """
    with nogil:
        return cpp_unary.is_supported_cast(from_.c_obj, to.c_obj)

UnaryOperator.__str__ = UnaryOperator.__repr__
