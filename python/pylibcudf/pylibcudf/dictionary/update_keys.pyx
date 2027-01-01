# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from cython.operator cimport dereference
from libcpp.memory cimport make_unique, unique_ptr
from libcpp.utility cimport move
from pylibcudf.libcudf.column.column cimport column
from pylibcudf.libcudf.column.column_view cimport column_view
from pylibcudf.libcudf.dictionary.dictionary_column_view cimport (
    dictionary_column_view,
)
from pylibcudf.libcudf.dictionary.update_keys cimport (
    remove_unused_keys as cpp_remove_unused_keys,
)
from pylibcudf.libcudf.types cimport type_id

from rmm.pylibrmm.stream cimport Stream
from rmm.pylibrmm.memory_resource cimport DeviceMemoryResource

from pylibcudf.column cimport Column
from pylibcudf.utils cimport _get_stream, _get_memory_resource
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pylibcudf.typing import CudaStreamLike
from rmm.librmm.cuda_stream_ref cimport stream_ref

__all__ = ["remove_unused_keys"]


cpdef Column remove_unused_keys(
    Column dictionary_column,
    object stream: CudaStreamLike | None = None,
    DeviceMemoryResource mr=None
):
    """Removes the keys of a dictionary column that no row references.

    The indices are remapped to the positions of the remaining keys.

    For details, see :cpp:func:`remove_unused_keys`.

    Parameters
    ----------
    dictionary_column : Column
        The DICTIONARY32 column to remove unused keys from.
    stream : Stream | None
        CUDA stream on which to perform the operation.
    mr : DeviceMemoryResource | None
        Device memory resource used to allocate the returned column's device memory.

    Returns
    -------
    Column
        A DICTIONARY32 column with the same rows and only the referenced keys.

    Raises
    ------
    TypeError
        If ``dictionary_column`` is not a DICTIONARY32 column.
    """
    typ = dictionary_column.type()
    if typ.id() != type_id.DICTIONARY32:
        raise TypeError(
            f"dictionary_column must be a DICTIONARY32 column, got {typ.id()!r}. "
            "Pass a dictionary-encoded column."
        )

    cdef unique_ptr[column] c_result
    cdef Stream _stream = _get_stream(stream)
    cdef stream_ref _cs = _stream.view()
    mr = _get_memory_resource(mr)

    cdef column_view c_view = dictionary_column.view()
    cdef unique_ptr[dictionary_column_view] c_dictionary_column
    with nogil:
        c_dictionary_column = make_unique[dictionary_column_view](c_view)
        c_result = cpp_remove_unused_keys(
            dereference(c_dictionary_column),
            _cs,
            mr.get_mr()
        )

    return Column.from_libcudf(move(c_result), _stream, mr)
