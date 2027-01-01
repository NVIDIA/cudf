# SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from cpython.pycapsule cimport (
    PyCapsule_GetPointer,
    PyCapsule_IsValid,
    PyCapsule_New,
    PyCapsule_SetName,
)
from cpython.object cimport PyObject
from libcpp.memory cimport unique_ptr
from libcpp.utility cimport move

from pylibcudf.libcudf.interop cimport (
    DLManagedTensor,
    from_dlpack as cpp_from_dlpack,
    to_dlpack as cpp_to_dlpack,
)
from pylibcudf.exception_handler cimport libcudf_exception_handler
from pylibcudf.libcudf.table.table cimport table
from pylibcudf.libcudf.table.table_view cimport table_view

from rmm.pylibrmm.stream cimport Stream
from rmm.pylibrmm.memory_resource cimport DeviceMemoryResource

from .table cimport Table
from .utils cimport _get_stream, _get_memory_resource, _get_memory_resources
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pylibcudf.typing import CudaStreamLike
from ._interop_helpers import ColumnMetadata
from cuda.bindings.cyruntime cimport cudaStream_t


# Holds a reference to the memory resource until the tensor's deleter runs, which can
# happen after the capsule is gone once a consumer takes ownership of the tensor.
cdef extern from * nogil:
    """
    #include <dlpack/dlpack.h>

    struct pylibcudf_dlpack_owner_context {
      void* manager_ctx;
      void (*deleter)(DLManagedTensor*);
      PyObject* owner;
    };

    void pylibcudf_dlpack_owner_deleter(DLManagedTensor* tensor)
    {
      auto context        = static_cast<pylibcudf_dlpack_owner_context*>(tensor->manager_ctx);
      PyObject* owner     = context->owner;
      // libcudf's deleter casts manager_ctx to the context that owns the device buffer.
      tensor->manager_ctx = context->manager_ctx;
      context->deleter(tensor);
      delete context;
      if (!Py_IsInitialized()) { return; }
      PyGILState_STATE state = PyGILState_Ensure();
      Py_DECREF(owner);
      PyGILState_Release(state);
    }

    void pylibcudf_dlpack_keep_alive(DLManagedTensor* tensor, PyObject* owner)
    {
      pylibcudf_dlpack_owner_context* context = nullptr;
      try {
        context = new pylibcudf_dlpack_owner_context{tensor->manager_ctx, tensor->deleter, owner};
      } catch (...) {
        tensor->deleter(tensor);
        throw;
      }
      Py_INCREF(owner);
      tensor->manager_ctx = context;
      tensor->deleter     = &pylibcudf_dlpack_owner_deleter;
    }
    """
    void pylibcudf_dlpack_keep_alive(
        DLManagedTensor* tensor, PyObject* owner
    ) except +libcudf_exception_handler


__all__ = [
    "ColumnMetadata",
    "from_dlpack",
    "to_dlpack",
]


cpdef Table from_dlpack(
    object managed_tensor, object stream: CudaStreamLike | None = None, DeviceMemoryResource mr=None
):
    """
    Convert a DLPack DLTensor into a cudf table.

    For details, see :cpp:func:`from_dlpack`

    Parameters
    ----------
    managed_tensor : PyCapsule
        A 1D or 2D column-major (Fortran order) tensor.
    stream : Stream | None
        CUDA stream on which to perform the operation.
    mr : DeviceMemoryResource | None
        Device memory resource used to allocate the returned table's device memory.

    Returns
    -------
    Table
        Table with a copy of the tensor data.
    """
    if not PyCapsule_IsValid(managed_tensor, "dltensor"):
        raise ValueError("Invalid PyCapsule object")
    cdef unique_ptr[table] c_result
    cdef DLManagedTensor* dlpack_tensor = <DLManagedTensor*>PyCapsule_GetPointer(
        managed_tensor, "dltensor"
    )
    if dlpack_tensor is NULL:
        raise ValueError("PyCapsule object contained a NULL pointer")
    PyCapsule_SetName(managed_tensor, "used_dltensor")
    cdef Stream _stream = _get_stream(stream)
    cdef cudaStream_t _cs = _stream.view().get()
    mr = _get_memory_resource(mr)

    # Note: A copy is always performed when converting the dlpack
    # data to a libcudf table. We also delete the dlpack_tensor pointer
    # as the pointer is not deleted by libcudf's from_dlpack function.
    # TODO: https://github.com/NVIDIA/cudf/issues/10874
    # TODO: https://github.com/NVIDIA/cudf/issues/10849
    with nogil:
        c_result = cpp_from_dlpack(dlpack_tensor, _cs, _get_memory_resources(mr))

    cdef Table result = Table.from_libcudf(move(c_result), _stream, mr)
    dlpack_tensor.deleter(dlpack_tensor)
    return result


cpdef object to_dlpack(Table input, object stream: CudaStreamLike | None = None, DeviceMemoryResource mr=None):
    """
    Convert a cudf table into a DLPack DLTensor.

    For details, see :cpp:func:`to_dlpack`

    Parameters
    ----------
    input : Table
        A 1D or 2D column-major (Fortran order) tensor.
    stream : Stream | None
        CUDA stream on which to perform the operation.
    mr : DeviceMemoryResource | None
        Device memory resource used to allocate the returned DLPack tensor's device
        memory.

    Returns
    -------
    PyCapsule
        1D or 2D DLPack tensor with a copy of the table data, or nullptr.
    """

    cdef table_view c_input

    for col in input._columns:
        if col.null_count():
            raise ValueError(
                "Cannot create a DLPack tensor with null values. "
                "Input is required to have null count as zero."
            )
    cdef DLManagedTensor *dlpack_tensor
    cdef Stream _stream = _get_stream(stream)
    cdef cudaStream_t _cs = _stream.view().get()
    mr = _get_memory_resource(mr)

    c_input = input.view()
    with nogil:
        dlpack_tensor = cpp_to_dlpack(c_input, _cs, _get_memory_resources(mr))
    if dlpack_tensor is not NULL:
        pylibcudf_dlpack_keep_alive(dlpack_tensor, <PyObject*>mr)

    try:
        return PyCapsule_New(
            dlpack_tensor,
            "dltensor",
            dlmanaged_tensor_pycapsule_deleter
        )
    except BaseException:
        if dlpack_tensor is not NULL:
            dlpack_tensor.deleter(dlpack_tensor)
        raise


cdef void dlmanaged_tensor_pycapsule_deleter(object pycap_obj) noexcept:
    if PyCapsule_IsValid(pycap_obj, "used_dltensor"):
        # we do not call a used capsule's deleter
        return
    cdef DLManagedTensor* dlpack_tensor = <DLManagedTensor*>PyCapsule_GetPointer(
        pycap_obj, "dltensor"
    )
    if dlpack_tensor is not NULL:
        dlpack_tensor.deleter(dlpack_tensor)
