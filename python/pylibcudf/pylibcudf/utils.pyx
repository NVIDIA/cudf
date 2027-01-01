# SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from cython.operator import dereference

from cuda.bindings import runtime

from cuda.bindings.cydriver cimport (
    CUDA_ERROR_NOT_INITIALIZED,
    CUDA_SUCCESS,
    CUcontext,
    CUresult,
    cuCtxGetCurrent,
)
from cuda.bindings.cyruntime cimport (
    cudaError_t,
    cudaFree,
    cudaStream_t,
    cudaSuccess,
)

from libc.stdint cimport uint32_t, uintptr_t
from libcpp.functional cimport reference_wrapper
from libcpp.optional cimport make_optional, nullopt, optional
from libcpp.vector cimport vector
from cpython.object cimport PyObject, PyTypeObject
from pylibcudf.libcudf.utilities.config_utils cimport set_up_kvikio as cpp_set_up_kvikio
from pylibcudf.libcudf.utilities.memory_resource cimport memory_resources

from pylibcudf.libcudf.scalar.scalar cimport scalar

from .memory_resources cimport MemoryResources
from .scalar cimport Scalar

from rmm.pylibrmm.stream cimport Stream
from rmm.pylibrmm.memory_resource cimport (
    DeviceMemoryResource,
    get_current_device_resource,
)

from rmm.pylibrmm.stream import DEFAULT_STREAM, PER_THREAD_DEFAULT_STREAM, Stream

from pylibcudf.typing import CudaStreamLike, HasCudaStream


import os


__all__ = [
    "CudaStreamLike",
    "HasCudaStream",
]


# Check the environment for the variable CUDF_PER_THREAD_STREAM. If it is set,
# then set the module-scope CUDF_DEFAULT_STREAM variable here to
# rmm.pylibrmm.stream.PER_THREAD_DEFAULT_STREAM. Otherwise, it will default to
# rmm.pylibrmm.stream.DEFAULT_STREAM.
if os.getenv("CUDF_PER_THREAD_STREAM", "0") == "1":
    CUDF_DEFAULT_STREAM = PER_THREAD_DEFAULT_STREAM
else:
    CUDF_DEFAULT_STREAM = DEFAULT_STREAM

# This is a workaround for
# https://github.com/cython/cython/issues/4180
# when creating reference_wrapper[constscalar] in the constructor
ctypedef const scalar constscalar

cdef vector[reference_wrapper[const scalar]] _as_vector(list source):
    """Make a vector of reference_wrapper[const scalar] from a list of scalars."""
    cdef vector[reference_wrapper[const scalar]] c_scalars
    c_scalars.reserve(len(source))
    cdef Scalar slr
    for slr in source:
        c_scalars.push_back(
            reference_wrapper[constscalar](dereference((<Scalar?>slr).c_obj)))
    return c_scalars


cdef inline int _ensure_cuda_context() except -1:
    cdef CUcontext context = NULL
    cdef CUresult status = cuCtxGetCurrent(&context)
    cdef cudaError_t runtime_status
    if status != CUDA_SUCCESS and status != CUDA_ERROR_NOT_INITIALIZED:
        raise RuntimeError(f"Failed to get current CUDA context: {status}")
    if status == CUDA_ERROR_NOT_INITIALIZED or context == NULL:
        with nogil:
            runtime_status = cudaFree(NULL)
        if runtime_status != cudaSuccess:
            raise RuntimeError(f"Failed to initialize CUDA context: {runtime_status}")
    return 0


cpdef Stream _get_stream(object stream: CudaStreamLike | None = None):
    _ensure_cuda_context()
    if stream is None:
        return CUDF_DEFAULT_STREAM
    if isinstance(stream, Stream):
        return <Stream>stream
    if isinstance(stream, runtime.cudaStream_t):
        return Stream._from_cudaStream_t(
            <cudaStream_t><uintptr_t>int(stream), owner=stream
        )
    return Stream(stream)  # Handles __cuda_stream__ protocol


cdef DeviceMemoryResource _get_memory_resource(DeviceMemoryResource mr = None):
    if mr is None:
        return get_current_device_resource()
    return mr


# Callers release the GIL, so test the exact type without isinstance.
cdef memory_resources _get_memory_resources(DeviceMemoryResource mr) noexcept nogil:
    if (<PyObject*>mr).ob_type == <PyTypeObject*>MemoryResources:
        return (<MemoryResources>mr).c_obj
    return memory_resources(mr.get_mr())


# Owns both resources, including the current resource captured as temporary.
cdef MemoryResources _as_memory_resources(DeviceMemoryResource mr):
    if type(mr) is MemoryResources:
        return <MemoryResources>mr
    return MemoryResources(mr)


cpdef void _set_up_kvikio(object nthreads=None):
    cdef optional[uint32_t] c_nthreads = nullopt
    if nthreads is not None:
        c_nthreads = make_optional[uint32_t](<uint32_t>nthreads)
    with nogil:
        cpp_set_up_kvikio(c_nthreads)
